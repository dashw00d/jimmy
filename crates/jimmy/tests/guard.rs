//! Runs the real `jimmy` program the way Action Jimmy's shell and hooks do.
#![cfg(unix)]
use std::{
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Command, Output, Stdio},
};

struct Fixture {
    dir: tempfile::TempDir,
}

impl Fixture {
    /// A fake `git` that only writes down that it ran.
    fn new(allowed: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let git = dir.path().join("git");
        fs::write(&git, "#!/bin/sh\necho \"$@\" >> \"$(dirname \"$0\")/ran.log\"\n").unwrap();
        fs::set_permissions(&git, fs::Permissions::from_mode(0o755)).unwrap();
        let vault = dir.path().join("notes");
        fs::create_dir(&vault).unwrap();
        let context = serde_json::json!({
            "vault_root": vault, "plexa_bin": "plexa", "allowed": serde_json::from_str::<serde_json::Value>(allowed).unwrap(),
        });
        fs::write(dir.path().join("context.json"), context.to_string()).unwrap();
        Self { dir }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn jimmy(&self, args: &[&str], guarded: bool, stdin: &str) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_jimmy"));
        cmd.arg("notes")
            .args(args)
            .current_dir(self.path())
            .env("JIMMY_NOTES_DIR", self.path().join("notes"))
            .env("XDG_CONFIG_HOME", self.path())
            .env_remove("JIMMY_GUARD_CONTEXT")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if guarded {
            cmd.env("JIMMY_GUARD_CONTEXT", self.path().join("context.json"));
        }
        let mut child = cmd.spawn().unwrap();
        child.stdin.take().unwrap().write_all(stdin.as_bytes()).unwrap();
        child.wait_with_output().unwrap()
    }

    fn git(&self, args: &[&str], guarded: bool) -> Output {
        let git = self.path().join("git");
        let mut all = vec!["guard", "--", git.to_str().unwrap()];
        all.extend(args);
        self.jimmy(&all, guarded, "")
    }

    fn ran(&self) -> String {
        fs::read_to_string(self.path().join("ran.log")).unwrap_or_default()
    }
}

#[test]
fn a_push_nobody_asked_for_runs_only_after_the_user_approves_it() {
    let f = Fixture::new("[]");
    assert!(f.git(&["status"], true).status.success());
    assert_eq!(f.ran(), "status\n");

    let held = f.git(&["push", "origin", "main"], true);
    assert_eq!(held.status.code(), Some(77));
    let said = String::from_utf8(held.stdout).unwrap();
    assert!(said.contains("HELD FOR APPROVAL"), "{said}");
    assert_eq!(f.ran(), "status\n");

    let id = said.split(['(', ')']).nth(1).unwrap();
    // Not from inside Action Jimmy.
    assert!(!f.jimmy(&["approvals", "--approve", id], true, "").status.success());
    assert_eq!(f.ran(), "status\n");
    let done = f.jimmy(&["approvals", "--approve", id], false, "");
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    assert_eq!(f.ran(), "status\npush origin main\n");
    assert!(!f.jimmy(&["approvals", "--approve", id], false, "").status.success());
    assert_eq!(f.ran(), "status\npush origin main\n");
}

#[test]
fn what_the_user_named_goes_through_and_a_lost_context_allows_nothing() {
    let f = Fixture::new(r#"["push"]"#);
    assert!(f.git(&["push"], true).status.success());
    assert_eq!(f.ran(), "push\n");
    assert_eq!(f.git(&["push"], false).status.code(), Some(77));
    assert_eq!(f.git(&["push", "--force"], true).status.code(), Some(77));
    assert_eq!(f.ran(), "push\n");
}

#[test]
fn the_hook_speaks_only_when_it_objects() {
    let f = Fixture::new("[]");
    let ask = |command: &str| {
        let input = serde_json::json!({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": f.path()});
        let out = f.jimmy(&["guard-hook"], true, &input.to_string());
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(ask("ls -la"), "");
    assert!(ask("/usr/bin/git push").contains("deny"));
}
