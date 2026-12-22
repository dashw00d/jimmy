//! The risk gate for what Action Jimmy runs.
//!
//! Action Jimmy is a language model with a shell, so checking the task it was
//! given isn't enough. Its process gets:
//!
//! - a directory at the front of `PATH` with stand-ins for `plexa`, `git` and the
//!   other programs that can push, publish, deploy, delete or message someone;
//! - a tool hook, where the CLI has them (Claude Code and agy), which reads the
//!   whole command line first.
//!
//! Both ask `jimmy notes guard`, which lets the command through, or puts it on
//! hold (see [`crate::approvals`]) and tells the model so.
//!
//! What this does not cover: with Codex and OpenCode, which have no hook here, a
//! program called by its full path or after `PATH` was reset; code the model
//! writes and runs in another language; file edits; and anything on Windows
//! beyond the check of the task itself. It stops a mistaken or over-eager model.
//! It does not contain a hostile one, which could edit the approvals file.
use crate::{
    approvals::{ApprovalOrigin, ApprovalStore, GUARD_CONTEXT_ENV, HeldAction, PendingApproval},
    dual_agent::ActionTask,
    plexa::{CliPlexaClient, PlexaClient},
    prompt::PendingPrompt,
    risk::{self, RiskAssessment, RiskHit, RiskKind},
    store,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    env,
    ffi::OsString,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU32, Ordering},
};

/// The exit code of a command that was put on hold.
const HELD_EXIT: i32 = 77;
const GUARD_DIR: &str = ".guard";
/// Programs that get a stand-in, if they are installed.
#[cfg(unix)]
const GUARDED: &[&str] = &[
    "git", "gh", "glab", "npm", "npx", "pnpm", "yarn", "bun", "cargo", "twine", "gem", "docker",
    "podman", "kubectl", "helm", "terraform", "vercel", "netlify", "wrangler", "fly", "flyctl",
    "firebase", "heroku", "railway", "aws", "gcloud", "az", "rm", "rmdir", "shred", "unlink",
    "find", "rsync", "scp", "sftp", "ssh", "curl", "wget", "psql", "mysql", "sqlite3", "mongosh",
    "redis-cli", "dropdb", "systemctl", "shutdown", "reboot", "poweroff", "mail", "sendmail",
    "mutt", "make", "just",
];

/// What the current turn may do. Rewritten before every turn; the running CLI
/// only knows where the file is.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GuardContext {
    pub vault_root: PathBuf,
    pub plexa_bin: String,
    pub allowed: BTreeSet<RiskKind>,
    /// The task being worked on. Held as a whole when a single tool call can't be
    /// repeated later.
    #[serde(default)]
    pub task: Option<ActionTask>,
}

/// The stand-ins and context file for one Action Jimmy. Removed when dropped.
#[derive(Debug)]
pub struct ActionGuard {
    dir: PathBuf,
    exe: PathBuf,
}

impl ActionGuard {
    /// Creates the guard under `notes_dir`, allowing nothing risky yet.
    pub fn install(notes_dir: &Path, plexa_bin: &str) -> Result<Self> {
        Self::install_with(notes_dir, plexa_bin, guard_exe()?)
    }

    fn install_with(notes_dir: &Path, plexa_bin: &str, exe: PathBuf) -> Result<Self> {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let root = notes_dir.join(GUARD_DIR);
        remove_leftovers(&root);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let guard = Self {
            dir: root.join(format!("{}-{seq}", std::process::id())),
            exe,
        };
        fs::create_dir_all(guard.bin_dir())
            .with_context(|| format!("create {}", guard.dir.display()))?;
        #[cfg(unix)]
        guard.write_stand_ins(plexa_bin)?;
        guard.set_context(&GuardContext {
            vault_root: notes_dir.to_path_buf(),
            plexa_bin: plexa_bin.to_owned(),
            ..GuardContext::default()
        })?;
        Ok(guard)
    }

    pub fn set_context(&self, context: &GuardContext) -> Result<()> {
        store::write_json(&self.context_path(), context)
    }

    /// Points a CLI's process at this guard.
    pub fn apply(&self, cmd: &mut Command) {
        cmd.env(GUARD_CONTEXT_ENV, self.context_path());
        if cfg!(unix) {
            let mut path = OsString::from(self.bin_dir());
            if let Some(rest) = env::var_os("PATH") {
                path.push(":");
                path.push(rest);
            }
            cmd.env("PATH", path);
        }
    }

    /// The command line for a CLI's pre-tool hook. Unix only: elsewhere its
    /// quoting would have to be guessed.
    pub fn hook_command(&self) -> Option<String> {
        cfg!(unix).then(|| format!("{} notes guard-hook", sh_quote(&self.exe.to_string_lossy())))
    }

    fn bin_dir(&self) -> PathBuf {
        self.dir.join("bin")
    }

    fn context_path(&self) -> PathBuf {
        self.dir.join("context.json")
    }

    #[cfg(unix)]
    fn write_stand_ins(&self, plexa_bin: &str) -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let programs = GUARDED
            .iter()
            .map(|name| (*name, *name))
            .chain([("plexa", plexa_bin)]);
        for (name, program) in programs {
            let Some(real) = find_program(program) else {
                continue;
            };
            let path = self.bin_dir().join(name);
            fs::write(
                &path,
                format!(
                    "#!/bin/sh\nexec {} notes guard -- {} \"$@\"\n",
                    sh_quote(&self.exe.to_string_lossy()),
                    sh_quote(&real.to_string_lossy()),
                ),
            )?;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755))?;
        }
        Ok(())
    }
}

impl Drop for ActionGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Guards of processes that were killed before they could clean up.
fn remove_leftovers(root: &Path) {
    if !cfg!(target_os = "linux") {
        return;
    }
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(pid) = name.split('-').next().and_then(|p| p.parse::<u32>().ok()) else {
            continue;
        };
        if !Path::new(&format!("/proc/{pid}")).exists() {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn guard_exe() -> Result<PathBuf> {
    if let Some(exe) = env::var_os("JIMMY_GUARD_EXE") {
        return Ok(exe.into());
    }
    let exe = env::current_exe().context("find Jimmy's own program")?;
    // Linux reports this after an update replaced the running program.
    let text = exe.to_string_lossy();
    Ok(text
        .strip_suffix(" (deleted)")
        .map(PathBuf::from)
        .unwrap_or(exe.clone()))
}

fn sh_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

#[cfg(unix)]
fn find_program(program: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let runnable = |p: &Path| {
        fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    };
    if program.contains('/') {
        return Some(PathBuf::from(program)).filter(|p| runnable(p));
    }
    env::split_paths(&env::var_os("PATH")?)
        // Never resolve to another guard's stand-in.
        .filter(|dir| !dir.components().any(|c| c.as_os_str() == GUARD_DIR))
        .map(|dir| dir.join(program))
        .find(|p| runnable(p))
}

fn load_context() -> Option<GuardContext> {
    let path = env::var_os(GUARD_CONTEXT_ENV)?;
    store::read_json(Path::new(&path)).ok()
}

enum Verdict {
    Allow,
    Held(Box<PendingApproval>),
    Refused(String),
}

/// `jimmy notes guard -- <program> <args>`: runs the command or puts it on hold.
/// Returns its exit code.
pub fn run_guarded(argv: Vec<String>) -> Result<i32> {
    let (program, args) = argv.split_first().context("no command to guard")?;
    // Without a readable context nothing is known to be allowed.
    let context = load_context().unwrap_or_default();
    let is_plexa = Path::new(program)
        .file_stem()
        .is_some_and(|s| s.to_string_lossy().starts_with("plexa"));
    let reads_message = is_plexa && args.iter().any(|a| a == "-");
    let stdin = if reads_message {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text)?;
        Some(text)
    } else {
        None
    };
    let verdict = if is_plexa && args.iter().any(|a| a == "answer") {
        judge_answer(&context, &CliPlexaClient::new(program), args)?
    } else {
        let action = HeldAction::Command {
            argv: argv.clone(),
            cwd: env::current_dir()?,
            stdin: stdin.clone(),
        };
        judge(&context, action)?
    };
    match verdict {
        Verdict::Allow => run_through(program, args, stdin.as_deref()),
        Verdict::Held(approval) => {
            println!("{}", held_notice(&approval));
            Ok(HELD_EXIT)
        }
        Verdict::Refused(why) => {
            println!("{why}");
            Ok(HELD_EXIT)
        }
    }
}

fn judge(context: &GuardContext, action: HeldAction) -> Result<Verdict> {
    let missing = risk::uncovered(&action.assess(), &context.allowed);
    if missing.is_empty() {
        return Ok(Verdict::Allow);
    }
    if context.vault_root.as_os_str().is_empty() {
        return Ok(Verdict::Refused(format!(
            "NOT RUN: this would {}, and Jimmy couldn't record it for approval.",
            risk::spoken_kinds(&missing)
        )));
    }
    let store = ApprovalStore::for_vault(&context.vault_root);
    let held = store.hold(action, missing, ApprovalOrigin::ActionJimmy, None)?;
    Ok(Verdict::Held(Box::new(held)))
}

/// `plexa answer` says nothing about what is being approved, so look first.
fn judge_answer<P: PlexaClient>(
    context: &GuardContext,
    plexa: &P,
    args: &[String],
) -> Result<Verdict> {
    let mut numbers = Vec::new();
    let mut text = None;
    let mut note = false;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--text" => text = rest.next().cloned(),
            "--note" => {
                note = true;
                rest.next();
            }
            "-C" | "--project" | "--jq" => {
                rest.next();
            }
            a => numbers.extend(a.parse::<u32>()),
        }
    }
    let Some((&number, options)) = numbers.split_first() else {
        return Ok(Verdict::Allow);
    };
    // Only looking, or turning it down with a note.
    if options.is_empty() && text.is_none() || note {
        return Ok(Verdict::Allow);
    }
    let sessions = plexa.list_sessions()?;
    let Some(session) = sessions.iter().find(|s| s.number == number) else {
        return Ok(Verdict::Allow);
    };
    let prompt = match plexa.pending_prompt(number, session.project_dir())? {
        PendingPrompt::Asking(prompt) => prompt,
        PendingPrompt::None => return Ok(Verdict::Allow),
        PendingPrompt::Unknown(why) => {
            return Ok(Verdict::Refused(format!(
                "NOT ANSWERED: Plexa didn't say what session {number} is asking ({why}). Read it with `plexa answer {number} --json`, then answer."
            )));
        }
    };
    let choices: Vec<Option<u32>> = if options.is_empty() {
        vec![None]
    } else {
        options.iter().copied().map(Some).collect()
    };
    for option in choices {
        let action = HeldAction::answer(session, prompt.clone(), option, text.clone());
        match judge(context, action)? {
            Verdict::Allow => {}
            held => return Ok(held),
        }
    }
    Ok(Verdict::Allow)
}

fn held_notice(approval: &PendingApproval) -> String {
    format!(
        "HELD FOR APPROVAL ({}): {} Nothing was run. It runs by itself once the user approves it, so don't retry it or look for another way. Finish your reply with: NEEDS_USER: {}",
        approval.id,
        approval.description,
        approval.ask()
    )
}

fn run_through(program: &str, args: &[String], stdin: Option<&str>) -> Result<i32> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    let Some(input) = stdin else {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            return Err(cmd.exec()).with_context(|| format!("run {program}"));
        }
        #[cfg(not(unix))]
        return Ok(cmd.status()?.code().unwrap_or(1));
    };
    let mut child = cmd
        .stdin(Stdio::piped())
        .spawn()
        .with_context(|| format!("run {program}"))?;
    if let Some(mut pipe) = child.stdin.take() {
        let _ = pipe.write_all(input.as_bytes());
    }
    Ok(child.wait()?.code().unwrap_or(1))
}

/// `jimmy notes guard-hook`: answers a pre-tool hook from Claude Code or agy.
/// Prints nothing when it has no objection.
pub fn run_hook(input: &str) -> Result<Option<String>> {
    // The hook file lives in Action Jimmy's directory; a person working there
    // is none of our business.
    let Some(context) = load_context() else {
        return Ok(None);
    };
    hook_reply(&context, input)
}

fn hook_reply(context: &GuardContext, input: &str) -> Result<Option<String>> {
    let call: Value = serde_json::from_str(input).context("read the hook's input")?;
    let is_agy = call["toolCall"].is_object();
    let (name, args) = if is_agy {
        (&call["toolCall"]["name"], &call["toolCall"]["args"])
    } else {
        (&call["tool_name"], &call["tool_input"])
    };
    let name = name.as_str().unwrap_or("");
    let command = args["CommandLine"].as_str().or_else(|| args["command"].as_str());
    let verdict = if let Some(command) = command {
        let cwd = args["Cwd"].as_str().or_else(|| call["cwd"].as_str());
        let action = HeldAction::Shell {
            command: command.to_owned(),
            cwd: cwd.map(PathBuf::from).map_or_else(env::current_dir, Ok)?,
        };
        judge(context, action)?
    } else {
        judge_tool(context, name, args)?
    };
    let reason = match verdict {
        Verdict::Allow => return Ok(None),
        Verdict::Held(approval) => held_notice(&approval),
        Verdict::Refused(why) => why,
    };
    let reply = if is_agy {
        json!({"decision": "deny", "reason": reason})
    } else {
        json!({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }})
    };
    Ok(Some(reply.to_string()))
}

/// Tools from MCP servers ("send_message", "deploy_app"). Such a call can't be
/// made again from outside, so the whole task is held instead.
fn judge_tool(context: &GuardContext, name: &str, args: &Value) -> Result<Verdict> {
    let missing = risk::uncovered(&assess_tool(name, args), &context.allowed);
    if missing.is_empty() {
        return Ok(Verdict::Allow);
    }
    let Some(task) = context.task.clone() else {
        return Ok(Verdict::Refused(format!(
            "NOT RUN: this would {}, which the user has to ask for in those words.",
            risk::spoken_kinds(&missing)
        )));
    };
    let action = HeldAction::Task {
        task: Box::new(task),
    };
    let store = ApprovalStore::for_vault(&context.vault_root);
    let held = store.hold(action, missing, ApprovalOrigin::ActionJimmy, None)?;
    Ok(Verdict::Held(Box::new(held)))
}

fn assess_tool(name: &str, args: &Value) -> RiskAssessment {
    let inner = args["ToolName"].as_str().unwrap_or("");
    let is_mcp = name.contains("__") || name.contains("mcp") || !inner.is_empty();
    let mut out = RiskAssessment::default();
    if !is_mcp {
        return out;
    }
    let args = if args["Arguments"].is_object() { &args["Arguments"] } else { args };
    let tool = format!("{name}_{inner}").to_lowercase();
    let is_plexa = tool.contains("plexa");
    for word in tool.split(|c: char| !c.is_ascii_alphanumeric()) {
        let kind = match word {
            // A message to another agent is judged by what it says.
            "send" | "reply" | "forward" | "post" if !is_plexa => RiskKind::ExternalMessage,
            "delete" | "trash" | "purge" | "remove" => RiskKind::Delete,
            "deploy" | "rollback" => RiskKind::Deploy,
            "publish" => RiskKind::Publish,
            "push" => RiskKind::Push,
            "merge" => RiskKind::Merge,
            "release" => RiskKind::Release,
            "close" | "restart" | "reboot" | "stop" | "update" if is_plexa || word == "reboot" => {
                RiskKind::Shutdown
            }
            _ => continue,
        };
        out.merge(RiskAssessment {
            hits: vec![RiskHit {
                kind,
                evidence: name.to_owned(),
            }],
        });
    }
    for field in ["message", "prompt", "text", "command", "task"] {
        if let Some(text) = args[field].as_str() {
            out.merge(risk::assess(text));
        }
    }
    out
}

/// Refuses every tool, whatever it is. For the roles that only talk.
pub fn deny_all_hook_config(role: &str) -> Value {
    let reply = json!({
        "decision": "deny",
        "reason": format!("{role} has no tools. Answer from what you were given."),
    });
    hook_config("*", &format!("echo {}", sh_quote(&reply.to_string())))
}

/// An agy `.agents/hooks.json` that runs `command` before each matching tool.
pub fn hook_config(matcher: &str, command: &str) -> Value {
    json!({"jimmy": {"PreToolUse": [{
        "matcher": matcher,
        "hooks": [{"type": "command", "command": command, "timeout": 20}],
    }]}})
}

/// Writes `<cwd>/.agents/hooks.json`, leaving a file with other hooks alone.
pub fn write_agy_hooks(cwd: &Path, config: &Value) -> Result<()> {
    let path = cwd.join(".agents").join("hooks.json");
    if let Ok(existing) = fs::read_to_string(&path) {
        let parsed: Value = serde_json::from_str(&existing).unwrap_or(Value::Null);
        if &parsed == config {
            return Ok(());
        }
        if parsed.as_object().is_none_or(|o| o.keys().any(|k| k != "jimmy")) {
            bail!("{} isn't Jimmy's, so it wasn't replaced", path.display());
        }
    }
    store::write_json(&path, config)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::testkit::{FakePlexa, command_prompt, session};

    fn context(vault: &Path, allowed: &[RiskKind]) -> GuardContext {
        GuardContext {
            vault_root: vault.to_path_buf(),
            plexa_bin: "plexa".into(),
            allowed: allowed.iter().copied().collect(),
            task: Some(ActionTask {
                id: "t1".into(),
                action: "run".into(),
                instruction: "Tidy up".into(),
                ..ActionTask::default()
            }),
        }
    }

    #[test]
    fn hooks_read_whole_command_lines_from_both_clis() {
        let dir = tempfile::tempdir().unwrap();
        let strict = context(dir.path(), &[]);
        // A full path gets around the stand-ins, not around the hook.
        let agy = json!({"toolCall": {"name": "run_command", "args": {"CommandLine": "cd app && /usr/bin/git push"}}, "cwd": "/tmp"});
        let reply: Value =
            serde_json::from_str(&hook_reply(&strict, &agy.to_string()).unwrap().unwrap()).unwrap();
        assert_eq!(reply["decision"], "deny");
        assert!(reply["reason"].as_str().unwrap().contains("NEEDS_USER:"));

        let claude = |command: &str| {
            json!({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": "/tmp"}).to_string()
        };
        let reply = hook_reply(&strict, &claude("npm run deploy")).unwrap().unwrap();
        assert!(reply.contains(r#""permissionDecision":"deny""#), "{reply}");
        assert_eq!(hook_reply(&strict, &claude("git status && cargo test")).unwrap(), None);

        let store = ApprovalStore::for_vault(dir.path());
        assert_eq!(store.pending().unwrap().len(), 2);

        // The user asked for a push, so a push goes through and a deploy doesn't.
        let pushy = context(dir.path(), &[RiskKind::Push]);
        assert_eq!(hook_reply(&pushy, &claude("git push origin main")).unwrap(), None);
        assert!(hook_reply(&pushy, &claude("git push && make deploy")).unwrap().is_some());
    }

    #[test]
    fn mcp_tools_are_gated_and_hold_the_task() {
        let dir = tempfile::tempdir().unwrap();
        let strict = context(dir.path(), &[]);
        let call = |name: &str, args: Value| {
            let input = json!({"tool_name": name, "tool_input": args}).to_string();
            hook_reply(&strict, &input).unwrap()
        };
        let send = |text: &str| call("mcp__plexa__send_message", json!({"session": 30, "message": text}));
        assert_eq!(send("Please keep going with the lighting"), None);
        assert!(send("Go ahead and push to main").is_some());
        assert!(call("mcp__plexa__close_sessions", json!({"sessions": [30]})).is_some());
        assert!(call("mcp__mail__send_message", json!({"text": "hi"})).is_some());
        assert!(call("mcp__hosting__deploy_app", json!({"id": 1})).is_some());
        assert_eq!(call("mcp__plexa__list_sessions", json!({})), None);
        assert_eq!(call("Read", json!({"file_path": "/srv/deploy.md"})), None);
        let held = ApprovalStore::for_vault(dir.path()).pending().unwrap();
        assert!(held.iter().all(|a| matches!(a.action, HeldAction::Task { .. })));
    }

    #[test]
    fn answers_are_judged_by_what_is_being_asked() {
        let dir = tempfile::tempdir().unwrap();
        let strict = context(dir.path(), &[]);
        let plexa = FakePlexa::with(vec![session(30, "needs_you", chrono::Utc::now())]);
        let judge = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
            judge_answer(&strict, &plexa, &args).unwrap()
        };
        plexa.ask(30, command_prompt(1, "git push origin main"));
        assert!(matches!(judge(&["answer", "30", "--json"]), Verdict::Allow));
        assert!(matches!(judge(&["answer", "30", "2"]), Verdict::Allow), "saying no");
        assert!(matches!(judge(&["answer", "30", "1"]), Verdict::Held(_)));
        plexa.ask(30, command_prompt(2, "cargo test"));
        assert!(matches!(judge(&["-C", "/srv", "answer", "30", "1"]), Verdict::Allow));
        plexa.state().prompts.insert(30, PendingPrompt::Unknown("no answer".into()));
        assert!(matches!(judge(&["answer", "30", "1"]), Verdict::Refused(_)));
    }

    #[test]
    fn stand_ins_come_first_and_vanish_with_the_guard() {
        let dir = tempfile::tempdir().unwrap();
        // `echo` in place of Jimmy shows what he would be asked.
        let guard = ActionGuard::install_with(dir.path(), "/bin/sh", "/bin/echo".into()).unwrap();
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "rm -rf 'some dir'; plexa send 3 -"]);
        guard.apply(&mut cmd);
        let out = String::from_utf8(cmd.output().unwrap().stdout).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines[0].starts_with("notes guard -- /") && lines[0].ends_with("/rm -rf some dir"), "{out}");
        assert_eq!(lines[1], "notes guard -- /bin/sh send 3 -");
        let made = guard.dir.clone();
        drop(guard);
        assert!(!made.exists());
    }

    #[test]
    fn someone_elses_agy_hooks_are_not_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let mine = deny_all_hook_config("Voice Jimmy");
        write_agy_hooks(dir.path(), &mine).unwrap();
        write_agy_hooks(dir.path(), &hook_config("run_command", "true")).unwrap();
        let path = dir.path().join(".agents/hooks.json");
        let theirs = r#"{"other": {"Stop": []}}"#;
        fs::write(&path, theirs).unwrap();
        assert!(write_agy_hooks(dir.path(), &mine).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), theirs);
    }
}
