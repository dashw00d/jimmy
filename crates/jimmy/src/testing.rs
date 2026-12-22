//! Helpers for tests.
use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};

/// Writes a program that can be run right away.
///
/// Another test may start a process while this one still has the file open for
/// writing. That process inherits the open file for a moment, and running the
/// program then fails with "Text file busy". So let a process that starts
/// nothing write the final file.
pub fn write_program(path: &Path, text: &str) {
    let draft = path.with_extension("draft");
    fs::write(&draft, text).unwrap();
    fs::set_permissions(&draft, fs::Permissions::from_mode(0o755)).unwrap();
    let copied = Command::new("cp").arg("-p").args([&draft, path]).status();
    assert!(copied.unwrap().success());
}
