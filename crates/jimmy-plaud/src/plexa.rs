//! Plexa CLI adapter for discovering live agent sessions, reading recent
//! context, delivering voice notes, and deriving Parakeet hotwords.
use crate::{
    delivery::{DEFAULT_PICKUP_WAIT, Delivery, DeliveryState, Dispatch, LastTurn, PromptWatch, SendReceipt, stuck_on_screen},
    prompt::PendingPrompt,
};
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, HashSet},
    io::Write,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlexaSession {
    /// For display and speech only. Plexa hands numbers out again, so anything
    /// remembered about a session is filed under [`Self::stable_key`].
    pub number: u32,
    /// Plexa's permanent ID for the session.
    #[serde(default)]
    pub key: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub heading: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub agent: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub project: Option<String>,
    #[serde(default)]
    pub folder: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub active_at: Option<String>,
    #[serde(default)]
    pub asking: Option<serde_json::Value>,
    #[serde(default)]
    pub unread: bool,
    #[serde(default)]
    pub parent: Option<u32>,
    #[serde(default)]
    pub you: bool,
}

/// How far back "live" reaches for a `stale_hours` setting. The setting's 0 means
/// "list every open session", but a prompt from days ago still isn't news, so
/// everything that alerts, reminds or acts uses this window.
pub fn live_window_hours(stale_hours: u64) -> u64 {
    if stale_hours == 0 { 24 } else { stale_hours }
}

impl PlexaSession {
    /// Plexa's permanent key, or `#<number>` for a Plexa too old to have one.
    pub fn stable_key(&self) -> String {
        if self.key.trim().is_empty() {
            format!("#{}", self.number)
        } else {
            self.key.trim().to_owned()
        }
    }

    /// The project directory to hand to Plexa, if the session has one.
    pub fn project_dir(&self) -> Option<&str> {
        Some(self.project_path()).filter(|p| !p.is_empty())
    }

    pub fn display_title(&self) -> &str {
        self.title
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.heading.as_deref().filter(|s| !s.trim().is_empty()))
            .unwrap_or(&self.name)
    }

    pub fn project_path(&self) -> &str {
        self.project
            .as_deref()
            .or(self.folder.as_deref())
            .unwrap_or("")
    }

    pub fn project_name(&self) -> &str {
        let path = self.project_path();
        Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(path)
    }

    /// Plexa can only deliver messages to agent sessions, never plain shells.
    pub fn is_routable(&self) -> bool {
        !self.agent.eq_ignore_ascii_case("shell")
    }

    pub fn needs_attention(&self) -> bool {
        self.status == "needs_you" || self.asking.is_some()
    }

    pub fn asking_text(&self) -> Option<String> {
        match self.asking.as_ref()? {
            serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            serde_json::Value::Object(map) => map
                .get("title")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().to_owned()),
            _ => None,
        }
    }

    pub fn is_working(&self) -> bool {
        self.status == "working"
    }

    pub fn started_utc(&self) -> Option<DateTime<Utc>> {
        self.started_at
            .as_deref()
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc))
    }

    pub fn active_utc(&self) -> Option<DateTime<Utc>> {
        self.active_at
            .as_deref()
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc))
    }

    /// True if this non-working session's `active_at` timestamp was bumped solely
    /// by a bulk Plexa server restart restoring old PTY tabs (e.g. `active_at` is
    /// only 0–45s after `started_at` during a restart wave where >=3 sibling
    /// sessions started at the same time with `active_at < started_at - 60s`),
    /// meaning no real turn ran in this session after the restart.
    pub fn is_restart_boot_artifact(&self, all_sessions: &[PlexaSession]) -> bool {
        if self.is_working() {
            return false;
        }
        let (Some(started), Some(active)) = (self.started_utc(), self.active_utc()) else {
            return false;
        };
        let delta_secs = active.signed_duration_since(started).num_seconds();
        if !(-5..=45).contains(&delta_secs) {
            return false;
        }
        let restored_peers = all_sessions
            .iter()
            .filter(|other| other.number != self.number)
            .filter(|other| {
                let (Some(o_start), Some(o_active)) = (other.started_utc(), other.active_utc())
                else {
                    return false;
                };
                o_start.signed_duration_since(started).num_seconds().abs() <= 60
                    && o_start.signed_duration_since(o_active).num_seconds() > 60
            })
            .count();
        restored_peers >= 3
    }

    /// True if this session is actively working OR had activity within
    /// `stale_hours` (0 means never treat any open session as stale).
    ///
    /// Note: `needs_you` sessions MUST still obey `stale_hours` — an untouched
    /// prompt from hours or days ago must not stay pinned forever.
    pub fn is_fresh(&self, now: DateTime<Utc>, stale_hours: u64) -> bool {
        if stale_hours == 0 || self.is_working() {
            return true;
        }
        let Some(active) = self.active_utc() else {
            return true;
        };
        now.signed_duration_since(active) <= ChronoDuration::hours(stale_hours as i64)
    }

    /// Snapshot-aware freshness check: like [`Self::is_fresh`], and also filters
    /// out non-working sessions whose `active_at` was only bumped by a bulk Plexa
    /// server restart rather than a real turn.
    pub fn is_fresh_in_snapshot(
        &self,
        all_sessions: &[PlexaSession],
        now: DateTime<Utc>,
        stale_hours: u64,
    ) -> bool {
        if stale_hours == 0 || self.is_working() {
            return true;
        }
        if self.is_restart_boot_artifact(all_sessions) {
            return false;
        }
        self.is_fresh(now, stale_hours)
    }

    /// Convenience wrapper around [`Self::is_fresh_in_snapshot`] using `Utc::now()`.
    pub fn is_fresh_in_snapshot_now(
        &self,
        all_sessions: &[PlexaSession],
        stale_hours: u64,
    ) -> bool {
        self.is_fresh_in_snapshot(all_sessions, Utc::now(), stale_hours)
    }

    /// True if `active_at` is missing or within `max_age_secs` of `now`.
    pub fn is_active_within_secs_at(&self, now: DateTime<Utc>, max_age_secs: i64) -> bool {
        let Some(active) = self.active_utc() else {
            return true;
        };
        now.signed_duration_since(active).num_seconds() <= max_age_secs
    }

    /// True if `active_at` is missing or within `max_age_secs` of right now.
    pub fn is_active_within_secs(&self, max_age_secs: i64) -> bool {
        self.is_active_within_secs_at(Utc::now(), max_age_secs)
    }

    pub fn human_age(&self, now: DateTime<Utc>) -> Option<String> {
        let active = self.active_utc()?;
        let secs = now.signed_duration_since(active).num_seconds().max(0);
        let label = if secs < 60 {
            "now".to_owned()
        } else if secs < 3_600 {
            format!("{}m ago", secs / 60)
        } else if secs < 86_400 {
            format!("{}h ago", secs / 3_600)
        } else {
            format!("{}d ago", secs / 86_400)
        };
        Some(label)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterruptOutcome {
    /// Sent interrupt keystroke(s) to stop an active turn.
    Interrupted,
    /// Session was already idle (no active turn to stop).
    AlreadyIdle,
    /// Session is paused waiting on a human prompt (`needs_you`).
    NeedsUserPrompt(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterruptSendReport {
    pub session: u32,
    pub outcome: InterruptOutcome,
    pub became_idle: bool,
    pub attempts: u32,
    pub cleared_queue: bool,
    pub sent_message: bool,
    /// Where the message ended up, when there was one.
    pub delivery: Option<Delivery>,
    pub commands: Vec<String>,
    pub spoken_summary: String,
}

pub trait PlexaClient: Send + Sync {
    fn list_sessions(&self) -> Result<Vec<PlexaSession>>;
    fn last_message(&self, session: u32, project: Option<&str>) -> Result<Option<String>>;
    fn send_message(&self, session: u32, project: Option<&str>, message: &str) -> Result<()>;

    /// Sends and returns what Plexa said about it. Accepted is not the same as
    /// picked up; see [`crate::delivery`].
    fn send_with_receipt(
        &self,
        session: u32,
        project: Option<&str>,
        message: &str,
    ) -> Result<SendReceipt> {
        self.send_message(session, project, message)?;
        Ok(SendReceipt::unknown())
    }

    /// Whether [`Self::last_turn`] means anything for this client.
    fn reports_turns(&self) -> bool {
        false
    }

    /// The latest turn in the session's history.
    fn last_turn(&self, _session: u32, _project: Option<&str>) -> Result<Option<LastTurn>> {
        Ok(None)
    }

    /// Watches the session for messages it takes, from now on.
    fn watch_prompts(&self, _session: u32) -> Option<PromptWatch> {
        None
    }

    fn interrupt_session(&self, _session: u32, _project: Option<&str>) -> Result<InterruptOutcome> {
        Ok(InterruptOutcome::Interrupted)
    }

    fn cancel_queued_messages(&self, _session: u32, _project: Option<&str>) -> Result<bool> {
        Ok(false)
    }

    fn send_escape_key(&self, _session: u32, _project: Option<&str>) -> Result<()> {
        Ok(())
    }

    /// Reads the live terminal screen tail for `session` (`plexa screen <N> --lines <lines>`).
    fn screen_tail(
        &self,
        _session: u32,
        _project: Option<&str>,
        _lines: usize,
    ) -> Result<Option<String>> {
        Ok(None)
    }

    /// Reads the currently active live `needs_you` prompt for `session` (`plexa answer <N> --json`).
    /// A client that can't tell says [`PendingPrompt::Unknown`], never `None`.
    fn pending_prompt(&self, _session: u32, _project: Option<&str>) -> Result<PendingPrompt> {
        Ok(PendingPrompt::Unknown("this client can't read prompts".into()))
    }

    /// Answers an active `needs_you` prompt (`plexa answer <N> <option>` or `--text <text>`).
    /// One of `option` and `text` is required; there is no default answer.
    fn answer_session(
        &self,
        _session: u32,
        _project: Option<&str>,
        _option: Option<u32>,
        _text: Option<&str>,
    ) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct CliPlexaClient {
    program: String,
}

/// Longest wait for `plexa answer N --json`. Plexa itself waits up to 30 s when
/// no view of the session is open.
const PROMPT_READ_TIMEOUT: Duration = Duration::from_millis(1_500);
/// Longest wait for `plexa send`, which only has to reach Plexa's inbox.
const SEND_TIMEOUT: Duration = Duration::from_secs(20);

impl Default for CliPlexaClient {
    fn default() -> Self {
        Self {
            program: std::env::var("JIMMY_PLEXA_BIN").unwrap_or_else(|_| "plexa".into()),
        }
    }
}

impl CliPlexaClient {
    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
        }
    }

    /// `plexa [-C dir] <args>`
    fn command(&self, project: Option<&str>, args: &[&str]) -> Command {
        let mut cmd = Command::new(&self.program);
        if let Some(dir) = valid_project_dir(project) {
            cmd.args(["-C", dir]);
        }
        cmd.args(args);
        cmd
    }
}

/// Only pass `-C <dir>` to `plexa` when `project` is an actual existing directory
/// path on disk — never pass a short display name like `"oathproof"` which causes
/// `plexa` to reject the command with `"There's no folder oathproof here."`.
fn valid_project_dir(project: Option<&str>) -> Option<&str> {
    project
        .map(str::trim)
        .filter(|s| !s.is_empty() && Path::new(s).is_dir())
}

/// Runs a short-lived read-only `plexa` command with a hard wall-clock timeout
/// while draining stdout/stderr concurrently (preventing 64 KB pipe-buffer
/// deadlocks on large `plexa list --all --json` responses!).
fn run_output_with_timeout(
    cmd: Command,
    timeout: Duration,
    label: &str,
) -> Result<Option<std::process::Output>> {
    run_with_input(cmd, None, timeout, label)
}

/// Same, writing `input` to the command's stdin.
pub(crate) fn run_with_input(
    mut cmd: Command,
    input: Option<&str>,
    timeout: Duration,
    label: &str,
) -> Result<Option<std::process::Output>> {
    use std::io::Read;
    let mut child = cmd
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawn `{label}`"))?;
    if let (Some(mut stdin), Some(input)) = (child.stdin.take(), input) {
        let input = input.to_owned();
        // A command that exits early closes the pipe; its own error says why.
        thread::spawn(move || {
            let _ = stdin.write_all(input.as_bytes());
        });
    }
    let out_pipe = child.stdout.take();
    let err_pipe = child.stderr.take();
    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = out_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = err_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let started = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break Some(st);
        }
        if started.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(10));
    };
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    Ok(status.map(|status| std::process::Output {
        status,
        stdout,
        stderr,
    }))
}

impl PlexaClient for CliPlexaClient {
    fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
        let mut cmd = Command::new(&self.program);
        cmd.args(["list", "--all", "--json"]);
        let Some(output) = run_output_with_timeout(
            cmd,
            Duration::from_secs(4),
            &format!("{} list --all --json", self.program),
        )?
        else {
            bail!("plexa list timed out");
        };
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            bail!("plexa list failed: {}", err.trim());
        }
        let sessions: Vec<PlexaSession> =
            serde_json::from_slice(&output.stdout).context("parse `plexa list --all --json`")?;
        Ok(sessions)
    }

    fn last_message(&self, session: u32, project: Option<&str>) -> Result<Option<String>> {
        let mut cmd = Command::new(&self.program);
        if let Some(dir) = valid_project_dir(project) {
            cmd.args(["-C", dir]);
        }
        cmd.args(["last", &session.to_string(), "--json"]);
        let Some(output) = run_output_with_timeout(
            cmd,
            Duration::from_millis(2_500),
            &format!("{} last {session} --json", self.program),
        )?
        else {
            return Ok(None);
        };
        if !output.status.success() {
            return Ok(None);
        }
        let value: serde_json::Value = match serde_json::from_slice(&output.stdout) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        let answer = value
            .get("turn")
            .and_then(|t| t.get("answer"))
            .and_then(|a| a.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| truncate_head_tail(s, 1_100, 1_800));
        Ok(answer)
    }

    fn send_message(&self, session: u32, project: Option<&str>, message: &str) -> Result<()> {
        self.send_with_receipt(session, project, message).map(|_| ())
    }

    fn send_with_receipt(
        &self,
        session: u32,
        project: Option<&str>,
        message: &str,
    ) -> Result<SendReceipt> {
        let cmd = self.command(project, &["send", &session.to_string(), "-", "--json"]);
        let label = format!("{} send {session} -", self.program);
        let Some(output) = run_with_input(cmd, Some(message), SEND_TIMEOUT, &label)? else {
            bail!("plexa send #{session} timed out, so the message may or may not have gone through");
        };
        if !output.status.success() {
            bail!("plexa send #{session} failed: {}", failure_text(&output));
        }
        Ok(SendReceipt::parse(&String::from_utf8_lossy(&output.stdout)))
    }

    fn reports_turns(&self) -> bool {
        true
    }

    fn last_turn(&self, session: u32, project: Option<&str>) -> Result<Option<LastTurn>> {
        let cmd = self.command(project, &["last", &session.to_string(), "--json"]);
        let label = format!("{} last {session} --json", self.program);
        let Some(output) = run_output_with_timeout(cmd, Duration::from_millis(2_500), &label)?
        else {
            bail!("plexa last #{session} timed out");
        };
        if !output.status.success() {
            return Ok(None);
        }
        let value: serde_json::Value =
            serde_json::from_slice(&output.stdout).context("parse `plexa last --json`")?;
        Ok(LastTurn::from_json(&value["turn"]))
    }

    fn watch_prompts(&self, session: u32) -> Option<PromptWatch> {
        PromptWatch::spawn(&self.program, session)
    }

    fn interrupt_session(&self, session: u32, project: Option<&str>) -> Result<InterruptOutcome> {
        let mut cmd = Command::new(&self.program);
        if let Some(dir) = valid_project_dir(project) {
            cmd.args(["-C", dir]);
        }
        cmd.args(["interrupt", &session.to_string(), "--json"]);
        let Some(output) = run_output_with_timeout(
            cmd,
            Duration::from_secs(4),
            &format!("{} interrupt {session} --json", self.program),
        )?
        else {
            bail!("plexa interrupt #{session} timed out");
        };
        if output.status.success() {
            return Ok(InterruptOutcome::Interrupted);
        }
        let err = String::from_utf8_lossy(&output.stderr);
        let out = String::from_utf8_lossy(&output.stdout);
        let combined = format!("{} {}", err.trim(), out.trim());
        let lower = combined.to_ascii_lowercase();
        if lower.contains("isn't working") || lower.contains("no turn to stop") {
            return Ok(InterruptOutcome::AlreadyIdle);
        }
        if lower.contains("waiting on its person") {
            let detail = extract_parenthetical(&combined).unwrap_or_else(|| "a prompt".into());
            return Ok(InterruptOutcome::NeedsUserPrompt(detail));
        }
        bail!("plexa interrupt #{session} failed: {}", combined.trim());
    }

    fn cancel_queued_messages(&self, session: u32, project: Option<&str>) -> Result<bool> {
        let mut cmd = Command::new(&self.program);
        if let Some(dir) = valid_project_dir(project) {
            cmd.args(["-C", dir]);
        }
        cmd.args(["send", "--cancel", &session.to_string(), "--json"]);
        let Some(output) = run_output_with_timeout(
            cmd,
            Duration::from_secs(3),
            &format!("{} send --cancel {session} --json", self.program),
        )?
        else {
            return Ok(false);
        };
        if !output.status.success() {
            return Ok(false);
        }
        let text = String::from_utf8_lossy(&output.stdout).to_ascii_lowercase();
        Ok(text.contains("cancelled") && !text.contains("cancelled 0 "))
    }

    fn send_escape_key(&self, session: u32, project: Option<&str>) -> Result<()> {
        let mut cmd = Command::new(&self.program);
        if let Some(dir) = valid_project_dir(project) {
            cmd.args(["-C", dir]);
        }
        cmd.args(["keys", &session.to_string(), "Escape", "--json"]);
        let _ = run_output_with_timeout(
            cmd,
            Duration::from_secs(3),
            &format!("{} keys {session} Escape", self.program),
        );
        Ok(())
    }

    fn screen_tail(
        &self,
        session: u32,
        project: Option<&str>,
        lines: usize,
    ) -> Result<Option<String>> {
        let mut cmd = Command::new(&self.program);
        if let Some(dir) = valid_project_dir(project) {
            cmd.args(["-C", dir]);
        }
        cmd.args([
            "screen",
            &session.to_string(),
            "--lines",
            &lines.max(1).to_string(),
        ]);
        let Some(output) = run_output_with_timeout(
            cmd,
            Duration::from_millis(2_500),
            &format!("{} screen {session}", self.program),
        )?
        else {
            return Ok(None);
        };
        if !output.status.success() {
            return Ok(None);
        }
        let raw = String::from_utf8_lossy(&output.stdout);
        let cleaned = clean_screen_tail(&raw, 900);
        Ok((!cleaned.is_empty()).then_some(cleaned))
    }

    fn pending_prompt(&self, session: u32, project: Option<&str>) -> Result<PendingPrompt> {
        let cmd = self.command(project, &["answer", &session.to_string(), "--json"]);
        let label = format!("{} answer {session} --json", self.program);
        let Some(output) = run_output_with_timeout(cmd, PROMPT_READ_TIMEOUT, &label)? else {
            return Ok(PendingPrompt::Unknown("Plexa didn't answer in time".into()));
        };
        Ok(PendingPrompt::parse(
            output.status.success(),
            &String::from_utf8_lossy(&output.stdout),
            &String::from_utf8_lossy(&output.stderr),
        ))
    }

    fn answer_session(
        &self,
        session: u32,
        project: Option<&str>,
        option: Option<u32>,
        text: Option<&str>,
    ) -> Result<()> {
        let number = session.to_string();
        let choice = option.map(|o| o.to_string());
        let args: Vec<&str> = match (text.map(str::trim).filter(|t| !t.is_empty()), &choice) {
            (Some(text), _) => vec!["answer", &number, "--text", text, "--json"],
            (None, Some(choice)) if choice != "0" => vec!["answer", &number, choice, "--json"],
            _ => bail!("no answer was chosen for session {session}"),
        };
        let cmd = self.command(project, &args);
        let label = format!("{} answer {session}", self.program);
        let Some(output) = run_output_with_timeout(cmd, Duration::from_secs(5), &label)? else {
            bail!("plexa answer #{session} timed out");
        };
        if !output.status.success() {
            bail!("plexa answer #{session} failed: {}", failure_text(&output));
        }
        Ok(())
    }
}

/// What a failed command printed, for an error message.
fn failure_text(output: &std::process::Output) -> String {
    let err = String::from_utf8_lossy(&output.stderr);
    let out = String::from_utf8_lossy(&output.stdout);
    match (err.trim(), out.trim()) {
        (err, "") => err.to_owned(),
        ("", out) => out.to_owned(),
        (err, out) => format!("{err} ({out})"),
    }
}

/// Strips ANSI escapes, box-drawing divider lines, and empty padding from a
/// `plexa screen` capture so LLM prompts receive crisp live terminal content.
pub fn clean_screen_tail(raw: &str, max_chars: usize) -> String {
    let stripped = strip_ansi_escapes(raw);
    let mut kept: Vec<String> = Vec::new();
    for line in stripped.lines() {
        let t = line.trim();
        if t.is_empty() || t == ">" {
            continue;
        }
        // Drop pure horizontal rules (`───`, `━━━`, `===`, `---`).
        if t.chars()
            .all(|c| matches!(c, '─' | '━' | '═' | '-' | '_' | ' ' | '│'))
        {
            continue;
        }
        // Drop standard TUI bottom chrome hints.
        let lower = t.to_ascii_lowercase();
        if lower.starts_with("esc to cancel")
            || lower.starts_with("? for shortcuts")
            || lower.starts_with("shift+tab")
        {
            continue;
        }
        kept.push(t.to_owned());
    }
    if kept.len() > 14 {
        kept.drain(..kept.len() - 14);
    }
    let joined = kept.join(" | ");
    truncate_chars(&joined, max_chars)
}

fn strip_ansi_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if matches!(chars.peek(), Some('[')) {
                chars.next();
                for ch in chars.by_ref() {
                    if ('@'..='~').contains(&ch) {
                        break;
                    }
                }
            } else if matches!(chars.peek(), Some(']')) {
                chars.next();
                while let Some(ch) = chars.next() {
                    if ch == '\x07' || (ch == '\x1b' && chars.peek() == Some(&'\\')) {
                        if ch == '\x1b' {
                            chars.next();
                        }
                        break;
                    }
                }
            }
            continue;
        }
        if !c.is_control() || c == '\n' || c == '\t' {
            out.push(c);
        }
    }
    out
}

/// Fetches a live, parallelized dossier (`plexa screen` + `plexa last` + live
/// prompt text for fresh `needs_you`) of the top `max_sessions` currently active
/// or recently active (<30 min) routable Plexa sessions.
///
/// Gives Voice Jimmy real-time visibility into what each active session is
/// doing RIGHT THIS SECOND instead of guessing from stale memory.
pub fn fetch_live_session_dossier<P: PlexaClient + Sync>(
    plexa: &P,
    sessions: &[PlexaSession],
    max_sessions: usize,
) -> String {
    fetch_live_session_dossier_filtered(
        plexa,
        sessions,
        max_sessions,
        crate::operator::DEFAULT_STALE_HOURS,
        &HashSet::new(),
    )
}

/// Filtered version of [`fetch_live_session_dossier`] that respects `stale_hours`,
/// excludes explicitly dismissed non-working sessions, and excludes Plexa
/// restart-boot ghost tabs whose `active_at` was only bumped on server restart.
pub fn fetch_live_session_dossier_filtered<P: PlexaClient + Sync>(
    plexa: &P,
    sessions: &[PlexaSession],
    max_sessions: usize,
    stale_hours: u64,
    dismissed_sessions: &HashSet<u32>,
) -> String {
    if max_sessions == 0 {
        return String::new();
    }
    let now = Utc::now();
    let live_stale_hours = live_window_hours(stale_hours);
    let mut candidates: Vec<&PlexaSession> = sessions
        .iter()
        .filter(|s| {
            if !s.is_routable() {
                return false;
            }
            if !s.is_working() && dismissed_sessions.contains(&s.number) {
                return false;
            }
            if !s.is_fresh_in_snapshot(sessions, now, live_stale_hours) {
                return false;
            }
            s.is_working()
                || s.needs_attention()
                || s.is_active_within_secs_at(now, 30 * 60)
        })
        .collect();
    if candidates.is_empty() {
        return String::new();
    }
    candidates.sort_by(|a, b| {
        b.needs_attention()
            .cmp(&a.needs_attention())
            .then_with(|| b.is_working().cmp(&a.is_working()))
            .then_with(|| b.active_utc().cmp(&a.active_utc()))
            .then_with(|| a.number.cmp(&b.number))
    });
    candidates.truncate(max_sessions);

    struct LiveEntry<'a> {
        session: &'a PlexaSession,
        screen: Option<String>,
        last: Option<String>,
        prompt: Option<String>,
    }

    let results: Vec<LiveEntry<'_>> = thread::scope(|scope| {
        let handles: Vec<_> = candidates
            .into_iter()
            .map(|s| {
                scope.spawn(move || {
                    let proj = {
                        let p = s.project_path();
                        (!p.is_empty()).then_some(p)
                    };
                    let screen = plexa.screen_tail(s.number, proj, 14).ok().flatten();
                    let last = plexa
                        .last_message(s.number, proj)
                        .ok()
                        .flatten()
                        .map(|t| {
                            truncate_head_tail(
                                &t.split_whitespace().collect::<Vec<_>>().join(" "),
                                240,
                                360,
                            )
                        });
                    // Use `asking_text()` directly from `plexa list` (0 ms) + `screen_tail` (15 ms)
                    // rather than `plexa answer`, which can block waiting on Plexa's view subscription
                    // for stale/unmounted `needs_you` tabs.
                    let prompt = if s.needs_attention() {
                        s.asking_text()
                    } else {
                        None
                    };
                    LiveEntry {
                        session: s,
                        screen,
                        last,
                        prompt,
                    }
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    let mut entries = Vec::new();
    for LiveEntry {
        session: s,
        screen,
        last,
        prompt,
    } in results
    {
        if screen.is_none() && last.is_none() && prompt.is_none() {
            continue;
        }
        let age = s.human_age(now).unwrap_or_else(|| "now".into());
        let mut block = format!(
            "- #{} [{}] {} — \"{}\" (active={age})\n",
            s.number,
            s.status,
            s.project_name(),
            s.display_title()
        );
        if let Some(p) = prompt {
            block.push_str(&format!("  LIVE prompt waiting now: {p}\n"));
        }
        if let Some(why) = screen.as_deref().and_then(|sc| stuck_on_screen(s, sc, now)) {
            block.push_str(&format!("  NOT REALLY WORKING: {why}\n"));
        }
        if let Some(sc) = screen {
            block.push_str(&format!("  LIVE screen now: {sc}\n"));
        }
        if let Some(l) = last {
            block.push_str(&format!("  Last reply: {l}\n"));
        }
        entries.push(block);
    }
    if entries.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "LIVE ACTIVE SESSION DOSSIER (fetched RIGHT NOW from Plexa terminals — ALWAYS trust this live state over older conversation memory!):\n",
    );
    for e in entries {
        out.push_str(&e);
    }
    out
}

fn extract_parenthetical(text: &str) -> Option<String> {
    let start = text.find('(')?;
    let rest = &text[start + 1..];
    let end = rest.find(')')?;
    let inner = rest[..end].trim();
    (!inner.is_empty()).then(|| truncate_chars(inner, 60))
}

/// Default timings for live interactive Plexa interrupt + immediate send.
pub const DEFAULT_INTERRUPT_POLL: Duration = Duration::from_millis(250);
pub const DEFAULT_INTERRUPT_WAIT: Duration = Duration::from_millis(3_500);

/// Stops the session's turn (retrying if it doesn't settle right away),
/// optionally clears older queued notes, sends `message`, and waits a few
/// seconds to see whether the session took it. The report says what happened,
/// including when it didn't.
pub fn interrupt_and_send_with_retry<P: PlexaClient + ?Sized>(
    plexa: &P,
    session: u32,
    project_hint: Option<&str>,
    message: Option<&str>,
    replace_queued: bool,
    poll_interval: Duration,
    max_wait: Duration,
) -> Result<InterruptSendReport> {
    interrupt_and_dispatch(
        plexa,
        session,
        project_hint,
        message,
        replace_queued,
        poll_interval,
        max_wait,
    )
    .map(|(report, _)| report)
}

/// Like [`interrupt_and_send_with_retry`], and hands back the message on its way
/// so the caller can keep following it.
pub fn interrupt_and_dispatch<P: PlexaClient + ?Sized>(
    plexa: &P,
    session: u32,
    project_hint: Option<&str>,
    message: Option<&str>,
    replace_queued: bool,
    poll_interval: Duration,
    max_wait: Duration,
) -> Result<(InterruptSendReport, Option<Dispatch>)> {
    let sessions = plexa.list_sessions()?;
    let target = sessions
        .iter()
        .find(|s| s.number == session)
        .ok_or_else(|| anyhow::anyhow!("Session {session} was not found in Plexa."))?;
    if !target.is_routable() {
        bail!("Session {session} is a shell, not an AI agent session.");
    }
    // Always prefer the real directory path from live `plexa list` over a
    // short display project hint like `"oathproof"` (which is not a folder path).
    let target_dir = target.project_path();
    let resolved_project = if !target_dir.is_empty() {
        Some(target_dir.to_owned())
    } else {
        valid_project_dir(project_hint).map(str::to_owned)
    };
    let proj_ref = resolved_project.as_deref();

    let mut commands = Vec::new();
    let cleared_queue = if replace_queued {
        let cleared = plexa
            .cancel_queued_messages(session, proj_ref)
            .unwrap_or(false);
        if cleared {
            commands.push(format!("plexa send --cancel {session}"));
        }
        cleared
    } else {
        false
    };

    let mut attempts = 0u32;
    let mut became_idle;
    let mut outcome;

    if target.needs_attention() {
        outcome = InterruptOutcome::NeedsUserPrompt(
            target
                .asking_text()
                .unwrap_or_else(|| "your input".into()),
        );
        became_idle = false;
    } else if !target.is_working() {
        outcome = InterruptOutcome::AlreadyIdle;
        became_idle = true;
    } else {
        attempts = 1;
        commands.push(format!("plexa interrupt {session}"));
        outcome = plexa.interrupt_session(session, proj_ref)?;
        match outcome {
            InterruptOutcome::AlreadyIdle => {
                became_idle = true;
            }
            InterruptOutcome::NeedsUserPrompt(_) => {
                became_idle = false;
            }
            InterruptOutcome::Interrupted => {
                became_idle = false;
                let started = Instant::now();
                let retry_at = max_wait / 3;
                let esc_at = (max_wait * 2) / 3;
                while started.elapsed() < max_wait {
                    if !poll_interval.is_zero() {
                        thread::sleep(poll_interval);
                    }
                    if let Ok(fresh) = plexa.list_sessions()
                        && let Some(cur) = fresh.iter().find(|s| s.number == session)
                    {
                        if cur.needs_attention() {
                            outcome = InterruptOutcome::NeedsUserPrompt(
                                cur.asking_text().unwrap_or_else(|| "your input".into()),
                            );
                            became_idle = false;
                            break;
                        }
                        if !cur.is_working() {
                            became_idle = true;
                            break;
                        }
                    }
                    let elapsed = started.elapsed();
                    if attempts == 1 && elapsed >= retry_at {
                        attempts = 2;
                        commands.push(format!("plexa interrupt {session} (retry)"));
                        if let Ok(next) = plexa.interrupt_session(session, proj_ref) {
                            match next {
                                InterruptOutcome::AlreadyIdle => {
                                    became_idle = true;
                                    break;
                                }
                                InterruptOutcome::NeedsUserPrompt(ask) => {
                                    outcome = InterruptOutcome::NeedsUserPrompt(ask);
                                    became_idle = false;
                                    break;
                                }
                                InterruptOutcome::Interrupted => {}
                            }
                        }
                    } else if attempts == 2 && elapsed >= esc_at {
                        attempts = 3;
                        commands.push(format!("plexa keys {session} Escape"));
                        let _ = plexa.send_escape_key(session, proj_ref);
                    }
                }
            }
        }
    }

    let mut dispatch = None;
    let mut delivery = None;
    if let Some(body) = message.filter(|m| !m.trim().is_empty()) {
        let mut sent = Dispatch::send(plexa, session, proj_ref, body)?;
        commands.push(format!("plexa send {session} -"));
        delivery = Some(sent.settle(plexa, DEFAULT_PICKUP_WAIT));
        dispatch = Some(sent);
    }

    let report = InterruptSendReport {
        session,
        spoken_summary: describe_interrupt(
            session,
            &outcome,
            became_idle,
            cleared_queue,
            delivery.as_ref(),
        ),
        outcome,
        became_idle,
        attempts,
        cleared_queue,
        sent_message: delivery.is_some(),
        delivery,
        commands,
    };
    Ok((report, dispatch))
}

fn describe_interrupt(
    session: u32,
    outcome: &InterruptOutcome,
    became_idle: bool,
    cleared_queue: bool,
    delivery: Option<&Delivery>,
) -> String {
    let cleared = if cleared_queue {
        " and cleared its older queued notes"
    } else {
        ""
    };
    if let InterruptOutcome::NeedsUserPrompt(ask) = outcome {
        return if delivery.is_some() {
            format!(
                "Session {session} is stopped at a question ({ask}), so it won't see your message until that's answered."
            )
        } else {
            format!(
                "Session {session} isn't working; it's stopped at a question ({ask}). How do you want to answer it?"
            )
        };
    }
    let cleared_too = if cleared_queue {
        ", in place of the older notes"
    } else {
        ""
    };
    let Some(delivery) = delivery else {
        return match (outcome, became_idle) {
            (InterruptOutcome::Interrupted, true) => format!("Stopped session {session}{cleared}."),
            (InterruptOutcome::Interrupted, false) => format!(
                "I told session {session} to stop{cleared}, but it hasn't stopped yet."
            ),
            _ if cleared_queue => {
                format!("Session {session} was already idle. I cleared its queued notes.")
            }
            _ => format!("Session {session} was already idle."),
        };
    };
    match (outcome, became_idle, delivery.state) {
        (InterruptOutcome::Interrupted, true, DeliveryState::PickedUp) => {
            format!("Stopped session {session}{cleared}, and now it's working on your message.")
        }
        (InterruptOutcome::Interrupted, true, _) => {
            format!("Stopped session {session}{cleared}. {}", delivery.spoken(session))
        }
        // A long command can outlast a stop.
        (InterruptOutcome::Interrupted, false, DeliveryState::Queued) => format!(
            "Session {session} hasn't stopped yet, so your message is waiting in its inbox{cleared_too}."
        ),
        (InterruptOutcome::Interrupted, false, DeliveryState::HeardMidTurn) => format!(
            "Session {session} didn't stop, but it has your message and may finish its earlier work first."
        ),
        _ => delivery.spoken(session),
    }
}

/// Compact token-efficient listing of all routable Plexa sessions for the LLM router.
pub fn format_session_index(sessions: &[PlexaSession]) -> String {
    format_filtered_session_index(sessions, Utc::now(), 0).0
}

/// Convenience wrapper around [`format_filtered_session_index`] using `Utc::now()`.
pub fn format_filtered_session_index_now(
    sessions: &[PlexaSession],
    stale_hours: u64,
) -> (String, usize) {
    format_filtered_session_index(sessions, Utc::now(), stale_hours)
}

/// Formats active/fresh routable Plexa sessions sorted by priority (`needs_you`,
/// `working`, then newest `active_at`), returning `(table, hidden_stale_count)`.
pub fn format_filtered_session_index(
    sessions: &[PlexaSession],
    now: DateTime<Utc>,
    stale_hours: u64,
) -> (String, usize) {
    let mut fresh: Vec<&PlexaSession> = Vec::new();
    let mut hidden_stale = 0usize;
    for s in sessions.iter().filter(|s| s.is_routable()) {
        if s.is_fresh_in_snapshot(sessions, now, stale_hours) {
            fresh.push(s);
        } else {
            hidden_stale += 1;
        }
    }
    fresh.sort_by(|a, b| {
        b.needs_attention()
            .cmp(&a.needs_attention())
            .then_with(|| b.is_working().cmp(&a.is_working()))
            .then_with(|| b.active_utc().cmp(&a.active_utc()))
            .then_with(|| a.project_name().cmp(b.project_name()))
            .then_with(|| a.number.cmp(&b.number))
    });
    if fresh.is_empty() {
        return ("(no recently active Plexa agent sessions)".into(), hidden_stale);
    }
    let mut out = String::new();
    for s in fresh {
        let branch = s
            .branch
            .as_deref()
            .filter(|b| !b.is_empty())
            .map(|b| format!(" | branch={b}"))
            .unwrap_or_default();
        let age = s
            .human_age(now)
            .map(|a| format!(" | active={a}"))
            .unwrap_or_default();
        out.push_str(&format!(
            "- #{num} | project={proj} | title={title} | agent={agent} | status={status}{age}{branch}\n",
            num = s.number,
            proj = s.project_name(),
            title = s.display_title(),
            agent = s.agent,
            status = s.status,
        ));
    }
    (out, hidden_stale)
}

/// Formats the message delivered to the target Plexa agent session.
pub fn format_delivery_message(
    note_id: &str,
    title: Option<&str>,
    cleaned: Option<&str>,
    raw_transcript: &str,
) -> String {
    let header = match title.filter(|s| !s.trim().is_empty()) {
        Some(title) => format!("[Voice note via Jimmy · {note_id}] {title}"),
        None => format!("[Voice note via Jimmy · {note_id}]"),
    };
    let body = cleaned
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(raw_transcript.trim());
    if body.eq_ignore_ascii_case(raw_transcript.trim()) {
        format!("{header}\n\n{body}")
    } else {
        format!(
            "{header}\n\n{body}\n\n> Raw transcript: {}",
            raw_transcript.trim()
        )
    }
}

/// Extracts a bounded list of Parakeet hotwords from the wake phrase and active
/// Plexa projects/sessions so project jargon and proper nouns transcribe cleanly.
pub fn extract_hotwords(sessions: &[PlexaSession], wake: &str, extra: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut result = Vec::new();
    let mut push = |phrase: &str| {
        let clean = phrase.trim();
        if clean.len() < 3 || result.len() >= 64 {
            return;
        }
        let key = clean.to_ascii_lowercase();
        if seen.insert(key) {
            result.push(clean.to_owned());
        }
    };

    push(wake);
    for kw in extra {
        push(kw);
    }
    for s in sessions {
        let proj = s.project_name();
        if !proj.is_empty() {
            push(proj);
            let spaced = proj.replace(['_', '-'], " ");
            if spaced != proj {
                push(&spaced);
            }
        }
    }
    for s in sessions {
        for word in s.display_title().split(|c: char| !c.is_alphanumeric() && c != '\'') {
            if is_salient_hotword(word) {
                push(word);
            }
        }
    }
    result
}

fn is_salient_hotword(word: &str) -> bool {
    if word.len() < 4 || word.len() > 32 {
        return false;
    }
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "from", "this", "that", "into", "over", "about", "building",
        "designing", "fixing", "adding", "review", "discussion", "update", "local", "session",
        "sessions", "project", "details", "system", "model", "models", "usage", "high", "rapid",
        "shape", "status", "check", "test", "tests", "plan", "mode", "voice", "assistant",
    ];
    let lower = word.to_ascii_lowercase();
    if STOP.contains(&lower.as_str()) {
        return false;
    }
    // Prefer capitalized proper nouns, acronyms, or alphanumeric technical identifiers (e.g. PoE2, VRAM, Wasm).
    let has_upper = word.chars().any(char::is_uppercase);
    let has_digit = word.chars().any(char::is_numeric);
    has_upper || has_digit
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("...");
    out
}

/// Preserves both the opening summary AND the closing tail (`Still open`,
/// `Weak spots`, `Remaining steps`, `Next I'll...`) when a reply exceeds the
/// budget so Auto-Pilot and Watchdog never miss open bugs at the bottom of a
/// long agent message.
pub(crate) fn truncate_head_tail(text: &str, head_chars: usize, tail_chars: usize) -> String {
    let total = text.chars().count();
    let max_total = head_chars.saturating_add(tail_chars);
    if total <= max_total {
        return text.to_owned();
    }
    let head: String = text.chars().take(head_chars).collect();
    let tail: String = text
        .chars()
        .skip(total.saturating_sub(tail_chars))
        .collect();
    format!("{head}\n...[middle truncated]...\n{tail}")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn sample_session(number: u32, project: &str, title: &str, agent: &str) -> PlexaSession {
        PlexaSession {
            number,
            key: String::new(),
            name: format!("Agy {number}"),
            heading: Some(title.into()),
            title: Some(title.into()),
            agent: agent.into(),
            status: "idle".into(),
            project: Some(project.into()),
            folder: Some(project.into()),
            branch: None,
            started_at: None,
            active_at: Some("2026-12-21T02:00:00Z".into()),
            asking: None,
            unread: false,
            parent: None,
            you: false,
        }
    }

    #[test]
    fn filters_stale_idle_and_stale_needs_you_sessions_while_keeping_fresh_and_working() {
        let now = DateTime::parse_from_rfc3339("2026-12-21T06:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let mut recent = sample_session(76, "/hq/oathproof", "Recent enemies", "agy");
        recent.active_at = Some("2026-12-21T05:30:00Z".into());
        let mut stale_idle = sample_session(10, "/hq/scrumble", "Old idle", "agy");
        stale_idle.active_at = Some("2026-12-15T00:00:00Z".into());
        let mut stale_waiting = sample_session(2, "/hq/venueoutlook", "Waiting prompt", "agy");
        stale_waiting.status = "needs_you".into();
        stale_waiting.active_at = Some("2026-12-10T00:00:00Z".into());
        let mut fresh_waiting = sample_session(54, "/hq/oathproof", "Fresh prompt", "claude");
        fresh_waiting.status = "needs_you".into();
        fresh_waiting.active_at = Some("2026-12-21T05:45:00Z".into());
        let mut working_old_ts = sample_session(56, "/hq/oathproof", "Long build", "agy");
        working_old_ts.status = "working".into();
        working_old_ts.active_at = Some("2026-12-20T00:00:00Z".into());

        let (index, hidden) = format_filtered_session_index(
            &[
                recent,
                stale_idle,
                stale_waiting,
                fresh_waiting,
                working_old_ts,
            ],
            now,
            24,
        );
        assert_eq!(hidden, 2);
        assert!(index.contains("#76"));
        assert!(index.contains("active=30m ago"));
        assert!(index.contains("#54"), "fresh needs_you within window must be shown");
        assert!(index.contains("#56"), "actively working session must always be shown");
        assert!(!index.contains("#2"), "11-day-old needs_you session must be hidden");
        assert!(!index.contains("#10"), "old idle session should be hidden");
    }

    #[test]
    fn detects_plexa_restart_boot_artifact_and_excludes_from_fresh_and_dossier() {
        // Reproduces the exact VenueOutlook #2 incident: Plexa restarted at 22:08:10Z,
        // restoring 4 old sessions whose active_at stayed days earlier, while #2's
        // PTY redraw bumped active_at to 22:08:20Z (+10s) with status=needs_you.
        let now = DateTime::parse_from_rfc3339("2026-12-22T03:15:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let restart = "2026-12-21T22:08:10Z";
        let mut s1 = sample_session(1, "/hq/asset-studio", "Old 1", "agy");
        s1.started_at = Some(restart.into());
        s1.active_at = Some("2026-12-19T22:08:44Z".into());
        let mut s3 = sample_session(3, "/hq/scrumble", "Old 3", "agy");
        s3.started_at = Some(restart.into());
        s3.active_at = Some("2026-12-19T22:08:44Z".into());
        let mut s4 = sample_session(4, "/hq/venueoutlook", "Old 4", "agy");
        s4.started_at = Some(restart.into());
        s4.active_at = Some("2026-12-19T09:26:24Z".into());

        let mut venue2 = sample_session(
            2,
            "/hq/venueoutlook",
            "Brainstorming Unique Project Details",
            "agy",
        );
        venue2.status = "needs_you".into();
        venue2.asking = Some(serde_json::json!("Approve plan"));
        venue2.started_at = Some("2026-12-21T22:08:10.627Z".into());
        venue2.active_at = Some("2026-12-21T22:08:20.184Z".into());

        // Real session that actually ran AFTER the restart:
        let mut real_active = sample_session(49, "/hq/oathproof", "Enemies", "agy");
        real_active.status = "idle".into();
        real_active.started_at = Some("2026-12-21T22:08:14Z".into());
        real_active.active_at = Some("2026-12-22T03:10:00Z".into());

        // Brand-new session started 20s ago that quickly hit needs_you (NOT a restart ghost!):
        let mut brand_new = sample_session(59, "/hq/jimmy", "New task", "claude");
        brand_new.status = "needs_you".into();
        brand_new.asking = Some(serde_json::json!("Allow Bash?"));
        brand_new.started_at = Some("2026-12-22T03:14:30Z".into());
        brand_new.active_at = Some("2026-12-22T03:14:40Z".into());

        let all = vec![s1, s3, s4, venue2.clone(), real_active.clone(), brand_new.clone()];
        assert!(venue2.is_restart_boot_artifact(&all));
        assert!(!real_active.is_restart_boot_artifact(&all));
        assert!(!brand_new.is_restart_boot_artifact(&all));

        // Even with a 24h stale window, VenueOutlook #2 is filtered out!
        let (index_24h, hidden_24h) = format_filtered_session_index(&all, now, 24);
        assert!(!index_24h.contains("#2"), "restart ghost #2 must be hidden even at 24h: {index_24h}");
        assert!(index_24h.contains("#49"));
        assert!(index_24h.contains("#59"));
        assert_eq!(hidden_24h, 4);
    }

    #[test]
    fn filters_shells_and_extracts_project_hotwords() {
        let sessions = vec![
            sample_session(
                76,
                "/hq/projects/dev/games/oathproof",
                "Designing Vermintide-Style Enemies",
                "agy",
            ),
            sample_session(
                17,
                "/hq/projects/dsh-workspace/_inbox/venueoutlook",
                "bash",
                "shell",
            ),
            sample_session(
                55,
                "/hq/projects/dev/POE2_Build_Engine",
                "PoE2 Trade Crafting Profit Strategy",
                "agy",
            ),
        ];
        let index = format_session_index(&sessions);
        assert!(index.contains("#76"));
        assert!(index.contains("#55"));
        assert!(!index.contains("#17"), "shell sessions must not be routable");

        let hotwords = extract_hotwords(&sessions, "hey jimmy", &["Austin's Elite".into()]);
        assert!(hotwords.iter().any(|w| w.eq_ignore_ascii_case("hey jimmy")));
        assert!(hotwords.iter().any(|w| w == "oathproof"));
        assert!(hotwords.iter().any(|w| w == "POE2 Build Engine"));
        assert!(hotwords.iter().any(|w| w == "Vermintide"));
        assert!(hotwords.iter().any(|w| w == "Austin's Elite"));
    }

    #[test]
    fn interrupt_and_send_clears_queue_retries_until_idle_and_handles_prompts_and_idle() {
        use std::sync::{Arc, Mutex};

        struct FakeInterruptPlexa {
            statuses: Mutex<Vec<&'static str>>,
            asking: Mutex<Option<&'static str>>,
            interrupts: Mutex<u32>,
            cancels: Mutex<u32>,
            sent: Mutex<Vec<String>>,
            has_queued: bool,
        }

        impl PlexaClient for FakeInterruptPlexa {
            fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
                let mut q = self.statuses.lock().unwrap();
                let st = if q.len() > 1 { q.remove(0) } else { q[0] };
                let mut s = sample_session(50, "/hq/oathproof", "Direct3D", "agy");
                s.status = st.into();
                s.asking = self.asking.lock().unwrap().map(|a| serde_json::json!(a));
                Ok(vec![s])
            }
            fn last_message(&self, _: u32, _: Option<&str>) -> Result<Option<String>> {
                Ok(None)
            }
            fn send_message(&self, _: u32, _: Option<&str>, msg: &str) -> Result<()> {
                self.sent.lock().unwrap().push(msg.to_owned());
                Ok(())
            }
            fn interrupt_session(&self, _: u32, _: Option<&str>) -> Result<InterruptOutcome> {
                *self.interrupts.lock().unwrap() += 1;
                Ok(InterruptOutcome::Interrupted)
            }
            fn cancel_queued_messages(&self, _: u32, _: Option<&str>) -> Result<bool> {
                *self.cancels.lock().unwrap() += 1;
                Ok(self.has_queued)
            }
        }

        // 1. Working -> clears stale queued notes -> interrupts -> polls to idle -> sends immediately!
        let working = Arc::new(FakeInterruptPlexa {
            statuses: Mutex::new(vec!["working", "working", "idle"]),
            asking: Mutex::new(None),
            interrupts: Mutex::new(0),
            cancels: Mutex::new(0),
            sent: Mutex::new(vec![]),
            has_queued: true,
        });
        let rep = interrupt_and_send_with_retry(
            &*working,
            50,
            None,
            Some("URGENT bundled decimation update"),
            true,
            Duration::from_millis(5),
            Duration::from_millis(200),
        )
        .unwrap();
        assert_eq!(rep.outcome, InterruptOutcome::Interrupted);
        assert!(rep.became_idle);
        assert!(rep.cleared_queue);
        assert!(rep.sent_message);
        assert_eq!(*working.cancels.lock().unwrap(), 1);
        assert_eq!(working.sent.lock().unwrap().len(), 1);
        assert!(rep.spoken_summary.contains("Stopped session 50"));
        // Nothing showed the message being picked up, so it isn't claimed.
        assert!(!rep.spoken_summary.contains("working on"), "{}", rep.spoken_summary);

        // 2. Already idle -> zero error, delivers immediately!
        let idle = FakeInterruptPlexa {
            statuses: Mutex::new(vec!["idle"]),
            asking: Mutex::new(None),
            interrupts: Mutex::new(0),
            cancels: Mutex::new(0),
            sent: Mutex::new(vec![]),
            has_queued: false,
        };
        let rep_idle = interrupt_and_send_with_retry(
            &idle,
            50,
            None,
            Some("Do X now"),
            true,
            Duration::from_millis(5),
            Duration::from_millis(100),
        )
        .unwrap();
        assert_eq!(rep_idle.outcome, InterruptOutcome::AlreadyIdle);
        assert_eq!(*idle.interrupts.lock().unwrap(), 0);
        assert!(rep_idle.sent_message);

        // 3. Paused on a Continue / needs_you prompt -> reports the exact blocking prompt!
        let prompt = FakeInterruptPlexa {
            statuses: Mutex::new(vec!["needs_you"]),
            asking: Mutex::new(Some("Continue?")),
            interrupts: Mutex::new(0),
            cancels: Mutex::new(0),
            sent: Mutex::new(vec![]),
            has_queued: false,
        };
        let rep_prompt = interrupt_and_send_with_retry(
            &prompt,
            50,
            None,
            Some("Urgent fix"),
            false,
            Duration::from_millis(5),
            Duration::from_millis(100),
        )
        .unwrap();
        assert_eq!(
            rep_prompt.outcome,
            InterruptOutcome::NeedsUserPrompt("Continue?".into())
        );
        assert!(rep_prompt.sent_message);
        assert!(rep_prompt.spoken_summary.contains("Continue?"));

        // 4. Short display project name ("oathproof") must NEVER override real directory path!
        assert!(valid_project_dir(Some("oathproof")).is_none());
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(
            valid_project_dir(Some(tmp.path().to_str().unwrap())),
            tmp.path().to_str()
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_output_with_timeout_drains_large_stdout_without_pipe_deadlock() {
        // Write 200 KB (> 64 KB Linux pipe buffer) and verify it finishes immediately.
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "head -c 200000 /dev/zero | tr '\\0' 'x'"]);
        let out = run_output_with_timeout(cmd, Duration::from_secs(3), "large stdout")
            .unwrap()
            .expect("must not deadlock or time out");
        assert!(out.status.success());
        assert_eq!(out.stdout.len(), 200_000);

        // Hanging process is killed cleanly at timeout.
        let mut slow = Command::new("sleep");
        slow.arg("5");
        let timed_out =
            run_output_with_timeout(slow, Duration::from_millis(80), "slow cmd").unwrap();
        assert!(timed_out.is_none());
    }

    /// A `plexa` in `dir` that answers from the files beside it.
    #[cfg(unix)]
    pub(crate) fn fake_plexa(dir: &Path, files: &[(&str, &str)]) -> CliPlexaClient {
        let link = dir.join("plexa");
        if !link.exists() {
            let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fake-plexa.sh");
            std::os::unix::fs::symlink(script, &link).unwrap();
        }
        for (name, content) in files {
            std::fs::write(dir.join(name), content).unwrap();
        }
        CliPlexaClient::new(link.to_str().unwrap())
    }

    #[test]
    fn a_stop_that_did_not_work_is_not_called_one() {
        let describe = |became_idle, state| {
            let delivery = Delivery {
                state,
                receipt: SendReceipt::unknown(),
                reason: None,
            };
            describe_interrupt(56, &InterruptOutcome::Interrupted, became_idle, false, Some(&delivery))
        };
        for (became_idle, state, said) in [
            (true, DeliveryState::PickedUp, "Stopped session 56, and now it's working on your message."),
            (false, DeliveryState::PickedUp, "Session 56 is working on it."),
            (false, DeliveryState::Queued, "Session 56 hasn't stopped yet, so your message is waiting in its inbox."),
            (
                false,
                DeliveryState::HeardMidTurn,
                "Session 56 didn't stop, but it has your message and may finish its earlier work first.",
            ),
        ] {
            assert_eq!(describe(became_idle, state), said);
        }
    }

    #[cfg(unix)]
    #[test]
    fn cli_send_confirms_the_pickup_from_plexas_events() {
        let dir = tempfile::tempdir().unwrap();
        let receipt = r#"{"session":54,"message":"Queued for Agy 54: it's working, and gets your message at its next step."}"#;
        let plexa = fake_plexa(
            dir.path(),
            &[
                ("send.out", receipt),
                ("last.out", r#"{"session":{"number":54},"turn":{"id":"step-1","state":"working","prompt":"Older request","answer":null,"started_at":"2026-01-01T00:00:00Z"},"working":true}"#),
                ("events.out", "{\"type\":\"session.state\",\"session\":{\"number\":54}}\n"),
                ("prompted.out", "{\"type\":\"session.prompted\",\"text\":\"[Voice note via Jimmy]\\nMake the lane brighter\",\"from\":\"session\"}\n"),
            ],
        );
        let mut sent =
            Dispatch::send(&plexa, 54, None, "[Voice note via Jimmy]\nMake the lane brighter").unwrap();
        assert!(sent.settle(&plexa, Duration::from_secs(5)).is_picked_up());
        let calls = std::fs::read_to_string(dir.path().join("calls.log")).unwrap();
        assert!(calls.contains("--type session.prompted,session.finished"), "{calls}");
        let turn = plexa.last_turn(54, None).unwrap().unwrap();
        assert_eq!(turn.stamp().as_deref(), Some("2026-01-01T00:00:00Z"));

        // The same send with nothing taking it stays "queued".
        let quiet = tempfile::tempdir().unwrap();
        let plexa = fake_plexa(quiet.path(), &[("send.out", receipt), ("events.out", "{}\n")]);
        let mut sent = Dispatch::send(&plexa, 54, None, "[Voice note via Jimmy]\nMake it brighter").unwrap();
        assert_eq!(
            sent.settle(&plexa, Duration::from_millis(300)).state,
            DeliveryState::Queued
        );
    }

    #[cfg(unix)]
    #[test]
    fn cli_prompt_timeouts_are_unknown_and_answers_have_no_default() {
        let dir = tempfile::tempdir().unwrap();
        let plexa = fake_plexa(dir.path(), &[("answer.sleep", "3")]);
        assert!(matches!(plexa.pending_prompt(7, None).unwrap(), PendingPrompt::Unknown(_)));

        std::fs::remove_file(dir.path().join("answer.sleep")).unwrap();
        fake_plexa(
            dir.path(),
            &[
                ("answer.err", r#"{"error":{"code":"impossible","message":"This session isn't asking for input."}}"#),
                ("answer.code", "5"),
            ],
        );
        assert!(plexa.pending_prompt(7, None).unwrap().is_none());

        assert!(plexa.answer_session(7, None, None, None).is_err());
        assert!(plexa.answer_session(7, None, Some(0), Some("  ")).is_err());
        plexa.answer_session(7, None, Some(2), None).unwrap();
        let calls = std::fs::read_to_string(dir.path().join("calls.log")).unwrap();
        assert!(calls.contains("answer 7 2 --json"), "{calls}");
        assert!(!calls.contains("answer 7 1"), "{calls}");
    }
}
