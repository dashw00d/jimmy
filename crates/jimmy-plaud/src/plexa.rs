//! Plexa CLI adapter for discovering live agent sessions, reading recent
//! context, delivering voice notes, and deriving Parakeet hotwords.
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlexaSession {
    pub number: u32,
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

impl PlexaSession {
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

    pub fn active_utc(&self) -> Option<DateTime<Utc>> {
        self.active_at
            .as_deref()
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc))
    }

    /// True if this session is actively working, waiting on Ryan, or had activity
    /// within `stale_hours` (0 means never treat any open session as stale).
    pub fn is_fresh(&self, now: DateTime<Utc>, stale_hours: u64) -> bool {
        if stale_hours == 0 || self.is_working() || self.needs_attention() {
            return true;
        }
        let Some(active) = self.active_utc() else {
            return true;
        };
        now.signed_duration_since(active) <= ChronoDuration::hours(stale_hours as i64)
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

pub trait PlexaClient: Send + Sync {
    fn list_sessions(&self) -> Result<Vec<PlexaSession>>;
    fn last_message(&self, session: u32, project: Option<&str>) -> Result<Option<String>>;
    fn send_message(&self, session: u32, project: Option<&str>, message: &str) -> Result<()>;
}

#[derive(Clone, Debug)]
pub struct CliPlexaClient {
    program: String,
}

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
}

impl PlexaClient for CliPlexaClient {
    fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
        let output = Command::new(&self.program)
            .args(["list", "--all", "--json"])
            .stdin(Stdio::null())
            .output()
            .with_context(|| format!("run `{} list --all --json`", self.program))?;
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
        if let Some(dir) = project.filter(|s| !s.is_empty()) {
            cmd.args(["-C", dir]);
        }
        cmd.args(["last", &session.to_string(), "--json"])
            .stdin(Stdio::null());
        let output = cmd
            .output()
            .with_context(|| format!("run `{} last {session} --json`", self.program))?;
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
            .map(|s| truncate_chars(s, 700));
        Ok(answer)
    }

    fn send_message(&self, session: u32, project: Option<&str>, message: &str) -> Result<()> {
        let mut cmd = Command::new(&self.program);
        if let Some(dir) = project.filter(|s| !s.is_empty()) {
            cmd.args(["-C", dir]);
        }
        let mut child = cmd
            .args(["send", &session.to_string(), "-", "--json"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("spawn `{} send {session} -`", self.program))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(message.as_bytes())?;
        }
        let output = child.wait_with_output()?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            let out = String::from_utf8_lossy(&output.stdout);
            bail!(
                "plexa send #{session} failed: {}{}",
                err.trim(),
                if out.trim().is_empty() {
                    String::new()
                } else {
                    format!(" ({})", out.trim())
                }
            );
        }
        Ok(())
    }
}

/// Compact token-efficient listing of all routable Plexa sessions for the LLM router.
pub fn format_session_index(sessions: &[PlexaSession]) -> String {
    format_filtered_session_index(sessions, Utc::now(), 0).0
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
        if s.is_fresh(now, stale_hours) {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_session(number: u32, project: &str, title: &str, agent: &str) -> PlexaSession {
        PlexaSession {
            number,
            name: format!("Agy {number}"),
            heading: Some(title.into()),
            title: Some(title.into()),
            agent: agent.into(),
            status: "idle".into(),
            project: Some(project.into()),
            folder: Some(project.into()),
            branch: None,
            active_at: Some("2026-12-21T02:00:00Z".into()),
            asking: None,
            unread: false,
            parent: None,
            you: false,
        }
    }

    #[test]
    fn filters_stale_idle_sessions_while_keeping_working_and_needs_you() {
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

        let (index, hidden) =
            format_filtered_session_index(&[recent, stale_idle, stale_waiting], now, 24);
        assert_eq!(hidden, 1);
        assert!(index.contains("#76"));
        assert!(index.contains("active=30m ago"));
        assert!(index.contains("#2"), "needs_you must never be hidden");
        assert!(!index.contains("#10"), "old idle session should be hidden");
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
}
