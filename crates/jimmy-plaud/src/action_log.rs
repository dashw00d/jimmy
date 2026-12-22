//! Persistent JSONL action and instruction log for Jimmy (`action-log.jsonl`).
//!
//! Tracks every voice instruction, dispatched Plexa command, failure,
//! cancellation, and proactive update delivery so Ryan can ask Jimmy at any
//! time ("did you send that?", "what were the last five things sent out?",
//! "did anything get cancelled?") and resend missed items immediately.
use crate::store::{self, StoreLock};
use anyhow::{Context, Result};
use chrono::{DateTime, Local, Utc};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const ACTION_LOG_FILENAME: &str = "action-log.jsonl";
const MAX_ACTION_LOG_ENTRIES: usize = 500;
static EVENT_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    UserRequest,
    ProactiveUpdate,
}

impl ActionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserRequest => "user_request",
            Self::ProactiveUpdate => "proactive_update",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionStatus {
    Pending,
    Queued,
    Running,
    /// Held until the user approves it (see [`crate::approvals`]).
    AwaitingApproval,
    /// The session was seen taking the message.
    Sent,
    Answered,
    Delivered,
    Interrupted,
    Cancelled,
    Failed,
    DryRun,
    /// An update that was not told to the user. The reply says why.
    Skipped,
}

impl ActionStatus {
    /// Some process still has to finish it.
    const fn is_in_flight(self) -> bool {
        matches!(self, Self::Pending | Self::Queued | Self::Running)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Queued => "queued",
            Self::Running => "running",
            Self::AwaitingApproval => "awaiting_approval",
            Self::Sent => "sent",
            Self::Answered => "answered",
            Self::Delivered => "delivered",
            Self::Interrupted => "interrupted",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::DryRun => "dry_run",
            Self::Skipped => "skipped",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Pending => "PENDING",
            Self::Queued => "QUEUED",
            Self::Running => "RUNNING",
            Self::AwaitingApproval => "AWAITING_APPROVAL",
            Self::Sent => "SENT",
            Self::Answered => "ANSWERED",
            Self::Delivered => "DELIVERED",
            Self::Interrupted => "INTERRUPTED",
            Self::Cancelled => "CANCELLED",
            Self::Failed => "FAILED",
            Self::DryRun => "DRY_RUN",
            Self::Skipped => "SKIPPED",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionLogEntry {
    pub id: String,
    pub timestamp: String,
    pub kind: ActionKind,
    pub status: ActionStatus,
    #[serde(default)]
    pub target_sessions: Vec<u32>,
    /// Plexa's permanent keys for those sessions, where known.
    #[serde(default)]
    pub target_keys: Vec<String>,
    /// The process working on it, while it is in flight.
    #[serde(default)]
    pub owner_pid: Option<u32>,
    #[serde(default)]
    pub project: Option<String>,
    pub request: String,
    #[serde(default)]
    pub commands: Vec<String>,
    #[serde(default)]
    pub reply: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub note_id: Option<String>,
}

impl ActionLogEntry {
    pub fn new_id(prefix: &str) -> String {
        let now = Local::now();
        let seq = EVENT_SEQ.fetch_add(1, Ordering::Relaxed) % 10_000;
        let pid = std::process::id() % 10_000;
        format!("{prefix}-{}-{pid:04}-{seq:04}", now.format("%Y%m%d-%H%M%S"))
    }

    pub fn new_user_request(note_id: &str, transcript: &str) -> Self {
        Self {
            id: note_id.to_owned(),
            timestamp: Local::now().to_rfc3339(),
            kind: ActionKind::UserRequest,
            status: ActionStatus::Pending,
            target_sessions: Vec::new(),
            target_keys: Vec::new(),
            owner_pid: None,
            project: None,
            request: transcript.trim().to_owned(),
            commands: Vec::new(),
            reply: None,
            error: None,
            note_id: Some(note_id.to_owned()),
        }
    }

    pub fn new_proactive_update(
        id: String,
        session_number: u32,
        project: String,
        event_desc: String,
        summary: Option<String>,
        status: ActionStatus,
    ) -> Self {
        Self {
            id,
            timestamp: Local::now().to_rfc3339(),
            kind: ActionKind::ProactiveUpdate,
            status,
            target_sessions: vec![session_number],
            target_keys: Vec::new(),
            owner_pid: None,
            project: Some(project),
            request: event_desc,
            commands: Vec::new(),
            reply: summary,
            error: None,
            note_id: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ActionLog {
    path: PathBuf,
}

impl ActionLog {
    pub fn for_vault(vault_root: &Path) -> Self {
        Self {
            path: vault_root.join(ACTION_LOG_FILENAME),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Inserts a new entry or updates an existing entry with the same `id` in place.
    pub fn upsert(&self, mut entry: ActionLogEntry) -> Result<()> {
        entry.owner_pid = entry.status.is_in_flight().then(std::process::id);
        self.update(|entries| {
            if let Some(existing) = entries.iter_mut().find(|e| e.id == entry.id) {
                *existing = entry;
            } else {
                entries.push(entry);
            }
            true
        })
    }

    /// Closes entries left in flight by a Jimmy that is no longer running, which
    /// would otherwise show as running forever. Returns how many there were.
    pub fn recover_orphans(&self) -> Result<usize> {
        let now = Utc::now();
        let mut count = 0;
        self.update(|entries| {
            for e in entries.iter_mut().filter(|e| e.status.is_in_flight()) {
                let orphaned = match e.owner_pid {
                    Some(pid) => pid != std::process::id() && !process_is_alive(pid),
                    // Written before owners were recorded.
                    None => DateTime::parse_from_rfc3339(&e.timestamp).is_ok_and(|t| {
                        now.signed_duration_since(t.with_timezone(&Utc)).num_minutes() >= 30
                    }),
                };
                if !orphaned {
                    continue;
                }
                e.owner_pid = None;
                e.status = ActionStatus::Failed;
                e.error = Some(
                    if e.commands.iter().any(|c| c.contains("plexa send")) {
                        "Jimmy stopped before seeing whether this message was picked up"
                    } else {
                        "Jimmy stopped before finishing this"
                    }
                    .into(),
                );
                count += 1;
            }
            count > 0
        })?;
        Ok(count)
    }

    fn update(&self, change: impl FnOnce(&mut Vec<ActionLogEntry>) -> bool) -> Result<()> {
        let _lock = StoreLock::acquire(&self.path)?;
        let (mut entries, unreadable) = self.read_lines()?;
        if unreadable > 0 {
            // They are dropped by the rewrite below, so keep the original.
            store::backup_once(&self.path, "unreadable-lines")?;
        }
        if !change(&mut entries) {
            return Ok(());
        }
        if entries.len() > MAX_ACTION_LOG_ENTRIES {
            let excess = entries.len() - MAX_ACTION_LOG_ENTRIES;
            entries.drain(..excess);
        }
        let mut buf = Vec::new();
        for item in &entries {
            serde_json::to_writer(&mut buf, item)?;
            buf.push(b'\n');
        }
        store::write_atomic(&self.path, &buf)
    }

    /// Lists entries newest-first, with optional status/kind filters and limit.
    pub fn list(
        &self,
        status: Option<ActionStatus>,
        kind: Option<ActionKind>,
        limit: usize,
    ) -> Result<Vec<ActionLogEntry>> {
        let mut entries = self.load_chronological()?;
        entries.reverse();
        if let Some(status) = status {
            entries.retain(|e| e.status == status);
        }
        if let Some(kind) = kind {
            entries.retain(|e| e.kind == kind);
        }
        if limit > 0 && entries.len() > limit {
            entries.truncate(limit);
        }
        Ok(entries)
    }

    /// Formats recent action-log entries into a compact table injected into the
    /// operator's per-turn prompt so Jimmy can answer "did you send that?" or
    /// "what were the last five things sent out?" accurately without dragging
    /// hours-old stale noise into current context.
    pub fn format_recent_for_prompt(&self, limit: usize) -> String {
        self.format_recent_within_for_prompt(limit, 90)
    }

    /// Like [`Self::format_recent_for_prompt`], filtering to entries within
    /// `max_age_mins` (older entries stay on disk for `jimmy notes log`).
    pub fn format_recent_within_for_prompt(&self, limit: usize, max_age_mins: i64) -> String {
        let now = Utc::now();
        let mut entries = self.list(None, None, 0).unwrap_or_default();
        // What was left unsaid is for the log, not for the conversation.
        entries.retain(|e| e.status != ActionStatus::Skipped);
        if max_age_mins > 0 {
            let cutoff_secs = max_age_mins * 60;
            entries.retain(|e| {
                DateTime::parse_from_rfc3339(&e.timestamp)
                    .ok()
                    .is_none_or(|dt| {
                        now.signed_duration_since(dt.with_timezone(&Utc))
                            .num_seconds()
                            <= cutoff_secs
                    })
            });
        }
        if limit > 0 && entries.len() > limit {
            entries.truncate(limit);
        }
        if entries.is_empty() {
            return format!(
                "Recent Jimmy action log (last {max_age_mins}m; full history on disk at {}): (none)\n",
                self.path.display()
            );
        }
        let mut out = format!(
            "Recent Jimmy action log (last {max_age_mins}m, newest first; older history at {}, queryable via `jimmy notes log`):\n",
            self.path.display()
        );
        for e in &entries {
            let hhmmss = extract_hms(&e.timestamp);
            let sessions = if e.target_sessions.is_empty() {
                String::new()
            } else {
                let nums: Vec<String> = e.target_sessions.iter().map(|n| format!("#{n}")).collect();
                format!(" -> {}", nums.join(","))
            };
            let kind_tag = match e.kind {
                ActionKind::UserRequest => "",
                ActionKind::ProactiveUpdate => " update",
            };
            let mut line = format!("  - [{hhmmss}] [{}{kind_tag}{sessions}]", e.status.label());
            if let Some(note_id) = &e.note_id {
                line.push_str(&format!(" note={note_id}"));
            }
            if let Some(proj) = &e.project {
                line.push_str(&format!(" project={proj}"));
            }
            line.push_str(&format!(" | req=\"{}\"", compact_text(&e.request, 95)));
            if !e.commands.is_empty() {
                let cmds: Vec<String> = e
                    .commands
                    .iter()
                    .take(3)
                    .map(|c| compact_text(c, 55))
                    .collect();
                line.push_str(&format!(" | cmds=[{}]", cmds.join("; ")));
            }
            if let Some(reply) = &e.reply
                && !reply.trim().is_empty()
            {
                line.push_str(&format!(" | reply=\"{}\"", compact_text(reply, 95)));
            }
            if let Some(err) = &e.error
                && !err.trim().is_empty()
            {
                line.push_str(&format!(" | err=\"{}\"", compact_text(err, 70)));
            }
            line.push('\n');
            out.push_str(&line);
        }
        out
    }

    fn load_chronological(&self) -> Result<Vec<ActionLogEntry>> {
        self.read_lines().map(|(entries, _)| entries)
    }

    /// The readable entries, and how many lines weren't.
    fn read_lines(&self) -> Result<(Vec<ActionLogEntry>, usize)> {
        if !self.path.is_file() {
            return Ok((Vec::new(), 0));
        }
        let raw = fs::read_to_string(&self.path)
            .with_context(|| format!("read action log {}", self.path.display()))?;
        let mut entries = Vec::new();
        let mut unreadable = 0;
        for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
            match serde_json::from_str(line) {
                Ok(entry) => entries.push(entry),
                Err(_) => unreadable += 1,
            }
        }
        Ok((entries, unreadable))
    }
}

/// Only Linux can be asked cheaply; elsewhere an owner counts as alive.
fn process_is_alive(pid: u32) -> bool {
    !cfg!(target_os = "linux") || Path::new(&format!("/proc/{pid}")).exists()
}

fn extract_hms(ts: &str) -> &str {
    ts.split('T')
        .nth(1)
        .and_then(|rest| rest.get(0..8))
        .unwrap_or(ts)
}

fn compact_text(text: &str, max_chars: usize) -> String {
    let one_line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let clean = one_line.replace('"', "'");
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let mut s: String = clean.chars().take(max_chars).collect();
        s.push_str("...");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_log_tracks_status_lifecycle_filters_and_formats_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let log = ActionLog::for_vault(dir.path());

        let mut e1 = ActionLogEntry::new_user_request("note-001", "Tell session 80 to add a log");
        log.upsert(e1.clone()).unwrap();
        assert_eq!(log.list(Some(ActionStatus::Pending), None, 10).unwrap().len(), 1);

        e1.status = ActionStatus::Sent;
        e1.target_sessions = vec![80];
        e1.commands = vec!["run_command: plexa send 80 - <<'EOF'".into()];
        e1.reply = Some("Sent that to Jimmy session 80.".into());
        log.upsert(e1).unwrap();

        let mut e2 = ActionLogEntry::new_user_request("note-002", "Build weapon balance matrix");
        e2.status = ActionStatus::Cancelled;
        e2.error = Some("cancelled".into());
        log.upsert(e2).unwrap();

        let mut u1 = ActionLogEntry::new_proactive_update(
            "upd-82-1".into(),
            82,
            "oathproof".into(),
            "session.finished".into(),
            Some("Oathproof 82 finished.".into()),
            ActionStatus::Interrupted,
        );
        log.upsert(u1.clone()).unwrap();
        u1.status = ActionStatus::Delivered;
        log.upsert(u1).unwrap();

        let all = log.list(None, None, 10).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].id, "upd-82-1");
        assert_eq!(all[0].status, ActionStatus::Delivered);
        assert_eq!(all[1].id, "note-002");
        assert_eq!(all[1].status, ActionStatus::Cancelled);
        assert_eq!(all[2].id, "note-001");
        assert_eq!(all[2].status, ActionStatus::Sent);

        let sent = log.list(Some(ActionStatus::Sent), None, 5).unwrap();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].target_sessions, vec![80]);

        let prompt = log.format_recent_for_prompt(5);
        assert!(prompt.contains("[SENT -> #80]"));
        assert!(prompt.contains("[CANCELLED]"));
        assert!(prompt.contains("[DELIVERED update -> #82]"));
        assert!(prompt.contains("note=note-002"));
    }

    #[test]
    fn writers_in_two_threads_keep_each_others_entries() {
        let dir = tempfile::tempdir().unwrap();
        std::thread::scope(|scope| {
            for t in 0..4 {
                let log = ActionLog::for_vault(dir.path());
                scope.spawn(move || {
                    for i in 0..5 {
                        log.upsert(ActionLogEntry::new_user_request(&format!("{t}-{i}"), "x"))
                            .unwrap();
                    }
                });
            }
        });
        let log = ActionLog::for_vault(dir.path());
        assert_eq!(log.list(None, None, 0).unwrap().len(), 20);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rows_left_running_by_a_dead_jimmy_are_closed() {
        let dir = tempfile::tempdir().unwrap();
        let log = ActionLog::for_vault(dir.path());
        let mut mine = ActionLogEntry::new_user_request("mine", "still going");
        mine.status = ActionStatus::Running;
        log.upsert(mine).unwrap();
        // One from a process that is gone, one from before owners were recorded.
        let path = log.path().to_path_buf();
        let mut raw = fs::read_to_string(&path).unwrap();
        for (id, pid, at) in [
            ("dead", "4194999", Utc::now()),
            ("old", "null", Utc::now() - chrono::Duration::hours(8)),
        ] {
            raw.push_str(&format!(
                r#"{{"id":"{id}","timestamp":"{}","kind":"user_request","status":"running","request":"x","owner_pid":{pid}}}"#,
                at.to_rfc3339()
            ));
            raw.push('\n');
        }
        fs::write(&path, raw).unwrap();
        assert_eq!(log.recover_orphans().unwrap(), 2);
        let running = log.list(Some(ActionStatus::Running), None, 0).unwrap();
        assert_eq!(running.len(), 1);
        assert_eq!(running[0].id, "mine");
        let failed = log.list(Some(ActionStatus::Failed), None, 0).unwrap();
        assert!(failed.iter().all(|e| e.error.as_deref().unwrap().contains("Jimmy stopped")));
    }
}
