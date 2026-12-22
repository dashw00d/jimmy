//! Persistent tracker for unresolved AI agent items waiting on Ryan's go-ahead,
//! approval, or input (`unresolved.json`).
//!
//! Ensures approvals and pending go-aheads (like a session that finished an audit
//! and paused waiting for permission to modify files) are never lost across
//! interruptions, busy exchanges, or service restarts. Items remain `Open` and
//! are proactively surfaced during quiet gaps between updates until Ryan acts on
//! them (or the session resumes working / closes) or explicitly dismisses them.

use crate::plexa::PlexaSession;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const UNRESOLVED_FILENAME: &str = "unresolved.json";
const MAX_HISTORY_ITEMS: usize = 200;
/// Auto-expire non-`needs_you` Open unresolved items older than 2 hours so
/// stale go-ahead reminders from earlier work sessions never haunt Ryan later.
pub const DEFAULT_UNRESOLVED_STALE_SECS: i64 = 2 * 3_600;
const MAX_CLOSED_HISTORY_AGE_SECS: i64 = 24 * 3_600;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnresolvedStatus {
    Open,
    ActedOn,
    Dismissed,
}

impl UnresolvedStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Open => "OPEN",
            Self::ActedOn => "ACTED_ON",
            Self::Dismissed => "DISMISSED",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnresolvedItem {
    pub id: String,
    pub session_number: u32,
    pub project: String,
    pub title: String,
    pub summary: String,
    pub status: UnresolvedStatus,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub last_reminded_at: Option<String>,
    #[serde(default)]
    pub remind_count: u32,
    #[serde(default)]
    pub resolution_note: Option<String>,
    /// When `true`, the user explicitly dismissed this session's current prompt
    /// ("stop bringing it up"). Neither `sync_with_sessions` nor duplicate
    /// `record_open` calls may re-open it until the session actually starts a
    /// genuinely new turn (`working` transition, closed, or acted on).
    #[serde(default)]
    pub dismissed_until_new_turn: bool,
    /// When `true`, this item originated from a live `session.needs_you` prompt
    /// (rather than a `session.finished` summary) so it auto-closes immediately
    /// if the session settles back to `idle` without a live prompt.
    #[serde(default)]
    pub from_needs_you: bool,
}

#[derive(Clone, Debug)]
pub struct UnresolvedTracker {
    path: PathBuf,
}

impl UnresolvedTracker {
    pub fn for_vault(vault_root: &Path) -> Self {
        Self {
            path: vault_root.join(UNRESOLVED_FILENAME),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Records or refreshes an `Open` unresolved item for `session_number`.
    ///
    /// If the item was already `Open`, keeps its original `created_at` and
    /// `last_reminded_at` while updating the summary/project/title. If it was
    /// previously `ActedOn` or `Dismissed` with a different summary, opens a
    /// fresh cycle so new go-aheads on the same session are never missed.
    pub fn record_open(
        &self,
        session_number: u32,
        project: &str,
        title: &str,
        summary: &str,
    ) -> Result<UnresolvedItem> {
        let now = Utc::now().to_rfc3339();
        let clean_summary = compact(summary, 220);
        let clean_project = if project.trim().is_empty() {
            format!("session {session_number}")
        } else {
            project.trim().to_owned()
        };
        let clean_title = compact(title, 90);
        let mut items = self.load()?;
        let id = format!("unres-{session_number}");
        let result = if let Some(existing) = items.iter_mut().find(|i| i.id == id) {
            if existing.status == UnresolvedStatus::Open {
                if !clean_project.is_empty() {
                    existing.project = clean_project;
                }
                if !clean_title.is_empty() {
                    existing.title = clean_title;
                }
                if !clean_summary.is_empty() {
                    existing.summary = clean_summary;
                }
                existing.updated_at = now;
                existing.clone()
            } else if existing.status == UnresolvedStatus::Dismissed
                && existing.dismissed_until_new_turn
            {
                // User explicitly told Jimmy to stop bringing up this session;
                // never resurrect it until a brand-new working turn starts.
                return Ok(existing.clone());
            } else {
                // Re-open with a fresh prompt cycle.
                existing.project = clean_project;
                existing.title = clean_title;
                existing.summary = clean_summary;
                existing.status = UnresolvedStatus::Open;
                existing.created_at = now.clone();
                existing.updated_at = now;
                existing.last_reminded_at = None;
                existing.remind_count = 0;
                existing.resolution_note = None;
                existing.dismissed_until_new_turn = false;
                existing.from_needs_you = false;
                existing.clone()
            }
        } else {
            let item = UnresolvedItem {
                id,
                session_number,
                project: clean_project,
                title: clean_title,
                summary: clean_summary,
                status: UnresolvedStatus::Open,
                created_at: now.clone(),
                updated_at: now,
                last_reminded_at: None,
                remind_count: 0,
                resolution_note: None,
                dismissed_until_new_turn: false,
                from_needs_you: false,
            };
            items.push(item.clone());
            item
        };
        self.save(&mut items)?;
        Ok(result)
    }

    /// True if `session_number` was explicitly dismissed by the user and has not
    /// yet started a new working turn.
    pub fn is_dismissed_active(&self, session_number: u32) -> bool {
        let Ok(items) = self.load() else {
            return false;
        };
        let id = format!("unres-{session_number}");
        items.iter().any(|i| {
            i.id == id && i.status == UnresolvedStatus::Dismissed && i.dismissed_until_new_turn
        })
    }

    /// Returns all session numbers currently latched as dismissed until their
    /// next working turn.
    pub fn active_dismissed_sessions(&self) -> HashSet<u32> {
        let Ok(items) = self.load() else {
            return HashSet::new();
        };
        items
            .into_iter()
            .filter(|i| i.status == UnresolvedStatus::Dismissed && i.dismissed_until_new_turn)
            .map(|i| i.session_number)
            .collect()
    }

    /// Marks an item for `session_number` as `ActedOn` (e.g. Ryan sent a
    /// go-ahead or answered the session's prompt) and lifts any dismiss latch.
    pub fn mark_acted_on(&self, session_number: u32, note: &str) -> Result<bool> {
        let mut items = self.load()?;
        let id = format!("unres-{session_number}");
        let mut changed = false;
        if let Some(item) = items.iter_mut().find(|i| i.id == id)
            && (item.status == UnresolvedStatus::Open || item.dismissed_until_new_turn)
        {
            item.status = UnresolvedStatus::ActedOn;
            item.dismissed_until_new_turn = false;
            item.updated_at = Utc::now().to_rfc3339();
            item.resolution_note = Some(compact(note, 120));
            changed = true;
        }
        if changed {
            self.save(&mut items)?;
        }
        Ok(changed)
    }

    /// Marks `session_number` as `Dismissed` with `dismissed_until_new_turn = true`
    /// so Jimmy stops bringing it up until that session actually starts a new turn.
    pub fn dismiss(&self, session_number: u32, note: &str) -> Result<bool> {
        let mut items = self.load()?;
        let id = format!("unres-{session_number}");
        let mut changed = false;
        if let Some(item) = items.iter_mut().find(|i| i.id == id)
            && (item.status != UnresolvedStatus::Dismissed || !item.dismissed_until_new_turn)
        {
            item.status = UnresolvedStatus::Dismissed;
            item.dismissed_until_new_turn = true;
            item.updated_at = Utc::now().to_rfc3339();
            item.resolution_note = Some(compact(note, 120));
            changed = true;
        }
        if changed {
            self.save(&mut items)?;
        }
        Ok(changed)
    }

    /// Marks all currently `Open` items as `Dismissed` (`dismissed_until_new_turn = true`).
    pub fn dismiss_all(&self, note: &str) -> Result<usize> {
        let mut items = self.load()?;
        let now = Utc::now().to_rfc3339();
        let mut count = 0usize;
        for item in &mut items {
            if item.status == UnresolvedStatus::Open {
                item.status = UnresolvedStatus::Dismissed;
                item.dismissed_until_new_turn = true;
                item.updated_at = now.clone();
                item.resolution_note = Some(compact(note, 120));
                count += 1;
            }
        }
        if count > 0 {
            self.save(&mut items)?;
        }
        Ok(count)
    }

    /// Lists unresolved items (open only by default, or full history when
    /// `include_closed` is `true`), newest updated first.
    pub fn list(&self, include_closed: bool) -> Result<Vec<UnresolvedItem>> {
        let mut items = self.load()?;
        if !include_closed {
            items.retain(|i| i.status == UnresolvedStatus::Open);
        }
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(items)
    }

    pub fn open_count(&self) -> usize {
        self.list(false).map(|v| v.len()).unwrap_or(0)
    }

    /// Synchronizes unresolved state against a live `plexa list` snapshot using
    /// [`crate::operator::DEFAULT_STALE_HOURS`].
    pub fn sync_with_sessions(&self, sessions: &[PlexaSession]) -> Result<(usize, usize)> {
        self.sync_with_sessions_and_stale_hours(sessions, crate::operator::DEFAULT_STALE_HOURS)
    }

    /// Synchronizes unresolved state against a live `plexa list` snapshot:
    /// - Marks any `Open` item as `ActedOn` once that session resumes `working`
    ///   or closes, and lifts `dismissed_until_new_turn` once a dismissed session
    ///   actually starts a brand-new `working` turn (or closes).
    /// - Auto-closes any `from_needs_you` item whose live session already settled
    ///   back to `idle` (eliminates transient sign-in / restart ghost prompts).
    /// - Auto-expires stale Open items (including stale / restart-boot `needs_you`
    ///   tabs outside `stale_hours`).
    /// - Registers any fresh, active `needs_you` session that is not already `Open`
    ///   AND was not explicitly dismissed for its current turn.
    ///
    /// Returns `(newly_opened, auto_resolved)`.
    pub fn sync_with_sessions_and_stale_hours(
        &self,
        sessions: &[PlexaSession],
        stale_hours: u64,
    ) -> Result<(usize, usize)> {
        let mut items = self.load()?;
        let now_dt = Utc::now();
        let now = now_dt.to_rfc3339();
        let effective_stale_hours = if stale_hours == 0 { 24 } else { stale_hours };
        let mut opened = 0usize;
        let mut resolved = 0usize;
        let mut mutated = false;

        // Pass 1: auto-resolve Open items, close vanished `needs_you` ghost prompts,
        // expire stale >2h or stale-needs_you items, and lift dismiss latches on genuinely new turns.
        for item in &mut items {
            match sessions.iter().find(|s| s.number == item.session_number) {
                Some(live) if live.is_working() => {
                    if item.status == UnresolvedStatus::Open {
                        item.status = UnresolvedStatus::ActedOn;
                        item.dismissed_until_new_turn = false;
                        item.from_needs_you = false;
                        item.updated_at = now.clone();
                        item.resolution_note = Some("session resumed working".into());
                        resolved += 1;
                        mutated = true;
                    } else if item.dismissed_until_new_turn {
                        item.dismissed_until_new_turn = false;
                        item.updated_at = now.clone();
                        mutated = true;
                    }
                }
                Some(live)
                    if live.needs_attention()
                        && item.status == UnresolvedStatus::Open
                        && !live.is_fresh_in_snapshot(sessions, now_dt, effective_stale_hours) =>
                {
                    item.status = UnresolvedStatus::Dismissed;
                    item.from_needs_you = false;
                    item.updated_at = now.clone();
                    item.resolution_note = Some("expired (stale needs_you)".into());
                    resolved += 1;
                    mutated = true;
                }
                Some(live) if !live.needs_attention() && item.status == UnresolvedStatus::Open => {
                    // If a transient `needs_you` prompt (like a startup sign-in flash)
                    // already cleared back to `idle`, auto-close it immediately!
                    let is_stale_age = DateTime::parse_from_rfc3339(&item.created_at)
                        .ok()
                        .is_some_and(|dt| {
                            now_dt
                                .signed_duration_since(dt.with_timezone(&Utc))
                                .num_seconds()
                                >= DEFAULT_UNRESOLVED_STALE_SECS
                        });
                    if item.from_needs_you {
                        item.status = UnresolvedStatus::ActedOn;
                        item.from_needs_you = false;
                        item.updated_at = now.clone();
                        item.resolution_note = Some("prompt already cleared (session idle)".into());
                        resolved += 1;
                        mutated = true;
                    } else if is_stale_age {
                        item.status = UnresolvedStatus::Dismissed;
                        item.updated_at = now.clone();
                        item.resolution_note = Some("expired (stale)".into());
                        resolved += 1;
                        mutated = true;
                    }
                }
                None if !sessions.is_empty() => {
                    if item.status == UnresolvedStatus::Open {
                        item.status = UnresolvedStatus::ActedOn;
                        item.dismissed_until_new_turn = false;
                        item.from_needs_you = false;
                        item.updated_at = now.clone();
                        item.resolution_note = Some("session closed".into());
                        resolved += 1;
                        mutated = true;
                    } else if item.dismissed_until_new_turn {
                        item.dismissed_until_new_turn = false;
                        item.updated_at = now.clone();
                        mutated = true;
                    }
                }
                _ => {}
            }
        }

        // Pass 2: open any fresh live `needs_you` session that isn't already Open
        // or latched Dismissed for its current waiting prompt.
        for s in sessions.iter().filter(|s| {
            s.is_routable()
                && s.needs_attention()
                && s.is_fresh_in_snapshot(sessions, now_dt, effective_stale_hours)
        }) {
            let id = format!("unres-{}", s.number);
            let prompt = s
                .asking_text()
                .unwrap_or_else(|| format!("Waiting on your input in {}", s.display_title()));
            let clean_summary = compact(&prompt, 220);
            if let Some(existing) = items.iter_mut().find(|i| i.id == id) {
                if existing.status == UnresolvedStatus::Dismissed
                    && (existing.dismissed_until_new_turn || existing.summary == clean_summary)
                {
                    continue;
                }
                if existing.status != UnresolvedStatus::Open {
                    existing.project = s.project_name().to_owned();
                    existing.title = compact(s.display_title(), 90);
                    existing.summary = clean_summary;
                    existing.status = UnresolvedStatus::Open;
                    existing.created_at = now.clone();
                    existing.updated_at = now.clone();
                    existing.last_reminded_at = None;
                    existing.remind_count = 0;
                    existing.resolution_note = None;
                    existing.dismissed_until_new_turn = false;
                    existing.from_needs_you = true;
                    opened += 1;
                    mutated = true;
                }
            } else {
                items.push(UnresolvedItem {
                    id,
                    session_number: s.number,
                    project: s.project_name().to_owned(),
                    title: compact(s.display_title(), 90),
                    summary: clean_summary,
                    status: UnresolvedStatus::Open,
                    created_at: now.clone(),
                    updated_at: now.clone(),
                    last_reminded_at: None,
                    remind_count: 0,
                    resolution_note: None,
                    dismissed_until_new_turn: false,
                    from_needs_you: true,
                });
                opened += 1;
                mutated = true;
            }
        }

        if mutated {
            self.save(&mut items)?;
        }
        Ok((opened, resolved))
    }

    /// Convenience wrapper around [`Self::prune_stale`] using `Utc::now()`.
    pub fn prune_stale_now(&self, max_open_age_secs: i64) -> Result<usize> {
        self.prune_stale(Utc::now(), max_open_age_secs)
    }

    /// Garbage-collects stale unresolved items: expires `Open` items older than
    /// `max_open_age_secs` and drops old non-latched history entries older than
    /// 24 hours. Returns the number of expired/pruned items.
    pub fn prune_stale(&self, now: DateTime<Utc>, max_open_age_secs: i64) -> Result<usize> {
        let mut items = self.load()?;
        if items.is_empty() {
            return Ok(0);
        }
        let now_str = now.to_rfc3339();
        let mut changed = 0usize;
        for item in &mut items {
            if item.status == UnresolvedStatus::Open
                && let Ok(created) = DateTime::parse_from_rfc3339(&item.created_at)
                && now
                    .signed_duration_since(created.with_timezone(&Utc))
                    .num_seconds()
                    >= max_open_age_secs
            {
                item.status = UnresolvedStatus::Dismissed;
                item.from_needs_you = false;
                item.updated_at = now_str.clone();
                item.resolution_note = Some("expired (stale)".into());
                changed += 1;
            }
        }
        let before = items.len();
        items.retain(|item| {
            if item.status == UnresolvedStatus::Open || item.dismissed_until_new_turn {
                return true;
            }
            DateTime::parse_from_rfc3339(&item.updated_at)
                .ok()
                .is_none_or(|dt| {
                    now.signed_duration_since(dt.with_timezone(&Utc))
                        .num_seconds()
                        < MAX_CLOSED_HISTORY_AGE_SECS
                })
        });
        changed += before.saturating_sub(items.len());
        if changed > 0 {
            self.save(&mut items)?;
        }
        Ok(changed)
    }

    /// Returns `Open` items that are ready to be gently surfaced between updates.
    ///
    /// - First reminder waits `initial_delay_secs` after `created_at` so Jimmy
    ///   doesn't immediately repeat a brand-new update.
    /// - Subsequent reminders wait `repeat_interval_secs` after `last_reminded_at`.
    pub fn due_for_reminder(
        &self,
        now: DateTime<Utc>,
        initial_delay_secs: i64,
        repeat_interval_secs: i64,
    ) -> Result<Vec<UnresolvedItem>> {
        let open = self.list(false)?;
        let mut due = Vec::new();
        for item in open {
            let is_due = match item
                .last_reminded_at
                .as_deref()
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            {
                Some(last) => {
                    now.signed_duration_since(last.with_timezone(&Utc))
                        .num_seconds()
                        >= repeat_interval_secs
                }
                None => DateTime::parse_from_rfc3339(&item.created_at)
                    .map(|created| {
                        now.signed_duration_since(created.with_timezone(&Utc))
                            .num_seconds()
                            >= initial_delay_secs
                    })
                    .unwrap_or(true),
            };
            if is_due {
                due.push(item);
            }
        }
        Ok(due)
    }

    /// Convenience wrapper around [`Self::due_for_reminder`] using `Utc::now()`.
    pub fn due_for_reminder_now(
        &self,
        initial_delay_secs: i64,
        repeat_interval_secs: i64,
    ) -> Result<Vec<UnresolvedItem>> {
        self.due_for_reminder(Utc::now(), initial_delay_secs, repeat_interval_secs)
    }

    /// Convenience wrapper around [`Self::mark_reminded`] using `Utc::now()`.
    pub fn mark_reminded_now(&self, session_numbers: &[u32]) -> Result<()> {
        self.mark_reminded(session_numbers, Utc::now())
    }

    /// Records that `session_numbers` were just surfaced aloud as a reminder.
    pub fn mark_reminded(&self, session_numbers: &[u32], now: DateTime<Utc>) -> Result<()> {
        if session_numbers.is_empty() {
            return Ok(());
        }
        let mut items = self.load()?;
        let ts = now.to_rfc3339();
        let mut changed = false;
        for item in &mut items {
            if item.status == UnresolvedStatus::Open
                && session_numbers.contains(&item.session_number)
            {
                item.last_reminded_at = Some(ts.clone());
                item.remind_count = item.remind_count.saturating_add(1);
                item.updated_at = ts.clone();
                changed = true;
            }
        }
        if changed {
            self.save(&mut items)?;
        }
        Ok(())
    }

    /// Formats all currently `Open` unresolved items into a prominent prompt
    /// section injected into every Voice Jimmy turn.
    pub fn format_for_prompt(&self) -> String {
        let open = self.list(false).unwrap_or_default();
        if open.is_empty() {
            return "UNRESOLVED / PENDING GO-AHEADS: (none)\n".into();
        }
        let mut out = format!(
            "UNRESOLVED / PENDING GO-AHEADS ({} waiting on Ryan — persist until acted on or explicitly dismissed):\n",
            open.len()
        );
        for item in &open {
            let rem = if item.remind_count > 0 {
                format!(" [reminded {}x]", item.remind_count)
            } else {
                String::new()
            };
            let title_part = if !item.title.trim().is_empty() {
                format!(" — \"{}\"", item.title.trim())
            } else {
                String::new()
            };
            out.push_str(&format!(
                "  - [#{} {}{title_part}]{rem} {}\n",
                item.session_number, item.project, item.summary
            ));
        }
        out
    }

    /// Builds a natural, concise spoken reminder naming both project + session
    /// title (so Ryan can spot the tab in Plexa's UI immediately).
    pub fn format_spoken_reminder(items: &[UnresolvedItem]) -> String {
        let label_for = |i: &UnresolvedItem| -> String {
            let proj = i.project.replace(['_', '-'], " ");
            let title = i.title.trim();
            if title.is_empty() || title.eq_ignore_ascii_case(&i.project) {
                format!("{proj} session {}", i.session_number)
            } else {
                format!("{proj}, {title} (session {})", i.session_number)
            }
        };
        match items {
            [] => String::new(),
            [only] => {
                let sum = only.summary.trim().trim_end_matches('.');
                format!(
                    "Quick reminder, still unresolved: {} is waiting on your go-ahead — {}. Tell me to go ahead or say dismiss to stop bringing it up.",
                    label_for(only),
                    sum
                )
            }
            many => {
                let labels: Vec<String> = many.iter().take(4).map(label_for).collect();
                let joined = if labels.len() == 2 {
                    format!("{} and {}", labels[0], labels[1])
                } else {
                    let last = labels.last().cloned().unwrap_or_default();
                    let head = labels[..labels.len().saturating_sub(1)].join(", ");
                    format!("{head}, and {last}")
                };
                format!(
                    "Quick reminder, you have {} unresolved items waiting for a go-ahead: {}. Ask for details, tell me to go ahead, or say dismiss.",
                    many.len(),
                    joined
                )
            }
        }
    }

    fn load(&self) -> Result<Vec<UnresolvedItem>> {
        if !self.path.is_file() {
            return Ok(Vec::new());
        }
        let raw = fs::read_to_string(&self.path)
            .with_context(|| format!("read unresolved tracker {}", self.path.display()))?;
        let items = serde_json::from_str(&raw).unwrap_or_default();
        Ok(items)
    }

    fn save(&self, items: &mut Vec<UnresolvedItem>) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create unresolved dir {}", parent.display()))?;
        }
        if items.len() > MAX_HISTORY_ITEMS {
            // Preserve all Open items first, then newest closed history.
            let mut open: Vec<UnresolvedItem> = items
                .iter()
                .filter(|i| i.status == UnresolvedStatus::Open)
                .cloned()
                .collect();
            let mut closed: Vec<UnresolvedItem> = items
                .iter()
                .filter(|i| i.status != UnresolvedStatus::Open)
                .cloned()
                .collect();
            closed.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
            let keep_closed = MAX_HISTORY_ITEMS.saturating_sub(open.len());
            closed.truncate(keep_closed);
            open.extend(closed);
            *items = open;
        }
        let bytes = serde_json::to_vec_pretty(items)?;
        let dir = self.path.parent().context("unresolved path has no parent")?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        tmp.write_all(&bytes)?;
        tmp.flush()?;
        tmp.persist(&self.path)?;
        Ok(())
    }
}

/// Deterministic fallback heuristic detecting when an agent's finished reply
/// or summary is paused waiting for Ryan's go-ahead, approval, or choice.
pub fn looks_like_waiting_for_approval(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "waiting for your go-ahead",
        "waiting for your go ahead",
        "waiting on your go-ahead",
        "waiting on your go ahead",
        "waiting for go-ahead",
        "waiting for go ahead",
        "waiting for your approval",
        "waiting on your approval",
        "waiting for approval",
        "waiting for your confirmation",
        "waiting on your confirmation",
        "waiting for confirmation",
        "waiting for your input",
        "waiting on your input",
        "waiting for your decision",
        "waiting on your decision",
        "ready for your go-ahead",
        "ready for your go ahead",
        "ready for your approval",
        "awaiting your go-ahead",
        "awaiting your go ahead",
        "awaiting your approval",
        "awaiting your confirmation",
        "awaiting approval",
        "pending your approval",
        "pending your go-ahead",
        "needs your approval",
        "needs your go-ahead",
        "needs your go ahead",
        "needs your confirmation",
        "needs your input",
        "should i proceed",
        "shall i proceed",
        "want me to proceed",
        "want me to go ahead",
        "would you like me to proceed",
        "let me know if you want me to",
        "let me know when you want me to",
        "let me know if you'd like me to",
        "give me the go-ahead",
        "give me the go ahead",
        "before i proceed",
        "before proceeding",
        "confirm if you want me to",
        "which option would you like",
        "which approach do you prefer",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

fn compact(text: &str, max_chars: usize) -> String {
    let one_line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.chars().count() <= max_chars {
        one_line
    } else {
        let mut s: String = one_line.chars().take(max_chars).collect();
        s.push_str("...");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration as ChronoDuration;

    fn mock_session(number: u32, status: &str, asking: Option<&str>) -> PlexaSession {
        PlexaSession {
            number,
            key: String::new(),
            name: format!("session-{number}"),
            heading: None,
            title: Some(format!("Task {number}")),
            agent: "agy".into(),
            status: status.into(),
            project: Some("/hq/projects/oathproof".into()),
            folder: None,
            branch: None,
            started_at: None,
            active_at: None,
            asking: asking.map(|s| serde_json::Value::String(s.into())),
            unread: false,
            parent: None,
            you: false,
        }
    }

    #[test]
    fn tracker_persists_reminds_acts_on_dismisses_and_syncs_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let tracker = UnresolvedTracker::for_vault(dir.path());

        let item = tracker
            .record_open(
                85,
                "oathproof",
                "Forge Engine Symlinks",
                "Waiting for your go-ahead to replace symlinks with direct absolute pathing.",
            )
            .unwrap();
        assert_eq!(item.status, UnresolvedStatus::Open);
        assert_eq!(tracker.open_count(), 1);
        let prompt = tracker.format_for_prompt();
        assert!(prompt.contains("[#85 oathproof"), "{prompt}");
        assert!(prompt.contains("Forge Engine Symlinks"), "{prompt}");

        // Immediately after creation, not due yet (180s initial delay).
        let now = Utc::now();
        assert!(tracker.due_for_reminder(now, 180, 300).unwrap().is_empty());

        // 4 minutes later, due for first reminder!
        let t1 = now + ChronoDuration::seconds(240);
        let due1 = tracker.due_for_reminder(t1, 180, 300).unwrap();
        assert_eq!(due1.len(), 1);
        let spoken = UnresolvedTracker::format_spoken_reminder(&due1);
        assert!(spoken.contains("Forge Engine Symlinks"), "{spoken}");
        assert!(spoken.contains("session 85"), "{spoken}");
        tracker.mark_reminded(&[85], t1).unwrap();

        // 1 minute after reminder, not due yet (300s repeat interval).
        let t2 = t1 + ChronoDuration::seconds(60);
        assert!(tracker.due_for_reminder(t2, 180, 300).unwrap().is_empty());

        // 6 minutes after reminder, due again!
        let t3 = t1 + ChronoDuration::seconds(360);
        assert_eq!(tracker.due_for_reminder(t3, 180, 300).unwrap().len(), 1);

        // Live sync: session 85 starts working -> auto-resolved; session 86 needs_you -> auto-opened!
        let (opened, resolved) = tracker
            .sync_with_sessions(&[
                mock_session(85, "working", None),
                mock_session(86, "needs_you", Some("Ready to deploy v0.2.2?")),
            ])
            .unwrap();
        assert_eq!(opened, 1);
        assert_eq!(resolved, 1);
        let open = tracker.list(false).unwrap();
        assert_eq!(open.len(), 1);
        assert_eq!(open[0].session_number, 86);

        // Dismiss session 86 -> must NOT re-open on next sync with the same asking prompt!
        assert!(tracker.dismiss(86, "user dismissed").unwrap());
        assert_eq!(tracker.open_count(), 0);
        let (reopened, _) = tracker
            .sync_with_sessions(&[mock_session(86, "needs_you", Some("Ready to deploy v0.2.2?"))])
            .unwrap();
        assert_eq!(reopened, 0);
    }

    #[test]
    fn dismissed_llm_summary_never_reopens_on_different_raw_asking_text_until_new_turn() {
        let dir = tempfile::tempdir().unwrap();
        let tracker = UnresolvedTracker::for_vault(dir.path());

        // Exact 12:16-12:22 incident: proactive update recorded LLM summary for session 2.
        tracker
            .record_open(
                2,
                "venueoutlook",
                "Brainstorming Unique Project Details",
                "Venueoutlook session 2 is paused and waiting for you to approve its plan.",
            )
            .unwrap();
        assert_eq!(tracker.open_count(), 1);

        // User says "stop bringing it up" -> dismissed!
        assert!(tracker.dismiss(2, "dismissed by user voice request").unwrap());
        assert_eq!(tracker.open_count(), 0);
        assert!(tracker.is_dismissed_active(2));

        // 29s later, live sync sees raw asking text "Approve plan" (differs from LLM summary!).
        // Must stay Dismissed and NEVER re-open!
        let (reopened, _) = tracker
            .sync_with_sessions(&[mock_session(2, "needs_you", Some("Approve plan"))])
            .unwrap();
        assert_eq!(reopened, 0);
        assert_eq!(tracker.open_count(), 0);

        // Polled NeedsYou event calls record_open again -> must ALSO stay Dismissed!
        let stayed = tracker
            .record_open(2, "venueoutlook", "Brainstorming", "Approve plan")
            .unwrap();
        assert_eq!(stayed.status, UnresolvedStatus::Dismissed);
        assert_eq!(tracker.open_count(), 0);

        // Once session 2 genuinely resumes working (a new turn!), latch lifts cleanly.
        tracker
            .sync_with_sessions(&[mock_session(2, "working", None)])
            .unwrap();
        assert!(!tracker.is_dismissed_active(2));

        // Now if that NEW turn later pauses with a fresh question, it opens normally!
        let (opened_new, _) = tracker
            .sync_with_sessions(&[mock_session(2, "needs_you", Some("Ready to commit?"))])
            .unwrap();
        assert_eq!(opened_new, 1);
        assert_eq!(tracker.open_count(), 1);
    }

    #[test]
    fn approval_phrase_detector_catches_real_go_ahead_prompts() {
        assert!(looks_like_waiting_for_approval(
            "Session 85 finished the audit and is waiting for your go-ahead to replace symlinks."
        ));
        assert!(looks_like_waiting_for_approval(
            "Let me know if you want me to push the branch and cut v0.2.2."
        ));
        assert!(!looks_like_waiting_for_approval(
            "Session 80 ran all 115 tests and deployed live."
        ));
    }

    #[test]
    fn gc_closes_transient_needs_you_and_expires_stale_open_items() {
        let dir = tempfile::tempdir().unwrap();
        let tracker = UnresolvedTracker::for_vault(dir.path());

        // 1. Transient `needs_you` ("Sign in") on session 51 opens on sync, then settles back to `idle`
        //    -> must auto-close immediately on the next sync!
        let (opened, _) = tracker
            .sync_with_sessions(&[mock_session(51, "needs_you", Some("Sign in"))])
            .unwrap();
        assert_eq!(opened, 1);
        assert_eq!(tracker.open_count(), 1);

        let (_, resolved) = tracker
            .sync_with_sessions(&[mock_session(51, "idle", None)])
            .unwrap();
        assert_eq!(resolved, 1);
        assert_eq!(
            tracker.open_count(),
            0,
            "transient sign-in prompt that settled to idle must auto-close"
        );

        // 2. Old open item (> 2 hours) expires cleanly on `prune_stale`, while dismissed latch survives!
        tracker
            .record_open(48, "oathproof", "Old Audit", "Waiting for go-ahead?")
            .unwrap();
        tracker
            .record_open(2, "venueoutlook", "Dismissed Item", "Approve plan")
            .unwrap();
        tracker.dismiss(2, "user dismissed").unwrap();

        let future = Utc::now() + ChronoDuration::seconds(DEFAULT_UNRESOLVED_STALE_SECS + 60);
        let pruned = tracker
            .prune_stale(future, DEFAULT_UNRESOLVED_STALE_SECS)
            .unwrap();
        assert!(pruned >= 1);
        assert_eq!(tracker.open_count(), 0, "stale >2h open item must expire");
        assert!(
            tracker.is_dismissed_active(2),
            "active dismissed_until_new_turn latch must survive GC"
        );
    }
}
