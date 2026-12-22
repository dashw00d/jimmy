//! Persistent tracker for unresolved AI agent items waiting on Ryan's go-ahead,
//! approval, or input (`unresolved.json`).
//!
//! Ensures approvals and pending go-aheads (like a session that finished an audit
//! and paused waiting for permission to modify files) are never lost across
//! interruptions, busy exchanges, or service restarts. Items remain `Open` and
//! are proactively surfaced during quiet gaps between updates until Ryan acts on
//! them (or the session resumes working / closes) or explicitly dismisses them.

use crate::{
    events::{PlexaEventKind, PlexaEventUpdate},
    plexa::{PlexaSession, live_window_hours},
    store,
};
use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

const UNRESOLVED_FILENAME: &str = "unresolved.json";
const MAX_HISTORY_ITEMS: usize = 200;
/// Auto-expire Open items about finished turns after 2 hours, so go-ahead
/// reminders from an earlier work session never haunt the user later. Items for
/// a prompt that is still on screen, and escalations, last a day.
pub const DEFAULT_UNRESOLVED_STALE_SECS: i64 = 2 * 3_600;
const LONG_LIVED_STALE_SECS: i64 = 24 * 3_600;
const MAX_CLOSED_HISTORY_AGE_SECS: i64 = 24 * 3_600;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnresolvedStatus {
    Open,
    ActedOn,
    /// The user said to stop bringing it up.
    Dismissed,
    /// It got too old. Unlike a dismissal, a repeat opens it again.
    Expired,
}

impl UnresolvedStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Open => "OPEN",
            Self::ActedOn => "ACTED_ON",
            Self::Dismissed => "DISMISSED",
            Self::Expired => "EXPIRED",
        }
    }
}

/// What an item is waiting for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenKind {
    /// A finished turn that ended in a question or a go-ahead.
    Finished,
    /// A prompt on the session's screen right now.
    NeedsYou,
    /// Jimmy gave up handling it alone: a safety stop, a rate limit, a loop or a
    /// session that is stuck.
    Escalation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnresolvedItem {
    pub id: String,
    /// Plexa's permanent session ID. Empty in items written before it was kept.
    #[serde(default)]
    pub session_key: String,
    /// The session's number when last seen, for display and speech.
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
    /// genuinely new turn, closes, or is acted on.
    #[serde(default)]
    pub dismissed_until_new_turn: bool,
    /// When `true`, this item came from a live prompt, so it closes by itself
    /// once the session no longer shows one.
    #[serde(default)]
    pub from_needs_you: bool,
    /// See [`OpenKind::Escalation`].
    #[serde(default)]
    pub escalation: bool,
    /// The session is gone, so its number may belong to another one now.
    #[serde(default)]
    pub session_closed: bool,
}

impl UnresolvedItem {
    fn new(key: &str, number: u32, now: &str) -> Self {
        Self {
            id: format!("unres-{key}"),
            session_key: key.to_owned(),
            session_number: number,
            project: String::new(),
            title: String::new(),
            summary: String::new(),
            status: UnresolvedStatus::Open,
            created_at: now.to_owned(),
            updated_at: now.to_owned(),
            last_reminded_at: None,
            remind_count: 0,
            resolution_note: None,
            dismissed_until_new_turn: false,
            from_needs_you: false,
            escalation: false,
            session_closed: false,
        }
    }

    /// The key is a real one, not a stand-in made from the number.
    fn has_key(&self) -> bool {
        !self.session_key.is_empty() && !self.session_key.starts_with('#')
    }

    fn close(&mut self, status: UnresolvedStatus, note: &str, now: &str) {
        self.status = status;
        self.dismissed_until_new_turn = status == UnresolvedStatus::Dismissed;
        self.updated_at = now.to_owned();
        self.resolution_note = Some(compact(note, 120));
    }

    fn reopen(&mut self, kind: OpenKind, summary: String, now: &str) {
        self.summary = summary;
        self.status = UnresolvedStatus::Open;
        self.created_at = now.to_owned();
        self.updated_at = now.to_owned();
        self.last_reminded_at = None;
        self.remind_count = 0;
        self.resolution_note = None;
        self.dismissed_until_new_turn = false;
        self.from_needs_you = kind == OpenKind::NeedsYou;
        self.escalation = kind == OpenKind::Escalation;
        self.session_closed = false;
    }

    fn age_secs(&self, now: DateTime<Utc>) -> i64 {
        parse_time(&self.created_at).map_or(0, |t| now.signed_duration_since(t).num_seconds())
    }

    fn max_open_secs(&self, ordinary: i64) -> i64 {
        if self.escalation || self.from_needs_you {
            ordinary.max(LONG_LIVED_STALE_SECS)
        } else {
            ordinary
        }
    }

    /// The live session this item is about. `#7` was session 7 moments ago, but a
    /// file from before keys may be days old, so there the project must fit too.
    fn find_live<'a>(&self, sessions: &'a [PlexaSession]) -> Option<&'a PlexaSession> {
        if self.has_key() {
            return sessions.iter().find(|s| s.key == self.session_key);
        }
        if self.session_closed {
            return None;
        }
        sessions.iter().find(|s| {
            s.number == self.session_number
                && (!self.session_key.is_empty()
                    || self.project == s.project_name()
                    || self.project.is_empty()
                    || self.project == format!("session {}", s.number)
                    || self.title == compact(s.display_title(), 90))
        })
    }

    /// The session has worked since `since`. `working` alone proves nothing: a
    /// leftover background shell keeps that status for hours.
    fn has_new_turn(live: &PlexaSession, since: &str) -> bool {
        live.is_working()
            && match (live.active_utc(), parse_time(since)) {
                (Some(active), Some(since)) => active > since,
                _ => true,
            }
    }
}

fn parse_time(text: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

/// The item a session number means today: never one whose session is gone.
fn by_number(items: &mut [UnresolvedItem], number: u32) -> Option<&mut UnresolvedItem> {
    items
        .iter_mut()
        .filter(|i| i.session_number == number && !i.session_closed)
        .max_by(|a, b| {
            let rank = |i: &UnresolvedItem| {
                (
                    i.status == UnresolvedStatus::Open,
                    i.dismissed_until_new_turn,
                    i.updated_at.clone(),
                )
            };
            rank(a).cmp(&rank(b))
        })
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

    /// Records or refreshes an `Open` item for a session known only by number.
    /// Prefer [`Self::record_open_for`], which files it under the permanent key.
    pub fn record_open(
        &self,
        session_number: u32,
        project: &str,
        title: &str,
        summary: &str,
    ) -> Result<UnresolvedItem> {
        self.open_item("", session_number, project, title, summary, OpenKind::Finished)
    }

    /// Records or refreshes an `Open` item for a live session.
    ///
    /// An item that is already open keeps its age and reminder times. One that
    /// was closed starts over, unless the user dismissed it and the session
    /// hasn't started a new turn since.
    pub fn record_open_for(
        &self,
        session: &PlexaSession,
        summary: &str,
        kind: OpenKind,
    ) -> Result<UnresolvedItem> {
        self.open_item(
            &session.stable_key(),
            session.number,
            session.project_name(),
            session.display_title(),
            summary,
            kind,
        )
    }

    /// Records what an update is waiting for. A question counts as one only
    /// after it was read from the session (see [`crate::events::UpdateOrigin`]).
    pub fn record_update(
        &self,
        update: &PlexaEventUpdate,
        summary: &str,
    ) -> Result<UnresolvedItem> {
        self.open_item(
            &update.origin.session_key,
            update.session_number,
            &update.project_name,
            &update.title,
            summary,
            if update.kind == PlexaEventKind::NeedsYou {
                OpenKind::NeedsYou
            } else {
                OpenKind::Finished
            },
        )
    }

    fn open_item(
        &self,
        key: &str,
        number: u32,
        project: &str,
        title: &str,
        summary: &str,
        kind: OpenKind,
    ) -> Result<UnresolvedItem> {
        let now = Utc::now().to_rfc3339();
        let summary = compact(summary, 220);
        let project = if project.trim().is_empty() {
            format!("session {number}")
        } else {
            project.trim().to_owned()
        };
        let title = compact(title, 90);
        self.update(|items| {
            let known = items
                .iter()
                .position(|i| !key.is_empty() && i.session_key == key)
                .or_else(|| {
                    let found = by_number(items, number)?;
                    // Another session's item must not be taken over.
                    if !key.is_empty() && found.has_key() {
                        return None;
                    }
                    let id = found.id.clone();
                    items.iter().position(|i| i.id == id)
                });
            let index = known.unwrap_or_else(|| {
                let fallback = format!("#{number}");
                let key = if key.is_empty() { &fallback } else { key };
                let mut item = UnresolvedItem::new(key, number, &now);
                // Not open yet, so the code below fills it in.
                item.status = UnresolvedStatus::ActedOn;
                items.push(item);
                items.len() - 1
            });
            let item = &mut items[index];
            if item.status == UnresolvedStatus::Dismissed && item.dismissed_until_new_turn {
                return Ok((false, item.clone()));
            }
            if !key.is_empty() {
                item.session_key = key.to_owned();
            }
            item.session_number = number;
            item.project = project;
            if !title.is_empty() {
                item.title = title;
            }
            if item.status == UnresolvedStatus::Open {
                if !summary.is_empty() {
                    item.summary = summary;
                }
                item.from_needs_you |= kind == OpenKind::NeedsYou;
                item.escalation |= kind == OpenKind::Escalation;
                item.updated_at = now;
            } else {
                item.reopen(kind, summary, &now);
            }
            Ok((true, item.clone()))
        })
    }

    /// True if `session_number` was explicitly dismissed by the user and has not
    /// yet started a new working turn.
    pub fn is_dismissed_active(&self, session_number: u32) -> bool {
        self.active_dismissed_sessions().contains(&session_number)
    }

    /// Returns all session numbers currently latched as dismissed until their
    /// next working turn.
    pub fn active_dismissed_sessions(&self) -> HashSet<u32> {
        self.load()
            .unwrap_or_default()
            .into_iter()
            .filter(|i| {
                i.status == UnresolvedStatus::Dismissed
                    && i.dismissed_until_new_turn
                    && !i.session_closed
            })
            .map(|i| i.session_number)
            .collect()
    }

    /// Marks an item for `session_number` as `ActedOn` (e.g. the user sent a
    /// go-ahead or answered the session's prompt) and lifts any dismiss latch.
    pub fn mark_acted_on(&self, session_number: u32, note: &str) -> Result<bool> {
        self.close_number(session_number, |item, now| {
            let open = item.status == UnresolvedStatus::Open || item.dismissed_until_new_turn;
            if open {
                item.close(UnresolvedStatus::ActedOn, note, now);
            }
            open
        })
    }

    /// Marks `session_number` as `Dismissed` so Jimmy stops bringing it up until
    /// that session actually starts a new turn. Only for the user's own request;
    /// see [`Self::expire`] for items that got old.
    pub fn dismiss(&self, session_number: u32, note: &str) -> Result<bool> {
        self.close_number(session_number, |item, now| {
            let latched = item.status == UnresolvedStatus::Dismissed && item.dismissed_until_new_turn;
            if !latched {
                item.close(UnresolvedStatus::Dismissed, note, now);
            }
            !latched
        })
    }

    /// Closes an open item because it is out of date. It may open again.
    pub fn expire(&self, session_number: u32, note: &str) -> Result<bool> {
        self.close_number(session_number, |item, now| {
            let open = item.status == UnresolvedStatus::Open;
            if open {
                item.close(UnresolvedStatus::Expired, note, now);
            }
            open
        })
    }

    fn close_number(
        &self,
        number: u32,
        change: impl FnOnce(&mut UnresolvedItem, &str) -> bool,
    ) -> Result<bool> {
        let now = Utc::now().to_rfc3339();
        self.update(|items| {
            let changed = by_number(items, number).is_some_and(|item| change(item, &now));
            Ok((changed, changed))
        })
    }

    /// Marks all currently `Open` items as `Dismissed` (`dismissed_until_new_turn = true`).
    pub fn dismiss_all(&self, note: &str) -> Result<usize> {
        let now = Utc::now().to_rfc3339();
        self.update(|items| {
            let mut count = 0usize;
            for item in items.iter_mut().filter(|i| i.status == UnresolvedStatus::Open) {
                item.close(UnresolvedStatus::Dismissed, note, &now);
                count += 1;
            }
            Ok((count > 0, count))
        })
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

    /// Brings the items in line with a live `plexa list` snapshot:
    /// - follows each session by its key, so a new number changes nothing;
    /// - closes an `Open` item once its session starts a new turn or closes, or
    ///   once the prompt it was about is gone;
    /// - lifts a dismissal when the session starts a new turn or closes;
    /// - expires what is out of date;
    /// - opens an item for each fresh `needs_you` session that has none and
    ///   wasn't dismissed for this prompt.
    ///
    /// Returns `(newly_opened, closed)`.
    pub fn sync_with_sessions_and_stale_hours(
        &self,
        sessions: &[PlexaSession],
        stale_hours: u64,
    ) -> Result<(usize, usize)> {
        if sessions.is_empty() {
            // Plexa is starting or unreachable; that says nothing about the items.
            return Ok((0, 0));
        }
        let now_dt = Utc::now();
        let now = now_dt.to_rfc3339();
        let window = live_window_hours(stale_hours);
        self.update(|items| {
            let mut opened = 0usize;
            let mut closed = 0usize;
            let mut mutated = false;
            for item in items.iter_mut() {
                let was_open = item.status == UnresolvedStatus::Open;
                let Some(live) = item.find_live(sessions) else {
                    if !item.session_closed {
                        item.session_closed = true;
                        item.dismissed_until_new_turn = false;
                        if was_open {
                            item.close(UnresolvedStatus::ActedOn, "session closed", &now);
                            closed += 1;
                        }
                        mutated = true;
                    }
                    continue;
                };
                if item.session_key != live.stable_key()
                    || item.session_number != live.number
                    || item.session_closed
                {
                    item.session_key = live.stable_key();
                    item.session_number = live.number;
                    item.session_closed = false;
                    mutated = true;
                }
                if item.dismissed_until_new_turn {
                    if UnresolvedItem::has_new_turn(live, &item.updated_at) {
                        item.dismissed_until_new_turn = false;
                        item.updated_at = now.clone();
                        mutated = true;
                    }
                    continue;
                }
                if !was_open {
                    continue;
                }
                let verdict = if UnresolvedItem::has_new_turn(live, &item.created_at) {
                    Some((UnresolvedStatus::ActedOn, "session resumed working"))
                } else if item.from_needs_you && !live.needs_attention() && !live.is_working() {
                    Some((UnresolvedStatus::ActedOn, "prompt already cleared (session idle)"))
                } else if live.needs_attention()
                    && !item.escalation
                    && !live.is_fresh_in_snapshot(sessions, now_dt, window)
                {
                    Some((UnresolvedStatus::Expired, "expired (stale needs_you)"))
                } else if item.age_secs(now_dt) >= item.max_open_secs(DEFAULT_UNRESOLVED_STALE_SECS) {
                    Some((UnresolvedStatus::Expired, "expired (stale)"))
                } else {
                    None
                };
                if let Some((status, note)) = verdict {
                    item.close(status, note, &now);
                    closed += 1;
                    mutated = true;
                }
            }

            for s in sessions.iter().filter(|s| {
                s.is_routable()
                    && s.needs_attention()
                    && s.is_fresh_in_snapshot(sessions, now_dt, window)
            }) {
                let summary = compact(
                    &s.asking_text()
                        .unwrap_or_else(|| format!("Waiting on your input in {}", s.display_title())),
                    220,
                );
                let key = s.stable_key();
                let index = items.iter().position(|i| i.session_key == key).unwrap_or_else(|| {
                    let mut item = UnresolvedItem::new(&key, s.number, &now);
                    item.status = UnresolvedStatus::ActedOn;
                    items.push(item);
                    items.len() - 1
                });
                let item = &mut items[index];
                let same_question = item.summary == summary;
                let settled = match item.status {
                    UnresolvedStatus::Open => true,
                    UnresolvedStatus::Dismissed => item.dismissed_until_new_turn || same_question,
                    UnresolvedStatus::Expired => same_question,
                    UnresolvedStatus::ActedOn => false,
                };
                if settled {
                    continue;
                }
                item.project = s.project_name().to_owned();
                item.title = compact(s.display_title(), 90);
                item.reopen(OpenKind::NeedsYou, summary, &now);
                opened += 1;
                mutated = true;
            }
            Ok((mutated, (opened, closed)))
        })
    }

    /// Convenience wrapper around [`Self::prune_stale`] using `Utc::now()`.
    pub fn prune_stale_now(&self, max_open_age_secs: i64) -> Result<usize> {
        self.prune_stale(Utc::now(), max_open_age_secs)
    }

    /// Expires `Open` items older than `max_open_age_secs` (a day for live
    /// prompts and escalations) and drops closed history older than 24 hours.
    /// Returns the number of expired and dropped items.
    pub fn prune_stale(&self, now: DateTime<Utc>, max_open_age_secs: i64) -> Result<usize> {
        let now_str = now.to_rfc3339();
        self.update(|items| {
            let mut changed = 0usize;
            for item in items.iter_mut() {
                if item.status == UnresolvedStatus::Open
                    && item.age_secs(now) >= item.max_open_secs(max_open_age_secs)
                {
                    item.close(UnresolvedStatus::Expired, "expired (stale)", &now_str);
                    changed += 1;
                }
            }
            let before = items.len();
            items.retain(|item| {
                item.status == UnresolvedStatus::Open
                    || item.dismissed_until_new_turn
                    || parse_time(&item.updated_at).is_none_or(|t| {
                        now.signed_duration_since(t).num_seconds() < MAX_CLOSED_HISTORY_AGE_SECS
                    })
            });
            changed += before - items.len();
            Ok((changed > 0, changed))
        })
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
        let ts = now.to_rfc3339();
        self.update(|items| {
            let mut changed = false;
            for item in items.iter_mut().filter(|i| {
                i.status == UnresolvedStatus::Open && session_numbers.contains(&i.session_number)
            }) {
                item.last_reminded_at = Some(ts.clone());
                item.remind_count = item.remind_count.saturating_add(1);
                item.updated_at = ts.clone();
                changed = true;
            }
            Ok((changed, ()))
        })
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
        store::read_json(&self.path)
    }

    /// Changes the items under the file's lock, keeping open ones when trimming.
    fn update<R>(
        &self,
        change: impl FnOnce(&mut Vec<UnresolvedItem>) -> Result<(bool, R)>,
    ) -> Result<R> {
        // Before session keys, items were found by number alone.
        store::backup_once(&self.path, "before-keys")?;
        store::update_json(&self.path, |items: &mut Vec<UnresolvedItem>| {
            let out = change(items)?;
            if items.len() > MAX_HISTORY_ITEMS {
                items.sort_by(|a, b| {
                    let rank = |i: &UnresolvedItem| {
                        (i.status == UnresolvedStatus::Open, i.updated_at.clone())
                    };
                    rank(b).cmp(&rank(a))
                });
                items.truncate(MAX_HISTORY_ITEMS);
            }
            Ok(out)
        })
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

    fn keyed(number: u32, key: &str, status: &str) -> PlexaSession {
        let mut s = mock_session(number, status, (status == "needs_you").then_some("Go?"));
        s.key = key.into();
        s
    }

    #[test]
    fn items_follow_the_session_not_its_number() {
        let dir = tempfile::tempdir().unwrap();
        let tracker = UnresolvedTracker::for_vault(dir.path());
        let first = keyed(5, "aaa", "idle");
        tracker
            .record_open_for(&first, "Waiting for your go-ahead", OpenKind::Finished)
            .unwrap();

        // Plexa restarts and numbers the sessions differently.
        tracker
            .sync_with_sessions(&[keyed(9, "aaa", "idle"), keyed(5, "bbb", "idle")])
            .unwrap();
        let open = tracker.list(false).unwrap();
        assert_eq!((open.len(), open[0].session_number), (1, 9));
        assert!(!tracker.mark_acted_on(5, "wrong session").unwrap());
        assert!(tracker.dismiss(9, "user").unwrap());

        // The dismissed session closes and a new one takes its number.
        tracker.sync_with_sessions(&[keyed(9, "ccc", "idle")]).unwrap();
        assert!(!tracker.is_dismissed_active(9));
        let fresh = tracker
            .record_open_for(&keyed(9, "ccc", "idle"), "Other question", OpenKind::Finished)
            .unwrap();
        assert_eq!(fresh.status, UnresolvedStatus::Open);
        assert_eq!(tracker.list(true).unwrap().len(), 2, "history of the old one is kept");
    }

    #[test]
    fn old_files_are_backed_up_and_their_items_find_their_session() {
        let dir = tempfile::tempdir().unwrap();
        let old = r#"[
          {"id":"unres-7","session_number":7,"project":"oathproof","title":"Task 7","summary":"Go ahead?",
           "status":"open","created_at":"NOW","updated_at":"NOW"},
          {"id":"unres-8","session_number":8,"project":"elsewhere","title":"Old title","summary":"Other?",
           "status":"open","created_at":"NOW","updated_at":"NOW"}]"#
            .replace("NOW", &Utc::now().to_rfc3339());
        let path = dir.path().join(UNRESOLVED_FILENAME);
        std::fs::write(&path, &old).unwrap();
        let tracker = UnresolvedTracker::for_vault(dir.path());
        tracker
            .sync_with_sessions(&[keyed(7, "aaa", "idle"), keyed(8, "bbb", "idle")])
            .unwrap();
        let items = tracker.list(true).unwrap();
        let seven = items.iter().find(|i| i.session_number == 7).unwrap();
        assert_eq!((seven.session_key.as_str(), seven.status), ("aaa", UnresolvedStatus::Open));
        // Number 8 is a different session now, so the item closes instead of moving.
        let eight = items.iter().find(|i| i.project == "elsewhere").unwrap();
        assert_ne!(eight.session_key, "bbb");
        assert_ne!(eight.status, UnresolvedStatus::Open);
        let backup = std::fs::read_to_string(dir.path().join("unresolved.json.bak-before-keys"));
        assert_eq!(backup.unwrap(), old);
    }

    #[test]
    fn an_escalation_survives_a_session_that_only_looks_busy() {
        let dir = tempfile::tempdir().unwrap();
        let tracker = UnresolvedTracker::for_vault(dir.path());
        let mut stuck = keyed(54, "aaa", "working");
        stuck.active_at = Some((Utc::now() - ChronoDuration::minutes(50)).to_rfc3339());
        tracker
            .record_open_for(&stuck, "Stopped, but shown as working", OpenKind::Escalation)
            .unwrap();
        // It used to be closed 21 seconds later because Plexa says `working`.
        tracker.sync_with_sessions(&[stuck.clone()]).unwrap();
        assert_eq!(tracker.open_count(), 1);
        let later = Utc::now() + ChronoDuration::hours(5);
        tracker.prune_stale(later, DEFAULT_UNRESOLVED_STALE_SECS).unwrap();
        assert_eq!(tracker.open_count(), 1, "escalations last longer than 2 hours");
        // Real activity closes it.
        stuck.active_at = Some((Utc::now() + ChronoDuration::seconds(5)).to_rfc3339());
        tracker.sync_with_sessions(&[stuck]).unwrap();
        assert_eq!(tracker.open_count(), 0);
    }

    #[test]
    fn expiry_is_not_a_dismissal() {
        let dir = tempfile::tempdir().unwrap();
        let tracker = UnresolvedTracker::for_vault(dir.path());
        tracker.record_open(3, "demo", "Task 3", "Go ahead?").unwrap();
        assert!(tracker.expire(3, "expired (stale idle)").unwrap());
        assert!(!tracker.is_dismissed_active(3));
        let again = tracker.record_open(3, "demo", "Task 3", "Go ahead now?").unwrap();
        assert_eq!(again.status, UnresolvedStatus::Open);
        tracker.dismiss(3, "user").unwrap();
        let held = tracker.record_open(3, "demo", "Task 3", "Go ahead now?").unwrap();
        assert_eq!(held.status, UnresolvedStatus::Dismissed);
    }
}
