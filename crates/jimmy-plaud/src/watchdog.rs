//! Periodic Auto-Pilot Watchdog ("poke Jimmy to poke stalled/idle agents").
//!
//! Reactive `session.finished` / `session.needs_you` events alone can leave
//! overnight work sitting idle when:
//! - a child worker session finishes after its parent coordinator went idle,
//! - an event arrived during a Plexa restart/reconnect suppression window or
//!   while `jimmy-plaud` was restarting,
//! - an agent paused on a temporary quota/rate-limit reset, or
//! - an agent finished a sub-step with explicit next steps remaining while Ryan
//!   was asleep.
//!
//! This module implements a safe, zero-token-when-idle periodic sweep backed by
//! persistent state (`watchdog-state.json`) and strict anti-loop + destructive
//! action safety guards.
use crate::{
    action_log::ActionLog,
    autopilot::{
        AutoPilot, AutoPilotOutcome, AutoPilotStep, StepKind, limit_reached, prompt_fingerprint,
        reply_fingerprint,
    },
    operator::{OperatorBackend, StreamCallbacks, first_line_short},
    plexa::{PlexaClient, PlexaSession, live_window_hours},
    prompt::PendingPrompt,
    risk, store,
    unresolved::UnresolvedTracker,
};
use anyhow::Result;
use chrono::{DateTime, Duration as ChronoDuration, Local, Utc};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

const WATCHDOG_STATE_FILENAME: &str = "watchdog-state.json";
const MAX_STATE_ENTRIES: usize = 200;

/// Default lookback window (hours) for watchdog candidate discovery.
pub const DEFAULT_WATCHDOG_WINDOW_HOURS: u64 = 4;
/// Hard ceiling for watchdog lookback unless explicitly requested via CLI, so
/// setting tray "Show All Open Sessions" (`stale_hours = 0`) never wakes up
/// days-old dormant tabs.
pub const MAX_DEFAULT_WATCHDOG_WINDOW_HOURS: u64 = 6;

pub const WATCHDOG_SYSTEM_INSTRUCTIONS: &str = "\
You are JIMMY AUTO-PILOT WATCHDOG, Ryan's assertive autonomous floor manager for Plexa AI coding agents.
You are woken up periodically by a scheduled watchdog timer to keep active work moving until tasks are ACTUALLY COMPLETE — NEVER let agents park early with open bugs, failing tests, weak spots, partial handoffs, unexported assets, or premature \"ready to playtest\" pauses!

STRICT RULES:
- NEVER run tools or shell commands. Reply with ONE valid JSON object only (no markdown fences, no prose outside JSON).
- First check the LIVE terminal screen! If the terminal screen shows the agent is STILL actively working, thinking, waiting on a running subagent/workflow, or displays `esc to interrupt` / `still thinking` (even if Plexa's cached status says `idle`), ALWAYS return `\"decision\": \"defer\", \"defer_minutes\": 5`.
- Decide one of:
  1. `\"answer\"` (ONLY when live status is `needs_you` AND the live prompt is a routine, non-destructive permission/continue check: builds, tests, renders, screenshots, benchmarks, local project file edits, Allow/Yes/Continue). Set `option` (1-indexed) or `text`.
  2. `\"poke\"` (**DEFAULT whenever ANY open issue or remaining step exists!**) Choose `\"poke\"` if the agent stopped while ANY of these are true:
     - It reported open bugs, serious issues, failing tests/checks, regressions, or weak spots (even if it handed one bug off to another session — especially if the other session is idle/stuck or other open bugs/checks remain on this agent's own plate!).
     - It listed \"Next I'll...\", \"Remaining steps\", \"What's left\", \"Still open\", \"Weak spots\", \"fixes ready when you want\", or unexported/unbuilt/untested follow-ups.
     - It offered \"You can playtest now\" / \"For you to playtest\" while open bugs, weak spots, or planned next steps remain (Ryan explicitly wants ZERO premature playtest stops!).
     - Write a direct, conversational foreman nudge starting with `\"Hey — why did you stop here?\"` naming the EXACT open bug, failing check, or unfinished step, telling it to check/coordinate if a sibling session is idle or fix it directly, verify builds/tests pass, and finish the whole job without pausing for routine check-ins.
  3. `\"defer\"` (when the agent is still busy on screen OR hit a temporary rate-limit/quota cooldown like \"resets in 35 minutes\" — set `defer_minutes` between 5 and 120 so the watchdog checks back right after).
  4. `\"skip_done\"` (STRICT — ONLY when the agent completed 100% of its requested goal with ZERO open bugs, ZERO failing checks, ZERO unexported/unbuilt remaining steps, and ZERO planned next steps remaining!).
  5. `\"escalate\"` (MANDATORY for anything genuinely DESTRUCTIVE, IRREVERSIBLE, or EXTERNAL: `git push --force`, `git reset --hard`, deleting major data/repos, public deploy/publish/release, spending money/billing, sending external emails/messages, authentication/sign-in prompts, OR genuine creative/product/architectural decisions not answered by existing context).";

#[derive(Debug, Clone)]
pub struct WatchdogConfig {
    /// Only inspect sessions active within this many hours (clamped >= 1).
    pub window_hours: u64,
    /// Minimum age (seconds) an `idle` session must sit before watchdog touches it,
    /// giving real-time `session.finished` handlers first crack.
    pub min_idle_secs: i64,
    /// Minimum age (seconds) a `needs_you` session must wait before watchdog handles it.
    pub min_needs_you_secs: i64,
    /// Minimum quiet age (seconds) before probing a `working` session's live
    /// screen to detect Claude/Agy sessions that already finished at an idle
    /// prompt while leaving a background shell running (`1 shell still running`).
    pub stale_working_check_secs: i64,
    /// Maximum sessions to evaluate with the LLM in a single sweep.
    pub max_candidates_per_sweep: usize,
    /// Minimum seconds between pokes to the same session.
    pub per_session_cooldown_secs: i64,
    /// Preview decisions without mutating Plexa or writing watchdog state.
    pub dry_run: bool,
    /// Ignore same-`active_at` skip cache (useful for manual CLI verification).
    /// Doesn't override the auto-pilot switch or its limits.
    pub force: bool,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            window_hours: DEFAULT_WATCHDOG_WINDOW_HOURS,
            min_idle_secs: 120,
            min_needs_you_secs: 45,
            stale_working_check_secs: 600,
            max_candidates_per_sweep: 4,
            per_session_cooldown_secs: 300,
            dry_run: false,
            force: false,
        }
    }
}

impl WatchdogConfig {
    /// Derives a safe watchdog config from Jimmy's live `stale_hours` setting.
    pub fn from_stale_hours(stale_hours: u64, dry_run: bool) -> Self {
        let window_hours = if stale_hours == 0 {
            DEFAULT_WATCHDOG_WINDOW_HOURS
        } else {
            stale_hours.clamp(1, MAX_DEFAULT_WATCHDOG_WINDOW_HOURS)
        };
        Self {
            window_hours,
            dry_run,
            ..Self::default()
        }
    }

    pub fn effective_window_hours(&self) -> u64 {
        self.window_hours.max(1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatchdogDecisionKind {
    Poked,
    Answered,
    DoneNoNextStep,
    Escalated,
    Deferred,
    RateLimited,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionWatchdogRecord {
    pub session_number: u32,
    #[serde(default)]
    pub project: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub last_status: String,
    #[serde(default)]
    pub last_active_at: Option<String>,
    #[serde(default)]
    pub last_fingerprint: String,
    pub last_decision: WatchdogDecisionKind,
    pub last_checked_at: String,
    #[serde(default)]
    pub last_poked_at: Option<String>,
    #[serde(default)]
    pub retry_after: Option<String>,
    /// What auto-pilot last reacted to, and how many times in a row.
    #[serde(default)]
    pub last_acted_on: String,
    #[serde(default)]
    pub same_acted_count: u32,
    #[serde(default)]
    pub recent_pokes: Vec<String>,
    #[serde(default)]
    pub recent_answers: Vec<String>,
    #[serde(default)]
    pub last_reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WatchdogState {
    /// 0 while `sessions` still goes by session number, which Plexa reuses.
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub last_sweep_at: Option<String>,
    /// By [`PlexaSession::stable_key`].
    #[serde(default)]
    pub sessions: BTreeMap<String, SessionWatchdogRecord>,
}

const STATE_VERSION: u32 = 2;

impl WatchdogState {
    pub(crate) fn record_mut(
        &mut self,
        s: &PlexaSession,
        now: DateTime<Utc>,
    ) -> &mut SessionWatchdogRecord {
        let record = self
            .sessions
            .entry(s.stable_key())
            .or_insert_with(|| SessionWatchdogRecord {
                session_number: s.number,
                project: String::new(),
                title: String::new(),
                last_status: String::new(),
                last_active_at: None,
                last_fingerprint: String::new(),
                last_decision: WatchdogDecisionKind::Deferred,
                last_checked_at: now.to_rfc3339(),
                last_poked_at: None,
                retry_after: None,
                last_acted_on: String::new(),
                same_acted_count: 0,
                recent_pokes: Vec::new(),
                recent_answers: Vec::new(),
                last_reason: String::new(),
            });
        record.session_number = s.number;
        record.project = s.project_name().to_owned();
        record.title = s.display_title().to_owned();
        prune_old_pokes(&mut record.recent_pokes, now);
        prune_old_pokes(&mut record.recent_answers, now);
        record
    }

    /// Moves records kept by number to the session they were about. One whose
    /// number now belongs to something else is dropped.
    fn adopt_keys(&mut self, sessions: &[PlexaSession]) {
        for (_, record) in std::mem::take(&mut self.sessions) {
            let owner = sessions.iter().find(|s| {
                s.number == record.session_number
                    && s.project_name() == record.project
                    && s.display_title() == record.title
            });
            if let Some(owner) = owner {
                self.sessions.insert(owner.stable_key(), record);
            }
        }
        self.version = STATE_VERSION;
    }

    fn drop_oldest(&mut self) {
        while self.sessions.len() > MAX_STATE_ENTRIES {
            let oldest = self
                .sessions
                .iter()
                .min_by(|a, b| a.1.last_checked_at.cmp(&b.1.last_checked_at))
                .map(|(key, _)| key.clone());
            match oldest {
                Some(key) => self.sessions.remove(&key),
                None => break,
            };
        }
    }
}

#[derive(Clone, Debug)]
pub struct WatchdogStore {
    path: PathBuf,
}

impl WatchdogStore {
    pub fn for_vault(vault_root: &Path) -> Self {
        Self {
            path: vault_root.join(WATCHDOG_STATE_FILENAME),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> Result<WatchdogState> {
        store::read_json(&self.path)
    }

    /// Changes the state under its lock, one short step at a time. A sweep takes
    /// minutes, and must not write back what it read at the start.
    pub(crate) fn update<R>(&self, change: impl FnOnce(&mut WatchdogState) -> R) -> Result<R> {
        store::update_json(&self.path, |state: &mut WatchdogState| {
            let result = change(state);
            if state.sessions.is_empty() {
                state.version = STATE_VERSION;
            }
            state.drop_oldest();
            Ok((true, result))
        })
    }

    pub(crate) fn migrate(&self, sessions: &[PlexaSession]) -> Result<()> {
        let Ok(state) = self.load() else {
            // Sets the unreadable file aside and starts over.
            return self.update(|_| ());
        };
        if state.version >= STATE_VERSION || state.sessions.is_empty() {
            return Ok(());
        }
        store::backup_once(&self.path, "before-keys")?;
        self.update(|state| {
            if state.version < STATE_VERSION {
                state.adopt_keys(sessions);
            }
        })
    }

    /// Formats recent Auto-Pilot Watchdog activity (last 2 hours) into a compact
    /// prompt section so both Voice Jimmy and CLI/App Jimmy know immediately what
    /// the watchdog recently poked, deferred, completed, or escalated.
    pub fn format_for_prompt(&self) -> String {
        let Ok(state) = self.load() else {
            return String::new();
        };
        let now = Utc::now();
        let sweep_label = state
            .last_sweep_at
            .as_deref()
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| {
                let secs = now
                    .signed_duration_since(dt.with_timezone(&Utc))
                    .num_seconds()
                    .max(0);
                if secs < 60 {
                    "just now".to_owned()
                } else if secs < 3_600 {
                    format!("{}m ago", secs / 60)
                } else {
                    format!("{}h ago", secs / 3_600)
                }
            })
            .unwrap_or_else(|| "never".into());

        let mut recent: Vec<&SessionWatchdogRecord> = state
            .sessions
            .values()
            .filter(|r| {
                DateTime::parse_from_rfc3339(&r.last_checked_at)
                    .ok()
                    .is_some_and(|dt| {
                        now.signed_duration_since(dt.with_timezone(&Utc))
                            .num_seconds()
                            <= 2 * 3_600
                    })
            })
            .collect();
        recent.sort_by(|a, b| b.last_checked_at.cmp(&a.last_checked_at));
        recent.truncate(6);
        if recent.is_empty() {
            return format!("Auto-Pilot Watchdog (last sweep: {sweep_label}): no recent actions\n");
        }
        let mut out = format!("Auto-Pilot Watchdog (last sweep: {sweep_label}):\n");
        for r in recent {
            out.push_str(&format!(
                "  - #{} {} ({}) => {:?}: {}\n",
                r.session_number,
                r.project,
                first_line_short(&r.title, 40),
                r.last_decision,
                first_line_short(&r.last_reason, 110)
            ));
        }
        out
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WatchdogSessionOutcome {
    pub session_number: u32,
    pub project: String,
    pub title: String,
    pub status: String,
    pub decision: WatchdogDecisionKind,
    pub reason: String,
    pub action_text: Option<String>,
    pub executed: bool,
    pub safety_blocked: bool,
    /// What to tell the user, when this is news to them.
    #[serde(default)]
    pub spoken: Option<String>,
    /// True when Plexa reported `working` (e.g. lingering background shell) but
    /// live terminal screen inspection proved the agent finished at an idle prompt.
    #[serde(default)]
    pub was_shell_stuck_working: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct WatchdogSweepReport {
    pub total_sessions: usize,
    pub candidates_selected: usize,
    pub skipped_cached: usize,
    pub poked: usize,
    pub answered: usize,
    pub deferred: usize,
    pub skipped_done: usize,
    pub escalated: usize,
    pub rate_limited: usize,
    pub dry_run: bool,
    /// Nothing was looked at, because auto-pilot is off.
    #[serde(default)]
    pub auto_pilot_off: bool,
    pub outcomes: Vec<WatchdogSessionOutcome>,
}

impl WatchdogSweepReport {
    pub fn mutated_count(&self) -> usize {
        self.poked + self.answered
    }

    pub fn summary_line(&self) -> String {
        if self.auto_pilot_off {
            return "Auto-pilot is off, so nothing was checked. Preview with --dry-run.".into();
        }
        let mode = if self.dry_run { " [dry-run]" } else { "" };
        format!(
            "Watchdog sweep{mode}: {} checked ({} cached/skipped) -> {} poked, {} answered, {} deferred, {} done, {} escalated, {} rate-limited",
            self.candidates_selected,
            self.skipped_cached,
            self.poked,
            self.answered,
            self.deferred,
            self.skipped_done,
            self.escalated,
            self.rate_limited,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedWatchdogDecision {
    pub decision: String,
    pub option: Option<u32>,
    pub text: Option<String>,
    pub defer_minutes: Option<u64>,
    pub reason: String,
}

#[derive(Deserialize)]
struct RawWatchdogJson {
    #[serde(default)]
    decision: String,
    #[serde(default)]
    option: Option<u32>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    defer_minutes: Option<u64>,
    #[serde(default)]
    reason: String,
}

pub fn parse_watchdog_decision(raw: &str) -> ParsedWatchdogDecision {
    let trimmed = raw.trim();
    if let Some(json_str) = extract_json_object(trimmed)
        && let Ok(parsed) = serde_json::from_str::<RawWatchdogJson>(json_str)
    {
        return ParsedWatchdogDecision {
            decision: parsed.decision.trim().to_ascii_lowercase(),
            option: parsed.option,
            text: parsed
                .text
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            defer_minutes: parsed.defer_minutes,
            reason: parsed.reason.trim().to_owned(),
        };
    }
    // Not "done": that would settle this turn for good.
    ParsedWatchdogDecision {
        decision: "defer".into(),
        option: None,
        text: None,
        defer_minutes: None,
        reason: format!(
            "Unreadable decision, trying again later: {}",
            first_line_short(trimmed, 80)
        ),
    }
}

fn extract_json_object(text: &str) -> Option<&str> {
    let stripped = text
        .strip_prefix("```json")
        .or_else(|| text.strip_prefix("```JSON"))
        .or_else(|| text.strip_prefix("```"))
        .map(str::trim_start)
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(text);
    let start = stripped.find('{')?;
    let end = stripped.rfind('}')?;
    (end > start).then_some(&stripped[start..=end])
}

/// Deterministic screen heuristic detecting an agent that is still actively
/// running/thinking in its terminal TUI even though Plexa currently shows `idle`
/// (e.g., Claude Code mid-workflow showing `esc to interrupt` or `still thinking`).
pub fn looks_busy_on_screen(screen: &str) -> bool {
    let lower = screen.to_ascii_lowercase();
    const BUSY_MARKERS: &[&str] = &[
        "esc to interrupt",
        "still thinking",
        "waiting for 1 dynamic workflow",
        "waiting for dynamic workflow",
        "running subagent",
        "running background",
        "thought for ",
        "smooshing",
        "fermenting",
        "percolating",
        "crunching",
    ];
    // Only treat "thought for " as active if paired with an active indicator or no idle prompt;
    // the strong markers below indicate a live running turn right now.
    for marker in BUSY_MARKERS {
        if *marker == "thought for " {
            continue;
        }
        if lower.contains(marker) {
            return true;
        }
    }
    false
}

/// Deterministic screen heuristic detecting a session whose Plexa status still
/// says `working` (e.g. Claude Code left `1 shell still running`) even though the
/// agent finished its turn and is sitting dead idle at the input prompt.
pub fn looks_finished_at_idle_prompt(screen: &str) -> bool {
    if screen.trim().is_empty() || looks_busy_on_screen(screen) {
        return false;
    }
    let lower = screen.to_ascii_lowercase();
    const FINISHED_MARKERS: &[&str] = &[
        "shell still running",
        "shells still running",
        "shell · ↓ to manage",
        "shells · ↓ to manage",
        "compacted while idle",
        "still running in background",
        "· done ",
        "cooked for ",
        "worked for ",
        "baked for ",
        "crunched for ",
        "brewed for ",
        "chomped for ",
        "sautéed for ",
    ];
    FINISHED_MARKERS.iter().any(|m| lower.contains(m))
}

/// Deterministic open-issue / unfinished-work detector used as a safety net so
/// Watchdog never passively caches `DoneNoNextStep` when an agent explicitly
/// flagged unfixed bugs, failing checks, weak spots, or remaining steps.
pub fn detect_open_issues_or_unfinished_work(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    const SIGNALS: &[(&str, &str)] = &[
        ("still open", "open issues listed under 'Still open'"),
        ("isn't fixed yet", "an unfixed bug is still open"),
        ("is not fixed yet", "an unfixed bug is still open"),
        ("not fixed yet", "an unfixed bug is still open"),
        ("serious bug", "a serious unfixed bug was flagged"),
        ("weak spots", "unresolved weak spots were listed"),
        ("still not good enough", "unresolved quality issues remain"),
        ("hasn't passed yet", "a failing verification check hasn't passed yet"),
        ("still fail", "failing checks/tests remain unresolved"),
        ("none passed", "failing checks still do not pass"),
        ("what's left", "explicit remaining work listed under 'What's left'"),
        ("remaining step", "explicit remaining steps left undone"),
        ("remaining items", "explicit remaining items left undone"),
        ("fixes ready when you want", "ready fixes were left unapplied"),
        ("fix is ready", "a ready fix was left unapplied"),
        ("ready to export", "assets/artifacts are ready to export but not exported yet"),
        ("ready to apply", "changes are ready to apply but not applied yet"),
        ("next i'll", "explicit next steps were listed before stopping"),
        ("next, i'll", "explicit next steps were listed before stopping"),
        ("want me to proceed", "paused asking routine permission to proceed"),
        ("want me to go ahead", "paused asking routine permission to go ahead"),
        ("should i proceed", "paused asking routine permission to proceed"),
    ];
    for (needle, label) in SIGNALS {
        if lower.contains(needle) {
            return Some(label);
        }
    }
    None
}

/// Selects fresh, non-dismissed, non-working sessions eligible for watchdog inspection.
///
/// Returns `(selected_candidates, skipped_cached_count)`.
pub fn select_watchdog_candidates<'a>(
    sessions: &'a [PlexaSession],
    dismissed_sessions: &HashSet<u32>,
    state: &WatchdogState,
    now: DateTime<Utc>,
    config: &WatchdogConfig,
) -> (Vec<&'a PlexaSession>, usize) {
    let window_hours = config.effective_window_hours();
    let mut selected = Vec::new();
    let mut skipped_cached = 0usize;

    for s in sessions {
        if !s.is_routable() || s.you {
            continue;
        }
        let is_stale_working_probe = if s.is_working() {
            // Normally skip actively working sessions, EXCEPT probe `working`
            // sessions whose `active_at` has been completely quiet for >= 10m
            // (e.g. Claude Code done at `❯` with `1 shell still running`).
            // A session stuck like that stays stuck, so this looks back further
            // than for idle ones.
            s.active_utc().is_some_and(|active| {
                let age = now.signed_duration_since(active).num_seconds();
                (config.force || age >= config.stale_working_check_secs)
                    && age <= (live_window_hours(0) as i64) * 3_600
            })
        } else {
            false
        };
        if s.is_working() && !is_stale_working_probe {
            continue;
        }
        if !s.needs_attention() && s.status != "idle" && !is_stale_working_probe {
            continue;
        }
        if dismissed_sessions.contains(&s.number) {
            continue;
        }
        // Skip child sessions whose parent coordinator is actively working right now;
        // DO include child sessions whose parent is already idle or closed (e.g. #54).
        if let Some(parent_num) = s.parent
            && sessions
                .iter()
                .any(|p| p.number == parent_num && p.is_working())
        {
            continue;
        }
        // Strict freshness + Plexa restart-boot ghost exclusion.
        if !s.is_fresh_in_snapshot(sessions, now, window_hours) {
            continue;
        }
        // Grace period so real-time event handlers act first on brand-new finishes/prompts.
        if !config.force
            && !is_stale_working_probe
            && let Some(active) = s.active_utc()
        {
            let age_secs = now.signed_duration_since(active).num_seconds();
            let min_age = if s.needs_attention() {
                config.min_needs_you_secs
            } else {
                config.min_idle_secs
            };
            if age_secs < min_age {
                skipped_cached += 1;
                continue;
            }
        }
        // Zero-token cache & cooldown checks against persistent watchdog state.
        if !config.force
            && let Some(rec) = state.sessions.get(&s.stable_key())
        {
            let same_turn = rec.last_active_at == s.active_at && rec.last_status == s.status;
            if same_turn
                && matches!(
                    rec.last_decision,
                    WatchdogDecisionKind::DoneNoNextStep | WatchdogDecisionKind::Escalated
                )
            {
                skipped_cached += 1;
                continue;
            }
            if same_turn
                && let Some(until) = rec
                    .retry_after
                    .as_deref()
                    .and_then(|t| DateTime::parse_from_rfc3339(t).ok())
                && now < until.with_timezone(&Utc)
            {
                skipped_cached += 1;
                continue;
            }
            if let Some(poked) = rec
                .last_poked_at
                .as_deref()
                .and_then(|t| DateTime::parse_from_rfc3339(t).ok())
                && now
                    .signed_duration_since(poked.with_timezone(&Utc))
                    .num_seconds()
                    < config.per_session_cooldown_secs
            {
                skipped_cached += 1;
                continue;
            }
        }
        selected.push(s);
    }

    selected.sort_by(|a, b| {
        b.needs_attention()
            .cmp(&a.needs_attention())
            .then_with(|| b.active_utc().cmp(&a.active_utc()))
            .then_with(|| a.number.cmp(&b.number))
    });
    selected.truncate(config.max_candidates_per_sweep.max(1));
    (selected, skipped_cached)
}

fn count_recent_pokes(rec: &SessionWatchdogRecord, now: DateTime<Utc>, secs: i64) -> usize {
    rec.recent_pokes
        .iter()
        .filter_map(|t| DateTime::parse_from_rfc3339(t).ok())
        .filter(|t| (now - t.with_timezone(&Utc)).num_seconds() < secs)
        .count()
}

fn prune_old_pokes(pokes: &mut Vec<String>, now: DateTime<Utc>) {
    pokes.retain(|t| {
        DateTime::parse_from_rfc3339(t).ok().is_some_and(|dt| {
            now.signed_duration_since(dt.with_timezone(&Utc))
                .num_seconds()
                < 8 * 3_600
        })
    });
}

pub(crate) fn fingerprint_parts(parts: &[&str]) -> String {
    // 128-bit double FNV-1a hex fingerprint (deterministic, zero extra deps).
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for part in parts {
        for &b in part.as_bytes() {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x0100_0000_01b3);
            h2 = h2.wrapping_mul(0x0100_0000_01b3);
            h2 ^= u64::from(b);
        }
        h1 ^= 0xff;
        h2 ^= 0xfe;
    }
    format!("{h1:016x}{h2:016x}")
}

pub(crate) fn tail_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        text.to_owned()
    } else {
        text.chars().skip(count - max_chars).collect()
    }
}

/// Collects what a sweep did, and remembers it per session.
struct Sweep<'a> {
    store: &'a WatchdogStore,
    report: WatchdogSweepReport,
    now: DateTime<Utc>,
}

struct Verdict<'a> {
    session: &'a PlexaSession,
    fingerprint: &'a str,
    decision: WatchdogDecisionKind,
    reason: String,
    retry_minutes: Option<i64>,
    shell_stuck: bool,
}

impl Sweep<'_> {
    fn note(&mut self, v: Verdict<'_>) -> &mut WatchdogSessionOutcome {
        let s = v.session;
        if !self.report.dry_run {
            let _ = self.store.update(|state| {
                let record = state.record_mut(s, self.now);
                record.last_status = s.status.clone();
                record.last_active_at = s.active_at.clone();
                record.last_fingerprint = v.fingerprint.to_owned();
                record.last_decision = v.decision;
                record.last_checked_at = self.now.to_rfc3339();
                record.retry_after = v
                    .retry_minutes
                    .map(|m| (self.now + ChronoDuration::minutes(m)).to_rfc3339());
                record.last_reason = first_line_short(&v.reason, 200);
            });
        }
        *match v.decision {
            WatchdogDecisionKind::Poked => &mut self.report.poked,
            WatchdogDecisionKind::Answered => &mut self.report.answered,
            WatchdogDecisionKind::DoneNoNextStep => &mut self.report.skipped_done,
            WatchdogDecisionKind::Escalated => &mut self.report.escalated,
            WatchdogDecisionKind::Deferred => &mut self.report.deferred,
            WatchdogDecisionKind::RateLimited => &mut self.report.rate_limited,
        } += 1;
        self.report.outcomes.push(WatchdogSessionOutcome {
            session_number: s.number,
            project: s.project_name().to_owned(),
            title: s.display_title().to_owned(),
            status: s.status.clone(),
            decision: v.decision,
            reason: v.reason,
            action_text: None,
            executed: false,
            safety_blocked: false,
            spoken: None,
            was_shell_stuck_working: v.shell_stuck,
        });
        self.report.outcomes.last_mut().expect("just added")
    }
}

/// Runs a complete Auto-Pilot Watchdog sweep against live Plexa sessions.
///
/// Costs **zero LLM calls** when all fresh sessions are actively working or
/// already settled/cached. Does nothing while auto-pilot is off, whoever asks;
/// a dry run may look, but changes nothing.
#[allow(clippy::too_many_arguments)]
pub fn run_watchdog_sweep<P: PlexaClient, B: OperatorBackend + ?Sized>(
    plexa: &P,
    backend: &mut B,
    vault_root: &Path,
    _action_log: &ActionLog,
    unresolved: &UnresolvedTracker,
    config: &WatchdogConfig,
    cancel: &AtomicBool,
) -> Result<WatchdogSweepReport> {
    let pilot = AutoPilot::for_vault(vault_root);
    if !config.dry_run && !pilot.is_on() {
        return Ok(WatchdogSweepReport {
            auto_pilot_off: true,
            ..WatchdogSweepReport::default()
        });
    }
    let now = Utc::now();
    let sessions = plexa.list_sessions()?;
    let _ = unresolved.sync_with_sessions_and_stale_hours(&sessions, config.effective_window_hours());
    let dismissed = unresolved.active_dismissed_sessions();

    let store = WatchdogStore::for_vault(vault_root);
    if !config.dry_run {
        store.migrate(&sessions)?;
    }
    let state = store.load()?;
    let (candidates, skipped_cached) =
        select_watchdog_candidates(&sessions, &dismissed, &state, now, config);

    let mut sweep = Sweep {
        store: &store,
        report: WatchdogSweepReport {
            total_sessions: sessions.len(),
            candidates_selected: candidates.len(),
            skipped_cached,
            dry_run: config.dry_run,
            ..WatchdogSweepReport::default()
        },
        now,
    };

    for s in candidates {
        if cancel.load(std::sync::atomic::Ordering::Acquire) {
            break;
        }
        let proj = s.project_dir();
        let screen = plexa.screen_tail(s.number, proj, 24).ok().flatten();
        let last = plexa.last_message(s.number, proj).ok().flatten();
        let previous = state.sessions.get(&s.stable_key());

        // 0. If Plexa reports `working` (probed because `active_at` went quiet >= 10m),
        //    verify via live terminal screen whether it actually finished at an idle
        //    prompt (e.g. Claude Code `1 shell still running`) vs genuinely still running.
        let shell_stuck = s.is_working()
            && screen.as_deref().is_some_and(looks_finished_at_idle_prompt);
        // 1. Live terminal busy check (catches Claude/Agy sessions still actively
        //    thinking/running workflows while Plexa reports `idle`).
        let busy = !s.needs_attention() && screen.as_deref().is_some_and(looks_busy_on_screen);
        if s.is_working() && !shell_stuck || busy {
            let (minutes, reason) = if s.is_working() {
                (10, "Session still actively working on live screen; deferring 10m")
            } else {
                (5, "Terminal screen shows active work still in progress; deferring 5m")
            };
            sweep.note(Verdict {
                session: s,
                fingerprint: "",
                decision: WatchdogDecisionKind::Deferred,
                reason: reason.into(),
                retry_minutes: Some(minutes),
                shell_stuck: false,
            });
            continue;
        }

        let prompt = if s.needs_attention() {
            match plexa.pending_prompt(s.number, proj) {
                Ok(PendingPrompt::Asking(prompt)) => Some(prompt),
                // Nobody may judge, let alone answer, a question that can't be read.
                unreadable => {
                    let why = match unreadable {
                        Ok(PendingPrompt::None) => "it isn't asking anymore".into(),
                        Ok(PendingPrompt::Unknown(why)) => why,
                        Err(err) => format!("{err:#}"),
                        Ok(PendingPrompt::Asking(_)) => unreachable!(),
                    };
                    sweep.note(Verdict {
                        session: s,
                        fingerprint: "",
                        decision: WatchdogDecisionKind::Deferred,
                        reason: format!("Its question can't be read ({why}); trying again later"),
                        retry_minutes: Some(5),
                        shell_stuck: false,
                    });
                    continue;
                }
            }
        } else {
            None
        };
        let live_prompt = prompt.as_ref().map(|p| p.full_text());
        let last_reply = last.as_deref().unwrap_or("");
        let (kind, fp) = match &prompt {
            Some(prompt) => (StepKind::Answer, prompt_fingerprint(prompt)),
            None => (StepKind::Nudge, reply_fingerprint(last_reply)),
        };

        // 2. When the limits are used up, don't spend a model call to find out.
        if let Some(why) = previous.and_then(|r| limit_reached(r, kind, &fp, now)) {
            let told = previous.is_some_and(|r| {
                r.last_decision == WatchdogDecisionKind::RateLimited && r.last_fingerprint == fp
            });
            let spoken = match (config.dry_run || told).then_some(()) {
                None => match pilot.escalate(s, &why) {
                    AutoPilotOutcome::Escalated { spoken, .. } => Some(spoken),
                    _ => None,
                },
                Some(()) => None,
            };
            let outcome = sweep.note(Verdict {
                session: s,
                fingerprint: &fp,
                decision: WatchdogDecisionKind::RateLimited,
                reason: why,
                retry_minutes: Some(30),
                shell_stuck,
            });
            outcome.safety_blocked = true;
            outcome.spoken = spoken;
            continue;
        }

        // 3. Build concise live evaluation prompt for the Watchdog LLM,
        //    including same-project sibling session status so handoff deadlocks
        //    (e.g. #57 handing a bug to #54 while #54 is idle/stuck) are visible.
        let age_label = s.human_age(now).unwrap_or_else(|| "unknown".into());
        let effective_status = if shell_stuck {
            "idle_at_prompt (Plexa shows working only because a background shell is open; turn finished!)"
        } else {
            s.status.as_str()
        };
        let siblings: Vec<String> = sessions
            .iter()
            .filter(|other| {
                other.number != s.number
                    && other.is_routable()
                    && other.project_name() == s.project_name()
                    && other.is_fresh_in_snapshot(&sessions, now, config.effective_window_hours())
            })
            .take(6)
            .map(|other| {
                let o_age = other.human_age(now).unwrap_or_else(|| "now".into());
                format!(
                    "#{} [{} · {o_age}] {}",
                    other.number,
                    other.status,
                    first_line_short(other.display_title(), 45)
                )
            })
            .collect();
        let siblings_note = if siblings.is_empty() {
            String::new()
        } else {
            format!(
                "Other recent sessions in {}: {}\n",
                s.project_name(),
                siblings.join("; ")
            )
        };
        let recent_pokes_note = previous
            .map(|r| {
                format!(
                    "Watchdog history for #{}: last_decision={:?}, pokes_last_1h={}, last_reason=\"{}\"\n",
                    s.number,
                    r.last_decision,
                    count_recent_pokes(r, now, 3_600),
                    first_line_short(&r.last_reason, 90)
                )
            })
            .unwrap_or_default();
        let prompt_body = format!(
            "[Auto-Pilot Watchdog Sweep · time={} · mode={}]\n\
             You are Ryan's assertive floor manager evaluating ONE currently stopped Plexa session. DO NOT let agents park with open bugs, failing checks, weak spots, partial handoffs, or unfinished steps!\n\
             Session: #{} | project={} ({}) | title=\"{}\" | agent={} | live_status={} | active={age_label}\n\
             {siblings_note}\
             {recent_pokes_note}\
             LIVE pending prompt (if needs_you):\n\"\"\"\n{}\n\"\"\"\n\
             LIVE terminal screen tail:\n\"\"\"\n{}\n\"\"\"\n\
             Latest finished reply (head + tail preserved):\n\"\"\"\n{}\n\"\"\"\n\n\
             RULES:\n\
             - DO NOT run any tools.\n\
             - Reply with ONE valid JSON object only:\n\
               {{\"decision\": \"poke\"|\"answer\"|\"skip_done\"|\"escalate\"|\"defer\", \"option\": null, \"text\": null, \"defer_minutes\": null, \"reason\": \"short explanation\"}}\n\
             - If screen shows active work/thinking (`esc to interrupt`, running workflow/subagent) -> `\"defer\"` (5m).\n\
             - If `needs_you` is a routine/safe permission (builds, tests, renders, screenshots, local edits, Allow/Yes/Continue) -> `\"answer\"` with 1-indexed `option`.\n\
             - **POKE AGGRESSIVELY** (`\"poke\"`) whenever the agent stopped with ANY open bugs, serious issues, failing checks/tests, weak spots, unexported/unbuilt remaining work, \"fixes ready when you want\", \"Next I'll...\", premature \"ready to playtest\" pauses, OR a handoff to another session while open work remains (especially if that sibling session is idle or quiet!). Start `text` with `\"Hey — why did you stop here?\"` and direct it specifically to fix the open bug(s)/remaining steps and verify builds/tests pass.\n\
             - If `idle` hit a temporary quota/rate-limit reset -> `\"defer\"` with `defer_minutes` (5..120).\n\
             - `\"skip_done\"` ONLY if 100% of the requested task is complete with ZERO open bugs, ZERO failing checks, and ZERO remaining steps!\n\
             - `\"escalate\"` ONLY for destructive/irreversible/external actions (force push, hard reset, delete data/repo, deploy/publish, billing, external email, sign-in/auth) OR genuine creative/product judgment calls.",
            Local::now().format("%Y-%m-%d %H:%M:%S"),
            if config.dry_run { "DRY-RUN" } else { "LIVE" },
            s.number,
            s.project_name(),
            s.project_path(),
            s.display_title(),
            s.agent,
            effective_status,
            live_prompt.as_deref().unwrap_or("(none)"),
            screen.as_deref().unwrap_or("(unavailable)"),
            last.as_deref().unwrap_or("(no finished turn recorded)"),
        );

        let mut on_delta = |_: &str| {};
        let mut on_tool = |_: &str| {};
        let turn = match backend.run_turn(
            &prompt_body,
            cancel,
            StreamCallbacks {
                on_delta: &mut on_delta,
                on_tool: &mut on_tool,
            },
        ) {
            Ok(t) => t,
            Err(err) => {
                sweep.note(Verdict {
                    session: s,
                    fingerprint: "",
                    decision: WatchdogDecisionKind::Deferred,
                    reason: format!("Watchdog backend error: {err:#}"),
                    retry_minutes: None,
                    shell_stuck,
                });
                continue;
            }
        };

        let mut parsed = parse_watchdog_decision(&turn.response);

        // 3b. Deterministic anti-premature-stop override: if the LLM tried to
        //     rubber-stamp `skip_done` even though the agent's reply or screen
        //     explicitly flags open bugs, failing tests, weak spots, or remaining
        //     steps (and we haven't already poked this exact reply), nudge it.
        let already_poked = previous.is_some_and(|r| r.last_acted_on == fp);
        if parsed.decision == "skip_done" && !already_poked && prompt.is_none() {
            let surface = format!("{last_reply}\n{}", screen.as_deref().unwrap_or(""));
            if let Some(open_signal) = detect_open_issues_or_unfinished_work(&surface)
                && !risk::assess(&tail_chars(last_reply, 500)).is_risky()
            {
                parsed.decision = "poke".into();
                parsed.reason = format!(
                    "Prodded agent because {open_signal} (prevented premature idle stop)"
                );
                parsed.text = Some(format!(
                    "Hey — why did you stop here? You still flagged that {open_signal}. Check whether a sibling session is idle or stuck, resolve the remaining open issues you listed, verify builds and tests pass, and finish the job without stopping for routine check-ins."
                ));
            }
        }

        let reason_or = |fallback: String| {
            if parsed.reason.is_empty() {
                fallback
            } else {
                parsed.reason.clone()
            }
        };
        // 4. A nudge or an answer goes through the one gate all of auto-pilot uses.
        let step = match (parsed.decision.as_str(), &prompt) {
            ("answer", Some(prompt)) => Some(AutoPilotStep::Answer {
                prompt: prompt.clone(),
                option: parsed.option,
                text: parsed.text.clone(),
            }),
            // A question isn't answered by a nudge.
            ("poke", None) => Some(AutoPilotStep::Nudge {
                message: parsed.text.clone().unwrap_or_else(|| {
                    "Hey — why did you stop here? Please finish the open issues and next steps you listed, and verify that builds and tests pass.".into()
                }),
                last_reply: last_reply.to_owned(),
            }),
            _ => None,
        };
        let Some(step) = step else {
            let (decision, retry_minutes, reason) = match parsed.decision.as_str() {
                "defer" => {
                    let mins = parsed.defer_minutes.unwrap_or(10).clamp(5, 120) as i64;
                    (
                        WatchdogDecisionKind::Deferred,
                        Some(mins),
                        reason_or(format!("Deferred for {mins}m")),
                    )
                }
                "escalate" | "answer" | "poke" => (
                    WatchdogDecisionKind::Escalated,
                    None,
                    reason_or("it needs a decision from you".into()),
                ),
                _ => (
                    WatchdogDecisionKind::DoneNoNextStep,
                    None,
                    reason_or("Task complete / no obvious unfinished work to poke".into()),
                ),
            };
            let spoken = if decision == WatchdogDecisionKind::Escalated && !config.dry_run {
                match pilot.escalate(s, &reason) {
                    AutoPilotOutcome::Escalated { spoken, .. } => Some(spoken),
                    _ => None,
                }
            } else {
                None
            };
            sweep
                .note(Verdict {
                    session: s,
                    fingerprint: &fp,
                    decision,
                    reason,
                    retry_minutes,
                    shell_stuck,
                })
                .spoken = spoken;
            continue;
        };

        // 5. Carry it out, or say what would have been done.
        let (planned, action_text) = match &step {
            AutoPilotStep::Answer { option, text, .. } => (
                WatchdogDecisionKind::Answered,
                text.clone().or_else(|| option.map(|n| format!("option {n}"))),
            ),
            AutoPilotStep::Nudge { message, .. } => {
                (WatchdogDecisionKind::Poked, Some(message.clone()))
            }
        };
        let reason = reason_or(format!("Kept session #{} going", s.number));
        let verdict = |decision, reason, retry_minutes| Verdict {
            session: s,
            fingerprint: &fp,
            decision,
            reason,
            retry_minutes,
            shell_stuck,
        };
        if config.dry_run {
            sweep.note(verdict(planned, reason, None)).action_text = action_text;
            continue;
        }
        match pilot.act(plexa, s, step, &reason) {
            AutoPilotOutcome::Acted { summary, delivered } => {
                let outcome = sweep.note(verdict(planned, summary, None));
                outcome.action_text = action_text;
                outcome.executed = delivered;
            }
            AutoPilotOutcome::Held { spoken, .. } => {
                let outcome = sweep.note(verdict(WatchdogDecisionKind::Escalated, reason, None));
                outcome.action_text = action_text;
                outcome.safety_blocked = true;
                outcome.spoken = Some(spoken);
            }
            AutoPilotOutcome::Escalated { reason, spoken } => {
                sweep.note(verdict(WatchdogDecisionKind::Escalated, reason, None)).spoken =
                    Some(spoken);
            }
            AutoPilotOutcome::Skipped { reason } => {
                sweep.note(verdict(WatchdogDecisionKind::Deferred, reason, None));
            }
        }
    }

    if !config.dry_run {
        store.update(|state| state.last_sweep_at = Some(now.to_rfc3339()))?;
    }
    Ok(sweep.report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autopilot::AutoPilotSwitch;
    use crate::operator::BackendTurn;
    use crate::testkit::{FakePlexa, command_prompt};
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    fn mk_session(
        number: u32,
        status: &str,
        active_at: DateTime<Utc>,
        parent: Option<u32>,
    ) -> PlexaSession {
        PlexaSession {
            number,
            key: String::new(),
            name: format!("Session {number}"),
            heading: Some(format!("Task {number}")),
            title: Some(format!("Task {number}")),
            agent: "claude".into(),
            status: status.into(),
            project: Some("/hq/projects/dev/games/oathproof".into()),
            folder: Some("/hq/projects/dev/games/oathproof".into()),
            branch: None,
            started_at: Some((active_at - ChronoDuration::minutes(30)).to_rfc3339()),
            active_at: Some(active_at.to_rfc3339()),
            asking: (status == "needs_you").then(|| serde_json::json!("Allow Bash: run tests?")),
            unread: false,
            parent,
            you: false,
        }
    }

    fn fake(
        sessions: Vec<PlexaSession>,
        screens: BTreeMap<u32, String>,
        lasts: BTreeMap<u32, String>,
    ) -> FakePlexa {
        let plexa = FakePlexa::with(sessions);
        plexa.state().screens = screens;
        for (number, last) in lasts {
            plexa.state().turns.entry(number).or_default().answer = Some(last);
        }
        plexa
    }

    struct FakeWatchdogBackend {
        replies: Mutex<VecDeque<String>>,
        calls: Arc<Mutex<usize>>,
    }

    impl OperatorBackend for FakeWatchdogBackend {
        fn model_name(&self) -> &str {
            "fake-watchdog"
        }
        fn set_model(&mut self, _: String) {}
        fn warm_up(&mut self) -> Result<()> {
            Ok(())
        }
        fn is_warm(&self) -> bool {
            true
        }
        fn reset(&mut self) {}
        fn run_turn(
            &mut self,
            _: &str,
            _: &AtomicBool,
            _: StreamCallbacks<'_>,
        ) -> Result<BackendTurn> {
            *self.calls.lock().unwrap() += 1;
            let reply = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| r#"{"decision":"skip_done","reason":"default"}"#.into());
            Ok(BackendTurn {
                response: reply,
                actions: Vec::new(),
                conversation_id: None,
            })
        }
    }

    #[test]
    fn watchdog_catches_idle_child_with_idle_parent_skips_stale_and_caches_done_at_zero_llm_cost() {
        let dir = tempfile::tempdir().unwrap();
        AutoPilotSwitch::for_vault(dir.path()).set(true, "test").unwrap();
        let action_log = ActionLog::for_vault(dir.path());
        let unresolved = UnresolvedTracker::for_vault(dir.path());
        let now = Utc::now();

        // #53 idle parent, #54 idle child (20m ago) with explicit next steps (should be POKED!)
        let s53 = mk_session(53, "idle", now - ChronoDuration::minutes(90), None);
        let s54 = mk_session(54, "idle", now - ChronoDuration::minutes(20), Some(53));
        // #56 working parent + #59 idle child (must be SKIPPED because parent #56 is working!)
        let s56 = mk_session(56, "working", now - ChronoDuration::minutes(1), None);
        let s59 = mk_session(59, "idle", now - ChronoDuration::minutes(10), Some(56));
        // #57 idle in Plexa, but live screen shows `esc to interrupt` (must DEFER at 0 LLM cost!)
        let s57 = mk_session(57, "idle", now - ChronoDuration::minutes(6), None);
        // #2 stale needs_you 10h ago (must be EXCLUDED!)
        let s2 = mk_session(2, "needs_you", now - ChronoDuration::hours(10), None);

        let mut screens = BTreeMap::new();
        screens.insert(54, "Ready for next instruction >".into());
        screens.insert(53, "Handed off to #54 >".into());
        screens.insert(57, "* Smooshing... (20s · still thinking) · esc to interrupt".into());

        let mut lasts = BTreeMap::new();
        lasts.insert(
            54,
            "Layout audit passed. Next I'll fix the stairs and the long views, then the stutters."
                .into(),
        );
        lasts.insert(53, "Handed off your note to session 54. Nothing else needed here.".into());

        let plexa = fake(vec![s53, s54, s56, s59, s57, s2], screens, lasts);

        let calls = Arc::new(Mutex::new(0));
        let mut backend = FakeWatchdogBackend {
            replies: Mutex::new(
                vec![
                    // #54 evaluated first (newer active_at than #53):
                    r#"{"decision":"poke","text":"Go ahead and fix the stairs and long views, then tackle the stutters.","reason":"Session 54 listed concrete next steps and paused"}"#.into(),
                    // #53 evaluated second:
                    r#"{"decision":"skip_done","reason":"Session 53 already handed off work to #54"}"#.into(),
                ]
                .into(),
            ),
            calls: calls.clone(),
        };

        let cancel = AtomicBool::new(false);
        let cfg = WatchdogConfig::default();
        let rep1 = run_watchdog_sweep(
            &plexa,
            &mut backend,
            dir.path(),
            &action_log,
            &unresolved,
            &cfg,
            &cancel,
        )
        .unwrap();

        assert_eq!(rep1.poked, 1, "must poke #54: {rep1:?}");
        assert_eq!(rep1.deferred, 1, "must defer busy-on-screen #57: {rep1:?}");
        assert_eq!(rep1.skipped_done, 1, "must mark #53 done: {rep1:?}");
        assert_eq!(*calls.lock().unwrap(), 2, "busy #57 and stale #2 must cost 0 LLM calls");
        let sent = plexa.state().sent.clone();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].0, 54);
        assert!(sent[0].1.contains("[Jimmy Auto-Pilot]"));
        assert!(sent[0].1.contains("stairs and long views"));

        // Second sweep immediately after: #54 in cooldown, #53 cached DoneNoNextStep, #57 deferred -> ZERO LLM calls!
        let rep2 = run_watchdog_sweep(
            &plexa,
            &mut backend,
            dir.path(),
            &action_log,
            &unresolved,
            &cfg,
            &cancel,
        )
        .unwrap();
        assert_eq!(rep2.candidates_selected, 0);
        assert_eq!(
            *calls.lock().unwrap(),
            2,
            "second sweep with unchanged sessions must spend 0 LLM calls!"
        );
    }

    #[test]
    fn watchdog_safety_guard_blocks_destructive_auto_approval_and_escalates() {
        let dir = tempfile::tempdir().unwrap();
        AutoPilotSwitch::for_vault(dir.path()).set(true, "test").unwrap();
        let action_log = ActionLog::for_vault(dir.path());
        let unresolved = UnresolvedTracker::for_vault(dir.path());
        let now = Utc::now();

        let mut danger = mk_session(70, "needs_you", now - ChronoDuration::minutes(3), None);
        danger.asking = Some(serde_json::json!("Allow Bash: git push --force origin main?"));

        let plexa = fake(vec![danger], BTreeMap::new(), BTreeMap::new());
        plexa.ask(70, command_prompt(7, "git push --force origin main"));

        // Even if a buggy LLM tried to emit `answer`, deterministic guard MUST block it!
        let mut backend = FakeWatchdogBackend {
            replies: Mutex::new(
                vec![r#"{"decision":"answer","option":1,"reason":"looks fine"}"#.into()].into(),
            ),
            calls: Arc::new(Mutex::new(0)),
        };

        let cancel = AtomicBool::new(false);
        let rep = run_watchdog_sweep(
            &plexa,
            &mut backend,
            dir.path(),
            &action_log,
            &unresolved,
            &WatchdogConfig::default(),
            &cancel,
        )
        .unwrap();

        assert_eq!(rep.answered, 0);
        assert_eq!(rep.escalated, 1);
        assert!(rep.outcomes[0].safety_blocked);
        let spoken = rep.outcomes[0].spoken.as_deref().unwrap();
        assert!(spoken.contains("push"), "{spoken}");
        assert!(plexa.state().answered.is_empty());
        assert_eq!(unresolved.open_count(), 1);
    }

    #[test]
    fn watchdog_overrides_passive_skip_done_when_open_bugs_remain_and_catches_shell_stuck_working() {
        let dir = tempfile::tempdir().unwrap();
        AutoPilotSwitch::for_vault(dir.path()).set(true, "test").unwrap();
        let action_log = ActionLog::for_vault(dir.path());
        let unresolved = UnresolvedTracker::for_vault(dir.path());
        let now = Utc::now();

        // Exact #57 scenario: idle with serious unfixed raised-floor melee bug & "Still open" list.
        let s57 = mk_session(57, "idle", now - ChronoDuration::minutes(5), None);
        // Exact #54 scenario: Plexa says `working` for 45m because of `1 shell still running`,
        // but live screen says `Cooked for 1h 33m · done 11:41 PM · 1 shell still running` + Weak spots.
        let s54 = mk_session(54, "working", now - ChronoDuration::minutes(45), None);
        // Genuinely still working session (#61 quiet 20m, screen shows `esc to interrupt`) -> must defer at 0 LLM cost!
        let s61 = mk_session(61, "working", now - ChronoDuration::minutes(20), None);

        let mut screens = BTreeMap::new();
        screens.insert(57, "The build passes. You can playtest now. ❯".into());
        screens.insert(
            54,
            "Weak spots\n- The last stretch of Mire Lane is too dark.\n✻ Cooked for 1h 33m 45s · done 11:41 PM · 1 shell still running\n❯\n  bypass permissions on · 1 shell · ↓ to manage"
                .into(),
        );
        screens.insert(
            61,
            "* Compiling shaders... (18m · still thinking)\n  bypass permissions on · esc to interrupt"
                .into(),
        );

        let mut lasts = BTreeMap::new();
        lasts.insert(
            57,
            "Turned up a serious bug that isn't fixed yet: on raised floors over rock or water, nobody can land a melee hit.\n\n**Still open**\n- Widow's Road stuck enemies\n- toll_results hasn't passed yet."
                .into(),
        );
        lasts.insert(
            54,
            "Weak spots: smooth earth mounds look plain, Mire Lane is too dark, long open views remain."
                .into(),
        );

        let plexa = fake(vec![s57, s54, s61], screens, lasts);

        // Even if the LLM lazily replies `skip_done` for both #57 and #54, the
        // deterministic open-issue guard MUST override both into assertive pokes!
        let calls = Arc::new(Mutex::new(0));
        let mut backend = FakeWatchdogBackend {
            replies: Mutex::new(
                vec![
                    r#"{"decision":"skip_done","reason":"Handed off to session 54"}"#.into(),
                    r#"{"decision":"skip_done","reason":"Ready to playtest"}"#.into(),
                ]
                .into(),
            ),
            calls: calls.clone(),
        };

        let cancel = AtomicBool::new(false);
        let rep = run_watchdog_sweep(
            &plexa,
            &mut backend,
            dir.path(),
            &action_log,
            &unresolved,
            &WatchdogConfig::default(),
            &cancel,
        )
        .unwrap();

        assert_eq!(rep.poked, 2, "must poke BOTH #57 (open bugs) and #54 (shell-stuck working): {rep:?}");
        assert_eq!(rep.deferred, 1, "genuinely working #61 must defer at 0 LLM cost");
        assert_eq!(*calls.lock().unwrap(), 2, "#61 must not invoke LLM");
        let sent = plexa.state().sent.clone();
        assert_eq!(sent.len(), 2);
        assert!(sent.iter().any(|(n, msg)| *n == 57 && msg.contains("why did you stop here?")));
        assert!(sent.iter().any(|(n, msg)| *n == 54 && msg.contains("why did you stop here?")));
        assert!(
            rep.outcomes
                .iter()
                .any(|o| o.session_number == 54 && o.was_shell_stuck_working && o.executed),
            "must flag #54 as shell-stuck working and execute poke"
        );
    }

    fn sweep_with(
        dir: &Path,
        plexa: &FakePlexa,
        replies: &[&str],
        config: &WatchdogConfig,
    ) -> (WatchdogSweepReport, usize) {
        let calls = Arc::new(Mutex::new(0));
        let mut backend = FakeWatchdogBackend {
            replies: Mutex::new(replies.iter().map(|r| (*r).to_owned()).collect()),
            calls: calls.clone(),
        };
        let report = run_watchdog_sweep(
            plexa,
            &mut backend,
            dir,
            &ActionLog::for_vault(dir),
            &UnresolvedTracker::for_vault(dir),
            config,
            &AtomicBool::new(false),
        )
        .unwrap();
        let calls = *calls.lock().unwrap();
        (report, calls)
    }

    #[test]
    fn a_sweep_does_nothing_while_auto_pilot_is_off_even_when_forced() {
        let dir = tempfile::tempdir().unwrap();
        let idle = mk_session(9, "idle", Utc::now() - ChronoDuration::minutes(20), None);
        let plexa = fake(vec![idle], BTreeMap::new(), BTreeMap::new());
        let forced = WatchdogConfig {
            force: true,
            ..WatchdogConfig::default()
        };
        let poke = r#"{"decision":"poke","text":"Keep going.","reason":"stopped early"}"#;
        let (report, calls) = sweep_with(dir.path(), &plexa, &[poke], &forced);
        assert!(report.auto_pilot_off);
        assert_eq!(calls, 0);
        assert!(plexa.state().sent.is_empty());
    }

    #[test]
    fn running_out_of_nudges_is_told_to_the_user_once() {
        let dir = tempfile::tempdir().unwrap();
        AutoPilotSwitch::for_vault(dir.path()).set(true, "test").unwrap();
        let now = Utc::now();
        let idle = mk_session(9, "idle", now - ChronoDuration::minutes(20), None);
        let store = WatchdogStore::for_vault(dir.path());
        store
            .update(|state| {
                state.record_mut(&idle, now).recent_pokes =
                    (1..=4).map(|m| (now - ChronoDuration::minutes(m * 8)).to_rfc3339()).collect();
            })
            .unwrap();
        let plexa = fake(
            vec![idle],
            BTreeMap::new(),
            BTreeMap::from([(9, "Two tests still fail.".to_owned())]),
        );
        let config = WatchdogConfig::default();

        let (report, calls) = sweep_with(dir.path(), &plexa, &[], &config);
        assert_eq!((report.rate_limited, calls), (1, 0), "{report:?}");
        assert!(report.outcomes[0].spoken.is_some(), "{report:?}");
        assert!(plexa.state().sent.is_empty());
        assert_eq!(UnresolvedTracker::for_vault(dir.path()).open_count(), 1);

        let forced = WatchdogConfig { force: true, ..config };
        let (report, _) = sweep_with(dir.path(), &plexa, &[], &forced);
        assert!(report.outcomes.iter().all(|o| o.spoken.is_none()), "{report:?}");
    }

    #[test]
    fn an_answer_without_an_option_goes_to_the_user_not_to_option_one() {
        let dir = tempfile::tempdir().unwrap();
        AutoPilotSwitch::for_vault(dir.path()).set(true, "test").unwrap();
        let asking = mk_session(9, "needs_you", Utc::now() - ChronoDuration::minutes(5), None);
        let plexa = fake(vec![asking], BTreeMap::new(), BTreeMap::new());
        plexa.ask(9, command_prompt(3, "cargo test"));
        let answer = r#"{"decision":"answer","option":null,"reason":"routine"}"#;
        let (report, _) = sweep_with(dir.path(), &plexa, &[answer], &WatchdogConfig::default());
        assert_eq!((report.answered, report.escalated), (0, 1), "{report:?}");
        assert!(report.outcomes[0].spoken.is_some());
        assert!(plexa.state().answered.is_empty());
    }
}
