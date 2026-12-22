//! News from Plexa: one update per finished turn, one per question.
//!
//! Plexa repeats `session.finished` whenever the report of a turn changes, and
//! the safety-net poller finds the same turns again. [`Settler`] waits for a
//! report to stop changing and lets each turn through once. [`verify_update`]
//! is the one check of whether an update is still true, used right before
//! anything is said or recorded.
use crate::{
    delivery::{LastTurn, STUCK_QUIET_SECS, stuck_reason},
    operator::{DEFAULT_STALE_HOURS, sleep_until, truncate_chars},
    plexa::{CliPlexaClient, PlexaClient, PlexaSession, live_window_hours},
    prompt::{PendingPrompt, PromptDetails},
};
use chrono::{DateTime, Utc};
use serde_json::Value;
use std::{
    collections::HashMap,
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

/// A finished turn is old news after this long.
pub const MAX_FINISHED_AGE_SECS: i64 = 15 * 60;
/// How long the report of a finished turn has to stay the same.
const FINISH_SETTLE: Duration = Duration::from_secs(8);
/// Questions are checked live anyway; this only skips the ones that flash by.
const QUESTION_SETTLE: Duration = Duration::from_millis(1_500);
/// A report that keeps changing is let through after this long.
const LONGEST_SETTLE: Duration = Duration::from_secs(30);
/// Plexa numbers questions per session and may start over after a restart.
const QUESTION_MEMORY: Duration = Duration::from_secs(10 * 60);
const TURN_MEMORY: Duration = Duration::from_secs(24 * 60 * 60);
/// A report without text or turn ID, this soon after a full one, is an echo.
const ECHO_WINDOW: Duration = Duration::from_secs(60);
/// Plexa replays old states for a while after it restarts.
const RESTART_SETTLE: Duration = Duration::from_secs(30);
const POLL_EVERY: Duration = Duration::from_secs(30);
/// Sessions stuck for longer than this are only mentioned when asked about.
const STUCK_NEWS_SECS: i64 = 30 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlexaEventKind {
    Finished,
    NeedsYou,
    Ended,
}

#[derive(Debug, Clone)]
pub struct PlexaEventUpdate {
    pub kind: PlexaEventKind,
    pub session_number: u32,
    pub project: String,
    pub project_name: String,
    pub title: String,
    pub detail: String,
    pub is_subagent: bool,
    pub origin: UpdateOrigin,
}

/// What exactly an update is about. `Default` means unknown.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UpdateOrigin {
    /// Plexa's permanent ID of the session.
    pub session_key: String,
    /// The turn, or the question, within the session.
    pub subject: Option<String>,
    /// The question was read from the session itself, not only from an event.
    pub verified: bool,
    /// The session has finished although Plexa shows it as working, and why.
    pub stuck: Option<String>,
}

impl PlexaEventUpdate {
    pub fn about(kind: PlexaEventKind, session: &PlexaSession) -> Self {
        Self {
            kind,
            session_number: session.number,
            project: session.project_path().to_owned(),
            project_name: session.project_name().to_owned(),
            title: session.display_title().to_owned(),
            detail: String::new(),
            is_subagent: session.parent.is_some(),
            origin: UpdateOrigin {
                session_key: session.stable_key(),
                ..UpdateOrigin::default()
            },
        }
    }

    fn session_id(&self) -> String {
        if self.origin.session_key.is_empty() {
            format!("#{}", self.session_number)
        } else {
            self.origin.session_key.clone()
        }
    }

    /// The same for every report of the same turn or question. `None` when the
    /// update doesn't say which one it is about.
    pub fn identity(&self) -> Option<String> {
        let kind = match (self.kind, &self.origin.stuck) {
            // The real end of the turn is still worth telling later.
            (PlexaEventKind::Finished, Some(_)) => "stuck",
            (PlexaEventKind::Finished, None) => "finished",
            (PlexaEventKind::NeedsYou, _) => "needs_you",
            (PlexaEventKind::Ended, _) => "ended",
        };
        self.origin
            .subject
            .as_ref()
            .map(|subject| format!("{}|{kind}|{subject}", self.session_id()))
    }
}

/// An update that is true right now, with what the session says at this moment.
#[derive(Debug, Clone)]
pub struct LiveUpdate {
    pub session: PlexaSession,
    pub detail: String,
    /// The question, when it could be read.
    pub prompt: Option<PromptDetails>,
}

/// Checks an update against the live session. `Err` says why it no longer
/// holds, in words that fit "skipped, because ...".
pub fn verify_update<P: PlexaClient + ?Sized>(
    plexa: &P,
    sessions: &[PlexaSession],
    update: &PlexaEventUpdate,
    stale_hours: u64,
) -> Result<LiveUpdate, String> {
    let now = Utc::now();
    let key = &update.origin.session_key;
    let Some(live) = sessions.iter().find(|s| {
        if key.is_empty() || s.key.is_empty() {
            s.number == update.session_number
        } else {
            s.stable_key() == *key
        }
    }) else {
        return Err("the session is closed".into());
    };
    let project = live.project_dir();
    let mut detail = update.detail.trim().to_owned();
    let mut prompt = None;
    match update.kind {
        PlexaEventKind::NeedsYou => {
            if !live.needs_attention() {
                return Err("it isn't asking anymore".into());
            }
            if !live.is_fresh_in_snapshot(sessions, now, live_window_hours(stale_hours)) {
                return Err("it asked too long ago".into());
            }
            match plexa.pending_prompt(live.number, project) {
                Ok(PendingPrompt::Asking(asked)) => {
                    detail = asked.full_text();
                    prompt = Some(asked);
                }
                Ok(PendingPrompt::None) => return Err("it isn't asking anymore".into()),
                // Plexa still says it needs the user, so a slow reply is no
                // reason to drop a real question.
                Ok(PendingPrompt::Unknown(_)) | Err(_) => {
                    if let Some(asking) = live.asking_text() {
                        detail = asking;
                    }
                }
            }
        }
        PlexaEventKind::Finished => {
            if update.origin.stuck.is_some() {
                if stuck_reason(plexa, live, now).is_none() {
                    return Err("it is no longer stuck".into());
                }
            } else if live.is_working() {
                return Err("it is working again".into());
            } else if !live.is_active_within_secs_at(now, MAX_FINISHED_AGE_SECS) {
                return Err("it finished too long ago".into());
            }
            if let Ok(Some(last)) = plexa.last_message(live.number, project)
                && !last.trim().is_empty()
            {
                detail = last;
            }
            if let Some(why) = &update.origin.stuck {
                detail = format!("[Plexa still lists this session as working: {why}.]\n\n{detail}");
            }
        }
        PlexaEventKind::Ended => {}
    }
    Ok(LiveUpdate {
        session: live.clone(),
        detail,
        prompt,
    })
}

struct Waiting {
    update: PlexaEventUpdate,
    first: Instant,
    due: Instant,
}

/// Holds updates back until they stop changing, and lets each one out once.
#[derive(Default)]
pub struct Settler {
    waiting: Vec<Waiting>,
    said: HashMap<String, Instant>,
    last_said: HashMap<(String, PlexaEventKind), Instant>,
}

impl Settler {
    /// Takes a report in. False means it is about something already let out.
    pub fn offer(&mut self, update: PlexaEventUpdate, now: Instant) -> bool {
        self.forget_old(now);
        if update.identity().is_some_and(|id| self.said.contains_key(&id)) {
            return false;
        }
        let slot = (update.session_id(), update.kind);
        let is_echo = update.origin.subject.is_none() && update.detail.trim().is_empty();
        let settle = match update.kind {
            PlexaEventKind::Finished => FINISH_SETTLE,
            PlexaEventKind::NeedsYou => QUESTION_SETTLE,
            PlexaEventKind::Ended => Duration::ZERO,
        };
        if let Some(known) = self
            .waiting
            .iter_mut()
            .find(|w| (w.update.session_id(), w.update.kind) == slot)
        {
            if !is_echo {
                known.update = update;
                known.due = (now + settle).min(known.first + LONGEST_SETTLE);
            }
            return true;
        }
        if is_echo && self.last_said.get(&slot).is_some_and(|at| now < *at + ECHO_WINDOW) {
            return false;
        }
        self.waiting.push(Waiting {
            update,
            first: now,
            due: now + settle,
        });
        true
    }

    /// The turn that seemed finished goes on.
    pub fn withdraw_finish(&mut self, session: &PlexaEventUpdate) {
        let id = session.session_id();
        self.waiting
            .retain(|w| w.update.kind != PlexaEventKind::Finished || w.update.session_id() != id);
    }

    /// What has settled by now, oldest first.
    pub fn due(&mut self, now: Instant) -> Vec<PlexaEventUpdate> {
        let (mut ready, waiting): (Vec<_>, Vec<_>) =
            self.waiting.drain(..).partition(|w| w.due <= now);
        self.waiting = waiting;
        ready.sort_by_key(|w| w.first);
        ready
            .into_iter()
            .map(|w| w.update)
            .filter(|update| self.note_said(update, now))
            .collect()
    }

    /// Remembers an update as let out. False if it already was.
    pub fn note_said(&mut self, update: &PlexaEventUpdate, now: Instant) -> bool {
        self.last_said.insert((update.session_id(), update.kind), now);
        update
            .identity()
            .is_none_or(|id| self.said.insert(id, now).is_none())
    }

    fn forget_old(&mut self, now: Instant) {
        self.said.retain(|id, at| {
            let keep = if id.contains("|needs_you|") {
                QUESTION_MEMORY
            } else {
                TURN_MEMORY
            };
            now.saturating_duration_since(*at) < keep
        });
        self.last_said
            .retain(|_, at| now.saturating_duration_since(*at) < ECHO_WINDOW);
    }
}

/// The poller's view of the sessions, so that a missed event is still noticed.
#[derive(Default)]
struct Poller {
    /// By session key: status, last activity, question.
    observed: Option<HashMap<String, Observed>>,
    include_subagents: bool,
}

#[derive(Clone, PartialEq, Eq)]
struct Observed {
    status: String,
    active_at: Option<String>,
    asking: Option<String>,
}

impl Poller {
    /// Everything that changed since the last look.
    fn look<P: PlexaClient + ?Sized>(
        &mut self,
        plexa: &P,
        sessions: &[PlexaSession],
        now: DateTime<Utc>,
    ) -> Vec<PlexaEventUpdate> {
        let before = self.observed.take();
        let mut seen = HashMap::with_capacity(sessions.len());
        let mut updates = Vec::new();
        for s in sessions.iter().filter(|s| s.is_routable()) {
            // A helper only makes news of its own once nobody coordinates it.
            let is_coordinated = s
                .parent
                .is_some_and(|parent| sessions.iter().any(|p| p.number == parent && p.is_working()));
            if is_coordinated && !self.include_subagents {
                continue;
            }
            let state = Observed {
                status: s.status.clone(),
                active_at: s.active_at.clone(),
                asking: s.asking_text(),
            };
            let previous = before.as_ref().map(|all| all.get(&s.stable_key()));
            // The first look only learns what is there.
            if let Some(previous) = previous {
                if s.needs_attention() {
                    let is_new = previous
                        .is_none_or(|p| p.status != s.status || p.asking != state.asking);
                    if is_new
                        && s.is_fresh_in_snapshot(sessions, now, live_window_hours(DEFAULT_STALE_HOURS))
                    {
                        updates.push(PlexaEventUpdate {
                            detail: s.asking_text().unwrap_or_else(|| "Needs your input".into()),
                            ..PlexaEventUpdate::about(PlexaEventKind::NeedsYou, s)
                        });
                    }
                } else if s.status == "idle"
                    && s.is_active_within_secs_at(now, 5 * 60)
                    && let Some(p) = previous
                    && (p.status == "working"
                        || (s.unread && s.active_at.is_some() && s.active_at != p.active_at))
                {
                    match finished_turn(plexa, s, now) {
                        TurnCheck::News(update) => updates.push(*update),
                        TurnCheck::Old => {}
                        TurnCheck::Unfinished => {
                            // Look again next time.
                            seen.insert(s.stable_key(), p.clone());
                            continue;
                        }
                    }
                }
            }
            seen.insert(s.stable_key(), state);
        }
        self.observed = Some(seen);
        updates
    }
}

enum TurnCheck {
    News(Box<PlexaEventUpdate>),
    Old,
    Unfinished,
}

fn finished_turn<P: PlexaClient + ?Sized>(
    plexa: &P,
    session: &PlexaSession,
    now: DateTime<Utc>,
) -> TurnCheck {
    let mut update = PlexaEventUpdate::about(PlexaEventKind::Finished, session);
    // Without the turn, the update is resolved when it is told.
    if let Ok(Some(turn)) = plexa.last_turn(session.number, session.project_dir()) {
        match turn_news(&turn, now) {
            Ok(detail) => {
                update.detail = detail;
                update.origin.subject = turn.stamp();
            }
            Err(NoNews::StillWorking) => return TurnCheck::Unfinished,
            Err(NoNews::Interrupted | NoNews::Old) => return TurnCheck::Old,
        }
    }
    TurnCheck::News(Box::new(update))
}

enum NoNews {
    StillWorking,
    /// The user or Jimmy stopped it, so they know.
    Interrupted,
    Old,
}

fn turn_news(turn: &LastTurn, now: DateTime<Utc>) -> Result<String, NoNews> {
    let answer = truncate_chars(turn.answer.as_deref().unwrap_or("").trim(), 2_500);
    let detail = match turn.state.as_deref() {
        Some("working") => return Err(NoNews::StillWorking),
        Some("interrupted") => return Err(NoNews::Interrupted),
        Some("failed") => format!("The turn failed. {answer}").trim().to_owned(),
        _ => answer,
    };
    let ended = turn
        .ended_at
        .as_deref()
        .and_then(|t| DateTime::parse_from_rfc3339(t).ok());
    if ended.is_some_and(|t| (now - t.with_timezone(&Utc)).num_seconds() > MAX_FINISHED_AGE_SECS) {
        return Err(NoNews::Old);
    }
    Ok(detail)
}

/// Sessions that stopped a short while ago but are still shown as working.
/// Nothing else would ever say so: Plexa sends no event for them.
fn stuck_news<P: PlexaClient + ?Sized>(
    plexa: &P,
    sessions: &[PlexaSession],
    include_subagents: bool,
    now: DateTime<Utc>,
) -> Vec<PlexaEventUpdate> {
    sessions
        .iter()
        .filter(|s| s.is_routable() && s.is_working() && (include_subagents || s.parent.is_none()))
        .filter(|s| {
            !s.is_active_within_secs_at(now, STUCK_QUIET_SECS)
                && s.is_active_within_secs_at(now, STUCK_NEWS_SECS)
        })
        .filter_map(|s| {
            let why = stuck_reason(plexa, s, now)?;
            let turn = plexa.last_turn(s.number, s.project_dir()).ok().flatten();
            let mut update = PlexaEventUpdate::about(PlexaEventKind::Finished, s);
            update.detail = turn.as_ref().and_then(|t| t.answer.clone()).unwrap_or_default();
            update.origin.subject = turn
                .and_then(|t| t.stamp())
                .or_else(|| s.active_at.clone());
            update.origin.stuck = Some(why);
            Some(update)
        })
        .collect()
}

/// Reads the question from the session before anyone hears of it. `None` if the
/// session isn't asking after all, like a menu that was open for a moment.
fn check_question<P: PlexaClient + ?Sized>(
    plexa: &P,
    mut update: PlexaEventUpdate,
) -> Option<PlexaEventUpdate> {
    let project = Some(update.project.as_str()).filter(|p| !p.trim().is_empty());
    match plexa.pending_prompt(update.session_number, project) {
        Ok(PendingPrompt::Asking(prompt)) => {
            update.detail = prompt.full_text();
            update.origin.verified = true;
            if let Some(id) = prompt.id {
                update.origin.subject = Some(id.to_string());
            }
            Some(update)
        }
        Ok(PendingPrompt::None) => None,
        Ok(PendingPrompt::Unknown(_)) | Err(_) => Some(update),
    }
}

/// Handle for the watcher's threads, which end when it is dropped.
pub struct PlexaEventWatcher {
    stop: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
    threads: Vec<thread::JoinHandle<()>>,
}

impl Drop for PlexaEventWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(child) = lock(&self.child).as_mut() {
            let _ = child.kill();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Calls `on_event` once for every turn that finished and every question a
/// session asks. Listens to `plexa events` and also polls `plexa list`, so that
/// nothing is missed when the stream drops.
pub fn spawn_plexa_event_watcher(
    plexa_bin: String,
    watch_finished: bool,
    watch_needs_you: bool,
    include_subagents: bool,
    stop: Arc<AtomicBool>,
    on_event: impl Fn(PlexaEventUpdate) + Send + Sync + 'static,
) -> PlexaEventWatcher {
    let child: Arc<Mutex<Option<Child>>> = Arc::default();
    let mut threads = Vec::new();
    if watch_finished || watch_needs_you {
        let settler: Arc<Mutex<Settler>> = Arc::default();
        // Until then, Plexa may be replaying old states.
        let quiet_until = Arc::new(Mutex::new(Instant::now()));
        let wanted = move |update: &PlexaEventUpdate| match update.kind {
            PlexaEventKind::NeedsYou => watch_needs_you,
            PlexaEventKind::Finished | PlexaEventKind::Ended => watch_finished,
        };

        let stream = EventStream {
            program: plexa_bin.clone(),
            stop: stop.clone(),
            child: child.clone(),
            settler: settler.clone(),
            quiet_until: quiet_until.clone(),
        };
        threads.push(thread::spawn(move || {
            stream.run(|update| wanted(update) && (include_subagents || !update.is_subagent));
        }));

        let stopped = stop.clone();
        threads.push(thread::spawn(move || {
            let plexa = CliPlexaClient::new(plexa_bin);
            let mut poller = Poller {
                include_subagents,
                ..Poller::default()
            };
            let mut next_poll = Instant::now();
            let mut polls = 0u32;
            while !stopped.load(Ordering::Acquire) {
                let is_replaying = Instant::now() < *lock(&quiet_until);
                // While Plexa restarts, what was seen before it is kept, so that
                // whatever finished in between is found afterwards.
                if Instant::now() >= next_poll && !is_replaying {
                    next_poll = Instant::now() + POLL_EVERY;
                    polls = polls.wrapping_add(1);
                    if let Ok(sessions) = plexa.list_sessions()
                        && !sessions.is_empty()
                    {
                        let now = Utc::now();
                        let mut found = poller.look(&plexa, &sessions, now);
                        if polls.is_multiple_of(2) {
                            found.extend(stuck_news(&plexa, &sessions, include_subagents, now));
                        }
                        let mut settler = lock(&settler);
                        for update in found.into_iter().filter(&wanted) {
                            settler.offer(update, Instant::now());
                        }
                    }
                }
                let due = lock(&settler).due(Instant::now());
                for update in due {
                    let update = if update.kind == PlexaEventKind::NeedsYou {
                        let named = update.identity();
                        let Some(update) = check_question(&plexa, update) else {
                            continue;
                        };
                        // Its ID may only be known now.
                        if update.identity() != named
                            && !lock(&settler).note_said(&update, Instant::now())
                        {
                            continue;
                        }
                        update
                    } else {
                        update
                    };
                    on_event(update);
                }
                sleep_until(&stopped, Duration::from_millis(500));
            }
        }));
    }
    PlexaEventWatcher {
        stop,
        child,
        threads,
    }
}

struct EventStream {
    program: String,
    stop: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
    settler: Arc<Mutex<Settler>>,
    quiet_until: Arc<Mutex<Instant>>,
}

impl EventStream {
    fn run(&self, wanted: impl Fn(&PlexaEventUpdate) -> bool) {
        let stopped = || self.stop.load(Ordering::Acquire);
        let mut is_reconnect = false;
        while !stopped() {
            if is_reconnect {
                *lock(&self.quiet_until) = Instant::now() + RESTART_SETTLE;
            }
            is_reconnect = true;
            let spawned = Command::new(&self.program)
                .args(["events", "--all", "--json"])
                .args(["--type", "plexa.restarted", "--type", "session.finished"])
                .args(["--type", "session.ended", "--type", "session.needs_you"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn();
            let Ok(mut child) = spawned else {
                sleep_until(&self.stop, Duration::from_secs(10));
                continue;
            };
            let stdout = child.stdout.take();
            *lock(&self.child) = Some(child);
            for line in stdout.into_iter().flat_map(|out| BufReader::new(out).lines()) {
                let Ok(line) = line else { break };
                if stopped() {
                    break;
                }
                let Ok(event) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if event["type"] == "plexa.restarted" {
                    *lock(&self.quiet_until) = Instant::now() + RESTART_SETTLE;
                } else if Instant::now() >= *lock(&self.quiet_until) {
                    take_event(&event, &mut lock(&self.settler), &wanted, Utc::now());
                }
            }
            if let Some(mut child) = lock(&self.child).take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            if !stopped() {
                sleep_until(&self.stop, Duration::from_secs(5));
            }
        }
    }
}

fn take_event(
    event: &Value,
    settler: &mut Settler,
    wanted: impl Fn(&PlexaEventUpdate) -> bool,
    now: DateTime<Utc>,
) {
    let Some(mut update) = parse_plexa_event(event).filter(|u| wanted(u)) else {
        return;
    };
    if update.kind == PlexaEventKind::Finished
        && let Some(turn) = LastTurn::from_json(&event["turn"])
    {
        match turn_news(&turn, now) {
            Ok(detail) => update.detail = detail,
            Err(NoNews::StillWorking | NoNews::Interrupted) => {
                settler.withdraw_finish(&update);
                return;
            }
            Err(NoNews::Old) => return,
        }
    }
    settler.offer(update, Instant::now());
}

pub fn parse_plexa_event(event: &Value) -> Option<PlexaEventUpdate> {
    let kind = match event["type"].as_str()? {
        "session.finished" => PlexaEventKind::Finished,
        "session.needs_you" => PlexaEventKind::NeedsYou,
        // A session that was closed normally is no news.
        "session.ended" if event["exit_code"].as_i64() == Some(0) => return None,
        "session.ended" => PlexaEventKind::Ended,
        _ => return None,
    };
    let session = &event["session"];
    let agent = session["agent"].as_str().unwrap_or("");
    if agent.eq_ignore_ascii_case("shell") {
        return None;
    }
    let session_number = u32::try_from(session["number"].as_u64()?).ok()?;
    let project = session["project"]
        .as_str()
        .or_else(|| session["folder"].as_str())
        .or_else(|| event["project"].as_str())
        .unwrap_or("")
        .to_owned();
    let project_name = Path::new(&project)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(if project.is_empty() { "Plexa" } else { &project })
        .to_owned();
    let title = session["title"]
        .as_str()
        .or_else(|| session["heading"].as_str())
        .or_else(|| session["name"].as_str())
        .unwrap_or("")
        .to_owned();
    let mut subject = None;
    let detail = match kind {
        PlexaEventKind::Finished => {
            let turn = LastTurn::from_json(&event["turn"]).unwrap_or_default();
            subject = turn.stamp();
            truncate_chars(turn.answer.as_deref().unwrap_or("").trim(), 2_500)
        }
        PlexaEventKind::NeedsYou => {
            let prompt = PromptDetails::from_json(&event["prompt"]);
            subject = prompt.as_ref().and_then(|p| p.id).map(|id| id.to_string());
            prompt.map(|p| p.full_text()).unwrap_or_default()
        }
        PlexaEventKind::Ended => {
            let code = event["exit_code"]
                .as_i64()
                .map_or_else(|| "unexpected exit".to_owned(), |c| format!("exit code {c}"));
            if event["resumable"].as_bool() == Some(true) {
                format!("Session stopped ({code}; resumable).")
            } else {
                format!("Session stopped ({code}).")
            }
        }
    };
    Some(PlexaEventUpdate {
        kind,
        session_number,
        project,
        project_name,
        title,
        detail,
        is_subagent: !session["parent"].is_null(),
        origin: UpdateOrigin {
            session_key: session["key"].as_str().unwrap_or("").to_owned(),
            subject,
            ..UpdateOrigin::default()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{FakePlexa, command_prompt, session};
    use serde_json::json;

    fn finished(turn: &str, state: &str, answer: &str) -> Value {
        json!({
            "type": "session.finished",
            "session": {"number": 5, "key": "key-5", "agent": "claude", "project": "/srv/demo",
                        "title": "Task 5", "parent": null},
            "turn": {"id": 1, "started_at": turn, "state": state, "answer": answer,
                     "ended_at": Utc::now().to_rfc3339()},
        })
    }

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    #[test]
    fn a_turn_that_reports_four_times_is_told_once_with_its_last_words() {
        let mut settler = Settler::default();
        let t0 = Instant::now();
        for (at, text) in [(0, "Half"), (3, "More"), (6, "Nearly"), (9, "All 40 tests pass")] {
            settler.offer(parse_plexa_event(&finished("t1", "done", text)).unwrap(), t0 + secs(at));
            assert!(settler.due(t0 + secs(at)).is_empty());
        }
        let told = settler.due(t0 + secs(18));
        assert_eq!(told.len(), 1);
        assert_eq!(told[0].detail, "All 40 tests pass");
        // The report changes once more, and the poller finds the turn too.
        assert!(!settler.offer(
            parse_plexa_event(&finished("t1", "done", "All 41 tests pass")).unwrap(),
            t0 + secs(60)
        ));
        // The next turn is news, even with the same words.
        assert!(settler.offer(
            parse_plexa_event(&finished("t2", "done", "All 40 tests pass")).unwrap(),
            t0 + secs(61)
        ));
        assert_eq!(settler.due(t0 + secs(80)).len(), 1);
    }

    #[test]
    fn a_report_that_never_settles_still_gets_out() {
        let mut settler = Settler::default();
        let t0 = Instant::now();
        for at in 0..30 {
            settler.offer(
                parse_plexa_event(&finished("t1", "done", &format!("step {at}"))).unwrap(),
                t0 + secs(at),
            );
        }
        assert_eq!(settler.due(t0 + LONGEST_SETTLE).len(), 1);
    }

    #[test]
    fn a_turn_that_goes_on_or_was_stopped_is_not_a_finish() {
        let mut settler = Settler::default();
        let all = |_: &PlexaEventUpdate| true;
        for state in ["working", "interrupted"] {
            take_event(&finished("t1", "done", "Done?"), &mut settler, all, Utc::now());
            take_event(&finished("t1", state, "Done?"), &mut settler, all, Utc::now());
            assert!(settler.due(Instant::now() + secs(60)).is_empty(), "{state}");
        }
        // Replayed after a restart.
        let mut old = finished("t0", "done", "Yesterday's news");
        old["turn"]["ended_at"] = json!((Utc::now() - chrono::Duration::hours(3)).to_rfc3339());
        take_event(&old, &mut settler, all, Utc::now());
        assert!(settler.due(Instant::now() + secs(60)).is_empty());
    }

    #[test]
    fn the_same_question_twice_is_news_when_it_is_a_new_prompt() {
        let ask = |id: u64| {
            parse_plexa_event(&json!({
                "type": "session.needs_you",
                "session": {"number": 5, "key": "key-5", "agent": "claude", "project": "/srv/demo"},
                "prompt": {"id": id, "kind": "permission", "title": "Run a command",
                           "subject": {"command": "cargo test"}, "options": ["Yes", "No"]},
            }))
            .unwrap()
        };
        let mut settler = Settler::default();
        let t0 = Instant::now();
        assert!(settler.offer(ask(1), t0));
        assert_eq!(settler.due(t0 + secs(2)).len(), 1);
        assert!(!settler.offer(ask(1), t0 + secs(20)), "the same prompt");
        assert!(settler.offer(ask(2), t0 + secs(20)), "asked again, word for word");
        assert_eq!(settler.due(t0 + secs(22)).len(), 1);
    }

    #[test]
    fn questions_are_read_live_before_anyone_hears_of_them() {
        let plexa = FakePlexa::with(vec![session(5, "needs_you", Utc::now())]);
        let update = PlexaEventUpdate {
            detail: "Your pick is the default for new sessions".into(),
            ..PlexaEventUpdate::about(PlexaEventKind::NeedsYou, &plexa.state().sessions[0].clone())
        };
        // A model menu that was open for a moment.
        assert!(check_question(&plexa, update.clone()).is_none());

        plexa.ask(5, command_prompt(8, "cargo test"));
        let checked = check_question(&plexa, update.clone()).unwrap();
        assert!(checked.origin.verified && checked.detail.contains("cargo test"));
        assert_eq!(checked.origin.subject.as_deref(), Some("8"));

        // No answer in time says nothing about the question.
        plexa.state().prompts.insert(5, PendingPrompt::Unknown("timed out".into()));
        assert!(!check_question(&plexa, update).unwrap().origin.verified);
    }

    #[test]
    fn the_poller_reports_every_session_that_finished() {
        let now = Utc::now();
        let numbers = 1..=6;
        let plexa = FakePlexa::with(numbers.clone().map(|n| session(n, "working", now)).collect());
        let mut poller = Poller::default();
        let list = plexa.state().sessions.clone();
        assert!(poller.look(&plexa, &list, now).is_empty(), "the first look only learns");
        for n in numbers {
            plexa.state().turns.insert(
                n,
                LastTurn {
                    state: Some("done".into()),
                    answer: Some(format!("Finished {n}")),
                    started_at: Some(format!("t{n}")),
                    ..LastTurn::default()
                },
            );
        }
        // One of them isn't done according to its own history.
        plexa.state().turns.get_mut(&6).unwrap().state = Some("working".into());
        for s in &mut plexa.state().sessions {
            s.status = "idle".into();
        }
        let list = plexa.state().sessions.clone();
        let found = poller.look(&plexa, &list, now);
        assert_eq!(found.len(), 5);
        assert_eq!(found[0].origin.subject.as_deref(), Some("t1"));
        // It is picked up as soon as it is.
        plexa.state().turns.get_mut(&6).unwrap().state = Some("done".into());
        assert_eq!(poller.look(&plexa, &list, now).len(), 1);
        assert!(poller.look(&plexa, &list, now).is_empty());
    }

    #[test]
    fn a_finished_session_stuck_at_working_is_told_and_survives_the_live_check() {
        let now = Utc::now();
        let quiet = session(5, "working", now - chrono::Duration::minutes(6));
        let busy = session(6, "working", now - chrono::Duration::minutes(6));
        let plexa = FakePlexa::with(vec![quiet, busy]);
        plexa.state().screens.insert(
            5,
            "✻ Cooked for 9m 2s · done 11:41 PM · 1 shell still running\n❯\n  bypass permissions on · 1 shell".into(),
        );
        plexa.state().screens.insert(6, "* Compiling (6m · esc to interrupt)".into());
        plexa.state().turns.entry(5).or_default().answer = Some("The map is done.".into());

        let list = plexa.state().sessions.clone();
        let found = stuck_news(&plexa, &list, false, now);
        assert_eq!(found.len(), 1, "{found:?}");
        let live = verify_update(&plexa, &list, &found[0], 2).unwrap();
        assert!(live.detail.contains("background shell"), "{}", live.detail);
        assert!(live.detail.contains("The map is done."));

        // An ordinary finish of a working session is out of date.
        let mut ordinary = found[0].clone();
        ordinary.origin.stuck = None;
        assert_eq!(
            verify_update(&plexa, &list, &ordinary, 2).unwrap_err(),
            "it is working again"
        );
        assert_ne!(ordinary.identity(), found[0].identity());
    }

    #[test]
    fn a_renumbered_session_is_followed_and_a_reused_number_is_not() {
        let now = Utc::now();
        let update = PlexaEventUpdate::about(PlexaEventKind::Finished, &session(5, "idle", now));
        let mut moved = session(9, "idle", now);
        moved.key = "key-5".into();
        let mut other = session(5, "idle", now);
        other.key = "someone-else".into();
        let plexa = FakePlexa::default();
        let live = verify_update(&plexa, &[other.clone(), moved], &update, 2).unwrap();
        assert_eq!(live.session.number, 9);
        assert!(verify_update(&plexa, &[other], &update, 2).is_err());
    }

    #[test]
    fn events_are_read_and_shells_are_left_out() {
        let event = |kind: &str, extra: Value| {
            let mut event = json!({
                "type": kind,
                "session": {"number": 12, "agent": "agy", "project": "/srv/demo",
                            "title": "Deploy", "parent": null},
            });
            event.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            event
        };
        let done = event("session.finished", json!({"turn": {"answer": "All 42 tests passed."}}));
        let update = parse_plexa_event(&done).unwrap();
        assert_eq!(update.kind, PlexaEventKind::Finished);
        assert_eq!((update.session_number, update.project_name.as_str()), (12, "demo"));
        assert!(update.detail.contains("42 tests"));
        assert!(!update.is_subagent);

        let ask = event(
            "session.needs_you",
            json!({"prompt": {"id": 7, "kind": "permission", "title": "Run release build?",
                "subject": {"command": "cargo build --release", "reason": "Build binaries"},
                "options": ["Approve", "Deny"]}}),
        );
        let update = parse_plexa_event(&ask).unwrap();
        assert_eq!(update.kind, PlexaEventKind::NeedsYou);
        assert_eq!(update.origin.subject.as_deref(), Some("7"));
        for part in ["cargo build --release", "Approve", "Deny"] {
            assert!(update.detail.contains(part), "{}", update.detail);
        }
        let ask = event(
            "session.needs_you",
            json!({"prompt": {"title": "Choose a target",
                "questions": [{"question": "Where to?", "options": ["Here", "There"]}]}}),
        );
        assert!(parse_plexa_event(&ask).unwrap().detail.contains("There"));

        let shell = json!({"type": "session.finished", "session": {"number": 17, "agent": "shell"}});
        assert!(parse_plexa_event(&shell).is_none());
        let clean = event("session.ended", json!({"exit_code": 0, "resumable": true}));
        assert!(parse_plexa_event(&clean).is_none());
        let crash = event("session.ended", json!({"exit_code": 1, "resumable": true}));
        let update = parse_plexa_event(&crash).unwrap();
        assert_eq!(update.kind, PlexaEventKind::Ended);
        assert!(update.detail.contains("exit code 1"));
    }
}
