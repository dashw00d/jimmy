//! Every agent session as it stands now, and everything that's waiting on the
//! user.
//!
//! The board follows each source's event stream and passes changes on as they
//! arrive. It asks for a full list only when it starts, when a stream
//! reconnects, when something ended, and once a minute while a window is open,
//! in case an event was missed.
use crate::{
    agents::{AgentEvent, AgentSession, AgentSource, Delivery, ErrorKind, Prompt, SourceError},
    hub::{Hub, Kind},
};
use anyhow::{Context, Result, bail};
use jimmy_plaud::{
    ApprovalStore, Dispatch, PendingApproval, PlexaClient, RiskKind, UnresolvedTracker,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::Path,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

const SAFETY_REFRESH: Duration = Duration::from_secs(60);
/// Actions are held by several processes, also by a command an agent tried to
/// run, so an open window looks at the file.
const APPROVALS_LOOK: Duration = Duration::from_secs(1);
/// Plexa can say an agent needs its person a moment before the question is
/// readable, so an empty first look isn't the answer yet.
const PROMPT_TRIES: u32 = 4;
/// How long a click waits to hear that the session took the message.
const PICK_UP_WAIT: Duration = Duration::from_secs(4);
const PROMPT_RETRY: Duration = Duration::from_millis(1_200);

/// Something Jimmy wants to do, or thinks a session is waiting to hear, that
/// needs the user's yes first.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HeldAction {
    pub id: String,
    pub session: Option<u32>,
    pub project: String,
    pub title: String,
    /// All of what's being decided, never shortened.
    pub detail: String,
    /// `detail` is what will be sent or run, to the letter.
    pub exact: bool,
    /// What it would do that can't be taken back, like "push code".
    pub risk: Option<String>,
    /// What the two buttons really do.
    pub approve_label: String,
    pub deny_label: String,
    pub created_at: String,
    /// It's about the question the session itself is showing, which has a card
    /// of its own.
    #[serde(skip)]
    pub about_prompt: bool,
}

/// Where held actions are kept and decided. The app needs nothing else from
/// it, so a different store can be put in its place.
pub trait Approvals: Send + Sync + 'static {
    fn pending(&self) -> Vec<HeldAction>;
    /// Goes ahead, and says what happened.
    fn approve(&self, id: &str) -> Result<String>;
    fn deny(&self, id: &str) -> Result<String>;
}

/// Approvals from what Jimmy tracks today: sessions that stopped to ask for a
/// go-ahead in their final message.
pub struct GoAheads<P> {
    tracker: UnresolvedTracker,
    plexa: P,
    dry_run: bool,
}

impl<P: PlexaClient> GoAheads<P> {
    pub fn new(vault: &Path, plexa: P, dry_run: bool) -> Self {
        Self {
            tracker: UnresolvedTracker::for_vault(vault),
            plexa,
            dry_run,
        }
    }

    fn item(&self, id: &str) -> Result<jimmy_plaud::UnresolvedItem> {
        self.tracker
            .list(false)?
            .into_iter()
            .find(|i| i.id == id)
            .context("That's already been dealt with.")
    }
}

impl<P: PlexaClient + 'static> Approvals for GoAheads<P> {
    fn pending(&self) -> Vec<HeldAction> {
        self.tracker
            .list(false)
            .unwrap_or_default()
            .into_iter()
            // A live prompt is shown from the session itself, with its options.
            .filter(|i| !i.from_needs_you)
            .map(|i| HeldAction {
                exact: false,
                risk: risk_label(&jimmy_plaud::risk::assess(&i.summary).kinds()),
                about_prompt: true,
                id: i.id,
                session: Some(i.session_number),
                project: i.project,
                title: i.title,
                detail: i.summary,
                approve_label: "Reply “go ahead”".into(),
                deny_label: "Dismiss".into(),
                created_at: i.created_at,
            })
            .collect()
    }

    fn approve(&self, id: &str) -> Result<String> {
        let item = self.item(id)?;
        let number = item.session_number;
        // Numbers are reused, so make sure this is still the same session.
        let live = self
            .plexa
            .list_sessions()?
            .into_iter()
            .find(|s| s.number == number)
            .with_context(|| format!("Session {number} has closed."))?;
        if live.project_name() != item.project {
            bail!("Session {number} is a different session now, so nothing was sent.");
        }
        if self.dry_run {
            bail!("Dry run is on, so nothing was sent.");
        }
        if !item.session_key.is_empty() && live.stable_key() != item.session_key {
            bail!("Session {number} is a different session now, so nothing was sent.");
        }
        let project = live.project_path();
        let project = (!project.is_empty()).then_some(project);
        let mut sent = Dispatch::send(&self.plexa, number, project, "Yes, go ahead.")?;
        self.tracker.mark_acted_on(number, "approved in the app")?;
        let delivery = sent.settle(&self.plexa, PICK_UP_WAIT);
        Ok(if delivery.is_picked_up() {
            format!("Told #{number} to go ahead.")
        } else {
            delivery.spoken(number)
        })
    }

    fn deny(&self, id: &str) -> Result<String> {
        let item = self.item(id)?;
        self.tracker
            .dismiss(item.session_number, "dismissed in the app")?;
        Ok(format!("Dismissed #{}.", item.session_number))
    }
}

/// Everything that waits for the user's yes: what Jimmy itself holds back
/// because it can't be undone, and the sessions that asked for a go-ahead.
pub struct Decisions<P> {
    held: ApprovalStore,
    go_aheads: GoAheads<P>,
}

impl<P: PlexaClient> Decisions<P> {
    pub fn new(vault: &Path, plexa: P, dry_run: bool) -> Self {
        Self {
            held: ApprovalStore::for_vault(vault),
            go_aheads: GoAheads::new(vault, plexa, dry_run),
        }
    }

    fn holds(&self, id: &str) -> Result<bool> {
        Ok(self.held.get(id)?.is_some())
    }
}

impl<P: PlexaClient + 'static> Approvals for Decisions<P> {
    fn pending(&self) -> Vec<HeldAction> {
        let held = self.held.pending().unwrap_or_default();
        // Auto-pilot also lists the session whose go-ahead it holds back.
        let covered: HashSet<u32> = held.iter().filter_map(|a| a.action.session()).collect();
        let mut all: Vec<HeldAction> = held.into_iter().filter_map(card).collect();
        let go_aheads = self.go_aheads.pending().into_iter();
        all.extend(go_aheads.filter(|a| a.session.is_none_or(|n| !covered.contains(&n))));
        all
    }

    fn approve(&self, id: &str) -> Result<String> {
        if !self.holds(id)? {
            return self.go_aheads.approve(id);
        }
        if self.go_aheads.dry_run {
            bail!("Dry run is on, so nothing was done.");
        }
        let done = self.held.approve(id, &self.go_aheads.plexa)?;
        if done.failed {
            bail!(done.spoken);
        }
        Ok(done.spoken)
    }

    fn deny(&self, id: &str) -> Result<String> {
        if !self.holds(id)? {
            return self.go_aheads.deny(id);
        }
        self.held.deny(id)?;
        Ok("Okay, that won't happen.".into())
    }
}

/// How the app shows an action Jimmy holds back.
fn card(held: PendingApproval) -> Option<HeldAction> {
    use jimmy_plaud::HeldAction as Action;
    let (title, approve_label, project) = match &held.action {
        Action::Send { project, .. } => ("Send this message?", "Send it", project.as_deref()),
        Action::Task { task } => ("Go ahead with this?", "Go ahead", task.project.as_deref()),
        Action::Command { cwd, .. } | Action::Shell { cwd, .. } => {
            ("Run this command?", "Run it", cwd.to_str())
        }
        // The session's own question is there to be answered directly, and
        // when it's gone there is nothing left to approve.
        Action::Answer { .. } => return None,
    };
    let project = project.unwrap_or_default().trim_end_matches('/');
    Some(HeldAction {
        session: held.action.session(),
        project: project.rsplit('/').next().unwrap_or_default().to_owned(),
        title: title.into(),
        exact: true,
        risk: risk_label(&held.risks),
        approve_label: approve_label.into(),
        deny_label: "Don't".into(),
        created_at: held.created_at.to_rfc3339(),
        about_prompt: false,
        id: held.id,
        detail: held.detail,
    })
}

pub fn risk_label(kinds: &BTreeSet<RiskKind>) -> Option<String> {
    (!kinds.is_empty()).then(|| jimmy_plaud::risk::spoken_kinds(kinds))
}

/// What's known of a session's prompt.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum PromptState {
    Loading,
    Ready {
        prompt: Box<Prompt>,
    },
    /// It needs its person, but not in a form that can be answered from here.
    Unreadable,
    /// Couldn't find out. Not the same as nothing being asked.
    Unknown {
        problem: String,
    },
}

#[derive(Default)]
struct State {
    sessions: BTreeMap<String, AgentSession>,
    prompts: HashMap<String, PromptState>,
    /// Why a source can't be reached, by source.
    offline: HashMap<&'static str, String>,
    listed: bool,
    /// The sessions are listed and their questions have been read once. Until
    /// then an empty inbox only means nobody has looked.
    loaded: bool,
    inbox: Value,
}

enum Job {
    Refresh,
    Prompt { id: String, tries: u32 },
    Inbox,
    Stop,
}

struct Inner {
    sources: Vec<Arc<dyn AgentSource>>,
    approvals: Arc<dyn Approvals>,
    hub: Hub,
    state: Mutex<State>,
    jobs: mpsc::Sender<Job>,
    stop: AtomicBool,
    followers: Mutex<Vec<thread::JoinHandle<()>>>,
}

/// Cheap to clone. Stops following when [`Board::stop`] is called.
#[derive(Clone)]
pub struct Board(Arc<Inner>);

impl Board {
    pub fn start(
        hub: Hub,
        sources: Vec<Arc<dyn AgentSource>>,
        approvals: Arc<dyn Approvals>,
    ) -> Self {
        let (jobs, queue) = mpsc::channel();
        let board = Self(Arc::new(Inner {
            sources,
            approvals,
            hub,
            state: Mutex::new(State {
                inbox: json!([]),
                ..State::default()
            }),
            jobs,
            stop: AtomicBool::new(false),
            followers: Mutex::default(),
        }));
        for source in &board.0.sources {
            let (board, source) = (board.clone(), source.clone());
            let follower = {
                let board = board.clone();
                thread::spawn(move || {
                    let sink = |event| board.on_event(source.id(), event);
                    source.follow(&board.0.stop, &sink);
                })
            };
            board.followers().push(follower);
        }
        let worker = board.clone();
        thread::spawn(move || worker.work(&queue));
        board
    }

    /// Returns once nothing is being followed, so that no process a source
    /// started is left running after Jimmy quits.
    pub fn stop(&self) {
        self.0.stop.store(true, Ordering::Release);
        let _ = self.0.jobs.send(Job::Stop);
        let until = Instant::now() + Duration::from_secs(2);
        for follower in std::mem::take(&mut *self.followers()) {
            while !follower.is_finished() && Instant::now() < until {
                thread::sleep(Duration::from_millis(5));
            }
        }
    }

    fn followers(&self) -> MutexGuard<'_, Vec<thread::JoinHandle<()>>> {
        self.0.followers.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Asks for a fresh list, for when an event may have been missed.
    pub fn refresh(&self) {
        let _ = self.0.jobs.send(Job::Refresh);
    }

    /// Looks again at what's waiting on the user.
    pub fn check_inbox(&self) {
        let _ = self.0.jobs.send(Job::Inbox);
    }

    /// Whether the sessions have been listed at all yet.
    pub fn loaded(&self) -> bool {
        self.state().loaded
    }

    pub fn find(&self, id: &str) -> Option<(Arc<dyn AgentSource>, AgentSession)> {
        let session = self.state().sessions.get(id).cloned()?;
        let source = self
            .0
            .sources
            .iter()
            .find(|s| s.id() == session.source)?
            .clone();
        Some((source, session))
    }

    /// What `id` is asking, as last read.
    pub fn prompt(&self, id: &str) -> Option<Prompt> {
        match self.state().prompts.get(id)? {
            PromptState::Ready { prompt } => Some((**prompt).clone()),
            _ => None,
        }
    }

    pub fn snapshot(&self) -> Value {
        let state = self.state();
        json!({
            "sessions": state.sessions.values().collect::<Vec<_>>(),
            "inbox": state.inbox,
            "sources": self.sources_json(&state),
            "loaded": state.loaded,
        })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn sources_json(&self, state: &State) -> Value {
        self.0
            .sources
            .iter()
            .map(|s| json!({"id": s.id(), "problem": state.offline.get(s.id())}))
            .collect()
    }

    fn on_event(&self, source: &'static str, event: AgentEvent) {
        match event {
            AgentEvent::Connected | AgentEvent::Ended => self.refresh(),
            AgentEvent::Disconnected(problem) => self.set_offline(source, Some(problem)),
            AgentEvent::Changed(session) => self.put(session),
            AgentEvent::Prompted { session, text } => {
                self.mark_received(&session, &text);
                self.put(session);
            }
        }
    }

    fn put(&self, session: AgentSession) {
        let asks = session.needs_you();
        let id = session.id.clone();
        let mut state = self.state();
        let before = state.sessions.insert(id.clone(), session.clone());
        let changed = before.as_ref() != Some(&session);
        let asked_before = before.is_some_and(|b| b.needs_you() && b.asking == session.asking);
        if !asks {
            state.prompts.remove(&id);
        } else if !asked_before || !state.prompts.contains_key(&id) {
            state.prompts.insert(id.clone(), PromptState::Loading);
        }
        if changed {
            self.0
                .hub
                .emit(&json!({"type": "session", "session": session}));
        }
        drop(state);
        if asks {
            // Even when the wording is the same, it can be a new prompt.
            let _ = self.0.jobs.send(Job::Prompt { id, tries: 0 });
        }
        self.check_inbox();
    }

    /// A message has reached its session, which either starts on it or reads it
    /// in the middle of a turn.
    fn mark_received(&self, session: &AgentSession, text: &str) {
        let squash = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        let arrived = squash(text.trim_end_matches('…'));
        if arrived.is_empty() {
            return;
        }
        let waiting = self.0.hub.find(|e| {
            e.kind == Kind::Direct
                && !matches!(e.delivery, Some(Delivery::Started | Delivery::Failed))
                && e.session.as_ref().and_then(|s| s.id.as_ref()) == Some(&session.id)
                && squash(&e.text).starts_with(&arrived)
        });
        if let Some(entry) = waiting {
            // One that was handed over found the session free.
            let mid_turn = session.status == "working" && entry.delivery == Some(Delivery::Queued);
            self.0.hub.change(entry.id, |e| {
                let label = session.label();
                (e.delivery, e.detail) = if mid_turn {
                    let busy = format!("{label} has it, but is still busy with its earlier work.");
                    (Some(Delivery::Delivered), Some(busy))
                } else {
                    (Some(Delivery::Started), Some(format!("{label} is working on it.")))
                };
            });
        }
    }

    fn set_offline(&self, source: &'static str, problem: Option<String>) {
        let mut state = self.state();
        let before = state.offline.get(source).cloned();
        if before == problem {
            return;
        }
        match problem {
            Some(problem) => state.offline.insert(source, problem),
            None => state.offline.remove(source),
        };
        let sources = self.sources_json(&state);
        drop(state);
        self.0
            .hub
            .emit(&json!({"type": "sources", "sources": sources}));
    }

    fn work(&self, queue: &mpsc::Receiver<Job>) {
        let mut retries: Vec<(Instant, String, u32)> = Vec::new();
        let mut refreshed = Instant::now();
        let mut announced = false;
        loop {
            let now = Instant::now();
            let mut wake = SAFETY_REFRESH.saturating_sub(now - refreshed);
            if self.0.hub.windows() > 0 {
                wake = wake.min(APPROVALS_LOOK);
            }
            for (at, ..) in &retries {
                wake = wake.min(at.saturating_duration_since(now));
            }
            // Take everything that's waiting, so a burst of events costs one look.
            let mut jobs: Vec<Job> = queue
                .recv_timeout(wake.max(Duration::from_millis(1)))
                .into_iter()
                .collect();
            jobs.extend(queue.try_iter());
            if self.0.stop.load(Ordering::Acquire) || jobs.iter().any(|j| matches!(j, Job::Stop)) {
                return;
            }
            let now = Instant::now();
            let due = now.duration_since(refreshed) >= SAFETY_REFRESH;
            if due && self.0.hub.windows() == 0 {
                refreshed = now;
            }
            let refresh =
                (due && self.0.hub.windows() > 0) || jobs.iter().any(|j| matches!(j, Job::Refresh));
            let mut prompts: BTreeMap<String, u32> = BTreeMap::new();
            if refresh {
                refreshed = now;
                for id in self.reload() {
                    prompts.insert(id, 0);
                }
            }
            for job in jobs {
                if let Job::Prompt { id, tries } = job {
                    prompts.insert(id, tries);
                }
            }
            retries.retain(|(at, id, tries)| {
                let ready = *at <= now;
                if ready {
                    prompts.entry(id.clone()).or_insert(*tries);
                }
                !ready
            });
            for (id, tries) in self.load_prompts(prompts) {
                retries.push((Instant::now() + PROMPT_RETRY, id, tries));
            }
            self.publish_inbox();
            // The first look is told whole, so a window that was open before a
            // restart also learns what's gone.
            if !announced && self.state().listed {
                announced = true;
                self.state().loaded = true;
                let mut board = self.snapshot();
                board["type"] = "board".into();
                self.0.hub.emit(&board);
            }
        }
    }

    /// Lists every source again and returns the sessions whose prompt to read.
    fn reload(&self) -> Vec<String> {
        let mut asking = Vec::new();
        for source in &self.0.sources {
            let listed = match source.list() {
                Ok(listed) => listed,
                Err(err) => {
                    self.set_offline(source.id(), Some(err.message));
                    continue;
                }
            };
            self.set_offline(source.id(), None);
            let mut state = self.state();
            state.listed = true;
            let gone: Vec<String> = state
                .sessions
                .values()
                .filter(|s| s.source == source.id() && !listed.iter().any(|l| l.id == s.id))
                .map(|s| s.id.clone())
                .collect();
            for id in gone {
                state.sessions.remove(&id);
                state.prompts.remove(&id);
                self.0.hub.emit(&json!({"type": "session_gone", "id": id}));
            }
            for session in listed {
                if session.needs_you() {
                    asking.push(session.id.clone());
                    state
                        .prompts
                        .entry(session.id.clone())
                        .or_insert(PromptState::Loading);
                } else {
                    state.prompts.remove(&session.id);
                }
                if state.sessions.get(&session.id) != Some(&session) {
                    self.0
                        .hub
                        .emit(&json!({"type": "session", "session": session}));
                    state.sessions.insert(session.id.clone(), session);
                }
            }
        }
        asking
    }

    /// Reads prompts, a few at a time. Returns those worth another look.
    fn load_prompts(&self, wanted: BTreeMap<String, u32>) -> Vec<(String, u32)> {
        let wanted: Vec<_> = wanted
            .into_iter()
            .filter_map(|(id, tries)| Some((self.find(&id)?, tries)))
            .filter(|((_, session), _)| session.needs_you())
            .collect();
        let mut again = Vec::new();
        for few in wanted.chunks(4) {
            let read: Vec<_> = thread::scope(|scope| {
                let running: Vec<_> = few
                    .iter()
                    .map(|((source, session), _)| scope.spawn(|| source.prompt(&session.key)))
                    .collect();
                running
                    .into_iter()
                    .map(|r| {
                        r.join().unwrap_or_else(|_| {
                            Err(SourceError::new(ErrorKind::Failed, "It stopped working."))
                        })
                    })
                    .collect()
            });
            for (((_, session), tries), result) in few.iter().zip(read) {
                let retry = tries + 1 < PROMPT_TRIES;
                let next = match result {
                    Ok(Some(prompt)) => PromptState::Ready {
                        prompt: Box::new(prompt),
                    },
                    Ok(None) if retry => PromptState::Loading,
                    Ok(None) => PromptState::Unreadable,
                    Err(err) => PromptState::Unknown {
                        problem: err.message,
                    },
                };
                if retry && !matches!(next, PromptState::Ready { .. }) {
                    again.push((session.id.clone(), tries + 1));
                }
                let mut state = self.state();
                // It may have been answered while this was being read.
                if state
                    .sessions
                    .get(&session.id)
                    .is_some_and(|s| s.needs_you())
                {
                    state.prompts.insert(session.id.clone(), next);
                }
            }
        }
        again
    }

    /// Forgets a prompt that was just answered, before the source says so.
    pub fn answered(&self, id: &str) {
        let mut state = self.state();
        state.prompts.remove(id);
        if let Some(session) = state.sessions.get_mut(id) {
            session.asking = None;
            if session.status == "needs_you" {
                session.status = "working".into();
            }
            let session = session.clone();
            self.0
                .hub
                .emit(&json!({"type": "session", "session": session}));
        }
        drop(state);
        self.check_inbox();
    }

    fn publish_inbox(&self) {
        let held = self.0.approvals.pending();
        let mut state = self.state();
        let mut items: Vec<Value> = state
            .sessions
            .values()
            .filter(|s| s.needs_you())
            .map(|s| {
                let prompt = state.prompts.get(&s.id).unwrap_or(&PromptState::Loading);
                json!({"type": "prompt", "id": s.id, "session": s, "prompt": prompt})
            })
            .collect();
        for action in held {
            let session = action
                .session
                .and_then(|n| state.sessions.values().find(|s| s.number == Some(n)));
            // A session with a live prompt is already listed once.
            if action.about_prompt && session.is_some_and(AgentSession::needs_you) {
                continue;
            }
            items.push(json!({
                "type": "held",
                "id": action.id,
                "session": session,
                "action": action,
            }));
        }
        let inbox = Value::from(items);
        if inbox != state.inbox {
            state.inbox = inbox.clone();
            let loaded = state.loaded;
            drop(state);
            if loaded {
                self.0.hub.emit(&json!({"type": "inbox", "inbox": inbox}));
            }
        }
    }

    pub fn approvals(&self) -> &dyn Approvals {
        &*self.0.approvals
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jimmy_plaud::{OpenKind, PlexaSession};

    #[derive(Clone, Default)]
    struct FakePlexa {
        sessions: Vec<PlexaSession>,
        sent: Arc<Mutex<Vec<(u32, String)>>>,
    }

    impl PlexaClient for FakePlexa {
        fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
            Ok(self.sessions.clone())
        }
        fn last_message(&self, _: u32, _: Option<&str>) -> Result<Option<String>> {
            Ok(None)
        }
        fn send_message(&self, session: u32, _: Option<&str>, text: &str) -> Result<()> {
            self.sent.lock().unwrap().push((session, text.to_owned()));
            Ok(())
        }
    }

    /// Session 7 of `widgets` wants a go-ahead, and `live` is what runs now.
    fn store(live: &str, dry_run: bool) -> (GoAheads<FakePlexa>, FakePlexa, tempfile::TempDir) {
        let vault = tempfile::tempdir().unwrap();
        let session = |key: &str, project: &str| -> PlexaSession {
            let project = format!("/work/{project}");
            let session = json!({"number": 7, "key": key, "project": project, "title": "Release"});
            serde_json::from_value(session).unwrap()
        };
        let asked = session("k-widgets", "widgets");
        UnresolvedTracker::for_vault(vault.path())
            .record_open_for(&asked, "Wants to publish it.", OpenKind::Finished)
            .unwrap();
        let plexa = FakePlexa {
            sessions: vec![session(&format!("k-{live}"), live)],
            ..FakePlexa::default()
        };
        (
            GoAheads::new(vault.path(), plexa.clone(), dry_run),
            plexa,
            vault,
        )
    }

    #[test]
    fn a_go_ahead_is_sent_once() {
        let (store, plexa, _vault) = store("widgets", false);
        let held = store.pending();
        assert_eq!(held[0].detail, "Wants to publish it.");
        store.approve(&held[0].id).unwrap();
        assert!(store.pending().is_empty());
        assert!(store.approve(&held[0].id).is_err());
        assert_eq!(
            *plexa.sent.lock().unwrap(),
            [(7, "Yes, go ahead.".to_owned())]
        );
    }

    #[test]
    fn a_go_ahead_never_reaches_another_session_or_leaves_a_dry_run() {
        for (live, dry_run) in [("gadgets", false), ("widgets", true)] {
            let (store, plexa, _vault) = store(live, dry_run);
            let held = store.pending();
            assert!(store.approve(&held[0].id).is_err());
            assert!(plexa.sent.lock().unwrap().is_empty());
            assert_eq!(store.pending().len(), 1, "it still waits");
        }
    }

    #[test]
    fn dismissing_sends_nothing() {
        let (store, plexa, _vault) = store("widgets", false);
        store.deny(&store.pending()[0].id).unwrap();
        assert!(store.pending().is_empty());
        assert!(plexa.sent.lock().unwrap().is_empty());
    }

    #[test]
    fn what_jimmy_holds_back_waits_for_a_click() {
        use jimmy_plaud::{ApprovalOrigin, HeldAction as Action};
        for dry_run in [false, true] {
            let (go_aheads, plexa, vault) = store("widgets", dry_run);
            let held = ApprovalStore::for_vault(vault.path());
            let decisions = Decisions {
                held: held.clone(),
                go_aheads,
            };
            assert_eq!(decisions.pending().len(), 1, "the session's own request");
            let hold = |message: &str| {
                let action = Action::Send {
                    session: 7,
                    session_key: "k-widgets".into(),
                    project: Some("/work/widgets".into()),
                    message: message.into(),
                    interrupt: false,
                    replace_queued: false,
                };
                let risks = action.assess().kinds();
                held.hold(action, risks, ApprovalOrigin::User, None).unwrap()
            };
            hold("Push it to **main** and deploy");
            // One card for the session, and it says what is at stake.
            let [card] = &decisions.pending()[..] else {
                panic!("{:?}", decisions.pending());
            };
            assert_eq!(card.detail, "Push it to **main** and deploy");
            assert_eq!(card.project, "widgets");
            assert!(card.exact && !card.about_prompt);
            assert_eq!(card.risk.as_deref(), Some("push code and deploy"));

            let done = decisions.approve(&card.id);
            let sent = plexa.sent.lock().unwrap().clone();
            if dry_run {
                assert!(done.is_err() && sent.is_empty());
                assert_eq!(held.pending().unwrap().len(), 1, "it still waits");
                continue;
            }
            done.unwrap();
            assert_eq!(sent, [(7, "Push it to **main** and deploy".to_owned())]);
            assert!(decisions.approve(&card.id).is_err(), "only once");

            let second = hold("Delete the branch");
            decisions.deny(&second.id).unwrap();
            assert!(decisions.approve(&second.id).is_err());
            assert_eq!(plexa.sent.lock().unwrap().len(), 1);
        }
    }

    #[test]
    fn an_open_window_soon_sees_what_was_just_held() {
        use jimmy_plaud::{ApprovalOrigin, HeldAction as Action};
        let vault = tempfile::tempdir().unwrap();
        let hub = Hub::in_memory();
        let decisions = Decisions::new(vault.path(), FakePlexa::default(), false);
        let board = Board::start(hub.clone(), Vec::new(), Arc::new(decisions));
        hub.window_opened();
        board.check_inbox();
        thread::sleep(Duration::from_millis(100));
        // As the hook of an agent's own process would.
        let action = Action::Shell {
            command: "git push".into(),
            cwd: "/work/widgets".into(),
        };
        let risks = action.assess().kinds();
        ApprovalStore::for_vault(vault.path())
            .hold(action, risks, ApprovalOrigin::ActionJimmy, None)
            .unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while board.snapshot()["inbox"][0]["action"]["detail"] != "git push" {
            assert!(Instant::now() < until, "{}", board.snapshot());
            thread::sleep(Duration::from_millis(20));
        }
        board.stop();
    }

    #[cfg(unix)]
    #[test]
    fn stopping_leaves_no_process_behind() {
        use crate::agents::PlexaSource;
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let (program, pid) = (dir.path().join("plexa"), dir.path().join("pid"));
        let script = format!(
            "#!/bin/sh\n[ \"$1\" = events ] || {{ echo '[]'; exit; }}\necho $$ > {}\nexec sleep 60\n",
            pid.display()
        );
        crate::testing::write_program(&program, &script);
        let (held, _, _vault) = store("widgets", false);
        let source = Arc::new(PlexaSource::new(program.to_str().unwrap()));
        let board = Board::start(Hub::in_memory(), vec![source], Arc::new(held));
        let until = Instant::now() + Duration::from_secs(8);
        let follower: i32 = loop {
            if let Some(id) = fs::read_to_string(&pid)
                .ok()
                .and_then(|p| p.trim().parse().ok())
            {
                break id;
            }
            assert!(Instant::now() < until, "nothing was followed");
            thread::sleep(Duration::from_millis(10));
        };
        board.stop();
        // Signal 0 only asks whether the process is still there.
        assert_ne!(unsafe { libc::kill(follower, 0) }, 0);
    }
}
