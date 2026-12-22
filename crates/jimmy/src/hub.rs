//! One Jimmy: the conversation, live state and commands that the voice daemon,
//! the companion app and the terminal chat all share.
//!
//! The daemon's worker owns the assistant. Everything else talks to it through
//! a [`Hub`]: it keeps the conversation (on disk, bounded), tells every open
//! window what happened as it happens, and passes requests to the worker.
use crate::{
    plaud::UpdateScope,
    tray::{TrayActivity, TrayCommand, TrayHandle, TrayState},
};
use anyhow::{Context, Result};
use jimmy_proto::Mode;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{HashSet, VecDeque},
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, Weak,
        atomic::{AtomicUsize, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::broadcast;

const HISTORY_FILE: &str = "conversation.jsonl";
const MAX_ENTRIES: usize = 600;
/// Entries are appended, and an update is another line for the same id. Past
/// this many lines the file is rewritten with only what's kept.
const MAX_LINES: usize = MAX_ENTRIES * 3;
/// Messages a slow window may fall behind before it's sent everything afresh.
const EVENT_BACKLOG: usize = 512;

/// Who or what an entry comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Voice,
    App,
    Terminal,
    /// Jimmy, on his own account.
    Jimmy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// The user, to Jimmy.
    You,
    /// Jimmy's answer.
    Jimmy,
    /// News from a session.
    Update,
    /// How a task Jimmy was given went.
    Task,
    /// The user, straight to a session, without Jimmy in between.
    Direct,
    Notice,
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnState {
    Queued,
    Thinking,
    Answered,
    Cancelled,
    Failed,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntrySession {
    pub number: Option<u32>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub project: String,
    #[serde(default)]
    pub title: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub id: u64,
    /// Milliseconds since 1970.
    pub at: i64,
    pub kind: Kind,
    pub source: Source,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<EntrySession>,
    /// The `you` entry this one answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_state: Option<TurnState>,
    /// `finished`, `needs_you` or `ended`, for an update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    /// What was done about it: tasks queued, commands run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<String>,
    /// What became of a direct message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery: Option<crate::agents::Delivery>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_you: bool,
}

impl Entry {
    pub fn new(kind: Kind, source: Source, text: impl Into<String>) -> Self {
        Self {
            id: 0,
            at: 0,
            kind,
            source,
            text: text.into(),
            session: None,
            turn: None,
            turn_state: None,
            event: None,
            actions: Vec::new(),
            delivery: None,
            detail: None,
            needs_you: false,
        }
    }

    pub fn about(mut self, session: EntrySession) -> Self {
        self.session = Some(session);
        self
    }
}

/// A request for the worker.
#[derive(Clone, Debug)]
pub enum HubCommand {
    Chat {
        turn: u64,
        text: String,
        source: Source,
        /// Also say the answer aloud through the daemon's speaker.
        speak: bool,
    },
    Set(TrayCommand),
    /// Stop what the worker is doing now.
    Cancel,
    PushToTalk(bool),
}

type Commands = Box<dyn Fn(HubCommand) -> bool + Send + Sync>;

#[derive(Default)]
struct History {
    entries: VecDeque<Entry>,
    next: u64,
    lines: usize,
}

struct Inner {
    path: Option<PathBuf>,
    history: Mutex<History>,
    events: broadcast::Sender<Arc<str>>,
    commands: Mutex<Option<Commands>>,
    status: Mutex<Value>,
    /// The chat turn the worker is on, and those called off before their turn came.
    running: Mutex<Option<u64>>,
    cancelled: Mutex<HashSet<u64>>,
    windows: AtomicUsize,
}

#[derive(Clone)]
pub struct Hub(Arc<Inner>);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

impl Hub {
    /// Opens the conversation kept in `vault`. A damaged line costs that line.
    pub fn open(vault: &Path) -> Self {
        let path = vault.join(HISTORY_FILE);
        let mut history = load(&path);
        // Whatever was in the middle of being answered won't be any more.
        for entry in &mut history.entries {
            if matches!(
                entry.turn_state,
                Some(TurnState::Queued | TurnState::Thinking)
            ) {
                entry.turn_state = Some(TurnState::Failed);
                entry.detail = Some("Jimmy restarted before answering this.".into());
            }
        }
        Self::with(Some(path), history)
    }

    #[cfg(test)]
    pub fn in_memory() -> Self {
        Self::with(None, History::default())
    }

    fn with(path: Option<PathBuf>, history: History) -> Self {
        Self(Arc::new(Inner {
            path,
            history: Mutex::new(history),
            events: broadcast::channel(EVENT_BACKLOG).0,
            commands: Mutex::new(None),
            status: Mutex::new(json!({})),
            running: Mutex::new(None),
            cancelled: Mutex::new(HashSet::new()),
            windows: AtomicUsize::new(0),
        }))
    }

    // ---- What open windows see ----

    pub fn subscribe(&self) -> broadcast::Receiver<Arc<str>> {
        self.0.events.subscribe()
    }

    pub fn emit(&self, event: &Value) {
        if self.0.events.receiver_count() > 0 {
            let _ = self.0.events.send(event.to_string().into());
        }
    }

    pub fn window_opened(&self) -> usize {
        self.0.windows.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Returns how many windows are left.
    pub fn window_closed(&self) -> usize {
        self.0.windows.fetch_sub(1, Ordering::AcqRel) - 1
    }

    pub fn windows(&self) -> usize {
        self.0.windows.load(Ordering::Acquire)
    }

    pub fn status(&self) -> Value {
        lock(&self.0.status).clone()
    }

    fn set_status(&self, next: Value) {
        let mut status = lock(&self.0.status);
        if *status != next {
            *status = next.clone();
            drop(status);
            self.emit(&json!({"type": "status", "status": next}));
        }
    }

    // ---- The conversation ----

    /// Adds an entry and returns its id.
    pub fn add(&self, mut entry: Entry) -> u64 {
        let mut history = lock(&self.0.history);
        history.next += 1;
        entry.id = history.next;
        entry.at = now_ms();
        history.entries.push_back(entry.clone());
        while history.entries.len() > MAX_ENTRIES {
            history.entries.pop_front();
        }
        self.keep(&mut history, &entry);
        // Sent while the history is held, so entries arrive in order.
        self.emit(&json!({"type": "entry", "entry": entry}));
        entry.id
    }

    pub fn change(&self, id: u64, change: impl FnOnce(&mut Entry)) {
        let mut history = lock(&self.0.history);
        let Some(entry) = history.entries.iter_mut().rev().find(|e| e.id == id) else {
            return;
        };
        let before = entry.clone();
        change(entry);
        if *entry == before {
            return;
        }
        let entry = entry.clone();
        self.keep(&mut history, &entry);
        self.emit(&json!({"type": "entry", "entry": entry}));
    }

    /// Up to `limit` entries before `before` (or the latest), oldest first.
    pub fn history(&self, before: Option<u64>, limit: usize) -> (Vec<Entry>, bool) {
        let history = lock(&self.0.history);
        let earlier: Vec<&Entry> = history
            .entries
            .iter()
            .filter(|e| before.is_none_or(|id| e.id < id))
            .collect();
        let skip = earlier.len().saturating_sub(limit);
        (
            earlier[skip..].iter().map(|e| (*e).clone()).collect(),
            skip > 0,
        )
    }

    pub fn find(&self, matches: impl Fn(&Entry) -> bool) -> Option<Entry> {
        let history = lock(&self.0.history);
        history.entries.iter().rev().find(|e| matches(e)).cloned()
    }

    fn keep(&self, history: &mut History, entry: &Entry) {
        let Some(path) = &self.0.path else { return };
        let written = if history.lines >= MAX_LINES {
            rewrite(path, &history.entries).map(|()| history.lines = history.entries.len())
        } else {
            append(path, entry).map(|()| history.lines += 1)
        };
        if let Err(err) = written {
            eprintln!("jimmy: couldn't save the conversation ({err:#})");
        }
    }

    // ---- Requests to the worker ----

    pub fn connect(&self, commands: impl Fn(HubCommand) -> bool + Send + Sync + 'static) {
        *lock(&self.0.commands) = Some(Box::new(commands));
    }

    /// Passes `command` on. `false` means there is no worker to take it.
    pub fn command(&self, command: HubCommand) -> bool {
        lock(&self.0.commands)
            .as_ref()
            .is_some_and(|send| send(command))
    }

    /// Hands a typed message to Jimmy and returns the turn it started.
    pub fn chat(&self, text: &str, source: Source, speak: bool) -> u64 {
        let mut entry = Entry::new(Kind::You, source, text);
        entry.turn_state = Some(TurnState::Queued);
        let turn = self.add(entry);
        let taken = self.command(HubCommand::Chat {
            turn,
            text: text.to_owned(),
            source,
            speak,
        });
        if !taken {
            self.finish_turn(turn, TurnState::Failed, Some("Jimmy isn't running.".into()));
        }
        turn
    }

    /// Calls a turn off, whether or not it has started. `false`: it was over.
    pub fn cancel_turn(&self, turn: u64) -> bool {
        let running = *lock(&self.0.running) == Some(turn);
        if running {
            return self.command(HubCommand::Cancel);
        }
        let waiting = self
            .find(|e| e.id == turn)
            .is_some_and(|e| e.turn_state == Some(TurnState::Queued));
        if waiting {
            lock(&self.0.cancelled).insert(turn);
            self.finish_turn(turn, TurnState::Cancelled, None);
        }
        waiting
    }

    /// Called by the worker as it takes a turn on. `false`: skip it.
    pub fn start_turn(&self, turn: u64) -> bool {
        if lock(&self.0.cancelled).remove(&turn) {
            return false;
        }
        *lock(&self.0.running) = Some(turn);
        self.change(turn, |e| e.turn_state = Some(TurnState::Thinking));
        true
    }

    pub fn finish_turn(&self, turn: u64, state: TurnState, detail: Option<String>) {
        let mut running = lock(&self.0.running);
        if *running == Some(turn) {
            *running = None;
        }
        drop(running);
        self.change(turn, |e| {
            e.turn_state = Some(state);
            e.detail = detail;
        });
    }
}

fn load(path: &Path) -> History {
    let mut history = History::default();
    let Ok(raw) = fs::read(path) else {
        return history;
    };
    for line in raw.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
        history.lines += 1;
        let Ok(entry) = serde_json::from_slice::<Entry>(line) else {
            continue;
        };
        history.next = history.next.max(entry.id);
        match history.entries.iter_mut().rev().find(|e| e.id == entry.id) {
            Some(known) => *known = entry,
            None => history.entries.push_back(entry),
        }
    }
    while history.entries.len() > MAX_ENTRIES {
        history.entries.pop_front();
    }
    history
}

fn append(path: &Path, entry: &Entry) -> Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    // A write cut short leaves no newline. Starting with one keeps that from
    // spoiling this entry too, and empty lines are skipped on load.
    let mut line = vec![b'\n'];
    serde_json::to_writer(&mut line, entry)?;
    line.push(b'\n');
    private(fs::OpenOptions::new().append(true).create(true))
        .open(path)
        .with_context(|| format!("open {}", path.display()))?
        .write_all(&line)?;
    Ok(())
}

fn rewrite(path: &Path, entries: &VecDeque<Entry>) -> Result<()> {
    let dir = path.parent().context("the conversation has no folder")?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    for entry in entries {
        serde_json::to_writer(&mut file, entry)?;
        file.write_all(b"\n")?;
    }
    file.flush()?;
    file.persist(path)?;
    Ok(())
}

/// Readable by this user only.
pub fn private(options: &mut fs::OpenOptions) -> &mut fs::OpenOptions {
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(options, 0o600);
    options
}

/// The daemon's live state, shown in the tray (if there is one) and the app.
///
/// It stands in for the tray handle in the worker, so whatever the worker
/// already tells the tray reaches the app too.
#[derive(Clone)]
pub struct StatusHandle {
    state: Arc<Mutex<TrayState>>,
    tray: Weak<TrayHandle>,
    /// Held by the worker's copy only, so the icon goes when the worker does.
    _owned: Option<Arc<TrayHandle>>,
    hub: Hub,
    voice: bool,
}

impl StatusHandle {
    pub fn new(state: TrayState, hub: Hub, voice: bool) -> Self {
        let handle = Self {
            state: Arc::new(Mutex::new(state)),
            tray: Weak::new(),
            _owned: None,
            hub,
            voice,
        };
        handle.update(|_| {});
        handle
    }

    /// A copy for the worker that also keeps `tray` alive and up to date, and
    /// one for everyone else that doesn't.
    pub fn with_tray(mut self, tray: Option<TrayHandle>) -> (Self, Self) {
        let owned = tray.map(Arc::new);
        if let Some(tray) = &owned {
            self.tray = Arc::downgrade(tray);
        }
        let mut worker = self.clone();
        worker._owned = owned;
        (worker, self)
    }

    pub fn update(&self, change: impl FnOnce(&mut TrayState) + Send + 'static) {
        let mut state = lock(&self.state);
        change(&mut state);
        let next = state.clone();
        self.hub.set_status(status_json(&next, self.voice));
        drop(state);
        if let Some(tray) = self.tray.upgrade() {
            tray.update(move |shown| *shown = next);
        }
    }

    /// Reflects a setting as soon as it's asked for, wherever that was.
    pub fn apply(&self, command: &TrayCommand) {
        let command = command.clone();
        self.update(move |s| match command {
            TrayCommand::SetMicMuted(v) => s.mic_muted = v,
            TrayCommand::SetUpdatesMuted(v) => s.updates_muted = v,
            TrayCommand::SetAutoPilot(v) => s.auto_pilot = v,
            TrayCommand::SetTtsMuted(v) => {
                s.tts_muted = v;
                s.cue_enabled = !v;
            }
            TrayCommand::SetCueEnabled(v) => s.cue_enabled = v,
            TrayCommand::SetKeepAwake(v) => s.keep_awake = v,
            TrayCommand::SetAecEnabled(v) => s.aec_enabled = v && s.aec_available,
            TrayCommand::SetWakeReply(v) => s.wake_reply = v,
            TrayCommand::SetMode(v) => s.mode = v,
            TrayCommand::SetEndpointMs(v) => s.endpoint_ms = v,
            TrayCommand::SetUpdateScope(v) => s.update_scope = v,
            TrayCommand::SetStaleHours(v) => s.stale_hours = v,
            TrayCommand::SetModel(v) => {
                s.model = if v.is_empty() { "default".into() } else { v };
            }
            // The worker says which model that brings, or that it couldn't.
            TrayCommand::SetBackend(_)
            | TrayCommand::ToggleMeetingRecording
            | TrayCommand::RefreshHotwords
            | TrayCommand::ResetContext
            | TrayCommand::DismissAllUnresolved
            | TrayCommand::CheckForUpdates
            | TrayCommand::InstallUpdate
            | TrayCommand::Quit => {}
        });
    }
}

fn status_json(s: &TrayState, voice: bool) -> Value {
    json!({
        // Whether this Jimmy listens and speaks, or only types.
        "voice": voice,
        "activity": match s.activity {
            TrayActivity::Listening => "standby",
            TrayActivity::FollowUp => "follow_up",
            TrayActivity::Hearing => "hearing",
            TrayActivity::Thinking => "thinking",
            TrayActivity::Speaking => "speaking",
        },
        "mic_muted": s.mic_muted,
        "speech_muted": s.tts_muted,
        "updates": !s.updates_muted,
        "update_scope": match s.update_scope {
            UpdateScope::All => "all",
            UpdateScope::Touched => "touched",
        },
        "auto_pilot": s.auto_pilot,
        "mode": match s.mode {
            Mode::Wake => "wake",
            Mode::Ptt => "ptt",
            Mode::Open => "open",
        },
        "wake_phrase": s.wake_phrase,
        "ptt_hotkey": s.ptt_hotkey,
        "mute_hotkey": s.mute_hotkey,
        "recording": s.flags.meeting_recording,
        "assistant": s.backend.map(|b| b.display_name()),
        "model": s.model,
        "dry_run": s.dry_run,
        "plexa": s.plexa_enabled,
        "stale_hours": s.stale_hours,
        "queued_updates": s.queued_updates,
        "queued_tasks": s.queued_tasks,
        "unresolved": s.unresolved_count,
        "new_version": s.available_update,
        "version": env!("CARGO_PKG_VERSION"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(text: &str) -> Entry {
        Entry::new(Kind::You, Source::App, text)
    }

    #[test]
    fn the_conversation_survives_a_restart_and_a_damaged_line() {
        let dir = tempfile::tempdir().unwrap();
        let hub = Hub::open(dir.path());
        let first = hub.add(said("one"));
        hub.add(said("two"));
        hub.change(first, |e| e.text = "one, edited".into());
        // A write cut short by a crash.
        let path = dir.path().join(HISTORY_FILE);
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"id\":3,\"at\":1,\"ki")
            .unwrap();
        hub.add(said("three"));

        let (entries, more) = Hub::open(dir.path()).history(None, 50);
        let texts: Vec<&str> = entries.iter().map(|e| e.text.as_str()).collect();
        assert_eq!(texts, ["one, edited", "two", "three"]);
        assert!(!more);
    }

    #[test]
    fn the_conversation_stays_bounded_on_disk_and_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        let hub = Hub::open(dir.path());
        for i in 0..(MAX_LINES + 50) {
            hub.add(said(&format!("message {i}")));
        }
        let lines = fs::read_to_string(dir.path().join(HISTORY_FILE))
            .unwrap()
            .lines()
            .filter(|l| !l.is_empty())
            .count();
        assert!(lines <= MAX_LINES, "{lines} lines");
        let (entries, more) = hub.history(None, 10);
        assert_eq!(entries.len(), 10);
        assert!(more);
        let (earlier, _) = hub.history(Some(entries[0].id), 5);
        assert_eq!(earlier.last().unwrap().id, entries[0].id - 1);
        assert_eq!(hub.history(None, usize::MAX).0.len(), MAX_ENTRIES);
    }

    #[test]
    fn an_unanswered_turn_says_so_after_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let hub = Hub::open(dir.path());
        hub.connect(|_| true);
        let turn = hub.chat("still there?", Source::App, false);
        assert!(hub.start_turn(turn));
        let again = Hub::open(dir.path()).find(|e| e.id == turn).unwrap();
        assert_eq!(again.turn_state, Some(TurnState::Failed));
        assert!(again.detail.unwrap().contains("restarted"));
    }

    #[test]
    fn a_waiting_turn_can_be_called_off_before_it_starts() {
        let hub = Hub::in_memory();
        hub.connect(|_| true);
        let first = hub.chat("one", Source::App, false);
        let second = hub.chat("two", Source::App, false);
        assert!(hub.start_turn(first));
        assert!(hub.cancel_turn(second));
        assert!(!hub.start_turn(second));
        hub.finish_turn(first, TurnState::Answered, None);
        assert!(!hub.cancel_turn(first));
    }

    #[test]
    fn a_message_with_nobody_to_take_it_fails_visibly() {
        let hub = Hub::in_memory();
        let turn = hub.chat("hello?", Source::App, false);
        let entry = hub.find(|e| e.id == turn).unwrap();
        assert_eq!(entry.turn_state, Some(TurnState::Failed));
    }
}
