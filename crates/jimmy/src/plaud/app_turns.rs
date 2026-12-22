//! The daemon's side of the companion app: serving it, running what's typed
//! there through the same turn handling as speech, and writing what happens
//! by voice into the shared conversation.
//!
//! The `note_*` functions are called from the worker, wherever something worth
//! showing happens. They do nothing on a thread that has no hub.
use super::{
    ActiveCancelSlot, CancelKind, LocalVoiceCmd, PlaudBrain, PlaudMsg, TurnResult, handle_turn,
    parse_local_voice_command, trigger_cancel,
};
use crate::{
    agents::PlexaSource,
    app::{self, Claim},
    app_server::{AppServer, BrowserVoice, Config},
    board::{Approvals, Board, Decisions},
    hotkey::ControlAction,
    hub::{Entry, EntrySession, Hub, HubCommand, Kind, Source, StatusHandle, TurnState},
    tray::TrayCommand,
};
use jimmy_plaud::{
    ActionTask, ActionTaskResult, CliPlexaClient, HOW_TO_CONFIRM, PlexaEventKind, PlexaEventUpdate, TurnTrust,
    UnresolvedTracker,
};
use std::{
    cell::RefCell,
    collections::HashSet,
    net::{Ipv4Addr, SocketAddr, TcpListener},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

/// How a Jimmy serves the companion app.
#[derive(Default)]
pub enum AppHost {
    #[default]
    Off,
    /// The voice daemon, on this local port.
    Daemon { port: u16 },
    /// A Jimmy without a microphone, started because no daemon was running.
    TextOnly(TextOnly),
}

pub struct TextOnly {
    pub listener: TcpListener,
    pub token: String,
    pub voice: Arc<dyn BrowserVoice>,
    /// Called when the voice daemon starts and takes over.
    pub hand_over: Box<dyn Fn() + Send + Sync>,
}

impl AppHost {
    pub(super) fn is_text_only(&self) -> bool {
        matches!(self, Self::TextOnly(_))
    }

    /// Takes the port. A text-only Jimmy there makes way first, and has saved
    /// the conversation by the time this returns.
    pub(super) fn claim(self) -> Claimed {
        match self {
            Self::Off => Claimed::Off,
            Self::TextOnly(host) => Claimed::Ready {
                listener: host.listener,
                token: host.token,
                voice: Some(host.voice),
                hand_over: Some(host.hand_over),
            },
            Self::Daemon { port } => {
                let token = match crate::app_server::install_token() {
                    Ok(token) => token,
                    Err(err) => {
                        eprintln!("jimmy: companion app unavailable ({err:#})");
                        return Claimed::Off;
                    }
                };
                let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
                match app::claim_port(addr, &token) {
                    Claim::Bound(listener) => Claimed::Ready {
                        listener,
                        token,
                        voice: None,
                        hand_over: None,
                    },
                    Claim::Taken(by) => {
                        eprintln!(
                            "jimmy: port {port} is in use by {by}; the app starts once it's free"
                        );
                        Claimed::Later { addr, token }
                    }
                }
            }
        }
    }
}

pub(super) enum Claimed {
    Off,
    Ready {
        listener: TcpListener,
        token: String,
        voice: Option<Arc<dyn BrowserVoice>>,
        hand_over: Option<Box<dyn Fn() + Send + Sync>>,
    },
    Later {
        addr: SocketAddr,
        token: String,
    },
}

/// Keeps the app served for as long as it lives.
pub(super) struct Serving {
    server: Arc<Mutex<Option<AppServer>>>,
    stop: Arc<AtomicBool>,
}

impl Drop for Serving {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.server.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}

struct Host {
    hub: Hub,
    vault: PathBuf,
    plexa: Option<String>,
    dry_run: bool,
}

impl Host {
    fn serve(
        &self,
        listener: TcpListener,
        token: String,
        voice: Option<Arc<dyn BrowserVoice>>,
        hand_over: Option<Box<dyn Fn() + Send + Sync>>,
    ) -> Option<AppServer> {
        let program = self.plexa.clone().unwrap_or_else(|| "plexa".into());
        let sources = match &self.plexa {
            Some(program) => vec![Arc::new(PlexaSource::new(program.clone())) as Arc<_>],
            None => Vec::new(),
        };
        let approvals = approvals(&self.vault, program, self.dry_run);
        let board = Board::start(self.hub.clone(), sources, approvals);
        let config = Config {
            token,
            vault: self.vault.clone(),
            dry_run: self.dry_run,
            daemon_voice: hand_over.is_none(),
            browser_voice: voice,
            hand_over,
        };
        match AppServer::start(listener, config, self.hub.clone(), board.clone()) {
            Ok(server) => {
                eprintln!(
                    "jimmy: companion app on http://{} (open it with `jimmy app`)",
                    server.addr
                );
                Some(server)
            }
            Err(err) => {
                board.stop();
                eprintln!("jimmy: companion app unavailable ({err:#})");
                None
            }
        }
    }
}

/// The store behind every approve and deny click in the app. This is the only
/// place that picks it, so another store is connected here.
fn approvals(vault: &Path, plexa: String, dry_run: bool) -> Arc<dyn Approvals> {
    Arc::new(Decisions::new(vault, CliPlexaClient::new(plexa), dry_run))
}

pub(super) fn serve(claimed: Claimed, hub: Hub, brain: &PlaudBrain, dry_run: bool) -> Serving {
    let host = Host {
        hub,
        vault: brain.vault().root().to_path_buf(),
        plexa: brain.is_plexa_enabled().then(|| brain.plexa_bin()),
        dry_run,
    };
    let serving = Serving {
        server: Arc::new(Mutex::new(None)),
        stop: Arc::new(AtomicBool::new(false)),
    };
    match claimed {
        Claimed::Off => {}
        Claimed::Ready {
            listener,
            token,
            voice,
            hand_over,
        } => {
            *serving.server.lock().unwrap_or_else(|e| e.into_inner()) =
                host.serve(listener, token, voice, hand_over);
        }
        // Usually the Jimmy this one replaces, on its way out.
        Claimed::Later { addr, token } => {
            let (server, stop) = (serving.server.clone(), serving.stop.clone());
            thread::spawn(move || {
                let mut next = Instant::now();
                while !stop.load(Ordering::Acquire) {
                    if Instant::now() < next {
                        thread::sleep(Duration::from_millis(200));
                        continue;
                    }
                    next = Instant::now() + Duration::from_secs(3);
                    if let Ok(listener) = TcpListener::bind(addr) {
                        let mut slot = server.lock().unwrap_or_else(|e| e.into_inner());
                        if !stop.load(Ordering::Acquire) {
                            *slot = host.serve(listener, token, None, None);
                        }
                        return;
                    }
                }
            });
        }
    }
    serving
}

/// Takes requests from the app to the worker.
pub(super) fn connect(
    hub: &Hub,
    status: &StatusHandle,
    tx: mpsc::Sender<PlaudMsg>,
    active: ActiveCancelSlot,
    mic_muted: Arc<AtomicBool>,
) {
    let status = status.clone();
    hub.connect(move |command| {
        let message = match command {
            HubCommand::Chat { .. } => {
                // Like speech, typing goes ahead of a background summary,
                // which is put back in the queue.
                trigger_cancel(&active, true);
                PlaudMsg::App(command)
            }
            HubCommand::Set(setting) => {
                if let TrayCommand::SetMicMuted(muted) = setting {
                    mic_muted.store(muted, Ordering::Release);
                }
                status.apply(&setting);
                PlaudMsg::Tray(setting)
            }
            HubCommand::Cancel => {
                trigger_cancel(&active, false);
                return true;
            }
            HubCommand::PushToTalk(down) => {
                let what = if down { "pressed" } else { "let go" };
                eprintln!("jimmy: the app's talk button was {what}");
                PlaudMsg::Control(if down {
                    ControlAction::PttStart
                } else {
                    ControlAction::PttStop
                })
            }
        };
        tx.send(message).is_ok()
    });
}

thread_local! {
    static HUB: RefCell<Option<Hub>> = const { RefCell::new(None) };
    /// Tasks the current turn has queued, for the reply that follows.
    static QUEUED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static FAILED: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Makes this thread's `note_*` calls go to `hub`.
pub(super) fn enter(hub: Hub) {
    HUB.with(|h| *h.borrow_mut() = Some(hub));
}

fn with_hub(note: impl FnOnce(&Hub)) {
    HUB.with(|h| {
        if let Some(hub) = &*h.borrow() {
            note(hub);
        }
    });
}

fn add(entry: Entry) {
    if !entry.text.trim().is_empty() {
        with_hub(|hub| {
            hub.add(entry);
        });
    }
}

fn session(number: u32, project: &str, title: &str) -> EntrySession {
    EntrySession {
        number: Some(number),
        id: None,
        project: project.to_owned(),
        title: title.to_owned(),
    }
}

/// The user said something to Jimmy.
pub(super) fn note_heard(text: &str) {
    add(Entry::new(Kind::You, Source::Voice, text));
}

/// Jimmy said something that isn't an answer to a turn.
pub(super) fn note_said(text: &str) {
    add(Entry::new(Kind::Jimmy, Source::Jimmy, text));
}

/// How a spoken turn went.
pub(super) fn note_replied(result: &TurnResult) {
    let reply = take_reply(result, Source::Voice);
    match reply {
        Ok(entry) => add(entry),
        Err(Some(problem)) => add(Entry::new(Kind::Error, Source::Voice, problem)),
        Err(None) => {}
    }
}

pub(super) fn note_tasks(tasks: &[ActionTask]) {
    let lines = tasks.iter().map(|task| {
        let target = task
            .target_session
            .map(|n| format!(" to #{n}"))
            .unwrap_or_default();
        format!("{}{target}: {}", task.action, task.instruction)
    });
    QUEUED.with(|q| q.borrow_mut().extend(lines));
}

pub(super) fn note_turn_failed(err: &anyhow::Error) {
    FAILED.with(|f| *f.borrow_mut() = Some(format!("{err:#}")));
}

/// What a turn came to: an answer, a problem, or nothing (called off).
fn take_reply(result: &TurnResult, source: Source) -> Result<Entry, Option<String>> {
    let actions = QUEUED.with(|q| std::mem::take(&mut *q.borrow_mut()));
    let failed = FAILED.with(|f| f.borrow_mut().take());
    if result.cancelled {
        return Err(None);
    }
    if let Some(problem) = failed {
        return Err(Some(problem));
    }
    let text = result
        .spoken_reply
        .as_ref()
        .or(result.summary.as_ref())
        .filter(|t| !t.trim().is_empty())
        .cloned();
    let text = match text {
        Some(text) => text,
        None if actions.is_empty() => return Err(None),
        None => "On it.".into(),
    };
    let mut entry = Entry::new(Kind::Jimmy, source, text);
    entry.actions = actions;
    Ok(entry)
}

/// A background task finished.
pub(super) fn note_task_result(result: &ActionTaskResult) {
    let text = if result.summary.trim().is_empty() {
        format!(
            "{}: {}",
            result.task.action,
            result.status.label().to_lowercase()
        )
    } else {
        // The window has buttons for this.
        result.summary.replace(
            HOW_TO_CONFIRM,
            "Nothing was done yet: it's under “Needs you”, or say “Jimmy, confirm”.",
        )
    };
    let kind = if result.failed {
        Kind::Error
    } else {
        Kind::Task
    };
    let mut entry = Entry::new(kind, Source::Jimmy, text);
    entry.needs_you = result.needs_user;
    entry.actions.clone_from(&result.commands);
    entry.session = result
        .task
        .target_session
        .or_else(|| result.touched_sessions.first().copied())
        .map(|n| session(n, result.task.project.as_deref().unwrap_or_default(), ""));
    add(entry);
}

pub(super) fn note_notice(text: &str, number: Option<u32>) {
    let mut entry = Entry::new(Kind::Notice, Source::Jimmy, text);
    entry.session = number.map(|n| session(n, "", ""));
    add(entry);
}

fn update_entry(update: &PlexaEventUpdate, text: impl Into<String>) -> Entry {
    let mut entry = Entry::new(Kind::Update, Source::Jimmy, text).about(session(
        update.session_number,
        &update.project_name,
        &update.title,
    ));
    entry.event = Some(
        match update.kind {
            PlexaEventKind::Finished => "finished",
            PlexaEventKind::NeedsYou => "needs_you",
            PlexaEventKind::Ended => "ended",
        }
        .into(),
    );
    entry
}

/// Jimmy's summary of what a session did.
pub(super) fn note_update(update: &PlexaEventUpdate, summary: Option<&str>, needs_you: bool) {
    if let Some(summary) = summary {
        let mut entry = update_entry(update, summary);
        entry.needs_you = needs_you;
        add(entry);
    }
}

/// The news still gets through when it couldn't be summed up.
pub(super) fn note_update_failed(update: &PlexaEventUpdate, err: &anyhow::Error) {
    let what = match update.kind {
        PlexaEventKind::Finished => "Finished.",
        PlexaEventKind::NeedsYou => "Needs you.",
        PlexaEventKind::Ended => "Stopped unexpectedly.",
    };
    let mut entry = update_entry(update, what);
    entry.detail = Some(format!("Jimmy couldn't sum it up: {err:#}"));
    add(entry);
}

/// Auto-pilot answered or nudged a session without asking.
pub(super) fn note_auto_pilot(update: &PlexaEventUpdate, action: &str, reason: &str) {
    let did = if action == "answer" {
        "Auto-pilot answered its prompt"
    } else {
        "Auto-pilot kept it going"
    };
    let mut entry = update_entry(update, format!("{did}: {reason}"));
    entry.event = Some("auto_pilot".into());
    add(entry);
}

/// A spoken command that's carried out on the spot, without the assistant.
pub(super) fn note_command(command: &LocalVoiceCmd) {
    let on = |what: &str, on: bool| format!("{what} {}.", if on { "on" } else { "off" });
    let text = match command {
        LocalVoiceCmd::SetWatchMode { muted, .. } => on("Updates", !muted),
        LocalVoiceCmd::SetAutoPilot(v) => on("Auto-pilot", *v),
        LocalVoiceCmd::SetKeepAwake(v) => on("Keep awake", *v),
        LocalVoiceCmd::SetAec(v) => on("Echo cancellation", *v),
        LocalVoiceCmd::ResetContext => "Fresh start. Jimmy won't look back past this point.".into(),
        _ => return,
    };
    add(Entry::new(Kind::Notice, Source::Voice, text));
}

/// Settings typed as a message work as they do when spoken. Anything else is
/// for the assistant.
fn typed_command(hub: &Hub, brain: &PlaudBrain, text: &str) -> Option<String> {
    let set = |command| hub.command(HubCommand::Set(command));
    let on = |v: bool| if v { "on" } else { "off" };
    Some(match parse_local_voice_command(text, "", false)? {
        LocalVoiceCmd::SetWatchMode { muted, scope } => {
            set(TrayCommand::SetUpdatesMuted(muted));
            if let Some(scope) = scope {
                set(TrayCommand::SetUpdateScope(scope));
            }
            format!("Updates are {}.", on(!muted))
        }
        LocalVoiceCmd::SetAutoPilot(v) => {
            set(TrayCommand::SetAutoPilot(v));
            format!("Auto-pilot is {}.", on(v))
        }
        LocalVoiceCmd::SetKeepAwake(v) => {
            set(TrayCommand::SetKeepAwake(v));
            format!("Keep awake is {}.", on(v))
        }
        LocalVoiceCmd::ResetContext => {
            set(TrayCommand::ResetContext);
            "Fresh start. I won't look back past this point.".into()
        }
        LocalVoiceCmd::DismissUnresolved { session, all } if all || session.is_some() => {
            let tracker = UnresolvedTracker::for_vault(brain.vault().root());
            let why = "dismissed in the app";
            let dismissed = match session {
                Some(n) if !all => tracker.dismiss(n, why).map(usize::from),
                _ => tracker.dismiss_all(why),
            };
            match dismissed {
                Ok(0) => "There was nothing to dismiss.".into(),
                Ok(1) => "Dismissed. I won't bring it up again.".into(),
                Ok(n) => format!("Dismissed {n}. I won't bring them up again."),
                Err(err) => format!("I couldn't dismiss that: {err:#}"),
            }
        }
        _ => return None,
    })
}

#[derive(Default)]
pub(super) struct AppTurnDone {
    pub touched: HashSet<u32>,
    /// Say this aloud: the user asked for it.
    pub speak: Option<String>,
}

/// Runs one request from the app on the worker.
pub(super) fn run(
    command: HubCommand,
    brain: &mut PlaudBrain,
    active: &ActiveCancelSlot,
    json: bool,
) -> AppTurnDone {
    let mut done = AppTurnDone::default();
    let HubCommand::Chat {
        turn,
        text,
        source,
        speak,
    } = command
    else {
        return done;
    };
    let Some(hub) = HUB.with(|h| h.borrow().clone()) else {
        return done;
    };
    if !hub.start_turn(turn) {
        return done;
    }
    if let Some(reply) = typed_command(&hub, brain, &text) {
        let mut entry = Entry::new(Kind::Jimmy, source, reply);
        entry.turn = Some(turn);
        hub.add(entry);
        hub.finish_turn(turn, TurnState::Answered, None);
        return done;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let set_active = |next| *active.lock().unwrap_or_else(|e| e.into_inner()) = next;
    set_active(Some((CancelKind::UserTurn, cancel.clone())));
    // The same turn as a spoken one, only silent: nothing goes to the speaker.
    let trust = TurnTrust::Deliberate;
    let result = handle_turn(brain, 0, None, &text, trust, false, &cancel, true, json, &|_| {});
    set_active(None);
    done.touched.extend(&result.touched);
    match take_reply(&result, source) {
        Ok(mut entry) => {
            entry.turn = Some(turn);
            if speak {
                done.speak = Some(crate::chat::strip_markdown_for_tts(&entry.text));
            }
            hub.add(entry);
            hub.finish_turn(turn, TurnState::Answered, None);
        }
        Err(_) if result.cancelled => hub.finish_turn(turn, TurnState::Cancelled, None),
        Err(problem) => {
            let problem = problem.unwrap_or_else(|| "Jimmy had no answer.".into());
            hub.finish_turn(turn, TurnState::Failed, Some(problem));
        }
    }
    done
}

#[cfg(test)]
mod tests;
