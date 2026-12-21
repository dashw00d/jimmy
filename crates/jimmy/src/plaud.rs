//! Local Plaud + 24/7 Plexa Voice Operator (`jimmy plaud`) and vault CLI (`jimmy notes`).
use crate::{
    hotkey::{
        self, ControlAction, ControlServer, DEFAULT_MUTE_HOTKEY, DEFAULT_PTT_HOTKEY, Hotkey,
        HotkeyHandle,
    },
    keep_awake::KeepAwake,
    print_json,
    tray::{self, TrayActivity, TrayCommand, TrayHandle, TrayState},
};
use anyhow::{Result, ensure};
use clap::{Args, Subcommand, ValueEnum};
use jimmy_plaud::{
    AgyOperatorBackend, AgyRouter, CliPlexaClient, DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_OPERATOR_MODEL, DEFAULT_STALE_HOURS, NoteRecord, NoteStatus, OperatorConfig,
    PlaudConfig, PlaudEngine, PlexaClient, PlexaEventKind, PlexaEventUpdate, PlexaEventWatcher,
    PlexaOperator, StreamCallbacks, Vault, extract_touched_sessions, spawn_plexa_event_watcher,
};
use jimmy_proto::{ClientEvent, Configure, EndReason, Mode, ServerEvent, Turn};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum UpdateScope {
    /// Announce all top-level Plexa agent sessions that finish or ask for input.
    #[default]
    All,
    /// Announce only sessions you interacted with through Jimmy.
    Touched,
}

#[derive(Args, Debug, Clone)]
pub struct PlaudArgs {
    /// Antigravity (`agy`) model for the Plexa voice operator (e.g. gemini-helium-low, gemini-4-neon-low).
    #[arg(long, env = "JIMMY_ROUTER_MODEL")]
    pub router_model: Option<String>,
    /// Directory storing local Plaud audio recordings, JSON metadata, and Markdown notes.
    #[arg(long, env = "JIMMY_NOTES_DIR")]
    pub notes_dir: Option<PathBuf>,
    /// Maximum length in seconds of a single utterance before chunked finalization.
    #[arg(long, default_value_t = 300)]
    pub max_utterance_secs: u32,
    /// Allow read-only Plexa queries while preventing any mutating commands (send/new/close/etc.).
    #[arg(long)]
    pub dry_run: bool,
    /// Disable spoken confirmations and wake replies (log/JSON only).
    #[arg(long)]
    pub no_tts: bool,
    /// Disable the desktop system tray icon (enabled by default on Linux).
    #[arg(long)]
    pub no_tray: bool,
    /// Start with Keep Awake enabled (1px virtual mouse nudge every 60s to prevent screen sleep/idle).
    #[arg(long, env = "JIMMY_KEEP_AWAKE")]
    pub keep_awake: bool,
    /// Disable PipeWire WebRTC acoustic echo cancellation (enabled by default on Linux when available).
    #[arg(long, env = "JIMMY_NO_AEC")]
    pub no_aec: bool,
    /// Global hotkey to toggle microphone mute/unmute (e.g. "Ctrl+Alt+M", "Meta+Shift+M", or "none").
    #[arg(long, env = "JIMMY_MUTE_HOTKEY")]
    pub mute_hotkey: Option<String>,
    /// Global hold-to-talk hotkey (e.g. "Ctrl+Alt+N", or "none").
    #[arg(long, env = "JIMMY_PTT_HOTKEY")]
    pub ptt_hotkey: Option<String>,
    /// Comma-separated trailing stop phrases that end a turn immediately after 0.7s (default: "over", or "none").
    #[arg(long, env = "JIMMY_STOP_WORD", default_value = "over")]
    pub stop_word: String,
    /// Disable automatic spoken summaries when Plexa agents finish or ask for input (enabled by default).
    #[arg(long)]
    pub no_auto_updates: bool,
    /// Which sessions trigger automatic finish/needs-you updates (`all` or `touched`).
    #[arg(long, value_enum, default_value_t = UpdateScope::All)]
    pub auto_updates_scope: UpdateScope,
    /// Also announce child subagent finishes (off by default to keep swarms concise).
    #[arg(long)]
    pub include_subagents: bool,
    /// Hide idle sessions inactive longer than this many hours from each turn snapshot (0 = show all).
    #[arg(long, env = "JIMMY_STALE_HOURS", default_value_t = DEFAULT_STALE_HOURS)]
    pub stale_hours: u64,
    /// Use the strict fixed-schema routing engine instead of the full persistent Plexa operator.
    #[arg(long)]
    pub strict_router: bool,
    /// Minimum confidence (0.0-1.0) for auto-send in `--strict-router` mode.
    #[arg(long, default_value_t = DEFAULT_CONFIDENCE_THRESHOLD)]
    pub confidence: f32,
    /// How often (in seconds) to refresh Parakeet hotwords from active Plexa sessions (0 disables).
    #[arg(long, default_value_t = 60)]
    pub hotword_refresh_secs: u64,
    /// Optional Markdown/text file of extra personal instructions for Jimmy (defaults to ~/.config/jimmy/operator.md if present).
    #[arg(long, env = "JIMMY_OPERATOR_INSTRUCTIONS")]
    pub instructions_file: Option<PathBuf>,
    /// Rotate the persistent `agy` operator process after this many turns to keep latency snappy.
    #[arg(long, default_value_t = 25)]
    pub max_operator_turns: u32,
    /// Disable automatic background update checks against official GitHub Releases.
    #[arg(long, env = "JIMMY_NO_SELF_UPDATE")]
    pub no_self_update: bool,
    /// Automatically download, install, and restart on new releases when idle (defaults to true on Windows, false on Linux).
    #[arg(long, env = "JIMMY_AUTO_UPDATE", num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub auto_update: Option<bool>,
}

#[derive(Subcommand, Debug, Clone)]
pub enum NotesCommand {
    /// List saved local Plaud voice notes.
    List {
        /// Show only notes saved to the local inbox (unrouted).
        #[arg(long, conflicts_with_all = ["sent", "ambiguous", "all"])]
        inbox: bool,
        /// Show only notes where Jimmy acted on Plexa.
        #[arg(long, conflicts_with_all = ["inbox", "ambiguous", "all"])]
        sent: bool,
        /// Show only ambiguous notes awaiting clarification.
        #[arg(long, conflicts_with_all = ["inbox", "sent", "all"])]
        ambiguous: bool,
        /// Include cancelled notes and voice meta-commands.
        #[arg(long, conflicts_with_all = ["inbox", "sent", "ambiguous"])]
        all: bool,
        /// Maximum number of notes to display.
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Override the local Plaud notes directory.
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
    /// Show the full metadata, summary, actions, and transcript of a note (ID, prefix, or "last").
    Show {
        id: String,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
    /// Search local Plaud notes by keyword across titles, summaries, transcripts, and projects.
    Search {
        query: String,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
    /// Send a one-shot text command through the full Plexa voice operator (dry-run unless --live).
    Ask {
        /// Command or question for Jimmy's Plexa operator.
        #[arg(required = true)]
        text: Vec<String>,
        /// Allow mutating Plexa commands (default is dry-run / read-only).
        #[arg(long)]
        live: bool,
        #[arg(long, env = "JIMMY_ROUTER_MODEL")]
        router_model: Option<String>,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
        /// Optional extra operator instructions file (defaults to ~/.config/jimmy/operator.md if present).
        #[arg(long, env = "JIMMY_OPERATOR_INSTRUCTIONS")]
        instructions_file: Option<PathBuf>,
        /// Hide idle sessions inactive longer than this many hours (0 = show all).
        #[arg(long, env = "JIMMY_STALE_HOURS", default_value_t = DEFAULT_STALE_HOURS)]
        stale_hours: u64,
    },
    /// Route (or re-route) a saved note to Plexa via the strict router or directly to --session.
    Route {
        /// Note ID, unique prefix, or "last".
        id: String,
        /// Send directly to this Plexa session number, skipping the LLM router.
        #[arg(long)]
        session: Option<u32>,
        #[arg(long, env = "JIMMY_ROUTER_MODEL")]
        router_model: Option<String>,
        #[arg(long, default_value_t = DEFAULT_CONFIDENCE_THRESHOLD)]
        confidence: f32,
        /// Preview the routing decision without calling `plexa send`.
        #[arg(long)]
        dry_run: bool,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
    /// Test the strict router on a text thought against live Plexa sessions (dry-run unless --send).
    TestRoute {
        /// Thought text to classify and route.
        #[arg(required = true)]
        text: Vec<String>,
        /// Actually deliver the message via `plexa send` (default is dry-run).
        #[arg(long)]
        send: bool,
        #[arg(long, env = "JIMMY_ROUTER_MODEL")]
        router_model: Option<String>,
        #[arg(long, default_value_t = DEFAULT_CONFIDENCE_THRESHOLD)]
        confidence: f32,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
}

pub fn resolve_vault(override_dir: Option<PathBuf>, config_dir: Option<PathBuf>) -> Result<Vault> {
    let dir = match override_dir.or(config_dir) {
        Some(dir) => dir,
        None => Vault::default_dir()?,
    };
    Vault::open(dir)
}

pub fn resolve_router_model(override_model: Option<String>, config_model: Option<String>) -> String {
    override_model
        .or(config_model)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_OPERATOR_MODEL.to_owned())
}

pub enum PlaudBrain {
    Operator(Box<PlexaOperator<CliPlexaClient, AgyOperatorBackend>>),
    StrictRouter(Box<PlaudEngine<CliPlexaClient, AgyRouter>>),
}

impl PlaudBrain {
    fn model_name(&self) -> &str {
        match self {
            Self::Operator(op) => op.model_name(),
            Self::StrictRouter(eng) => eng.router_model(),
        }
    }

    fn mode_label(&self) -> &'static str {
        match self {
            Self::Operator(_) => "Plexa operator",
            Self::StrictRouter(_) => "strict router",
        }
    }

    fn vault(&self) -> &Vault {
        match self {
            Self::Operator(op) => op.vault(),
            Self::StrictRouter(eng) => eng.vault(),
        }
    }

    fn refresh_hotwords(&self) -> Result<(usize, Vec<String>)> {
        match self {
            Self::Operator(op) => op.refresh_hotwords(),
            Self::StrictRouter(eng) => eng.refresh_hotwords(),
        }
    }

    fn warm_up(&mut self) -> Result<()> {
        match self {
            Self::Operator(op) => op.warm_up(),
            Self::StrictRouter(_) => Ok(()),
        }
    }

    fn set_model(&mut self, model: String) {
        if let Self::Operator(op) = self {
            op.set_model(model);
        }
    }

    fn set_stale_hours(&mut self, hours: u64) {
        if let Self::Operator(op) = self {
            op.set_stale_hours(hours);
        }
    }

    fn reset_context(&mut self) {
        if let Self::Operator(op) = self {
            op.reset_context();
        }
    }
}

pub struct PlaudStarter {
    pub brain: PlaudBrain,
    pub wake_phrase: String,
    pub wake_reply: bool,
    pub endpoint_ms: u32,
    pub followup_ms: u32,
    pub no_tts: bool,
    pub tray_enabled: bool,
    pub keep_awake: bool,
    pub aec_enabled: Arc<AtomicBool>,
    pub mute_hotkey: Option<String>,
    pub ptt_hotkey: Option<String>,
    pub json: bool,
    pub dry_run: bool,
    pub auto_updates: bool,
    pub update_scope: UpdateScope,
    pub include_subagents: bool,
    pub stale_hours: u64,
    pub instructions_path: Option<PathBuf>,
    pub hotword_refresh_secs: u64,
    pub no_self_update: bool,
    pub auto_install_updates: bool,
    pub mic_muted: Arc<AtomicBool>,
    pub stop: Arc<AtomicBool>,
}

impl PlaudStarter {
    pub fn start(self, mode: Mode, send: impl Fn(ClientEvent) + Send + 'static) -> PlaudLink {
        let (tx, rx) = mpsc::channel();
        let active_cancel = Arc::new(Mutex::new(None::<Arc<AtomicBool>>));
        let stop_watcher = Arc::new(AtomicBool::new(false));
        // Always run the Plexa watcher so toggling Watch Mode on later via
        // voice or tray immediately starts delivering live & polled updates.
        let alert_tx = tx.clone();
        let plexa_bin = std::env::var("JIMMY_PLEXA_BIN").unwrap_or_else(|_| "plexa".into());
        let watcher = Some(spawn_plexa_event_watcher(
            plexa_bin,
            true,
            true,
            self.include_subagents,
            stop_watcher.clone(),
            move |update| {
                let _ = alert_tx.send(PlaudMsg::PlexaUpdate(update));
            },
        ));
        let explicit_mute = self.mute_hotkey.is_some();
        let mute_spec = self
            .mute_hotkey
            .clone()
            .unwrap_or_else(|| DEFAULT_MUTE_HOTKEY.to_owned());
        let parsed_mute = match Hotkey::parse_opt(&mute_spec) {
            Ok(hk) => hk,
            Err(err) => {
                if !self.json {
                    eprintln!("jimmy: invalid --mute-hotkey ({err:#}); mute hotkey disabled.");
                }
                None
            }
        };
        let explicit_ptt = self.ptt_hotkey.is_some();
        let ptt_spec = self
            .ptt_hotkey
            .clone()
            .unwrap_or_else(|| DEFAULT_PTT_HOTKEY.to_owned());
        let parsed_ptt = match Hotkey::parse_opt(&ptt_spec) {
            Ok(hk) => hk,
            Err(err) => {
                if !self.json {
                    eprintln!("jimmy: invalid --ptt-hotkey ({err:#}); push-to-talk hotkey disabled.");
                }
                None
            }
        };
        let hk_tx = tx.clone();
        let hotkey_handle: Option<HotkeyHandle> = match hotkey::spawn_hotkeys(
            parsed_mute.as_ref().map(|h| (h, explicit_mute)),
            parsed_ptt.as_ref().map(|h| (h, explicit_ptt)),
            move |action| {
                let _ = hk_tx.send(PlaudMsg::Control(action));
            },
        ) {
            Ok(handle) => {
                if !self.json {
                    if let Some(m) = &handle.active_mute {
                        eprintln!("jimmy: mute hotkey active ({m})");
                    }
                    if let Some(p) = &handle.active_ptt {
                        eprintln!("jimmy: push-to-talk hotkey active (Hold {p})");
                    }
                }
                Some(handle)
            }
            Err(err) => {
                if !self.json {
                    eprintln!(
                        "jimmy: global hotkeys unavailable ({err:#}); use tray or `jimmy toggle-mute`."
                    );
                }
                None
            }
        };
        let active_mute_hotkey = hotkey_handle
            .as_ref()
            .and_then(|h| h.active_mute.clone());
        let active_ptt_hotkey = hotkey_handle
            .as_ref()
            .and_then(|h| h.active_ptt.clone());
        let ctrl_tx = tx.clone();
        let control_server: Option<ControlServer> =
            match hotkey::spawn_control_server(self.mic_muted.clone(), move |action| {
                let _ = ctrl_tx.send(PlaudMsg::Control(action));
            }) {
                Ok(srv) => Some(srv),
                Err(err) => {
                    if !self.json {
                        eprintln!("jimmy: control socket unavailable ({err:#}).");
                    }
                    None
                }
            };
        let tray = if self.tray_enabled {
            let (tray_tx, tray_rx) = mpsc::channel();
            let state = TrayState {
                activity: TrayActivity::Listening,
                mic_muted: self.mic_muted.load(Ordering::Acquire),
                updates_muted: !self.auto_updates,
                tts_muted: self.no_tts,
                keep_awake: self.keep_awake,
                aec_enabled: self.aec_enabled.load(Ordering::Acquire),
                aec_available: jimmy_audio::pipewire_aec_available(),
                wake_reply: self.wake_reply,
                dry_run: self.dry_run,
                update_scope: self.update_scope,
                model: self.brain.model_name().to_owned(),
                stale_hours: self.stale_hours,
                wake_phrase: self.wake_phrase.clone(),
                mute_hotkey: active_mute_hotkey,
                ptt_hotkey: active_ptt_hotkey,
                mode,
                endpoint_ms: self.endpoint_ms,
                queued_updates: 0,
                sessions_count: 0,
                last_summary: None,
                available_update: None,
                notes_dir: self.brain.vault().root().to_path_buf(),
                instructions_path: self.instructions_path.clone(),
            };
            match tray::spawn(state, tray_tx, self.mic_muted.clone(), self.stop.clone()) {
                Ok(handle) => {
                    let fwd_tx = tx.clone();
                    thread::spawn(move || {
                        while let Ok(cmd) = tray_rx.recv() {
                            if fwd_tx.send(PlaudMsg::Tray(cmd)).is_err() {
                                break;
                            }
                        }
                    });
                    Some(handle)
                }
                Err(err) => {
                    if !self.json {
                        eprintln!("jimmy: system tray unavailable ({err:#}); continuing headless.");
                    }
                    None
                }
            }
        } else {
            None
        };
        if !self.no_self_update {
            let upd_tx = tx.clone();
            let upd_stop = stop_watcher.clone();
            thread::spawn(move || {
                // Wait 15s after startup so initial voice/model warmup stays instant,
                // then check every 6 hours while running.
                let mut wait_secs = 15u64;
                loop {
                    for _ in 0..wait_secs {
                        if upd_stop.load(Ordering::Acquire) {
                            return;
                        }
                        thread::sleep(Duration::from_secs(1));
                    }
                    if let Ok(info) = crate::updater::check_for_update()
                        && info.update_available
                        && upd_tx
                            .send(PlaudMsg::AppUpdateFound {
                                info: Box::new(info),
                                manual: false,
                            })
                            .is_err()
                    {
                        return;
                    }
                    wait_secs = 6 * 3600;
                }
            });
        }
        let worker_cancel = active_cancel.clone();
        let worker_tx = tx.clone();
        let thread = thread::spawn(move || {
            run_worker(self, mode, send, rx, worker_tx, worker_cancel, tray);
        });
        PlaudLink {
            tx,
            active_cancel,
            stop_watcher,
            watcher,
            _hotkey: hotkey_handle,
            _control: control_server,
            thread: Some(thread),
        }
    }
}

pub struct PlaudLink {
    tx: mpsc::Sender<PlaudMsg>,
    active_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    stop_watcher: Arc<AtomicBool>,
    watcher: Option<PlexaEventWatcher>,
    _hotkey: Option<HotkeyHandle>,
    _control: Option<ControlServer>,
    thread: Option<thread::JoinHandle<()>>,
}

enum PlaudMsg {
    Event {
        event: ServerEvent,
        audio: Option<Vec<i16>>,
    },
    PlexaUpdate(PlexaEventUpdate),
    AppUpdateFound {
        info: Box<crate::updater::UpdateInfo>,
        manual: bool,
    },
    AppUpdateCheckFailed {
        message: String,
    },
    Tray(TrayCommand),
    Control(ControlAction),
    Stop,
}

impl PlaudLink {
    pub fn event(&self, event: &ServerEvent, audio: Option<Vec<i16>>) {
        if matches!(event, ServerEvent::SpeechStart { .. })
            && let Some(cancel) = self
                .active_cancel
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
        {
            cancel.store(true, Ordering::Release);
        }
        let _ = self.tx.send(PlaudMsg::Event {
            event: event.clone(),
            audio,
        });
    }
}

impl Drop for PlaudLink {
    fn drop(&mut self) {
        self.stop_watcher.store(true, Ordering::Release);
        if let Some(cancel) = self
            .active_cancel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            cancel.store(true, Ordering::Release);
        }
        let _ = self.tx.send(PlaudMsg::Stop);
        drop(self.watcher.take());
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

const EXCHANGE_HOLD_SECS: u64 = 90;
const BARE_WAKE_HOLD_SECS: u64 = 30;
const AWAITING_FINAL_SECS: u64 = 15;
const PTT_COOLDOWN_SECS: u64 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExchangeKind {
    /// Bare wake ("Hey Jimmy" -> "Yes?") before any substantive turn.
    BareWake,
    /// Ongoing back-and-forth (status check, brainstorming, clarifying question).
    Ongoing,
    /// Task dispatched or explicitly wrapped up; safe to flush after cooldown.
    Completed,
    /// Proactive background update spoken by Jimmy (never starts a 90s hold).
    ProactiveUpdate,
}

#[derive(Debug, Default)]
struct ExchangeTracker {
    user_speaking: bool,
    jimmy_speaking: bool,
    awaiting_final_until: Option<Instant>,
    followup_until: Option<Instant>,
    hold_until: Option<Instant>,
    kind: Option<ExchangeKind>,
    had_user_turn: bool,
    quick_wrap: bool,
}

impl ExchangeTracker {
    fn blocks_updates(&self, now: Instant) -> bool {
        self.user_speaking
            || self.jimmy_speaking
            || self.awaiting_final_until.is_some_and(|u| now < u)
            || self.followup_until.is_some_and(|u| now < u)
            || self.hold_until.is_some_and(|u| now < u)
    }

    fn next_deadline(&self, now: Instant) -> Option<Instant> {
        [
            self.awaiting_final_until,
            self.followup_until,
            self.hold_until,
        ]
        .into_iter()
        .flatten()
        .filter(|&t| t > now)
        .min()
    }

    /// Expires elapsed timers. Returns `true` if `followup_until` just expired.
    fn expire(&mut self, now: Instant) -> bool {
        if self.awaiting_final_until.is_some_and(|u| now >= u) {
            self.awaiting_final_until = None;
        }
        let mut followup_expired = false;
        if self.followup_until.is_some_and(|u| now >= u) {
            self.followup_until = None;
            followup_expired = true;
        }
        if self.hold_until.is_some_and(|u| now >= u) {
            self.hold_until = None;
        }
        if !self.blocks_updates(now) {
            self.kind = None;
            self.had_user_turn = false;
            self.quick_wrap = false;
        }
        followup_expired
    }

    fn on_user_start(&mut self) {
        self.user_speaking = true;
        self.awaiting_final_until = None;
        self.followup_until = None;
        self.hold_until = None;
        self.quick_wrap = false;
        if self.kind.is_none() || self.kind == Some(ExchangeKind::ProactiveUpdate) {
            self.kind = Some(ExchangeKind::BareWake);
        }
    }

    fn on_user_end(&mut self, now: Instant) {
        self.user_speaking = false;
        self.awaiting_final_until = Some(now + Duration::from_secs(AWAITING_FINAL_SECS));
    }

    fn on_empty_or_filler_final(&mut self, now: Instant) {
        self.user_speaking = false;
        self.awaiting_final_until = None;
        match self.kind {
            Some(ExchangeKind::Ongoing) => {
                self.hold_until = Some(now + Duration::from_secs(EXCHANGE_HOLD_SECS));
            }
            Some(ExchangeKind::BareWake) if !self.had_user_turn && !self.jimmy_speaking => {
                self.kind = None;
            }
            _ => {}
        }
    }

    fn on_bare_wake_final(&mut self) {
        self.user_speaking = false;
        self.awaiting_final_until = None;
        if self.kind != Some(ExchangeKind::Ongoing) {
            self.kind = Some(ExchangeKind::BareWake);
        }
    }

    fn on_user_turn_complete(&mut self, exchange_complete: bool) {
        self.user_speaking = false;
        self.awaiting_final_until = None;
        self.had_user_turn = true;
        self.kind = Some(if exchange_complete {
            ExchangeKind::Completed
        } else {
            ExchangeKind::Ongoing
        });
    }

    fn on_explicit_wrap_up(&mut self) {
        self.user_speaking = false;
        self.awaiting_final_until = None;
        self.kind = Some(ExchangeKind::Completed);
        self.quick_wrap = true;
    }

    fn on_proactive_start(&mut self) {
        self.kind = Some(ExchangeKind::ProactiveUpdate);
        self.had_user_turn = false;
        self.quick_wrap = false;
    }

    fn on_speak_start(&mut self) {
        self.jimmy_speaking = true;
        self.awaiting_final_until = None;
        self.followup_until = None;
        self.hold_until = None;
    }

    /// Updates hold/cooldown state when TTS finishes (or immediately if `--no-tts`).
    /// Returns `true` if the wake-mode follow-up window is now open.
    fn on_speak_end(
        &mut self,
        now: Instant,
        reason: EndReason,
        mode: Mode,
        followup_ms: u32,
        mic_muted: bool,
        has_pending_updates: bool,
    ) -> bool {
        self.jimmy_speaking = false;
        self.awaiting_final_until = None;
        if mic_muted {
            self.reset_idle();
            return false;
        }
        if reason != EndReason::Done {
            self.followup_until = None;
            return false;
        }
        let open_followup = mode == Mode::Wake && followup_ms > 0;
        let quick_wrap = std::mem::take(&mut self.quick_wrap);
        if quick_wrap && has_pending_updates {
            self.followup_until = None;
            self.hold_until = Some(now + Duration::from_secs(1));
            return false;
        }
        if open_followup {
            self.followup_until = Some(now + Duration::from_millis(u64::from(followup_ms)));
        } else {
            self.followup_until = None;
        }
        match self.kind {
            Some(ExchangeKind::Ongoing) => {
                self.hold_until = Some(now + Duration::from_secs(EXCHANGE_HOLD_SECS));
            }
            Some(ExchangeKind::BareWake) => {
                self.hold_until = Some(now + Duration::from_secs(BARE_WAKE_HOLD_SECS));
            }
            Some(ExchangeKind::Completed) => {
                self.hold_until = (!open_followup)
                    .then(|| now + Duration::from_secs(PTT_COOLDOWN_SECS));
            }
            Some(ExchangeKind::ProactiveUpdate) | None => {
                self.hold_until = (!open_followup).then(|| now + Duration::from_secs(2));
            }
        }
        open_followup
    }

    fn on_stt_error(&mut self) {
        self.user_speaking = false;
        self.awaiting_final_until = None;
        if !self.had_user_turn && !self.jimmy_speaking {
            self.kind = None;
        }
    }

    fn reset_idle(&mut self) {
        self.user_speaking = false;
        self.jimmy_speaking = false;
        self.awaiting_final_until = None;
        self.followup_until = None;
        self.hold_until = None;
        self.kind = None;
        self.had_user_turn = false;
        self.quick_wrap = false;
    }
}

fn msg_priority(msg: &PlaudMsg) -> u8 {
    match msg {
        PlaudMsg::Stop => 0,
        PlaudMsg::Control(_) => 1,
        PlaudMsg::Tray(_) => 2,
        PlaudMsg::Event { .. } => 3,
        PlaudMsg::PlexaUpdate(_) => 4,
        PlaudMsg::AppUpdateFound { .. } | PlaudMsg::AppUpdateCheckFailed { .. } => 5,
    }
}

/// Returns `true` when an operator/router turn actually completed or dispatched
/// the user's request (rather than still brainstorming, checking status, or
/// asking a clarifying question).
fn is_exchange_complete(mutated_plexa: bool, spoken_reply: &str, was_cancel: bool) -> bool {
    if was_cancel {
        return true;
    }
    mutated_plexa && !spoken_reply.trim_end().ends_with('?')
}

fn run_worker(
    starter: PlaudStarter,
    mut mode: Mode,
    send: impl Fn(ClientEvent) + Send + 'static,
    rx: mpsc::Receiver<PlaudMsg>,
    self_tx: mpsc::Sender<PlaudMsg>,
    active_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    tray: Option<TrayHandle>,
) {
    let PlaudStarter {
        mut brain,
        wake_phrase,
        wake_reply: _,
        endpoint_ms: _,
        followup_ms,
        mut no_tts,
        tray_enabled: _,
        keep_awake: initial_keep_awake,
        aec_enabled,
        mute_hotkey: _,
        ptt_hotkey: _,
        json,
        dry_run,
        auto_updates,
        mut update_scope,
        include_subagents: _,
        stale_hours: _,
        instructions_path: _,
        hotword_refresh_secs,
        no_self_update: _,
        auto_install_updates,
        mic_muted,
        stop,
    } = starter;

    let refresh_every = (hotword_refresh_secs > 0).then(|| Duration::from_secs(hotword_refresh_secs));
    let mut next_refresh = Instant::now();
    let mut exchange = ExchangeTracker::default();
    let mut pending_updates: VecDeque<PlexaEventUpdate> = VecDeque::new();
    let mut available_app_update: Option<crate::updater::UpdateInfo> = None;
    let mut install_app_update_when_idle = false;
    let mut ready_batch: Vec<PlaudMsg> = Vec::new();
    let mut last_hotwords: Vec<String> = Vec::new();
    let mut ready_announced = false;
    let mut updates_muted = !auto_updates;
    let mut keep_awake = KeepAwake::new(Duration::from_secs(60));
    if initial_keep_awake {
        if let Err(err) = keep_awake.set_enabled(true) {
            if !json {
                eprintln!("jimmy: keep-awake failed to start ({err:#})");
            }
            if let Some(t) = &tray {
                t.update(|s| s.keep_awake = false);
            }
        } else if !json {
            eprintln!("jimmy: keep-awake enabled (1px virtual mouse nudge every 60s)");
        }
    }
    let mut touched_sessions: HashSet<u32> = HashSet::new();
    let mut last_announced: HashMap<(u32, PlexaEventKind), (Instant, String)> = HashMap::new();
    let mut bare_wake_idx: usize = 0;
    let mut thank_you_idx: usize = 0;
    let mut ack_idx: usize = 0;

    let sync_hotwords = |brain: &PlaudBrain,
                         last_hotwords: &mut Vec<String>,
                         scope: UpdateScope,
                         current_mode: Mode,
                         initial: bool| {
        match brain.refresh_hotwords() {
            Ok((sessions, hotwords)) => {
                if let Some(t) = &tray {
                    t.update(move |s| s.sessions_count = sessions);
                }
                if hotwords != *last_hotwords {
                    *last_hotwords = hotwords.clone();
                    send(ClientEvent::Configure(Configure {
                        keywords: Some(hotwords),
                        ..Configure::default()
                    }));
                }
                if initial && !json {
                    let how = match current_mode {
                        Mode::Wake => format!("Say \"{wake_phrase}\" anytime."),
                        Mode::Open => "Start talking anytime.".into(),
                        Mode::Ptt => "Hold push-to-talk hotkey or press Enter to record.".into(),
                    };
                    let dry = if dry_run { " [dry-run]" } else { "" };
                    let updates_str = if auto_updates {
                        match scope {
                            UpdateScope::All => ", auto-updates: all",
                            UpdateScope::Touched => ", auto-updates: touched",
                        }
                    } else {
                        ", auto-updates: off"
                    };
                    eprintln!(
                        "Plaud ready{dry} ({}: {}, {sessions} Plexa sessions, {} hotwords{updates_str}, vault: {}). {how} Press Ctrl+C to stop.",
                        brain.mode_label(),
                        brain.model_name(),
                        last_hotwords.len(),
                        brain.vault().root().display()
                    );
                }
            }
            Err(err) if initial && !json => {
                eprintln!(
                    "Plaud ready ({}: {}, Plexa offline: {err:#}; saving to local vault {}). Press Ctrl+C to stop.",
                    brain.mode_label(),
                    brain.model_name(),
                    brain.vault().root().display()
                );
            }
            Err(_) => {}
        }
    };

    'worker: loop {
        // 1. Always drain ready messages in strict priority order first so user
        //    speech, Final transcripts, hotkeys, and tray commands ALWAYS run
        //    ahead of queued background Plexa updates.
        while let Ok(msg) = rx.try_recv() {
            ready_batch.push(msg);
        }
        if !ready_batch.is_empty() {
            ready_batch.sort_by_key(msg_priority);
            let batch = std::mem::take(&mut ready_batch);
            for msg in batch {
                match msg {
                    PlaudMsg::Stop => break 'worker,
                    PlaudMsg::Control(action) => match action {
                        ControlAction::ToggleMute | ControlAction::SetMute(_) => {
                            let muted = match action {
                                ControlAction::ToggleMute => {
                                    let next = !mic_muted.load(Ordering::Acquire);
                                    mic_muted.store(next, Ordering::Release);
                                    next
                                }
                                ControlAction::SetMute(value) => {
                                    mic_muted.store(value, Ordering::Release);
                                    value
                                }
                                _ => unreachable!(),
                            };
                            if let Some(t) = &tray {
                                t.update(move |s| {
                                    s.mic_muted = muted;
                                    s.activity = TrayActivity::Listening;
                                });
                            }
                            if muted {
                                exchange.reset_idle();
                                send(ClientEvent::Cancel { turn: None });
                            }
                            let msg = if muted { "Mic muted." } else { "Mic on." };
                            if json {
                                let _ = print_json(&serde_json::json!({
                                    "type": "plaud.mic",
                                    "muted": muted,
                                    "reply": msg,
                                }));
                            } else {
                                eprintln!(
                                    "jimmy: microphone {} (hotkey)",
                                    if muted { "muted" } else { "unmuted" }
                                );
                            }
                            if !no_tts {
                                exchange.jimmy_speaking = true;
                                send(ClientEvent::SpeakAppend {
                                    text: msg.to_owned(),
                                    turn: None,
                                });
                                send(ClientEvent::SpeakFlush { turn: None });
                            }
                        }
                        ControlAction::PttStart => {
                            if mic_muted.load(Ordering::Acquire) {
                                if !json {
                                    eprintln!("jimmy: push-to-talk ignored (mic is muted)");
                                }
                                continue;
                            }
                            if let Some(cancel) = active_cancel
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .as_ref()
                            {
                                cancel.store(true, Ordering::Release);
                            }
                            exchange.jimmy_speaking = false;
                            exchange.on_user_start();
                            if let Some(t) = &tray {
                                t.update(|s| s.activity = TrayActivity::Hearing);
                            }
                            if !json {
                                eprintln!("jimmy: push-to-talk — listening...");
                            }
                            send(ClientEvent::ListenStart);
                        }
                        ControlAction::PttStop => {
                            if mic_muted.load(Ordering::Acquire) {
                                continue;
                            }
                            exchange.on_user_end(Instant::now());
                            send(ClientEvent::ListenStop);
                        }
                    },
                    PlaudMsg::Tray(cmd) => match cmd {
                        TrayCommand::SetMicMuted(muted) => {
                            if !json {
                                eprintln!(
                                    "jimmy: microphone {}",
                                    if muted { "muted" } else { "unmuted" }
                                );
                            }
                            if muted {
                                exchange.reset_idle();
                                send(ClientEvent::Cancel { turn: None });
                            }
                        }
                        TrayCommand::SetUpdatesMuted(muted) => {
                            updates_muted = muted;
                            if muted {
                                pending_updates.clear();
                                if let Some(t) = &tray {
                                    t.update(|s| s.queued_updates = 0);
                                }
                            }
                            if !json {
                                eprintln!(
                                    "jimmy: auto-updates {}",
                                    if muted { "muted" } else { "enabled" }
                                );
                            }
                        }
                        TrayCommand::SetTtsMuted(muted) => {
                            no_tts = muted;
                            if muted {
                                exchange.jimmy_speaking = false;
                                send(ClientEvent::SpeakStop { turn: None });
                            }
                            if !json {
                                eprintln!(
                                    "jimmy: voice replies {}",
                                    if muted { "muted" } else { "enabled" }
                                );
                            }
                        }
                        TrayCommand::SetKeepAwake(enabled) => {
                            match keep_awake.set_enabled(enabled) {
                                Ok(()) => {
                                    if !json {
                                        eprintln!(
                                            "jimmy: keep-awake {}",
                                            if enabled { "enabled" } else { "disabled" }
                                        );
                                    }
                                }
                                Err(err) => {
                                    if !json {
                                        eprintln!("jimmy: keep-awake error: {err:#}");
                                    }
                                    if let Some(t) = &tray {
                                        t.update(|s| s.keep_awake = false);
                                    }
                                }
                            }
                        }
                        TrayCommand::SetAecEnabled(enabled) => {
                            let target = enabled && jimmy_audio::pipewire_aec_available();
                            aec_enabled.store(target, Ordering::Release);
                            if let Some(t) = &tray {
                                t.update(move |s| s.aec_enabled = target);
                            }
                            if !json {
                                eprintln!(
                                    "jimmy: echo cancellation {}",
                                    if target { "requested on" } else { "requested off" }
                                );
                            }
                        }
                        TrayCommand::SetWakeReply(enabled) => {
                            send(ClientEvent::Configure(Configure {
                                wake_reply: Some(enabled),
                                ..Configure::default()
                            }));
                        }
                        TrayCommand::SetMode(next_mode) => {
                            mode = next_mode;
                            if mode == Mode::Ptt {
                                exchange.followup_until = None;
                            }
                            send(ClientEvent::Configure(Configure {
                                mode: Some(next_mode),
                                ..Configure::default()
                            }));
                            if !json {
                                eprintln!("jimmy: listening mode -> {next_mode:?}");
                            }
                        }
                        TrayCommand::SetEndpointMs(ms) => {
                            send(ClientEvent::Configure(Configure {
                                endpoint_ms: Some(ms),
                                ..Configure::default()
                            }));
                            if !json {
                                eprintln!(
                                    "jimmy: pause tolerance -> {:.1}s",
                                    f64::from(ms) / 1000.0
                                );
                            }
                        }
                        TrayCommand::SetUpdateScope(scope) => {
                            update_scope = scope;
                            if !json {
                                eprintln!("jimmy: auto-updates scope -> {scope:?}");
                            }
                        }
                        TrayCommand::SetModel(model) => {
                            if !json {
                                eprintln!("jimmy: switching operator model -> {model}");
                            }
                            brain.set_model(model);
                            let _ = brain.warm_up();
                        }
                        TrayCommand::SetStaleHours(hours) => {
                            brain.set_stale_hours(hours);
                            if !json {
                                eprintln!("jimmy: stale session filter -> {hours}h");
                            }
                        }
                        TrayCommand::RefreshHotwords => {
                            sync_hotwords(&brain, &mut last_hotwords, update_scope, mode, false);
                            if !json {
                                eprintln!("jimmy: refreshed Plexa hotwords ({})", last_hotwords.len());
                            }
                        }
                        TrayCommand::ResetContext => {
                            brain.reset_context();
                            exchange.reset_idle();
                            if !json {
                                eprintln!("jimmy: operator context reset");
                            }
                        }
                        TrayCommand::CheckForUpdates => {
                            if !json {
                                eprintln!("jimmy: checking for updates...");
                            }
                            let tx = self_tx.clone();
                            thread::spawn(move || match crate::updater::check_for_update() {
                                Ok(info) => {
                                    let _ = tx.send(PlaudMsg::AppUpdateFound {
                                        info: Box::new(info),
                                        manual: true,
                                    });
                                }
                                Err(err) => {
                                    let _ = tx.send(PlaudMsg::AppUpdateCheckFailed {
                                        message: format!("{err:#}"),
                                    });
                                }
                            });
                        }
                        TrayCommand::InstallUpdate => {
                            if available_app_update.is_some() {
                                install_app_update_when_idle = true;
                            } else {
                                let tx = self_tx.clone();
                                install_app_update_when_idle = true;
                                thread::spawn(move || match crate::updater::check_for_update() {
                                    Ok(info) => {
                                        let _ = tx.send(PlaudMsg::AppUpdateFound {
                                            info: Box::new(info),
                                            manual: true,
                                        });
                                    }
                                    Err(err) => {
                                        let _ = tx.send(PlaudMsg::AppUpdateCheckFailed {
                                            message: format!("{err:#}"),
                                        });
                                    }
                                });
                            }
                        }
                        TrayCommand::Quit => break 'worker,
                    },
                    PlaudMsg::AppUpdateFound { info, manual } => {
                        if info.update_available {
                            let ver = info.latest_version.clone();
                            if !json {
                                eprintln!(
                                    "jimmy: update available v{} -> v{} ({})",
                                    info.current_version, ver, info.notes_url
                                );
                            }
                            if let Some(t) = &tray {
                                let v = ver.clone();
                                t.update(move |s| s.available_update = Some(v));
                            }
                            if auto_install_updates {
                                install_app_update_when_idle = true;
                            }
                            available_app_update = Some(*info);
                        } else {
                            install_app_update_when_idle = false;
                            if manual && !json {
                                eprintln!(
                                    "jimmy: already up to date (v{})",
                                    info.current_version
                                );
                            }
                        }
                    }
                    PlaudMsg::AppUpdateCheckFailed { message } => {
                        install_app_update_when_idle = false;
                        if !json {
                            eprintln!("jimmy: update check failed ({message})");
                        }
                    }
                    PlaudMsg::PlexaUpdate(update) => {
                        if updates_muted {
                            continue;
                        }
                        if update_scope == UpdateScope::Touched
                            && !touched_sessions.contains(&update.session_number)
                        {
                            continue;
                        }
                        let key = (update.session_number, update.kind);
                        if let Some((at, prev_detail)) = last_announced.get(&key) {
                            let elapsed = at.elapsed();
                            // Suppress safety-net poll echo (empty detail or identical text)
                            // within 60s of an event-stream announcement, or any rapid bounce <10s.
                            if elapsed < Duration::from_secs(10)
                                || (elapsed < Duration::from_secs(60)
                                    && (update.detail.is_empty() || *prev_detail == update.detail))
                            {
                                continue;
                            }
                        }
                        let busy = exchange.blocks_updates(Instant::now());
                        enqueue_pending_update(&mut pending_updates, update);
                        let queued = pending_updates.len();
                        if let Some(t) = &tray {
                            t.update(move |s| s.queued_updates = queued);
                        }
                        if busy
                            && !json
                            && let Some(last) = pending_updates.back()
                        {
                            eprintln!(
                                "jimmy: queued Plexa update #{} {} ({:?}) until exchange finishes ({queued} queued)",
                                last.session_number, last.project_name, last.kind
                            );
                        }
                    }
                    PlaudMsg::Event { event, audio } => match event {
                        ServerEvent::Ready { .. } => {
                            ready_announced = true;
                            sync_hotwords(&brain, &mut last_hotwords, update_scope, mode, true);
                            if let Err(err) = brain.warm_up()
                                && !json
                            {
                                eprintln!("jimmy: operator warm-up deferred ({err:#})");
                            }
                            if let Some(period) = refresh_every {
                                next_refresh = Instant::now() + period;
                            }
                        }
                        ServerEvent::Wake { phrase, .. } => {
                            exchange.on_user_start();
                            if let Some(t) = &tray {
                                t.update(|s| s.activity = TrayActivity::Hearing);
                            }
                            if !json {
                                eprintln!("jimmy: heard \"{phrase}\" — listening...");
                            }
                        }
                        ServerEvent::SpeechStart { .. } => {
                            exchange.on_user_start();
                            if let Some(t) = &tray {
                                t.update(|s| s.activity = TrayActivity::Hearing);
                            }
                        }
                        ServerEvent::SpeechEnd { .. } => {
                            exchange.on_user_end(Instant::now());
                        }
                        ServerEvent::Error { .. } => {
                            exchange.on_stt_error();
                        }
                        ServerEvent::SpeakStart { .. } => {
                            exchange.on_speak_start();
                            if let Some(t) = &tray {
                                t.update(|s| s.activity = TrayActivity::Speaking);
                            }
                        }
                        ServerEvent::SpeakEnd { reason, .. } => {
                            let now = Instant::now();
                            let open_followup = exchange.on_speak_end(
                                now,
                                reason,
                                mode,
                                followup_ms,
                                mic_muted.load(Ordering::Acquire),
                                !pending_updates.is_empty(),
                            );
                            if let Some(t) = &tray {
                                let next = if open_followup {
                                    TrayActivity::FollowUp
                                } else {
                                    TrayActivity::Listening
                                };
                                t.update(move |s| s.activity = next);
                            }
                            if !json {
                                if open_followup {
                                    if !pending_updates.is_empty()
                                        && exchange.kind == Some(ExchangeKind::Ongoing)
                                    {
                                        eprintln!(
                                            "jimmy: follow-up window open ({}s); holding {} queued update(s) until exchange finishes (up to {}s)...",
                                            followup_ms.div_ceil(1000),
                                            pending_updates.len(),
                                            EXCHANGE_HOLD_SECS
                                        );
                                    } else {
                                        eprintln!(
                                            "jimmy: follow-up window open ({}s)...",
                                            followup_ms.div_ceil(1000)
                                        );
                                    }
                                } else if !pending_updates.is_empty()
                                    && exchange.kind == Some(ExchangeKind::Ongoing)
                                {
                                    eprintln!(
                                        "jimmy: holding {} queued update(s) until exchange finishes (up to {}s)...",
                                        pending_updates.len(),
                                        EXCHANGE_HOLD_SECS
                                    );
                                }
                            }
                        }
                        ServerEvent::Final { turn, transcript } => {
                            let now = Instant::now();
                            let text = transcript.text.trim();
                            if text.is_empty() || is_filler_only(text) {
                                exchange.on_empty_or_filler_final(now);
                                if let Some(t) = &tray {
                                    let next = if exchange
                                        .followup_until
                                        .is_some_and(|u| Instant::now() < u)
                                    {
                                        TrayActivity::FollowUp
                                    } else {
                                        TrayActivity::Listening
                                    };
                                    t.update(move |s| s.activity = next);
                                }
                                continue;
                            }
                            if !json {
                                eprintln!("You: {text}");
                            }
                            if is_bare_wake_phrase(text, &wake_phrase) {
                                const BARE_WAKE_REPLIES: &[&str] =
                                    &["Yes?", "Yeah?", "What's up?", "Go ahead."];
                                let reply = BARE_WAKE_REPLIES[bare_wake_idx];
                                bare_wake_idx = (bare_wake_idx + 1) % BARE_WAKE_REPLIES.len();
                                exchange.on_bare_wake_final();
                                if !json {
                                    eprintln!("Jimmy (canned): {reply}");
                                } else {
                                    let _ = print_json(&serde_json::json!({
                                        "type": "plaud.wake_reply",
                                        "reply": reply,
                                    }));
                                }
                                if !no_tts {
                                    exchange.jimmy_speaking = true;
                                    send(ClientEvent::SpeakAppend {
                                        text: reply.to_owned(),
                                        turn: Some(turn),
                                    });
                                    send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                } else {
                                    exchange.on_speak_end(
                                        Instant::now(),
                                        EndReason::Done,
                                        mode,
                                        followup_ms,
                                        mic_muted.load(Ordering::Acquire),
                                        !pending_updates.is_empty(),
                                    );
                                    if let Some(t) = &tray {
                                        t.update(|s| s.activity = TrayActivity::Listening);
                                    }
                                }
                                continue;
                            }
                            if let Some(cmd) =
                                parse_local_voice_command(text, !pending_updates.is_empty())
                            {
                                match cmd {
                                    LocalVoiceCmd::DeliverUpdates => {
                                        if !json {
                                            eprintln!(
                                                "jimmy: flushing {} queued update(s) on request",
                                                pending_updates.len()
                                            );
                                        }
                                        exchange.reset_idle();
                                        continue;
                                    }
                                    LocalVoiceCmd::ThankYou => {
                                        const THANK_YOU_REPLIES: &[&str] = &[
                                            "You're welcome.",
                                            "Anytime.",
                                            "You got it.",
                                            "No problem.",
                                        ];
                                        let reply = THANK_YOU_REPLIES[thank_you_idx];
                                        thank_you_idx =
                                            (thank_you_idx + 1) % THANK_YOU_REPLIES.len();
                                        exchange.on_explicit_wrap_up();
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.thank_you",
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy (canned): {reply}");
                                        }
                                        if !no_tts {
                                            exchange.jimmy_speaking = true;
                                            send(ClientEvent::SpeakAppend {
                                                text: reply.to_owned(),
                                                turn: Some(turn),
                                            });
                                            send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !pending_updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::SetAec(enabled) => {
                                        let available = jimmy_audio::pipewire_aec_available();
                                        let actual = enabled && available;
                                        aec_enabled.store(actual, Ordering::Release);
                                        let reply = if enabled && !available {
                                            "Echo cancellation isn't available on this system."
                                        } else if actual {
                                            "Echo cancellation is on."
                                        } else {
                                            "Echo cancellation is off."
                                        };
                                        if let Some(t) = &tray {
                                            t.update(move |s| {
                                                s.aec_enabled = actual;
                                                s.activity = TrayActivity::Listening;
                                            });
                                        }
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.aec",
                                                "enabled": actual,
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy: {reply}");
                                        }
                                        exchange.on_user_turn_complete(true);
                                        if !no_tts {
                                            exchange.jimmy_speaking = true;
                                            send(ClientEvent::SpeakAppend {
                                                text: reply.to_owned(),
                                                turn: Some(turn),
                                            });
                                            send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !pending_updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::FinishExchange => {
                                        exchange.on_explicit_wrap_up();
                                        let reply = if !pending_updates.is_empty() {
                                            "Got it."
                                        } else {
                                            "You got it."
                                        };
                                        if !json {
                                            eprintln!("Jimmy: {reply}");
                                        }
                                        if !no_tts {
                                            exchange.jimmy_speaking = true;
                                            send(ClientEvent::SpeakAppend {
                                                text: reply.to_owned(),
                                                turn: Some(turn),
                                            });
                                            send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !pending_updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::SetWatchMode { muted, scope } => {
                                        updates_muted = muted;
                                        if let Some(next_scope) = scope {
                                            update_scope = next_scope;
                                        }
                                        if muted {
                                            pending_updates.clear();
                                        }
                                        let current_scope = update_scope;
                                        if let Some(t) = &tray {
                                            t.update(move |s| {
                                                s.updates_muted = muted;
                                                s.update_scope = current_scope;
                                                if muted {
                                                    s.queued_updates = 0;
                                                }
                                                s.activity = TrayActivity::Listening;
                                            });
                                        }
                                        let reply = if updates_muted {
                                            "Got it, quiet mode is on — I won't interrupt with automatic updates."
                                                .to_owned()
                                        } else {
                                            watch_mode_confirmation(current_scope)
                                        };
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.updates",
                                                "muted": updates_muted,
                                                "scope": format!("{current_scope:?}").to_ascii_lowercase(),
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy: {reply}");
                                        }
                                        exchange.on_user_turn_complete(true);
                                        if !no_tts {
                                            exchange.jimmy_speaking = true;
                                            send(ClientEvent::SpeakAppend {
                                                text: reply,
                                                turn: Some(turn),
                                            });
                                            send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !pending_updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::SetKeepAwake(enabled) => {
                                        let (actual, reply) = match keep_awake.set_enabled(enabled)
                                        {
                                            Ok(()) => (
                                                enabled,
                                                if enabled {
                                                    "Keep awake is on."
                                                } else {
                                                    "Keep awake is off."
                                                }
                                                .to_owned(),
                                            ),
                                            Err(err) => (
                                                keep_awake.is_enabled(),
                                                format!("Couldn't toggle keep awake: {err}"),
                                            ),
                                        };
                                        if let Some(t) = &tray {
                                            t.update(move |s| {
                                                s.keep_awake = actual;
                                                s.activity = TrayActivity::Listening;
                                            });
                                        }
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.keep_awake",
                                                "enabled": actual,
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy: {reply}");
                                        }
                                        exchange.on_user_turn_complete(true);
                                        if !no_tts {
                                            exchange.jimmy_speaking = true;
                                            send(ClientEvent::SpeakAppend {
                                                text: reply,
                                                turn: Some(turn),
                                            });
                                            send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !pending_updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                }
                            }
                            if let Some(t) = &tray {
                                t.update(|s| s.activity = TrayActivity::Thinking);
                            }
                            let played_ack = if !no_tts {
                                let ack = pick_canned_ack(text, ack_idx);
                                ack_idx = ack_idx.wrapping_add(1);
                                if !json {
                                    eprintln!("Jimmy (ack): {ack}");
                                }
                                // Trailing space lets Chunker speak the 1-word ack immediately
                                // without sending SpeakFlush so the real answer queues cleanly
                                // onto the same open turn.
                                exchange.jimmy_speaking = true;
                                send(ClientEvent::SpeakAppend {
                                    text: format!("{ack} "),
                                    turn: Some(turn),
                                });
                                true
                            } else {
                                false
                            };
                            let cancel = Arc::new(AtomicBool::new(false));
                            *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(cancel.clone());
                            let result = handle_turn(
                                &mut brain,
                                turn,
                                audio.as_deref(),
                                text,
                                played_ack,
                                &cancel,
                                no_tts,
                                json,
                                &send,
                            );
                            touched_sessions.extend(result.touched);
                            *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = None;
                            if result.cancelled {
                                exchange.jimmy_speaking = false;
                                exchange.awaiting_final_until = None;
                            } else {
                                exchange.on_user_turn_complete(result.exchange_complete);
                            }
                            let keep_speaking =
                                !no_tts && !result.cancelled && (played_ack || result.summary.is_some());
                            if keep_speaking {
                                exchange.jimmy_speaking = true;
                            } else if !result.cancelled {
                                exchange.on_speak_end(
                                    Instant::now(),
                                    EndReason::Done,
                                    mode,
                                    followup_ms,
                                    mic_muted.load(Ordering::Acquire),
                                    !pending_updates.is_empty(),
                                );
                            }
                            if let Some(t) = &tray {
                                t.update(move |s| {
                                    if !keep_speaking {
                                        s.activity = TrayActivity::Listening;
                                    }
                                    if let Some(text) = result.summary {
                                        s.last_summary = Some(text);
                                    }
                                });
                            }
                        }
                        _ => {}
                    },
                }
            }
            continue;
        }

        // 2. Expire follow-up / conversation hold timers.
        let now = Instant::now();
        if exchange.expire(now)
            && let Some(t) = &tray
        {
            t.update(|s| {
                if s.activity == TrayActivity::FollowUp {
                    s.activity = TrayActivity::Listening;
                }
            });
        }

        // 2b. Apply staged app self-update only when completely idle.
        if install_app_update_when_idle
            && !exchange.blocks_updates(now)
            && let Some(info) = available_app_update.take()
        {
            install_app_update_when_idle = false;
            if !json {
                eprintln!(
                    "jimmy: installing update v{} -> v{}...",
                    info.current_version, info.latest_version
                );
            }
            match crate::updater::download_and_install(&info) {
                Ok(path) => {
                    if !json {
                        eprintln!(
                            "jimmy: updated to v{} at {} — restarting...",
                            info.latest_version,
                            path.display()
                        );
                    }
                    if let Err(err) = crate::updater::relaunch_after_update()
                        && !json
                    {
                        eprintln!("jimmy: relaunch failed ({err:#}); please restart Jimmy.");
                    }
                    stop.store(true, Ordering::Release);
                    break 'worker;
                }
                Err(err) => {
                    if !json {
                        eprintln!("jimmy: self-update failed ({err:#})");
                    }
                    available_app_update = Some(info);
                }
            }
        }

        // 3. Deliver one queued proactive update only when no user/Jimmy
        //    exchange is active, awaiting Final, in follow-up, or holding.
        if !exchange.blocks_updates(now)
            && !updates_muted
            && let Some(update) = pending_updates.pop_front()
        {
            let queued = pending_updates.len();
            if let Some(t) = &tray {
                t.update(move |s| s.queued_updates = queued);
            }
            if !json {
                eprintln!(
                    "jimmy: Plexa update #{} {} ({:?}){}",
                    update.session_number,
                    update.project_name,
                    update.kind,
                    if queued > 0 {
                        format!(" ({queued} more queued)")
                    } else {
                        String::new()
                    }
                );
            }
            if let Some(t) = &tray {
                t.update(|s| s.activity = TrayActivity::Thinking);
            }
            exchange.on_proactive_start();
            let cancel = Arc::new(AtomicBool::new(false));
            *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = Some(cancel.clone());
            let summary =
                handle_proactive_update(&mut brain, &update, &cancel, no_tts, json, &send);
            *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = None;
            if cancel.load(Ordering::Acquire) {
                // User started talking while we were summarizing this update;
                // put it back at the front so it delivers once the exchange ends.
                pending_updates.push_front(update);
                let queued = pending_updates.len();
                if let Some(t) = &tray {
                    t.update(move |s| s.queued_updates = queued);
                }
            } else {
                let key = (update.session_number, update.kind);
                last_announced.insert(key, (Instant::now(), update.detail.clone()));
                if summary.is_none() && !json {
                    eprintln!(
                        "jimmy: Plexa event #{} {} skipped (silent/cancelled)",
                        update.session_number, update.project_name
                    );
                }
                let keep_speaking = !no_tts && summary.is_some();
                if keep_speaking {
                    exchange.jimmy_speaking = true;
                } else {
                    exchange.kind = None;
                }
                if let Some(t) = &tray {
                    t.update(move |s| {
                        if !keep_speaking {
                            s.activity = TrayActivity::Listening;
                        }
                        if let Some(text) = summary {
                            s.last_summary = Some(text);
                        }
                    });
                }
            }
            continue;
        }

        // 4. Wait until the next event, hotword refresh, or hold/cooldown expiry.
        let mut timeout = match refresh_every {
            Some(period) if ready_announced => {
                let wait = next_refresh.saturating_duration_since(now);
                if wait.is_zero() {
                    sync_hotwords(&brain, &mut last_hotwords, update_scope, mode, false);
                    next_refresh = Instant::now() + period;
                    period
                } else {
                    wait
                }
            }
            _ => Duration::from_secs(60),
        };
        if let Some(deadline) = exchange.next_deadline(now) {
            timeout = timeout.min(deadline.saturating_duration_since(now));
        }
        match rx.recv_timeout(timeout) {
            Ok(msg) => ready_batch.push(msg),
            Err(mpsc::RecvTimeoutError::Disconnected) => break 'worker,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some(period) = refresh_every
                    && ready_announced
                    && Instant::now() >= next_refresh
                {
                    sync_hotwords(&brain, &mut last_hotwords, update_scope, mode, false);
                    next_refresh = Instant::now() + period;
                }
            }
        }
    }
}

/// Queues a proactive Plexa update while Ryan & Jimmy are actively talking,
/// replacing any older queued entry for the same `(session_number, kind)` so
/// duplicate alerts don't stack up.
fn enqueue_pending_update(queue: &mut VecDeque<PlexaEventUpdate>, update: PlexaEventUpdate) {
    if let Some(existing) = queue
        .iter_mut()
        .find(|u| u.session_number == update.session_number && u.kind == update.kind)
    {
        if !update.detail.is_empty() || existing.detail.is_empty() {
            *existing = update;
        }
        return;
    }
    const MAX_QUEUED_UPDATES: usize = 16;
    if queue.len() >= MAX_QUEUED_UPDATES {
        queue.pop_front();
    }
    queue.push_back(update);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocalVoiceCmd {
    SetWatchMode {
        muted: bool,
        scope: Option<UpdateScope>,
    },
    SetKeepAwake(bool),
    SetAec(bool),
    DeliverUpdates,
    ThankYou,
    FinishExchange,
}

fn watch_mode_confirmation(scope: UpdateScope) -> String {
    let base = match scope {
        UpdateScope::All => {
            "Watch mode is on for all Plexa sessions — I'll alert you whenever anything finishes, asks a question, or crashes."
        }
        UpdateScope::Touched => {
            "Watch mode is set to only the sessions you talk to me about."
        }
    };
    if scope != UpdateScope::All {
        return base.to_owned();
    }
    let plexa_bin = std::env::var("JIMMY_PLEXA_BIN").unwrap_or_else(|_| "plexa".into());
    let Ok(sessions) = CliPlexaClient::new(plexa_bin).list_sessions() else {
        return base.to_owned();
    };
    let waiting: Vec<String> = sessions
        .iter()
        .filter(|s| s.is_routable() && s.needs_attention())
        .take(3)
        .map(|s| {
            let proj = s.project_name().replace(['_', '-'], " ");
            match s.asking_text() {
                Some(ask) => format!("{proj} session {} ({ask})", s.number),
                None => format!("{proj} session {}", s.number),
            }
        })
        .collect();
    let working = sessions
        .iter()
        .filter(|s| s.is_routable() && s.is_working())
        .count();
    let mut extras = Vec::new();
    if !waiting.is_empty() {
        extras.push(format!("Right now waiting on you: {}.", waiting.join(", ")));
    }
    if working > 0 {
        extras.push(format!(
            "{working} {} currently working.",
            if working == 1 { "session is" } else { "sessions are" }
        ));
    }
    if extras.is_empty() {
        base.to_owned()
    } else {
        format!("{base} {}", extras.join(" "))
    }
}

fn normalize_phrase(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Returns true when a finalized utterance contains only thinking hesitation
/// fillers (like "Um", "Uh", "Hmm") with no real request, so Jimmy stays quiet
/// instead of interrupting with an ack or LLM round-trip.
fn is_filler_only(text: &str) -> bool {
    let norm = normalize_phrase(text);
    if norm.is_empty() {
        return true;
    }
    norm.split_whitespace().all(|w| {
        matches!(
            w,
            "um" | "umm" | "uh" | "uhh" | "hmm" | "hm" | "er" | "ah" | "mm" | "mhm"
        )
    })
}

/// Returns true when a finalized utterance is just a bare wake phrase,
/// assistant callout, or "are you still listening?" check-in (e.g. "Hey Jimmy",
/// "Jimmy?", "Still there?"), so we answer instantly with "Yes?" / "Yeah?"
/// instead of paying an LLM round-trip.
fn is_bare_wake_phrase(text: &str, wake_phrase: &str) -> bool {
    let norm = normalize_phrase(text);
    if norm.is_empty() {
        return false;
    }
    let wake = normalize_phrase(wake_phrase);
    if !wake.is_empty() && norm == wake {
        return true;
    }
    if matches!(
        norm.as_str(),
        "you there"
            | "still there"
            | "are you there"
            | "are you still there"
            | "are you listening"
            | "still listening"
            | "you listening"
            | "listening"
            | "hello"
            | "hey"
    ) {
        return true;
    }
    let name = wake.split_whitespace().last().unwrap_or("jimmy");
    let words: Vec<&str> = norm.split_whitespace().collect();
    let is_name = |w: &str| w == name || (name == "jimmy" && w == "jimmie");
    match words.as_slice() {
        [w] => is_name(w),
        [prefix, w] => {
            is_name(w)
                && matches!(
                    *prefix,
                    "hey" | "hay" | "hi" | "yo" | "hello" | "ok" | "okay"
                )
        }
        _ => false,
    }
}

/// Picks a crisp 1-word canned acknowledgment spoken the moment a command or
/// follow-up endpoints, so the user knows immediately that Jimmy heard them
/// and is working on it.
fn pick_canned_ack(text: &str, idx: usize) -> &'static str {
    const QUESTION_ACKS: &[&str] = &["Checking.", "Yep.", "Sure.", "Okay."];
    const ACTION_ACKS: &[&str] = &["Yep.", "On it.", "Got it.", "Sure.", "Okay."];
    let trimmed = text.trim();
    let norm = normalize_phrase(trimmed);
    let first = norm.split_whitespace().next().unwrap_or("");
    let is_question = trimmed.ends_with('?')
        || matches!(
            first,
            "what"
                | "whats"
                | "how"
                | "hows"
                | "who"
                | "where"
                | "when"
                | "why"
                | "is"
                | "are"
                | "did"
                | "does"
                | "any"
                | "check"
                | "status"
        );
    let list = if is_question {
        QUESTION_ACKS
    } else {
        ACTION_ACKS
    };
    list[idx % list.len()]
}

fn parse_local_voice_command(text: &str, has_pending_updates: bool) -> Option<LocalVoiceCmd> {
    let norm = normalize_phrase(text);
    if has_pending_updates
        && matches!(
            norm.as_str(),
            "any updates"
                | "what did i miss"
                | "read updates"
                | "deliver updates"
                | "queued updates"
                | "check queued updates"
                | "give me my updates"
                | "play updates"
        )
    {
        return Some(LocalVoiceCmd::DeliverUpdates);
    }
    match norm.as_str() {
        "thank you"
        | "thanks"
        | "thank you jimmy"
        | "thanks jimmy"
        | "thank you so much"
        | "thanks so much"
        | "thanks a lot"
        | "thank you very much"
        | "appreciate it"
        | "i appreciate it"
        | "cheers"
        | "cheers jimmy" => Some(LocalVoiceCmd::ThankYou),
        "that s all"
        | "thats all"
        | "all done"
        | "we re done"
        | "were done"
        | "i m done"
        | "im done"
        | "done for now"
        | "that s it"
        | "thats it" => Some(LocalVoiceCmd::FinishExchange),
        "echo cancel"
        | "echo cancel on"
        | "turn on echo cancel"
        | "enable echo cancel"
        | "echo cancellation"
        | "echo cancellation on"
        | "turn on echo cancellation"
        | "enable echo cancellation"
        | "cancel speaker audio" => Some(LocalVoiceCmd::SetAec(true)),
        "echo cancel off"
        | "turn off echo cancel"
        | "disable echo cancel"
        | "echo cancellation off"
        | "turn off echo cancellation"
        | "disable echo cancellation" => Some(LocalVoiceCmd::SetAec(false)),
        "mute updates"
        | "mute auto updates"
        | "pause updates"
        | "stop updates"
        | "quiet mode"
        | "do not disturb"
        | "turn off updates"
        | "disable updates"
        | "watch mode off"
        | "turn off watch mode"
        | "monitor mode off"
        | "turn off monitor mode" => Some(LocalVoiceCmd::SetWatchMode {
            muted: true,
            scope: None,
        }),
        "watch mode"
        | "watch mode on"
        | "turn on watch mode"
        | "enable watch mode"
        | "monitor mode"
        | "monitor mode on"
        | "turn on monitor mode"
        | "watch all sessions"
        | "watch all"
        | "monitor all sessions"
        | "keep me updated"
        | "keep me up to date"
        | "keep me in the loop"
        | "announce all updates"
        | "unmute updates"
        | "unmute auto updates"
        | "resume updates"
        | "turn on updates"
        | "turn updates back on"
        | "enable updates" => Some(LocalVoiceCmd::SetWatchMode {
            muted: false,
            scope: Some(UpdateScope::All),
        }),
        "only watch my sessions"
        | "watch only my sessions"
        | "watch my sessions"
        | "only sessions i talked to"
        | "only update me on my sessions" => Some(LocalVoiceCmd::SetWatchMode {
            muted: false,
            scope: Some(UpdateScope::Touched),
        }),
        "keep awake"
        | "keep awake on"
        | "turn on keep awake"
        | "turn keep awake on"
        | "enable keep awake"
        | "stay awake"
        | "keep my computer awake"
        | "keep the computer awake"
        | "keep screen on"
        | "keep the screen on"
        | "prevent sleep" => Some(LocalVoiceCmd::SetKeepAwake(true)),
        "keep awake off"
        | "turn off keep awake"
        | "turn keep awake off"
        | "disable keep awake"
        | "stop keep awake"
        | "allow sleep"
        | "let it sleep" => Some(LocalVoiceCmd::SetKeepAwake(false)),
        _ => None,
    }
}

fn handle_proactive_update(
    brain: &mut PlaudBrain,
    update: &PlexaEventUpdate,
    cancel: &AtomicBool,
    no_tts: bool,
    json: bool,
    send: &impl Fn(ClientEvent),
) -> Option<String> {
    match brain {
        PlaudBrain::Operator(op) => {
            let spoke_any = std::cell::Cell::new(false);
            let mut buf = String::new();
            let mut on_delta = |delta: &str| {
                if cancel.load(Ordering::Acquire) {
                    return;
                }
                buf.push_str(delta);
                // Buffer the first few characters so we don't accidentally speak "SILENT".
                if !no_tts && !spoke_any.get() && buf.trim().len() >= 7 {
                    if !buf.trim().eq_ignore_ascii_case("silent") {
                        spoke_any.set(true);
                        send(ClientEvent::SpeakAppend {
                            text: buf.clone(),
                            turn: None,
                        });
                    }
                } else if !no_tts && spoke_any.get() {
                    send(ClientEvent::SpeakAppend {
                        text: delta.to_owned(),
                        turn: None,
                    });
                }
            };
            let mut on_tool = |_: &str| {};
            match op.summarize_event_update(
                update,
                cancel,
                StreamCallbacks {
                    on_delta: &mut on_delta,
                    on_tool: &mut on_tool,
                },
            ) {
                Ok(Some(reply)) => {
                    if cancel.load(Ordering::Acquire) {
                        return None;
                    }
                    if json {
                        let _ = print_json(&serde_json::json!({
                            "type": "plaud.update",
                            "kind": format!("{:?}", update.kind).to_ascii_lowercase(),
                            "session": update.session_number,
                            "project": update.project_name,
                            "summary": reply,
                        }));
                    } else {
                        eprintln!("Plexa update (#{} {}): {reply}", update.session_number, update.project_name);
                    }
                    if !no_tts {
                        if !spoke_any.get() {
                            send(ClientEvent::SpeakAppend {
                                text: reply.clone(),
                                turn: None,
                            });
                        }
                        send(ClientEvent::SpeakFlush { turn: None });
                    }
                    Some(reply)
                }
                Ok(None) => None,
                Err(err) if !cancel.load(Ordering::Acquire) && !json => {
                    eprintln!("jimmy: auto-update summary skipped ({err:#})");
                    None
                }
                Err(_) => None,
            }
        }
        PlaudBrain::StrictRouter(_) => {
            let proj = update.project_name.replace(['_', '-'], " ");
            let title = update.title.replace(['_', '/', '#'], " ");
            let msg = match update.kind {
                PlexaEventKind::Finished => format!(
                    "Heads up, {proj} session {} finished{}.",
                    update.session_number,
                    if title.trim().is_empty() {
                        String::new()
                    } else {
                        format!(", {title}")
                    }
                ),
                PlexaEventKind::NeedsYou => format!(
                    "Heads up, {proj} session {} needs your input{}.",
                    update.session_number,
                    if title.trim().is_empty() {
                        String::new()
                    } else {
                        format!(", {title}")
                    }
                ),
                PlexaEventKind::Ended => format!(
                    "Heads up, {proj} session {} stopped unexpectedly.",
                    update.session_number
                ),
            };
            if json {
                let _ = print_json(&serde_json::json!({
                    "type": "plaud.update",
                    "session": update.session_number,
                    "summary": msg,
                }));
            } else {
                eprintln!("Plexa update: {msg}");
            }
            if !no_tts {
                send(ClientEvent::SpeakAppend {
                    text: msg.clone(),
                    turn: None,
                });
                send(ClientEvent::SpeakFlush { turn: None });
            }
            Some(msg)
        }
    }
}

struct TurnResult {
    touched: Vec<u32>,
    summary: Option<String>,
    exchange_complete: bool,
    cancelled: bool,
}

#[allow(clippy::too_many_arguments)]
fn handle_turn(
    brain: &mut PlaudBrain,
    turn: Turn,
    audio: Option<&[i16]>,
    text: &str,
    played_ack: bool,
    cancel: &AtomicBool,
    no_tts: bool,
    json: bool,
    send: &impl Fn(ClientEvent),
) -> TurnResult {
    match brain {
        PlaudBrain::Operator(op) => {
            let started = Instant::now();
            let spoke_any = std::cell::Cell::new(false);
            let played_heartbeat = std::cell::Cell::new(false);

            let mut on_delta = |delta: &str| {
                if cancel.load(Ordering::Acquire) || no_tts {
                    return;
                }
                if !spoke_any.get() && delta.trim().is_empty() {
                    return;
                }
                spoke_any.set(true);
                send(ClientEvent::SpeakAppend {
                    text: delta.to_owned(),
                    turn: Some(turn),
                });
            };
            let mut on_tool = |summary: &str| {
                if !json {
                    eprintln!("  [{summary}]");
                }
                if !no_tts
                    && !spoke_any.get()
                    && !played_heartbeat.get()
                    && started.elapsed() >= Duration::from_millis(6_500)
                {
                    played_heartbeat.set(true);
                    send(ClientEvent::SpeakAppend {
                        text: "Still on it. ".into(),
                        turn: Some(turn),
                    });
                }
            };

            match op.handle_utterance(
                audio,
                text,
                cancel,
                StreamCallbacks {
                    on_delta: &mut on_delta,
                    on_tool: &mut on_tool,
                },
            ) {
                Ok(outcome) => {
                    let touched = extract_touched_sessions(&outcome.actions);
                    let summary = (!outcome.spoken_reply.trim().is_empty())
                        .then(|| outcome.spoken_reply.clone());
                    let was_cancel =
                        outcome.note.is_none() && outcome.spoken_reply == "Okay, never mind.";
                    let exchange_complete = is_exchange_complete(
                        outcome.mutated_plexa,
                        &outcome.spoken_reply,
                        was_cancel,
                    );
                    if cancel.load(Ordering::Acquire) {
                        return TurnResult {
                            touched,
                            summary: None,
                            exchange_complete: false,
                            cancelled: true,
                        };
                    }
                    if json {
                        let _ = print_json(&serde_json::json!({
                            "type": "plaud.operator",
                            "turn": turn,
                            "outcome": outcome,
                        }));
                    } else {
                        eprintln!(
                            "Jimmy ({:.1}s): {}",
                            outcome.duration_ms as f64 / 1000.0,
                            outcome.spoken_reply
                        );
                    }
                    if !no_tts {
                        if !spoke_any.get() && !outcome.spoken_reply.is_empty() {
                            send(ClientEvent::SpeakAppend {
                                text: outcome.spoken_reply,
                                turn: Some(turn),
                            });
                            spoke_any.set(true);
                        }
                        if spoke_any.get() || played_ack || played_heartbeat.get() {
                            send(ClientEvent::SpeakFlush { turn: Some(turn) });
                        }
                    }
                    TurnResult {
                        touched,
                        summary,
                        exchange_complete,
                        cancelled: false,
                    }
                }
                Err(err) if cancel.load(Ordering::Acquire) => {
                    if !json {
                        eprintln!("jimmy: interrupted ({err:#})");
                    }
                    TurnResult {
                        touched: Vec::new(),
                        summary: None,
                        exchange_complete: false,
                        cancelled: true,
                    }
                }
                Err(err) => {
                    if json {
                        let _ = print_json(&serde_json::json!({
                            "type": "plaud.error",
                            "turn": turn,
                            "error": format!("{err:#}"),
                        }));
                    } else {
                        eprintln!("Jimmy error: {err:#}");
                    }
                    if !no_tts {
                        send(ClientEvent::SpeakAppend {
                            text: "Something went wrong, but I saved your note locally.".into(),
                            turn: Some(turn),
                        });
                        send(ClientEvent::SpeakFlush { turn: Some(turn) });
                    }
                    TurnResult {
                        touched: Vec::new(),
                        summary: None,
                        exchange_complete: false,
                        cancelled: false,
                    }
                }
            }
        }
        PlaudBrain::StrictRouter(engine) => match engine.handle_utterance(audio, text) {
            Ok(outcome) => {
                let touched = outcome
                    .note
                    .as_ref()
                    .and_then(|n| n.routed_session.as_ref())
                    .map(|t| vec![t.session_number])
                    .unwrap_or_default();
                let dispatched = outcome
                    .note
                    .as_ref()
                    .is_some_and(|n| n.status == NoteStatus::Sent);
                let was_cancel = outcome
                    .note
                    .as_ref()
                    .is_some_and(|n| n.status == NoteStatus::Cancelled);
                let exchange_complete =
                    is_exchange_complete(dispatched, &outcome.spoken_reply, was_cancel);
                let summary = Some(outcome.log_line.clone());
                if json {
                    let _ = print_json(&serde_json::json!({
                        "type": "plaud.outcome",
                        "turn": turn,
                        "outcome": outcome,
                    }));
                } else {
                    eprintln!("Jimmy: {}", outcome.log_line);
                    if !outcome.spoken_reply.is_empty() && no_tts {
                        eprintln!("  (reply): {}", outcome.spoken_reply);
                    }
                }
                if !no_tts && (played_ack || !outcome.spoken_reply.is_empty()) {
                    if !outcome.spoken_reply.is_empty() {
                        send(ClientEvent::SpeakAppend {
                            text: outcome.spoken_reply,
                            turn: Some(turn),
                        });
                    }
                    send(ClientEvent::SpeakFlush { turn: Some(turn) });
                }
                TurnResult {
                    touched,
                    summary,
                    exchange_complete,
                    cancelled: false,
                }
            }
            Err(err) => {
                if json {
                    let _ = print_json(&serde_json::json!({
                        "type": "plaud.error",
                        "turn": turn,
                        "error": format!("{err:#}"),
                    }));
                } else {
                    eprintln!("Jimmy error: {err:#}");
                }
                if !no_tts {
                    send(ClientEvent::SpeakAppend {
                        text: "Something went wrong, but I saved your note locally.".into(),
                        turn: Some(turn),
                    });
                    send(ClientEvent::SpeakFlush { turn: Some(turn) });
                }
                TurnResult {
                    touched: Vec::new(),
                    summary: None,
                    exchange_complete: false,
                    cancelled: false,
                }
            }
        },
    }
}

pub fn run_notes(
    command: NotesCommand,
    config_notes_dir: Option<PathBuf>,
    config_router_model: Option<String>,
    wake_phrase: String,
    extra_keywords: Vec<String>,
    json: bool,
) -> Result<()> {
    match command {
        NotesCommand::List {
            inbox,
            sent,
            ambiguous,
            all,
            limit,
            notes_dir,
        } => {
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let filter = if inbox {
                Some(NoteStatus::Inbox)
            } else if sent {
                Some(NoteStatus::Sent)
            } else if ambiguous {
                Some(NoteStatus::Ambiguous)
            } else {
                None
            };
            let mut notes = vault.list(filter, if filter.is_none() && !all { 0 } else { limit })?;
            if filter.is_none() && !all {
                notes.retain(|n| n.status != NoteStatus::Cancelled);
                if limit > 0 && notes.len() > limit {
                    notes.truncate(limit);
                }
            }
            if json {
                print_json(&notes)?;
            } else if notes.is_empty() {
                println!("No notes in {}.", vault.root().display());
            } else {
                for note in &notes {
                    print_note_row(note);
                }
            }
        }
        NotesCommand::Show { id, notes_dir } => {
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let note = vault.get(&id)?;
            if json {
                print_json(&note)?;
            } else {
                print_note_detail(&vault, &note);
            }
        }
        NotesCommand::Search {
            query,
            limit,
            notes_dir,
        } => {
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let notes = vault.search(&query, limit)?;
            if json {
                print_json(&notes)?;
            } else if notes.is_empty() {
                println!("No notes matched \"{query}\".");
            } else {
                for note in &notes {
                    print_note_row(note);
                }
            }
        }
        NotesCommand::Ask {
            text,
            live,
            router_model,
            notes_dir,
            instructions_file,
            stale_hours,
        } => {
            let transcript = text.join(" ");
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let model = resolve_router_model(router_model, config_router_model);
            let cfg = OperatorConfig {
                model: model.clone(),
                dry_run: !live,
                stale_hours,
                wake_phrase,
                extra_keywords,
                custom_instructions_file: instructions_file.clone(),
                ..OperatorConfig::default()
            };
            let backend = AgyOperatorBackend::new(
                cfg.agy_bin.clone(),
                model,
                vault.root().to_path_buf(),
                cfg.max_turns_per_process,
                cfg.turn_timeout,
            )
            .with_custom_instructions(instructions_file);
            let mut op = PlexaOperator::new(vault, CliPlexaClient::default(), backend, cfg);
            let cancel = AtomicBool::new(false);
            let outcome = op.handle_utterance(
                None,
                &transcript,
                &cancel,
                StreamCallbacks {
                    on_delta: &mut |_| {},
                    on_tool: &mut |tool| {
                        if !json {
                            eprintln!("  [{tool}]");
                        }
                    },
                },
            )?;
            if json {
                print_json(&outcome)?;
            } else {
                println!("{}", outcome.spoken_reply);
                if !outcome.actions.is_empty() {
                    eprintln!("Actions ({:.1}s):", outcome.duration_ms as f64 / 1000.0);
                    for a in &outcome.actions {
                        eprintln!("  - {a}");
                    }
                }
            }
        }
        NotesCommand::Route {
            id,
            session,
            router_model,
            confidence,
            dry_run,
            notes_dir,
        } => {
            ensure!(
                (0.0..=1.0).contains(&confidence),
                "--confidence must be between 0.0 and 1.0"
            );
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let model = resolve_router_model(router_model, config_router_model);
            let mut engine = PlaudEngine::new(
                vault,
                CliPlexaClient::default(),
                AgyRouter::new(model),
                PlaudConfig {
                    confidence_threshold: confidence,
                    dry_run,
                    wake_phrase,
                    extra_keywords,
                },
            );
            let outcome = engine.route_existing_note(&id, session)?;
            if json {
                print_json(&outcome)?;
            } else {
                println!("{}", outcome.log_line);
                if !outcome.spoken_reply.is_empty() {
                    println!("Spoken reply: {}", outcome.spoken_reply);
                }
            }
        }
        NotesCommand::TestRoute {
            text,
            send,
            router_model,
            confidence,
            notes_dir,
        } => {
            ensure!(
                (0.0..=1.0).contains(&confidence),
                "--confidence must be between 0.0 and 1.0"
            );
            let transcript = text.join(" ");
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let model = resolve_router_model(router_model, config_router_model);
            let mut engine = PlaudEngine::new(
                vault,
                CliPlexaClient::default(),
                AgyRouter::new(model),
                PlaudConfig {
                    confidence_threshold: confidence,
                    dry_run: !send,
                    wake_phrase,
                    extra_keywords,
                },
            );
            let outcome = engine.handle_utterance(None, &transcript)?;
            if json {
                print_json(&outcome)?;
            } else {
                println!("{}", outcome.log_line);
                if let Some(note) = &outcome.note {
                    if let Some(title) = &note.title {
                        println!("Title:   {title}");
                    }
                    if let Some(summary) = &note.summary {
                        println!("Summary: {summary}");
                    }
                    if let Some(target) = &note.routed_session {
                        println!(
                            "Target:  #{} {} ({}) [confidence {:.2}]",
                            target.session_number,
                            target.session_title,
                            target.project,
                            target.confidence
                        );
                    }
                    if !note.candidates.is_empty() {
                        println!("Candidates:");
                        for cand in &note.candidates {
                            println!(
                                "  - #{} {} ({}) — {}",
                                cand.session_number, cand.label, cand.project, cand.reason
                            );
                        }
                    }
                }
                if !outcome.spoken_reply.is_empty() {
                    println!("Spoken:  {}", outcome.spoken_reply);
                }
            }
        }
    }
    Ok(())
}

fn print_note_row(note: &NoteRecord) {
    let target = note
        .routed_session
        .as_ref()
        .map(|t| format!(" -> #{} {}", t.session_number, t.session_title))
        .unwrap_or_default();
    let title = note.display_title();
    let preview: String = title.chars().take(72).collect();
    println!(
        "{}  [{:9}]  {:>5.1}s  {}{}",
        note.id,
        note.status.as_str(),
        note.duration_secs,
        preview,
        target
    );
}

fn print_note_detail(vault: &Vault, note: &NoteRecord) {
    println!("ID:       {}", note.id);
    println!("Created:  {}", note.created_at);
    println!("Status:   {}", note.status.as_str());
    println!("Duration: {:.2}s", note.duration_secs);
    if let Some(audio) = &note.audio_file {
        println!("Audio:    {}", vault.root().join(audio).display());
    }
    println!(
        "Markdown: {}",
        vault.root().join(format!("{}.md", note.id)).display()
    );
    if let Some(title) = &note.title {
        println!("Title:    {title}");
    }
    if let Some(summary) = &note.summary {
        println!("Summary:  {summary}");
    }
    if let Some(target) = &note.routed_session {
        println!(
            "Routed:   #{} {} ({}) [conf {:.2}] — {}",
            target.session_number,
            target.session_title,
            target.project,
            target.confidence,
            target.reason
        );
    }
    if !note.actions.is_empty() {
        println!("Actions:");
        for action in &note.actions {
            println!("  - {action}");
        }
    }
    if let Some(reply) = &note.reply {
        println!("\nJimmy reply:\n{reply}");
    }
    if !note.candidates.is_empty() {
        println!("Candidates:");
        for cand in &note.candidates {
            println!(
                "  - #{} {} ({}) — {}",
                cand.session_number, cand.label, cand.project, cand.reason
            );
        }
    }
    if let Some(cleaned) = &note.cleaned_message {
        println!("\nMessage:\n{cleaned}");
    }
    println!("\nRaw transcript:\n{}", note.raw_transcript);
    if let Some(err) = &note.error {
        println!("\nError: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_local_mute_and_keep_awake_voice_commands() {
        assert_eq!(
            parse_local_voice_command("Mute updates.", false),
            Some(LocalVoiceCmd::SetWatchMode {
                muted: true,
                scope: None
            })
        );
        assert_eq!(
            parse_local_voice_command("turn updates back on!", false),
            Some(LocalVoiceCmd::SetWatchMode {
                muted: false,
                scope: Some(UpdateScope::All)
            })
        );
        assert_eq!(
            parse_local_voice_command("Watch mode!", false),
            Some(LocalVoiceCmd::SetWatchMode {
                muted: false,
                scope: Some(UpdateScope::All)
            })
        );
        assert_eq!(
            parse_local_voice_command("only watch my sessions", false),
            Some(LocalVoiceCmd::SetWatchMode {
                muted: false,
                scope: Some(UpdateScope::Touched)
            })
        );
        assert_eq!(
            parse_local_voice_command("Keep awake!", false),
            Some(LocalVoiceCmd::SetKeepAwake(true))
        );
        assert_eq!(
            parse_local_voice_command("turn off keep awake", false),
            Some(LocalVoiceCmd::SetKeepAwake(false))
        );
        assert_eq!(
            parse_local_voice_command("That's all.", false),
            Some(LocalVoiceCmd::FinishExchange)
        );
        assert_eq!(
            parse_local_voice_command("We're done!", true),
            Some(LocalVoiceCmd::FinishExchange)
        );
        assert_eq!(
            parse_local_voice_command("Thanks Jimmy", false),
            Some(LocalVoiceCmd::ThankYou)
        );
        assert_eq!(
            parse_local_voice_command("Thank you!", false),
            Some(LocalVoiceCmd::ThankYou)
        );
        assert_eq!(
            parse_local_voice_command("Thanks so much.", true),
            Some(LocalVoiceCmd::ThankYou)
        );
        assert_eq!(
            parse_local_voice_command("Thanks, also check Oathproof", false),
            None
        );
        assert_eq!(
            parse_local_voice_command("echo cancellation on", false),
            Some(LocalVoiceCmd::SetAec(true))
        );
        assert_eq!(
            parse_local_voice_command("turn off echo cancel", false),
            Some(LocalVoiceCmd::SetAec(false))
        );
        // "Any updates?" flushes queued updates locally only when queue is non-empty;
        // otherwise it falls through to the Plexa operator.
        assert_eq!(
            parse_local_voice_command("Any updates?", true),
            Some(LocalVoiceCmd::DeliverUpdates)
        );
        assert_eq!(parse_local_voice_command("Any updates?", false), None);
        assert_eq!(parse_local_voice_command("tell session 3 hi", true), None);
    }

    #[test]
    fn exchange_tracker_never_releases_updates_between_speech_end_and_final() {
        let t0 = Instant::now();
        let mut ex = ExchangeTracker::default();
        assert!(!ex.blocks_updates(t0));
        ex.on_user_start();
        assert!(ex.blocks_updates(t0));
        // User finished talking; Parakeet is transcribing before Final arrives.
        ex.on_user_end(t0);
        assert!(
            ex.blocks_updates(t0 + Duration::from_secs(2)),
            "must block updates while awaiting Final after SpeechEnd"
        );
    }

    #[test]
    fn exchange_tracker_holds_mid_brainstorm_and_releases_after_dispatch() {
        let t0 = Instant::now();
        let mut ex = ExchangeTracker::default();

        // Turn 1: read-only status/brainstorm (not dispatched yet) -> holds 90s!
        ex.on_user_start();
        ex.on_user_end(t0);
        ex.on_user_turn_complete(false);
        ex.on_speak_start();
        ex.on_speak_end(t0 + Duration::from_secs(3), EndReason::Done, Mode::Wake, 12_000, false, true);
        // Past 12s follow-up window (at +25s): MUST STILL HOLD queued updates!
        assert!(
            ex.blocks_updates(t0 + Duration::from_secs(25)),
            "must hold updates during multi-turn brainstorm past 12s followup"
        );
        assert!(!ex.blocks_updates(t0 + Duration::from_secs(95)));

        // Turn 2: Ryan replies and dispatches a task -> completes exchange!
        let t2 = t0 + Duration::from_secs(25);
        ex.on_user_start();
        ex.on_user_end(t2);
        ex.on_user_turn_complete(true);
        ex.on_speak_start();
        ex.on_speak_end(t2 + Duration::from_secs(2), EndReason::Done, Mode::Wake, 12_000, false, true);
        // Held during 12s follow-up cooldown, then released cleanly right after!
        assert!(ex.blocks_updates(t2 + Duration::from_secs(8)));
        assert!(!ex.blocks_updates(t2 + Duration::from_secs(15)));
    }

    #[test]
    fn exchange_tracker_proactive_updates_do_not_trigger_90s_hold() {
        let t0 = Instant::now();
        let mut ex = ExchangeTracker::default();
        ex.on_proactive_start();
        ex.on_speak_start();
        ex.on_speak_end(t0 + Duration::from_secs(4), EndReason::Done, Mode::Wake, 12_000, false, true);
        assert!(ex.blocks_updates(t0 + Duration::from_secs(10)));
        assert!(
            !ex.blocks_updates(t0 + Duration::from_secs(17)),
            "second queued proactive update should deliver after 12s followup, not 90s"
        );
    }

    #[test]
    fn exchange_tracker_explicit_wrap_up_flushes_promptly() {
        let t0 = Instant::now();
        let mut ex = ExchangeTracker::default();
        ex.on_user_start();
        ex.on_user_end(t0);
        ex.on_explicit_wrap_up();
        ex.on_speak_start();
        let open = ex.on_speak_end(
            t0 + Duration::from_secs(1),
            EndReason::Done,
            Mode::Wake,
            12_000,
            false,
            true,
        );
        assert!(!open);
        assert!(!ex.blocks_updates(t0 + Duration::from_secs(3)));
    }

    #[test]
    fn classifies_exchange_completion_and_message_priority() {
        assert!(is_exchange_complete(true, "Sent that to session 78.", false));
        assert!(!is_exchange_complete(
            true,
            "Sent that to session 78. Want me to kick off tests too?",
            false
        ));
        assert!(!is_exchange_complete(false, "Session 78 is still running.", false));
        assert!(is_exchange_complete(false, "Okay, never mind.", true));

        let mut msgs = [
            PlaudMsg::PlexaUpdate(PlexaEventUpdate {
                kind: PlexaEventKind::Finished,
                session_number: 1,
                project: "/p".into(),
                project_name: "p".into(),
                title: "t".into(),
                detail: String::new(),
                is_subagent: false,
            }),
            PlaudMsg::Event {
                event: ServerEvent::SpeechEnd { turn: 1 },
                audio: None,
            },
            PlaudMsg::Event {
                event: ServerEvent::Final {
                    turn: 1,
                    transcript: jimmy_proto::Transcript::default(),
                },
                audio: None,
            },
            PlaudMsg::Control(ControlAction::PttStart),
        ];
        msgs.sort_by_key(msg_priority);
        assert!(matches!(msgs[0], PlaudMsg::Control(ControlAction::PttStart)));
        assert!(matches!(
            msgs[1],
            PlaudMsg::Event {
                event: ServerEvent::SpeechEnd { .. },
                ..
            }
        ));
        assert!(matches!(
            msgs[2],
            PlaudMsg::Event {
                event: ServerEvent::Final { .. },
                ..
            }
        ));
        assert!(matches!(msgs[3], PlaudMsg::PlexaUpdate(_)));
    }

    #[test]
    fn detects_bare_wake_phrases_without_swallowing_commands() {
        assert!(is_bare_wake_phrase("Hey Jimmy.", "hey jimmy"));
        assert!(is_bare_wake_phrase("Hey, Jimmy?", "hey jimmy"));
        assert!(is_bare_wake_phrase("Jimmy!", "hey jimmy"));
        assert!(is_bare_wake_phrase("Yo Jimmy", "hey jimmy"));
        assert!(is_bare_wake_phrase("Hay Jimmie", "hey jimmy"));
        assert!(is_bare_wake_phrase("Still there?", "hey jimmy"));
        assert!(is_bare_wake_phrase("Are you listening?", "hey jimmy"));
        assert!(is_bare_wake_phrase("You there?", "hey jimmy"));
        assert!(!is_bare_wake_phrase(
            "Hey Jimmy what's going on with Oathproof?",
            "hey jimmy"
        ));
        assert!(!is_bare_wake_phrase("Yes.", "hey jimmy"));
        assert!(!is_bare_wake_phrase("", "hey jimmy"));
    }

    #[test]
    fn picks_short_canned_acks_for_questions_and_actions() {
        assert_eq!(pick_canned_ack("What's going on with Oathproof?", 0), "Checking.");
        assert_eq!(pick_canned_ack("Check on session 3", 0), "Checking.");
        assert_eq!(pick_canned_ack("Yes.", 0), "Yep.");
        assert_eq!(pick_canned_ack("Tell them to push it", 1), "On it.");
        assert_eq!(pick_canned_ack("Send that over", 2), "Got it.");
    }

    #[test]
    fn ignores_standalone_thinking_fillers() {
        assert!(is_filler_only("Um"));
        assert!(is_filler_only("uh... hmm"));
        assert!(!is_filler_only("Yes."));
        assert!(!is_filler_only("Um check Oathproof"));
    }

    #[test]
    fn pending_update_queue_deduplicates_and_preserves_order() {
        let mut q = VecDeque::new();
        let mk = |n: u32, kind: PlexaEventKind, detail: &str| PlexaEventUpdate {
            kind,
            session_number: n,
            project: "/p".into(),
            project_name: "Oathproof".into(),
            title: "T".into(),
            detail: detail.into(),
            is_subagent: false,
        };
        enqueue_pending_update(&mut q, mk(78, PlexaEventKind::Finished, "first"));
        enqueue_pending_update(&mut q, mk(42, PlexaEventKind::NeedsYou, "pick option"));
        enqueue_pending_update(&mut q, mk(78, PlexaEventKind::Finished, "newer detail"));
        assert_eq!(q.len(), 2);
        assert_eq!(q[0].session_number, 78);
        assert_eq!(q[0].detail, "newer detail");
        assert_eq!(q[1].session_number, 42);
    }
}
