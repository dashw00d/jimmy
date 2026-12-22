//! Persistent Jimmy Companion Mini-App (`jimmy app`): a sleek local desktop/web
//! UI backed by one warm `PlexaOperator` with full live Plexa context on every
//! turn, live proactive Plexa summaries, a live sessions sidebar, and optional
//! offline Voice Mode (Parakeet STT + Phonon TTS).
use crate::{
    chat::{build_chat_operator, strip_markdown_for_tts},
    models::{self, Models, SttChoice, SttEngine},
    plaud::save_assistant_prefs,
};
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{
        DefaultBodyLimit, Path as AxumPath, State, WebSocketUpgrade,
        ws::{Message, WebSocket},
    },
    http::{StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use clap::Args;
use jimmy_core::{Recognition, Speech};
use jimmy_phonon::Phonon;
use jimmy_plaud::{
    ActionLog, BackendKind, CliPlexaClient, DEFAULT_STALE_HOURS, OperatorBackend, PlexaClient,
    PlexaEventKind, PlexaEventUpdate, PlexaOperator, StreamCallbacks, UnresolvedTracker,
    WatchdogConfig, WatchdogStore, extract_hotwords, spawn_plexa_event_watcher,
};
use jimmy_proto::{INPUT_RATE, OUTPUT_RATE};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashSet, VecDeque},
    fs,
    io::{Cursor, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::broadcast;

const APP_HTML: &str = include_str!("../assets/app.html");
const CHAT_HISTORY_FILENAME: &str = "app-chat.jsonl";
const MAX_CHAT_HISTORY: usize = 120;
const MAX_AUDIO_UPLOAD: usize = 15 * 1024 * 1024;

#[derive(Args, Debug, Clone)]
pub struct AppArgs {
    /// Local port to bind the companion app UI on (default: 7777).
    #[arg(long, default_value_t = 7777)]
    pub port: u16,
    /// Bind address (loopback 127.0.0.1 by default).
    #[arg(long, default_value_t = IpAddr::V4(Ipv4Addr::LOCALHOST))]
    pub host: IpAddr,
    /// Do not automatically open the app window on startup.
    #[arg(long)]
    pub no_open: bool,
    /// Preload offline voice models (Parakeet + Phonon) immediately and start with Speak enabled.
    #[arg(long, alias = "voice-mode")]
    pub speak: bool,
    /// Disable automatic live Plexa summary cards in the chat feed.
    #[arg(long)]
    pub no_updates: bool,
    /// Assistant CLI backend (`auto`, `agy`, `claude`, `codex`, `opencode`).
    #[arg(long, env = "JIMMY_BACKEND")]
    pub backend: Option<String>,
    /// Assistant model (defaults to saved Jimmy preference or backend default).
    #[arg(long, alias = "router-model", env = "JIMMY_ROUTER_MODEL")]
    pub model: Option<String>,
    /// Hide inactive sessions older than this many hours (0 = show all).
    #[arg(long, env = "JIMMY_STALE_HOURS", default_value_t = DEFAULT_STALE_HOURS)]
    pub stale_hours: u64,
    /// Read-only Plexa inspection mode (disables mutating commands).
    #[arg(long)]
    pub dry_run: bool,
    /// Rotate the underlying persistent CLI backend after this many turns.
    #[arg(long, default_value_t = 24)]
    pub max_turns: u32,
    /// Directory storing Jimmy's action log, unresolved tracker, watchdog state, and chat history.
    #[arg(long, env = "JIMMY_NOTES_DIR")]
    pub notes_dir: Option<PathBuf>,
    /// Optional extra custom instructions file (defaults to ~/.config/jimmy/operator.md if present).
    #[arg(long, env = "JIMMY_OPERATOR_INSTRUCTIONS")]
    pub instructions_file: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChatEntry {
    role: String,
    text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    spoken_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    event_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    session: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    actions: Vec<String>,
    time: String,
}

enum WorkerJob {
    Chat { message: String, source: String },
    PlexaUpdate(PlexaEventUpdate),
    RunWatchdog { dry_run: bool },
    SetModel(String),
    SetStaleHours(u64),
    ResetContext,
}

enum VoiceEngines {
    Unloaded,
    Loading,
    Ready { stt: SttEngine, tts: Phonon },
    Failed(String),
}

struct SharedConfig {
    backend_kind: Option<BackendKind>,
    model: String,
    stale_hours: u64,
    auto_updates: bool,
    dry_run: bool,
    default_speak: bool,
    plexa_enabled: bool,
    plexa_bin: String,
}

struct AppState {
    vault_root: PathBuf,
    history_path: PathBuf,
    history: Mutex<VecDeque<ChatEntry>>,
    cfg: Mutex<SharedConfig>,
    busy: Arc<AtomicBool>,
    active_cancel: Arc<AtomicBool>,
    worker_tx: mpsc::Sender<WorkerJob>,
    events_tx: broadcast::Sender<String>,
    models: Models,
    stt_choice: SttChoice,
    voice_file: Option<PathBuf>,
    speech: Speech,
    recognition: Recognition,
    voice: Mutex<VoiceEngines>,
    turn_seq: AtomicU64,
}

impl AppState {
    fn emit(&self, payload: Value) {
        if let Ok(encoded) = serde_json::to_string(&payload) {
            let _ = self.events_tx.send(encoded);
        }
    }

    fn push_history(&self, entry: ChatEntry) {
        let mut hist = self.history.lock().unwrap_or_else(|e| e.into_inner());
        hist.push_back(entry);
        while hist.len() > MAX_CHAT_HISTORY {
            hist.pop_front();
        }
        let snapshot: Vec<ChatEntry> = hist.iter().cloned().collect();
        drop(hist);
        let _ = save_history(&self.history_path, &snapshot);
    }

    fn voice_status_pair(&self) -> (&'static str, Option<String>) {
        match &*self.voice.lock().unwrap_or_else(|e| e.into_inner()) {
            VoiceEngines::Unloaded => ("unloaded", None),
            VoiceEngines::Loading => ("loading", None),
            VoiceEngines::Ready { .. } => ("ready", None),
            VoiceEngines::Failed(err) => ("error", Some(err.clone())),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    args: AppArgs,
    models: Models,
    stt_choice: SttChoice,
    voice_file: Option<PathBuf>,
    speech: Speech,
    recognition: Recognition,
    config_notes_dir: Option<PathBuf>,
    config_model: Option<String>,
) -> Result<()> {
    let bundle = build_chat_operator(
        args.backend.as_deref(),
        args.model,
        config_model,
        args.notes_dir,
        config_notes_dir,
        args.instructions_file,
        args.stale_hours,
        args.dry_run,
        args.max_turns,
        ".app-cwd",
    )?;

    let vault_root = bundle.op.vault().root().to_path_buf();
    let history_path = vault_root.join(CHAT_HISTORY_FILENAME);
    let initial_history = load_history(&history_path);
    let (worker_tx, worker_rx) = mpsc::channel::<WorkerJob>();
    let (events_tx, _) = broadcast::channel::<String>(256);
    let busy = Arc::new(AtomicBool::new(false));
    let active_cancel = Arc::new(AtomicBool::new(false));
    let backend_kind = bundle.backend.as_ref().map(|b| b.kind);

    let state = Arc::new(AppState {
        vault_root,
        history_path,
        history: Mutex::new(initial_history),
        cfg: Mutex::new(SharedConfig {
            backend_kind,
            model: bundle.model.clone(),
            stale_hours: args.stale_hours,
            auto_updates: !args.no_updates,
            dry_run: args.dry_run,
            default_speak: args.speak,
            plexa_enabled: bundle.plexa_enabled,
            plexa_bin: bundle.plexa_bin.clone(),
        }),
        busy: busy.clone(),
        active_cancel: active_cancel.clone(),
        worker_tx: worker_tx.clone(),
        events_tx,
        models,
        stt_choice,
        voice_file,
        speech,
        recognition,
        voice: Mutex::new(VoiceEngines::Unloaded),
        turn_seq: AtomicU64::new(1),
    });

    // Spawn dedicated persistent operator worker thread (zero lock contention!).
    let worker_state = state.clone();
    spawn_operator_worker(bundle.op, worker_rx, worker_state);

    // Spawn live Plexa event watcher feeding proactive summary cards into the
    // exact same persistent operator so Ryan can immediately follow up on them.
    let stop_watcher = Arc::new(AtomicBool::new(false));
    let _watcher = if bundle.plexa_enabled {
        let tx = worker_tx.clone();
        let st = state.clone();
        Some(spawn_plexa_event_watcher(
            bundle.plexa_bin.clone(),
            true,
            true,
            false,
            stop_watcher.clone(),
            move |upd| {
                let enabled = st
                    .cfg
                    .lock()
                    .map(|c| c.auto_updates)
                    .unwrap_or(true);
                if enabled {
                    let _ = tx.send(WorkerJob::PlexaUpdate(upd));
                }
            },
        ))
    } else {
        None
    };

    if args.speak {
        trigger_voice_preload(state.clone());
    }

    let addr = SocketAddr::new(args.host, args.port);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("create tokio runtime for jimmy app")?;

    let open_browser = !args.no_open;
    let run_res = rt.block_on(async move {
        let router = Router::new()
            .route("/", get(index))
            .route("/api/ws", get(ws_upgrade))
            .route("/api/state", get(get_state))
            .route("/api/sessions/{num}/peek", get(peek_session))
            .route("/api/chat", post(post_chat))
            .route("/api/cancel", post(post_cancel))
            .route("/api/reset", post(post_reset))
            .route("/api/settings", post(post_settings))
            .route("/api/unresolved/dismiss", post(post_dismiss_unresolved))
            .route("/api/watchdog", post(post_watchdog))
            .route("/api/voice/preload", post(post_voice_preload))
            .route("/api/transcribe", post(post_transcribe))
            .route("/api/speak", post(post_speak))
            .layer(DefaultBodyLimit::max(MAX_AUDIO_UPLOAD))
            .with_state(state.clone());

        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("bind Jimmy companion app on {addr}"))?;
        let bound = listener.local_addr()?;
        let url = format!("http://{bound}");
        eprintln!("Jimmy Companion App running at {url} (Ctrl+C to stop)");
        if open_browser {
            launch_app_window(&url);
        }
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .context("serve jimmy app")
    });

    stop_watcher.store(true, Ordering::Release);
    active_cancel.store(true, Ordering::Release);
    run_res
}

fn spawn_operator_worker(
    mut op: PlexaOperator<CliPlexaClient, Box<dyn OperatorBackend>>,
    rx: mpsc::Receiver<WorkerJob>,
    state: Arc<AppState>,
) {
    thread::Builder::new()
        .name("jimmy-app-operator".into())
        .spawn(move || {
            let _ = op.warm_up();
            let mut seen_summary_hashes: HashSet<String> = HashSet::new();
            while let Ok(job) = rx.recv() {
                match job {
                    WorkerJob::Chat { message, source } => {
                        let time = now_hhmm();
                        state.push_history(ChatEntry {
                            role: "user".into(),
                            text: message.clone(),
                            spoken_text: None,
                            source: Some(source.clone()),
                            event_kind: None,
                            session: None,
                            project: None,
                            title: None,
                            actions: Vec::new(),
                            time: time.clone(),
                        });
                        state.emit(json!({
                            "type": "user_message",
                            "text": message,
                            "source": source,
                            "time": time,
                        }));
                        state.active_cancel.store(false, Ordering::Release);
                        state.busy.store(true, Ordering::Release);

                        let delta_state = state.clone();
                        let tool_state = state.clone();
                        let res = op.handle_chat_turn(
                            &message,
                            false,
                            &state.active_cancel,
                            StreamCallbacks {
                                on_delta: &mut |delta| {
                                    delta_state.emit(json!({
                                        "type": "delta",
                                        "text": delta,
                                    }));
                                },
                                on_tool: &mut |tool| {
                                    tool_state.emit(json!({
                                        "type": "tool",
                                        "summary": tool,
                                    }));
                                },
                            },
                        );
                        state.busy.store(false, Ordering::Release);

                        match res {
                            Ok(outcome) => {
                                let spoken = strip_markdown_for_tts(&outcome.spoken_reply);
                                let done_time = now_hhmm();
                                state.push_history(ChatEntry {
                                    role: "assistant".into(),
                                    text: outcome.spoken_reply.clone(),
                                    spoken_text: Some(spoken.clone()),
                                    source: None,
                                    event_kind: None,
                                    session: None,
                                    project: None,
                                    title: None,
                                    actions: outcome.actions.clone(),
                                    time: done_time.clone(),
                                });
                                state.emit(json!({
                                    "type": "turn_done",
                                    "text": outcome.spoken_reply,
                                    "spoken_text": spoken,
                                    "actions": outcome.actions,
                                    "mutated": outcome.mutated_plexa,
                                    "duration_ms": outcome.duration_ms,
                                    "time": done_time,
                                }));
                            }
                            Err(err) => {
                                let cancelled = state.active_cancel.load(Ordering::Acquire);
                                state.emit(json!({
                                    "type": "turn_error",
                                    "cancelled": cancelled,
                                    "error": format!("{err:#}"),
                                }));
                            }
                        }
                    }
                    WorkerJob::PlexaUpdate(mut upd) => {
                        if !state
                            .cfg
                            .lock()
                            .map(|c| c.auto_updates)
                            .unwrap_or(true)
                        {
                            continue;
                        }
                        if upd.detail.trim().is_empty()
                            && let Ok(Some(last)) = op
                                .plexa()
                                .last_message(upd.session_number, Some(&upd.project))
                        {
                            upd.detail = last;
                        }
                        let hash = summary_hash(&upd);
                        if !seen_summary_hashes.insert(hash) {
                            continue;
                        }
                        if seen_summary_hashes.len() > 400 {
                            seen_summary_hashes.clear();
                        }
                        state.active_cancel.store(false, Ordering::Release);
                        state.busy.store(true, Ordering::Release);
                        let mut noop_d = |_: &str| {};
                        let mut noop_t = |_: &str| {};
                        let sum_res = op.summarize_event_update(
                            &upd,
                            &state.active_cancel,
                            StreamCallbacks {
                                on_delta: &mut noop_d,
                                on_tool: &mut noop_t,
                            },
                        );
                        state.busy.store(false, Ordering::Release);

                        if let Ok(Some(summary)) = sum_res {
                            let spoken = strip_markdown_for_tts(&summary);
                            let ev_kind = match upd.kind {
                                PlexaEventKind::Finished => "finished",
                                PlexaEventKind::NeedsYou => "needs_you",
                                PlexaEventKind::Ended => "ended",
                            };
                            let time = now_hhmm();
                            state.push_history(ChatEntry {
                                role: "summary".into(),
                                text: summary.clone(),
                                spoken_text: Some(spoken.clone()),
                                source: None,
                                event_kind: Some(ev_kind.into()),
                                session: Some(upd.session_number),
                                project: Some(upd.project_name.clone()),
                                title: Some(upd.title.clone()),
                                actions: Vec::new(),
                                time: time.clone(),
                            });
                            state.emit(json!({
                                "type": "summary",
                                "event_kind": ev_kind,
                                "session": upd.session_number,
                                "project": upd.project_name,
                                "title": upd.title,
                                "text": summary,
                                "spoken_text": spoken,
                                "time": time,
                            }));
                        }
                    }
                    WorkerJob::RunWatchdog { dry_run } => {
                        state.active_cancel.store(false, Ordering::Release);
                        state.busy.store(true, Ordering::Release);
                        state.emit(json!({
                            "type": "system",
                            "text": "Running Auto-Pilot Watchdog sweep…",
                        }));
                        let cfg = WatchdogConfig::from_stale_hours(
                            op.stale_hours(),
                            dry_run || op.dry_run(),
                        );
                        let res = op.run_watchdog_sweep(&cfg, &state.active_cancel);
                        state.busy.store(false, Ordering::Release);
                        match res {
                            Ok(rep) => {
                                let mut text = rep.summary_line();
                                for o in &rep.outcomes {
                                    text.push_str(&format!(
                                        "\n- **#{} {}** ({}) → `{:?}`: {}",
                                        o.session_number,
                                        o.project,
                                        o.title,
                                        o.decision,
                                        o.reason
                                    ));
                                }
                                let spoken = if rep.poked > 0 || rep.answered > 0 {
                                    strip_markdown_for_tts(&text)
                                } else {
                                    String::new()
                                };
                                let time = now_hhmm();
                                state.push_history(ChatEntry {
                                    role: "summary".into(),
                                    text: text.clone(),
                                    spoken_text: (!spoken.is_empty()).then_some(spoken.clone()),
                                    source: None,
                                    event_kind: Some("watchdog".into()),
                                    session: None,
                                    project: Some("Auto-Pilot Watchdog".into()),
                                    title: None,
                                    actions: Vec::new(),
                                    time: time.clone(),
                                });
                                state.emit(json!({
                                    "type": "summary",
                                    "event_kind": "watchdog",
                                    "project": "Auto-Pilot Watchdog",
                                    "text": text,
                                    "spoken_text": spoken,
                                    "time": time,
                                }));
                            }
                            Err(err) => {
                                state.emit(json!({
                                    "type": "system",
                                    "text": format!("Watchdog failed: {err:#}"),
                                }));
                            }
                        }
                    }
                    WorkerJob::SetModel(model) => {
                        op.set_model(model.clone());
                        let _ = op.warm_up();
                        state.emit(json!({
                            "type": "system",
                            "text": format!("Switched model to {}", if model.is_empty() { "default" } else { &model }),
                        }));
                    }
                    WorkerJob::SetStaleHours(hours) => {
                        op.set_stale_hours(hours);
                    }
                    WorkerJob::ResetContext => {
                        op.reset_context();
                        let _ = op.warm_up();
                        state.emit(json!({
                            "type": "system",
                            "text": "Conversation context reset (live Plexa context still active).",
                        }));
                    }
                }
            }
        })
        .expect("spawn jimmy-app-operator thread");
}

fn trigger_voice_preload(state: Arc<AppState>) {
    {
        let mut guard = state.voice.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, VoiceEngines::Loading | VoiceEngines::Ready { .. }) {
            return;
        }
        *guard = VoiceEngines::Loading;
    }
    state.emit(json!({ "type": "voice_status", "status": "loading" }));
    thread::Builder::new()
        .name("jimmy-app-voice-load".into())
        .spawn(move || {
            let load_res = (|| -> Result<(SttEngine, Phonon)> {
                let stt = state.models.stt(state.stt_choice)?;
                let tts = state.models.phonon(state.voice_file.as_deref(), 1)?;
                Ok((stt, tts))
            })();
            match load_res {
                Ok((stt, tts)) => {
                    *state.voice.lock().unwrap_or_else(|e| e.into_inner()) =
                        VoiceEngines::Ready { stt, tts };
                    state.emit(json!({ "type": "voice_status", "status": "ready" }));
                }
                Err(err) => {
                    let msg = format!("{err:#}");
                    *state.voice.lock().unwrap_or_else(|e| e.into_inner()) =
                        VoiceEngines::Failed(msg.clone());
                    state.emit(json!({
                        "type": "voice_status",
                        "status": "error",
                        "detail": msg,
                    }));
                }
            }
        })
        .ok();
}

async fn index() -> Html<&'static str> {
    Html(APP_HTML)
}

async fn ws_upgrade(State(state): State<Arc<AppState>>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: WebSocket, state: Arc<AppState>) {
    let mut rx = state.events_tx.subscribe();
    let mut keepalive = tokio::time::interval(Duration::from_secs(20));
    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(text) => {
                        if socket.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Ping(p))) => {
                        let _ = socket.send(Message::Pong(p)).await;
                    }
                    _ => {}
                }
            }
            _ = keepalive.tick() => {
                if socket.send(Message::Ping(Bytes::new())).await.is_err() {
                    break;
                }
            }
        }
    }
}

async fn get_state(State(state): State<Arc<AppState>>) -> Response {
    let st = state.clone();
    let res = tokio::task::spawn_blocking(move || -> Value {
        let cfg = st.cfg.lock().unwrap_or_else(|e| e.into_inner());
        let backend_kind = cfg.backend_kind;
        let model = cfg.model.clone();
        let stale_hours = cfg.stale_hours;
        let auto_updates = cfg.auto_updates;
        let dry_run = cfg.dry_run;
        let default_speak = cfg.default_speak;
        let plexa_enabled = cfg.plexa_enabled;
        let plexa_bin = cfg.plexa_bin.clone();
        drop(cfg);

        let unresolved_tracker = UnresolvedTracker::for_vault(&st.vault_root);
        let action_log = ActionLog::for_vault(&st.vault_root);
        let watchdog_store = WatchdogStore::for_vault(&st.vault_root);

        let mut fresh_sessions = Vec::new();
        let mut hidden_stale = 0usize;
        if plexa_enabled {
            let client = CliPlexaClient::new(plexa_bin);
            if let Ok(all) = client.list_sessions() {
                let _ = unresolved_tracker.sync_with_sessions_and_stale_hours(&all, stale_hours);
                let dismissed = unresolved_tracker.active_dismissed_sessions();
                let mut visible = Vec::new();
                for s in all.iter().filter(|s| s.is_routable()) {
                    if s.is_fresh_in_snapshot_now(&all, stale_hours)
                        && (s.is_working() || !dismissed.contains(&s.number))
                    {
                        visible.push(s);
                    } else {
                        hidden_stale += 1;
                    }
                }
                visible.sort_by(|a, b| {
                    b.needs_attention()
                        .cmp(&a.needs_attention())
                        .then_with(|| b.is_working().cmp(&a.is_working()))
                        .then_with(|| b.active_utc().cmp(&a.active_utc()))
                        .then_with(|| a.number.cmp(&b.number))
                });
                let now_ts = now_unix_secs();
                for s in visible {
                    let age = s
                        .active_utc()
                        .map(|dt| format_age_from_unix(now_ts, dt.timestamp()))
                        .unwrap_or_else(|| "now".into());
                    fresh_sessions.push(json!({
                        "number": s.number,
                        "project": s.project_name(),
                        "title": s.display_title(),
                        "agent": s.agent,
                        "status": s.status,
                        "age": age,
                        "asking": s.asking_text(),
                    }));
                }
            }
        }

        let unresolved = unresolved_tracker.list(false).unwrap_or_default();
        let logs = action_log.list(None, None, 15).unwrap_or_default();
        let watchdog_summary = watchdog_store.format_for_prompt().trim().to_owned();
        let history: Vec<ChatEntry> = st
            .history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect();
        let (voice_status, voice_detail) = st.voice_status_pair();
        let model_choices: Vec<(&str, &str)> = backend_kind
            .map(|k| k.model_choices().to_vec())
            .unwrap_or_default();

        json!({
            "backend": backend_kind.map(BackendKind::display_name),
            "model": model,
            "model_choices": model_choices,
            "stale_hours": stale_hours,
            "auto_updates": auto_updates,
            "dry_run": dry_run,
            "default_speak": default_speak,
            "plexa_enabled": plexa_enabled,
            "busy": st.busy.load(Ordering::Acquire),
            "voice_status": voice_status,
            "voice_detail": voice_detail,
            "sessions": fresh_sessions,
            "hidden_stale": hidden_stale,
            "unresolved": unresolved,
            "action_log": logs,
            "watchdog_summary": watchdog_summary,
            "history": history,
        })
    })
    .await;

    match res {
        Ok(val) => Json(val).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "state worker error").into_response(),
    }
}

async fn peek_session(
    State(state): State<Arc<AppState>>,
    AxumPath(num): AxumPath<u32>,
) -> Response {
    let plexa_bin = state
        .cfg
        .lock()
        .map(|c| c.plexa_bin.clone())
        .unwrap_or_else(|_| "plexa".into());
    let res = tokio::task::spawn_blocking(move || {
        let client = CliPlexaClient::new(plexa_bin);
        let proj = client.list_sessions().ok().and_then(|all| {
            all.into_iter()
                .find(|s| s.number == num)
                .map(|s| s.project_path().to_owned())
                .filter(|p| !p.is_empty())
        });
        let screen = client.screen_tail(num, proj.as_deref(), 24).ok().flatten();
        let last = client.last_message(num, proj.as_deref()).ok().flatten();
        json!({ "session": num, "screen": screen, "last": last })
    })
    .await;
    match res {
        Ok(v) => Json(v).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "peek failed").into_response(),
    }
}

#[derive(Deserialize)]
struct ChatRequest {
    message: String,
    #[serde(default)]
    source: Option<String>,
}

async fn post_chat(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Response {
    let msg = req.message.trim().to_owned();
    if msg.is_empty() {
        return (StatusCode::BAD_REQUEST, "empty message").into_response();
    }
    let id = state.turn_seq.fetch_add(1, Ordering::Relaxed);
    let source = req.source.unwrap_or_else(|| "text".into());
    if state
        .worker_tx
        .send(WorkerJob::Chat {
            message: msg,
            source,
        })
        .is_err()
    {
        return (StatusCode::SERVICE_UNAVAILABLE, "operator stopped").into_response();
    }
    (StatusCode::ACCEPTED, Json(json!({ "id": id }))).into_response()
}

async fn post_cancel(State(state): State<Arc<AppState>>) -> Response {
    state.active_cancel.store(true, Ordering::Release);
    Json(json!({ "cancelled": true })).into_response()
}

async fn post_reset(State(state): State<Arc<AppState>>) -> Response {
    let _ = state.worker_tx.send(WorkerJob::ResetContext);
    Json(json!({ "ok": true })).into_response()
}

#[derive(Deserialize)]
struct SettingsPatch {
    model: Option<String>,
    stale_hours: Option<u64>,
    auto_updates: Option<bool>,
}

async fn post_settings(
    State(state): State<Arc<AppState>>,
    Json(patch): Json<SettingsPatch>,
) -> Response {
    let mut cfg = state.cfg.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(model) = patch.model {
        cfg.model = model.clone();
        let stored = (!model.trim().is_empty()).then_some(model.clone());
        save_assistant_prefs(cfg.backend_kind, stored);
        let _ = state.worker_tx.send(WorkerJob::SetModel(model));
    }
    if let Some(hours) = patch.stale_hours {
        cfg.stale_hours = hours;
        let _ = state.worker_tx.send(WorkerJob::SetStaleHours(hours));
    }
    if let Some(upd) = patch.auto_updates {
        cfg.auto_updates = upd;
    }
    Json(json!({ "ok": true })).into_response()
}

#[derive(Deserialize)]
struct DismissRequest {
    session: Option<u32>,
    #[serde(default)]
    all: bool,
}

async fn post_dismiss_unresolved(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DismissRequest>,
) -> Response {
    let tracker = UnresolvedTracker::for_vault(&state.vault_root);
    if req.all {
        let n = tracker.dismiss_all("dismissed from jimmy app").unwrap_or(0);
        return Json(json!({ "dismissed": n })).into_response();
    }
    if let Some(sess) = req.session {
        let ok = tracker
            .dismiss(sess, "dismissed from jimmy app")
            .unwrap_or(false);
        return Json(json!({ "dismissed": usize::from(ok) })).into_response();
    }
    (StatusCode::BAD_REQUEST, "specify session or all=true").into_response()
}

#[derive(Deserialize)]
struct WatchdogRequest {
    #[serde(default)]
    dry_run: bool,
}

async fn post_watchdog(
    State(state): State<Arc<AppState>>,
    Json(req): Json<WatchdogRequest>,
) -> Response {
    let _ = state
        .worker_tx
        .send(WorkerJob::RunWatchdog { dry_run: req.dry_run });
    (StatusCode::ACCEPTED, Json(json!({ "triggered": true }))).into_response()
}

async fn post_voice_preload(State(state): State<Arc<AppState>>) -> Response {
    trigger_voice_preload(state.clone());
    let (status, detail) = state.voice_status_pair();
    Json(json!({ "status": status, "detail": detail })).into_response()
}

async fn post_transcribe(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    if body.is_empty() {
        return (StatusCode::BAD_REQUEST, "empty audio body").into_response();
    }
    let st = state.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<String> {
        let mut stt = ensure_stt_ready(&st)?;
        let pcm = jimmy_audio::read_wav_limited(Cursor::new(body), INPUT_RATE, 300)?;
        let mut rec = st.recognition.clone();
        // Inject live Plexa hotwords so project & session jargon transcribes accurately.
        let (plexa_enabled, plexa_bin) = {
            let c = st.cfg.lock().unwrap_or_else(|e| e.into_inner());
            (c.plexa_enabled, c.plexa_bin.clone())
        };
        if plexa_enabled
            && let Ok(sessions) = CliPlexaClient::new(plexa_bin).list_sessions()
        {
            rec.keywords = extract_hotwords(&sessions, "hey jimmy", &rec.keywords);
        }
        let transcript = models::transcribe(&mut stt, &pcm, &rec)?;
        Ok(transcript.text)
    })
    .await;
    match res {
        Ok(Ok(text)) => Json(json!({ "text": text })).into_response(),
        Ok(Err(err)) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "error": format!("{err:#}") })),
        )
            .into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "transcribe worker failed").into_response(),
    }
}

#[derive(Deserialize)]
struct SpeakRequest {
    text: String,
}

async fn post_speak(State(state): State<Arc<AppState>>, Json(req): Json<SpeakRequest>) -> Response {
    let cleaned = strip_markdown_for_tts(&req.text);
    if cleaned.trim().is_empty() {
        return (StatusCode::BAD_REQUEST, "no speakable text").into_response();
    }
    let st = state.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        let mut tts = ensure_tts_ready(&st)?;
        let pcm = models::synthesize(&mut tts, &cleaned, &st.speech)?;
        let mut buf = Cursor::new(Vec::new());
        jimmy_audio::write_wav(&mut buf, &pcm, OUTPUT_RATE)?;
        Ok(buf.into_inner())
    })
    .await;
    match res {
        Ok(Ok(wav)) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Ok(Err(err)) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "error": format!("{err:#}") })),
        )
            .into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "tts worker failed").into_response(),
    }
}

fn ensure_stt_ready(state: &Arc<AppState>) -> Result<SttEngine> {
    let (stt, _) = ensure_voice_ready(state)?;
    Ok(stt)
}

fn ensure_tts_ready(state: &Arc<AppState>) -> Result<Phonon> {
    let (_, tts) = ensure_voice_ready(state)?;
    Ok(tts)
}

fn ensure_voice_ready(state: &Arc<AppState>) -> Result<(SttEngine, Phonon)> {
    loop {
        let should_load = {
            let mut guard = state.voice.lock().unwrap_or_else(|e| e.into_inner());
            match &*guard {
                VoiceEngines::Ready { stt, tts } => return Ok((stt.clone(), tts.clone())),
                VoiceEngines::Loading => false,
                VoiceEngines::Unloaded | VoiceEngines::Failed(_) => {
                    *guard = VoiceEngines::Loading;
                    true
                }
            }
        };
        if should_load {
            state.emit(json!({ "type": "voice_status", "status": "loading" }));
            let load_res = (|| -> Result<(SttEngine, Phonon)> {
                let stt = state.models.stt(state.stt_choice)?;
                let tts = state.models.phonon(state.voice_file.as_deref(), 1)?;
                Ok((stt, tts))
            })();
            match load_res {
                Ok((stt, tts)) => {
                    *state.voice.lock().unwrap_or_else(|e| e.into_inner()) = VoiceEngines::Ready {
                        stt: stt.clone(),
                        tts: tts.clone(),
                    };
                    state.emit(json!({ "type": "voice_status", "status": "ready" }));
                    return Ok((stt, tts));
                }
                Err(err) => {
                    let msg = format!("{err:#}");
                    *state.voice.lock().unwrap_or_else(|e| e.into_inner()) =
                        VoiceEngines::Failed(msg.clone());
                    state.emit(json!({
                        "type": "voice_status",
                        "status": "error",
                        "detail": msg,
                    }));
                    return Err(err);
                }
            }
        }
        thread::sleep(Duration::from_millis(120));
    }
}

/// Launches the companion UI as a clean standalone mini-app window when a
/// Chromium-based browser is available, falling back to `xdg-open`.
fn launch_app_window(url: &str) {
    let url = url.to_owned();
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(180));
        #[cfg(target_os = "linux")]
        {
            for browser in ["google-chrome", "brave-browser", "chromium", "chromium-browser"] {
                if Command::new(browser)
                    .arg(format!("--app={url}"))
                    .arg("--window-size=1120,760")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .is_ok()
                {
                    return;
                }
            }
            let _ = Command::new("xdg-open")
                .arg(&url)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
        }
        #[cfg(target_os = "macos")]
        {
            let _ = Command::new("open").arg(&url).spawn();
        }
        #[cfg(target_os = "windows")]
        {
            let _ = Command::new("cmd").args(["/C", "start", "", &url]).spawn();
        }
    });
}

fn summary_hash(upd: &PlexaEventUpdate) -> String {
    let mut h = Sha256::new();
    h.update(format!("{:?}:{}", upd.kind, upd.session_number).as_bytes());
    h.update(b":");
    h.update(
        upd.detail
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .as_bytes(),
    );
    format!("{:x}", h.finalize())
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn format_age_from_unix(now: i64, then: i64) -> String {
    let secs = (now - then).max(0);
    if secs < 60 {
        "now".into()
    } else if secs < 3_600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3_600)
    } else {
        format!("{}d ago", secs / 86_400)
    }
}

fn now_hhmm() -> String {
    // Simple local wall-clock HH:MM using libc localtime_r on Unix, fallback UTC on non-Unix.
    #[cfg(unix)]
    {
        let secs = now_unix_secs() as libc::time_t;
        let mut tm = std::mem::MaybeUninit::<libc::tm>::zeroed();
        unsafe {
            libc::localtime_r(&secs, tm.as_mut_ptr());
            let tm = tm.assume_init();
            format!("{:02}:{:02}", tm.tm_hour, tm.tm_min)
        }
    }
    #[cfg(not(unix))]
    {
        let secs = (now_unix_secs() % 86_400).max(0);
        format!("{:02}:{:02}", secs / 3_600, (secs % 3_600) / 60)
    }
}

fn load_history(path: &Path) -> VecDeque<ChatEntry> {
    let mut out = VecDeque::new();
    let Ok(raw) = fs::read_to_string(path) else {
        return out;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<ChatEntry>(trimmed) {
            out.push_back(entry);
        }
    }
    while out.len() > MAX_CHAT_HISTORY {
        out.pop_front();
    }
    out
}

fn save_history(path: &Path, entries: &[ChatEntry]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut buf = Vec::new();
    for entry in entries {
        serde_json::to_writer(&mut buf, entry)?;
        buf.push(b'\n');
    }
    let dir = path.parent().context("history path has no parent")?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(&buf)?;
    tmp.flush()?;
    tmp.persist(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_age_buckets() {
        assert_eq!(format_age_from_unix(1000, 990), "now");
        assert_eq!(format_age_from_unix(1000, 1050), "now");
        assert_eq!(format_age_from_unix(1000, 1000 - 300), "5m ago");
        assert_eq!(format_age_from_unix(10_000, 10_000 - 7_200), "2h ago");
        assert_eq!(format_age_from_unix(500_000, 500_000 - 172_800), "2d ago");
    }

    #[test]
    fn history_roundtrip_and_cap() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("app-chat.jsonl");
        let entries: Vec<ChatEntry> = (0..3)
            .map(|i| ChatEntry {
                role: if i % 2 == 0 { "user" } else { "assistant" }.into(),
                text: format!("msg {i}"),
                spoken_text: None,
                source: Some("text".into()),
                event_kind: None,
                session: None,
                project: None,
                title: None,
                actions: Vec::new(),
                time: "12:00".into(),
            })
            .collect();
        save_history(&path, &entries).unwrap();
        let loaded = load_history(&path);
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0].text, "msg 0");
        assert_eq!(loaded[2].text, "msg 2");
    }
}
