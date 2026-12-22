//! The local web server behind the companion app and the attached terminal chat.
//!
//! It can do anything the user can do to their agents, so every request has to
//! prove itself: the right `Host` and `Origin` (no other site, no rebound
//! domain name), and a per-install token that only this user's files hold.
//! The token never appears in a URL. A new window gets a code that works once
//! and trades it for the token.
use crate::{
    agents::{AgentSession, AgentSource, Answer, Delivery, ErrorKind, Interrupted, SourceError},
    board::Board,
    hub::{Entry, EntrySession, Hub, HubCommand, Kind, Source},
    plaud::UpdateScope,
    tray::TrayCommand,
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{
        DefaultBodyLimit, Path as UrlPath, Query, Request, State, WebSocketUpgrade,
        rejection::JsonRejection,
        ws::{Message, WebSocket},
    },
    http::{HeaderMap, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use jimmy_plaud::{ActionLog, ActionLogEntry, ActionStatus, UnresolvedTracker};
use jimmy_proto::Mode;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::Write,
    net::{IpAddr, SocketAddr, TcpListener},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;
use tokio::sync::{Semaphore, broadcast::error::RecvError, watch};

const PAGE: &str = include_str!("../assets/app.html");
const CODE_LIFE: Duration = Duration::from_secs(120);
const MAX_JSON: usize = 512 * 1024;
const MAX_AUDIO: usize = 15 * 1024 * 1024;
const MAX_MESSAGE: usize = 64 * 1024;
const FIRST_ENTRIES: usize = 80;
/// How many source commands may run at once for all windows together.
const MAX_LOOKUPS: usize = 6;

/// Speech in the browser, for a Jimmy that has no microphone of its own.
pub trait BrowserVoice: Send + Sync + 'static {
    fn transcribe(&self, wav: &[u8]) -> Result<String>;
    /// `text` spoken, as a WAV file.
    fn speak(&self, text: &str) -> Result<Vec<u8>>;
}

pub struct Config {
    pub token: String,
    pub vault: PathBuf,
    pub dry_run: bool,
    /// Whether the worker has a microphone and speaker.
    pub daemon_voice: bool,
    pub browser_voice: Option<Arc<dyn BrowserVoice>>,
    /// Makes way for the voice daemon. Only a text-only Jimmy does.
    pub hand_over: Option<Box<dyn Fn() + Send + Sync>>,
}

// ---- Token ----

fn data_dir() -> Result<PathBuf> {
    directories::ProjectDirs::from("", "", "jimmy")
        .map(|d| d.data_dir().to_path_buf())
        .context("There's no folder for Jimmy's data")
}

pub fn random_hex() -> Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|err| anyhow::anyhow!("The system gave no random bytes: {err}"))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// This install's token, made on first use and readable by this user only.
pub fn install_token() -> Result<String> {
    token_in(&data_dir()?)
}

fn token_in(dir: &Path) -> Result<String> {
    let path = dir.join("app-token");
    let read = || -> Option<String> {
        let token = fs::read_to_string(&path).ok()?.trim().to_owned();
        (token.len() >= 32).then_some(token)
    };
    if let Some(token) = read() {
        return Ok(token);
    }
    fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    // Written whole and moved into place, so another Jimmy starting at the
    // same moment never reads half a token.
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(random_hex()?.as_bytes())?;
    file.flush()?;
    match file.persist_noclobber(&path) {
        Ok(_) => {}
        Err(err) if read().is_none() => {
            err.file
                .persist(&path)
                .with_context(|| format!("write {}", path.display()))?;
        }
        Err(_) => {}
    }
    read().with_context(|| format!("read {}", path.display()))
}

/// Shows that whoever answers on the port holds the token, without saying it.
/// Callers check this before they send the token themselves.
pub fn proof(token: &str, nonce: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(b"jimmy-app\0");
    hash.update(token.as_bytes());
    hash.update(b"\0");
    hash.update(nonce.as_bytes());
    format!("{:x}", hash.finalize())
}

// ---- Who may ask ----

struct Security {
    token: String,
    bind: SocketAddr,
    codes: Mutex<HashMap<String, Instant>>,
}

impl Security {
    fn new(bind: SocketAddr, token: String) -> Result<Self> {
        ensure!(
            token.trim().len() >= 32,
            "The app needs its token to serve on {bind}"
        );
        Ok(Self {
            token,
            bind,
            codes: Mutex::new(HashMap::new()),
        })
    }

    /// A name can be pointed at this machine by anyone, an address can't. So
    /// only `localhost` and plain addresses are taken.
    fn host_ok(&self, host: &str) -> bool {
        let (name, port) = match host.rsplit_once(':') {
            Some((name, port)) if !port.contains(']') => (name, port.parse().ok()),
            _ => (host, Some(80)),
        };
        if port != Some(self.bind.port()) {
            return false;
        }
        let name = name.trim_start_matches('[').trim_end_matches(']');
        if name.eq_ignore_ascii_case("localhost") {
            return true;
        }
        name.parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback() || !self.bind.ip().is_loopback())
    }

    fn check(&self, method: &Method, path: &str, headers: &HeaderMap) -> Result<(), Refusal> {
        let text = |name| headers.get(name).and_then(|v| v.to_str().ok());
        let host = text(header::HOST).unwrap_or_default();
        if !self.host_ok(host) {
            return Err((StatusCode::MISDIRECTED_REQUEST, "Wrong host."));
        }
        if let Some(origin) = headers.get(header::ORIGIN)
            && origin.to_str().ok() != Some(&format!("http://{host}"))
        {
            return Err((StatusCode::FORBIDDEN, "Wrong origin."));
        }
        // Following a link here is fine; being fetched by another site isn't.
        let page = method == Method::GET && path == "/";
        if let Some(site) = headers.get("sec-fetch-site")
            && !page
            && !matches!(site.to_str(), Ok("same-origin" | "none"))
        {
            return Err((StatusCode::FORBIDDEN, "Wrong site."));
        }
        if !page && !matches!(path, "/api/health" | "/api/session") && !self.authorized(headers) {
            return Err((StatusCode::UNAUTHORIZED, "Open the app with `jimmy app`."));
        }
        if !matches!(*method, Method::GET | Method::HEAD) {
            let wanted = if path == "/api/transcribe" {
                "audio/wav"
            } else {
                "application/json"
            };
            let sent = text(header::CONTENT_TYPE).unwrap_or_default();
            let sent = sent.split(';').next().unwrap_or_default().trim();
            if !sent.eq_ignore_ascii_case(wanted) {
                return Err((StatusCode::UNSUPPORTED_MEDIA_TYPE, "Wrong content type."));
            }
        }
        Ok(())
    }

    fn authorized(&self, headers: &HeaderMap) -> bool {
        let right = |token: &str| bool::from(self.token.as_bytes().ct_eq(token.as_bytes()));
        let bearer = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        // A browser can't set headers on a WebSocket, but it can offer
        // protocols, which travel in a header too.
        let offered = headers
            .get_all(header::SEC_WEBSOCKET_PROTOCOL)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|v| v.split(','))
            .filter_map(|p| p.trim().strip_prefix("bearer."));
        bearer.into_iter().chain(offered).any(right)
    }

    fn new_code(&self) -> Result<String> {
        let code = random_hex()?;
        let mut codes = self.codes.lock().unwrap_or_else(|e| e.into_inner());
        codes.retain(|_, made| made.elapsed() < CODE_LIFE);
        codes.insert(code.clone(), Instant::now());
        Ok(code)
    }

    fn redeem(&self, code: &str) -> bool {
        let mut codes = self.codes.lock().unwrap_or_else(|e| e.into_inner());
        codes
            .remove(code)
            .is_some_and(|made| made.elapsed() < CODE_LIFE)
    }
}

type Refusal = (StatusCode, &'static str);

// ---- The server ----

struct App {
    hub: Hub,
    board: Board,
    security: Security,
    config: Config,
    lookups: Semaphore,
    talking: AtomicBool,
    /// Counts how often a window said that its button is down.
    talk_presses: AtomicU64,
    closing: watch::Receiver<bool>,
}

type Shared = State<Arc<App>>;

/// Serves until dropped.
pub struct AppServer {
    pub addr: SocketAddr,
    board: Board,
    close: watch::Sender<bool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl AppServer {
    pub fn start(listener: TcpListener, config: Config, hub: Hub, board: Board) -> Result<Self> {
        let addr = listener.local_addr()?;
        let (close, closing) = watch::channel(false);
        let app = Arc::new(App {
            security: Security::new(addr, config.token.clone())?,
            hub,
            board: board.clone(),
            config,
            lookups: Semaphore::new(MAX_LOOKUPS),
            talking: AtomicBool::new(false),
            talk_presses: AtomicU64::new(0),
            closing: closing.clone(),
        });
        listener.set_nonblocking(true)?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("jimmy-app")
            .enable_all()
            .build()?;
        let thread = thread::spawn(move || {
            runtime.block_on(async move {
                let listener = match tokio::net::TcpListener::from_std(listener) {
                    Ok(listener) => listener,
                    Err(err) => return eprintln!("jimmy: the app couldn't start ({err})"),
                };
                let mut closing = closing;
                let served =
                    axum::serve(listener, routes(app)).with_graceful_shutdown(async move {
                        let _ = closing.wait_for(|c| *c).await;
                    });
                if let Err(err) = served.await {
                    eprintln!("jimmy: the app stopped ({err})");
                }
            });
            // A lookup still running must not hold up quitting.
            runtime.shutdown_background();
        });
        Ok(Self {
            addr,
            board,
            close,
            thread: Some(thread),
        })
    }
}

impl Drop for AppServer {
    fn drop(&mut self) {
        self.board.stop();
        let _ = self.close.send(true);
        if let Some(thread) = self.thread.take() {
            let until = Instant::now() + Duration::from_secs(3);
            while !thread.is_finished() && Instant::now() < until {
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn routes(app: Arc<App>) -> Router {
    Router::new()
        .route("/", get(page))
        .route("/api/health", get(health))
        .route("/api/session", post(redeem_code))
        .route("/api/launch", post(launch))
        .route("/api/handover", post(hand_over))
        .route("/api/ws", get(live))
        .route("/api/state", get(state))
        .route("/api/history", get(history))
        .route("/api/chat", post(chat))
        .route("/api/chat/cancel", post(cancel_chat))
        .route("/api/settings", post(settings))
        .route("/api/talk", post(talk))
        .route("/api/speak", post(speak))
        .route("/api/refresh", post(refresh))
        .route("/api/approvals/{id}", post(decide))
        .route("/api/sessions/{id}/turns", get(turns))
        .route("/api/sessions/{id}/screen", get(screen))
        .route("/api/sessions/{id}/changes", get(changes))
        .route("/api/sessions/{id}/send", post(send))
        .route("/api/sessions/{id}/interrupt", post(interrupt))
        .route("/api/sessions/{id}/answer", post(answer))
        .route("/api/sessions/{id}/open", post(open))
        .layer(DefaultBodyLimit::max(MAX_JSON))
        .route(
            "/api/transcribe",
            post(transcribe).layer(DefaultBodyLimit::max(MAX_AUDIO)),
        )
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .with_state(app)
}

async fn guard(State(app): Shared, request: Request, next: Next) -> Response {
    let checked = app
        .security
        .check(request.method(), request.uri().path(), request.headers());
    let mut response = match checked {
        Ok(()) => next.run(request).await,
        Err((status, why)) => problem(status, why),
    };
    let headers = response.headers_mut();
    for (name, value) in [
        ("cache-control", "no-store"),
        ("x-content-type-options", "nosniff"),
        ("referrer-policy", "no-referrer"),
        ("x-frame-options", "DENY"),
        ("cross-origin-opener-policy", "same-origin"),
        ("cross-origin-resource-policy", "same-origin"),
    ] {
        headers.insert(name, header::HeaderValue::from_static(value));
    }
    response
}

fn problem(status: StatusCode, why: impl Into<String>) -> Response {
    (status, Json(json!({"error": why.into()}))).into_response()
}

fn source_problem(err: SourceError) -> Response {
    let status = match err.kind {
        ErrorKind::Offline => StatusCode::SERVICE_UNAVAILABLE,
        ErrorKind::NotFound => StatusCode::NOT_FOUND,
        ErrorKind::Refused => StatusCode::CONFLICT,
        ErrorKind::TimedOut => StatusCode::GATEWAY_TIMEOUT,
        ErrorKind::Failed => StatusCode::BAD_GATEWAY,
    };
    (
        status,
        Json(json!({"error": err.message, "kind": err.kind})),
    )
        .into_response()
}

type Body<T> = Result<Json<T>, JsonRejection>;

/// Runs `work` off the server's own threads.
async fn blocking(work: impl FnOnce() -> Response + Send + 'static) -> Response {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|_| problem(StatusCode::INTERNAL_SERVER_ERROR, "That stopped working."))
}

type Found = (Arc<dyn AgentSource>, AgentSession);

fn no_session(app: &App) -> Response {
    if app.board.loaded() {
        problem(StatusCode::NOT_FOUND, "That session has closed.")
    } else {
        problem(
            StatusCode::SERVICE_UNAVAILABLE,
            "Jimmy is still looking for your sessions. Try again in a moment.",
        )
    }
}

/// Looks something up about one session, a few lookups at a time.
async fn lookup(
    app: Arc<App>,
    id: String,
    work: impl FnOnce(Found) -> Result<Value, SourceError> + Send + 'static,
) -> Response {
    let Some(found) = app.board.find(&id) else {
        return no_session(&app);
    };
    let _turn = app.lookups.acquire().await;
    blocking(move || match work(found) {
        Ok(value) => Json(value).into_response(),
        Err(err) => source_problem(err),
    })
    .await
}

async fn page(State(app): Shared) -> Response {
    let Ok(nonce) = random_hex() else {
        return problem(StatusCode::INTERNAL_SERVER_ERROR, "No random bytes.");
    };
    let port = app.security.bind.port();
    let policy = format!(
        "default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; \
         connect-src 'self' ws://127.0.0.1:{port} ws://localhost:{port}; img-src data:; \
         media-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    );
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8".to_owned()),
            (header::CONTENT_SECURITY_POLICY, policy),
        ],
        PAGE.replace("__NONCE__", &nonce),
    )
        .into_response()
}

#[derive(Deserialize)]
struct HealthQuery {
    #[serde(default)]
    nonce: String,
}

async fn health(State(app): Shared, Query(query): Query<HealthQuery>) -> Response {
    let nonce = &query.nonce;
    let proof = (16..=128)
        .contains(&nonce.len())
        .then(|| proof(&app.security.token, nonce));
    Json(json!({
        "app": "jimmy",
        "version": env!("CARGO_PKG_VERSION"),
        "text_only": app.config.hand_over.is_some(),
        "proof": proof,
    }))
    .into_response()
}

async fn launch(State(app): Shared) -> Response {
    match app.security.new_code() {
        Ok(code) => Json(json!({"code": code})).into_response(),
        Err(err) => problem(StatusCode::INTERNAL_SERVER_ERROR, format!("{err:#}")),
    }
}

#[derive(Deserialize)]
struct Code {
    code: String,
}

async fn redeem_code(State(app): Shared, body: Body<Code>) -> Response {
    match body {
        Ok(Json(body)) if app.security.redeem(&body.code) => {
            Json(json!({"token": app.security.token})).into_response()
        }
        Ok(_) => problem(
            StatusCode::UNAUTHORIZED,
            "That link has been used or is too old.",
        ),
        Err(err) => problem(err.status(), err.body_text()),
    }
}

async fn hand_over(State(app): Shared) -> Response {
    let Some(hand_over) = &app.config.hand_over else {
        return problem(
            StatusCode::CONFLICT,
            "The voice daemon is already running here.",
        );
    };
    hand_over();
    Json(json!({"ok": true})).into_response()
}

// ---- Live view ----

fn snapshot(app: &App) -> Value {
    let (entries, more) = app.hub.history(None, FIRST_ENTRIES);
    let mut all = app.board.snapshot();
    all["type"] = "hello".into();
    all["status"] = app.hub.status();
    all["entries"] = json!(entries);
    all["more"] = more.into();
    all["voice"] = json!({
        "daemon": app.config.daemon_voice,
        "browser": app.config.browser_voice.is_some(),
    });
    all
}

async fn state(State(app): Shared) -> Response {
    Json(snapshot(&app)).into_response()
}

async fn live(State(app): Shared, ws: WebSocketUpgrade) -> Response {
    ws.protocols(["jimmy"])
        .max_message_size(4096)
        .on_upgrade(move |socket| window(app, socket))
}

/// How long a window with its talk button held may take to reconnect.
const TALK_GRACE: Duration = Duration::from_secs(2);

async fn window(app: Arc<App>, mut socket: WebSocket) {
    app.hub.window_opened();
    // Nothing was refreshed while no window was open.
    app.board.refresh();
    // Subscribe first: what happens while the snapshot is made is sent twice
    // rather than lost, and entries carry ids.
    let mut events = app.hub.subscribe();
    let mut closing = app.closing.clone();
    let mut ping = tokio::time::interval(Duration::from_secs(20));
    ping.tick().await;
    let mut next = Some(snapshot(&app).to_string());
    loop {
        if let Some(text) = next.take()
            && socket.send(Message::Text(text.into())).await.is_err()
        {
            break;
        }
        tokio::select! {
            event = events.recv() => match event {
                Ok(event) => next = Some(event.to_string()),
                Err(RecvError::Lagged(_)) => next = Some(snapshot(&app).to_string()),
                Err(RecvError::Closed) => break,
            },
            message = socket.recv() => match message {
                Some(Ok(Message::Close(_)) | Err(_)) | None => break,
                Some(Ok(_)) => {}
            },
            _ = ping.tick() => {
                if socket.send(Message::Ping(Bytes::new())).await.is_err() {
                    break;
                }
            }
            () = async { let _ = closing.wait_for(|c| *c).await; } => {
                let _ = socket.send(Message::Close(None)).await;
                break;
            }
        }
    }
    // Never leave the microphone open because a window went away mid-sentence.
    // One that only lost its connection comes back and says it's still held.
    let presses = app.talk_presses.load(Ordering::Acquire);
    if app.hub.window_closed() == 0 && app.talking.load(Ordering::Acquire) {
        tokio::spawn(async move {
            tokio::time::sleep(TALK_GRACE).await;
            if app.talk_presses.load(Ordering::Acquire) == presses
                && app.talking.swap(false, Ordering::AcqRel)
            {
                app.hub.command(HubCommand::PushToTalk(false));
            }
        });
    }
}

#[derive(Deserialize)]
struct HistoryQuery {
    before: Option<u64>,
    #[serde(default = "sixty")]
    limit: usize,
}

fn sixty() -> usize {
    60
}

async fn history(State(app): Shared, Query(query): Query<HistoryQuery>) -> Response {
    let (entries, more) = app.hub.history(query.before, query.limit.clamp(1, 200));
    Json(json!({"entries": entries, "more": more})).into_response()
}

async fn refresh(State(app): Shared) -> Response {
    app.board.refresh();
    Json(json!({"ok": true})).into_response()
}

// ---- Talking to Jimmy ----

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatBody {
    text: String,
    #[serde(default)]
    speak: bool,
    #[serde(default)]
    terminal: bool,
}

async fn chat(State(app): Shared, body: Body<ChatBody>) -> Response {
    let body = match body {
        Ok(Json(body)) => body,
        Err(err) => return problem(err.status(), err.body_text()),
    };
    let text = body.text.trim();
    if text.is_empty() || text.len() > MAX_MESSAGE {
        return problem(StatusCode::BAD_REQUEST, "Write a message of up to 64 KB.");
    }
    let source = if body.terminal {
        Source::Terminal
    } else {
        Source::App
    };
    let turn = app.hub.chat(text, source, body.speak);
    Json(json!({"turn": turn})).into_response()
}

#[derive(Deserialize)]
struct Turn {
    turn: u64,
}

async fn cancel_chat(State(app): Shared, body: Body<Turn>) -> Response {
    match body {
        Ok(Json(body)) => {
            Json(json!({"cancelled": app.hub.cancel_turn(body.turn)})).into_response()
        }
        Err(err) => problem(err.status(), err.body_text()),
    }
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Settings {
    updates: Option<bool>,
    update_scope: Option<String>,
    auto_pilot: Option<bool>,
    mic_muted: Option<bool>,
    speech_muted: Option<bool>,
    mode: Option<Mode>,
    /// Forget the conversation so far when answering.
    fresh_start: bool,
}

async fn settings(State(app): Shared, body: Body<Settings>) -> Response {
    let body = match body {
        Ok(Json(body)) => body,
        Err(err) => return problem(err.status(), err.body_text()),
    };
    let voice = body.mic_muted.is_some() || body.speech_muted.is_some() || body.mode.is_some();
    if voice && !app.config.daemon_voice {
        return problem(
            StatusCode::CONFLICT,
            "This Jimmy has no microphone. Start `jimmy plaud` for voice.",
        );
    }
    let scope = match body.update_scope.as_deref() {
        None => None,
        Some("all") => Some(UpdateScope::All),
        Some("touched") => Some(UpdateScope::Touched),
        Some(_) => return problem(StatusCode::BAD_REQUEST, "The scope is all or touched."),
    };
    let wanted = [
        body.updates.map(|on| TrayCommand::SetUpdatesMuted(!on)),
        scope.map(TrayCommand::SetUpdateScope),
        body.auto_pilot.map(TrayCommand::SetAutoPilot),
        body.mic_muted.map(TrayCommand::SetMicMuted),
        body.speech_muted.map(TrayCommand::SetTtsMuted),
        body.mode.map(TrayCommand::SetMode),
        body.fresh_start.then_some(TrayCommand::ResetContext),
    ];
    for command in wanted.into_iter().flatten() {
        if !app.hub.command(HubCommand::Set(command)) {
            return problem(StatusCode::SERVICE_UNAVAILABLE, "Jimmy isn't running.");
        }
    }
    if body.fresh_start {
        app.hub.add(Entry::new(
            Kind::Notice,
            Source::App,
            "Fresh start. Jimmy won't look back past this point.",
        ));
    }
    Json(json!({"status": app.hub.status()})).into_response()
}

#[derive(Deserialize)]
struct Talk {
    down: bool,
}

/// Push-to-talk on the daemon's own microphone.
async fn talk(State(app): Shared, body: Body<Talk>) -> Response {
    let down = match body {
        Ok(Json(body)) => body.down,
        Err(err) => return problem(err.status(), err.body_text()),
    };
    if !app.config.daemon_voice {
        return problem(StatusCode::CONFLICT, "This Jimmy has no microphone.");
    }
    if down && app.hub.status()["mic_muted"] == true {
        return problem(StatusCode::CONFLICT, "The microphone is off. Turn it on first.");
    }
    if down {
        app.talk_presses.fetch_add(1, Ordering::AcqRel);
    }
    if app.talking.swap(down, Ordering::AcqRel) != down {
        app.hub.command(HubCommand::PushToTalk(down));
    }
    Json(json!({"ok": true})).into_response()
}

async fn transcribe(State(app): Shared, wav: Bytes) -> Response {
    let Some(voice) = app.config.browser_voice.clone() else {
        return problem(StatusCode::CONFLICT, "Voice isn't available here.");
    };
    blocking(move || match voice.transcribe(&wav) {
        Ok(text) => Json(json!({"text": text})).into_response(),
        Err(err) => problem(StatusCode::UNPROCESSABLE_ENTITY, format!("{err:#}")),
    })
    .await
}

#[derive(Deserialize)]
struct Text {
    text: String,
}

async fn speak(State(app): Shared, body: Body<Text>) -> Response {
    let text = match body {
        Ok(Json(body)) => body.text,
        Err(err) => return problem(err.status(), err.body_text()),
    };
    let Some(voice) = app.config.browser_voice.clone() else {
        return problem(StatusCode::CONFLICT, "Voice isn't available here.");
    };
    blocking(move || match voice.speak(&text) {
        Ok(wav) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Err(err) => problem(StatusCode::UNPROCESSABLE_ENTITY, format!("{err:#}")),
    })
    .await
}

// ---- Sessions ----

#[derive(Deserialize)]
struct TurnsQuery {
    #[serde(default = "one")]
    from: u32,
    #[serde(default = "one")]
    count: u32,
}

fn one() -> u32 {
    1
}

/// Turns `from`, `from + 1`… back in time, newest first.
async fn turns(
    State(app): Shared,
    UrlPath(id): UrlPath<String>,
    Query(query): Query<TurnsQuery>,
) -> Response {
    let first = query.from.max(1);
    let last = first.saturating_add(query.count.clamp(1, 5) - 1);
    lookup(app, id, move |(source, session)| {
        let read: Vec<_> = thread::scope(|scope| {
            let running: Vec<_> = (first..=last)
                .map(|turn| {
                    let (source, key) = (&source, &session.key);
                    scope.spawn(move || source.transcript(key, turn))
                })
                .collect();
            running.into_iter().filter_map(|r| r.join().ok()).collect()
        });
        let mut turns = Vec::new();
        let mut more = true;
        for turn in read {
            match turn? {
                Some(turn) => turns.push(turn),
                None => {
                    more = false;
                    break;
                }
            }
        }
        Ok(json!({"turns": turns, "from": first, "more": more}))
    })
    .await
}

#[derive(Deserialize)]
struct ScreenQuery {
    #[serde(default = "sixty_lines")]
    lines: u32,
}

fn sixty_lines() -> u32 {
    60
}

async fn screen(
    State(app): Shared,
    UrlPath(id): UrlPath<String>,
    Query(query): Query<ScreenQuery>,
) -> Response {
    lookup(app, id, move |(source, session)| {
        let screen = source.screen(&session.key, query.lines.clamp(5, 400))?;
        Ok(json!({"screen": screen}))
    })
    .await
}

async fn changes(State(app): Shared, UrlPath(id): UrlPath<String>) -> Response {
    lookup(app, id, |(source, session)| {
        let mut files = source.changes(&session.key)?;
        files.sort_by(|a, b| b.at.cmp(&a.at));
        Ok(json!({"files": files, "folder": session.project}))
    })
    .await
}

/// Finds the session and makes sure this Jimmy may change things.
fn changeable(app: &App, id: &str) -> Result<Found, Box<Response>> {
    if app.config.dry_run {
        return Err(Box::new(problem(
            StatusCode::CONFLICT,
            "Dry run is on, so nothing was sent.",
        )));
    }
    app.board.find(id).ok_or_else(|| Box::new(no_session(app)))
}

fn about(session: &AgentSession) -> EntrySession {
    EntrySession {
        number: session.number,
        id: Some(session.id.clone()),
        project: session.project_name.clone(),
        title: session.title.clone(),
    }
}

/// Tells Jimmy what the user did directly, so it isn't brought up again.
fn tell_jimmy(app: &App, session: &AgentSession, did: &str, status: ActionStatus) {
    let Some(number) = session.number else { return };
    let mut entry = ActionLogEntry::new_user_request(&ActionLogEntry::new_id("app"), did);
    entry.note_id = None;
    entry.target_sessions = vec![number];
    entry.project = Some(session.project_name.clone());
    entry.status = status;
    let _ = ActionLog::for_vault(&app.config.vault).upsert(entry);
    let _ =
        UnresolvedTracker::for_vault(&app.config.vault).mark_acted_on(number, "handled in the app");
    app.board.check_inbox();
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SendBody {
    text: String,
    #[serde(default)]
    interrupt: bool,
}

async fn send(State(app): Shared, UrlPath(id): UrlPath<String>, body: Body<SendBody>) -> Response {
    let body = match body {
        Ok(Json(body)) => body,
        Err(err) => return problem(err.status(), err.body_text()),
    };
    let text = body.text.trim().to_owned();
    if text.is_empty() || text.len() > MAX_MESSAGE {
        return problem(StatusCode::BAD_REQUEST, "Write a message of up to 64 KB.");
    }
    let (source, session) = match changeable(&app, &id) {
        Ok(found) => found,
        Err(response) => return *response,
    };
    blocking(move || {
        let entry = app
            .hub
            .add(Entry::new(Kind::Direct, Source::App, text.clone()).about(about(&session)));
        let failed = |err: SourceError| {
            app.hub.change(entry, |e| {
                e.delivery = Some(Delivery::Failed);
                e.detail = Some(format!("Not sent. {}", err.message));
            });
            source_problem(err)
        };
        if body.interrupt {
            match source.interrupt(&session.key) {
                // Give the turn a moment to end, or the message only queues
                // behind the turn it was meant to replace.
                Ok(Interrupted::Stopped) => wait_for_idle(&app.board, &session.id),
                Ok(Interrupted::AlreadyIdle) => {}
                Err(err) => return failed(err),
            }
        }
        let receipt = match source.send(&session.key, &text) {
            Ok(receipt) => receipt,
            Err(err) => return failed(err),
        };
        app.hub.change(entry, |e| {
            // Its arrival may have been reported already.
            if e.delivery != Some(Delivery::Delivered) {
                e.delivery = Some(receipt.delivery);
                e.detail = Some(receipt.detail.clone());
            }
        });
        tell_jimmy(&app, &session, &text, ActionStatus::Sent);
        Json(json!({"entry": entry, "delivery": receipt.delivery, "detail": receipt.detail}))
            .into_response()
    })
    .await
}

fn wait_for_idle(board: &Board, id: &str) {
    let until = Instant::now() + Duration::from_secs(3);
    while Instant::now() < until {
        match board.find(id) {
            Some((_, session)) if session.status == "working" => {
                thread::sleep(Duration::from_millis(60));
            }
            _ => return,
        }
    }
}

async fn interrupt(State(app): Shared, UrlPath(id): UrlPath<String>) -> Response {
    let (source, session) = match changeable(&app, &id) {
        Ok(found) => found,
        Err(response) => return *response,
    };
    blocking(move || match source.interrupt(&session.key) {
        Ok(done) => {
            let stopped = done == Interrupted::Stopped;
            if stopped {
                app.hub.add(
                    Entry::new(
                        Kind::Notice,
                        Source::App,
                        "You stopped this session's turn.",
                    )
                    .about(about(&session)),
                );
                tell_jimmy(&app, &session, "Stopped its turn", ActionStatus::Sent);
            }
            Json(json!({"stopped": stopped})).into_response()
        }
        Err(err) => source_problem(err),
    })
    .await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnswerBody {
    /// The prompt the user read, so an answer never lands on another.
    prompt: String,
    #[serde(default)]
    options: Vec<usize>,
    text: Option<String>,
    note: Option<String>,
}

async fn answer(
    State(app): Shared,
    UrlPath(id): UrlPath<String>,
    body: Body<AnswerBody>,
) -> Response {
    let body = match body {
        Ok(Json(body)) => body,
        Err(err) => return problem(err.status(), err.body_text()),
    };
    let written = |s: Option<String>| s.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    let answer = match (body.options, written(body.text), written(body.note)) {
        (options, None, None) if !options.is_empty() => Answer::Options(options),
        (options, Some(text), None) if options.is_empty() => Answer::Text(text),
        (options, None, Some(note)) if options.is_empty() => Answer::DenyWithNote(note),
        _ => return problem(StatusCode::BAD_REQUEST, "Give options, text or a note."),
    };
    let (source, session) = match changeable(&app, &id) {
        Ok(found) => found,
        Err(response) => return *response,
    };
    blocking(move || {
        let asked = app.board.prompt(&session.id);
        if let Err(err) = source.answer(&session.key, &body.prompt, &answer) {
            app.board.refresh();
            return source_problem(err);
        }
        let label = |n: &usize| {
            asked
                .as_ref()
                .and_then(|p| p.questions.first()?.options.get(n - 1))
                .map_or_else(|| format!("option {n}"), |o| o.label.clone())
        };
        let said = match &answer {
            Answer::Options(picked) => picked.iter().map(label).collect::<Vec<_>>().join(", "),
            Answer::Text(text) => text.clone(),
            Answer::DenyWithNote(note) => format!("No. {note}"),
        };
        let mut entry = Entry::new(Kind::Direct, Source::App, said.clone()).about(about(&session));
        entry.delivery = Some(Delivery::Delivered);
        entry.detail = Some(match asked.map(|p| p.title).filter(|t| !t.is_empty()) {
            Some(title) => format!("Answered “{title}”."),
            None => "Answered.".into(),
        });
        app.hub.add(entry);
        app.board.answered(&session.id);
        tell_jimmy(
            &app,
            &session,
            &format!("Answered its prompt: {said}"),
            ActionStatus::Sent,
        );
        Json(json!({"ok": true})).into_response()
    })
    .await
}

async fn open(State(app): Shared, UrlPath(id): UrlPath<String>) -> Response {
    lookup(app, id, |(source, session)| {
        source.open(&session.key).map(|()| json!({"ok": true}))
    })
    .await
}

#[derive(Deserialize)]
struct Decision {
    approve: bool,
}

async fn decide(
    State(app): Shared,
    UrlPath(id): UrlPath<String>,
    body: Body<Decision>,
) -> Response {
    let approve = match body {
        Ok(Json(body)) => body.approve,
        Err(err) => return problem(err.status(), err.body_text()),
    };
    blocking(move || {
        let approvals = app.board.approvals();
        let decided = if approve {
            approvals.approve(&id)
        } else {
            approvals.deny(&id)
        };
        app.board.check_inbox();
        match decided {
            Ok(done) => {
                app.hub
                    .add(Entry::new(Kind::Notice, Source::App, done.clone()));
                Json(json!({"message": done})).into_response()
            }
            Err(err) => problem(StatusCode::CONFLICT, format!("{err:#}")),
        }
    })
    .await
}

#[cfg(test)]
mod tests;
