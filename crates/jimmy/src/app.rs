//! `jimmy app`: opens the companion app on the Jimmy that's already running,
//! or starts one without a microphone when none is.
use crate::{
    app_server::{self, BrowserVoice},
    chat::{BackendChoice, choose_backend, strip_markdown_for_tts},
    models::{self, Models, SttChoice, SttEngine},
    plaud::{AppHost, DualAgentInit, PlaudBrain, PlaudStarter, TextOnly, UpdateScope},
};
use anyhow::{Context, Result, bail};
use clap::Args;
use jimmy_core::{Recognition, Speech};
use jimmy_phonon::Phonon;
use jimmy_plaud::{
    CliPlexaClient, DEFAULT_STALE_HOURS, MicTap, OperatorConfig, PlexaClient, extract_hotwords,
};
use jimmy_proto::{INPUT_RATE, Mode, OUTPUT_RATE};
use serde_json::{Value, json};
use std::{
    io::Cursor,
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::PathBuf,
    process::{Command, Stdio},
    sync::{Arc, Mutex, atomic::AtomicBool, mpsc},
    thread,
    time::{Duration, Instant},
};
use tungstenite::{WebSocket, client::IntoClientRequest, http::HeaderValue};

pub const DEFAULT_PORT: u16 = 7777;

pub fn port_from_env() -> u16 {
    std::env::var("JIMMY_APP_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_PORT)
}

#[derive(Args, Debug, Clone)]
pub struct AppArgs {
    /// Local port the companion app is on.
    #[arg(long, env = "JIMMY_APP_PORT", default_value_t = DEFAULT_PORT)]
    pub port: u16,
    /// Address to serve on when no Jimmy is running yet (this computer only by default).
    #[arg(long, default_value_t = IpAddr::V4(Ipv4Addr::LOCALHOST))]
    pub host: IpAddr,
    /// Don't open a window.
    #[arg(long)]
    pub no_open: bool,
    /// Print a link that opens the app once, instead of opening a window.
    #[arg(long)]
    pub link: bool,
    /// Load the offline voice models right away. Only for a Jimmy started by this command.
    #[arg(long, alias = "voice-mode")]
    pub speak: bool,
    /// Start with updates off. Only for a Jimmy started by this command.
    #[arg(long)]
    pub no_updates: bool,
    /// Assistant CLI backend (`auto`, `agy`, `claude`, `codex`, `opencode`).
    #[arg(long, env = "JIMMY_BACKEND")]
    pub backend: Option<String>,
    /// Assistant model (defaults to saved Jimmy preference or backend default).
    #[arg(long, alias = "router-model", env = "JIMMY_ROUTER_MODEL")]
    pub model: Option<String>,
    /// Sessions idle for longer than this many hours count as older (0 = never).
    #[arg(long, env = "JIMMY_STALE_HOURS", default_value_t = DEFAULT_STALE_HOURS)]
    pub stale_hours: u64,
    /// Look at Plexa sessions, but change nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Rotate the underlying persistent CLI backend after this many turns.
    #[arg(long, default_value_t = 24)]
    pub max_turns: u32,
    /// Directory storing Jimmy's action log, unresolved tracker and conversation.
    #[arg(long, env = "JIMMY_NOTES_DIR")]
    pub notes_dir: Option<PathBuf>,
    /// Optional extra custom instructions file (defaults to ~/.config/jimmy/operator.md if present).
    #[arg(long, env = "JIMMY_OPERATOR_INSTRUCTIONS")]
    pub instructions_file: Option<PathBuf>,
}

/// Everything `jimmy app` gets from the command line and config file.
pub struct AppSetup {
    pub models: Models,
    pub stt: SttChoice,
    pub voice_file: Option<PathBuf>,
    pub speech: Speech,
    pub recognition: Recognition,
    pub notes_dir: Option<PathBuf>,
    pub model: Option<String>,
}

pub fn run(args: AppArgs, setup: AppSetup) -> Result<()> {
    let token = app_server::install_token()?;
    let addr = SocketAddr::new(args.host, args.port);
    if let Found::Jimmy(client) = find(args.port, &token) {
        if args.dry_run {
            bail!("Jimmy is already running, and not as a dry run. Stop it first, or use --port.");
        }
        return client.show(&args);
    }
    let listener = TcpListener::bind(addr)
        .with_context(|| format!("Port {} is in use by something else. Try --port", args.port))?;
    serve(args, setup, listener, token)
}

/// Runs a Jimmy without a microphone until Ctrl+C, or until the voice daemon
/// starts and takes over.
fn serve(args: AppArgs, setup: AppSetup, listener: TcpListener, token: String) -> Result<()> {
    if !args.host.is_loopback() {
        eprintln!(
            "jimmy: serving on {} without encryption. Only do this on a network you trust.",
            args.host
        );
    }
    let (done, finished) = mpsc::channel::<&'static str>();
    let interrupted = done.clone();
    ctrlc::set_handler(move || {
        let _ = interrupted.send("");
    })?;
    let choice = choose_backend(
        args.backend.as_deref(),
        args.model.clone(),
        setup.model.clone(),
        args.notes_dir.clone(),
        setup.notes_dir.clone(),
    )?;
    let voice = Arc::new(LazyVoice {
        plexa: choice.plexa_enabled.then(|| choice.plexa_bin.clone()),
        setup,
        engines: Mutex::new(None),
    });
    if args.speak {
        let voice = voice.clone();
        thread::spawn(move || {
            if let Err(err) = voice.engines() {
                eprintln!("jimmy: voice models unavailable ({err:#})");
            }
        });
    }
    let link = PlaudStarter {
        brain: brain(choice, &args),
        wake_phrase: "hey jimmy".into(),
        wake_reply: false,
        endpoint_ms: 0,
        followup_ms: 0,
        no_tts: true,
        cue_enabled: Arc::new(AtomicBool::new(false)),
        tray_enabled: false,
        keep_awake: false,
        aec_enabled: Arc::new(AtomicBool::new(false)),
        mute_hotkey: Some("none".into()),
        ptt_hotkey: Some("none".into()),
        json: false,
        dry_run: args.dry_run,
        auto_updates: !args.no_updates,
        // Answering agents by itself is the daemon's job, and the user's to
        // turn on here.
        auto_pilot: false,
        update_scope: UpdateScope::All,
        include_subagents: false,
        stale_hours: args.stale_hours,
        instructions_path: args.instructions_file.clone(),
        hotword_refresh_secs: 0,
        no_self_update: true,
        auto_install_updates: false,
        mic_muted: Arc::new(AtomicBool::new(false)),
        stop: Arc::new(AtomicBool::new(false)),
        mic_tap: MicTap::new(),
        meeting_transcriber: None,
        voice_match: None,
        app: AppHost::TextOnly(TextOnly {
            listener,
            token: token.clone(),
            voice,
            hand_over: Box::new(move || {
                let _ = done.send("The voice daemon has taken over. The window stays open.");
            }),
        }),
    }
    .start(Mode::Ptt, |_| {});
    match find(args.port, &token) {
        Found::Jimmy(client) => client.show(&args)?,
        _ => eprintln!("jimmy: the app didn't answer on port {}", args.port),
    }
    let why = finished.recv().unwrap_or_default();
    if !why.is_empty() {
        eprintln!("jimmy: {why}");
    }
    drop(link);
    Ok(())
}

fn brain(choice: BackendChoice, args: &AppArgs) -> PlaudBrain {
    let config = OperatorConfig {
        model: choice.model.clone(),
        plexa_bin: choice.plexa_bin,
        plexa_enabled: choice.plexa_enabled,
        dry_run: args.dry_run,
        max_turns_per_process: args.max_turns.max(1),
        stale_hours: args.stale_hours,
        auto_pilot: false,
        custom_instructions_file: args.instructions_file.clone(),
        ..OperatorConfig::default()
    };
    PlaudBrain::DualAgentInit(Box::new(DualAgentInit {
        vault: choice.vault,
        config,
        env: choice.env,
        backend: choice.backend,
        voice_model: choice.model.clone(),
        action_model: choice.model,
        instructions_file: args.instructions_file.clone(),
    }))
}

/// The offline voice models, loaded the first time they're needed.
struct LazyVoice {
    setup: AppSetup,
    plexa: Option<String>,
    engines: Mutex<Option<(SttEngine, Phonon)>>,
}

impl LazyVoice {
    fn engines(&self) -> Result<(SttEngine, Phonon)> {
        let mut engines = self.engines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ready) = &*engines {
            return Ok(ready.clone());
        }
        let stt = self.setup.models.stt(self.setup.stt)?;
        let tts = self
            .setup
            .models
            .phonon(self.setup.voice_file.as_deref(), 1)?;
        Ok(engines.insert((stt, tts)).clone())
    }
}

impl BrowserVoice for LazyVoice {
    fn transcribe(&self, wav: &[u8]) -> Result<String> {
        let pcm = jimmy_audio::read_wav_limited(Cursor::new(wav), INPUT_RATE, 300)?;
        let (mut stt, _) = self.engines()?;
        let mut recognition = self.setup.recognition.clone();
        // Project and session names are the words it would otherwise miss.
        if let Some(plexa) = &self.plexa
            && let Ok(sessions) = CliPlexaClient::new(plexa.clone()).list_sessions()
        {
            recognition.keywords = extract_hotwords(&sessions, "", &recognition.keywords);
        }
        Ok(models::transcribe(&mut stt, &pcm, &recognition)?.text)
    }

    fn speak(&self, text: &str) -> Result<Vec<u8>> {
        let text = strip_markdown_for_tts(text);
        anyhow::ensure!(!text.trim().is_empty(), "There's nothing to say.");
        let (_, mut tts) = self.engines()?;
        let pcm = models::synthesize(&mut tts, &text, &self.setup.speech)?;
        let mut wav = Cursor::new(Vec::new());
        jimmy_audio::write_wav(&mut wav, &pcm, OUTPUT_RATE)?;
        Ok(wav.into_inner())
    }
}

// ---- Talking to a Jimmy that's already running ----

pub enum Claim {
    Bound(TcpListener),
    /// Who has the port, in words.
    Taken(&'static str),
}

/// Takes `addr` for the voice daemon, asking a text-only Jimmy there to stop.
pub fn claim_port(addr: SocketAddr, token: &str) -> Claim {
    if let Ok(listener) = TcpListener::bind(addr) {
        return Claim::Bound(listener);
    }
    match find(addr.port(), token) {
        Found::Jimmy(client) if client.text_only => {
            if client.post("/api/handover", &json!({})).is_err() {
                return Claim::Taken("a Jimmy that won't make way");
            }
            let until = Instant::now() + Duration::from_secs(5);
            while Instant::now() < until {
                if let Ok(listener) = TcpListener::bind(addr) {
                    return Claim::Bound(listener);
                }
                thread::sleep(Duration::from_millis(50));
            }
            Claim::Taken("a Jimmy that's still stopping")
        }
        Found::Jimmy(_) => Claim::Taken("another Jimmy"),
        Found::Other | Found::Nothing => Claim::Taken("another program"),
    }
}

pub enum Found {
    Jimmy(Client),
    /// Something else, or another user's Jimmy.
    Other,
    Nothing,
}

/// A connection to the running Jimmy.
pub struct Client {
    port: u16,
    token: String,
    agent: ureq::Agent,
    pub text_only: bool,
}

/// Looks for this user's Jimmy on `port`. It must show it knows the token
/// before it's sent any.
pub fn find(port: u16, token: &str) -> Found {
    let local = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    if TcpStream::connect_timeout(&local, Duration::from_millis(500)).is_err() {
        return Found::Nothing;
    }
    let Ok(nonce) = app_server::random_hex() else {
        return Found::Other;
    };
    let mut client = Client {
        port,
        token: token.to_owned(),
        // Never by way of a proxy: this is one program talking to another on
        // the same computer.
        agent: ureq::Agent::config_builder()
            .proxy(None)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(10)))
            .build()
            .into(),
        text_only: false,
    };
    let health = client
        .agent
        .get(client.url(&format!("/api/health?nonce={nonce}")))
        .call()
        .ok()
        .and_then(|mut r| r.body_mut().read_to_string().ok())
        .and_then(|body| serde_json::from_str::<Value>(&body).ok())
        .unwrap_or_default();
    if health["proof"].as_str() != Some(&app_server::proof(token, &nonce)) {
        return Found::Other;
    }
    client.text_only = health["text_only"] == Value::Bool(true);
    Found::Jimmy(client)
}

impl Client {
    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    pub fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let sent = self
            .agent
            .post(self.url(path))
            .header("Authorization", format!("Bearer {}", self.token))
            .header("Content-Type", "application/json")
            .send(body.to_string())?;
        read(sent)
    }

    pub fn get(&self, path: &str) -> Result<Value> {
        let sent = self
            .agent
            .get(self.url(path))
            .header("Authorization", format!("Bearer {}", self.token))
            .call()?;
        read(sent)
    }

    /// Everything that happens from now on, starting with how things stand.
    pub fn live(&self) -> Result<WebSocket<TcpStream>> {
        let mut request = format!("ws://127.0.0.1:{}/api/ws", self.port).into_client_request()?;
        request.headers_mut().insert(
            "Sec-WebSocket-Protocol",
            HeaderValue::from_str(&format!("jimmy, bearer.{}", self.token))?,
        );
        let stream = TcpStream::connect(("127.0.0.1", self.port))?;
        let (socket, _) = tungstenite::client(request, stream)
            .map_err(|err| anyhow::anyhow!("Couldn't follow Jimmy: {err}"))?;
        Ok(socket)
    }

    /// The code works once, and it's in the part of the address that browsers
    /// keep to themselves.
    fn link(&self) -> Result<String> {
        let code = self.post("/api/launch", &json!({}))?;
        let code = code["code"].as_str().context("Jimmy gave no link")?;
        Ok(self.url(&format!("/#open={code}")))
    }

    fn show(&self, args: &AppArgs) -> Result<()> {
        if args.link {
            println!("{}", self.link()?);
        } else if !args.no_open {
            open_window(&self.link()?);
        }
        Ok(())
    }
}

fn read(mut response: ureq::http::Response<ureq::Body>) -> Result<Value> {
    let status = response.status();
    let body = response.body_mut().read_to_string()?;
    let value: Value = serde_json::from_str(&body).unwrap_or_default();
    if !status.is_success() {
        bail!(
            "{}",
            value["error"].as_str().unwrap_or("Jimmy couldn't do that.")
        );
    }
    Ok(value)
}

/// Opens the app in a window of its own where a Chromium browser is
/// installed, and in the default browser otherwise.
fn open_window(url: &str) {
    let start = |program: &str, args: &[&str]| {
        Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    };
    if cfg!(target_os = "windows") {
        start("rundll32", &["url.dll,FileProtocolHandler", url]);
    } else if cfg!(target_os = "macos") {
        start("open", &[url]);
    } else {
        let window = format!("--app={url}");
        let own_window = [
            "google-chrome",
            "brave-browser",
            "chromium",
            "chromium-browser",
        ]
        .iter()
        .any(|browser| start(browser, &[&window, "--window-size=1180,800"]));
        if !own_window && !start("xdg-open", &[url]) {
            eprintln!("jimmy: couldn't open a browser. `jimmy app --link` prints a link.");
        }
    }
}
