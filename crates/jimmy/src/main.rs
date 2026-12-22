mod agents;
mod app;
mod app_server;
mod board;
mod chat;
mod hotkey;
mod hub;
mod keep_awake;
mod local;
mod models;
mod plaud;
mod server;
mod service;
#[cfg(feature = "sip")]
mod sip;
mod talk;
#[cfg(all(test, unix))]
mod testing;
mod tray;
mod updater;
mod voice;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use jimmy_core::{Recognition, Settings, Speech, Stt, Tts};
use jimmy_proto::{INPUT_RATE, Mode, OUTPUT_RATE};
use models::{Models, SttChoice};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, Cursor, Read, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Copy, Debug, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
enum ListenMode {
    Wake,
    Ptt,
    Open,
}

impl From<ListenMode> for Mode {
    fn from(mode: ListenMode) -> Self {
        match mode {
            ListenMode::Wake => Self::Wake,
            ListenMode::Ptt => Self::Ptt,
            ListenMode::Open => Self::Open,
        }
    }
}

#[derive(Clone, Default, Deserialize, clap::Args)]
#[serde(default, deny_unknown_fields)]
struct Options {
    /// Speech-to-text engine (`parakeet`, `parakeet-v2`, `parakeet-v3`, or `whistle`).
    #[arg(long, global = true, env = "JIMMY_STT")]
    stt: Option<SttChoice>,
    #[arg(long, global = true, env = "JIMMY_MODEL_DIR")]
    model_dir: Option<PathBuf>,
    #[arg(long, global = true, env = "JIMMY_MODE")]
    mode: Option<ListenMode>,
    #[arg(long, global = true, env = "JIMMY_WAKE")]
    wake: Option<String>,
    /// Speak a short reply after a standalone wake phrase.
    #[arg(long, global = true, env = "JIMMY_WAKE_REPLY", num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    wake_reply: Option<bool>,
    #[arg(long, global = true, env = "JIMMY_VOICE")]
    voice: Option<String>,
    #[arg(long, global = true, env = "JIMMY_VOICE_FILE")]
    voice_file: Option<PathBuf>,
    #[arg(long, global = true, env = "JIMMY_RATE")]
    rate: Option<f32>,
    #[arg(long, global = true, env = "JIMMY_LANGUAGE")]
    language: Option<String>,
    #[arg(
        long = "keyword",
        global = true,
        env = "JIMMY_KEYWORDS",
        value_delimiter = ','
    )]
    keywords: Option<Vec<String>>,
    #[arg(long, global = true, env = "JIMMY_ENDPOINT_MS")]
    endpoint_ms: Option<u32>,
    #[arg(long, global = true, env = "JIMMY_FOLLOWUP_MS")]
    followup_ms: Option<u32>,
    #[arg(long, global = true, env = "JIMMY_PARTIAL_MS")]
    partial_ms: Option<u32>,
    #[arg(long, global = true, env = "JIMMY_CUE_DIR")]
    cue_dir: Option<PathBuf>,
    #[arg(long, global = true, env = "JIMMY_BIND")]
    bind: Option<SocketAddr>,
    #[arg(long, global = true, env = "JIMMY_TOKEN", hide_env_values = true)]
    token: Option<String>,
    #[arg(long, global = true, env = "JIMMY_ALLOW_ORIGIN", value_delimiter = ',')]
    allow_origin: Option<Vec<String>>,
    #[arg(long, global = true, env = "JIMMY_JSON", num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    json: Option<bool>,
    /// `jimmy talk` agent, set in jimmy.toml.
    #[arg(skip)]
    agent: Option<String>,
    /// `jimmy talk --model`, set in jimmy.toml.
    #[arg(skip)]
    agent_model: Option<String>,
    /// `jimmy plaud --router-model`, set in jimmy.toml.
    #[arg(skip)]
    router_model: Option<String>,
    /// `jimmy plaud --notes-dir`, set in jimmy.toml.
    #[arg(skip)]
    notes_dir: Option<PathBuf>,
}

impl Options {
    fn layer(self, file: Self) -> Self {
        macro_rules! inherit {
            ($($field:ident),* $(,)?) => {
                Self { $($field: self.$field.or(file.$field)),* }
            }
        }
        inherit!(
            stt,
            model_dir,
            mode,
            wake,
            wake_reply,
            voice,
            voice_file,
            rate,
            language,
            keywords,
            endpoint_ms,
            followup_ms,
            partial_ms,
            cue_dir,
            bind,
            token,
            allow_origin,
            json,
            agent,
            agent_model,
            router_model,
            notes_dir
        )
    }

    fn settings(&self) -> Result<Settings> {
        let settings = Settings {
            mode: self.mode.map_or(Mode::Wake, Into::into),
            wake: self.wake.clone().unwrap_or_else(|| "hey jimmy".into()),
            wake_reply: self.wake_reply.unwrap_or(true),
            endpoint_ms: self.endpoint_ms.unwrap_or(600),
            followup_ms: self.followup_ms.unwrap_or(8_000),
            partial_ms: self.partial_ms.unwrap_or(300),
            voice: self.voice.clone(),
            rate: self.rate.unwrap_or(1.0),
            recognition: Recognition {
                language: self
                    .language
                    .clone()
                    .filter(|lang| lang != "auto" && !lang.is_empty()),
                keywords: self.keywords.clone().unwrap_or_default(),
            },
            ..Settings::default()
        };
        ensure!(
            (0.5..=2.0).contains(&settings.rate),
            "--rate must be between 0.5 and 2"
        );
        ensure!(
            (100..=10_000).contains(&settings.endpoint_ms),
            "--endpoint-ms must be between 100 and 10000"
        );
        ensure!(
            settings.followup_ms <= 60_000,
            "--followup-ms must be at most 60000"
        );
        ensure!(
            settings.partial_ms == 0 || (100..=2_000).contains(&settings.partial_ms),
            "--partial-ms must be 0 or between 100 and 2000"
        );
        ensure!(
            settings.wake.len() <= 128 && settings.wake.chars().any(char::is_alphanumeric),
            "Invalid wake phrase"
        );
        Ok(settings)
    }
}

#[derive(Parser)]
#[command(
    version,
    about = "Local speech recognition, synthesis, wake detection, and zero-config AI voice assistant",
    after_help = "Run `jimmy` with no command to launch the full zero-config voice assistant (auto-detects Plexa, Claude Code, Codex, OpenCode, or Agy)."
)]
struct Cli {
    #[command(flatten)]
    options: Options,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Launch the persistent Jimmy Companion mini-app (text chat + live Plexa summaries + optional voice mode).
    App(app::AppArgs),
    /// Interactive CLI text-chat with a persistent Jimmy agent carrying full live Plexa context (`jimmy chat` / `jimmy cli`).
    #[command(visible_alias = "cli")]
    Chat(chat::ChatArgs),
    /// Local Plaud + 24/7 Plexa voice operator: wake on "Hey Jimmy", talk to any session, spawn swarms, get auto-updates, or save notes.
    #[command(after_help = "\
Examples:
  jimmy plaud                                    Always-on Plexa voice operator + auto-updates (Helium Low)
  jimmy plaud --router-model gemini-4-neon-low   Run the operator on Gemini Neon Low
  jimmy plaud --auto-updates-scope touched       Only announce sessions you interacted with via Jimmy
  jimmy plaud --no-auto-updates                  Disable proactive finish/needs-you updates
  jimmy plaud --stale-hours 48                   Hide idle sessions older than 48h (0 shows all)
  jimmy plaud --dry-run                          Read-only Plexa inspection + local vault logging")]
    Plaud(plaud::PlaudArgs),
    /// Inspect, search, ask, and route saved local Plaud notes.
    Notes {
        #[command(subcommand)]
        command: plaud::NotesCommand,
    },
    /// Run one Auto-Pilot Watchdog sweep to poke stalled/idle Plexa agents (used by `jimmy-watchdog.timer`).
    Watchdog(plaud::WatchdogArgs),
    /// Install and manage the 24/7 `jimmy-plaud` systemd user service and `jimmy-watchdog` timer.
    Service {
        #[command(subcommand)]
        command: service::ServiceCommand,
    },
    /// Manage what Jimmy knows about the sound of your voice. It uses it to ignore the TV and other people.
    Voice {
        #[command(subcommand)]
        command: voice::VoiceCommand,
    },
    /// Toggle microphone mute on the running `jimmy plaud` instance.
    ToggleMute,
    /// Mute the microphone on the running `jimmy plaud` instance.
    Mute,
    /// Unmute the microphone on the running `jimmy plaud` instance.
    Unmute,
    /// Check for and install official Jimmy updates from GitHub Releases.
    Update {
        /// Only check whether a newer release is available without installing.
        #[arg(long)]
        check: bool,
        /// Reinstall the latest release even if already on the same version.
        #[arg(long)]
        force: bool,
    },
    /// Talk to an agent: Jimmy hears you, sends your words to it, and speaks its reply.
    #[command(after_help = "\
Examples:
  jimmy talk                      Use Codex, Claude Code, or Ollama, whichever is installed
  jimmy talk codex                Codex CLI (gpt-6.1-terra unless --model is set)
  jimmy talk claude               Claude Code CLI (haiku unless --model is set)
  jimmy talk ollama               Local Ollama server, first model unless --model is set
  jimmy talk http://localhost:1234/v1 --model NAME
                                  Any OpenAI-compatible chat completions server
  jimmy talk \"python3 bot.py\"     Any shell command
  jimmy talk -- my-agent --flag   Any program, run without a shell

A command gets your words on stdin, with recent turns for context once there are some, and
JIMMY_TEXT (just your latest words), JIMMY_HISTORY (JSON), and JIMMY_TURN in its environment.
Whatever it prints is spoken as it arrives.")]
    Talk {
        /// codex, claude, ollama, an http(s) URL, or a shell command.
        #[arg(env = "JIMMY_AGENT")]
        agent: Option<String>,
        /// Model for codex, claude, ollama, or a URL.
        #[arg(long, env = "JIMMY_AGENT_MODEL")]
        model: Option<String>,
        /// Bearer token for a URL agent. OPENAI_API_KEY is used for api.openai.com.
        #[arg(long, env = "JIMMY_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// A program and its arguments, after --.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Speak text, or read it from standard input.
    Say {
        text: Option<String>,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Transcribe a WAV file. Use "-" for standard input.
    Transcribe { clip: PathBuf },
    /// Capture live audio. In PTT mode press Enter to start or stop.
    Listen,
    /// Exchange JSONL events. Jimmy owns the microphone and speaker.
    Pipe,
    /// Serve WebSocket streaming and HTTP one-shots.
    Serve,
    /// SIP telephony gateway, outbound dialer, and loopback self-test (`--features sip`).
    #[cfg(feature = "sip")]
    Sip {
        #[command(subcommand)]
        command: Box<sip::SipCommand>,
    },
    /// Fetch or verify the pinned checkpoints.
    Pull,
    /// Run a real-model synthesis and transcription self-test.
    Doctor,
    /// List the loaded Phonon checkpoint voices.
    Voices,
    /// List native capture and playback devices.
    Devices,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("jimmy: {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    updater::cleanup_old_binary();
    let cli = Cli::parse();
    let file = match std::fs::read_to_string("jimmy.toml") {
        Ok(contents) => toml::from_str(&contents).context("Parse jimmy.toml")?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => Options::default(),
        Err(error) => return Err(error).context("Read jimmy.toml"),
    };
    let options = cli.options.layer(file);
    let settings = options.settings()?;
    let stt_choice = options.stt.unwrap_or_else(SttChoice::default_for_build);
    let models = Models::new(options.model_dir.clone())?;
    let json = options.json.unwrap_or(false);
    let voice_file = options.voice_file.as_deref();
    let speech = Speech {
        voice: settings.voice.clone(),
        rate: settings.rate,
    };
    let command = cli.command.unwrap_or_else(|| {
        let env_agent = std::env::var("JIMMY_AGENT").ok();
        if options.agent.is_some() || env_agent.is_some() {
            Command::Talk {
                agent: env_agent,
                model: std::env::var("JIMMY_AGENT_MODEL").ok(),
                api_key: std::env::var("JIMMY_API_KEY").ok(),
                command: Vec::new(),
            }
        } else {
            Command::Plaud(plaud::PlaudArgs::default_zero_config())
        }
    });
    match command {
        Command::App(args) => {
            app::run(
                args,
                app::AppSetup {
                    models,
                    stt: stt_choice,
                    voice_file: voice_file.map(Path::to_path_buf),
                    speech,
                    recognition: settings.recognition,
                    notes_dir: options.notes_dir,
                    model: options.router_model,
                },
            )?;
        }
        Command::Chat(args) => {
            chat::run(args, options.notes_dir, options.router_model, json)?;
        }
        Command::Plaud(args) => {
            ensure!(
                (0.0..=1.0).contains(&args.confidence),
                "--confidence must be between 0.0 and 1.0"
            );
            ensure!(
                (10..=600).contains(&args.max_utterance_secs),
                "--max-utterance-secs must be between 10 and 600"
            );
            let mut plaud_settings = settings;
            plaud_settings.endpoint_ms = options.endpoint_ms.unwrap_or(4_000);
            plaud_settings.followup_ms = options.followup_ms.unwrap_or(12_000);
            plaud_settings.partial_ms = options.partial_ms.unwrap_or(0);
            plaud_settings.wake_pass_ms = 250;
            plaud_settings.max_utterance_secs = args.max_utterance_secs;
            plaud_settings.retain_audio = true;
            plaud_settings.post_speak_guard_ms = 450;
            plaud_settings.stop_words = parse_stop_words(&args.stop_word);
            plaud_settings.avoid_own_name = true;
            if args.no_tts {
                plaud_settings.wake_reply = false;
            }
            let vault = plaud::resolve_vault(args.notes_dir, options.notes_dir)?;
            let voice_match = (!args.no_voice_match)
                .then(|| voice::load(models.clone(), vault.root().to_path_buf()));
            let detected_env = jimmy_plaud::DetectedEnvironment::probe();
            let saved_prefs = plaud::load_assistant_prefs();
            let explicit_backend = args
                .backend
                .as_deref()
                .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"))
                .map(|raw| {
                    jimmy_plaud::BackendKind::parse(raw).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Unknown --backend \"{raw}\" (expected: auto, agy, claude, codex, or opencode)"
                        )
                    })
                })
                .transpose()?;
            let selected_backend =
                detected_env.choose_backend(explicit_backend.or(saved_prefs.backend));
            let plexa_enabled = detected_env.has_plexa();
            let plexa_bin = detected_env
                .plexa_bin
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "plexa".into());

            let explicit_model = args
                .router_model
                .clone()
                .or(options.router_model.clone())
                .filter(|s| !s.trim().is_empty());
            let saved_model = if selected_backend.as_ref().map(|b| b.kind) == saved_prefs.backend {
                saved_prefs.model.filter(|s| !s.trim().is_empty())
            } else {
                None
            };
            let router_model = explicit_model
                .or(saved_model)
                .unwrap_or_else(|| {
                    selected_backend
                        .as_ref()
                        .map(|b| b.kind.default_model().to_owned())
                        .unwrap_or_else(|| jimmy_plaud::DEFAULT_OPERATOR_MODEL.to_owned())
                });

            let brain = if args.strict_router {
                plaud::PlaudBrain::StrictRouter(Box::new(jimmy_plaud::PlaudEngine::new(
                    vault,
                    jimmy_plaud::CliPlexaClient::new(plexa_bin),
                    jimmy_plaud::AgyRouter::new(router_model),
                    jimmy_plaud::PlaudConfig {
                        confidence_threshold: args.confidence,
                        dry_run: args.dry_run,
                        wake_phrase: plaud_settings.wake.clone(),
                        extra_keywords: plaud_settings.recognition.keywords.clone(),
                    },
                )))
            } else if args.single_agent {
                let op_cfg = jimmy_plaud::OperatorConfig {
                    model: router_model.clone(),
                    plexa_bin: plexa_bin.clone(),
                    plexa_enabled,
                    dry_run: args.dry_run,
                    max_turns_per_process: args.max_operator_turns.max(1),
                    stale_hours: args.stale_hours,
                    auto_pilot: !args.no_auto_pilot,
                    wake_phrase: plaud_settings.wake.clone(),
                    extra_keywords: plaud_settings.recognition.keywords.clone(),
                    custom_instructions_file: args.instructions_file.clone(),
                    ..jimmy_plaud::OperatorConfig::default()
                };
                let backend: Box<dyn jimmy_plaud::OperatorBackend> = match &selected_backend {
                    Some(det) => jimmy_plaud::build_operator_backend(jimmy_plaud::BackendSpec {
                        kind: det.kind,
                        program: det.program.clone(),
                        model: router_model,
                        notes_dir: vault.root().to_path_buf(),
                        cwd_name: ".operator-cwd".into(),
                        system_instructions: if plexa_enabled {
                            jimmy_plaud::operator::OPERATOR_INSTRUCTIONS.to_owned()
                        } else {
                            jimmy_plaud::STANDALONE_ACTION_INSTRUCTIONS.to_owned()
                        },
                        custom_instructions_file: args.instructions_file.clone(),
                        max_turns: op_cfg.max_turns_per_process,
                        timeout: op_cfg.turn_timeout,
                        role: jimmy_plaud::BackendRole::Action,
                    }),
                    None => Box::new(jimmy_plaud::MissingCliBackend::new(
                        "I didn't find Claude Code, Codex, OpenCode, or Agy installed yet. Install one of them and restart me to get started.",
                    )),
                };
                plaud::PlaudBrain::Operator {
                    op: Box::new(jimmy_plaud::PlexaOperator::new(
                        vault,
                        jimmy_plaud::CliPlexaClient::new(plexa_bin),
                        backend,
                        op_cfg,
                    )),
                    backend_kind: selected_backend.as_ref().map(|b| b.kind),
                    available_backends: detected_env.backends.iter().map(|b| b.kind).collect(),
                    plexa_enabled,
                }
            } else {
                let action_model = args
                    .action_model
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| router_model.clone());
                let op_cfg = jimmy_plaud::OperatorConfig {
                    model: router_model.clone(),
                    plexa_bin,
                    plexa_enabled,
                    dry_run: args.dry_run,
                    max_turns_per_process: args.max_operator_turns.max(1),
                    stale_hours: args.stale_hours,
                    auto_pilot: !args.no_auto_pilot,
                    wake_phrase: plaud_settings.wake.clone(),
                    extra_keywords: plaud_settings.recognition.keywords.clone(),
                    custom_instructions_file: args.instructions_file.clone(),
                    ..jimmy_plaud::OperatorConfig::default()
                };
                plaud::PlaudBrain::DualAgentInit(Box::new(plaud::DualAgentInit {
                    vault,
                    config: op_cfg,
                    env: detected_env,
                    backend: selected_backend,
                    voice_model: router_model,
                    action_model,
                    instructions_file: args.instructions_file.clone(),
                }))
            };
            let stt = models.stt(stt_choice)?;
            let meeting_stt = stt.clone();
            let meeting_recognition = plaud_settings.recognition.clone();
            let meeting_transcriber: plaud::MeetingTranscriber =
                std::sync::Arc::new(move |pcm: &[i16]| {
                    let mut engine = meeting_stt.clone();
                    engine
                        .transcribe(pcm, &meeting_recognition)
                        .map(|t| t.text)
                        .map_err(anyhow::Error::msg)
                });
            let tts = (!args.no_tts)
                .then(|| models.phonon(voice_file, 1))
                .transpose()?;
            let starter = plaud::PlaudStarter {
                brain,
                wake_phrase: plaud_settings.wake.clone(),
                wake_reply: plaud_settings.wake_reply,
                endpoint_ms: plaud_settings.endpoint_ms,
                followup_ms: plaud_settings.followup_ms,
                no_tts: args.no_tts,
                cue_enabled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(!args.no_tts)),
                tray_enabled: !args.no_tray,
                keep_awake: args.keep_awake,
                aec_enabled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                    !args.no_aec && jimmy_audio::pipewire_aec_available(),
                )),
                mute_hotkey: args.mute_hotkey,
                ptt_hotkey: args.ptt_hotkey,
                json,
                dry_run: args.dry_run,
                auto_updates: !args.no_auto_updates,
                auto_pilot: !args.no_auto_pilot,
                update_scope: args.auto_updates_scope,
                include_subagents: args.include_subagents,
                stale_hours: args.stale_hours,
                instructions_path: args.instructions_file,
                hotword_refresh_secs: args.hotword_refresh_secs,
                no_self_update: args.no_self_update,
                auto_install_updates: args.auto_update.unwrap_or(cfg!(target_os = "windows")),
                mic_muted: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                stop: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                mic_tap: jimmy_plaud::MicTap::new(),
                meeting_transcriber: Some(meeting_transcriber),
                voice_match,
                app: if args.no_app {
                    plaud::AppHost::Off
                } else {
                    plaud::AppHost::Daemon {
                        port: args.app_port,
                    }
                },
            };
            local::run(
                stt,
                tts,
                plaud_settings,
                false,
                json,
                options.cue_dir.as_deref(),
                local::Handler::Plaud(Box::new(starter)),
            )?;
        }
        Command::Notes { command } => {
            plaud::run_notes(
                command,
                options.notes_dir,
                options.router_model,
                settings.wake,
                settings.recognition.keywords,
                json,
            )?;
        }
        Command::Watchdog(args) => {
            plaud::run_watchdog_cli(args, options.notes_dir, options.router_model, json)?;
        }
        Command::Service { command } => service::run(command)?,
        Command::Voice { command } => {
            let vault = plaud::resolve_vault(None, options.notes_dir)?;
            voice::run(&command, &models, vault.root())?;
        }
        Command::ToggleMute => {
            let state = hotkey::send_control("toggle-mute")?;
            if json {
                print_json(&serde_json::json!({ "muted": state == "muted", "state": state }))?;
            } else {
                println!("{state}");
            }
        }
        Command::Mute => {
            let state = hotkey::send_control("mute")?;
            if json {
                print_json(&serde_json::json!({ "muted": state == "muted", "state": state }))?;
            } else {
                println!("{state}");
            }
        }
        Command::Unmute => {
            let state = hotkey::send_control("unmute")?;
            if json {
                print_json(&serde_json::json!({ "muted": state == "muted", "state": state }))?;
            } else {
                println!("{state}");
            }
        }
        Command::Update { check, force } => updater::run_cli(check, force, json)?,
        Command::Talk {
            agent,
            model,
            api_key,
            command,
        } => {
            let agent = talk::resolve(
                agent.or(options.agent.clone()).as_deref(),
                &command,
                model.or(options.agent_model.clone()).as_deref(),
                api_key,
            )?;
            local::run(
                models.stt(stt_choice)?,
                Some(models.phonon(voice_file, 1)?),
                settings,
                false,
                false,
                options.cue_dir.as_deref(),
                local::Handler::Talk(agent),
            )?;
        }
        Command::Pull => {
            models.pull(stt_choice)?;
            if json {
                print_json(&serde_json::json!({
                    "model_dir": models.root(),
                    "stt": format!("{stt_choice:?}").to_ascii_lowercase(),
                }))?;
            } else {
                println!("{}", models.root().display());
            }
        }
        Command::Devices => {
            for (direction, name) in jimmy_audio::devices()? {
                if json {
                    print_json(&serde_json::json!({"direction": direction, "name": name}))?;
                } else {
                    println!("{direction}\t{name}");
                }
            }
        }
        Command::Voices => {
            for voice in models.phonon(voice_file, 1)?.voices() {
                if json {
                    print_json(&serde_json::json!({"voice": voice}))?;
                } else {
                    println!("{voice}");
                }
            }
        }
        Command::Say { text, output } => {
            let text = match text {
                Some(text) => text,
                None => {
                    let mut text = String::new();
                    io::stdin().take(65_537).read_to_string(&mut text)?;
                    text
                }
            };
            validate_speech(&text)?;
            let mut tts = models.phonon(voice_file, 1)?;
            if let Some(path) = output {
                let pcm = models::synthesize(&mut tts, &text, &speech)?;
                if path == Path::new("-") {
                    let mut result = Cursor::new(Vec::new());
                    jimmy_audio::write_wav(&mut result, &pcm, OUTPUT_RATE)?;
                    io::stdout().write_all(&result.into_inner())?;
                } else {
                    jimmy_audio::write_wav(File::create(path)?, &pcm, OUTPUT_RATE)?;
                }
            } else {
                local::say(&mut tts, &text, &speech)?;
            }
        }
        Command::Transcribe { clip } => {
            let pcm = if clip == Path::new("-") {
                jimmy_audio::read_wav(io::stdin().lock(), INPUT_RATE)?
            } else {
                jimmy_audio::read_wav(
                    File::open(&clip).with_context(|| format!("Open {}", clip.display()))?,
                    INPUT_RATE,
                )?
            };
            let result =
                models::transcribe(&mut models.stt(stt_choice)?, &pcm, &settings.recognition)?;
            if json {
                print_json(&result)?;
            } else {
                println!("{}", result.text);
            }
        }
        Command::Doctor => doctor(&models, stt_choice, voice_file, json)?,
        Command::Listen => {
            let tts = (settings.mode == Mode::Wake && settings.wake_reply)
                .then(|| models.phonon(voice_file, 1))
                .transpose()?;
            if !json {
                eprintln!("jimmy: Transcribing only. To hear answers, run `jimmy talk` instead.");
            }
            local::run(
                models.stt(stt_choice)?,
                tts,
                settings,
                false,
                json,
                None,
                local::Handler::None,
            )?;
        }
        Command::Pipe => local::run(
            models.stt(stt_choice)?,
            Some(models.phonon(voice_file, 1)?),
            settings,
            true,
            true,
            options.cue_dir.as_deref(),
            local::Handler::None,
        )?,
        Command::Serve => {
            let mut settings = settings;
            settings.mode = options.mode.map_or(Mode::Ptt, Into::into);
            settings.opus_supported = cfg!(feature = "opus");
            let bind = options
                .bind
                .unwrap_or_else(|| ([127, 0, 0, 1], 7071).into());
            let security = server::Security::new(
                bind,
                options.token,
                options.allow_origin.unwrap_or_default(),
            )?;
            let cores = num_cpus::get_physical().max(1);
            let engines = server::Engines {
                stt: models.stt(stt_choice)?,
                tts: models.phonon(voice_file, cores.min(16))?,
            };
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(cores.clamp(1, 4))
                .enable_all()
                .build()?;
            runtime.block_on(server::run(bind, engines, settings, security))?;
        }
        #[cfg(feature = "sip")]
        Command::Sip { command } => sip::run(
            *command,
            &models,
            stt_choice,
            voice_file,
            settings,
            options.agent,
            options.agent_model,
            json,
        )?,
    }
    Ok(())
}

fn validate_speech(text: &str) -> Result<()> {
    if text.trim().is_empty() {
        bail!("Speech input is empty");
    }
    ensure!(text.len() <= 65_536, "Speech input exceeds 65536 bytes");
    Ok(())
}

fn print_json(value: &impl Serialize) -> Result<()> {
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, value)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}

fn doctor(models: &Models, stt_choice: SttChoice, voice_file: Option<&Path>, json: bool) -> Result<()> {
    let start = Instant::now();
    let mut stt = models.stt(stt_choice)?;
    let mut tts = models.phonon(voice_file, 1)?;
    let warm_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let text = "Hello from Jimmy. The speech engines are ready.";
    let start = Instant::now();
    let output = models::synthesize(
        &mut tts,
        text,
        &Speech {
            voice: None,
            rate: 1.0,
        },
    )?;
    let tts_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let start = Instant::now();
    let heard = models::transcribe(
        &mut stt,
        &models::at_input_rate(&output),
        &Recognition::default(),
    )?;
    let stt_ms = start.elapsed().as_secs_f64() * 1_000.0;
    ensure!(
        output.len() > 2_400 && !heard.words.is_empty(),
        "The speech round trip returned no timed words"
    );
    let lower = heard.text.to_ascii_lowercase();
    ensure!(
        lower.contains("jimmy") && lower.contains("ready"),
        "The speech round trip did not match expected phrase; heard: {:?}",
        heard.text
    );
    let seconds = output.len() as f64 / f64::from(OUTPUT_RATE);
    let rtf = (stt_ms / 1_000.0) / seconds;
    if json {
        #[cfg_attr(not(feature = "whistle"), allow(unused_mut))]
        let mut payload = serde_json::json!({
            "stt_model": stt.model_name(),
            "warm_ms": warm_ms,
            "tts_ms": tts_ms,
            "stt_ms": stt_ms,
            "rtf": rtf,
            "seconds": seconds,
            "transcript": heard,
        });
        #[cfg(feature = "whistle")]
        if stt.is_whistle() {
            payload["whistle_runtime"] = serde_json::json!(jimmy_whistle::VERSION);
        }
        print_json(&payload)?;
    } else {
        println!(
            "Models ready in {warm_ms:.1} ms ({})\nSynthesis {tts_ms:.1} ms, transcription {stt_ms:.1} ms (RTF {rtf:.3}, {:.1}x real-time)\n{}",
            stt.model_name(),
            1.0 / rtf.max(1e-6),
            heard.text
        );
    }
    Ok(())
}

fn parse_stop_words(spec: &str) -> Vec<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("off")
    {
        return Vec::new();
    }
    trimmed
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_definition_has_no_flag_conflicts() {
        Cli::command().debug_assert();
        assert!(Cli::try_parse_from(["jimmy", "app", "--port", "7777", "--no-open", "--speak"]).is_ok());
        assert!(Cli::try_parse_from(["jimmy", "app", "--voice-mode"]).is_ok());
        assert!(Cli::try_parse_from(["jimmy", "cli", "--dry-run", "hello"]).is_ok());
        assert!(Cli::try_parse_from(["jimmy", "chat", "--stale-hours", "6"]).is_ok());
    }
}
