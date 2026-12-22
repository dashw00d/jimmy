//! Local Plaud + 24/7 Plexa Voice Operator (`jimmy plaud`) and vault CLI (`jimmy notes`).
mod app_turns;

pub use app_turns::{AppHost, TextOnly};

use crate::{
    hotkey::{
        self, ControlAction, ControlServer, DEFAULT_MUTE_HOTKEY, DEFAULT_PTT_HOTKEY, Hotkey,
        HotkeyHandle,
    },
    hub::{Hub, HubCommand, StatusHandle as TrayHandle},
    keep_awake::KeepAwake,
    print_json,
    tray::{self, TrayActivity, TrayCommand, TrayState, TrayStatusFlags},
};
use anyhow::{Result, ensure};
use clap::{Args, Subcommand, ValueEnum};
use jimmy_plaud::{
    ACTION_AGENT_INSTRUCTIONS, ActionKind, ActionLog, ActionLogEntry, ActionStatus,
    ActionTaskResult, ActionWorkerHandle, AgyRouter, BackendKind, BackendRole, BackendSpec,
    ApprovalStore, AutoPilotOutcome, AutoPilotSwitch, CliPlexaClient, DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_INTERRUPT_POLL, DEFAULT_INTERRUPT_WAIT,
    DEFAULT_OPERATOR_MODEL, DEFAULT_STALE_HOURS, DEFAULT_UNRESOLVED_STALE_SECS,
    DEFAULT_WATCHDOG_WINDOW_HOURS, DetectedBackend, DetectedEnvironment, DualAgentOperator,
    MEETING_SUMMARIZER_INSTRUCTIONS, MeetingRecord, MeetingRecorder, MeetingVault, MicTap,
    MissingCliBackend, NoteRecord, NoteStatus, OperatorBackend, OperatorConfig, PlaudConfig,
    PendingPrompt, PlaudEngine, PlexaClient, PlexaEventKind, PlexaEventUpdate, PlexaEventWatcher, PlexaOperator,
    STANDALONE_ACTION_INSTRUCTIONS, STANDALONE_VOICE_INSTRUCTIONS, StreamCallbacks, TurnTrust, VoiceApproval,
    UnresolvedTracker, VOICE_AGENT_INSTRUCTIONS, Vault, WATCHDOG_SYSTEM_INSTRUCTIONS, WILL_TELL,
    WatchdogConfig, WatchdogDecisionKind, WatchdogSweepReport, build_operator_backend,
    extract_touched_sessions, guard, interrupt_and_send_with_retry, live_window_hours,
    looks_like_waiting_for_approval, run_watchdog_sweep, save_meeting_record,
    spawn_plexa_event_watcher, summarize_meeting_transcript, transcribe_meeting_tracks,
    verify_update,
};

/// Shared offline CPU speech-to-text callback used to transcribe dual-track
/// meeting recordings in the background without loading a second model.
pub type MeetingTranscriber = Arc<dyn Fn(&[i16]) -> Result<String> + Send + Sync>;
use jimmy_core::{Speaker, TurnInfo, TurnSource};
use jimmy_proto::{ClientEvent, Configure, EndReason, Mode, ServerEvent, Turn};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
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
    /// Relay/assistant CLI backend (`auto`, `agy`, `claude`, `codex`, `opencode`). Defaults to auto-detecting installed CLIs.
    #[arg(long, env = "JIMMY_BACKEND")]
    pub backend: Option<String>,
    /// Assistant model (defaults per backend: `sonnet` for Claude Code, `gemini-helium-low` for Agy, or CLI default).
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
    /// Do not tell your voice from others. Jimmy then answers anyone, and any TV, after a reply.
    #[arg(long, env = "JIMMY_NO_VOICE_MATCH")]
    pub no_voice_match: bool,
    /// Global hotkey to toggle microphone mute/unmute (e.g. "Ctrl+Alt+M", "Meta+Shift+M", or "none").
    #[arg(long, env = "JIMMY_MUTE_HOTKEY")]
    pub mute_hotkey: Option<String>,
    /// Global hold-to-talk hotkey (default: "Mouse3" / middle mouse button; e.g. "Mouse3", "Ctrl+Alt+N", or "none").
    #[arg(long, env = "JIMMY_PTT_HOTKEY")]
    pub ptt_hotkey: Option<String>,
    /// Comma-separated trailing stop phrases that end a turn immediately after ~1s (default: "over and out,send it", or "none").
    #[arg(long, env = "JIMMY_STOP_WORD", default_value = "over and out,send it")]
    pub stop_word: String,
    /// Disable automatic spoken summaries when Plexa agents finish or ask for input (enabled by default).
    #[arg(long)]
    pub no_auto_updates: bool,
    /// Disable Auto-Pilot mode (by default, Jimmy automatically approves routine permission prompts and keeps agents working, escalating only for destructive actions or real human judgment).
    #[arg(long, env = "JIMMY_NO_AUTO_PILOT")]
    pub no_auto_pilot: bool,
    /// Which sessions trigger automatic finish/needs-you updates (`all` or `touched`).
    #[arg(long, value_enum, default_value_t = UpdateScope::All)]
    pub auto_updates_scope: UpdateScope,
    /// Also announce child subagent finishes (off by default to keep swarms concise).
    #[arg(long)]
    pub include_subagents: bool,
    /// Hide idle sessions inactive longer than this many hours from each turn snapshot (0 = show all).
    #[arg(long, env = "JIMMY_STALE_HOURS", default_value_t = DEFAULT_STALE_HOURS)]
    pub stale_hours: u64,
    /// Optional model for Action Jimmy (background Plexa executor; defaults to `--router-model`).
    #[arg(long, env = "JIMMY_ACTION_MODEL")]
    pub action_model: Option<String>,
    /// Fall back to the legacy single-agent Plexa operator instead of the decoupled two-agent mode.
    #[arg(long)]
    pub single_agent: bool,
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
    /// Rotate the persistent `agy` operator process after this many turns to keep context fresh and latency snappy.
    #[arg(long, default_value_t = 12)]
    pub max_operator_turns: u32,
    /// Disable automatic background update checks against official GitHub Releases.
    #[arg(long, env = "JIMMY_NO_SELF_UPDATE")]
    pub no_self_update: bool,
    /// Automatically download, install, and restart on new releases when idle (defaults to true on Windows, false on Linux).
    #[arg(long, env = "JIMMY_AUTO_UPDATE", num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub auto_update: Option<bool>,
    /// Local port serving the companion app (`jimmy app`).
    #[arg(long, env = "JIMMY_APP_PORT", default_value_t = crate::app::DEFAULT_PORT)]
    pub app_port: u16,
    /// Don't serve the companion app.
    #[arg(long, env = "JIMMY_NO_APP")]
    pub no_app: bool,
}

impl PlaudArgs {
    /// Zero-config defaults used when Jimmy is launched with no subcommand
    /// (e.g. double-clicking `jimmy.exe` on Windows or running `jimmy`).
    pub fn default_zero_config() -> Self {
        Self {
            backend: std::env::var("JIMMY_BACKEND").ok(),
            router_model: std::env::var("JIMMY_ROUTER_MODEL").ok(),
            notes_dir: std::env::var("JIMMY_NOTES_DIR").ok().map(PathBuf::from),
            max_utterance_secs: 300,
            dry_run: false,
            no_tts: false,
            no_tray: false,
            keep_awake: std::env::var("JIMMY_KEEP_AWAKE")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
                .unwrap_or(false),
            no_aec: std::env::var("JIMMY_NO_AEC")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
                .unwrap_or(false),
            no_voice_match: std::env::var("JIMMY_NO_VOICE_MATCH")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
                .unwrap_or(false),
            mute_hotkey: std::env::var("JIMMY_MUTE_HOTKEY").ok(),
            ptt_hotkey: std::env::var("JIMMY_PTT_HOTKEY").ok(),
            stop_word: std::env::var("JIMMY_STOP_WORD")
                .unwrap_or_else(|_| "over and out,send it".into()),
            no_auto_updates: false,
            no_auto_pilot: std::env::var("JIMMY_NO_AUTO_PILOT")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
                .unwrap_or(false),
            auto_updates_scope: UpdateScope::All,
            include_subagents: false,
            stale_hours: std::env::var("JIMMY_STALE_HOURS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_STALE_HOURS),
            action_model: std::env::var("JIMMY_ACTION_MODEL").ok(),
            single_agent: false,
            strict_router: false,
            confidence: DEFAULT_CONFIDENCE_THRESHOLD,
            hotword_refresh_secs: 60,
            instructions_file: std::env::var("JIMMY_OPERATOR_INSTRUCTIONS")
                .ok()
                .map(PathBuf::from),
            max_operator_turns: 12,
            no_self_update: std::env::var("JIMMY_NO_SELF_UPDATE")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
                .unwrap_or(false),
            auto_update: std::env::var("JIMMY_AUTO_UPDATE")
                .ok()
                .and_then(|v| v.parse().ok()),
            app_port: crate::app::port_from_env(),
            no_app: std::env::var("JIMMY_NO_APP")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
                .unwrap_or(false),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SavedAssistantPrefs {
    #[serde(default)]
    pub backend: Option<BackendKind>,
    #[serde(default)]
    pub model: Option<String>,
}

fn assistant_prefs_path() -> Option<PathBuf> {
    directories::ProjectDirs::from("", "", "jimmy").map(|d| d.config_dir().join("assistant.toml"))
}

pub fn load_assistant_prefs() -> SavedAssistantPrefs {
    let Some(path) = assistant_prefs_path() else {
        return SavedAssistantPrefs::default();
    };
    fs::read_to_string(path)
        .ok()
        .and_then(|s| toml::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_assistant_prefs(backend: Option<BackendKind>, model: Option<String>) {
    let Some(path) = assistant_prefs_path() else {
        return;
    };
    let prefs = SavedAssistantPrefs { backend, model };
    let Ok(encoded) = toml::to_string_pretty(&prefs) else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("toml.tmp");
    if fs::write(&tmp, encoded).is_ok() {
        let _ = fs::rename(&tmp, &path);
    }
}

#[derive(Args, Debug, Clone)]
pub struct WatchdogArgs {
    /// Run the watchdog sweep directly in this process instead of signaling the running `jimmy-plaud` daemon.
    #[arg(long)]
    pub standalone: bool,
    /// Require the running `jimmy-plaud` daemon (do not fall back to standalone mode if the socket is unavailable).
    #[arg(long, conflicts_with = "standalone")]
    pub daemon_only: bool,
    /// Preview which sessions would be evaluated/poked without sending anything to Plexa or updating watchdog state.
    #[arg(long)]
    pub dry_run: bool,
    /// Ignore the per-session same-turn cache and min-idle grace window (useful for manual verification).
    #[arg(long)]
    pub force: bool,
    /// Only inspect sessions active within this many hours (default: 4).
    #[arg(long, default_value_t = DEFAULT_WATCHDOG_WINDOW_HOURS)]
    pub window_hours: u64,
    /// Maximum number of candidate sessions to inspect in one sweep.
    #[arg(long, default_value_t = 4)]
    pub max_sessions: usize,
    /// Relay/assistant CLI backend for standalone sweeps (`auto`, `agy`, `claude`, `codex`, `opencode`).
    #[arg(long, env = "JIMMY_BACKEND")]
    pub backend: Option<String>,
    /// Assistant model for standalone sweeps.
    #[arg(long, env = "JIMMY_ROUTER_MODEL")]
    pub router_model: Option<String>,
    /// Override the local Plaud notes directory (stores `watchdog-state.json`, `action-log.jsonl`, `unresolved.json`).
    #[arg(long, env = "JIMMY_NOTES_DIR")]
    pub notes_dir: Option<PathBuf>,
}

pub fn run_watchdog_cli(
    args: WatchdogArgs,
    config_notes_dir: Option<PathBuf>,
    config_router_model: Option<String>,
    json: bool,
) -> Result<()> {
    // Primary path: poke the live `jimmy-plaud` daemon over its Unix control socket
    // so it shares Auto-Pilot state, warm LLM process, and voice/meeting coordination.
    if !args.standalone && !args.dry_run && !args.force {
        match hotkey::send_control("watchdog") {
            Ok(status) => {
                if json {
                    print_json(&serde_json::json!({
                        "mode": "daemon",
                        "status": status,
                    }))?;
                } else {
                    println!("jimmy watchdog: {status} (via running jimmy-plaud daemon)");
                }
                return Ok(());
            }
            Err(err) if args.daemon_only => return Err(err),
            Err(_) => {
                if !json {
                    eprintln!(
                        "jimmy watchdog: daemon socket unavailable — running standalone Auto-Pilot sweep..."
                    );
                }
            }
        }
    }

    let vault = resolve_vault(args.notes_dir, config_notes_dir)?;
    let action_log = ActionLog::for_vault(vault.root());
    let unresolved = UnresolvedTracker::for_vault(vault.root());
    let detected = DetectedEnvironment::probe();
    if !detected.has_plexa() {
        if json {
            print_json(&serde_json::json!({
                "mode": "standalone",
                "skipped": true,
                "reason": "Plexa CLI not found",
            }))?;
        } else {
            println!("jimmy watchdog: Plexa CLI not detected; nothing to sweep.");
        }
        return Ok(());
    }
    let plexa_bin = detected
        .plexa_bin
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "plexa".into());
    let saved = load_assistant_prefs();
    let explicit_backend = args
        .backend
        .as_deref()
        .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"))
        .map(|raw| {
            BackendKind::parse(raw).ok_or_else(|| {
                anyhow::anyhow!(
                    "Unknown --backend \"{raw}\" (expected: auto, agy, claude, codex, or opencode)"
                )
            })
        })
        .transpose()?;
    let chosen = detected.choose_backend(explicit_backend.or(saved.backend));
    let explicit_model = args
        .router_model
        .or(config_router_model)
        .filter(|s| !s.trim().is_empty());
    let saved_model = if chosen.as_ref().map(|b| b.kind) == saved.backend {
        saved.model.filter(|s| !s.trim().is_empty())
    } else {
        None
    };
    let model = explicit_model
        .or(saved_model)
        .unwrap_or_else(|| {
            chosen
                .as_ref()
                .map(|b| b.kind.default_model().to_owned())
                .unwrap_or_else(|| DEFAULT_OPERATOR_MODEL.to_owned())
        });
    let mut backend: Box<dyn OperatorBackend> = match chosen {
        Some(det) => build_operator_backend(BackendSpec {
            kind: det.kind,
            program: det.program,
            model,
            notes_dir: vault.root().to_path_buf(),
            cwd_name: ".watchdog-cwd".into(),
            system_instructions: WATCHDOG_SYSTEM_INSTRUCTIONS.to_owned(),
            custom_instructions_file: None,
            max_turns: 8,
            timeout: Duration::from_secs(60),
            role: BackendRole::Voice,
        }),
        None => Box::new(MissingCliBackend::new(
            "No AI CLI detected (install Claude Code, Codex, OpenCode, or Agy).",
        )),
    };
    let cfg = WatchdogConfig {
        window_hours: args.window_hours.max(1),
        max_candidates_per_sweep: args.max_sessions.max(1),
        dry_run: args.dry_run,
        force: args.force,
        ..WatchdogConfig::default()
    };
    let plexa = CliPlexaClient::new(plexa_bin);
    let cancel = AtomicBool::new(false);
    let report = run_watchdog_sweep(
        &plexa,
        &mut *backend,
        vault.root(),
        &action_log,
        &unresolved,
        &cfg,
        &cancel,
    )?;
    if json {
        print_json(&serde_json::json!({
            "mode": "standalone",
            "report": report,
        }))?;
    } else {
        println!("{}", report.summary_line());
        for o in &report.outcomes {
            let tag = if o.safety_blocked {
                " [SAFETY-BLOCKED]"
            } else if o.executed {
                " [EXECUTED]"
            } else if report.dry_run {
                " [DRY-RUN]"
            } else {
                ""
            };
            println!(
                "  - #{} {} — \"{}\" [{}] => {:?}{tag}: {}",
                o.session_number, o.project, o.title, o.status, o.decision, o.reason
            );
        }
    }
    Ok(())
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
    /// Inspect Jimmy's persistent action/instruction log (sent, answered, cancelled, failed, delivered).
    Log {
        /// Filter by status (`sent`, `answered`, `pending`, `cancelled`, `failed`, `delivered`, `interrupted`, `dry_run`).
        #[arg(long)]
        status: Option<ActionStatusArg>,
        /// Filter by entry kind (`user_request` or `proactive_update`).
        #[arg(long)]
        kind: Option<ActionKindArg>,
        /// Maximum number of log entries to show (newest first, 0 = all).
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
    /// View or dismiss unresolved AI agent items waiting for your go-ahead.
    Unresolved {
        /// Include already acted-on and dismissed items.
        #[arg(long)]
        all: bool,
        /// Dismiss a specific session number so Jimmy stops reminding you about it.
        #[arg(long)]
        dismiss: Option<u32>,
        /// Dismiss all currently open unresolved items.
        #[arg(long)]
        clear: bool,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
    /// Show what waits for your approval, and approve or deny it.
    Approvals {
        /// Run this held action now.
        #[arg(long, value_name = "ID", conflicts_with = "deny")]
        approve: Option<String>,
        /// Drop this held action.
        #[arg(long, value_name = "ID")]
        deny: Option<String>,
        /// Include what was already decided or expired.
        #[arg(long)]
        all: bool,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
    /// Run a command for Action Jimmy, or hold it for approval.
    #[command(hide = true)]
    Guard {
        #[arg(last = true, required = true)]
        argv: Vec<String>,
    },
    /// Answer an AI CLI's pre-tool hook, read from standard input.
    #[command(hide = true)]
    GuardHook,
    /// List or view recorded dual-track meetings (mic + system audio transcripts & summaries).
    Meetings {
        /// Show the full Markdown note for a meeting ID, prefix, or "last".
        #[arg(long)]
        show: Option<String>,
        /// Maximum number of meetings to list (newest first, 0 = all).
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ActionStatusArg {
    Pending,
    Queued,
    Running,
    AwaitingApproval,
    Sent,
    Answered,
    Delivered,
    Interrupted,
    Cancelled,
    Failed,
    DryRun,
    Skipped,
}

impl From<ActionStatusArg> for ActionStatus {
    fn from(v: ActionStatusArg) -> Self {
        match v {
            ActionStatusArg::Pending => Self::Pending,
            ActionStatusArg::Queued => Self::Queued,
            ActionStatusArg::Running => Self::Running,
            ActionStatusArg::AwaitingApproval => Self::AwaitingApproval,
            ActionStatusArg::Sent => Self::Sent,
            ActionStatusArg::Answered => Self::Answered,
            ActionStatusArg::Delivered => Self::Delivered,
            ActionStatusArg::Interrupted => Self::Interrupted,
            ActionStatusArg::Cancelled => Self::Cancelled,
            ActionStatusArg::Failed => Self::Failed,
            ActionStatusArg::DryRun => Self::DryRun,
            ActionStatusArg::Skipped => Self::Skipped,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ActionKindArg {
    UserRequest,
    ProactiveUpdate,
}

impl From<ActionKindArg> for ActionKind {
    fn from(v: ActionKindArg) -> Self {
        match v {
            ActionKindArg::UserRequest => Self::UserRequest,
            ActionKindArg::ProactiveUpdate => Self::ProactiveUpdate,
        }
    }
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

pub struct DualAgentInit {
    pub vault: Vault,
    pub config: OperatorConfig,
    pub env: DetectedEnvironment,
    pub backend: Option<DetectedBackend>,
    pub voice_model: String,
    pub action_model: String,
    pub instructions_file: Option<PathBuf>,
}

pub struct ActiveDualAgent {
    pub op: DualAgentOperator<CliPlexaClient, Box<dyn OperatorBackend>>,
    pub env: DetectedEnvironment,
    pub backend_kind: Option<BackendKind>,
    pub instructions_file: Option<PathBuf>,
    pub config: OperatorConfig,
}

pub enum PlaudBrain {
    DualAgentInit(Box<DualAgentInit>),
    DualAgent(Box<ActiveDualAgent>),
    Operator {
        op: Box<PlexaOperator<CliPlexaClient, Box<dyn OperatorBackend>>>,
        backend_kind: Option<BackendKind>,
        available_backends: Vec<BackendKind>,
        plexa_enabled: bool,
    },
    StrictRouter(Box<PlaudEngine<CliPlexaClient, AgyRouter>>),
}

fn build_dual_backends(
    detected: Option<&DetectedBackend>,
    voice_model: &str,
    action_model: &str,
    vault_root: &Path,
    config: &OperatorConfig,
    instructions_file: Option<&PathBuf>,
) -> (Box<dyn OperatorBackend>, Box<dyn OperatorBackend>) {
    let (voice_sys, action_sys) = if config.plexa_enabled {
        (VOICE_AGENT_INSTRUCTIONS, ACTION_AGENT_INSTRUCTIONS)
    } else {
        (
            STANDALONE_VOICE_INSTRUCTIONS,
            STANDALONE_ACTION_INSTRUCTIONS,
        )
    };
    let Some(det) = detected else {
        let msg = "I didn't find Claude Code, Codex, OpenCode, or Agy installed yet. Install one of them and restart me to get started.";
        return (
            Box::new(MissingCliBackend::new(msg)),
            Box::new(MissingCliBackend::new(msg)),
        );
    };
    let voice_backend = build_operator_backend(BackendSpec {
        kind: det.kind,
        program: det.program.clone(),
        model: voice_model.to_owned(),
        notes_dir: vault_root.to_path_buf(),
        cwd_name: ".voice-cwd".into(),
        system_instructions: voice_sys.to_owned(),
        custom_instructions_file: instructions_file.cloned(),
        max_turns: config.max_turns_per_process,
        timeout: config.turn_timeout,
        role: BackendRole::Voice,
    });
    let action_backend = build_operator_backend(BackendSpec {
        kind: det.kind,
        program: det.program.clone(),
        model: action_model.to_owned(),
        notes_dir: vault_root.to_path_buf(),
        cwd_name: ".action-cwd".into(),
        system_instructions: action_sys.to_owned(),
        custom_instructions_file: instructions_file.cloned(),
        max_turns: config.max_turns_per_process,
        timeout: config.turn_timeout,
        role: BackendRole::Action,
    });
    (voice_backend, action_backend)
}

impl PlaudBrain {
    fn activate(self, tx: mpsc::Sender<PlaudMsg>) -> Self {
        match self {
            Self::DualAgentInit(init) => {
                let DualAgentInit {
                    vault,
                    config,
                    env,
                    backend,
                    voice_model,
                    action_model,
                    instructions_file,
                } = *init;
                let action_log = ActionLog::for_vault(vault.root());
                let (voice_backend, action_backend) = build_dual_backends(
                    backend.as_ref(),
                    &voice_model,
                    &action_model,
                    vault.root(),
                    &config,
                    instructions_file.as_ref(),
                );
                let mut action_cfg = config.clone();
                action_cfg.model = action_model;
                let plexa_client = CliPlexaClient::new(config.plexa_bin.clone());
                let worker = ActionWorkerHandle::spawn(
                    vault.clone(),
                    action_log,
                    plexa_client.clone(),
                    action_backend,
                    action_cfg,
                    move |result| {
                        let _ = tx.send(PlaudMsg::ActionTaskResult(Box::new(result)));
                    },
                );
                let op = DualAgentOperator::new(
                    vault,
                    plexa_client,
                    voice_backend,
                    worker,
                    config.clone(),
                );
                Self::DualAgent(Box::new(ActiveDualAgent {
                    op,
                    env,
                    backend_kind: backend.map(|b| b.kind),
                    instructions_file,
                    config,
                }))
            }
            other => other,
        }
    }

    fn model_name(&self) -> &str {
        match self {
            Self::DualAgentInit(init) => &init.voice_model,
            Self::DualAgent(dual) => dual.op.model_name(),
            Self::Operator { op, .. } => op.model_name(),
            Self::StrictRouter(eng) => eng.router_model(),
        }
    }

    fn backend_kind(&self) -> Option<BackendKind> {
        match self {
            Self::DualAgentInit(init) => init.backend.as_ref().map(|b| b.kind),
            Self::DualAgent(dual) => dual.backend_kind,
            Self::Operator { backend_kind, .. } => *backend_kind,
            Self::StrictRouter(_) => Some(BackendKind::Agy),
        }
    }

    fn available_backends(&self) -> Vec<BackendKind> {
        match self {
            Self::DualAgentInit(init) => init.env.backends.iter().map(|b| b.kind).collect(),
            Self::DualAgent(dual) => dual.env.backends.iter().map(|b| b.kind).collect(),
            Self::Operator {
                available_backends, ..
            } => available_backends.clone(),
            Self::StrictRouter(_) => vec![BackendKind::Agy],
        }
    }

    fn is_plexa_enabled(&self) -> bool {
        match self {
            Self::DualAgentInit(init) => init.config.plexa_enabled,
            Self::DualAgent(dual) => dual.op.is_plexa_enabled(),
            Self::Operator { plexa_enabled, .. } => *plexa_enabled,
            Self::StrictRouter(_) => true,
        }
    }

    fn plexa_bin(&self) -> String {
        match self {
            Self::DualAgentInit(init) => init.config.plexa_bin.clone(),
            Self::DualAgent(dual) => dual.config.plexa_bin.clone(),
            _ => std::env::var("JIMMY_PLEXA_BIN").unwrap_or_else(|_| "plexa".into()),
        }
    }

    fn mode_label(&self) -> String {
        let backend_name = self
            .backend_kind()
            .map(BackendKind::display_name)
            .unwrap_or("No AI CLI detected");
        match self {
            Self::DualAgentInit(_) | Self::DualAgent(_) => {
                if self.is_plexa_enabled() {
                    format!("Dual-agent · {backend_name} + Plexa")
                } else {
                    format!("Standalone Assistant · {backend_name}")
                }
            }
            Self::Operator { .. } => format!("Operator · {backend_name}"),
            Self::StrictRouter(_) => "strict router".into(),
        }
    }

    fn first_run_greeting(&self, wake_phrase: &str) -> String {
        match self.backend_kind() {
            Some(kind) => {
                let model_spoken = kind.spoken_model_label(self.model_name());
                if self.is_plexa_enabled() {
                    format!(
                        "Hey, I'm Jimmy. I'm connected to Plexa using {} on {}. Say {wake_phrase} anytime.",
                        kind.spoken_name(),
                        model_spoken
                    )
                } else {
                    format!(
                        "Hey, I'm Jimmy. I found {} and set it to {}. Say {wake_phrase} anytime.",
                        kind.spoken_name(),
                        model_spoken
                    )
                }
            }
            None => "Hey, I'm Jimmy. I didn't find Claude Code, Codex, OpenCode, or Agy installed yet. Install one of them and restart me to get started.".into(),
        }
    }

    fn vault(&self) -> &Vault {
        match self {
            Self::DualAgentInit(init) => &init.vault,
            Self::DualAgent(dual) => dual.op.vault(),
            Self::Operator { op, .. } => op.vault(),
            Self::StrictRouter(eng) => eng.vault(),
        }
    }

    fn pending_task_count(&self) -> usize {
        match self {
            Self::DualAgent(dual) => dual.op.queue_snapshot().pending_count(),
            _ => 0,
        }
    }

    fn refresh_hotwords(&self) -> Result<(usize, Vec<String>)> {
        match self {
            Self::DualAgentInit(_) => Ok((0, Vec::new())),
            Self::DualAgent(dual) => dual.op.refresh_hotwords(),
            Self::Operator { op, .. } => op.refresh_hotwords(),
            Self::StrictRouter(eng) => eng.refresh_hotwords(),
        }
    }

    fn warm_up(&mut self) -> Result<()> {
        match self {
            Self::DualAgent(dual) => dual.op.warm_up(),
            Self::Operator { op, .. } => op.warm_up(),
            Self::DualAgentInit(_) | Self::StrictRouter(_) => Ok(()),
        }
    }

    fn set_backend(&mut self, kind: BackendKind) -> Option<String> {
        let Self::DualAgent(dual) = self else {
            return None;
        };
        let fresh_env = DetectedEnvironment::probe();
        let found = fresh_env
            .find_backend(kind)
            .cloned()
            .or_else(|| dual.env.find_backend(kind).cloned())?;
        let next_model = kind.default_model().to_owned();
        let (voice_b, action_b) = build_dual_backends(
            Some(&found),
            &next_model,
            &next_model,
            dual.op.vault().root(),
            &dual.config,
            dual.instructions_file.as_ref(),
        );
        dual.env = fresh_env;
        dual.backend_kind = Some(kind);
        dual.config.model = next_model.clone();
        dual.op
            .swap_voice_and_action(voice_b, action_b, next_model.clone());
        let _ = dual.op.warm_up();
        Some(if next_model.is_empty() {
            "default".into()
        } else {
            next_model
        })
    }

    fn set_model(&mut self, model: String) {
        match self {
            Self::DualAgent(dual) => {
                dual.config.model = model.clone();
                dual.op.set_model(model);
            }
            Self::Operator { op, .. } => op.set_model(model),
            _ => {}
        }
    }

    fn set_stale_hours(&mut self, hours: u64) {
        match self {
            Self::DualAgent(dual) => dual.op.set_stale_hours(hours),
            Self::Operator { op, .. } => op.set_stale_hours(hours),
            _ => {}
        }
    }

    fn set_auto_pilot(&mut self, enabled: bool) {
        if let Self::DualAgent(dual) = self {
            dual.config.auto_pilot = enabled;
            dual.op.set_auto_pilot(enabled);
        }
    }

    fn reset_context(&mut self) {
        match self {
            Self::DualAgent(dual) => dual.op.reset_context(),
            Self::Operator { op, .. } => op.reset_context(),
            _ => {}
        }
    }

    fn run_watchdog_sweep(
        &mut self,
        cfg: &WatchdogConfig,
        cancel: &AtomicBool,
    ) -> Result<WatchdogSweepReport> {
        match self {
            Self::DualAgent(dual) => dual.op.run_watchdog_sweep(cfg, cancel),
            _ => Ok(WatchdogSweepReport {
                dry_run: cfg.dry_run,
                ..WatchdogSweepReport::default()
            }),
        }
    }

    fn build_meeting_summarizer(&self) -> Option<Box<dyn OperatorBackend>> {
        let vault_root = self.vault().root().to_path_buf();
        let (detected, model, instructions_file) = match self {
            Self::DualAgent(dual) => {
                let det = dual
                    .backend_kind
                    .and_then(|k| dual.env.find_backend(k).cloned())
                    .or_else(|| dual.env.choose_backend(None));
                (
                    det,
                    dual.config.model.clone(),
                    dual.instructions_file.clone(),
                )
            }
            Self::DualAgentInit(init) => (
                init.backend.clone(),
                init.voice_model.clone(),
                init.instructions_file.clone(),
            ),
            _ => {
                let env = DetectedEnvironment::probe();
                let det = env.choose_backend(self.backend_kind());
                (det, self.model_name().to_owned(), None)
            }
        };
        let det = detected?;
        Some(build_operator_backend(BackendSpec {
            kind: det.kind,
            program: det.program,
            model,
            notes_dir: vault_root,
            cwd_name: ".meeting-cwd".into(),
            system_instructions: MEETING_SUMMARIZER_INSTRUCTIONS.to_owned(),
            custom_instructions_file: instructions_file,
            max_turns: 4,
            timeout: Duration::from_secs(120),
            role: BackendRole::Voice,
        }))
    }
}

pub struct PlaudStarter {
    pub brain: PlaudBrain,
    pub wake_phrase: String,
    pub wake_reply: bool,
    pub endpoint_ms: u32,
    pub followup_ms: u32,
    pub no_tts: bool,
    pub cue_enabled: Arc<AtomicBool>,
    pub tray_enabled: bool,
    pub keep_awake: bool,
    pub aec_enabled: Arc<AtomicBool>,
    pub mute_hotkey: Option<String>,
    pub ptt_hotkey: Option<String>,
    pub json: bool,
    pub dry_run: bool,
    pub auto_updates: bool,
    pub auto_pilot: bool,
    pub update_scope: UpdateScope,
    pub include_subagents: bool,
    pub stale_hours: u64,
    pub instructions_path: Option<PathBuf>,
    pub hotword_refresh_secs: u64,
    pub no_self_update: bool,
    pub auto_install_updates: bool,
    pub mic_muted: Arc<AtomicBool>,
    pub stop: Arc<AtomicBool>,
    pub mic_tap: Arc<MicTap>,
    pub meeting_transcriber: Option<MeetingTranscriber>,
    pub voice_match: Option<crate::voice::Ready>,
    pub app: AppHost,
}

impl PlaudStarter {
    pub fn start(mut self, mode: Mode, send: impl Fn(ClientEvent) + Send + 'static) -> PlaudLink {
        let (tx, rx) = mpsc::channel();
        let app = std::mem::take(&mut self.app);
        let text_only = app.is_text_only();
        let app = app.claim();
        let hub = Hub::open(self.brain.vault().root());
        self.brain = self.brain.activate(tx.clone());
        let active_cancel: ActiveCancelSlot = Arc::new(Mutex::new(None));
        let stop_watcher = Arc::new(AtomicBool::new(false));
        // Only spawn the Plexa watcher when Plexa is actually installed on this machine.
        let watcher = if self.brain.is_plexa_enabled() {
            let alert_tx = tx.clone();
            let plexa_bin = self.brain.plexa_bin();
            Some(spawn_plexa_event_watcher(
                plexa_bin,
                true,
                true,
                self.include_subagents,
                stop_watcher.clone(),
                move |update| {
                    let _ = alert_tx.send(PlaudMsg::PlexaUpdate(update));
                },
            ))
        } else {
            None
        };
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
                        if let Some(note) = &handle.ptt_note {
                            eprintln!("jimmy: push-to-talk hotkey active (Hold {p}, {note})");
                        } else {
                            eprintln!("jimmy: push-to-talk hotkey active (Hold {p})");
                        }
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
        let control_server: Option<ControlServer> = if text_only {
            None
        } else {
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
            }
        };
        let state = TrayState {
            activity: TrayActivity::Listening,
            flags: TrayStatusFlags::default(),
            mic_muted: self.mic_muted.load(Ordering::Acquire),
            updates_muted: !self.auto_updates,
            auto_pilot: self.auto_pilot,
            tts_muted: self.no_tts,
            cue_enabled: self.cue_enabled.load(Ordering::Acquire),
            keep_awake: self.keep_awake,
            aec_enabled: self.aec_enabled.load(Ordering::Acquire),
            aec_available: jimmy_audio::pipewire_aec_available(),
            wake_reply: self.wake_reply,
            dry_run: self.dry_run,
            plexa_enabled: self.brain.is_plexa_enabled(),
            backend: self.brain.backend_kind(),
            available_backends: self.brain.available_backends(),
            update_scope: self.update_scope,
            model: self.brain.model_name().to_owned(),
            stale_hours: self.stale_hours,
            wake_phrase: self.wake_phrase.clone(),
            mute_hotkey: active_mute_hotkey,
            ptt_hotkey: active_ptt_hotkey,
            mode,
            endpoint_ms: self.endpoint_ms,
            queued_updates: 0,
            queued_tasks: 0,
            unresolved_count: UnresolvedTracker::for_vault(self.brain.vault().root()).open_count(),
            sessions_count: 0,
            last_summary: None,
            available_update: None,
            notes_dir: self.brain.vault().root().to_path_buf(),
            instructions_path: self.instructions_path.clone(),
        };
        let (tray_tx, tray_rx) = mpsc::channel();
        let icon = if self.tray_enabled {
            tray::spawn(
                state.clone(),
                tray_tx,
                self.mic_muted.clone(),
                self.stop.clone(),
            )
            .inspect_err(|err| {
                if !self.json {
                    eprintln!("jimmy: system tray unavailable ({err:#}); continuing headless.");
                }
            })
            .ok()
        } else {
            None
        };
        let (tray, status) = TrayHandle::new(state, hub.clone(), !text_only).with_tray(icon);
        app_turns::connect(
            &hub,
            &status,
            tx.clone(),
            active_cancel.clone(),
            self.mic_muted.clone(),
        );
        let fwd_tx = tx.clone();
        thread::spawn(move || {
            while let Ok(cmd) = tray_rx.recv() {
                status.apply(&cmd);
                if fwd_tx.send(PlaudMsg::Tray(cmd)).is_err() {
                    break;
                }
            }
        });
        let app = app_turns::serve(app, hub.clone(), &self.brain, self.dry_run);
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
            app_turns::enter(hub);
            run_worker(self, mode, send, rx, worker_tx, worker_cancel, Some(tray));
        });
        PlaudLink {
            tx,
            active_cancel,
            stop_watcher,
            watcher,
            _hotkey: hotkey_handle,
            _control: control_server,
            _app: app,
            thread: Some(thread),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CancelKind {
    /// Executing a user's spoken instruction — never cancelled by stray speech,
    /// only by explicit mute/shutdown so requests never silently vanish.
    UserTurn,
    /// Summarizing a background Plexa update — cancelled immediately when the
    /// user starts speaking so the update re-queues behind the user.
    ProactiveUpdate,
}

type ActiveCancelSlot = Arc<Mutex<Option<(CancelKind, Arc<AtomicBool>)>>>;

fn trigger_cancel(slot: &ActiveCancelSlot, proactive_only: bool) {
    if let Some((kind, flag)) = slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        && (!proactive_only || *kind == CancelKind::ProactiveUpdate)
    {
        flag.store(true, Ordering::Release);
    }
}

pub struct PlaudLink {
    tx: mpsc::Sender<PlaudMsg>,
    active_cancel: ActiveCancelSlot,
    stop_watcher: Arc<AtomicBool>,
    watcher: Option<PlexaEventWatcher>,
    _hotkey: Option<HotkeyHandle>,
    _control: Option<ControlServer>,
    _app: app_turns::Serving,
    thread: Option<thread::JoinHandle<()>>,
}

enum PlaudMsg {
    Event {
        event: ServerEvent,
        audio: Option<Vec<i16>>,
        /// Who spoke a final transcript, and what made Jimmy listen.
        info: Option<TurnInfo>,
    },
    MicStateChanged {
        hearing: bool,
        turn_open: bool,
    },
    ActionTaskResult(Box<ActionTaskResult>),
    MeetingReady(Result<Box<MeetingRecord>, String>),
    InstantNotice {
        summary: String,
        topic: Option<String>,
        session: Option<u32>,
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
    /// Typed in the companion app or the terminal chat.
    App(HubCommand),
    Stop,
}

impl PlaudLink {
    pub fn event(&self, event: &ServerEvent, audio: Option<Vec<i16>>, info: Option<TurnInfo>) {
        if matches!(event, ServerEvent::SpeechStart { .. }) {
            // Only interrupt background proactive-update summarization on user
            // speech; never kill an in-flight user instruction before it sends.
            trigger_cancel(&self.active_cancel, true);
        }
        let _ = self.tx.send(PlaudMsg::Event {
            event: event.clone(),
            audio,
            info,
        });
    }

    pub fn mic_state_changed(&self, hearing: bool, turn_open: bool) {
        let _ = self
            .tx
            .send(PlaudMsg::MicStateChanged { hearing, turn_open });
    }
}

impl Drop for PlaudLink {
    fn drop(&mut self) {
        self.stop_watcher.store(true, Ordering::Release);
        trigger_cancel(&self.active_cancel, false);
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
/// If `jimmy_speaking` was queued but `ServerEvent::SpeakStart` never arrived
/// (e.g. `jimmy-core` silently rejected a stale `Some(turn)` on a race), auto-
/// recover after 8s so proactive updates and watchdog sweeps can NEVER freeze.
const MAX_UNSTARTED_SPEAK_SECS: u64 = 8;
/// Hard ceiling for any single TTS utterance missing `SpeakEnd`.
const MAX_SPEAKING_SECS: u64 = 120;
/// Hard ceiling for `user_speaking` missing `SpeechEnd`/`Final`.
const MAX_USER_SPEAKING_SECS: u64 = 320;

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
    user_speaking_since: Option<Instant>,
    jimmy_speaking: bool,
    speak_started: bool,
    speaking_since: Option<Instant>,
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

    fn speaking_deadline(&self) -> Option<Instant> {
        if !self.jimmy_speaking {
            return None;
        }
        let secs = if self.speak_started {
            MAX_SPEAKING_SECS
        } else {
            MAX_UNSTARTED_SPEAK_SECS
        };
        self.speaking_since
            .map(|since| since + Duration::from_secs(secs))
    }

    fn user_speaking_deadline(&self) -> Option<Instant> {
        if !self.user_speaking {
            return None;
        }
        self.user_speaking_since
            .map(|since| since + Duration::from_secs(MAX_USER_SPEAKING_SECS))
    }

    fn next_deadline(&self, now: Instant) -> Option<Instant> {
        [
            self.awaiting_final_until,
            self.followup_until,
            self.hold_until,
            self.speaking_deadline(),
            self.user_speaking_deadline(),
        ]
        .into_iter()
        .flatten()
        .filter(|&t| t > now)
        .min()
    }

    /// Expires elapsed timers and recovers any wedged speaking/listening latch.
    /// Returns `(followup_expired, recovered_stuck_speaking)`.
    fn expire(&mut self, now: Instant) -> (bool, bool) {
        let mut recovered_speaking = false;
        if self.jimmy_speaking {
            let since = *self.speaking_since.get_or_insert(now);
            let limit = if self.speak_started {
                MAX_SPEAKING_SECS
            } else {
                MAX_UNSTARTED_SPEAK_SECS
            };
            if now.saturating_duration_since(since) >= Duration::from_secs(limit) {
                self.jimmy_speaking = false;
                self.speak_started = false;
                self.speaking_since = None;
                recovered_speaking = true;
            }
        } else {
            self.speaking_since = None;
            self.speak_started = false;
        }
        if self.user_speaking {
            let since = *self.user_speaking_since.get_or_insert(now);
            if now.saturating_duration_since(since) >= Duration::from_secs(MAX_USER_SPEAKING_SECS) {
                self.user_speaking = false;
                self.user_speaking_since = None;
            }
        } else {
            self.user_speaking_since = None;
        }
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
        (followup_expired, recovered_speaking)
    }

    fn mark_speak_queued(&mut self, now: Instant) {
        self.jimmy_speaking = true;
        self.speak_started = false;
        self.speaking_since = Some(now);
    }

    fn on_user_start(&mut self) {
        self.user_speaking = true;
        self.user_speaking_since = Some(Instant::now());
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
        self.user_speaking_since = None;
        self.awaiting_final_until = Some(now + Duration::from_secs(AWAITING_FINAL_SECS));
    }

    fn on_empty_or_filler_final(&mut self, now: Instant) {
        self.user_speaking = false;
        self.user_speaking_since = None;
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
        self.user_speaking_since = None;
        self.awaiting_final_until = None;
        if self.kind != Some(ExchangeKind::Ongoing) {
            self.kind = Some(ExchangeKind::BareWake);
        }
    }

    fn on_repeat_last(&mut self) {
        self.user_speaking = false;
        self.user_speaking_since = None;
        self.awaiting_final_until = None;
        if self.kind != Some(ExchangeKind::Ongoing) {
            self.kind = Some(ExchangeKind::Completed);
        }
    }

    fn on_user_turn_complete(&mut self, exchange_complete: bool) {
        self.user_speaking = false;
        self.user_speaking_since = None;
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
        self.user_speaking_since = None;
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
        self.speak_started = true;
        self.speaking_since = Some(Instant::now());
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
        self.speak_started = false;
        self.speaking_since = None;
        self.awaiting_final_until = None;
        if mic_muted {
            self.reset_idle();
            return false;
        }
        if reason != EndReason::Done {
            self.followup_until = None;
            return false;
        }
        // Nothing listens after an announcement until the user says a name.
        let open_followup = mode == Mode::Wake
            && followup_ms > 0
            && self.kind != Some(ExchangeKind::ProactiveUpdate);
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
                self.hold_until = (!open_followup).then(|| now + ANNOUNCEMENT_GAP);
            }
        }
        open_followup
    }

    fn on_stt_error(&mut self) {
        self.user_speaking = false;
        self.user_speaking_since = None;
        self.awaiting_final_until = None;
        if !self.had_user_turn && !self.jimmy_speaking {
            self.kind = None;
        }
    }

    fn reset_idle(&mut self) {
        self.user_speaking = false;
        self.user_speaking_since = None;
        self.jimmy_speaking = false;
        self.speak_started = false;
        self.speaking_since = None;
        self.awaiting_final_until = None;
        self.followup_until = None;
        self.hold_until = None;
        self.kind = None;
        self.had_user_turn = false;
        self.quick_wrap = false;
    }
}

/// Tracks exact spoken-word playback position for any TTS utterance so an
/// interruption can resume right where Jimmy left off (snapped cleanly to a
/// sentence/clause boundary) with zero LLM re-summarization cost.
#[derive(Debug, Clone)]
struct SpokenProgress {
    /// Complete original spoken text (preserved for logging and "repeat").
    full_text: String,
    /// Optional short topic label (e.g. "Oathproof session 82") for resume intro.
    topic: Option<String>,
    /// Word index in `full_text` already confirmed spoken before interruption.
    spoken_words: usize,
    /// Number of intro prefix words prepended on the currently active attempt.
    current_intro_words: usize,
    /// Timestamp when `ServerEvent::SpeakStart` began actual playback.
    started_at: Option<Instant>,
    /// True once interrupted at least once.
    was_interrupted: bool,
    /// True only once `ServerEvent::SpeakEnd { reason: EndReason::Done }` fired.
    fully_delivered: bool,
}

impl SpokenProgress {
    fn new(full_text: String, topic: Option<String>) -> Self {
        Self {
            full_text,
            topic,
            spoken_words: 0,
            current_intro_words: 0,
            started_at: None,
            was_interrupted: false,
            fully_delivered: false,
        }
    }

    fn mark_started(&mut self, now: Instant) {
        self.started_at = Some(now);
    }

    /// Builds the exact TTS string for the next (or resumed) playback attempt
    /// from `self.spoken_words`, updating `current_intro_words`.
    fn prepare_next_utterance(&mut self, default_back_prefix: &str) -> String {
        let words: Vec<&str> = self.full_text.split_whitespace().collect();
        if words.is_empty() {
            self.current_intro_words = 0;
            return String::new();
        }
        if !self.was_interrupted {
            self.current_intro_words = 0;
            return self.full_text.clone();
        }
        let start = self.spoken_words.min(words.len().saturating_sub(1));
        if start == 0 {
            let intro = if self.full_text.starts_with("Back to")
                || self.full_text.starts_with("Picking up")
            {
                String::new()
            } else {
                format!("{default_back_prefix} — ")
            };
            self.current_intro_words = intro.split_whitespace().count();
            return format!("{intro}{}", self.full_text);
        }
        let remainder = words[start..].join(" ");
        let intro = match &self.topic {
            Some(topic)
                if !remainder
                    .to_ascii_lowercase()
                    .contains(&topic.to_ascii_lowercase()) =>
            {
                format!("Picking up on {topic} — ")
            }
            _ => "Picking up where I left off — ".to_owned(),
        };
        self.current_intro_words = intro.split_whitespace().count();
        format!("{intro}{remainder}")
    }

    /// Advances the position marker conservatively based on how long playback
    /// ran before interruption, snapping back to the nearest sentence or clause
    /// boundary so resuming always sounds natural and never skips unheard words.
    fn record_interruption(&mut self, now: Instant) {
        if self.started_at.is_none() {
            // The user was talking when it was their turn. None of it was heard.
            self.current_intro_words = 0;
            return;
        }
        self.was_interrupted = true;
        let elapsed = self
            .started_at
            .take()
            .map(|t| now.saturating_duration_since(t).as_secs_f32())
            .unwrap_or(0.0);
        // Subtract ~0.85 s for hardware reserve, Bluetooth latency, and the user's
        // barge-in reaction window so we slightly overlap rather than skip words.
        let effective_secs = (elapsed - 0.85).max(0.0);
        let total_heard = (effective_secs * 2.4).floor() as usize;
        let content_heard = total_heard.saturating_sub(self.current_intro_words);
        self.current_intro_words = 0;

        let words: Vec<&str> = self.full_text.split_whitespace().collect();
        if words.len() <= 5 {
            self.spoken_words = 0;
            return;
        }
        let raw_next = self.spoken_words.saturating_add(content_heard);
        self.spoken_words = snap_resume_word_index(&words, raw_next);
    }
}

/// Snaps a raw estimated word position back to a clean sentence or clause
/// boundary while keeping at least the final clause (~5 words) unread so
/// resuming never skips content or emits a 1-word fragment.
fn snap_resume_word_index(words: &[&str], candidate: usize) -> usize {
    if words.len() <= 5 || candidate < 4 {
        return 0;
    }
    let max_start = words.len().saturating_sub(5);
    let clamped = candidate.min(max_start);

    // 1. Prefer start of a sentence right after `.`, `!`, or `?` within 10 words back.
    let sent_min = clamped.saturating_sub(10);
    for idx in (sent_min..=clamped).rev() {
        if idx > 0
            && words[idx - 1]
                .trim_end_matches(['"', '\'', ')'])
                .ends_with(['.', '!', '?'])
        {
            return idx;
        }
    }

    // 2. Otherwise prefer a clause boundary right after `,`, `;`, `:`, or `—` within 7 words back.
    let clause_min = clamped.saturating_sub(7);
    for idx in (clause_min..=clamped).rev() {
        if idx > 0
            && (words[idx - 1].ends_with([',', ';', ':'])
                || words[idx - 1] == "—"
                || words[idx - 1] == "-"
                || words[idx - 1].ends_with('—'))
        {
            return idx;
        }
    }

    // 3. Fallback: back up 2 words for smooth spoken overlap (or restart if very close to 0).
    let backed = clamped.saturating_sub(2);
    if backed < 3 { 0 } else { backed }
}

/// Pause between announcements, long enough to call Jimmy by name.
const ANNOUNCEMENT_GAP: Duration = Duration::from_secs(4);
/// How long after the user spoke a result still counts as the answer to it.
const EXPECTS_ANSWER: Duration = Duration::from_secs(90);

/// Drop normal queued proactive updates that wait longer than 10 minutes
/// (and interrupted updates older than 20 minutes) so stale alerts never
/// trickle out long after the moment has passed.
const MAX_QUEUED_UPDATE_AGE: Duration = Duration::from_secs(10 * 60);
const MAX_INTERRUPTED_UPDATE_AGE: Duration = Duration::from_secs(20 * 60);
/// Run periodic garbage collection every 60 seconds, and auto-recycle Voice
/// Jimmy's LLM context after 15 minutes of user inactivity so old conversations
/// never pollute what is happening right now.
const GC_INTERVAL: Duration = Duration::from_secs(60);
const IDLE_CONTEXT_GC_SECS: u64 = 15 * 60;

#[derive(Debug, Clone)]
struct QueuedUpdate {
    log_id: String,
    update: PlexaEventUpdate,
    enqueued_at: Instant,
    /// Cached summary + exact spoken-word position marker if interrupted mid-speech.
    progress: Option<SpokenProgress>,
    /// True once this update was interrupted mid-speech and re-queued.
    was_interrupted: bool,
    /// Summarizing it went wrong before.
    failed_once: bool,
}

#[derive(Debug, Clone)]
struct InFlightUpdate {
    log_id: String,
    update: PlexaEventUpdate,
    progress: SpokenProgress,
}

const QUESTION_MEMORY: Duration = Duration::from_secs(10 * 60);
const MAX_DELIVERED_UPDATE_HASHES: usize = 256;
/// Canonical prefix length hashed for proactive update deduplication.
/// Kept below `parse_plexa_event`'s 2,500-char truncation limit so a truncated
/// `session.finished` event and a full `plexa last` fallback fetch produce the
/// exact same SHA-256 digest.
const DEDUP_HASH_PREFIX_CHARS: usize = 2_000;

/// Fingerprint of what an update is about: the turn or the question when Plexa
/// named it, or else the session, kind and text with whitespace normalized.
/// `None` when neither is known.
fn update_content_hash(update: &PlexaEventUpdate) -> Option<String> {
    let mut hasher = Sha256::new();
    if let Some(identity) = update.identity() {
        hasher.update(identity.as_bytes());
        return Some(hex_digest(hasher));
    }
    let normalized: String = update.detail.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return None;
    }
    let canonical: String = normalized.chars().take(DEDUP_HASH_PREFIX_CHARS).collect();
    let kind_tag = match update.kind {
        PlexaEventKind::Finished => "finished",
        PlexaEventKind::NeedsYou => "needs_you",
        PlexaEventKind::Ended => "ended",
    };
    hasher.update(update.session_number.to_string().as_bytes());
    hasher.update(b":");
    hasher.update(kind_tag.as_bytes());
    hasher.update(b":");
    hasher.update(canonical.as_bytes());
    Some(hex_digest(hasher))
}

fn hex_digest(hasher: Sha256) -> String {
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// State machine guaranteeing proactive Plexa updates are NEVER lost when the
/// user interrupts Jimmy before or during speech, tracking exact spoken-word
/// playback position so interrupted updates resume right where they left off,
/// AND deduplicating repeated events by SHA-256 `(session_number, kind, text)`:
///   `Queued -> Summarizing -> Speaking (progress.fully_delivered=false, spoken_words=N)`
///     - on `SpeakEnd(Done)` -> `Delivered` (`fully_delivered=true`, hash recorded & persisted)
///     - on `SpeakEnd(Cancelled|Error)` / `SpeechStart` / `Wake` / `PttStart` ->
///       advances `spoken_words` position marker and re-queues to front of `pending`
///       for zero-LLM resume once the user's conversation wraps up.
#[derive(Debug, Default)]
struct UpdateDeliveryState {
    pending: VecDeque<QueuedUpdate>,
    in_flight: Option<InFlightUpdate>,
    last_announced: HashMap<(u32, PlexaEventKind), (Instant, String)>,
    delivered_hashes: HashSet<String>,
    delivered_order: VecDeque<String>,
    persist_path: Option<PathBuf>,
    /// Questions told a short while ago. Not kept for long, because Plexa may
    /// count its questions from one again.
    asked: HashMap<String, Instant>,
    /// Updates that were given up on, for the log.
    dropped: Vec<(QueuedUpdate, &'static str)>,
}

impl UpdateDeliveryState {
    /// Creates an `UpdateDeliveryState` backed by a small JSON file of recently
    /// delivered SHA-256 update hashes so repeats are skipped even across restarts.
    fn with_persistence(path: PathBuf) -> Self {
        let mut st = Self {
            persist_path: Some(path.clone()),
            ..Self::default()
        };
        if let Ok(raw) = fs::read_to_string(&path)
            && let Ok(hashes) = serde_json::from_str::<Vec<String>>(&raw)
        {
            for h in hashes {
                st.insert_delivered_hash_in_memory(h);
            }
        }
        st
    }

    fn insert_delivered_hash_in_memory(&mut self, hash: String) -> bool {
        if !self.delivered_hashes.insert(hash.clone()) {
            return false;
        }
        self.delivered_order.push_back(hash);
        while self.delivered_order.len() > MAX_DELIVERED_UPDATE_HASHES {
            if let Some(evicted) = self.delivered_order.pop_front() {
                self.delivered_hashes.remove(&evicted);
            }
        }
        true
    }

    fn record_delivered_hash(&mut self, update: &PlexaEventUpdate) {
        let Some(hash) = update_content_hash(update) else {
            return;
        };
        if update.kind == PlexaEventKind::NeedsYou {
            self.asked.retain(|_, at| at.elapsed() < QUESTION_MEMORY);
            self.asked.insert(hash, Instant::now());
            return;
        }
        if !self.insert_delivered_hash_in_memory(hash) {
            return;
        }
        if let Some(path) = &self.persist_path {
            Self::save_hashes(path, &self.delivered_order);
        }
    }

    fn save_hashes(path: &Path, order: &VecDeque<String>) {
        let list: Vec<&String> = order.iter().collect();
        let Ok(json) = serde_json::to_string(&list) else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("json.tmp");
        if fs::write(&tmp, json).is_ok() {
            let _ = fs::rename(&tmp, path);
        }
    }

    /// True if this turn or question was already read aloud (or deliberately
    /// left unsaid).
    fn is_already_delivered(&self, update: &PlexaEventUpdate) -> bool {
        update_content_hash(update).is_some_and(|hash| {
            self.delivered_hashes.contains(&hash)
                || self.asked.get(&hash).is_some_and(|at| at.elapsed() < QUESTION_MEMORY)
        })
    }

    fn len(&self) -> usize {
        self.pending.len()
    }

    fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    fn has_interrupted(&self) -> bool {
        self.pending.iter().any(|q| q.was_interrupted)
    }

    fn clear(&mut self) {
        self.pending.clear();
        self.in_flight = None;
    }

    /// Garbage-collects stale queued updates past their TTL and old in-memory
    /// `last_announced` entries. Returns the number of dropped queued updates.
    fn prune_stale(&mut self, now: Instant) -> usize {
        let (kept, expired): (Vec<_>, Vec<_>) = self.pending.drain(..).partition(|q| {
            let max_age = if q.was_interrupted {
                MAX_INTERRUPTED_UPDATE_AGE
            } else {
                MAX_QUEUED_UPDATE_AGE
            };
            now.saturating_duration_since(q.enqueued_at) < max_age
        });
        self.pending = kept.into();
        let dropped = expired.len();
        self.dropped
            .extend(expired.into_iter().map(|q| (q, "it waited too long for a quiet moment")));
        self.last_announced
            .retain(|_, (at, _)| now.saturating_duration_since(*at) < Duration::from_secs(30 * 60));
        dropped
    }

    /// Removes pending queued updates for a specific session (optionally only
    /// `NeedsYou` prompts) — e.g. when Ryan dismisses a session's unresolved alert.
    fn purge_session(&mut self, session_number: u32, needs_you_only: bool) -> usize {
        let before = self.pending.len();
        self.pending.retain(|q| {
            if q.update.session_number != session_number {
                return true;
            }
            if needs_you_only {
                q.update.kind != PlexaEventKind::NeedsYou
            } else {
                false
            }
        });
        before.saturating_sub(self.pending.len())
    }

    fn purge_all_needs_you(&mut self) -> usize {
        let before = self.pending.len();
        self.pending
            .retain(|q| q.update.kind != PlexaEventKind::NeedsYou);
        before.saturating_sub(self.pending.len())
    }

    /// Enqueues a new Plexa event if not already delivered (by SHA-256 content
    /// hash or recent empty-detail poll echo) or identical to an already-speaking
    /// or already-queued update. Returns `true` if queued/updated.
    fn enqueue(&mut self, update: PlexaEventUpdate, now: Instant) -> bool {
        let key = (update.session_number, update.kind);
        let incoming_hash =
            update_content_hash(&update);

        if self.is_already_delivered(&update) {
            return false;
        }
        if let Some((at, prev_detail)) = self.last_announced.get(&key) {
            let elapsed = now.saturating_duration_since(*at);
            if incoming_hash.is_none() {
                if elapsed < Duration::from_secs(60) {
                    return false;
                }
            } else if elapsed < Duration::from_secs(60)
                && *prev_detail == update.detail
                // The same words about another turn or question are news.
                && update.origin.subject.is_none()
            {
                return false;
            }
        }
        if let Some(active) = &self.in_flight
            && active.update.session_number == update.session_number
            && active.update.kind == update.kind
        {
            let active_hash = update_content_hash(&active.update);
            if incoming_hash.is_none() || incoming_hash == active_hash {
                return false;
            }
        }
        if let Some(existing) = self.pending.iter_mut().find(|q| {
            q.update.session_number == update.session_number && q.update.kind == update.kind
        }) {
            let existing_hash = update_content_hash(&existing.update);
            if incoming_hash.is_some() && incoming_hash == existing_hash {
                return false;
            }
            if incoming_hash.is_some() {
                existing.update = update;
                existing.enqueued_at = now;
                // Newer detail supersedes any cached summary/position from an earlier interruption.
                existing.progress = None;
                return true;
            }
            // Empty-detail poll echo while an entry for this (session, kind) is already queued.
            return false;
        }
        const MAX_QUEUED_UPDATES: usize = 16;
        if self.pending.len() >= MAX_QUEUED_UPDATES
            && let Some(oldest) = self.pending.pop_front()
        {
            self.dropped.push((oldest, "too many updates were waiting"));
        }
        self.pending.push_back(QueuedUpdate {
            log_id: ActionLogEntry::new_id("upd"),
            update,
            enqueued_at: now,
            progress: None,
            was_interrupted: false,
            failed_once: false,
        });
        true
    }

    fn pop_next(&mut self) -> Option<QueuedUpdate> {
        self.pending.pop_front()
    }

    fn requeue_from_summarizing(&mut self, item: QueuedUpdate) {
        self.pending.retain(|q| {
            !(q.update.session_number == item.update.session_number
                && q.update.kind == item.update.kind)
        });
        self.pending.push_front(item);
    }

    fn mark_speaking(&mut self, log_id: String, update: PlexaEventUpdate, progress: SpokenProgress) {
        self.in_flight = Some(InFlightUpdate {
            log_id,
            update,
            progress,
        });
    }

    fn mark_playback_started(&mut self, now: Instant) {
        if let Some(active) = &mut self.in_flight {
            active.progress.mark_started(now);
        }
    }

    /// Marks the currently speaking proactive update as fully delivered and
    /// records its SHA-256 content hash so identical repeats are never read twice.
    /// Returns the completed in-flight record if one just finished.
    fn mark_delivered(&mut self, now: Instant) -> Option<InFlightUpdate> {
        let mut active = self.in_flight.take()?;
        active.progress.fully_delivered = true;
        let key = (active.update.session_number, active.update.kind);
        self.last_announced
            .insert(key, (now, active.update.detail.clone()));
        self.record_delivered_hash(&active.update);
        Some(active)
    }

    /// Saves an interrupted in-flight proactive update back onto the front of
    /// `pending` with its updated spoken-word position marker (`fully_delivered`
    /// stays `false`).
    fn interrupt_in_flight(&mut self, now: Instant) -> Option<&QueuedUpdate> {
        let mut active = self.in_flight.take()?;
        if active.progress.fully_delivered {
            return None;
        }
        active.progress.record_interruption(now);
        let session_number = active.update.session_number;
        let kind = active.update.kind;
        // If a fresher event for the same (session, kind) already arrived while
        // we were speaking, keep that fresher detail and re-summarize it later.
        let mut fresher_detail = None;
        self.pending.retain(|q| {
            if q.update.session_number == session_number && q.update.kind == kind {
                if !q.update.detail.is_empty() && q.update.detail != active.update.detail {
                    fresher_detail = Some(q.update.clone());
                }
                false
            } else {
                true
            }
        });
        let requeued = match fresher_detail {
            Some(newer) => QueuedUpdate {
                log_id: active.log_id,
                update: newer,
                enqueued_at: now,
                progress: None,
                was_interrupted: true,
                failed_once: false,
            },
            None => QueuedUpdate {
                log_id: active.log_id,
                update: active.update,
                enqueued_at: now,
                progress: Some(active.progress),
                was_interrupted: true,
                failed_once: false,
            },
        };
        self.pending.push_front(requeued);
        self.pending.front()
    }

    /// Forgets updates that were cut off, because the user said to stop.
    fn drop_interrupted(&mut self, now: Instant) -> Vec<QueuedUpdate> {
        let (dropped, kept): (Vec<_>, Vec<_>) =
            self.pending.drain(..).partition(|q| q.was_interrupted);
        self.pending = kept.into();
        for item in &dropped {
            self.record_silent_skip(&item.update, now);
        }
        dropped
    }

    fn record_silent_skip(&mut self, update: &PlexaEventUpdate, now: Instant) {
        let key = (update.session_number, update.kind);
        self.last_announced.insert(key, (now, update.detail.clone()));
        self.record_delivered_hash(update);
    }
}

#[derive(Debug, Clone)]
struct PendingTaskResult {
    progress: SpokenProgress,
    needs_user: bool,
}

/// High-priority delivery queue for spoken results from Action Jimmy (e.g.
/// inspection answers or failure alerts). Tracks playback position so any
/// mid-speech interruption resumes right where it left off with zero LLM cost.
#[derive(Debug, Default)]
struct TaskResultDeliveryState {
    pending: VecDeque<PendingTaskResult>,
    in_flight: Option<PendingTaskResult>,
    /// What was said lately, and about which session.
    said: VecDeque<(Instant, Option<String>, String)>,
}

/// Saying the same thing about the same session again within this time is a
/// repeat, not news.
const REPEAT_WINDOW: Duration = Duration::from_secs(60);

/// The words that matter when two confirmations are compared.
fn plain_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Whether `new` says nothing that `known` didn't already say.
fn repeats(new: &str, known: &str) -> bool {
    // "It picked it up" is news after "it hasn't picked it up yet".
    const TURNS_IT_AROUND: &[&str] = &[
        "t", "not", "no", "never", "cannot", "without", "yet", "until", "once", "when", "if",
        "but", "failed", "waiting", "queued",
    ];
    let (new, known) = (plain_words(new), plain_words(known));
    new.iter().all(|w| known.contains(w))
        && !known
            .iter()
            .any(|w| TURNS_IT_AROUND.contains(&w.as_str()) && !new.contains(w))
}

impl TaskResultDeliveryState {
    fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    fn has_interrupted(&self) -> bool {
        self.pending.iter().any(|p| p.progress.was_interrupted)
    }

    /// Queues something to say. Confirmations about the same session are said
    /// together, and one that adds nothing isn't said again.
    fn enqueue(&mut self, summary: String, topic: Option<String>, needs_user: bool) {
        let same_topic = |item: &PendingTaskResult| topic.is_some() && item.progress.topic == topic;
        let queued = self
            .in_flight
            .iter()
            .chain(&self.pending)
            .any(|q| same_topic(q) && q.needs_user >= needs_user && repeats(&summary, &q.progress.full_text));
        self.said.retain(|(at, ..)| at.elapsed() < REPEAT_WINDOW);
        let said = !needs_user
            && topic.is_some()
            && self.said.iter().any(|(_, about, text)| *about == topic && repeats(&summary, text));
        if queued || said {
            return;
        }
        if !needs_user
            && let Some(waiting) = self
                .pending
                .iter_mut()
                .find(|q| same_topic(q) && !q.needs_user && !q.progress.was_interrupted)
        {
            let known = &waiting.progress.full_text;
            // What it was waiting for has happened, or it is part of the news.
            let text = if known.ends_with(WILL_TELL) || repeats(known, &summary) {
                summary
            } else {
                format!("{} {summary}", known.trim_end())
            };
            waiting.progress = SpokenProgress::new(text, topic);
            return;
        }
        self.pending.push_back(PendingTaskResult {
            progress: SpokenProgress::new(summary, topic),
            needs_user,
        });
    }

    /// The user asked for something new, so what was said about an earlier
    /// request doesn't answer this one.
    fn expect_news(&mut self) {
        self.said.clear();
    }

    fn pop_next(&mut self) -> Option<PendingTaskResult> {
        self.pending.pop_front()
    }

    fn mark_speaking(&mut self, item: PendingTaskResult) {
        self.in_flight = Some(item);
    }

    fn mark_playback_started(&mut self, now: Instant) {
        if let Some(active) = &mut self.in_flight {
            active.progress.mark_started(now);
        }
    }

    fn mark_delivered(&mut self) -> Option<String> {
        self.in_flight.take().map(|mut item| {
            item.progress.fully_delivered = true;
            self.said.push_back((
                Instant::now(),
                item.progress.topic.clone(),
                item.progress.full_text.clone(),
            ));
            item.progress.full_text
        })
    }

    fn drop_interrupted(&mut self) {
        self.pending.retain(|item| !item.progress.was_interrupted);
    }

    fn interrupt_in_flight(&mut self, now: Instant) -> bool {
        let Some(mut item) = self.in_flight.take() else {
            return false;
        };
        item.progress.record_interruption(now);
        self.pending.push_front(item);
        true
    }
}

fn msg_priority(msg: &PlaudMsg) -> u8 {
    match msg {
        PlaudMsg::Stop => 0,
        PlaudMsg::Control(_) => 1,
        PlaudMsg::Tray(_) => 2,
        PlaudMsg::MicStateChanged { .. } => 3,
        PlaudMsg::Event { .. } | PlaudMsg::App(_) => 4,
        PlaudMsg::ActionTaskResult(_)
        | PlaudMsg::MeetingReady(_)
        | PlaudMsg::InstantNotice { .. } => 5,
        PlaudMsg::PlexaUpdate(_) => 6,
        PlaudMsg::AppUpdateFound { .. } | PlaudMsg::AppUpdateCheckFailed { .. } => 7,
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

/// How a turn began and how surely it was the user, for the log.
/// Whether a turn may authorize a push, a deploy and the like. Speech nobody
/// vouches for may not.
fn turn_trust(info: Option<TurnInfo>) -> TurnTrust {
    if info.is_some_and(|info| info.deliberate()) {
        TurnTrust::Deliberate
    } else {
        TurnTrust::Ambient
    }
}

/// Denies what Jimmy just asked to confirm, when the words call it off. No
/// trust is needed for that.
fn calls_off(held: &ApprovalStore, text: &str) -> bool {
    match held.resolve_voice(text, TurnTrust::Ambient) {
        Ok(VoiceApproval::Deny(ids)) => ids.iter().filter(|id| held.deny(id).is_ok()).count() > 0,
        _ => false,
    }
}

fn describe_turn(info: TurnInfo) -> String {
    let source = match info.source {
        TurnSource::Wake => "wake phrase",
        TurnSource::Name => "name",
        TurnSource::Stop => "stop",
        TurnSource::PushToTalk => "push-to-talk",
        TurnSource::FollowUp => "follow-up",
    };
    match info.speaker {
        Speaker::User(score) => format!("{source}, your voice {score:.2}"),
        Speaker::Other(score) => format!("{source}, another voice {score:.2}"),
        Speaker::Unsure => format!("{source}, voice unclear"),
    }
}

/// Speaks something the user did not ask for. It never opens the microphone,
/// and the session refuses it while the user is talking.
/// How long push-to-talk goes on after the button is let go. People let go
/// during their last word, and a mouse button or a window can lose its grip
/// for a moment.
const PTT_TAIL: Duration = Duration::from_millis(400);

/// The push-to-talk button, wherever it is.
#[derive(Default)]
struct TalkButton {
    pressed: Option<Instant>,
    let_go: Option<Instant>,
}

impl TalkButton {
    /// Whether this starts a turn. Pressed again right away, the last one goes on.
    fn press(&mut self, now: Instant) -> bool {
        if self.let_go.take().is_some() {
            return false;
        }
        self.pressed = Some(now);
        true
    }

    fn let_go(&mut self, now: Instant) {
        if self.pressed.is_some() && self.let_go.is_none() {
            self.let_go = Some(now);
        }
    }

    /// How long until the turn ends, if the button isn't pressed again.
    fn wait(&self, now: Instant) -> Option<Duration> {
        Some((self.let_go? + PTT_TAIL).saturating_duration_since(now))
    }

    /// Says once that the turn is over, and how long the button was held.
    fn released(&mut self, now: Instant) -> Option<Duration> {
        self.wait(now).filter(Duration::is_zero)?;
        let let_go = self.let_go.take()?;
        Some(let_go.saturating_duration_since(self.pressed.take()?))
    }
}

fn announce(send: &impl Fn(ClientEvent), text: impl Into<String>) {
    send(ClientEvent::Announce { text: text.into() });
}

fn run_worker(
    starter: PlaudStarter,
    mut mode: Mode,
    send: impl Fn(ClientEvent) + Send + 'static,
    rx: mpsc::Receiver<PlaudMsg>,
    self_tx: mpsc::Sender<PlaudMsg>,
    active_cancel: ActiveCancelSlot,
    tray: Option<TrayHandle>,
) {
    let PlaudStarter {
        mut brain,
        wake_phrase,
        wake_reply: _,
        endpoint_ms: _,
        followup_ms,
        mut no_tts,
        cue_enabled,
        tray_enabled: _,
        keep_awake: initial_keep_awake,
        aec_enabled,
        mute_hotkey: _,
        ptt_hotkey: _,
        json,
        dry_run,
        auto_updates,
        auto_pilot: is_auto_pilot_allowed,
        mut update_scope,
        include_subagents: _,
        mut stale_hours,
        instructions_path: _,
        hotword_refresh_secs,
        no_self_update: _,
        auto_install_updates,
        mic_muted,
        stop,
        mic_tap,
        meeting_transcriber,
        voice_match: _,
        app: _,
    } = starter;

    let action_log = ActionLog::for_vault(brain.vault().root());
    let held_actions = ApprovalStore::for_vault(brain.vault().root());
    let unresolved = UnresolvedTracker::for_vault(brain.vault().root());
    let mut last_activity_at = Instant::now();
    let mut last_user_voice_at = Instant::now();
    let mut last_context_activity_at = Instant::now();
    let mut context_dirty = false;
    let mut last_gc_at = Instant::now();
    let mut watchdog_requested = false;
    let mut active_meeting: Option<MeetingRecorder> = None;

    let refresh_every = (hotword_refresh_secs > 0).then(|| Duration::from_secs(hotword_refresh_secs));
    let mut next_refresh = Instant::now();
    let mut exchange = ExchangeTracker::default();
    let mut updates = UpdateDeliveryState::with_persistence(
        brain.vault().root().join("announced-updates.json"),
    );
    let mut auto_pilot_switch = AutoPilotControl {
        switch: AutoPilotSwitch::for_vault(brain.vault().root()),
        is_allowed: is_auto_pilot_allowed,
    };
    let mut auto_pilot = false;
    sync_auto_pilot(&auto_pilot_switch, &mut auto_pilot, &mut brain, &tray);
    let mut task_results = TaskResultDeliveryState::default();
    let mut active_reply: Option<SpokenProgress> = None;
    let mut paused_reply: Option<SpokenProgress> = None;
    let mut interrupt_flash_until: Option<Instant> = None;
    let mut talk_button = TalkButton::default();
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
    let mut bare_wake_idx: usize = 0;
    let mut thank_you_idx: usize = 0;
    let mut ack_idx: usize = 0;
    let mut last_spoken: Option<String> = None;
    let mut last_reminded_unresolved: Vec<u32> = Vec::new();

    let sync_hotwords = |brain: &PlaudBrain,
                         last_hotwords: &mut Vec<String>,
                         scope: UpdateScope,
                         current_mode: Mode,
                         initial: bool| {
        match brain.refresh_hotwords() {
            Ok((sessions, hotwords)) => {
                let open_unresolved = unresolved.open_count();
                if let Some(t) = &tray {
                    t.update(move |s| {
                        s.sessions_count = sessions;
                        s.unresolved_count = open_unresolved;
                    });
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
        if let Some(held) = talk_button.released(Instant::now()) {
            if !json {
                eprintln!("jimmy: push-to-talk — let go after {:.1}s", held.as_secs_f32());
            }
            exchange.on_user_end(Instant::now());
            send(ClientEvent::ListenStop);
        }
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
                    PlaudMsg::App(command) => {
                        let done = app_turns::run(command, &mut brain, &active_cancel, json);
                        touched_sessions.extend(done.touched);
                        if let Some(reply) = done.speak.filter(|_| !no_tts) {
                            task_results.enqueue(reply, None, false);
                        }
                        last_activity_at = Instant::now();
                        last_user_voice_at = Instant::now();
                        last_context_activity_at = Instant::now();
                        context_dirty = true;
                        let (tasks, open) = (brain.pending_task_count(), unresolved.open_count());
                        if let Some(t) = &tray {
                            t.update(move |s| {
                                s.queued_tasks = tasks;
                                s.unresolved_count = open;
                                s.flags.action_acting = tasks > 0;
                            });
                        }
                    }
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
                                    if muted {
                                        s.flags.turn_open = false;
                                        s.flags.transcribing = false;
                                        s.flags.speaking = false;
                                        s.flags.follow_up = false;
                                    }
                                });
                            }
                            if muted {
                                let now = Instant::now();
                                trigger_cancel(&active_cancel, false);
                                task_results.interrupt_in_flight(now);
                                if let Some(mut rep) = active_reply.take() {
                                    rep.record_interruption(now);
                                    paused_reply = Some(rep);
                                }
                                if let Some(saved) = updates.interrupt_in_flight(now) {
                                    record_update_log(
                                        &action_log,
                                        &saved.log_id,
                                        &saved.update,
                                        saved.progress.as_ref().map(|p| p.full_text.clone()),
                                        ActionStatus::Interrupted,
                                    );
                                    if let Some(t) = &tray {
                                        let queued = updates.len();
                                        t.update(move |s| s.queued_updates = queued);
                                    }
                                }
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
                            let now = Instant::now();
                            if !talk_button.press(now) {
                                continue;
                            }
                            trigger_cancel(&active_cancel, true);
                            let mut did_interrupt = false;
                            if let Some(mut rep) = active_reply.take() {
                                rep.record_interruption(now);
                                paused_reply = Some(rep);
                                did_interrupt = true;
                            }
                            if task_results.interrupt_in_flight(now) {
                                did_interrupt = true;
                                send(ClientEvent::SpeakStop { turn: None });
                            }
                            if let Some(saved) = updates.interrupt_in_flight(now) {
                                did_interrupt = true;
                                record_update_log(
                                    &action_log,
                                    &saved.log_id,
                                    &saved.update,
                                    saved.progress.as_ref().map(|p| p.full_text.clone()),
                                    ActionStatus::Interrupted,
                                );
                                let (num, proj) =
                                    (saved.update.session_number, saved.update.project_name.clone());
                                let queued = updates.len();
                                if let Some(t) = &tray {
                                    t.update(move |s| {
                                        s.queued_updates = queued;
                                        s.flags.interrupted = true;
                                    });
                                }
                                if !json {
                                    eprintln!(
                                        "jimmy: interrupted proactive update #{num} {proj} — saved position to resume ({queued} queued)"
                                    );
                                }
                                send(ClientEvent::SpeakStop { turn: None });
                            }
                            if did_interrupt {
                                interrupt_flash_until = Some(now + Duration::from_secs(3));
                            }
                            exchange.jimmy_speaking = false;
                            exchange.on_user_start();
                            if let Some(t) = &tray {
                                t.update(move |s| {
                                    s.activity = TrayActivity::Hearing;
                                    s.flags.turn_open = true;
                                    s.flags.transcribing = true;
                                    s.flags.speaking = false;
                                    s.flags.follow_up = false;
                                    if did_interrupt {
                                        s.flags.interrupted = true;
                                    }
                                });
                            }
                            if !json {
                                eprintln!("jimmy: push-to-talk — listening...");
                            }
                            send(ClientEvent::ListenStart);
                        }
                        ControlAction::PttStop => {
                            if !mic_muted.load(Ordering::Acquire) {
                                talk_button.let_go(Instant::now());
                            }
                        }
                        ControlAction::RunWatchdog => {
                            sync_auto_pilot(&auto_pilot_switch, &mut auto_pilot, &mut brain, &tray);
                            if !auto_pilot {
                                if !json {
                                    eprintln!("jimmy: watchdog trigger ignored (Auto-Pilot is OFF)");
                                }
                            } else if !brain.is_plexa_enabled() {
                                if !json {
                                    eprintln!("jimmy: watchdog trigger ignored (Plexa not enabled)");
                                }
                            } else {
                                watchdog_requested = true;
                            }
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
                                let now = Instant::now();
                                trigger_cancel(&active_cancel, false);
                                task_results.interrupt_in_flight(now);
                                if let Some(mut rep) = active_reply.take() {
                                    rep.record_interruption(now);
                                    paused_reply = Some(rep);
                                }
                                if let Some(saved) = updates.interrupt_in_flight(now) {
                                    record_update_log(
                                        &action_log,
                                        &saved.log_id,
                                        &saved.update,
                                        saved.progress.as_ref().map(|p| p.full_text.clone()),
                                        ActionStatus::Interrupted,
                                    );
                                    if let Some(t) = &tray {
                                        let queued = updates.len();
                                        t.update(move |s| s.queued_updates = queued);
                                    }
                                }
                                exchange.reset_idle();
                                if let Some(t) = &tray {
                                    t.update(|s| {
                                        s.activity = TrayActivity::Listening;
                                        s.flags.turn_open = false;
                                        s.flags.transcribing = false;
                                        s.flags.speaking = false;
                                        s.flags.follow_up = false;
                                    });
                                }
                                send(ClientEvent::Cancel { turn: None });
                            }
                        }
                        TrayCommand::SetUpdatesMuted(muted) => {
                            updates_muted = muted;
                            if muted {
                                updates.clear();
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
                        TrayCommand::SetAutoPilot(enabled) => {
                            if let Err(err) = auto_pilot_switch.set(enabled, "tray") {
                                eprintln!("jimmy: couldn't save the auto-pilot setting: {err:#}");
                            }
                            sync_auto_pilot(&auto_pilot_switch, &mut auto_pilot, &mut brain, &tray);
                            if !json {
                                eprintln!(
                                    "jimmy: auto-pilot (keep models working) {}",
                                    if enabled { "enabled" } else { "disabled" }
                                );
                            }
                        }
                        TrayCommand::SetTtsMuted(muted) => {
                            no_tts = muted;
                            cue_enabled.store(!muted, Ordering::Release);
                            if let Some(t) = &tray {
                                t.update(move |s| s.cue_enabled = !muted);
                            }
                            if muted {
                                updates.in_flight = None;
                                task_results.in_flight = None;
                                active_reply = None;
                                exchange.jimmy_speaking = false;
                                if let Some(t) = &tray {
                                    t.update(|s| s.flags.speaking = false);
                                }
                                send(ClientEvent::SpeakStop { turn: None });
                            }
                            if !json {
                                eprintln!(
                                    "jimmy: voice replies {}",
                                    if muted { "muted" } else { "enabled" }
                                );
                            }
                        }
                        TrayCommand::SetCueEnabled(enabled) => {
                            cue_enabled.store(enabled, Ordering::Release);
                            if !json {
                                eprintln!(
                                    "jimmy: transcription audio cue {}",
                                    if enabled { "enabled" } else { "disabled" }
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
                        TrayCommand::SetBackend(kind) => {
                            if let Some(next_model) = brain.set_backend(kind) {
                                let stored_model = (next_model != "default").then_some(next_model.clone());
                                save_assistant_prefs(Some(kind), stored_model);
                                if let Some(t) = &tray {
                                    let disp = next_model.clone();
                                    t.update(move |s| {
                                        s.backend = Some(kind);
                                        s.model = disp;
                                    });
                                }
                                if !json {
                                    eprintln!(
                                        "jimmy: switched assistant backend -> {} ({next_model})",
                                        kind.display_name()
                                    );
                                }
                            } else if !json {
                                eprintln!(
                                    "jimmy: backend {} is not installed on this machine",
                                    kind.display_name()
                                );
                            }
                        }
                        TrayCommand::SetModel(model) => {
                            if !json {
                                eprintln!(
                                    "jimmy: switching assistant model -> {}",
                                    if model.is_empty() { "default" } else { &model }
                                );
                            }
                            let stored_model = (!model.trim().is_empty()).then_some(model.clone());
                            save_assistant_prefs(brain.backend_kind(), stored_model);
                            brain.set_model(model);
                            let _ = brain.warm_up();
                        }
                        TrayCommand::SetStaleHours(hours) => {
                            stale_hours = hours;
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
                            updates.clear();
                            let _ = unresolved.prune_stale_now(DEFAULT_UNRESOLVED_STALE_SECS);
                            context_dirty = false;
                            exchange.reset_idle();
                            let open_unresolved = unresolved.open_count();
                            if let Some(t) = &tray {
                                t.update(move |s| {
                                    s.queued_updates = 0;
                                    s.unresolved_count = open_unresolved;
                                });
                            }
                            if !json {
                                eprintln!("jimmy: operator context & queued updates garbage-collected");
                            }
                        }
                        TrayCommand::DismissAllUnresolved => {
                            let count = unresolved
                                .dismiss_all("dismissed from tray menu")
                                .unwrap_or(0);
                            updates.purge_all_needs_you();
                            let queued = updates.len();
                            if let Some(t) = &tray {
                                t.update(move |s| {
                                    s.unresolved_count = 0;
                                    s.queued_updates = queued;
                                });
                            }
                            if !json {
                                eprintln!("jimmy: dismissed {count} unresolved item(s)");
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
                        TrayCommand::ToggleMeetingRecording => {
                            let reply = if active_meeting.is_some() {
                                finish_meeting_recording(
                                    &mut active_meeting,
                                    &brain,
                                    &meeting_transcriber,
                                    &self_tx,
                                    &tray,
                                    json,
                                )
                            } else {
                                begin_meeting_recording(
                                    &mut active_meeting,
                                    brain.vault().root(),
                                    &mic_tap,
                                    None,
                                    &tray,
                                    json,
                                )
                            };
                            if !no_tts {
                                exchange.jimmy_speaking = true;
                                send(ClientEvent::SpeakAppend {
                                    text: reply,
                                    turn: None,
                                });
                                send(ClientEvent::SpeakFlush { turn: None });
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
                    PlaudMsg::MicStateChanged { hearing, turn_open } => {
                        if let Some(t) = &tray {
                            t.update(move |s| {
                                s.flags.transcribing = hearing;
                                s.flags.turn_open = turn_open;
                                if !s.flags.speaking && !s.flags.voice_thinking {
                                    s.activity = if hearing || turn_open {
                                        TrayActivity::Hearing
                                    } else if s.flags.follow_up {
                                        TrayActivity::FollowUp
                                    } else {
                                        TrayActivity::Listening
                                    };
                                }
                            });
                        }
                    }
                    PlaudMsg::ActionTaskResult(res) => {
                        app_turns::note_task_result(&res);
                        touched_sessions.extend(&res.touched_sessions);
                        let pending_tasks = brain.pending_task_count();
                        let open_unresolved = unresolved.open_count();
                        if let Some(t) = &tray {
                            let last = (!res.summary.is_empty()).then(|| res.summary.clone());
                            t.update(move |s| {
                                s.queued_tasks = pending_tasks;
                                s.unresolved_count = open_unresolved;
                                s.flags.action_acting = pending_tasks > 0;
                                if let Some(text) = last {
                                    s.last_summary = Some(text);
                                }
                            });
                        }
                        if json {
                            let _ = print_json(&serde_json::json!({
                                "type": "plaud.action_result",
                                "result": res,
                            }));
                        } else {
                            let target = if res.touched_sessions.is_empty() {
                                String::new()
                            } else {
                                let nums: Vec<String> = res
                                    .touched_sessions
                                    .iter()
                                    .map(|n| format!("#{n}"))
                                    .collect();
                                format!(" -> {}", nums.join(","))
                            };
                            eprintln!(
                                "Action Jimmy [{}{target}] ({:.1}s): {}",
                                res.status.label(),
                                res.duration_ms as f64 / 1000.0,
                                res.summary
                            );
                        }
                        if res.should_speak && !res.summary.is_empty() {
                            let topic = res.task.target_session.map(|n| {
                                match &res.task.project {
                                    Some(p) => format!("{p} session {n}"),
                                    None => format!("session {n}"),
                                }
                            });
                            task_results.enqueue(res.summary, topic, res.needs_user);
                        }
                    }
                    PlaudMsg::MeetingReady(result) => match result {
                        Ok(record) => {
                            let spoken = if record.summary.spoken_summary.trim().is_empty() {
                                format!(
                                    "Saved meeting notes for {} ({} turns).",
                                    record.title,
                                    record.transcript.len()
                                )
                            } else {
                                record.summary.spoken_summary.clone()
                            };
                            if json {
                                let _ = print_json(&serde_json::json!({
                                    "type": "plaud.meeting_saved",
                                    "id": record.id,
                                    "title": record.title,
                                    "duration_secs": record.duration_secs,
                                    "has_system_audio": record.has_system_audio,
                                    "turns": record.transcript.len(),
                                    "action_items": record.summary.action_items.len(),
                                    "markdown_path": record.markdown_path,
                                    "spoken_summary": spoken,
                                }));
                            } else {
                                eprintln!(
                                    "jimmy: meeting saved — \"{}\" ({}, {} turns, {} action items) -> {}",
                                    record.title,
                                    format_meeting_duration(record.duration_secs),
                                    record.transcript.len(),
                                    record.summary.action_items.len(),
                                    record.markdown_path.display()
                                );
                            }
                            if let Some(t) = &tray {
                                let title = format!("Meeting: {}", record.title);
                                t.update(move |s| s.last_summary = Some(title));
                            }
                            app_turns::note_notice(&spoken, None);
                            task_results.enqueue(spoken, Some(record.title.clone()), false);
                        }
                        Err(err) => {
                            if json {
                                let _ = print_json(&serde_json::json!({
                                    "type": "plaud.meeting_error",
                                    "error": err,
                                }));
                            } else {
                                eprintln!("jimmy: meeting transcription failed ({err})");
                            }
                            task_results.enqueue(
                                "I saved the raw meeting audio, but ran into an error summarizing it."
                                    .into(),
                                Some("meeting summary".into()),
                                false,
                            );
                        }
                    },
                    PlaudMsg::InstantNotice {
                        summary,
                        topic,
                        session,
                    } => {
                        app_turns::note_notice(&summary, session);
                        if let Some(n) = session {
                            touched_sessions.insert(n);
                        }
                        if json {
                            let _ = print_json(&serde_json::json!({
                                "type": "plaud.instant_notice",
                                "session": session,
                                "summary": summary,
                            }));
                        } else {
                            eprintln!("Jimmy (instant): {summary}");
                        }
                        if let Some(t) = &tray {
                            let s_copy = summary.clone();
                            t.update(move |st| st.last_summary = Some(s_copy));
                        }
                        task_results.enqueue(summary, topic, false);
                    }
                    PlaudMsg::PlexaUpdate(update) => {
                        // Persist `needs_you` go-aheads immediately on disk so
                        // even a service restart or interruption never drops them —
                        // EXCEPT if the user explicitly dismissed this session's
                        // current prompt ("stop bringing it up"), in which case
                        // skip duplicate `NeedsYou` alerts until a new turn starts.
                        if update.kind == PlexaEventKind::NeedsYou {
                            if unresolved.is_dismissed_active(update.session_number) {
                                continue;
                            }
                            let detail_text = if update.detail.trim().is_empty() {
                                format!("Waiting on your input in {}", update.title)
                            } else {
                                update.detail.clone()
                            };
                            // Only what was read from the session itself; the
                            // rest is recorded once it has been checked.
                            if update.origin.verified {
                                let _ = unresolved.record_update(&update, &detail_text);
                            }
                            let open_unresolved = unresolved.open_count();
                            if let Some(t) = &tray {
                                t.update(move |s| s.unresolved_count = open_unresolved);
                            }
                        }
                        let unwanted = if updates_muted {
                            Some("updates are muted")
                        } else if update_scope == UpdateScope::Touched
                            && !touched_sessions.contains(&update.session_number)
                        {
                            Some("it is about a session you haven't talked about")
                        } else {
                            None
                        };
                        if let Some(reason) = unwanted {
                            log_skip(&action_log, None, &update, reason, json);
                            continue;
                        }
                        let now = Instant::now();
                        let busy = exchange.blocks_updates(now);
                        if !updates.enqueue(update, now) {
                            continue;
                        }
                        let queued = updates.len();
                        if let Some(t) = &tray {
                            t.update(move |s| s.queued_updates = queued);
                        }
                        if busy
                            && !json
                            && let Some(last) = updates.pending.back()
                        {
                            eprintln!(
                                "jimmy: queued Plexa update #{} {} ({:?}) until exchange finishes ({queued} queued)",
                                last.update.session_number, last.update.project_name, last.update.kind
                            );
                        }
                    }
                    PlaudMsg::Event { event, audio, info } => match event {
                        ServerEvent::Ready { .. } => {
                            ready_announced = true;
                            sync_hotwords(&brain, &mut last_hotwords, update_scope, mode, true);
                            if let Err(err) = brain.warm_up()
                                && !json
                            {
                                eprintln!("jimmy: operator warm-up deferred ({err:#})");
                            }
                            // Friendly one-time voice greeting for brand-new zero-config users
                            // (skipped automatically on existing vaults so background restarts stay quiet).
                            let welcome_marker = brain.vault().root().join(".welcomed");
                            let has_existing_notes = brain
                                .vault()
                                .list(None, 1)
                                .map(|v| !v.is_empty())
                                .unwrap_or(false);
                            if !welcome_marker.is_file() {
                                let _ = fs::write(&welcome_marker, "1\n");
                                if !has_existing_notes && !no_tts && !json {
                                    let greeting = brain.first_run_greeting(&wake_phrase);
                                    eprintln!("Jimmy (welcome): {greeting}");
                                    exchange.jimmy_speaking = true;
                                    announce(&send, greeting);
                                }
                            }
                            if let Some(period) = refresh_every {
                                next_refresh = Instant::now() + period;
                            }
                        }
                        ServerEvent::Wake { phrase, .. } => {
                            let now = Instant::now();
                            let mut did_interrupt = false;
                            if let Some(mut rep) = active_reply.take() {
                                rep.record_interruption(now);
                                paused_reply = Some(rep);
                                did_interrupt = true;
                            }
                            if task_results.interrupt_in_flight(now) {
                                did_interrupt = true;
                            }
                            if let Some(saved) = updates.interrupt_in_flight(now) {
                                did_interrupt = true;
                                record_update_log(
                                    &action_log,
                                    &saved.log_id,
                                    &saved.update,
                                    saved.progress.as_ref().map(|p| p.full_text.clone()),
                                    ActionStatus::Interrupted,
                                );
                                let (num, proj) =
                                    (saved.update.session_number, saved.update.project_name.clone());
                                let word_pos = saved.progress.as_ref().map_or(0, |p| p.spoken_words);
                                let queued = updates.len();
                                if let Some(t) = &tray {
                                    t.update(move |s| {
                                        s.queued_updates = queued;
                                        s.flags.interrupted = true;
                                    });
                                }
                                if !json {
                                    eprintln!(
                                        "jimmy: interrupted proactive update #{num} {proj} at word {word_pos} — saved position to resume ({queued} queued)"
                                    );
                                }
                            }
                            if did_interrupt {
                                interrupt_flash_until = Some(now + Duration::from_secs(3));
                            }
                            exchange.on_user_start();
                            if let Some(t) = &tray {
                                t.update(move |s| {
                                    s.activity = TrayActivity::Hearing;
                                    s.flags.turn_open = true;
                                    s.flags.transcribing = true;
                                    s.flags.follow_up = false;
                                    if did_interrupt {
                                        s.flags.interrupted = true;
                                        s.flags.speaking = false;
                                    }
                                });
                            }
                            if !json {
                                eprintln!("jimmy: heard \"{phrase}\" — listening...");
                            }
                        }
                        ServerEvent::SpeechStart { .. } => {
                            let now = Instant::now();
                            let mut did_interrupt = false;
                            if let Some(mut rep) = active_reply.take() {
                                rep.record_interruption(now);
                                paused_reply = Some(rep);
                                did_interrupt = true;
                            }
                            if task_results.interrupt_in_flight(now) {
                                did_interrupt = true;
                            }
                            if let Some(saved) = updates.interrupt_in_flight(now) {
                                did_interrupt = true;
                                record_update_log(
                                    &action_log,
                                    &saved.log_id,
                                    &saved.update,
                                    saved.progress.as_ref().map(|p| p.full_text.clone()),
                                    ActionStatus::Interrupted,
                                );
                                let (num, proj) =
                                    (saved.update.session_number, saved.update.project_name.clone());
                                let word_pos = saved.progress.as_ref().map_or(0, |p| p.spoken_words);
                                let queued = updates.len();
                                if let Some(t) = &tray {
                                    t.update(move |s| {
                                        s.queued_updates = queued;
                                        s.flags.interrupted = true;
                                    });
                                }
                                if !json {
                                    eprintln!(
                                        "jimmy: interrupted proactive update #{num} {proj} at word {word_pos} — saved position to resume ({queued} queued)"
                                    );
                                }
                            }
                            if did_interrupt {
                                interrupt_flash_until = Some(now + Duration::from_secs(3));
                            }
                            exchange.on_user_start();
                            if let Some(t) = &tray {
                                t.update(move |s| {
                                    s.activity = TrayActivity::Hearing;
                                    s.flags.turn_open = true;
                                    s.flags.transcribing = true;
                                    s.flags.follow_up = false;
                                    if did_interrupt {
                                        s.flags.interrupted = true;
                                        s.flags.speaking = false;
                                    }
                                });
                            }
                        }
                        ServerEvent::SpeechEnd { .. } => {
                            exchange.on_user_end(Instant::now());
                            if let Some(t) = &tray {
                                t.update(|s| {
                                    s.flags.turn_open = false;
                                    s.flags.transcribing = false;
                                });
                            }
                        }
                        ServerEvent::Error { .. } => {
                            exchange.on_stt_error();
                            if let Some(t) = &tray {
                                t.update(|s| {
                                    s.flags.turn_open = false;
                                    s.flags.transcribing = false;
                                });
                            }
                        }
                        ServerEvent::SpeakStart { .. } => {
                            let now = Instant::now();
                            updates.mark_playback_started(now);
                            task_results.mark_playback_started(now);
                            if let Some(rep) = &mut active_reply {
                                rep.mark_started(now);
                            }
                            exchange.on_speak_start();
                            if let Some(t) = &tray {
                                t.update(|s| {
                                    s.activity = TrayActivity::Speaking;
                                    s.flags.speaking = true;
                                    s.flags.follow_up = false;
                                });
                            }
                        }
                        ServerEvent::SpeakEnd { reason, .. } => {
                            let now = Instant::now();
                            if reason == EndReason::Done {
                                if let Some(rep) = active_reply.take() {
                                    last_spoken = Some(rep.full_text);
                                }
                                if let Some(delivered_task) = task_results.mark_delivered() {
                                    last_spoken = Some(delivered_task);
                                }
                                if let Some(delivered) = updates.mark_delivered(now) {
                                    record_update_log(
                                        &action_log,
                                        &delivered.log_id,
                                        &delivered.update,
                                        Some(delivered.progress.full_text.clone()),
                                        ActionStatus::Delivered,
                                    );
                                    last_spoken = Some(delivered.progress.full_text);
                                }
                            } else {
                                if let Some(mut rep) = active_reply.take() {
                                    rep.record_interruption(now);
                                    paused_reply = Some(rep);
                                }
                                task_results.interrupt_in_flight(now);
                                if let Some(saved) = updates.interrupt_in_flight(now) {
                                    record_update_log(
                                        &action_log,
                                        &saved.log_id,
                                        &saved.update,
                                        saved.progress.as_ref().map(|p| p.full_text.clone()),
                                        ActionStatus::Interrupted,
                                    );
                                    let (num, proj) = (
                                        saved.update.session_number,
                                        saved.update.project_name.clone(),
                                    );
                                    let word_pos =
                                        saved.progress.as_ref().map_or(0, |p| p.spoken_words);
                                    let queued = updates.len();
                                    if let Some(t) = &tray {
                                        t.update(move |s| {
                                            s.queued_updates = queued;
                                            s.flags.interrupted = true;
                                        });
                                    }
                                    if !json {
                                        eprintln!(
                                            "jimmy: proactive update #{num} {proj} paused at word {word_pos} ({reason:?}) — saved to resume ({queued} queued)"
                                        );
                                    }
                                }
                                interrupt_flash_until = Some(now + Duration::from_secs(3));
                            }
                            let open_followup = exchange.on_speak_end(
                                now,
                                reason,
                                mode,
                                followup_ms,
                                mic_muted.load(Ordering::Acquire),
                                !updates.is_empty(),
                            );
                            let still_interrupted = updates.has_interrupted()
                                || task_results.has_interrupted()
                                || paused_reply.is_some()
                                || interrupt_flash_until.is_some_and(|u| now < u);
                            if let Some(t) = &tray {
                                let next = if open_followup {
                                    TrayActivity::FollowUp
                                } else {
                                    TrayActivity::Listening
                                };
                                t.update(move |s| {
                                    s.activity = next;
                                    s.flags.speaking = false;
                                    s.flags.follow_up = open_followup;
                                    s.flags.interrupted = still_interrupted;
                                });
                            }
                            if !json {
                                if open_followup {
                                    if !updates.is_empty()
                                        && exchange.kind == Some(ExchangeKind::Ongoing)
                                    {
                                        eprintln!(
                                            "jimmy: follow-up window open ({}s); holding {} queued update(s) until exchange finishes (up to {}s)...",
                                            followup_ms.div_ceil(1000),
                                            updates.len(),
                                            EXCHANGE_HOLD_SECS
                                        );
                                    } else {
                                        eprintln!(
                                            "jimmy: follow-up window open ({}s)...",
                                            followup_ms.div_ceil(1000)
                                        );
                                    }
                                } else if !updates.is_empty()
                                    && exchange.kind == Some(ExchangeKind::Ongoing)
                                {
                                    eprintln!(
                                        "jimmy: holding {} queued update(s) until exchange finishes (up to {}s)...",
                                        updates.len(),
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
                                    t.update(move |s| {
                                        s.activity = next;
                                        s.flags.turn_open = false;
                                        s.flags.transcribing = false;
                                    });
                                }
                                continue;
                            }
                            if !json {
                                match info {
                                    Some(info) => eprintln!("You ({}): {text}", describe_turn(info)),
                                    None => eprintln!("You: {text}"),
                                }
                            }
                            app_turns::note_heard(text);
                            last_user_voice_at = now;
                            let trust = turn_trust(info);
                            if is_bare_wake_phrase(text, &wake_phrase) {
                                const BARE_WAKE_REPLIES: &[&str] =
                                    &["Yes?", "Listening.", "What's up?", "Go ahead."];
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
                                        !updates.is_empty(),
                                    );
                                    if let Some(t) = &tray {
                                        t.update(|s| s.activity = TrayActivity::Listening);
                                    }
                                }
                                continue;
                            }
                            if let Some(cmd) = parse_local_voice_command(
                                text,
                                &wake_phrase,
                                !updates.is_empty()
                                    || !task_results.is_empty()
                                    || paused_reply.is_some(),
                            ) {
                                app_turns::note_command(&cmd);
                                match cmd {
                                    LocalVoiceCmd::DismissUnresolved { session, all }
                                        if all
                                            || session.is_some()
                                            || unresolved.open_count() > 0
                                            || !last_reminded_unresolved.is_empty() =>
                                    {
                                        let reply = if all {
                                            let n = unresolved
                                                .dismiss_all("dismissed by user voice command")
                                                .unwrap_or(0);
                                            updates.purge_all_needs_you();
                                            last_reminded_unresolved.clear();
                                            if n > 0 {
                                                format!(
                                                    "Done, dismissed {n} unresolved {}. I won't bring {} up again.",
                                                    if n == 1 { "item" } else { "items" },
                                                    if n == 1 { "it" } else { "them" }
                                                )
                                            } else {
                                                "All clear — there are no open unresolved items."
                                                    .into()
                                            }
                                        } else if let Some(num) = session {
                                            let _ = unresolved.dismiss(
                                                num,
                                                "dismissed by user voice command",
                                            );
                                            updates.purge_session(num, true);
                                            last_reminded_unresolved.retain(|&x| x != num);
                                            format!(
                                                "Got it, dismissed session {num} — I won't bring it up again."
                                            )
                                        } else {
                                            let targets: Vec<u32> = if !last_reminded_unresolved
                                                .is_empty()
                                            {
                                                std::mem::take(&mut last_reminded_unresolved)
                                            } else {
                                                unresolved
                                                    .list(false)
                                                    .unwrap_or_default()
                                                    .into_iter()
                                                    .map(|i| i.session_number)
                                                    .collect()
                                            };
                                            for &num in &targets {
                                                let _ = unresolved.dismiss(
                                                    num,
                                                    "dismissed by user voice command",
                                                );
                                                updates.purge_session(num, true);
                                            }
                                            match targets.as_slice() {
                                                [] => "All clear — nothing is unresolved right now."
                                                    .into(),
                                                [only] => format!(
                                                    "Got it, dismissed session {only} — I won't bring it up again."
                                                ),
                                                many => format!(
                                                    "Got it, dismissed {} unresolved items — I won't bring them up again.",
                                                    many.len()
                                                ),
                                            }
                                        };
                                        let remaining = unresolved.open_count();
                                        let queued = updates.len();
                                        if let Some(t) = &tray {
                                            t.update(move |s| {
                                                s.unresolved_count = remaining;
                                                s.queued_updates = queued;
                                                s.activity = TrayActivity::Listening;
                                            });
                                        }
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.unresolved_dismissed",
                                                "remaining": remaining,
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy (dismissed): {reply}");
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
                                                !updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::DismissUnresolved { .. } => {}
                                    LocalVoiceCmd::ResetContext => {
                                        let cleared_updates = updates.len();
                                        updates.clear();
                                        paused_reply = None;
                                        let pruned_unres = unresolved
                                            .prune_stale_now(DEFAULT_UNRESOLVED_STALE_SECS)
                                            .unwrap_or(0);
                                        brain.reset_context();
                                        let _ = brain.warm_up();
                                        context_dirty = false;
                                        exchange.reset_idle();
                                        let remaining = unresolved.open_count();
                                        if let Some(t) = &tray {
                                            t.update(move |s| {
                                                s.queued_updates = 0;
                                                s.unresolved_count = remaining;
                                                s.flags.interrupted = false;
                                                s.activity = TrayActivity::Listening;
                                            });
                                        }
                                        let reply = if cleared_updates > 0 || pruned_unres > 0 {
                                            format!(
                                                "Cleared {cleared_updates} queued {} and reset my context — ready for what's happening now.",
                                                if cleared_updates == 1 { "update" } else { "updates" }
                                            )
                                        } else {
                                            "Context cleared and refreshed — ready for what's happening now."
                                                .into()
                                        };
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.gc",
                                                "cleared_updates": cleared_updates,
                                                "pruned_unresolved": pruned_unres,
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy (GC): {reply}");
                                        }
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
                                                false,
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::HoldOn => {
                                        // User interrupted to pause Jimmy and gather their thought;
                                        // hold any queued updates for up to 90s while they speak.
                                        exchange.on_user_turn_complete(false);
                                        let reply = "Paused, go ahead.";
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.hold",
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy (hold): {reply}");
                                        }
                                        if !no_tts {
                                            exchange.mark_speak_queued(Instant::now());
                                            send(ClientEvent::SpeakAppend {
                                                text: reply.to_owned(),
                                                turn: None,
                                            });
                                            send(ClientEvent::SpeakFlush { turn: None });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !updates.is_empty(),
                                            );
                                            if let Some(t) = &tray {
                                                t.update(|s| s.activity = TrayActivity::Listening);
                                            }
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::StopTalking => {
                                        // Drop what was cut off for good and stay quiet. The
                                        // user heard enough of it to decide that.
                                        paused_reply = None;
                                        task_results.drop_interrupted();
                                        for dropped in updates.drop_interrupted(now) {
                                            record_update_log(
                                                &action_log,
                                                &dropped.log_id,
                                                &dropped.update,
                                                dropped
                                                    .progress
                                                    .as_ref()
                                                    .map(|p| p.full_text.clone()),
                                                ActionStatus::Delivered,
                                            );
                                        }
                                        // "Cancel" and "never mind" are also a no to what
                                        // Jimmy just asked to confirm.
                                        if calls_off(&held_actions, text) && !json {
                                            eprintln!("jimmy: dropped what needed a confirmation");
                                        }
                                        exchange.reset_idle();
                                        let queued = updates.len();
                                        if let Some(t) = &tray {
                                            t.update(move |s| {
                                                s.queued_updates = queued;
                                                s.activity = TrayActivity::Listening;
                                                s.flags.interrupted = false;
                                            });
                                        }
                                        if !json {
                                            eprintln!("jimmy: stopped talking");
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::RepeatLast => {
                                        exchange.on_repeat_last();
                                        let (reply, had_last) = match &last_spoken {
                                            Some(prev) => (prev.clone(), true),
                                            None => (
                                                "I haven't said anything yet.".to_owned(),
                                                false,
                                            ),
                                        };
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.repeat",
                                                "repeated": had_last,
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy (repeat): {reply}");
                                        }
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
                                                !updates.is_empty(),
                                            );
                                            if let Some(t) = &tray {
                                                t.update(|s| s.activity = TrayActivity::Listening);
                                            }
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::DeliverUpdates => {
                                        if let Some(mut rep) = paused_reply.take() {
                                            let spoken = rep.prepare_next_utterance("Back to that");
                                            if !json {
                                                eprintln!("Jimmy (resuming): {spoken}");
                                            }
                                            if !no_tts {
                                                active_reply = Some(rep);
                                                exchange.jimmy_speaking = true;
                                                send(ClientEvent::SpeakAppend {
                                                    text: spoken,
                                                    turn: Some(turn),
                                                });
                                                send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                            } else {
                                                last_spoken = Some(rep.full_text);
                                            }
                                            continue;
                                        }
                                        if !json {
                                            eprintln!(
                                                "jimmy: resuming/flushing {} queued update(s) on request",
                                                updates.len()
                                            );
                                        }
                                        exchange.reset_idle();
                                        continue;
                                    }
                                    LocalVoiceCmd::ThankYou => {
                                        const THANK_YOU_REPLIES: &[&str] = &[
                                            "You're welcome.",
                                            "Anytime.",
                                            "No problem.",
                                            "Happy to help.",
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
                                            exchange.mark_speak_queued(Instant::now());
                                            send(ClientEvent::SpeakAppend {
                                                text: reply.to_owned(),
                                                turn: None,
                                            });
                                            send(ClientEvent::SpeakFlush { turn: None });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !updates.is_empty(),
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
                                            exchange.mark_speak_queued(Instant::now());
                                            send(ClientEvent::SpeakAppend {
                                                text: reply.to_owned(),
                                                turn: None,
                                            });
                                            send(ClientEvent::SpeakFlush { turn: None });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::FinishExchange => {
                                        exchange.on_explicit_wrap_up();
                                        let reply = if !updates.is_empty() {
                                            "All set — catching you up."
                                        } else {
                                            "All set."
                                        };
                                        if !json {
                                            eprintln!("Jimmy: {reply}");
                                        }
                                        if !no_tts {
                                            exchange.mark_speak_queued(Instant::now());
                                            send(ClientEvent::SpeakAppend {
                                                text: reply.to_owned(),
                                                turn: None,
                                            });
                                            send(ClientEvent::SpeakFlush { turn: None });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::SetAutoPilot(enabled) => {
                                        // Anyone may turn it off, but a voice from the
                                        // television must not turn it on.
                                        let refused = enabled && trust != TurnTrust::Deliberate;
                                        let saved = if refused {
                                            Ok(())
                                        } else {
                                            auto_pilot_switch.set(enabled, "voice")
                                        };
                                        sync_auto_pilot(
                                            &auto_pilot_switch,
                                            &mut auto_pilot,
                                            &mut brain,
                                            &tray,
                                        );
                                        if let Some(t) = &tray {
                                            t.update(|s| s.activity = TrayActivity::Listening);
                                        }
                                        let reply = if refused {
                                            "Say my name first to turn auto-pilot on."
                                        } else if saved.is_err() {
                                            "I couldn't save that, so auto-pilot stays as it was."
                                        } else if enabled {
                                            "Auto-pilot is on. I'll answer routine prompts and nudge agents that stop early. Anything like a push, a deploy or a deletion still waits for you."
                                        } else {
                                            "Auto-pilot is off. I'll leave agent prompts to you."
                                        };
                                        if json {
                                            let _ = print_json(&serde_json::json!({
                                                "type": "plaud.auto_pilot",
                                                "enabled": enabled,
                                                "reply": reply,
                                            }));
                                        } else {
                                            eprintln!("Jimmy: {reply}");
                                        }
                                        exchange.on_user_turn_complete(true);
                                        if !no_tts {
                                            exchange.mark_speak_queued(Instant::now());
                                            send(ClientEvent::SpeakAppend {
                                                text: reply.to_owned(),
                                                turn: None,
                                            });
                                            send(ClientEvent::SpeakFlush { turn: None });
                                        } else {
                                            exchange.on_speak_end(
                                                Instant::now(),
                                                EndReason::Done,
                                                mode,
                                                followup_ms,
                                                mic_muted.load(Ordering::Acquire),
                                                !updates.is_empty(),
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
                                            updates.clear();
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
                                                !updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::InterruptSession {
                                        session,
                                        clear_queue,
                                    } if brain.is_plexa_enabled() => {
                                        if dry_run {
                                            let reply = format!(
                                                "Dry-run mode is on, so I didn't interrupt session {session}."
                                            );
                                            if !json {
                                                eprintln!("Jimmy (dry-run): {reply}");
                                            }
                                            exchange.on_user_turn_complete(true);
                                            if !no_tts {
                                                exchange.jimmy_speaking = true;
                                                send(ClientEvent::SpeakAppend {
                                                    text: reply,
                                                    turn: Some(turn),
                                                });
                                                send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                            }
                                            continue;
                                        }
                                        let plexa_bin = brain.plexa_bin();
                                        let done_tx = self_tx.clone();
                                        let log = action_log.clone();
                                        let raw = text.to_owned();
                                        let ts_ms = std::time::SystemTime::now()
                                            .duration_since(std::time::UNIX_EPOCH)
                                            .unwrap_or_default()
                                            .as_millis();
                                        let req_id = format!("int-{ts_ms}-{session}");
                                        if !json {
                                            eprintln!(
                                                "jimmy: instant interrupt session #{session}{}",
                                                if clear_queue { " (+ clear queue)" } else { "" }
                                            );
                                        }
                                        thread::Builder::new()
                                            .name(format!("jimmy-instant-interrupt-{session}"))
                                            .spawn(move || {
                                                let client = CliPlexaClient::new(plexa_bin);
                                                let mut entry =
                                                    ActionLogEntry::new_user_request(&req_id, &raw);
                                                entry.id = req_id.clone();
                                                entry.target_sessions = vec![session];
                                                let summary = match interrupt_and_send_with_retry(
                                                    &client,
                                                    session,
                                                    None,
                                                    None,
                                                    clear_queue,
                                                    DEFAULT_INTERRUPT_POLL,
                                                    DEFAULT_INTERRUPT_WAIT,
                                                ) {
                                                    Ok(rep) => {
                                                        entry.status = ActionStatus::Sent;
                                                        entry.commands = rep.commands;
                                                        entry.reply =
                                                            Some(rep.spoken_summary.clone());
                                                        let _ = log.upsert(entry);
                                                        rep.spoken_summary
                                                    }
                                                    Err(err) => {
                                                        let msg = format!(
                                                            "Couldn't interrupt session {session}: {err:#}"
                                                        );
                                                        entry.status = ActionStatus::Failed;
                                                        entry.error = Some(msg.clone());
                                                        let _ = log.upsert(entry);
                                                        msg
                                                    }
                                                };
                                                let _ = done_tx.send(PlaudMsg::InstantNotice {
                                                    summary,
                                                    topic: Some(format!("session {session}")),
                                                    session: Some(session),
                                                });
                                            })
                                            .ok();
                                        let ack = if clear_queue {
                                            format!(
                                                "Interrupting session {session} and clearing its queue."
                                            )
                                        } else {
                                            format!("Interrupting session {session}.")
                                        };
                                        exchange.on_user_turn_complete(true);
                                        if !no_tts {
                                            exchange.jimmy_speaking = true;
                                            send(ClientEvent::SpeakAppend {
                                                text: ack,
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
                                                !updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::InterruptSession { .. } => {}
                                    LocalVoiceCmd::StartMeeting { with } => {
                                        let reply = if active_meeting.is_some() {
                                            "I'm already recording a meeting. Say stop meeting whenever you're done."
                                                .to_owned()
                                        } else {
                                            begin_meeting_recording(
                                                &mut active_meeting,
                                                brain.vault().root(),
                                                &mic_tap,
                                                with,
                                                &tray,
                                                json,
                                            )
                                        };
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
                                                !updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                    LocalVoiceCmd::StopMeeting => {
                                        let reply = if active_meeting.is_none() {
                                            "I'm not recording a meeting right now.".to_owned()
                                        } else {
                                            finish_meeting_recording(
                                                &mut active_meeting,
                                                &brain,
                                                &meeting_transcriber,
                                                &self_tx,
                                                &tray,
                                                json,
                                            )
                                        };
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
                                                !updates.is_empty(),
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
                                                !updates.is_empty(),
                                            );
                                        }
                                        continue;
                                    }
                                }
                            }
                            if let Some(t) = &tray {
                                t.update(|s| {
                                    s.activity = TrayActivity::Thinking;
                                    s.flags.turn_open = false;
                                    s.flags.transcribing = false;
                                    s.flags.voice_thinking = true;
                                    s.flags.follow_up = false;
                                });
                            }
                            // A decision about a held action is answered at once.
                            let skip_ack = is_casual_backchannel_utterance(text)
                                || only_agrees(text)
                                || !matches!(
                                    held_actions.resolve_voice(text, trust),
                                    Ok(VoiceApproval::NotAnApproval) | Err(_)
                                );
                            let played_ack = if !no_tts && !skip_ack {
                                let ack = pick_canned_ack(text, ack_idx);
                                ack_idx = ack_idx.wrapping_add(1);
                                if !json {
                                    eprintln!("Jimmy (ack): {ack}");
                                }
                                // Trailing space lets Chunker speak the short thinking cue
                                // immediately without SpeakFlush so the real reply queues
                                // cleanly onto the same open turn.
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
                                Some((CancelKind::UserTurn, cancel.clone()));
                            let result = handle_turn(
                                &mut brain,
                                turn,
                                audio.as_deref(),
                                text,
                                trust,
                                played_ack,
                                &cancel,
                                no_tts,
                                json,
                                &send,
                            );
                            app_turns::note_replied(&result);
                            if !result.touched.is_empty() {
                                task_results.expect_news();
                            }
                            touched_sessions.extend(result.touched);
                            *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = None;
                            if result.cancelled {
                                exchange.jimmy_speaking = false;
                                exchange.awaiting_final_until = None;
                            } else {
                                if let Some(spoken) = result.spoken_reply {
                                    last_spoken = Some(spoken.clone());
                                    if !no_tts {
                                        let mut prog = SpokenProgress::new(spoken, None);
                                        prog.mark_started(Instant::now());
                                        active_reply = Some(prog);
                                        paused_reply = None;
                                    }
                                } else if played_ack && !no_tts {
                                    // Never leave the user hanging in dead silence after
                                    // already playing a thinking cue like "One moment."!
                                    let closeout = "All good.".to_owned();
                                    if !json {
                                        eprintln!("Jimmy (canned): {closeout}");
                                    }
                                    app_turns::note_said(&closeout);
                                    last_spoken = Some(closeout.clone());
                                    send(ClientEvent::SpeakAppend {
                                        text: closeout,
                                        turn: Some(turn),
                                    });
                                    send(ClientEvent::SpeakFlush { turn: Some(turn) });
                                }
                                exchange.on_user_turn_complete(result.exchange_complete);
                            }
                            let keep_speaking = !no_tts
                                && !result.cancelled
                                && (played_ack || result.summary.is_some());
                            if keep_speaking {
                                exchange.jimmy_speaking = true;
                            } else if !result.cancelled {
                                exchange.on_speak_end(
                                    Instant::now(),
                                    EndReason::Done,
                                    mode,
                                    followup_ms,
                                    mic_muted.load(Ordering::Acquire),
                                    !updates.is_empty(),
                                );
                            }
                            let pending_tasks = brain.pending_task_count();
                            let open_unresolved = unresolved.open_count();
                            last_activity_at = Instant::now();
                            last_context_activity_at = Instant::now();
                            context_dirty = true;
                            if let Some(t) = &tray {
                                t.update(move |s| {
                                    s.queued_tasks = pending_tasks;
                                    s.unresolved_count = open_unresolved;
                                    s.flags.voice_thinking = false;
                                    s.flags.action_acting = pending_tasks > 0;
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

        // 2. Expire follow-up / conversation hold / interrupt-flash timers.
        let now = Instant::now();
        let mut tray_flag_expired = false;
        let (followup_expired, recovered_speaking) = exchange.expire(now);
        if followup_expired || recovered_speaking {
            tray_flag_expired = true;
        }
        if recovered_speaking {
            active_reply = None;
            // Nobody knows whether this was heard. Saying it again beats losing it.
            if let Some(saved) = updates.interrupt_in_flight(now) {
                record_update_log(
                    &action_log,
                    &saved.log_id,
                    &saved.update,
                    saved.progress.as_ref().map(|p| p.full_text.clone()),
                    ActionStatus::Interrupted,
                );
            }
            task_results.interrupt_in_flight(now);
            if !json {
                eprintln!(
                    "jimmy: recovered wedged speaking state (SpeakStart/SpeakEnd missing) — releasing queued updates & watchdog"
                );
            }
            if let Some(t) = &tray {
                t.update(|s| {
                    s.flags.speaking = false;
                    if s.activity == TrayActivity::Speaking {
                        s.activity = TrayActivity::Listening;
                    }
                });
            }
        }
        if interrupt_flash_until.is_some_and(|u| now >= u) {
            interrupt_flash_until = None;
            tray_flag_expired = true;
        }
        if tray_flag_expired
            && let Some(t) = &tray
        {
            let still_interrupted = updates.has_interrupted()
                || task_results.has_interrupted()
                || paused_reply.is_some()
                || interrupt_flash_until.is_some();
            let follow_open = exchange.followup_until.is_some_and(|u| now < u);
            t.update(move |s| {
                s.flags.follow_up = follow_open;
                s.flags.interrupted = still_interrupted;
                if !follow_open && s.activity == TrayActivity::FollowUp {
                    s.activity = TrayActivity::Listening;
                }
            });
        }

        // 2a. Periodic Garbage Collection (every 60s):
        //     - Expire stale queued proactive updates (>10m normal / >20m interrupted).
        //     - Expire stale unresolved items (>2h old) & prune old history.
        //     - Auto-recycle Voice Jimmy's LLM context after 15m of idle silence
        //       so old conversations never bleed into what is happening right now.
        if now.saturating_duration_since(last_gc_at) >= GC_INTERVAL {
            last_gc_at = now;
            let dropped_updates = updates.prune_stale(now);
            for (item, reason) in updates.dropped.drain(..) {
                log_skip(&action_log, Some(&item.log_id), &item.update, reason, true);
            }
            let pruned_unres = unresolved
                .prune_stale_now(DEFAULT_UNRESOLVED_STALE_SECS)
                .unwrap_or(0);
            if dropped_updates > 0 || pruned_unres > 0 {
                let queued = updates.len();
                let open_unres = unresolved.open_count();
                if let Some(t) = &tray {
                    t.update(move |s| {
                        s.queued_updates = queued;
                        s.unresolved_count = open_unres;
                    });
                }
                if !json {
                    eprintln!(
                        "jimmy: GC pruned {dropped_updates} stale queued update(s) and {pruned_unres} stale unresolved item(s)"
                    );
                }
            }
            if context_dirty
                && active_meeting.is_none()
                && !exchange.blocks_updates(now)
                && updates.is_empty()
                && updates.in_flight.is_none()
                && task_results.is_empty()
                && task_results.in_flight.is_none()
                && last_context_activity_at.elapsed() >= Duration::from_secs(IDLE_CONTEXT_GC_SECS)
            {
                brain.reset_context();
                let _ = brain.warm_up();
                context_dirty = false;
                if !json {
                    eprintln!(
                        "jimmy: GC recycled idle Voice Jimmy context after {}m quiet gap",
                        IDLE_CONTEXT_GC_SECS / 60
                    );
                }
            }
        }

        // 2b. Apply staged app self-update only when completely idle (and never mid-meeting!).
        if install_app_update_when_idle
            && active_meeting.is_none()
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

        // 2c. Deliver high-priority spoken results from Action Jimmy (answers
        //     to inspections Ryan explicitly asked for, or failure/ambiguity
        //     alerts) as soon as neither Ryan nor Jimmy is actively speaking.
        let line_busy = exchange.user_speaking
            || exchange.jimmy_speaking
            || exchange.awaiting_final_until.is_some_and(|u| now < u);
        // Stay completely quiet during an active meeting recording so Jimmy
        // never talks over a Discord call or live conversation.
        let meeting_quiet = active_meeting.is_some();
        if !line_busy
            && !meeting_quiet
            && task_results.in_flight.is_none()
            && updates.in_flight.is_none()
            && let Some(mut item) = task_results.pop_next()
        {
            let spoken = item.progress.prepare_next_utterance("Back to that check");
            if !json {
                eprintln!("Jimmy (from Action Jimmy): {spoken}");
            }
            exchange.kind = Some(if item.needs_user {
                ExchangeKind::Ongoing
            } else {
                ExchangeKind::Completed
            });
            if !no_tts {
                // The user can answer right away if they asked a moment ago.
                // Later on it is an announcement like any other.
                let expected = item.needs_user || last_user_voice_at.elapsed() < EXPECTS_ANSWER;
                task_results.mark_speaking(item);
                exchange.jimmy_speaking = true;
                if expected {
                    send(ClientEvent::SpeakAppend {
                        text: spoken,
                        turn: None,
                    });
                    send(ClientEvent::SpeakFlush { turn: None });
                } else {
                    exchange.on_proactive_start();
                    announce(&send, spoken);
                }
            } else {
                last_spoken = Some(item.progress.full_text);
            }
            continue;
        }

        // 3. Deliver one queued proactive update only when no user/Jimmy
        //    exchange is active, no speech is playing, no prior update or task
        //    result is in flight/queued, and no follow-up/hold window is open.
        //    Backend updates can NEVER interrupt TTS playback — only user speech can.
        if !exchange.blocks_updates(now)
            && !meeting_quiet
            && updates.in_flight.is_none()
            && task_results.is_empty()
            && task_results.in_flight.is_none()
            && !updates_muted
            && let Some(mut item) = updates.pop_next()
        {
            let queued = updates.len();
            if let Some(t) = &tray {
                t.update(move |s| s.queued_updates = queued);
            }
            // Pre-delivery freshness & live truth gate: NEVER announce an expired
            // alert, a ghost `needs_you` ("sign in") that already settled to idle,
            // a dismissed session, or a stale hours-old idle `Finished` replay!
            let max_age = if item.was_interrupted {
                MAX_INTERRUPTED_UPDATE_AGE
            } else {
                MAX_QUEUED_UPDATE_AGE
            };
            let mut drop_reason = None;
            if now.saturating_duration_since(item.enqueued_at) >= max_age {
                drop_reason = Some("it waited too long for a quiet moment".to_owned());
            } else if item.update.kind == PlexaEventKind::NeedsYou
                && unresolved.is_dismissed_active(item.update.session_number)
            {
                drop_reason = Some("you dismissed it".to_owned());
            } else if brain.is_plexa_enabled() {
                let client = CliPlexaClient::new(brain.plexa_bin());
                if let Ok(live_sessions) = client.list_sessions() {
                    match verify_update(&client, &live_sessions, &item.update, stale_hours) {
                        Ok(live) => {
                            item.update.session_number = live.session.number;
                            // Always the live prompt, never stale cached text.
                            if let Some(prompt) = &live.prompt {
                                item.update.detail = live.detail;
                                item.update.origin.verified = true;
                                item.update.origin.subject = prompt.id.map(|id| id.to_string());
                                let _ = unresolved.record_update(&item.update, &item.update.detail);
                            }
                        }
                        Err(why) => drop_reason = Some(why),
                    }
                }
            }
            if let Some(reason) = drop_reason {
                log_skip(&action_log, Some(&item.log_id), &item.update, &reason, json);
                continue;
            }
            // Resolve empty-detail poller events to the actual latest session
            // message BEFORE deduplication & LLM summarization so repeated
            // `session.finished` events with identical text are never read twice.
            if item.progress.is_none() {
                if item.update.detail.trim().is_empty() {
                    let plexa_bin = brain.plexa_bin();
                    if let Ok(Some(last)) = CliPlexaClient::new(plexa_bin)
                        .last_message(item.update.session_number, Some(&item.update.project))
                    {
                        item.update.detail = last;
                    }
                }
                if updates.is_already_delivered(&item.update) {
                    if !json {
                        eprintln!(
                            "jimmy: skipped duplicate Plexa update #{} {} ({:?}) — identical text already read aloud",
                            item.update.session_number,
                            item.update.project_name,
                            item.update.kind
                        );
                    }
                    continue;
                }
            }
            if !json {
                let pos_note = item
                    .progress
                    .as_ref()
                    .filter(|p| p.spoken_words > 0)
                    .map(|p| format!(" from word {}", p.spoken_words))
                    .unwrap_or_default();
                eprintln!(
                    "jimmy: {}Plexa update #{} {} ({:?}){pos_note}{}",
                    if item.was_interrupted {
                        "resuming interrupted "
                    } else {
                        ""
                    },
                    item.update.session_number,
                    item.update.project_name,
                    item.update.kind,
                    if queued > 0 {
                        format!(" ({queued} more queued)")
                    } else {
                        String::new()
                    }
                );
            }
            exchange.on_proactive_start();
            let mut skipped_because = "there was nothing worth saying".to_owned();

            let (interrupted_during_llm, progress_opt) = if let Some(mut prog) = item.progress.take()
            {
                // Resume from the exact saved playback position with 0 ms LLM cost!
                let spoken = prog.prepare_next_utterance("Back to that update");
                if json {
                    let _ = print_json(&serde_json::json!({
                        "type": "plaud.update",
                        "replayed": true,
                        "resumed_word": prog.spoken_words,
                        "kind": format!("{:?}", item.update.kind).to_ascii_lowercase(),
                        "session": item.update.session_number,
                        "project": item.update.project_name,
                        "summary": prog.full_text,
                    }));
                } else {
                    eprintln!(
                        "Plexa update (#{} {}): {spoken}",
                        item.update.session_number, item.update.project_name
                    );
                }
                if !no_tts {
                    announce(&send, spoken);
                }
                (false, Some(prog))
            } else {
                if let Some(t) = &tray {
                    t.update(|s| {
                        s.activity = TrayActivity::Thinking;
                        s.flags.voice_thinking = true;
                    });
                }
                let cancel = Arc::new(AtomicBool::new(false));
                *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some((CancelKind::ProactiveUpdate, cancel.clone()));
                let ryan_likely_awake =
                    last_user_voice_at.elapsed() < Duration::from_secs(45 * 60);
                sync_auto_pilot(&auto_pilot_switch, &mut auto_pilot, &mut brain, &tray);
                let mut quiet = None;
                let (mut summary, needs_go_ahead) = handle_proactive_update(
                    &mut brain,
                    &item.update,
                    &mut quiet,
                    ryan_likely_awake && !mic_muted.load(Ordering::Acquire),
                    &cancel,
                    no_tts,
                    json,
                    &send,
                );
                app_turns::note_update(&item.update, summary.as_deref(), needs_go_ahead);
                *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = None;
                if let Some(t) = &tray {
                    t.update(|s| s.flags.voice_thinking = false);
                }
                if needs_go_ahead
                    && let Some(ref sum_text) = summary
                {
                    let _ = unresolved.record_update(&item.update, sum_text);
                    let open_unresolved = unresolved.open_count();
                    if let Some(t) = &tray {
                        t.update(move |s| s.unresolved_count = open_unresolved);
                    }
                }
                let is_cancelled = cancel.load(Ordering::Acquire);
                if summary.is_none() && !is_cancelled {
                    match quiet {
                        Some(Quiet::Failed(err)) if !item.failed_once => {
                            if !json {
                                eprintln!("jimmy: update summary failed, trying again ({err})");
                            }
                            item.failed_once = true;
                            updates.requeue_from_summarizing(item);
                            exchange.kind = None;
                            continue;
                        }
                        Some(Quiet::Failed(err)) => {
                            if !json {
                                eprintln!("jimmy: update summary failed again ({err})");
                            }
                            // Better the bare fact than nothing at all.
                            let plain = plain_update(&item.update);
                            if !no_tts {
                                announce(&send, plain.clone());
                            }
                            summary = Some(plain);
                        }
                        Some(Quiet::ByChoice(why)) => skipped_because = why,
                        None => {}
                    }
                }
                let topic = Some(format!(
                    "{} session {}",
                    item.update.project_name.replace(['_', '-'], " "),
                    item.update.session_number
                ));
                (is_cancelled, summary.map(|text| SpokenProgress::new(text, topic)))
            };
            last_activity_at = Instant::now();

            if interrupted_during_llm {
                // User started talking while we were summarizing this update;
                // put it right back at the front so it delivers once the exchange ends.
                record_update_log(
                    &action_log,
                    &item.log_id,
                    &item.update,
                    item.progress.as_ref().map(|p| p.full_text.clone()),
                    ActionStatus::Interrupted,
                );
                updates.requeue_from_summarizing(item);
                let queued = updates.len();
                if let Some(t) = &tray {
                    t.update(move |s| {
                        s.queued_updates = queued;
                        s.flags.interrupted = true;
                    });
                }
            } else if let Some(prog) = progress_opt {
                let full_summary = prog.full_text.clone();
                if !no_tts {
                    // Stay in `in_flight` (`fully_delivered = false`) with position
                    // tracking until `SpeakEnd(Done)` confirms playback completed.
                    updates.mark_speaking(item.log_id, item.update, prog);
                    exchange.jimmy_speaking = true;
                } else {
                    updates.mark_speaking(item.log_id, item.update, prog);
                    if let Some(delivered) = updates.mark_delivered(Instant::now()) {
                        record_update_log(
                            &action_log,
                            &delivered.log_id,
                            &delivered.update,
                            Some(delivered.progress.full_text.clone()),
                            ActionStatus::Delivered,
                        );
                        last_spoken = Some(delivered.progress.full_text);
                    }
                    exchange.kind = None;
                }
                let keep_speaking = !no_tts;
                if let Some(t) = &tray {
                    t.update(move |s| {
                        if !keep_speaking {
                            s.activity = TrayActivity::Listening;
                        }
                        s.last_summary = Some(full_summary);
                    });
                }
            } else {
                updates.record_silent_skip(&item.update, Instant::now());
                log_skip(&action_log, Some(&item.log_id), &item.update, &skipped_because, json);
                exchange.kind = None;
                if let Some(t) = &tray {
                    t.update(|s| s.activity = TrayActivity::Listening);
                }
            }
            continue;
        }

        // 3b. Gently bring up open Unresolved / Pending-Go-Ahead items during
        //     quiet idle gaps between updates — ALWAYS re-verifying live Plexa
        //     state first so stale stored reminders NEVER fire once a session
        //     has moved on, closed, or resolved its prompt!
        if !exchange.blocks_updates(now)
            && !meeting_quiet
            && updates.is_empty()
            && updates.in_flight.is_none()
            && task_results.is_empty()
            && task_results.in_flight.is_none()
            && !updates_muted
            && !no_tts
            && !mic_muted.load(Ordering::Acquire)
            && last_activity_at.elapsed() >= Duration::from_secs(90)
            && let Ok(mut due) = unresolved.due_for_reminder_now(180, 300)
            && !due.is_empty()
        {
            if brain.is_plexa_enabled() {
                let client = CliPlexaClient::new(brain.plexa_bin());
                if let Ok(live_sessions) = client.list_sessions() {
                    let _ = unresolved.sync_with_sessions(&live_sessions);
                    let _ = unresolved.prune_stale_now(DEFAULT_UNRESOLVED_STALE_SECS);
                    due = unresolved.due_for_reminder_now(180, 300).unwrap_or_default();
                    due.retain(|item| {
                        let Some(live) = live_sessions
                            .iter()
                            .find(|s| s.number == item.session_number)
                        else {
                            return false;
                        };
                        if live.is_working() {
                            return false;
                        }
                        if item.from_needs_you {
                            if !live.needs_attention()
                                || !live.is_fresh_in_snapshot_now(
                                    &live_sessions,
                                    live_window_hours(stale_hours),
                                )
                            {
                                let _ = unresolved
                                    .expire(live.number, "expired (stale needs_you)");
                                return false;
                            }
                            let proj = {
                                let p = live.project_path();
                                (!p.is_empty()).then_some(p)
                            };
                            match client.pending_prompt(live.number, proj) {
                                Ok(PendingPrompt::Asking(_)) => {}
                                Ok(PendingPrompt::None) => {
                                    let _ = unresolved
                                        .expire(live.number, "live prompt no longer active");
                                    return false;
                                }
                                // Not known to be asking, so not this time.
                                Ok(PendingPrompt::Unknown(_)) | Err(_) => return false,
                            }
                        } else if !live.is_active_within_secs(DEFAULT_UNRESOLVED_STALE_SECS) {
                            let _ = unresolved.expire(live.number, "expired (stale idle)");
                            return false;
                        }
                        true
                    });
                    let open_now = unresolved.open_count();
                    if let Some(t) = &tray {
                        t.update(move |s| s.unresolved_count = open_now);
                    }
                }
            }
            if due.is_empty() {
                last_activity_at = now;
                continue;
            }
            let nums: Vec<u32> = due.iter().map(|i| i.session_number).collect();
            let _ = unresolved.mark_reminded_now(&nums);
            last_reminded_unresolved = nums.clone();
            let reminder = UnresolvedTracker::format_spoken_reminder(&due);
            if !reminder.is_empty() {
                if json {
                    let _ = print_json(&serde_json::json!({
                        "type": "plaud.unresolved_reminder",
                        "sessions": nums,
                        "reply": reminder,
                    }));
                } else {
                    eprintln!("Jimmy (unresolved reminder): {reminder}");
                }
                app_turns::note_said(&reminder);
                let mut prog = SpokenProgress::new(reminder.clone(), Some("unresolved items".into()));
                prog.mark_started(now);
                active_reply = Some(prog);
                exchange.on_proactive_start();
                exchange.jimmy_speaking = true;
                last_activity_at = now;
                announce(&send, reminder);
                continue;
            }
        }

        // 3c. Periodic Auto-Pilot Watchdog sweep (triggered by `jimmy watchdog` /
        //     `jimmy-watchdog.timer` over the control socket). Runs quietly when
        //     idle, yields immediately if Ryan starts talking, pokes/answers safe
        //     stalled agents silently, and queues genuine escalations into
        //     `unresolved.json` without waking Ryan overnight.
        if watchdog_requested
            && auto_pilot_switch.is_on()
            && brain.is_plexa_enabled()
            && !exchange.blocks_updates(now)
            && !meeting_quiet
            && updates.in_flight.is_none()
            && task_results.is_empty()
            && task_results.in_flight.is_none()
        {
            watchdog_requested = false;
            let wd_cfg = WatchdogConfig::from_stale_hours(stale_hours, dry_run);
            let cancel = Arc::new(AtomicBool::new(false));
            *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((CancelKind::ProactiveUpdate, cancel.clone()));
            let sweep_res = brain.run_watchdog_sweep(&wd_cfg, &cancel);
            *active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = None;

            match sweep_res {
                Ok(report) => {
                    if json {
                        let _ = print_json(&serde_json::json!({
                            "type": "plaud.watchdog_sweep",
                            "report": report,
                        }));
                    } else if report.candidates_selected > 0 {
                        eprintln!("jimmy: {}", report.summary_line());
                        for o in &report.outcomes {
                            eprintln!(
                                "  [WATCHDOG -> #{} {} · {}] {:?}: {}",
                                o.session_number, o.project, o.title, o.decision, o.reason
                            );
                        }
                    }
                    let open_unres = unresolved.open_count();
                    let last_poke_summary = report
                        .outcomes
                        .iter()
                        .find(|o| {
                            o.executed
                                && matches!(
                                    o.decision,
                                    WatchdogDecisionKind::Poked | WatchdogDecisionKind::Answered
                                )
                        })
                        .map(|o| format!("Watchdog poked #{} {}: {}", o.session_number, o.project, o.reason));
                    if let Some(t) = &tray {
                        t.update(move |s| {
                            s.unresolved_count = open_unres;
                            if let Some(sum) = last_poke_summary {
                                s.last_summary = Some(sum);
                            }
                        });
                    }
                    // If Ryan spoke recently (<45 min, likely awake), give ONE
                    // crisp spoken heads-up when watchdog poked an agent to keep
                    // it working, discovered a shell-stuck completion, or hit a
                    // brand-new escalation. Overnight (>=45 min quiet), keep
                    // everything silent (logged to action-log + unresolved.json).
                    let ryan_likely_awake =
                        last_user_voice_at.elapsed() < Duration::from_secs(45 * 60);
                    if ryan_likely_awake
                        && !no_tts
                        && !updates_muted
                        && !mic_muted.load(Ordering::Acquire)
                    {
                        // Held, given up on, or out of nudges: all of it is for the user.
                        let for_user: Vec<&str> = report
                            .outcomes
                            .iter()
                            .filter_map(|o| o.spoken.as_deref())
                            .collect();
                        let spoken_opt = if !for_user.is_empty() {
                            Some(("watchdog escalation", for_user.join(" ")))
                        } else {
                            let poked: Vec<_> = report
                                .outcomes
                                .iter()
                                .filter(|o| o.executed && o.decision == WatchdogDecisionKind::Poked)
                                .collect();
                            if !poked.is_empty() {
                                let text = if poked.len() == 1 {
                                    let p = poked[0];
                                    format!(
                                        "Watchdog update: {}, {} (session {}) stopped early, so I prodded it to keep going — {}.",
                                        p.project.replace(['_', '-'], " "),
                                        p.title,
                                        p.session_number,
                                        p.reason.trim_end_matches('.'),
                                    )
                                } else {
                                    let list: Vec<String> = poked
                                        .iter()
                                        .map(|p| {
                                            format!(
                                                "{} session {}",
                                                p.project.replace(['_', '-'], " "),
                                                p.session_number
                                            )
                                        })
                                        .collect();
                                    format!(
                                        "Watchdog update: prodded {} stopped agents to keep finishing their work: {}.",
                                        poked.len(),
                                        list.join(", ")
                                    )
                                };
                                Some(("watchdog poke", text))
                            } else {
                                report
                                    .outcomes
                                    .iter()
                                    .find(|o| {
                                        o.was_shell_stuck_working
                                            && o.decision == WatchdogDecisionKind::DoneNoNextStep
                                    })
                                    .map(|done| {
                                        (
                                            "watchdog completion",
                                            format!(
                                                "Heads up: {}, {} (session {}) finished its turn cleanly (it just left a background shell open) — {}.",
                                                done.project.replace(['_', '-'], " "),
                                                done.title,
                                                done.session_number,
                                                done.reason.trim_end_matches('.'),
                                            ),
                                        )
                                    })
                            }
                        };
                        if let Some((topic, spoken)) = spoken_opt {
                            if !json {
                                eprintln!("Jimmy ({topic}): {spoken}");
                            }
                            app_turns::note_said(&spoken);
                            let mut prog =
                                SpokenProgress::new(spoken.clone(), Some(topic.into()));
                            prog.mark_started(Instant::now());
                            active_reply = Some(prog);
                            exchange.on_proactive_start();
                            exchange.mark_speak_queued(Instant::now());
                            last_activity_at = Instant::now();
                            announce(&send, spoken);
                        }
                    }
                }
                Err(err) if !cancel.load(Ordering::Acquire) => {
                    if !json {
                        eprintln!("jimmy: watchdog sweep failed ({err:#})");
                    }
                }
                Err(_) => {
                    // Interrupted by Ryan speaking — re-arm so the sweep finishes
                    // cleanly once the conversation ends.
                    if cancel.load(Ordering::Acquire) {
                        watchdog_requested = true;
                    }
                }
            }
            continue;
        }

        // 4. Wait until the next event, hotword refresh, unresolved reminder, or hold/cooldown expiry.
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
        if watchdog_requested {
            timeout = timeout.min(Duration::from_secs(10));
        }
        if let Some(wait) = talk_button.wait(Instant::now()) {
            timeout = timeout.min(wait);
        }
        if unresolved.open_count() > 0 {
            timeout = timeout.min(Duration::from_secs(30));
        }
        if let Some(deadline) = exchange.next_deadline(now) {
            timeout = timeout.min(deadline.saturating_duration_since(now));
        }
        if let Some(flash) = interrupt_flash_until {
            timeout = timeout.min(flash.saturating_duration_since(now));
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

    // Finalize any active meeting WAV files cleanly on shutdown so no audio is lost.
    if let Some(recorder) = active_meeting.take()
        && let Ok(rec) = recorder.stop()
        && !json
    {
        eprintln!(
            "jimmy: finalized in-progress meeting recording on shutdown ({:.1}s -> {})",
            rec.duration_secs,
            rec.dir.display()
        );
    }
}

fn begin_meeting_recording(
    active_meeting: &mut Option<MeetingRecorder>,
    vault_root: &Path,
    mic_tap: &Arc<MicTap>,
    with: Option<String>,
    tray: &Option<TrayHandle>,
    json: bool,
) -> String {
    let title = with
        .as_deref()
        .map(|who| format!("Meeting with {who}"))
        .or_else(|| Some("Recorded Meeting".into()));
    let loopback = match jimmy_audio::LoopbackCapture::open() {
        Ok(mut lb) => Some(Box::new(move |buf: &mut [i16]| lb.read(buf))
            as Box<dyn FnMut(&mut [i16]) -> Result<usize> + Send>),
        Err(err) => {
            if !json {
                eprintln!(
                    "jimmy: system audio loopback unavailable ({err:#}); recording microphone track only"
                );
            }
            None
        }
    };
    let has_loopback = loopback.is_some();
    let started = match loopback {
        Some(pump) => MeetingRecorder::start(
            vault_root,
            mic_tap.clone(),
            title,
            with.clone(),
            Some(pump),
        ),
        None => MeetingRecorder::start(
            vault_root,
            mic_tap.clone(),
            title,
            with.clone(),
            None::<fn(&mut [i16]) -> Result<usize>>,
        ),
    };
    match started {
        Ok(recorder) => {
            let meeting_id = recorder.id().to_owned();
            let meeting_dir = recorder.dir().to_path_buf();
            *active_meeting = Some(recorder);
            if let Some(t) = tray {
                t.update(|s| {
                    s.flags.meeting_recording = true;
                    s.activity = TrayActivity::Listening;
                });
            }
            let reply = match (has_loopback, with.as_deref()) {
                (true, Some(who)) => format!(
                    "Recording meeting with {who} — capturing both your mic and system audio. I'll stay quiet until you say stop meeting."
                ),
                (true, None) => {
                    "Recording meeting — capturing both your mic and system audio. I'll stay quiet until you say stop meeting."
                        .into()
                }
                (false, Some(who)) => format!(
                    "Recording meeting with {who} on your mic only — system audio loopback wasn't available. Say stop meeting when you're done."
                ),
                (false, None) => {
                    "Recording meeting on your mic only — system audio loopback wasn't available. Say stop meeting when you're done."
                        .into()
                }
            };
            if json {
                let _ = print_json(&serde_json::json!({
                    "type": "plaud.meeting_started",
                    "id": meeting_id,
                    "dir": meeting_dir,
                    "has_system_audio": has_loopback,
                    "other_participant": with,
                    "reply": reply,
                }));
            } else {
                eprintln!(
                    "jimmy: meeting recording started ({meeting_id}, {} -> {})",
                    if has_loopback {
                        "mic + system loopback"
                    } else {
                        "mic only"
                    },
                    meeting_dir.display()
                );
            }
            reply
        }
        Err(err) => {
            if !json {
                eprintln!("jimmy: failed to start meeting recording ({err:#})");
            }
            "Sorry, I couldn't start the meeting recording.".into()
        }
    }
}

fn finish_meeting_recording(
    active_meeting: &mut Option<MeetingRecorder>,
    brain: &PlaudBrain,
    meeting_transcriber: &Option<MeetingTranscriber>,
    tx: &mpsc::Sender<PlaudMsg>,
    tray: &Option<TrayHandle>,
    json: bool,
) -> String {
    let Some(recorder) = active_meeting.take() else {
        return "I'm not recording a meeting right now.".into();
    };
    if let Some(t) = tray {
        t.update(|s| {
            s.flags.meeting_recording = false;
            s.activity = TrayActivity::Listening;
        });
    }
    let recorded = match recorder.stop() {
        Ok(rec) => rec,
        Err(err) => {
            if !json {
                eprintln!("jimmy: failed to finalize meeting recording ({err:#})");
            }
            return "Sorry, I hit an error stopping the meeting recording.".into();
        }
    };
    let dur_label = format_meeting_duration(recorded.duration_secs);
    let reply = format!(
        "Meeting stopped — {dur_label} recorded. I'm transcribing and summarizing it in the background now."
    );
    if json {
        let _ = print_json(&serde_json::json!({
            "type": "plaud.meeting_stopped",
            "id": recorded.id,
            "duration_secs": recorded.duration_secs,
            "has_system_audio": recorded.system_wav.is_some(),
            "dir": recorded.dir,
            "reply": reply,
        }));
    } else {
        eprintln!(
            "jimmy: meeting stopped ({}, {dur_label}) — transcribing in background...",
            recorded.id
        );
    }

    let transcriber = meeting_transcriber.clone();
    let mut summarizer = brain.build_meeting_summarizer();
    let done_tx = tx.clone();
    thread::spawn(move || {
        let outcome = (|| -> Result<MeetingRecord> {
            let turns = if let Some(transcribe_fn) = transcriber {
                transcribe_meeting_tracks(&recorded, |pcm| transcribe_fn(pcm))?
            } else {
                Vec::new()
            };
            let summary = summarize_meeting_transcript(
                &recorded,
                &turns,
                summarizer.as_deref_mut(),
                &AtomicBool::new(false),
            );
            save_meeting_record(&recorded, turns, summary)
        })();
        let msg = match outcome {
            Ok(rec) => PlaudMsg::MeetingReady(Ok(Box::new(rec))),
            Err(err) => PlaudMsg::MeetingReady(Err(format!("{err:#}"))),
        };
        let _ = done_tx.send(msg);
    });

    reply
}

fn format_meeting_duration(secs: f32) -> String {
    let total = secs.round().max(0.0) as u64;
    let mins = total / 60;
    let rem = total % 60;
    if mins == 0 {
        format!("{rem} second{}", if rem == 1 { "" } else { "s" })
    } else if rem == 0 {
        format!("{mins} minute{}", if mins == 1 { "" } else { "s" })
    } else {
        format!("{mins}m {rem}s")
    }
}

fn record_update_log(
    log: &ActionLog,
    log_id: &str,
    update: &PlexaEventUpdate,
    summary: Option<String>,
    status: ActionStatus,
) {
    let kind_str = match update.kind {
        PlexaEventKind::Finished => "session.finished",
        PlexaEventKind::NeedsYou => "session.needs_you",
        PlexaEventKind::Ended => "session.ended",
    };
    let desc = if update.title.trim().is_empty() {
        kind_str.to_owned()
    } else {
        format!("{kind_str}: {}", update.title.trim())
    };
    let entry = ActionLogEntry::new_proactive_update(
        log_id.to_owned(),
        update.session_number,
        update.project_name.clone(),
        desc,
        summary,
        status,
    );
    let _ = log.upsert(entry);
}

/// Writes down that an update was not told, and why.
fn log_skip(
    log: &ActionLog,
    log_id: Option<&str>,
    update: &PlexaEventUpdate,
    reason: &str,
    json: bool,
) {
    if !json {
        eprintln!(
            "jimmy: Plexa update #{} {} ({:?}) not told: {reason}",
            update.session_number, update.project_name, update.kind
        );
    }
    let id = log_id.map_or_else(|| ActionLogEntry::new_id("upd"), str::to_owned);
    let reply = Some(format!("Not told: {reason}."));
    record_update_log(log, &id, update, reply, ActionStatus::Skipped);
}

/// What is known about an update without a summary.
fn plain_update(update: &PlexaEventUpdate) -> String {
    let what = match update.kind {
        PlexaEventKind::Finished if update.origin.stuck.is_some() => {
            "has stopped, but still shows as working"
        }
        PlexaEventKind::Finished => "finished",
        PlexaEventKind::NeedsYou => "needs an answer from you",
        PlexaEventKind::Ended => "stopped unexpectedly",
    };
    format!(
        "{}, {} (session {}) {what}. I couldn't get a summary, so have a look yourself.",
        update.project_name.replace(['_', '-'], " "),
        update.title,
        update.session_number,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LocalVoiceCmd {
    SetWatchMode {
        muted: bool,
        scope: Option<UpdateScope>,
    },
    SetAutoPilot(bool),
    SetKeepAwake(bool),
    SetAec(bool),
    StartMeeting {
        with: Option<String>,
    },
    StopMeeting,
    InterruptSession {
        session: u32,
        clear_queue: bool,
    },
    ResetContext,
    DeliverUpdates,
    HoldOn,
    StopTalking,
    RepeatLast,
    ThankYou,
    FinishExchange,
    DismissUnresolved {
        session: Option<u32>,
        all: bool,
    },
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

/// True when a finalized utterance is a casual non-command reaction (such as
/// "okay", "huh, that's cool", "interesting") queued during speech — skipping
/// the pre-LLM "One moment." cue lets Voice Jimmy stay pleasantly silent if no
/// spoken reply is warranted.
/// "Okay, cool, that works for me, um" asks for nothing, so "working on it"
/// would be a strange thing to say first.
fn only_agrees(text: &str) -> bool {
    normalize_phrase(text).split_whitespace().all(|word| {
        matches!(
            word,
            "okay" | "ok" | "cool" | "nice" | "great" | "good" | "perfect" | "awesome" | "alright"
                | "yeah" | "yep" | "yes" | "sure" | "right" | "fine" | "thanks" | "thank" | "you"
                | "that" | "thats" | "it" | "its" | "s" | "is" | "this" | "works" | "sounds"
                | "looks" | "for" | "to" | "me" | "um" | "uh" | "oh" | "ah" | "hmm" | "well" | "so"
                | "got" | "all" | "very" | "really" | "much" | "then" | "jimmy"
        )
    })
}

fn is_casual_backchannel_utterance(text: &str) -> bool {
    let norm = normalize_phrase(text);
    matches!(
        norm.as_str(),
        "okay"
            | "ok"
            | "alright"
            | "all right"
            | "cool"
            | "nice"
            | "neat"
            | "awesome"
            | "sweet"
            | "interesting"
            | "oh interesting"
            | "thats cool"
            | "that s cool"
            | "huh thats cool"
            | "huh that s cool"
            | "oh thats cool"
            | "oh that s cool"
            | "oh cool"
            | "oh nice"
            | "oh okay"
            | "oh ok"
            | "got it"
            | "sounds good"
            | "sounds perfect"
            | "sounds great"
            | "sounds awesome"
            | "looks good"
            | "that sounds good"
            | "that sounds great"
            | "that sounds perfect"
            | "thats awesome"
            | "that s awesome"
            | "thats great"
            | "that s great"
            | "love it"
            | "nice one"
            | "all good"
            | "makes sense"
            | "that makes sense"
            | "good to know"
            | "i see"
            | "oh i see"
            | "fair enough"
            | "huh"
            | "wow"
            | "whoa"
            | "excellent"
            | "great"
            | "perfect"
    )
}

/// Picks a short, honest thinking/pause cue spoken the moment a command or
/// follow-up endpoints. Never implies agreement, "yes", or completed action
/// (avoiding "Yep", "Sure", "Got it", "On it", "Okay") so the user is never
/// misled before the operator finishes reading and processing the turn.
fn pick_canned_ack(text: &str, idx: usize) -> &'static str {
    const QUESTION_ACKS: &[&str] = &["Checking.", "One moment.", "Let me check.", "One second."];
    const THINKING_ACKS: &[&str] = &["One moment.", "Working on it.", "One second.", "Just a second."];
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
        THINKING_ACKS
    };
    list[idx % list.len()]
}

/// Strips an optional leading configured wake phrase or assistant name
/// (e.g. `"hey anna"`, `"anna"`, `"hey jimmy"`, `"jimmy"`) from a normalized
/// utterance when followed by a command, so local shortcuts like `"Anna repeat"`
/// or `"Jimmy quiet mode"` work automatically for any custom `--wake` name.
fn strip_leading_wake_or_name(norm: &str, wake_phrase: &str) -> String {
    let wake = normalize_phrase(wake_phrase);
    if !wake.is_empty()
        && let Some(rest) = norm.strip_prefix(&wake)
        && let Some(rest) = rest.strip_prefix(' ')
        && !rest.is_empty()
    {
        return rest.to_owned();
    }
    let words: Vec<&str> = norm.split_whitespace().collect();
    if words.len() < 2 {
        return norm.to_owned();
    }
    let name = wake.split_whitespace().last().unwrap_or("jimmy");
    let is_name = |w: &str| w == name || (name == "jimmy" && w == "jimmie");
    if is_name(words[0]) {
        return words[1..].join(" ");
    }
    if words.len() >= 3
        && matches!(words[0], "hey" | "hay" | "hi" | "yo" | "ok" | "okay")
        && is_name(words[1])
    {
        return words[2..].join(" ");
    }
    norm.to_owned()
}

fn parse_dismiss_unresolved_phrase(norm: &str) -> Option<LocalVoiceCmd> {
    if matches!(
        norm,
        "dismiss all"
            | "dismiss all unresolved"
            | "dismiss everything"
            | "clear unresolved"
            | "clear all unresolved"
            | "stop bringing everything up"
            | "stop reminding me about everything"
            | "stop bringing up unresolved"
            | "stop bringing up all unresolved"
    ) {
        return Some(LocalVoiceCmd::DismissUnresolved {
            session: None,
            all: true,
        });
    }
    if matches!(
        norm,
        "stop bringing it up"
            | "stop bringing that up"
            | "stop reminding me"
            | "stop reminding me about that"
            | "stop reminding me about it"
            | "dismiss"
            | "dismiss it"
            | "dismiss that"
            | "dismiss this"
            | "drop that"
            | "ignore that"
            | "never mind that"
    ) || norm.starts_with("stop bringing it up ")
        || norm.ends_with(" stop bringing it up")
        || norm.starts_with("stop bringing that up ")
        || norm.ends_with(" stop bringing that up")
    {
        return Some(LocalVoiceCmd::DismissUnresolved {
            session: None,
            all: false,
        });
    }
    for prefix in [
        "dismiss session ",
        "stop bringing up session ",
        "stop reminding me about session ",
        "ignore session ",
        "forget session ",
        "forget about session ",
        "drop session ",
        "clear session ",
    ] {
        if let Some(rest) = norm.strip_prefix(prefix)
            && let Some(num) = parse_spoken_session_number(rest.trim())
        {
            return Some(LocalVoiceCmd::DismissUnresolved {
                session: Some(num),
                all: false,
            });
        }
    }
    None
}

fn parse_spoken_session_number(s: &str) -> Option<u32> {
    parse_spoken_session_number_with_rest(s).map(|(n, _)| n)
}

fn parse_spoken_session_number_with_rest(s: &str) -> Option<(u32, String)> {
    let words: Vec<&str> = s.split_whitespace().collect();
    let first = *words.first()?;
    if let Ok(n) = first.parse::<u32>()
        && n > 0
    {
        return Some((n, words[1..].join(" ")));
    }
    let unit = |w: &str| -> Option<u32> {
        match w {
            "one" => Some(1),
            "two" | "to" | "too" => Some(2),
            "three" => Some(3),
            "four" => Some(4),
            "five" => Some(5),
            "six" => Some(6),
            "seven" => Some(7),
            "eight" => Some(8),
            "nine" => Some(9),
            _ => None,
        }
    };
    let teen = |w: &str| -> Option<u32> {
        match w {
            "ten" => Some(10),
            "eleven" => Some(11),
            "twelve" => Some(12),
            "thirteen" => Some(13),
            "fourteen" => Some(14),
            "fifteen" => Some(15),
            "sixteen" => Some(16),
            "seventeen" => Some(17),
            "eighteen" => Some(18),
            "nineteen" => Some(19),
            _ => None,
        }
    };
    let tens = |w: &str| -> Option<u32> {
        match w {
            "twenty" => Some(20),
            "thirty" => Some(30),
            "forty" | "fourty" => Some(40),
            "fifty" => Some(50),
            "sixty" => Some(60),
            "seventy" => Some(70),
            "eighty" => Some(80),
            "ninety" => Some(90),
            _ => None,
        }
    };
    if let Some(t) = tens(first) {
        if let Some(&next) = words.get(1)
            && let Some(u) = unit(next)
        {
            return Some((t + u, words[2..].join(" ")));
        }
        return Some((t, words[1..].join(" ")));
    }
    if let Some(n) = teen(first).or_else(|| unit(first)) {
        return Some((n, words[1..].join(" ")));
    }
    None
}

/// Parses standalone zero-latency interrupt commands like `"interrupt session 50"`,
/// `"stop session fifty"`, `"interrupt 50 right now"`, or
/// `"interrupt session 50 and clear its queue"`.
///
/// Intentionally returns `None` when follow-up instructions follow the session
/// number (e.g. `"interrupt session 50 and tell it to fix the hands"`), so Voice
/// Jimmy handles the full brief with atomic `action: "interrupt_send"`.
fn parse_interrupt_session_command(norm: &str) -> Option<LocalVoiceCmd> {
    let mut default_clear_queue = false;
    let rest = if let Some(r) = norm
        .strip_prefix("clear queue on session ")
        .or_else(|| norm.strip_prefix("clear the queue on session "))
        .or_else(|| norm.strip_prefix("cancel queued messages on session "))
        .or_else(|| norm.strip_prefix("clear queued messages on session "))
        .or_else(|| norm.strip_prefix("cancel queue on session "))
    {
        default_clear_queue = true;
        r
    } else {
        norm.strip_prefix("interrupt session ")
            .or_else(|| norm.strip_prefix("interrupt "))
            .or_else(|| norm.strip_prefix("stop session "))
            .or_else(|| norm.strip_prefix("stop what session "))
            .or_else(|| norm.strip_prefix("pause session "))
            .or_else(|| norm.strip_prefix("halt session "))
            .or_else(|| norm.strip_prefix("abort session "))
            .or_else(|| norm.strip_prefix("cancel session "))?
    };

    let (session, tail) = parse_spoken_session_number_with_rest(rest.trim())?;
    let tail = tail.trim();
    let clear_queue = default_clear_queue
        || matches!(
            tail,
            "and clear queue"
                | "and clear its queue"
                | "and clear the queue"
                | "and cancel queue"
                | "and cancel its queue"
                | "and cancel the queue"
                | "queue"
                | "s queue"
        );
    let standalone_ok = clear_queue
        || matches!(
            tail,
            "" | "now"
                | "right now"
                | "please"
                | "immediately"
                | "turn"
                | "s turn"
                | "current turn"
                | "s current turn"
                | "is doing"
                | "is doing now"
                | "is doing right now"
        );
    standalone_ok.then_some(LocalVoiceCmd::InterruptSession {
        session,
        clear_queue,
    })
}

fn parse_meeting_command(norm: &str) -> Option<LocalVoiceCmd> {
    if matches!(
        norm,
        "stop meeting"
            | "end meeting"
            | "finish meeting"
            | "stop the meeting"
            | "end the meeting"
            | "finish the meeting"
            | "stop recording"
            | "end recording"
            | "finish recording"
            | "stop recording meeting"
            | "stop recording the meeting"
            | "stop recording this meeting"
            | "stop recording this conversation"
            | "stop recording this call"
            | "stop meeting recording"
            | "end meeting recording"
            | "meeting over"
            | "meeting is over"
            | "meeting done"
            | "meeting mode off"
            | "wrap up meeting"
            | "wrap up the meeting"
    ) {
        return Some(LocalVoiceCmd::StopMeeting);
    }
    if matches!(
        norm,
        "start meeting"
            | "start a meeting"
            | "start the meeting"
            | "begin meeting"
            | "begin a meeting"
            | "record meeting"
            | "record a meeting"
            | "record the meeting"
            | "record this meeting"
            | "record this conversation"
            | "record this call"
            | "record conversation"
            | "record call"
            | "start recording"
            | "start recording meeting"
            | "start recording the meeting"
            | "start recording this meeting"
            | "start recording this conversation"
            | "start recording this call"
            | "start meeting recording"
            | "meeting mode"
            | "meeting mode on"
    ) {
        return Some(LocalVoiceCmd::StartMeeting { with: None });
    }
    for prefix in [
        "start meeting with ",
        "start a meeting with ",
        "begin meeting with ",
        "record meeting with ",
        "record a meeting with ",
        "record conversation with ",
        "record my conversation with ",
        "record this conversation with ",
        "record call with ",
        "record this call with ",
        "start recording with ",
        "start recording meeting with ",
    ] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            let trimmed = rest
                .trim()
                .trim_end_matches(" please")
                .trim_end_matches(" now")
                .trim();
            if !trimmed.is_empty() && trimmed.len() <= 40 {
                let pretty = trimmed
                    .split_whitespace()
                    .map(|w| {
                        let mut chars = w.chars();
                        match chars.next() {
                            Some(first) => {
                                let mut s = first.to_uppercase().to_string();
                                s.push_str(chars.as_str());
                                s
                            }
                            None => String::new(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                return Some(LocalVoiceCmd::StartMeeting { with: Some(pretty) });
            }
        }
    }
    None
}

fn parse_local_voice_command(
    text: &str,
    wake_phrase: &str,
    has_pending_updates: bool,
) -> Option<LocalVoiceCmd> {
    let raw_norm = normalize_phrase(text);
    let norm = strip_leading_wake_or_name(&raw_norm, wake_phrase);
    if let Some(meeting_cmd) = parse_meeting_command(&norm) {
        return Some(meeting_cmd);
    }
    if let Some(interrupt_cmd) = parse_interrupt_session_command(&norm) {
        return Some(interrupt_cmd);
    }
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
                | "go ahead"
                | "keep going"
                | "continue"
                | "resume"
                | "back to the update"
                | "finish that update"
                | "never mind"
                | "nevermind"
        )
    {
        return Some(LocalVoiceCmd::DeliverUpdates);
    }
    if let Some(dismiss) = parse_dismiss_unresolved_phrase(&norm) {
        return Some(dismiss);
    }
    match norm.as_str() {
        "hold on"
        | "hold on a second"
        | "hold on a sec"
        | "hold on a minute"
        | "wait"
        | "wait a second"
        | "wait a sec"
        | "wait a minute"
        | "wait one minute"
        | "one second"
        | "one sec"
        | "one minute"
        | "give me a second"
        | "give me a sec"
        | "give me a minute"
        | "hang on"
        | "hold up"
        | "pause" => Some(LocalVoiceCmd::HoldOn),
        "stop"
        | "stop it"
        | "stop talking"
        | "stop please"
        | "please stop"
        | "shut up"
        | "be quiet"
        | "quiet"
        | "enough"
        | "that s enough"
        | "cancel"
        | "cancel that"
        | "never mind"
        | "nevermind"
        | "forget it"
        | "skip"
        | "skip it"
        | "skip that" => Some(LocalVoiceCmd::StopTalking),
        "repeat"
        | "repeat that"
        | "repeat please"
        | "repeat that please"
        | "repeat yourself"
        | "repeat last"
        | "repeat what you just said"
        | "repeat what you said"
        | "say that again"
        | "say again"
        | "can you repeat that"
        | "could you repeat that"
        | "can you say that again"
        | "what did you say"
        | "what did you just say"
        | "what was that"
        | "come again"
        | "one more time" => Some(LocalVoiceCmd::RepeatLast),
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
        "auto pilot"
        | "autopilot"
        | "auto pilot on"
        | "autopilot on"
        | "turn on auto pilot"
        | "turn on autopilot"
        | "enable auto pilot"
        | "enable autopilot"
        | "auto approval"
        | "auto approval on"
        | "turn on auto approval"
        | "enable auto approval"
        | "keep models working"
        | "whip mode"
        | "whip mode on" => Some(LocalVoiceCmd::SetAutoPilot(true)),
        "auto pilot off"
        | "autopilot off"
        | "turn off auto pilot"
        | "turn off autopilot"
        | "disable auto pilot"
        | "disable autopilot"
        | "auto approval off"
        | "turn off auto approval"
        | "disable auto approval"
        | "stop auto approving"
        | "whip mode off" => Some(LocalVoiceCmd::SetAutoPilot(false)),
        "clear your context"
        | "clear context"
        | "reset your context"
        | "reset context"
        | "fresh context"
        | "garbage collect"
        | "garbage collect yourself"
        | "clear old updates"
        | "clear queued updates"
        | "flush updates"
        | "flush old updates"
        | "start fresh" => Some(LocalVoiceCmd::ResetContext),
        _ => None,
    }
}

/// The saved auto-pilot switch, and whether this run takes part at all.
struct AutoPilotControl {
    switch: AutoPilotSwitch,
    /// False after `--no-auto-pilot`, until the user turns auto-pilot on.
    is_allowed: bool,
}

impl AutoPilotControl {
    fn is_on(&self) -> bool {
        self.is_allowed && self.switch.is_on()
    }

    fn set(&mut self, enabled: bool, changed_by: &str) -> Result<()> {
        self.switch.set(enabled, changed_by)?;
        self.is_allowed |= enabled;
        Ok(())
    }
}

/// Follows the saved auto-pilot switch, which other programs can change too.
fn sync_auto_pilot(
    switch: &AutoPilotControl,
    auto_pilot: &mut bool,
    brain: &mut PlaudBrain,
    tray: &Option<TrayHandle>,
) {
    let on = switch.is_on();
    *auto_pilot = on;
    brain.set_auto_pilot(on);
    if let Some(t) = tray {
        t.update(move |s| s.auto_pilot = on);
    }
}

/// Why an update produced nothing to say.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Quiet {
    /// It was looked at, and there was nothing worth saying.
    ByChoice(String),
    /// It couldn't be looked at. The user still has to hear about it.
    Failed(String),
}

#[allow(clippy::too_many_arguments)]
fn handle_proactive_update(
    brain: &mut PlaudBrain,
    update: &PlexaEventUpdate,
    quiet: &mut Option<Quiet>,
    speak_auto_pokes: bool,
    cancel: &AtomicBool,
    no_tts: bool,
    json: bool,
    send: &impl Fn(ClientEvent),
) -> (Option<String>, bool) {
    match brain {
        PlaudBrain::DualAgent(dual) => {
            match dual.op.summarize_event_update_outcome(update, cancel) {
                Ok(outcome) => {
                    if cancel.load(Ordering::Acquire) {
                        return (None, false);
                    }
                    if let Some(act) = outcome.auto_action.clone() {
                        let result = dual.op.run_auto_pilot(&outcome);
                        if !matches!(result, AutoPilotOutcome::Escalated { .. }) {
                            match result {
                                AutoPilotOutcome::Acted { summary: reason, delivered } => {
                                    if json {
                                        let _ = print_json(&serde_json::json!({
                                            "type": "plaud.auto_pilot_action",
                                            "session": update.session_number,
                                            "project": update.project_name,
                                            "title": update.title,
                                            "action": act.action,
                                            "reason": reason,
                                        }));
                                    } else {
                                        eprintln!(
                                            "Jimmy [AUTO-PILOT -> #{} {} · {}]: {reason}",
                                            update.session_number,
                                            update.project_name,
                                            update.title
                                        );
                                    }
                                    // Keep tiny routine `answer` permission clicks silent,
                                    // but when Auto-Pilot prods a stopped/finished agent
                                    // back to work while Ryan is awake, speak a crisp
                                    // 1-sentence update so he always knows what moved!
                                    if act.action == "send" && speak_auto_pokes && !no_tts {
                                        let notice = format!(
                                            "Quick update: {}, {} (session {}) paused with open work, so I {} — {}.",
                                            update.project_name.replace(['_', '-'], " "),
                                            update.title,
                                            update.session_number,
                                            if delivered {
                                                "prodded it to keep going"
                                            } else {
                                                "left it a message, which it hasn't picked up yet"
                                            },
                                            reason.trim_end_matches('.'),
                                        );
                                        if !json {
                                            eprintln!(
                                                "Plexa update (#{} {} · AUTO-PILOT): {notice}",
                                                update.session_number, update.project_name
                                            );
                                        }
                                        announce(send, notice.clone());
                                        return (Some(notice), false);
                                    }
                                    app_turns::note_auto_pilot(update, &act.action, &reason);
                                    *quiet = Some(Quiet::ByChoice(format!("auto-pilot: {reason}")));
                                    return (None, false);
                                }
                                AutoPilotOutcome::Skipped { reason } => {
                                    *quiet = Some(Quiet::ByChoice(format!("auto-pilot: {reason}")));
                                    return (None, false);
                                }
                                AutoPilotOutcome::Held { spoken: escalation, .. }
                                | AutoPilotOutcome::Escalated { spoken: escalation, .. } => {
                                    if !json {
                                        eprintln!("Jimmy [AUTO-PILOT, held for you]: {escalation}");
                                    }
                                    if !no_tts {
                                        announce(send, escalation.clone());
                                    }
                                    return (Some(escalation), false);
                                }
                            }
                        } else if let AutoPilotOutcome::Escalated {
                            spoken: escalation, ..
                        } = result
                        {
                            if json {
                                let _ = print_json(&serde_json::json!({
                                    "type": "plaud.auto_pilot_escalated",
                                    "session": update.session_number,
                                    "project": update.project_name,
                                    "summary": escalation,
                                }));
                            } else {
                                eprintln!("Jimmy [AUTO-PILOT, needs you]: {escalation}");
                            }
                            if !no_tts {
                                announce(send, escalation.clone());
                            }
                            return (Some(escalation), false);
                        }
                    }
                    if let Some(reply) = outcome.spoken_reply {
                        let needs_go_ahead = outcome.needs_go_ahead;
                        if json {
                            let _ = print_json(&serde_json::json!({
                                "type": "plaud.update",
                                "kind": format!("{:?}", update.kind).to_ascii_lowercase(),
                                "session": update.session_number,
                                "project": update.project_name,
                                "needs_go_ahead": needs_go_ahead,
                                "summary": reply,
                            }));
                        } else {
                            eprintln!(
                                "Plexa update (#{} {}{}): {reply}",
                                update.session_number,
                                update.project_name,
                                if needs_go_ahead { " · UNRESOLVED" } else { "" }
                            );
                        }
                        if !no_tts {
                            announce(send, reply.clone());
                        }
                        (Some(reply), needs_go_ahead)
                    } else {
                        *quiet = outcome.skipped.map(Quiet::ByChoice);
                        (None, false)
                    }
                }
                Err(err) if !cancel.load(Ordering::Acquire) => {
                    app_turns::note_update_failed(update, &err);
                    if !json {
                        eprintln!("jimmy: auto-update summary skipped ({err:#})");
                    }
                    *quiet = Some(Quiet::Failed(format!("{err:#}")));
                    (None, false)
                }
                Err(_) => (None, false),
            }
        }
        PlaudBrain::DualAgentInit(_) => (None, false),
        PlaudBrain::Operator { op, .. } => {
            let mut on_delta = |_: &str| {};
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
                        return (None, false);
                    }
                    let needs_go_ahead = update.kind == PlexaEventKind::NeedsYou
                        || looks_like_waiting_for_approval(&reply)
                        || looks_like_waiting_for_approval(&update.detail);
                    if json {
                        let _ = print_json(&serde_json::json!({
                            "type": "plaud.update",
                            "kind": format!("{:?}", update.kind).to_ascii_lowercase(),
                            "session": update.session_number,
                            "project": update.project_name,
                            "needs_go_ahead": needs_go_ahead,
                            "summary": reply,
                        }));
                    } else {
                        eprintln!("Plexa update (#{} {}): {reply}", update.session_number, update.project_name);
                    }
                    if !no_tts {
                        announce(send, reply.clone());
                    }
                    (Some(reply), needs_go_ahead)
                }
                Ok(None) => (None, false),
                Err(err) if !cancel.load(Ordering::Acquire) => {
                    app_turns::note_update_failed(update, &err);
                    if !json {
                        eprintln!("jimmy: auto-update summary skipped ({err:#})");
                    }
                    *quiet = Some(Quiet::Failed(format!("{err:#}")));
                    (None, false)
                }
                Err(_) => (None, false),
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
            let needs_go_ahead = update.kind == PlexaEventKind::NeedsYou
                || looks_like_waiting_for_approval(&update.detail);
            if json {
                let _ = print_json(&serde_json::json!({
                    "type": "plaud.update",
                    "session": update.session_number,
                    "needs_go_ahead": needs_go_ahead,
                    "summary": msg,
                }));
            } else {
                eprintln!("Plexa update: {msg}");
            }
            if !no_tts {
                announce(send, msg.clone());
            }
            (Some(msg), needs_go_ahead)
        }
    }
}

struct TurnResult {
    touched: Vec<u32>,
    summary: Option<String>,
    spoken_reply: Option<String>,
    exchange_complete: bool,
    cancelled: bool,
}

#[allow(clippy::too_many_arguments)]
fn handle_turn(
    brain: &mut PlaudBrain,
    turn: Turn,
    audio: Option<&[i16]>,
    text: &str,
    trust: TurnTrust,
    played_ack: bool,
    cancel: &AtomicBool,
    no_tts: bool,
    json: bool,
    send: &impl Fn(ClientEvent),
) -> TurnResult {
    match brain {
        PlaudBrain::DualAgent(dual) => match dual.op.handle_utterance_with(audio, text, trust, cancel) {
            Ok(outcome) => {
                let touched: Vec<u32> = outcome
                    .queued_tasks
                    .iter()
                    .filter_map(|t| t.target_session)
                    .collect();
                app_turns::note_tasks(&outcome.queued_tasks);
                let spoken_reply = (!outcome.was_cancel
                    && !outcome.spoken_reply.trim().is_empty())
                .then(|| outcome.spoken_reply.clone());
                if json {
                    let _ = print_json(&serde_json::json!({
                        "type": "plaud.voice_outcome",
                        "turn": turn,
                        "outcome": outcome,
                    }));
                } else {
                    if !outcome.spoken_reply.is_empty() {
                        eprintln!(
                            "Jimmy ({:.1}s): {}",
                            outcome.duration_ms as f64 / 1000.0,
                            outcome.spoken_reply
                        );
                    }
                    for task in &outcome.queued_tasks {
                        let target = task
                            .target_session
                            .map(|n| format!(" #{n}"))
                            .unwrap_or_default();
                        eprintln!(
                            "  [queued -> Action Jimmy: {}{target} — {}]",
                            task.action,
                            task.instruction.chars().take(90).collect::<String>()
                        );
                    }
                }
                if !no_tts && (played_ack || !outcome.spoken_reply.is_empty()) {
                    if !outcome.spoken_reply.is_empty() {
                        send(ClientEvent::SpeakAppend {
                            text: outcome.spoken_reply.clone(),
                            turn: Some(turn),
                        });
                    }
                    send(ClientEvent::SpeakFlush { turn: Some(turn) });
                }
                TurnResult {
                    touched,
                    summary: (!outcome.spoken_reply.is_empty()).then_some(outcome.spoken_reply),
                    spoken_reply,
                    exchange_complete: outcome.exchange_complete,
                    cancelled: false,
                }
            }
            Err(_) if cancel.load(Ordering::Acquire) => {
                if !json {
                    eprintln!("jimmy: interrupted (cancelled)");
                }
                TurnResult {
                    touched: Vec::new(),
                    summary: None,
                    spoken_reply: None,
                    exchange_complete: false,
                    cancelled: true,
                }
            }
            Err(err) => {
                app_turns::note_turn_failed(&err);
                if json {
                    let _ = print_json(&serde_json::json!({
                        "type": "plaud.error",
                        "turn": turn,
                        "error": format!("{err:#}"),
                    }));
                } else {
                    eprintln!("Jimmy voice agent error: {err:#}");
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
                    spoken_reply: None,
                    exchange_complete: false,
                    cancelled: false,
                }
            }
        },
        PlaudBrain::DualAgentInit(_) => TurnResult {
            touched: Vec::new(),
            summary: None,
            spoken_reply: None,
            exchange_complete: false,
            cancelled: false,
        },
        PlaudBrain::Operator { op, .. } => {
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
                        text: "Still working on it. ".into(),
                        turn: Some(turn),
                    });
                }
            };

            match op.handle_utterance_with(
                audio,
                text,
                trust,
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
                            spoken_reply: None,
                            exchange_complete: false,
                            cancelled: true,
                        };
                    }
                    let spoken_reply = (!was_cancel).then(|| summary.clone()).flatten();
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
                        spoken_reply,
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
                        spoken_reply: None,
                        exchange_complete: false,
                        cancelled: true,
                    }
                }
                Err(err) => {
                    app_turns::note_turn_failed(&err);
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
                        spoken_reply: None,
                        exchange_complete: false,
                        cancelled: false,
                    }
                }
            }
        }
        PlaudBrain::StrictRouter(engine) => match engine.handle_utterance_with(audio, text, trust) {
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
                let spoken_reply = (!was_cancel && !outcome.spoken_reply.trim().is_empty())
                    .then(|| outcome.spoken_reply.clone());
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
                    spoken_reply,
                    exchange_complete,
                    cancelled: false,
                }
            }
            Err(err) => {
                app_turns::note_turn_failed(&err);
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
                    spoken_reply: None,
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
            let detected = DetectedEnvironment::probe();
            let saved = load_assistant_prefs();
            let chosen = detected.choose_backend(saved.backend);
            let plexa_enabled = detected.has_plexa();
            let plexa_bin = detected
                .plexa_bin
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "plexa".into());
            let model = router_model
                .or(config_router_model)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| {
                    chosen
                        .as_ref()
                        .map(|b| b.kind.default_model().to_owned())
                        .unwrap_or_else(|| DEFAULT_OPERATOR_MODEL.to_owned())
                });
            let cfg = OperatorConfig {
                model: model.clone(),
                plexa_bin: plexa_bin.clone(),
                plexa_enabled,
                dry_run: !live,
                stale_hours,
                wake_phrase,
                extra_keywords,
                custom_instructions_file: instructions_file.clone(),
                ..OperatorConfig::default()
            };
            let backend: Box<dyn OperatorBackend> = match chosen {
                Some(det) => build_operator_backend(BackendSpec {
                    kind: det.kind,
                    program: det.program,
                    model,
                    notes_dir: vault.root().to_path_buf(),
                    cwd_name: ".operator-cwd".into(),
                    system_instructions: if plexa_enabled {
                        jimmy_plaud::operator::OPERATOR_INSTRUCTIONS.to_owned()
                    } else {
                        STANDALONE_ACTION_INSTRUCTIONS.to_owned()
                    },
                    custom_instructions_file: instructions_file,
                    max_turns: cfg.max_turns_per_process,
                    timeout: cfg.turn_timeout,
                    role: BackendRole::Action,
                }),
                None => Box::new(MissingCliBackend::new(
                    "No AI CLI detected (install Claude Code, Codex, OpenCode, or Agy).",
                )),
            };
            let mut op = PlexaOperator::new(vault, CliPlexaClient::new(plexa_bin), backend, cfg);
            let cancel = AtomicBool::new(false);
            let outcome = op.handle_utterance_with(
                None,
                &transcript,
                TurnTrust::Deliberate,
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
            let outcome = engine.handle_utterance_with(None, &transcript, TurnTrust::Deliberate)?;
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
        NotesCommand::Log {
            status,
            kind,
            limit,
            notes_dir,
        } => {
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let log = ActionLog::for_vault(vault.root());
            let entries = log.list(status.map(Into::into), kind.map(Into::into), limit)?;
            if json {
                print_json(&entries)?;
            } else if entries.is_empty() {
                println!("No action log entries in {}.", log.path().display());
            } else {
                for entry in &entries {
                    print_action_log_row(entry);
                }
            }
        }
        NotesCommand::Unresolved {
            all,
            dismiss,
            clear,
            notes_dir,
        } => {
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let tracker = UnresolvedTracker::for_vault(vault.root());
            if clear {
                let count = tracker.dismiss_all("cleared via CLI")?;
                if json {
                    print_json(&serde_json::json!({ "dismissed": count }))?;
                } else {
                    println!("Dismissed {count} open unresolved item(s).");
                }
                return Ok(());
            }
            if let Some(sess) = dismiss {
                let changed = tracker.dismiss(sess, "dismissed via CLI")?;
                if json {
                    print_json(&serde_json::json!({ "session": sess, "dismissed": changed }))?;
                } else if changed {
                    println!("Dismissed unresolved item for session #{sess}.");
                } else {
                    println!("No open unresolved item found for session #{sess}.");
                }
                return Ok(());
            }
            let items = tracker.list(all)?;
            if json {
                print_json(&items)?;
            } else if items.is_empty() {
                println!("No unresolved go-ahead items in {}.", tracker.path().display());
            } else {
                for item in &items {
                    println!(
                        "[{}]  #{} {}  (reminded {}x) — {}",
                        item.status.label(),
                        item.session_number,
                        item.project,
                        item.remind_count,
                        item.summary
                    );
                }
            }
        }
        NotesCommand::Guard { argv } => std::process::exit(guard::run_guarded(argv)?),
        NotesCommand::GuardHook => {
            let mut input = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut input)?;
            if let Some(reply) = guard::run_hook(&input)? {
                println!("{reply}");
            }
        }
        NotesCommand::Approvals {
            approve,
            deny,
            all,
            notes_dir,
        } => {
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let store = ApprovalStore::for_vault(vault.root());
            if let Some(id) = approve {
                let done = store.approve(&id, &CliPlexaClient::default())?;
                if json {
                    print_json(&done.approval)?;
                } else {
                    println!("{}", done.spoken);
                }
                ensure!(!done.failed, "the approved action failed");
                return Ok(());
            }
            if let Some(id) = deny {
                let denied = store.deny(&id)?;
                if json {
                    print_json(&denied)?;
                } else {
                    println!("Denied: {}", denied.description);
                }
                return Ok(());
            }
            let items = if all { store.list()? } else { store.pending()? };
            if json {
                print_json(&items)?;
            } else if items.is_empty() {
                println!("Nothing is waiting for your approval.");
            } else {
                for a in &items {
                    println!("{}  [{:?}] {}", a.id, a.state, a.description);
                    println!("{}\n", a.detail.lines().map(|l| format!("    {l}")).collect::<Vec<_>>().join("\n"));
                }
            }
        }
        NotesCommand::Meetings {
            show,
            limit,
            notes_dir,
        } => {
            let vault = resolve_vault(notes_dir, config_notes_dir)?;
            let mv = MeetingVault::for_vault(vault.root());
            if let Some(id) = show {
                let rec = mv.get(&id)?;
                if json {
                    print_json(&rec)?;
                } else if let Ok(md) = fs::read_to_string(&rec.markdown_path) {
                    println!("{md}");
                } else {
                    println!("{} ({})", rec.title, rec.id);
                    println!("{}", rec.summary.executive_summary);
                }
                return Ok(());
            }
            let meetings = mv.list(limit)?;
            if json {
                print_json(&meetings)?;
            } else if meetings.is_empty() {
                println!("No recorded meetings in {}.", mv.dir().display());
                println!("Say \"Hey Jimmy, start meeting\" (or use the tray menu) to record one.");
            } else {
                for m in &meetings {
                    let tracks = if m.has_system_audio {
                        "mic+sys"
                    } else {
                        "mic-only"
                    };
                    println!(
                        "{}  [{:8}]  {:>6}  {}  ({} turns, {} actions) -> {}",
                        m.id,
                        tracks,
                        format_meeting_duration(m.duration_secs),
                        m.title,
                        m.transcript.len(),
                        m.summary.action_items.len(),
                        m.markdown_path.display()
                    );
                }
            }
        }
    }
    Ok(())
}

fn print_action_log_row(entry: &ActionLogEntry) {
    let time = entry
        .timestamp
        .split('T')
        .nth(1)
        .and_then(|rest| rest.get(0..8))
        .unwrap_or(&entry.timestamp);
    let sessions = if entry.target_sessions.is_empty() {
        String::new()
    } else {
        let nums: Vec<String> = entry
            .target_sessions
            .iter()
            .map(|n| format!("#{n}"))
            .collect();
        format!(" -> {}", nums.join(","))
    };
    let req: String = entry
        .request
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(72)
        .collect();
    println!(
        "{}  [{:11}]  {}{}",
        time,
        entry.status.label(),
        req,
        sessions
    );
    if let Some(reply) = &entry.reply
        && !reply.trim().is_empty()
    {
        let preview: String = reply
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(96)
            .collect();
        println!("           reply: {preview}");
    }
    if let Some(err) = &entry.error
        && !err.trim().is_empty()
    {
        println!("           error: {err}");
    }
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
            parse_local_voice_command("Mute updates.", "hey jimmy", false),
            Some(LocalVoiceCmd::SetWatchMode {
                muted: true,
                scope: None
            })
        );
        assert_eq!(
            parse_local_voice_command("turn updates back on!", "hey jimmy", false),
            Some(LocalVoiceCmd::SetWatchMode {
                muted: false,
                scope: Some(UpdateScope::All)
            })
        );
        assert_eq!(
            parse_local_voice_command("Watch mode!", "hey jimmy", false),
            Some(LocalVoiceCmd::SetWatchMode {
                muted: false,
                scope: Some(UpdateScope::All)
            })
        );
        assert_eq!(
            parse_local_voice_command("only watch my sessions", "hey jimmy", false),
            Some(LocalVoiceCmd::SetWatchMode {
                muted: false,
                scope: Some(UpdateScope::Touched)
            })
        );
        assert_eq!(
            parse_local_voice_command("Keep awake!", "hey jimmy", false),
            Some(LocalVoiceCmd::SetKeepAwake(true))
        );
        assert_eq!(
            parse_local_voice_command("turn off keep awake", "hey jimmy", false),
            Some(LocalVoiceCmd::SetKeepAwake(false))
        );
        assert_eq!(
            parse_local_voice_command("That's all.", "hey jimmy", false),
            Some(LocalVoiceCmd::FinishExchange)
        );
        assert_eq!(
            parse_local_voice_command("We're done!", "hey jimmy", true),
            Some(LocalVoiceCmd::FinishExchange)
        );
        assert_eq!(
            parse_local_voice_command("Thanks Jimmy", "hey jimmy", false),
            Some(LocalVoiceCmd::ThankYou)
        );
        assert_eq!(
            parse_local_voice_command("Thank you!", "hey jimmy", false),
            Some(LocalVoiceCmd::ThankYou)
        );
        assert_eq!(
            parse_local_voice_command("Thanks so much.", "hey jimmy", true),
            Some(LocalVoiceCmd::ThankYou)
        );
        assert_eq!(
            parse_local_voice_command("Thanks, also check Oathproof", "hey jimmy", false),
            None
        );
        assert_eq!(
            parse_local_voice_command("echo cancellation on", "hey jimmy", false),
            Some(LocalVoiceCmd::SetAec(true))
        );
        assert_eq!(
            parse_local_voice_command("turn off echo cancel", "hey jimmy", false),
            Some(LocalVoiceCmd::SetAec(false))
        );
        // Repeat shortcuts respect any customized assistant wake name.
        assert_eq!(
            parse_local_voice_command("Repeat", "hey jimmy", false),
            Some(LocalVoiceCmd::RepeatLast)
        );
        assert_eq!(
            parse_local_voice_command("Jimmy, repeat that.", "hey jimmy", false),
            Some(LocalVoiceCmd::RepeatLast)
        );
        assert_eq!(
            parse_local_voice_command("Anna repeat", "hey anna", false),
            Some(LocalVoiceCmd::RepeatLast)
        );
        assert_eq!(
            parse_local_voice_command("Hey Anna, repeat that!", "hey anna", false),
            Some(LocalVoiceCmd::RepeatLast)
        );
        assert_eq!(
            parse_local_voice_command("Say that again?", "hey anna", false),
            Some(LocalVoiceCmd::RepeatLast)
        );
        assert_eq!(
            parse_local_voice_command("Anna repeat the unit tests", "hey anna", false),
            None
        );
        // "Any updates?" flushes queued updates locally only when queue is non-empty;
        // otherwise it falls through to the Plexa operator.
        assert_eq!(
            parse_local_voice_command("Any updates?", "hey jimmy", true),
            Some(LocalVoiceCmd::DeliverUpdates)
        );
        assert_eq!(
            parse_local_voice_command("Any updates?", "hey jimmy", false),
            None
        );
        assert_eq!(
            parse_local_voice_command("tell session 3 hi", "hey jimmy", true),
            None
        );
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
        assert!(
            ex.blocks_updates(t0 + Duration::from_secs(7)),
            "there must be a moment to call Jimmy by name before the next update"
        );
        assert!(
            !ex.blocks_updates(t0 + Duration::from_secs(9)),
            "nothing listens after an update, so the next one need not wait long"
        );
    }

    fn sample_update() -> PlexaEventUpdate {
        PlexaEventUpdate {
            kind: PlexaEventKind::Finished,
            session_number: 1,
            project: "/work/oven".into(),
            project_name: "oven".into(),
            title: "Bake".into(),
            detail: String::new(),
            is_subagent: false,
            origin: Default::default(),
        }
    }

    #[test]
    fn only_a_turn_meant_for_jimmy_can_authorize_something_risky() {
        let turn = |source, speaker| {
            turn_trust(Some(TurnInfo {
                turn: 1,
                source,
                speaker,
                capped: false,
            }))
        };
        use TurnTrust::{Ambient, Deliberate};
        assert_eq!(turn(TurnSource::PushToTalk, Speaker::Unsure), Deliberate);
        assert_eq!(turn(TurnSource::Name, Speaker::User(0.6)), Deliberate);
        assert_eq!(turn(TurnSource::FollowUp, Speaker::User(0.6)), Deliberate);
        assert_eq!(turn(TurnSource::FollowUp, Speaker::Unsure), Ambient);
        assert_eq!(turn(TurnSource::Wake, Speaker::Other(0.0)), Ambient);
        assert_eq!(turn_trust(None), Ambient);
    }

    #[test]
    fn push_to_talk_outlasts_a_button_that_slips() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut button = TalkButton::default();
        button.let_go(at(0));
        assert_eq!(button.wait(at(0)), None, "nothing was being said");

        assert!(button.press(at(0)));
        button.let_go(at(5_000));
        assert_eq!(button.wait(at(5_100)), Some(Duration::from_millis(300)));
        assert_eq!(button.released(at(5_100)), None);
        assert!(!button.press(at(5_200)), "the same turn goes on");
        assert_eq!(button.released(at(9_000)), None);

        button.let_go(at(9_000));
        // A second report of the same release doesn't put off the end.
        button.let_go(at(9_300));
        assert_eq!(button.released(at(9_400)), Some(Duration::from_millis(9_000)));
        assert_eq!(button.released(at(9_500)), None);
        assert!(button.press(at(9_600)), "this one is new");
    }

    #[test]
    fn plain_agreement_needs_no_working_on_it() {
        for text in ["Okay, cool. That works for me. Um", "Sounds good, thanks.", "Yeah that's fine"] {
            assert!(only_agrees(text), "{text}");
        }
        for text in ["Okay, push it", "Yeah keep me posted", "That works, tell session five"] {
            assert!(!only_agrees(text), "{text}");
        }
    }

    #[test]
    fn never_mind_drops_what_needed_a_confirmation() {
        let dir = tempfile::tempdir().unwrap();
        let held = ApprovalStore::for_vault(dir.path());
        let hold = || {
            let action = jimmy_plaud::HeldAction::Shell {
                command: "git push".into(),
                cwd: "/work/oven".into(),
            };
            let risks = action.assess().kinds();
            held.hold(action, risks, jimmy_plaud::ApprovalOrigin::User, None)
                .unwrap();
        };
        hold();
        assert!(!calls_off(&held, "stop talking"));
        assert!(!calls_off(&held, "confirm"));
        assert_eq!(held.pending().unwrap().len(), 1);
        for words in ["never mind", "Jimmy, cancel that."] {
            hold();
            assert!(calls_off(&held, words), "{words}");
            assert!(held.pending().unwrap().is_empty(), "{words}");
        }
    }

    #[test]
    fn an_update_refused_while_the_user_talks_is_said_in_full_later() {
        let mut updates = UpdateDeliveryState::default();
        let now = Instant::now();
        let update = PlexaEventUpdate {
            session_number: 5,
            detail: "All tests pass.".into(),
            ..sample_update()
        };
        assert!(updates.enqueue(update, now));
        let item = updates.pop_next().unwrap();
        let text = "Session five finished. All of its tests pass now.";
        let progress = SpokenProgress::new(text.into(), None);
        updates.mark_speaking(item.log_id, item.update, progress);
        // The session refused it, so playback never started.
        updates.interrupt_in_flight(now);
        let mut item = updates.pop_next().unwrap();
        let progress = item.progress.as_mut().unwrap();
        assert_eq!(progress.prepare_next_utterance("Back to that update"), text);
    }

    #[test]
    fn stop_drops_what_was_cut_off_and_nothing_else() {
        let mut updates = UpdateDeliveryState::default();
        let now = Instant::now();
        for session_number in [5, 6] {
            let update = PlexaEventUpdate {
                session_number,
                detail: format!("Session {session_number} is done."),
                ..sample_update()
            };
            assert!(updates.enqueue(update, now));
        }
        let item = updates.pop_next().unwrap();
        let repeat = item.update.clone();
        let progress = SpokenProgress::new("Session five is done.".into(), None);
        updates.mark_speaking(item.log_id, item.update, progress);
        updates.mark_playback_started(now);
        updates.interrupt_in_flight(now + Duration::from_secs(2));

        assert_eq!(updates.drop_interrupted(now).len(), 1);
        assert_eq!(updates.pop_next().unwrap().update.session_number, 6);
        assert!(!updates.enqueue(repeat, now), "it must not come back");
        for said in ["stop", "Jimmy, stop.", "never mind", "That's enough"] {
            assert_eq!(
                parse_local_voice_command(said, "hey jimmy", false),
                Some(LocalVoiceCmd::StopTalking),
                "{said}"
            );
        }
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
    fn exchange_tracker_recovers_wedged_speaking_when_speak_start_never_arrives() {
        let t0 = Instant::now();
        let mut ex = ExchangeTracker::default();
        ex.on_explicit_wrap_up();
        // Exact 22:07:30 bug: queued TTS ("You're welcome.") whose SpeakStart/SpeakEnd
        // was silently dropped by a stale-turn race.
        ex.mark_speak_queued(t0);
        assert!(ex.blocks_updates(t0 + Duration::from_secs(2)));
        assert!(
            ex.next_deadline(t0).is_some(),
            "must schedule wake deadline so recv_timeout wakes up to recover"
        );
        let (_, recovered_early) = ex.expire(t0 + Duration::from_secs(3));
        assert!(!recovered_early);
        let (_, recovered) = ex.expire(t0 + Duration::from_secs(MAX_UNSTARTED_SPEAK_SECS + 1));
        assert!(recovered, "must auto-recover wedged speaking latch after 8s");
        assert!(
            !ex.blocks_updates(t0 + Duration::from_secs(MAX_UNSTARTED_SPEAK_SECS + 1)),
            "queued proactive updates and watchdog sweeps must resume immediately"
        );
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
                origin: Default::default(),
            }),
            PlaudMsg::Event {
                event: ServerEvent::SpeechEnd { turn: 1 },
                audio: None,
                info: None,
            },
            PlaudMsg::Event {
                event: ServerEvent::Final {
                    turn: 1,
                    transcript: jimmy_proto::Transcript::default(),
                },
                audio: None,
                info: None,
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
        assert_eq!(
            pick_canned_ack("What's going on with Oathproof?", 0),
            "Checking."
        );
        assert_eq!(pick_canned_ack("Check on session 3", 2), "Let me check.");
        assert_eq!(pick_canned_ack("Yes.", 0), "One moment.");
        assert_eq!(pick_canned_ack("Tell them to push it", 1), "Working on it.");
        assert_eq!(pick_canned_ack("Send that over", 2), "One second.");
        assert_eq!(pick_canned_ack("Do that too", 3), "Just a second.");
        // None of the pre-LLM acks may imply "yes", agreement, or completed action.
        for i in 0..8 {
            for sample in ["Did it finish?", "Tell session 80 to ship it"] {
                let ack = pick_canned_ack(sample, i);
                assert!(
                    !matches!(ack, "Yep." | "Sure." | "Okay." | "Got it." | "On it."),
                    "misleading pre-LLM ack: {ack}"
                );
            }
        }
    }

    #[test]
    fn ignores_standalone_thinking_fillers() {
        assert!(is_filler_only("Um"));
        assert!(is_filler_only("uh... hmm"));
        assert!(!is_filler_only("Yes."));
        assert!(!is_filler_only("Um check Oathproof"));
    }

    #[test]
    fn update_delivery_state_machine_preserves_interrupted_updates_until_done() {
        let t0 = Instant::now();
        let mut st = UpdateDeliveryState::default();
        let mk = |n: u32, kind: PlexaEventKind, detail: &str| PlexaEventUpdate {
            kind,
            session_number: n,
            project: "/p".into(),
            project_name: "Oathproof".into(),
            title: "T".into(),
            detail: detail.into(),
            is_subagent: false,
            origin: Default::default(),
        };

        // 1. Deduplicates while preserving FIFO order.
        assert!(st.enqueue(mk(78, PlexaEventKind::Finished, "first"), t0));
        assert!(st.enqueue(mk(42, PlexaEventKind::NeedsYou, "pick option"), t0));
        assert!(st.enqueue(mk(78, PlexaEventKind::Finished, "newer detail"), t0));
        assert_eq!(st.len(), 2);

        // 2. Pop #78 and begin speaking -> NOT yet delivered!
        let item = st.pop_next().unwrap();
        assert_eq!(item.update.session_number, 78);
        assert_eq!(item.update.detail, "newer detail");
        let mut p1 = SpokenProgress::new(
            "Oathproof session 78 finished the audit. It also wants to know whether to merge branch alpha or beta next."
                .into(),
            Some("oathproof session 78".into()),
        );
        p1.mark_started(t0);
        st.mark_speaking(item.log_id, item.update, p1);
        assert!(
            st.in_flight
                .as_ref()
                .is_some_and(|f| !f.progress.fully_delivered)
        );

        // 3. Ryan interrupts after 5.0 s (finished sentence 1!) -> saved back to FRONT
        //    with position marker snapped to sentence 2, ahead of #42, NOT in last_announced!
        let saved = st
            .interrupt_in_flight(t0 + Duration::from_secs(5))
            .expect("must save interrupted update");
        assert_eq!(saved.update.session_number, 78);
        assert!(saved.was_interrupted);
        let pos = saved.progress.as_ref().unwrap().spoken_words;
        assert_eq!(
            pos, 6,
            "should snap cleanly to start of sentence 2 (word 6), got {pos}"
        );
        assert!(st.in_flight.is_none());
        assert_eq!(st.len(), 2);

        // 4. After Ryan's conversation ends, #78 pops first and resumes RIGHT AT SENTENCE 2
        //    with zero LLM call!
        let mut replay = st.pop_next().unwrap();
        assert_eq!(replay.update.session_number, 78);
        let mut p2 = replay.progress.take().unwrap();
        let resumed_text = p2.prepare_next_utterance("Back to that update");
        assert!(
            resumed_text.contains("Picking up on oathproof session 78"),
            "unexpected resume text: {resumed_text}"
        );
        assert!(
            resumed_text.contains("It also wants to know whether to merge"),
            "must resume cleanly from sentence 2: {resumed_text}"
        );
        assert!(
            !resumed_text.contains("finished the audit"),
            "must not re-read already-spoken sentence 1: {resumed_text}"
        );
        p2.mark_started(t0 + Duration::from_secs(20));
        st.mark_speaking(replay.log_id, replay.update, p2);

        // 5. If interrupted a SECOND time quickly, still saved cleanly!
        assert!(st.interrupt_in_flight(t0 + Duration::from_secs(21)).is_some());
        let mut replay2 = st.pop_next().unwrap();
        let p3 = replay2.progress.take().unwrap();
        st.mark_speaking(replay2.log_id, replay2.update, p3);

        // 6. SpeakEnd(Done) finally marks delivered & suppresses safety-net poll echoes!
        let delivered = st.mark_delivered(t0 + Duration::from_secs(30));
        assert!(
            delivered
                .as_ref()
                .is_some_and(|d| d.progress.full_text.contains("finished the audit"))
        );
        assert!(st.in_flight.is_none());
        assert!(
            !st.enqueue(
                mk(78, PlexaEventKind::Finished, ""),
                t0 + Duration::from_secs(40)
            ),
            "delivered update should suppress empty safety-net poll echo"
        );

        // 7. #42 is still right behind it in the queue!
        let next = st.pop_next().unwrap();
        assert_eq!(next.update.session_number, 42);
    }

    #[test]
    fn speech_start_only_cancels_proactive_updates_never_user_turns() {
        let slot: ActiveCancelSlot = Arc::new(Mutex::new(None));

        let user_flag = Arc::new(AtomicBool::new(false));
        *slot.lock().unwrap() = Some((CancelKind::UserTurn, user_flag.clone()));
        trigger_cancel(&slot, true);
        assert!(
            !user_flag.load(Ordering::Acquire),
            "stray speech must never cancel an in-flight user request"
        );
        trigger_cancel(&slot, false);
        assert!(
            user_flag.load(Ordering::Acquire),
            "explicit mute/shutdown must cancel any active turn"
        );

        let upd_flag = Arc::new(AtomicBool::new(false));
        *slot.lock().unwrap() = Some((CancelKind::ProactiveUpdate, upd_flag.clone()));
        trigger_cancel(&slot, true);
        assert!(
            upd_flag.load(Ordering::Acquire),
            "user speech must cancel proactive update summarization so user goes first"
        );
    }

    #[test]
    fn parses_hold_on_interrupt_commands_without_false_matches() {
        assert_eq!(
            parse_local_voice_command("Hold on", "hey jimmy", true),
            Some(LocalVoiceCmd::HoldOn)
        );
        assert_eq!(
            parse_local_voice_command("Jimmy, wait a second!", "hey jimmy", true),
            Some(LocalVoiceCmd::HoldOn)
        );
        assert_eq!(
            parse_local_voice_command("Wait.", "hey anna", false),
            Some(LocalVoiceCmd::HoldOn)
        );
        assert_eq!(
            parse_local_voice_command("Wait until tests pass on session 5", "hey jimmy", true),
            None
        );
        assert_eq!(
            parse_local_voice_command(
                "Stop bringing it up. I've said stop bringing it up before. Stop bringing it up.",
                "hey jimmy",
                false
            ),
            Some(LocalVoiceCmd::DismissUnresolved {
                session: None,
                all: false
            })
        );
        assert_eq!(
            parse_local_voice_command("Dismiss session two", "hey jimmy", false),
            Some(LocalVoiceCmd::DismissUnresolved {
                session: Some(2),
                all: false
            })
        );
        assert_eq!(
            parse_local_voice_command("Clear all unresolved", "hey jimmy", false),
            Some(LocalVoiceCmd::DismissUnresolved {
                session: None,
                all: true
            })
        );
        assert_eq!(
            parse_local_voice_command("Hey Jimmy, start meeting", "hey jimmy", false),
            Some(LocalVoiceCmd::StartMeeting { with: None })
        );
        assert_eq!(
            parse_local_voice_command("Record this conversation", "hey jimmy", false),
            Some(LocalVoiceCmd::StartMeeting { with: None })
        );
        assert_eq!(
            parse_local_voice_command("Hey Jimmy start meeting with Alex please", "hey jimmy", false),
            Some(LocalVoiceCmd::StartMeeting {
                with: Some("Alex".into())
            })
        );
        assert_eq!(
            parse_local_voice_command("Hey Jimmy stop meeting", "hey jimmy", false),
            Some(LocalVoiceCmd::StopMeeting)
        );
        assert_eq!(
            parse_local_voice_command("Stop recording this call", "hey jimmy", false),
            Some(LocalVoiceCmd::StopMeeting)
        );
        assert_eq!(
            parse_local_voice_command("Hey Jimmy, interrupt session 50", "hey jimmy", false),
            Some(LocalVoiceCmd::InterruptSession {
                session: 50,
                clear_queue: false
            })
        );
        assert_eq!(
            parse_local_voice_command("Stop session fifty two right now", "hey jimmy", false),
            Some(LocalVoiceCmd::InterruptSession {
                session: 52,
                clear_queue: false
            })
        );
        assert_eq!(
            parse_local_voice_command(
                "Interrupt session 50 and clear its queue",
                "hey jimmy",
                false
            ),
            Some(LocalVoiceCmd::InterruptSession {
                session: 50,
                clear_queue: true
            })
        );
        assert_eq!(
            parse_local_voice_command(
                "Interrupt session 50 and tell it to fix the hands",
                "hey jimmy",
                false
            ),
            None,
            "interrupt + new instructions must flow to Voice Jimmy for atomic interrupt_send"
        );
        assert_eq!(
            parse_local_voice_command("Hey Jimmy, clear your context", "hey jimmy", false),
            Some(LocalVoiceCmd::ResetContext)
        );
        assert_eq!(
            parse_local_voice_command("Garbage collect", "hey jimmy", false),
            Some(LocalVoiceCmd::ResetContext)
        );
        assert_eq!(
            parse_local_voice_command("Hey Jimmy, auto pilot on", "hey jimmy", false),
            Some(LocalVoiceCmd::SetAutoPilot(true))
        );
        assert_eq!(
            parse_local_voice_command("Turn off auto approval", "hey jimmy", false),
            Some(LocalVoiceCmd::SetAutoPilot(false))
        );
    }

    #[test]
    fn task_result_delivery_requeues_on_interruption_until_done() {
        let t0 = Instant::now();
        let mut st = TaskResultDeliveryState::default();
        st.enqueue(
            "Oathproof session 83 finished rendering. Next it will export the turnaround sheets for your review."
                .into(),
            Some("Oathproof session 83".into()),
            false,
        );
        st.enqueue("Which session should get the balance matrix?".into(), None, true);

        let mut first = st.pop_next().unwrap();
        assert!(!first.progress.was_interrupted);
        first.progress.mark_started(t0);
        st.mark_speaking(first);

        // User interrupts at 4.5 s (past sentence 1) -> saved back to front with position marker!
        assert!(st.interrupt_in_flight(t0 + Duration::from_secs(5)));
        assert!(st.in_flight.is_none());

        let mut replay = st.pop_next().unwrap();
        assert!(replay.progress.was_interrupted);
        let resumed = replay.progress.prepare_next_utterance("Back to that check");
        assert!(
            resumed.contains("Next it will export"),
            "must resume right at sentence 2: {resumed}"
        );
        st.mark_speaking(replay);
        assert!(
            st.mark_delivered()
                .is_some_and(|s| s.contains("Oathproof session 83 finished rendering"))
        );

        let second = st.pop_next().unwrap();
        assert!(second.needs_user);
        assert!(!second.progress.was_interrupted);
    }

    #[test]
    fn the_no_auto_pilot_flag_only_affects_this_run() {
        let dir = tempfile::tempdir().unwrap();
        let switch = AutoPilotSwitch::for_vault(dir.path());
        switch.set(true, "test").unwrap();
        let mut control = AutoPilotControl {
            switch: AutoPilotSwitch::for_vault(dir.path()),
            is_allowed: false,
        };
        assert!(!control.is_on());
        assert!(switch.is_on(), "the saved setting is the user's");
        control.set(false, "voice").unwrap();
        assert!(!switch.is_on() && !control.is_on());
        // Asking for it during the run is clear enough.
        control.set(true, "voice").unwrap();
        assert!(switch.is_on() && control.is_on());
    }

    #[test]
    fn confirmations_about_one_session_are_said_together_and_once() {
        let mut st = TaskResultDeliveryState::default();
        let topic = || Some("demo session 5".to_owned());
        st.enqueue("Sent that to demo, session 5.".into(), topic(), false);
        st.enqueue("Sent that to session 5.".into(), topic(), false);
        st.enqueue("It picked it up.".into(), topic(), false);
        st.enqueue("Sent that to session 6.".into(), Some("demo session 6".into()), false);
        let first = st.pop_next().unwrap();
        assert_eq!(first.progress.full_text, "Sent that to demo, session 5. It picked it up.");
        st.mark_speaking(first);
        st.enqueue("Sent that to session 5.".into(), topic(), false);
        st.mark_delivered();
        st.enqueue("Sent that to session 5!".into(), topic(), false);
        assert_eq!(st.pending.len(), 1, "only session 6 is left");

        assert!(repeats("Sent it.", "Sent it to session 5."));
        assert!(!repeats("It picked it up.", "It hasn't picked it up yet."));

        // News and questions are never swallowed.
        st.enqueue("Session 5 failed 3 tests.".into(), topic(), false);
        st.enqueue("Should session 5 go on?".into(), topic(), true);
        assert_eq!(st.pending.len(), 3);
        assert!(st.pending.back().unwrap().needs_user);
    }

    #[test]
    fn every_request_hears_whether_the_agent_started() {
        const WORKING: &str = "Session 5 is working on it.";
        let mut st = TaskResultDeliveryState::default();
        let topic = || Some("demo session 5".to_owned());
        let told = |st: &mut TaskResultDeliveryState, text: &str| {
            st.enqueue(text.into(), topic(), false);
            let next = st.pop_next()?;
            st.mark_speaking(next);
            st.mark_delivered()
        };
        assert_eq!(told(&mut st, WORKING).as_deref(), Some(WORKING));
        assert_eq!(told(&mut st, WORKING), None, "nothing new was asked");
        st.expect_news();
        assert_eq!(told(&mut st, WORKING).as_deref(), Some(WORKING));

        // It started before Jimmy got to say that it has to wait.
        let waiting = format!("Session 5 is still busy, so your message is waiting in its inbox. {WILL_TELL}");
        st.enqueue(waiting.clone(), topic(), false);
        let started = "Session 5 has started on your message.";
        assert_eq!(told(&mut st, started).as_deref(), Some(started));
        // Once it has said so, the start is news.
        st.expect_news();
        assert_eq!(told(&mut st, &waiting), Some(waiting));
        assert_eq!(told(&mut st, started).as_deref(), Some(started));
    }

    #[test]
    fn the_same_words_about_another_question_are_told_again() {
        let now = Instant::now();
        let mk = |kind, id: &str| PlexaEventUpdate {
            kind,
            session_number: 5,
            project: "/srv/demo".into(),
            project_name: "demo".into(),
            title: "Task 5".into(),
            detail: "Allow Bash: cargo test?".into(),
            is_subagent: false,
            origin: jimmy_plaud::UpdateOrigin {
                session_key: "key-5".into(),
                subject: Some(id.into()),
                ..Default::default()
            },
        };
        for kind in [PlexaEventKind::NeedsYou, PlexaEventKind::Finished] {
            let mut st = UpdateDeliveryState::default();
            assert!(st.enqueue(mk(kind, "1"), now));
            let item = st.pop_next().unwrap();
            st.record_silent_skip(&item.update, now);
            assert!(!st.enqueue(mk(kind, "1"), now), "{kind:?}: told already");
            assert!(st.enqueue(mk(kind, "2"), now), "{kind:?}: a new one");
        }
    }

    #[test]
    fn updates_that_were_given_up_on_are_kept_for_the_log() {
        let t0 = Instant::now();
        let mut st = UpdateDeliveryState::default();
        for n in 0..17 {
            st.enqueue(
                PlexaEventUpdate {
                    kind: PlexaEventKind::Finished,
                    session_number: n,
                    project: "/srv/demo".into(),
                    project_name: "demo".into(),
                    title: "Task".into(),
                    detail: "Done".into(),
                    is_subagent: false,
                    origin: Default::default(),
                },
                t0,
            );
        }
        assert_eq!(st.dropped.len(), 1);
        assert_eq!(st.prune_stale(t0 + MAX_QUEUED_UPDATE_AGE), 16);
        assert_eq!(st.dropped.len(), 17);
        let plain = plain_update(&st.dropped[0].0.update);
        assert!(plain.contains("demo, Task (session 0) finished"), "{plain}");
    }

    #[test]
    fn proactive_update_dedup_hashes_session_and_text_across_time_truncation_and_restarts() {
        let dir = tempfile::tempdir().unwrap();
        let persist = dir.path().join("announced-updates.json");
        let t0 = Instant::now();
        let mk = |n: u32, kind: PlexaEventKind, detail: &str| PlexaEventUpdate {
            kind,
            session_number: n,
            project: "/hq/projects/dev/games/oathproof".into(),
            project_name: "oathproof".into(),
            title: "Direct3D".into(),
            detail: detail.into(),
            is_subagent: false,
            origin: Default::default(),
        };

        let mut st = UpdateDeliveryState::with_persistence(persist.clone());
        let long_body = format!(
            "Switched Asset Studio to ComfyUI 0.49 with fallback. {}",
            "benchmark detail ".repeat(200)
        );
        // Simulate parse_plexa_event's 2,500-char truncation on the initial event.
        let mut truncated: String = long_body.chars().take(2_500).collect();
        truncated.push_str("...");

        assert!(st.enqueue(mk(84, PlexaEventKind::Finished, &truncated), t0));
        // Duplicate while already queued (e.g. double session.finished 1s apart) is ignored.
        assert!(!st.enqueue(
            mk(84, PlexaEventKind::Finished, &truncated),
            t0 + Duration::from_secs(1)
        ));
        let item = st.pop_next().unwrap();
        st.mark_speaking(
            item.log_id,
            item.update,
            SpokenProgress::new("Oathproof session 84 finished.".into(), None),
        );
        assert!(st.mark_delivered(t0 + Duration::from_secs(15)).is_some());

        // 1. Exact 09:57 incident: same update arrives 68s later (past the old 60s timer!)
        //    OR 10 minutes later with whitespace changes -> must be skipped!
        assert!(
            !st.enqueue(
                mk(84, PlexaEventKind::Finished, &truncated),
                t0 + Duration::from_secs(83)
            ),
            "identical session.finished 68s after delivery must be skipped"
        );
        let whitespace_variant = format!("  {}\n\n", truncated.replace("  ", "   "));
        assert!(
            !st.enqueue(
                mk(84, PlexaEventKind::Finished, &whitespace_variant),
                t0 + Duration::from_secs(600)
            ),
            "whitespace-normalized identical update 10m later must be skipped"
        );

        // 2. Fallback poller fetches untruncated full text via `plexa last`:
        //    must match the exact same canonical prefix SHA-256 hash!
        assert!(
            st.is_already_delivered(&mk(84, PlexaEventKind::Finished, &long_body)),
            "full untruncated plexa last text must match truncated event hash"
        );

        // 3. Genuinely NEW finished update on the same session #84 arrives 2s later -> accepted!
        assert!(
            st.enqueue(
                mk(84, PlexaEventKind::Finished, "Textured the big monster and imported into Rigsmith."),
                t0 + Duration::from_secs(17)
            ),
            "genuinely new text on the same session must never be blocked"
        );

        // 4. Reloaded after service restart -> persisted hash still suppresses repeats!
        let mut reloaded = UpdateDeliveryState::with_persistence(persist);
        assert!(
            !reloaded.enqueue(
                mk(84, PlexaEventKind::Finished, &long_body),
                t0 + Duration::from_secs(1_200)
            ),
            "persisted hash must skip already-read updates even after service restart"
        );
        assert!(
            reloaded.enqueue(
                mk(85, PlexaEventKind::Finished, &long_body),
                t0 + Duration::from_secs(1_200)
            ),
            "different session number with same text must have a distinct hash"
        );

        // 5. GC prunes queued updates past TTL and purges dismissed NeedsYou alerts!
        let mut gc = UpdateDeliveryState::default();
        assert!(gc.enqueue(mk(51, PlexaEventKind::NeedsYou, "Sign in"), t0));
        assert!(gc.enqueue(mk(28, PlexaEventKind::Finished, "4h old lag report"), t0));
        assert_eq!(gc.purge_session(51, true), 1);
        assert_eq!(gc.len(), 1);
        assert_eq!(
            gc.prune_stale(t0 + MAX_QUEUED_UPDATE_AGE + Duration::from_secs(1)),
            1,
            "queued updates older than TTL must be garbage-collected"
        );
        assert!(gc.is_empty());
    }
}
