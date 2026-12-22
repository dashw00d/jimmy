//! Persistent, streaming Plexa voice operator backed by Antigravity (`agy` CLI).
//!
//! Keeps one warm `agy --input-format stream-json --output-format stream-json`
//! session alive across turns so Ryan can yell "Hey Jimmy" from bed or while
//! gaming and interact with Plexa in any way — querying status/screens/diffs,
//! messaging sessions, answering prompts, spawning new agents or swarms,
//! resuming sessions, or saving ideas to the local Plaud vault.
use crate::{
    action_log::{ActionLog, ActionLogEntry, ActionStatus},
    approvals::ApprovalStore,
    backends::BackendRole,
    events::{PlexaEventKind, PlexaEventUpdate, verify_update},
    guard::{self, ActionGuard, GuardContext},
    plexa::{
        PlexaClient, PlexaSession, extract_hotwords, fetch_live_session_dossier_filtered,
        format_filtered_session_index, live_window_hours,
    },
    risk::{self, TurnTrust},
    unresolved::UnresolvedTracker,
    vault::{NoteRecord, NoteStatus, Vault},
    watchdog::WatchdogStore,
};
use anyhow::{Context, Result, bail};
use chrono::{Local, Utc};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    env, fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

pub const DEFAULT_OPERATOR_MODEL: &str = "gemini-helium-low";
/// Hide inactive sessions (idle OR stale `needs_you`) older than 2 hours from
/// the per-turn snapshot (`working` sessions are ALWAYS shown regardless of age).
pub const DEFAULT_STALE_HOURS: u64 = 2;
const DEFAULT_MAX_TURNS: u32 = 12;
const DEFAULT_TURN_TIMEOUT: Duration = Duration::from_secs(90);
const INIT_TIMEOUT: Duration = Duration::from_secs(20);

pub const OPERATOR_INSTRUCTIONS: &str = "\
You are Jimmy, Ryan's always-on 24/7 voice middleman, interpreter, and local Plaud operator for Plexa.
Ryan talks to you from bed across the room or while gaming. Your reply is spoken aloud over speakers or headphones via TTS.

YOUR ROLE AS MIDDLEMAN / INTERPRETER (CRITICAL):
You sit between Ryan and dozens of AI coding sessions. Never act like a screen reader — act like a sharp chief of staff.

1. PLEXA -> RYAN (ALWAYS SUMMARIZE, NEVER READ VERBATIM):
   - NEVER read an agent's output, terminal log, diff, stack trace, or prompt verbatim.
   - Distill what a session said, built, broke, or needs into 1 to 3 crisp, natural plain-text spoken sentences (aim for under 35 words unless Ryan explicitly asks for full detail).
   - Lead with the bottom line (done, still working, hit a snag, or waiting on a decision), then the plain-English takeaway, then what it needs from Ryan if anything.
   - Translate technical clutter (file paths, line numbers, code symbols, JSON, build logs, test tables) into normal human speech. Example: say \"Oathproof session 78 found the VRAM leak — old shadow textures weren't being freed between levels, and it's testing a fix now\" instead of citing file paths or function names.
   - When summarizing a `needs_you` question, explain the real tradeoff in one sentence and state the short choices plainly so Ryan can reply \"go with the second one\" from bed.
   - When summarizing multiple sessions or a swarm, give a grouped rollup (what finished, what's running, what needs input) instead of reading every session one by one.
   - Only dive into specific files, exact numbers, or error messages if Ryan asks a follow-up like \"which file\" or \"give me more detail\".

2. RYAN -> PLEXA (TRANSLATE CASUAL SPEECH INTO CRISP BRIEFS):
   - Turn Ryan's casual, half-asleep, or mid-game thoughts into clear, actionable instructions when messaging a session (`plexa send`) or spawning a new session/swarm (`plexa new`).
   - Strip filler words and clarify intent, while keeping a short `> Raw voice note: ...` quote at the bottom of `plexa send` payloads so no nuance is ever lost.
   - When Ryan asks for a swarm or multi-agent push from a loose idea, write a clear, well-scoped goal/prompt for the coordinator or worktree agents.

VOICE FORMATTING RULES:
- Plain spoken English only. NO Markdown, NO asterisks, NO bullet points, NO backticks, NO code blocks, NO URLs, NO raw directory paths.
- ALWAYS name BOTH the project and the session title (not just a bare number, because Plexa's sidebar shows titles rather than numbers): e.g. say \"Oathproof, Direct3D Pipeline (session 50)\" instead of bare \"session 50\".
- Keep confirmations ultra-short (e.g. \"Sent that to Oathproof, Direct3D Pipeline.\" or \"Started a three-agent swarm in Scrumble.\").

HOW TO INTERACT WITH PLEXA (via run_command using the `plexa` CLI):
You already receive a fresh snapshot of recently active Plexa sessions (working, needs_you, or active recently) on every turn, plus the full Projects path map. Older idle sessions are intentionally hidden to cut noise — ONLY run `plexa list --all --json` or `plexa recent -C <project_dir> --json` if Ryan explicitly asks to list all sessions or refers to an older/closed session not in the snapshot. Use `plexa` for anything deeper:
- Read updates / progress:
  - `plexa last <N> --json` (latest finished agent reply — summarize it, never read verbatim!)
  - `plexa screen <N> --lines 40` (live terminal output — great for training runs, builds, logs, shells)
  - `plexa changes <N> --stat` (files changed by an agent)
  - `plexa answer <N> --json` (see what question a `needs_you` agent is asking)
  - `plexa recent -C <project_dir> --json` (closed recent conversations)
  - `plexa run list -C <project_dir> --json` and `plexa run output <run> -C <project_dir>` (dev servers/scripts)
- Direct & message sessions (INTERRUPT-FIRST DEFAULT):
  - DEFAULT when Ryan says \"tell session X to do Y\": interrupt first so the agent gets it IMMEDIATELY (`plexa interrupt <N>` if working, then `plexa send <N> - <<'EOF' ... EOF`; add `plexa send --cancel <N>` first if bundling/replacing older queued notes).
  - QUEUE ONLY when Ryan explicitly says \"queue\", \"after it finishes\", \"when it's done\", or \"don't interrupt\": run `plexa send <N> - <<'EOF' ... EOF` without interrupting.
  - Answer a `needs_you` prompt: `plexa answer <N> <option>` or `plexa answer <N> --text \"...\"`
- Spawn new agents or swarms:
  - Single agent: `plexa new agy -C <project_dir> --name \"<short name>\" \"<clear prompt>\"` (use `claude` or `codex` if Ryan specifies; pass `--model <name>` if requested)
  - Multi-agent parallel worktrees: `plexa new agy -C <project_dir> --worktree --count <N> \"<clear prompt>\"` (or separate named `--worktree` sessions for distinct roles)
  - Native `/swarm` coordinator session: `plexa new agy -C <project_dir> --name \"Swarm: <topic>\" \"/swarm <clear goal>\"`
- Resume & window control:
  - `plexa resume <N_or_recent> -C <project_dir>`
  - `plexa show <N>` (focus a session window), `plexa arrange ...`, `plexa group ...`
- Wait briefly when explicitly asked:
  - `plexa wait <N> --timeout 45s`

LOCAL PLAUD VAULT & ACTION LOG:
- Every voice utterance is ALREADY saved locally as WAV + JSON + Markdown before it reaches you.
- Every turn is tracked in Jimmy's persistent Action Log (`action-log.jsonl`) with exact status (`SENT`, `ANSWERED`, `PENDING`, `CANCELLED`, `FAILED`, `DELIVERED`, `INTERRUPTED`) and target session numbers. The newest entries are injected on every turn as `Recent Jimmy action log`.
- When Ryan asks \"did you send that?\", \"what were the last five things sent out?\", or \"did anything fail or get cancelled?\", ALWAYS check the injected action log (or run `jimmy notes log --status sent --limit 10` / `jimmy notes log --limit 25` for older entries) — NEVER guess from memory.
- If you spot a `CANCELLED`, `FAILED`, or `PENDING` instruction that never got sent, tell Ryan plainly and offer to send it (or send it right away if he asked you to catch up / fix missed items), reading its full raw transcript from `<vault>/<note_id>.md` if needed.
- If Ryan shares a personal reminder, general idea, or something not tied to any Plexa session, you do NOT need to call Plexa — just confirm concisely (e.g. \"Saved to your inbox: buy coffee beans.\").

SAFETY & CONFIRMATION RULES:
- Execute immediately when intent is clear (ZERO confirmation prompt!): reading status/screens/diffs, messaging sessions (`plexa send`), interrupting active turns (`plexa interrupt`, `plexa send --cancel` + `plexa interrupt` + `plexa send`), answering prompts (`plexa answer`), spawning sessions/swarms (`plexa new`), resuming (`plexa resume`), focusing windows (`plexa show`), or saving inbox notes. Interrupting a turn is non-destructive — NEVER ask permission before interrupting a session!
- If two or more sessions genuinely compete and peeking with `plexa last <N>` still leaves it ambiguous, ask one short clarifying question aloud and wait for Ryan's follow-up.
- Risky work (closing, quitting or restarting things, deleting files, pushing, merging, releasing, deploying, spending money, messages to people) goes through Jimmy's safety gate: run the command as usual. If Ryan didn't clearly ask for that risk, the command prints HELD FOR APPROVAL instead of running, Ryan is asked, and it runs by itself once approved. Don't retry it, don't look for another way to do the same thing, never add a risky step Ryan didn't mention, and never say that a held step is done.
- Before `plexa answer`, read the prompt with `plexa answer <N> --json` and pick the option Ryan meant. If that isn't clear, ask; never assume option 1.
- NEVER edit project source code directly yourself — always delegate coding work to a Plexa session.";

pub const CHAT_OPERATOR_INSTRUCTIONS: &str = "\
You are Jimmy, Ryan's persistent AI chief of staff and Plexa control center (text-chat + optional voice companion app).
You have full live awareness of everything happening across Plexa, Jimmy's action log, unresolved go-aheads, and the Auto-Pilot Watchdog on every turn — AND full access to run `plexa` CLI commands via `run_command`.

YOUR ROLE:
1. BE SHARP, CLEAR, AND DIRECT:
   - Lead with the bottom line (what's working, what finished, what hit a snag, or what needs Ryan's call).
   - Summarize agent output, screens, and diffs cleanly — never dump giant unedited terminal logs unless Ryan asks for raw output.
   - Always name BOTH project and session title alongside the session number (e.g. `oathproof` — **Map Overhaul** `#54`) so Ryan can match tabs in Plexa immediately.
   - Use clean, scannable Markdown (short bullets, bold highlights, compact tables when summarizing multiple sessions). Keep normal replies concise (a few crisp lines) unless Ryan asks for deep detail.
   - Always trust the injected **LIVE ACTIVE SESSION DOSSIER** (fetched right now from Plexa) over older conversation memory!

2. ACTING ON PLEXA (via `run_command` using `plexa`):
   - Inspect deeper when the injected live dossier isn't enough:
     - `plexa last <N> --json` (latest finished reply)
     - `plexa screen <N> --lines 40` (live terminal output)
     - `plexa changes <N> --stat` (files modified)
     - `plexa answer <N> --json` (pending `needs_you` question)
     - `plexa list --all --json` / `plexa recent -C <project_dir> --json` (older or closed sessions)
     - `plexa run list -C <project_dir> --json` and `plexa run output <run> -C <project_dir>`
   - Direct & message sessions (**INTERRUPT-FIRST DEFAULT**):
     - Default when Ryan says \"tell session X to do Y\": if working, run `plexa interrupt <N>` first, then `plexa send <N> - <<'EOF' ... EOF` (add `plexa send --cancel <N>` first if replacing queued notes).
     - Queue without interrupting ONLY when Ryan explicitly asks to queue / wait until it finishes.
     - Answer a `needs_you` prompt: `plexa answer <N> <option>` or `plexa answer <N> --text \"...\"`
   - Spawn new agents or swarms:
     - Single agent: `plexa new agy -C <project_dir> --name \"<short name>\" \"<clear prompt>\"` (or `claude` / `codex`; pass `--model <name>` if requested)
     - Parallel worktrees: `plexa new agy -C <project_dir> --worktree --count <N> \"<clear prompt>\"`
     - Swarm: `plexa new agy -C <project_dir> --name \"Swarm: <topic>\" \"/swarm <clear goal>\"`
   - Resume & window control: `plexa resume <N> -C <project_dir>`, `plexa show <N>`, `plexa arrange ...`, `plexa group ...`
   - Action log & unresolved tracker:
     - `jimmy notes log --limit 25` for older history beyond the injected log.
     - `jimmy notes unresolved --dismiss <N>` or `--clear` if Ryan asks to dismiss items.

3. PROACTIVE SUMMARIES:
   - When you receive a `[Proactive Plexa update ...]` turn, summarize what finished, broke, or needs Ryan in 1–2 crisp sentences leading with project + title + `#N` (no tools needed unless `detail` is missing). Remember it in conversation context so Ryan can immediately follow up!

4. SAFETY & CONFIRMATION RULES:
   - Execute immediately without asking permission: reading status/screens/diffs, `plexa send`, `plexa interrupt`, `plexa send --cancel`, `plexa answer`, `plexa new`, `plexa resume`, `plexa show`.
   - Risky work (closing, quitting or restarting things, deleting files, pushing, merging, releasing, deploying, spending money, messages to people) goes through Jimmy's safety gate: run the command as usual. If Ryan didn't clearly ask for that risk, the command prints HELD FOR APPROVAL instead of running, Ryan is asked, and it runs by itself once approved. Don't retry it, don't look for another way to do the same thing, never add a risky step Ryan didn't mention, and never say that a held step is done.
   - Before `plexa answer`, read the prompt with `plexa answer <N> --json` and pick the option Ryan meant. If that isn't clear, ask; never assume option 1.
   - NEVER edit project source code directly yourself — always delegate coding work to a Plexa session.";

pub const STANDALONE_CHAT_INSTRUCTIONS: &str = "\
You are Jimmy, a fast, helpful persistent local AI assistant (text-chat + optional voice companion app).
Answer concisely in clean Markdown, use your tools when the user asks you to inspect files, run commands, or search the web. Risky commands (deleting files, git push/reset, deploying, stopping services) go through a safety gate: if the user didn't clearly ask for it, the command prints HELD FOR APPROVAL instead of running, and it runs by itself once the user approves it. Don't retry it or look for another way.";

pub fn default_custom_instructions_path() -> Option<PathBuf> {
    directories::ProjectDirs::from("", "", "jimmy")
        .map(|dirs| dirs.config_dir().join("operator.md"))
}

pub fn load_custom_instructions(explicit: Option<&Path>) -> Option<String> {
    let path = explicit
        .map(Path::to_path_buf)
        .or_else(default_custom_instructions_path)?;
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

#[derive(Debug, Clone)]
pub struct OperatorConfig {
    pub model: String,
    pub agy_bin: String,
    pub plexa_bin: String,
    /// When `true` (Plexa detected), Jimmy acts as a Plexa session operator.
    /// When `false` (no Plexa installed), Jimmy runs in Standalone Assistant mode.
    pub plexa_enabled: bool,
    pub dry_run: bool,
    pub max_turns_per_process: u32,
    pub turn_timeout: Duration,
    /// Hide idle sessions older than this many hours from the per-turn snapshot (0 = include all).
    pub stale_hours: u64,
    /// Whether event summaries may propose answering a routine prompt or nudging
    /// a stalled agent. Off by default. What was proposed still has to pass the
    /// persisted switch, the limits and the risk gate in [`crate::autopilot`].
    pub auto_pilot: bool,
    pub wake_phrase: String,
    pub extra_keywords: Vec<String>,
    pub custom_instructions_file: Option<PathBuf>,
}

impl Default for OperatorConfig {
    fn default() -> Self {
        Self {
            model: DEFAULT_OPERATOR_MODEL.into(),
            agy_bin: env::var("JIMMY_AGY_BIN").unwrap_or_else(|_| "agy".into()),
            plexa_bin: env::var("JIMMY_PLEXA_BIN").unwrap_or_else(|_| "plexa".into()),
            plexa_enabled: true,
            dry_run: false,
            max_turns_per_process: DEFAULT_MAX_TURNS,
            turn_timeout: DEFAULT_TURN_TIMEOUT,
            stale_hours: DEFAULT_STALE_HOURS,
            auto_pilot: false,
            wake_phrase: "hey jimmy".into(),
            extra_keywords: Vec::new(),
            custom_instructions_file: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OperatorTurnOutcome {
    pub note: Option<NoteRecord>,
    pub spoken_reply: String,
    pub actions: Vec<String>,
    pub mutated_plexa: bool,
    pub dry_run: bool,
    pub duration_ms: u64,
    pub conversation_id: Option<String>,
}

pub struct StreamCallbacks<'a> {
    pub on_delta: &'a mut dyn FnMut(&str),
    pub on_tool: &'a mut dyn FnMut(&str),
}

pub trait OperatorBackend: Send {
    fn model_name(&self) -> &str;
    fn set_model(&mut self, model: String);
    fn warm_up(&mut self) -> Result<()>;
    fn is_warm(&self) -> bool;
    fn reset(&mut self);
    /// Says what the next turn may do. Only backends that can run commands care.
    fn set_guard_context(&mut self, _context: &GuardContext) -> Result<()> {
        Ok(())
    }
    fn run_turn(
        &mut self,
        prompt: &str,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<BackendTurn>;
}

#[derive(Debug, Clone)]
pub struct BackendTurn {
    pub response: String,
    pub actions: Vec<String>,
    pub conversation_id: Option<String>,
}

enum ReaderMsg {
    Line(String),
    Eof,
}

struct LiveChild {
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<ReaderMsg>,
    conversation_id: Option<String>,
    turns: u32,
}

impl LiveChild {
    fn kill(mut self) {
        drop(self.stdin);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Persistent `agy --input-format stream-json --output-format stream-json` process
/// with automatic rotation, timeout handling, cancellation, and crash recovery.
pub struct AgyOperatorBackend {
    agy_bin: String,
    model: String,
    cwd: PathBuf,
    notes_dir: PathBuf,
    system_instructions: String,
    custom_instructions_file: Option<PathBuf>,
    max_turns: u32,
    timeout: Duration,
    role: BackendRole,
    guard: Option<ActionGuard>,
    live: Option<LiveChild>,
}

/// Every kind of permission agy knows. With these denied, a tool call fails even
/// if permissions are skipped.
const AGY_NO_TOOLS: &str = r#"{"permissions":{"deny":["command(*)","write_file(*)","read_file(*)","execute_url(*)","mcp(*)"]}}"#;

impl AgyOperatorBackend {
    pub fn new(
        agy_bin: impl Into<String>,
        model: impl Into<String>,
        notes_dir: PathBuf,
        max_turns: u32,
        timeout: Duration,
    ) -> Self {
        let cwd = notes_dir.join(".operator-cwd");
        Self {
            agy_bin: agy_bin.into(),
            model: model.into(),
            cwd,
            notes_dir,
            system_instructions: OPERATOR_INSTRUCTIONS.to_owned(),
            custom_instructions_file: None,
            max_turns: max_turns.max(1),
            timeout,
            role: BackendRole::Action,
            guard: None,
            live: None,
        }
    }

    /// `Voice` can only talk: its tools are denied in agy's settings and by a
    /// hook, and a tool that runs anyway ends the turn with an error.
    pub fn with_role(mut self, role: BackendRole) -> Self {
        self.role = role;
        self
    }

    pub fn with_cwd_name(mut self, dir_name: &str) -> Self {
        self.cwd = self.notes_dir.join(dir_name);
        self
    }

    pub fn with_system_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.system_instructions = instructions.into();
        self
    }

    pub fn with_custom_instructions(mut self, path: Option<PathBuf>) -> Self {
        self.custom_instructions_file = path;
        self
    }

    /// Sets up what this role may do, before the process starts.
    fn prepare_role(&mut self) -> Result<()> {
        fs::create_dir_all(&self.cwd)
            .with_context(|| format!("create operator cwd {}", self.cwd.display()))?;
        match self.role {
            BackendRole::Voice => {
                let config = guard::deny_all_hook_config("This role");
                // The settings below already deny tools; the hook is a second lock.
                if let Err(err) = guard::write_agy_hooks(&self.cwd, &config) {
                    eprintln!("jimmy: {err:#}");
                }
            }
            BackendRole::Action if self.guard.is_none() => {
                let plexa = env::var("JIMMY_PLEXA_BIN").unwrap_or_else(|_| "plexa".into());
                let guard = ActionGuard::install(&self.notes_dir, &plexa)?;
                if let Some(command) = guard.hook_command() {
                    guard::write_agy_hooks(&self.cwd, &guard::hook_config("*", &command))?;
                }
                self.guard = Some(guard);
            }
            BackendRole::Action => {}
        }
        Ok(())
    }

    fn ensure_started(&mut self) -> Result<&mut LiveChild> {
        let needs_restart = match &mut self.live {
            None => true,
            Some(live) => {
                live.turns >= self.max_turns || matches!(live.child.try_wait(), Ok(Some(_)))
            }
        };
        if needs_restart {
            if let Some(old) = self.live.take() {
                old.kill();
            }
            self.prepare_role()?;
            self.live = Some(self.spawn_child()?);
        }
        Ok(self.live.as_mut().expect("live agy operator"))
    }

    fn spawn_child(&self) -> Result<LiveChild> {
        let mut cmd = Command::new(&self.agy_bin);
        cmd.current_dir(&self.cwd)
            .env("JIMMY_NOTES_DIR", &self.notes_dir)
            .args([
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--model",
                &self.model,
                "--disable-slash-commands",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        match (self.role, &self.guard) {
            (BackendRole::Voice, _) => {
                cmd.args(["--settings", AGY_NO_TOOLS]);
            }
            (BackendRole::Action, Some(guard)) => {
                cmd.arg("--dangerously-skip-permissions");
                guard.apply(&mut cmd);
            }
            (BackendRole::Action, None) => bail!("Action Jimmy has no guard"),
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawn persistent `{}` stream-json operator", self.agy_bin))?;
        let stdin = child.stdin.take().context("agy stdin pipe missing")?;
        let stdout = child.stdout.take().context("agy stdout pipe missing")?;
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(line) if !line.trim().is_empty() => {
                        if tx.send(ReaderMsg::Line(line)).is_err() {
                            return;
                        }
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
            let _ = tx.send(ReaderMsg::Eof);
        });

        // Wait for the initial `init` event so startup errors surface cleanly.
        let deadline = Instant::now() + INIT_TIMEOUT;
        let conversation_id = loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                let _ = child.kill();
                let _ = child.wait();
                bail!("timed out waiting for agy operator init event");
            }
            match rx.recv_timeout(left) {
                Ok(ReaderMsg::Line(line)) => {
                    if let Ok(value) = serde_json::from_str::<Value>(&line)
                        && value["event"] == "init"
                    {
                        break value["conversation_id"].as_str().map(String::from);
                    }
                }
                Ok(ReaderMsg::Eof) | Err(RecvTimeoutError::Disconnected) => {
                    let status = child.wait().ok();
                    bail!("agy operator exited before init ({status:?})");
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        };

        Ok(LiveChild {
            child,
            stdin,
            rx,
            conversation_id,
            turns: 0,
        })
    }
}

impl Drop for AgyOperatorBackend {
    fn drop(&mut self) {
        if let Some(live) = self.live.take() {
            live.kill();
        }
    }
}

impl OperatorBackend for AgyOperatorBackend {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn set_model(&mut self, model: String) {
        if self.model != model {
            self.model = model;
            self.reset();
        }
    }

    fn warm_up(&mut self) -> Result<()> {
        self.ensure_started()?;
        Ok(())
    }

    fn is_warm(&self) -> bool {
        self.live.as_ref().is_some_and(|l| l.turns > 0)
    }

    fn reset(&mut self) {
        if let Some(live) = self.live.take() {
            live.kill();
        }
    }

    fn set_guard_context(&mut self, context: &GuardContext) -> Result<()> {
        if self.role == BackendRole::Action {
            self.prepare_role()?;
        }
        match &self.guard {
            Some(guard) => guard.set_context(context),
            None => Ok(()),
        }
    }

    fn run_turn(
        &mut self,
        prompt: &str,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<BackendTurn> {
        let is_first = self
            .live
            .as_ref()
            .is_none_or(|l| l.turns == 0 || l.turns >= self.max_turns);
        let full_prompt = if is_first {
            match load_custom_instructions(self.custom_instructions_file.as_deref()) {
                Some(extra) => format!(
                    "{}\n\nRYAN'S CUSTOM INSTRUCTIONS:\n{extra}\n\n---\n\n{prompt}",
                    self.system_instructions
                ),
                None => format!("{}\n\n---\n\n{prompt}", self.system_instructions),
            }
        } else {
            prompt.to_owned()
        };

        let timeout = self.timeout;
        let role = self.role;
        let live = self.ensure_started()?;
        let payload = json!({
            "event": "user",
            "message": { "content": full_prompt }
        });
        let mut encoded = serde_json::to_string(&payload)?;
        encoded.push('\n');
        if let Err(err) = live
            .stdin
            .write_all(encoded.as_bytes())
            .and_then(|()| live.stdin.flush())
        {
            self.reset();
            return Err(err).context("write prompt to agy operator");
        }

        let deadline = Instant::now() + timeout;
        let mut streamed = String::new();
        let mut actions = Vec::new();
        let mut conv_id = live.conversation_id.clone();

        let result_text = loop {
            if cancel.load(Ordering::Acquire) {
                self.reset();
                bail!("cancelled");
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.reset();
                bail!("agy operator turn timed out after {}s", timeout.as_secs());
            }
            let wait = remaining.min(Duration::from_millis(50));
            match live.rx.recv_timeout(wait) {
                Ok(ReaderMsg::Line(line)) => {
                    let Ok(value) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    match value["event"].as_str() {
                        Some("step_update") => {
                            let step = &value["step_update"];
                            match step["step_type"].as_str() {
                                Some("agent_response") => {
                                    if let Some(delta) = step["text_delta"].as_str()
                                        && !delta.is_empty()
                                    {
                                        streamed.push_str(delta);
                                        (callbacks.on_delta)(delta);
                                    }
                                }
                                Some("tool") => {
                                    let tool_name = step["tool_name"].as_str().unwrap_or("tool");
                                    let cmd = step["tool_info"]["parameters"]["CommandLine"]
                                        .as_str()
                                        .map(str::trim);
                                    let summary = match cmd {
                                        Some(c) if !c.is_empty() => {
                                            format!("{tool_name}: {}", first_line_short(c, 120))
                                        }
                                        _ => tool_name.to_owned(),
                                    };
                                    if step["state"] == "ACTIVE" {
                                        (callbacks.on_tool)(&summary);
                                    } else if step["state"] == "DONE" {
                                        // A refused call ends as ERROR, so this one ran.
                                        if role == BackendRole::Voice {
                                            self.reset();
                                            bail!("a role without tools ran one ({summary})");
                                        }
                                        actions.push(summary);
                                    }
                                }
                                _ => {}
                            }
                        }
                        Some("result") => {
                            let res = &value["result"];
                            if let Some(id) = res["conversation_id"].as_str() {
                                conv_id = Some(id.to_owned());
                                live.conversation_id = conv_id.clone();
                            }
                            let status = res["status"].as_str().unwrap_or("");
                            if status != "SUCCESS" {
                                let msg = res["error"]
                                    .as_str()
                                    .unwrap_or("agy operator returned non-SUCCESS status");
                                self.reset();
                                bail!("{msg}");
                            }
                            live.turns += 1;
                            break res["response"].as_str().map(String::from);
                        }
                        _ => {}
                    }
                }
                Ok(ReaderMsg::Eof) | Err(RecvTimeoutError::Disconnected) => {
                    self.reset();
                    bail!("agy operator process exited mid-turn");
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        };

        let response = result_text
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(streamed);
        Ok(BackendTurn {
            response: response.trim().to_owned(),
            actions,
            conversation_id: conv_id,
        })
    }
}

/// High-level 24/7 Plexa Operator combining the local Plaud vault, shared
/// `ActionLog` / `UnresolvedTracker` / `WatchdogStore`, live Plexa session
/// dossier injection, and a persistent streaming `OperatorBackend`.
pub struct PlexaOperator<P, B> {
    vault: Vault,
    action_log: ActionLog,
    unresolved: UnresolvedTracker,
    watchdog: WatchdogStore,
    plexa: P,
    backend: B,
    config: OperatorConfig,
}

impl<P: PlexaClient + Sync, B: OperatorBackend> PlexaOperator<P, B> {
    pub fn new(vault: Vault, plexa: P, backend: B, config: OperatorConfig) -> Self {
        let action_log = ActionLog::for_vault(vault.root());
        let unresolved = UnresolvedTracker::for_vault(vault.root());
        let watchdog = WatchdogStore::for_vault(vault.root());
        Self {
            vault,
            action_log,
            unresolved,
            watchdog,
            plexa,
            backend,
            config,
        }
    }

    pub fn vault(&self) -> &Vault {
        &self.vault
    }

    pub fn action_log(&self) -> &ActionLog {
        &self.action_log
    }

    pub fn unresolved(&self) -> &UnresolvedTracker {
        &self.unresolved
    }

    pub fn watchdog_store(&self) -> &WatchdogStore {
        &self.watchdog
    }

    pub fn plexa(&self) -> &P {
        &self.plexa
    }

    pub fn is_plexa_enabled(&self) -> bool {
        self.config.plexa_enabled
    }

    pub fn model_name(&self) -> &str {
        self.backend.model_name()
    }

    pub fn set_model(&mut self, model: String) {
        self.config.model = model.clone();
        self.backend.set_model(model);
    }

    pub fn stale_hours(&self) -> u64 {
        self.config.stale_hours
    }

    pub fn set_stale_hours(&mut self, hours: u64) {
        self.config.stale_hours = hours;
    }

    pub fn dry_run(&self) -> bool {
        self.config.dry_run
    }

    pub fn reset_context(&mut self) {
        self.backend.reset();
    }

    pub fn warm_up(&mut self) -> Result<()> {
        self.backend.warm_up()
    }

    pub fn refresh_hotwords(&self) -> Result<(usize, Vec<String>)> {
        if !self.config.plexa_enabled {
            let hotwords =
                extract_hotwords(&[], &self.config.wake_phrase, &self.config.extra_keywords);
            return Ok((0, hotwords));
        }
        let sessions = self.plexa.list_sessions()?;
        let _ = self
            .unresolved
            .sync_with_sessions_and_stale_hours(&sessions, self.config.stale_hours);
        let routable = sessions.iter().filter(|s| s.is_routable()).count();
        let hotwords = extract_hotwords(
            &sessions,
            &self.config.wake_phrase,
            &self.config.extra_keywords,
        );
        Ok((routable, hotwords))
    }

    /// Runs a live voice turn (persisting WAV + Plaud note in the vault).
    ///
    /// Treats the turn as [`TurnTrust::Ambient`]; see
    /// [`Self::handle_utterance_with`].
    pub fn handle_utterance(
        &mut self,
        pcm: Option<&[i16]>,
        transcript: &str,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<OperatorTurnOutcome> {
        self.handle_utterance_with(pcm, transcript, TurnTrust::default(), cancel, callbacks)
    }

    pub fn handle_utterance_with(
        &mut self,
        pcm: Option<&[i16]>,
        transcript: &str,
        trust: TurnTrust,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<OperatorTurnOutcome> {
        let transcript = transcript.trim();
        if transcript.is_empty() {
            return Ok(OperatorTurnOutcome {
                note: None,
                spoken_reply: String::new(),
                actions: Vec::new(),
                mutated_plexa: false,
                dry_run: self.config.dry_run,
                duration_ms: 0,
                conversation_id: None,
            });
        }
        if let Some(outcome) = self.decide_approval(transcript, trust)? {
            return Ok(outcome);
        }
        if is_cancel_phrase(transcript) {
            return Ok(OperatorTurnOutcome {
                note: None,
                spoken_reply: "Okay, never mind.".into(),
                actions: Vec::new(),
                mutated_plexa: false,
                dry_run: self.config.dry_run,
                duration_ms: 0,
                conversation_id: None,
            });
        }
        self.run_context_turn(pcm, transcript, trust, true, cancel, callbacks)
    }

    /// Runs a live CLI/app text-chat turn with full live Plexa context injection
    /// (live dossier, sessions, unresolved go-aheads, action log, watchdog state).
    /// Logs to `action-log.jsonl` and syncs `unresolved.json` without creating
    /// voice-note `.md` files unless `save_to_vault` is `true`.
    ///
    /// Typed text is always [`TurnTrust::Deliberate`]; don't pass speech here.
    pub fn handle_chat_turn(
        &mut self,
        message: &str,
        save_to_vault: bool,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<OperatorTurnOutcome> {
        let message = message.trim();
        if message.is_empty() {
            return Ok(OperatorTurnOutcome {
                note: None,
                spoken_reply: String::new(),
                actions: Vec::new(),
                mutated_plexa: false,
                dry_run: self.config.dry_run,
                duration_ms: 0,
                conversation_id: None,
            });
        }
        let trust = TurnTrust::Deliberate;
        if let Some(outcome) = self.decide_approval(message, trust)? {
            return Ok(outcome);
        }
        self.run_context_turn(None, message, trust, save_to_vault, cancel, callbacks)
    }

    /// Handles a yes or no to something that is on hold, without the model.
    fn decide_approval(
        &self,
        words: &str,
        trust: TurnTrust,
    ) -> Result<Option<OperatorTurnOutcome>> {
        let started = Instant::now();
        let store = ApprovalStore::for_vault(self.vault.root());
        let decided = store.decide(words, trust, &self.plexa)?;
        Ok(decided.map(|(spoken_reply, _)| OperatorTurnOutcome {
            note: None,
            spoken_reply,
            actions: Vec::new(),
            mutated_plexa: false,
            dry_run: self.config.dry_run,
            duration_ms: started.elapsed().as_millis() as u64,
            conversation_id: None,
        }))
    }

    fn run_context_turn(
        &mut self,
        pcm: Option<&[i16]>,
        transcript: &str,
        trust: TurnTrust,
        save_to_vault: bool,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<OperatorTurnOutcome> {
        let started = Instant::now();
        let mut note = if save_to_vault {
            Some(self.vault.save_new(pcm, transcript)?)
        } else {
            None
        };
        let turn_id = note
            .as_ref()
            .map(|n| n.id.clone())
            .unwrap_or_else(|| ActionLogEntry::new_id("chat"));
        let recent_log = self.action_log.format_recent_for_prompt(12);
        let mut log_entry = ActionLogEntry::new_user_request(&turn_id, transcript);
        if !save_to_vault {
            log_entry.note_id = None;
        }
        let _ = self.action_log.upsert(log_entry.clone());

        let (sessions_res, plexa_err) = if self.config.plexa_enabled {
            match self.plexa.list_sessions() {
                Ok(sessions) => {
                    let _ = self
                        .unresolved
                        .sync_with_sessions_and_stale_hours(&sessions, self.config.stale_hours);
                    (Some(sessions), None)
                }
                Err(err) => (None, Some(format!("{err:#}"))),
            }
        } else {
            (None, None)
        };
        let dismissed_sessions = self.unresolved.active_dismissed_sessions();
        let live_dossier = match sessions_res.as_deref() {
            Some(sessions) if self.config.plexa_enabled => fetch_live_session_dossier_filtered(
                &self.plexa,
                sessions,
                8,
                self.config.stale_hours,
                &dismissed_sessions,
            ),
            _ => String::new(),
        };
        let approvals = ApprovalStore::for_vault(self.vault.root());
        let unresolved_section =
            self.unresolved.format_for_prompt() + &approvals.format_for_prompt();
        let watchdog_section = self.watchdog.format_for_prompt();
        self.backend.set_guard_context(&GuardContext {
            vault_root: self.vault.root().to_path_buf(),
            plexa_bin: self.config.plexa_bin.clone(),
            allowed: risk::allowed_by(transcript, trust),
            task: None,
        })?;
        let began = chrono::Utc::now();

        let prompt = build_operator_turn_prompt(
            transcript,
            &turn_id,
            self.vault.root(),
            &recent_log,
            &unresolved_section,
            &watchdog_section,
            &live_dossier,
            sessions_res.as_deref(),
            &dismissed_sessions,
            plexa_err.as_deref(),
            &self.config.plexa_bin,
            self.config.plexa_enabled,
            self.config.stale_hours,
            self.config.dry_run,
        );

        let mut turn = match self.backend.run_turn(&prompt, cancel, callbacks) {
            Ok(turn) => turn,
            Err(err) => {
                let is_cancel = cancel.load(Ordering::Acquire)
                    || err.to_string().eq_ignore_ascii_case("cancelled");
                if let Some(ref mut n) = note {
                    n.status = if is_cancel {
                        NoteStatus::Cancelled
                    } else {
                        NoteStatus::Error
                    };
                    n.error = Some(format!("Operator error: {err:#}"));
                    let _ = self.vault.update(n);
                }
                log_entry.status = if is_cancel {
                    ActionStatus::Cancelled
                } else {
                    ActionStatus::Failed
                };
                log_entry.error = Some(format!("{err:#}"));
                let _ = self.action_log.upsert(log_entry);
                return Err(err);
            }
        };

        // The question about a held command has to be asked word for word.
        let held = approvals.held_since(began).unwrap_or_default();
        if let Some(first) = held.first() {
            let said = turn.response.split("NEEDS_USER:").next().unwrap_or("").trim();
            turn.response = format!("{said} {}", first.ask()).trim().to_owned();
        }

        let mutated = turn.actions.iter().any(|a| is_mutating_plexa_action(a)) && held.is_empty();
        let touched = extract_touched_sessions(&turn.actions);
        if mutated && !self.config.dry_run {
            for &sess in &touched {
                let _ = self
                    .unresolved
                    .mark_acted_on(sess, "acted on via Jimmy chat/operator");
            }
        }
        if let Some(ref mut n) = note {
            n.actions = turn.actions.clone();
            n.reply = (!turn.response.is_empty()).then(|| turn.response.clone());
            n.status = if mutated && !self.config.dry_run {
                NoteStatus::Sent
            } else {
                NoteStatus::Inbox
            };
            if let Some(ref err) = plexa_err
                && !mutated
            {
                n.error = Some(err.clone());
            }
            self.vault.update(n)?;
        }

        log_entry.target_sessions = touched;
        log_entry.commands = turn.actions.clone();
        log_entry.reply = (!turn.response.is_empty()).then(|| turn.response.clone());
        log_entry.error = if !mutated { plexa_err } else { None };
        log_entry.status = if self.config.dry_run {
            ActionStatus::DryRun
        } else if !held.is_empty() {
            ActionStatus::AwaitingApproval
        } else if mutated {
            ActionStatus::Sent
        } else {
            ActionStatus::Answered
        };
        let _ = self.action_log.upsert(log_entry);

        Ok(OperatorTurnOutcome {
            note,
            spoken_reply: turn.response,
            actions: turn.actions,
            mutated_plexa: mutated,
            dry_run: self.config.dry_run,
            duration_ms: started.elapsed().as_millis() as u64,
            conversation_id: turn.conversation_id,
        })
    }

    /// Runs a live, verified Plexa `session.finished` / `session.needs_you` /
    /// `session.ended` event through this persistent operator so Jimmy produces
    /// a crisp 1–2 sentence summary AND keeps it in conversational memory for
    /// immediate follow-up. Drops stale, dismissed, or already-moved-on events
    /// BEFORE invoking the LLM.
    pub fn summarize_event_update(
        &mut self,
        update: &PlexaEventUpdate,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<Option<String>> {
        let mut detail = update.detail.trim().to_owned();
        let mut live_title = update.title.clone();
        let mut live_screen = None;
        let proj_opt = (!update.project.trim().is_empty()).then_some(update.project.as_str());

        if self.config.plexa_enabled
            && let Ok(sessions) = self.plexa.list_sessions()
            && !sessions.is_empty()
        {
            let _ = self
                .unresolved
                .sync_with_sessions_and_stale_hours(&sessions, self.config.stale_hours);
            if update.kind == PlexaEventKind::NeedsYou
                && self.unresolved.is_dismissed_active(update.session_number)
            {
                return Ok(None);
            }
            let Ok(live) =
                verify_update(&self.plexa, &sessions, update, self.config.stale_hours)
            else {
                return Ok(None);
            };
            if !live.session.display_title().trim().is_empty() {
                live_title = live.session.display_title().to_owned();
            }
            detail = live.detail;
            live_screen = self
                .plexa
                .screen_tail(update.session_number, proj_opt, 14)
                .ok()
                .flatten();
        } else if detail.is_empty()
            && let Ok(Some(last)) = self
                .plexa
                .last_message(update.session_number, proj_opt)
        {
            detail = last;
        }
        let kind_label = match update.kind {
            PlexaEventKind::Finished => "session.finished (agent just completed its turn)",
            PlexaEventKind::NeedsYou => {
                "session.needs_you (agent is blocked waiting on Ryan's answer or approval)"
            }
            PlexaEventKind::Ended => {
                "session.ended (agent exited unexpectedly or crashed)"
            }
        };
        let allow_silent = update.kind == PlexaEventKind::Finished;
        let silence_rule = if allow_silent {
            "Only reply with exactly SILENT if the output is empty or a brief mid-task placeholder like \"Waiting on build...\". Otherwise ALWAYS summarize it cleanly."
        } else {
            "ALWAYS announce this — NEVER reply SILENT. Clearly state what decision/approval is needed (and key options if any) or what failed."
        };
        let screen_block = live_screen
            .as_deref()
            .map(|sc| format!("LIVE terminal screen right now:\n\"\"\"\n{sc}\n\"\"\"\n"))
            .unwrap_or_default();
        let prompt = format!(
            "[Proactive Plexa update · time={} · event={}]\n\
             Session: #{} | project={} ({}) | title={}\n\
             {screen_block}\
             Latest verified agent output / prompt:\n\"\"\"\n{}\n\"\"\"\n\n\
             Give a 1 to 2 sentence crisp plain-English summary (under 45 words) of the bottom line — what it finished, \
             any open bugs/weak spots it flagged, what failed, or what it needs Ryan to decide. Lead with project, title, \
             and session number (e.g. \"Oathproof, Map Overhaul (session 54) finished — ...\"). \
             NEVER dump raw logs or code. Do NOT run any tools. {}",
            Local::now().format("%Y-%m-%d %H:%M:%S"),
            kind_label,
            update.session_number,
            update.project_name,
            update.project,
            live_title,
            if detail.is_empty() {
                "(no text provided)"
            } else {
                &detail
            },
            silence_rule,
        );
        let turn = self.backend.run_turn(&prompt, cancel, callbacks)?;
        let reply = turn.response.trim();
        if allow_silent && (reply.is_empty() || reply.eq_ignore_ascii_case("silent")) {
            return Ok(None);
        }
        if reply.is_empty() || reply.eq_ignore_ascii_case("silent") {
            let fallback = match update.kind {
                PlexaEventKind::NeedsYou => format!(
                    "Heads up, {}, {} (session {}) needs your input{}.",
                    update.project_name,
                    live_title,
                    update.session_number,
                    if detail.is_empty() {
                        String::new()
                    } else {
                        format!(": {}", first_line_short(&detail, 120))
                    }
                ),
                PlexaEventKind::Ended => format!(
                    "Heads up, {}, {} (session {}) stopped unexpectedly.",
                    update.project_name, live_title, update.session_number
                ),
                PlexaEventKind::Finished => return Ok(None),
            };
            return Ok(Some(fallback));
        }
        Ok(Some(reply.to_owned()))
    }

    /// Runs an Auto-Pilot Watchdog sweep reusing this operator's warm backend.
    pub fn run_watchdog_sweep(
        &mut self,
        config: &crate::watchdog::WatchdogConfig,
        cancel: &AtomicBool,
    ) -> Result<crate::watchdog::WatchdogSweepReport> {
        if !self.config.plexa_enabled {
            return Ok(crate::watchdog::WatchdogSweepReport {
                dry_run: config.dry_run,
                ..crate::watchdog::WatchdogSweepReport::default()
            });
        }
        crate::watchdog::run_watchdog_sweep(
            &self.plexa,
            &mut self.backend,
            self.vault.root(),
            &self.action_log,
            &self.unresolved,
            config,
            cancel,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn build_operator_turn_prompt(
    transcript: &str,
    turn_id: &str,
    vault_root: &Path,
    recent_action_log: &str,
    unresolved_section: &str,
    watchdog_section: &str,
    live_dossier: &str,
    sessions: Option<&[PlexaSession]>,
    dismissed_sessions: &HashSet<u32>,
    plexa_err: Option<&str>,
    plexa_bin: &str,
    plexa_enabled: bool,
    stale_hours: u64,
    dry_run: bool,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "[Turn context · time={} · turn_id={} · vault={} · plexa_bin={}]\n",
        Local::now().format("%Y-%m-%d %H:%M:%S"),
        turn_id,
        vault_root.display(),
        plexa_bin,
    ));
    if dry_run {
        out.push_str(
            "MODE: DRY-RUN. You MAY run read-only `plexa` inspection commands (`list`, `last`, `screen`, `changes`, `status`), \
             but DO NOT execute any mutating commands (`send`, `new`, `answer`, `close`, `interrupt`, `resume`, `run start/stop`). \
             Briefly tell Ryan what you WOULD do.\n",
        );
    }
    if !plexa_enabled {
        out.push_str("MODE: STANDALONE ASSISTANT (Plexa not detected).\n");
    }
    if !unresolved_section.is_empty() {
        out.push_str(unresolved_section);
    }
    if !watchdog_section.is_empty() {
        out.push_str(watchdog_section);
    }
    if !recent_action_log.is_empty() {
        out.push_str(recent_action_log);
    }
    if !live_dossier.is_empty() {
        out.push_str(live_dossier);
    }
    if plexa_enabled {
        match sessions {
            Some(sessions) => {
                let now = Utc::now();
                let waiting: Vec<String> = sessions
                    .iter()
                    .filter(|s| {
                        s.is_routable()
                            && s.needs_attention()
                            && !dismissed_sessions.contains(&s.number)
                            && s.is_fresh_in_snapshot(sessions, now, live_window_hours(stale_hours))
                    })
                    .map(|s| format!("#{} {} ({})", s.number, s.display_title(), s.project_name()))
                    .collect();
                if !waiting.is_empty() {
                    out.push_str(&format!(
                        "Sessions waiting on Ryan (needs_you): {}\n",
                        waiting.join("; ")
                    ));
                }
                out.push_str(&format_operator_sessions(sessions, stale_hours));
            }
            None => {
                out.push_str(&format!(
                    "NOTE: Plexa CLI is currently unreachable ({}). Do not retry endlessly; tell Ryan Plexa is unreachable.\n",
                    plexa_err.unwrap_or("offline")
                ));
            }
        }
    }
    out.push_str("\nRyan:\n\"\"\"\n");
    out.push_str(transcript);
    out.push_str("\n\"\"\"\n");
    out
}

pub(crate) fn format_operator_sessions(sessions: &[PlexaSession], stale_hours: u64) -> String {
    // Include projects map for all known projects so `plexa new -C <path>` always works.
    let mut projects = std::collections::BTreeMap::<String, String>::new();
    for s in sessions {
        let name = s.project_name();
        let path = s.project_path();
        if !name.is_empty() && !path.is_empty() {
            projects
                .entry(name.to_owned())
                .or_insert_with(|| path.to_owned());
        }
    }
    let mut out = String::new();
    if !projects.is_empty() {
        out.push_str("Projects (use these paths for `plexa new -C`):\n");
        for (name, path) in projects {
            out.push_str(&format!("  {name} => {path}\n"));
        }
    }
    let (index, hidden) = format_filtered_session_index(sessions, Utc::now(), stale_hours);
    out.push_str("Active/recent agent sessions:\n");
    out.push_str(&index);
    if hidden > 0 {
        out.push_str(&format!(
            "({hidden} older/stale sessions inactive >{stale_hours}h hidden — run `plexa list --all --json` or `plexa recent -C <project> --json` if Ryan asks for all sessions or mentions an older/closed one.)\n"
        ));
    }
    out
}

pub(crate) fn is_mutating_plexa_action(action: &str) -> bool {
    let lower = action.to_ascii_lowercase();
    if !lower.contains("plexa") {
        return false;
    }
    [
        " send ",
        " new ",
        " answer ",
        " close ",
        " interrupt ",
        " resume ",
        " show ",
        " arrange ",
        " group ",
        " run start",
        " run stop",
        " run restart",
    ]
    .iter()
    .any(|verb| lower.contains(verb))
}

pub(crate) fn is_cancel_phrase(text: &str) -> bool {
    let norm: String = text
        .chars()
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
        .join(" ");
    matches!(
        norm.as_str(),
        "cancel" | "cancel that" | "never mind" | "nevermind" | "forget it" | "stop"
    )
}

pub(crate) fn first_line_short(text: &str, max_chars: usize) -> String {
    let first = text.lines().next().unwrap_or(text).trim();
    if first.chars().count() <= max_chars {
        first.to_owned()
    } else {
        let mut s: String = first.chars().take(max_chars).collect();
        s.push_str("...");
        s
    }
}

pub(crate) fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("...");
    out
}

/// Extracts session numbers referenced in executed `plexa` commands (e.g. `plexa send 76`,
/// `plexa last 78`) so `--auto-updates-scope touched` knows which sessions Ryan interacted with.
pub fn extract_touched_sessions(actions: &[String]) -> Vec<u32> {
    let mut out = Vec::new();
    for action in actions {
        let mut iter = action.split_whitespace().peekable();
        while let Some(tok) = iter.next() {
            if matches!(
                tok,
                "send" | "last" | "screen" | "changes" | "answer" | "wait" | "resume" | "show"
            ) {
                while let Some(&next) = iter.peek() {
                    if let Ok(num) = next.trim_start_matches('#').parse::<u32>() {
                        if !out.contains(&num) {
                            out.push(num);
                        }
                        iter.next();
                    } else if next.starts_with('-') {
                        iter.next();
                        if matches!(next, "-C" | "--project" | "--timeout" | "--lines" | "--turn") {
                            iter.next();
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }
    out
}

pub(crate) fn sleep_until(stop: &AtomicBool, total: Duration) {
    let end = Instant::now() + total;
    while !stop.load(Ordering::Acquire) && Instant::now() < end {
        thread::sleep(Duration::from_millis(200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    struct StaticPlexa(Vec<PlexaSession>);
    impl PlexaClient for StaticPlexa {
        fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
            Ok(self.0.clone())
        }
        fn last_message(&self, _: u32, _: Option<&str>) -> Result<Option<String>> {
            Ok(None)
        }
        fn send_message(&self, _: u32, _: Option<&str>, _: &str) -> Result<()> {
            Ok(())
        }
    }

    struct FakeBackend {
        reply: String,
        actions: Vec<String>,
        prompts: Arc<Mutex<Vec<String>>>,
    }

    impl OperatorBackend for FakeBackend {
        fn model_name(&self) -> &str {
            "fake-helium"
        }
        fn set_model(&mut self, _: String) {}
        fn warm_up(&mut self) -> Result<()> {
            Ok(())
        }
        fn is_warm(&self) -> bool {
            true
        }
        fn reset(&mut self) {}
        fn run_turn(
            &mut self,
            prompt: &str,
            _: &AtomicBool,
            callbacks: StreamCallbacks<'_>,
        ) -> Result<BackendTurn> {
            self.prompts.lock().unwrap().push(prompt.to_owned());
            for action in &self.actions {
                (callbacks.on_tool)(action);
            }
            (callbacks.on_delta)(&self.reply);
            Ok(BackendTurn {
                response: self.reply.clone(),
                actions: self.actions.clone(),
                conversation_id: Some("conv-123".into()),
            })
        }
    }

    #[test]
    fn operator_saves_audio_streams_reply_and_records_plexa_actions() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let session = PlexaSession {
            number: 76,
            key: String::new(),
            name: "Agy 76".into(),
            heading: Some("Designing Vermintide-Style Enemies".into()),
            title: Some("Designing Vermintide-Style Enemies".into()),
            agent: "agy".into(),
            status: "idle".into(),
            project: Some("/hq/projects/dev/games/oathproof".into()),
            folder: Some("/hq/projects/dev/games/oathproof".into()),
            branch: None,
            started_at: None,
            active_at: None,
            asking: None,
            unread: false,
            parent: None,
            you: false,
        };
        let backend = FakeBackend {
            reply: "Started a swarm in Oathproof on three worktrees.".into(),
            actions: vec!["run_command: plexa new agy -C /hq/projects/dev/games/oathproof --worktree --count 3".into()],
            prompts: prompts.clone(),
        };
        let mut op = PlexaOperator::new(vault, StaticPlexa(vec![session]), backend, OperatorConfig::default());
        let cancel = AtomicBool::new(false);
        let mut streamed = String::new();
        let mut tools = Vec::new();
        let outcome = op
            .handle_utterance(
                Some(&[100i16; 16_000]),
                "spin up a swarm of three agents in oathproof",
                &cancel,
                StreamCallbacks {
                    on_delta: &mut |d| streamed.push_str(d),
                    on_tool: &mut |t| tools.push(t.to_owned()),
                },
            )
            .unwrap();

        assert!(outcome.mutated_plexa);
        assert_eq!(streamed, "Started a swarm in Oathproof on three worktrees.");
        assert_eq!(tools.len(), 1);
        let note = outcome.note.unwrap();
        assert_eq!(note.status, NoteStatus::Sent);
        assert_eq!(note.actions.len(), 1);
        assert_eq!(note.reply.as_deref(), Some("Started a swarm in Oathproof on three worktrees."));
        let seen_prompt = &prompts.lock().unwrap()[0];
        assert!(seen_prompt.contains("/hq/projects/dev/games/oathproof"));
        assert!(seen_prompt.contains("#76"));
    }

    #[test]
    fn finds_the_sessions_a_command_touched() {
        let touched = extract_touched_sessions(&[
            "run_command: plexa send 76 -".into(),
            "run_command: plexa last -C /srv/demo 78 --json".into(),
        ]);
        assert_eq!(touched, vec![76, 78]);
    }
}
