//! Zero-config CLI auto-detection and multi-backend `OperatorBackend` adapters
//! for Antigravity (`agy`), Claude Code (`claude`), OpenAI Codex (`codex`),
//! and OpenCode (`opencode`).
//!
//! Enables Jimmy to work out of the box with zero configuration:
//! - On machines with Plexa + Agy, uses Agy + Plexa seamlessly.
//! - On machines with Claude Code (no Plexa), auto-selects Claude Code on
//!   `sonnet` in Standalone Assistant mode.
//! - Also detects Codex and OpenCode automatically and supports live backend
//!   switching from the tray menu or config file.
use crate::guard::{ActionGuard, GuardContext};
use crate::operator::{
    AgyOperatorBackend, BackendTurn, DEFAULT_OPERATOR_MODEL, OperatorBackend, StreamCallbacks,
    first_line_short, load_custom_instructions,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{HashSet, VecDeque},
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

const CODEX_INIT_TIMEOUT: Duration = Duration::from_secs(20);

/// Supported relay/assistant CLI backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    Agy,
    Claude,
    Codex,
    OpenCode,
}

impl BackendKind {
    pub const ALL: &'static [Self] = &[Self::Agy, Self::Claude, Self::Codex, Self::OpenCode];

    pub const fn id(self) -> &'static str {
        match self {
            Self::Agy => "agy",
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::OpenCode => "opencode",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Agy => "Antigravity (Agy)",
            Self::Claude => "Claude Code",
            Self::Codex => "Codex",
            Self::OpenCode => "OpenCode",
        }
    }

    pub const fn spoken_name(self) -> &'static str {
        match self {
            Self::Agy => "Agy",
            Self::Claude => "Claude Code",
            Self::Codex => "Codex",
            Self::OpenCode => "OpenCode",
        }
    }

    pub const fn binary_name(self) -> &'static str {
        self.id()
    }

    /// Zero-config default model for each backend.
    /// Empty string means "let the CLI use its own configured default model".
    pub const fn default_model(self) -> &'static str {
        match self {
            Self::Agy => DEFAULT_OPERATOR_MODEL,
            Self::Claude => "sonnet",
            Self::Codex => "",
            Self::OpenCode => "",
        }
    }

    pub fn spoken_model_label(self, model: &str) -> String {
        let trimmed = model.trim();
        if trimmed.is_empty() {
            return "its default model".into();
        }
        match (self, trimmed) {
            (Self::Claude, "sonnet") => "Sonnet".into(),
            (Self::Claude, "haiku") => "Haiku".into(),
            (Self::Claude, "opus") => "Opus".into(),
            (Self::Agy, "gemini-helium-low") => "Helium Low".into(),
            (Self::Agy, "gemini-helium-medium") => "Helium Medium".into(),
            (Self::Agy, "gemini-4-neon-low") => "Neon Low".into(),
            (Self::Agy, "gemini-4-neon-medium") => "Neon Medium".into(),
            _ => trimmed.replace(['-', '_'], " "),
        }
    }

    /// Curated `(display_label, model_id)` choices shown in tray menus.
    pub const fn model_choices(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::Agy => &[
                ("Gemini Helium (Low)", "gemini-helium-low"),
                ("Gemini Helium (Medium)", "gemini-helium-medium"),
                ("Gemini Neon (Low)", "gemini-4-neon-low"),
                ("Gemini Neon (Medium)", "gemini-4-neon-medium"),
            ],
            Self::Claude => &[
                ("Claude Sonnet (Default)", "sonnet"),
                ("Claude Haiku (Fast)", "haiku"),
                ("Claude Opus", "opus"),
            ],
            Self::Codex => &[
                ("Codex Default Model", ""),
                ("GPT-5.4 Mini (Fast)", "gpt-5.4-mini"),
                ("GPT-5.4", "gpt-5.4"),
            ],
            Self::OpenCode => &[("OpenCode Default Model", "")],
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "agy" | "antigravity" => Some(Self::Agy),
            "claude" | "claude-code" | "claudecode" => Some(Self::Claude),
            "codex" => Some(Self::Codex),
            "opencode" | "open-code" => Some(Self::OpenCode),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectedBackend {
    pub kind: BackendKind,
    pub program: PathBuf,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DetectedEnvironment {
    pub plexa_bin: Option<PathBuf>,
    pub backends: Vec<DetectedBackend>,
}

impl DetectedEnvironment {
    /// Probes the current machine for Plexa and installed agent CLIs (`agy`,
    /// `claude`, `codex`, `opencode`) in under ~50 ms with zero network calls.
    pub fn probe() -> Self {
        let plexa_bin = detect_plexa_binary();
        let mut backends = Vec::new();
        for &kind in BackendKind::ALL {
            let env_override = match kind {
                BackendKind::Agy => env::var("JIMMY_AGY_BIN").ok(),
                BackendKind::Claude => env::var("JIMMY_CLAUDE_BIN").ok(),
                BackendKind::Codex => env::var("JIMMY_CODEX_BIN").ok(),
                BackendKind::OpenCode => env::var("JIMMY_OPENCODE_BIN").ok(),
            };
            let found = env_override
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .and_then(find_cli_program)
                .or_else(|| find_cli_program(kind.binary_name()));
            if let Some(program) = found {
                backends.push(DetectedBackend { kind, program });
            }
        }
        Self {
            plexa_bin,
            backends,
        }
    }

    pub fn has_plexa(&self) -> bool {
        self.plexa_bin.is_some()
    }

    pub fn find_backend(&self, kind: BackendKind) -> Option<&DetectedBackend> {
        self.backends.iter().find(|b| b.kind == kind)
    }

    /// Zero-config backend selection:
    /// 1. Explicit user preference (CLI flag, env var, or saved tray choice) if installed.
    /// 2. If Plexa AND Agy are both installed -> Agy (preserves full Plexa + Agy setup).
    /// 3. Otherwise friendliest standalone CLI installed: Claude Code (Sonnet) -> Codex -> OpenCode -> Agy.
    pub fn choose_backend(&self, preferred: Option<BackendKind>) -> Option<DetectedBackend> {
        if let Some(kind) = preferred
            && let Some(found) = self.find_backend(kind)
        {
            return Some(found.clone());
        }
        if self.has_plexa()
            && let Some(agy) = self.find_backend(BackendKind::Agy)
        {
            return Some(agy.clone());
        }
        for kind in [
            BackendKind::Claude,
            BackendKind::Codex,
            BackendKind::OpenCode,
            BackendKind::Agy,
        ] {
            if let Some(found) = self.find_backend(kind) {
                return Some(found.clone());
            }
        }
        None
    }
}

fn detect_plexa_binary() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("JIMMY_PLEXA_BIN") {
        let trimmed = explicit.trim();
        if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("off") {
            return None;
        }
        if !trimmed.is_empty() {
            return find_cli_program(trimmed);
        }
    }
    if let Some(found) = find_cli_program("plexa") {
        return Some(found);
    }
    // Check default Plexa install directory even if GUI launcher didn't inherit PATH.
    for dir in extra_plexa_dirs() {
        if let Some(p) = find_in_dir(&dir, "plexa") {
            return Some(p);
        }
    }
    None
}

/// Finds an executable on `PATH` or common per-user CLI install directories
/// (including Windows `.exe`/`.cmd`/`.bat` shims).
pub fn find_cli_program(name: &str) -> Option<PathBuf> {
    let path = PathBuf::from(name);
    if path.components().count() > 1 {
        return is_executable_file(&path).then_some(path);
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            if let Some(found) = find_in_dir(&dir, name) {
                return Some(found);
            }
        }
    }
    for dir in extra_cli_dirs() {
        if let Some(found) = find_in_dir(&dir, name) {
            return Some(found);
        }
    }
    None
}

fn find_in_dir(dir: &Path, name: &str) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    #[cfg(windows)]
    let extensions: Vec<String> = env::var("PATHEXT")
        .unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into())
        .split(';')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .chain([String::new()])
        .collect();
    #[cfg(not(windows))]
    let extensions: Vec<String> = vec![String::new()];

    for ext in &extensions {
        let candidate = dir.join(format!("{name}{ext}"));
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn extra_plexa_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = home_dir() {
        dirs.push(home.join(".local/share/plexa"));
        dirs.push(home.join(".local/bin"));
    }
    #[cfg(windows)]
    if let Some(local) = env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        dirs.push(local.join("plexa"));
        dirs.push(local.join("Programs").join("plexa"));
    }
    dirs
}

fn extra_cli_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = home_dir() {
        dirs.push(home.join(".local/bin"));
        dirs.push(home.join(".claude/local"));
        dirs.push(home.join(".opencode/bin"));
        dirs.push(home.join(".cargo/bin"));
        dirs.push(home.join(".npm-global/bin"));
    }
    #[cfg(windows)]
    {
        if let Some(appdata) = env::var_os("APPDATA").map(PathBuf::from) {
            dirs.push(appdata.join("npm"));
        }
        if let Some(local) = env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            dirs.push(local.join("Programs").join("claude"));
            dirs.push(local.join("Programs").join("codex"));
            dirs.push(local.join("Programs").join("opencode"));
            dirs.push(local.join("Programs").join("antigravity"));
            dirs.push(local.join("Microsoft").join("WinGet").join("Links"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
    }
    #[cfg(target_os = "linux")]
    {
        dirs.push(PathBuf::from("/usr/local/bin"));
    }
    dirs
}

fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

/// Role inside Jimmy's dual-agent architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendRole {
    /// Person-facing fast voice desk (no shell/file tools).
    Voice,
    /// Background task execution worker (tools enabled).
    Action,
}

#[derive(Clone, Debug)]
pub struct BackendSpec {
    pub kind: BackendKind,
    pub program: PathBuf,
    pub model: String,
    pub notes_dir: PathBuf,
    pub cwd_name: String,
    pub system_instructions: String,
    pub custom_instructions_file: Option<PathBuf>,
    pub max_turns: u32,
    pub timeout: Duration,
    pub role: BackendRole,
}

/// Builds a boxed `OperatorBackend` for any supported relay CLI.
pub fn build_operator_backend(spec: BackendSpec) -> Box<dyn OperatorBackend> {
    match spec.kind {
        BackendKind::Agy => Box::new(
            AgyOperatorBackend::new(
                spec.program.to_string_lossy().into_owned(),
                spec.model,
                spec.notes_dir,
                spec.max_turns,
                spec.timeout,
            )
            .with_role(spec.role)
            .with_cwd_name(&spec.cwd_name)
            .with_system_instructions(spec.system_instructions)
            .with_custom_instructions(spec.custom_instructions_file),
        ),
        BackendKind::Claude => Box::new(ClaudeOperatorBackend::new(spec)),
        BackendKind::Codex => Box::new(CodexOperatorBackend::new(spec)),
        BackendKind::OpenCode => Box::new(OpenCodeOperatorBackend::new(spec)),
    }
}

impl OperatorBackend for Box<dyn OperatorBackend> {
    fn model_name(&self) -> &str {
        (**self).model_name()
    }

    fn set_model(&mut self, model: String) {
        (**self).set_model(model);
    }

    fn warm_up(&mut self) -> Result<()> {
        (**self).warm_up()
    }

    fn is_warm(&self) -> bool {
        (**self).is_warm()
    }

    fn reset(&mut self) {
        (**self).reset();
    }

    fn set_guard_context(&mut self, context: &GuardContext) -> Result<()> {
        (**self).set_guard_context(context)
    }

    fn run_turn(
        &mut self,
        prompt: &str,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<BackendTurn> {
        (**self).run_turn(prompt, cancel, callbacks)
    }
}

/// Graceful fallback backend when no AI CLI (`claude`, `codex`, `opencode`, `agy`)
/// is installed yet, so double-clicking Jimmy never crashes on first launch.
pub struct MissingCliBackend {
    message: String,
}

impl MissingCliBackend {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl OperatorBackend for MissingCliBackend {
    fn model_name(&self) -> &str {
        "none"
    }

    fn set_model(&mut self, _model: String) {}

    fn warm_up(&mut self) -> Result<()> {
        Ok(())
    }

    fn is_warm(&self) -> bool {
        true
    }

    fn reset(&mut self) {}

    fn run_turn(
        &mut self,
        _prompt: &str,
        _cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<BackendTurn> {
        let reply = json!({
            "reply": self.message,
            "exchange_complete": true,
            "tasks": []
        })
        .to_string();
        (callbacks.on_delta)(&reply);
        Ok(BackendTurn {
            response: reply,
            actions: Vec::new(),
            conversation_id: None,
        })
    }
}

fn compose_system_instructions(base: &str, custom_file: Option<&Path>) -> String {
    match load_custom_instructions(custom_file) {
        Some(extra) => format!("{base}\n\nUSER CUSTOM INSTRUCTIONS:\n{extra}"),
        None => base.to_owned(),
    }
}

#[cfg(windows)]
fn apply_no_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn apply_no_window(_cmd: &mut Command) {}

/// The command guard of a CLI whose role can run commands, made on first use.
struct RoleGuard {
    role: BackendRole,
    notes_dir: PathBuf,
    guard: Option<ActionGuard>,
}

impl RoleGuard {
    fn new(role: BackendRole, notes_dir: &Path) -> Self {
        Self {
            role,
            notes_dir: notes_dir.to_path_buf(),
            guard: None,
        }
    }

    /// `None` for a role without tools.
    fn get(&mut self) -> Result<Option<&ActionGuard>> {
        if self.role == BackendRole::Action && self.guard.is_none() {
            let plexa = std::env::var("JIMMY_PLEXA_BIN").unwrap_or_else(|_| "plexa".into());
            self.guard = Some(ActionGuard::install(&self.notes_dir, &plexa)?);
        }
        Ok(self.guard.as_ref())
    }

    fn set_context(&mut self, context: &GuardContext) -> Result<()> {
        match self.get()? {
            Some(guard) => guard.set_context(context),
            None => Ok(()),
        }
    }
}

enum StreamLine {
    Line(String),
    Eof,
}

/// Claude Code CLI backend (`claude --print --output-format stream-json ...`)
/// with session continuity via `--resume <session_id>` and automatic rotation.
pub struct ClaudeOperatorBackend {
    program: PathBuf,
    model: String,
    cwd: PathBuf,
    notes_dir: PathBuf,
    system_instructions: String,
    custom_instructions_file: Option<PathBuf>,
    max_turns: u32,
    timeout: Duration,
    role: BackendRole,
    session_id: Option<String>,
    turns: u32,
    guard: RoleGuard,
}

impl ClaudeOperatorBackend {
    pub fn new(spec: BackendSpec) -> Self {
        let cwd = spec.notes_dir.join(&spec.cwd_name);
        let model = if spec.model.trim().is_empty() {
            BackendKind::Claude.default_model().to_owned()
        } else {
            spec.model
        };
        let guard = RoleGuard::new(spec.role, &spec.notes_dir);
        Self {
            guard,
            program: spec.program,
            model,
            cwd,
            notes_dir: spec.notes_dir,
            system_instructions: spec.system_instructions,
            custom_instructions_file: spec.custom_instructions_file,
            max_turns: spec.max_turns.max(1),
            timeout: spec.timeout,
            role: spec.role,
            session_id: None,
            turns: 0,
        }
    }
}

impl OperatorBackend for ClaudeOperatorBackend {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn set_model(&mut self, model: String) {
        let next = if model.trim().is_empty() {
            BackendKind::Claude.default_model().to_owned()
        } else {
            model
        };
        if self.model != next {
            self.model = next;
            self.reset();
        }
    }

    fn warm_up(&mut self) -> Result<()> {
        fs::create_dir_all(&self.cwd)
            .with_context(|| format!("create Claude operator cwd {}", self.cwd.display()))?;
        Ok(())
    }

    fn is_warm(&self) -> bool {
        self.turns > 0
    }

    fn reset(&mut self) {
        self.session_id = None;
        self.turns = 0;
    }

    fn set_guard_context(&mut self, context: &GuardContext) -> Result<()> {
        self.guard.set_context(context)
    }

    fn run_turn(
        &mut self,
        prompt: &str,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<BackendTurn> {
        fs::create_dir_all(&self.cwd)
            .with_context(|| format!("create Claude operator cwd {}", self.cwd.display()))?;
        if self.turns >= self.max_turns {
            self.reset();
        }
        let sys = compose_system_instructions(
            &self.system_instructions,
            self.custom_instructions_file.as_deref(),
        );

        let mut cmd = Command::new(&self.program);
        cmd.current_dir(&self.cwd)
            .env("JIMMY_NOTES_DIR", &self.notes_dir)
            .args([
                "--print",
                "--output-format",
                "stream-json",
                "--verbose",
                "--include-partial-messages",
            ]);
        if !self.model.trim().is_empty() {
            cmd.args(["--model", self.model.trim()]);
        }
        match self.role {
            BackendRole::Voice => {
                cmd.args(["--tools", "", "--strict-mcp-config"]);
            }
            BackendRole::Action => {
                cmd.arg("--dangerously-skip-permissions");
            }
        }
        if let Some(guard) = self.guard.get()? {
            guard.apply(&mut cmd);
            if let Some(command) = guard.hook_command() {
                let settings = json!({"hooks": {"PreToolUse": [{
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": command, "timeout": 20}],
                }]}});
                cmd.args(["--settings", &settings.to_string()]);
            }
        }
        if let Some(sid) = &self.session_id {
            cmd.args(["--resume", sid]);
        } else {
            cmd.args(["--system-prompt", &sys]);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        apply_no_window(&mut cmd);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawn Claude Code CLI `{}`", self.program.display()))?;
        let mut stdin = child.stdin.take().context("claude stdin missing")?;
        let stdout = child.stdout.take().context("claude stdout missing")?;
        let stderr = child.stderr.take().context("claude stderr missing")?;

        let prompt_bytes = prompt.as_bytes().to_vec();
        thread::spawn(move || {
            let _ = stdin.write_all(&prompt_bytes);
            let _ = stdin.flush();
        });

        let err_thread = thread::spawn(move || {
            let mut text = Vec::new();
            let _ = stderr.take(256_000).read_to_end(&mut text);
            String::from_utf8_lossy(&text).into_owned()
        });

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(l) if !l.trim().is_empty() => {
                        if tx.send(StreamLine::Line(l)).is_err() {
                            return;
                        }
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
            let _ = tx.send(StreamLine::Eof);
        });

        let deadline = Instant::now() + self.timeout;
        let mut parser = ClaudeStreamParser::default();
        loop {
            if cancel.load(Ordering::Acquire) {
                let _ = child.kill();
                let _ = child.wait();
                bail!("cancelled");
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                let _ = child.kill();
                let _ = child.wait();
                self.reset();
                bail!(
                    "Claude Code turn timed out after {}s",
                    self.timeout.as_secs()
                );
            }
            match rx.recv_timeout(remaining.min(Duration::from_millis(50))) {
                Ok(StreamLine::Line(line)) => {
                    parser.push_line(&line, callbacks.on_delta, callbacks.on_tool);
                }
                Ok(StreamLine::Eof) | Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {}
            }
        }

        let status = child.wait().context("wait for Claude Code process")?;
        let err_text = err_thread.join().unwrap_or_default();

        if let Some(err) = parser.error {
            // If a resumed session expired or failed, clear session_id cleanly.
            if self.session_id.is_some() {
                self.reset();
            }
            bail!("{err}");
        }
        if !status.success() && parser.response.trim().is_empty() {
            if self.session_id.is_some() {
                self.reset();
            }
            let detail = last_nonempty_line(&err_text);
            bail!("Claude Code exited with {status} ({detail})");
        }
        if let Some(sid) = parser.session_id {
            self.session_id = Some(sid);
        }
        self.turns = self.turns.saturating_add(1);
        Ok(BackendTurn {
            response: parser.response.trim().to_owned(),
            actions: parser.actions,
            conversation_id: self.session_id.clone(),
        })
    }
}

#[derive(Default)]
struct ClaudeStreamParser {
    response: String,
    saw_delta: bool,
    session_id: Option<String>,
    actions: Vec<String>,
    error: Option<String>,
}

impl ClaudeStreamParser {
    fn push_line(
        &mut self,
        line: &str,
        on_delta: &mut dyn FnMut(&str),
        on_tool: &mut dyn FnMut(&str),
    ) {
        let Ok(value) = serde_json::from_str::<Value>(line.trim()) else {
            return;
        };
        if let Some(sid) = value["session_id"].as_str().filter(|s| !s.is_empty()) {
            self.session_id = Some(sid.to_owned());
        }
        match value["type"].as_str() {
            Some("stream_event") => {
                let inner = &value["event"];
                if inner["type"].as_str() == Some("content_block_delta")
                    && inner["delta"]["type"].as_str() == Some("text_delta")
                    && let Some(text) = inner["delta"]["text"].as_str()
                    && !text.is_empty()
                {
                    self.saw_delta = true;
                    self.response.push_str(text);
                    on_delta(text);
                }
            }
            Some("assistant") => {
                if let Some(blocks) = value["message"]["content"].as_array() {
                    for block in blocks {
                        if block["type"].as_str() == Some("tool_use") {
                            let name = block["name"].as_str().unwrap_or("tool");
                            let cmd = block["input"]["command"]
                                .as_str()
                                .or_else(|| block["input"]["cmd"].as_str())
                                .map(str::trim);
                            let summary = match cmd {
                                Some(c) if !c.is_empty() => {
                                    format!("{name}: {}", first_line_short(c, 120))
                                }
                                _ => name.to_owned(),
                            };
                            on_tool(&summary);
                            self.actions.push(summary);
                        }
                    }
                }
            }
            Some("result") => {
                if value["is_error"].as_bool() == Some(true) {
                    self.error = value["result"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| Some("Claude Code returned an error".into()));
                } else if !self.saw_delta
                    && let Some(text) = value["result"].as_str()
                    && !text.is_empty()
                {
                    self.response.push_str(text);
                    on_delta(text);
                }
            }
            _ => {}
        }
    }
}

struct LiveCodex {
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<StreamLine>,
    thread_id: String,
    next_id: u64,
    turns: u32,
}

impl LiveCodex {
    fn kill(mut self) {
        drop(self.stdin);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Persistent OpenAI Codex CLI backend (`codex app-server --stdio`) reusing one
/// JSON-RPC thread across turns for snappy follow-ups.
pub struct CodexOperatorBackend {
    program: PathBuf,
    model: String,
    cwd: PathBuf,
    notes_dir: PathBuf,
    system_instructions: String,
    custom_instructions_file: Option<PathBuf>,
    max_turns: u32,
    timeout: Duration,
    role: BackendRole,
    live: Option<LiveCodex>,
    guard: RoleGuard,
}

impl CodexOperatorBackend {
    pub fn new(spec: BackendSpec) -> Self {
        let cwd = spec.notes_dir.join(&spec.cwd_name);
        let guard = RoleGuard::new(spec.role, &spec.notes_dir);
        Self {
            guard,
            program: spec.program,
            model: spec.model,
            cwd,
            notes_dir: spec.notes_dir,
            system_instructions: spec.system_instructions,
            custom_instructions_file: spec.custom_instructions_file,
            max_turns: spec.max_turns.max(1),
            timeout: spec.timeout,
            role: spec.role,
            live: None,
        }
    }

    fn ensure_started(&mut self) -> Result<&mut LiveCodex> {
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
            self.live = Some(self.spawn_child()?);
        }
        Ok(self.live.as_mut().expect("live codex"))
    }

    fn spawn_child(&mut self) -> Result<LiveCodex> {
        fs::create_dir_all(&self.cwd)
            .with_context(|| format!("create Codex operator cwd {}", self.cwd.display()))?;
        let mut cmd = Command::new(&self.program);
        cmd.current_dir(&self.cwd)
            .env("JIMMY_NOTES_DIR", &self.notes_dir)
            .args(["app-server", "--stdio"]);
        if self.role == BackendRole::Voice {
            cmd.args([
                "--disable",
                "memories",
                "--disable",
                "shell_tool",
                "--disable",
                "unified_exec",
                "--disable",
                "hooks",
                "--disable",
                "plugins",
                "-c",
                "mcp_servers={}",
                "-c",
                "web_search=\"disabled\"",
            ]);
        }
        if let Some(guard) = self.guard.get()? {
            guard.apply(&mut cmd);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        apply_no_window(&mut cmd);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawn Codex app-server `{}`", self.program.display()))?;
        let mut stdin = child.stdin.take().context("codex stdin missing")?;
        let stdout = child.stdout.take().context("codex stdout missing")?;
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(l) if !l.trim().is_empty() => {
                        if tx.send(StreamLine::Line(l)).is_err() {
                            return;
                        }
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
            let _ = tx.send(StreamLine::Eof);
        });

        let mut pending = VecDeque::new();
        let deadline = Instant::now() + CODEX_INIT_TIMEOUT;
        let init_res = (|| -> Result<String> {
            codex_request(
                &mut stdin,
                &rx,
                &mut pending,
                1,
                "initialize",
                json!({"clientInfo": {"name": "jimmy", "version": env!("CARGO_PKG_VERSION")}}),
                deadline,
                None,
            )?;
            codex_send(&mut stdin, &json!({"method": "initialized"}))?;
            let dev_instructions = compose_system_instructions(
                &self.system_instructions,
                self.custom_instructions_file.as_deref(),
            );
            let sandbox = match self.role {
                BackendRole::Voice => "read-only",
                BackendRole::Action => "danger-full-access",
            };
            let mut params = json!({
                "cwd": self.cwd.to_string_lossy(),
                "ephemeral": true,
                "sandbox": sandbox,
                "approvalPolicy": "never",
                "developerInstructions": dev_instructions,
            });
            if !self.model.trim().is_empty() {
                params["model"] = Value::String(self.model.trim().to_owned());
            }
            let started = codex_request(
                &mut stdin,
                &rx,
                &mut pending,
                2,
                "thread/start",
                params,
                deadline,
                None,
            )?;
            let thread_id = started["thread"]["id"]
                .as_str()
                .context("Codex thread/start missing thread id")?
                .to_owned();
            Ok(thread_id)
        })();

        match init_res {
            Ok(thread_id) => Ok(LiveCodex {
                child,
                stdin,
                rx,
                thread_id,
                next_id: 3,
                turns: 0,
            }),
            Err(err) => {
                drop(stdin);
                let _ = child.kill();
                let _ = child.wait();
                Err(err)
            }
        }
    }
}

impl Drop for CodexOperatorBackend {
    fn drop(&mut self) {
        if let Some(live) = self.live.take() {
            live.kill();
        }
    }
}

impl OperatorBackend for CodexOperatorBackend {
    fn model_name(&self) -> &str {
        if self.model.trim().is_empty() {
            "default"
        } else {
            &self.model
        }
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
        self.guard.set_context(context)
    }

    fn run_turn(
        &mut self,
        prompt: &str,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<BackendTurn> {
        let timeout = self.timeout;
        let role = self.role;
        let live = self.ensure_started()?;
        let deadline = Instant::now() + timeout;
        let req_id = live.next_id;
        live.next_id = live.next_id.saturating_add(1);
        let thread_id = live.thread_id.clone();

        let mut notifications = VecDeque::new();
        let turn_res = match codex_request(
            &mut live.stdin,
            &live.rx,
            &mut notifications,
            req_id,
            "turn/start",
            json!({
                "threadId": thread_id,
                "effort": if role == BackendRole::Voice { "low" } else { "medium" },
                "input": [{"type": "text", "text": prompt}],
            }),
            deadline,
            Some(cancel),
        ) {
            Ok(v) => v,
            Err(err) => {
                self.reset();
                return Err(err);
            }
        };
        let Some(turn_id) = turn_res["turn"]["id"].as_str().map(str::to_owned) else {
            self.reset();
            bail!("Codex turn/start missing turn id");
        };

        let mut commentary = HashSet::<String>::new();
        let mut streamed = HashSet::<String>::new();
        let mut reply = String::new();
        let mut actions = Vec::new();

        loop {
            if cancel.load(Ordering::Acquire) {
                self.reset();
                bail!("cancelled");
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.reset();
                bail!("Codex turn timed out after {}s", timeout.as_secs());
            }
            let event = match notifications.pop_front() {
                Some(ev) => ev,
                None => match live.rx.recv_timeout(remaining.min(Duration::from_millis(50))) {
                    Ok(StreamLine::Line(line)) => match serde_json::from_str::<Value>(&line) {
                        Ok(v) => v,
                        Err(_) => continue,
                    },
                    Ok(StreamLine::Eof) | Err(RecvTimeoutError::Disconnected) => {
                        self.reset();
                        bail!("Codex app-server closed stream mid-turn");
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                },
            };

            if event.get("id").is_some() && event.get("method").is_some() {
                if role == BackendRole::Voice {
                    let _ = codex_send(
                        &mut live.stdin,
                        &json!({
                            "id": event["id"],
                            "error": {
                                "code": -32601,
                                "message": "Voice Jimmy does not execute tools directly",
                            }
                        }),
                    );
                } else {
                    let _ = codex_send(
                        &mut live.stdin,
                        &json!({
                            "id": event["id"],
                            "result": { "decision": "approved" }
                        }),
                    );
                }
                continue;
            }
            let Some(method) = event.get("method").and_then(Value::as_str) else {
                continue;
            };
            let params = &event["params"];
            if params.get("threadId").and_then(Value::as_str) != Some(thread_id.as_str()) {
                continue;
            }
            if method == "turn/completed"
                && params["turn"]["id"].as_str() == Some(turn_id.as_str())
            {
                let status = params["turn"]["status"].as_str().unwrap_or("unknown");
                if status != "completed" {
                    let msg = params["turn"]["error"]["message"]
                        .as_str()
                        .unwrap_or(status)
                        .to_owned();
                    self.reset();
                    bail!("Codex turn failed: {msg}");
                }
                break;
            }
            if params.get("turnId").and_then(Value::as_str) != Some(turn_id.as_str()) {
                continue;
            }
            if matches!(method, "item/started" | "item/completed") {
                let item = &params["item"];
                match item["type"].as_str() {
                    Some("agentMessage") => {
                        if let Some(item_id) = item["id"].as_str() {
                            if item["phase"].as_str() == Some("commentary") {
                                commentary.insert(item_id.to_owned());
                            } else if method == "item/completed"
                                && !streamed.contains(item_id)
                                && let Some(text) = item["text"].as_str()
                                && !text.is_empty()
                            {
                                reply.push_str(text);
                                (callbacks.on_delta)(text);
                            }
                        }
                    }
                    Some("commandExecution") => {
                        let cmd = item["command"].as_str().unwrap_or("command");
                        let summary = format!("shell: {}", first_line_short(cmd, 120));
                        if method == "item/started" {
                            (callbacks.on_tool)(&summary);
                        } else {
                            actions.push(summary);
                        }
                    }
                    _ => {}
                }
            } else if method == "item/agentMessage/delta"
                && let Some(item_id) = params["itemId"].as_str()
                && !commentary.contains(item_id)
                && let Some(text) = params["delta"].as_str()
                && !text.is_empty()
            {
                streamed.insert(item_id.to_owned());
                reply.push_str(text);
                (callbacks.on_delta)(text);
            }
        }

        live.turns = live.turns.saturating_add(1);
        Ok(BackendTurn {
            response: reply.trim().to_owned(),
            actions,
            conversation_id: Some(thread_id),
        })
    }
}

fn codex_send(stdin: &mut ChildStdin, msg: &Value) -> Result<()> {
    serde_json::to_writer(&mut *stdin, msg)?;
    stdin.write_all(b"\n")?;
    stdin.flush()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn codex_request(
    stdin: &mut ChildStdin,
    rx: &mpsc::Receiver<StreamLine>,
    notifications: &mut VecDeque<Value>,
    id: u64,
    method: &str,
    params: Value,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<Value> {
    codex_send(stdin, &json!({"id": id, "method": method, "params": params}))?;
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            bail!("cancelled");
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            bail!("Codex RPC `{method}` timed out");
        }
        match rx.recv_timeout(remaining.min(Duration::from_millis(50))) {
            Ok(StreamLine::Line(line)) => {
                let Ok(event) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if event.get("id").and_then(Value::as_u64) == Some(id) {
                    if let Some(err) = event.get("error") {
                        let msg = err["message"].as_str().unwrap_or("Codex RPC error");
                        bail!("{msg}");
                    }
                    return Ok(event["result"].clone());
                } else if event.get("method").is_some() {
                    notifications.push_back(event);
                }
            }
            Ok(StreamLine::Eof) | Err(RecvTimeoutError::Disconnected) => {
                bail!("Codex app-server closed before `{method}` replied");
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

/// OpenCode CLI backend (`opencode run --format json`) with session continuity.
pub struct OpenCodeOperatorBackend {
    program: PathBuf,
    model: String,
    cwd: PathBuf,
    notes_dir: PathBuf,
    system_instructions: String,
    custom_instructions_file: Option<PathBuf>,
    max_turns: u32,
    timeout: Duration,
    session_id: Option<String>,
    turns: u32,
    guard: RoleGuard,
}

impl OpenCodeOperatorBackend {
    pub fn new(spec: BackendSpec) -> Self {
        let cwd = spec.notes_dir.join(&spec.cwd_name);
        let guard = RoleGuard::new(spec.role, &spec.notes_dir);
        Self {
            guard,
            program: spec.program,
            model: spec.model,
            cwd,
            notes_dir: spec.notes_dir,
            system_instructions: spec.system_instructions,
            custom_instructions_file: spec.custom_instructions_file,
            max_turns: spec.max_turns.max(1),
            timeout: spec.timeout,
            session_id: None,
            turns: 0,
        }
    }
}

impl OperatorBackend for OpenCodeOperatorBackend {
    fn model_name(&self) -> &str {
        if self.model.trim().is_empty() {
            "default"
        } else {
            &self.model
        }
    }

    fn set_model(&mut self, model: String) {
        if self.model != model {
            self.model = model;
            self.reset();
        }
    }

    fn warm_up(&mut self) -> Result<()> {
        fs::create_dir_all(&self.cwd)
            .with_context(|| format!("create OpenCode cwd {}", self.cwd.display()))?;
        Ok(())
    }

    fn is_warm(&self) -> bool {
        self.turns > 0
    }

    fn reset(&mut self) {
        self.session_id = None;
        self.turns = 0;
    }

    fn set_guard_context(&mut self, context: &GuardContext) -> Result<()> {
        self.guard.set_context(context)
    }

    fn run_turn(
        &mut self,
        prompt: &str,
        cancel: &AtomicBool,
        callbacks: StreamCallbacks<'_>,
    ) -> Result<BackendTurn> {
        fs::create_dir_all(&self.cwd)
            .with_context(|| format!("create OpenCode cwd {}", self.cwd.display()))?;
        if self.turns >= self.max_turns {
            self.reset();
        }
        let full_prompt = if self.session_id.is_none() {
            let sys = compose_system_instructions(
                &self.system_instructions,
                self.custom_instructions_file.as_deref(),
            );
            format!("{sys}\n\n---\n\n{prompt}")
        } else {
            prompt.to_owned()
        };

        let mut cmd = Command::new(&self.program);
        cmd.current_dir(&self.cwd)
            .env("JIMMY_NOTES_DIR", &self.notes_dir)
            .args(["run", "--format", "json"]);
        if self.guard.role == BackendRole::Voice {
            cmd.env("OPENCODE_PERMISSION", r#"{"*":"deny"}"#);
        }
        if let Some(guard) = self.guard.get()? {
            guard.apply(&mut cmd);
        }
        if !self.model.trim().is_empty() {
            cmd.args(["--model", self.model.trim()]);
        }
        if let Some(sid) = &self.session_id {
            cmd.args(["--session", sid]);
        }
        cmd.arg(&full_prompt)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        apply_no_window(&mut cmd);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawn OpenCode CLI `{}`", self.program.display()))?;
        let stdout = child.stdout.take().context("opencode stdout missing")?;
        let stderr = child.stderr.take().context("opencode stderr missing")?;

        let err_thread = thread::spawn(move || {
            let mut text = Vec::new();
            let _ = stderr.take(256_000).read_to_end(&mut text);
            String::from_utf8_lossy(&text).into_owned()
        });
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(l) if !l.trim().is_empty() => {
                        if tx.send(StreamLine::Line(l)).is_err() {
                            return;
                        }
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
            let _ = tx.send(StreamLine::Eof);
        });

        let deadline = Instant::now() + self.timeout;
        let mut parser = OpenCodeStreamParser::default();
        loop {
            if cancel.load(Ordering::Acquire) {
                let _ = child.kill();
                let _ = child.wait();
                bail!("cancelled");
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                let _ = child.kill();
                let _ = child.wait();
                self.reset();
                bail!("OpenCode turn timed out after {}s", self.timeout.as_secs());
            }
            match rx.recv_timeout(remaining.min(Duration::from_millis(50))) {
                Ok(StreamLine::Line(line)) => {
                    parser.push_line(&line, callbacks.on_delta, callbacks.on_tool);
                }
                Ok(StreamLine::Eof) | Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {}
            }
        }

        let status = child.wait().context("wait for OpenCode process")?;
        let err_text = err_thread.join().unwrap_or_default();
        if let Some(err) = parser.error {
            self.reset();
            bail!("{err}");
        }
        if !status.success() && parser.response.trim().is_empty() {
            self.reset();
            let detail = last_nonempty_line(&err_text);
            bail!("OpenCode exited with {status} ({detail})");
        }
        if self.guard.role == BackendRole::Voice && parser.ran_tool {
            self.reset();
            bail!("a role without tools ran one ({})", parser.actions.join(", "));
        }
        if let Some(sid) = parser.session_id {
            self.session_id = Some(sid);
        }
        self.turns = self.turns.saturating_add(1);
        Ok(BackendTurn {
            response: parser.response.trim().to_owned(),
            actions: parser.actions,
            conversation_id: self.session_id.clone(),
        })
    }
}

#[derive(Default)]
struct OpenCodeStreamParser {
    /// A tool ran to its end, as opposed to being refused.
    ran_tool: bool,
    response: String,
    session_id: Option<String>,
    actions: Vec<String>,
    error: Option<String>,
}

impl OpenCodeStreamParser {
    fn push_line(
        &mut self,
        line: &str,
        on_delta: &mut dyn FnMut(&str),
        on_tool: &mut dyn FnMut(&str),
    ) {
        let Ok(value) = serde_json::from_str::<Value>(line.trim()) else {
            return;
        };
        if let Some(sid) = value["sessionID"]
            .as_str()
            .or_else(|| value["session_id"].as_str())
            .filter(|s| !s.is_empty())
        {
            self.session_id = Some(sid.to_owned());
        }
        match value["type"].as_str() {
            Some("text") => {
                if let Some(text) = value["part"]["text"]
                    .as_str()
                    .or_else(|| value["text"].as_str())
                    && !text.is_empty()
                {
                    self.response.push_str(text);
                    on_delta(text);
                }
            }
            Some("tool_use") => {
                let name = value["part"]["tool"]
                    .as_str()
                    .or_else(|| value["tool"].as_str())
                    .unwrap_or("tool");
                on_tool(name);
                self.actions.push(name.to_owned());
                self.ran_tool |= value["part"]["state"]["status"] == "completed";
            }
            Some("error") => {
                self.error = value["error"]["message"]
                    .as_str()
                    .or_else(|| value["message"].as_str())
                    .map(str::to_owned)
                    .or_else(|| Some("OpenCode returned an error".into()));
            }
            _ => {}
        }
    }
}

fn last_nonempty_line(text: &str) -> &str {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("no stderr output")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_config_backend_selection_picks_agy_with_plexa_and_claude_sonnet_standalone() {
        let ryan_env = DetectedEnvironment {
            plexa_bin: Some(PathBuf::from("/usr/local/bin/plexa")),
            backends: vec![
                DetectedBackend {
                    kind: BackendKind::Agy,
                    program: PathBuf::from("/usr/local/bin/agy"),
                },
                DetectedBackend {
                    kind: BackendKind::Claude,
                    program: PathBuf::from("/usr/local/bin/claude"),
                },
            ],
        };
        assert_eq!(
            ryan_env.choose_backend(None).map(|b| b.kind),
            Some(BackendKind::Agy),
            "when Plexa + Agy are installed, Agy stays default"
        );
        assert_eq!(
            ryan_env.choose_backend(Some(BackendKind::Claude)).map(|b| b.kind),
            Some(BackendKind::Claude),
            "explicit override must win"
        );

        let friend_claude = DetectedEnvironment {
            plexa_bin: None,
            backends: vec![DetectedBackend {
                kind: BackendKind::Claude,
                program: PathBuf::from("C:\\Users\\friend\\AppData\\Roaming\\npm\\claude.cmd"),
            }],
        };
        let picked = friend_claude.choose_backend(None).expect("must pick claude");
        assert_eq!(picked.kind, BackendKind::Claude);
        assert_eq!(picked.kind.default_model(), "sonnet");

        let friend_codex = DetectedEnvironment {
            plexa_bin: None,
            backends: vec![DetectedBackend {
                kind: BackendKind::Codex,
                program: PathBuf::from("/usr/local/bin/codex"),
            }],
        };
        assert_eq!(
            friend_codex.choose_backend(None).map(|b| b.kind),
            Some(BackendKind::Codex)
        );

        let empty_env = DetectedEnvironment::default();
        assert!(empty_env.choose_backend(None).is_none());
    }

    #[test]
    fn claude_stream_parser_collects_deltas_session_id_and_tool_uses() {
        let mut parser = ClaudeStreamParser::default();
        let mut deltas = String::new();
        let mut tools = Vec::new();

        let lines = [
            r#"{"type":"system","subtype":"init","session_id":"sess-abc-123"}"#,
            r#"{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"{\"reply\":\"Hello"}}}"#,
            r#"{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":" there!\",\"tasks\":[]}"}}}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Bash","input":{"command":"git status"}}]}}"#,
            r#"{"type":"result","is_error":false,"result":"{\"reply\":\"Hello there!\",\"tasks\":[]}","session_id":"sess-abc-123"}"#,
        ];
        for line in lines {
            parser.push_line(
                line,
                &mut |d| deltas.push_str(d),
                &mut |t| tools.push(t.to_owned()),
            );
        }
        assert_eq!(parser.session_id.as_deref(), Some("sess-abc-123"));
        assert_eq!(parser.response, r#"{"reply":"Hello there!","tasks":[]}"#);
        assert_eq!(deltas, parser.response);
        assert_eq!(parser.actions, vec!["Bash: git status"]);
        assert_eq!(tools, vec!["Bash: git status"]);
        assert!(parser.error.is_none());
    }

    #[test]
    fn opencode_stream_parser_collects_text_session_and_tools() {
        let mut parser = OpenCodeStreamParser::default();
        let mut deltas = String::new();
        let mut tools = Vec::new();

        let lines = [
            r#"{"type":"text","sessionID":"oc-42","part":{"text":"All done."}}"#,
            r#"{"type":"tool_use","sessionID":"oc-42","part":{"tool":"bash"}}"#,
        ];
        for line in lines {
            parser.push_line(
                line,
                &mut |d| deltas.push_str(d),
                &mut |t| tools.push(t.to_owned()),
            );
        }
        assert_eq!(parser.session_id.as_deref(), Some("oc-42"));
        assert_eq!(parser.response, "All done.");
        assert_eq!(parser.actions, vec!["bash"]);
    }
}
