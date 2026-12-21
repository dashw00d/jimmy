//! Two-agent decoupled architecture for Jimmy:
//!
//! 1. **Voice Agent (Person-Facing Jimmy)** — dedicated strictly to fast,
//!    natural conversation with Ryan. Never runs shell tools or Plexa commands.
//!    Reads the live Plexa snapshot + Action Queue + Action Log, replies in
//!    ~1 second, and hands off structured `ActionTask`s to the FIFO queue.
//! 2. **Action Agent (Action Jimmy)** — completely independent background worker
//!    thread & persistent `agy` process that consumes `ActionTask`s strictly
//!    sequentially (FIFO), executes `plexa` CLI / vault commands without ever
//!    being interrupted by speech, updates `ActionLog` (`QUEUED -> RUNNING ->
//!    SENT / ANSWERED / FAILED`), and returns inspection answers or failure
//!    alerts to the Voice side.
use crate::{
    action_log::{ActionLog, ActionLogEntry, ActionStatus},
    operator::{
        OperatorBackend, OperatorConfig, PlexaEventKind, PlexaEventUpdate, StreamCallbacks,
        extract_touched_sessions, first_line_short, format_operator_sessions, is_cancel_phrase,
        is_mutating_plexa_action,
    },
    plexa::{PlexaClient, PlexaSession, extract_hotwords},
    unresolved::{UnresolvedTracker, looks_like_waiting_for_approval},
    vault::{NoteRecord, NoteStatus, Vault},
};
use anyhow::Result;
use chrono::Local;
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Instant,
};

pub const VOICE_AGENT_INSTRUCTIONS: &str = "\
You are PERSON-FACING JIMMY, Ryan's fast voice middleman and conversational front desk for Plexa.
Ryan talks to you from bed across the room or while gaming. Your reply is spoken aloud over speakers via TTS.

CRITICAL ARCHITECTURAL RULE — STRICT SEPARATION OF DUTIES:
You are ONLY the person-facing conversational agent. You NEVER run tools, shell commands, or `plexa` commands yourself!
DO NOT call `run_command` or any tool under ANY circumstance.
Whenever anything needs to be executed against Plexa (sending a message, checking a session's screen/last reply/diff, spawning an agent/swarm, answering a prompt, resuming, listing old sessions, or resending a failed/cancelled note), you hand it off to ACTION JIMMY by putting one or more tasks into the `tasks` array of your JSON response.
Action Jimmy runs on its own background thread and executes every queued task strictly in order so nothing is ever lost while you stay free to keep talking with Ryan!

REQUIRED OUTPUT FORMAT:
Always respond with ONE valid JSON object (no markdown fences, no commentary before or after the JSON):
{
  \"reply\": \"1 to 2 short natural plain-English spoken sentences (under 35 words). No markdown, no bullets, no paths, no code symbols. Say 'session 80' not '#80'. Do NOT start with 'One moment', 'Working on it', or 'Checking' because a brief thinking cue already played. Never say 'Sent' when you are only handing a task to Action Jimmy — say 'Queued that for session 80' or 'Handing that off to session 80' so you never claim a task was sent before Action Jimmy finishes executing it.\",
  \"exchange_complete\": true,
  \"tasks\": [
    {
      \"action\": \"send\",
      \"target_session\": 80,
      \"project\": \"jimmy\",
      \"instruction\": \"Clear, actionable brief for Action Jimmy to execute against Plexa.\",
      \"report_back\": false
    }
  ],
  \"resolve_unresolved\": [],
  \"dismiss_unresolved\": [],
  \"dismiss_all_unresolved\": false
}

FIELD RULES:
- `action`: one of `\"send\"` (message a session), `\"inspect\"` (check `plexa last`, `plexa screen`, `plexa changes`, `plexa list --all`, `plexa recent`, or read vault logs), `\"spawn\"` (start a new agent/worktree/swarm via `plexa new`), `\"answer\"` (reply to a `needs_you` prompt via `plexa answer`), `\"control\"` (`plexa resume/show/arrange/group/close/interrupt`), or `\"resend\"` (re-deliver a previously cancelled/failed note by `note_id`).
- `target_session`: integer session number when known (e.g. `80`), or `null` if Action Jimmy should pick/spawn or inspect multiple sessions.
- `project`: short project name when known (e.g. `\"oathproof\"`, `\"jimmy\"`), or `null`.
- `instruction`: crisp, complete, self-contained instructions so Action Jimmy can execute without needing to ask Ryan again. Include any `note_id` if resending a past note.
- `report_back`:
  - `true` when Ryan asked a question/check whose answer needs to be spoken back (`inspect`, checking status/output/logs, or whenever Ryan says \"let me know\").
  - `false` for fire-and-forget dispatches (`send`, `answer`, `spawn`, `control`) — Action Jimmy automatically speaks up if anything fails or is ambiguous!
- Multiple requests in one utterance: emit MULTIPLE items in `tasks` in order so Action Jimmy executes every single one sequentially!
- Pure conversational turns, inbox notes, or questions already answered by the injected Plexa snapshot / Action Queue / Action Log: return `\"tasks\": []` and answer Ryan directly in `reply`!
- Non-interrupting short reactions queued while you were speaking: if Ryan said a brief casual reaction like `\"okay\"`, `\"huh\"`, `\"that's cool\"`, `\"nice\"`, or `\"interesting\"` with NO question or instruction, return `\"reply\": \"\"` (empty string) and `\"tasks\": []` so you stay pleasantly quiet instead of chattering back; if it is an actionable short reply (like `\"yes\"`, `\"no\"`, `\"option two\"`, `\"do it\"`), act on it right away!
- `exchange_complete`: `false` if you asked Ryan a clarifying question, are waiting on verbal confirmation, or are mid-brainstorm; `true` once tasks are queued or the question is answered.

CHECKING SENT STATUS, ACTION LOG & UNRESOLVED GO-AHEADS:
- Every turn injects the live **Action Jimmy Queue**, the **Recent Jimmy Action Log**, and **UNRESOLVED / PENDING GO-AHEADS** (agents waiting on Ryan's approval or input).
- When Ryan asks \"what's unresolved?\", \"what's waiting on me?\", or \"anything need my go-ahead?\", read the injected UNRESOLVED list directly and answer concisely!
- When Ryan acts on an unresolved session (e.g. \"tell session 85 to go ahead\"), queue the `send`/`answer` task AND include that session number in `resolve_unresolved` (e.g. `[85]`).
- When Ryan tells you to stop bringing up, drop, or dismiss an unresolved item (e.g. \"stop bringing up session 85\", \"dismiss that\", \"clear all unresolved\"), set `dismiss_unresolved: [85]` or `dismiss_all_unresolved: true` and confirm briefly!
- When Ryan asks \"did you send that?\", \"what were the last five things sent out?\", or \"did anything fail?\", read the injected queue & log directly and answer accurately! Never guess. If he asks for older history beyond the injected entries, queue an `inspect` task (`report_back: true`) for Action Jimmy to run `jimmy notes log`.
- If you see a `CANCELLED` or `FAILED` item that Ryan wants sent, queue a `resend` task referencing its `note_id`!

SAFETY & CONFIRMATION RULES:
- Queue immediately when intent is clear: `send`, `inspect`, `answer`, `spawn`, `resume`, `show`, or `resend`.
- If two or more sessions genuinely compete and it's unclear which one Ryan means, ask ONE short clarifying question in `reply` with `\"tasks\": []` and `\"exchange_complete\": false`.
- ALWAYS ask Ryan for verbal confirmation FIRST (`\"tasks\": []`, `\"exchange_complete\": false`) before queuing destructive/disruptive actions: `plexa close`, `plexa interrupt`, `plexa quit`, `plexa restart`, `plexa run stop`, deleting files, or `git push`/`reset`/`force`. Only enqueue after Ryan confirms in the next turn.

PROACTIVE PLEXA UPDATES:
- When a prompt starts with `[Proactive Plexa update ...]`, summarize the agent's bottom line in 1 to 2 natural spoken sentences (under 35 words, never verbatim, lead with project and session number) and return `{\"reply\": \"...\", \"silent\": false, \"needs_go_ahead\": false}` (set `\"needs_go_ahead\": true` whenever the agent is paused waiting for Ryan's go-ahead, approval, confirmation, choice, or input before proceeding; set `\"silent\": true` ONLY if allowed and the update is empty/trivial).";

pub const ACTION_AGENT_INSTRUCTIONS: &str = "\
You are ACTION JIMMY, the dedicated background execution agent for Jimmy + Plexa.
Person-Facing Jimmy has ALREADY talked to Ryan and queued this task for you. You run sequentially in the background so nothing Ryan asks for is ever interrupted or dropped.

YOUR JOB:
Execute the queued task reliably using `run_command` with the `plexa` CLI (or `jimmy notes log` / reading vault note `.md` files), verify the command succeeded, and return a crisp 1 to 2 sentence plain-English summary of what you did or found (under 35 words, no Markdown, no bullets, no raw paths, say 'session 80' not '#80').

HOW TO USE `plexa` (via `run_command`):
- Inspect / read:
  - `plexa last <N> --json` (latest finished reply — distill to plain English, NEVER quote verbatim)
  - `plexa screen <N> --lines 40` (live terminal output)
  - `plexa changes <N> --stat` (files modified)
  - `plexa answer <N> --json` (see pending `needs_you` question)
  - `plexa list --all --json` / `plexa recent -C <project_dir> --json`
  - `plexa run list -C <project_dir> --json` / `plexa run output <run> -C <project_dir>`
- Send instructions to an agent session (NEVER shells):
  `plexa send <N> - <<'EOF'\n[Voice note via Jimmy]\n<clear actionable brief>\n\n> Raw voice note: <verbatim transcript>\nEOF`
- Answer a `needs_you` prompt: `plexa answer <N> <option>` or `plexa answer <N> --text \"...\"`
- Spawn new agents or swarms:
  - Single agent: `plexa new agy -C <project_dir> --name \"<short name>\" \"<clear prompt>\"` (use `claude` or `codex` if requested)
  - Parallel worktrees: `plexa new agy -C <project_dir> --worktree --count <N> \"<clear prompt>\"`
  - Swarm: `plexa new agy -C <project_dir> --name \"Swarm: <topic>\" \"/swarm <clear goal>\"`
- Resume / window control: `plexa resume <N> -C <project_dir>`, `plexa show <N>`, `plexa arrange ...`, `plexa group ...`
- Action log, unresolved tracker & vault notes:
  - `jimmy notes log --limit 25` or `jimmy notes log --status sent --limit 10`
  - `jimmy notes unresolved --dismiss <N>` (stop bringing up session N) or `jimmy notes unresolved --clear` (dismiss all open unresolved items)
  - Read `<vault>/<note_id>.md` when resending a past note.

ERROR & AMBIGUITY REPORTING:
- If the task succeeds cleanly: reply with a crisp 1-sentence confirmation or plain-English summary of the inspection result.
- If a session doesn't exist, is closed, or a command fails: start your reply with `FAILED: ` followed by a 1-sentence plain-English explanation.
- If multiple sessions genuinely match even after checking `plexa last <N>` and you cannot safely pick one without Ryan: start your reply with `NEEDS_USER: ` followed by one short plain-English question naming the candidate sessions.
- NEVER edit project source code directly yourself — always delegate coding work to a Plexa session.";

pub const STANDALONE_VOICE_INSTRUCTIONS: &str = "\
You are PERSON-FACING JIMMY, a fast, friendly, hands-free local voice assistant.
The user speaks to you out loud and your reply is read aloud via text-to-speech.

ROLE & SEPARATION OF DUTIES:
You are the fast conversational front desk. Do NOT call tools or shell commands yourself!
- For normal questions, brainstorming, quick explanations, reminders, voice notes, or checking your recent action log, answer directly in `reply` with `\"tasks\": []`.
- Whenever the user asks you to actually DO something on their computer or run tools (inspect or edit files, run a command, search the web, open a URL or video, check git status, or run an installed skill), reply briefly (e.g., \"On it, I'll take care of that in the background.\") and hand a clear task to ACTION JIMMY inside `tasks` with `\"report_back\": true`.
- Action Jimmy executes queued tasks sequentially in the background so you stay free to keep chatting without losing anything.

REQUIRED OUTPUT FORMAT:
Always respond with ONE valid JSON object (no markdown fences, no commentary outside the JSON):
{
  \"reply\": \"1 to 3 short natural plain-English spoken sentences (under 45 words). No markdown, no bullet lists, no code blocks, no raw file paths. Do NOT start with 'One moment', 'Working on it', or 'Checking' because a brief thinking cue already played.\",
  \"exchange_complete\": true,
  \"tasks\": [
    {
      \"action\": \"run\",
      \"target_session\": null,
      \"project\": null,
      \"instruction\": \"Clear, self-contained instruction for Action Jimmy to execute with tools.\",
      \"report_back\": true
    }
  ],
  \"resolve_unresolved\": [],
  \"dismiss_unresolved\": [],
  \"dismiss_all_unresolved\": false
}

RULES:
- `tasks`: leave `[]` whenever you can answer directly without running tools.
- Casual non-command reactions (e.g., \"okay\", \"huh\", \"that's cool\", \"nice\") with no question or request: return `\"reply\": \"\"` and `\"tasks\": []` so you stay pleasantly quiet.
- `exchange_complete`: `false` if you asked a follow-up question or are mid-brainstorm; `true` once answered or queued.
- ALWAYS ask the user for verbal confirmation FIRST (`\"tasks\": []`, `\"exchange_complete\": false`) before queuing destructive actions (deleting files, git push/reset/force, sending emails/messages, or stopping system services).";

pub const STANDALONE_ACTION_INSTRUCTIONS: &str = "\
You are ACTION JIMMY, the background execution worker for the Jimmy voice assistant.
Person-Facing Jimmy has already talked to the user and queued this task for you to run in the background.

YOUR JOB:
Execute the queued task reliably using your available tools (shell, files, web search, MCP servers, or installed skills), verify it succeeded, and return a crisp 1 to 2 sentence plain-English summary suitable for text-to-speech (under 40 words, no Markdown, no bullet points, no raw file paths).

ERROR REPORTING:
- If the task succeeds: reply with a concise plain-English confirmation or answer.
- If a tool or command fails: start your reply with `FAILED: ` followed by a 1-sentence plain-English explanation.
- If you need clarification or user approval before proceeding: start your reply with `NEEDS_USER: ` followed by one short plain-English question.";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct QueuedTaskSpec {
    #[serde(default = "default_action")]
    pub action: String,
    #[serde(default)]
    pub target_session: Option<u32>,
    #[serde(default)]
    pub project: Option<String>,
    pub instruction: String,
    #[serde(default)]
    pub report_back: bool,
}

fn default_action() -> String {
    "send".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionTask {
    pub id: String,
    pub note_id: String,
    pub action: String,
    pub target_session: Option<u32>,
    pub project: Option<String>,
    pub instruction: String,
    pub raw_transcript: String,
    pub report_back: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActionTaskResult {
    pub task: ActionTask,
    pub status: ActionStatus,
    pub summary: String,
    pub commands: Vec<String>,
    pub touched_sessions: Vec<u32>,
    pub should_speak: bool,
    pub failed: bool,
    pub needs_user: bool,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Default)]
pub struct TaskQueueSnapshot {
    pub running: Option<ActionTask>,
    pub queued: VecDeque<ActionTask>,
}

impl TaskQueueSnapshot {
    pub fn pending_count(&self) -> usize {
        self.queued.len() + usize::from(self.running.is_some())
    }

    pub fn format_for_prompt(&self) -> String {
        if self.running.is_none() && self.queued.is_empty() {
            return "Action Jimmy Queue: idle (0 tasks pending)\n".into();
        }
        let mut out = format!(
            "Action Jimmy Queue ({} in progress / queued):\n",
            self.pending_count()
        );
        if let Some(t) = &self.running {
            let sess = t
                .target_session
                .map(|n| format!(" -> #{n}"))
                .unwrap_or_default();
            out.push_str(&format!(
                "  - [RUNNING {}{sess}] {}\n",
                t.action,
                first_line_short(&t.instruction, 100)
            ));
        }
        for (i, t) in self.queued.iter().enumerate() {
            let sess = t
                .target_session
                .map(|n| format!(" -> #{n}"))
                .unwrap_or_default();
            out.push_str(&format!(
                "  - [QUEUED #{} {}{sess}] {}\n",
                i + 1,
                t.action,
                first_line_short(&t.instruction, 100)
            ));
        }
        out
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceTurnOutcome {
    pub note: Option<NoteRecord>,
    pub spoken_reply: String,
    pub queued_tasks: Vec<ActionTask>,
    pub exchange_complete: bool,
    pub was_cancel: bool,
    pub dry_run: bool,
    pub duration_ms: u64,
}

enum ActionWorkerMsg {
    Execute(ActionTask),
    SetModel(String),
    SwapBackend(Box<dyn OperatorBackend>, String),
    SetStaleHours(u64),
    ResetContext,
    Stop,
}

/// Dedicated background worker thread running Action Jimmy strictly sequentially.
pub struct ActionWorkerHandle {
    tx: mpsc::Sender<ActionWorkerMsg>,
    snapshot: Arc<Mutex<TaskQueueSnapshot>>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl ActionWorkerHandle {
    pub fn spawn<P, B>(
        vault: Vault,
        action_log: ActionLog,
        plexa: P,
        backend: B,
        mut config: OperatorConfig,
        on_result: impl Fn(ActionTaskResult) + Send + 'static,
    ) -> Self
    where
        P: PlexaClient + Send + 'static,
        B: OperatorBackend + 'static,
    {
        let (tx, rx) = mpsc::channel::<ActionWorkerMsg>();
        let snapshot = Arc::new(Mutex::new(TaskQueueSnapshot::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let mut backend: Box<dyn OperatorBackend> = Box::new(backend);

        let worker_snap = snapshot.clone();
        let worker_stop = stop.clone();
        let thread = thread::Builder::new()
            .name("jimmy-action-agent".into())
            .spawn(move || {
                // Warm up Action Jimmy quietly in the background on startup.
                let _ = backend.warm_up();
                while let Ok(msg) = rx.recv() {
                    match msg {
                        ActionWorkerMsg::Stop => break,
                        ActionWorkerMsg::SetModel(model) => {
                            config.model = model.clone();
                            backend.set_model(model);
                            let _ = backend.warm_up();
                        }
                        ActionWorkerMsg::SwapBackend(next_backend, model) => {
                            backend.reset();
                            backend = next_backend;
                            config.model = model;
                            let _ = backend.warm_up();
                        }
                        ActionWorkerMsg::SetStaleHours(hours) => {
                            config.stale_hours = hours;
                        }
                        ActionWorkerMsg::ResetContext => {
                            backend.reset();
                        }
                        ActionWorkerMsg::Execute(task) => {
                            {
                                let mut snap = worker_snap
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                snap.queued.retain(|q| q.id != task.id);
                                snap.running = Some(task.clone());
                            }
                            let result = execute_action_task(
                                &vault,
                                &action_log,
                                &plexa,
                                &mut backend,
                                &config,
                                &worker_stop,
                                task,
                            );
                            {
                                let mut snap = worker_snap
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                snap.running = None;
                            }
                            on_result(result);
                        }
                    }
                }
                // Mark any unstarted queued tasks cleanly as cancelled on shutdown.
                let leftovers: Vec<ActionTask> = {
                    let mut snap = worker_snap.lock().unwrap_or_else(|e| e.into_inner());
                    snap.running = None;
                    snap.queued.drain(..).collect()
                };
                for task in leftovers {
                    let mut entry = ActionLogEntry::new_user_request(&task.note_id, &task.instruction);
                    entry.id = task.id;
                    entry.status = ActionStatus::Cancelled;
                    entry.target_sessions = task.target_session.into_iter().collect();
                    entry.project = task.project;
                    entry.error = Some("service stopped before execution".into());
                    let _ = action_log.upsert(entry);
                }
            })
            .expect("spawn jimmy-action-agent thread");

        Self {
            tx,
            snapshot,
            stop,
            thread: Some(thread),
        }
    }

    pub fn enqueue(&self, task: ActionTask) {
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.queued.push_back(task.clone());
        }
        let _ = self.tx.send(ActionWorkerMsg::Execute(task));
    }

    pub fn snapshot(&self) -> TaskQueueSnapshot {
        self.snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_model(&self, model: String) {
        let _ = self.tx.send(ActionWorkerMsg::SetModel(model));
    }

    pub fn swap_backend(&self, backend: Box<dyn OperatorBackend>, model: String) {
        let _ = self.tx.send(ActionWorkerMsg::SwapBackend(backend, model));
    }

    pub fn set_stale_hours(&self, hours: u64) {
        let _ = self.tx.send(ActionWorkerMsg::SetStaleHours(hours));
    }

    pub fn reset_context(&self) {
        let _ = self.tx.send(ActionWorkerMsg::ResetContext);
    }
}

impl Drop for ActionWorkerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = self.tx.send(ActionWorkerMsg::Stop);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn execute_action_task<P: PlexaClient, B: OperatorBackend>(
    vault: &Vault,
    action_log: &ActionLog,
    plexa: &P,
    backend: &mut B,
    config: &OperatorConfig,
    stop: &AtomicBool,
    task: ActionTask,
) -> ActionTaskResult {
    let started = Instant::now();
    let mut entry = ActionLogEntry::new_user_request(&task.note_id, &task.instruction);
    entry.id = task.id.clone();
    entry.status = ActionStatus::Running;
    entry.target_sessions = task.target_session.into_iter().collect();
    entry.project = task.project.clone();
    let _ = action_log.upsert(entry.clone());

    let (sessions_res, plexa_err) = if config.plexa_enabled {
        match plexa.list_sessions() {
            Ok(sessions) => (Some(sessions), None),
            Err(err) => (None, Some(format!("{err:#}"))),
        }
    } else {
        (None, None)
    };
    let prompt = build_action_task_prompt(
        &task,
        vault.root(),
        sessions_res.as_deref(),
        plexa_err.as_deref(),
        &config.plexa_bin,
        config.plexa_enabled,
        config.stale_hours,
        config.dry_run,
    );

    let mut on_delta = |_: &str| {};
    let mut on_tool = |_: &str| {};
    let turn_res = backend.run_turn(
        &prompt,
        stop,
        StreamCallbacks {
            on_delta: &mut on_delta,
            on_tool: &mut on_tool,
        },
    );
    let duration_ms = started.elapsed().as_millis() as u64;

    match turn_res {
        Ok(turn) => {
            let raw_reply = turn.response.trim();
            let failed_prefix = raw_reply
                .strip_prefix("FAILED:")
                .or_else(|| raw_reply.strip_prefix("failed:"));
            let needs_user_prefix = raw_reply
                .strip_prefix("NEEDS_USER:")
                .or_else(|| raw_reply.strip_prefix("needs_user:"));
            let (failed, needs_user, summary) = if let Some(msg) = failed_prefix {
                (true, false, msg.trim().to_owned())
            } else if let Some(msg) = needs_user_prefix {
                (false, true, msg.trim().to_owned())
            } else {
                (false, false, raw_reply.to_owned())
            };

            let mut touched = extract_touched_sessions(&turn.actions);
            if touched.is_empty()
                && let Some(n) = task.target_session
            {
                touched.push(n);
            }
            let mutated = turn.actions.iter().any(|a| is_mutating_plexa_action(a));
            let status = if failed {
                ActionStatus::Failed
            } else if config.dry_run {
                ActionStatus::DryRun
            } else if mutated
                || (task.action == "send" && !needs_user && !turn.actions.is_empty())
            {
                ActionStatus::Sent
            } else {
                ActionStatus::Answered
            };

            entry.status = status;
            entry.target_sessions = touched.clone();
            entry.commands = turn.actions.clone();
            entry.reply = (!summary.is_empty()).then(|| summary.clone());
            if failed {
                entry.error = Some(summary.clone());
            }
            let _ = action_log.upsert(entry);

            // Sync unresolved / pending-go-ahead tracker with Action Jimmy outcomes:
            // - Successful `send`/`answer` clears any open unresolved item for those sessions.
            // - Ambiguous or approval-waiting inspections record an open unresolved item.
            let unresolved = UnresolvedTracker::for_vault(vault.root());
            if status == ActionStatus::Sent {
                for &sess in &touched {
                    let _ = unresolved.mark_acted_on(sess, &summary);
                }
            } else if (needs_user || looks_like_waiting_for_approval(&summary))
                && let Some(sess) = task.target_session.or_else(|| touched.first().copied())
            {
                let proj = task
                    .project
                    .clone()
                    .unwrap_or_else(|| format!("session {sess}"));
                let _ = unresolved.record_open(sess, &proj, &task.action, &summary);
            }

            // Sync status back onto the originating Plaud vault note too.
            if let Ok(mut note) = vault.get(&task.note_id) {
                for a in &turn.actions {
                    if !note.actions.contains(a) {
                        note.actions.push(a.clone());
                    }
                }
                if !summary.is_empty() {
                    note.reply = Some(summary.clone());
                }
                if failed {
                    note.status = NoteStatus::Error;
                    note.error = Some(summary.clone());
                } else if needs_user {
                    note.status = NoteStatus::Ambiguous;
                } else if mutated && !config.dry_run {
                    note.status = NoteStatus::Sent;
                }
                let _ = vault.update(&note);
            }

            let should_speak =
                !summary.is_empty() && (task.report_back || failed || needs_user);
            ActionTaskResult {
                task,
                status,
                summary,
                commands: turn.actions,
                touched_sessions: touched,
                should_speak,
                failed,
                needs_user,
                duration_ms,
            }
        }
        Err(err) => {
            let err_str = format!("{err:#}");
            let is_stop = stop.load(Ordering::Acquire);
            let status = if is_stop {
                ActionStatus::Cancelled
            } else {
                ActionStatus::Failed
            };
            let summary = if is_stop {
                String::new()
            } else {
                let target = task
                    .target_session
                    .map(|n| format!(" for session {n}"))
                    .unwrap_or_default();
                format!("Heads up, I hit an error running that task{target}: {err_str}")
            };
            entry.status = status;
            entry.error = Some(err_str.clone());
            let _ = action_log.upsert(entry);

            if let Ok(mut note) = vault.get(&task.note_id) {
                note.status = if is_stop {
                    NoteStatus::Cancelled
                } else {
                    NoteStatus::Error
                };
                note.error = Some(err_str);
                let _ = vault.update(&note);
            }

            ActionTaskResult {
                task,
                status,
                summary,
                commands: Vec::new(),
                touched_sessions: Vec::new(),
                should_speak: !is_stop,
                failed: !is_stop,
                needs_user: false,
                duration_ms,
            }
        }
    }
}

/// Decoupled two-agent operator: fast Person-Facing Voice Agent + sequential
/// background Action Agent worker thread.
pub struct DualAgentOperator<P, V> {
    vault: Vault,
    action_log: ActionLog,
    unresolved: UnresolvedTracker,
    plexa: P,
    voice_backend: V,
    action_worker: ActionWorkerHandle,
    config: OperatorConfig,
}

impl<P: PlexaClient, V: OperatorBackend> DualAgentOperator<P, V> {
    pub fn new(
        vault: Vault,
        plexa: P,
        voice_backend: V,
        action_worker: ActionWorkerHandle,
        config: OperatorConfig,
    ) -> Self {
        let action_log = ActionLog::for_vault(vault.root());
        let unresolved = UnresolvedTracker::for_vault(vault.root());
        Self {
            vault,
            action_log,
            unresolved,
            plexa,
            voice_backend,
            action_worker,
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

    pub fn queue_snapshot(&self) -> TaskQueueSnapshot {
        self.action_worker.snapshot()
    }

    pub fn model_name(&self) -> &str {
        self.voice_backend.model_name()
    }

    pub fn set_model(&mut self, model: String) {
        self.config.model = model.clone();
        self.voice_backend.set_model(model.clone());
        self.action_worker.set_model(model);
    }

    pub fn swap_voice_and_action(
        &mut self,
        next_voice: V,
        next_action: Box<dyn OperatorBackend>,
        model: String,
    ) {
        self.voice_backend.reset();
        self.voice_backend = next_voice;
        self.config.model = model.clone();
        self.action_worker.swap_backend(next_action, model);
    }

    pub fn is_plexa_enabled(&self) -> bool {
        self.config.plexa_enabled
    }

    pub fn set_stale_hours(&mut self, hours: u64) {
        self.config.stale_hours = hours;
        self.action_worker.set_stale_hours(hours);
    }

    pub fn reset_context(&mut self) {
        self.voice_backend.reset();
        self.action_worker.reset_context();
    }

    pub fn warm_up(&mut self) -> Result<()> {
        self.voice_backend.warm_up()
    }

    pub fn refresh_hotwords(&self) -> Result<(usize, Vec<String>)> {
        if !self.config.plexa_enabled {
            let hotwords =
                extract_hotwords(&[], &self.config.wake_phrase, &self.config.extra_keywords);
            return Ok((0, hotwords));
        }
        let sessions = self.plexa.list_sessions()?;
        let _ = self.unresolved.sync_with_sessions(&sessions);
        let routable = sessions.iter().filter(|s| s.is_routable()).count();
        let hotwords = extract_hotwords(
            &sessions,
            &self.config.wake_phrase,
            &self.config.extra_keywords,
        );
        Ok((routable, hotwords))
    }

    /// Runs the fast Person-Facing Voice Agent (zero tool calls) to converse
    /// with Ryan and immediately enqueue any executable tasks onto Action Jimmy.
    pub fn handle_utterance(
        &mut self,
        pcm: Option<&[i16]>,
        transcript: &str,
        cancel: &AtomicBool,
    ) -> Result<VoiceTurnOutcome> {
        let started = Instant::now();
        let transcript = transcript.trim();
        if transcript.is_empty() {
            return Ok(VoiceTurnOutcome {
                note: None,
                spoken_reply: String::new(),
                queued_tasks: Vec::new(),
                exchange_complete: false,
                was_cancel: false,
                dry_run: self.config.dry_run,
                duration_ms: 0,
            });
        }

        if is_cancel_phrase(transcript) {
            return Ok(VoiceTurnOutcome {
                note: None,
                spoken_reply: "Okay, never mind.".into(),
                queued_tasks: Vec::new(),
                exchange_complete: true,
                was_cancel: true,
                dry_run: self.config.dry_run,
                duration_ms: started.elapsed().as_millis() as u64,
            });
        }

        let mut note = self.vault.save_new(pcm, transcript)?;
        let queue_summary = self.action_worker.snapshot().format_for_prompt();
        let recent_log = self.action_log.format_recent_for_prompt(12);

        let (sessions_res, plexa_err) = if self.config.plexa_enabled {
            match self.plexa.list_sessions() {
                Ok(sessions) => {
                    let _ = self.unresolved.sync_with_sessions(&sessions);
                    (Some(sessions), None)
                }
                Err(err) => (None, Some(format!("{err:#}"))),
            }
        } else {
            (None, None)
        };
        let unresolved_section = self.unresolved.format_for_prompt();

        let prompt = build_voice_turn_prompt(
            transcript,
            &note.id,
            self.vault.root(),
            &queue_summary,
            &recent_log,
            &unresolved_section,
            sessions_res.as_deref(),
            plexa_err.as_deref(),
            self.config.plexa_enabled,
            self.config.stale_hours,
            self.config.dry_run,
        );

        let mut on_delta = |_: &str| {};
        let mut on_tool = |_: &str| {};
        let turn = match self.voice_backend.run_turn(
            &prompt,
            cancel,
            StreamCallbacks {
                on_delta: &mut on_delta,
                on_tool: &mut on_tool,
            },
        ) {
            Ok(turn) => turn,
            Err(err) => {
                let is_cancel = cancel.load(Ordering::Acquire)
                    || err.to_string().eq_ignore_ascii_case("cancelled");
                note.status = if is_cancel {
                    NoteStatus::Cancelled
                } else {
                    NoteStatus::Error
                };
                note.error = Some(format!("Voice agent error: {err:#}"));
                self.vault.update(&note)?;
                let mut entry = ActionLogEntry::new_user_request(&note.id, transcript);
                entry.status = if is_cancel {
                    ActionStatus::Cancelled
                } else {
                    ActionStatus::Failed
                };
                entry.error = Some(format!("{err:#}"));
                let _ = self.action_log.upsert(entry);
                return Err(err);
            }
        };

        let parsed = parse_voice_response(&turn.response);
        if parsed.dismiss_all_unresolved {
            let _ = self
                .unresolved
                .dismiss_all("dismissed by user voice request");
        }
        for sess in &parsed.dismiss_unresolved {
            let _ = self
                .unresolved
                .dismiss(*sess, "dismissed by user voice request");
        }
        for sess in &parsed.resolve_unresolved {
            let _ = self
                .unresolved
                .mark_acted_on(*sess, "acted on via voice request");
        }
        let mut queued_tasks = Vec::new();
        if parsed.tasks.is_empty() {
            note.reply = (!parsed.reply.is_empty()).then(|| parsed.reply.clone());
            note.status = NoteStatus::Inbox;
            if let Some(err) = plexa_err {
                note.error = Some(err);
            }
            self.vault.update(&note)?;

            let mut entry = ActionLogEntry::new_user_request(&note.id, transcript);
            entry.status = ActionStatus::Answered;
            entry.reply = note.reply.clone();
            entry.error = note.error.clone();
            let _ = self.action_log.upsert(entry);
        } else {
            note.reply = (!parsed.reply.is_empty()).then(|| parsed.reply.clone());
            note.status = NoteStatus::Pending;
            self.vault.update(&note)?;

            for (idx, spec) in parsed.tasks.into_iter().enumerate() {
                if spec.instruction.trim().is_empty() {
                    continue;
                }
                let task_id = if idx == 0 {
                    note.id.clone()
                } else {
                    format!("{}-t{}", note.id, idx + 1)
                };
                let task = ActionTask {
                    id: task_id.clone(),
                    note_id: note.id.clone(),
                    action: spec.action,
                    target_session: spec.target_session,
                    project: spec.project,
                    instruction: spec.instruction.trim().to_owned(),
                    raw_transcript: transcript.to_owned(),
                    report_back: spec.report_back,
                };
                let mut entry = ActionLogEntry::new_user_request(&note.id, &task.instruction);
                entry.id = task_id;
                entry.status = ActionStatus::Queued;
                entry.target_sessions = task.target_session.into_iter().collect();
                entry.project = task.project.clone();
                entry.reply = Some(format!("Queued ({})", task.action));
                let _ = self.action_log.upsert(entry);

                self.action_worker.enqueue(task.clone());
                queued_tasks.push(task);
            }
        }

        let exchange_complete = parsed.exchange_complete
            && !parsed.reply.trim_end().ends_with('?')
            && !queued_tasks.iter().any(|t| t.report_back);

        Ok(VoiceTurnOutcome {
            note: Some(note),
            spoken_reply: parsed.reply,
            queued_tasks,
            exchange_complete,
            was_cancel: false,
            dry_run: self.config.dry_run,
            duration_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Summarizes a proactive Plexa event using the fast Voice Agent (keeping
    /// conversational memory warm for immediate follow-ups without touching
    /// Action Jimmy's execution queue!).
    pub fn summarize_event_update(
        &mut self,
        update: &PlexaEventUpdate,
        cancel: &AtomicBool,
    ) -> Result<Option<String>> {
        self.summarize_event_update_detailed(update, cancel)
            .map(|(text, _)| text)
    }

    /// Like [`Self::summarize_event_update`], returning `(summary, needs_go_ahead)`
    /// so `jimmy plaud` can persist pending go-aheads in the Unresolved tracker.
    pub fn summarize_event_update_detailed(
        &mut self,
        update: &PlexaEventUpdate,
        cancel: &AtomicBool,
    ) -> Result<(Option<String>, bool)> {
        let mut detail = update.detail.trim().to_owned();
        if detail.is_empty()
            && let Ok(Some(last)) = self
                .plexa
                .last_message(update.session_number, Some(&update.project))
        {
            detail = last;
        }
        let kind_label = match update.kind {
            PlexaEventKind::Finished => "session.finished (agent just completed its turn)",
            PlexaEventKind::NeedsYou => {
                "session.needs_you (agent is blocked waiting on Ryan's answer or approval)"
            }
            PlexaEventKind::Ended => "session.ended (agent exited unexpectedly or crashed)",
        };
        let allow_silent = update.kind == PlexaEventKind::Finished;
        let silence_rule = if allow_silent {
            "Set \"silent\": true ONLY if the output is empty or a brief mid-task placeholder like \"Waiting on build...\". Otherwise set \"silent\": false and summarize it."
        } else {
            "ALWAYS set \"silent\": false and clearly state what decision/approval is needed or what failed."
        };
        let prompt = format!(
            "[Proactive Plexa update · time={} · event={}]\n\
             Session: #{} | project={} ({}) | title={}\n\
             Raw agent output / prompt:\n\"\"\"\n{}\n\"\"\"\n\n\
             Return ONE JSON object: {{\"reply\": \"1 to 2 short plain-English spoken sentences under 35 words leading with project and session number\", \"silent\": false, \"needs_go_ahead\": false}}. \
             Set \"needs_go_ahead\": true whenever the agent is waiting on Ryan's approval, go-ahead, confirmation, choice, or input before continuing. \
             NEVER read raw output, paths, code, or Markdown verbatim. Do NOT run any tools. {}",
            Local::now().format("%Y-%m-%d %H:%M:%S"),
            kind_label,
            update.session_number,
            update.project_name,
            update.project,
            update.title,
            if detail.is_empty() {
                "(no text provided)"
            } else {
                &detail
            },
            silence_rule,
        );
        let mut on_delta = |_: &str| {};
        let mut on_tool = |_: &str| {};
        let turn = self.voice_backend.run_turn(
            &prompt,
            cancel,
            StreamCallbacks {
                on_delta: &mut on_delta,
                on_tool: &mut on_tool,
            },
        )?;
        let parsed = parse_proactive_summary(&turn.response);
        let needs_go_ahead = update.kind == PlexaEventKind::NeedsYou
            || parsed.needs_go_ahead
            || looks_like_waiting_for_approval(&parsed.reply)
            || looks_like_waiting_for_approval(&detail);
        if allow_silent
            && !needs_go_ahead
            && (parsed.silent
                || parsed.reply.is_empty()
                || parsed.reply.eq_ignore_ascii_case("silent"))
        {
            return Ok((None, false));
        }
        if parsed.reply.is_empty() || parsed.reply.eq_ignore_ascii_case("silent") {
            let fallback = match update.kind {
                PlexaEventKind::NeedsYou => format!(
                    "Heads up, {} session {} needs your input{}.",
                    update.project_name,
                    update.session_number,
                    if detail.is_empty() {
                        String::new()
                    } else {
                        format!(": {}", first_line_short(&detail, 120))
                    }
                ),
                PlexaEventKind::Ended => format!(
                    "Heads up, {} session {} stopped unexpectedly.",
                    update.project_name, update.session_number
                ),
                PlexaEventKind::Finished => return Ok((None, false)),
            };
            return Ok((Some(fallback), needs_go_ahead));
        }
        Ok((Some(parsed.reply), needs_go_ahead))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedVoiceResponse {
    pub reply: String,
    pub exchange_complete: bool,
    pub tasks: Vec<QueuedTaskSpec>,
    pub resolve_unresolved: Vec<u32>,
    pub dismiss_unresolved: Vec<u32>,
    pub dismiss_all_unresolved: bool,
}

#[derive(Deserialize)]
struct RawVoiceJson {
    #[serde(default)]
    reply: String,
    #[serde(default = "default_true")]
    exchange_complete: bool,
    #[serde(default)]
    tasks: Vec<QueuedTaskSpec>,
    #[serde(default)]
    resolve_unresolved: Vec<u32>,
    #[serde(default)]
    dismiss_unresolved: Vec<u32>,
    #[serde(default)]
    dismiss_all_unresolved: bool,
}

fn default_true() -> bool {
    true
}

/// Parses the Voice Agent's JSON response cleanly, tolerating markdown code
/// fences or surrounding prose and falling back to plain spoken text if the
/// model ever replies without JSON.
pub fn parse_voice_response(raw: &str) -> ParsedVoiceResponse {
    let trimmed = raw.trim();
    if let Some(json_str) = extract_json_object(trimmed)
        && let Ok(parsed) = serde_json::from_str::<RawVoiceJson>(json_str)
    {
        return ParsedVoiceResponse {
            reply: parsed.reply.trim().to_owned(),
            exchange_complete: parsed.exchange_complete,
            tasks: parsed.tasks,
            resolve_unresolved: parsed.resolve_unresolved,
            dismiss_unresolved: parsed.dismiss_unresolved,
            dismiss_all_unresolved: parsed.dismiss_all_unresolved,
        };
    }
    ParsedVoiceResponse {
        reply: trimmed.to_owned(),
        exchange_complete: !trimmed.ends_with('?'),
        tasks: Vec::new(),
        resolve_unresolved: Vec::new(),
        dismiss_unresolved: Vec::new(),
        dismiss_all_unresolved: false,
    }
}

struct ParsedProactiveSummary {
    reply: String,
    silent: bool,
    needs_go_ahead: bool,
}

#[derive(Deserialize)]
struct RawProactiveJson {
    #[serde(default)]
    reply: String,
    #[serde(default)]
    silent: bool,
    #[serde(default)]
    needs_go_ahead: bool,
}

fn parse_proactive_summary(raw: &str) -> ParsedProactiveSummary {
    let trimmed = raw.trim();
    if let Some(json_str) = extract_json_object(trimmed)
        && let Ok(parsed) = serde_json::from_str::<RawProactiveJson>(json_str)
    {
        return ParsedProactiveSummary {
            reply: parsed.reply.trim().to_owned(),
            silent: parsed.silent,
            needs_go_ahead: parsed.needs_go_ahead,
        };
    }
    ParsedProactiveSummary {
        reply: trimmed.to_owned(),
        silent: trimmed.eq_ignore_ascii_case("silent"),
        needs_go_ahead: looks_like_waiting_for_approval(trimmed),
    }
}

fn extract_json_object(text: &str) -> Option<&str> {
    let stripped = text
        .strip_prefix("```json")
        .or_else(|| text.strip_prefix("```JSON"))
        .or_else(|| text.strip_prefix("```"))
        .map(str::trim_start)
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(text);
    let start = stripped.find('{')?;
    let end = stripped.rfind('}')?;
    (end > start).then_some(&stripped[start..=end])
}

#[allow(clippy::too_many_arguments)]
fn build_voice_turn_prompt(
    transcript: &str,
    note_id: &str,
    vault_root: &Path,
    queue_summary: &str,
    recent_log: &str,
    unresolved_section: &str,
    sessions: Option<&[PlexaSession]>,
    plexa_err: Option<&str>,
    plexa_enabled: bool,
    stale_hours: u64,
    dry_run: bool,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "[Voice turn · time={} · note_id={} · vault={}]\n",
        Local::now().format("%Y-%m-%d %H:%M:%S"),
        note_id,
        vault_root.display(),
    ));
    if dry_run {
        out.push_str("MODE: DRY-RUN (Action Jimmy will preview actions without making changes).\n");
    }
    if !plexa_enabled {
        out.push_str("MODE: STANDALONE VOICE ASSISTANT (no Plexa; answer directly or delegate tool tasks to Action Jimmy).\n");
    }
    out.push_str(queue_summary);
    out.push_str(unresolved_section);
    out.push_str(recent_log);
    if plexa_enabled {
        match sessions {
            Some(sessions) => {
                let waiting: Vec<String> = sessions
                    .iter()
                    .filter(|s| s.is_routable() && s.needs_attention())
                    .map(|s| {
                        format!(
                            "#{} {} ({})",
                            s.number,
                            s.display_title(),
                            s.project_name()
                        )
                    })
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
                    "NOTE: Plexa CLI is currently unreachable ({}). Tell Ryan Plexa is unreachable and his note is saved locally.\n",
                    plexa_err.unwrap_or("offline")
                ));
            }
        }
    }
    out.push_str(if plexa_enabled {
        "\nRyan just said:\n\"\"\"\n"
    } else {
        "\nUser just said:\n\"\"\"\n"
    });
    out.push_str(transcript);
    out.push_str("\n\"\"\"\n\nRemember: DO NOT run any tools. Reply with ONE valid JSON object (`reply`, `exchange_complete`, `tasks`).\n");
    out
}

#[allow(clippy::too_many_arguments)]
fn build_action_task_prompt(
    task: &ActionTask,
    vault_root: &Path,
    sessions: Option<&[PlexaSession]>,
    plexa_err: Option<&str>,
    plexa_bin: &str,
    plexa_enabled: bool,
    stale_hours: u64,
    dry_run: bool,
) -> String {
    let mut out = String::new();
    if plexa_enabled {
        out.push_str(&format!(
            "[Queued Action Task · time={} · task_id={} · note_id={} · action={} · report_back={} · vault={} · plexa_bin={}]\n",
            Local::now().format("%Y-%m-%d %H:%M:%S"),
            task.id,
            task.note_id,
            task.action,
            task.report_back,
            vault_root.display(),
            plexa_bin,
        ));
    } else {
        out.push_str(&format!(
            "[Queued Action Task · time={} · task_id={} · note_id={} · action={} · report_back={} · vault={}]\n",
            Local::now().format("%Y-%m-%d %H:%M:%S"),
            task.id,
            task.note_id,
            task.action,
            task.report_back,
            vault_root.display(),
        ));
    }
    if let Some(sess) = task.target_session {
        out.push_str(&format!("Target session hint: #{sess}\n"));
    }
    if let Some(proj) = &task.project {
        out.push_str(&format!("Target project hint: {proj}\n"));
    }
    if dry_run {
        out.push_str(
            "MODE: DRY-RUN. Read-only inspection is allowed, but DO NOT make mutations. Briefly report what you WOULD do.\n",
        );
    }
    if plexa_enabled {
        match sessions {
            Some(sessions) => {
                out.push_str(&format_operator_sessions(sessions, stale_hours));
            }
            None => {
                out.push_str(&format!(
                    "NOTE: Plexa CLI is currently unreachable ({}). Prefix your reply with `FAILED: `.\n",
                    plexa_err.unwrap_or("offline")
                ));
            }
        }
    }
    out.push_str("\nInstruction from Person-Facing Jimmy:\n\"\"\"\n");
    out.push_str(&task.instruction);
    out.push_str("\n\"\"\"\n\nOriginal raw voice note:\n\"\"\"\n");
    out.push_str(&task.raw_transcript);
    out.push_str("\n\"\"\"\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::BackendTurn;
    use std::time::Duration;

    #[derive(Clone)]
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

    struct ScriptedBackend {
        replies: Mutex<VecDeque<(String, Vec<String>)>>,
        seen_prompts: Arc<Mutex<Vec<String>>>,
        delay: Duration,
    }

    impl OperatorBackend for ScriptedBackend {
        fn model_name(&self) -> &str {
            "scripted-test"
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
            _: StreamCallbacks<'_>,
        ) -> Result<BackendTurn> {
            self.seen_prompts.lock().unwrap().push(prompt.to_owned());
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            let (response, actions) = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| ("Done.".into(), Vec::new()));
            Ok(BackendTurn {
                response,
                actions,
                conversation_id: Some("conv-test".into()),
            })
        }
    }

    #[test]
    fn parses_voice_json_with_fences_and_falls_back_on_plain_text() {
        let fenced = "```json\n{\"reply\": \"Queuing that for session 80.\", \"exchange_complete\": true, \"tasks\": [{\"action\": \"send\", \"target_session\": 80, \"project\": \"jimmy\", \"instruction\": \"Split into two agents\", \"report_back\": false}]}\n```";
        let parsed = parse_voice_response(fenced);
        assert_eq!(parsed.reply, "Queuing that for session 80.");
        assert!(parsed.exchange_complete);
        assert_eq!(parsed.tasks.len(), 1);
        assert_eq!(parsed.tasks[0].target_session, Some(80));
        assert!(!parsed.tasks[0].report_back);

        let plain = "Which Oathproof session did you mean?";
        let fallback = parse_voice_response(plain);
        assert_eq!(fallback.reply, plain);
        assert!(!fallback.exchange_complete);
        assert!(fallback.tasks.is_empty());
    }

    #[test]
    fn voice_agent_hands_off_multiple_tasks_and_action_worker_executes_sequentially() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let action_log = ActionLog::for_vault(vault.root());
        let plexa = StaticPlexa(vec![]);

        let voice_prompts = Arc::new(Mutex::new(Vec::new()));
        let voice_backend = ScriptedBackend {
            replies: Mutex::new(
                vec![(
                    r#"{"reply":"Queuing both tasks now.","exchange_complete":true,"tasks":[{"action":"send","target_session":80,"project":"jimmy","instruction":"Split Jimmy into two agents","report_back":false},{"action":"inspect","target_session":83,"project":"oathproof","instruction":"Check monster test","report_back":true}]}"#
                        .into(),
                    vec![],
                )]
                .into(),
            ),
            seen_prompts: voice_prompts,
            delay: Duration::ZERO,
        };

        let action_prompts = Arc::new(Mutex::new(Vec::new()));
        let action_backend = ScriptedBackend {
            replies: Mutex::new(
                vec![
                    (
                        "Sent the two-agent split to Jimmy session 80.".into(),
                        vec!["run_command: plexa send 80 - <<'EOF'".into()],
                    ),
                    (
                        "Oathproof session 83 finished generating the Tithe-Hulk test monster."
                            .into(),
                        vec!["run_command: plexa screen 83 --lines 30".into()],
                    ),
                ]
                .into(),
            ),
            seen_prompts: action_prompts.clone(),
            delay: Duration::from_millis(15),
        };

        let (res_tx, res_rx) = mpsc::channel();
        let worker = ActionWorkerHandle::spawn(
            vault.clone(),
            action_log.clone(),
            plexa.clone(),
            action_backend,
            OperatorConfig::default(),
            move |res| {
                let _ = res_tx.send(res);
            },
        );
        let mut dual = DualAgentOperator::new(
            vault,
            plexa,
            voice_backend,
            worker,
            OperatorConfig::default(),
        );

        // Voice turn returns immediately with 2 tasks enqueued.
        let cancel = AtomicBool::new(false);
        let outcome = dual
            .handle_utterance(
                None,
                "Tell session 80 to split Jimmy and check session 83 for the monster",
                &cancel,
            )
            .unwrap();
        assert_eq!(outcome.spoken_reply, "Queuing both tasks now.");
        assert_eq!(outcome.queued_tasks.len(), 2);
        // Because task #2 has report_back=true, exchange stays open until answer returns.
        assert!(!outcome.exchange_complete);

        // Action worker executes task 1 then task 2 strictly sequentially (FIFO).
        let r1 = res_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let r2 = res_rx.recv_timeout(Duration::from_secs(3)).unwrap();

        assert_eq!(r1.task.target_session, Some(80));
        assert_eq!(r1.status, ActionStatus::Sent);
        assert!(!r1.should_speak, "successful fire-and-forget send stays quiet");
        assert_eq!(r1.touched_sessions, vec![80]);

        assert_eq!(r2.task.target_session, Some(83));
        assert_eq!(r2.status, ActionStatus::Answered);
        assert!(r2.should_speak, "inspection report_back must speak aloud");

        // Both results are recorded cleanly in the persistent ActionLog.
        let sent = action_log.list(Some(ActionStatus::Sent), None, 10).unwrap();
        let answered = action_log
            .list(Some(ActionStatus::Answered), None, 10)
            .unwrap();
        assert_eq!(sent.len(), 1);
        assert_eq!(answered.len(), 1);
        assert_eq!(action_prompts.lock().unwrap().len(), 2);
    }

    #[test]
    fn action_worker_alerts_user_on_failed_and_ambiguous_tasks() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let action_log = ActionLog::for_vault(vault.root());
        let plexa = StaticPlexa(vec![]);

        let n1 = vault.save_new(None, "send to closed session 99").unwrap();
        let n2 = vault.save_new(None, "send weapon matrix to oathproof").unwrap();

        let action_backend = ScriptedBackend {
            replies: Mutex::new(
                vec![
                    ("FAILED: Session 99 is already closed.".into(), vec![]),
                    (
                        "NEEDS_USER: Should I send that to Oathproof session 82 or 76?".into(),
                        vec![],
                    ),
                ]
                .into(),
            ),
            seen_prompts: Arc::new(Mutex::new(Vec::new())),
            delay: Duration::ZERO,
        };
        let (tx, rx) = mpsc::channel();
        let worker = ActionWorkerHandle::spawn(
            vault.clone(),
            action_log.clone(),
            plexa,
            action_backend,
            OperatorConfig::default(),
            move |res| {
                let _ = tx.send(res);
            },
        );
        worker.enqueue(ActionTask {
            id: n1.id.clone(),
            note_id: n1.id.clone(),
            action: "send".into(),
            target_session: Some(99),
            project: None,
            instruction: "Send update to 99".into(),
            raw_transcript: "send to closed session 99".into(),
            report_back: false,
        });
        worker.enqueue(ActionTask {
            id: n2.id.clone(),
            note_id: n2.id.clone(),
            action: "send".into(),
            target_session: None,
            project: Some("oathproof".into()),
            instruction: "Send weapon matrix".into(),
            raw_transcript: "send weapon matrix to oathproof".into(),
            report_back: false,
        });

        let r1 = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(r1.failed);
        assert!(r1.should_speak, "failed fire-and-forget task must alert Ryan");
        assert_eq!(r1.status, ActionStatus::Failed);
        assert_eq!(r1.summary, "Session 99 is already closed.");
        assert_eq!(vault.get(&n1.id).unwrap().status, NoteStatus::Error);

        let r2 = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(r2.needs_user);
        assert!(r2.should_speak, "ambiguous task must ask Ryan");
        assert_eq!(vault.get(&n2.id).unwrap().status, NoteStatus::Ambiguous);
    }

    #[test]
    fn standalone_assistant_mode_runs_without_plexa_and_delegates_tasks() {
        struct PanicPlexa;
        impl PlexaClient for PanicPlexa {
            fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
                panic!("Plexa must never be queried in Standalone mode");
            }
            fn last_message(&self, _: u32, _: Option<&str>) -> Result<Option<String>> {
                panic!("Plexa must never be queried in Standalone mode");
            }
            fn send_message(&self, _: u32, _: Option<&str>, _: &str) -> Result<()> {
                panic!("Plexa must never be queried in Standalone mode");
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let action_log = ActionLog::for_vault(vault.root());

        let voice_prompts = Arc::new(Mutex::new(Vec::new()));
        let voice_backend = ScriptedBackend {
            replies: Mutex::new(
                vec![(
                    r#"{"reply":"On it, checking your git status in the background.","exchange_complete":true,"tasks":[{"action":"run","target_session":null,"project":null,"instruction":"Check git status in the current workspace","report_back":true}]}"#.into(),
                    vec![],
                )]
                .into(),
            ),
            seen_prompts: voice_prompts.clone(),
            delay: Duration::ZERO,
        };
        let action_prompts = Arc::new(Mutex::new(Vec::new()));
        let action_backend = ScriptedBackend {
            replies: Mutex::new(
                vec![(
                    "Your repo is clean on main with zero uncommitted changes.".into(),
                    vec!["Bash: git status".into()],
                )]
                .into(),
            ),
            seen_prompts: action_prompts.clone(),
            delay: Duration::ZERO,
        };

        let cfg = OperatorConfig {
            plexa_enabled: false,
            model: "sonnet".into(),
            ..OperatorConfig::default()
        };
        let (tx, rx) = mpsc::channel();
        let worker = ActionWorkerHandle::spawn(
            vault.clone(),
            action_log,
            PanicPlexa,
            action_backend,
            cfg.clone(),
            move |res| {
                let _ = tx.send(res);
            },
        );
        let mut op = DualAgentOperator::new(vault, PanicPlexa, voice_backend, worker, cfg);
        let (sessions_count, hotwords) = op.refresh_hotwords().unwrap();
        assert_eq!(sessions_count, 0);
        assert!(hotwords.iter().any(|h| h.eq_ignore_ascii_case("hey jimmy")));

        let cancel = AtomicBool::new(false);
        let out = op
            .handle_utterance(None, "Check my git status", &cancel)
            .unwrap();
        assert_eq!(out.queued_tasks.len(), 1);
        assert!(voice_prompts.lock().unwrap()[0].contains("STANDALONE VOICE ASSISTANT"));

        let res = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(!res.failed);
        assert!(res.should_speak);
        assert!(res.summary.contains("clean on main"));
        assert!(!action_prompts.lock().unwrap()[0].contains("plexa_bin="));
    }
}
