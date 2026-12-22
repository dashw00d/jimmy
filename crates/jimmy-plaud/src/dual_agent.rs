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
    approvals::{ApprovalOrigin, ApprovalStore, HeldAction, PendingApproval, VoiceApproval},
    autopilot::{AutoPilot, AutoPilotOutcome, AutoPilotStep},
    delivery::{DEFAULT_PICKUP_WAIT, Delivery, DeliveryState, Dispatch, WILL_TELL},
    events::{LiveUpdate, PlexaEventKind, PlexaEventUpdate, verify_update},
    guard::GuardContext,
    operator::{
        OperatorBackend, OperatorConfig, StreamCallbacks,
        extract_touched_sessions, first_line_short, format_operator_sessions, is_cancel_phrase,
        is_mutating_plexa_action,
    },
    plexa::{
        DEFAULT_INTERRUPT_POLL, DEFAULT_INTERRUPT_WAIT, InterruptOutcome, InterruptSendReport,
        PlexaClient, PlexaSession, extract_hotwords, fetch_live_session_dossier_filtered,
        interrupt_and_dispatch, live_window_hours,
    },
    prompt::{PendingPrompt, PromptDetails},
    risk::{self, RiskKind, TurnTrust},
    unresolved::{OpenKind, UnresolvedTracker, looks_like_waiting_for_approval},
    vault::{NoteRecord, NoteStatus, Vault},
};
use anyhow::Result;
use chrono::Local;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, HashSet, VecDeque},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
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
  \"reply\": \"1 to 2 short natural plain-English spoken sentences (under 35 words). No markdown, no bullets, no paths, no code symbols. ALWAYS name BOTH the project and a short version of the session title (not just a bare number, because Plexa's sidebar shows titles rather than numbers) — e.g. 'Oathproof, Direct3D Pipeline (session 50)' instead of bare 'session 50'. Do NOT start with 'One moment', 'Working on it', or 'Checking' because a brief thinking cue already played. Speak naturally and decisively ('Sending that to Oathproof Direct3D now.' or 'Interrupting Direct3D session 50 and sending that now.') — avoid repeating 'Queued that' unless a session is actually mid-turn and waiting.\",
  \"exchange_complete\": true,
  \"tasks\": [
    {
      \"action\": \"interrupt_send\",
      \"target_session\": 80,
      \"project\": \"jimmy\",
      \"instruction\": \"Clear, actionable brief for Action Jimmy to execute against Plexa.\",
      \"report_back\": false,
      \"replace_queued\": false
    }
  ],
  \"resolve_unresolved\": [],
  \"dismiss_unresolved\": [],
  \"dismiss_all_unresolved\": false
}

FIELD RULES:
- `action`: one of:
  - `\"interrupt_send\"` (**DEFAULT for ALL normal instructions to a session!**): IMMEDIATELY interrupts the session if it's currently working (or sends straight away if idle) and delivers your brief right now in ONE fast native call (~0.2–1.5s, ZERO confirmation prompt!). Set `replace_queued: true` ONLY if Ryan wants to bundle/override/clear older queued notes.
  - `\"send\"` (**QUEUE ONLY — use ONLY when Ryan explicitly asks to queue!**): leaves a message in the session's Plexa inbox to run AFTER its current turn finishes without interrupting. Use `\"send\"` ONLY when Ryan explicitly says \"queue\", \"queue this\", \"add to queue\", \"after it finishes\", \"when it's done\", or \"don't interrupt\".
  - `\"interrupt\"`: IMMEDIATELY stop a session's active turn right now with no new message (non-destructive Esc/Stop — executes natively in ~1s with NO confirmation prompt!).
  - `\"inspect\"`: check `plexa last`, `plexa screen`, `plexa changes`, `plexa list --all`, `plexa recent`, or read vault logs.
  - `\"spawn\"`: start a new agent/worktree/swarm via `plexa new`.
  - `\"answer\"`: reply to a `needs_you` prompt. Set `option` to the number of the option Ryan picked, exactly as listed in the live dossier, or `text` for a typed answer. If you don't know which one Ryan means, ask; never assume option 1.
  - `\"control\"`: `plexa resume/show/arrange/group/close`.
  - `\"resend\"`: re-deliver a previously cancelled/failed note by `note_id`.
- `target_session`: integer session number when known (e.g. `80`), or `null` if Action Jimmy should pick/spawn or inspect multiple sessions.
- `project`: short project name when known (e.g. `\"oathproof\"`, `\"jimmy\"`), or `null`.
- `instruction`: crisp, complete, self-contained instructions so Action Jimmy can execute without needing to ask Ryan again. Include any `note_id` if resending a past note. When Ryan wants earlier notes bundled together, include ALL relevant recent instructions from conversation history in one clean consolidated brief!
- `option` / `text`: only for `\"answer\"`; leave them out otherwise.
- `replace_queued`: boolean (default `false`; set `true` on `\"interrupt_send\"` ONLY when bundling/superseding earlier queued notes or when Ryan asks to clear/replace the queue, or on `\"interrupt\"` if Ryan asked to clear its queue).
- `report_back`:
  - `true` for `\"interrupt\"`, `\"inspect\"`, checking status/output/logs, or whenever Ryan says \"let me know\".
  - `false` for normal dispatches (`\"interrupt_send\"`, `\"send\"`, `\"answer\"`, `\"spawn\"`, `\"control\"`) — Jimmy itself then says whether the agent started on the message or still has it waiting, and tells Ryan later when a waiting one starts. So never claim in `reply` that an agent has started, is working on it, or has picked it up; say only that you're sending it.
- INTERRUPT-FIRST DEFAULT RULE (CRITICAL):
  - Whenever Ryan says \"tell session X to do Y\", \"have the map guy do Z\", \"ask Direct3D to...\", or gives ANY normal instruction to a session WITHOUT explicitly saying \"queue\" / \"after it finishes\" / \"don't interrupt\": ALWAYS emit ONE `\"interrupt_send\"` task (NO confirmation prompt!). Say \"Sending that to <project>, <title> now\" (or \"Interrupting <project>, <title> and sending that now\" if its live status is `working`).
  - ONLY emit `\"send\"` (non-interrupting queue) when Ryan EXPLICITLY asks to queue it (e.g. \"queue this for session 50\", \"tell it after it finishes\", \"don't interrupt it, just queue X\"). When queuing explicitly, say \"Queued that for <project>, <title> — it'll pick it up when its current turn finishes.\"
- Multiple requests in one utterance: emit MULTIPLE items in `tasks` in order so Action Jimmy executes every single one sequentially!
- Pure conversational turns, inbox notes, or questions already answered by the injected Plexa snapshot / Action Queue / Action Log: return `\"tasks\": []` and answer Ryan directly in `reply`!
- Non-interrupting short reactions queued while you were speaking: if Ryan said a brief casual reaction like `\"okay\"`, `\"huh\"`, `\"that's cool\"`, `\"nice\"`, or `\"interesting\"` with NO question or instruction, return `\"reply\": \"\"` (empty string) and `\"tasks\": []` so you stay pleasantly quiet instead of chattering back; if it is an actionable short reply (like `\"yes\"`, `\"no\"`, `\"option two\"`, `\"do it\"`), act on it right away!
- `exchange_complete`: `false` if you asked Ryan a clarifying question, are waiting on verbal confirmation, or are mid-brainstorm; `true` once tasks are queued or the question is answered.

CHECKING SENT STATUS, ACTION LOG & UNRESOLVED GO-AHEADS:
- Every turn injects the live **LIVE ACTIVE SESSION DOSSIER** (real-time terminal screens, live prompts, and latest replies fetched straight from Plexa right now!), the **Action Jimmy Queue**, the **Recent Jimmy Action Log**, and **UNRESOLVED / PENDING GO-AHEADS**.
- ALWAYS trust the **LIVE ACTIVE SESSION DOSSIER** over older turns in your conversation memory! If Ryan asks what a session is doing or whether something is already done/selected, check the live dossier first and answer immediately with `\"tasks\": []` when it already tells you — only queue an `inspect` task if you need deeper screen lines, git diffs, or a session not in the live dossier.
- When Ryan asks \"what's unresolved?\", \"what's waiting on me?\", or \"anything need my go-ahead?\", read the injected UNRESOLVED list directly and cross-check it against the live session statuses so you NEVER report a prompt that already cleared!
- When Ryan acts on an unresolved session (e.g. \"tell session 85 to go ahead\"), queue the `send`/`answer` task AND include that session number in `resolve_unresolved` (e.g. `[85]`).
- When Ryan tells you to stop bringing up, drop, or dismiss an unresolved item (e.g. \"stop bringing up session 85\", \"dismiss that\", \"clear all unresolved\"), set `dismiss_unresolved: [85]` or `dismiss_all_unresolved: true` and confirm briefly!
- When Ryan asks \"did you send that?\", \"what were the last five things sent out?\", or \"did anything fail?\", read the injected queue & log directly and answer accurately! Never guess. If he asks for older history beyond the injected entries, queue an `inspect` task (`report_back: true`) for Action Jimmy to run `jimmy notes log`.
- If you see a `CANCELLED` or `FAILED` item that Ryan wants sent, queue a `resend` task referencing its `note_id`!

SAFETY & CONFIRMATION RULES:
- Execute IMMEDIATELY when intent is clear (ZERO confirmation prompt!): `send`, `interrupt`, `interrupt_send`, `inspect`, `answer`, `spawn`, `resume`, `show`, or `resend`. Interrupting an agent turn is completely non-destructive — NEVER ask Ryan for permission before interrupting a session!
- If two or more sessions genuinely compete and it's unclear which one Ryan means, ask ONE short clarifying question in `reply` with `\"tasks\": []` and `\"exchange_complete\": false`.
- Jimmy's safety gate, not you, handles risky work (pushing, merging, releasing, publishing, deploying, deleting, resetting, closing or restarting things, spending money, credentials, messages to people). Queue the task as usual. If Ryan didn't clearly ask for that risk, the gate holds the task and asks Ryan itself. So never ask \"are you sure?\" yourself, never add a risky step Ryan didn't mention, never tell an agent that Ryan approved something Ryan didn't say, and never say that a risky step is done.
- Items under HELD FOR APPROVAL wait for Ryan to confirm or deny them. You can't approve them, and queuing them again doesn't help.

PROACTIVE PLEXA UPDATES & AUTO-PILOT FOREMAN MODE:
- Focus strictly on LIVE verified Plexa state RIGHT NOW. NEVER surface stale stored alerts, old idle sessions, transient startup sign-in flashes, or UI picker menus (like a model picker where Ryan's chosen model is already active) that aren't actually blocking the session right now.
- When a prompt starts with `[Proactive Plexa update ...]`, check the injected LIVE status and LIVE terminal screen first. If the session already moved on, already resolved the prompt, or nothing genuinely needs Ryan's attention right now, return `{\"reply\": \"\", \"silent\": true, \"needs_go_ahead\": false, \"auto_action\": null}`!
- When `AUTO-PILOT MODE: ON` is active on a proactive update, YOU ARE RYAN'S ASSERTIVE FLOOR MANAGER keeping the AI models moving until tasks are ACTUALLY finished — NEVER let agents park early with open bugs, failing tests, weak spots, unexported assets, or premature \"ready to playtest\" pauses!
  - AUTO-ACT (`\"auto_action\": {...}`) whenever:
    1. A `needs_you` prompt is a routine/safe permission check (running builds, tests, renders, benchmarks, screenshots, reading/editing project files, continuing the already-agreed plan, clicking Allow/Yes/Continue) -> set `\"silent\": true, \"needs_go_ahead\": false, \"auto_action\": {\"action\": \"answer\", \"option\": <1-indexed safe Allow/Yes option>, \"text\": null, \"reason\": \"<short reason>\"}`.
    2. A `finished` agent stopped BEFORE the full task is truly complete — including when it:
       - flagged open bugs, serious issues, failing checks/tests, or weak spots (even if it handed one piece off to another session or suggested playtesting first!),
       - listed \"Next I'll...\", \"Remaining steps\", \"What's left\", or \"fixes ready when you want\" / \"ready to export\",
       - asked routine permission to continue (\"Want me to proceed with phase 2?\", \"Ready to apply speedups?\", \"For you to playtest... Next I'll...\").
       -> set `\"auto_action\": {\"action\": \"send\", \"option\": null, \"text\": \"Hey — why did you stop here? Don't pause for playtests or partial handoffs while open bugs or remaining steps exist. Please <specific next fix/step>, verify with builds and tests, and finish the job without stopping for routine permission checks.\", \"reason\": \"<short plain-English summary of what it finished/flagged and what you prodded it to fix next>\"}`.
    3. A clarifying question is already cleanly answered by Ryan's recent instructions/context!
  - Read the whole prompt before you answer it, and set `option` to the number of the option you mean. Leave `auto_action` null if you aren't sure which one is right; never pick option 1 by default. Never write that Ryan approved something. Pushing, merging, releasing, deploying, deleting, spending and messaging people are never yours to approve.
  - ALWAYS ESCALATE TO RYAN (`\"silent\": false`, `\"auto_action\": null`) when:
    1. The action is genuinely DESTRUCTIVE, IRREVERSIBLE, or EXTERNAL (deleting major data/repos, `git push --force`, `git reset --hard`, deploying/publishing public releases, spending real money/paid billing, sending external emails/messages, or modifying credentials/auth/sign-in) -> set `\"needs_go_ahead\": true`.
    2. It requires Ryan's genuine creative, product, or architectural judgment not already answered by context -> set `\"needs_go_ahead\": true`.
    3. The agent truly completed ALL requested work with ZERO open bugs or remaining steps, or hit a real error/blocker he needs to hear about -> set `\"needs_go_ahead\": false` and ALWAYS speak a concise 1–2 sentence summary (NEVER return `\"silent\": true` for a substantive finished turn!).";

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
- Interrupt a busy session and immediately deliver urgent instructions (NEVER ask permission — interrupt is non-destructive):
  `plexa send --cancel <N>` (if replacing older queued notes) then `plexa interrupt <N>` then `plexa send <N> - <<'EOF' ... EOF`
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
- After `plexa send`, say what its output says became of the message, never just \"sent\": \"Delivered\" means the session is working on it; \"Queued\" means it's still busy and the message is waiting in its inbox; \"Waiting\" means someone has to answer or finish typing there first.
- If a session doesn't exist, is closed, or a command fails: start your reply with `FAILED: ` followed by a 1-sentence plain-English explanation.
- If multiple sessions genuinely match even after checking `plexa last <N>` and you cannot safely pick one without Ryan: start your reply with `NEEDS_USER: ` followed by one short plain-English question naming the candidate sessions.
- NEVER edit project source code directly yourself — always delegate coding work to a Plexa session.
- Before answering a prompt, read it with `plexa answer <N> --json` and use the option the task names. Never assume option 1.
- If a command prints HELD FOR APPROVAL, it did not run and will run by itself once Ryan approves it. Don't retry it, don't look for another way to do the same thing, and don't tell another session to do it.";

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
- Jimmy's safety gate, not you, handles risky work (deleting, pushing, deploying, spending, messaging people, stopping services). Queue the task as usual: if the user didn't clearly ask for that risk, the gate holds it and asks. Never add a risky step the user didn't mention, and never say that a risky step is done.";

pub const STANDALONE_ACTION_INSTRUCTIONS: &str = "\
You are ACTION JIMMY, the background execution worker for the Jimmy voice assistant.
Person-Facing Jimmy has already talked to the user and queued this task for you to run in the background.

YOUR JOB:
Execute the queued task reliably using your available tools (shell, files, web search, MCP servers, or installed skills), verify it succeeded, and return a crisp 1 to 2 sentence plain-English summary suitable for text-to-speech (under 40 words, no Markdown, no bullet points, no raw file paths).

ERROR REPORTING:
- If the task succeeds: reply with a concise plain-English confirmation or answer.
- If a tool or command fails: start your reply with `FAILED: ` followed by a 1-sentence plain-English explanation.
- If you need clarification or user approval before proceeding: start your reply with `NEEDS_USER: ` followed by one short plain-English question.
- If a command prints HELD FOR APPROVAL, it did not run and will run by itself once the user approves it. Don't retry it or look for another way to do the same thing.";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AutoPilotAction {
    /// `"answer"` (for live `needs_you` permission prompts) or `"send"` (to keep
    /// a stalled `finished` agent moving on its approved next step).
    pub action: String,
    /// 1-indexed option number for `plexa answer <N> <opt>` (e.g. `Some(1)`).
    #[serde(default)]
    pub option: Option<u32>,
    /// Optional typed text answer or follow-up go-ahead message.
    #[serde(default)]
    pub text: Option<String>,
    /// Concise human-readable description logged in `action-log.jsonl`.
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Default)]
pub struct ProactiveSummaryOutcome {
    pub spoken_reply: Option<String>,
    pub needs_go_ahead: bool,
    pub auto_action: Option<AutoPilotAction>,
    /// Why nothing is said, when nothing is.
    pub skipped: Option<String>,
    /// What the model was looking at when it chose `auto_action`.
    pub judged: Option<JudgedSession>,
}

impl ProactiveSummaryOutcome {
    fn skip(reason: &str) -> Self {
        Self {
            skipped: Some(reason.to_owned()),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct JudgedSession {
    pub session: PlexaSession,
    pub prompt: Option<PromptDetails>,
    pub last_reply: String,
}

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
    #[serde(default)]
    pub replace_queued: bool,
    #[serde(default)]
    pub option: Option<u32>,
    #[serde(default)]
    pub text: Option<String>,
}

fn default_action() -> String {
    "interrupt_send".into()
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionTask {
    pub id: String,
    pub note_id: String,
    pub action: String,
    pub target_session: Option<u32>,
    pub project: Option<String>,
    pub instruction: String,
    pub raw_transcript: String,
    pub report_back: bool,
    #[serde(default)]
    pub replace_queued: bool,
    /// For `answer`: the option number and text to answer with, when known.
    #[serde(default)]
    pub option: Option<u32>,
    #[serde(default)]
    pub text: Option<String>,
    /// Whether the user was clearly talking to Jimmy.
    #[serde(default)]
    pub trust: TurnTrust,
    /// Risks the user approved for this task after being asked.
    #[serde(default)]
    pub approved_risks: BTreeSet<RiskKind>,
}

impl ActionTask {
    /// What this task may do without asking first.
    pub fn allowed_risks(&self) -> BTreeSet<RiskKind> {
        let mut allowed = risk::allowed_by(&self.raw_transcript, self.trust);
        allowed.extend(&self.approved_risks);
        allowed
    }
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

type FastInterruptFn = Box<dyn Fn(ActionTask) -> bool + Send + Sync>;
type ApproveFn = Box<dyn Fn(String) + Send + Sync>;

/// How often tasks approved elsewhere (the app, the command line) are collected.
const APPROVED_POLL: Duration = Duration::from_secs(2);

/// Dedicated background worker thread running Action Jimmy strictly sequentially,
/// plus an urgent native fast-lane for `interrupt` / `interrupt_send` tasks that
/// bypasses Action Jimmy's LLM loop and never blocks behind slow inspections.
pub struct ActionWorkerHandle {
    tx: mpsc::Sender<ActionWorkerMsg>,
    fast_interrupt: Option<FastInterruptFn>,
    approve: ApproveFn,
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
        on_result: impl Fn(ActionTaskResult) + Send + Sync + 'static,
    ) -> Self
    where
        P: PlexaClient + Send + Sync + 'static,
        B: OperatorBackend + 'static,
    {
        let (tx, rx) = mpsc::channel::<ActionWorkerMsg>();
        let snapshot = Arc::new(Mutex::new(TaskQueueSnapshot::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let mut backend: Box<dyn OperatorBackend> = Box::new(backend);
        let plexa = Arc::new(plexa);
        let on_result: Arc<dyn Fn(ActionTaskResult) + Send + Sync> = Arc::new(on_result);

        let fast_interrupt: Option<FastInterruptFn> = if config.plexa_enabled && !config.dry_run {
            let fi_vault = vault.clone();
            let fi_log = action_log.clone();
            let fi_plexa = plexa.clone();
            let fi_cb = on_result.clone();
            Some(Box::new(move |task: ActionTask| {
                let native = match task.action.as_str() {
                    "send" | "interrupt" | "interrupt_send" => true,
                    "answer" => task.option.is_some() || task.text.is_some(),
                    _ => false,
                };
                let Some(sess) = task.target_session.filter(|_| native) else {
                    return false;
                };
                let v = fi_vault.clone();
                let l = fi_log.clone();
                let p = fi_plexa.clone();
                let cb = fi_cb.clone();
                thread::Builder::new()
                    .name(format!("jimmy-interrupt-{sess}"))
                    .spawn(move || {
                        let (result, pending) = if task.action == "answer" {
                            (execute_native_answer(&v, &l, &*p, sess, task), None)
                        } else {
                            execute_native_task(&v, &l, &*p, sess, task)
                        };
                        cb(result.clone());
                        if let Some(dispatch) = pending
                            && let Some(news) = follow_dispatch(&v, &l, &*p, &result, dispatch)
                        {
                            cb(news);
                        }
                    })
                    .ok();
                true
            }))
        } else {
            None
        };

        let approve: ApproveFn = {
            let (v, l, p, cb) =
                (vault.clone(), action_log.clone(), plexa.clone(), on_result.clone());
            Box::new(move |id: String| {
                let (v, l, p, cb) = (v.clone(), l.clone(), p.clone(), cb.clone());
                let run = move || {
                    let Some((result, pending)) = execute_approval(&v, &*p, &id) else {
                        return;
                    };
                    cb(result.clone());
                    if let Some(dispatch) = pending
                        && let Some(news) = follow_dispatch(&v, &l, &*p, &result, dispatch)
                    {
                        cb(news);
                    }
                };
                thread::Builder::new()
                    .name("jimmy-approval".into())
                    .spawn(run)
                    .ok();
            })
        };

        let worker_snap = snapshot.clone();
        let worker_stop = stop.clone();
        let worker_plexa = plexa;
        let worker_cb = on_result;
        let thread = thread::Builder::new()
            .name("jimmy-action-agent".into())
            .spawn(move || {
                let _ = action_log.recover_orphans();
                // Warm up Action Jimmy quietly in the background on startup.
                let _ = backend.warm_up();
                let approvals = ApprovalStore::for_vault(vault.root());
                let run = |backend: &mut Box<dyn OperatorBackend>,
                           config: &OperatorConfig,
                           task: ActionTask| {
                    {
                        let mut snap = worker_snap.lock().unwrap_or_else(|e| e.into_inner());
                        snap.queued.retain(|q| q.id != task.id);
                        snap.running = Some(task.clone());
                    }
                    let result = execute_action_task(
                        &vault,
                        &action_log,
                        &*worker_plexa,
                        backend,
                        config,
                        &worker_stop,
                        task,
                    );
                    worker_snap.lock().unwrap_or_else(|e| e.into_inner()).running = None;
                    worker_cb(result);
                };
                loop {
                    let msg = match rx.recv_timeout(APPROVED_POLL) {
                        Ok(msg) => msg,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            for task in approvals.take_approved_tasks().unwrap_or_default() {
                                run(&mut backend, &config, task);
                            }
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    };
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
                        ActionWorkerMsg::Execute(task) => run(&mut backend, &config, task),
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
            fast_interrupt,
            approve,
            snapshot,
            stop,
            thread: Some(thread),
        }
    }

    pub fn enqueue(&self, task: ActionTask) {
        if let Some(fast) = &self.fast_interrupt
            && fast(task.clone())
        {
            return;
        }
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.queued.push_back(task.clone());
        }
        let _ = self.tx.send(ActionWorkerMsg::Execute(task));
    }

    /// Carries out a held action in the background and reports how it went like
    /// any other task.
    pub fn approve(&self, id: &str) {
        (self.approve)(id.to_owned());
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

/// Longest time a queued message is followed before its fate is reported.
const FOLLOW_UP_MAX: Duration = Duration::from_secs(30 * 60);
const FOLLOW_UP_POLL: Duration = Duration::from_secs(10);

/// Builds the message an agent receives for a voice request.
fn voice_note_message(task: &ActionTask) -> String {
    let raw = task.raw_transcript.trim();
    let brief = task.instruction.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case(brief) {
        format!("[Voice note via Jimmy]\n{brief}")
    } else {
        format!("[Voice note via Jimmy]\n{brief}\n\n> Raw voice note: {raw}")
    }
}

/// Runs `send`, `interrupt` and `interrupt_send` directly against Plexa. Also
/// returns the message if it still has to be followed.
fn execute_native_task<P: PlexaClient>(
    vault: &Vault,
    action_log: &ActionLog,
    plexa: &P,
    session: u32,
    task: ActionTask,
) -> (ActionTaskResult, Option<Dispatch>) {
    let started = Instant::now();
    let mut entry = task_entry(&task, ActionStatus::Running);
    entry.target_sessions = vec![session];
    let _ = action_log.upsert(entry.clone());

    let message = (task.action != "interrupt" && !task.instruction.trim().is_empty())
        .then(|| voice_note_message(&task));
    if let Some(message) = &message {
        let checked = find_session(plexa, session).and_then(|target| {
            let mut action =
                HeldAction::send(&target, message.clone(), task.action != "send");
            if let HeldAction::Send { replace_queued, .. } = &mut action {
                *replace_queued = task.replace_queued;
            }
            check_task(vault, &task, action)
        });
        match checked {
            Ok(None) => {}
            Ok(Some(approval)) => {
                return (held_result(vault, action_log, task, &approval, started), None);
            }
            Err(err) => {
                let msg = format!("I didn't send that to session {session}: {err:#}.");
                return (failed_result(vault, action_log, task, msg, started), None);
            }
        }
    }
    let res = if task.action == "send" {
        queue_message(plexa, session, task.project.as_deref(), message.as_deref())
    } else {
        interrupt_and_dispatch(
            plexa,
            session,
            task.project.as_deref(),
            message.as_deref(),
            task.replace_queued,
            DEFAULT_INTERRUPT_POLL,
            DEFAULT_INTERRUPT_WAIT,
        )
    };
    let duration_ms = started.elapsed().as_millis() as u64;
    let (report, dispatch) = match res {
        Ok(ok) => ok,
        Err(err) => {
            let msg = format!("I couldn't reach session {session}: {err:#}");
            return (failed_result(vault, action_log, task, msg, started), None);
        }
    };

    let state = report.delivery.as_ref().map(|d| d.state);
    // An interrupt without a message is done once it is asked for.
    let status = report
        .delivery
        .as_ref()
        .map_or(ActionStatus::Sent, Delivery::action_status);
    entry.status = status;
    entry.commands = report.commands.clone();
    entry.reply = Some(report.spoken_summary.clone());
    if status == ActionStatus::Failed {
        entry.error = Some(report.spoken_summary.clone());
    }
    let _ = action_log.upsert(entry);
    record_note_delivery(vault, &task.note_id, status, &report.commands, &report.spoken_summary);
    let picked_up = report.delivery.as_ref().is_some_and(Delivery::is_picked_up);
    if picked_up {
        let _ = UnresolvedTracker::for_vault(vault.root())
            .mark_acted_on(session, &report.spoken_summary);
    }

    let needs_user = matches!(report.outcome, InterruptOutcome::NeedsUserPrompt(_))
        || state == Some(DeliveryState::WaitingOnPrompt);
    // Voice Jimmy only said that the message is on its way, so say whether the
    // agent started on it. One the user asked to queue is expected to wait.
    let as_promised = state == Some(DeliveryState::Queued) && task.action == "send";
    let pending = dispatch.filter(|_| !picked_up);
    let waiting = report.delivery.as_ref().is_some_and(Delivery::is_waiting);
    let summary = if waiting && pending.is_some() {
        format!("{} {WILL_TELL}", report.spoken_summary)
    } else {
        report.spoken_summary
    };
    let result = ActionTaskResult {
        status,
        summary,
        commands: report.commands,
        touched_sessions: vec![session],
        should_speak: !as_promised || task.report_back,
        failed: status == ActionStatus::Failed,
        needs_user,
        duration_ms,
        task,
    };
    (result, pending)
}

fn find_session<P: PlexaClient>(plexa: &P, number: u32) -> Result<PlexaSession> {
    plexa
        .list_sessions()?
        .into_iter()
        .find(|s| s.number == number)
        .ok_or_else(|| anyhow::anyhow!("session {number} isn't open in Plexa"))
}

/// The risk gate for something the user asked for.
fn check_task(
    vault: &Vault,
    task: &ActionTask,
    action: HeldAction,
) -> Result<Option<PendingApproval>> {
    ApprovalStore::for_vault(vault.root()).check(
        action,
        &task.allowed_risks(),
        ApprovalOrigin::User,
        Some(&task.id),
    )
}

/// The result of a task that waits for the user's approval.
fn held_result(
    vault: &Vault,
    action_log: &ActionLog,
    task: ActionTask,
    approval: &PendingApproval,
    started: Instant,
) -> ActionTaskResult {
    let summary = approval.ask();
    let mut entry = task_entry(&task, ActionStatus::AwaitingApproval);
    entry.reply = Some(summary.clone());
    let _ = action_log.upsert(entry);
    record_note_delivery(vault, &task.note_id, ActionStatus::AwaitingApproval, &[], &summary);
    ActionTaskResult {
        touched_sessions: task.target_session.into_iter().collect(),
        task,
        status: ActionStatus::AwaitingApproval,
        summary,
        commands: Vec::new(),
        should_speak: true,
        failed: false,
        needs_user: true,
        duration_ms: started.elapsed().as_millis() as u64,
    }
}

fn failed_result(
    vault: &Vault,
    action_log: &ActionLog,
    task: ActionTask,
    summary: String,
    started: Instant,
) -> ActionTaskResult {
    let mut entry = task_entry(&task, ActionStatus::Failed);
    entry.error = Some(summary.clone());
    let _ = action_log.upsert(entry);
    record_note_delivery(vault, &task.note_id, ActionStatus::Failed, &[], &summary);
    ActionTaskResult {
        touched_sessions: task.target_session.into_iter().collect(),
        task,
        status: ActionStatus::Failed,
        summary,
        commands: Vec::new(),
        should_speak: true,
        failed: true,
        needs_user: false,
        duration_ms: started.elapsed().as_millis() as u64,
    }
}

/// Answers a session's prompt with the option or text the user chose, after
/// reading what is really being asked.
fn execute_native_answer<P: PlexaClient>(
    vault: &Vault,
    action_log: &ActionLog,
    plexa: &P,
    session: u32,
    task: ActionTask,
) -> ActionTaskResult {
    let started = Instant::now();
    let _ = action_log.upsert(task_entry(&task, ActionStatus::Running));
    let answered = (|| -> Result<Option<PendingApproval>> {
        let target = find_session(plexa, session)?;
        let prompt = match plexa.pending_prompt(session, target.project_dir())? {
            PendingPrompt::Asking(prompt) => prompt,
            PendingPrompt::None => anyhow::bail!("it isn't asking anything right now"),
            PendingPrompt::Unknown(why) => anyhow::bail!("I couldn't read what it's asking: {why}"),
        };
        if let Some(n) = task.option
            && task.text.is_none()
            && prompt.option(n).is_none()
        {
            anyhow::bail!("there is no option {n}");
        }
        let action =
            HeldAction::answer(&target, prompt, task.option, task.text.clone());
        let held = check_task(vault, &task, action)?;
        if held.is_none() {
            plexa.answer_session(session, target.project_dir(), task.option, task.text.as_deref())?;
        }
        Ok(held)
    })();
    match answered {
        Ok(Some(approval)) => held_result(vault, action_log, task, &approval, started),
        Err(err) => {
            let msg = format!("I didn't answer session {session}: {err:#}.");
            failed_result(vault, action_log, task, msg, started)
        }
        Ok(None) => {
            let summary = format!("I answered session {session}.");
            let mut entry = task_entry(&task, ActionStatus::Sent);
            entry.commands = vec![format!("plexa answer {session}")];
            entry.reply = Some(summary.clone());
            let commands = entry.commands.clone();
            let _ = action_log.upsert(entry);
            record_note_delivery(vault, &task.note_id, ActionStatus::Sent, &commands, &summary);
            let _ = UnresolvedTracker::for_vault(vault.root()).mark_acted_on(session, &summary);
            ActionTaskResult {
                should_speak: task.report_back,
                task,
                status: ActionStatus::Sent,
                summary,
                commands,
                touched_sessions: vec![session],
                failed: false,
                needs_user: false,
                duration_ms: started.elapsed().as_millis() as u64,
            }
        }
    }
}

/// Runs a held action the user approved. `None` when Action Jimmy's worker takes
/// it from here and reports on it.
fn execute_approval<P: PlexaClient>(
    vault: &Vault,
    plexa: &P,
    id: &str,
) -> Option<(ActionTaskResult, Option<Dispatch>)> {
    let started = Instant::now();
    let store = ApprovalStore::for_vault(vault.root());
    let known = store.get(id).ok().flatten();
    let (summary, failed, dispatch, action) = match store.approve(id, plexa) {
        Ok(done) => {
            if !done.failed && matches!(done.approval.action, HeldAction::Task { .. }) {
                return None;
            }
            (done.spoken, done.failed, done.dispatch, Some(done.approval.action))
        }
        Err(err) => (format!("I couldn't do that: {err:#}."), true, None, known.as_ref().map(|a| a.action.clone())),
    };
    let summary = if dispatch.is_some() && !failed {
        format!("{summary} {WILL_TELL}")
    } else {
        summary
    };
    let session = action.as_ref().and_then(HeldAction::session);
    let task_id = known.and_then(|a| a.log_id).unwrap_or_else(|| id.to_owned());
    let result = ActionTaskResult {
        task: ActionTask {
            // Extra tasks of one note are numbered `<note>-t2`, `<note>-t3`…
            note_id: task_id.split("-t").next().unwrap_or(&task_id).to_owned(),
            id: task_id,
            action: "approved".into(),
            target_session: session,
            instruction: action.map(|a| a.detail()).unwrap_or_default(),
            report_back: true,
            ..ActionTask::default()
        },
        status: match (failed, &dispatch) {
            (true, _) => ActionStatus::Failed,
            (false, Some(_)) => ActionStatus::Queued,
            (false, None) => ActionStatus::Sent,
        },
        summary,
        commands: Vec::new(),
        touched_sessions: session.into_iter().collect(),
        should_speak: true,
        failed,
        needs_user: false,
        duration_ms: started.elapsed().as_millis() as u64,
    };
    record_note_delivery(vault, &result.task.note_id, result.status, &[], &result.summary);
    Some((result, dispatch))
}

/// Leaves a message for a session without interrupting it.
fn queue_message<P: PlexaClient>(
    plexa: &P,
    session: u32,
    project_hint: Option<&str>,
    message: Option<&str>,
) -> Result<(InterruptSendReport, Option<Dispatch>)> {
    let sessions = plexa.list_sessions()?;
    let target = sessions
        .iter()
        .find(|s| s.number == session)
        .ok_or_else(|| anyhow::anyhow!("session {session} isn't open in Plexa"))?;
    if !target.is_routable() {
        anyhow::bail!("session {session} is a shell, not an agent");
    }
    let message = message.ok_or_else(|| anyhow::anyhow!("there was nothing to send"))?;
    let project = target.project_dir().or(project_hint);
    let mut dispatch = Dispatch::send(plexa, session, project, message)?;
    let delivery = dispatch.settle(plexa, DEFAULT_PICKUP_WAIT);
    let report = InterruptSendReport {
        session,
        outcome: InterruptOutcome::AlreadyIdle,
        became_idle: !target.is_working(),
        attempts: 0,
        cleared_queue: false,
        sent_message: true,
        commands: vec![format!("plexa send {session} -")],
        spoken_summary: delivery.spoken(session),
        delivery: Some(delivery),
    };
    Ok((report, Some(dispatch)))
}

/// Waits for a message that wasn't picked up right away, corrects the records
/// and returns what became of it.
fn follow_dispatch<P: PlexaClient>(
    vault: &Vault,
    action_log: &ActionLog,
    plexa: &P,
    earlier: &ActionTaskResult,
    mut dispatch: Dispatch,
) -> Option<ActionTaskResult> {
    let session = dispatch.session;
    let started = Instant::now();
    let landed = dispatch.follow_up(plexa, FOLLOW_UP_MAX, FOLLOW_UP_POLL);
    let (status, summary) = match &landed {
        Some(delivery) if delivery.state == DeliveryState::PickedUp => {
            let minutes = (chrono::Utc::now() - dispatch.sent_at).num_minutes();
            let after = if minutes >= 2 {
                format!(" after {minutes} minutes")
            } else {
                String::new()
            };
            (delivery.action_status(), format!("Session {session} has started on your message{after}."))
        }
        Some(delivery) => (delivery.action_status(), delivery.spoken(session)),
        None => (
            ActionStatus::Failed,
            format!(
                "Session {session} still hasn't picked up your message after {} minutes.",
                FOLLOW_UP_MAX.as_secs() / 60
            ),
        ),
    };
    let mut entry = task_entry(&earlier.task, status);
    entry.target_sessions = vec![session];
    entry.commands = earlier.commands.clone();
    entry.reply = Some(summary.clone());
    entry.error = (status == ActionStatus::Failed).then(|| summary.clone());
    let _ = action_log.upsert(entry);
    record_note_delivery(vault, &earlier.task.note_id, status, &[], &summary);
    if status == ActionStatus::Sent {
        let _ = UnresolvedTracker::for_vault(vault.root()).mark_acted_on(session, &summary);
    }
    (summary != earlier.summary).then(|| ActionTaskResult {
        task: earlier.task.clone(),
        status,
        summary,
        commands: earlier.commands.clone(),
        touched_sessions: vec![session],
        should_speak: true,
        failed: status == ActionStatus::Failed,
        needs_user: false,
        duration_ms: started.elapsed().as_millis() as u64,
    })
}

fn task_entry(task: &ActionTask, status: ActionStatus) -> ActionLogEntry {
    let mut entry = ActionLogEntry::new_user_request(&task.note_id, &task.instruction);
    entry.id = task.id.clone();
    entry.status = status;
    entry.target_sessions = task.target_session.into_iter().collect();
    entry.project = task.project.clone();
    entry
}

fn record_note_delivery(
    vault: &Vault,
    note_id: &str,
    status: ActionStatus,
    commands: &[String],
    summary: &str,
) {
    let Ok(mut note) = vault.get(note_id) else {
        return;
    };
    for c in commands {
        if !note.actions.contains(c) {
            note.actions.push(c.clone());
        }
    }
    note.reply = Some(summary.to_owned());
    note.status = match status {
        ActionStatus::Sent => NoteStatus::Sent,
        ActionStatus::Failed => NoteStatus::Error,
        _ => NoteStatus::Pending,
    };
    note.error = (status == ActionStatus::Failed).then(|| summary.to_owned());
    let _ = vault.update(&note);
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

    if !config.dry_run {
        let action = HeldAction::Task {
            task: Box::new(task.clone()),
        };
        let ready = match check_task(vault, &task, action) {
            Ok(Some(approval)) => return held_result(vault, action_log, task, &approval, started),
            Ok(None) => backend.set_guard_context(&GuardContext {
                vault_root: vault.root().to_path_buf(),
                plexa_bin: config.plexa_bin.clone(),
                allowed: task.allowed_risks(),
                task: Some(task.clone()),
            }),
            Err(err) => Err(err),
        };
        if let Err(err) = ready {
            let msg = format!("I didn't start that, because my safety check isn't working: {err:#}.");
            return failed_result(vault, action_log, task, msg, started);
        }
    }
    let approvals = ApprovalStore::for_vault(vault.root());
    let began = chrono::Utc::now();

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
            // A command it tried may be waiting for the user. That question has to
            // be asked word for word, whatever the model made of it.
            let held = approvals.held_since(began).unwrap_or_default();
            let (failed, needs_user, summary) = if let Some(first) = held.first() {
                (false, true, first.ask())
            } else if let Some(msg) = failed_prefix {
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
            } else if !held.is_empty() {
                ActionStatus::AwaitingApproval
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
                let live = sessions_res
                    .as_deref()
                    .and_then(|all| all.iter().find(|s| s.number == sess));
                let _ = match live {
                    Some(live) => unresolved.record_open_for(live, &summary, OpenKind::Finished),
                    None => {
                        let proj = task.project.clone().unwrap_or_default();
                        unresolved.record_open(sess, &proj, &task.action, &summary)
                    }
                };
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

            // Whether the message is being worked on is news in itself.
            let messaged = matches!(task.action.as_str(), "send" | "resend") && status == ActionStatus::Sent;
            let should_speak =
                !summary.is_empty() && (task.report_back || failed || needs_user || messaged);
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

    /// Actions waiting for the user's approval, oldest first.
    pub fn pending_approvals(&self) -> Result<Vec<PendingApproval>> {
        self.approvals().pending()
    }

    /// Carries out a held action in the background, as after a click. The result
    /// arrives through the action worker's callback.
    pub fn approve_pending(&self, id: &str) {
        self.action_worker.approve(id);
    }

    pub fn deny_pending(&self, id: &str) -> Result<PendingApproval> {
        self.approvals().deny(id)
    }

    fn approvals(&self) -> ApprovalStore {
        ApprovalStore::for_vault(self.vault.root())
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

    /// Whether event summaries may propose auto-pilot actions. The persisted
    /// [`crate::autopilot::AutoPilotSwitch`] has the last word on doing them.
    pub fn set_auto_pilot(&mut self, enabled: bool) {
        self.config.auto_pilot = enabled;
    }

    pub fn auto_pilot(&self) -> bool {
        self.config.auto_pilot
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

    /// Runs the fast Person-Facing Voice Agent (zero tool calls) to converse
    /// with Ryan and immediately enqueue any executable tasks onto Action Jimmy.
    ///
    /// Treats the turn as [`TurnTrust::Ambient`], so it can't authorize anything
    /// risky. Use [`Self::handle_utterance_with`] when it is known that the user
    /// called Jimmy.
    pub fn handle_utterance(
        &mut self,
        pcm: Option<&[i16]>,
        transcript: &str,
        cancel: &AtomicBool,
    ) -> Result<VoiceTurnOutcome> {
        self.handle_utterance_with(pcm, transcript, TurnTrust::default(), cancel)
    }

    pub fn handle_utterance_with(
        &mut self,
        pcm: Option<&[i16]>,
        transcript: &str,
        trust: TurnTrust,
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

        if let Some((spoken_reply, exchange_complete)) = self.decide_approval(transcript, trust)? {
            return Ok(VoiceTurnOutcome {
                note: None,
                spoken_reply,
                queued_tasks: Vec::new(),
                exchange_complete,
                was_cancel: false,
                dry_run: self.config.dry_run,
                duration_ms: started.elapsed().as_millis() as u64,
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
        let recent_log = self.action_log.format_recent_for_prompt(8);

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
                6,
                self.config.stale_hours,
                &dismissed_sessions,
            ),
            _ => String::new(),
        };
        let unresolved_section =
            self.unresolved.format_for_prompt() + &self.approvals().format_for_prompt();
        let watchdog_section = crate::watchdog::WatchdogStore::for_vault(self.vault.root())
            .format_for_prompt();

        let prompt = build_voice_turn_prompt(
            transcript,
            &note.id,
            self.vault.root(),
            &queue_summary,
            &recent_log,
            &unresolved_section,
            &watchdog_section,
            &live_dossier,
            sessions_res.as_deref(),
            &dismissed_sessions,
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
                if spec.instruction.trim().is_empty() && spec.action != "interrupt" {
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
                    replace_queued: spec.replace_queued,
                    option: spec.option,
                    text: spec.text,
                    trust,
                    approved_risks: BTreeSet::new(),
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

    /// Handles a yes or no to something that is on hold. No model is involved.
    /// Returns the reply and whether the exchange is over.
    fn decide_approval(
        &self,
        transcript: &str,
        trust: TurnTrust,
    ) -> Result<Option<(String, bool)>> {
        let store = self.approvals();
        let read = store.resolve_voice(transcript, trust)?;
        if let VoiceApproval::Approve(id) = &read {
            self.action_worker.approve(id);
        }
        store.reply_to(&read)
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

    /// Like [`Self::summarize_event_update`], returning `(summary, needs_go_ahead)`.
    pub fn summarize_event_update_detailed(
        &mut self,
        update: &PlexaEventUpdate,
        cancel: &AtomicBool,
    ) -> Result<(Option<String>, bool)> {
        let out = self.summarize_event_update_outcome(update, cancel)?;
        Ok((out.spoken_reply, out.needs_go_ahead))
    }

    /// Evaluates a live proactive Plexa event with full live terminal/prompt
    /// verification and optional Auto-Pilot ("keep the models working") handling.
    pub fn summarize_event_update_outcome(
        &mut self,
        update: &PlexaEventUpdate,
        cancel: &AtomicBool,
    ) -> Result<ProactiveSummaryOutcome> {
        let mut detail = update.detail.trim().to_owned();
        let mut live_status = String::new();
        let mut live_screen = None;
        let mut live_title = update.title.clone();
        let mut judged = None;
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
                return Ok(ProactiveSummaryOutcome::skip("the user dismissed it"));
            }
            let LiveUpdate {
                session: live,
                detail: live_detail,
                prompt,
            } = match verify_update(
                &self.plexa,
                &sessions,
                update,
                self.config.stale_hours,
            ) {
                Ok(live) => live,
                Err(why) => return Ok(ProactiveSummaryOutcome::skip(&why)),
            };
            if !live.display_title().trim().is_empty() {
                live_title = live.display_title().to_owned();
            }
            detail = live_detail;
            judged = Some(JudgedSession {
                session: live.clone(),
                last_reply: detail.clone(),
                prompt,
            });
            live_status = format!(
                "{} (active={})",
                live.status,
                live.human_age(chrono::Utc::now())
                    .unwrap_or_else(|| "now".into())
            );
            live_screen = self
                .plexa
                .screen_tail(update.session_number, proj_opt, 18)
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
                "session.needs_you (verify live prompt & screen before alerting Ryan)"
            }
            PlexaEventKind::Ended => "session.ended (agent exited unexpectedly or crashed)",
        };
        // A question that couldn't be read must not be answered by guessing.
        let readable = match update.kind {
            PlexaEventKind::NeedsYou => judged.as_ref().is_some_and(|j| j.prompt.is_some()),
            PlexaEventKind::Finished => judged.is_some(),
            PlexaEventKind::Ended => false,
        };
        let auto_pilot_on = self.config.auto_pilot && !self.config.dry_run && readable;
        let auto_pilot_block = if auto_pilot_on {
            "AUTO-PILOT MODE: ON (Assertive Foreman — DO NOT let agents stop with open bugs or unfinished work!).\n\
             - If this is a routine/safe `needs_you` permission check -> emit `\"auto_action\": {\"action\": \"answer\", \"option\": <1-indexed>, \"text\": null, \"reason\": \"<short reason>\"}` with `\"silent\": true`.\n\
             - If this `finished` agent stopped with ANY open bugs, failing tests/checks, weak spots, unexported/unbuilt remaining steps, partial handoffs to another session, \"fixes ready when you want\", \"Next I'll...\", or \"ready to playtest\" while unfinished work remains -> DO NOT let it sit idle! Emit `\"auto_action\": {\"action\": \"send\", \"option\": null, \"text\": \"Hey — why did you stop here? Don't stop for playtests or partial handoffs while open issues or remaining steps exist. Please <specific bug/next step to fix>, verify builds/tests pass, and finish the task without pausing for routine check-ins.\", \"reason\": \"<short spoken-friendly summary of the open issue and what you told it to finish>\"}`.\n\
             - Escalate (`\"auto_action\": null, \"silent\": false`) ONLY for genuinely destructive/irreversible/external actions, real creative/product judgment calls, true zero-open-issues completions, or unrecoverable errors.\n"
        } else {
            "AUTO-PILOT MODE: OFF (do not emit auto_action; set \"auto_action\": null).\n"
        };
        let silence_rule = if update.kind == PlexaEventKind::Finished {
            "For a real `session.finished` turn with substantive content, NEVER set \"silent\": true unless you emitted an `auto_action` OR the live screen shows it already started a new working turn OR the text is an empty/one-line mid-task placeholder. Otherwise ALWAYS set \"silent\": false and give Ryan a crisp 1-2 sentence spoken update!"
        } else {
            "Set \"silent\": true if you emitted an `auto_action` OR if the live screen/status shows the session already moved on, already resolved the prompt, or is a trivial UI picker where the desired choice is already selected. Otherwise set \"silent\": false and summarize concisely."
        };
        let live_context = match (&live_status.is_empty(), &live_screen) {
            (false, Some(sc)) => format!(
                "LIVE verified status right now: {live_status}\nLIVE terminal screen right now:\n\"\"\"\n{sc}\n\"\"\"\n"
            ),
            (false, None) => format!("LIVE verified status right now: {live_status}\n"),
            (true, Some(sc)) => format!("LIVE terminal screen right now:\n\"\"\"\n{sc}\n\"\"\"\n"),
            (true, None) => String::new(),
        };
        let prompt = format!(
            "[Proactive Plexa update · time={} · event={}]\n\
             {auto_pilot_block}\
             Session: #{} | project={} ({}) | title={}\n\
             {live_context}\
             Latest verified agent output / prompt:\n\"\"\"\n{}\n\"\"\"\n\n\
             Return ONE JSON object: {{\"reply\": \"1 to 2 short plain-English spoken sentences under 35 words leading with project and session title (plus session number)\", \"silent\": false, \"needs_go_ahead\": false, \"auto_action\": null}}. \
             Set \"needs_go_ahead\": true ONLY if the live session is genuinely paused right now waiting on Ryan's approval, go-ahead, confirmation, or choice AND you did not handle it with auto_action. \
             NEVER read raw output, paths, code, or Markdown verbatim. Do NOT run any tools. {silence_rule}",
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
        let auto_action = if auto_pilot_on {
            parsed.auto_action.filter(|a| {
                matches!(a.action.as_str(), "answer" | "send")
                    && (a.action == "answer"
                        || a.text.as_deref().is_some_and(|t| !t.trim().is_empty()))
            })
        } else {
            None
        };
        if auto_action.is_some() {
            return Ok(ProactiveSummaryOutcome {
                auto_action,
                judged,
                ..ProactiveSummaryOutcome::default()
            });
        }
        if parsed.silent
            || parsed.reply.is_empty()
            || parsed.reply.eq_ignore_ascii_case("silent")
        {
            if update.kind == PlexaEventKind::Ended && !parsed.silent {
                let fallback = format!(
                    "Heads up, {}, {} (session {}) stopped unexpectedly.",
                    update.project_name, live_title, update.session_number
                );
                return Ok(ProactiveSummaryOutcome {
                    spoken_reply: Some(fallback),
                    ..ProactiveSummaryOutcome::default()
                });
            }
            return Ok(ProactiveSummaryOutcome::skip("the model found nothing worth saying"));
        }
        let needs_go_ahead = update.kind == PlexaEventKind::NeedsYou
            || parsed.needs_go_ahead
            || looks_like_waiting_for_approval(&parsed.reply)
            || looks_like_waiting_for_approval(&detail);
        Ok(ProactiveSummaryOutcome {
            spoken_reply: Some(parsed.reply),
            needs_go_ahead,
            judged,
            ..ProactiveSummaryOutcome::default()
        })
    }

    /// Carries out the auto-pilot action `outcome` proposes, through the same
    /// switch, limits and risk gate as the periodic sweep.
    pub fn run_auto_pilot(&self, outcome: &ProactiveSummaryOutcome) -> AutoPilotOutcome {
        let (Some(action), Some(judged)) = (&outcome.auto_action, &outcome.judged) else {
            return AutoPilotOutcome::Skipped {
                reason: "there was nothing to do".into(),
            };
        };
        let pilot = AutoPilot::for_vault(self.vault.root());
        let step = match (action.action.as_str(), &judged.prompt) {
            ("answer", Some(prompt)) => AutoPilotStep::Answer {
                prompt: prompt.clone(),
                option: action.option,
                text: action.text.clone(),
            },
            ("send", None) => AutoPilotStep::Nudge {
                message: action.text.clone().unwrap_or_default(),
                last_reply: judged.last_reply.clone(),
            },
            _ => return pilot.escalate(&judged.session, "it needs a decision from you"),
        };
        let reason = match action.reason.trim() {
            "" => "it stopped at something routine",
            reason => reason,
        };
        pilot.act(&self.plexa, &judged.session, step, reason)
    }

    /// Runs a periodic Auto-Pilot Watchdog sweep using this operator's warm
    /// Voice backend (zero tools) to keep stalled, idle, or waiting agents
    /// moving overnight while respecting `stale_hours`, dismissals, cooldowns,
    /// and destructive-action safety guards.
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
            &mut self.voice_backend,
            self.vault.root(),
            &self.action_log,
            &self.unresolved,
            config,
            cancel,
        )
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
    auto_action: Option<AutoPilotAction>,
}

#[derive(Deserialize)]
struct RawProactiveJson {
    #[serde(default)]
    reply: String,
    #[serde(default)]
    silent: bool,
    #[serde(default)]
    needs_go_ahead: bool,
    #[serde(default)]
    auto_action: Option<AutoPilotAction>,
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
            auto_action: parsed.auto_action,
        };
    }
    ParsedProactiveSummary {
        reply: trimmed.to_owned(),
        silent: trimmed.eq_ignore_ascii_case("silent"),
        needs_go_ahead: looks_like_waiting_for_approval(trimmed),
        auto_action: None,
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
    watchdog_section: &str,
    live_dossier: &str,
    sessions: Option<&[PlexaSession]>,
    dismissed_sessions: &HashSet<u32>,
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
    if !watchdog_section.is_empty() {
        out.push_str(watchdog_section);
    }
    out.push_str(recent_log);
    if !live_dossier.is_empty() {
        out.push_str(live_dossier);
    }
    if plexa_enabled {
        match sessions {
            Some(sessions) => {
                let now = chrono::Utc::now();
                let waiting: Vec<String> = sessions
                    .iter()
                    .filter(|s| {
                        s.is_routable()
                            && s.needs_attention()
                            && !dismissed_sessions.contains(&s.number)
                            && s.is_fresh_in_snapshot(sessions, now, live_window_hours(stale_hours))
                    })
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
    use crate::testkit::{FakePlexa, command_prompt, session};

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
                    r#"{"reply":"Queuing both tasks now.","exchange_complete":true,"tasks":[{"action":"resend","target_session":80,"project":"jimmy","instruction":"Split Jimmy into two agents","report_back":false},{"action":"inspect","target_session":83,"project":"oathproof","instruction":"Check monster test","report_back":true}]}"#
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
                        "Jimmy session 80 is working on the two-agent split.".into(),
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
        assert!(r1.should_speak);
        assert_eq!(r1.summary, "Jimmy session 80 is working on the two-agent split.");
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
            action: "resend".into(),
            target_session: Some(99),
            project: None,
            instruction: "Send update to 99".into(),
            raw_transcript: "send to closed session 99".into(),
            ..ActionTask::default()
        });
        worker.enqueue(ActionTask {
            id: n2.id.clone(),
            note_id: n2.id.clone(),
            action: "send".into(),
            target_session: None,
            project: Some("oathproof".into()),
            instruction: "Send weapon matrix".into(),
            raw_transcript: "send weapon matrix to oathproof".into(),
            ..ActionTask::default()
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

    /// Voice Jimmy with one scripted reply, and Action Jimmy behind it.
    fn dual_with(
        dir: &Path,
        plexa: &FakePlexa,
        voice_replies: &[&str],
        action_prompts: Arc<Mutex<Vec<String>>>,
    ) -> (
        DualAgentOperator<FakePlexa, ScriptedBackend>,
        mpsc::Receiver<ActionTaskResult>,
    ) {
        let vault = Vault::open(dir.to_path_buf()).unwrap();
        let backend = |replies: &[&str], seen_prompts| ScriptedBackend {
            replies: Mutex::new(replies.iter().map(|r| ((*r).to_owned(), vec![])).collect()),
            seen_prompts,
            delay: Duration::ZERO,
        };
        let (tx, rx) = mpsc::channel();
        let worker = ActionWorkerHandle::spawn(
            vault.clone(),
            ActionLog::for_vault(vault.root()),
            plexa.clone(),
            backend(&[], action_prompts),
            OperatorConfig::default(),
            move |res| {
                let _ = tx.send(res);
            },
        );
        let voice = backend(voice_replies, Arc::default());
        let dual =
            DualAgentOperator::new(vault, plexa.clone(), voice, worker, OperatorConfig::default());
        (dual, rx)
    }

    #[test]
    fn interrupt_send_runs_natively_bypassing_action_llm() {
        let dir = tempfile::tempdir().unwrap();
        let plexa = FakePlexa::with(vec![session(50, "working", chrono::Utc::now())]);
        let action_prompts = Arc::new(Mutex::new(Vec::new()));
        let (mut dual, rx) = dual_with(
            dir.path(),
            &plexa,
            &[r#"{"reply":"Stopping session 50 and sending that.","exchange_complete":true,"tasks":[{"action":"interrupt_send","target_session":50,"project":"demo","instruction":"Fix the hands.","report_back":false,"replace_queued":true}]}"#],
            action_prompts.clone(),
        );
        dual.handle_utterance(None, "Interrupt session 50, fix the hands", &AtomicBool::new(false))
            .unwrap();

        let res = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(res.status, ActionStatus::Sent);
        assert!(res.should_speak);
        assert_eq!(res.summary, "Stopped session 50, and now it's working on your message.");
        assert_eq!(plexa.state().interrupted, vec![50]);
        assert_eq!(plexa.state().sent.len(), 1);
        assert!(plexa.state().sent[0].1.contains("[Voice note via Jimmy]"));
        assert!(action_prompts.lock().unwrap().is_empty(), "no model may be involved");
    }

    #[test]
    fn a_waiting_message_is_reported_again_when_the_agent_starts_on_it() {
        use crate::delivery::SessionNews;
        // Asked to queue it, so waiting is no news. Otherwise it is.
        for (action, waiting_is_news) in [("send", false), ("interrupt_send", true)] {
            let dir = tempfile::tempdir().unwrap();
            // An idle session doesn't have to be stopped first.
            let plexa = FakePlexa::with(vec![session(56, "idle", chrono::Utc::now())]);
            let (tx, news) = mpsc::channel();
            {
                let mut state = plexa.state();
                state.picks_up = false;
                state.news = Some(news);
                state.receipt =
                    r#"{"message":"Queued for Agy 56: it's working, and gets your message when it finishes."}"#.into();
            }
            let reply = serde_json::json!({"reply": "Sending that.", "tasks": [
                {"action": action, "target_session": 56, "instruction": "Fix the loading wheel."}
            ]});
            let (mut dual, rx) = dual_with(dir.path(), &plexa, &[&reply.to_string()], Arc::default());
            dual.handle_utterance(None, "Tell 56 to fix the loading wheel", &AtomicBool::new(false))
                .unwrap();

            let first = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!((first.status, first.should_speak), (ActionStatus::Queued, waiting_is_news));
            assert_eq!(
                first.summary,
                "Session 56 is still busy, so your message is waiting in its inbox. I'll tell you when it starts."
            );
            let text = plexa.state().sent[0].1.clone();
            tx.send(SessionNews::Finished).unwrap();
            tx.send(SessionNews::Prompted { text, busy: false }).unwrap();
            let then = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!((then.status, then.should_speak), (ActionStatus::Sent, true));
            assert_eq!(then.summary, "Session 56 has started on your message.");
            assert_eq!(dual.action_log().list(Some(ActionStatus::Sent), None, 10).unwrap().len(), 1);
        }
    }

    const PUSH_AND_DEPLOY: &str = r#"{"reply":"Sending that to session 30.","tasks":[{"action":"interrupt_send","target_session":30,"instruction":"Go ahead: push to main and deploy."}]}"#;

    /// Speech from the room once made Jimmy tell an agent to push and deploy.
    #[test]
    fn a_risky_message_nobody_asked_for_waits_for_the_word_confirm() {
        let dir = tempfile::tempdir().unwrap();
        let plexa = FakePlexa::with(vec![session(30, "idle", chrono::Utc::now())]);
        let (mut dual, rx) = dual_with(dir.path(), &plexa, &[PUSH_AND_DEPLOY], Arc::default());
        let mut say = |words: &str, trust| {
            dual.handle_utterance_with(None, words, trust, &AtomicBool::new(false)).unwrap()
        };
        say("yeah that sounds good, go ahead", TurnTrust::Deliberate);
        let held = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(held.status, ActionStatus::AwaitingApproval);
        assert!(held.should_speak && held.needs_user);
        assert!(held.summary.contains("push code and deploy"), "{}", held.summary);

        assert!(say("yes, go ahead", TurnTrust::Deliberate).spoken_reply.contains("yes isn't enough"));
        // The right word, but maybe from the TV.
        assert!(say("confirm", TurnTrust::Ambient).spoken_reply.contains("my name"));
        assert!(plexa.state().sent.is_empty());

        assert_eq!(say("Jimmy, confirm", TurnTrust::Deliberate).spoken_reply, "Okay, going ahead.");
        let done = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(done.status, ActionStatus::Sent, "{}", done.summary);
        assert_eq!(plexa.state().sent.len(), 1);
        assert!(plexa.state().sent[0].1.contains("push to main and deploy"));
        let log = dual.action_log().list(None, None, 0).unwrap();
        assert_eq!(log.len(), 1, "one request is one row: {log:?}");
        assert_eq!(log[0].status, ActionStatus::Sent);
    }

    #[test]
    fn naming_the_risk_is_enough_only_in_a_deliberate_turn() {
        for (trust, sent) in [(TurnTrust::Deliberate, 1), (TurnTrust::Ambient, 0)] {
            let dir = tempfile::tempdir().unwrap();
            let plexa = FakePlexa::with(vec![session(30, "idle", chrono::Utc::now())]);
            let (mut dual, rx) = dual_with(dir.path(), &plexa, &[PUSH_AND_DEPLOY], Arc::default());
            let words = "tell session 30 to push to main and deploy";
            dual.handle_utterance_with(None, words, trust, &AtomicBool::new(false)).unwrap();
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(plexa.state().sent.len(), sent, "{trust:?}");
            assert_eq!(dual.pending_approvals().unwrap().len(), 1 - sent, "{trust:?}");
        }
    }

    #[test]
    fn a_risky_task_for_the_model_runs_only_after_approval() {
        let dir = tempfile::tempdir().unwrap();
        let plexa = FakePlexa::with(vec![]);
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let spawn = r#"{"reply":"Starting that.","tasks":[{"action":"spawn","instruction":"Start an agent that deletes the backups folder.","report_back":true}]}"#;
        let (mut dual, rx) = dual_with(dir.path(), &plexa, &[spawn], prompts.clone());
        dual.handle_utterance_with(
            None,
            "clean things up a bit",
            TurnTrust::Deliberate,
            &AtomicBool::new(false),
        )
        .unwrap();
        let held = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(held.status, ActionStatus::AwaitingApproval);
        assert!(prompts.lock().unwrap().is_empty());

        let id = dual.pending_approvals().unwrap()[0].id.clone();
        dual.approve_pending(&id);
        let done = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(!done.failed && !done.needs_user, "{}", done.summary);
        assert_eq!(prompts.lock().unwrap().len(), 1);
    }

    #[test]
    fn answers_go_to_the_real_prompt_and_never_default_to_the_first_option() {
        let dir = tempfile::tempdir().unwrap();
        let plexa = FakePlexa::with(vec![session(30, "needs_you", chrono::Utc::now())]);
        let answer = |extra: &str| {
            format!(r#"{{"reply":"Okay.","tasks":[{{"action":"answer","target_session":30,"instruction":"Answer it."{extra}}}]}}"#)
        };
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let replies = [answer(r#","option":1"#), answer(r#","option":1"#), answer(r#","option":9"#), answer("")];
        let replies: Vec<&str> = replies.iter().map(String::as_str).collect();
        let (mut dual, rx) = dual_with(dir.path(), &plexa, &replies, prompts.clone());
        let mut say = |words: &str| {
            dual.handle_utterance_with(
                None,
                words,
                TurnTrust::Deliberate,
                &AtomicBool::new(false),
            )
            .unwrap();
            rx.recv_timeout(Duration::from_secs(5)).unwrap()
        };
        plexa.ask(30, command_prompt(1, "cargo test"));
        assert_eq!(say("allow it on session 30").status, ActionStatus::Sent);
        assert_eq!(plexa.state().answered, vec![(30, Some(1), None)]);

        plexa.ask(30, command_prompt(2, "git push --force"));
        let held = say("allow it on session 30");
        assert_eq!(held.status, ActionStatus::AwaitingApproval);
        assert!(held.summary.contains("force"), "{}", held.summary);

        plexa.ask(30, command_prompt(3, "cargo test"));
        assert!(say("pick number nine").summary.contains("no option 9"));
        assert!(prompts.lock().unwrap().is_empty());
        // Without a choice, Action Jimmy has to look at the prompt first.
        say("answer session 30");
        assert_eq!(prompts.lock().unwrap().len(), 1);
        assert_eq!(plexa.state().answered.len(), 1);
    }

    #[test]
    fn a_message_nobody_picked_up_is_never_called_sent() {
        let dir = tempfile::tempdir().unwrap();
        // Shown as working for 45 minutes, but its screen sits at an idle prompt.
        let quiet = chrono::Utc::now() - chrono::Duration::minutes(45);
        let plexa = FakePlexa::with(vec![session(54, "working", quiet)]);
        {
            let mut state = plexa.state();
            state.picks_up = false;
            state.receipt =
                r#"{"message":"Queued for Agent 54: it's working, and gets your message when it finishes."}"#.into();
            state.screens.insert(54, "Cooked for 1h · done 11:41 PM · 1 shell still running ❯".into());
        }
        let (mut dual, rx) = dual_with(
            dir.path(),
            &plexa,
            &[r#"{"reply":"Queued.","tasks":[{"action":"send","target_session":54,"instruction":"Brighten the lane."}]}"#],
            Arc::default(),
        );
        dual.unresolved()
            .record_open(54, "demo", "Task 54", "Waiting for your go-ahead")
            .unwrap();
        dual.handle_utterance(None, "Queue for 54: brighten the lane", &AtomicBool::new(false))
            .unwrap();
        let res = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(res.status, ActionStatus::Failed);
        assert!(res.should_speak && res.failed);
        assert!(res.summary.contains("hasn't picked up your message"), "{}", res.summary);
        let log = dual.action_log().list(Some(ActionStatus::Sent), None, 10).unwrap();
        assert!(log.is_empty(), "{log:?}");
        assert!(
            !dual
                .unresolved()
                .list(true)
                .unwrap()
                .iter()
                .any(|i| i.resolution_note.as_deref().is_some_and(|n| n.contains("message"))),
            "an undelivered message must not close the item"
        );
    }

    #[test]
    fn live_dossier_injects_screen_and_proactive_gate_drops_stale_prompts() {
        #[derive(Clone)]
        struct LivePlexa(Vec<PlexaSession>);
        impl PlexaClient for LivePlexa {
            fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
                Ok(self.0.clone())
            }
            fn last_message(&self, n: u32, _: Option<&str>) -> Result<Option<String>> {
                Ok(Some(format!("Latest live reply from session {n}.")))
            }
            fn send_message(&self, _: u32, _: Option<&str>, _: &str) -> Result<()> {
                Ok(())
            }
            fn screen_tail(&self, n: u32, _: Option<&str>, _: usize) -> Result<Option<String>> {
                Ok(Some(format!(
                    "Session {n} live terminal: running Old Post Road Nanite lighting pass"
                )))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let action_log = ActionLog::for_vault(vault.root());
        let plexa = LivePlexa(vec![
            PlexaSession {
                number: 53,
                key: String::new(),
                name: "Claude 53".into(),
                heading: Some("Oathproof map redesign".into()),
                title: Some("Oathproof map redesign".into()),
                agent: "claude".into(),
                status: "idle".into(), // Model picker already resolved!
                project: Some("/hq/oathproof".into()),
                folder: Some("/hq/oathproof".into()),
                branch: None,
                started_at: None,
                active_at: Some(chrono::Utc::now().to_rfc3339()),
                asking: None,
                unread: false,
                parent: None,
                you: false,
            },
            PlexaSession {
                number: 54,
                key: String::new(),
                name: "Claude 54".into(),
                heading: Some("Oathproof map overhaul".into()),
                title: Some("Oathproof map overhaul".into()),
                agent: "claude".into(),
                status: "working".into(),
                project: Some("/hq/oathproof".into()),
                folder: Some("/hq/oathproof".into()),
                branch: None,
                started_at: None,
                active_at: Some(chrono::Utc::now().to_rfc3339()),
                asking: None,
                unread: false,
                parent: None,
                you: false,
            },
        ]);

        let voice_prompts = Arc::new(Mutex::new(Vec::new()));
        let voice_backend = ScriptedBackend {
            replies: Mutex::new(
                vec![(
                    r#"{"reply":"Oathproof map overhaul is actively running the Nanite lighting pass on Old Post Road.","exchange_complete":true,"tasks":[]}"#.into(),
                    vec![],
                )]
                .into(),
            ),
            seen_prompts: voice_prompts.clone(),
            delay: Duration::ZERO,
        };
        let action_backend = ScriptedBackend {
            replies: Mutex::new(VecDeque::new()),
            seen_prompts: Arc::new(Mutex::new(Vec::new())),
            delay: Duration::ZERO,
        };
        let (tx, _rx) = mpsc::channel();
        let worker = ActionWorkerHandle::spawn(
            vault.clone(),
            action_log,
            plexa.clone(),
            action_backend,
            OperatorConfig::default(),
            move |res| {
                let _ = tx.send(res);
            },
        );
        let mut dual = DualAgentOperator::new(
            vault,
            plexa,
            voice_backend,
            worker,
            OperatorConfig::default(),
        );
        let cancel = AtomicBool::new(false);

        // 1. User turn receives LIVE terminal screen dossier automatically!
        dual.handle_utterance(None, "What is the map overhaul doing right now?", &cancel)
            .unwrap();
        let prompts = voice_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 1);
        assert!(prompts[0].contains("LIVE ACTIVE SESSION DOSSIER"));
        assert!(prompts[0].contains("Old Post Road Nanite lighting pass"));
        drop(prompts);

        // 2. Stale NeedsYou (model picker on #53 which is already `idle`) is dropped BEFORE LLM!
        let stale_picker = PlexaEventUpdate {
            kind: PlexaEventKind::NeedsYou,
            session_number: 53,
            project: "/hq/oathproof".into(),
            project_name: "oathproof".into(),
            title: "Oathproof map redesign".into(),
            detail: "Your pick is the default for new sessions. Options: Opus 5.6".into(),
            is_subagent: false,
            origin: Default::default(),
        };
        let (spoken, go_ahead) = dual
            .summarize_event_update_detailed(&stale_picker, &cancel)
            .unwrap();
        assert!(spoken.is_none(), "resolved model picker must never be spoken");
        assert!(!go_ahead);
        assert_eq!(
            voice_prompts.lock().unwrap().len(),
            1,
            "dropped stale alert must not even invoke Voice LLM"
        );

        // 3. Stale Finished on #54 (already `working` on a new turn!) is dropped BEFORE LLM!
        let stale_finished = PlexaEventUpdate {
            kind: PlexaEventKind::Finished,
            session_number: 54,
            project: "/hq/oathproof".into(),
            project_name: "oathproof".into(),
            title: "Oathproof map overhaul".into(),
            detail: "Old finished turn".into(),
            is_subagent: false,
            origin: Default::default(),
        };
        let (spoken2, _) = dual
            .summarize_event_update_detailed(&stale_finished, &cancel)
            .unwrap();
        assert!(
            spoken2.is_none(),
            "obsolete Finished alert for an already-working session must be dropped"
        );
    }

    #[test]
    fn auto_pilot_approves_routine_permission_silently_and_keeps_model_working() {
        type AnswerCall = (u32, Option<u32>, Option<String>);
        struct AutoPlexa {
            answered: Mutex<Vec<AnswerCall>>,
            sent: Mutex<Vec<(u32, String)>>,
        }
        struct ArcAutoPlexa(Arc<AutoPlexa>);
        impl PlexaClient for ArcAutoPlexa {
            fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
                Ok(vec![PlexaSession {
                    number: 54,
                    key: String::new(),
                    name: "Claude 54".into(),
                    heading: Some("Oathproof map overhaul".into()),
                    title: Some("Oathproof map overhaul".into()),
                    agent: "claude".into(),
                    status: "needs_you".into(),
                    project: Some("/hq/oathproof".into()),
                    folder: Some("/hq/oathproof".into()),
                    branch: None,
                    started_at: None,
                    active_at: Some(chrono::Utc::now().to_rfc3339()),
                    asking: Some(serde_json::json!("Allow Bash: take map screenshot?")),
                    unread: false,
                    parent: None,
                    you: false,
                }])
            }
            fn last_message(&self, _: u32, _: Option<&str>) -> Result<Option<String>> {
                Ok(None)
            }
            fn send_message(&self, s: u32, _: Option<&str>, msg: &str) -> Result<()> {
                self.0.sent.lock().unwrap().push((s, msg.to_owned()));
                Ok(())
            }
            fn pending_prompt(&self, _: u32, _: Option<&str>) -> Result<PendingPrompt> {
                let prompt = serde_json::json!({
                    "id": 4, "kind": "Approval", "title": "Allow Bash: take map screenshot?",
                    "options": ["Allow", "Allow always", "Deny"],
                });
                Ok(PendingPrompt::parse(true, &prompt.to_string(), ""))
            }
            fn answer_session(
                &self,
                s: u32,
                _: Option<&str>,
                opt: Option<u32>,
                text: Option<&str>,
            ) -> Result<()> {
                self.0
                    .answered
                    .lock()
                    .unwrap()
                    .push((s, opt, text.map(str::to_owned)));
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let action_log = ActionLog::for_vault(vault.root());
        let shared = Arc::new(AutoPlexa {
            answered: Mutex::new(vec![]),
            sent: Mutex::new(vec![]),
        });
        let voice_backend = ScriptedBackend {
            replies: Mutex::new(
                vec![(
                    r#"{"reply":"","silent":true,"needs_go_ahead":false,"auto_action":{"action":"answer","option":1,"text":null,"reason":"Approved routine map screenshot permission"}}"#
                        .into(),
                    vec![],
                )]
                .into(),
            ),
            seen_prompts: Arc::new(Mutex::new(vec![])),
            delay: Duration::ZERO,
        };
        let action_backend = ScriptedBackend {
            replies: Mutex::new(VecDeque::new()),
            seen_prompts: Arc::new(Mutex::new(vec![])),
            delay: Duration::ZERO,
        };
        let (tx, _rx) = mpsc::channel();
        let worker = ActionWorkerHandle::spawn(
            vault.clone(),
            action_log.clone(),
            ArcAutoPlexa(shared.clone()),
            action_backend,
            OperatorConfig::default(),
            move |res| {
                let _ = tx.send(res);
            },
        );
        let mut dual = DualAgentOperator::new(
            vault,
            ArcAutoPlexa(shared.clone()),
            voice_backend,
            worker,
            OperatorConfig {
                auto_pilot: true,
                ..OperatorConfig::default()
            },
        );
        let switch = crate::autopilot::AutoPilotSwitch::for_vault(dual.vault().root());
        let upd = PlexaEventUpdate {
            kind: PlexaEventKind::NeedsYou,
            session_number: 54,
            project: "/hq/oathproof".into(),
            project_name: "oathproof".into(),
            title: "Oathproof map overhaul".into(),
            detail: "Allow Bash: take map screenshot?".into(),
            is_subagent: false,
            origin: Default::default(),
        };
        let cancel = AtomicBool::new(false);
        let outcome = dual.summarize_event_update_outcome(&upd, &cancel).unwrap();
        assert!(outcome.spoken_reply.is_none(), "routine auto-approval must stay silent");
        assert!(!outcome.needs_go_ahead);
        let act = outcome.auto_action.clone().expect("must emit auto_action");
        assert_eq!(act.action, "answer");
        assert_eq!(act.option, Some(1));

        // The saved switch is off by default, and off means nothing is answered.
        assert!(matches!(
            dual.run_auto_pilot(&outcome),
            AutoPilotOutcome::Skipped { .. }
        ));
        assert!(shared.answered.lock().unwrap().is_empty());

        switch.set(true, "test").unwrap();
        let AutoPilotOutcome::Acted { summary, .. } = dual.run_auto_pilot(&outcome) else {
            panic!("a routine prompt is answered while auto-pilot is on");
        };
        assert!(summary.contains("screenshot"));
        assert_eq!(*shared.answered.lock().unwrap(), vec![(54, Some(1), None)]);
        let logs = action_log.list(Some(ActionStatus::Sent), None, 10).unwrap();
        assert_eq!(logs.len(), 1);
        assert!(logs[0].request.contains("[AUTO-PILOT]"));
    }

    #[test]
    fn stale_and_dismissed_needs_you_excluded_from_dossier_prompt_and_unresolved() {
        #[derive(Clone)]
        struct VenuePlexa(Vec<PlexaSession>);
        impl PlexaClient for VenuePlexa {
            fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
                Ok(self.0.clone())
            }
            fn last_message(&self, n: u32, _: Option<&str>) -> Result<Option<String>> {
                Ok(Some(format!("Last reply for session {n}")))
            }
            fn send_message(&self, _: u32, _: Option<&str>, _: &str) -> Result<()> {
                Ok(())
            }
            fn screen_tail(&self, n: u32, _: Option<&str>, _: usize) -> Result<Option<String>> {
                Ok(Some(format!("Screen tail for session {n}")))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let action_log = ActionLog::for_vault(vault.root());
        let now = chrono::Utc::now();
        let five_hours_ago = (now - chrono::Duration::hours(5)).to_rfc3339();
        let ten_min_ago = (now - chrono::Duration::minutes(10)).to_rfc3339();
        let two_min_ago = (now - chrono::Duration::minutes(2)).to_rfc3339();

        // Session #2: VenueOutlook stale needs_you (5h ago > 2h stale_hours)
        let venue2 = PlexaSession {
            number: 2,
            key: String::new(),
            name: "MVP Preview & Slides".into(),
            heading: Some("MVP Preview & Slides".into()),
            title: Some("Brainstorming Unique Project Details".into()),
            agent: "agy".into(),
            status: "needs_you".into(),
            project: Some("/hq/projects/dsh-workspace/_inbox/venueoutlook".into()),
            folder: Some("/hq/projects/dsh-workspace/_inbox/venueoutlook".into()),
            branch: None,
            started_at: Some((now - chrono::Duration::hours(5) - chrono::Duration::seconds(10)).to_rfc3339()),
            active_at: Some(five_hours_ago),
            asking: Some(serde_json::json!("Approve plan")),
            unread: true,
            parent: None,
            you: false,
        };
        // Session #30: fresh needs_you (10m ago) that Ryan explicitly dismissed
        let dismissed_fresh = PlexaSession {
            number: 30,
            key: String::new(),
            name: "Claude 30".into(),
            heading: Some("Dismissed prompt".into()),
            title: Some("Dismissed prompt".into()),
            agent: "claude".into(),
            status: "needs_you".into(),
            project: Some("/hq/oathproof".into()),
            folder: Some("/hq/oathproof".into()),
            branch: None,
            started_at: Some((now - chrono::Duration::hours(1)).to_rfc3339()),
            active_at: Some(ten_min_ago),
            asking: Some(serde_json::json!("Pick model")),
            unread: false,
            parent: None,
            you: false,
        };
        // Session #54: genuinely working session
        let working54 = PlexaSession {
            number: 54,
            key: String::new(),
            name: "Map Overhaul".into(),
            heading: Some("Map Overhaul".into()),
            title: Some("Oathproof map overhaul".into()),
            agent: "claude".into(),
            status: "working".into(),
            project: Some("/hq/oathproof".into()),
            folder: Some("/hq/oathproof".into()),
            branch: None,
            started_at: Some((now - chrono::Duration::hours(2)).to_rfc3339()),
            active_at: Some(two_min_ago),
            asking: None,
            unread: false,
            parent: None,
            you: false,
        };

        let plexa = VenuePlexa(vec![venue2, dismissed_fresh, working54]);
        let voice_prompts = Arc::new(Mutex::new(Vec::new()));
        let voice_backend = ScriptedBackend {
            replies: Mutex::new(
                vec![(
                    r#"{"reply":"Only Oathproof Map Overhaul is active right now.","exchange_complete":true,"tasks":[]}"#
                        .into(),
                    vec![],
                )]
                .into(),
            ),
            seen_prompts: voice_prompts.clone(),
            delay: Duration::ZERO,
        };
        let action_backend = ScriptedBackend {
            replies: Mutex::new(VecDeque::new()),
            seen_prompts: Arc::new(Mutex::new(vec![])),
            delay: Duration::ZERO,
        };
        let (tx, _rx) = mpsc::channel();
        let worker = ActionWorkerHandle::spawn(
            vault.clone(),
            action_log,
            plexa.clone(),
            action_backend,
            OperatorConfig::default(),
            move |res| {
                let _ = tx.send(res);
            },
        );
        let mut dual = DualAgentOperator::new(
            vault,
            plexa,
            voice_backend,
            worker,
            OperatorConfig::default(),
        );
        // Pre-dismiss session #30
        dual.unresolved()
            .record_open(30, "oathproof", "Dismissed prompt", "Pick model")
            .unwrap();
        dual.unresolved().dismiss(30, "user dismissed").unwrap();

        let cancel = AtomicBool::new(false);
        dual.handle_utterance(None, "Are we cooking?", &cancel)
            .unwrap();
        let prompt = &voice_prompts.lock().unwrap()[0];
        assert!(prompt.contains("#54"), "working session #54 must be in prompt");
        assert!(
            !prompt.contains("Brainstorming Unique Project Details"),
            "stale needs_you VenueOutlook #2 must NOT appear in live dossier or prompt:\n{prompt}"
        );
        assert!(
            !prompt.contains("Sessions waiting on Ryan (needs_you)"),
            "neither stale #2 nor dismissed #30 should appear in waiting banner:\n{prompt}"
        );
        assert!(
            !prompt.contains("Screen tail for session 30"),
            "dismissed session #30 must not appear in live dossier:\n{prompt}"
        );
        assert_eq!(
            dual.unresolved().open_count(),
            0,
            "stale #2 must never be auto-opened into unresolved.json"
        );
    }
}
