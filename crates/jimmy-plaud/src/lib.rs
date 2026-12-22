//! Local Plaud voice-note vault, multi-backend voice operator, and smart router for Jimmy.
pub mod action_log;
pub mod approvals;
pub mod autopilot;
pub mod backends;
pub mod delivery;
pub mod dual_agent;
pub mod events;
pub mod guard;
pub mod meeting;
pub mod operator;
pub mod plexa;
pub mod prompt;
pub mod risk;
pub mod router;
mod store;
#[cfg(test)]
pub(crate) mod testkit;
pub mod unresolved;
pub mod vault;
pub mod watchdog;

pub use action_log::{ActionKind, ActionLog, ActionLogEntry, ActionStatus};
pub use approvals::{
    ApprovalOrigin, ApprovalOutcome, ApprovalState, ApprovalStore, HOW_TO_CONFIRM, HeldAction,
    PendingApproval,
    VoiceApproval,
};
pub use autopilot::{AutoPilot, AutoPilotOutcome, AutoPilotStep, AutoPilotSwitch};
pub use backends::{
    BackendKind, BackendRole, BackendSpec, ClaudeOperatorBackend, CodexOperatorBackend,
    DetectedBackend, DetectedEnvironment, MissingCliBackend, OpenCodeOperatorBackend,
    build_operator_backend, find_cli_program,
};
pub use delivery::{
    Delivery, DeliveryState, Dispatch, LastTurn, PromptWatch, ReceiptState, SendReceipt,
    SessionNews, StuckSession, WILL_TELL, find_stuck_sessions, stuck_reason,
};
pub use dual_agent::{
    ACTION_AGENT_INSTRUCTIONS, ActionTask, ActionTaskResult, ActionWorkerHandle, AutoPilotAction,
    DualAgentOperator, ParsedVoiceResponse, ProactiveSummaryOutcome, QueuedTaskSpec,
    STANDALONE_ACTION_INSTRUCTIONS, STANDALONE_VOICE_INSTRUCTIONS, TaskQueueSnapshot,
    VOICE_AGENT_INSTRUCTIONS, VoiceTurnOutcome, parse_voice_response,
};
pub use events::{
    LiveUpdate, MAX_FINISHED_AGE_SECS, PlexaEventKind, PlexaEventUpdate, PlexaEventWatcher, Settler,
    UpdateOrigin, parse_plexa_event, spawn_plexa_event_watcher, verify_update,
};
pub use guard::{ActionGuard, GuardContext};
pub use meeting::{
    MEETING_SAMPLE_RATE, MEETING_SUMMARIZER_INSTRUCTIONS, MeetingActionItem, MeetingRecord,
    MeetingRecorder, MeetingSummary, MeetingTurn, MeetingVault, MicTap, RecordedMeeting,
    format_timestamp, save_meeting_record, summarize_meeting_transcript, transcribe_meeting_tracks,
};
pub use operator::{
    AgyOperatorBackend, BackendTurn, CHAT_OPERATOR_INSTRUCTIONS, DEFAULT_OPERATOR_MODEL,
    DEFAULT_STALE_HOURS, OperatorBackend, OperatorConfig, OperatorTurnOutcome, PlexaOperator,
    STANDALONE_CHAT_INSTRUCTIONS,
    StreamCallbacks, extract_touched_sessions,
};
pub use plexa::{
    CliPlexaClient, DEFAULT_INTERRUPT_POLL, DEFAULT_INTERRUPT_WAIT, InterruptOutcome,
    InterruptSendReport, PlexaClient, PlexaSession, clean_screen_tail, extract_hotwords,
    fetch_live_session_dossier, fetch_live_session_dossier_filtered, format_delivery_message,
    format_filtered_session_index, format_filtered_session_index_now, format_session_index,
    interrupt_and_dispatch, interrupt_and_send_with_retry, live_window_hours,
};
pub use prompt::{PendingPrompt, PromptDetails, PromptOption, PromptQuestion};
pub use risk::{RiskAssessment, RiskHit, RiskKind, TurnTrust};
pub use router::{
    AgyRouter, DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_ROUTER_MODEL, PlaudConfig, PlaudEngine,
    RouterAction, RouterBackend, RouterCandidate, RouterDecision, TurnOutcome,
};
pub use unresolved::{
    DEFAULT_UNRESOLVED_STALE_SECS, OpenKind, UnresolvedItem, UnresolvedStatus, UnresolvedTracker,
    looks_like_waiting_for_approval,
};
pub use vault::{CandidateTarget, NoteRecord, NoteStatus, RoutedTarget, Vault};
pub use watchdog::{
    DEFAULT_WATCHDOG_WINDOW_HOURS, MAX_DEFAULT_WATCHDOG_WINDOW_HOURS, ParsedWatchdogDecision,
    SessionWatchdogRecord, WATCHDOG_SYSTEM_INSTRUCTIONS, WatchdogConfig, WatchdogDecisionKind,
    WatchdogSessionOutcome, WatchdogState, WatchdogStore, WatchdogSweepReport,
    detect_open_issues_or_unfinished_work, looks_busy_on_screen,
    looks_finished_at_idle_prompt, parse_watchdog_decision, run_watchdog_sweep,
    select_watchdog_candidates,
};
