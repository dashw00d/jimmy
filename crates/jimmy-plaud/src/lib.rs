//! Local Plaud voice-note vault, multi-backend voice operator, and smart router for Jimmy.
pub mod action_log;
pub mod backends;
pub mod dual_agent;
pub mod operator;
pub mod plexa;
pub mod router;
pub mod unresolved;
pub mod vault;

pub use action_log::{ActionKind, ActionLog, ActionLogEntry, ActionStatus};
pub use backends::{
    BackendKind, BackendRole, BackendSpec, ClaudeOperatorBackend, CodexOperatorBackend,
    DetectedBackend, DetectedEnvironment, MissingCliBackend, OpenCodeOperatorBackend,
    build_operator_backend, find_cli_program,
};
pub use dual_agent::{
    ACTION_AGENT_INSTRUCTIONS, ActionTask, ActionTaskResult, ActionWorkerHandle, DualAgentOperator,
    ParsedVoiceResponse, QueuedTaskSpec, STANDALONE_ACTION_INSTRUCTIONS,
    STANDALONE_VOICE_INSTRUCTIONS, TaskQueueSnapshot, VOICE_AGENT_INSTRUCTIONS, VoiceTurnOutcome,
    parse_voice_response,
};
pub use operator::{
    AgyOperatorBackend, BackendTurn, DEFAULT_OPERATOR_MODEL, DEFAULT_STALE_HOURS, OperatorBackend,
    OperatorConfig, OperatorTurnOutcome, PlexaEventKind, PlexaEventUpdate, PlexaEventWatcher,
    PlexaOperator, StreamCallbacks, extract_touched_sessions, parse_plexa_event,
    spawn_plexa_event_watcher,
};
pub use plexa::{
    CliPlexaClient, PlexaClient, PlexaSession, extract_hotwords, format_delivery_message,
    format_filtered_session_index, format_session_index,
};
pub use router::{
    AgyRouter, DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_ROUTER_MODEL, PlaudConfig, PlaudEngine,
    RouterAction, RouterBackend, RouterCandidate, RouterDecision, TurnOutcome,
};
pub use unresolved::{
    UnresolvedItem, UnresolvedStatus, UnresolvedTracker, looks_like_waiting_for_approval,
};
pub use vault::{CandidateTarget, NoteRecord, NoteStatus, RoutedTarget, Vault};
