//! Smart voice-note router powered by Antigravity (`agy` CLI with Helium/Neon)
//! and Plexa session discovery.
use crate::{
    approvals::{ApprovalOrigin, ApprovalStore, HeldAction},
    plexa::{
        PlexaClient, PlexaSession, extract_hotwords, format_delivery_message, format_session_index,
    },
    risk::{self, TurnTrust},
    vault::{CandidateTarget, NoteRecord, NoteStatus, RoutedTarget, Vault},
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    env,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

pub const DEFAULT_ROUTER_MODEL: &str = "gemini-helium-low";
pub const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.75;
const CLARIFICATION_TTL: Duration = Duration::from_secs(120);

const ROUTER_SCHEMA: &str = r#"{
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "action": {
      "type": "string",
      "enum": ["route", "clarify", "inbox", "cancel", "query_waiting", "reroute_last"]
    },
    "session_number": { "type": ["integer", "null"] },
    "confidence": { "type": "number", "minimum": 0, "maximum": 1 },
    "title": { "type": "string" },
    "summary": { "type": "string" },
    "cleaned_message": { "type": "string" },
    "spoken_reply": { "type": "string" },
    "reason": { "type": "string" },
    "candidates": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "properties": {
          "session_number": { "type": "integer" },
          "label": { "type": "string" },
          "reason": { "type": "string" }
        },
        "required": ["session_number", "label", "reason"]
      }
    },
    "needs_context_for": {
      "type": "array",
      "items": { "type": "integer" }
    }
  },
  "required": [
    "action",
    "session_number",
    "confidence",
    "title",
    "summary",
    "cleaned_message",
    "spoken_reply",
    "reason",
    "candidates",
    "needs_context_for"
  ]
}"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterAction {
    Route,
    Clarify,
    Inbox,
    Cancel,
    QueryWaiting,
    RerouteLast,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterCandidate {
    pub session_number: u32,
    pub label: String,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterDecision {
    pub action: RouterAction,
    pub session_number: Option<u32>,
    #[serde(default)]
    pub confidence: f32,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub cleaned_message: String,
    #[serde(default)]
    pub spoken_reply: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub candidates: Vec<RouterCandidate>,
    #[serde(default)]
    pub needs_context_for: Vec<u32>,
}

pub trait RouterBackend: Send + Sync {
    fn decide(&self, prompt: &str) -> Result<RouterDecision>;
    fn model_name(&self) -> &str;
}

/// Calls the local `agy` CLI in print mode with enforced JSON Schema structured output.
#[derive(Clone, Debug)]
pub struct AgyRouter {
    program: String,
    model: String,
    timeout_secs: u64,
}

impl AgyRouter {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            program: env::var("JIMMY_AGY_BIN").unwrap_or_else(|_| "agy".into()),
            model: model.into(),
            timeout_secs: 45,
        }
    }

    pub fn with_timeout(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs.max(5);
        self
    }
}

impl Default for AgyRouter {
    fn default() -> Self {
        Self::new(DEFAULT_ROUTER_MODEL)
    }
}

impl RouterBackend for AgyRouter {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn decide(&self, prompt: &str) -> Result<RouterDecision> {
        let output = Command::new(&self.program)
            .current_dir(env::temp_dir())
            .args([
                "-p",
                prompt,
                "--model",
                &self.model,
                "--output-format",
                "json",
                "--json-schema",
                ROUTER_SCHEMA,
                "--disable-slash-commands",
                "--print-timeout",
                &format!("{}s", self.timeout_secs),
            ])
            .stdin(Stdio::null())
            .output()
            .with_context(|| format!("run `{} -p ... --model {}`", self.program, self.model))?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            let out = String::from_utf8_lossy(&output.stdout);
            bail!(
                "agy router failed (status {}): {}{}",
                output.status,
                err.trim(),
                if out.trim().is_empty() {
                    String::new()
                } else {
                    format!(" | stdout: {}", out.trim())
                }
            );
        }

        let envelope: serde_json::Value =
            serde_json::from_slice(&output.stdout).context("parse agy JSON output")?;
        if let Some(structured) = envelope.get("structured_output")
            && !structured.is_null()
        {
            return serde_json::from_value(structured.clone())
                .context("decode agy structured_output");
        }
        if let Some(text) = envelope.get("response").and_then(|v| v.as_str()) {
            let trimmed = strip_json_fence(text);
            if let Ok(decision) = serde_json::from_str::<RouterDecision>(trimmed) {
                return Ok(decision);
            }
            if let Some(slice) = extract_json_object(trimmed) {
                return serde_json::from_str::<RouterDecision>(slice)
                    .context("decode fallback JSON object from agy response");
            }
        }
        bail!("agy did not return structured_output or parseable JSON")
    }
}

#[derive(Debug, Clone)]
pub struct PlaudConfig {
    pub confidence_threshold: f32,
    pub dry_run: bool,
    pub wake_phrase: String,
    pub extra_keywords: Vec<String>,
}

impl Default for PlaudConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD,
            dry_run: false,
            wake_phrase: "hey jimmy".into(),
            extra_keywords: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnOutcome {
    pub note: Option<NoteRecord>,
    pub action: RouterAction,
    pub delivered: bool,
    pub dry_run: bool,
    pub spoken_reply: String,
    pub log_line: String,
}

#[derive(Debug, Clone)]
struct PendingClarification {
    note_id: String,
    candidates: Vec<CandidateTarget>,
    created_at: Instant,
}

pub struct PlaudEngine<P, R> {
    vault: Vault,
    plexa: P,
    router: R,
    config: PlaudConfig,
    pending: Option<PendingClarification>,
    trust: TurnTrust,
}

impl<P: PlexaClient, R: RouterBackend> PlaudEngine<P, R> {
    pub fn new(vault: Vault, plexa: P, router: R, config: PlaudConfig) -> Self {
        Self {
            vault,
            plexa,
            router,
            config,
            pending: None,
            trust: TurnTrust::default(),
        }
    }

    pub fn vault(&self) -> &Vault {
        &self.vault
    }

    pub fn router_model(&self) -> &str {
        self.router.model_name()
    }

    pub fn has_pending_clarification(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|p| p.created_at.elapsed() <= CLARIFICATION_TTL)
    }

    /// Queries Plexa for live sessions and derives Parakeet hotwords.
    pub fn refresh_hotwords(&self) -> Result<(usize, Vec<String>)> {
        let sessions = self.plexa.list_sessions()?;
        let routable = sessions.iter().filter(|s| s.is_routable()).count();
        let hotwords = extract_hotwords(
            &sessions,
            &self.config.wake_phrase,
            &self.config.extra_keywords,
        );
        Ok((routable, hotwords))
    }

    /// Handles a finalized voice turn that may not have been meant for Jimmy.
    pub fn handle_utterance(
        &mut self,
        pcm: Option<&[i16]>,
        transcript: &str,
    ) -> Result<TurnOutcome> {
        self.handle_utterance_with(pcm, transcript, TurnTrust::default())
    }

    /// Handles a voice turn or typed text.
    pub fn handle_utterance_with(
        &mut self,
        pcm: Option<&[i16]>,
        transcript: &str,
        trust: TurnTrust,
    ) -> Result<TurnOutcome> {
        self.trust = trust;
        let transcript = transcript.trim();
        if transcript.is_empty() {
            return Ok(TurnOutcome {
                note: None,
                action: RouterAction::Cancel,
                delivered: false,
                dry_run: self.config.dry_run,
                spoken_reply: String::new(),
                log_line: "Ignored empty utterance".into(),
            });
        }

        let approvals = ApprovalStore::for_vault(self.vault.root());
        if let Some((spoken_reply, _)) = approvals.decide(transcript, trust, &self.plexa)? {
            return Ok(TurnOutcome {
                note: None,
                action: RouterAction::Inbox,
                delivered: false,
                dry_run: self.config.dry_run,
                log_line: format!("Approval: {spoken_reply}"),
                spoken_reply,
            });
        }

        // Expire stale clarifications so old questions don't hijack a fresh thought.
        if self
            .pending
            .as_ref()
            .is_some_and(|p| p.created_at.elapsed() > CLARIFICATION_TTL)
        {
            self.pending = None;
        }

        // If awaiting a clarification response, try fast deterministic resolution first.
        // If it doesn't match deterministically, clear pending and let the router decide
        // (it sees the recent ambiguous note and can emit `reroute_last` if appropriate).
        if let Some(pending) = self.pending.take()
            && let Some(outcome) = self.try_resolve_clarification(&pending, transcript)?
        {
            return Ok(outcome);
        }

        // Quick spoken cancel check without even burning a router call.
        if is_pure_cancel(transcript) {
            return Ok(TurnOutcome {
                note: None,
                action: RouterAction::Cancel,
                delivered: false,
                dry_run: self.config.dry_run,
                spoken_reply: "Okay, never mind.".into(),
                log_line: format!("Cancelled utterance: {transcript}"),
            });
        }

        // Persist immediately so a thought is never lost even if routing or Plexa fails.
        let mut note = self.vault.save_new(pcm, transcript)?;
        let sessions = match self.plexa.list_sessions() {
            Ok(s) => s,
            Err(err) => {
                note.status = NoteStatus::Inbox;
                note.error = Some(format!("Plexa unavailable: {err:#}"));
                self.vault.update(&note)?;
                return Ok(TurnOutcome {
                    note: Some(note),
                    action: RouterAction::Inbox,
                    delivered: false,
                    dry_run: self.config.dry_run,
                    spoken_reply: "Plexa isn't reachable, so I saved that to your inbox.".into(),
                    log_line: format!("Saved to inbox (Plexa unavailable: {err:#})"),
                });
            }
        };

        self.route_note(note, &sessions)
    }

    /// Re-routes an existing note from the vault (either automatically via the LLM
    /// router, or directly to an explicit session number).
    pub fn route_existing_note(
        &mut self,
        id_or_prefix: &str,
        explicit_session: Option<u32>,
    ) -> Result<TurnOutcome> {
        let note = self.vault.get(id_or_prefix)?;
        let sessions = self.plexa.list_sessions()?;
        if let Some(session_num) = explicit_session {
            return self.deliver_to_session(note, &sessions, session_num, 1.0, "Manual route");
        }
        self.route_note(note, &sessions)
    }

    fn route_note(
        &mut self,
        mut note: NoteRecord,
        sessions: &[PlexaSession],
    ) -> Result<TurnOutcome> {
        let recent = self.vault.recent_context(4);
        let prompt1 = build_router_prompt(
            &note.raw_transcript,
            sessions,
            &recent,
            &note.id,
            None,
            false,
        );
        let mut decision = match self.router.decide(&prompt1) {
            Ok(d) => d,
            Err(err) => {
                note.status = NoteStatus::Inbox;
                note.error = Some(format!("Router failed: {err:#}"));
                self.vault.update(&note)?;
                return Ok(TurnOutcome {
                    note: Some(note),
                    action: RouterAction::Inbox,
                    delivered: false,
                    dry_run: self.config.dry_run,
                    spoken_reply: "Saved that to your inbox.".into(),
                    log_line: format!("Saved to inbox (router error: {err:#})"),
                });
            }
        };

        // Pass 2 automatic context disambiguation when 2+ candidates are close.
        let mut context_ids = decision.needs_context_for.clone();
        if context_ids.is_empty()
            && decision.action == RouterAction::Clarify
            && decision.candidates.len() >= 2
        {
            context_ids = decision
                .candidates
                .iter()
                .take(3)
                .map(|c| c.session_number)
                .collect();
        }
        if !context_ids.is_empty() {
            let mut snippets = HashMap::new();
            for num in context_ids.into_iter().take(3) {
                if let Some(session) = sessions
                    .iter()
                    .find(|s| s.number == num && s.is_routable())
                    && let Ok(Some(msg)) = self
                        .plexa
                        .last_message(num, Some(session.project_path()))
                {
                    snippets.insert(num, msg);
                }
            }
            if !snippets.is_empty() {
                let prompt2 = build_router_prompt(
                    &note.raw_transcript,
                    sessions,
                    &recent,
                    &note.id,
                    Some(&snippets),
                    true,
                );
                if let Ok(pass2) = self.router.decide(&prompt2) {
                    decision = pass2;
                }
            }
        }

        self.apply_decision(note, sessions, decision)
    }

    fn apply_decision(
        &mut self,
        mut note: NoteRecord,
        sessions: &[PlexaSession],
        decision: RouterDecision,
    ) -> Result<TurnOutcome> {
        if !decision.title.trim().is_empty() {
            note.title = Some(decision.title.trim().to_owned());
        }
        if !decision.summary.trim().is_empty() {
            note.summary = Some(decision.summary.trim().to_owned());
        }
        if !decision.cleaned_message.trim().is_empty() {
            note.cleaned_message = Some(decision.cleaned_message.trim().to_owned());
        }

        match decision.action {
            RouterAction::Cancel => {
                note.status = NoteStatus::Cancelled;
                self.vault.update(&note)?;
                let spoken = non_empty_or(&decision.spoken_reply, "Okay, discarded.");
                Ok(TurnOutcome {
                    note: Some(note),
                    action: RouterAction::Cancel,
                    delivered: false,
                    dry_run: self.config.dry_run,
                    spoken_reply: spoken,
                    log_line: "Cancelled note".into(),
                })
            }
            RouterAction::QueryWaiting => {
                note.status = NoteStatus::Cancelled;
                self.vault.update(&note)?;
                let waiting: Vec<&PlexaSession> = sessions
                    .iter()
                    .filter(|s| s.is_routable() && s.needs_attention())
                    .collect();
                let spoken = if waiting.is_empty() {
                    "Nothing is waiting on you in Plexa right now.".into()
                } else {
                    let parts: Vec<String> = waiting
                        .iter()
                        .take(5)
                        .map(|s| {
                            format!(
                                "{} number {}, {}",
                                clean_for_speech(s.project_name()),
                                s.number,
                                clean_for_speech(s.display_title())
                            )
                        })
                        .collect();
                    let extra = if waiting.len() > 5 {
                        format!(", and {} more", waiting.len() - 5)
                    } else {
                        String::new()
                    };
                    format!("Waiting on you: {}{extra}.", parts.join("; "))
                };
                Ok(TurnOutcome {
                    note: Some(note),
                    action: RouterAction::QueryWaiting,
                    delivered: false,
                    dry_run: self.config.dry_run,
                    spoken_reply: spoken.clone(),
                    log_line: spoken,
                })
            }
            RouterAction::RerouteLast => {
                note.status = NoteStatus::Cancelled;
                self.vault.update(&note)?;
                let Some(target_num) = decision.session_number else {
                    return Ok(TurnOutcome {
                        note: Some(note),
                        action: RouterAction::Inbox,
                        delivered: false,
                        dry_run: self.config.dry_run,
                        spoken_reply: "I'm not sure which session to re-route that to.".into(),
                        log_line: "Reroute requested without target session".into(),
                    });
                };
                // Find the most recent non-cancelled note before this meta-command.
                let previous = self
                    .vault
                    .list(None, 6)?
                    .into_iter()
                    .find(|n| n.id != note.id && n.status != NoteStatus::Cancelled);
                let Some(prev_note) = previous else {
                    return Ok(TurnOutcome {
                        note: Some(note),
                        action: RouterAction::Inbox,
                        delivered: false,
                        dry_run: self.config.dry_run,
                        spoken_reply: "There isn't a recent note to re-route.".into(),
                        log_line: "No previous note found for reroute".into(),
                    });
                };
                self.deliver_to_session(
                    prev_note,
                    sessions,
                    target_num,
                    decision.confidence.max(0.9),
                    &decision.reason,
                )
            }
            RouterAction::Route => {
                let target_num = decision.session_number;
                let valid_session = target_num.and_then(|num| {
                    sessions
                        .iter()
                        .find(|s| s.number == num && s.is_routable())
                });
                if let Some(session) = valid_session
                    && decision.confidence >= self.config.confidence_threshold
                {
                    let mut outcome = self.deliver_to_session(
                        note,
                        sessions,
                        session.number,
                        decision.confidence,
                        &decision.reason,
                    )?;
                    if !decision.spoken_reply.trim().is_empty() && !self.config.dry_run {
                        outcome.spoken_reply = clean_for_speech(&decision.spoken_reply);
                    }
                    return Ok(outcome);
                }

                // Low confidence or invalid target -> clarify if we have candidates, else inbox.
                let candidates = build_candidates(&decision, sessions);
                if !candidates.is_empty() {
                    return self.start_clarification(note, candidates, &decision.spoken_reply);
                }
                self.save_to_inbox(note, &decision.spoken_reply)
            }
            RouterAction::Clarify => {
                let candidates = build_candidates(&decision, sessions);
                if candidates.is_empty() {
                    return self.save_to_inbox(note, &decision.spoken_reply);
                }
                self.start_clarification(note, candidates, &decision.spoken_reply)
            }
            RouterAction::Inbox => self.save_to_inbox(note, &decision.spoken_reply),
        }
    }

    fn deliver_to_session(
        &mut self,
        mut note: NoteRecord,
        sessions: &[PlexaSession],
        session_num: u32,
        confidence: f32,
        reason: &str,
    ) -> Result<TurnOutcome> {
        let Some(session) = sessions
            .iter()
            .find(|s| s.number == session_num && s.is_routable())
        else {
            note.status = NoteStatus::Inbox;
            note.error = Some(format!(
                "Target session #{session_num} was not found or is a shell"
            ));
            self.vault.update(&note)?;
            return Ok(TurnOutcome {
                note: Some(note),
                action: RouterAction::Inbox,
                delivered: false,
                dry_run: self.config.dry_run,
                spoken_reply: "I couldn't find that session, so I saved your note to the inbox."
                    .into(),
                log_line: format!("Session #{session_num} unavailable; saved to inbox"),
            });
        };

        let message = format_delivery_message(
            &note.id,
            note.title.as_deref(),
            note.cleaned_message.as_deref(),
            &note.raw_transcript,
        );
        let target = RoutedTarget {
            session_number: session.number,
            session_title: session.display_title().to_owned(),
            project: session.project_path().to_owned(),
            confidence,
            reason: reason.to_owned(),
        };

        if self.config.dry_run {
            note.status = NoteStatus::Inbox;
            note.routed_session = Some(target.clone());
            self.vault.update(&note)?;
            let spoken = format!(
                "Dry run: would send to {}, {}.",
                clean_for_speech(session.project_name()),
                clean_for_speech(session.display_title())
            );
            let log_line = format!(
                "[dry-run] Would route note {} -> #{} {} ({}) [conf {:.2}]",
                note.id,
                target.session_number,
                target.session_title,
                session.project_name(),
                confidence
            );
            return Ok(TurnOutcome {
                note: Some(note),
                action: RouterAction::Route,
                delivered: false,
                dry_run: true,
                spoken_reply: spoken,
                log_line,
            });
        }

        let held = ApprovalStore::for_vault(self.vault.root()).check(
            HeldAction::send(session, message.clone(), false),
            &risk::allowed_by(&note.raw_transcript, self.trust),
            ApprovalOrigin::User,
            Some(&note.id),
        )?;
        if let Some(approval) = held {
            note.status = NoteStatus::Pending;
            note.routed_session = Some(target);
            self.vault.update(&note)?;
            return Ok(TurnOutcome {
                log_line: format!(
                    "Held for approval ({}): note {} -> #{}",
                    approval.id, note.id, session.number
                ),
                note: Some(note),
                action: RouterAction::Route,
                delivered: false,
                dry_run: false,
                spoken_reply: approval.ask(),
            });
        }

        if let Err(err) =
            self.plexa
                .send_message(session.number, Some(session.project_path()), &message)
        {
            note.status = NoteStatus::Error;
            note.routed_session = Some(target);
            note.error = Some(format!("{err:#}"));
            self.vault.update(&note)?;
            return Ok(TurnOutcome {
                note: Some(note),
                action: RouterAction::Inbox,
                delivered: false,
                dry_run: false,
                spoken_reply: "Failed to reach Plexa, but I saved your note locally.".into(),
                log_line: format!("plexa send #{session_num} failed: {err:#}"),
            });
        }

        note.status = NoteStatus::Sent;
        note.routed_session = Some(target);
        note.candidates.clear();
        note.error = None;
        self.vault.update(&note)?;

        let spoken = format!(
            "Sent to {}, {}.",
            clean_for_speech(session.project_name()),
            clean_for_speech(session.display_title())
        );
        let log_line = format!(
            "Routed note {} -> #{} {} ({}) [conf {:.2}]",
            note.id,
            session.number,
            session.display_title(),
            session.project_name(),
            confidence
        );
        Ok(TurnOutcome {
            note: Some(note),
            action: RouterAction::Route,
            delivered: true,
            dry_run: false,
            spoken_reply: spoken,
            log_line,
        })
    }

    fn start_clarification(
        &mut self,
        mut note: NoteRecord,
        candidates: Vec<CandidateTarget>,
        suggested_prompt: &str,
    ) -> Result<TurnOutcome> {
        note.status = NoteStatus::Ambiguous;
        note.candidates = candidates.clone();
        self.vault.update(&note)?;

        let question = if !suggested_prompt.trim().is_empty() {
            clean_for_speech(suggested_prompt)
        } else {
            let options: Vec<String> = candidates
                .iter()
                .take(3)
                .map(|c| {
                    format!(
                        "{} number {}, {}",
                        clean_for_speech(&c.project),
                        c.session_number,
                        clean_for_speech(&c.label)
                    )
                })
                .collect();
            format!(
                "Should I send that to {}, or save it to your inbox?",
                options.join(", or ")
            )
        };

        self.pending = Some(PendingClarification {
            note_id: note.id.clone(),
            candidates: candidates.clone(),
            created_at: Instant::now(),
        });

        let summary_list: Vec<String> = candidates
            .iter()
            .map(|c| format!("#{} {}", c.session_number, c.label))
            .collect();
        Ok(TurnOutcome {
            note: Some(note),
            action: RouterAction::Clarify,
            delivered: false,
            dry_run: self.config.dry_run,
            spoken_reply: question,
            log_line: format!("Ambiguous note; candidates: {}", summary_list.join(" | ")),
        })
    }

    fn save_to_inbox(&self, mut note: NoteRecord, suggested_reply: &str) -> Result<TurnOutcome> {
        note.status = NoteStatus::Inbox;
        self.vault.update(&note)?;
        let spoken = if !suggested_reply.trim().is_empty() {
            clean_for_speech(suggested_reply)
        } else if let Some(title) = note.title.as_deref().filter(|t| !t.trim().is_empty()) {
            format!("Saved to your inbox: {}.", clean_for_speech(title))
        } else {
            "Saved to your inbox.".into()
        };
        let log_line = format!("Saved note {} to inbox ({})", note.id, note.display_title());
        Ok(TurnOutcome {
            note: Some(note),
            action: RouterAction::Inbox,
            delivered: false,
            dry_run: self.config.dry_run,
            spoken_reply: spoken,
            log_line,
        })
    }

    fn try_resolve_clarification(
        &mut self,
        pending: &PendingClarification,
        reply: &str,
    ) -> Result<Option<TurnOutcome>> {
        let lower = normalize_words(reply);
        if is_pure_cancel(reply) {
            let mut note = self.vault.get(&pending.note_id)?;
            note.status = NoteStatus::Cancelled;
            self.vault.update(&note)?;
            return Ok(Some(TurnOutcome {
                note: Some(note),
                action: RouterAction::Cancel,
                delivered: false,
                dry_run: self.config.dry_run,
                spoken_reply: "Okay, discarded.".into(),
                log_line: format!("Cancelled pending note {}", pending.note_id),
            }));
        }
        if matches!(
            lower.as_str(),
            "inbox"
                | "save"
                | "save it"
                | "save to inbox"
                | "just save it"
                | "neither"
                | "none"
                | "none of those"
                | "keep it local"
        ) {
            let note = self.vault.get(&pending.note_id)?;
            return Ok(Some(
                self.save_to_inbox(note, "Saved to your inbox.")?,
            ));
        }

        let mut chosen: Option<u32> = None;
        // 1. Ordinal pick ("first", "second", "third", "1", "2", "3").
        if let Some(idx) = parse_ordinal(&lower)
            && let Some(cand) = pending.candidates.get(idx)
        {
            chosen = Some(cand.session_number);
        }
        // 2. Explicit session number mentioned in the reply.
        if chosen.is_none() {
            let nums: Vec<u32> = lower
                .split_whitespace()
                .filter_map(|tok| tok.parse::<u32>().ok())
                .collect();
            let matching: Vec<u32> = pending
                .candidates
                .iter()
                .map(|c| c.session_number)
                .filter(|n| nums.contains(n))
                .collect();
            if matching.len() == 1 {
                chosen = Some(matching[0]);
            }
        }
        // 3. Unique keyword overlap with one candidate's project or label.
        if chosen.is_none() && lower.split_whitespace().count() <= 6 {
            let tokens: Vec<&str> = lower
                .split_whitespace()
                .filter(|t| t.len() >= 3 && !matches!(*t, "the" | "one" | "send" | "for" | "session"))
                .collect();
            if !tokens.is_empty() {
                let matching: Vec<u32> = pending
                    .candidates
                    .iter()
                    .filter(|c| {
                        let hay = format!(
                            "{} {}",
                            normalize_words(&c.project),
                            normalize_words(&c.label)
                        );
                        tokens.iter().any(|tok| hay.contains(tok))
                    })
                    .map(|c| c.session_number)
                    .collect();
                if matching.len() == 1 {
                    chosen = Some(matching[0]);
                }
            }
        }

        let Some(session_num) = chosen else {
            return Ok(None);
        };
        let note = self.vault.get(&pending.note_id)?;
        let sessions = self.plexa.list_sessions()?;
        let outcome = self.deliver_to_session(
            note,
            &sessions,
            session_num,
            1.0,
            "Confirmed by user follow-up",
        )?;
        Ok(Some(outcome))
    }
}

fn build_router_prompt(
    transcript: &str,
    sessions: &[PlexaSession],
    recent_notes: &[NoteRecord],
    current_note_id: &str,
    context_snippets: Option<&HashMap<u32, String>>,
    is_pass_two: bool,
) -> String {
    let mut prompt = String::new();
    prompt.push_str(
        "You are Jimmy, a fast local Plaud voice-note router for Ryan.\n\
         Your job: understand Ryan's spoken thought and decide which active Plexa agent session it belongs to, or whether it should be saved to his local inbox.\n\n\
         Rules:\n\
         1. Pick action=\"route\" with the matching session_number when you are confident (>= 0.75) which session Ryan is talking about.\n\
         2. Pick action=\"clarify\" (with 2-3 candidates) ONLY when multiple open sessions genuinely compete and you cannot tell them apart. ",
    );
    if is_pass_two {
        prompt.push_str(
            "This is pass 2 with recent session context included — make a final decision and leave needs_context_for empty.\n",
        );
    } else {
        prompt.push_str(
            "If 2-3 sessions look close and reading their last message would disambiguate them, list their session numbers in needs_context_for.\n",
        );
    }
    prompt.push_str(
        "3. Pick action=\"inbox\" when the thought is a personal reminder, general idea, or does not clearly match any open Plexa session.\n\
         4. Pick action=\"cancel\" if Ryan is clearly cancelling or saying never mind.\n\
         5. Pick action=\"query_waiting\" if Ryan asks what sessions are waiting on him or need his input.\n\
         6. Pick action=\"reroute_last\" (with target session_number) if Ryan asks to send or move his previous note to another session.\n\
         7. Always fill title (short 3-8 words), summary (1 concise sentence), cleaned_message (a crisp, well-structured prompt preserving all technical details from the transcript, with filler words removed), and spoken_reply (1 very short plain-text sentence suitable for TTS, no markdown or # signs).\n\n",
    );

    prompt.push_str("Active Plexa agent sessions:\n");
    prompt.push_str(&format_session_index(sessions));
    prompt.push('\n');

    if let Some(snippets) = context_snippets
        && !snippets.is_empty()
    {
        prompt.push_str("Recent last-turn snippets for candidate sessions:\n");
        let mut keys: Vec<u32> = snippets.keys().copied().collect();
        keys.sort_unstable();
        for num in keys {
            if let Some(text) = snippets.get(&num) {
                prompt.push_str(&format!("--- Session #{num} ---\n{text}\n"));
            }
        }
        prompt.push('\n');
    }

    let prior: Vec<&NoteRecord> = recent_notes
        .iter()
        .filter(|n| n.id != current_note_id && n.status != NoteStatus::Cancelled)
        .take(3)
        .collect();
    if !prior.is_empty() {
        prompt.push_str("Recent Jimmy voice notes (newest first, for follow-up references):\n");
        for n in prior {
            let target = n
                .routed_session
                .as_ref()
                .map(|t| format!(" -> #{} {}", t.session_number, t.session_title))
                .unwrap_or_default();
            let cands = if n.status == NoteStatus::Ambiguous && !n.candidates.is_empty() {
                let list: Vec<String> = n
                    .candidates
                    .iter()
                    .map(|c| format!("#{} {}", c.session_number, c.label))
                    .collect();
                format!(" [candidates: {}]", list.join(", "))
            } else {
                String::new()
            };
            prompt.push_str(&format!(
                "- [{}] ({}{}{}) {}\n",
                n.id,
                n.status.as_str(),
                target,
                cands,
                n.display_title()
            ));
        }
        prompt.push('\n');
    }

    prompt.push_str("Ryan's new voice note transcript:\n\"\"\"\n");
    prompt.push_str(transcript);
    prompt.push_str("\n\"\"\"\n");
    prompt
}

fn build_candidates(decision: &RouterDecision, sessions: &[PlexaSession]) -> Vec<CandidateTarget> {
    let mut out = Vec::new();
    for cand in &decision.candidates {
        if let Some(s) = sessions
            .iter()
            .find(|s| s.number == cand.session_number && s.is_routable())
        {
            out.push(CandidateTarget {
                session_number: s.number,
                label: if cand.label.trim().is_empty() {
                    s.display_title().to_owned()
                } else {
                    cand.label.trim().to_owned()
                },
                project: s.project_name().to_owned(),
                reason: cand.reason.clone(),
            });
        }
    }
    if out.is_empty()
        && let Some(num) = decision.session_number
        && let Some(s) = sessions
            .iter()
            .find(|s| s.number == num && s.is_routable())
    {
        out.push(CandidateTarget {
            session_number: s.number,
            label: s.display_title().to_owned(),
            project: s.project_name().to_owned(),
            reason: decision.reason.clone(),
        });
    }
    out
}

fn parse_ordinal(lower: &str) -> Option<usize> {
    let words: Vec<&str> = lower.split_whitespace().collect();
    let has = |needle: &str| words.contains(&needle);
    if has("first") || lower == "1" || lower == "one" || lower == "the first one" || lower == "number one" {
        return Some(0);
    }
    if has("second") || lower == "2" || lower == "two" || lower == "the second one" || lower == "number two" {
        return Some(1);
    }
    if has("third") || lower == "3" || lower == "three" || lower == "the third one" || lower == "number three" {
        return Some(2);
    }
    None
}

fn is_pure_cancel(text: &str) -> bool {
    let norm = normalize_words(text);
    matches!(
        norm.as_str(),
        "cancel"
            | "cancel that"
            | "never mind"
            | "nevermind"
            | "never mind that"
            | "forget it"
            | "forget that"
            | "discard"
            | "discard that"
            | "stop"
    )
}

fn normalize_words(text: &str) -> String {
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

fn clean_for_speech(text: &str) -> String {
    text.replace(['_', '/', '#'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn non_empty_or(value: &str, fallback: &str) -> String {
    let clean = clean_for_speech(value);
    if clean.is_empty() {
        fallback.to_owned()
    } else {
        clean
    }
}

fn strip_json_fence(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        return rest.trim().strip_suffix("```").unwrap_or(rest).trim();
    }
    if let Some(rest) = trimmed.strip_prefix("```") {
        return rest.trim().strip_suffix("```").unwrap_or(rest).trim();
    }
    trimmed
}

fn extract_json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    (end > start).then_some(&text[start..=end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct MockPlexa {
        sessions: Vec<PlexaSession>,
        last_messages: HashMap<u32, String>,
        sent: Arc<Mutex<Vec<(u32, String)>>>,
    }

    impl PlexaClient for MockPlexa {
        fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
            Ok(self.sessions.clone())
        }
        fn last_message(&self, session: u32, _project: Option<&str>) -> Result<Option<String>> {
            Ok(self.last_messages.get(&session).cloned())
        }
        fn send_message(&self, session: u32, _project: Option<&str>, message: &str) -> Result<()> {
            self.sent
                .lock()
                .unwrap()
                .push((session, message.to_owned()));
            Ok(())
        }
    }

    struct MockRouter {
        decisions: Mutex<Vec<RouterDecision>>,
        prompts: Arc<Mutex<Vec<String>>>,
    }

    impl MockRouter {
        fn new(decisions: Vec<RouterDecision>) -> Self {
            Self {
                decisions: Mutex::new(decisions),
                prompts: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl RouterBackend for MockRouter {
        fn model_name(&self) -> &str {
            "mock-helium"
        }
        fn decide(&self, prompt: &str) -> Result<RouterDecision> {
            self.prompts.lock().unwrap().push(prompt.to_owned());
            let mut guard = self.decisions.lock().unwrap();
            assert!(!guard.is_empty(), "unexpected extra router call");
            Ok(guard.remove(0))
        }
    }

    fn session(number: u32, project: &str, title: &str, status: &str) -> PlexaSession {
        PlexaSession {
            number,
            key: String::new(),
            name: format!("Agy {number}"),
            heading: Some(title.into()),
            title: Some(title.into()),
            agent: "agy".into(),
            status: status.into(),
            project: Some(project.into()),
            folder: Some(project.into()),
            branch: None,
            started_at: None,
            active_at: Some("2026-12-21T02:00:00Z".into()),
            asking: None,
            unread: false,
            parent: None,
            you: false,
        }
    }

    fn base_decision(action: RouterAction) -> RouterDecision {
        RouterDecision {
            action,
            session_number: None,
            confidence: 0.9,
            title: "Test note".into(),
            summary: "Summary".into(),
            cleaned_message: "Cleaned note".into(),
            spoken_reply: String::new(),
            reason: "Match".into(),
            candidates: Vec::new(),
            needs_context_for: Vec::new(),
        }
    }

    #[test]
    fn routes_confident_thought_saves_vault_and_sends_to_plexa() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let plexa = MockPlexa {
            sessions: vec![session(
                76,
                "/hq/projects/dev/games/oathproof",
                "Designing Vermintide-Style Enemies",
                "idle",
            )],
            ..MockPlexa::default()
        };
        let sent = plexa.sent.clone();
        let mut decision = base_decision(RouterAction::Route);
        decision.session_number = Some(76);
        decision.confidence = 0.93;
        decision.title = "Armored enemy heavy parry stagger".into();
        decision.cleaned_message =
            "Make armored Vermintide-style enemies stagger on heavy parries.".into();
        decision.spoken_reply = "Sent to Oathproof, Vermintide enemies.".into();

        let mut engine = PlaudEngine::new(
            vault,
            plexa,
            MockRouter::new(vec![decision]),
            PlaudConfig::default(),
        );
        let outcome = engine
            .handle_utterance(
                Some(&[120i16; 16_000]),
                "uh for those Vermintide enemies what if armored ones stagger on heavy parries",
            )
            .unwrap();
        assert!(outcome.delivered);
        assert_eq!(outcome.action, RouterAction::Route);
        assert_eq!(outcome.spoken_reply, "Sent to Oathproof, Vermintide enemies.");
        let sent_msgs = sent.lock().unwrap();
        assert_eq!(sent_msgs.len(), 1);
        assert_eq!(sent_msgs[0].0, 76);
        assert!(sent_msgs[0].1.contains("heavy parries"));
        assert!(sent_msgs[0].1.contains("Raw transcript:"));
        assert_eq!(outcome.note.unwrap().status, NoteStatus::Sent);
    }

    #[test]
    fn two_pass_context_disambiguates_before_asking_user() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let mut last = HashMap::new();
        last.insert(10, "We are balancing swarm dash cooldowns.".into());
        last.insert(23, "We are updating UI color palettes.".into());
        let plexa = MockPlexa {
            sessions: vec![
                session(10, "/hq/projects/dev/games/scrumble", "Game Rules And Swarm Ability Theory", "idle"),
                session(23, "/hq/projects/dev/games/scrumble", "Asset studio visual overhaul", "idle"),
            ],
            last_messages: last,
            ..MockPlexa::default()
        };
        let sent = plexa.sent.clone();

        let mut pass1 = base_decision(RouterAction::Clarify);
        pass1.needs_context_for = vec![10, 23];
        let mut pass2 = base_decision(RouterAction::Route);
        pass2.session_number = Some(10);
        pass2.confidence = 0.91;
        pass2.spoken_reply = "Sent to Scrumble, Swarm Ability Theory.".into();

        let router = MockRouter::new(vec![pass1, pass2]);
        let prompts = router.prompts.clone();
        let mut engine = PlaudEngine::new(vault, plexa, router, PlaudConfig::default());
        let outcome = engine
            .handle_utterance(None, "cut the dash cooldown to two seconds")
            .unwrap();
        assert!(outcome.delivered);
        assert_eq!(sent.lock().unwrap()[0].0, 10);
        assert_eq!(prompts.lock().unwrap().len(), 2);
        assert!(prompts.lock().unwrap()[1].contains("swarm dash cooldowns"));
    }

    #[test]
    fn ambiguous_note_asks_aloud_and_followup_resolves_without_second_llm_call() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let plexa = MockPlexa {
            sessions: vec![
                session(10, "/hq/projects/dev/games/scrumble", "Swarm Ability Theory", "idle"),
                session(23, "/hq/projects/dev/games/scrumble", "Visual Overhaul", "idle"),
            ],
            ..MockPlexa::default()
        };
        let sent = plexa.sent.clone();
        let mut clarify = base_decision(RouterAction::Clarify);
        clarify.confidence = 0.55;
        clarify.candidates = vec![
            RouterCandidate {
                session_number: 10,
                label: "Swarm Ability Theory".into(),
                reason: "gameplay".into(),
            },
            RouterCandidate {
                session_number: 23,
                label: "Visual Overhaul".into(),
                reason: "art".into(),
            },
        ];

        let mut engine = PlaudEngine::new(
            vault,
            plexa,
            MockRouter::new(vec![clarify]),
            PlaudConfig::default(),
        );
        let first = engine
            .handle_utterance(None, "tweak the scrumble glow")
            .unwrap();
        assert_eq!(first.action, RouterAction::Clarify);
        assert!(!first.delivered);
        assert!(engine.has_pending_clarification());

        let second = engine.handle_utterance(None, "the second one").unwrap();
        assert!(second.delivered);
        assert_eq!(sent.lock().unwrap()[0].0, 23);
        assert!(!engine.has_pending_clarification());
    }

    #[test]
    fn unmatched_thought_saves_to_inbox_and_waiting_query_reads_needs_you() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let plexa = MockPlexa {
            sessions: vec![session(
                2,
                "/hq/projects/dsh-workspace/_inbox/venueoutlook",
                "Brainstorming Unique Project Details",
                "needs_you",
            )],
            ..MockPlexa::default()
        };

        let mut inbox = base_decision(RouterAction::Inbox);
        inbox.title = "Buy coffee beans".into();
        inbox.spoken_reply = "Saved to your inbox: Buy coffee beans.".into();
        let waiting = base_decision(RouterAction::QueryWaiting);

        let mut engine = PlaudEngine::new(
            vault,
            plexa,
            MockRouter::new(vec![inbox, waiting]),
            PlaudConfig::default(),
        );
        let o1 = engine
            .handle_utterance(None, "remind me to buy coffee beans tomorrow")
            .unwrap();
        assert_eq!(o1.action, RouterAction::Inbox);
        assert_eq!(o1.note.unwrap().status, NoteStatus::Inbox);
        assert!(o1.spoken_reply.contains("Buy coffee beans"));

        let o2 = engine
            .handle_utterance(None, "what is waiting on me")
            .unwrap();
        assert_eq!(o2.action, RouterAction::QueryWaiting);
        assert!(o2.spoken_reply.contains("venueoutlook"));
        assert!(o2.spoken_reply.contains("number 2"));
    }
}
