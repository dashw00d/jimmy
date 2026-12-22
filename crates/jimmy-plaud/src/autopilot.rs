//! Auto-pilot: answering routine prompts and nudging agents that stopped early.
//!
//! There is one switch, one set of limits and one place that acts, used by the
//! live events and by the periodic sweep. The switch is a file, so it survives a
//! restart and holds for every program that shares the notes folder. A missing
//! or unreadable switch means off.
//!
//! Auto-pilot never has the user's words, so anything risky (see [`crate::risk`])
//! is held for approval, always.
use crate::{
    action_log::{ActionLog, ActionLogEntry, ActionStatus},
    approvals::{ApprovalOrigin, ApprovalStore, HeldAction},
    delivery::{DeliveryState, Dispatch},
    plexa::{PlexaClient, PlexaSession},
    prompt::{PendingPrompt, PromptDetails},
    risk, store,
    unresolved::{OpenKind, UnresolvedTracker},
    watchdog::{
        SessionWatchdogRecord, WatchdogStore, fingerprint_parts, looks_finished_at_idle_prompt,
        tail_chars,
    },
};
use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

const SWITCH_FILENAME: &str = "autopilot.json";
/// Idle agents pick a message up at once, and the voice worker waits for this.
const NUDGE_PICKUP_WAIT: Duration = Duration::from_secs(4);
const FOOTER: &str = "(Sent automatically by Jimmy's auto-pilot, not by the user. It approves nothing: ask the user before you push, merge, release, publish, deploy, delete, spend money or message anyone.)";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Setting {
    enabled: bool,
    #[serde(default)]
    changed_at: Option<DateTime<Utc>>,
    #[serde(default)]
    changed_by: String,
}

/// The one on/off setting.
#[derive(Debug, Clone)]
pub struct AutoPilotSwitch {
    path: PathBuf,
}

impl AutoPilotSwitch {
    pub fn for_vault(vault_root: &Path) -> Self {
        Self {
            path: vault_root.join(SWITCH_FILENAME),
        }
    }

    pub fn is_on(&self) -> bool {
        store::read_json::<Setting>(&self.path).is_ok_and(|s| s.enabled)
    }

    /// `changed_by` says who did it, such as "voice", "tray" or "app".
    pub fn set(&self, enabled: bool, changed_by: &str) -> Result<()> {
        store::update_json(&self.path, |setting: &mut Setting| {
            let changed = setting.enabled != enabled || setting.changed_at.is_none();
            if changed {
                *setting = Setting {
                    enabled,
                    changed_at: Some(Utc::now()),
                    changed_by: changed_by.to_owned(),
                };
            }
            Ok((changed, ()))
        })
    }
}

/// What a model decided should happen, with what it was looking at.
#[derive(Debug, Clone)]
pub enum AutoPilotStep {
    Answer {
        prompt: PromptDetails,
        option: Option<u32>,
        text: Option<String>,
    },
    Nudge {
        message: String,
        /// The reply the agent stopped with.
        last_reply: String,
    },
}

impl AutoPilotStep {
    pub(crate) fn kind(&self) -> StepKind {
        match self {
            Self::Answer { .. } => StepKind::Answer,
            Self::Nudge { .. } => StepKind::Nudge,
        }
    }

    /// Identifies what is being reacted to, so a repeat can be noticed.
    fn fingerprint(&self) -> String {
        match self {
            Self::Answer { prompt, .. } => prompt_fingerprint(prompt),
            Self::Nudge { last_reply, .. } => reply_fingerprint(last_reply),
        }
    }
}

pub(crate) fn prompt_fingerprint(prompt: &PromptDetails) -> String {
    match prompt.id {
        Some(id) => format!("prompt-{id}"),
        None => fingerprint_parts(&[&prompt.full_text()]),
    }
}

pub(crate) fn reply_fingerprint(last_reply: &str) -> String {
    fingerprint_parts(&["reply", last_reply])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoPilotOutcome {
    /// It was done. `delivered` is false when a message is still waiting.
    Acted { summary: String, delivered: bool },
    /// Something risky, waiting for the user.
    Held { id: String, spoken: String },
    /// Auto-pilot gave up on this one; the user has to look.
    Escalated { reason: String, spoken: String },
    /// Nothing was done, and nobody needs to hear about it.
    Skipped { reason: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepKind {
    Answer,
    Nudge,
}

/// Why auto-pilot has to stop acting on this session for now.
pub(crate) fn limit_reached(
    record: &SessionWatchdogRecord,
    kind: StepKind,
    fingerprint: &str,
    now: DateTime<Utc>,
) -> Option<String> {
    let since = |times: &[String], secs: i64| {
        times
            .iter()
            .filter_map(|t| DateTime::parse_from_rfc3339(t).ok())
            .filter(|t| (now - t.with_timezone(&Utc)).num_seconds() < secs)
            .count()
    };
    let same = !fingerprint.is_empty() && record.last_acted_on == fingerprint;
    match kind {
        StepKind::Answer => {
            // Asking the same thing right after an answer means it didn't take.
            // A prompt with an ID is never legitimately asked twice.
            let again = same
                && (fingerprint.starts_with("prompt-") || since(&record.recent_answers, 120) > 0);
            if again {
                return Some("it keeps asking the same thing after I answered".into());
            }
            (since(&record.recent_answers, 600) >= 5 || since(&record.recent_answers, 28_800) >= 60)
                .then(|| "it asked for permission too many times in a short while".into())
        }
        StepKind::Nudge => {
            if same && record.same_acted_count >= 2 {
                return Some("two nudges didn't get it any further".into());
            }
            (since(&record.recent_pokes, 3_600) >= 4 || since(&record.recent_pokes, 28_800) >= 12)
                .then(|| "it keeps stopping, and I've nudged it often enough".into())
        }
    }
}

/// Everything auto-pilot does goes through [`AutoPilot::act`].
#[derive(Debug, Clone)]
pub struct AutoPilot {
    vault_root: PathBuf,
    switch: AutoPilotSwitch,
    records: WatchdogStore,
}

impl AutoPilot {
    pub fn for_vault(vault_root: &Path) -> Self {
        Self {
            vault_root: vault_root.to_path_buf(),
            switch: AutoPilotSwitch::for_vault(vault_root),
            records: WatchdogStore::for_vault(vault_root),
        }
    }

    pub fn is_on(&self) -> bool {
        self.switch.is_on()
    }

    /// Checks one decision against the switch, the live session, the risk gate and
    /// the limits, in that order, then carries it out. `session` is the session as
    /// it was when the decision was made.
    pub fn act<P: PlexaClient + ?Sized>(
        &self,
        plexa: &P,
        session: &PlexaSession,
        step: AutoPilotStep,
        reason: &str,
    ) -> AutoPilotOutcome {
        let skip = |reason: String| AutoPilotOutcome::Skipped { reason };
        if !self.is_on() {
            return skip("auto-pilot is off".into());
        }
        let live = match plexa.list_sessions() {
            Ok(all) => {
                if let Err(err) = self.records.migrate(&all) {
                    return skip(format!("the limits couldn't be read: {err:#}"));
                }
                all.into_iter().find(|s| s.stable_key() == session.stable_key())
            }
            Err(err) => return skip(format!("Plexa didn't answer: {err:#}")),
        };
        let Some(live) = live else {
            return skip("the session was closed".into());
        };
        if let Some(why) = moved_on(plexa, session, &live, &step) {
            return skip(why);
        }

        let mut risks = risk::RiskAssessment::default();
        let action = match &step {
            AutoPilotStep::Answer {
                prompt,
                option,
                text,
            } => {
                if text.is_none() && option.is_none_or(|n| prompt.option(n).is_none()) {
                    return self.escalate(&live, "it's asking something I can't answer for you");
                }
                if prompt.is_cut() {
                    return self.escalate(&live, "it wants approval for something I can't see in full");
                }
                HeldAction::answer(&live, prompt.clone(), *option, text.clone())
            }
            AutoPilotStep::Nudge {
                message,
                last_reply,
            } => {
                // "Go ahead" after "Shall I push this?" is a push.
                risks.merge(risk::assess(&tail_chars(last_reply, 500)));
                HeldAction::send(&live, format!("[Jimmy Auto-Pilot]\n{}", message.trim()), false)
            }
        };
        risks.merge(action.assess());
        if risks.is_risky() {
            return self.hold(&live, action, &risks, reason);
        }

        match self.reserve(&live, &step) {
            Ok(None) => {}
            Ok(Some(why)) => return self.escalate(&live, &why),
            Err(err) => return skip(format!("the limits couldn't be checked: {err:#}")),
        }
        match action {
            HeldAction::Answer { option, text, .. } => {
                let project = live.project_dir();
                if let Err(err) =
                    plexa.answer_session(live.number, project, option, text.as_deref())
                {
                    return self.escalate(&live, &format!("my answer didn't go through: {err:#}"));
                }
                let command = match (option, &text) {
                    (_, Some(_)) => format!("plexa answer {} --text", live.number),
                    (n, None) => format!("plexa answer {} {}", live.number, n.unwrap_or_default()),
                };
                self.acted(&live, reason, command, ActionStatus::Sent, true)
            }
            HeldAction::Send { message, .. } => {
                let message = format!("{message}\n\n{FOOTER}");
                let sent = Dispatch::send(plexa, live.number, live.project_dir(), &message)
                    .map(|mut d| d.settle(plexa, NUDGE_PICKUP_WAIT));
                match sent {
                    Ok(delivery) if delivery.state == DeliveryState::NotPickedUp => {
                        self.escalate(&live, &delivery.spoken(live.number))
                    }
                    Ok(delivery) => self.acted(
                        &live,
                        reason,
                        format!("plexa send {} -", live.number),
                        delivery.action_status(),
                        delivery.is_picked_up(),
                    ),
                    Err(err) => self.escalate(&live, &format!("I couldn't nudge it: {err:#}")),
                }
            }
            _ => unreachable!("auto-pilot only answers and sends"),
        }
    }

    /// Leaves a session to the user: listed as unresolved until it moves on, and
    /// worth saying once.
    pub fn escalate(&self, session: &PlexaSession, reason: &str) -> AutoPilotOutcome {
        let reason = reason.trim().trim_end_matches('.').to_owned();
        let _ = UnresolvedTracker::for_vault(&self.vault_root).record_open_for(
            session,
            &reason,
            OpenKind::Escalation,
        );
        self.log(session, &reason, Vec::new(), ActionStatus::Answered);
        AutoPilotOutcome::Escalated {
            spoken: format!("{} needs you: {reason}.", spoken_name(session)),
            reason,
        }
    }

    fn hold(
        &self,
        session: &PlexaSession,
        action: HeldAction,
        risks: &risk::RiskAssessment,
        reason: &str,
    ) -> AutoPilotOutcome {
        let log_id = self.log(session, reason, Vec::new(), ActionStatus::AwaitingApproval);
        let held = ApprovalStore::for_vault(&self.vault_root).hold(
            action,
            risks.kinds(),
            ApprovalOrigin::AutoPilot,
            Some(&log_id),
        );
        match held {
            Ok(approval) => {
                // Outlives the approval, in case nobody is around for ten minutes.
                let _ = UnresolvedTracker::for_vault(&self.vault_root).record_open_for(
                    session,
                    &approval.description,
                    OpenKind::Escalation,
                );
                AutoPilotOutcome::Held {
                    id: approval.id.clone(),
                    spoken: approval.ask(),
                }
            }
            Err(err) => self.escalate(
                session,
                &format!("it wants to {}, and I couldn't save the question: {err:#}", risks.spoken()),
            ),
        }
    }

    fn acted(
        &self,
        session: &PlexaSession,
        reason: &str,
        command: String,
        status: ActionStatus,
        delivered: bool,
    ) -> AutoPilotOutcome {
        self.log(session, reason, vec![command], status);
        if delivered {
            let _ = UnresolvedTracker::for_vault(&self.vault_root)
                .mark_acted_on(session.number, &format!("Auto-pilot: {reason}"));
        }
        AutoPilotOutcome::Acted {
            summary: reason.to_owned(),
            delivered,
        }
    }

    /// Counts the step against the limits, or says why it may not happen. Done
    /// under the lock, so two programs can't both take the last one.
    fn reserve(&self, session: &PlexaSession, step: &AutoPilotStep) -> Result<Option<String>> {
        let now = Utc::now();
        let (kind, fingerprint) = (step.kind(), step.fingerprint());
        self.records.update(|state| {
            let record = state.record_mut(session, now);
            if let Some(why) = limit_reached(record, kind, &fingerprint, now) {
                return Some(why);
            }
            record.same_acted_count = if record.last_acted_on == fingerprint {
                record.same_acted_count.saturating_add(1)
            } else {
                1
            };
            record.last_acted_on = fingerprint;
            let at = now.to_rfc3339();
            match kind {
                StepKind::Answer => record.recent_answers.push(at),
                StepKind::Nudge => {
                    record.last_poked_at = Some(at.clone());
                    record.recent_pokes.push(at);
                }
            }
            None
        })
    }

    fn log(
        &self,
        session: &PlexaSession,
        reason: &str,
        commands: Vec<String>,
        status: ActionStatus,
    ) -> String {
        let id = ActionLogEntry::new_id("auto");
        let mut entry = ActionLogEntry::new_user_request(&id, &format!("[AUTO-PILOT] {reason}"));
        entry.id = id.clone();
        entry.note_id = None;
        entry.status = status;
        entry.target_sessions = vec![session.number];
        entry.project = Some(session.project_name().to_owned());
        entry.commands = commands;
        entry.reply = Some(reason.to_owned());
        let _ = ActionLog::for_vault(&self.vault_root).upsert(entry);
        id
    }
}

fn spoken_name(session: &PlexaSession) -> String {
    format!(
        "{}, {}, session {},",
        session.project_name().replace(['_', '-'], " "),
        session.display_title(),
        session.number
    )
    .trim_end_matches(',')
    .to_owned()
}

/// Whether the session changed while the model was thinking.
fn moved_on<P: PlexaClient + ?Sized>(
    plexa: &P,
    judged: &PlexaSession,
    live: &PlexaSession,
    step: &AutoPilotStep,
) -> Option<String> {
    match step {
        AutoPilotStep::Answer { prompt, .. } => {
            match plexa.pending_prompt(live.number, live.project_dir()) {
                Ok(PendingPrompt::Asking(now)) if now.same_prompt(prompt) => None,
                Ok(PendingPrompt::Asking(_)) => Some("it's asking something else now".into()),
                Ok(PendingPrompt::None) => Some("it isn't asking anymore".into()),
                Ok(PendingPrompt::Unknown(why)) => Some(format!("its question can't be read: {why}")),
                Err(err) => Some(format!("its question can't be read: {err:#}")),
            }
        }
        AutoPilotStep::Nudge { .. } if live.active_at != judged.active_at => {
            Some("it did something in the meantime".into())
        }
        AutoPilotStep::Nudge { .. } if live.is_working() => {
            // Plexa can show a finished agent as working while a shell it started
            // is still open. Only its screen tells.
            let screen = plexa.screen_tail(live.number, live.project_dir(), 24).ok().flatten();
            let finished = judged.is_working()
                && screen.is_some_and(|s| looks_finished_at_idle_prompt(&s));
            (!finished).then(|| "it's working again".into())
        }
        AutoPilotStep::Nudge { .. } => {
            (live.status != "idle").then(|| format!("it's {} now", live.status))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{FakePlexa, command_prompt, session};

    struct Fixture {
        dir: tempfile::TempDir,
        pilot: AutoPilot,
        plexa: FakePlexa,
        session: PlexaSession,
    }

    fn setup(status: &str) -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        AutoPilotSwitch::for_vault(dir.path()).set(true, "test").unwrap();
        let session = session(30, status, Utc::now());
        Fixture {
            pilot: AutoPilot::for_vault(dir.path()),
            plexa: FakePlexa::with(vec![session.clone()]),
            session,
            dir,
        }
    }

    impl Fixture {
        fn nudge(&self, message: &str, last_reply: &str) -> AutoPilotOutcome {
            let step = AutoPilotStep::Nudge {
                message: message.into(),
                last_reply: last_reply.into(),
            };
            self.pilot.act(&self.plexa, &self.session, step, "It stopped early")
        }

        fn answer(&self, prompt: serde_json::Value, option: Option<u32>) -> AutoPilotOutcome {
            self.plexa.ask(30, prompt);
            let seen = self.plexa.pending_prompt(30, None).unwrap();
            let step = AutoPilotStep::Answer {
                prompt: seen.details().unwrap().clone(),
                option,
                text: None,
            };
            self.pilot.act(&self.plexa, &self.session, step, "Routine check")
        }

        fn open_items(&self) -> usize {
            UnresolvedTracker::for_vault(self.dir.path()).open_count()
        }
    }

    #[test]
    fn off_is_the_default_survives_a_restart_and_stops_everything() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!AutoPilotSwitch::for_vault(dir.path()).is_on());
        let f = setup("needs_you");
        let switch = AutoPilotSwitch::for_vault(f.dir.path());
        assert!(switch.is_on());
        switch.set(false, "voice").unwrap();
        // A new process reads the same file.
        assert!(!AutoPilot::for_vault(f.dir.path()).is_on());
        assert!(matches!(
            f.answer(command_prompt(1, "cargo test"), Some(1)),
            AutoPilotOutcome::Skipped { .. }
        ));
        assert!(matches!(f.nudge("Keep going", ""), AutoPilotOutcome::Skipped { .. }));
        assert!(f.plexa.state().answered.is_empty() && f.plexa.state().sent.is_empty());

        std::fs::write(f.dir.path().join(SWITCH_FILENAME), "{oops").unwrap();
        assert!(!switch.is_on());
    }

    #[test]
    fn routine_prompts_are_answered_and_risky_ones_wait_for_the_user() {
        let f = setup("needs_you");
        assert!(matches!(
            f.answer(command_prompt(1, "cargo test"), Some(1)),
            AutoPilotOutcome::Acted { delivered: true, .. }
        ));
        assert_eq!(f.plexa.state().answered, vec![(30, Some(1), None)]);

        // A push hidden behind a harmless-looking start.
        let held = f.answer(command_prompt(2, "cargo build && git push origin main"), Some(1));
        let AutoPilotOutcome::Held { id, spoken } = held else {
            panic!("{held:?}");
        };
        assert!(spoken.contains("push"), "{spoken}");
        assert_eq!(f.plexa.state().answered.len(), 1);
        assert_eq!(f.open_items(), 1);
        let approvals = ApprovalStore::for_vault(f.dir.path());
        assert!(!approvals.approve(&id, &f.plexa).unwrap().failed);
        assert_eq!(f.plexa.state().answered.len(), 2);
        assert_eq!(f.open_items(), 0);
    }

    #[test]
    fn no_choice_means_the_user_is_asked_not_option_one() {
        let f = setup("needs_you");
        for option in [None, Some(7)] {
            let outcome = f.answer(command_prompt(1, "cargo test"), option);
            assert!(matches!(outcome, AutoPilotOutcome::Escalated { .. }), "{outcome:?}");
        }
        assert!(f.plexa.state().answered.is_empty());
        assert_eq!(f.open_items(), 1);
    }

    #[test]
    fn go_ahead_after_shall_i_push_is_held() {
        let f = setup("idle");
        let outcome = f.nudge("Go ahead and finish.", "All green. Shall I push it to main?");
        let AutoPilotOutcome::Held { id, .. } = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(f.open_items(), 1);
        // Saying no settles it.
        ApprovalStore::for_vault(f.dir.path()).deny(&id).unwrap();
        assert_eq!(f.open_items(), 0);
        assert!(f.plexa.state().sent.is_empty());
    }

    #[test]
    fn nudges_say_who_sent_them_and_stop_when_they_do_not_help() {
        let f = setup("idle");
        for _ in 0..2 {
            let outcome = f.nudge("Why did you stop? Fix the stairs.", "Next I'll fix the stairs.");
            assert!(matches!(outcome, AutoPilotOutcome::Acted { .. }), "{outcome:?}");
            f.plexa.state().sessions = vec![f.session.clone()];
        }
        let sent = f.plexa.state().sent.clone();
        assert!(sent[0].1.contains("not by the user"), "{}", sent[0].1);
        // The third time is for the user, out loud.
        let AutoPilotOutcome::Escalated { spoken, .. } =
            f.nudge("Fix the stairs.", "Next I'll fix the stairs.")
        else {
            panic!("must escalate");
        };
        assert!(spoken.contains("session 30 needs you"), "{spoken}");
        assert_eq!(f.plexa.state().sent.len(), 2);
        assert_eq!(f.open_items(), 1);
    }

    #[test]
    fn a_session_that_moved_on_is_left_alone() {
        let f = setup("idle");
        f.plexa.state().sessions[0].active_at = Some((Utc::now() + chrono::Duration::seconds(5)).to_rfc3339());
        assert!(matches!(f.nudge("Keep going", ""), AutoPilotOutcome::Skipped { .. }));
        f.plexa.state().sessions = vec![session(31, "idle", Utc::now())];
        assert!(matches!(f.nudge("Keep going", ""), AutoPilotOutcome::Skipped { .. }));
        assert!(f.plexa.state().sent.is_empty());
    }

    #[test]
    fn limits_hold_across_restarts_and_repeated_prompts() {
        let f = setup("needs_you");
        // The same text under new IDs is a new question.
        for id in 1..=5 {
            let outcome = f.answer(command_prompt(id, "cargo test"), Some(1));
            assert!(matches!(outcome, AutoPilotOutcome::Acted { .. }), "{id}: {outcome:?}");
        }
        let restarted = Fixture {
            pilot: AutoPilot::for_vault(f.dir.path()),
            ..f
        };
        let outcome = restarted.answer(command_prompt(6, "cargo test"), Some(1));
        assert!(matches!(outcome, AutoPilotOutcome::Escalated { .. }), "{outcome:?}");

        let f = setup("needs_you");
        assert!(matches!(f.answer(command_prompt(9, "ls"), Some(1)), AutoPilotOutcome::Acted { .. }));
        assert!(matches!(f.answer(command_prompt(9, "ls"), Some(1)), AutoPilotOutcome::Escalated { .. }));
    }
}
