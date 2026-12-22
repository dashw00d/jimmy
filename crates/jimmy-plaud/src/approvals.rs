//! Risky actions waiting for the user's yes.
//!
//! When something risky (see [`crate::risk`]) was not asked for by the user's own
//! words, it is written down here exactly as it would have run, described in one
//! sentence, and left alone until someone approves or denies it. Approving runs
//! that action and nothing else. The store is a file, so the voice worker, the
//! app and the command line all see the same list.
//!
//! By voice, only the word "confirm" (or "confirmed") approves, and only in a
//! turn where the user clearly called Jimmy. What Jimmy says when he asks can
//! never approve anything if his own microphone picks it up.
use crate::{
    action_log::{ActionLog, ActionLogEntry, ActionStatus},
    delivery::{DEFAULT_PICKUP_WAIT, Dispatch},
    dual_agent::ActionTask,
    operator::first_line_short,
    plexa::{
        DEFAULT_INTERRUPT_POLL, DEFAULT_INTERRUPT_WAIT, PlexaClient, PlexaSession,
        interrupt_and_dispatch, run_with_input,
    },
    prompt::{PendingPrompt, PromptDetails},
    risk::{self, RiskAssessment, RiskKind, TurnTrust, spoken_kinds},
    store,
    unresolved::UnresolvedTracker,
};
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

const APPROVALS_FILENAME: &str = "approvals.json";
/// Set for everything Action Jimmy runs. Approving from in there is refused.
pub const GUARD_CONTEXT_ENV: &str = "JIMMY_GUARD_CONTEXT";
/// Long enough to walk back into the room, short enough to remember the question.
const APPROVAL_TTL_MINS: i64 = 10;
/// A bare "yes" or "no" only refers to a question asked this recently.
const JUST_ASKED_SECS: i64 = 120;
const KEEP_DECIDED: usize = 50;
const REPLACED: &str = "A newer request took its place.";
/// How a question about a held action ends when it is spoken. It must not
/// contain words that would approve one.
pub const HOW_TO_CONFIRM: &str = "I need your confirmation for that. Say my name with it.";
const COMMAND_TIMEOUT: Duration = Duration::from_secs(300);

/// Exactly what will run once approved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HeldAction {
    Send {
        session: u32,
        session_key: String,
        project: Option<String>,
        message: String,
        interrupt: bool,
        replace_queued: bool,
    },
    Answer {
        session: u32,
        session_key: String,
        project: Option<String>,
        /// The prompt as it was judged. If the session shows a different one by
        /// the time of the approval, nothing is answered.
        prompt: PromptDetails,
        option: Option<u32>,
        text: Option<String>,
    },
    /// A task for Action Jimmy's model, which runs it with these risks allowed.
    Task { task: Box<ActionTask> },
    /// A command Action Jimmy tried to run.
    Command {
        argv: Vec<String>,
        cwd: PathBuf,
        stdin: Option<String>,
    },
    /// A shell line Action Jimmy tried to run.
    Shell { command: String, cwd: PathBuf },
}

impl HeldAction {
    pub fn send(session: &PlexaSession, message: String, interrupt: bool) -> Self {
        Self::Send {
            session: session.number,
            session_key: session.stable_key(),
            project: session.project_dir().map(str::to_owned),
            message,
            interrupt,
            replace_queued: false,
        }
    }

    pub fn answer(
        session: &PlexaSession,
        prompt: PromptDetails,
        option: Option<u32>,
        text: Option<String>,
    ) -> Self {
        Self::Answer {
            session: session.number,
            session_key: session.stable_key(),
            project: session.project_dir().map(str::to_owned),
            prompt,
            option,
            text,
        }
    }

    pub fn assess(&self) -> RiskAssessment {
        match self {
            Self::Send { message, .. } => risk::assess(message),
            Self::Answer {
                prompt,
                option,
                text,
                ..
            } => prompt.risk_of(*option, text.as_deref()),
            // Looking is safe, and the commands used for it are checked one by one.
            Self::Task { task } if task.action == "inspect" => RiskAssessment::default(),
            Self::Task { task } => {
                let mut out = risk::assess(&task.instruction);
                if let Some(text) = &task.text {
                    out.merge(risk::assess(text));
                }
                out
            }
            Self::Command { argv, stdin, .. } => {
                let mut out = risk::assess_argv(argv);
                if let Some(text) = stdin
                    && argv.first().is_some_and(|p| is_plexa(p))
                {
                    out.merge(risk::assess(text));
                }
                out
            }
            Self::Shell { command, .. } => risk::assess_command(command),
        }
    }

    pub fn session(&self) -> Option<u32> {
        match self {
            Self::Send { session, .. } | Self::Answer { session, .. } => Some(*session),
            Self::Task { task } => task.target_session,
            Self::Command { .. } | Self::Shell { .. } => None,
        }
    }

    fn describe(&self, risks: &BTreeSet<RiskKind>) -> String {
        let would = spoken_kinds(risks);
        match self {
            Self::Send { session, .. } => {
                format!("That message would have session {session} {would}.")
            }
            Self::Answer {
                session, prompt, ..
            } => format!(
                "Session {session} wants to {}, which would {would}.",
                prompt.headline().trim_end_matches(['?', '.'])
            ),
            Self::Task { task } => match task.target_session {
                Some(n) => format!("That would {would} in session {n}."),
                None => format!(
                    "That would {would}: {}.",
                    first_line_short(&task.instruction, 90).trim_end_matches('.')
                ),
            },
            Self::Command { .. } | Self::Shell { .. } => format!(
                "I'd have to run {}, which would {would}.",
                first_line_short(&self.detail(), 90)
            ),
        }
    }

    /// The whole action, for a screen.
    pub fn detail(&self) -> String {
        match self {
            Self::Send { message, .. } => message.clone(),
            Self::Answer {
                prompt,
                option,
                text,
                ..
            } => {
                let choice = match (text, option.and_then(|n| prompt.option(n))) {
                    (Some(text), _) => format!("\"{text}\""),
                    (None, Some(picked)) => picked.label.clone(),
                    (None, None) => format!("option {}", option.unwrap_or_default()),
                };
                format!("{}\nAnswer: {choice}", prompt.full_text())
            }
            Self::Task { task } => task.instruction.clone(),
            Self::Command { argv, stdin, .. } => {
                let line = argv
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        if i == 0 {
                            a.rsplit('/').next().unwrap_or(a).to_owned()
                        } else if a.contains(char::is_whitespace) || a.is_empty() {
                            format!("'{a}'")
                        } else {
                            a.clone()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                match stdin {
                    Some(text) => format!("{line}\n{text}"),
                    None => line,
                }
            }
            Self::Shell { command, .. } => command.clone(),
        }
    }
}

fn is_plexa(program: &str) -> bool {
    program.rsplit(['/', '\\']).next().unwrap_or(program).starts_with("plexa")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalOrigin {
    /// Something the user asked for out loud or in the app.
    User,
    AutoPilot,
    /// A command Action Jimmy came up with while working on a task.
    ActionJimmy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalState {
    Pending,
    /// Approved and running, or waiting for Action Jimmy to pick it up.
    Approved,
    Done,
    Failed,
    Denied,
    Expired,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingApproval {
    pub id: String,
    pub created_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    pub origin: ApprovalOrigin,
    pub risks: BTreeSet<RiskKind>,
    /// One sentence for speech.
    pub description: String,
    /// The full message, prompt or command, for a screen.
    pub detail: String,
    pub action: HeldAction,
    pub state: ApprovalState,
    #[serde(default)]
    pub result: Option<String>,
    #[serde(default)]
    pub decided_at: Option<DateTime<Utc>>,
    /// The action-log row to update once this is decided.
    #[serde(default)]
    pub log_id: Option<String>,
}

impl PendingApproval {
    /// What to say when asking. Never contains a phrase that would approve it.
    pub fn ask(&self) -> String {
        let who = match self.origin {
            ApprovalOrigin::AutoPilot => " Auto-pilot leaves that to you.",
            _ => "",
        };
        format!("{}{who} {HOW_TO_CONFIRM}", self.description)
    }

    fn is_open(&self, now: DateTime<Utc>) -> bool {
        self.state == ApprovalState::Pending && now < self.expires_at
    }
}

/// What came of an approval.
pub struct ApprovalOutcome {
    pub approval: PendingApproval,
    /// One sentence about what happened.
    pub spoken: String,
    pub failed: bool,
    /// The message, if it hasn't been picked up yet and is worth following.
    pub dispatch: Option<Dispatch>,
}

/// What the user's words mean for the actions waiting right now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceApproval {
    /// They are about something else.
    NotAnApproval,
    Approve(String),
    Deny(Vec<String>),
    /// A yes without the word that counts.
    NeedsConfirmWord,
    /// The right word, in a turn that may not have been meant for Jimmy.
    NeedsName,
    /// More than one action could be meant, or none that is waiting.
    Ambiguous,
}

#[derive(Clone, Debug)]
pub struct ApprovalStore {
    path: PathBuf,
    vault_root: PathBuf,
}

impl ApprovalStore {
    pub fn for_vault(vault_root: &Path) -> Self {
        Self {
            path: vault_root.join(APPROVALS_FILENAME),
            vault_root: vault_root.to_path_buf(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The gate. `None` means go ahead; otherwise the action is on hold and must
    /// not be carried out. On an error it must not be carried out either.
    pub fn check(
        &self,
        action: HeldAction,
        allowed: &BTreeSet<RiskKind>,
        origin: ApprovalOrigin,
        log_id: Option<&str>,
    ) -> Result<Option<PendingApproval>> {
        let missing = risk::uncovered(&action.assess(), allowed);
        if missing.is_empty() {
            return Ok(None);
        }
        self.hold(action, missing, origin, log_id).map(Some)
    }

    /// Puts an action on hold. The same action asked for again stays one entry.
    /// The same kind of thing for the same session replaces what waited, since
    /// "confirm" could mean either and must never do both.
    pub fn hold(
        &self,
        action: HeldAction,
        risks: BTreeSet<RiskKind>,
        origin: ApprovalOrigin,
        log_id: Option<&str>,
    ) -> Result<PendingApproval> {
        let now = Utc::now();
        let expires_at = now + ChronoDuration::minutes(APPROVAL_TTL_MINS);
        let (approval, replaced) = self.update(|all| {
            if let Some(same) = all.iter_mut().find(|a| a.is_open(now) && a.action == action) {
                same.expires_at = expires_at;
                return Ok((true, (same.clone(), Vec::new())));
            }
            let mut replaced = Vec::new();
            for old in all.iter_mut().filter(|a| {
                a.is_open(now)
                    && a.origin == origin
                    && a.risks == risks
                    && action.session().is_some()
                    && a.action.session() == action.session()
                    && std::mem::discriminant(&a.action) == std::mem::discriminant(&action)
            }) {
                old.state = ApprovalState::Denied;
                old.decided_at = Some(now);
                old.result = Some(REPLACED.into());
                replaced.push(old.clone());
            }
            let approval = PendingApproval {
                id: ActionLogEntry::new_id("ok"),
                created_at: now,
                expires_at,
                origin,
                description: action.describe(&risks),
                detail: action.detail(),
                risks,
                action,
                state: ApprovalState::Pending,
                result: None,
                decided_at: None,
                log_id: log_id.map(str::to_owned),
            };
            all.push(approval.clone());
            let decided = all.iter().filter(|a| a.state != ApprovalState::Pending).count();
            let mut drop = decided.saturating_sub(KEEP_DECIDED);
            all.retain(|a| {
                let old = drop > 0 && a.state != ApprovalState::Pending;
                drop -= usize::from(old);
                !old
            });
            Ok((true, (approval, replaced)))
        })?;
        for old in &replaced {
            self.update_log(old, ActionStatus::Cancelled, REPLACED);
        }
        Ok(approval)
    }

    /// Everything waiting for a decision, oldest first.
    pub fn pending(&self) -> Result<Vec<PendingApproval>> {
        let now = Utc::now();
        let all: Vec<PendingApproval> = store::read_json(&self.path)?;
        if all.iter().any(|a| a.state == ApprovalState::Pending && !a.is_open(now)) {
            self.expire(now)?;
        }
        Ok(all.into_iter().filter(|a| a.is_open(now)).collect())
    }

    /// Waiting and recently decided approvals, newest first.
    pub fn list(&self) -> Result<Vec<PendingApproval>> {
        self.pending()?;
        let mut all: Vec<PendingApproval> = store::read_json(&self.path)?;
        all.reverse();
        Ok(all)
    }

    /// Handles a turn that decides about something on hold, start to finish: for
    /// the chat, the command line and the simple router. Returns the reply and
    /// whether the exchange is over, or `None` when the turn is about something
    /// else.
    pub fn decide<P: PlexaClient + ?Sized>(
        &self,
        words: &str,
        trust: TurnTrust,
        plexa: &P,
    ) -> Result<Option<(String, bool)>> {
        let read = self.resolve_voice(words, trust)?;
        if let VoiceApproval::Approve(id) = &read {
            let spoken = match self.approve(id, plexa) {
                Ok(done) => done.spoken,
                Err(err) => format!("I couldn't do that: {err:#}."),
            };
            return Ok(Some((spoken, true)));
        }
        self.reply_to(&read)
    }

    /// What Action Jimmy ran into while working on something since `start`.
    pub fn held_since(&self, start: DateTime<Utc>) -> Result<Vec<PendingApproval>> {
        let ttl = ChronoDuration::minutes(APPROVAL_TTL_MINS);
        let mut pending = self.pending()?;
        // Asking again for the same thing only moves the expiry.
        pending.retain(|a| a.origin == ApprovalOrigin::ActionJimmy && a.expires_at - ttl >= start);
        Ok(pending)
    }

    /// The waiting actions as context for a model. Empty when there are none.
    pub fn format_for_prompt(&self) -> String {
        let pending = self.pending().unwrap_or_default();
        if pending.is_empty() {
            return String::new();
        }
        let lines: Vec<String> = pending
            .iter()
            .map(|a| format!("  - {}\n", a.description))
            .collect();
        format!(
            "HELD FOR APPROVAL (not done; only the user can approve or deny these):\n{}",
            lines.concat()
        )
    }

    /// Carries out the denials in `read` and says what to reply, and whether that
    /// ends the exchange. `None` when the words were about something else. The
    /// caller runs approvals, because they can take a while.
    pub fn reply_to(&self, read: &VoiceApproval) -> Result<Option<(String, bool)>> {
        Ok(Some(match read {
            VoiceApproval::NotAnApproval => return Ok(None),
            VoiceApproval::Approve(_) => ("Okay, going ahead.".into(), true),
            VoiceApproval::Deny(ids) => {
                for id in ids {
                    self.deny(id)?;
                }
                ("Okay, I won't do that.".into(), true)
            }
            VoiceApproval::NeedsConfirmWord => (
                format!("A yes isn't enough here. {HOW_TO_CONFIRM}"),
                false,
            ),
            VoiceApproval::NeedsName => ("If that was for me, say it again with my name.".into(), false),
            VoiceApproval::Ambiguous => {
                let waiting: Vec<String> =
                    self.pending()?.into_iter().map(|a| a.description).collect();
                let which = match waiting.len() {
                    1 => "That doesn't match what's waiting.",
                    _ => "Which one do you mean?",
                };
                (format!("{which} {}", waiting.join(" ")), false)
            }
        }))
    }

    pub fn get(&self, id: &str) -> Result<Option<PendingApproval>> {
        Ok(self.list()?.into_iter().find(|a| a.id == id))
    }

    /// Approves and carries out one held action, once, however many callers try.
    /// Blocks until it is done; a message waits a few seconds to be picked up.
    pub fn approve<P: PlexaClient + ?Sized>(&self, id: &str, plexa: &P) -> Result<ApprovalOutcome> {
        if std::env::var_os(GUARD_CONTEXT_ENV).is_some() {
            bail!("Action Jimmy can't approve his own actions; only the user can");
        }
        let approval = self.claim(id)?;
        let done = self.run(&approval, plexa);
        let (state, spoken, failed, dispatch) = match done {
            Ok(Ran::Done(spoken, dispatch)) => (ApprovalState::Done, spoken, false, dispatch),
            // Action Jimmy's worker collects it.
            Ok(Ran::HandedOver(spoken)) => (ApprovalState::Approved, spoken, false, None),
            Ok(Ran::TryAgain(spoken)) => (ApprovalState::Pending, spoken, true, None),
            Err(err) => (ApprovalState::Failed, format!("That didn't work: {err:#}"), true, None),
        };
        let approval = self.settle(id, state, Some(&spoken))?;
        Ok(ApprovalOutcome {
            approval,
            spoken,
            failed,
            dispatch,
        })
    }

    pub fn deny(&self, id: &str) -> Result<PendingApproval> {
        let now = Utc::now();
        let denied = self.update(|all| {
            let found = all
                .iter_mut()
                .find(|a| a.id == id)
                .with_context(|| format!("there is no held action {id}"))?;
            if found.state != ApprovalState::Pending {
                bail!("that was already decided");
            }
            found.state = ApprovalState::Denied;
            found.decided_at = Some(now);
            Ok((true, found.clone()))
        })?;
        self.update_log(&denied, ActionStatus::Cancelled, "You said no.");
        // Auto-pilot listed the session as waiting for this decision.
        if denied.origin == ApprovalOrigin::AutoPilot
            && let (Some(session), Some(root)) = (denied.action.session(), self.path.parent())
        {
            let _ = UnresolvedTracker::for_vault(root).mark_acted_on(session, "You said no.");
        }
        Ok(denied)
    }

    /// Tasks approved from anywhere, for Action Jimmy's worker to run now.
    /// One that was approved while Jimmy wasn't running, long ago, is dropped.
    pub fn take_approved_tasks(&self) -> Result<Vec<ActionTask>> {
        let oldest = Utc::now() - ChronoDuration::minutes(APPROVAL_TTL_MINS);
        let is_ready = |a: &PendingApproval| {
            a.state == ApprovalState::Approved && matches!(a.action, HeldAction::Task { .. })
        };
        let all: Vec<PendingApproval> = store::read_json(&self.path)?;
        if !all.iter().any(is_ready) {
            return Ok(Vec::new());
        }
        self.update(|all| {
            let mut tasks = Vec::new();
            for a in all.iter_mut().filter(|a| is_ready(a)) {
                if a.decided_at.is_none_or(|at| at < oldest) {
                    a.state = ApprovalState::Expired;
                    continue;
                }
                a.state = ApprovalState::Done;
                if let HeldAction::Task { task } = &a.action {
                    let mut task = (**task).clone();
                    task.approved_risks.extend(&a.risks);
                    tasks.push(task);
                }
            }
            Ok((true, tasks))
        })
    }

    /// Reads the user's words as a decision about what is waiting.
    pub fn resolve_voice(&self, words: &str, trust: TurnTrust) -> Result<VoiceApproval> {
        let pending = self.pending()?;
        Ok(resolve_words(words, trust, &pending, Utc::now()))
    }

    fn claim(&self, id: &str) -> Result<PendingApproval> {
        let now = Utc::now();
        self.update(|all| {
            let found = all
                .iter_mut()
                .find(|a| a.id == id)
                .with_context(|| format!("there is no held action {id}"))?;
            match found.state {
                ApprovalState::Pending if now < found.expires_at => {}
                ApprovalState::Pending | ApprovalState::Expired => {
                    bail!("that was too long ago; ask for it again")
                }
                _ => bail!("that was already decided"),
            }
            found.state = ApprovalState::Approved;
            found.decided_at = Some(now);
            Ok((true, found.clone()))
        })
    }

    fn settle(
        &self,
        id: &str,
        state: ApprovalState,
        result: Option<&str>,
    ) -> Result<PendingApproval> {
        self.update(|all| {
            let found = all
                .iter_mut()
                .find(|a| a.id == id)
                .context("the held action disappeared")?;
            // The worker may already have collected a task.
            if !(state == ApprovalState::Approved && found.state == ApprovalState::Done) {
                found.state = state;
            }
            if state == ApprovalState::Pending {
                found.decided_at = None;
            }
            found.result = result.map(str::to_owned);
            Ok((true, found.clone()))
        })
    }

    fn expire(&self, now: DateTime<Utc>) -> Result<()> {
        let gone = self.update(|all| {
            let mut gone = Vec::new();
            for a in all
                .iter_mut()
                .filter(|a| a.state == ApprovalState::Pending && now >= a.expires_at)
            {
                a.state = ApprovalState::Expired;
                gone.push(a.clone());
            }
            Ok((!gone.is_empty(), gone))
        })?;
        for a in &gone {
            self.update_log(a, ActionStatus::Cancelled, "Nobody approved it in time.");
        }
        Ok(())
    }

    fn update<R>(
        &self,
        change: impl FnOnce(&mut Vec<PendingApproval>) -> Result<(bool, R)>,
    ) -> Result<R> {
        store::update_json(&self.path, change)
    }

    fn update_log(&self, approval: &PendingApproval, status: ActionStatus, note: &str) {
        let log = ActionLog::for_vault(&self.vault_root);
        let id = approval.log_id.clone().unwrap_or_else(|| approval.id.clone());
        let mut entry = log
            .list(None, None, 0)
            .ok()
            .and_then(|all| all.into_iter().find(|e| e.id == id))
            .unwrap_or_else(|| {
                let mut entry = ActionLogEntry::new_user_request(&id, &approval.description);
                entry.note_id = None;
                entry
            });
        entry.status = status;
        entry.target_sessions = approval.action.session().into_iter().collect();
        entry.reply = Some(note.to_owned());
        entry.error = (status == ActionStatus::Failed).then(|| note.to_owned());
        let _ = log.upsert(entry);
    }

    fn run<P: PlexaClient + ?Sized>(&self, approval: &PendingApproval, plexa: &P) -> Result<Ran> {
        let ran = self.run_action(&approval.action, plexa);
        let (status, note) = match &ran {
            Ok(Ran::Done(spoken, dispatch)) => {
                let waiting = dispatch.is_some();
                (
                    if waiting { ActionStatus::Queued } else { ActionStatus::Sent },
                    spoken.clone(),
                )
            }
            Ok(Ran::HandedOver(_)) | Ok(Ran::TryAgain(_)) => return ran,
            Err(err) => (ActionStatus::Failed, format!("{err:#}")),
        };
        self.update_log(approval, status, &note);
        ran
    }

    fn run_action<P: PlexaClient + ?Sized>(&self, action: &HeldAction, plexa: &P) -> Result<Ran> {
        let live = |key: &str, number: u32| -> Result<PlexaSession> {
            plexa
                .list_sessions()?
                .into_iter()
                .find(|s| s.stable_key() == key)
                .with_context(|| format!("session {number} is closed"))
        };
        match action {
            HeldAction::Send {
                session,
                session_key,
                message,
                interrupt,
                replace_queued,
                ..
            } => {
                let target = live(session_key, *session)?;
                let (delivery, dispatch) = if *interrupt {
                    let (report, dispatch) = interrupt_and_dispatch(
                        plexa,
                        target.number,
                        target.project_dir(),
                        Some(message),
                        *replace_queued,
                        DEFAULT_INTERRUPT_POLL,
                        DEFAULT_INTERRUPT_WAIT,
                    )?;
                    (report.delivery.context("the message wasn't sent")?, dispatch)
                } else {
                    let mut sent =
                        Dispatch::send(plexa, target.number, target.project_dir(), message)?;
                    (sent.settle(plexa, DEFAULT_PICKUP_WAIT), Some(sent))
                };
                let spoken = delivery.spoken(target.number);
                if delivery.is_picked_up() {
                    let _ = UnresolvedTracker::for_vault(&self.vault_root)
                        .mark_acted_on(target.number, &spoken);
                }
                Ok(Ran::Done(spoken, dispatch.filter(|_| !delivery.is_picked_up())))
            }
            HeldAction::Answer {
                session,
                session_key,
                prompt,
                option,
                text,
                ..
            } => {
                let target = live(session_key, *session)?;
                match plexa.pending_prompt(target.number, target.project_dir())? {
                    PendingPrompt::Asking(now) if now.same_prompt(prompt) => {}
                    PendingPrompt::Asking(_) => {
                        bail!("session {session} is asking something else now, so I didn't answer")
                    }
                    PendingPrompt::None => bail!("session {session} isn't asking anymore"),
                    PendingPrompt::Unknown(why) => {
                        return Ok(Ran::TryAgain(format!(
                            "I couldn't check what session {session} is asking, so I didn't answer: {why}."
                        )));
                    }
                }
                plexa.answer_session(
                    target.number,
                    target.project_dir(),
                    *option,
                    text.as_deref(),
                )?;
                let spoken = format!("I answered session {}.", target.number);
                let _ = UnresolvedTracker::for_vault(&self.vault_root)
                    .mark_acted_on(target.number, &spoken);
                Ok(Ran::Done(spoken, None))
            }
            HeldAction::Task { .. } => Ok(Ran::HandedOver("Okay, going ahead with that.".into())),
            HeldAction::Command { argv, cwd, stdin } => {
                let (program, args) = argv.split_first().context("the command is empty")?;
                let mut cmd = Command::new(program);
                cmd.args(args).current_dir(cwd);
                run_command(cmd, stdin.as_deref(), &action.detail())
            }
            HeldAction::Shell { command, cwd } => {
                let mut cmd = if cfg!(windows) {
                    let mut cmd = Command::new("cmd");
                    cmd.arg("/C");
                    cmd
                } else {
                    let mut cmd = Command::new("bash");
                    cmd.arg("-c");
                    cmd
                };
                cmd.arg(command).current_dir(cwd);
                run_command(cmd, None, &action.detail())
            }
        }
    }
}

enum Ran {
    Done(String, Option<Dispatch>),
    HandedOver(String),
    TryAgain(String),
}

fn run_command(cmd: Command, stdin: Option<&str>, label: &str) -> Result<Ran> {
    let label = first_line_short(label, 60);
    let output = run_with_input(cmd, stdin, COMMAND_TIMEOUT, &label)?
        .with_context(|| format!("{label} was still running after 5 minutes, so I stopped it"))?;
    if output.status.success() {
        return Ok(Ran::Done(format!("Done: {label}."), None));
    }
    let err = String::from_utf8_lossy(&output.stderr);
    let last = err.lines().rfind(|l| !l.trim().is_empty()).unwrap_or("no message");
    bail!("{label} failed: {}", first_line_short(last, 160))
}

// ---------------------------------------------------------------------------
// Voice
// ---------------------------------------------------------------------------

const YES_WORDS: &[&str] = &["yes", "yeah", "yep", "yup", "sure", "ok", "okay", "absolutely", "definitely"];
const NEARLY_CONFIRM: &[&str] = &["confirmation", "confirming", "confirms", "conform", "conformed"];
const NO_WORDS: &[&str] = &["no", "nope", "deny", "denied", "cancel", "reject", "rejected", "nevermind"];
const FILLER: &[&str] = &[
    "jimmy", "hey", "please", "it", "that", "this", "the", "and", "go", "ahead", "do", "i", "for",
    "session", "number", "now", "one", "to", "in", "on", "main", "a", "just", "with",
];
/// Words that may name what is being confirmed.
const RISK_WORDS: &[(&str, &[RiskKind])] = &[
    ("push", &[RiskKind::Push, RiskKind::ForcePush]),
    ("force", &[RiskKind::ForcePush]),
    ("merge", &[RiskKind::Merge]),
    ("release", &[RiskKind::Release]),
    ("tag", &[RiskKind::Release]),
    ("publish", &[RiskKind::Publish]),
    ("deploy", &[RiskKind::Deploy]),
    ("deployment", &[RiskKind::Deploy]),
    ("delete", &[RiskKind::Delete]),
    ("deletion", &[RiskKind::Delete]),
    ("reset", &[RiskKind::Reset]),
    ("shutdown", &[RiskKind::Shutdown]),
    ("close", &[RiskKind::Shutdown]),
    ("restart", &[RiskKind::Shutdown]),
    ("purchase", &[RiskKind::Spending]),
    ("email", &[RiskKind::ExternalMessage]),
    ("message", &[RiskKind::ExternalMessage]),
];

fn resolve_words(
    words: &str,
    trust: TurnTrust,
    pending: &[PendingApproval],
    now: DateTime<Utc>,
) -> VoiceApproval {
    if pending.is_empty() || words.contains('?') {
        return VoiceApproval::NotAnApproval;
    }
    let lower = words.to_lowercase().replace('\u{2019}', "'");
    let tokens: Vec<&str> = lower
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|t| !t.is_empty())
        .collect();
    // "yes, confirm the push to session 30" is about as long as it gets.
    if tokens.is_empty() || tokens.len() > 12 {
        return VoiceApproval::NotAnApproval;
    }
    let has = |list: &[&str]| tokens.iter().any(|t| list.contains(t));
    let known = |t: &str| {
        YES_WORDS.contains(&t)
            || FILLER.contains(&t)
            || RISK_WORDS.iter().any(|(w, _)| *w == t)
            || number_of(t).is_some()
    };
    let recent = pending
        .iter()
        .any(|a| now.signed_duration_since(a.created_at).num_seconds() <= JUST_ASKED_SECS);

    let refuses = has(NO_WORDS)
        || lower.contains("never mind")
        || lower.contains("don't")
        || lower.contains("do not");
    if refuses {
        let only_refusal = tokens.iter().all(|t| {
            known(t)
                || NO_WORDS.contains(t)
                || matches!(*t, "don't" | "not" | "never" | "mind" | "confirm" | "confirmed" | "or" | "stop")
        });
        let explicit = has(&["deny", "denied", "reject", "rejected"]);
        if !only_refusal || !(recent || explicit) {
            return VoiceApproval::NotAnApproval;
        }
        // Refusing too much is harmless, so an unclear no covers everything.
        let chosen = matching(&tokens, pending);
        let ids = |list: &[&PendingApproval]| list.iter().map(|a| a.id.clone()).collect();
        return VoiceApproval::Deny(if chosen.is_empty() {
            ids(&pending.iter().collect::<Vec<_>>())
        } else {
            ids(&chosen)
        });
    }

    if has(&["confirm", "confirmed"]) {
        // "Can you confirm that it built", "say confirm or deny", "confirm to
        // proceed" (how a machine would ask) are not approvals.
        let clean = tokens
            .iter()
            .all(|t| known(t) || matches!(*t, "confirm" | "confirmed"));
        let instructs = tokens
            .windows(2)
            .any(|w| w[0].starts_with("confirm") && w[1] == "to");
        if !clean || instructs {
            return VoiceApproval::NotAnApproval;
        }
        if trust != TurnTrust::Deliberate {
            return VoiceApproval::NeedsName;
        }
        return match matching(&tokens, pending).as_slice() {
            [one] => VoiceApproval::Approve(one.id.clone()),
            _ => VoiceApproval::Ambiguous,
        };
    }

    // What "confirm" is misheard as. Jimmy says the first of these itself, so
    // they can't approve anything, but they do deserve an answer.
    let nearly = has(NEARLY_CONFIRM);
    let agrees = nearly || has(YES_WORDS) || lower.contains("go ahead") || lower.contains("do it");
    if recent && agrees && tokens.iter().all(|t| known(t) || NEARLY_CONFIRM.contains(t)) {
        return VoiceApproval::NeedsConfirmWord;
    }
    VoiceApproval::NotAnApproval
}

/// The pending actions that fit every session number and risk the user named.
fn matching<'a>(tokens: &[&str], pending: &'a [PendingApproval]) -> Vec<&'a PendingApproval> {
    let numbers: Vec<u32> = tokens
        .iter()
        // "that one" and "this one" don't name session 1.
        .filter(|t| **t != "one")
        .filter_map(|t| number_of(t))
        .collect();
    let named: Vec<&[RiskKind]> = RISK_WORDS
        .iter()
        .filter(|(w, _)| tokens.contains(w))
        .map(|(_, kinds)| *kinds)
        .collect();
    pending
        .iter()
        .filter(|a| {
            numbers.iter().all(|n| a.action.session() == Some(*n))
                && named.iter().all(|kinds| kinds.iter().any(|k| a.risks.contains(k)))
        })
        .collect()
}

fn number_of(token: &str) -> Option<u32> {
    const SMALL: &[&str] = &[
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen", "twenty",
    ];
    token
        .parse()
        .ok()
        .or_else(|| u32::try_from(SMALL.iter().position(|w| *w == token)?).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{FakePlexa, command_prompt, session};
    use TurnTrust::{Ambient, Deliberate};

    fn held(store: &ApprovalStore, plexa: &FakePlexa, n: u32, message: &str) -> PendingApproval {
        let target = plexa.state().sessions.iter().find(|s| s.number == n).unwrap().clone();
        store
            .check(
                HeldAction::send(&target, message.into(), false),
                &BTreeSet::new(),
                ApprovalOrigin::User,
                None,
            )
            .unwrap()
            .expect("must be held")
    }

    fn setup() -> (tempfile::TempDir, ApprovalStore, FakePlexa) {
        let dir = tempfile::tempdir().unwrap();
        let store = ApprovalStore::for_vault(dir.path());
        let plexa = FakePlexa::with(vec![
            session(30, "idle", Utc::now()),
            session(31, "idle", Utc::now()),
        ]);
        (dir, store, plexa)
    }

    #[test]
    fn a_risky_message_waits_and_runs_exactly_once() {
        let (_dir, store, plexa) = setup();
        let message = "Go ahead: push to main and deploy.";
        let approval = held(&store, &plexa, 30, message);
        assert!(plexa.state().sent.is_empty());
        assert!(approval.ask().contains("session 30 push code and deploy"), "{}", approval.ask());
        // Asking again doesn't pile up.
        assert_eq!(held(&store, &plexa, 30, message).id, approval.id);
        assert_eq!(store.pending().unwrap().len(), 1);

        let results: Vec<bool> = std::thread::scope(|scope| {
            let tries: Vec<_> = (0..4)
                .map(|_| scope.spawn(|| store.approve(&approval.id, &plexa).is_ok()))
                .collect();
            tries.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert_eq!(results.iter().filter(|ok| **ok).count(), 1);
        assert_eq!(plexa.state().sent, vec![(30, message.to_owned())]);
        assert!(store.pending().unwrap().is_empty());
        assert_eq!(store.get(&approval.id).unwrap().unwrap().state, ApprovalState::Done);
    }

    #[test]
    fn denied_and_expired_actions_never_run() {
        let (dir, store, plexa) = setup();
        let denied = held(&store, &plexa, 30, "push to main");
        store.deny(&denied.id).unwrap();
        assert!(store.approve(&denied.id, &plexa).is_err());

        let old = held(&store, &plexa, 31, "push to main");
        let raw = std::fs::read_to_string(store.path()).unwrap();
        let mut all: Vec<PendingApproval> = serde_json::from_str(&raw).unwrap();
        all.last_mut().unwrap().expires_at = Utc::now() - ChronoDuration::seconds(1);
        std::fs::write(store.path(), serde_json::to_string(&all).unwrap()).unwrap();
        assert!(store.approve(&old.id, &plexa).is_err());
        assert!(store.pending().unwrap().is_empty());
        assert_eq!(store.get(&old.id).unwrap().unwrap().state, ApprovalState::Expired);
        assert!(plexa.state().sent.is_empty());
        let log = ActionLog::for_vault(dir.path());
        assert_eq!(log.list(Some(ActionStatus::Cancelled), None, 0).unwrap().len(), 2);
    }

    #[test]
    fn an_answer_is_only_given_to_the_prompt_that_was_approved() {
        let (_dir, store, plexa) = setup();
        plexa.ask(30, command_prompt(1, "git push origin main"));
        let prompt = plexa.pending_prompt(30, None).unwrap().details().unwrap().clone();
        let target = plexa.state().sessions[0].clone();
        let hold = || {
            let action = HeldAction::answer(&target, prompt.clone(), Some(1), None);
            store
                .check(action, &BTreeSet::new(), ApprovalOrigin::User, None)
                .unwrap()
                .unwrap()
        };
        let first = hold();
        assert!(first.detail.contains("git push origin main"));

        plexa.ask(30, command_prompt(2, "rm -rf data"));
        assert!(store.approve(&first.id, &plexa).unwrap().failed);
        assert!(plexa.state().answered.is_empty());

        // Plexa not answering is no reason to give up, or to answer blind.
        let second = hold();
        plexa.state().prompts.insert(30, PendingPrompt::Unknown("no answer".into()));
        assert!(store.approve(&second.id, &plexa).unwrap().failed);
        assert_eq!(store.pending().unwrap().len(), 1);

        plexa.ask(30, command_prompt(1, "git push origin main"));
        assert!(!store.approve(&second.id, &plexa).unwrap().failed);
        assert_eq!(plexa.state().answered, vec![(30, Some(1), None)]);

        // Saying no to a risky command needs no approval.
        let no = HeldAction::answer(&target, prompt, Some(2), None);
        assert!(store.check(no, &BTreeSet::new(), ApprovalOrigin::User, None).unwrap().is_none());
    }

    #[test]
    fn a_renumbered_session_gets_its_message_and_its_successor_does_not() {
        let (_dir, store, plexa) = setup();
        let approval = held(&store, &plexa, 30, "push to main");
        plexa.state().sessions[0].number = 77;
        plexa.state().sessions[1].number = 30;
        store.approve(&approval.id, &plexa).unwrap();
        assert_eq!(plexa.state().sent[0].0, 77);
        let gone = held(&store, &plexa, 77, "merge the PR");
        plexa.state().sessions.remove(0);
        assert!(store.approve(&gone.id, &plexa).unwrap().failed);
        assert_eq!(plexa.state().sent.len(), 1);
    }

    #[test]
    fn only_the_word_confirm_in_a_deliberate_turn_approves() {
        let (_dir, store, plexa) = setup();
        let approval = held(&store, &plexa, 30, "push to main");
        let read = |words: &str, trust| store.resolve_voice(words, trust).unwrap();
        let yes = VoiceApproval::Approve(approval.id.clone());
        for words in [
            "Jimmy, confirm.",
            "Confirmed",
            "yes, confirm that",
            "confirm the push",
            "hey jimmy confirm the push to main for session 30",
        ] {
            assert_eq!(read(words, Deliberate), yes, "{words}");
            assert_eq!(read(words, Ambient), VoiceApproval::NeedsName, "{words}");
        }
        for words in ["yes", "Yeah, go ahead.", "do it", "okay jimmy go ahead"] {
            for trust in [Deliberate, Ambient] {
                assert_eq!(read(words, trust), VoiceApproval::NeedsConfirmWord, "{words}");
            }
        }
        for words in [
            "can you confirm that the build passed",
            "did you confirm it?",
            "I'd like to confirm my dentist appointment",
            "confirm to proceed",
            "say confirm to go ahead",
            "what's session 31 doing",
            "",
        ] {
            assert_eq!(read(words, Deliberate), VoiceApproval::NotAnApproval, "{words}");
        }
        // Naming something else must not approve this.
        for words in ["confirm the deploy", "confirm session 31"] {
            assert_eq!(read(words, Deliberate), VoiceApproval::Ambiguous, "{words}");
        }
        for words in ["no", "deny", "cancel that", "never mind", "don't confirm that", "don't do it"] {
            for trust in [Deliberate, Ambient] {
                let deny = VoiceApproval::Deny(vec![approval.id.clone()]);
                assert_eq!(read(words, trust), deny, "{words}");
            }
        }
        store.deny(&approval.id).unwrap();
        assert_eq!(read("confirm", Deliberate), VoiceApproval::NotAnApproval);
    }

    #[test]
    fn with_two_waiting_the_user_has_to_say_which() {
        let (_dir, store, plexa) = setup();
        let a = held(&store, &plexa, 30, "push to main");
        let b = held(&store, &plexa, 31, "deploy it to production");
        let read = |words: &str| store.resolve_voice(words, Deliberate).unwrap();
        assert_eq!(read("confirm"), VoiceApproval::Ambiguous);
        assert_eq!(read("confirm the deploy"), VoiceApproval::Approve(b.id.clone()));
        assert_eq!(read("confirm session 30"), VoiceApproval::Approve(a.id.clone()));
        assert_eq!(read("no"), VoiceApproval::Deny(vec![a.id, b.id]));
    }

    #[test]
    fn asking_twice_leaves_one_thing_to_confirm() {
        let (_dir, store, plexa) = setup();
        let first = held(&store, &plexa, 30, "Push to main.\n\n> Raw voice note: push it");
        let second = held(&store, &plexa, 30, "Push to main.\n\n> Raw voice note: confirmation");
        assert_ne!(first.id, second.id);
        let waiting: Vec<_> = store.pending().unwrap().into_iter().map(|a| a.id).collect();
        assert_eq!(waiting, std::slice::from_ref(&second.id));
        assert!(store.approve(&first.id, &plexa).is_err(), "it can't be sent as well");
        // Something else for the same session is a decision of its own.
        let other = held(&store, &plexa, 30, "Delete the backups folder.");
        assert_eq!(store.pending().unwrap().len(), 2);
        store.deny(&other.id).unwrap();
        assert_eq!(
            store.resolve_voice("confirm", Deliberate).unwrap(),
            VoiceApproval::Approve(second.id)
        );
        assert_eq!(
            store.resolve_voice("Confirmation.", Deliberate).unwrap(),
            VoiceApproval::NeedsConfirmWord
        );
    }

    #[test]
    fn jimmys_own_question_cannot_approve_itself() {
        let (_dir, store, plexa) = setup();
        for message in ["push to main", "deploy it", "delete the backups folder", "merge the PR"] {
            let approval = held(&store, &plexa, 30, message);
            let reply = |read| store.reply_to(&read).unwrap().unwrap().0;
            for asked in [
                approval.ask(),
                reply(VoiceApproval::NeedsConfirmWord),
                reply(VoiceApproval::NeedsName),
                reply(VoiceApproval::Ambiguous),
            ] {
                let words: Vec<&str> = asked.split_whitespace().collect();
                // The microphone may catch any stretch of it.
                for from in 0..words.len() {
                    for to in from + 1..=words.len() {
                        let heard = words[from..to].join(" ");
                        let read = store.resolve_voice(&heard, Deliberate).unwrap();
                        assert!(!matches!(read, VoiceApproval::Approve(_)), "{heard}");
                    }
                }
            }
            store.deny(&approval.id).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn held_commands_run_as_they_were_and_report_failure() {
        let (dir, store, plexa) = setup();
        let run = |argv: &[&str]| {
            let action = HeldAction::Command {
                argv: argv.iter().map(|a| (*a).to_owned()).collect(),
                cwd: dir.path().to_path_buf(),
                stdin: Some("hello".into()),
            };
            let held = store
                .hold(action, [RiskKind::Push].into(), ApprovalOrigin::ActionJimmy, None)
                .unwrap();
            store.approve(&held.id, &plexa).unwrap()
        };
        assert!(!run(&["sh", "-c", "cat > got.txt"]).failed);
        assert_eq!(std::fs::read_to_string(dir.path().join("got.txt")).unwrap(), "hello");
        let bad = run(&["sh", "-c", "echo 'remote rejected' >&2; exit 1"]);
        assert!(bad.failed && bad.spoken.contains("remote rejected"), "{}", bad.spoken);
    }
}
