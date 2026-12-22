//! Whether a message actually reached an agent.
//!
//! `plexa send` succeeds as soon as the message is in Plexa's inbox. That can be
//! a long way from the agent reading it: it may be mid-turn, stopped at a
//! prompt, or marked `working` forever because a background shell is still open.
//! "Sent" is only said once the session is seen taking the message, and "working
//! on it" only when that began a turn.
use crate::{
    action_log::ActionStatus,
    plexa::{PlexaClient, PlexaSession},
    watchdog::looks_finished_at_idle_prompt,
};
use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader},
    process::{Child, Command, Stdio},
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

/// How long a voice request waits to see the message picked up.
pub const DEFAULT_PICKUP_WAIT: Duration = Duration::from_secs(8);
/// A `working` session this quiet is worth a look at its screen.
pub const STUCK_QUIET_SECS: i64 = 180;

/// What Plexa said when it took the message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptState {
    /// Handed to the agent.
    Delivered,
    /// The agent is working and hears it at its next step.
    QueuedNextStep,
    /// The agent is working and hears it when the turn ends.
    QueuedAfterTurn,
    /// The session isn't ready yet.
    QueuedUntilReady,
    /// The agent is asking the user something first.
    WaitingOnPrompt,
    /// Someone is typing in that session.
    WaitingOnDraft,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SendReceipt {
    pub state: ReceiptState,
    /// Plexa's own words.
    pub message: String,
}

impl SendReceipt {
    pub fn unknown() -> Self {
        Self {
            state: ReceiptState::Unknown,
            message: String::new(),
        }
    }

    /// Reads the output of `plexa send N - --json`.
    pub fn parse(stdout: &str) -> Self {
        let message = serde_json::from_str::<Value>(stdout.trim())
            .ok()
            .and_then(|v| {
                let first = if v.is_array() { v[0].clone() } else { v };
                first["message"].as_str().or_else(|| first.as_str()).map(str::to_owned)
            })
            .unwrap_or_else(|| stdout.trim().to_owned());
        let lower = message.to_ascii_lowercase();
        let state = if lower.starts_with("delivered") {
            ReceiptState::Delivered
        } else if lower.contains("asking the user") {
            ReceiptState::WaitingOnPrompt
        } else if lower.contains("is typing") {
            ReceiptState::WaitingOnDraft
        } else if lower.contains("next step") {
            ReceiptState::QueuedNextStep
        } else if lower.contains("when it finishes") {
            ReceiptState::QueuedAfterTurn
        } else if lower.starts_with("queued") {
            ReceiptState::QueuedUntilReady
        } else {
            ReceiptState::Unknown
        };
        Self { state, message }
    }
}

/// The latest turn in a session's history (`plexa last N --json`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastTurn {
    pub id: Option<String>,
    /// `working`, `done`, `interrupted` or `failed`.
    #[serde(default)]
    pub state: Option<String>,
    pub prompt: Option<String>,
    pub answer: Option<String>,
    pub started_at: Option<String>,
    pub ended_at: Option<String>,
}

impl LastTurn {
    pub fn from_json(turn: &Value) -> Option<Self> {
        turn.is_object().then(|| {
            let text = |key: &str| {
                let v = &turn[key];
                v.as_str()
                    .map(str::to_owned)
                    .or_else(|| v.as_u64().map(|n| n.to_string()))
                    .filter(|s| !s.trim().is_empty())
            };
            Self {
                id: text("id"),
                state: text("state"),
                prompt: text("prompt"),
                answer: text("answer"),
                started_at: text("started_at"),
                ended_at: text("ended_at"),
            }
        })
    }

    /// Names this turn within its session. `started_at` comes first because an
    /// agent can renumber its steps while the turn runs.
    pub fn stamp(&self) -> Option<String> {
        self.started_at.clone().or_else(|| self.id.clone())
    }
}

/// What a session does after a message was sent to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionNews {
    /// It took a message. `busy` when it was in the middle of a turn.
    Prompted { text: String, busy: bool },
    /// Its turn ended.
    Finished,
}

impl SessionNews {
    fn from_event(event: &Value) -> Option<Self> {
        match event["type"].as_str()? {
            "session.prompted" => Some(Self::Prompted {
                text: event["text"].as_str().unwrap_or("").to_owned(),
                busy: event["session"]["status"] == "working",
            }),
            "session.finished" => Some(Self::Finished),
            _ => None,
        }
    }
}

/// A running `plexa events N`, started before sending so the pickup can't slip
/// past.
pub struct PromptWatch {
    rx: mpsc::Receiver<SessionNews>,
    child: Option<Child>,
    /// Whether the turn that was running has ended since.
    turn_ended: bool,
}

impl PromptWatch {
    /// For tests and for sources other than the CLI.
    pub fn from_receiver(rx: mpsc::Receiver<SessionNews>) -> Self {
        Self {
            rx,
            child: None,
            turn_ended: false,
        }
    }

    pub(crate) fn spawn(program: &str, session: u32) -> Option<Self> {
        let mut child = Command::new(program)
            .args([
                "events",
                &session.to_string(),
                "--type",
                "session.prompted,session.finished",
                "--snapshot",
                "--timeout",
                "35m",
                "--json",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let stdout = child.stdout.take()?;
        let (tx, rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { return };
                let Ok(event) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                // The snapshot line says the stream is attached.
                let _ = ready_tx.send(());
                if let Some(news) = SessionNews::from_event(&event)
                    && tx.send(news).is_err()
                {
                    return;
                }
            }
        });
        let _ = ready_rx.recv_timeout(Duration::from_millis(1_500));
        Some(Self {
            rx,
            child: Some(child),
            turn_ended: false,
        })
    }

    /// Waits for a prompt containing our message.
    fn saw(&mut self, message: &str, wait: Duration) -> Saw {
        let deadline = Instant::now() + wait;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(SessionNews::Prompted { text, busy }) if is_our_message(&text, message) => {
                    return Saw::Message {
                        mid_turn: busy && !self.turn_ended,
                    };
                }
                Ok(SessionNews::Prompted { .. }) => {}
                Ok(SessionNews::Finished) => self.turn_ended = true,
                Err(RecvTimeoutError::Timeout) => return Saw::Nothing,
                Err(RecvTimeoutError::Disconnected) => return Saw::StreamEnded,
            }
        }
    }
}

enum Saw {
    Message { mid_turn: bool },
    Nothing,
    StreamEnded,
}

impl Drop for PromptWatch {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Plexa shortens prompts and labels messages, so compare a stretch of the body
/// after Jimmy's own `[...]` header, which every message shares.
fn is_our_message(seen: &str, message: &str) -> bool {
    let squash = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
    let body = match message.trim().strip_prefix('[').and_then(|m| m.split_once(']')) {
        Some((_, rest)) if !rest.trim().is_empty() => rest,
        _ => message,
    };
    let needle: String = squash(body).chars().take(60).collect();
    let seen = squash(seen);
    if needle.is_empty() {
        return false;
    }
    seen.contains(&needle) || {
        // The visible part ended before our 60 characters did.
        let cut = seen.trim_end_matches(['…', '.']);
        cut.find(&needle.chars().take(20).collect::<String>())
            .is_some_and(|at| needle.starts_with(&cut[at..]))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryState {
    /// The session began a turn with the message.
    PickedUp,
    /// The session read the message during a turn that was already running, and
    /// may finish that work first.
    HeardMidTurn,
    /// In Plexa's inbox behind a turn that is still running.
    Queued,
    WaitingOnPrompt,
    WaitingOnDraft,
    /// It will not be picked up unless something changes.
    NotPickedUp,
    /// Plexa accepted it, but the pickup was never seen.
    Unconfirmed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Delivery {
    pub state: DeliveryState,
    pub receipt: SendReceipt,
    /// Why it can't be picked up, when that is known.
    #[serde(default)]
    pub reason: Option<String>,
}

impl Delivery {
    /// Whether the agent has the message, even if it does something else first.
    pub fn is_picked_up(&self) -> bool {
        matches!(self.state, DeliveryState::PickedUp | DeliveryState::HeardMidTurn)
    }

    /// Whether it may still be picked up later.
    pub fn is_waiting(&self) -> bool {
        !self.is_picked_up() && self.state != DeliveryState::NotPickedUp
    }

    /// The honest status for the action log.
    pub fn action_status(&self) -> ActionStatus {
        match self.state {
            DeliveryState::PickedUp | DeliveryState::HeardMidTurn => ActionStatus::Sent,
            DeliveryState::NotPickedUp => ActionStatus::Failed,
            _ => ActionStatus::Queued,
        }
    }

    /// One sentence about where the message is.
    pub fn spoken(&self, session: u32) -> String {
        match self.state {
            DeliveryState::PickedUp => format!("Session {session} is working on it."),
            DeliveryState::HeardMidTurn => format!(
                "Session {session} has your message, but it's still busy with what it was doing before."
            ),
            DeliveryState::Queued => format!(
                "Session {session} is still busy, so your message is waiting in its inbox."
            ),
            DeliveryState::WaitingOnPrompt => format!(
                "Session {session} is stopped at a question, so it won't see your message until that's answered."
            ),
            DeliveryState::WaitingOnDraft => format!(
                "Someone is typing in session {session}, so your message waits until that's sent or cleared."
            ),
            DeliveryState::NotPickedUp => format!(
                "Session {session} hasn't picked up your message: {}.",
                self.reason.as_deref().unwrap_or("Plexa is still holding it")
            ),
            DeliveryState::Unconfirmed => format!(
                "I sent that to session {session}, but I haven't seen it start on it."
            ),
        }
    }
}

/// Added when a message has to wait and [`Dispatch::follow_up`] keeps an eye on it.
pub const WILL_TELL: &str = "I'll tell you when it starts.";

/// One message on its way to a session.
pub struct Dispatch {
    pub session: u32,
    pub project: Option<String>,
    pub message: String,
    pub sent_at: DateTime<Utc>,
    pub receipt: SendReceipt,
    watch: Option<PromptWatch>,
}

impl Dispatch {
    pub fn send<P: PlexaClient + ?Sized>(
        plexa: &P,
        session: u32,
        project: Option<&str>,
        message: &str,
    ) -> Result<Self> {
        let watch = plexa.watch_prompts(session);
        let sent_at = Utc::now();
        let receipt = plexa.send_with_receipt(session, project, message)?;
        Ok(Self {
            session,
            project: project.map(str::to_owned),
            message: message.to_owned(),
            sent_at,
            receipt,
            watch,
        })
    }

    /// Waits up to `wait` for the session to take the message, then says where
    /// it is. Returns early when waiting can't help.
    pub fn settle<P: PlexaClient + ?Sized>(&mut self, plexa: &P, wait: Duration) -> Delivery {
        let state = match self.receipt.state {
            ReceiptState::WaitingOnPrompt => Some(DeliveryState::WaitingOnPrompt),
            ReceiptState::WaitingOnDraft => Some(DeliveryState::WaitingOnDraft),
            _ => None,
        };
        if let Some(state) = state {
            return self.outcome(state, None);
        }
        if self.watch.is_none() && !plexa.reports_turns() {
            return self.outcome(self.unseen_state(), None);
        }
        // A turn that must end first won't end just because we wait.
        let wait = if self.receipt.state == ReceiptState::QueuedAfterTurn {
            wait.min(Duration::from_secs(1))
        } else {
            wait
        };
        let deadline = Instant::now() + wait;
        loop {
            if let Some(state) = self.seen(plexa, Duration::from_millis(400).min(wait)) {
                return self.outcome(state, None);
            }
            if Instant::now() >= deadline {
                break;
            }
        }
        if let Some(reason) = self.stuck(plexa) {
            return self.outcome(DeliveryState::NotPickedUp, Some(reason));
        }
        self.outcome(self.unseen_state(), None)
    }

    /// Keeps watching a queued message in the background. Returns once it is
    /// picked up, clearly stuck, or `max` has passed (`None`: still queued).
    pub fn follow_up<P: PlexaClient + ?Sized>(
        &mut self,
        plexa: &P,
        max: Duration,
        poll: Duration,
    ) -> Option<Delivery> {
        let deadline = Instant::now() + max;
        while Instant::now() < deadline {
            if let Some(state) = self.seen(plexa, poll) {
                return Some(self.outcome(state, None));
            }
            if let Some(reason) = self.stuck(plexa) {
                return Some(self.outcome(DeliveryState::NotPickedUp, Some(reason)));
            }
        }
        None
    }

    fn unseen_state(&self) -> DeliveryState {
        match self.receipt.state {
            ReceiptState::QueuedNextStep
            | ReceiptState::QueuedAfterTurn
            | ReceiptState::QueuedUntilReady => DeliveryState::Queued,
            _ => DeliveryState::Unconfirmed,
        }
    }

    fn outcome(&self, state: DeliveryState, reason: Option<String>) -> Delivery {
        Delivery {
            state,
            receipt: self.receipt.clone(),
            reason,
        }
    }

    fn seen<P: PlexaClient + ?Sized>(&mut self, plexa: &P, wait: Duration) -> Option<DeliveryState> {
        match &mut self.watch {
            Some(watch) => match watch.saw(&self.message, wait) {
                // Plexa hands a message over only when the session is free.
                Saw::Message { mid_turn: true } if self.receipt.state != ReceiptState::Delivered => {
                    return Some(DeliveryState::HeardMidTurn);
                }
                Saw::Message { .. } => return Some(DeliveryState::PickedUp),
                Saw::Nothing => {}
                Saw::StreamEnded => self.watch = None,
            },
            None => thread::sleep(wait),
        }
        // A message in the history has a turn of its own.
        plexa
            .last_turn(self.session, self.project.as_deref())
            .ok()
            .flatten()
            .and_then(|t| t.prompt)
            .is_some_and(|p| is_our_message(&p, &self.message))
            .then_some(DeliveryState::PickedUp)
    }

    fn stuck<P: PlexaClient + ?Sized>(&self, plexa: &P) -> Option<String> {
        let sessions = plexa.list_sessions().ok()?;
        let session = sessions.iter().find(|s| s.number == self.session)?;
        stuck_reason(plexa, session, Utc::now())
    }
}

/// Why a `working` session isn't really working: its screen sits at an idle
/// prompt, usually with a background shell still open, so Plexa keeps queueing
/// messages behind a turn that already ended.
pub fn stuck_reason<P: PlexaClient + ?Sized>(
    plexa: &P,
    session: &PlexaSession,
    now: DateTime<Utc>,
) -> Option<String> {
    if !session.is_working() || session.is_active_within_secs_at(now, STUCK_QUIET_SECS) {
        return None;
    }
    let project = Some(session.project_path()).filter(|p| !p.is_empty());
    let screen = plexa.screen_tail(session.number, project, 24).ok().flatten()?;
    stuck_on_screen(session, &screen, now)
}

/// [`stuck_reason`] for a screen that was already read.
pub(crate) fn stuck_on_screen(
    session: &PlexaSession,
    screen: &str,
    now: DateTime<Utc>,
) -> Option<String> {
    if !session.is_working()
        || session.is_active_within_secs_at(now, STUCK_QUIET_SECS)
        || !looks_finished_at_idle_prompt(screen)
    {
        return None;
    }
    let quiet = session.human_age(now).unwrap_or_else(|| "a while ago".into());
    Some(if screen.to_ascii_lowercase().contains("shell") {
        format!(
            "it finished {quiet}, but a background shell is still open, so Plexa thinks it's working and holds new messages"
        )
    } else {
        format!("it finished {quiet}, but Plexa still thinks it's working and holds new messages")
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StuckSession {
    pub number: u32,
    pub key: String,
    pub project: String,
    pub title: String,
    pub reason: String,
}

/// Every session shown as `working` that has actually stopped.
pub fn find_stuck_sessions<P: PlexaClient + ?Sized>(
    plexa: &P,
    sessions: &[PlexaSession],
    now: DateTime<Utc>,
) -> Vec<StuckSession> {
    sessions
        .iter()
        .filter(|s| s.is_routable())
        .filter_map(|s| {
            Some(StuckSession {
                number: s.number,
                key: s.stable_key(),
                project: s.project_name().to_owned(),
                title: s.display_title().to_owned(),
                reason: stuck_reason(plexa, s, now)?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plexa::tests::sample_session;
    use chrono::Duration as ChronoDuration;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Fake {
        receipt: String,
        prompts: Mutex<Option<mpsc::Receiver<SessionNews>>>,
        turn_prompt: Option<String>,
        session: Option<PlexaSession>,
        screen: Option<String>,
    }

    impl PlexaClient for Fake {
        fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
            Ok(self.session.clone().into_iter().collect())
        }
        fn last_message(&self, _: u32, _: Option<&str>) -> Result<Option<String>> {
            Ok(None)
        }
        fn send_message(&self, _: u32, _: Option<&str>, _: &str) -> Result<()> {
            Ok(())
        }
        fn send_with_receipt(&self, _: u32, _: Option<&str>, _: &str) -> Result<SendReceipt> {
            Ok(SendReceipt::parse(&self.receipt))
        }
        fn reports_turns(&self) -> bool {
            true
        }
        fn last_turn(&self, _: u32, _: Option<&str>) -> Result<Option<LastTurn>> {
            Ok(Some(LastTurn {
                prompt: self.turn_prompt.clone(),
                ..LastTurn::default()
            }))
        }
        fn watch_prompts(&self, _: u32) -> Option<PromptWatch> {
            self.prompts.lock().unwrap().take().map(PromptWatch::from_receiver)
        }
        fn screen_tail(&self, _: u32, _: Option<&str>, _: usize) -> Result<Option<String>> {
            Ok(self.screen.clone())
        }
    }

    const MESSAGE: &str = "[Voice note via Jimmy]\nMake the last stretch of the lane brighter and rebuild.";

    fn receipt(text: &str) -> String {
        serde_json::json!({"session": 54, "message": text}).to_string()
    }

    const NEXT_STEP: &str = "Queued for Agy 54: it's working, and gets your message at its next step.";
    const WHEN_DONE: &str = "Queued for Agy 54: it's working, and gets your message when it finishes.";

    fn prompted(text: &str, busy: bool) -> SessionNews {
        SessionNews::Prompted {
            text: text.to_owned(),
            busy,
        }
    }

    fn deliver(fake: &Fake) -> Delivery {
        Dispatch::send(fake, 54, None, MESSAGE)
            .unwrap()
            .settle(fake, Duration::from_millis(30))
    }

    #[test]
    fn receipts_from_plexa_are_understood() {
        for (text, want) in [
            ("Delivered to Agy 54.", ReceiptState::Delivered),
            ("Waiting for Agy 54: it's asking the user something, and gets your message once they answer.", ReceiptState::WaitingOnPrompt),
            ("Waiting for Agy 54: the user is typing there, and it gets your message once they send or clear it.", ReceiptState::WaitingOnDraft),
            ("Queued for Agy 54: it's working, and gets your message at its next step.", ReceiptState::QueuedNextStep),
            ("Queued for Agy 54: it's working, and gets your message when it finishes.", ReceiptState::QueuedAfterTurn),
            ("Queued for Agy 54: it gets your message as soon as it's ready.", ReceiptState::QueuedUntilReady),
            ("Something new", ReceiptState::Unknown),
        ] {
            assert_eq!(SendReceipt::parse(&receipt(text)).state, want, "{text}");
        }
        let many = format!("[{}]", receipt("Delivered to Agy 54."));
        assert_eq!(SendReceipt::parse(&many).state, ReceiptState::Delivered);
    }

    #[test]
    fn picked_up_needs_evidence() {
        // Seen in the event stream.
        let (tx, rx) = mpsc::channel();
        tx.send(prompted("[Voice note via Jimmy] something else entirely", true)).unwrap();
        tx.send(prompted(MESSAGE, true)).unwrap();
        let fake = Fake {
            receipt: receipt("Queued for Agy 54: it's working, and gets your message at its next step."),
            prompts: Mutex::new(Some(rx)),
            ..Fake::default()
        };
        assert!(deliver(&fake).is_picked_up());

        // Seen in the turn history, cut short by Plexa.
        let fake = Fake {
            receipt: receipt("Delivered to Agy 54."),
            turn_prompt: Some("[Voice note via Jimmy] Make the last stretch of the lane bri…".into()),
            ..Fake::default()
        };
        assert!(deliver(&fake).is_picked_up());

        // "Delivered" alone is not proof, and another message is not ours.
        let fake = Fake {
            receipt: receipt("Delivered to Agy 54."),
            turn_prompt: Some("[Voice note via Jimmy] Fix the stairs".into()),
            ..Fake::default()
        };
        let delivery = deliver(&fake);
        assert_eq!(delivery.state, DeliveryState::Unconfirmed);
        assert_ne!(delivery.action_status(), ActionStatus::Sent);
    }

    #[test]
    fn a_message_behind_a_leftover_shell_is_reported_as_not_picked_up() {
        // The #54 case: idle prompt, one background shell, `working` for 45 minutes.
        let now = Utc::now();
        let mut session = sample_session(54, "/srv/game", "Map", "claude");
        session.status = "working".into();
        session.active_at = Some((now - ChronoDuration::minutes(45)).to_rfc3339());
        let mut fake = Fake {
            receipt: receipt("Queued for Claude 54: it's working, and gets your message when it finishes."),
            session: Some(session.clone()),
            screen: Some("Cooked for 1h 33m · done 11:41 PM · 1 shell still running ❯".into()),
            ..Fake::default()
        };
        let delivery = deliver(&fake);
        assert_eq!(delivery.state, DeliveryState::NotPickedUp);
        assert_eq!(delivery.action_status(), ActionStatus::Failed);
        assert!(delivery.spoken(54).contains("background shell"), "{}", delivery.spoken(54));
        assert_eq!(find_stuck_sessions(&fake, &[session], now).len(), 1);

        // Really working: queued, and said so.
        fake.screen = Some("Compiling (4m · still thinking) · esc to interrupt".into());
        let delivery = deliver(&fake);
        assert_eq!(delivery.state, DeliveryState::Queued);
        assert_eq!(delivery.action_status(), ActionStatus::Queued);
    }

    #[test]
    fn a_blocked_session_says_so_without_waiting() {
        let fake = Fake {
            receipt: receipt("Waiting for Agy 54: it's asking the user something, and gets your message once they answer."),
            ..Fake::default()
        };
        let started = Instant::now();
        let mut dispatch = Dispatch::send(&fake, 54, None, MESSAGE).unwrap();
        let delivery = dispatch.settle(&fake, Duration::from_secs(20));
        assert_eq!(delivery.state, DeliveryState::WaitingOnPrompt);
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn a_queued_message_is_followed_until_it_lands() {
        let (tx, rx) = mpsc::channel();
        let fake = Fake {
            receipt: receipt("Queued for Agy 54: it's working, and gets your message when it finishes."),
            prompts: Mutex::new(Some(rx)),
            ..Fake::default()
        };
        let mut dispatch = Dispatch::send(&fake, 54, None, MESSAGE).unwrap();
        assert_eq!(
            dispatch.settle(&fake, Duration::from_millis(10)).state,
            DeliveryState::Queued
        );
        tx.send(SessionNews::Finished).unwrap();
        tx.send(prompted(MESSAGE, false)).unwrap();
        let landed = dispatch
            .follow_up(&fake, Duration::from_secs(5), Duration::from_millis(10))
            .unwrap();
        assert_eq!(landed.state, DeliveryState::PickedUp);
    }

    #[test]
    fn starting_on_a_message_differs_from_hearing_it_mid_turn() {
        use SessionNews::Finished;
        let state = |said: &str, news: Vec<SessionNews>| {
            let (tx, rx) = mpsc::channel();
            news.into_iter().for_each(|n| tx.send(n).unwrap());
            let fake = Fake {
                receipt: receipt(said),
                prompts: Mutex::new(Some(rx)),
                ..Fake::default()
            };
            let delivery = deliver(&fake);
            (delivery.state, delivery.spoken(54))
        };
        // It was free, and is already shown as working when the event arrives.
        for busy in [false, true] {
            let (started, spoken) = state("Delivered to Agy 54.", vec![prompted(MESSAGE, busy)]);
            assert_eq!(started, DeliveryState::PickedUp);
            assert_eq!(spoken, "Session 54 is working on it.");
        }
        // Read in between, while the old work goes on.
        let (heard, spoken) = state(NEXT_STEP, vec![prompted(MESSAGE, true)]);
        assert_eq!(heard, DeliveryState::HeardMidTurn);
        assert!(spoken.contains("still busy"), "{spoken}");
        // The old turn ended first, so this one is about the message.
        for news in [vec![Finished, prompted(MESSAGE, true)], vec![prompted(MESSAGE, false)]] {
            assert_eq!(state(NEXT_STEP, news).0, DeliveryState::PickedUp);
        }
        for said in [NEXT_STEP, WHEN_DONE] {
            let (waiting, spoken) = state(said, vec![]);
            assert_eq!(waiting, DeliveryState::Queued);
            assert!(spoken.contains("waiting in its inbox"), "{spoken}");
        }
    }

    #[test]
    fn plexas_events_tell_whether_the_session_was_busy() {
        let event = |kind: &str, status: &str| {
            SessionNews::from_event(&serde_json::json!({
                "type": kind, "session": {"number": 54, "status": status}, "text": "Hi", "from": "person",
            }))
        };
        assert_eq!(event("session.prompted", "idle"), Some(prompted("Hi", false)));
        assert_eq!(event("session.prompted", "working"), Some(prompted("Hi", true)));
        assert_eq!(event("session.finished", "idle"), Some(SessionNews::Finished));
        assert_eq!(event("session.state", "working"), None);
    }
}
