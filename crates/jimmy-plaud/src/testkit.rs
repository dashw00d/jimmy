//! A pretend Plexa for tests: remembers what was sent, answered and stopped.
use crate::{
    delivery::{LastTurn, PromptWatch, SendReceipt, SessionNews},
    plexa::{InterruptOutcome, PlexaClient, PlexaSession},
    prompt::PendingPrompt,
};
use anyhow::Result;
use chrono::{DateTime, Utc};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard, mpsc},
};

pub type Answer = (u32, Option<u32>, Option<String>);

#[derive(Default)]
pub struct FakeState {
    pub sessions: Vec<PlexaSession>,
    pub prompts: BTreeMap<u32, PendingPrompt>,
    pub screens: BTreeMap<u32, String>,
    pub turns: BTreeMap<u32, LastTurn>,
    pub sent: Vec<(u32, String)>,
    pub answered: Vec<Answer>,
    pub interrupted: Vec<u32>,
    /// What `plexa send` replies. Empty means "Delivered".
    pub receipt: String,
    /// Sessions take a message as soon as it is sent.
    pub picks_up: bool,
    /// What the session does after the next message.
    pub news: Option<mpsc::Receiver<SessionNews>>,
}

#[derive(Clone, Default)]
pub struct FakePlexa(Arc<Mutex<FakeState>>);

impl FakePlexa {
    /// Sessions that take messages right away.
    pub fn with(sessions: Vec<PlexaSession>) -> Self {
        let fake = Self::default();
        {
            let mut state = fake.state();
            state.sessions = sessions;
            state.picks_up = true;
        }
        fake
    }

    pub fn state(&self) -> MutexGuard<'_, FakeState> {
        self.0.lock().unwrap()
    }

    pub fn ask(&self, session: u32, prompt: serde_json::Value) {
        let parsed = PendingPrompt::parse(true, &prompt.to_string(), "");
        assert!(parsed.details().is_some(), "unreadable test prompt");
        self.state().prompts.insert(session, parsed);
    }
}

pub fn session(number: u32, status: &str, active_at: DateTime<Utc>) -> PlexaSession {
    PlexaSession {
        number,
        key: format!("key-{number}"),
        name: format!("Agent {number}"),
        heading: None,
        title: Some(format!("Task {number}")),
        agent: "claude".into(),
        status: status.into(),
        project: Some("/srv/demo".into()),
        folder: None,
        branch: None,
        started_at: Some((active_at - chrono::Duration::hours(3)).to_rfc3339()),
        active_at: Some(active_at.to_rfc3339()),
        asking: (status == "needs_you").then(|| serde_json::json!("Run a command")),
        unread: false,
        parent: None,
        you: false,
    }
}

/// A permission prompt for one shell command, as `plexa answer N --json` prints it.
pub fn command_prompt(id: u64, command: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id, "kind": "Approval", "title": "Run a command",
        "subject": {"Command": {"command": command, "reason": null}},
        "questions": [{"text": "Do you want to proceed?", "options": [
            {"label": "Yes", "role": "Allow"},
            {"label": "No", "role": "Deny"}
        ]}],
    })
}

impl PlexaClient for FakePlexa {
    fn list_sessions(&self) -> Result<Vec<PlexaSession>> {
        Ok(self.state().sessions.clone())
    }
    fn last_message(&self, n: u32, _: Option<&str>) -> Result<Option<String>> {
        Ok(self.state().turns.get(&n).and_then(|t| t.answer.clone()))
    }
    fn send_message(&self, n: u32, p: Option<&str>, message: &str) -> Result<()> {
        self.send_with_receipt(n, p, message).map(|_| ())
    }
    fn send_with_receipt(&self, n: u32, _: Option<&str>, message: &str) -> Result<SendReceipt> {
        let mut state = self.state();
        state.sent.push((n, message.to_owned()));
        if state.picks_up {
            state.turns.entry(n).or_default().prompt = Some(message.to_owned());
        }
        Ok(SendReceipt::parse(if state.receipt.is_empty() {
            r#"{"message":"Delivered to Agent."}"#
        } else {
            &state.receipt
        }))
    }
    fn reports_turns(&self) -> bool {
        true
    }
    fn watch_prompts(&self, _: u32) -> Option<PromptWatch> {
        self.state().news.take().map(PromptWatch::from_receiver)
    }
    fn last_turn(&self, n: u32, _: Option<&str>) -> Result<Option<LastTurn>> {
        Ok(self.state().turns.get(&n).cloned())
    }
    fn interrupt_session(&self, n: u32, _: Option<&str>) -> Result<InterruptOutcome> {
        let mut state = self.state();
        state.interrupted.push(n);
        for s in state.sessions.iter_mut().filter(|s| s.number == n) {
            s.status = "idle".into();
        }
        Ok(InterruptOutcome::Interrupted)
    }
    fn screen_tail(&self, n: u32, _: Option<&str>, _: usize) -> Result<Option<String>> {
        Ok(self.state().screens.get(&n).cloned())
    }
    fn pending_prompt(&self, n: u32, _: Option<&str>) -> Result<PendingPrompt> {
        Ok(self
            .state()
            .prompts
            .get(&n)
            .cloned()
            .unwrap_or(PendingPrompt::None))
    }
    fn answer_session(
        &self,
        n: u32,
        _: Option<&str>,
        option: Option<u32>,
        text: Option<&str>,
    ) -> Result<()> {
        let mut state = self.state();
        state.answered.push((n, option, text.map(str::to_owned)));
        state.prompts.remove(&n);
        Ok(())
    }
}
