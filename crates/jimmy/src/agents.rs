//! Where the hub gets its agent sessions from.
//!
//! [`AgentSource`] is everything the companion app needs from a tool that runs
//! coding agents. [`PlexaSource`] is the first one. It drives the `plexa`
//! command line and keeps what Plexa actually answered: the full prompt, the
//! real delivery receipt, and the difference between "nothing is being asked"
//! and "couldn't find out".
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

/// One agent session, whichever tool runs it.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AgentSession {
    /// Unique across sources and stable for the session's life: `plexa:<key>`.
    pub id: String,
    #[serde(skip)]
    pub key: String,
    pub source: &'static str,
    /// The short number people say. It can be reused, so it is only a label.
    pub number: Option<u32>,
    pub title: String,
    pub name: String,
    pub agent: String,
    /// `starting`, `working`, `needs_you`, `idle`, `ended` or `failed`.
    pub status: String,
    pub asking: Option<String>,
    pub project: String,
    pub project_name: String,
    pub branch: Option<String>,
    pub parent: Option<u32>,
    pub model: Option<String>,
    pub context_percent: Option<f64>,
    /// Helpers still running inside the session.
    pub helpers: usize,
    pub unread: bool,
    /// Whether it takes messages. Plain shells don't.
    pub can_message: bool,
    pub started_at: Option<String>,
    pub active_at: Option<String>,
}

impl AgentSession {
    pub fn needs_you(&self) -> bool {
        self.status == "needs_you" || self.asking.is_some()
    }

    /// How people refer to it: `#12`, or the title where there is no number.
    pub fn label(&self) -> String {
        match self.number {
            Some(n) => format!("#{n}"),
            None => self.title.clone(),
        }
    }
}

/// One exchange in a session's conversation.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AgentTurn {
    pub id: String,
    pub state: String,
    pub prompt: String,
    pub answer: String,
    pub started_at: Option<String>,
    pub ended_at: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChangedFile {
    pub path: String,
    pub change: String,
    pub added: Option<u64>,
    pub removed: Option<u64>,
    pub at: Option<String>,
}

/// What a session is asking, whole. Never shortened: people approve from this.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Prompt {
    pub id: String,
    /// `approval`, `question` or `plan`.
    pub kind: String,
    pub title: String,
    pub subject: Option<Subject>,
    pub questions: Vec<Question>,
    /// Which question the agent is showing now.
    pub current: usize,
    /// Why the last answer didn't take, when it didn't.
    pub problem: Option<String>,
    /// What saying yes would do that can't be taken back, like "push code".
    pub risk: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Subject {
    Command {
        command: String,
        reason: Option<String>,
    },
    Files {
        paths: Vec<String>,
    },
    Plan {
        text: String,
    },
    Text {
        text: String,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Question {
    pub header: Option<String>,
    pub text: String,
    pub multi: bool,
    pub options: Vec<Choice>,
    /// What the agent calls answering in words, when it allows that.
    pub typed: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Choice {
    pub label: String,
    pub description: Option<String>,
    /// `allow`, `allow_always`, `deny`, `deny_with_note` or `answer`.
    pub role: String,
}

/// A person's answer to a [`Prompt`].
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// Option numbers, counted from 1 as the agent shows them.
    Options(Vec<usize>),
    Text(String),
    /// Turn it down and say what to do instead.
    DenyWithNote(String),
}

/// What became of a message, as the tool itself reported it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Delivery {
    /// The agent began a turn with it.
    Started,
    /// The agent has it.
    Delivered,
    /// The agent is busy and gets it later.
    Queued,
    /// Something a person must do first is in the way.
    Waiting,
    /// No receipt came back, so it may or may not have arrived.
    Unconfirmed,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Receipt {
    pub delivery: Delivery,
    pub detail: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interrupted {
    Stopped,
    /// There was no turn to stop.
    AlreadyIdle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    Offline,
    NotFound,
    Refused,
    /// It didn't answer in time. For a change, that means "unknown".
    TimedOut,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SourceError {
    pub kind: ErrorKind,
    pub message: String,
}

impl SourceError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SourceError {}

pub type SourceResult<T> = std::result::Result<T, SourceError>;

/// Something a source reported while being followed.
#[derive(Clone, Debug, PartialEq)]
pub enum AgentEvent {
    /// The stream (re)started, so anything may have changed meanwhile.
    Connected,
    Disconnected(String),
    Changed(AgentSession),
    /// It ended or closed. Only a fresh list says which.
    Ended,
    /// A message reached the session's prompt.
    Prompted {
        session: AgentSession,
        text: String,
    },
}

/// A tool that runs agent sessions. Calls block; the hub runs them off its
/// own threads. `key` is [`AgentSession::key`].
pub trait AgentSource: Send + Sync + 'static {
    /// Short prefix used in session ids.
    fn id(&self) -> &'static str;
    fn list(&self) -> SourceResult<Vec<AgentSession>>;
    /// Turn 1 is the latest. `None` once there are no older turns.
    fn transcript(&self, key: &str, turn: u32) -> SourceResult<Option<AgentTurn>>;
    fn screen(&self, key: &str, lines: u32) -> SourceResult<String>;
    fn changes(&self, key: &str) -> SourceResult<Vec<ChangedFile>>;
    fn prompt(&self, key: &str) -> SourceResult<Option<Prompt>>;
    fn send(&self, key: &str, text: &str) -> SourceResult<Receipt>;
    fn interrupt(&self, key: &str) -> SourceResult<Interrupted>;
    /// Answers prompt `prompt_id`, and refuses if another one is showing now.
    fn answer(&self, key: &str, prompt_id: &str, answer: &Answer) -> SourceResult<()>;
    /// Brings the session up in the tool's own window.
    fn open(&self, key: &str) -> SourceResult<()>;
    /// Reports events until `stop` is set.
    fn follow(&self, stop: &AtomicBool, sink: &dyn Fn(AgentEvent));
}

const READ_TIMEOUT: Duration = Duration::from_secs(12);
const WRITE_TIMEOUT: Duration = Duration::from_secs(25);
/// Every session event. File changes are left out: they are frequent and the
/// app asks for them only when someone looks.
const EVENT_TYPES: &str = "session.started,session.prompted,session.working,session.needs_you,\
session.answered,session.finished,session.ended,session.renamed,subagent.started,\
subagent.finished,plexa.restarted";

pub struct PlexaSource {
    program: String,
}

impl PlexaSource {
    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
        }
    }

    fn run(&self, args: &[&str], stdin: Option<&str>, timeout: Duration) -> SourceResult<Value> {
        let mut child = Command::new(&self.program)
            .args(args)
            .arg("--json")
            .stdin(if stdin.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| {
                SourceError::new(ErrorKind::Offline, format!("Couldn't run plexa: {err}"))
            })?;
        // Pipes are served on their own threads, so a long message or a long
        // answer can't fill one and leave both sides waiting.
        if let (Some(text), Some(mut pipe)) = (stdin, child.stdin.take()) {
            let text = text.to_owned();
            thread::spawn(move || {
                let _ = pipe.write_all(text.as_bytes());
            });
        }
        let stdout = read_all(child.stdout.take());
        let stderr = read_all(child.stderr.take());
        let Some(code) = wait_until(&mut child, Instant::now() + timeout) else {
            return Err(SourceError::new(
                ErrorKind::TimedOut,
                format!("Plexa didn't answer within {} seconds.", timeout.as_secs()),
            ));
        };
        let out = stdout.recv_timeout(READ_TIMEOUT).unwrap_or_default();
        let err = stderr.recv_timeout(READ_TIMEOUT).unwrap_or_default();
        if code != 0 {
            return Err(plexa_error(code, &err));
        }
        if out.trim().is_empty() {
            return Ok(Value::Null);
        }
        serde_json::from_str(&out).map_err(|err| {
            SourceError::new(
                ErrorKind::Failed,
                format!("Plexa's answer wasn't readable: {err}"),
            )
        })
    }
}

fn read_all(pipe: Option<impl Read + Send + 'static>) -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut bytes = Vec::new();
        if let Some(mut pipe) = pipe {
            let _ = pipe.read_to_end(&mut bytes);
        }
        let _ = tx.send(String::from_utf8_lossy(&bytes).into_owned());
    });
    rx
}

fn wait_until(child: &mut Child, deadline: Instant) -> Option<i32> {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status.code().unwrap_or(1)),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(8)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Plexa exits 3 for a missing session, 4 when it isn't running and 5 when it
/// won't do something, with `{"error":{"code","message"}}` on stderr.
fn plexa_error(code: i32, stderr: &str) -> SourceError {
    let message = stderr
        .lines()
        .rev()
        .find_map(|line| {
            let value: Value = serde_json::from_str(line.trim()).ok()?;
            value["error"]["message"].as_str().map(str::to_owned)
        })
        .or_else(|| {
            let text = stderr.trim();
            (!text.is_empty()).then(|| text.to_owned())
        })
        .unwrap_or_else(|| format!("Plexa stopped with code {code}."));
    let kind = match code {
        3 => ErrorKind::NotFound,
        4 => ErrorKind::Offline,
        5 => ErrorKind::Refused,
        _ => ErrorKind::Failed,
    };
    SourceError::new(kind, message)
}

fn text(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn parse_session(value: &Value) -> Option<AgentSession> {
    let number = value["number"].as_u64().and_then(|n| u32::try_from(n).ok());
    let key = text(&value["key"]).or_else(|| number.map(|n| n.to_string()))?;
    let name = text(&value["name"]).unwrap_or_default();
    let agent = text(&value["agent"]).unwrap_or_default();
    let project = text(&value["project"])
        .or_else(|| text(&value["folder"]))
        .unwrap_or_default();
    let project_name = Path::new(&project)
        .file_name()
        .map_or_else(|| project.clone(), |n| n.to_string_lossy().into_owned());
    let status = text(&value["status"]).unwrap_or_else(|| "idle".into());
    let asking = text(&value["asking"]).or_else(|| text(&value["asking"]["title"]));
    let over = matches!(status.as_str(), "ended" | "failed");
    Some(AgentSession {
        id: format!("plexa:{key}"),
        key,
        source: "plexa",
        number,
        title: text(&value["title"])
            .or_else(|| text(&value["heading"]))
            .unwrap_or_else(|| name.clone()),
        name,
        can_message: agent != "shell" && !over,
        agent,
        asking: asking.filter(|_| !over),
        status,
        project,
        project_name,
        branch: text(&value["branch"]),
        parent: value["parent"].as_u64().and_then(|n| u32::try_from(n).ok()),
        model: text(&value["model"]),
        context_percent: value["context"]["percent"].as_f64(),
        helpers: value["subagents"].as_array().map_or(0, |all| {
            all.iter()
                .filter(|s| s["done"] != Value::Bool(true))
                .count()
        }),
        unread: value["unread"] == Value::Bool(true),
        started_at: text(&value["started_at"]),
        active_at: text(&value["active_at"]),
    })
}

fn parse_turn(value: &Value) -> Option<AgentTurn> {
    value.as_object()?;
    Some(AgentTurn {
        id: text(&value["id"]).unwrap_or_default(),
        state: text(&value["state"]).unwrap_or_default(),
        prompt: text(&value["prompt"]).unwrap_or_default(),
        answer: text(&value["answer"]).unwrap_or_default(),
        started_at: text(&value["started_at"]),
        ended_at: text(&value["ended_at"]),
    })
}

fn parse_prompt(value: &Value) -> Option<Prompt> {
    value.as_object()?;
    let id = match &value["id"] {
        Value::Number(n) => n.to_string(),
        other => text(other)?,
    };
    let subject = &value["subject"];
    let subject = if let Some(command) = text(&subject["Command"]["command"]) {
        Some(Subject::Command {
            command,
            reason: text(&subject["Command"]["reason"]),
        })
    } else if let Some(paths) = subject["Edit"]["paths"].as_array() {
        Some(Subject::Files {
            paths: paths.iter().filter_map(text).collect(),
        })
    } else if let Some(text) = text(&subject["Plan"]["text"]) {
        Some(Subject::Plan { text })
    } else {
        text(&subject["Text"]["text"]).map(|text| Subject::Text { text })
    };
    let risk = match &subject {
        Some(Subject::Command { command, .. }) => {
            crate::board::risk_label(&jimmy_plaud::risk::assess_command(command).kinds())
        }
        _ => None,
    };
    let questions = value["questions"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|q| Question {
            header: text(&q["header"]),
            text: text(&q["text"]).unwrap_or_default(),
            multi: q["multi"] == Value::Bool(true),
            options: q["options"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|o| Choice {
                    label: text(&o["label"]).unwrap_or_default(),
                    description: text(&o["description"]),
                    role: match o["role"].as_str() {
                        Some("Allow") => "allow",
                        Some("AllowAlways") => "allow_always",
                        Some("Deny") => "deny",
                        Some("DenyWithNote") => "deny_with_note",
                        _ => "answer",
                    }
                    .into(),
                })
                .collect(),
            typed: text(&q["typed"]),
        })
        .collect();
    Some(Prompt {
        id,
        kind: text(&value["kind"])
            .unwrap_or_else(|| "question".into())
            .to_lowercase(),
        title: text(&value["title"]).unwrap_or_default(),
        subject,
        questions,
        current: value["current"].as_u64().unwrap_or(0) as usize,
        problem: text(&value["busy"]["Failed"]),
        risk,
    })
}

/// Plexa says in words what became of a message. The first word is the state.
fn parse_receipt(value: &Value) -> Receipt {
    let detail = text(&value["message"]).unwrap_or_default();
    let delivery = match detail.split_whitespace().next() {
        Some("Delivered") => Delivery::Delivered,
        Some("Queued") => Delivery::Queued,
        Some("Waiting") => Delivery::Waiting,
        _ => Delivery::Unconfirmed,
    };
    Receipt { delivery, detail }
}

fn parse_event(value: &Value) -> Option<AgentEvent> {
    let session = parse_session(&value["session"]);
    match value["type"].as_str()? {
        "plexa.restarted" => Some(AgentEvent::Connected),
        "session.ended" => Some(AgentEvent::Ended),
        "session.prompted" => Some(AgentEvent::Prompted {
            session: session?,
            text: text(&value["text"]).unwrap_or_default(),
        }),
        _ => session.map(AgentEvent::Changed),
    }
}

impl AgentSource for PlexaSource {
    fn id(&self) -> &'static str {
        "plexa"
    }

    fn list(&self) -> SourceResult<Vec<AgentSession>> {
        let value = self.run(&["list", "--all"], None, READ_TIMEOUT)?;
        let rows = value
            .as_array()
            .or_else(|| value["sessions"].as_array())
            .ok_or_else(|| {
                SourceError::new(ErrorKind::Failed, "Plexa's session list wasn't readable.")
            })?;
        Ok(rows.iter().filter_map(parse_session).collect())
    }

    fn transcript(&self, key: &str, turn: u32) -> SourceResult<Option<AgentTurn>> {
        let turn_arg = turn.to_string();
        match self.run(&["last", key, "--turn", &turn_arg], None, READ_TIMEOUT) {
            Ok(value) => Ok(parse_turn(&value["turn"])),
            // Asking past the first turn is how the end of the history shows.
            Err(err)
                if err.kind == ErrorKind::Refused && err.message.contains("hasn't recorded") =>
            {
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    fn screen(&self, key: &str, lines: u32) -> SourceResult<String> {
        let lines = lines.to_string();
        let value = self.run(&["screen", key, "--lines", &lines], None, READ_TIMEOUT)?;
        Ok(value["screen"]
            .as_str()
            .or_else(|| value["text"].as_str())
            .unwrap_or_default()
            .trim_end()
            .to_owned())
    }

    fn changes(&self, key: &str) -> SourceResult<Vec<ChangedFile>> {
        let value = self.run(&["changes", key], None, READ_TIMEOUT)?;
        Ok(value["files"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|f| {
                Some(ChangedFile {
                    path: text(&f["path"])?,
                    change: text(&f["change"]).unwrap_or_default(),
                    added: f["added"].as_u64(),
                    removed: f["removed"].as_u64(),
                    at: text(&f["at"]),
                })
            })
            .collect())
    }

    fn prompt(&self, key: &str) -> SourceResult<Option<Prompt>> {
        match self.run(&["answer", key], None, READ_TIMEOUT) {
            Ok(value) => Ok(parse_prompt(&value)),
            Err(err) if err.message.contains("isn't asking") => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn send(&self, key: &str, text: &str) -> SourceResult<Receipt> {
        match self.run(&["send", key, "-"], Some(text), WRITE_TIMEOUT) {
            Ok(value) => Ok(parse_receipt(&value)),
            Err(err) if err.kind == ErrorKind::TimedOut => Ok(Receipt {
                delivery: Delivery::Unconfirmed,
                detail: "Plexa didn't confirm this. Check the session before sending it again."
                    .into(),
            }),
            Err(err) => Err(err),
        }
    }

    fn interrupt(&self, key: &str) -> SourceResult<Interrupted> {
        match self.run(&["interrupt", key], None, WRITE_TIMEOUT) {
            Ok(_) => Ok(Interrupted::Stopped),
            Err(err) if err.message.contains("isn't working") => Ok(Interrupted::AlreadyIdle),
            Err(err) => Err(err),
        }
    }

    fn answer(&self, key: &str, prompt_id: &str, answer: &Answer) -> SourceResult<()> {
        // `plexa answer` answers whatever is on screen, so look first: an
        // approval must never land on a prompt the person didn't read.
        let refused = |message: &str| Err(SourceError::new(ErrorKind::Refused, message));
        let Some(live) = self.prompt(key)? else {
            return refused("It isn't asking anything now.");
        };
        if live.id != prompt_id {
            return refused("It's asking something else now. Read the new question first.");
        }
        if live.questions.len() > 1 {
            return refused(
                "This one has several questions, and they can only be answered together in Plexa.",
            );
        }
        let numbers: Vec<String>;
        let mut args = vec!["answer", key];
        match answer {
            Answer::Options(picked) => {
                let options = live.questions.first().map_or(0, |q| q.options.len());
                if picked.is_empty() || picked.iter().any(|&n| n == 0 || n > options) {
                    return refused("That option isn't there any more.");
                }
                numbers = picked.iter().map(usize::to_string).collect();
                args.extend(numbers.iter().map(String::as_str));
            }
            Answer::Text(text) => args.extend(["--text", text]),
            Answer::DenyWithNote(note) => args.extend(["--note", note]),
        }
        self.run(&args, None, WRITE_TIMEOUT).map(drop)
    }

    fn open(&self, key: &str) -> SourceResult<()> {
        self.run(&["show", key], None, READ_TIMEOUT).map(drop)
    }

    fn follow(&self, stop: &AtomicBool, sink: &dyn Fn(AgentEvent)) {
        let mut backoff = Duration::from_secs(1);
        while !stop.load(Ordering::Acquire) {
            let started = Instant::now();
            let reason = self.follow_once(stop, sink);
            if stop.load(Ordering::Acquire) {
                return;
            }
            sink(AgentEvent::Disconnected(reason));
            if started.elapsed() > Duration::from_secs(60) {
                backoff = Duration::from_secs(1);
            }
            let until = Instant::now() + backoff;
            while Instant::now() < until && !stop.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(100));
            }
            backoff = (backoff * 2).min(Duration::from_secs(15));
        }
    }
}

impl PlexaSource {
    /// Follows one `plexa events` process and says why it ended.
    fn follow_once(&self, stop: &AtomicBool, sink: &dyn Fn(AgentEvent)) -> String {
        let mut child = match Command::new(&self.program)
            .args(["events", "--all", "--json", "--type", EVENT_TYPES])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(child) => child,
            Err(err) => return format!("Couldn't run plexa: {err}"),
        };
        let (tx, rx) = mpsc::channel();
        if let Some(stdout) = child.stdout.take() {
            thread::spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let Ok(line) = line else { break };
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            });
        }
        let stderr = read_all(child.stderr.take());
        sink(AgentEvent::Connected);
        loop {
            match rx.recv_timeout(Duration::from_millis(400)) {
                Ok(line) => {
                    if let Some(event) = serde_json::from_str(&line)
                        .ok()
                        .as_ref()
                        .and_then(parse_event)
                    {
                        sink(event);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) if !stop.load(Ordering::Acquire) => {}
                Err(_) => break,
            }
            if stop.load(Ordering::Acquire) {
                break;
            }
        }
        let _ = child.kill();
        let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(1);
        let err = stderr.recv_timeout(READ_TIMEOUT).unwrap_or_default();
        plexa_error(code, &err).message
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_session_keeps_its_stable_key_and_hides_nothing() {
        let session = parse_session(&json!({
            "number": 7, "key": "k-7", "name": "Claude 1", "title": "Fix the parser",
            "agent": "claude", "status": "needs_you", "asking": "Run a command?",
            "project": "/work/widgets", "context": {"percent": 41.5},
            "subagents": [{"done": true}, {"done": false}], "unread": true
        }))
        .unwrap();
        assert_eq!(session.id, "plexa:k-7");
        assert_eq!(session.project_name, "widgets");
        assert_eq!(session.helpers, 1);
        assert!(session.needs_you() && session.can_message);
    }

    #[test]
    fn a_prompt_keeps_the_whole_command() {
        let command = format!("deploy --only {}", "x".repeat(2_000));
        let prompt = parse_prompt(&json!({
            "id": 91, "kind": "Approval", "title": "Run this command?",
            "subject": {"Command": {"command": command, "reason": "to release"}},
            "questions": [{"text": "Run it?", "multi": false, "options": [
                {"label": "Yes", "role": "Allow"}, {"label": "No", "role": "Deny"}]}],
            "current": 0, "busy": null
        }))
        .unwrap();
        assert_eq!(prompt.id, "91");
        assert_eq!(prompt.kind, "approval");
        assert_eq!(prompt.questions[0].options[1].role, "deny");
        let Some(Subject::Command { command: kept, .. }) = prompt.subject else {
            panic!("no command");
        };
        assert_eq!(kept, command);
    }

    #[test]
    fn receipts_say_what_happened_to_the_message() {
        let state = |message: &str| parse_receipt(&json!({"message": message})).delivery;
        assert_eq!(state("Delivered to Claude 1."), Delivery::Delivered);
        assert_eq!(
            state("Queued for Claude 1: it's working, and gets your message when it finishes."),
            Delivery::Queued
        );
        assert_eq!(
            state("Waiting for Claude 1: it's asking the user something."),
            Delivery::Waiting
        );
        assert_eq!(state("Something new"), Delivery::Unconfirmed);
    }

    #[test]
    fn errors_carry_plexas_own_words() {
        let err = plexa_error(
            3,
            "{\"error\":{\"code\":\"missing\",\"message\":\"No session 9.\"}}\n",
        );
        assert_eq!(err.kind, ErrorKind::NotFound);
        assert_eq!(err.message, "No session 9.");
        assert_eq!(plexa_error(4, "").kind, ErrorKind::Offline);
    }
}
