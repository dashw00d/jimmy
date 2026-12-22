//! Drives the server the way a browser, a terminal and an attacker would:
//! over real HTTP and WebSocket connections.
use super::*;
use crate::{
    agents::{
        AgentEvent, AgentTurn, ChangedFile, Choice, Prompt, Question, Receipt, SourceResult,
        Subject,
    },
    board::{Approvals, HeldAction},
    hub::TurnState,
};
use std::{
    io::{Read, Write},
    net::TcpStream,
};
use tungstenite::{Message as WsMessage, WebSocket, client::IntoClientRequest};

const TOKEN: &str = "0123456789abcdef0123456789abcdef";

/// Two sessions: one working, one asking to run a command.
#[derive(Default)]
struct FakeSource {
    calls: Mutex<Vec<String>>,
    prompt_id: Mutex<String>,
    answered: AtomicBool,
    /// Keeps questions from being read while set.
    slow: AtomicBool,
    lists: std::sync::atomic::AtomicUsize,
    events: Mutex<Vec<AgentEvent>>,
}

fn session(key: &str, number: u32, status: &str) -> AgentSession {
    AgentSession {
        id: format!("fake:{key}"),
        key: key.into(),
        source: "fake",
        number: Some(number),
        title: format!("Session {number}"),
        project: "/work/widgets".into(),
        project_name: "widgets".into(),
        agent: "claude".into(),
        status: status.into(),
        asking: (status == "needs_you").then(|| "Run a command?".into()),
        can_message: true,
        ..AgentSession::default()
    }
}

impl FakeSource {
    fn called(&self, what: String) {
        self.calls.lock().unwrap().push(what);
    }
}

impl AgentSource for FakeSource {
    fn id(&self) -> &'static str {
        "fake"
    }
    fn list(&self) -> SourceResult<Vec<AgentSession>> {
        self.lists.fetch_add(1, Ordering::SeqCst);
        let asks = if self.answered.load(Ordering::SeqCst) {
            "working"
        } else {
            "needs_you"
        };
        Ok(vec![
            session("busy", 1, "working"),
            session("asks", 2, asks),
        ])
    }
    fn transcript(&self, key: &str, turn: u32) -> SourceResult<Option<AgentTurn>> {
        Ok((turn <= 2).then(|| AgentTurn {
            id: format!("{key}-{turn}"),
            prompt: format!("prompt {turn}"),
            answer: format!("answer {turn}"),
            ..AgentTurn::default()
        }))
    }
    fn screen(&self, _: &str, lines: u32) -> SourceResult<String> {
        Ok(format!("{lines} lines"))
    }
    fn changes(&self, _: &str) -> SourceResult<Vec<ChangedFile>> {
        Err(SourceError::new(ErrorKind::Offline, "Plexa isn't running."))
    }
    fn prompt(&self, key: &str) -> SourceResult<Option<Prompt>> {
        while self.slow.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(5));
        }
        if key != "asks" || self.answered.load(Ordering::SeqCst) {
            return Ok(None);
        }
        Ok(Some(Prompt {
            id: self.prompt_id.lock().unwrap().clone(),
            kind: "approval".into(),
            title: "Run this command?".into(),
            subject: Some(Subject::Command {
                command: "make release && make publish".into(),
                reason: None,
            }),
            questions: vec![Question {
                options: ["Yes", "No"]
                    .map(|label| Choice {
                        label: label.into(),
                        ..Choice::default()
                    })
                    .into(),
                ..Question::default()
            }],
            ..Prompt::default()
        }))
    }
    fn send(&self, key: &str, text: &str) -> SourceResult<Receipt> {
        self.called(format!("send {key} {text}"));
        Ok(Receipt {
            delivery: Delivery::Queued,
            detail: "Queued for it.".into(),
        })
    }
    fn interrupt(&self, key: &str) -> SourceResult<Interrupted> {
        self.called(format!("interrupt {key}"));
        Ok(Interrupted::AlreadyIdle)
    }
    fn answer(&self, key: &str, prompt_id: &str, answer: &Answer) -> SourceResult<()> {
        if prompt_id != *self.prompt_id.lock().unwrap() {
            return Err(SourceError::new(
                ErrorKind::Refused,
                "It's asking something else now.",
            ));
        }
        self.called(format!("answer {key} {answer:?}"));
        self.answered.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn open(&self, _: &str) -> SourceResult<()> {
        Ok(())
    }
    fn follow(&self, stop: &AtomicBool, sink: &dyn Fn(AgentEvent)) {
        sink(AgentEvent::Connected);
        while !stop.load(Ordering::Acquire) {
            for event in std::mem::take(&mut *self.events.lock().unwrap()) {
                sink(event);
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}

#[derive(Default)]
struct FakeApprovals {
    decided: Mutex<Vec<(String, bool)>>,
}

impl Approvals for FakeApprovals {
    fn pending(&self) -> Vec<HeldAction> {
        if !self.decided.lock().unwrap().is_empty() {
            return Vec::new();
        }
        vec![HeldAction {
            id: "held-1".into(),
            session: Some(1),
            project: "widgets".into(),
            title: "Send to #1".into(),
            detail: "Push the branch and deploy it.".into(),
            exact: true,
            risk: Some("push code and deploy".into()),
            about_prompt: false,
            approve_label: "Approve".into(),
            deny_label: "Deny".into(),
            created_at: String::new(),
        }]
    }
    fn approve(&self, id: &str) -> Result<String> {
        self.decided.lock().unwrap().push((id.into(), true));
        Ok("Sent.".into())
    }
    fn deny(&self, id: &str) -> Result<String> {
        self.decided.lock().unwrap().push((id.into(), false));
        Ok("Dropped.".into())
    }
}

struct Rig {
    server: AppServer,
    hub: Hub,
    source: Arc<FakeSource>,
    approvals: Arc<FakeApprovals>,
    commands: Arc<Mutex<Vec<HubCommand>>>,
    _vault: tempfile::TempDir,
}

fn rig_with(change: impl FnOnce(&mut Config)) -> Rig {
    let vault = tempfile::tempdir().unwrap();
    let hub = Hub::open(vault.path());
    let commands = Arc::new(Mutex::new(Vec::new()));
    let sent = commands.clone();
    hub.connect(move |command| {
        sent.lock().unwrap().push(command);
        true
    });
    let source = Arc::new(FakeSource::default());
    *source.prompt_id.lock().unwrap() = "p1".into();
    let approvals = Arc::new(FakeApprovals::default());
    let board = Board::start(hub.clone(), vec![source.clone()], approvals.clone());
    let mut config = Config {
        token: TOKEN.into(),
        vault: vault.path().to_owned(),
        dry_run: false,
        daemon_voice: true,
        browser_voice: None,
        hand_over: None,
    };
    change(&mut config);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = AppServer::start(listener, config, hub.clone(), board).unwrap();
    let rig = Rig {
        server,
        hub,
        source,
        approvals,
        commands,
        _vault: vault,
    };
    until(|| {
        rig.get("/api/state").1["inbox"]
            .as_array()
            .is_some_and(|i| i.len() == 2 && i[0]["prompt"]["state"] == "ready")
    });
    rig
}

fn rig() -> Rig {
    rig_with(|_| {})
}

fn until(mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(5);
    while !done() {
        assert!(Instant::now() < end, "it never happened");
        thread::sleep(Duration::from_millis(5));
    }
}

/// One request, exactly as given, so a test can get any header wrong.
fn raw(port: u16, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut request = format!(
        "{method} {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    stream
        .write_all(format!("{request}\r\n{body}").as_bytes())
        .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    let status = answer.split(' ').nth(1).unwrap().parse().unwrap();
    let body = answer.split_once("\r\n\r\n").map_or("", |(_, b)| b);
    (status, body.to_owned())
}

impl Rig {
    fn port(&self) -> u16 {
        self.server.addr.port()
    }
    fn host(&self) -> String {
        format!("127.0.0.1:{}", self.port())
    }
    fn get(&self, path: &str) -> (u16, Value) {
        let (host, auth) = (self.host(), format!("Bearer {TOKEN}"));
        let headers = [("Host", host.as_str()), ("Authorization", &auth)];
        let (status, body) = raw(self.port(), "GET", path, &headers, "");
        (status, serde_json::from_str(&body).unwrap_or_default())
    }
    fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let (host, auth) = (self.host(), format!("Bearer {TOKEN}"));
        let headers = [
            ("Host", host.as_str()),
            ("Authorization", &auth),
            ("Content-Type", "application/json"),
        ];
        let (status, body) = raw(self.port(), "POST", path, &headers, &body.to_string());
        (status, serde_json::from_str(&body).unwrap_or_default())
    }
    fn socket(
        &self,
        origin: Option<&str>,
        protocols: &str,
    ) -> Result<WebSocket<TcpStream>, String> {
        let mut request = format!("ws://{}/api/ws", self.host())
            .into_client_request()
            .unwrap();
        let headers = request.headers_mut();
        headers.insert("Sec-WebSocket-Protocol", protocols.parse().unwrap());
        if let Some(origin) = origin {
            headers.insert("Origin", origin.parse().unwrap());
        }
        let stream = TcpStream::connect(("127.0.0.1", self.port())).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        tungstenite::client(request, stream)
            .map(|(socket, _)| socket)
            .map_err(|err| err.to_string())
    }
    fn window(&self) -> WebSocket<TcpStream> {
        self.socket(
            Some(&format!("http://{}", self.host())),
            &format!("jimmy, bearer.{TOKEN}"),
        )
        .unwrap()
    }
}

/// Reads events until one `matches`.
fn event(socket: &mut WebSocket<TcpStream>, matches: impl Fn(&Value) -> bool) -> Value {
    loop {
        if let WsMessage::Text(text) = socket.read().expect("an event") {
            let value: Value = serde_json::from_str(&text).unwrap();
            if matches(&value) {
                return value;
            }
        }
    }
}

#[test]
fn nothing_is_answered_without_the_token() {
    let rig = rig();
    let host = rig.host();
    for path in [
        "/api/state",
        "/api/history",
        "/api/sessions/fake:busy/turns",
        "/api/ws",
    ] {
        assert_eq!(
            raw(rig.port(), "GET", path, &[("Host", &host)], "").0,
            401,
            "{path}"
        );
    }
    let wrong = [
        ("Host", host.as_str()),
        ("Authorization", "Bearer 0000000000000000"),
        ("Content-Type", "application/json"),
    ];
    let (status, _) = raw(rig.port(), "POST", "/api/chat", &wrong, r#"{"text":"hi"}"#);
    assert_eq!(status, 401);
    assert!(rig.commands.lock().unwrap().is_empty());
    // The page itself holds nothing secret.
    let (status, page) = raw(rig.port(), "GET", "/", &[("Host", &host)], "");
    assert_eq!(status, 200);
    assert!(!page.contains(TOKEN) && !page.contains("__NONCE__"));
}

#[test]
fn other_sites_and_rebound_names_are_turned_away() {
    let rig = rig();
    let (host, auth) = (rig.host(), format!("Bearer {TOKEN}"));
    let send = |changed: &[(&str, &str)], method: &str, path: &str| {
        let mut headers = vec![
            ("Host", host.as_str()),
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
        ];
        for (name, value) in changed {
            headers.retain(|(n, _)| n != name);
            headers.push((name, value));
        }
        raw(rig.port(), method, path, &headers, r#"{"text":"hi"}"#).0
    };
    let port = rig.port();
    let rebound = format!("evil.example:{port}");
    assert_eq!(send(&[("Host", &rebound)], "GET", "/"), 421);
    assert_eq!(send(&[("Host", "127.0.0.1")], "GET", "/api/state"), 421);
    assert_eq!(
        send(
            &[("Host", &format!("localhost:{port}"))],
            "GET",
            "/api/state"
        ),
        200
    );
    for origin in ["https://evil.example", "null", "http://127.0.0.1:1"] {
        assert_eq!(
            send(&[("Origin", origin)], "POST", "/api/chat"),
            403,
            "{origin}"
        );
        assert_eq!(
            send(&[("Origin", origin)], "GET", "/api/state"),
            403,
            "{origin}"
        );
    }
    assert_eq!(
        send(&[("Sec-Fetch-Site", "cross-site")], "POST", "/api/chat"),
        403
    );
    assert_eq!(
        send(&[("Sec-Fetch-Site", "same-site")], "GET", "/api/state"),
        403
    );
    for kind in [
        "text/plain",
        "application/x-www-form-urlencoded",
        "multipart/form-data",
    ] {
        assert_eq!(
            send(&[("Content-Type", kind)], "POST", "/api/chat"),
            415,
            "{kind}"
        );
    }
    assert!(rig.commands.lock().unwrap().is_empty());
    assert_eq!(
        send(
            &[("Origin", &format!("http://{host}"))],
            "POST",
            "/api/chat"
        ),
        200
    );
}

#[test]
fn every_changing_route_needs_a_json_body() {
    let rig = rig();
    let (host, auth) = (rig.host(), format!("Bearer {TOKEN}"));
    for path in [
        "/api/launch",
        "/api/handover",
        "/api/chat",
        "/api/chat/cancel",
        "/api/settings",
        "/api/talk",
        "/api/speak",
        "/api/refresh",
        "/api/approvals/held-1",
        "/api/sessions/fake:busy/send",
        "/api/sessions/fake:busy/interrupt",
        "/api/sessions/fake:asks/answer",
        "/api/sessions/fake:busy/open",
        "/api/transcribe",
    ] {
        let headers = [("Host", host.as_str()), ("Authorization", auth.as_str())];
        let (status, _) = raw(rig.port(), "POST", path, &headers, "");
        assert_eq!(status, 415, "{path}");
    }
    assert!(rig.source.calls.lock().unwrap().is_empty());
}

#[test]
fn the_live_view_refuses_other_sites_and_strangers() {
    let rig = rig();
    let ours = format!("http://{}", rig.host());
    let offer = format!("jimmy, bearer.{TOKEN}");
    assert!(rig.socket(Some("https://evil.example"), &offer).is_err());
    assert!(rig.socket(Some(&ours), "jimmy").is_err());
    assert!(rig.socket(Some(&ours), "jimmy, bearer.nope").is_err());
    // A terminal sends no origin.
    assert!(rig.socket(None, &offer).is_ok());
    let hello = event(&mut rig.window(), |e| e["type"] == "hello");
    assert_eq!(hello["sessions"].as_array().unwrap().len(), 2);
}

#[test]
fn a_window_opens_with_a_code_that_works_once() {
    let rig = rig();
    let (status, body) = rig.post("/api/launch", json!({}));
    assert_eq!(status, 200);
    let host = rig.host();
    let headers = [
        ("Host", host.as_str()),
        ("Content-Type", "application/json"),
    ];
    let redeem = || {
        let body = json!({"code": body["code"]}).to_string();
        raw(rig.port(), "POST", "/api/session", &headers, &body)
    };
    let (status, traded) = redeem();
    assert_eq!(status, 200);
    assert!(traded.contains(TOKEN));
    assert_eq!(redeem().0, 401);
}

#[test]
fn health_proves_it_knows_the_token_without_telling() {
    let rig = rig();
    let host = rig.host();
    let nonce = "a".repeat(32);
    let path = format!("/api/health?nonce={nonce}");
    let (_, body) = raw(rig.port(), "GET", &path, &[("Host", &host)], "");
    assert!(!body.contains(TOKEN));
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["proof"], proof(TOKEN, &nonce));
    assert!(matches!(
        crate::app::find(rig.port(), TOKEN),
        crate::app::Found::Jimmy(_)
    ));
    // Another user's Jimmy, or anything else on the port, is sent no token.
    assert!(matches!(
        crate::app::find(rig.port(), "another token entirely, 32 bytes"),
        crate::app::Found::Other
    ));
}

#[test]
fn a_public_address_needs_a_token() {
    let public = "0.0.0.0:7777".parse().unwrap();
    assert!(Security::new(public, String::new()).is_err());
    let security = Security::new(public, TOKEN.into()).unwrap();
    assert!(security.host_ok("192.168.1.20:7777"));
    assert!(!security.host_ok("evil.example:7777"));
    let local = Security::new("127.0.0.1:7777".parse().unwrap(), TOKEN.into()).unwrap();
    assert!(!local.host_ok("192.168.1.20:7777"));
    assert!(local.host_ok("[::1]:7777"));
}

#[test]
fn the_install_token_is_private_and_stays_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let token = token_in(dir.path()).unwrap();
    assert_eq!(token.len(), 64);
    assert_eq!(token_in(dir.path()).unwrap(), token);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(dir.path().join("app-token"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o077, 0);
    }
}

#[test]
fn a_direct_message_skips_the_assistant_and_shows_its_real_state() {
    let rig = rig();
    let mut window = rig.window();
    let (status, sent) = rig.post(
        "/api/sessions/fake:busy/send",
        json!({"text": "use the staging key", "interrupt": true}),
    );
    assert_eq!((status, sent["delivery"].as_str()), (200, Some("queued")));
    assert_eq!(
        *rig.source.calls.lock().unwrap(),
        ["interrupt busy", "send busy use the staging key"]
    );
    assert!(rig.commands.lock().unwrap().is_empty(), "no AI was asked");

    let is_it = |e: &Value| e["type"] == "entry" && e["entry"]["id"] == sent["entry"];
    let queued = event(&mut window, |e| {
        is_it(e) && e["entry"]["delivery"] == "queued"
    });
    assert_eq!(queued["entry"]["kind"], "direct");
    // Then the session takes it.
    rig.source
        .events
        .lock()
        .unwrap()
        .push(AgentEvent::Prompted {
            session: session("busy", 1, "working"),
            text: "use the staging key".into(),
        });
    let heard = event(&mut window, |e| {
        is_it(e) && e["entry"]["delivery"] == "delivered"
    });
    let detail = heard["entry"]["detail"].as_str().unwrap();
    assert!(detail.contains("still busy"), "{detail}");
}

#[test]
fn a_message_that_begins_a_turn_is_shown_as_started() {
    let rig = rig();
    let mut window = rig.window();
    let (_, sent) = rig.post("/api/sessions/fake:busy/send", json!({"text": "use the staging key"}));
    assert_eq!(sent["delivery"], "queued");
    let taken = AgentEvent::Prompted {
        session: session("busy", 1, "idle"),
        text: "use the staging key".into(),
    };
    rig.source.events.lock().unwrap().push(taken);
    let started = event(&mut window, |e| {
        e["type"] == "entry" && e["entry"]["id"] == sent["entry"] && e["entry"]["delivery"] == "started"
    });
    assert_eq!(started["entry"]["detail"], "#1 is working on it.");
}

#[test]
fn an_approval_answers_the_prompt_that_was_read_and_no_other() {
    let rig = rig();
    let (_, state) = rig.get("/api/state");
    let asked = &state["inbox"][0];
    assert_eq!(asked["session"]["number"], 2);
    let prompt = &asked["prompt"]["prompt"];
    assert_eq!(prompt["subject"]["command"], "make release && make publish");

    // The agent moved on to another question after this window drew the first.
    *rig.source.prompt_id.lock().unwrap() = "p2".into();
    let answer = |id: &str| {
        rig.post(
            "/api/sessions/fake:asks/answer",
            json!({"prompt": id, "options": [1]}),
        )
    };
    assert_eq!(answer("p1").0, 409);
    assert!(rig.source.calls.lock().unwrap().is_empty());

    assert_eq!(answer("p2").0, 200);
    assert_eq!(
        *rig.source.calls.lock().unwrap(),
        ["answer asks Options([1])"]
    );
    let entry = rig.hub.find(|e| e.kind == Kind::Direct).unwrap();
    assert_eq!(entry.text, "Yes");
    until(|| rig.get("/api/state").1["inbox"].as_array().unwrap().len() == 1);
    // An empty answer must never fall through to the first option.
    let (status, _) = rig.post("/api/sessions/fake:asks/answer", json!({"prompt": "p2"}));
    assert_eq!(status, 400);
}

#[test]
fn a_held_action_waits_for_a_yes_or_no() {
    let rig = rig();
    let (_, state) = rig.get("/api/state");
    let held = &state["inbox"][1];
    assert_eq!(held["action"]["detail"], "Push the branch and deploy it.");
    let (status, _) = rig.post("/api/approvals/held-1", json!({"approve": false}));
    assert_eq!(status, 200);
    assert_eq!(
        *rig.approvals.decided.lock().unwrap(),
        [("held-1".into(), false)]
    );
    until(|| rig.get("/api/state").1["inbox"].as_array().unwrap().len() == 1);
}

#[test]
fn chat_reaches_the_worker_and_every_window() {
    let rig = rig();
    let (mut one, mut two) = (rig.window(), rig.window());
    let (_, sent) = rig.post("/api/chat", json!({"text": " what's new? "}));
    let turn = sent["turn"].as_u64().unwrap();
    let HubCommand::Chat { text, speak, .. } = rig.commands.lock().unwrap()[0].clone() else {
        panic!("not a chat");
    };
    assert_eq!((text.as_str(), speak), ("what's new?", false));
    rig.hub.start_turn(turn);
    let mut reply = Entry::new(Kind::Jimmy, Source::App, "Two sessions are busy.");
    reply.turn = Some(turn);
    rig.hub.add(reply);
    rig.hub.finish_turn(turn, TurnState::Answered, None);
    for window in [&mut one, &mut two] {
        event(window, |e| e["entry"]["text"] == "Two sessions are busy.");
        event(window, |e| e["entry"]["turn_state"] == "answered");
    }
    let (_, history) = rig.get("/api/history?limit=1");
    assert_eq!(history["entries"][0]["kind"], "jimmy");
    assert_eq!(history["more"], true);
}

#[test]
fn history_looks_up_turns_until_there_are_no_more() {
    let rig = rig();
    let (_, turns) = rig.get("/api/sessions/fake:busy/turns?from=1&count=4");
    assert_eq!(turns["turns"].as_array().unwrap().len(), 2);
    assert_eq!(turns["more"], false);
    assert_eq!(rig.get("/api/sessions/fake:gone/turns").0, 404);
    let (status, body) = rig.get("/api/sessions/fake:busy/changes");
    assert_eq!((status, body["kind"].as_str()), (503, Some("offline")));
}

#[test]
fn a_dry_run_changes_nothing() {
    let rig = rig_with(|c| c.dry_run = true);
    for (path, body) in [
        ("/api/sessions/fake:busy/send", json!({"text": "hi"})),
        ("/api/sessions/fake:busy/interrupt", json!({})),
        (
            "/api/sessions/fake:asks/answer",
            json!({"prompt": "p1", "options": [1]}),
        ),
    ] {
        assert_eq!(rig.post(path, body).0, 409, "{path}");
    }
    assert!(rig.source.calls.lock().unwrap().is_empty());
}

#[test]
fn closing_the_last_window_lets_go_of_push_to_talk() {
    let rig = rig();
    let window = rig.window();
    until(|| rig.hub.windows() == 1);
    assert_eq!(rig.post("/api/talk", json!({"down": true})).0, 200);
    drop(window);
    until(|| {
        matches!(
            rig.commands.lock().unwrap()[..],
            [HubCommand::PushToTalk(true), HubCommand::PushToTalk(false)]
        )
    });
}

#[test]
fn a_window_that_reconnects_keeps_its_talk_button_held() {
    let rig = rig();
    let mut window = rig.window();
    event(&mut window, |e| e["type"] == "hello");
    assert_eq!(rig.post("/api/talk", json!({"down": true})).0, 200);
    drop(window);
    let mut window = rig.window();
    event(&mut window, |e| e["type"] == "hello");
    assert_eq!(rig.post("/api/talk", json!({"down": true})).0, 200);
    thread::sleep(TALK_GRACE + Duration::from_millis(300));
    assert!(matches!(
        rig.commands.lock().unwrap()[..],
        [HubCommand::PushToTalk(true)]
    ));
    assert_eq!(rig.post("/api/talk", json!({"down": false})).0, 200);
    assert!(matches!(
        rig.commands.lock().unwrap()[..],
        [HubCommand::PushToTalk(true), HubCommand::PushToTalk(false)]
    ));
}

#[test]
fn a_reloaded_window_does_not_leave_the_microphone_open() {
    let rig = rig();
    let mut window = rig.window();
    event(&mut window, |e| e["type"] == "hello");
    assert_eq!(rig.post("/api/talk", json!({"down": true})).0, 200);
    drop(window);
    let mut window = rig.window();
    event(&mut window, |e| e["type"] == "hello");
    until(|| {
        matches!(
            rig.commands.lock().unwrap().last(),
            Some(HubCommand::PushToTalk(false))
        )
    });
}

#[test]
fn an_idle_app_asks_for_no_lists() {
    let rig = rig();
    let before = rig.source.lists.load(Ordering::SeqCst);
    for _ in 0..20 {
        rig.source
            .events
            .lock()
            .unwrap()
            .push(AgentEvent::Changed(session("busy", 1, "idle")));
        thread::sleep(Duration::from_millis(10));
    }
    until(|| rig.get("/api/state").1["sessions"][1]["status"] == "idle");
    assert_eq!(rig.source.lists.load(Ordering::SeqCst), before);
}

#[test]
fn a_text_only_jimmy_makes_way_when_asked() {
    assert_eq!(rig().post("/api/handover", json!({})).0, 409);
    let asked = Arc::new(AtomicBool::new(false));
    let flag = asked.clone();
    let rig = rig_with(|c| {
        c.daemon_voice = false;
        c.hand_over = Some(Box::new(move || flag.store(true, Ordering::SeqCst)));
    });
    assert_eq!(rig.post("/api/handover", json!({})).0, 200);
    assert!(asked.load(Ordering::SeqCst));
    assert_eq!(rig.post("/api/settings", json!({"mode": "open"})).0, 409);
}

#[test]
fn an_empty_inbox_is_not_reported_before_anyone_has_looked() {
    let hub = Hub::in_memory();
    let mut events = hub.subscribe();
    let source = Arc::new(FakeSource::default());
    *source.prompt_id.lock().unwrap() = "p1".into();
    source.slow.store(true, Ordering::SeqCst);
    let board = Board::start(
        hub,
        vec![source.clone()],
        Arc::new(FakeApprovals::default()),
    );
    // The sessions are known by now, but not what they're asking.
    until(|| board.find("fake:asks").is_some());
    thread::sleep(Duration::from_millis(30));
    assert_eq!(board.snapshot()["loaded"], false);

    source.slow.store(false, Ordering::SeqCst);
    until(|| board.loaded());
    let mut seen = Vec::new();
    until(|| {
        while let Ok(event) = events.try_recv() {
            seen.push(serde_json::from_str::<Value>(&event).unwrap());
        }
        seen.iter().any(|e| e["type"] == "board")
    });
    // Windows get the whole picture once, and no inbox before it.
    let first = seen
        .iter()
        .find(|e| e["type"] == "board" || e["type"] == "inbox")
        .unwrap();
    assert_eq!(first["type"], "board");
    assert_eq!(first["inbox"].as_array().unwrap().len(), 2);
    board.stop();
}

#[test]
fn the_page_runs_only_its_own_script() {
    let rig = rig();
    let host = rig.host();
    let load = || {
        let mut stream = TcpStream::connect(("127.0.0.1", rig.port())).unwrap();
        let request = format!("GET / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
        stream.write_all(request.as_bytes()).unwrap();
        let mut page = String::new();
        stream.read_to_string(&mut page).unwrap();
        let start = page.find("script-src 'nonce-").expect("a policy") + 18;
        let nonce = page[start..].split('\'').next().unwrap().to_owned();
        assert!(page.contains(&format!("<script nonce=\"{nonce}\">")));
        assert_eq!(page.matches("<script").count(), 1);
        assert!(page.contains("frame-ancestors 'none'"));
        assert!(!page.contains("innerHTML"), "agent text must stay text");
        nonce
    };
    assert_ne!(load(), load());
}
