//! Runs the real worker with a pretend assistant, and talks to it the way the
//! app, the terminal and the microphone do.
use super::*;
use crate::{
    app::{Client, Found, claim_port, find},
    plaud::{PlaudLink, PlaudStarter, UpdateScope},
};
use anyhow::{Result, bail};
use jimmy_plaud::{
    BackendTurn, MicTap, OperatorBackend, OperatorConfig, PlexaOperator, StreamCallbacks, Vault,
};
use jimmy_proto::{Mode, ServerEvent};
use serde_json::{Value, json};

const TOKEN: &str = "0123456789abcdef0123456789abcdef";

/// Repeats what it has been told so far.
struct Echo;

impl OperatorBackend for Echo {
    fn model_name(&self) -> &str {
        "echo"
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
        cancel: &AtomicBool,
        _: StreamCallbacks<'_>,
    ) -> Result<BackendTurn> {
        // The prompt has the recent conversation in it as well, so what was
        // just said is what comes last.
        let mut said: Vec<(usize, &str)> = ["apples", "pears", "fall over", "take forever"]
            .into_iter()
            .filter_map(|words| Some((prompt.rfind(words)?, words)))
            .collect();
        said.sort_unstable();
        let last = said.last().map_or("nothing", |(_, words)| *words);
        if last == "fall over" {
            bail!("The assistant fell over.");
        }
        let until = Instant::now() + Duration::from_secs(30);
        while last == "take forever" && Instant::now() < until {
            if cancel.load(Ordering::Acquire) {
                bail!("cancelled");
            }
            thread::sleep(Duration::from_millis(5));
        }
        let all: Vec<&str> = said.iter().map(|(_, words)| *words).collect();
        Ok(BackendTurn {
            response: format!("You said {}.", all.join(", then ")),
            actions: Vec::new(),
            conversation_id: None,
        })
    }
}

struct NoVoice;

impl BrowserVoice for NoVoice {
    fn transcribe(&self, _: &[u8]) -> Result<String> {
        bail!("no voice here")
    }
    fn speak(&self, _: &str) -> Result<Vec<u8>> {
        bail!("no voice here")
    }
}

struct Rig {
    link: Option<PlaudLink>,
    client: Client,
    addr: SocketAddr,
    handed_over: mpsc::Receiver<()>,
    vault: tempfile::TempDir,
}

fn start(vault: tempfile::TempDir) -> Rig {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let config = OperatorConfig {
        plexa_enabled: false,
        plexa_bin: "/no/such/plexa".into(),
        ..OperatorConfig::default()
    };
    let op = PlexaOperator::new(
        Vault::open(vault.path().to_path_buf()).unwrap(),
        CliPlexaClient::new("/no/such/plexa"),
        Box::new(Echo) as Box<dyn OperatorBackend>,
        config,
    );
    let off = || Arc::new(AtomicBool::new(false));
    let (tx, handed_over) = mpsc::channel();
    let link = PlaudStarter {
        brain: PlaudBrain::Operator {
            op: Box::new(op),
            backend_kind: None,
            available_backends: Vec::new(),
            plexa_enabled: false,
        },
        wake_phrase: "hey jimmy".into(),
        wake_reply: false,
        endpoint_ms: 0,
        followup_ms: 0,
        no_tts: true,
        cue_enabled: off(),
        tray_enabled: false,
        keep_awake: false,
        aec_enabled: off(),
        mute_hotkey: Some("none".into()),
        ptt_hotkey: Some("none".into()),
        json: false,
        dry_run: false,
        auto_updates: false,
        auto_pilot: false,
        update_scope: UpdateScope::All,
        include_subagents: false,
        stale_hours: 0,
        instructions_path: None,
        hotword_refresh_secs: 0,
        no_self_update: true,
        auto_install_updates: false,
        mic_muted: off(),
        stop: off(),
        mic_tap: MicTap::new(),
        meeting_transcriber: None,
        voice_match: None,
        app: AppHost::TextOnly(TextOnly {
            listener,
            token: TOKEN.into(),
            voice: Arc::new(NoVoice),
            hand_over: Box::new(move || {
                let _ = tx.send(());
            }),
        }),
    }
    .start(Mode::Ptt, |_| {});
    let Found::Jimmy(client) = find(addr.port(), TOKEN) else {
        panic!("it isn't answering");
    };
    Rig {
        link: Some(link),
        client,
        addr,
        handed_over,
        vault,
    }
}

impl Rig {
    fn ask(&self, text: &str) -> u64 {
        let sent = self.client.post("/api/chat", &json!({"text": text}));
        sent.unwrap()["turn"].as_u64().unwrap()
    }

    /// What the microphone would send after someone said `text`.
    fn hear(&self, text: &str) {
        let event: ServerEvent = serde_json::from_value(json!({
            "type": "transcript.final", "turn": 1, "text": text, "language": "en",
        }))
        .unwrap();
        self.link.as_ref().unwrap().event(&event, None, None);
    }

    fn entry(&self, matches: impl Fn(&Value) -> bool) -> Value {
        let until = Instant::now() + Duration::from_secs(20);
        loop {
            let history = self.client.get("/api/history").unwrap();
            let entries = history["entries"].as_array().unwrap();
            if let Some(entry) = entries.iter().find(|e| matches(e)) {
                return entry.clone();
            }
            assert!(Instant::now() < until, "not in {history:#}");
            thread::sleep(Duration::from_millis(20));
        }
    }
}

#[test]
fn typing_and_speaking_are_one_conversation() {
    let rig = start(tempfile::tempdir().unwrap());
    let turn = rig.ask("I like apples");
    let reply = rig.entry(|e| e["kind"] == "jimmy" && e["turn"] == turn);
    assert_eq!(reply["text"], "You said apples.");
    assert_eq!(rig.entry(|e| e["id"] == turn)["turn_state"], "answered");

    rig.hear("hey jimmy, I like pears");
    let heard = rig.entry(|e| e["kind"] == "you" && e["source"] == "voice");
    assert!(heard["text"].as_str().unwrap().contains("pears"));
    // The answer to speech knows what was typed.
    let reply = rig.entry(|e| e["kind"] == "jimmy" && e["source"] == "voice");
    assert_eq!(reply["text"], "You said apples, then pears.");
}

#[test]
fn a_typed_turn_can_fail_or_be_stopped_and_says_so() {
    let rig = start(tempfile::tempdir().unwrap());
    let failed = rig.ask("please fall over");
    let entry = rig.entry(|e| e["id"] == failed && e["turn_state"] == "failed");
    assert!(entry["detail"].as_str().unwrap().contains("fell over"));

    let slow = rig.ask("take forever");
    let next = rig.ask("I like apples");
    rig.entry(|e| e["id"] == slow && e["turn_state"] == "thinking");
    let stop = json!({"turn": slow});
    let stopped = rig.client.post("/api/chat/cancel", &stop).unwrap();
    assert_eq!(stopped["cancelled"], true);
    rig.entry(|e| e["id"] == slow && e["turn_state"] == "cancelled");
    rig.entry(|e| e["id"] == next && e["turn_state"] == "answered");
}

#[test]
fn a_setting_typed_as_a_message_needs_no_assistant() {
    let rig = start(tempfile::tempdir().unwrap());
    assert_eq!(
        rig.client.get("/api/state").unwrap()["status"]["updates"],
        false
    );
    let turn = rig.ask("turn updates back on");
    let reply = rig.entry(|e| e["kind"] == "jimmy" && e["turn"] == turn);
    assert_eq!(reply["text"], "Updates are on.");
    assert_eq!(
        rig.client.get("/api/state").unwrap()["status"]["updates"],
        true
    );
}

#[test]
fn the_daemon_takes_the_port_and_the_conversation_over() {
    let mut rig = start(tempfile::tempdir().unwrap());
    let turn = rig.ask("I like apples");
    rig.entry(|e| e["kind"] == "jimmy" && e["turn"] == turn);
    let taking = {
        let addr = rig.addr;
        thread::spawn(move || claim_port(addr, TOKEN))
    };
    rig.handed_over
        .recv_timeout(Duration::from_secs(5))
        .expect("it was never asked to make way");
    drop(rig.link.take());
    let Claim::Bound(_listener) = taking.join().unwrap() else {
        panic!("the port wasn't given up");
    };
    let (kept, _) = Hub::open(rig.vault.path()).history(None, 10);
    assert_eq!(kept.last().unwrap().text, "You said apples.");
}

#[test]
fn a_port_someone_else_holds_is_left_alone() {
    let other = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = other.local_addr().unwrap();
    // It answers, but not as Jimmy.
    let serving = thread::spawn(move || {
        use std::io::{Read, Write};
        for stream in other.incoming().take(2) {
            let mut stream = stream.unwrap();
            let mut request = [0; 2048];
            let read = stream.read(&mut request).unwrap_or(0);
            assert!(!String::from_utf8_lossy(&request[..read]).contains(TOKEN));
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        }
    });
    assert!(matches!(
        claim_port(addr, TOKEN),
        Claim::Taken("another program")
    ));
    serving.join().unwrap();
}
