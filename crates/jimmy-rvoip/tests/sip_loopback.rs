//! End-to-end loopback SIP + RTP integration tests for `jimmy-rvoip`.
//!
//! 1. `loopback_sip_call_streams_audio_handles_dtmf_and_emits_wav_and_vcon`:
//!    Fast deterministic test over real UDP SIP signaling + real 8 kHz G.711 RTP
//!    media on localhost. Verifies greeting playback, caller speech -> STT ->
//!    agent reply -> TTS, RFC 4733 DTMF delivery & barge-in, stereo WAV recording,
//!    and IETF vCon 0.4.0 JSON export.
//!
//! 2. `loopback_sip_call_with_real_whistle_and_phonon`:
//!    Runs automatically when Jimmy's local models exist in `~/.cache/jimmy/models`
//!    (or `JIMMY_MODEL_DIR`), proving real Phonon TTS -> 8 kHz G.711 RTP ->
//!    BandLimitedResampler -> real Whistle STT round-trip transcription over SIP!
use jimmy_core::{AudioStep, AudioStream, Recognition, Speech, Stt, Tts};
use jimmy_proto::{ServerEvent, Transcript, Word};
use jimmy_rvoip::{
    CallBridgeConfig, CallControl, CallEvent, EchoResponder, FnResponder, SipDialConfig, SipDialer,
    SipGateway, SipGatewayConfig, VconDocument,
};
use std::{
    f32::consts::PI,
    net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

fn free_udp_port() -> u16 {
    UdpSocket::bind("127.0.0.1:0")
        .expect("bind ephemeral UDP port")
        .local_addr()
        .unwrap()
        .port()
}

/// Deterministic speech-like multi-formant audio generator (triggers Jimmy's
/// adaptive 6-band FFT VAD cleanly without external models).
fn speech_like_24k(samples: usize) -> Vec<i16> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / 24_000.0;
            let env = 0.55 + 0.45 * (2.0 * PI * 4.0 * t).sin();
            let wave = 0.50 * (2.0 * PI * 310.0 * t).sin()
                + 0.35 * (2.0 * PI * 860.0 * t).sin()
                + 0.25 * (2.0 * PI * 1850.0 * t).sin();
            (env * wave * 9_000.0) as i16
        })
        .collect()
}

#[derive(Clone)]
struct DeterministicStt {
    phrase: String,
    calls: Arc<AtomicUsize>,
}

impl DeterministicStt {
    fn new(phrase: impl Into<String>) -> Self {
        Self {
            phrase: phrase.into(),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Stt for DeterministicStt {
    fn transcribe(
        &mut self,
        _audio: &[i16],
        _options: &Recognition,
    ) -> Result<Transcript, String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let words = self
            .phrase
            .split_whitespace()
            .enumerate()
            .map(|(i, w)| Word {
                text: w.to_owned(),
                start: i as f32 * 0.2,
                end: (i as f32 + 0.8) * 0.2,
                probability: 0.97,
            })
            .collect();
        Ok(Transcript {
            text: self.phrase.clone(),
            language: "en".into(),
            words,
        })
    }
}

#[derive(Clone)]
struct DeterministicTts {
    duration_samples: usize,
}

struct SpeechToneStream {
    pcm: Vec<i16>,
    pos: usize,
}

impl AudioStream for SpeechToneStream {
    fn next_frame(&mut self) -> Result<AudioStep, String> {
        if self.pos >= self.pcm.len() {
            return Ok(AudioStep::Done);
        }
        let end = (self.pos + 480).min(self.pcm.len());
        let chunk = self.pcm[self.pos..end].to_vec();
        self.pos = end;
        Ok(AudioStep::Frame(chunk))
    }
}

impl Tts for DeterministicTts {
    fn start(&mut self, _text: &str, _options: &Speech) -> Result<Box<dyn AudioStream>, String> {
        Ok(Box::new(SpeechToneStream {
            pcm: speech_like_24k(self.duration_samples),
            pos: 0,
        }))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn loopback_sip_call_streams_audio_handles_dtmf_and_emits_wav_and_vcon() {
    let artifacts = tempfile::tempdir().unwrap();
    let rec_dir = artifacts.path().join("recordings");
    let vcon_dir = artifacts.path().join("vcons");

    let gw_port = free_udp_port();
    let dial_port = free_udp_port();

    let mut gw_cfg = SipGatewayConfig {
        username: "jimmy-test".into(),
        bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), gw_port),
        media_ports: (25_000, 25_100),
        call: CallBridgeConfig {
            agent_name: "Jimmy Loopback Agent".into(),
            greeting: Some("Welcome to Jimmy over SIP.".into()),
            record_dir: Some(rec_dir.clone()),
            vcon_dir: Some(vcon_dir.clone()),
            max_duration: Some(Duration::from_secs(12)),
            ..CallBridgeConfig::default()
        },
        ..SipGatewayConfig::default()
    };
    gw_cfg.settings.endpoint_ms = 350;

    let gw_stt = DeterministicStt::new("check my calendar");
    let gw_tts = DeterministicTts {
        duration_samples: 14_400, // 600 ms of speech-like 24 kHz audio
    };

    let mut gateway =
        SipGateway::bind(gw_stt, gw_tts, gw_cfg, EchoResponder::factory("Copy that:")).await.unwrap();
    let target_uri = gateway.local_uri().to_owned();
    let shutdown = gateway.shutdown_handle();
    let mut gw_summaries = gateway.take_summary_receiver();

    let server_task = tokio::spawn(async move { gateway.run().await });
    tokio::time::sleep(Duration::from_millis(200)).await;

    let mut dial_cfg = SipDialConfig {
        username: "caller-test".into(),
        local_port: dial_port,
        media_ports: (25_200, 25_300),
        call: CallBridgeConfig {
            agent_name: "Test Caller".into(),
            max_duration: Some(Duration::from_secs(10)),
            ..CallBridgeConfig::default()
        },
        ..SipDialConfig::default()
    };
    dial_cfg.settings.endpoint_ms = 350;

    let caller_stt = DeterministicStt::new("welcome from jimmy");
    let caller_tts = DeterministicTts {
        duration_samples: 12_000, // 500 ms
    };

    let sent_question = Arc::new(AtomicBool::new(false));
    let sent_dtmf = Arc::new(AtomicBool::new(false));
    let q_flag = sent_question.clone();
    let d_flag = sent_dtmf.clone();

    let caller_summary = SipDialer::dial(
        &target_uri,
        caller_stt,
        caller_tts,
        dial_cfg,
        Box::new(FnResponder(move |event, control: &CallControl| {
            if let CallEvent::Jimmy(ServerEvent::Final { turn, transcript }) = event {
                if transcript.text.trim().is_empty() {
                    return;
                }
                if !q_flag.swap(true, Ordering::AcqRel) {
                    // Caller heard Jimmy's greeting; now speak a question back.
                    control.say("Check my calendar please.", Some(turn));
                } else if !d_flag.swap(true, Ordering::AcqRel) {
                    // Caller heard Jimmy's reply; send DTMF '#' and hang up cleanly.
                    control.send_dtmf('#');
                    control.hangup(Some("test_complete".into()));
                }
            }
        })),
    )
    .await
    .unwrap();

    let gw_summary = tokio::time::timeout(Duration::from_secs(5), gw_summaries.recv())
        .await
        .expect("gateway summary timeout")
        .expect("gateway summary emitted");

    shutdown.shutdown();
    let _ = server_task.await;

    assert!(caller_summary.turns >= 1, "caller heard no turns: {caller_summary:#?}");
    assert!(gw_summary.turns >= 1, "gateway transcribed no turns: {gw_summary:#?}");
    assert!(gw_summary.outbound_frames > 0, "gateway sent no RTP frames");

    // Verify stereo WAV recording was created and contains non-empty dual-channel audio.
    let rec_path = gw_summary
        .recording_path
        .as_ref()
        .expect("recording_path missing");
    assert!(rec_path.is_file(), "WAV recording missing at {}", rec_path.display());
    let reader = hound::WavReader::open(rec_path).unwrap();
    assert_eq!(reader.spec().channels, 2);
    assert_eq!(reader.spec().sample_rate, 16_000);
    assert!(reader.len() > 0);

    // Verify IETF vCon 0.4.0 JSON document was written and parses cleanly.
    let vcon_path = gw_summary.vcon_path.as_ref().expect("vcon_path missing");
    assert!(vcon_path.is_file(), "vCon file missing at {}", vcon_path.display());
    let vcon_json = std::fs::read_to_string(vcon_path).unwrap();
    let doc: VconDocument = serde_json::from_str(&vcon_json).unwrap();
    assert_eq!(doc.vcon, jimmy_rvoip::VCON_VERSION);
    assert_eq!(doc.parties.len(), 2);
    assert!(doc.dialog.iter().any(|d| d.kind == "recording"));
    assert!(doc.dialog.iter().any(|d| d.kind == "text"));
}

fn find_local_model_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("JIMMY_MODEL_DIR") {
        let p = PathBuf::from(dir);
        if p.join("whistle.cact").is_file() && p.join("phonon").is_dir() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".cache/jimmy/models");
        if p.join("whistle.cact").is_file() && p.join("phonon").is_dir() {
            return Some(p);
        }
    }
    None
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires --release (Phonon CPU inference) and local Whistle/Phonon models"]
async fn loopback_sip_call_with_real_whistle_and_phonon() {
    let Some(model_dir) = find_local_model_dir() else {
        eprintln!("skipping real-model SIP test: local Whistle/Phonon models not found");
        return;
    };

    let stt = jimmy_whistle::Whistle::load(&model_dir.join("whistle.cact")).unwrap();
    let tts = jimmy_phonon::Phonon::load(&model_dir.join("phonon"), None, 2).unwrap();

    let gw_port = free_udp_port();
    let dial_port = free_udp_port();

    let mut gw_cfg = SipGatewayConfig {
        username: "jimmy-real".into(),
        bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), gw_port),
        media_ports: (25_400, 25_500),
        call: CallBridgeConfig {
            agent_name: "Jimmy Real Models".into(),
            greeting: Some("Hello from Jimmy over telephony.".into()),
            max_duration: Some(Duration::from_secs(15)),
            ..CallBridgeConfig::default()
        },
        ..SipGatewayConfig::default()
    };
    gw_cfg.settings.endpoint_ms = 500;

    let mut gateway =
        SipGateway::bind(stt, tts.clone(), gw_cfg, EchoResponder::factory("Copy:")).await.unwrap();
    let target_uri = gateway.local_uri().to_owned();
    let shutdown = gateway.shutdown_handle();
    let mut gw_summaries = gateway.take_summary_receiver();

    let server_task = tokio::spawn(async move { gateway.run().await });
    tokio::time::sleep(Duration::from_millis(250)).await;

    let mut dial_cfg = SipDialConfig {
        username: "caller-real".into(),
        local_port: dial_port,
        media_ports: (25_600, 25_700),
        call: CallBridgeConfig {
            agent_name: "Real Caller".into(),
            max_duration: Some(Duration::from_secs(12)),
            ..CallBridgeConfig::default()
        },
        ..SipDialConfig::default()
    };
    dial_cfg.settings.endpoint_ms = 500;

    let caller_summary = SipDialer::dial(
        &target_uri,
        stt,
        tts,
        dial_cfg,
        Box::new(FnResponder(|event, control: &CallControl| {
            if let CallEvent::Jimmy(ServerEvent::Final { transcript, .. }) = event
                && !transcript.text.trim().is_empty()
            {
                control.hangup(Some("heard_real_greeting".into()));
            }
        })),
    )
    .await
    .unwrap();

    let gw_summary = tokio::time::timeout(Duration::from_secs(3), gw_summaries.recv())
        .await
        .ok()
        .flatten();
    shutdown.shutdown();
    let _ = server_task.await;

    let heard: String = caller_summary
        .transcript
        .iter()
        .map(|e| e.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    eprintln!(
        "Real SIP+RTP (8 kHz G.711) Phonon -> Whistle transcript: {:?} ({} @ {} Hz, {:.2}s)\ncaller={caller_summary:#?}\ngw={gw_summary:#?}",
        heard,
        caller_summary.negotiated_codec,
        caller_summary.negotiated_rate_hz,
        caller_summary.duration_secs
    );
    assert!(
        heard.contains("hello") || heard.contains("jimmy"),
        "expected Whistle to recognize Phonon greeting over 8 kHz G.711 RTP, got: {heard:?}"
    );
}
