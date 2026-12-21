//! Comprehensive voice, VAD, AGC, echo-cancellation, and barge-in matrix stress tests.
//!
//! Exercises the REAL `EnergyVad` + REAL `SpeechAgc` + REAL `Session` state machine
//! across dozens of edge-case combinations so regressions in mid-sentence cutoffs,
//! continuous-speech deafness, Bluetooth speaker self-interruption, AGC echo pumping,
//! ambient noise false triggers, backchannel queueing, or real barge-in are caught
//! deterministically before deployment.

use jimmy_core::{
    AudioStep, AudioStream, EnergyVad, Recognition, Session, Settings, Speech, Stt, Tts,
};
use jimmy_proto::{ClientEvent, EndReason, ServerEvent, Transcript, Word};
use std::{cell::RefCell, f32::consts::PI, rc::Rc};

/// Generates multi-formant harmonic speech-like 16 kHz mono PCM with 4 Hz syllabic
/// modulation at the requested target RMS.
fn speech_pcm(ms: u32, rms: f32) -> Vec<i16> {
    let len = ms as usize * 16;
    let mut raw = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f32 / 16_000.0;
        let env = 0.45 + 0.55 * (2.0 * PI * 4.0 * t).sin();
        let wave = 0.50 * (2.0 * PI * 280.0 * t).sin()
            + 0.35 * (2.0 * PI * 860.0 * t).sin()
            + 0.25 * (2.0 * PI * 1850.0 * t).sin()
            + 0.15 * (2.0 * PI * 2900.0 * t).sin();
        raw.push(env * wave);
    }
    let cur = (raw.iter().map(|&x| x * x).sum::<f32>() / len.max(1) as f32).sqrt();
    let gain = rms / cur.max(1e-6);
    raw.into_iter()
        .map(|x| (x * gain).clamp(-32_768.0, 32_767.0) as i16)
        .collect()
}

/// Generates stationary broadband room/fan noise at the requested RMS.
fn noise_pcm(ms: u32, rms: f32, seed: u64) -> Vec<i16> {
    let len = ms as usize * 16;
    let mut state = seed;
    let mut raw = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u1 = ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u2 = ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
        raw.push(u1 + u2);
    }
    let cur = (raw.iter().map(|&x| x * x).sum::<f32>() / len.max(1) as f32).sqrt();
    let gain = rms / cur.max(1e-6);
    raw.into_iter()
        .map(|x| (x * gain).clamp(-32_768.0, 32_767.0) as i16)
        .collect()
}

fn silence_pcm(ms: u32) -> Vec<i16> {
    vec![0i16; ms as usize * 16]
}

fn click_pcm(ms: u32, amp: f32) -> Vec<i16> {
    let mut buf = silence_pcm(ms);
    let len = buf.len().min(640); // 40 ms transient click
    let start = buf.len() / 3;
    let end = (start + len).min(buf.len());
    for (i, slot) in buf[start..end].iter_mut().enumerate() {
        let decay = (-(i as f32) / 110.0).exp();
        *slot = (amp * (2.0 * PI * 650.0 * i as f32 / 16_000.0).sin() * decay) as i16;
    }
    buf
}

fn mix_pcm(a: &[i16], b: &[i16]) -> Vec<i16> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.saturating_add(y))
        .collect()
}

fn make_transcript(text: &str, prob: f32) -> Transcript {
    let words: Vec<Word> = text
        .split_whitespace()
        .enumerate()
        .map(|(i, w)| Word {
            text: w.to_owned(),
            start: i as f32 * 0.25,
            end: (i + 1) as f32 * 0.25,
            probability: prob,
        })
        .collect();
    Transcript {
        text: text.to_owned(),
        language: "en".into(),
        words,
    }
}

struct LiveStt {
    current: Rc<RefCell<Transcript>>,
}

impl LiveStt {
    fn new(text: &str) -> (Self, Rc<RefCell<Transcript>>) {
        let current = Rc::new(RefCell::new(make_transcript(text, 0.92)));
        (
            Self {
                current: current.clone(),
            },
            current,
        )
    }
}

impl Stt for LiveStt {
    fn max_chunk_secs(&self) -> usize {
        30
    }

    fn transcribe(&mut self, audio: &[i16], _: &Recognition) -> Result<Transcript, String> {
        let mut t = self.current.borrow().clone();
        // Align mock word timestamps to the actual active speech region in `audio`
        // (matching real Parakeet timestamps when pre-roll precedes speech).
        let active_start = audio
            .iter()
            .position(|&s| s.unsigned_abs() >= 150)
            .unwrap_or(0) as f32
            / 16_000.0;
        let active_end = audio
            .iter()
            .rposition(|&s| s.unsigned_abs() >= 150)
            .map(|i| (i + 1) as f32 / 16_000.0)
            .unwrap_or(audio.len() as f32 / 16_000.0)
            .max(active_start + 0.1);
        let n = t.words.len().max(1) as f32;
        let span = active_end - active_start;
        for (i, w) in t.words.iter_mut().enumerate() {
            w.start = active_start + (i as f32 / n) * span;
            w.end = active_start + ((i + 1) as f32 / n) * span;
        }
        Ok(t)
    }
}

struct MockStream(usize);

impl AudioStream for MockStream {
    fn next_frame(&mut self) -> Result<AudioStep, String> {
        if self.0 == 0 {
            return Ok(AudioStep::Done);
        }
        self.0 -= 1;
        Ok(AudioStep::Frame(vec![42i16; 480]))
    }
}

struct MockTts {
    frames: usize,
}

impl Default for MockTts {
    fn default() -> Self {
        Self { frames: 6 }
    }
}

impl Tts for MockTts {
    fn start(&mut self, _: &str, _: &Speech) -> Result<Box<dyn AudioStream>, String> {
        Ok(Box::new(MockStream(self.frames)))
    }
}

fn drain_events<S: Stt, T: Tts>(session: &mut Session<S, T, EnergyVad>) -> Vec<ServerEvent> {
    let mut out = Vec::new();
    while let Some(ev) = session.poll() {
        out.push(ev);
    }
    out
}

fn plaud_settings() -> Settings {
    Settings {
        endpoint_ms: 4_000,
        followup_ms: 12_000,
        partial_ms: 0,
        wake_pass_ms: 400,
        max_utterance_secs: 300,
        retain_audio: true,
        post_speak_guard_ms: 450,
        stop_words: vec!["over and out".into(), "send it".into()],
        echo_cancelled: true,
        ..Settings::default()
    }
}

/// Matrix 1: Never cut off or drop speech across ALL combinations of:
/// - Voice distances/volumes (whisper bed 120, soft bed 300, desk 2500, loud close 18000,
///   and sudden mid-sentence loud->soft drop 16000->350)
/// - Continuous speech lengths (2s, 6s, 12s, 20s)
/// - Mid-sentence thinking pauses (500ms, 1500ms, 2500ms, 3500ms with 4s endpoint_ms)
/// - Natural mid-sentence "over" trap (must not prematurely finalize)
#[test]
fn matrix_never_cuts_off_speech_across_volumes_durations_and_pauses() {
    #[derive(Clone, Copy)]
    enum Profile {
        WhisperBed,
        SoftBed,
        NormalDesk,
        LoudCloseMic,
        LoudThenSoftDrop,
    }
    impl Profile {
        fn name(self) -> &'static str {
            match self {
                Self::WhisperBed => "whisper_bed(120)",
                Self::SoftBed => "soft_bed(300)",
                Self::NormalDesk => "normal_desk(2500)",
                Self::LoudCloseMic => "loud_close(18000)",
                Self::LoudThenSoftDrop => "loud_to_soft(16000->600)",
            }
        }
        fn rms_pair(self) -> (f32, f32) {
            match self {
                Self::WhisperBed => (120.0, 120.0),
                Self::SoftBed => (300.0, 300.0),
                Self::NormalDesk => (2_500.0, 2_500.0),
                Self::LoudCloseMic => (18_000.0, 18_000.0),
                Self::LoudThenSoftDrop => (16_000.0, 600.0),
            }
        }
    }

    let profiles = [
        Profile::WhisperBed,
        Profile::SoftBed,
        Profile::NormalDesk,
        Profile::LoudCloseMic,
        Profile::LoudThenSoftDrop,
    ];
    let durations_ms = [2_000u32, 6_000, 12_000, 20_000];
    let pauses_ms = [500u32, 1_500, 2_500, 3_500];

    // 1A: Volume profile × Continuous duration matrix (20 combinations)
    for profile in profiles {
        for dur_ms in durations_ms {
            let expected = "tell session eighty to start over and run the full matrix tests";
            let (stt, _) = LiveStt::new(&format!("Hey Jimmy {expected}"));
            let mut session = Session::with_vad(
                stt,
                MockTts::default(),
                EnergyVad::default(),
                plaud_settings(),
            );
            let _ = drain_events(&mut session);
            // Seed quiet room floor (0.8s)
            session.push_audio(&noise_pcm(800, 25.0, 11));

            let (first_rms, second_rms) = profile.rms_pair();
            let half = dur_ms / 2;
            session.push_audio(&speech_pcm(half, first_rms));
            session.push_audio(&speech_pcm(half, second_rms));

            // Mid-utterance check: MUST NOT have finalized early while user is still talking!
            let mid_events = drain_events(&mut session);
            assert!(
                !mid_events.iter().any(|e| matches!(e, ServerEvent::Final { .. })),
                "premature cutoff during continuous speech for {} dur={}ms: {mid_events:?}",
                profile.name(),
                dur_ms
            );

            // End of sentence: 4.3s silence -> MUST emit exactly one intact Final!
            session.push_audio(&silence_pcm(4_300));
            let end_events = drain_events(&mut session);
            let finals: Vec<String> = end_events
                .iter()
                .filter_map(|e| match e {
                    ServerEvent::Final { transcript, .. } => Some(transcript.text.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                finals,
                vec![expected.to_owned()],
                "speech dropped or fragmented for {} dur={}ms (mid={mid_events:?}, end={end_events:?})",
                profile.name(),
                dur_ms
            );
        }
    }

    // 1B: Volume profile × Mid-sentence thinking pause matrix (20 combinations),
    //     including saying "over" right before pausing!
    for profile in profiles {
        for pause_ms in pauses_ms {
            let (stt, stt_ref) = LiveStt::new("Hey Jimmy start over");
            let mut session = Session::with_vad(
                stt,
                MockTts::default(),
                EnergyVad::default(),
                plaud_settings(),
            );
            let _ = drain_events(&mut session);
            session.push_audio(&noise_pcm(800, 25.0, 22));

            let (first_rms, second_rms) = profile.rms_pair();
            // Speak first clause ("Hey Jimmy start over")
            session.push_audio(&speech_pcm(1_800, first_rms));
            // Pause to think mid-sentence (up to 3.5s < 4.0s endpoint_ms)
            session.push_audio(&silence_pcm(pause_ms));

            // Must NOT have finalized during the thinking pause!
            let during_pause = drain_events(&mut session);
            assert!(
                !during_pause
                    .iter()
                    .any(|e| matches!(e, ServerEvent::Final { .. })),
                "cut off during {}ms thinking pause for {}: {during_pause:?}",
                pause_ms,
                profile.name()
            );

            // Continue second half of sentence at `second_rms`
            *stt_ref.borrow_mut() =
                make_transcript("Hey Jimmy start over and check session eighty five", 0.94);
            session.push_audio(&speech_pcm(2_000, second_rms));
            session.push_audio(&silence_pcm(4_300));

            let end_events = drain_events(&mut session);
            let finals: Vec<String> = end_events
                .iter()
                .filter_map(|e| match e {
                    ServerEvent::Final { transcript, .. } => Some(transcript.text.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                finals,
                vec!["start over and check session eighty five".to_owned()],
                "failed to preserve full sentence across {}ms pause for {}",
                pause_ms,
                profile.name()
            );
        }
    }
}

/// Matrix 2: Exact reproduction of the 08:05:51 / 08:06:19 / 08:06:54 Bluetooth
/// speaker self-interrupt bug across echo amplitudes, AGC high-gain carryover,
/// number/compound/garbled echo transcripts, and post-TTS Bluetooth A2DP tail.
#[test]
fn matrix_bluetooth_speaker_echo_and_agc_never_self_interrupt() {
    const TTS_UPDATE: &str = "Back to that update — Jimmy session 80 added real-time speech \
        auto-gain control and deployed live with all 114 tests passing. It suggests lowering \
        your Yeti Nano gain to around 75 to 85 percent to prevent hardware clipping.";

    let echo_rms_levels = [80.0f32, 150.0, 280.0, 600.0, 1_500.0];
    let echo_transcripts = [
        ("exact_start", "Jimmy session 80 added real-time speech"),
        (
            "number_expanded",
            "Jimmy session eighty added real time speech auto gain",
        ),
        (
            "number_heavy_percent",
            "lowering your Yeti Nano gain to around seventy five to eighty five percent",
        ),
        ("garbled_bluetooth", "it's a just lowering yet he nano"),
        (
            "name_plus_session",
            "Back to that update Jimmy session eighty",
        ),
        ("false_a_jimmy_alias", "add a Jimmy auto gain tracker"),
        (
            "hundred_fourteen",
            "deployed live with all one hundred fourteen tests passing",
        ),
    ];

    // 35 echo cells (5 amplitudes × 7 echo variants), EACH preceded by a quiet
    // across-the-room turn that ramps AGC gain upward first!
    for echo_rms in echo_rms_levels {
        for (label, echo_text) in echo_transcripts {
            let (stt, stt_ref) = LiveStt::new("Hey Jimmy check status");
            let mut session = Session::with_vad(
                stt,
                MockTts { frames: 4 },
                EnergyVad::default(),
                plaud_settings(),
            );
            let _ = drain_events(&mut session);

            // Step 1: Quiet bed turn drives AGC boost high (~10x) right before TTS!
            session.push_audio(&noise_pcm(600, 20.0, 33));
            session.push_audio(&speech_pcm(1_500, 240.0));
            session.push_audio(&silence_pcm(4_200));
            let _ = drain_events(&mut session);

            // Step 2: Jimmy starts playing the proactive update over Bluetooth speakers.
            session.push_event(ClientEvent::SpeakAppend {
                text: TTS_UPDATE.into(),
                turn: None,
            });
            session.push_event(ClientEvent::SpeakFlush { turn: None });
            let mut out = [0i16; 480];
            assert!(session.pull_audio(&mut out) > 0);
            let start_ev = drain_events(&mut session);
            assert!(
                start_ev
                    .iter()
                    .any(|e| matches!(e, ServerEvent::SpeakStart { .. })),
                "SpeakStart expected"
            );

            // Step 3: Residual Bluetooth speaker echo hits the mic while TTS plays.
            *stt_ref.borrow_mut() = make_transcript(echo_text, 0.90);
            session.push_audio(&speech_pcm(1_600, echo_rms));
            session.push_audio(&silence_pcm(1_000));

            let during = drain_events(&mut session);
            assert!(
                !during.iter().any(|e| matches!(
                    e,
                    ServerEvent::SpeakEnd {
                        reason: EndReason::Cancelled,
                        ..
                    } | ServerEvent::Wake { .. }
                        | ServerEvent::SpeechStart { .. }
                )),
                "SELF-INTERRUPT BUG on echo '{label}' at raw RMS={echo_rms}: {during:?}"
            );

            // Step 4: Drain all TTS chunks cleanly -> must emit SpeakEnd(Done) and ZERO phantom Finals!
            while session.is_speaking() {
                session.pull_audio(&mut out);
            }
            let done = drain_events(&mut session);
            assert!(
                done.iter().any(|e| matches!(
                    e,
                    ServerEvent::SpeakEnd {
                        reason: EndReason::Done,
                        ..
                    }
                )),
                "TTS did not finish cleanly after echo '{label}' RMS={echo_rms}: {done:?}"
            );
            assert!(
                !done.iter().any(|e| matches!(e, ServerEvent::Final { .. })),
                "echo '{label}' RMS={echo_rms} leaked a phantom Final: {done:?}"
            );
        }
    }

    // Step 5: Post-TTS Bluetooth A2DP tail (250 ms echo arriving right after
    // SpeakEnd(Done) inside the open follow-up window) MUST be dropped AND
    // preserve the follow-up window for Ryan's real answer right after!
    let (stt, stt_ref) = LiveStt::new("prevent hardware clipping");
    let mut session = Session::with_vad(
        stt,
        MockTts { frames: 2 },
        EnergyVad::default(),
        plaud_settings(),
    );
    let _ = drain_events(&mut session);
    session.push_audio(&noise_pcm(600, 20.0, 44));
    session.push_event(ClientEvent::SpeakAppend {
        text: TTS_UPDATE.into(),
        turn: None,
    });
    session.push_event(ClientEvent::SpeakFlush { turn: None });
    let mut out = [0i16; 480];
    while session.is_speaking() {
        session.pull_audio(&mut out);
    }
    let _ = drain_events(&mut session);

    // Delayed Bluetooth tail arrives 100 ms after SpeakEnd(Done).
    session.push_audio(&silence_pcm(100));
    session.push_audio(&speech_pcm(350, 900.0));
    session.push_audio(&silence_pcm(4_200));
    let tail_events = drain_events(&mut session);
    assert!(
        !tail_events.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if !transcript.text.is_empty()
        )),
        "Bluetooth post-TTS tail should be dropped cleanly: {tail_events:?}"
    );

    // Follow-up window must STILL be open for Ryan's real follow-up without "Hey Jimmy"!
    *stt_ref.borrow_mut() = make_transcript("tell session eighty to push it", 0.95);
    session.push_audio(&speech_pcm(1_500, 2_400.0));
    session.push_audio(&silence_pcm(4_200));
    let followup_events = drain_events(&mut session);
    assert!(
        followup_events.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. }
                if transcript.text == "tell session eighty to push it"
        )),
        "real follow-up after dropped Bluetooth tail must still succeed: {followup_events:?}"
    );
}

/// Matrix 3: Ambient sounds, short backchannels (queued without cutting off TTS),
/// and genuine multi-word / explicit stop barge-ins during active AEC TTS playback.
#[test]
fn matrix_ambient_noise_backchannels_vs_real_barge_in() {
    const SPEAKING: &str =
        "Session 80 finished adding automatic gain control and all tests are green.";

    fn start_speaking_session(
        text: &str,
        prob: f32,
    ) -> (
        Session<LiveStt, MockTts, EnergyVad>,
        Rc<RefCell<Transcript>>,
    ) {
        let (stt, stt_ref) = LiveStt::new(text);
        *stt_ref.borrow_mut() = make_transcript(text, prob);
        let mut session = Session::with_vad(
            stt,
            MockTts { frames: 6 },
            EnergyVad::default(),
            plaud_settings(),
        );
        let _ = drain_events(&mut session);
        session.push_audio(&noise_pcm(600, 25.0, 55));
        session.push_event(ClientEvent::SpeakAppend {
            text: SPEAKING.into(),
            turn: None,
        });
        session.push_event(ClientEvent::SpeakFlush { turn: None });
        let mut out = [0i16; 480];
        assert!(session.pull_audio(&mut out) > 0);
        let _ = drain_events(&mut session);
        (session, stt_ref)
    }

    // 3A: Ambient noises / clicks / fan / low-confidence gibberish / fillers:
    //     NEVER interrupt TTS and NEVER leak a deferred Final.
    enum NoiseCase {
        FaintRoom,
        DeskClick,
        StationaryFan,
        LowConfidence,
        FillersOnly,
    }
    for (name, case) in [
        ("faint_room_rms_90", NoiseCase::FaintRoom),
        ("desk_click_40ms", NoiseCase::DeskClick),
        ("stationary_fan_400", NoiseCase::StationaryFan),
        ("low_conf_025", NoiseCase::LowConfidence),
        ("fillers_only", NoiseCase::FillersOnly),
    ] {
        let (text, prob) = match case {
            NoiseCase::LowConfidence => ("random ambient noise words", 0.25),
            NoiseCase::FillersOnly => ("um uh hmm", 0.90),
            _ => ("something random outside", 0.90),
        };
        let (mut session, _) = start_speaking_session(text, prob);
        match case {
            NoiseCase::FaintRoom => session.push_audio(&speech_pcm(1_000, 90.0)),
            NoiseCase::DeskClick => session.push_audio(&click_pcm(800, 2_500.0)),
            NoiseCase::StationaryFan => session.push_audio(&noise_pcm(2_000, 400.0, 77)),
            NoiseCase::LowConfidence | NoiseCase::FillersOnly => {
                session.push_audio(&speech_pcm(1_000, 2_200.0));
            }
        }
        session.push_audio(&silence_pcm(1_000));
        let during = drain_events(&mut session);
        assert!(
            !during.iter().any(|e| matches!(
                e,
                ServerEvent::SpeakEnd {
                    reason: EndReason::Cancelled,
                    ..
                }
            )),
            "ambient case '{name}' falsely interrupted TTS: {during:?}"
        );
        let mut out = [0i16; 480];
        while session.is_speaking() {
            session.pull_audio(&mut out);
        }
        let after = drain_events(&mut session);
        assert!(
            !after.iter().any(|e| matches!(e, ServerEvent::Final { .. })),
            "ambient case '{name}' leaked a phantom Final after TTS: {after:?}"
        );
    }

    // 3B: Short backchannels & 1-2 word answers:
    //     NEVER cut off TTS, MUST queue cleanly and emit Final right after SpeakEnd(Done).
    for short in [
        "Okay",
        "Huh that's cool",
        "Yes",
        "Option two",
        "Nice",
        "Thank you",
    ] {
        let (mut session, _) = start_speaking_session(short, 0.94);
        session.push_audio(&speech_pcm(700, 2_400.0));
        session.push_audio(&silence_pcm(1_000));
        let during = drain_events(&mut session);
        assert!(
            !during.iter().any(|e| matches!(
                e,
                ServerEvent::SpeakEnd {
                    reason: EndReason::Cancelled,
                    ..
                }
            )),
            "short utterance '{short}' must NOT cut off TTS: {during:?}"
        );
        let mut out = [0i16; 480];
        while session.is_speaking() {
            session.pull_audio(&mut out);
        }
        let after = drain_events(&mut session);
        assert!(
            after.iter().any(|e| matches!(
                e,
                ServerEvent::SpeakEnd {
                    reason: EndReason::Done,
                    ..
                }
            )),
            "TTS must finish cleanly on '{short}': {after:?}"
        );
        assert!(
            after.iter().any(|e| matches!(
                e,
                ServerEvent::Final { transcript, .. } if transcript.text == short
            )),
            "short utterance '{short}' must be delivered as Final right after TTS finishes: {after:?}"
        );
    }

    // 3C: Real barge-ins (explicit stops & 3+ real non-echo words):
    //     MUST immediately emit SpeakEnd(Cancelled) and deliver full intact Final.
    for (spoken, expected_final) in [
        ("Stop", "Stop"),
        ("Hold on", "Hold on"),
        ("Wait a second", "Wait a second"),
        ("Pause", "Pause"),
        ("Jimmy stop", "Jimmy stop"),
        ("Jimmy hold on", "Jimmy hold on"),
        (
            "Hey Jimmy check session eighty four",
            "check session eighty four",
        ),
        (
            "By the way can you check session eighty four",
            "By the way can you check session eighty four",
        ),
        (
            "Tell session eighty five to go ahead",
            "Tell session eighty five to go ahead",
        ),
        (
            "Hold on tell session 80 to also run clippy",
            "Hold on tell session 80 to also run clippy",
        ),
    ] {
        let (mut session, _) = start_speaking_session(spoken, 0.95);
        session.push_audio(&speech_pcm(1_100, 2_600.0));
        let during = drain_events(&mut session);
        assert!(
            during.iter().any(|e| matches!(
                e,
                ServerEvent::SpeakEnd {
                    reason: EndReason::Cancelled,
                    ..
                }
            )),
            "real barge-in '{spoken}' failed to interrupt TTS: {during:?}"
        );
        session.push_audio(&silence_pcm(4_200));
        let after = drain_events(&mut session);
        assert!(
            after.iter().any(|e| matches!(
                e,
                ServerEvent::Final { transcript, .. } if transcript.text == expected_final
            )),
            "real barge-in '{spoken}' dropped or clipped Final (expected '{expected_final}'): {after:?}"
        );
    }
}

/// Matrix 4: Full endurance marathon on a single `Session` simulating Ryan's real day:
/// loud desk -> quiet bed -> sudden loud fan -> continuous TV breakout -> PTT with pre-roll.
#[test]
fn matrix_endurance_room_switching_fan_tv_and_ptt_preroll() {
    let (stt, stt_ref) = LiveStt::new("Hey Jimmy check the build");
    let mut session = Session::with_vad(
        stt,
        MockTts { frames: 3 },
        EnergyVad::default(),
        plaud_settings(),
    );
    let _ = drain_events(&mut session);
    session.push_audio(&noise_pcm(600, 25.0, 101));

    // Turn 1: Loud close-mic desk speech (RMS 16,000)
    session.push_audio(&speech_pcm(1_600, 16_000.0));
    session.push_audio(&silence_pcm(4_200));
    let ev1 = drain_events(&mut session);
    assert!(
        ev1.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "check the build"
        )),
        "Turn 1 loud desk failed: {ev1:?}"
    );

    // Turn 2: Walk to bed across the room (RMS 260) + 3s mid-sentence thinking pause
    *stt_ref.borrow_mut() = make_transcript("Hey Jimmy what is oathproof doing", 0.93);
    session.push_audio(&speech_pcm(1_600, 260.0));
    session.push_audio(&silence_pcm(3_000));
    *stt_ref.borrow_mut() =
        make_transcript("Hey Jimmy what is oathproof doing right now", 0.94);
    session.push_audio(&speech_pcm(1_400, 260.0));
    session.push_audio(&silence_pcm(4_200));
    let ev2 = drain_events(&mut session);
    assert!(
        ev2.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. }
                if transcript.text == "what is oathproof doing right now"
        )),
        "Turn 2 quiet bed with 3s pause failed: {ev2:?}"
    );

    // Turn 3: Loud stationary fan/AC turns on (RMS 400 broadband noise) -> must adapt
    //         to silence, then Ryan speaks over the fan at RMS 3,200 and endpoints cleanly!
    *stt_ref.borrow_mut() = make_transcript("", 0.0);
    session.push_audio(&noise_pcm(2_400, 400.0, 202));
    let _ = drain_events(&mut session);
    *stt_ref.borrow_mut() = make_transcript("Hey Jimmy run the clippy check", 0.94);
    let over_fan = mix_pcm(&noise_pcm(1_800, 400.0, 203), &speech_pcm(1_800, 3_200.0));
    session.push_audio(&over_fan);
    session.push_audio(&noise_pcm(4_400, 400.0, 204));
    let ev3 = drain_events(&mut session);
    assert!(
        ev3.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "run the clippy check"
        )),
        "Turn 3 speech over steady fan failed: {ev3:?}"
    );

    // Turn 4: Continuous TV background (RMS 700), then Ryan wakes with "Hey Jimmy"
    session.push_audio(&noise_pcm(600, 25.0, 205));
    *stt_ref.borrow_mut() = make_transcript("and now back to the evening news", 0.90);
    session.push_audio(&speech_pcm(2_800, 700.0));
    let _ = drain_events(&mut session);
    *stt_ref.borrow_mut() = make_transcript("Hey Jimmy deploy the release", 0.95);
    session.push_audio(&speech_pcm(2_000, 4_500.0));
    session.push_audio(&silence_pcm(4_200));
    let ev4 = drain_events(&mut session);
    assert!(
        ev4.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "deploy the release"
        )),
        "Turn 4 wake breakout over continuous TV failed: {ev4:?}"
    );

    // Turn 5: PTT (e.g. Mouse 3 hold-to-talk) with 160 ms debounce lead-in captures
    //         full opening audio cleanly and delivers even a 1-word "Yes".
    *stt_ref.borrow_mut() = make_transcript("Yes", 0.98);
    // Simulate Ryan starting to say "Yes" 160 ms BEFORE Mouse 3 debounce triggers ListenStart
    session.push_audio(&speech_pcm(160, 2_200.0));
    session.push_event(ClientEvent::ListenStart);
    session.push_audio(&speech_pcm(350, 2_200.0));
    session.push_event(ClientEvent::ListenStop);
    let ev5 = drain_events(&mut session);
    assert!(
        ev5.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "Yes"
        )),
        "Turn 5 PTT with pre-roll failed: {ev5:?}"
    );
    let (_, retained) = session
        .take_last_audio()
        .expect("retained audio for PTT turn");
    // Must retain the pre-roll samples too (> 350 ms = 5,600 samples)!
    assert!(
        retained.len() >= 7_000,
        "PTT ListenStart must preserve non-speaking pre-roll for Mouse 3 debounce, got {} samples",
        retained.len()
    );
}

/// Matrix 5: Instant "Hey Jimmy" response latency (reproduces the 08:28 8.6-second
/// delay bug): bare "Hey Jimmy" and repeated "Hey Jimmy ... Hey Jimmy" must BOTH
/// trigger wake and reply within ~600 ms instead of stalling for 4+ seconds.
#[test]
fn matrix_instant_hey_jimmy_response_even_when_repeated() {
    let mut settings = plaud_settings();
    settings.wake_pass_ms = 250;

    // 5A: Crisp bare "Hey Jimmy" (550 ms) wakes within 200 ms of pausing and
    //     starts speaking the canned wake reply within 650 ms (NOT 2-4s!).
    let (stt, _) = LiveStt::new("Hey Jimmy");
    let mut session = Session::with_vad(stt, MockTts { frames: 2 }, EnergyVad::default(), settings.clone());
    let _ = drain_events(&mut session);
    session.push_audio(&noise_pcm(600, 20.0, 301));
    session.push_audio(&speech_pcm(550, 2_400.0));
    session.push_audio(&silence_pcm(220));
    let wake_ev = drain_events(&mut session);
    assert!(
        wake_ev.iter().any(|e| matches!(e, ServerEvent::Wake { .. })),
        "bare 'Hey Jimmy' must wake immediately (~220 ms pause), got: {wake_ev:?}"
    );
    // 450 ms more silence (670 ms total) must trigger the spoken wake reply!
    session.push_audio(&silence_pcm(450));
    let mut out = [0i16; 480];
    assert!(
        session.pull_audio(&mut out) > 0,
        "bare 'Hey Jimmy' must start speaking reply within ~650 ms, not wait 4s"
    );

    // 5B: Repeated "Hey Jimmy" (exact 08:28 incident: noise/repeat cleared
    //     bare_wake_pending) must STILL finalize within 650 ms instead of 4.0s!
    let (stt2, stt2_ref) = LiveStt::new("Hey Jimmy");
    let mut session2 = Session::with_vad(stt2, MockTts { frames: 2 }, EnergyVad::default(), settings);
    let _ = drain_events(&mut session2);
    session2.push_audio(&noise_pcm(600, 20.0, 302));
    session2.push_audio(&speech_pcm(550, 2_400.0));
    session2.push_audio(&silence_pcm(300));
    let _ = drain_events(&mut session2);
    // User repeats "Hey Jimmy" (flips bare_wake_pending = false).
    *stt2_ref.borrow_mut() = make_transcript("Hey Jimmy Hey Jimmy", 0.95);
    session2.push_audio(&speech_pcm(550, 2_400.0));
    session2.push_audio(&silence_pcm(650));
    let rep_ev = drain_events(&mut session2);
    assert!(
        rep_ev.iter().any(|e| matches!(e, ServerEvent::Final { .. })),
        "repeated 'Hey Jimmy' must finalize quickly (~650 ms), never stall 4s: {rep_ev:?}"
    );
}

/// Matrix 6: Exact live 08:40-08:45 Bluetooth speaker incidents + prompting while responding:
/// - 6A: 7-word Bluetooth tail ("Uh we'll make it feel way more alive.") dropped completely,
///   preserving the follow-up window for Ryan's real speech right after.
/// - 6B: Echo tail glued onto the start of Ryan's follow-up ("and proposed how to represent it.
///   Yeah, and then the camp reputation stuff is cool") strips ONLY the echo prefix!
/// - 6C: Distorted mid-speech speaker bleed ("This is one thing." while Jimmy says
///   "phases one through three") NEVER self-interrupts!
/// - 6D: Real prompt spoken while Jimmy is mid-reply cuts off cleanly and keeps 100% of words.
#[test]
fn matrix_live_bluetooth_tails_prefix_strip_and_prompting_while_responding() {
    // 6A: 7-word Bluetooth tail after SpeakEnd(Done)
    {
        let (stt, stt_ref) = LiveStt::new("Uh we'll make it feel way more alive.");
        let mut session =
            Session::with_vad(stt, MockTts { frames: 2 }, EnergyVad::default(), plaud_settings());
        let _ = drain_events(&mut session);
        session.push_audio(&noise_pcm(600, 20.0, 601));
        session.push_event(ClientEvent::SpeakAppend {
            text: "That Baldur's Gate style camp vibe sounds awesome. Having reputation show up in how people react around the campfire will make it feel way more alive.".into(),
            turn: None,
        });
        session.push_event(ClientEvent::SpeakFlush { turn: None });
        let mut out = [0i16; 480];
        while session.is_speaking() {
            session.pull_audio(&mut out);
        }
        let _ = drain_events(&mut session);

        // 7-word Bluetooth tail arrives right after SpeakEnd(Done)
        session.push_audio(&silence_pcm(150));
        session.push_audio(&speech_pcm(1_400, 2_400.0));
        session.push_audio(&silence_pcm(4_200));
        let tail_ev = drain_events(&mut session);
        assert!(
            !tail_ev.iter().any(|e| matches!(
                e,
                ServerEvent::Final { transcript, .. } if !transcript.text.is_empty()
            )),
            "7-word Bluetooth post-TTS tail must be dropped cleanly: {tail_ev:?}"
        );

        // Follow-up window must still be alive for Ryan's real speech!
        *stt_ref.borrow_mut() = make_transcript("actually send that to session eighty two", 0.95);
        session.push_audio(&speech_pcm(1_400, 2_400.0));
        session.push_audio(&silence_pcm(4_200));
        let fu = drain_events(&mut session);
        assert!(
            fu.iter().any(|e| matches!(
                e,
                ServerEvent::Final { transcript, .. }
                    if transcript.text == "actually send that to session eighty two"
            )),
            "follow-up window must remain open after dropping 7-word Bluetooth tail: {fu:?}"
        );
    }

    // 6B: Echo tail prefix glued to real user follow-up strips ONLY the echo prefix
    {
        let (stt, _) = LiveStt::new(
            "and proposed how to represent it. Yeah, and then the camp reputation stuff is cool",
        );
        let mut session =
            Session::with_vad(stt, MockTts { frames: 2 }, EnergyVad::default(), plaud_settings());
        let _ = drain_events(&mut session);
        session.push_audio(&noise_pcm(600, 20.0, 602));
        session.push_event(ClientEvent::SpeakAppend {
            text: "Queued that prisoner choice breakdown for session 82 so they can use their judgment and propose how to represent it.".into(),
            turn: None,
        });
        session.push_event(ClientEvent::SpeakFlush { turn: None });
        let mut out = [0i16; 480];
        while session.is_speaking() {
            session.pull_audio(&mut out);
        }
        let _ = drain_events(&mut session);

        session.push_audio(&silence_pcm(120));
        session.push_audio(&speech_pcm(3_000, 2_600.0));
        session.push_audio(&silence_pcm(4_200));
        let ev = drain_events(&mut session);
        let final_text = ev.iter().find_map(|e| match e {
            ServerEvent::Final { transcript, .. } => Some(transcript.text.as_str()),
            _ => None,
        });
        assert_eq!(
            final_text,
            Some("Yeah, and then the camp reputation stuff is cool"),
            "echo prefix must be stripped while preserving 100% of Ryan's real speech: {ev:?}"
        );
    }

    // 6C: Distorted mid-speech speaker bleed ("This is one thing." vs "phases one through three")
    //     NEVER cuts off Jimmy!
    {
        let (stt, _) = LiveStt::new("This is one thing.");
        let mut session =
            Session::with_vad(stt, MockTts { frames: 6 }, EnergyVad::default(), plaud_settings());
        let _ = drain_events(&mut session);
        session.push_audio(&noise_pcm(600, 20.0, 603));
        session.push_event(ClientEvent::SpeakAppend {
            text: "Queued that for session 81 to run phases one through three in parallel as a swarm, and to go ahead and add all the props.".into(),
            turn: None,
        });
        session.push_event(ClientEvent::SpeakFlush { turn: None });
        let mut out = [0i16; 480];
        assert!(session.pull_audio(&mut out) > 0);
        let _ = drain_events(&mut session);

        session.push_audio(&speech_pcm(1_400, 2_200.0));
        session.push_audio(&silence_pcm(1_000));
        let during = drain_events(&mut session);
        assert!(
            !during.iter().any(|e| matches!(
                e,
                ServerEvent::SpeakEnd {
                    reason: EndReason::Cancelled,
                    ..
                }
            )),
            "distorted bleed 'This is one thing.' must NEVER self-interrupt: {during:?}"
        );
        while session.is_speaking() {
            session.pull_audio(&mut out);
        }
        let after = drain_events(&mut session);
        assert!(
            !after.iter().any(|e| matches!(e, ServerEvent::Final { .. })),
            "distorted bleed must not leak a Final after TTS finishes: {after:?}"
        );
    }

    // 6D: Prompting Jimmy while Jimmy is actively responding to another prompt
    //     cuts off cleanly and captures 100% of Ryan's new prompt with zero loss!
    {
        let prompt = "By the way can you also tell session eighty five to check the camp crash";
        let (stt, _) = LiveStt::new(prompt);
        let mut session =
            Session::with_vad(stt, MockTts { frames: 8 }, EnergyVad::default(), plaud_settings());
        let _ = drain_events(&mut session);
        session.push_audio(&noise_pcm(600, 20.0, 604));
        session.push_event(ClientEvent::SpeakAppend {
            text: "Session 84 found a faster preset running the full cascade in under two minutes with zero quality loss.".into(),
            turn: None,
        });
        session.push_event(ClientEvent::SpeakFlush { turn: None });
        let mut out = [0i16; 480];
        assert!(session.pull_audio(&mut out) > 0);
        let _ = drain_events(&mut session);

        session.push_audio(&speech_pcm(2_000, 2_800.0));
        let during = drain_events(&mut session);
        assert!(
            during.iter().any(|e| matches!(
                e,
                ServerEvent::SpeakEnd {
                    reason: EndReason::Cancelled,
                    ..
                }
            )),
            "real new prompt while speaking must interrupt cleanly: {during:?}"
        );
        session.push_audio(&silence_pcm(4_200));
        let after = drain_events(&mut session);
        assert!(
            after.iter().any(|e| matches!(
                e,
                ServerEvent::Final { transcript, .. } if transcript.text == prompt
            )),
            "prompt spoken while Jimmy was responding must arrive 100% intact: {after:?}"
        );
    }
}

/// Matrix 7: Post-speech courtesy "heard that chunk" bleep during generous 4 s pause:
/// - 650 ms after finishing sentence 1, `take_chunk_heard()` fires once while Jimmy
///   still waits out the remaining ~3.35 s in case Ryan adds more.
/// - Continuing silence or a non-speech noise/bleep tail does NOT double-fire.
/// - Adding sentence 2 and pausing 650 ms fires `take_chunk_heard()` a second time,
///   then finalizes the full combined thought after 4.0 s.
/// - Bare "Hey Jimmy" and trailing stop-words do NOT emit a stray courtesy bleep.
#[test]
fn matrix_courtesy_chunk_heard_bleep_fires_on_pauses_without_looping() {
    let mut settings = plaud_settings();
    settings.stop_words = vec!["over".into()];

    let (stt, stt_ref) = LiveStt::new("Hey Jimmy check on session eighty four");
    let mut session = Session::with_vad(stt, MockTts { frames: 2 }, EnergyVad::default(), settings.clone());
    let _ = drain_events(&mut session);
    session.push_audio(&noise_pcm(600, 20.0, 701));

    // Sentence 1: speak 1.6s, pause 650 ms -> courtesy bleep fires, turn STILL open!
    session.push_audio(&speech_pcm(1_600, 2_400.0));
    assert!(!session.take_chunk_heard(), "must not bleep while still talking");
    session.push_audio(&silence_pcm(650));
    assert!(
        session.take_chunk_heard(),
        "courtesy bleep must fire ~600 ms after speech stops once chunk is transcribed"
    );
    assert!(session.is_turn_open(), "turn must stay open during the 4 s pause");
    let mid = drain_events(&mut session);
    assert!(
        !mid.iter().any(|e| matches!(e, ServerEvent::Final { .. })),
        "turn must not finalize yet at 650 ms silence: {mid:?}"
    );

    // Waiting 1.2s more (or a tiny non-word blip) must NOT fire a duplicate bleep!
    session.push_audio(&silence_pcm(1_200));
    assert!(!session.take_chunk_heard(), "must not duplicate bleep during same pause");

    // Sentence 2 added before 4s expires -> pauses 650 ms -> second courtesy bleep!
    *stt_ref.borrow_mut() =
        make_transcript("Hey Jimmy check on session eighty four and skip benchmarks", 0.96);
    session.push_audio(&speech_pcm(1_400, 2_400.0));
    session.push_audio(&silence_pcm(650));
    assert!(
        session.take_chunk_heard(),
        "courtesy bleep must fire again after a new spoken chunk is added"
    );

    // Remaining silence completes the 4 s endpoint and delivers full combined text.
    session.push_audio(&silence_pcm(3_600));
    let done = drain_events(&mut session);
    assert!(
        done.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. }
                if transcript.text == "check on session eighty four and skip benchmarks"
        )),
        "combined multi-chunk utterance must arrive intact: {done:?}"
    );

    // Stop-word turn ("Hey Jimmy check status over") finalizes immediately with NO stray bleep.
    *stt_ref.borrow_mut() = make_transcript("Hey Jimmy check status over", 0.95);
    session.push_audio(&speech_pcm(1_200, 2_400.0));
    session.push_audio(&silence_pcm(700));
    assert!(
        !session.take_chunk_heard(),
        "stop-word early finalize must not emit a mid-pause courtesy bleep"
    );
    let sw = drain_events(&mut session);
    assert!(
        sw.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "check status"
        )),
        "stop-word must still finalize immediately: {sw:?}"
    );
}
