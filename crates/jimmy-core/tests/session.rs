use jimmy_core::{
    AudioStep, AudioStream, Recognition, Resampler, Session, Settings, Speech, Stt, Tts, Vad,
    speech_text,
};
use jimmy_proto::{ClientEvent, Configure, EndReason, Mode, ServerEvent, Transcript, Word};
use std::{cell::RefCell, collections::VecDeque, rc::Rc};

struct Detector;
impl Vad for Detector {
    fn speech(&mut self, frame: &[i16]) -> bool {
        frame[0] != 0
    }
}

#[derive(Default)]
struct Recognizer {
    replies: VecDeque<Transcript>,
    lengths: Rc<RefCell<Vec<usize>>>,
}
impl Stt for Recognizer {
    fn transcribe(&mut self, audio: &[i16], _: &Recognition) -> Result<Transcript, String> {
        self.lengths.borrow_mut().push(audio.len());
        Ok(self.replies.pop_front().unwrap_or_default())
    }
}

#[derive(Default)]
struct Synth(Rc<RefCell<Vec<String>>>);
struct Frames(usize);
impl AudioStream for Frames {
    fn next_frame(&mut self) -> Result<AudioStep, String> {
        if self.0 == 0 {
            return Ok(AudioStep::Done);
        }
        self.0 -= 1;
        Ok(AudioStep::Frame(vec![12; 960]))
    }
}
impl Tts for Synth {
    fn start(&mut self, text: &str, _: &Speech) -> Result<Box<dyn AudioStream>, String> {
        self.0.borrow_mut().push(text.to_owned());
        Ok(Box::new(Frames(3)))
    }
}

fn transcript(text: &str) -> Transcript {
    let words = text
        .split_whitespace()
        .enumerate()
        .map(|(i, word)| Word {
            text: word.to_owned(),
            start: i as f32 / 4.0,
            end: (i + 1) as f32 / 4.0,
            probability: 0.95,
        })
        .collect();
    Transcript {
        text: text.into(),
        language: "en".into(),
        words,
    }
}

fn events<S: Stt>(session: &mut Session<S, Synth, Detector>) -> Vec<ServerEvent> {
    std::iter::from_fn(|| session.poll()).collect()
}

fn speak<S: Stt>(session: &mut Session<S, Synth, Detector>, text: &str, turn: Option<u32>) {
    session.push_event(ClientEvent::SpeakAppend {
        text: text.into(),
        turn,
    });
    session.push_event(ClientEvent::SpeakFlush { turn });
}

#[test]
fn confirmed_prefix_survives_revisions_and_final() {
    let stt = Recognizer {
        replies: [
            "turn on light",
            "turn on lights",
            "turn off lights",
            "turn off lights",
        ]
        .into_iter()
        .map(transcript)
        .collect(),
        ..Recognizer::default()
    };
    let settings = Settings {
        mode: Mode::Open,
        endpoint_ms: 100,
        ..Settings::default()
    };
    let mut session = Session::with_vad(stt, Synth::default(), Detector, settings);
    session.push_audio(&[1; 16_000]);
    session.push_audio(&[0; 1_600]);
    let all = events(&mut session);
    let partials: Vec<_> = all
        .iter()
        .filter_map(|event| match event {
            ServerEvent::Partial { committed, .. } => Some(committed.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(partials.len(), 3);
    assert_eq!(partials[1], "turn on");
    assert!(partials.windows(2).all(|pair| pair[1].starts_with(pair[0])));
    assert!(matches!(&all[0], ServerEvent::Ready { protocol: 1, .. }));
    assert!(all.iter().any(|event| matches!(event, ServerEvent::Final { transcript, .. } if transcript.text == "turn on lights")));
}

#[test]
fn wake_trims_phrase_and_preserves_timing_offset() {
    let stt = Recognizer {
        replies: [
            "Hay Jimmie",
            "Hey Jimmy weather tomorrow",
            "Hey Jimmy weather tomorrow",
            "Hey Jimmy weather tomorrow",
        ]
        .into_iter()
        .map(transcript)
        .collect(),
        ..Recognizer::default()
    };
    let lengths = stt.lengths.clone();
    let mut session = Session::with_vad(stt, Synth::default(), Detector, Settings::default());
    session.push_audio(&[0; 4_800]);
    session.push_audio(&[1; 22_400]);
    session.push_audio(&[0; 9_600]);
    let all = events(&mut session);
    assert!(matches!(&all[1], ServerEvent::Wake { turn: 1, .. }));
    let final_text = all
        .iter()
        .find_map(|event| match event {
            ServerEvent::Final { transcript, .. } => Some(transcript),
            _ => None,
        })
        .unwrap();
    assert_eq!(final_text.text, "weather tomorrow");
    assert_eq!(final_text.words[0].start, 0.5);
    assert_eq!(lengths.borrow()[0], 17_600);
}

#[test]
fn standalone_wake_waits_for_the_pause_then_rotates_replies() {
    let stt = Recognizer {
        replies: std::iter::repeat_n(transcript("Hey Jimmy."), 8).collect(),
        ..Recognizer::default()
    };
    let synth = Synth::default();
    let calls = synth.0.clone();
    let settings = Settings {
        followup_ms: 0,
        ..Settings::default()
    };
    let mut session = Session::with_vad(stt, synth, Detector, settings);
    for expected in ["What's up?", "How can I help?"] {
        session.push_audio(&[1; 12_800]);
        session.push_audio(&[0; 9_280]);
        assert_eq!(session.pull_audio(&mut [0; 480]), 0);
        session.push_audio(&[0; 320]);
        for _ in 0..12 {
            session.pull_audio(&mut [0; 480]);
        }
        assert_eq!(calls.borrow().last().unwrap(), expected);
        let all = events(&mut session);
        assert!(
            all.iter()
                .any(|event| matches!(event, ServerEvent::Wake { .. }))
        );
        assert!(all.iter().any(|event| matches!(
            event,
            ServerEvent::SpeakEnd {
                reason: EndReason::Done,
                ..
            }
        )));
        assert!(!all.iter().any(|event| matches!(
            event,
            ServerEvent::Final { .. } | ServerEvent::Partial { .. }
        )));
    }
    assert_eq!(calls.borrow().len(), 2);
}

#[test]
fn wake_reply_can_be_disabled_by_the_client() {
    let stt = Recognizer {
        replies: std::iter::repeat_n(transcript("Hey Jimmy."), 4).collect(),
        ..Recognizer::default()
    };
    let mut session = Session::with_vad(stt, Synth::default(), Detector, Settings::default());
    session.push_event(ClientEvent::Configure(Configure {
        wake_reply: Some(false),
        ..Configure::default()
    }));
    session.push_audio(&[1; 12_800]);
    session.push_audio(&[0; 9_600]);
    assert_eq!(session.pull_audio(&mut [0; 480]), 0);
    // With no reply to prompt them, the person gets time to say the command.
    assert!(
        !events(&mut session)
            .iter()
            .any(|event| matches!(event, ServerEvent::Final { .. }))
    );
    session.push_audio(&[0; 38_400]);
    assert_eq!(session.pull_audio(&mut [0; 480]), 0);
    assert!(events(&mut session).iter().any(|event| matches!(
        event, ServerEvent::Final { transcript, .. } if transcript.text.is_empty()
    )));
}

#[test]
fn failed_wake_spends_five_passes_until_silence() {
    let stt = Recognizer::default();
    let lengths = stt.lengths.clone();
    let mut session = Session::with_vad(stt, Synth::default(), Detector, Settings::default());
    session.push_audio(&[1; 16_000 * 5]);
    assert_eq!(lengths.borrow().len(), 5);
    assert_eq!(events(&mut session).len(), 1);
    session.push_audio(&[0; 8_000]);
    session.push_audio(&[1; 12_800]);
    assert_eq!(lengths.borrow().len(), 6);
}

#[test]
fn cancel_drops_remainder_and_rejects_stale_append() {
    let synth = Synth::default();
    let calls = synth.0.clone();
    let mut session =
        Session::with_vad(Recognizer::default(), synth, Detector, Settings::default());
    speak(&mut session, "first", None);
    let mut output = [0; 480];
    assert_eq!(session.pull_audio(&mut output), 480);
    let old = session.turn();
    session.push_event(ClientEvent::Cancel { turn: Some(old) });
    assert_eq!(session.turn(), old + 1);
    speak(&mut session, "stale", Some(old));
    assert_eq!(session.pull_audio(&mut output), 0);
    speak(&mut session, "next", None);
    assert_eq!(session.pull_audio(&mut output), 480);
    assert_eq!(session.turn(), old + 1);
    assert_eq!(&*calls.borrow(), &["first", "next"]);
    assert!(events(&mut session).iter().any(|event| matches!(event, ServerEvent::SpeakEnd { turn, reason: EndReason::Cancelled } if *turn == old)));
}

#[test]
fn stop_cuts_the_filler_and_accepts_streamed_speech_on_the_same_turn() {
    let synth = Synth::default();
    let calls = synth.0.clone();
    let mut session =
        Session::with_vad(Recognizer::default(), synth, Detector, Settings::default());
    session.push_event(ClientEvent::ListenStart);
    session.push_event(ClientEvent::ListenStop);
    let turn = session.turn();
    session.push_event(ClientEvent::SpeakAppend {
        text: "Hmm. ".into(),
        turn: Some(turn),
    });
    let mut output = [0; 480];
    assert!(session.pull_audio(&mut output) > 0);
    let revision = session.playback_revision();

    session.push_event(ClientEvent::SpeakStop { turn: Some(turn) });
    assert_eq!(session.turn(), turn);
    assert_ne!(session.playback_revision(), revision);
    assert_eq!(session.pull_audio(&mut output), 0);
    session.push_event(ClientEvent::SpeakAppend {
        text: "You picked ".into(),
        turn: Some(turn),
    });
    session.push_event(ClientEvent::SpeakAppend {
        text: "a grilled cheese sandwich.".into(),
        turn: Some(turn),
    });
    assert!(
        session.pull_audio(&mut output) > 0,
        "a sentence can play before flush"
    );
    assert_eq!(
        &*calls.borrow(),
        &["Hmm.", "You picked a grilled cheese sandwich."]
    );
    assert!(events(&mut session).iter().any(|event| matches!(
        event, ServerEvent::SpeakEnd { turn: id, reason: EndReason::Cancelled } if *id == turn
    )));
}

#[test]
fn playback_failure_retires_audio_without_closing_the_microphone_turn() {
    let stt = Recognizer {
        replies: [transcript("keep listening")].into_iter().collect(),
        ..Recognizer::default()
    };
    let mut session = Session::with_vad(stt, Synth::default(), Detector, Settings::default());
    session.push_event(ClientEvent::ListenStart);
    let turn = session.turn();
    speak(&mut session, "interrupted reply", Some(turn));
    assert!(session.pull_audio(&mut [0; 480]) > 0);

    session.playback_failed();
    session.playback_failed();
    assert_eq!(session.turn(), turn);
    assert_eq!(session.pull_audio(&mut [0; 480]), 0);
    session.push_audio(&[1; 640]);
    session.push_event(ClientEvent::ListenStop);

    let all = events(&mut session);
    assert_eq!(
        all.iter()
            .filter(|event| matches!(
                event,
                ServerEvent::SpeakEnd {
                    reason: EndReason::Error,
                    ..
                }
            ))
            .count(),
        1
    );
    assert!(all.iter().any(
        |event| matches!(event, ServerEvent::Final { turn: heard, transcript }
        if *heard == turn && transcript.text == "keep listening")
    ));
    speak(&mut session, "new reply", Some(turn));
    assert!(session.pull_audio(&mut [0; 480]) > 0);
}

#[test]
fn playback_failure_rejects_the_old_reply_and_opens_a_fresh_input_turn() {
    let stt = Recognizer {
        replies: [transcript("first question")].into_iter().collect(),
        ..Recognizer::default()
    };
    let settings = Settings {
        mode: Mode::Open,
        endpoint_ms: 100,
        ..Settings::default()
    };
    let mut session = Session::with_vad(stt, Synth::default(), Detector, settings);
    session.push_audio(&[1; 640]);
    let old_turn = session.turn();
    session.push_audio(&[0; 1_600]);
    speak(&mut session, "first reply", Some(old_turn));
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    session.playback_failed();

    speak(&mut session, "stale reply", Some(old_turn));
    assert_eq!(session.pull_audio(&mut [0; 480]), 0);
    session.push_audio(&[1; 320]);
    assert_ne!(session.turn(), old_turn);
}

#[test]
fn barge_in_requires_echo_cancellation_or_explicit_ptt() {
    let settings = Settings {
        mode: Mode::Open,
        ..Settings::default()
    };
    let mut session =
        Session::with_vad(Recognizer::default(), Synth::default(), Detector, settings);
    speak(&mut session, "testing", None);
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    session.push_audio(&[1; 640]);
    assert_eq!(session.turn(), 1);
    session.push_event(ClientEvent::ListenStart);
    assert_eq!(session.turn(), 2);
    session.push_event(ClientEvent::ListenStop);
    session.push_event(ClientEvent::Configure(Configure {
        echo_cancelled: Some(true),
        ..Configure::default()
    }));
    speak(&mut session, "again", Some(2));
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    session.push_audio(&[1; 320]);
    assert_eq!(session.turn(), 3);
}

#[test]
fn followup_after_speech_opens_without_wake_phrase() {
    let mut session = Session::with_vad(
        Recognizer::default(),
        Synth::default(),
        Detector,
        Settings::default(),
    );
    speak(&mut session, "reply", None);
    for _ in 0..12 {
        session.pull_audio(&mut [0; 480]);
    }
    assert!(!session.is_speaking());
    session.push_audio(&[1; 640]);
    let all = events(&mut session);
    assert!(
        all.iter()
            .any(|event| matches!(event, ServerEvent::SpeechStart { turn: 2 }))
    );
    assert!(
        !all.iter()
            .any(|event| matches!(event, ServerEvent::Wake { .. }))
    );
}

/// Pulls everything the session has synthesized, the way a host does that
/// queues speech ahead of its speaker.
fn pull_ahead(session: &mut Session<Recognizer, Synth, Detector>) -> usize {
    let mut pulled = 0;
    while session.speech_ready() {
        pulled += session.pull_audio(&mut [0; 480]);
    }
    pulled
}

#[test]
fn a_host_that_queues_speech_ahead_holds_the_end_until_it_has_played() {
    let mut session = Session::with_vad(
        Recognizer::default(),
        Synth::default(),
        Detector,
        Settings::default(),
    );
    events(&mut session);
    speak(&mut session, "One sentence here. And a second one.", None);
    assert!(session.speech_ready());
    assert_eq!(pull_ahead(&mut session), 2 * 3 * 960);

    // Everything is synthesized, but the host is still playing it.
    assert!(session.is_speaking());
    let all = events(&mut session);
    assert!(matches!(all.as_slice(), [ServerEvent::SpeakStart { .. }]));
    // The microphone hears the reply, so speech without the wake phrase
    // must not open a turn yet.
    session.push_audio(&[1; 16_000]);
    session.push_audio(&[0; 16_000]);
    assert!(events(&mut session).is_empty());

    // The host's queue has played out: the next pull ends the reply.
    assert_eq!(session.pull_audio(&mut [0; 480]), 0);
    let all = events(&mut session);
    assert!(matches!(
        all.as_slice(),
        [ServerEvent::SpeakEnd {
            reason: EndReason::Done,
            ..
        }]
    ));
    assert!(!session.is_speaking());
}

#[test]
fn stop_cancels_a_reply_that_is_synthesized_but_not_yet_played() {
    let mut session = Session::with_vad(
        Recognizer::default(),
        Synth::default(),
        Detector,
        Settings::default(),
    );
    speak(&mut session, "One sentence here. And a second one.", None);
    pull_ahead(&mut session);
    events(&mut session);
    let revision = session.playback_revision();

    session.push_event(ClientEvent::SpeakStop { turn: None });
    // The new revision is what tells the host to drop its queue.
    assert_ne!(session.playback_revision(), revision);
    let all = events(&mut session);
    assert!(matches!(
        all.as_slice(),
        [ServerEvent::SpeakEnd {
            reason: EndReason::Cancelled,
            ..
        }]
    ));
    assert!(!session.is_speaking());
    assert_eq!(session.pull_audio(&mut [0; 480]), 0);
    assert!(events(&mut session).is_empty());
}

#[test]
fn a_wake_phrase_straight_after_a_stop_is_heard() {
    // The microphone hears the reply through the speaker. Five wake passes
    // fail on it, then Jimmy waits for half a second of quiet.
    let stt = Recognizer {
        replies: std::iter::repeat_n(Transcript::default(), 5)
            .chain(std::iter::repeat_n(
                transcript("Hey Jimmy what time is it"),
                8,
            ))
            .collect(),
        ..Recognizer::default()
    };
    let lengths = stt.lengths.clone();
    let mut session = Session::with_vad(stt, Synth::default(), Detector, Settings::default());
    speak(
        &mut session,
        "A long reply that the microphone can hear.",
        None,
    );
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    session.push_audio(&[1; 16_000 * 3]);
    assert_eq!(lengths.borrow().len(), 5);
    events(&mut session);

    // The person stops the reply and speaks at once, with no quiet between.
    session.push_event(ClientEvent::SpeakStop { turn: None });
    session.push_audio(&[1; 16_000 * 2]);
    session.push_audio(&[0; 16_000]);
    let all = events(&mut session);
    assert!(
        all.iter()
            .any(|event| matches!(event, ServerEvent::Wake { .. })),
        "{all:?}"
    );
    assert!(all.iter().any(
        |event| matches!(event, ServerEvent::Final { transcript, .. } if transcript.text == "what time is it")
    ));
}

#[test]
fn a_cue_waits_for_the_speech_before_it_to_play() {
    let mut session = Session::with_vad(
        Recognizer::default(),
        Synth::default(),
        Detector,
        Settings::default(),
    );
    events(&mut session);
    session.push_event(ClientEvent::SpeakAppend {
        text: "Finished the build.".into(),
        turn: None,
    });
    session.push_event(ClientEvent::CuePlay {
        id: "chime".into(),
        turn: None,
    });
    assert_eq!(pull_ahead(&mut session), 3 * 960);
    // The cue is next. A host that is still playing the speech stops here.
    assert!(!session.speech_ready());
    let all = events(&mut session);
    assert!(matches!(all.as_slice(), [ServerEvent::SpeakStart { .. }]));

    session.pull_audio(&mut [0; 480]);
    let all = events(&mut session);
    assert!(matches!(
        all.as_slice(),
        [
            ServerEvent::SpeakEnd {
                reason: EndReason::Done,
                ..
            },
            ServerEvent::Cue { id, .. }
        ] if id == "chime"
    ));
}

#[test]
fn markdown_is_filtered_across_chunks_and_cues_follow_speech() {
    let synth = Synth::default();
    let calls = synth.0.clone();
    let mut session =
        Session::with_vad(Recognizer::default(), synth, Detector, Settings::default());
    for text in [
        "## Heading\nHe",
        "llo **there**. `",
        "``rust\n",
        "fn hidden() {}\n``",
        "` [Useful](https://example.com)",
    ] {
        session.push_event(ClientEvent::SpeakAppend {
            text: text.into(),
            turn: None,
        });
    }
    session.push_event(ClientEvent::CuePlay {
        id: "chime".into(),
        turn: None,
    });
    for _ in 0..32 {
        session.pull_audio(&mut [0; 480]);
    }
    let spoken = calls.borrow().join(" ");
    assert_eq!(spoken, "Heading Hello there. Useful");
    assert_eq!(
        speech_text("Hi! ```hidden``` [A link](https://example.com)"),
        "Hi!   A link"
    );
    let all = events(&mut session);
    let end = all
        .iter()
        .position(|event| {
            matches!(
                event,
                ServerEvent::SpeakEnd {
                    reason: EndReason::Done,
                    ..
                }
            )
        })
        .unwrap();
    let cue = all
        .iter()
        .position(|event| matches!(event, ServerEvent::Cue { id, .. } if id == "chime"))
        .unwrap();
    assert!(end < cue);
}

#[test]
fn resampling_is_invariant_to_input_chunks() {
    let audio: Vec<i16> = (0..1_003).map(|n| (n * 13) as i16).collect();
    let mut contiguous = Vec::new();
    let mut resampler = Resampler::new(44_100, 16_000);
    resampler.push(&audio, &mut contiguous);
    resampler.finish(&mut contiguous);
    let mut split = Vec::new();
    for chunk in audio.chunks(19) {
        resampler.push(chunk, &mut split);
    }
    resampler.finish(&mut split);
    assert_eq!(split.len(), 364);
    assert_eq!(split, contiguous);
}

/// Hears words from the audio itself: each run of sample value `n` is word `n`.
struct Spoken;
const VOCABULARY: [&str; 6] = ["", "Hey", "Jimmy,", "what's", "going", "on?"];
impl Stt for Spoken {
    fn transcribe(&mut self, audio: &[i16], _: &Recognition) -> Result<Transcript, String> {
        let mut words: Vec<Word> = Vec::new();
        let mut previous = 0;
        for (index, &sample) in audio.iter().enumerate() {
            let time = index as f32 / 16_000.0;
            if sample != previous && sample > 0 {
                words.push(Word {
                    text: VOCABULARY[sample as usize].into(),
                    start: time,
                    end: time,
                    probability: 0.95,
                });
            }
            if sample > 0 {
                words.last_mut().unwrap().end = time;
            }
            previous = sample;
        }
        let text = words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Transcript {
            text,
            language: "en".into(),
            words,
        })
    }
}

/// 300 ms of audio per word, so "Hey Jimmy," lasts 600 ms.
fn say(words: &[i16]) -> Vec<i16> {
    words.iter().flat_map(|&word| [word; 4_800]).collect()
}

fn quiet(ms: usize) -> Vec<i16> {
    vec![0; ms * 16]
}

const HEY_JIMMY: &[i16] = &[1, 2];
const WHATS_GOING_ON: &[i16] = &[3, 4, 5];
const COMMAND: &str = "what's going on?";

fn silent_wake_session() -> Session<Spoken, Synth, Detector> {
    let mut session = Session::with_vad(Spoken, Synth::default(), Detector, Settings::default());
    // What Plexa sends to `jimmy pipe`.
    session.push_event(ClientEvent::Configure(Configure {
        mode: Some(Mode::Wake),
        wake: Some("hey jimmy".into()),
        wake_reply: Some(false),
        echo_cancelled: Some(false),
        ..Configure::default()
    }));
    session.push_audio(&quiet(300));
    session
}

fn wakes_and_finals(all: &[ServerEvent]) -> (Vec<u32>, Vec<(u32, String)>) {
    let wakes = all
        .iter()
        .filter_map(|event| match event {
            ServerEvent::Wake { turn, .. } => Some(*turn),
            _ => None,
        })
        .collect();
    let finals = all
        .iter()
        .filter_map(|event| match event {
            ServerEvent::Final { turn, transcript } => Some((*turn, transcript.text.clone())),
            _ => None,
        })
        .collect();
    (wakes, finals)
}

#[test]
fn silent_wake_keeps_the_turn_open_through_a_pause_before_the_command() {
    let mut session = silent_wake_session();
    session.push_audio(&say(HEY_JIMMY));
    session.push_audio(&quiet(1_000));
    session.push_audio(&say(WHATS_GOING_ON));
    session.push_audio(&quiet(1_000));
    let all = events(&mut session);
    let (wakes, finals) = wakes_and_finals(&all);
    assert_eq!(wakes, [1]);
    assert_eq!(finals, [(1, COMMAND.to_owned())], "events: {all:?}");
    let ends = all
        .iter()
        .filter(|event| matches!(event, ServerEvent::SpeechEnd { turn: 1 }))
        .count();
    assert_eq!(
        ends, 1,
        "one speech segment carries the wake and the command"
    );
}

#[test]
fn silent_wake_without_a_command_finalizes_empty_then_hears_the_next_wake() {
    let mut session = silent_wake_session();
    session.push_audio(&say(HEY_JIMMY));
    session.push_audio(&quiet(3_200));
    let (wakes, finals) = wakes_and_finals(&events(&mut session));
    assert_eq!(wakes, [1]);
    assert_eq!(
        finals,
        [(1, String::new())],
        "a bare wake still ends its turn"
    );

    // Nothing from the client: the next wake phrase opens a new turn.
    let mut next = say(HEY_JIMMY);
    next.extend(say(WHATS_GOING_ON));
    session.push_audio(&next);
    session.push_audio(&quiet(1_000));
    let (wakes, finals) = wakes_and_finals(&events(&mut session));
    assert_eq!(wakes, [2]);
    assert_eq!(finals, [(2, COMMAND.to_owned())]);
}

#[test]
fn wake_phrase_is_heard_after_other_speech_in_the_same_breath() {
    let mut session = silent_wake_session();
    let mut audio = say(WHATS_GOING_ON);
    audio.extend(quiet(200));
    audio.extend(say(HEY_JIMMY));
    audio.extend(say(WHATS_GOING_ON));
    session.push_audio(&audio);
    session.push_audio(&quiet(1_000));
    let all = events(&mut session);
    let (wakes, finals) = wakes_and_finals(&all);
    assert_eq!(wakes, [1], "events: {all:?}");
    assert_eq!(finals, [(1, COMMAND.to_owned())]);
}

#[test]
fn pausing_after_each_wake_still_delivers_each_command() {
    // The Plexa trace: "hey jimmy", a pause, "what's going on", twice.
    let mut session = silent_wake_session();
    for _ in 0..2 {
        session.push_audio(&say(HEY_JIMMY));
        session.push_audio(&quiet(800));
        session.push_audio(&say(WHATS_GOING_ON));
        session.push_audio(&quiet(1_000));
    }
    let all = events(&mut session);
    let (wakes, finals) = wakes_and_finals(&all);
    assert_eq!(wakes, [1, 2], "events: {all:?}");
    assert_eq!(finals, [(1, COMMAND.to_owned()), (2, COMMAND.to_owned())]);
}

#[test]
fn foreground_speech_breaks_through_background_talker_suppression() {
    let stt = Recognizer {
        replies: std::iter::repeat_n(Transcript::default(), 5)
            .chain(std::iter::repeat_n(
                transcript("Hey Jimmy open the list"),
                6,
            ))
            .collect(),
        ..Recognizer::default()
    };
    let mut session = Session::with_vad(stt, Synth::default(), Detector, Settings::default());
    // 3 seconds of quiet background talker (~-40 dBFS alternating wave, RMS = 300).
    let bg: Vec<i16> = (0..16_000 * 3)
        .map(|i| if i % 2 == 0 { 300 } else { -300 })
        .collect();
    session.push_audio(&bg);
    // Still in wait_silence; no wake yet.
    assert!(
        !events(&mut session)
            .iter()
            .any(|event| matches!(event, ServerEvent::Wake { .. }))
    );
    // Foreground talker speaks 10x louder (+20 dB) with no silence gap before it.
    let fg: Vec<i16> = (0..16_000 * 2)
        .map(|i| if i % 2 == 0 { 3000 } else { -3000 })
        .collect();
    session.push_audio(&fg);
    session.push_audio(&quiet(800));
    let all = events(&mut session);
    let (wakes, finals) = wakes_and_finals(&all);
    assert_eq!(wakes, [1], "foreground speaker must break out of suppression");
    assert_eq!(finals, [(1, "open the list".to_owned())]);
}

#[test]
fn quieter_background_talker_cannot_prevent_foreground_endpointing() {
    let stt = Recognizer {
        replies: [
            "Hey Jimmy",
            "Hey Jimmy what time is it",
            "Hey Jimmy what time is it",
            "Hey Jimmy what time is it",
        ]
        .into_iter()
        .map(transcript)
        .collect(),
        ..Recognizer::default()
    };
    let mut session = Session::with_vad(stt, Synth::default(), Detector, Settings::default());
    // Loud foreground speaker (RMS = 3000) speaks wake + command (1.2 s).
    let fg: Vec<i16> = (0..16_000 * 12 / 10)
        .map(|i| if i % 2 == 0 { 3000 } else { -3000 })
        .collect();
    session.push_audio(&fg);
    // Background talker keeps talking at -20 dB quieter (RMS = 300) for 1 s,
    // which Detector still marks voiced, yet the turn must endpoint cleanly.
    let bg: Vec<i16> = (0..16_000)
        .map(|i| if i % 2 == 0 { 300 } else { -300 })
        .collect();
    session.push_audio(&bg);
    let all = events(&mut session);
    let (wakes, finals) = wakes_and_finals(&all);
    assert_eq!(wakes, [1]);
    assert_eq!(finals, [(1, "what time is it".to_owned())]);
}

#[test]
fn followup_ignores_quieter_tv_and_consumes_window_after_one_turn() {
    let stt = Recognizer {
        replies: [
            "Hey Jimmy",
            "Hey Jimmy what is the weather",
            "Hey Jimmy what is the weather",
            "Hey Jimmy what is the weather",
            // Step 3 quiet TV wake-check (no wake word -> ignored, emits no events)
            "",
            "",
            "what about tomorrow",
            "what about tomorrow",
            "what about tomorrow",
            "should not fire without wake",
        ]
        .into_iter()
        .map(transcript)
        .collect(),
        ..Recognizer::default()
    };
    let mut session = Session::with_vad(stt, Synth::default(), Detector, Settings::default());
    // 1. User wakes Jimmy loudly (RMS = 3000) and asks a question.
    let fg: Vec<i16> = (0..16_000 * 12 / 10)
        .map(|i| if i % 2 == 0 { 3000 } else { -3000 })
        .collect();
    session.push_audio(&fg);
    session.push_audio(&quiet(800));
    events(&mut session);

    // 2. Jimmy speaks a reply and finishes -> 8 s follow-up window opens.
    speak(&mut session, "It is sunny.", None);
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    assert!(!session.is_speaking());
    events(&mut session);

    // 3. A distant living-room TV (-20 dB quieter, RMS = 300) talks during follow-up:
    //    must NOT hijack the follow-up window.
    let tv: Vec<i16> = (0..16_000)
        .map(|i| if i % 2 == 0 { 300 } else { -300 })
        .collect();
    session.push_audio(&tv);
    session.push_audio(&quiet(800));
    assert!(
        events(&mut session).is_empty(),
        "quieter distant TV must not trigger follow-up"
    );

    // 4. Now the foreground user speaks a follow-up: opens turn without wake and
    //    consumes the follow-up window.
    session.push_audio(&fg[..8_000]);
    session.push_audio(&quiet(800));
    let all = events(&mut session);
    assert!(
        all.iter()
            .any(|e| matches!(e, ServerEvent::Final { transcript, .. } if transcript.text == "what about tomorrow")),
        "foreground user follow-up must succeed: {all:?}"
    );

    // 5. Another burst right afterwards (before Jimmy speaks again) must NOT
    //    cascade as a second free follow-up without saying the wake phrase.
    session.push_audio(&fg[..8_000]);
    session.push_audio(&quiet(800));
    let cascade = events(&mut session);
    assert!(
        !cascade
            .iter()
            .any(|e| matches!(e, ServerEvent::SpeechStart { .. } | ServerEvent::Final { .. })),
        "follow-up window must be consumed after one turn: {cascade:?}"
    );
}

#[test]
fn long_plaud_utterance_chunks_cleanly_skips_partials_and_retains_audio() {
    struct ChunkingStt {
        calls: Rc<RefCell<Vec<usize>>>,
    }
    impl Stt for ChunkingStt {
        fn max_chunk_secs(&self) -> usize {
            10
        }
        fn transcribe(&mut self, audio: &[i16], _: &Recognition) -> Result<Transcript, String> {
            let index = self.calls.borrow().len();
            self.calls.borrow_mut().push(audio.len());
            Ok(transcript(match index {
                0 => "first chunk idea",
                _ => "second chunk detail",
            }))
        }
    }

    let calls = Rc::new(RefCell::new(Vec::new()));
    let stt = ChunkingStt {
        calls: calls.clone(),
    };
    let settings = Settings {
        mode: Mode::Open,
        endpoint_ms: 400,
        partial_ms: 0,
        max_utterance_secs: 120,
        retain_audio: true,
        ..Settings::default()
    };
    let mut session = Session::with_vad(stt, Synth::default(), Detector, settings);
    // 14 seconds of speech (> 10 s chunk limit) followed by 500 ms silence.
    session.push_audio(&vec![500i16; 14 * 16_000]);
    session.push_audio(&vec![0i16; 8_000]);
    let all = events(&mut session);
    assert!(
        !all.iter().any(|e| matches!(e, ServerEvent::Partial { .. })),
        "partial_ms = 0 must skip speculative partials"
    );
    assert_eq!(calls.borrow().len(), 2, "expected 2 chunked STT calls");
    let final_t = all
        .iter()
        .find_map(|e| match e {
            ServerEvent::Final { transcript, .. } => Some(transcript),
            _ => None,
        })
        .expect("final transcript");
    assert_eq!(final_t.text, "first chunk idea second chunk detail");
    // Second chunk word timestamps must be offset by the first chunk's length (10 s).
    assert!(
        final_t.words[3].start >= 9.9,
        "expected second chunk timestamp >= 9.9s, got {:?}",
        final_t.words
    );
    let (turn, audio) = session.take_last_audio().expect("retained PCM audio");
    assert_eq!(turn, 1);
    assert!(audio.len() >= 14 * 16_000);
    assert!(session.take_last_audio().is_none());
}

#[test]
fn quiet_far_field_wake_clears_stale_loud_desk_speaker_level() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let phrase = Rc::new(RefCell::new("Hey Jimmy loud desk command"));
    let mut session = Session::with_vad(
        PhaseStt(phrase.clone()),
        Synth::default(),
        Detector,
        Settings::default(),
    );
    // 1. Loud close-mic wake at desk (RMS = 3000) sets speaker_level = 3000.
    let desk: Vec<i16> = (0..16_000 * 12 / 10)
        .map(|i| if i % 2 == 0 { 3000 } else { -3000 })
        .collect();
    session.push_audio(&desk);
    session.push_audio(&quiet(800));
    events(&mut session);

    // 2. Later, user calls "Hey Jimmy" quietly from bed across the room (RMS = 150).
    *phrase.borrow_mut() = "Hey Jimmy";
    let bed: Vec<i16> = (0..16_000)
        .map(|i| if i % 2 == 0 { 150 } else { -150 })
        .collect();
    session.push_audio(&bed);
    session.push_audio(&quiet(800));
    // Drain wake reply ("What's up?") so follow-up window opens.
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    let wake_events = events(&mut session);
    assert!(
        wake_events
            .iter()
            .any(|e| matches!(e, ServerEvent::SpeakEnd { reason: EndReason::Done, .. })),
        "bare far-field wake must trigger wake reply and follow-up window: {wake_events:?}"
    );

    // 3. Follow-up from bed at the same quiet level (RMS = 150) must NOT be blocked by stale 3000 desk level.
    *phrase.borrow_mut() = "quiet bed command";
    session.push_audio(&bed);
    session.push_audio(&quiet(800));
    let all = events(&mut session);
    assert!(
        all.iter().any(|e| matches!(e, ServerEvent::Final { transcript, .. } if transcript.text == "quiet bed command")),
        "quiet far-field follow-up must succeed after loud desk turn: {all:?}"
    );
}

#[test]
fn followup_works_immediately_after_reply_heard_by_microphone_in_plaud_mode() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let phrase = Rc::new(RefCell::new("Hey Jimmy"));
    let settings = Settings {
        endpoint_ms: 2_200,
        followup_ms: 12_000,
        partial_ms: 0,
        wake_pass_ms: 800,
        ..Settings::default()
    };
    let mut session = Session::with_vad(PhaseStt(phrase.clone()), Synth::default(), Detector, settings);

    let voice = |ms: usize| -> Vec<i16> {
        (0..ms * 16)
            .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
            .collect()
    };
    let speaker_echo = |ms: usize| -> Vec<i16> {
        (0..ms * 16)
            .map(|i| if i % 2 == 0 { 900 } else { -900 })
            .collect()
    };

    // 1. Bare "Hey Jimmy" gets a snappy ~800 ms wake reply even with Plaud's 2.2 s endpoint_ms.
    session.push_audio(&voice(800));
    session.push_audio(&quiet(900));
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    // Microphone hears Jimmy saying "What's up?" while TTS is playing.
    *phrase.borrow_mut() = "what's up";
    session.push_audio(&speaker_echo(600));
    // Finish speaking "What's up?" -> follow-up window opens and clears speaker echo.
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    assert!(
        events(&mut session)
            .iter()
            .any(|e| matches!(e, ServerEvent::SpeakEnd { reason: EndReason::Done, .. }))
    );

    // 2. User immediately asks a question with 0 ms gap (no "Hey Jimmy" needed!).
    *phrase.borrow_mut() = "what is going on with Oathproof";
    session.push_audio(&voice(1_200));
    session.push_audio(&quiet(2_300));
    let turn1 = events(&mut session);
    assert!(
        turn1.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "what is going on with Oathproof"
        )),
        "immediate question after wake reply must not be swallowed by speaker echo: {turn1:?}"
    );

    // 3. Jimmy speaks a long reply; mic hears 3 seconds of it (triggering failed wake passes + wait_silence).
    *phrase.borrow_mut() = "Oathproof session four finished the patch";
    session.push_event(ClientEvent::SpeakAppend {
        text: "Oathproof session four finished the patch.".into(),
        turn: None,
    });
    session.push_event(ClientEvent::SpeakFlush { turn: None });
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    session.push_audio(&speaker_echo(3_000));
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);

    // 4. User immediately speaks a follow-up without saying "Hey Jimmy".
    *phrase.borrow_mut() = "tell them to run the tests too";
    session.push_audio(&voice(1_000));
    session.push_audio(&quiet(2_300));
    let turn2 = events(&mut session);
    assert!(
        turn2.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "tell them to run the tests too"
        )),
        "follow-up after spoken reply must not be swallowed by wait_silence/echo: {turn2:?}"
    );
}

#[test]
fn empty_noise_in_followup_window_does_not_kill_window() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let phrase = Rc::new(RefCell::new(""));
    let settings = Settings {
        endpoint_ms: 500,
        followup_ms: 10_000,
        ..Settings::default()
    };
    let mut session = Session::with_vad(PhaseStt(phrase.clone()), Synth::default(), Detector, settings);

    // Jimmy finishes speaking -> 10 s follow-up window opens.
    session.push_event(ClientEvent::SpeakAppend {
        text: "All tests passed.".into(),
        turn: None,
    });
    session.push_event(ClientEvent::SpeakFlush { turn: None });
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);

    // A brief echo/click triggers VAD and transcribes empty "".
    let noise: Vec<i16> = (0..3_200).map(|i| if i % 2 == 0 { 1_000 } else { -1_000 }).collect();
    session.push_audio(&noise);
    session.push_audio(&quiet(600));
    events(&mut session);

    // 1 second later, the user speaks their actual follow-up — window must still be open!
    session.push_audio(&quiet(1_000));
    *phrase.borrow_mut() = "nice push it to github";
    let voice: Vec<i16> = (0..12_800).map(|i| if i % 2 == 0 { 1_500 } else { -1_500 }).collect();
    session.push_audio(&voice);
    session.push_audio(&quiet(600));
    let all = events(&mut session);
    assert!(
        all.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "nice push it to github"
        )),
        "empty noise must not kill the follow-up window: {all:?}"
    );
}

#[test]
fn bare_wake_during_followup_uses_fast_canned_reply_without_final() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let phrase = Rc::new(RefCell::new("Hey Jimmy."));
    let synth = Synth::default();
    let calls = synth.0.clone();
    let settings = Settings {
        endpoint_ms: 2_200,
        followup_ms: 12_000,
        partial_ms: 0,
        ..Settings::default()
    };
    let mut session = Session::with_vad(PhaseStt(phrase.clone()), synth, Detector, settings);

    // Proactive Plexa update finishes speaking -> 12 s follow-up window opens.
    session.push_event(ClientEvent::SpeakAppend {
        text: "Plexa session finished.".into(),
        turn: None,
    });
    session.push_event(ClientEvent::SpeakFlush { turn: None });
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);

    // User says bare "Hey Jimmy." during the open follow-up window and pauses 900 ms
    // (well below Plaud's 2.2 s endpoint_ms).
    let voice: Vec<i16> = (0..12_800)
        .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
        .collect();
    session.push_audio(&voice);
    session.push_audio(&quiet(900));

    // Must immediately queue canned wake reply ("What's up?") with NO ServerEvent::Final!
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    let all = events(&mut session);
    assert_eq!(calls.borrow().last().map(String::as_str), Some("What's up?"));
    assert!(
        all.iter().any(|e| matches!(e, ServerEvent::Wake { .. })),
        "expected Wake event for bare wake in follow-up: {all:?}"
    );
    assert!(
        !all.iter().any(|e| matches!(e, ServerEvent::Final { .. })),
        "bare wake in follow-up must not emit Final to LLM: {all:?}"
    );
    assert!(
        all.iter()
            .any(|e| matches!(e, ServerEvent::SpeakEnd { reason: EndReason::Done, .. })),
        "canned wake reply should re-open follow-up window: {all:?}"
    );

    // Follow-up command prefixed with "Hey Jimmy" strips the wake prefix cleanly.
    *phrase.borrow_mut() = "Hey Jimmy check Oathproof";
    session.push_audio(&voice);
    session.push_audio(&quiet(2_300));
    let cmd_events = events(&mut session);
    assert!(
        cmd_events.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "check Oathproof"
        )),
        "expected stripped command text in follow-up: {cmd_events:?}"
    );
}

#[test]
fn completed_unflushed_filler_keeps_turn_open_for_delayed_tool_reply() {
    let synth = Synth::default();
    let calls = synth.0.clone();
    let mut session =
        Session::with_vad(Recognizer::default(), synth, Detector, Settings::default());
    session.push_event(ClientEvent::ListenStart);
    session.push_event(ClientEvent::ListenStop);
    let turn = session.turn();
    events(&mut session);

    // Tool starts after 1.2s: speak filler with trailing space and NO SpeakFlush.
    session.push_event(ClientEvent::SpeakAppend {
        text: "One sec. ".into(),
        turn: Some(turn),
    });
    // Filler finishes completely before the tool returns.
    let mut played_filler = false;
    for _ in 0..16 {
        if session.pull_audio(&mut [0; 480]) > 0 {
            played_filler = true;
        }
    }
    assert!(played_filler, "filler sentence should play immediately without flush");
    let mid_events = events(&mut session);
    assert!(
        !mid_events
            .iter()
            .any(|e| matches!(e, ServerEvent::SpeakEnd { reason: EndReason::Done, .. })),
        "unflushed filler must not end the turn or open follow-up prematurely: {mid_events:?}"
    );

    // Seconds later, tool finishes and the real reply streams on the same turn.
    session.push_event(ClientEvent::SpeakStop { turn: Some(turn) });
    session.push_event(ClientEvent::SpeakAppend {
        text: "Both Oathproof sessions are done.".into(),
        turn: Some(turn),
    });
    session.push_event(ClientEvent::SpeakFlush { turn: Some(turn) });

    let mut played_reply = false;
    for _ in 0..16 {
        if session.pull_audio(&mut [0; 480]) > 0 {
            played_reply = true;
        }
    }
    assert!(played_reply, "delayed tool reply must play after filler finishes");
    assert_eq!(
        &*calls.borrow(),
        &["One sec.", "Both Oathproof sessions are done."]
    );
    let end_events = events(&mut session);
    assert!(
        end_events.iter().any(|e| matches!(
            e,
            ServerEvent::SpeakEnd { turn: id, reason: EndReason::Done } if *id == turn
        )),
        "flushed real reply should end the turn cleanly: {end_events:?}"
    );
}

#[test]
fn self_echo_during_tts_and_post_speak_guard_never_pollute_followup() {
    struct EchoStt(Rc<RefCell<&'static str>>);
    impl Stt for EchoStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let phrase = Rc::new(RefCell::new("Jimmy finished the build"));
    let settings = Settings {
        endpoint_ms: 800,
        followup_ms: 10_000,
        post_speak_guard_ms: 450,
        ..Settings::default()
    };
    let mut session = Session::with_vad(EchoStt(phrase.clone()), Synth::default(), Detector, settings);

    // Jimmy finishes speaking -> 450 ms Bluetooth tail echo guard + 10 s follow-up open.
    session.push_event(ClientEvent::SpeakAppend {
        text: "Jimmy finished the build.".into(),
        turn: None,
    });
    session.push_event(ClientEvent::SpeakFlush { turn: None });
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);

    // 400 ms of loud Bluetooth speaker tail immediately after SpeakEnd must be ignored.
    let echo: Vec<i16> = (0..400 * 16)
        .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
        .collect();
    session.push_audio(&echo);
    session.push_audio(&quiet(100));
    assert!(
        events(&mut session).is_empty(),
        "post-speak echo tail must not open a follow-up turn"
    );

    // Real user speech after the 450 ms guard still opens the follow-up cleanly!
    *phrase.borrow_mut() = "nice push it";
    let voice: Vec<i16> = (0..12_800)
        .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
        .collect();
    session.push_audio(&voice);
    session.push_audio(&quiet(900));
    let all = events(&mut session);
    assert!(
        all.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "nice push it"
        )),
        "user follow-up after echo guard must still succeed: {all:?}"
    );
}

#[test]
fn spoken_stop_word_finalizes_early_and_strips_trailing_word() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let phrase = Rc::new(RefCell::new("Hey Jimmy tell session five to build it"));
    let settings = Settings {
        endpoint_ms: 4_000,
        partial_ms: 0,
        stop_words: vec!["over".into()],
        ..Settings::default()
    };
    let mut session = Session::with_vad(PhaseStt(phrase.clone()), Synth::default(), Detector, settings);

    let voice = |ms: usize| -> Vec<i16> {
        (0..ms * 16)
            .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
            .collect()
    };

    // Mid-thought pause of 1.5 s WITHOUT saying "over" must NOT cut the user off.
    session.push_audio(&voice(1_000));
    session.push_audio(&quiet(1_500));
    let mid = events(&mut session);
    assert!(
        !mid.iter().any(|e| matches!(e, ServerEvent::Final { .. })),
        "1.5 s pause without stop word must keep turn open: {mid:?}"
    );

    // User finishes by saying "over" and pauses only 800 ms (well under 4.0 s):
    // must finalize immediately with "over" stripped!
    *phrase.borrow_mut() = "Hey Jimmy tell session five to build it over.";
    session.push_audio(&voice(600));
    session.push_audio(&quiet(800));
    let done = events(&mut session);
    assert!(
        done.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "tell session five to build it"
        )),
        "trailing stop word 'over' should finalize immediately and be stripped: {done:?}"
    );
}

#[test]
fn custom_assistant_name_repeat_wakes_and_finalizes_quickly() {
    struct StaticStt(&'static str);
    impl Stt for StaticStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(self.0))
        }
    }
    let settings = Settings {
        wake: "hey anna".into(),
        endpoint_ms: 4_000,
        partial_ms: 0,
        stop_words: Vec::new(),
        ..Settings::default()
    };
    let mut session = Session::with_vad(StaticStt("Anna, repeat."), Synth::default(), Detector, settings);

    let voice: Vec<i16> = (0..1_000 * 16)
        .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
        .collect();
    session.push_audio(&voice);
    // Only 800 ms pause (well under 4.0 s endpoint) must wake on "Anna repeat" and finalize quickly.
    session.push_audio(&quiet(800));
    let all = events(&mut session);
    assert!(
        all.iter()
            .any(|e| matches!(e, ServerEvent::Wake { phrase, .. } if phrase == "anna")),
        "expected 'Anna repeat' to wake using custom assistant name: {all:?}"
    );
    assert!(
        all.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "repeat."
        )),
        "expected quick Final('repeat.') without waiting 4s endpoint: {all:?}"
    );
}

#[test]
fn aec_barge_in_interrupts_speech_on_user_words_but_rejects_self_echo() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let heard = Rc::new(RefCell::new("finished upgrading the weapon"));
    let settings = Settings {
        mode: Mode::Wake,
        endpoint_ms: 800,
        partial_ms: 0,
        echo_cancelled: true,
        ..Settings::default()
    };
    let mut session = Session::with_vad(PhaseStt(heard.clone()), Synth::default(), Detector, settings);

    // Start speaking a proactive update (streaming enough audio so TTS stays speaking).
    session.push_event(ClientEvent::SpeakAppend {
        text: "Oathproof session eighty two finished upgrading the weapon visualizer.".into(),
        turn: None,
    });
    session.push_event(ClientEvent::SpeakFlush { turn: None });
    // Pull 1 frame so TTS enters `speaking = true` without finishing the whole clip.
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    let start_ev = events(&mut session);
    assert!(
        start_ev.iter().any(|e| matches!(e, ServerEvent::SpeakStart { .. })),
        "expected SpeakStart: {start_ev:?}"
    );

    let voice = |ms: usize| -> Vec<i16> {
        (0..ms * 16)
            .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
            .collect()
    };

    // 1. Residual echo matching Jimmy's own spoken text must NOT interrupt TTS!
    session.push_audio(&voice(500));
    session.push_audio(&quiet(600));
    let echo_ev = events(&mut session);
    assert!(
        !echo_ev
            .iter()
            .any(|e| matches!(e, ServerEvent::SpeakEnd { reason: EndReason::Cancelled, .. })),
        "self-echo matching current spoken text must NOT barge in: {echo_ev:?}"
    );

    // 2. Genuine user interruption ("Hold on, check session five") with no "Hey Jimmy"
    //    MUST immediately cancel TTS, keep the user's words, and emit Final!
    *heard.borrow_mut() = "Hold on check session five";
    session.push_audio(&voice(500));
    let barge_ev = events(&mut session);
    assert!(
        barge_ev.iter().any(|e| matches!(
            e,
            ServerEvent::SpeakEnd {
                reason: EndReason::Cancelled,
                ..
            }
        )),
        "user barge-in words must immediately stop TTS: {barge_ev:?}"
    );
    assert!(
        barge_ev
            .iter()
            .any(|e| matches!(e, ServerEvent::SpeechStart { .. })),
        "barge-in must open a speech turn: {barge_ev:?}"
    );

    session.push_audio(&quiet(900));
    let final_ev = events(&mut session);
    assert!(
        final_ev.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "Hold on check session five"
        )),
        "user's barge-in words must be preserved in Final: {final_ev:?}"
    );
}

#[test]
fn silent_post_ack_thinking_gap_and_thank_you_never_trigger_false_barge_in() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let heard = Rc::new(RefCell::new("Thank you"));
    let settings = Settings {
        mode: Mode::Wake,
        endpoint_ms: 800,
        partial_ms: 0,
        echo_cancelled: true,
        ..Settings::default()
    };
    let mut session = Session::with_vad(PhaseStt(heard.clone()), Synth::default(), Detector, settings);

    let voice = |ms: usize| -> Vec<i16> {
        (0..ms * 16)
            .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
            .collect()
    };

    // 1. Even during active TTS, saying "Thank you" must NOT cancel TTS!
    session.push_event(ClientEvent::SpeakAppend {
        text: "Oathproof session eighty finished the weapon matrix.".into(),
        turn: None,
    });
    session.push_event(ClientEvent::SpeakFlush { turn: None });
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    events(&mut session);
    session.push_audio(&voice(500));
    session.push_audio(&quiet(600));
    let ev = events(&mut session);
    assert!(
        !ev.iter()
            .any(|e| matches!(e, ServerEvent::SpeakEnd { reason: EndReason::Cancelled, .. })),
        "\"Thank you\" must not trigger barge-in cancel: {ev:?}"
    );
    // Drain remaining speech cleanly.
    for _ in 0..32 {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);

    // 2. After an unflushed 1-word ack ("On it. ") finishes playing out, the
    //    speaker is silent while the LLM is thinking. Background speech (even 4
    //    words from TV!) must NOT trigger barge-in and kill the open turn!
    session.push_event(ClientEvent::SpeakAppend {
        text: "On it. ".into(),
        turn: None,
    });
    for _ in 0..16 {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);
    let turn_before = session.turn();
    *heard.borrow_mut() = "Light Yagami writes another name";
    session.push_audio(&voice(600));
    session.push_audio(&quiet(900));
    let gap_ev = events(&mut session);
    assert_eq!(
        session.turn(),
        turn_before,
        "silent post-ack thinking gap must not cancel open turn on TV speech: {gap_ev:?}"
    );
    assert!(
        !gap_ev
            .iter()
            .any(|e| matches!(e, ServerEvent::SpeakEnd { reason: EndReason::Cancelled, .. })),
        "silent post-ack thinking gap must not emit SpeakEnd(Cancelled): {gap_ev:?}"
    );
}

#[test]
fn barge_in_works_after_synthesis_finished_ahead_of_playback_ring_buffer() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let heard = Rc::new(RefCell::new("Stop hold on check session eighty four"));
    let settings = Settings {
        mode: Mode::Wake,
        endpoint_ms: 800,
        partial_ms: 0,
        echo_cancelled: true,
        ..Settings::default()
    };
    let mut session =
        Session::with_vad(PhaseStt(heard.clone()), Synth::default(), Detector, settings);

    // Simulate `local.rs` pulling all synthesized PCM ahead into the hardware
    // Playback ring buffer on a flushed reply (stream=None, output empty, speak
    // empty, flush=true, speaking=true while audio is still playing out loud).
    speak(&mut session, "Queued that for Jimmy session eighty.", None);
    while session.speech_ready() {
        session.pull_audio(&mut [0; 480]);
    }
    assert!(session.is_speaking());
    events(&mut session);

    let voice: Vec<i16> = (0..6_400)
        .map(|i| if i % 2 == 0 { 2_500 } else { -2_500 })
        .collect();
    session.push_audio(&voice);
    let barge = events(&mut session);
    assert!(
        barge.iter().any(|e| matches!(
            e,
            ServerEvent::SpeakEnd {
                reason: EndReason::Cancelled,
                ..
            }
        )),
        "barge-in must still cancel TTS after synthesis ran ahead of Playback: {barge:?}"
    );
    session.push_audio(&quiet(900));
    let fin = events(&mut session);
    assert!(
        fin.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. }
                if transcript.text == "Stop hold on check session eighty four"
        )),
        "opening words must not be clipped on barge-in: {fin:?}"
    );
}

#[test]
fn followup_mentioning_hey_jimmy_mid_sentence_does_not_chop_prior_words() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let heard = Rc::new(RefCell::new(
        "Okay I just had to say hey Jimmy like five times so fix that",
    ));
    let settings = Settings {
        mode: Mode::Wake,
        endpoint_ms: 600,
        followup_ms: 12_000,
        partial_ms: 0,
        echo_cancelled: true,
        ..Settings::default()
    };
    let mut session =
        Session::with_vad(PhaseStt(heard.clone()), Synth::default(), Detector, settings);

    // Finish a reply so the 12 s follow-up window opens.
    speak(&mut session, "Done.", None);
    for _ in 0..24 {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);

    let voice: Vec<i16> = (0..16_000)
        .map(|i| if i % 2 == 0 { 2_000 } else { -2_000 })
        .collect();
    session.push_audio(&voice);
    session.push_audio(&quiet(700));
    let all = events(&mut session);
    assert!(
        all.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. }
                if transcript.text == "Okay I just had to say hey Jimmy like five times so fix that"
        )),
        "mid-sentence mention of 'hey Jimmy' must never chop earlier words: {all:?}"
    );
}

#[test]
fn wake_phrase_escapes_loud_continuous_tv_and_matches_phonetic_aliases() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let heard = Rc::new(RefCell::new("light writes another name in the notebook"));
    let settings = Settings {
        mode: Mode::Wake,
        endpoint_ms: 600,
        partial_ms: 0,
        wake_pass_ms: 400,
        ..Settings::default()
    };
    let mut session =
        Session::with_vad(PhaseStt(heard.clone()), Synth::default(), Detector, settings);

    // 4 seconds of loud continuous TV audio (~RMS 10,000, where old `level * 3.2`
    // exceeded i16::MAX and permanently trapped WaitSilence).
    let loud_tv: Vec<i16> = (0..16_000 * 4)
        .map(|i| if i % 2 == 0 { 10_000 } else { -10_000 })
        .collect();
    session.push_audio(&loud_tv);
    events(&mut session);

    // User says a phonetic variant ("Hi gimme check session eighty four") over the
    // continuous audio with NO silent gap beforehand -> must wake on first try!
    *heard.borrow_mut() = "Hi gimme check session eighty four";
    let user: Vec<i16> = (0..16_000 * 2)
        .map(|i| if i % 2 == 0 { 11_000 } else { -11_000 })
        .collect();
    session.push_audio(&user);
    session.push_audio(&quiet(700));
    let all = events(&mut session);
    assert!(
        all.iter().any(|e| matches!(e, ServerEvent::Wake { .. })),
        "wake phrase must break through continuous loud TV without 5 retries: {all:?}"
    );
    assert!(
        all.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. }
                if transcript.text == "check session eighty four"
        )),
        "command after phonetic wake alias must be delivered cleanly: {all:?}"
    );
}

#[test]
fn barge_in_survives_continuous_room_audio_during_long_tts_via_rolling_window() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let heard = Rc::new(RefCell::new("oathproof session eighty finished"));
    let settings = Settings {
        mode: Mode::Wake,
        endpoint_ms: 700,
        partial_ms: 0,
        echo_cancelled: true,
        ..Settings::default()
    };
    let mut session =
        Session::with_vad(PhaseStt(heard.clone()), Synth::default(), Detector, settings);

    speak(
        &mut session,
        "Oathproof session eighty finished upgrading the pipeline.",
        None,
    );
    while session.speech_ready() {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);

    // 4 seconds of continuous residual echo / room audio (> 2.4 s old cutoff)
    // while Jimmy is talking — rolling window must NEVER go deaf in WaitSilence!
    let room: Vec<i16> = (0..16_000 * 4)
        .map(|i| if i % 2 == 0 { 1_500 } else { -1_500 })
        .collect();
    session.push_audio(&room);
    let mid_ev = events(&mut session);
    assert!(
        !mid_ev.iter().any(|e| matches!(
            e,
            ServerEvent::SpeakEnd {
                reason: EndReason::Cancelled,
                ..
            }
        )),
        "echo matching spoken text must not cancel TTS: {mid_ev:?}"
    );

    // Now at second 4.0 Ryan says "Hold on tell session eighty four" -> MUST stop immediately!
    *heard.borrow_mut() = "Hold on tell session eighty four";
    let user: Vec<i16> = (0..8_000)
        .map(|i| if i % 2 == 0 { 3_000 } else { -3_000 })
        .collect();
    session.push_audio(&user);
    let barge = events(&mut session);
    assert!(
        barge.iter().any(|e| matches!(
            e,
            ServerEvent::SpeakEnd {
                reason: EndReason::Cancelled,
                ..
            }
        )),
        "rolling window must still allow barge-in after 4s of room audio: {barge:?}"
    );
    session.push_audio(&quiet(800));
    let fin = events(&mut session);
    assert!(
        fin.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. }
                if transcript.text == "Hold on tell session eighty four"
        )),
        "barge-in transcript must stay intact: {fin:?}"
    );
}

#[test]
fn streaming_agc_levels_loud_close_mic_and_quiet_across_room_speech() {
    struct InspectingStt {
        phrase: Rc<RefCell<&'static str>>,
        seen_rms: Rc<RefCell<Vec<f32>>>,
    }
    impl Stt for InspectingStt {
        fn transcribe(&mut self, audio: &[i16], _: &Recognition) -> Result<Transcript, String> {
            let rms = if audio.is_empty() {
                0.0
            } else {
                let energy: f64 = audio.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
                (energy / audio.len() as f64).sqrt() as f32
            };
            self.seen_rms.borrow_mut().push(rms);
            Ok(transcript(*self.phrase.borrow()))
        }
    }

    let phrase = Rc::new(RefCell::new("Hey Jimmy check session eighty"));
    let seen_rms = Rc::new(RefCell::new(Vec::new()));
    let settings = Settings {
        mode: Mode::Wake,
        endpoint_ms: 600,
        followup_ms: 12_000,
        partial_ms: 0,
        ..Settings::default()
    };
    let mut session = Session::with_vad(
        InspectingStt {
            phrase: phrase.clone(),
            seen_rms: seen_rms.clone(),
        },
        Synth::default(),
        Detector,
        settings,
    );

    // 1. Very loud close-mic speech (RMS ~22,000, right in front of Yeti Nano).
    let loud_desk: Vec<i16> = (0..16_000 * 15 / 10)
        .map(|i| if i % 2 == 0 { 22_000 } else { -22_000 })
        .collect();
    session.push_audio(&loud_desk);
    session.push_audio(&quiet(700));
    let ev1 = events(&mut session);
    assert!(
        ev1.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "check session eighty"
        )),
        "loud close-mic wake must succeed: {ev1:?}"
    );
    let desk_stt_rms = *seen_rms.borrow().last().unwrap();
    assert!(
        desk_stt_rms < 10_000.0,
        "AGC must tame loud close-mic RMS (~22,000) well below saturation, got {desk_stt_rms:.0}"
    );

    // Jimmy finishes speaking -> follow-up window opens + brief silence while
    // Ryan moves back from the desk to bed.
    speak(&mut session, "Session eighty is done.", None);
    for _ in 0..24 {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);
    session.push_audio(&quiet(2_500));

    // 2. Quiet across-the-room speech (RMS 320 — 37 dB quieter than close-mic!).
    *phrase.borrow_mut() = "Hey Jimmy tell session eighty four to run the test";
    let quiet_bed: Vec<i16> = (0..16_000 * 15 / 10)
        .map(|i| if i % 2 == 0 { 320 } else { -320 })
        .collect();
    session.push_audio(&quiet_bed);
    session.push_audio(&quiet(700));
    let ev2 = events(&mut session);
    assert!(
        ev2.iter().any(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. }
                if transcript.text == "tell session eighty four to run the test"
        )),
        "quiet across-the-room speech must work cleanly right after loud desk speech: {ev2:?}"
    );
    let bed_stt_rms = *seen_rms.borrow().last().unwrap();
    assert!(
        bed_stt_rms > 1_200.0,
        "AGC must boost quiet across-the-room voice (~320 RMS) into strong STT range, got {bed_stt_rms:.0}"
    );
}

#[test]
fn short_backchannels_and_one_word_replies_queue_without_cutting_off_tts() {
    struct PhaseStt(Rc<RefCell<&'static str>>);
    impl Stt for PhaseStt {
        fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
            Ok(transcript(*self.0.borrow()))
        }
    }
    let heard = Rc::new(RefCell::new("Huh that's cool"));
    let settings = Settings {
        mode: Mode::Wake,
        endpoint_ms: 2_200,
        partial_ms: 0,
        echo_cancelled: true,
        ..Settings::default()
    };
    let mut session =
        Session::with_vad(PhaseStt(heard.clone()), Synth::default(), Detector, settings);

    speak(
        &mut session,
        "Oathproof session eighty two finished building three experiments.",
        None,
    );
    while session.speech_ready() {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);

    // 1. User says "Huh that's cool" during TTS -> MUST NOT cancel TTS, and
    //    queues cleanly for delivery right after TTS finishes!
    let voice: Vec<i16> = (0..8_000)
        .map(|i| if i % 2 == 0 { 2_500 } else { -2_500 })
        .collect();
    session.push_audio(&voice);
    session.push_audio(&quiet(1_100));
    let during = events(&mut session);
    assert!(
        !during.iter().any(|e| matches!(
            e,
            ServerEvent::SpeakEnd {
                reason: EndReason::Cancelled,
                ..
            }
        )),
        "short backchannel 'Huh that's cool' must NOT cut off TTS: {during:?}"
    );
    assert!(session.is_speaking());

    // 2. Finish TTS playback -> SpeakEnd(Done) fires AND queued short utterance
    //    is delivered right after so the operator can still see/act on it!
    for _ in 0..8 {
        session.pull_audio(&mut [0; 480]);
    }
    let after = events(&mut session);
    let done_pos = after
        .iter()
        .position(|e| matches!(e, ServerEvent::SpeakEnd { reason: EndReason::Done, .. }))
        .expect("expected SpeakEnd(Done)");
    let final_pos = after
        .iter()
        .position(|e| matches!(
            e,
            ServerEvent::Final { transcript, .. } if transcript.text == "Huh that's cool"
        ))
        .expect("queued short utterance must be delivered after SpeakEnd(Done)");
    assert!(done_pos < final_pos);

    // 3. Now start another TTS reply and say >= 3 real words ("By the way can you check") ->
    //    MUST immediately interrupt TTS and keep all words!
    speak(
        &mut session,
        "Oathproof session eighty four finished benchmarking the pipeline.",
        None,
    );
    while session.speech_ready() {
        session.pull_audio(&mut [0; 480]);
    }
    events(&mut session);
    *heard.borrow_mut() = "By the way can you check";
    session.push_audio(&voice);
    let barge = events(&mut session);
    assert!(
        barge.iter().any(|e| matches!(
            e,
            ServerEvent::SpeakEnd {
                reason: EndReason::Cancelled,
                ..
            }
        )),
        "3+ real non-backchannel words must interrupt TTS: {barge:?}"
    );
}
