//! Who gets Jimmy's attention, and when.
//!
//! The audio in these tests spells its words: each word is 300 ms of one sample
//! value. The recognizer reads them back with real timing, so a session that
//! clips, drops or repeats sound changes the words that come out.
use jimmy_core::{
    AudioStep, AudioStream, Note, Recognition, Session, Settings, Speaker, Speech, Stt, Tts,
    TurnSource, Vad, VoiceMatch,
};
use jimmy_proto::{ClientEvent, EndReason, ServerEvent, Transcript, Word};

/// Words from here on are in another voice.
const OTHERS: i16 = 128;

struct Dictionary(Vec<&'static str>);

impl Dictionary {
    fn new() -> Self {
        Self(vec![""])
    }

    /// 300 ms of audio per word.
    fn say(&mut self, text: &'static str) -> Vec<i16> {
        self.voice(text, 0)
    }

    /// The same words from a television, another person, or Jimmy itself.
    fn other(&mut self, text: &'static str) -> Vec<i16> {
        self.voice(text, OTHERS)
    }

    fn voice(&mut self, text: &'static str, voice: i16) -> Vec<i16> {
        text.split_whitespace()
            .flat_map(|word| {
                let index = self.0.iter().position(|known| *known == word);
                let index = index.unwrap_or_else(|| {
                    self.0.push(word);
                    self.0.len() - 1
                });
                [voice + index as i16; 4_800]
            })
            .collect()
    }

    fn session(self, settings: Settings) -> Session<Reader, Voice, Sound> {
        let mut session = Session::with_vad(Reader(self.0), Voice, Sound, settings);
        session.push_audio(&quiet(300));
        events(&mut session);
        session
    }
}

struct Reader(Vec<&'static str>);

impl Stt for Reader {
    fn transcribe(&mut self, audio: &[i16], _: &Recognition) -> Result<Transcript, String> {
        let mut words: Vec<Word> = Vec::new();
        let mut run = (0, 0);
        for (index, sample) in audio.iter().copied().chain([0]).enumerate() {
            if sample == run.0 {
                continue;
            }
            let (value, start) = run;
            // A sliver of a word is not recognizable.
            if value > 0 && index - start >= 1_600 {
                words.push(Word {
                    text: self.0[(value % OTHERS) as usize].into(),
                    start: start as f32 / 16_000.0,
                    end: index as f32 / 16_000.0,
                    probability: 0.95,
                });
            }
            run = (sample, index);
        }
        Ok(Transcript {
            text: text(&words),
            language: "en".into(),
            words,
        })
    }
}

fn text(words: &[Word]) -> String {
    let words: Vec<_> = words.iter().map(|word| word.text.as_str()).collect();
    words.join(" ")
}

struct Sound;

impl Vad for Sound {
    fn speech(&mut self, frame: &[i16]) -> bool {
        frame.iter().any(|&sample| sample != 0)
    }
}

/// Speaks 20 ms at a time for as long as the test keeps pulling.
struct Voice;
struct Frames(usize);

impl AudioStream for Frames {
    fn next_frame(&mut self) -> Result<AudioStep, String> {
        if self.0 == 0 {
            return Ok(AudioStep::Done);
        }
        self.0 -= 1;
        Ok(AudioStep::Frame(vec![12; 480]))
    }
}

impl Tts for Voice {
    fn start(&mut self, _: &str, _: &Speech) -> Result<Box<dyn AudioStream>, String> {
        Ok(Box::new(Frames(10)))
    }
}

/// Knows the user by the sample range the test speaks in.
struct Knows;

impl VoiceMatch for Knows {
    fn identify(&mut self, audio: &[i16]) -> Speaker {
        let user = audio.iter().filter(|&&s| s > 0 && s < OTHERS).count();
        let other = audio.iter().filter(|&&s| s >= OTHERS).count();
        if user + other < 12_800 {
            Speaker::Unsure
        } else if user * 2 >= other {
            Speaker::User(0.6)
        } else {
            Speaker::Other(0.0)
        }
    }
}

fn hands_free() -> Settings {
    Settings {
        endpoint_ms: 1_000,
        followup_ms: 8_000,
        partial_ms: 0,
        wake_pass_ms: 250,
        max_utterance_secs: 300,
        echo_cancelled: true,
        ..Settings::default()
    }
}

type Test = Session<Reader, Voice, Sound>;

fn quiet(ms: usize) -> Vec<i16> {
    vec![0; ms * 16]
}

fn events(session: &mut Session<impl Stt, Voice, Sound>) -> Vec<ServerEvent> {
    std::iter::from_fn(|| session.poll()).collect()
}

fn notes(session: &mut Session<impl Stt, Voice, Sound>) -> Vec<Note> {
    std::iter::from_fn(|| session.take_note()).collect()
}

/// Starts a reply and leaves it playing.
fn reply(session: &mut Session<impl Stt, Voice, Sound>, text: &str) {
    let turn = None;
    session.push_event(ClientEvent::SpeakAppend {
        text: text.into(),
        turn,
    });
    session.push_event(ClientEvent::SpeakFlush { turn });
    begin(session);
}

fn announce(session: &mut Test, text: &str) {
    session.push_event(ClientEvent::Announce { text: text.into() });
}

fn begin(session: &mut Session<impl Stt, Voice, Sound>) {
    assert!(session.pull_audio(&mut [0; 480]) > 0);
    assert!(session.is_speaking());
    events(session);
}

fn finish(session: &mut Test) -> Vec<ServerEvent> {
    while session.is_speaking() {
        session.pull_audio(&mut [0; 480]);
    }
    events(session)
}

fn finals(events: &[ServerEvent]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| match event {
            ServerEvent::Final { transcript, .. } => Some(transcript.text.as_str()),
            _ => None,
        })
        .collect()
}

fn ended(events: &[ServerEvent]) -> Option<EndReason> {
    events.iter().find_map(|event| match event {
        ServerEvent::SpeakEnd { reason, .. } => Some(*reason),
        _ => None,
    })
}

fn woke(events: &[ServerEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, ServerEvent::Wake { .. }))
}

const UPDATE: &str = "Plexa session 30 keeps crashing and wants your go-ahead to push.";

#[test]
fn the_name_alone_interrupts_and_the_command_follows_it() {
    let mut words = Dictionary::new();
    let command = words.say("um Jimmy, what's session five doing");
    let mut session = words.session(hands_free());
    reply(&mut session, UPDATE);

    session.push_audio(&command);
    let heard = events(&mut session);
    assert_eq!(ended(&heard), Some(EndReason::Cancelled), "{heard:?}");
    session.push_audio(&quiet(1_100));
    assert_eq!(
        finals(&events(&mut session)),
        ["what's session five doing"]
    );
    assert_eq!(session.take_turn_info().unwrap().source, TurnSource::Name);
    assert!(matches!(
        notes(&mut session)[..],
        [Note::Interrupted { by: "its name", .. }]
    ));
}

#[test]
fn a_word_to_get_attention_can_come_before_the_name() {
    for call in [
        "okay Jimmy, what's session five doing",
        "no no Jimmy, what's session five doing",
        "um well Jimmy, what's session five doing",
        // What the recognizer makes of a quick "hey".
        "and Jimmy, what's session five doing",
    ] {
        let mut words = Dictionary::new();
        let audio = words.say(call);
        let mut session = words.session(hands_free());
        reply(&mut session, UPDATE);
        session.push_audio(&audio);
        session.push_audio(&quiet(1_100));
        let heard = events(&mut session);
        assert_eq!(ended(&heard), Some(EndReason::Cancelled), "{call}");
        assert_eq!(finals(&heard), ["what's session five doing"], "{call}");
    }
}

#[test]
fn the_name_is_heard_after_jimmys_own_garbled_voice() {
    let mut words = Dictionary::new();
    // "wants your go-ahead", as a small speaker and the recognizer mangle it.
    let echo = words.say("once dour cohead");
    let call = words.say("Jimmy, what's session five doing");
    let mut session = words.session(hands_free());
    reply(&mut session, UPDATE);
    session.push_audio(&echo);
    session.push_audio(&quiet(700));
    session.push_audio(&call);
    session.push_audio(&quiet(1_100));
    let heard = events(&mut session);
    let notes = notes(&mut session);
    assert_eq!(ended(&heard), Some(EndReason::Cancelled), "{heard:?} {notes:?}");
    assert_eq!(finals(&heard), ["what's session five doing"]);
}

#[test]
fn a_name_clipped_by_echo_cancellation_counts_in_the_users_voice() {
    let interrupted = |user: bool, knows: bool| {
        let mut words = Dictionary::new();
        let call = "Amy, what's session five doing";
        let audio = if user { words.say(call) } else { words.other(call) };
        let mut session = words.session(hands_free());
        if knows {
            session.set_voice_match(Some(Box::new(Knows)));
        }
        reply(&mut session, UPDATE);
        session.push_audio(&audio);
        session.push_audio(&quiet(1_100));
        let heard = events(&mut session);
        if ended(&heard) == Some(EndReason::Cancelled) {
            assert_eq!(finals(&heard), ["what's session five doing"]);
        }
        ended(&heard).is_some()
    };
    assert!(interrupted(true, true));
    assert!(!interrupted(false, true), "a television may mention an Amy");
    assert!(!interrupted(true, false), "without a known voice it is a guess");
}

#[test]
fn everything_works_without_echo_cancellation_too() {
    let settings = || Settings {
        echo_cancelled: false,
        ..hands_free()
    };
    for (call, answered) in [("Jimmy, what's session five doing", true), ("stop talking", false)] {
        let mut words = Dictionary::new();
        let audio = words.say(call);
        let mut session = words.session(settings());
        reply(&mut session, UPDATE);
        session.push_audio(&audio);
        session.push_audio(&quiet(1_100));
        let heard = events(&mut session);
        assert_eq!(ended(&heard), Some(EndReason::Cancelled), "{call}");
        if answered {
            assert_eq!(finals(&heard), ["what's session five doing"]);
        }
    }
    // Jimmy explains how to call it, and the microphone hears that.
    let mut words = Dictionary::new();
    let echo = words.say("I'm Jimmy. Say hey Jimmy anytime.");
    let mut session = words.session(settings());
    reply(&mut session, "Hey, I'm Jimmy. Say hey Jimmy anytime.");
    session.push_audio(&echo);
    session.push_audio(&quiet(1_100));
    assert_eq!(events(&mut session).len(), 0);
}

#[test]
fn a_television_that_says_hold_on_and_goes_on_does_not_stop_it() {
    let stopped = |said: &'static str, user: bool, knows: bool| {
        let mut words = Dictionary::new();
        let audio = if user { words.say(said) } else { words.other(said) };
        let mut session = words.session(hands_free());
        if knows {
            session.set_voice_match(Some(Box::new(Knows)));
        }
        reply(&mut session, UPDATE);
        session.push_audio(&audio);
        session.push_audio(&quiet(1_100));
        ended(&events(&mut session)) == Some(EndReason::Cancelled)
    };
    // This happened with a loud television.
    let television = "hold on like I feel exactly the same";
    assert!(!stopped(television, false, true));
    assert!(stopped(television, false, false), "nothing to tell them apart by");
    assert!(stopped("hold on what did you say about session five", true, true));
    for alone in ["stop", "hold on a second", "wait wait", "stop talking please"] {
        assert!(stopped(alone, true, true), "{alone}");
    }
}

/// Hears one thing at first and another when it reads the turn again.
struct Misreads {
    first: Option<&'static str>,
    then: &'static str,
}

impl Stt for Misreads {
    fn transcribe(&mut self, _: &[i16], _: &Recognition) -> Result<Transcript, String> {
        let words = self
            .first
            .take()
            .unwrap_or(self.then)
            .split_whitespace()
            .enumerate()
            .map(|(index, word)| Word {
                text: word.into(),
                start: index as f32 * 0.3,
                end: index as f32 * 0.3 + 0.3,
                probability: 0.9,
            })
            .collect::<Vec<_>>();
        Ok(Transcript {
            text: text(&words),
            language: "en".into(),
            words,
        })
    }
}

#[test]
fn a_stop_stays_a_stop_when_it_is_read_again() {
    for (then, final_text) in [
        // Both happened with real speakers.
        ("Talking about it.", "Stop talking."),
        ("keeps crashing and wants your go", "Stop talking."),
        ("", "Stop talking."),
        // What the user really asked for is kept.
        ("Stop talking and tell me about session five", "Stop talking and tell me about session five"),
        ("ask the other agent for its test results", "ask the other agent for its test results"),
    ] {
        let first = Some("Stop talking.");
        let reader = Misreads { first, then };
        let mut session = Session::with_vad(reader, Voice, Sound, hands_free());
        reply(&mut session, UPDATE);
        session.push_audio(&[7; 9_600]);
        session.push_audio(&quiet(1_100));
        assert_eq!(finals(&events(&mut session)), [final_text], "{then}");
    }
}

#[test]
fn another_voice_that_only_sounded_like_the_wake_phrase_gets_no_answer() {
    let read = |then, sample: i16| {
        let first = Some("Hey Jimmy.");
        let reader = Misreads { first, then };
        let mut session = Session::with_vad(reader, Voice, Sound, hands_free());
        session.set_voice_match(Some(Box::new(Knows)));
        session.push_audio(&vec![sample; 32_000]);
        session.push_audio(&quiet(4_100));
        let heard = finals(&events(&mut session)).join("|");
        (heard, notes(&mut session))
    };
    // This really happened, with an audiobook.
    let audiobook = "She yearned to see her mother again";
    let (heard, notes) = read(audiobook, OTHERS + 1);
    assert_eq!(heard, "");
    assert!(notes.iter().any(|note| matches!(note, Note::Ignored { .. })));
    // A guest who does say it is answered, and so is the user who mumbles.
    assert_eq!(read("Hey Jimmy, what's new", OTHERS + 1).0, "what's new");
    assert_ne!(read("Hey gimme the news today", 7).0, "");
}

#[test]
fn a_short_answer_may_repeat_what_jimmy_said() {
    // No voice is known here, so the words are all there is to go by.
    fn answer(said: &str, heard: &'static str) -> String {
        let mut words = Dictionary::new();
        let audio = words.say(heard);
        let mut session = words.session(hands_free());
        reply(&mut session, said);
        finish(&mut session);
        session.push_audio(&audio);
        session.push_audio(&quiet(4_100));
        finals(&events(&mut session)).join("|")
    }
    let ask = "That would push code and deploy. I need your confirmation for that. Say my name with it.";
    assert_eq!(answer(ask, "confirm"), "confirm");
    assert_eq!(answer(ask, "push it"), "push it");
    let again = "A yes isn't enough here. I need your confirmation for that. Say my name with it.";
    assert_eq!(answer(again, "confirm"), "confirm");
    // The end of the reply, still coming out of a slow speaker.
    assert_eq!(answer(ask, "with it"), "");
    assert_eq!(answer(ask, "say my name with it"), "");
}

#[test]
fn a_different_name_works_the_same_way() {
    let mut words = Dictionary::new();
    let jimmy = words.say("Jimmy, stand by");
    let nova = words.say("Nova, stand by");
    let mut session = words.session(Settings {
        wake: "hey nova".into(),
        ..hands_free()
    });
    reply(&mut session, UPDATE);
    session.push_audio(&jimmy);
    session.push_audio(&quiet(1_000));
    assert_eq!(events(&mut session).len(), 0);
    session.push_audio(&nova);
    session.push_audio(&quiet(1_100));
    assert_eq!(finals(&events(&mut session)), ["stand by"]);
}

#[test]
fn the_name_does_not_wake_jimmy_when_it_is_quiet() {
    let mut words = Dictionary::new();
    let name = words.say("Jimmy, are you there");
    let call = words.say("Hey Jimmy, are you there");
    let mut session = words.session(hands_free());
    session.push_audio(&name);
    session.push_audio(&quiet(1_500));
    assert_eq!(events(&mut session).len(), 0);
    assert!(
        matches!(notes(&mut session)[..], [Note::NotCalled { .. }]),
        "a near miss is worth exactly one line in the log"
    );
    session.push_audio(&call);
    session.push_audio(&quiet(1_100));
    assert_eq!(finals(&events(&mut session)), ["are you there"]);
}

#[test]
fn talking_about_jimmy_is_not_talking_to_it() {
    for sentence in [
        "I asked Jimmy about that yesterday",
        "that was Jimmy talking again",
        "Jimmy's answer was wrong",
        "they told me no Jimmy cannot do that",
        "this is about cats and Jimmy the dog",
        "we should stop the server",
    ] {
        let mut words = Dictionary::new();
        let audio = words.say(sentence);
        let mut session = words.session(hands_free());
        reply(&mut session, UPDATE);
        session.push_audio(&audio);
        session.push_audio(&quiet(1_000));
        assert_eq!(events(&mut session).len(), 0, "{sentence}");
    }
}

/// Jimmy's own voice as the microphone and the recognizer garbled it on real
/// speakers. The first one was taken for a go-ahead to push and deploy.
#[test]
fn jimmy_never_answers_its_own_voice() {
    let garbled = [
        (UPDATE, "I execute crashing session."),
        (UPDATE, "wants your go ahead to push"),
        (
            "Jimmy session 80 added a gain control tracker.",
            "Jimmy session eighty added again",
        ),
        (
            "Jimmy session 80 added a gain control tracker.",
            "Jimmy session",
        ),
        ("I'll stop there. The next step is yours.", "stop there the"),
        ("It took the last step on its own.", "stop on its own"),
        ("Okay. Give me a moment, Jimmy is busy.", "okay gimme a moment"),
        ("It is waiting for a review.", "wait"),
    ];
    for (spoken, heard) in garbled {
        for announced in [true, false] {
            let mut words = Dictionary::new();
            let echo = words.other(heard);
            let mut session = words.session(hands_free());
            session.set_voice_match(Some(Box::new(Knows)));
            if announced {
                announce(&mut session, spoken);
                begin(&mut session);
            } else {
                reply(&mut session, spoken);
            }
            // During the speech, then as a late tail from slow speakers.
            session.push_audio(&echo);
            session.push_audio(&quiet(1_000));
            assert_eq!(events(&mut session).len(), 0, "'{heard}' cut Jimmy off");
            let after = finish(&mut session);
            assert_eq!(ended(&after), Some(EndReason::Done));
            session.push_audio(&quiet(100));
            session.push_audio(&echo);
            session.push_audio(&quiet(1_500));
            let after = events(&mut session);
            assert!(
                finals(&after).iter().all(|text| text.is_empty()) && !woke(&after),
                "'{heard}' became a turn: {after:?}"
            );
        }
    }
}

#[test]
fn stopping_by_name_waits_quietly_for_the_command() {
    let mut words = Dictionary::new();
    let name = words.say("Jimmy");
    let command = words.say("check the build");
    let mut session = words.session(hands_free());
    reply(&mut session, UPDATE);
    session.push_audio(&name);
    session.push_audio(&quiet(2_500));
    let heard = events(&mut session);
    assert_eq!(ended(&heard), Some(EndReason::Cancelled));
    assert!(!session.is_speaking(), "it must not talk over the user again");
    session.push_audio(&command);
    session.push_audio(&quiet(1_100));
    assert_eq!(finals(&events(&mut session)), ["check the build"]);

    // Someone who needs longer to think does not have to call again.
    reply(&mut session, UPDATE);
    session.push_audio(&name);
    session.push_audio(&quiet(5_000));
    assert_eq!(finals(&events(&mut session)), [""]);
    session.push_audio(&command);
    session.push_audio(&quiet(1_100));
    assert_eq!(finals(&events(&mut session)), ["check the build"]);
}

#[test]
fn an_announcement_does_not_open_the_microphone_but_the_name_does() {
    let mut words = Dictionary::new();
    let chatter = words.say("yes go ahead and push it");
    let answer = words.say("Jimmy, tell it to wait");
    let mut session = words.session(hands_free());
    announce(&mut session, UPDATE);
    begin(&mut session);
    assert_eq!(ended(&finish(&mut session)), Some(EndReason::Done));

    session.push_audio(&chatter);
    session.push_audio(&quiet(1_500));
    assert_eq!(events(&mut session).len(), 0);
    session.push_audio(&answer);
    session.push_audio(&quiet(1_100));
    assert_eq!(finals(&events(&mut session)), ["tell it to wait"]);

    // Once the moment has passed it takes the whole wake phrase again.
    announce(&mut session, UPDATE);
    begin(&mut session);
    finish(&mut session);
    session.push_audio(&quiet(12_500));
    session.push_audio(&answer);
    session.push_audio(&quiet(1_500));
    assert_eq!(events(&mut session).len(), 0);
}

#[test]
fn an_announcement_never_talks_over_the_user() {
    let mut words = Dictionary::new();
    let question = words.say("Hey Jimmy, how is");
    let rest = words.say("the build");
    let mut session = words.session(hands_free());
    session.push_audio(&question);
    assert!(woke(&events(&mut session)));

    announce(&mut session, UPDATE);
    assert_eq!(session.pull_audio(&mut [0; 480]), 0);
    let refused = events(&mut session);
    assert_eq!(ended(&refused), Some(EndReason::Cancelled), "{refused:?}");

    session.push_audio(&rest);
    session.push_audio(&quiet(1_100));
    assert_eq!(finals(&events(&mut session)), ["how is the build"]);
}

#[test]
fn a_reply_that_is_still_being_written_survives_an_announcement() {
    let mut words = Dictionary::new();
    let question = words.say("Hey Jimmy, how is the build");
    let mut session = words.session(hands_free());
    session.push_audio(&question);
    session.push_audio(&quiet(1_100));
    events(&mut session);
    let turn = Some(session.turn());

    announce(&mut session, UPDATE);
    begin(&mut session);
    finish(&mut session);
    session.push_event(ClientEvent::SpeakAppend {
        text: "The build passed.".into(),
        turn,
    });
    session.push_event(ClientEvent::SpeakFlush { turn });
    begin(&mut session);
    assert_eq!(ended(&finish(&mut session)), Some(EndReason::Done));
}

#[test]
fn an_answer_that_starts_before_the_reply_is_over_is_not_cut() {
    let mut words = Dictionary::new();
    let start = words.say("yes please send that");
    let rest = words.say("to session five");
    let mut session = words.session(hands_free());
    reply(&mut session, "Do you want me to pass it on?");
    session.push_audio(&start);
    assert_eq!(events(&mut session).len(), 0);
    finish(&mut session);
    session.push_audio(&rest);
    session.push_audio(&quiet(1_100));
    assert_eq!(
        finals(&events(&mut session)),
        ["yes please send that to session five"]
    );
}

#[test]
fn sound_that_never_stops_does_not_hide_the_wake_phrase() {
    // Wherever the phrase falls in the stream, some pass has to hold all of it.
    for lead in 0..12 {
        let mut words = Dictionary::new();
        let mut audio = Vec::new();
        for _ in 0..3 {
            audio.extend(words.other("and now the weather for tomorrow in the north"));
        }
        audio.truncate(audio.len() - lead * 1_600);
        audio.extend(words.say("hey Jimmy check the build"));
        let mut session = words.session(hands_free());
        session.push_audio(&audio);
        assert!(woke(&events(&mut session)), "missed at offset {lead}");
        session.push_audio(&quiet(1_100));
        assert_eq!(finals(&events(&mut session)), ["check the build"]);
    }
}

#[test]
fn another_voice_cannot_answer_for_the_user() {
    let mut words = Dictionary::new();
    let television = words.other("yes go ahead and push it");
    let user = words.say("no do not push it");
    let mut session = words.session(hands_free());
    session.set_voice_match(Some(Box::new(Knows)));
    reply(&mut session, "Should session five push it?");
    finish(&mut session);

    session.push_audio(&television);
    session.push_audio(&quiet(1_100));
    assert_eq!(finals(&events(&mut session)), [""]);
    assert!(matches!(
        notes(&mut session)[..],
        [Note::Ignored {
            why: "not your voice",
            ..
        }]
    ));

    // The window is still open for the user, who may repeat Jimmy's words.
    session.push_audio(&user);
    session.push_audio(&quiet(1_100));
    assert_eq!(finals(&events(&mut session)), ["no do not push it"]);
    let info = session.take_turn_info().unwrap();
    assert_eq!(info.source, TurnSource::FollowUp);
    assert!(info.deliberate());
}

#[test]
fn a_television_does_not_keep_a_turn_open() {
    let mut words = Dictionary::new();
    let command = words.say("Hey Jimmy, tell session five to run the whole test suite");
    let television = words.other("and now the weather for tomorrow in the north of the country");
    let mut session = words.session(hands_free());
    session.set_voice_match(Some(Box::new(Knows)));
    session.push_audio(&command);
    session.push_audio(&quiet(400));
    for _ in 0..4 {
        session.push_audio(&television);
    }
    let heard = events(&mut session);
    let finals = finals(&heard);
    assert_eq!(finals.len(), 1, "{heard:?}");
    assert!(
        finals[0].starts_with("tell session five to run the whole test suite"),
        "{finals:?}"
    );
    assert!(finals[0].split_whitespace().count() <= 16, "{finals:?}");
}

#[test]
fn the_wake_phrase_rescues_a_turn_that_background_sound_opened() {
    let mut words = Dictionary::new();
    let television = words.other("and now the weather for tomorrow in the north of the country");
    let call = words.say("Hey Jimmy check the build");
    let mut session = words.session(hands_free());
    reply(&mut session, "All done.");
    finish(&mut session);
    session.push_audio(&quiet(2_500));
    session.push_audio(&television);
    session.push_audio(&quiet(600));
    session.push_audio(&call);
    session.push_audio(&quiet(1_100));
    let heard = events(&mut session);
    assert!(woke(&heard), "{heard:?}");
    assert_eq!(finals(&heard), ["check the build"]);
}

#[test]
fn background_sound_cannot_fill_minutes_of_a_hands_free_turn() {
    let mut words = Dictionary::new();
    let call = words.say("Hey Jimmy listen");
    let noise = words.say("and now the weather for tomorrow in the north");
    let mut session = words.session(hands_free());
    session.push_audio(&call);
    for _ in 0..50 {
        session.push_audio(&noise);
    }
    assert_eq!(finals(&events(&mut session)).len(), 1);
    let info = session.take_turn_info().unwrap();
    assert!(info.capped && !info.deliberate());
}

#[test]
fn long_dictation_in_the_users_own_voice_is_not_capped() {
    let mut words = Dictionary::new();
    let call = words.say("Hey Jimmy listen");
    let dictation = words.say("and now the plan for tomorrow in the north");
    let mut session = words.session(hands_free());
    session.set_voice_match(Some(Box::new(Knows)));
    session.push_audio(&call);
    for _ in 0..55 {
        session.push_audio(&dictation);
    }
    assert_eq!(finals(&events(&mut session)).len(), 0);
    session.push_audio(&quiet(1_100));
    let heard = events(&mut session);
    // Long audio is recognized in pieces, which can split a word in two.
    let count = finals(&heard)[0].split_whitespace().count();
    assert!((496..=504).contains(&count), "{count}");
}
