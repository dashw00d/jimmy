//! Measures hands-free listening with the real models: does Jimmy leave its own
//! voice alone, can it be interrupted by name, and does it wake over sound?
//!
//! Jimmy's speech is played back into the microphone the way a speaker in the
//! room would, late, quiet and distorted. No audio device is opened. Run with
//! `cargo test --release -p jimmy --test hands_free -- --ignored --nocapture`.
//!
//! Real speech makes this far more telling, and it stays on this computer:
//! JIMMY_HANDS_FREE names a directory with `calls/` (clips that begin with the
//! wake phrase), `names/` (the name alone, then a command), `strangers/`
//! (television, other people), `lines.txt` (what Jimmy says, one per line) and
//! `voice.json` (a learned voice profile). Each is optional.
use jimmy_core::{
    Note, Recognition, Resampler, Session, Settings, Speech, Stt, Tts,
};
use jimmy_parakeet::{Parakeet, Variant, environment};
use jimmy_phonon::Phonon;
use jimmy_proto::{ClientEvent, EndReason, INPUT_RATE, OUTPUT_RATE, ServerEvent, Transcript};
use jimmy_voiceprint::Voiceprint;
use std::{
    collections::VecDeque,
    env, fs,
    path::PathBuf,
    sync::{Arc, Mutex},
};

const LINES: &[&str] = &[
    "Hey, I'm Jimmy. I'm connected to Plexa. Say hey Jimmy anytime.",
    "That would have session 21 push code and deploy. I need your confirmation for that. Say my name with it.",
    "Plexa session 30 keeps crashing and wants your go-ahead to pull, fix it, push to main, and deploy.",
    "Session 82 finished the weapon visualizer. All one hundred fourteen tests pass, and it stopped the old server.",
    "Queued that for session 81 to run phases one through three in parallel, and to go ahead and add all the props.",
    "Hold off on the release. The last step still needs your review, and I can wait.",
];

/// The recognizer, with a record of all it made out.
#[derive(Clone)]
struct Listener {
    stt: Parakeet,
    log: Arc<Mutex<Vec<String>>>,
}

impl Stt for Listener {
    fn model_name(&self) -> &str {
        self.stt.model_name()
    }

    fn max_chunk_secs(&self) -> usize {
        self.stt.max_chunk_secs()
    }

    fn transcribe(&mut self, pcm: &[i16], options: &Recognition) -> Result<Transcript, String> {
        let transcript = self.stt.transcribe(pcm, options)?;
        let seconds = pcm.len() as f32 / 16_000.0;
        let line = format!("{seconds:.1}s {:?}", transcript.text);
        self.log.lock().unwrap().push(line);
        Ok(transcript)
    }
}

struct Rig {
    models: PathBuf,
    data: Option<PathBuf>,
    stt: Parakeet,
    tts: Phonon,
}

impl Rig {
    fn new() -> Self {
        let models = env::var_os("JIMMY_MODEL_DIR").map_or_else(
            || {
                directories::ProjectDirs::from("", "", "jimmy")
                    .expect("user cache")
                    .cache_dir()
                    .join("models")
            },
            PathBuf::from,
        );
        let stt = Parakeet::load(&models.join(Variant::V3.cache_subdir()), Variant::V3)
            .expect("load Parakeet");
        let tts = Phonon::load(&models.join("phonon"), None, 1).expect("load Phonon");
        let data = env::var_os("JIMMY_HANDS_FREE").map(PathBuf::from);
        Self {
            models,
            data,
            stt,
            tts,
        }
    }

    /// Clips of one kind, spread evenly over all there are.
    fn clips(&self, kind: &str, limit: usize) -> Vec<(String, Vec<i16>)> {
        let Some(data) = &self.data else {
            return Vec::new();
        };
        let mut paths: Vec<_> = fs::read_dir(data.join(kind))
            .into_iter()
            .flatten()
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        let step = paths.len().div_ceil(limit).max(1);
        paths
            .iter()
            .step_by(step)
            .map(|path| {
                let file = fs::File::open(path).unwrap();
                let name = path.file_stem().unwrap().to_string_lossy().into_owned();
                (name, jimmy_audio::read_wav(file, INPUT_RATE).unwrap())
            })
            .collect()
    }

    /// What the recognizer makes of a clip on its own.
    fn heard(&mut self, clip: &[i16]) -> String {
        let clip = &clip[..clip.len().min(4 * 16_000)];
        self.stt
            .transcribe(clip, &Recognition::default())
            .unwrap()
            .text
    }

    fn lines(&self) -> Vec<String> {
        self.data
            .as_ref()
            .and_then(|data| fs::read_to_string(data.join("lines.txt")).ok())
            .map_or_else(
                || LINES.iter().map(|&line| line.to_owned()).collect(),
                |text| [LINES[0], LINES[1]].repeat(4).into_iter().chain(text.lines()).map(str::to_owned).collect(),
            )
    }

    fn synthesize(&mut self, text: &str) -> Vec<i16> {
        let options = Speech {
            voice: None,
            rate: 1.0,
        };
        let mut stream = self.tts.start(text, &options).unwrap();
        let mut pcm = Vec::new();
        loop {
            match stream.next_frame().unwrap() {
                jimmy_core::AudioStep::Frame(frame) => pcm.extend(frame),
                jimmy_core::AudioStep::Pending => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                jimmy_core::AudioStep::Done => break,
            }
        }
        let mut resampler = Resampler::new(OUTPUT_RATE, INPUT_RATE);
        let mut out = Vec::new();
        resampler.push(&pcm, &mut out);
        resampler.finish(&mut out);
        out
    }

    /// The settings `jimmy plaud` uses. Not every computer can cancel echo.
    fn room(&self, echo_cancelled: bool) -> Room {
        let settings = Settings {
            endpoint_ms: 4_000,
            followup_ms: 12_000,
            partial_ms: 0,
            wake_pass_ms: 250,
            max_utterance_secs: 300,
            post_speak_guard_ms: 450,
            retain_audio: true,
            avoid_own_name: true,
            echo_cancelled,
            ..Settings::default()
        };
        let log = Arc::<Mutex<Vec<String>>>::default();
        let mut session = Session::new(
            Listener {
                stt: self.stt.clone(),
                log: log.clone(),
            },
            self.tts.clone(),
            settings,
        );
        if let Some(profile) = self.data.as_ref().map(|data| data.join("voice.json"))
            && profile.is_file()
        {
            let model = self.models.join("voice").join(jimmy_voiceprint::MODEL);
            let voice = Voiceprint::load(&environment().unwrap(), &model, &profile)
                .expect("load the voice match");
            session.set_voice_match(Some(Box::new(voice)));
        }
        let mut room = Room {
            session,
            log,
            echo: 0.0,
            speaker: VecDeque::from(vec![0; 180 * 16]),
            resampler: Resampler::new(OUTPUT_RATE, INPUT_RATE),
            noise: 1,
        };
        room.hear(&[0; 16_000]);
        room
    }
}

/// The share of the cases this process handles. JIMMY_PART=2/3 is the second
/// of three, so that a long test can run as several short ones.
fn part<T>(cases: Vec<T>) -> Vec<(usize, T)> {
    let part = env::var("JIMMY_PART").unwrap_or_default();
    let (which, of) = part
        .split_once('/')
        .and_then(|(which, of)| Some((which.parse().ok()?, of.parse().ok()?)))
        .unwrap_or((1_usize, 1_usize));
    let cases = cases.into_iter().enumerate();
    cases.filter(|(index, _)| index % of == which - 1).collect()
}

/// A microphone and a speaker in the same room.
struct Room {
    session: Session<Listener, Phonon>,
    log: Arc<Mutex<Vec<String>>>,
    /// How loud the speaker is at the microphone.
    echo: f32,
    /// Sound on its way from the speaker, 180 ms as over Bluetooth.
    speaker: VecDeque<i16>,
    resampler: Resampler,
    noise: u32,
}

impl Room {
    /// Lets `sound` reach the microphone while the speaker keeps playing.
    fn hear(&mut self, sound: &[i16]) -> Vec<ServerEvent> {
        let mut events = Vec::new();
        for chunk in sound.chunks(320) {
            let mut out = [0; 480];
            let mut count = self.session.pull_audio(&mut out);
            while count == 0 && self.session.speech_ready() {
                std::thread::sleep(std::time::Duration::from_micros(200));
                count = self.session.pull_audio(&mut out);
            }
            let mut played = Vec::new();
            self.resampler.push(&out, &mut played);
            self.speaker.extend(played);
            let frame: Vec<i16> = chunk
                .iter()
                .map(|&sample| {
                    // A small speaker clips, and a canceller leaves such rests.
                    let echo = f32::from(self.speaker.pop_front().unwrap_or(0)) / 6_000.0;
                    let echo = echo.tanh() * 6_000.0 * self.echo;
                    self.noise = self.noise.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    let hiss = (self.noise >> 16 & 31) as f32 - 15.5;
                    (f32::from(sample) + echo + hiss) as i16
                })
                .collect();
            self.session.push_audio(&frame);
            events.extend(std::iter::from_fn(|| self.session.poll()));
        }
        events
    }

    fn quiet(&mut self, ms: usize) -> Vec<ServerEvent> {
        self.hear(&vec![0; ms * 16])
    }

    fn reply(&mut self, text: &str) {
        self.session.push_event(ClientEvent::SpeakAppend {
            text: text.into(),
            turn: None,
        });
        self.session.push_event(ClientEvent::SpeakFlush { turn: None });
    }

    /// All the recognizer made out, from the given pass on.
    fn passes(&self, from: usize) -> String {
        let log = self.log.lock().unwrap();
        log[from..].iter().map(|line| format!("    {line}\n")).collect()
    }

    fn notes(&mut self) -> Vec<Note> {
        std::iter::from_fn(|| self.session.take_note()).collect()
    }
}

fn woke(events: &[ServerEvent]) -> bool {
    let wake = |event: &ServerEvent| matches!(event, ServerEvent::Wake { .. });
    events.iter().any(wake)
}

fn cut_off(events: &[ServerEvent]) -> bool {
    events.iter().any(|event| {
        matches!(
            event,
            ServerEvent::SpeakEnd {
                reason: EndReason::Cancelled,
                ..
            }
        )
    })
}

fn said(events: &[ServerEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            ServerEvent::Final { transcript, .. } if !transcript.text.is_empty() => {
                Some(transcript.text.clone())
            }
            _ => None,
        })
        .collect()
}

fn scaled(clip: &[i16], gain: f32) -> Vec<i16> {
    clip.iter().map(|&s| (f32::from(s) * gain) as i16).collect()
}

fn mixed(a: &[i16], b: &[i16]) -> Vec<i16> {
    a.iter()
        .zip(b.iter().cycle())
        .map(|(&a, &b)| a.saturating_add(b))
        .collect()
}

#[test]
#[ignore = "needs the models from `jimmy pull`"]
fn its_own_voice_never_interrupts_or_answers() {
    let rig = Rig::new();
    let (mut spoken, mut wrong) = (0, 0);
    for (index, line) in &part(rig.lines()) {
        let echo = [0.03, 0.08, 0.2, 0.4][index % 4];
        let mut room = rig.room(index / 4 % 2 == 0);
        room.echo = echo;
        room.reply(line);
        spoken += 1;
        let mut events = room.quiet(1_000);
        while room.session.is_speaking() {
            events.extend(room.quiet(200));
        }
        events.extend(room.quiet(6_000));
        let turns = said(&events);
        if cut_off(&events) || woke(&events) || !turns.is_empty() {
            wrong += 1;
            println!("  echo {echo}: {line}\n    -> {turns:?} {:?}", room.notes());
        }
    }
    println!("own voice: {wrong} of {spoken} lines caused a reaction");
    assert_eq!(wrong, 0);
}

#[test]
#[ignore = "needs the models from `jimmy pull`"]
fn its_name_interrupts_it() {
    let mut rig = Rig::new();
    let mut names = rig.clips("names", 24);
    if names.is_empty() {
        let clip = rig.synthesize("Jimmy, what is session five doing?");
        names = vec![("synthesized".into(), clip); 4];
    }
    let lines = rig.lines();
    let half = names.len();
    let names = part([names.clone(), names].concat());
    let (mut caught, mut tested) = (0, names.len());
    for (index, (name, clip)) in &names {
        if !words(&rig.heard(clip)).contains("jimmy") {
            println!("  left out {name}: the name is cut off in the clip");
            tested -= 1;
            continue;
        }
        let mut room = rig.room(*index < half);
        room.echo = [0.0, 0.05, 0.15][index % 3];
        // Long enough that Jimmy is still talking when the name is said.
        let reply: Vec<_> = lines.iter().cycle().skip(index * 5).take(5).cloned().collect();
        room.reply(&reply.join(" "));
        let early = room.quiet(1_500 + index % 5 * 400);
        let before = room.log.lock().unwrap().len();
        assert!(room.session.is_speaking(), "the reply was too short");
        let mut events = room.hear(clip);
        events.extend(room.quiet(1_000));
        if !cut_off(&early) && cut_off(&events) {
            caught += 1;
        } else {
            let notes = room.notes();
            let heard = rig.heard(clip);
            let passes = room.passes(before);
            let why = if cut_off(&early) { "stopped too early" } else { "missed" };
            println!("  {why} {name} at echo {} ({index} of {half}+{half}): {notes:?}, heard {heard:?}", room.echo);
            println!("{passes}");
        }
    }
    println!("name over speech: {caught} of {tested} heard");
    assert!(caught * 10 >= tested * 8);
}

#[test]
#[ignore = "needs the models from `jimmy pull`"]
fn the_wake_phrase_is_heard_across_the_room_and_over_a_television() {
    let mut rig = Rig::new();
    let mut calls = rig.clips("calls", 16);
    if calls.is_empty() {
        let clip = rig.synthesize("Hey Jimmy, what is session five doing?");
        calls = vec![("synthesized".into(), clip); 2];
    }
    let television = rig.clips("strangers", 1).pop();
    let mut results = Vec::new();
    let rooms = vec![(1.0, 0.0), (0.2, 0.0), (0.05, 0.0), (1.0, 0.15), (1.0, 0.3)];
    for (_, (gain, background)) in part(rooms) {
        if background > 0.0 && television.is_none() {
            continue;
        }
        let mut heard = 0;
        for (index, (name, clip)) in calls.iter().enumerate() {
            let mut room = rig.room(true);
            let mut clip = scaled(clip, gain);
            clip.truncate(4 * 16_000);
            clip.extend([0; 8_000]);
            if let Some((_, television)) = &television
                && background > 0.0
            {
                let from = index * 16_000 % (television.len() / 2);
                let sound = scaled(&television[from..], background);
                let lead = 48_000 + index * 3_200;
                room.hear(&sound[..lead.min(sound.len())]);
                clip = mixed(&clip, &sound[lead.min(sound.len() - 1)..]);
            }
            let before = room.log.lock().unwrap().len();
            if woke(&room.hear(&clip)) {
                heard += 1;
            } else {
                let (notes, passes) = (room.notes(), room.passes(before));
                println!("  missed {name} at {gain}/{background}: {notes:?}\n{passes}");
            }
        }
        println!("wake at gain {gain}, television {background}: {heard} of {}", calls.len());
        results.push(heard * 10 >= calls.len() * 8);
    }
    assert!(results.into_iter().all(|good| good));
}

#[test]
#[ignore = "needs the models from `jimmy pull` and recordings"]
fn a_television_never_wakes_or_answers() {
    let rig = Rig::new();
    let mut wrong = 0;
    let strangers = rig.clips("strangers", 8);
    for (name, clip) in &strangers {
        let mut room = rig.room(true);
        room.reply("Done.");
        while room.session.is_speaking() {
            room.quiet(200);
        }
        // Right after a reply, when an answer needs no wake phrase.
        let clip = &clip[..clip.len().min(40 * 16_000)];
        let mut events = room.quiet(600);
        events.extend(room.hear(clip));
        events.extend(room.quiet(5_000));
        let turns = said(&events);
        if woke(&events) || !turns.is_empty() {
            wrong += 1;
            println!("  {name}: {turns:?}");
        }
    }
    println!("television: {wrong} of {} caused a turn", strangers.len());
    assert_eq!(wrong, 0);
}

/// The voice is a stranger's to Jimmy, which is the hardest case: the user's
/// own may also go on after the word.
#[test]
#[ignore = "needs the models from `jimmy pull` and recordings"]
fn a_stop_is_heard_over_a_television() {
    let mut rig = Rig::new();
    let strangers = rig.clips("strangers", 8);
    let mut cases = Vec::new();
    for (index, word) in ["Stop.", "Hold on.", "Wait.", "Stop talking."].iter().enumerate() {
        let clip = rig.synthesize(word);
        for (number, (name, television)) in strangers.iter().enumerate() {
            let at = (index * 7 + number * 5 + 2) * 16_000 % (television.len() - 6 * 16_000);
            let television = television[at..at + 6 * 16_000].to_vec();
            cases.push((format!("{word} over {name}"), clip.clone(), television));
        }
    }
    let lines = rig.lines();
    let (mut caught, mut without, mut tested) = (0, 0, 0);
    for (index, (name, clip, television)) in part(cases) {
        for loud in [0.2, 0.4] {
            let stopped = |knows: bool| {
                let mut room = rig.room(true);
                if !knows {
                    room.session.set_voice_match(None);
                }
                let reply: Vec<_> = lines.iter().cycle().skip(index * 5).take(5).cloned().collect();
                room.reply(&reply.join(" "));
                let television = scaled(&television, loud);
                let early = room.hear(&television[..2 * 16_000]);
                let mut events = room.hear(&mixed(&clip, &television[2 * 16_000..]));
                events.extend(room.hear(&television[2 * 16_000 + clip.len()..][..16_000 * 3 / 2]));
                (!cut_off(&early) && cut_off(&events), room.passes(0))
            };
            let ((with, passes), (plain, _)) = (stopped(true), stopped(false));
            tested += 1;
            caught += usize::from(with);
            without += usize::from(plain);
            if !with {
                println!("  missed {name} at {loud} (without a known voice: {plain})\n{passes}");
            }
        }
    }
    println!("stop over a television: {caught} of {tested} heard, {without} without a known voice");
    // A part has only a few cases, so one more miss says little.
    assert!(caught + 1 + without / 5 >= without);
}

/// Sorts the recordings in JIMMY_NOTES into the directory JIMMY_HANDS_FREE.
/// Files whose names begin with one of JIMMY_STRANGERS are not of the user.
#[test]
#[ignore = "prepares private recordings for the tests above"]
fn sort_recordings() {
    let mut rig = Rig::new();
    let data = rig.data.clone().expect("JIMMY_HANDS_FREE");
    let strangers = env::var("JIMMY_STRANGERS").unwrap_or_default();
    for kind in ["calls", "names", "strangers"] {
        fs::create_dir_all(data.join(kind)).unwrap();
    }
    let mut paths: Vec<_> = fs::read_dir(env::var_os("JIMMY_NOTES").expect("JIMMY_NOTES"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wav"))
        .collect();
    paths.sort();
    for path in paths {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let clip = jimmy_audio::read_wav(fs::File::open(&path).unwrap(), INPUT_RATE).unwrap();
        if strangers.split(',').any(|prefix| !prefix.is_empty() && name.starts_with(prefix)) {
            fs::copy(&path, data.join("strangers").join(name)).unwrap();
            continue;
        }
        let head = &clip[..clip.len().min(4 * 16_000)];
        let heard = rig.stt.transcribe(head, &Recognition::default()).unwrap();
        let word = |index: usize| heard.words.get(index).map(|word| words(&word.text));
        let name_at = (0..3).find(|&index| word(index).as_deref() == Some("jimmy"));
        if let Some(index) = name_at
            && heard.words.len() > index + 2
        {
            let called = index > 0 && word(index - 1).as_deref() == Some("hey");
            if called {
                fs::copy(&path, data.join("calls").join(&name)).unwrap();
            }
            // The name without the greeting, with half a second of quiet first.
            let start = (heard.words[index].start * 16_000.0) as usize;
            let mut only = vec![0; 8_000];
            only.extend(&head[start.min(head.len())..]);
            let file = fs::File::create(data.join("names").join(&name)).unwrap();
            jimmy_audio::write_wav(file, &only, INPUT_RATE).unwrap();
        }
    }
}

/// Learns the voice the way `jimmy voice learn` does, from every recording,
/// into the directory JIMMY_HANDS_FREE.
#[test]
#[ignore = "prepares private recordings for the tests above"]
fn learn_voice() {
    let rig = Rig::new();
    let data = rig.data.clone().expect("JIMMY_HANDS_FREE");
    let mut paths: Vec<_> = fs::read_dir(env::var_os("JIMMY_NOTES").expect("JIMMY_NOTES"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wav"))
        .collect();
    paths.sort();
    let step = paths.len().div_ceil(160).max(1);
    let model = rig.models.join("voice").join(jimmy_voiceprint::MODEL);
    let mut voice =
        Voiceprint::load(&environment().unwrap(), &model, &data.join("voice.json")).unwrap();
    let clips = paths.iter().rev().step_by(step).filter_map(|path| {
        jimmy_audio::read_wav(fs::File::open(path).ok()?, INPUT_RATE).ok()
    });
    println!("learned from {}", voice.enroll(clips).unwrap());
}

fn words(text: &str) -> String {
    text.chars()
        .filter(|ch| ch.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}
