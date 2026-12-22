use crate::print_json;
use anyhow::{Result, ensure};
use jimmy_audio::{Capture, Hold, Playback};
use jimmy_core::{
    AudioStep, AudioStream, Recognition, Resampler, Session, Settings, Speech, Stt, Tts, TurnInfo,
};
use jimmy_phonon::Phonon;
use jimmy_proto::{ClientEvent, Configure, INPUT_RATE, OUTPUT_RATE, ServerEvent, Transcript};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, BufRead, Read},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

const POLL: Duration = Duration::from_millis(4);
const OUTPUT_RETRY: Duration = Duration::from_secs(1);
const INPUT_RETRY: Duration = Duration::from_secs(2);
/// Speech between two pauses that the playback reserve has to carry when
/// synthesis is slower than speaking.
const PHRASE_SECONDS: f32 = 5.0;

/// Measures how fast speech is synthesized against the speed it is spoken, and
/// sizes the playback reserve to match.
///
/// At full speed or faster a small reserve is enough. Slower than that, each
/// phrase drains the queue by the shortfall, so the reserve has to cover one
/// phrase of it. The pauses between phrases are then held open to refill it.
/// The reserve also has to outlast the time this thread spends elsewhere.
struct Pace {
    since: Option<Instant>,
    samples: usize,
    speed: f32,
    passed: Instant,
    stall: f32,
}

impl Pace {
    fn new() -> Self {
        Self {
            since: None,
            samples: 0,
            speed: 1.0,
            passed: Instant::now(),
            stall: 0.0,
        }
    }

    /// Notes how long the thread that feeds the speaker was away. A
    /// transcription keeps it for a few hundred milliseconds or more, and the
    /// queue has to last through that. The longest recent absence fades over
    /// about ten seconds.
    fn pass(&mut self) {
        let away = self.passed.elapsed().as_secs_f32();
        self.passed = Instant::now();
        self.stall = if away > self.stall {
            away
        } else {
            self.stall - (self.stall - away) * (away / 10.0).min(1.0)
        };
    }

    /// Counts synthesized samples. The first ones only start the clock: they
    /// were made before it.
    fn produced(&mut self, count: usize) {
        if self.since.is_none() {
            self.since = Some(Instant::now());
        } else {
            self.samples += count;
        }
    }

    /// Call on every pass. `synthesizing` while speech is being made, `ahead`
    /// when the playback queue is full and synthesis has to wait for it.
    fn update(&mut self, synthesizing: bool, ahead: bool) {
        if !synthesizing || ahead {
            if ahead {
                self.speed = self.speed.max(1.0);
            }
            self.since = None;
            self.samples = 0;
            return;
        }
        let Some(since) = self.since else {
            return;
        };
        let elapsed = since.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            self.measured(self.samples as f32 / OUTPUT_RATE as f32 / elapsed);
            self.since = Some(Instant::now());
            self.samples = 0;
        }
    }

    fn measured(&mut self, speed: f32) {
        self.speed = (self.speed + speed) / 2.0;
    }

    /// Seconds of queued speech to keep.
    fn reserve(&self) -> f32 {
        0.25 + PHRASE_SECONDS * (1.0 - self.speed).max(0.0) + self.stall
    }
}

/// Spots an output device whose buffer is too short for its sink.
///
/// Jimmy plays silence between replies, so the device underruns then too. A
/// busy moment causes the odd underrun. A sink that takes more frames at a
/// time than the buffer holds causes one on every cycle.
struct Storm {
    since: Instant,
    xruns: u32,
    seconds: u8,
}

impl Storm {
    fn new(xruns: u32) -> Self {
        Self {
            since: Instant::now(),
            xruns,
            seconds: 0,
        }
    }

    /// Takes the device's underrun count. True once it has underrun at least
    /// four times a second for two seconds running.
    fn seen(&mut self, xruns: u32) -> bool {
        if self.since.elapsed() >= Duration::from_secs(1) {
            let steady = xruns.wrapping_sub(self.xruns) >= 4;
            *self = Self {
                since: Instant::now(),
                xruns,
                seconds: if steady {
                    self.seconds.saturating_add(1)
                } else {
                    0
                },
            };
        }
        self.seconds >= 2
    }
}

/// Speech at the device's rate that is waiting for room in the playback queue.
#[derive(Default)]
struct Staged {
    pcm: Vec<i16>,
    sent: usize,
}

impl Staged {
    fn is_empty(&self) -> bool {
        self.sent == self.pcm.len()
    }

    fn clear(&mut self) {
        self.pcm.clear();
        self.sent = 0;
    }

    /// Queues as much as fits. Returns whether everything was queued.
    fn send(&mut self, device: &mut Playback, turn: u32) -> Result<bool> {
        self.sent += device.write(turn, &self.pcm[self.sent..])?;
        if self.is_empty() {
            self.clear();
        }
        Ok(self.is_empty())
    }
}

struct LocalTts(Option<Phonon>);

impl Tts for LocalTts {
    fn available(&self) -> bool {
        self.0.is_some()
    }
    fn start(&mut self, text: &str, options: &Speech) -> Result<Box<dyn AudioStream>, String> {
        self.0
            .as_mut()
            .ok_or_else(|| "Playback is unavailable in listen mode".to_owned())?
            .start(text, options)
    }

    fn voices(&self) -> Vec<String> {
        self.0.as_ref().map(Tts::voices).unwrap_or_default()
    }
}

enum Input {
    Event(ClientEvent),
    Toggle,
    Error(String),
}

pub enum Handler {
    None,
    Talk(crate::talk::Agent),
    Plaud(Box<crate::plaud::PlaudStarter>),
}

enum ActiveHandler {
    None,
    Talk(crate::talk::Link),
    Plaud(Box<crate::plaud::PlaudLink>),
}

impl ActiveHandler {
    fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    fn is_plaud(&self) -> bool {
        matches!(self, Self::Plaud(_))
    }

    fn event(&self, event: &ServerEvent, audio: Option<Vec<i16>>, info: Option<TurnInfo>) {
        match self {
            Self::None => {}
            Self::Talk(link) => link.event(event),
            Self::Plaud(link) => link.event(event, audio, info),
        }
    }

    fn mic_state_changed(&self, hearing: bool, turn_open: bool) {
        if let Self::Plaud(link) = self {
            link.mic_state_changed(hearing, turn_open);
        }
    }
}

/// Prints all that is recognized when JIMMY_HEARING_LOG is set, to find out
/// why a call was missed.
struct Hearing<S> {
    stt: S,
    log: bool,
}

impl<S: Stt> Stt for Hearing<S> {
    fn model_name(&self) -> &str {
        self.stt.model_name()
    }

    fn max_chunk_secs(&self) -> usize {
        self.stt.max_chunk_secs()
    }

    fn transcribe(&mut self, audio: &[i16], options: &Recognition) -> Result<Transcript, String> {
        let started = Instant::now();
        let result = self.stt.transcribe(audio, options);
        if self.log {
            eprintln!(
                "jimmy: [hearing] {:.1}s in {} ms: {:?}",
                audio.len() as f32 / INPUT_RATE as f32,
                started.elapsed().as_millis(),
                result.as_ref().map(|heard| heard.text.as_str()),
            );
        }
        result
    }

    fn try_partial(
        &mut self,
        audio: &[i16],
        options: &Recognition,
    ) -> Result<Option<Transcript>, String> {
        self.stt.try_partial(audio, options)
    }
}

pub fn run(
    stt: impl Stt,
    tts: Option<Phonon>,
    mut settings: Settings,
    pipe: bool,
    json: bool,
    cue_dir: Option<&Path>,
    handler: Handler,
) -> Result<()> {
    let aec_enabled = match &handler {
        Handler::Plaud(starter) => starter.aec_enabled.clone(),
        _ => Arc::new(AtomicBool::new(false)),
    };
    let cue_enabled = match &handler {
        Handler::Plaud(starter) => starter.cue_enabled.clone(),
        _ => Arc::new(AtomicBool::new(false)),
    };
    let mic_tap = match &handler {
        Handler::Plaud(starter) => Some(starter.mic_tap.clone()),
        _ => None,
    };
    let listening_cue = synthesize_listening_cue();
    let chunk_heard_cue = synthesize_chunk_heard_cue();
    let mut voice_match = None;
    let handler = match handler {
        Handler::Plaud(mut starter) => {
            voice_match = starter.voice_match.take();
            Handler::Plaud(starter)
        }
        handler => handler,
    };
    let mut retry_input = None;
    let mut was_aec = false;
    let mut capture = match Capture::open_with_aec(aec_enabled.load(Ordering::Acquire)) {
        Ok((capture, active_aec)) => {
            was_aec = active_aec;
            aec_enabled.store(active_aec, Ordering::Release);
            if active_aec && !json {
                eprintln!(
                    "jimmy: acoustic echo cancellation active (PipeWire WebRTC AEC3 — cancels speaker/TV audio)"
                );
            }
            Some(capture)
        }
        Err(error) if !pipe => {
            retry_input = Some(retry_capture(&error));
            None
        }
        Err(error) => return Err(error),
    };
    let mut retry_output = None;
    let hold = Hold::default();
    let mut playback = match tts
        .is_some()
        .then(|| Playback::open_with(None, &hold))
        .transpose()
    {
        Ok(playback) => playback,
        Err(error) => {
            retry_output = Some(retry_playback(&error));
            None
        }
    };
    let cues = read_cues(cue_dir)?;
    settings.input_rate = capture.as_ref().map_or(INPUT_RATE, |c| c.rate);
    settings.echo_cancelled = was_aec;
    let mode = settings.mode;
    let ptt = mode == jimmy_proto::Mode::Ptt;
    let stt = Hearing {
        stt,
        log: std::env::var_os("JIMMY_HEARING_LOG").is_some(),
    };
    let mut session = Session::new(stt, LocalTts(tts), settings);
    let mut resampler = playback
        .as_ref()
        .map(|playback| Resampler::new(OUTPUT_RATE, playback.rate));
    let mut staged = Staged::default();
    let mut output_period = None;
    let playback_log = std::env::var_os("JIMMY_PLAYBACK_LOG").is_some();
    let stop = match &handler {
        Handler::Plaud(starter) => starter.stop.clone(),
        _ => Arc::new(AtomicBool::new(false)),
    };
    let mic_muted = match &handler {
        Handler::Plaud(starter) => starter.mic_muted.clone(),
        _ => Arc::new(AtomicBool::new(false)),
    };
    let signal = stop.clone();
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
    let (tx, rx) = mpsc::sync_channel(32);
    let active = match handler {
        Handler::None => ActiveHandler::None,
        Handler::Talk(agent) => {
            let tx = tx.clone();
            ActiveHandler::Talk(agent.start(
                mode,
                move |event| {
                    let _ = tx.send(Input::Event(event));
                },
                crate::talk::Terminal,
            ))
        }
        Handler::Plaud(starter) => {
            let tx = tx.clone();
            ActiveHandler::Plaud(Box::new(starter.start(mode, move |event| {
                let _ = tx.send(Input::Event(event));
            })))
        }
    };
    if pipe || ptt {
        let hold = hold.clone();
        thread::spawn(move || {
            let mut stdin = io::stdin().lock();
            loop {
                let mut line = Vec::new();
                match (&mut stdin).take(96_001).read_until(b'\n', &mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) if line.len() > 96_000 => {
                        let _ = tx.send(Input::Error("JSONL line exceeds 96000 bytes".into()));
                        break;
                    }
                    _ => {}
                }
                let event = if pipe {
                    match serde_json::from_slice::<ClientEvent>(&line) {
                        Ok(event) => {
                            // Go quiet now. The session may be in the middle of
                            // a transcription and only see this when it is done.
                            if stops_speech(&event) {
                                hold.set(true);
                            }
                            Input::Event(event)
                        }
                        Err(error) => Input::Error(error.to_string()),
                    }
                } else {
                    Input::Toggle
                };
                if tx.send(event).is_err() {
                    break;
                }
            }
        });
    }
    if json {
        let ready = session.poll().expect("session ready");
        print_json(&ready)?;
        active.event(&ready, None, None);
    }
    let mut holding = false;
    let mut eof = false;
    let mut was_muted = false;
    let mut was_hearing = false;
    let mut was_turn_open = false;
    let mut mic = [0; 1920];
    let mut mic_tap_resampler: Option<(u32, Resampler)> = None;
    let mut mic_tap_buf: Vec<i16> = Vec::new();
    let mut out = [0; 480];
    let mut playback_tag = 0u32;
    let mut playback_key = (session.turn(), session.playback_revision());
    // Started here, so that setting up is not taken for a stall.
    let mut pace = Pace::new();
    let mut storm = Storm::new(0);
    while !stop.load(Ordering::Relaxed) {
        if let Some(ready) = &voice_match {
            match ready.try_recv() {
                Ok(voice) => {
                    session.set_voice_match(Some(voice));
                    voice_match = None;
                }
                Err(TryRecvError::Disconnected) => voice_match = None,
                Err(TryRecvError::Empty) => {}
            }
        }
        let mut stopped = false;
        for _ in 0..32 {
            match rx.try_recv() {
                Ok(Input::Event(mut event)) => {
                    if let ClientEvent::Configure(config) = &mut event
                        && let Some(cap) = &capture
                    {
                        config.input_rate = Some(cap.rate);
                    }
                    stopped |= stops_speech(&event);
                    session.push_event(event);
                }
                Ok(Input::Toggle) => {
                    holding = !holding;
                    session.push_event(if holding {
                        ClientEvent::ListenStart
                    } else {
                        ClientEvent::ListenStop
                    });
                }
                Ok(Input::Error(error)) => print_json(&ServerEvent::error(
                    Some(session.turn()),
                    "invalid_event",
                    error,
                ))?,
                Err(TryRecvError::Disconnected) if pipe && !eof => {
                    eof = true;
                    session.push_event(ClientEvent::ListenStop);
                    session.push_event(ClientEvent::SpeakFlush { turn: None });
                    break;
                }
                Err(_) => break,
            }
        }
        let want_aec = aec_enabled.load(Ordering::Acquire);
        if want_aec != was_aec && !eof {
            // Drop old stream first so PipeWire AEC client tears down cleanly
            // before opening the replacement stream.
            capture = None;
            match Capture::open_with_aec(want_aec) {
                Ok((cap, active_aec)) => {
                    was_aec = active_aec;
                    aec_enabled.store(active_aec, Ordering::Release);
                    session.push_event(ClientEvent::Configure(Configure {
                        input_rate: Some(cap.rate),
                        echo_cancelled: Some(active_aec),
                        ..Configure::default()
                    }));
                    capture = Some(cap);
                    retry_input = None;
                    if !json {
                        eprintln!(
                            "jimmy: acoustic echo cancellation {}",
                            if active_aec {
                                "enabled (PipeWire WebRTC AEC3)"
                            } else {
                                "disabled (standard microphone)"
                            }
                        );
                    }
                }
                Err(error) => {
                    was_aec = false;
                    aec_enabled.store(false, Ordering::Release);
                    retry_input = Some(retry_capture(&error));
                }
            }
        }
        if capture.is_none() && !eof && retry_input.is_some_and(|at| Instant::now() >= at) {
            match Capture::open_with_aec(aec_enabled.load(Ordering::Acquire)) {
                Ok((cap, active_aec)) => {
                    was_aec = active_aec;
                    aec_enabled.store(active_aec, Ordering::Release);
                    session.push_event(ClientEvent::Configure(Configure {
                        input_rate: Some(cap.rate),
                        echo_cancelled: Some(active_aec),
                        ..Configure::default()
                    }));
                    capture = Some(cap);
                    retry_input = None;
                    eprintln!("jimmy: Input device restored.");
                }
                Err(_) => {
                    retry_input = Some(Instant::now() + INPUT_RETRY);
                }
            }
        }
        if playback.is_none() && !eof && retry_output.is_some_and(|at| Instant::now() >= at) {
            if let Ok(device) = Playback::open_with(output_period, &hold) {
                device.set_turn(playback_tag);
                resampler = Some(Resampler::new(OUTPUT_RATE, device.rate));
                storm = Storm::new(0);
                playback = Some(device);
            }
            // Give the reopened stream time to report an immediate device error
            // before announcing that the outage is over.
            retry_output = Some(Instant::now() + OUTPUT_RETRY);
        }
        if let Some(device) = &mut playback {
            let key = (session.turn(), session.playback_revision());
            if playback_key != key {
                playback_key = key;
                playback_tag = playback_tag.wrapping_add(1);
                device.set_turn(playback_tag);
                staged.clear();
                resampler = Some(Resampler::new(OUTPUT_RATE, device.rate));
            }
            // Synthesis runs ahead of the speaker: take everything it has made
            // until the playback queue is full.
            let queued = loop {
                match staged.send(device, playback_tag) {
                    Ok(true) => {}
                    Ok(false) => break Ok(true),
                    Err(error) => break Err(error),
                }
                // The end of a reply stays in the session until the queue has
                // played out, so `speak.end` and the follow-up window still
                // begin when the speaker goes quiet.
                if !session.speech_ready() && !device.idle() {
                    break Ok(false);
                }
                let count = session.pull_audio(&mut out);
                if count == 0 {
                    break Ok(false);
                }
                pace.produced(count);
                resampler
                    .as_mut()
                    .unwrap()
                    .push(&out[..count], &mut staged.pcm);
            };
            match queued {
                Ok(full) => {
                    let synthesizing = session.speech_ready();
                    pace.pass();
                    pace.update(synthesizing, full);
                    device.set_reserve(pace.reserve());
                    device.expect_more(synthesizing || !staged.is_empty());
                    if retry_output.is_some_and(|at| Instant::now() >= at) {
                        retry_output = None;
                        eprintln!("jimmy: Output device restored.");
                    }
                }
                Err(error) => {
                    playback = None;
                    staged.clear();
                    retry_output = Some(if retry_output.is_none() {
                        retry_playback(&error)
                    } else {
                        Instant::now() + OUTPUT_RETRY
                    });
                }
            }
        }
        if playback.is_none() && retry_output.is_some() {
            session.playback_failed();
        }
        if stopped {
            // The session has seen the stop. If it took it, the queue was
            // dropped above. If the stop was for an older turn, speech goes on.
            hold.set(false);
        }
        // Between replies, give a device that keeps running dry a longer buffer.
        if let Some(device) = &playback
            && storm.seen(device.stats().xruns)
            && !session.is_speaking()
            && staged.is_empty()
            && device.idle()
            && let Some(period) = device.longer_period()
            && let Ok(longer) = Playback::open_with(Some(period), &hold)
        {
            eprintln!("jimmy: The output device kept running dry. Using a {period} frame period.");
            longer.set_turn(playback_tag);
            resampler = Some(Resampler::new(OUTPUT_RATE, longer.rate));
            storm = Storm::new(0);
            output_period = Some(period);
            playback = Some(longer);
        }
        while let Some(event) = session.poll() {
            match &event {
                ServerEvent::SpeechStart { .. }
                    if active.is_plaud()
                        && cue_enabled.load(Ordering::Acquire)
                        && !session.is_speaking()
                        && let Some(device) = playback.as_ref() =>
                {
                    let key = (session.turn(), session.playback_revision());
                    if playback_key != key {
                        playback_key = key;
                        playback_tag = playback_tag.wrapping_add(1);
                        device.set_turn(playback_tag);
                        staged.clear();
                        resampler = Some(Resampler::new(OUTPUT_RATE, device.rate));
                    }
                    if staged.is_empty() {
                        let mut cue_resampler = Resampler::new(OUTPUT_RATE, device.rate);
                        cue_resampler.push(&listening_cue, &mut staged.pcm);
                        cue_resampler.finish(&mut staged.pcm);
                    }
                }
                ServerEvent::Cue { id, .. } => {
                    if let Some(pcm) = cues.get(id) {
                        let Some(device) = playback.as_ref() else {
                            print_json(&ServerEvent::error(
                                Some(session.turn()),
                                "audio_output",
                                "Cannot play cue while the output device is unavailable",
                            ))?;
                            continue;
                        };
                        let mut cue_resampler = Resampler::new(OUTPUT_RATE, device.rate);
                        cue_resampler.push(pcm, &mut staged.pcm);
                        cue_resampler.finish(&mut staged.pcm);
                    } else if pipe {
                        print_json(&ServerEvent::error(
                            Some(session.turn()),
                            "unknown_cue",
                            format!("Unknown cue {id}"),
                        ))?;
                        continue;
                    }
                }
                ServerEvent::Final { transcript, .. } if !json && active.is_none() => {
                    println!("{}", transcript.text)
                }
                ServerEvent::Error { message, .. } if !json => eprintln!("{message}"),
                ServerEvent::SpeakEnd { turn, reason } if playback_log => {
                    if let Some(device) = &playback {
                        let stats = device.stats();
                        eprintln!(
                            "jimmy: playback turn={turn} end={reason:?} underruns={} stretched_ms={} \
                             device_xruns={} period={} rate={} speed={:.2} stall_ms={:.0} \
                             reserve_ms={:.0} capture_lost_ms={} capture_xruns={}",
                            stats.underruns,
                            stats.stretched * 1_000 / device.rate as usize,
                            stats.xruns,
                            stats.period,
                            device.rate,
                            pace.speed,
                            pace.stall * 1_000.0,
                            pace.reserve() * 1_000.0,
                            capture
                                .as_ref()
                                .map_or(0, |c| c.lost() * 1_000 / c.rate as usize),
                            capture.as_ref().map_or(0, Capture::xruns),
                        );
                    }
                }
                _ => {}
            }
            if json {
                print_json(&event)?;
            }
            let audio = if active.is_plaud()
                && let ServerEvent::Final { turn, .. } = &event
            {
                session
                    .take_last_audio()
                    .and_then(|(t, pcm)| (t == *turn).then_some(pcm))
            } else {
                None
            };
            let info = matches!(event, ServerEvent::Final { .. })
                .then(|| session.take_turn_info())
                .flatten();
            active.event(&event, audio, info);
        }
        if eof
            && !session.is_speaking()
            && staged.is_empty()
            && playback.as_ref().is_none_or(Playback::idle)
        {
            break;
        }
        // The microphone comes last. Hearing can mean a transcription, which
        // keeps this thread for a while, and a stop that arrived meanwhile
        // should be the first thing dealt with after it.
        let mut mic_full = false;
        let muted = mic_muted.load(Ordering::Acquire);
        if muted && !was_muted {
            session.push_event(ClientEvent::Cancel { turn: None });
        }
        was_muted = muted;
        if !eof
            && let Some(cap) = &mut capture
        {
            match cap.read(&mut mic) {
                Ok(frames) => {
                    mic_full = frames == mic.len();
                    if !muted {
                        session.push_audio(&mic[..frames]);
                    }
                    if frames > 0
                        && let Some(tap) = &mic_tap
                        && tap.is_active()
                    {
                        if muted {
                            // Keep mic track strictly time-aligned with system loopback during mutes.
                            let silence_16k =
                                (frames * INPUT_RATE as usize) / (cap.rate as usize).max(1);
                            mic_tap_buf.clear();
                            mic_tap_buf.resize(silence_16k, 0);
                            tap.push_16k(&mic_tap_buf);
                        } else if cap.rate == INPUT_RATE {
                            tap.push_16k(&mic[..frames]);
                        } else {
                            let (_, resamp) = match &mut mic_tap_resampler {
                                Some(pair) if pair.0 == cap.rate => pair,
                                slot => slot.insert((cap.rate, Resampler::new(cap.rate, INPUT_RATE))),
                            };
                            mic_tap_buf.clear();
                            resamp.push(&mic[..frames], &mut mic_tap_buf);
                            tap.push_16k(&mic_tap_buf);
                        }
                    }
                }
                Err(error) if !pipe => {
                    capture = None;
                    retry_input = Some(retry_capture(&error));
                }
                Err(error) => return Err(error),
            }
        }
        while let Some(note) = session.take_note() {
            if active.is_plaud() {
                eprintln!("jimmy: {note}");
            }
        }
        let hearing_now = !muted && session.is_hearing_speech();
        let turn_open_now = !muted && session.is_turn_open();
        if hearing_now != was_hearing || turn_open_now != was_turn_open {
            was_hearing = hearing_now;
            was_turn_open = turn_open_now;
            active.mic_state_changed(hearing_now, turn_open_now);
        }
        if session.take_chunk_heard()
            && active.is_plaud()
            && !muted
            && cue_enabled.load(Ordering::Acquire)
            && !session.is_speaking()
            && staged.is_empty()
            && let Some(device) = playback.as_ref()
        {
            let key = (session.turn(), session.playback_revision());
            if playback_key != key {
                playback_key = key;
                playback_tag = playback_tag.wrapping_add(1);
                device.set_turn(playback_tag);
                staged.clear();
                resampler = Some(Resampler::new(OUTPUT_RATE, device.rate));
            }
            let mut cue_resampler = Resampler::new(OUTPUT_RATE, device.rate);
            cue_resampler.push(&chunk_heard_cue, &mut staged.pcm);
            cue_resampler.finish(&mut staged.pcm);
        }
        if !mic_full {
            thread::sleep(POLL);
        }
    }
    Ok(())
}

fn stops_speech(event: &ClientEvent) -> bool {
    matches!(
        event,
        ClientEvent::SpeakStop { .. } | ClientEvent::Cancel { .. }
    )
}

fn retry_capture(error: &anyhow::Error) -> Instant {
    eprintln!(
        "jimmy: {error}
jimmy: Retrying microphone capture."
    );
    Instant::now() + INPUT_RETRY
}

fn retry_playback(error: &anyhow::Error) -> Instant {
    eprintln!(
        "jimmy: {error}
jimmy: Still listening and retrying playback."
    );
    Instant::now() + OUTPUT_RETRY
}

/// Synthesizes a subtle, warm two-note rising sine chime (~72 ms at 24 kHz)
/// played when Jimmy starts actively listening/transcribing so the user gets
/// gentle confirmation without startling volume or speech-like formants.
fn synthesize_listening_cue() -> Vec<i16> {
    let sample_rate = OUTPUT_RATE as f32;
    let note1_len = (0.032 * sample_rate) as usize;
    let gap_len = (0.008 * sample_rate) as usize;
    let note2_len = (0.042 * sample_rate) as usize;
    let mut pcm = Vec::with_capacity(note1_len + gap_len + note2_len);
    let push_tone = |buf: &mut Vec<i16>, freq_hz: f32, len: usize, gain: f32| {
        for i in 0..len {
            let t = i as f32 / sample_rate;
            let phase = i as f32 / len as f32;
            // Smooth raised-cosine (Hann) envelope eliminates start/end clicks.
            let env = 0.5 * (1.0 - (std::f32::consts::TAU * phase).cos());
            let wave = (std::f32::consts::TAU * freq_hz * t).sin()
                + 0.20 * (std::f32::consts::TAU * freq_hz * 2.0 * t).sin();
            let sample = (wave * env * gain * i16::MAX as f32)
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            buf.push(sample);
        }
    };
    push_tone(&mut pcm, 523.25, note1_len, 0.125); // soft C5
    pcm.extend(std::iter::repeat_n(0i16, gap_len));
    push_tone(&mut pcm, 783.99, note2_len, 0.14); // soft G5
    pcm
}

/// Synthesizes a quick, warm single-tone courtesy "boop" (~65 ms at 24 kHz)
/// played ~600 ms after the user stops speaking once that chunk is transcribed,
/// letting them know Jimmy heard them while it waits out the rest of the pause
/// window in case they add more.
fn synthesize_chunk_heard_cue() -> Vec<i16> {
    let sample_rate = OUTPUT_RATE as f32;
    let len = (0.065 * sample_rate) as usize;
    let mut pcm = Vec::with_capacity(len);
    let mut phase = 0.0f32;
    let attack = (0.008 * sample_rate) as usize;
    for i in 0..len {
        let frac = i as f32 / len as f32;
        // Subtle warm pitch settle (600 Hz -> 545 Hz) like a soft marimba pop.
        let freq_hz = 600.0 - 55.0 * frac;
        phase += std::f32::consts::TAU * freq_hz / sample_rate;
        let env = if i < attack {
            0.5 * (1.0 - (std::f32::consts::PI * i as f32 / attack as f32).cos())
        } else {
            let decay_frac = (i - attack) as f32 / (len - attack) as f32;
            0.5 * (1.0 + (std::f32::consts::PI * decay_frac).cos())
        };
        let wave = phase.sin() + 0.12 * (2.0 * phase).sin();
        let sample = (wave * env * 0.165 * i16::MAX as f32)
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        pcm.push(sample);
    }
    pcm
}

fn read_cues(dir: Option<&Path>) -> Result<HashMap<String, Vec<i16>>> {
    let mut cues = HashMap::new();
    if let Some(dir) = dir {
        for file in fs::read_dir(dir)? {
            let path = file?.path();
            if path.extension().is_some_and(|ext| ext == "wav")
                && let Some(id) = path.file_stem().and_then(|name| name.to_str())
            {
                ensure!(
                    cues.len() < 128 && path.metadata()?.len() <= 2_000_000,
                    "Cue cache exceeds limits"
                );
                cues.insert(
                    id.into(),
                    jimmy_audio::read_wav(File::open(&path)?, OUTPUT_RATE)?,
                );
            }
        }
    }
    Ok(cues)
}

pub fn say(tts: &mut impl Tts, text: &str, speech: &Speech) -> Result<()> {
    let mut device = Playback::open()?;
    let text = jimmy_core::speech_text(text);
    ensure!(!text.is_empty(), "Speech input contains no speakable text");
    let mut stream = tts.start(&text, speech).map_err(anyhow::Error::msg)?;
    let mut resampler = Resampler::new(OUTPUT_RATE, device.rate);
    let mut pcm = Vec::new();
    let mut pace = Pace::new();
    device.expect_more(true);
    loop {
        pcm.clear();
        match stream.next_frame().map_err(anyhow::Error::msg)? {
            AudioStep::Frame(frame) => {
                pace.produced(frame.len());
                resampler.push(&frame, &mut pcm)
            }
            AudioStep::Pending => {
                pace.update(true, false);
                device.set_reserve(pace.reserve());
                thread::sleep(POLL);
                continue;
            }
            AudioStep::Done => break,
        }
        send_to_device(&mut device, &pcm)?;
    }
    resampler.finish(&mut pcm);
    send_to_device(&mut device, &pcm)?;
    device.expect_more(false);
    while !device.idle() {
        device.check()?;
        thread::sleep(POLL);
    }
    device.check()
}

fn send_to_device(device: &mut Playback, mut pcm: &[i16]) -> Result<()> {
    while !pcm.is_empty() {
        let count = device.write(0, pcm)?;
        pcm = &pcm[count..];
        if !pcm.is_empty() {
            thread::sleep(POLL);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_grows_with_the_synthesis_shortfall_and_with_stalls() {
        let mut pace = Pace::new();
        assert!((pace.reserve() - 0.25).abs() < 1e-6);
        // Faster than speaking needs no more than the floor.
        pace.measured(1.6);
        assert!((pace.reserve() - 0.25).abs() < 1e-6);
        // 80% of speaking speed loses a second over a five second phrase.
        pace.speed = 0.8;
        assert!((pace.reserve() - 1.25).abs() < 1e-3);
        // A queue that filled up proves synthesis is ahead.
        pace.update(true, true);
        assert!((pace.reserve() - 0.25).abs() < 1e-6);

        // A pass that comes 400 ms late raises the reserve by that much at once.
        pace.passed = Instant::now() - Duration::from_millis(400);
        pace.pass();
        assert!((0.65..0.7).contains(&pace.reserve()), "{}", pace.reserve());
        // Prompt passes let it fade, slowly.
        for _ in 0..3 {
            pace.passed = Instant::now() - Duration::from_millis(5);
            pace.pass();
        }
        assert!((0.64..0.7).contains(&pace.reserve()), "{}", pace.reserve());
    }

    #[test]
    fn a_device_that_underruns_every_cycle_is_told_apart_from_a_busy_moment() {
        let second = |storm: &mut Storm, xruns| {
            storm.since = Instant::now() - Duration::from_secs(1);
            storm.seen(xruns)
        };
        let mut storm = Storm::new(0);
        assert!(!storm.seen(100), "less than a second has passed");
        // A burst in one second, then quiet.
        assert!(!second(&mut storm, 9));
        assert!(!second(&mut storm, 10));
        // Six a second, as a sink that takes 8192 frames from a shorter buffer.
        assert!(!second(&mut storm, 16));
        assert!(second(&mut storm, 22));
    }

    #[test]
    fn synthesis_speed_is_measured_over_at_least_a_second() {
        let mut pace = Pace::new();
        pace.produced(1_920);
        assert_eq!(pace.samples, 0, "the first frame only starts the clock");
        pace.produced(12_000);
        pace.update(true, false);
        assert!((pace.speed - 1.0).abs() < 1e-6, "too early to judge");
        // Half a second of speech in a little over a second.
        pace.since = Some(Instant::now() - Duration::from_millis(1_000));
        pace.update(true, false);
        assert!((0.70..0.76).contains(&pace.speed), "{}", pace.speed);
        assert_eq!(pace.samples, 0);
        // Between replies the clock stops.
        pace.update(false, false);
        assert!(pace.since.is_none());
    }

    #[test]
    fn listening_cue_is_subtle_bounded_and_click_free() {
        let cue = synthesize_listening_cue();
        assert!(cue.len() > 1_000 && cue.len() < 3_000);
        let peak = cue.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        assert!(peak > 1_000 && peak < 6_000, "unexpected cue peak: {peak}");
        assert!(cue.first().copied().unwrap_or(999).abs() < 50);
        assert!(cue.last().copied().unwrap_or(999).abs() < 50);

        let heard = synthesize_chunk_heard_cue();
        assert!(heard.len() > 1_000 && heard.len() < 2_500);
        let heard_peak = heard.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        assert!(
            heard_peak > 2_000 && heard_peak < 6_500,
            "unexpected chunk_heard cue peak: {heard_peak}"
        );
        assert!(heard.first().copied().unwrap_or(999).abs() < 50);
        assert!(heard.last().copied().unwrap_or(999).abs() < 50);
    }
}
