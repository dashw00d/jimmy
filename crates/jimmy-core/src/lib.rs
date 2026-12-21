//! Synchronous voice turn state machine, shared by native and browser hosts.
mod resample;
mod text;
mod vad;

pub use resample::Resampler;
pub use text::speech_text;
pub use vad::{EnergyVad, filter_hallucination};

use jimmy_proto::{
    ClientEvent, Codec, Configure, EndReason, INPUT_RATE, Mode, OUTPUT_RATE, PROTOCOL, ServerEvent,
    Transcript, Turn, Word,
};
use std::collections::VecDeque;
use text::Chunker;

const FRAME: usize = 320;
const PRE_ROLL: usize = 4_800;
const DEFAULT_MAX_UTTERANCE_SECS: u32 = 25;
const MAX_QUEUED_TEXT: usize = 64 * 1024;
/// Silence after a bare wake phrase that Jimmy waits through for the command
/// when it will not speak a wake reply.
const COMMAND_WAIT_MS: u32 = 3_000;
const WAKE_REPLIES: &[&str] = &["What's up?", "How can I help?", "Go ahead.", "I'm here."];

#[derive(Debug, Default, Clone)]
pub struct Recognition {
    pub language: Option<String>,
    pub keywords: Vec<String>,
}

pub trait Stt {
    fn model_name(&self) -> &str {
        "whistle"
    }

    fn max_chunk_secs(&self) -> usize {
        25
    }

    fn transcribe(&mut self, audio: &[i16], options: &Recognition) -> Result<Transcript, String>;

    /// Busy shared runtimes may skip a speculative pass. Finals still call transcribe.
    fn try_partial(
        &mut self,
        audio: &[i16],
        options: &Recognition,
    ) -> Result<Option<Transcript>, String> {
        self.transcribe(audio, options).map(Some)
    }
}

#[derive(Debug, Clone)]
pub struct Speech {
    pub voice: Option<String>,
    pub rate: f32,
}

pub enum AudioStep {
    Pending,
    Frame(Vec<i16>),
    Done,
}

pub trait AudioStream {
    fn next_frame(&mut self) -> Result<AudioStep, String>;
}

pub trait Tts {
    fn available(&self) -> bool {
        true
    }

    fn start(&mut self, text: &str, options: &Speech) -> Result<Box<dyn AudioStream>, String>;
    fn voices(&self) -> Vec<String> {
        Vec::new()
    }
}

pub trait Vad {
    fn speech(&mut self, frame: &[i16]) -> bool;
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub mode: Mode,
    pub wake: String,
    pub wake_reply: bool,
    pub endpoint_ms: u32,
    pub followup_ms: u32,
    pub partial_ms: u32,
    /// Interval between speculative wake-phrase checks while waiting for a wake word (ms).
    pub wake_pass_ms: u32,
    /// Maximum length of a single utterance before rollover/finalization (seconds).
    pub max_utterance_secs: u32,
    /// When true, retains the 16 kHz mono PCM of the most recent finalized turn
    /// so callers (such as local Plaud mode) can retrieve it via `take_last_audio`.
    pub retain_audio: bool,
    /// Quiet guard window (ms) after TTS finishes (`SpeakEnd`) during which speaker/Bluetooth
    /// echo tail is ignored (only when `!echo_cancelled` and not in PTT).
    pub post_speak_guard_ms: u32,
    /// Optional trailing end-of-turn stop phrases (e.g. `["over"]`). When detected at the
    /// end of an utterance after a brief 700 ms pause, the phrase is stripped and the turn
    /// finalizes immediately without waiting for the full `endpoint_ms`.
    pub stop_words: Vec<String>,
    pub input_rate: u32,
    pub output_codec: Codec,
    pub opus_supported: bool,
    pub echo_cancelled: bool,
    pub recognition: Recognition,
    pub voice: Option<String>,
    pub rate: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: Mode::Wake,
            wake: "hey jimmy".into(),
            wake_reply: true,
            endpoint_ms: 600,
            followup_ms: 8_000,
            partial_ms: 300,
            wake_pass_ms: 400,
            max_utterance_secs: DEFAULT_MAX_UTTERANCE_SECS,
            retain_audio: false,
            post_speak_guard_ms: 0,
            stop_words: Vec::new(),
            input_rate: INPUT_RATE,
            output_codec: Codec::Pcm16,
            opus_supported: false,
            echo_cancelled: false,
            recognition: Recognition::default(),
            voice: None,
            rate: 1.0,
        }
    }
}

struct Utterance {
    audio: Vec<i16>,
    elapsed: usize,
    silence: usize,
    next_pass: usize,
    wake_required: bool,
    wake_match: Option<(String, f32)>,
    /// Silence heard since a bare wake phrase while waiting for the command.
    /// Those frames are not kept, so the command follows the phrase closely.
    awaiting_command: Option<usize>,
    waited: bool,
    agreement: Agreement,
    rms_sum: f64,
    rms_frames: usize,
    /// Smoothed peak RMS of active speech in this utterance.
    peak_rms: f32,
    /// Peak active RMS of the foreground speaker once a wake phrase matched, used
    /// so a much quieter background talker cannot hold the turn open past the command.
    fg_level: Option<f32>,
    /// True after a wake match while no post-wake command words have been spoken yet,
    /// so bare "Hey Jimmy" gets a snappy wake reply even when `endpoint_ms` is long.
    bare_wake_pending: bool,
    /// Sample offset where the matched wake phrase ended within `audio`.
    wake_end_samples: usize,
    /// Remaining follow-up window saved when a follow-up utterance starts, restored
    /// if the utterance turns out to be empty noise/reverb so stray clicks never kill
    /// the user's response window.
    followup_remaining: usize,
    /// True when this utterance started inside an open wake-mode follow-up window.
    followup_turn: bool,
    /// True once a short follow-up pause has been checked for a bare wake phrase.
    followup_wake_checked: bool,
    /// True once we've checked for a trailing stop word during the current silence pause.
    stop_word_checked: bool,
}

impl Utterance {
    fn new(audio: Vec<i16>, wake_required: bool, partial_ms: u32) -> Self {
        Self {
            audio,
            elapsed: 0,
            silence: 0,
            next_pass: samples(if wake_required { 800 } else { partial_ms }),
            wake_required,
            wake_match: None,
            awaiting_command: None,
            waited: false,
            agreement: Agreement::default(),
            rms_sum: 0.0,
            rms_frames: 0,
            peak_rms: 0.0,
            fg_level: None,
            bare_wake_pending: false,
            wake_end_samples: 0,
            followup_remaining: 0,
            followup_turn: false,
            followup_wake_checked: false,
            stop_word_checked: false,
        }
    }

    fn active_rms(&self) -> f32 {
        if self.rms_frames == 0 {
            return 50.0;
        }
        ((self.rms_sum / self.rms_frames as f64) as f32).max(50.0)
    }

    fn is_foreground(&self, rms: f32) -> bool {
        self.fg_level.is_none_or(|fg| rms >= fg * 0.13)
    }

    fn command_words(&self, transcript: &Transcript) -> Vec<Word> {
        let mut words = word_list(transcript);
        if let Some((phrase, end)) = &self.wake_match {
            // Drop the wake phrase and anything said before it. A later
            // occurrence of the phrase belongs to the command.
            let count = find_wake(phrase, &words)
                .filter(|matched| words[matched.index].start <= *end)
                .map_or_else(
                    || {
                        words
                            .iter()
                            .take_while(|word| (word.start + word.end) * 0.5 < *end)
                            .count()
                    },
                    |matched| matched.index + matched.count,
                );
            words.drain(..count);
        }
        words
    }
}

#[derive(Default)]
struct Agreement {
    committed: Vec<Word>,
    previous: Vec<Word>,
}

impl Agreement {
    fn tail(&self, mut words: Vec<Word>) -> Vec<Word> {
        let same_prefix = words.len() >= self.committed.len()
            && words
                .iter()
                .zip(&self.committed)
                .all(|(a, b)| normalized(&a.text) == normalized(&b.text));
        let skipped = if same_prefix {
            self.committed.len()
        } else {
            let end = self.committed.last().map_or(0.0, |word| word.end);
            words
                .iter()
                .take_while(|word| (word.start + word.end) * 0.5 < end)
                .count()
        };
        words.drain(..skipped);
        words
    }

    fn update(&mut self, words: Vec<Word>) -> String {
        let mut tail = self.tail(words);
        let stable = tail
            .iter()
            .zip(&self.previous)
            .take_while(|(a, b)| normalized(&a.text) == normalized(&b.text))
            .count();
        self.committed.extend(tail.drain(..stable));
        self.previous = tail;
        words_text(&self.previous)
    }

    fn finish(self, words: Vec<Word>) -> Vec<Word> {
        let tail = self.tail(words);
        self.committed.into_iter().chain(tail).collect()
    }
}

enum SpeakItem {
    Text(String, Speech),
    Cue(String),
}

struct WaitSilence {
    silence: usize,
    /// Typical active RMS of the background speech that triggered suppression.
    level: f32,
    /// Consecutive voiced frames substantially louder than `level`.
    surge: u8,
}

pub struct Session<S, T, V = EnergyVad> {
    stt: S,
    tts: T,
    vad: V,
    settings: Settings,
    events: VecDeque<ServerEvent>,
    input: Resampler,
    frame: Vec<i16>,
    pre_roll: VecDeque<i16>,
    utterance: Option<Utterance>,
    wait_silence: Option<WaitSilence>,
    ptt: bool,
    turn: Turn,
    open: bool,
    reserved_turn: bool,
    playback_revision: u32,
    followup: usize,
    echo_guard: usize,
    /// Smoothed peak RMS of the user who woke Jimmy, used to keep a quieter
    /// distant TV or background talker from hijacking the follow-up window.
    speaker_level: Option<f32>,
    next_wake_reply: usize,
    /// Normalized words of the reply currently playing via TTS, used by the
    /// double-locked AEC barge-in guard to reject residual speaker echo.
    spoken_text: String,
    chunker: Chunker,
    queued_text: usize,
    speak: VecDeque<SpeakItem>,
    stream: Option<Box<dyn AudioStream>>,
    output: VecDeque<i16>,
    speaking: bool,
    flush: bool,
    last_audio: Option<(Turn, Vec<i16>)>,
}

impl<S: Stt, T: Tts> Session<S, T> {
    pub fn new(stt: S, tts: T, settings: Settings) -> Self {
        Self::with_vad(stt, tts, EnergyVad::default(), settings)
    }
}

impl<S: Stt, T: Tts, V: Vad> Session<S, T, V> {
    pub fn with_vad(stt: S, tts: T, vad: V, settings: Settings) -> Self {
        let mut models = vec![stt.model_name().into()];
        if tts.available() {
            models.push("phonon-31m-en".into());
        }
        let ready = ServerEvent::Ready {
            turn: 0,
            protocol: PROTOCOL,
            models,
            voices: tts.voices(),
            sample_rates: [INPUT_RATE, OUTPUT_RATE],
        };
        let input = Resampler::new(settings.input_rate, INPUT_RATE);
        Self {
            stt,
            tts,
            vad,
            settings,
            events: VecDeque::from([ready]),
            input,
            frame: Vec::new(),
            pre_roll: VecDeque::with_capacity(PRE_ROLL),
            utterance: None,
            wait_silence: None,
            ptt: false,
            turn: 0,
            open: false,
            reserved_turn: false,
            playback_revision: 0,
            followup: 0,
            echo_guard: 0,
            speaker_level: None,
            next_wake_reply: 0,
            spoken_text: String::new(),
            chunker: Chunker::default(),
            queued_text: 0,
            speak: VecDeque::new(),
            stream: None,
            output: VecDeque::new(),
            speaking: false,
            flush: false,
            last_audio: None,
        }
    }

    pub fn turn(&self) -> Turn {
        self.turn
    }
    pub fn playback_revision(&self) -> u32 {
        self.playback_revision
    }

    pub fn codec(&self) -> Codec {
        self.settings.output_codec
    }

    /// Takes the retained 16 kHz mono PCM audio for the most recently finalized
    /// turn (populated only when `Settings::retain_audio` is true).
    pub fn take_last_audio(&mut self) -> Option<(Turn, Vec<i16>)> {
        self.last_audio.take()
    }

    pub fn push_audio(&mut self, input: &[i16]) {
        let mut frames = std::mem::take(&mut self.frame);
        self.input.push(input, &mut frames);
        let (chunks, remainder) = frames.as_chunks::<FRAME>();
        for frame in chunks {
            self.on_frame(frame);
        }
        let rest = remainder.len();
        let start = frames.len() - rest;
        frames.copy_within(start.., 0);
        frames.truncate(rest);
        self.frame = frames;
    }

    pub fn push_event(&mut self, event: ClientEvent) {
        match event {
            ClientEvent::Configure(config) => self.configure(config),
            ClientEvent::ListenStart if !self.ptt => {
                if self.open {
                    self.cancel();
                }
                self.pre_roll.clear();
                self.wait_silence = None;
                self.ptt = true;
                self.open_turn();
                self.start_speech(false);
            }
            ClientEvent::ListenStop => {
                self.ptt = false;
                // Preserve the last sub-frame when a push-to-talk edge lands between PCM frames.
                if let Some(utterance) = &mut self.utterance {
                    self.input.finish(&mut self.frame);
                    utterance.audio.append(&mut self.frame);
                }
                self.finish_speech(false);
            }
            ClientEvent::SpeakAppend { text, turn } if self.accepts(turn) && !text.is_empty() => {
                if self.queued_text + self.chunker.buffered() + text.len() > MAX_QUEUED_TEXT {
                    self.error("queue_full", "Speech queue is full");
                    return;
                }
                self.open_turn();
                self.flush = false;
                self.chunker.append(&text);
                self.enqueue_text(false);
            }
            ClientEvent::SpeakFlush { turn } if self.accepts(turn) => {
                self.enqueue_text(true);
                self.flush = true;
            }
            ClientEvent::SpeakStop { turn } if self.accepts(turn) => {
                if self.is_speaking() || self.chunker.buffered() > 0 {
                    self.end_speak(EndReason::Cancelled);
                    if !self.settings.echo_cancelled {
                        self.listen_afresh();
                    }
                }
                self.clear_speech();
            }
            ClientEvent::CuePlay { id, turn } if self.accepts(turn) => {
                if id.is_empty() || id.len() > 128 || self.speak.len() >= 256 {
                    self.error("invalid_cue", "Cue ID or queue is out of bounds");
                    return;
                }
                self.open_turn();
                self.enqueue_text(true);
                self.speak.push_back(SpeakItem::Cue(id));
                self.flush = true;
            }
            ClientEvent::Cancel { turn } if self.accepts(turn) => self.cancel(),
            _ => {}
        }
    }

    pub fn poll(&mut self) -> Option<ServerEvent> {
        self.events.pop_front()
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking || !self.speak.is_empty()
    }

    /// True only while TTS audio is actively synthesizing or playing out right now
    /// (false during the silent LLM-thinking gap after a 1-word ack before flush).
    fn is_actively_playing(&self) -> bool {
        self.speaking
            && (self.stream.is_some() || !self.output.is_empty() || !self.speak.is_empty())
    }

    /// Whether `pull_audio` has speech to give or to wait for. When it does
    /// not, the next pull moves on: it ends a flushed reply or reaches a cue.
    /// A host that queues speech ahead of the speaker holds that pull back
    /// until its queue has played out.
    pub fn speech_ready(&self) -> bool {
        self.stream.is_some()
            || !self.output.is_empty()
            || matches!(self.speak.front(), Some(SpeakItem::Text(..)))
    }

    /// Retire a failed reply while keeping any active microphone turn open.
    pub fn playback_failed(&mut self) {
        if self.is_speaking() || self.chunker.buffered() > 0 {
            self.error("audio_output", "Playback is unavailable");
            self.end_speak(EndReason::Error);
            self.clear_speech();
            self.open = self.utterance.is_some() || self.ptt;
        }
    }

    pub fn pull_audio(&mut self, out: &mut [i16]) -> usize {
        if out.is_empty() {
            return 0;
        }
        if self.output.is_empty() {
            if self.stream.is_none() {
                match self.speak.pop_front() {
                    Some(SpeakItem::Text(text, options)) => {
                        self.queued_text -= text.len();
                        match self.tts.start(&text, &options) {
                            Ok(stream) => {
                                self.stream = Some(stream);
                                if !self.speaking {
                                    self.speaking = true;
                                    self.events.push_back(ServerEvent::SpeakStart {
                                        turn: self.turn,
                                        sample_rate: OUTPUT_RATE,
                                        codec: self.codec(),
                                    });
                                }
                            }
                            Err(error) => {
                                self.speech_error(error);
                                return 0;
                            }
                        }
                    }
                    Some(SpeakItem::Cue(id)) => {
                        if self.speaking {
                            self.end_speak(EndReason::Done);
                        }
                        self.events.push_back(ServerEvent::Cue {
                            turn: self.turn,
                            id,
                        });
                        return 0;
                    }
                    None => {
                        if self.speaking && self.flush {
                            self.end_speak(EndReason::Done);
                            self.open = self.utterance.is_some() || self.ptt;
                            self.chunker = Chunker::default();
                        }
                        return 0;
                    }
                }
            }
            match self.stream.as_mut().expect("active synthesis").next_frame() {
                Ok(AudioStep::Frame(frame)) => self.output.extend(frame),
                Ok(AudioStep::Pending) => return 0,
                Ok(AudioStep::Done) => {
                    self.stream = None;
                    return 0;
                }
                Err(error) => {
                    self.speech_error(error);
                    return 0;
                }
            }
        }
        let count = out.len().min(self.output.len());
        for (target, sample) in out.iter_mut().zip(self.output.drain(..count)) {
            *target = sample;
        }
        count
    }

    fn configure(&mut self, c: Configure) {
        let invalid = c
            .rate
            .is_some_and(|rate| !rate.is_finite() || !(0.5..=2.0).contains(&rate))
            || c.input_rate
                .is_some_and(|rate| !(8_000..=192_000).contains(&rate))
            || c.endpoint_ms.is_some_and(|ms| !(100..=10_000).contains(&ms))
            || c.followup_ms.is_some_and(|ms| ms > 60_000)
            || c.wake
                .as_ref()
                .is_some_and(|wake| wake.len() > 128 || normalized(wake).is_empty())
            || c.keywords
                .as_ref()
                .is_some_and(|keys| keys.len() > 128 || keys.iter().any(|k| k.len() > 256))
            || c.output_codec == Some(Codec::Opus) && !self.settings.opus_supported
            || c.output_codec
                .is_some_and(|codec| codec != self.codec() && self.speaking);
        if invalid {
            self.error("invalid_config", "Unsupported session configuration");
            return;
        }
        if let Some(mode) = c.mode
            && mode != self.settings.mode
        {
            if self.utterance.is_some() {
                self.finish_speech(false);
            }
            self.ptt = false;
            self.pre_roll.clear();
            self.wait_silence = None;
            self.settings.mode = mode;
        }
        if let Some(rate) = c.input_rate
            && rate != self.settings.input_rate
        {
            self.input = Resampler::new(rate, INPUT_RATE);
            self.frame.clear();
            self.settings.input_rate = rate;
        }
        if let Some(wake) = c.wake {
            self.settings.wake = wake;
        }
        if let Some(enabled) = c.wake_reply {
            self.settings.wake_reply = enabled;
        }
        if let Some(ms) = c.endpoint_ms {
            self.settings.endpoint_ms = ms;
        }
        if let Some(ms) = c.followup_ms {
            self.settings.followup_ms = ms;
            self.followup = self.followup.min(samples(ms));
        }
        if let Some(language) = c.language {
            self.settings.recognition.language =
                (!language.is_empty() && language != "auto").then_some(language);
        }
        if let Some(keywords) = c.keywords {
            self.settings.recognition.keywords = keywords;
        }
        if let Some(voice) = c.voice {
            self.settings.voice = (!voice.is_empty()).then_some(voice);
        }
        if let Some(rate) = c.rate {
            self.settings.rate = rate;
        }
        if let Some(codec) = c.output_codec {
            self.settings.output_codec = codec;
        }
        if let Some(echo_cancelled) = c.echo_cancelled {
            self.settings.echo_cancelled = echo_cancelled;
        }
    }

    fn on_frame(&mut self, frame: &[i16]) {
        if self.echo_guard > 0 {
            self.echo_guard = self.echo_guard.saturating_sub(FRAME);
            if !self.ptt && self.utterance.is_none() {
                self.pre_roll.clear();
                return;
            }
        }
        if self.speaking
            && !self.settings.echo_cancelled
            && !self.ptt
            && self
                .utterance
                .as_ref()
                .is_some_and(|u| !u.wake_required)
        {
            // Never record Jimmy's own TTS speaker output into an already-open
            // non-wake utterance (prevents self-echo contaminating transcripts).
            return;
        }
        let voiced = self.vad.speech(frame);
        let followup = self.followup > 0;
        self.followup = self.followup.saturating_sub(FRAME);
        if let Some(wait) = &mut self.wait_silence {
            let mut breakout = false;
            if voiced {
                wait.silence = 0;
                let rms = frame_rms(frame);
                if rms > wait.level * 3.2 {
                    wait.surge = wait.surge.saturating_add(1);
                    if wait.surge >= 3 {
                        breakout = true;
                    }
                } else {
                    wait.surge = 0;
                    wait.level = (wait.level * 0.96 + rms * 0.04).max(50.0);
                }
            } else {
                wait.silence += FRAME;
                wait.surge = 0;
            }
            if breakout {
                self.wait_silence = None;
            } else {
                if self.pre_roll.len() == PRE_ROLL {
                    self.pre_roll.drain(..FRAME);
                }
                self.pre_roll.extend(frame);
                if wait.silence >= samples(500) {
                    self.wait_silence = None;
                }
                return;
            }
        }
        if self.utterance.is_none() {
            let listening = self.ptt || self.settings.mode != Mode::Ptt;
            let speaker = self.speaking && !self.settings.echo_cancelled;
            let is_followup =
                !self.ptt && self.settings.mode == Mode::Wake && followup && !self.speaking;
            let wake_required =
                !self.ptt && ((self.settings.mode == Mode::Wake && !is_followup) || speaker);
            // During a wake-mode follow-up window, ignore audio far quieter than the
            // person who woke Jimmy (e.g. a TV in another room) so it cannot hijack
            // the open window and trigger a feedback loop.
            let followup_allowed = !is_followup
                || self
                    .speaker_level
                    .is_none_or(|level| frame_rms(frame) >= level * 0.14);
            if listening && voiced && followup_allowed {
                if !wake_required && self.speaking {
                    self.cancel();
                }
                let saved_followup = if is_followup {
                    // Consume the follow-up window so one reply grants at most one
                    // follow-up turn without repeating the wake phrase, but remember
                    // the remaining budget in case this turns out to be empty noise.
                    std::mem::take(&mut self.followup)
                } else {
                    0
                };
                self.start_speech(wake_required);
                if let Some(utterance) = &mut self.utterance {
                    utterance.followup_remaining = saved_followup;
                    utterance.followup_turn = is_followup;
                    if is_followup && let Some(level) = self.speaker_level {
                        utterance.fg_level = Some(level * 0.85);
                    }
                }
            } else {
                if listening {
                    if self.pre_roll.len() == PRE_ROLL {
                        self.pre_roll.drain(..FRAME);
                    }
                    self.pre_roll.extend(frame);
                }
                return;
            }
        }
        let utterance = self.utterance.as_mut().expect("speech onset");
        let rms = frame_rms(frame);
        let active_speech = voiced && utterance.is_foreground(rms);
        if let Some(silence) = &mut utterance.awaiting_command {
            if !active_speech {
                *silence += FRAME;
                if *silence < samples(COMMAND_WAIT_MS) {
                    if self.pre_roll.len() == PRE_ROLL {
                        self.pre_roll.drain(..FRAME);
                    }
                    self.pre_roll.extend(frame);
                } else {
                    utterance.awaiting_command = None;
                    self.finish_speech(true);
                }
                return;
            }
            utterance.awaiting_command = None;
            utterance.elapsed += self.pre_roll.len();
            utterance.audio.extend(self.pre_roll.drain(..));
            utterance.next_pass = utterance.elapsed + samples(self.settings.partial_ms);
        }
        utterance.audio.extend_from_slice(frame);
        utterance.elapsed += FRAME;
        if active_speech {
            if utterance.bare_wake_pending
                && utterance.audio.len() > utterance.wake_end_samples + samples(250)
            {
                utterance.bare_wake_pending = false;
            }
            utterance.silence = 0;
            utterance.stop_word_checked = false;
            utterance.rms_sum += f64::from(rms);
            utterance.rms_frames += 1;
            if rms > utterance.peak_rms {
                utterance.peak_rms = 0.5 * utterance.peak_rms + 0.5 * rms;
            }
            if let Some(fg) = &mut utterance.fg_level {
                let target = if rms > *fg { rms } else { *fg };
                *fg = (*fg * 0.94 + target * 0.06).max(250.0);
            }
        } else {
            utterance.silence += FRAME;
        }
        let endpoint_ms = if utterance.bare_wake_pending
            && self.settings.wake_reply
            && self.tts.available()
        {
            self.settings.endpoint_ms.min(800)
        } else {
            self.settings.endpoint_ms
        };
        let endpoint = !self.ptt && utterance.silence >= samples(endpoint_ms);
        let max_samples =
            self.settings.max_utterance_secs.clamp(5, 600) as usize * INPUT_RATE as usize;
        let rollover = utterance.audio.len() >= max_samples;
        if utterance.wake_required {
            if utterance.elapsed >= utterance.next_pass || endpoint {
                self.check_wake(endpoint);
                if endpoint {
                    self.finish_speech(true);
                }
            }
        } else if endpoint || rollover {
            self.finish_speech(endpoint);
            if rollover && self.ptt {
                self.start_speech(false);
            }
        } else if utterance.followup_turn
            && !utterance.followup_wake_checked
            && !self.ptt
            && self.settings.wake_reply
            && self.tts.available()
            && !self.speaking
            && self.speak.is_empty()
            && self.chunker.buffered() == 0
            && utterance.silence >= samples(self.settings.endpoint_ms.min(800))
            && utterance.audio.len() <= samples(3_200)
        {
            self.check_followup_bare_wake();
        } else if !self.ptt
            && !utterance.stop_word_checked
            && utterance.silence >= samples(700)
            && utterance.audio.len() > samples(700)
        {
            self.check_stop_word();
        } else if self.settings.partial_ms > 0 && utterance.elapsed >= utterance.next_pass {
            self.partial();
        }
    }

    fn start_speech(&mut self, wake_required: bool) {
        let mut utterance = Utterance::new(
            self.pre_roll.drain(..).collect(),
            wake_required,
            self.settings.partial_ms,
        );
        if wake_required && self.is_actively_playing() && self.settings.echo_cancelled {
            // Snappy ~450 ms first barge-in pass so a couple words stop TTS fast.
            utterance.next_pass = samples(450);
        }
        self.utterance = Some(utterance);
        if !wake_required {
            self.open_turn();
            self.events
                .push_back(ServerEvent::SpeechStart { turn: self.turn });
        }
    }

    fn check_wake(&mut self, endpoint: bool) {
        let mut utterance = self.utterance.take().expect("wake audio");
        let result = self
            .stt
            .transcribe(&utterance.audio, &self.settings.recognition);
        if let Ok(transcript) = &result {
            if let Some((matched_phrase, matched)) = find_wake(&self.settings.wake, &transcript.words)
                .map(|m| (self.settings.wake.clone(), m))
                .or_else(|| find_name_repeat_wake(&self.settings.wake, &transcript.words))
            {
                if self.open {
                    self.cancel();
                }
                self.open_turn();
                self.events.push_back(ServerEvent::Wake {
                    turn: self.turn,
                    phrase: matched_phrase.clone(),
                    confidence: matched.confidence,
                });
                self.events
                    .push_back(ServerEvent::SpeechStart { turn: self.turn });
                utterance.wake_required = false;
                // Keep the phrase as recognition context. Decoding its clipped tail
                // in isolation can turn the last syllable into spurious command words.
                utterance.wake_match = Some((matched_phrase, matched.end));
                utterance.wake_end_samples = (matched.end * INPUT_RATE as f32).round() as usize;
                utterance.bare_wake_pending = utterance.command_words(transcript).is_empty();
                if utterance.peak_rms >= 250.0 {
                    utterance.fg_level = Some(utterance.peak_rms);
                    self.speaker_level = Some(utterance.peak_rms);
                } else {
                    // Far-field / quiet wake (e.g. across the room): clear any stale
                    // loud close-mic speaker level so the follow-up window stays open.
                    utterance.fg_level = None;
                    self.speaker_level = None;
                }
                utterance.next_pass = utterance.elapsed + samples(self.settings.partial_ms);
                self.utterance = Some(utterance);
                return;
            }
            // Double-locked barge-in while TTS is actively playing under AEC:
            // if the user interrupts with an explicit stop/wait word, their
            // assistant name, or >=3 non-echo words, cut off TTS immediately and
            // preserve everything the user already said. Never trigger during the
            // silent thinking pause after a 1-word ack before the reply arrives.
            let heard_words = word_list(transcript);
            if self.is_actively_playing()
                && self.settings.echo_cancelled
                && is_barge_in_speech(&heard_words, &self.spoken_text, &self.settings.wake)
            {
                self.cancel();
                self.open_turn();
                self.events
                    .push_back(ServerEvent::SpeechStart { turn: self.turn });
                utterance.wake_required = false;
                utterance.wake_match = None;
                utterance.wake_end_samples = 0;
                utterance.bare_wake_pending = false;
                if utterance.peak_rms >= 250.0 {
                    utterance.fg_level = Some(utterance.peak_rms);
                    self.speaker_level = Some(utterance.peak_rms);
                } else {
                    utterance.fg_level = None;
                    self.speaker_level = None;
                }
                utterance.next_pass = utterance.elapsed + samples(self.settings.partial_ms);
                self.utterance = Some(utterance);
                return;
            }
        }
        if let Err(error) = result {
            self.error("stt", error);
        }
        if endpoint || utterance.elapsed >= samples(2_400) {
            self.wait_silence = (utterance.silence < samples(500)).then_some(WaitSilence {
                silence: utterance.silence,
                level: utterance.active_rms(),
                surge: 0,
            });
        } else {
            let step = if self.is_actively_playing() && self.settings.echo_cancelled {
                self.settings.wake_pass_ms.clamp(200, 450)
            } else {
                self.settings.wake_pass_ms.max(200)
            };
            utterance.next_pass = utterance.elapsed + samples(step);
            self.utterance = Some(utterance);
        }
    }

    fn partial(&mut self) {
        let utterance = self.utterance.as_mut().expect("active speech");
        let max_pass = self.stt.max_chunk_secs().max(10) * INPUT_RATE as usize;
        if utterance.audio.len() > max_pass {
            // Once an utterance outgrows a single STT pass, wait for finalization
            // rather than running expensive multi-chunk speculative passes.
            utterance.next_pass = usize::MAX;
            return;
        }
        // Keep short turns responsive at `partial_ms`, but back off as the buffer
        // grows so full-buffer re-transcription stays ahead of real time.
        let duration_ms = (utterance.audio.len() / (INPUT_RATE as usize / 1000)) as u32;
        let step_ms = self.settings.partial_ms.max(duration_ms / 3);
        utterance.next_pass = utterance.elapsed + samples(step_ms);
        match self
            .stt
            .try_partial(&utterance.audio, &self.settings.recognition)
        {
            Ok(Some(mut transcript)) => {
                filter_hallucination(&utterance.audio, &mut transcript);
                let words = utterance.command_words(&transcript);
                if words.is_empty()
                    && utterance.agreement.previous.is_empty()
                    && utterance.agreement.committed.is_empty()
                {
                    return;
                }
                let pending = utterance.agreement.update(words);
                self.events.push_back(ServerEvent::Partial {
                    turn: self.turn,
                    committed: words_text(&utterance.agreement.committed),
                    pending,
                });
            }
            Ok(None) => {}
            Err(error) => self.error("stt", error),
        }
    }

    /// Fast path when someone says a bare wake phrase ("Hey Jimmy") during an
    /// open follow-up window: reply immediately with a canned wake greeting
    /// instead of waiting for a long `endpoint_ms` and forwarding it to an LLM.
    fn check_followup_bare_wake(&mut self) {
        let mut utterance = self.utterance.take().expect("follow-up audio");
        let trim = utterance.silence.saturating_sub(samples(100));
        let kept = utterance.audio.len().saturating_sub(trim);
        if let Ok(transcript) =
            transcribe_chunked(&mut self.stt, &utterance.audio[..kept], &self.settings.recognition)
        {
            let words = word_list(&transcript);
            if let Some(matched) = find_wake(&self.settings.wake, &words)
                && words.len() == matched.index + matched.count
            {
                self.events.push_back(ServerEvent::Wake {
                    turn: self.turn,
                    phrase: self.settings.wake.clone(),
                    confidence: matched.confidence,
                });
                self.events
                    .push_back(ServerEvent::SpeechEnd { turn: self.turn });
                if utterance.peak_rms >= 250.0 {
                    self.speaker_level = Some(utterance.peak_rms);
                } else {
                    self.speaker_level = None;
                }
                let reply = WAKE_REPLIES[self.next_wake_reply];
                self.next_wake_reply = (self.next_wake_reply + 1) % WAKE_REPLIES.len();
                self.enqueue_speech(reply.into());
                self.flush = true;
                return;
            }
        }
        utterance.followup_wake_checked = true;
        self.utterance = Some(utterance);
    }

    fn check_stop_word(&mut self) {
        let Some(mut utterance) = self.utterance.take() else {
            return;
        };
        let trim = utterance.silence.saturating_sub(samples(100));
        let kept = utterance.audio.len().saturating_sub(trim);
        if kept > 0
            && let Ok(Some(mut transcript)) = self
                .stt
                .try_partial(&utterance.audio[..kept], &self.settings.recognition)
        {
            filter_hallucination(&utterance.audio[..kept], &mut transcript);
            let mut words = utterance.command_words(&transcript);
            let early_repeat = utterance.audio.len() <= samples(4_000)
                && is_quick_repeat_command(&words, &self.settings.wake);
            if early_repeat || strip_trailing_stop_word(&mut words, &self.settings.stop_words) {
                utterance.stop_word_checked = true;
                self.utterance = Some(utterance);
                self.finish_speech(true);
                return;
            }
        }
        utterance.stop_word_checked = true;
        self.utterance = Some(utterance);
    }

    fn finish_speech(&mut self, endpoint: bool) {
        let Some(mut utterance) = self.utterance.take() else {
            return;
        };
        if utterance.wake_required {
            return;
        }
        let mut wake = utterance.wake_match.is_some();
        let mut followup_wake_confidence = None;
        let trim = if wake {
            utterance.silence.saturating_sub(samples(100))
        } else {
            0
        };
        let kept = utterance.audio.len().saturating_sub(trim);
        let result = transcribe_chunked(&mut self.stt, &utterance.audio[..kept], &self.settings.recognition)
            .map(|transcript| {
                let mut words = utterance.command_words(&transcript);
                if !wake
                    && utterance.followup_turn
                    && !self.ptt
                    && let Some(matched) = find_wake(&self.settings.wake, &words)
                {
                    utterance.wake_match = Some((self.settings.wake.clone(), matched.end));
                    words.drain(..matched.index + matched.count);
                    wake = true;
                    followup_wake_confidence = Some(matched.confidence);
                }
                let mut transcript = transcript;
                transcript.words = std::mem::take(&mut utterance.agreement).finish(words);
                strip_trailing_stop_word(&mut transcript.words, &self.settings.stop_words);
                transcript
            });
        let bare_wake = wake
            && endpoint
            && result
                .as_ref()
                .is_ok_and(|transcript| transcript.words.is_empty());
        let wake_reply = bare_wake
            && self.settings.wake_reply
            && self.tts.available()
            && !self.is_speaking()
            && self.chunker.buffered() == 0;
        if let Some(confidence) = followup_wake_confidence {
            self.events.push_back(ServerEvent::Wake {
                turn: self.turn,
                phrase: self.settings.wake.clone(),
                confidence,
            });
        }
        if bare_wake
            && !wake_reply
            && !utterance.waited
            && utterance.silence < samples(COMMAND_WAIT_MS)
        {
            // Without a spoken reply nothing tells the person to go on, and
            // people pause after a wake phrase. Keep the turn for the command.
            utterance.audio.truncate(kept);
            utterance.awaiting_command = Some(utterance.silence);
            utterance.silence = utterance.silence.min(samples(100));
            utterance.waited = true;
            self.pre_roll.clear();
            self.utterance = Some(utterance);
            return;
        }
        self.events
            .push_back(ServerEvent::SpeechEnd { turn: self.turn });
        match result {
            Ok(_) if wake_reply => {
                let reply = WAKE_REPLIES[self.next_wake_reply];
                self.next_wake_reply = (self.next_wake_reply + 1) % WAKE_REPLIES.len();
                self.enqueue_speech(reply.into());
                self.flush = true;
            }
            Ok(mut transcript) => {
                transcript.text = words_text(&transcript.words);
                if transcript.words.is_empty() && utterance.followup_remaining > 0 {
                    // Brief speaker reverb or background click inside the follow-up
                    // window transcribed empty — restore the remaining window so the
                    // user can still answer without repeating the wake phrase.
                    self.followup = utterance
                        .followup_remaining
                        .saturating_sub(utterance.elapsed);
                }
                if !transcript.words.is_empty() && utterance.peak_rms >= 250.0 {
                    self.speaker_level = Some(match self.speaker_level {
                        Some(prev) => prev * 0.5 + utterance.peak_rms * 0.5,
                        None => utterance.peak_rms,
                    });
                }
                if self.settings.retain_audio && !transcript.words.is_empty() {
                    let mut audio = utterance.audio;
                    audio.truncate(kept);
                    self.last_audio = Some((self.turn, audio));
                }
                self.events.push_back(ServerEvent::Final {
                    turn: self.turn,
                    transcript,
                });
            }
            Err(error) => self.error("stt", error),
        }
    }

    fn enqueue_text(&mut self, flush: bool) {
        while let Some(text) = self.chunker.take(flush) {
            if text.is_empty() {
                continue;
            }
            self.enqueue_speech(text);
        }
    }

    fn enqueue_speech(&mut self, text: String) {
        self.followup = 0;
        if !self.spoken_text.is_empty() {
            self.spoken_text.push(' ');
        }
        self.spoken_text.push_str(&text);
        self.queued_text += text.len();
        let options = Speech {
            voice: self.settings.voice.clone(),
            rate: self.settings.rate,
        };
        self.speak.push_back(SpeakItem::Text(text, options));
    }

    fn accepts(&self, turn: Option<Turn>) -> bool {
        turn.is_none() || (self.open && turn == Some(self.turn))
    }

    fn open_turn(&mut self) {
        if !self.open {
            if !self.reserved_turn {
                self.turn = self.turn.wrapping_add(1).max(1);
            }
            self.reserved_turn = false;
            self.open = true;
        }
    }

    fn cancel(&mut self) {
        if self
            .utterance
            .take()
            .is_some_and(|utterance| !utterance.wake_required)
        {
            self.events
                .push_back(ServerEvent::SpeechEnd { turn: self.turn });
        }
        if self.speaking || !self.speak.is_empty() || self.chunker.buffered() > 0 {
            self.end_speak(EndReason::Cancelled);
        }
        self.clear_speech();
        self.open = false;
        self.turn = self.turn.wrapping_add(1).max(1);
        self.reserved_turn = true;
        self.ptt = false;
        self.followup = 0;
        self.pre_roll.clear();
        self.frame.clear();
    }

    /// Forgets what the microphone made of the reply that was just stopped.
    ///
    /// Without echo cancellation it heard the reply itself, and may be part way
    /// through that as an utterance, or waiting for half a second of quiet
    /// after one. Either would swallow a wake phrase said straight after the
    /// stop. The last moments are kept as lead-in, in case the person had
    /// already begun to speak.
    fn listen_afresh(&mut self) {
        self.wait_silence = None;
        if let Some(utterance) = self.utterance.take_if(|utterance| utterance.wake_required) {
            let lead = utterance.audio.len().saturating_sub(PRE_ROLL);
            self.pre_roll.clear();
            self.pre_roll.extend(&utterance.audio[lead..]);
        }
    }

    fn end_speak(&mut self, reason: EndReason) {
        self.events.push_back(ServerEvent::SpeakEnd {
            turn: self.turn,
            reason,
        });
        self.speaking = false;
        self.spoken_text.clear();
        if reason == EndReason::Done {
            self.followup = samples(self.settings.followup_ms);
            if !self.settings.echo_cancelled {
                // Clear any stale speaker-echo wake attempt or suppression from
                // hearing our own TTS reply, and apply the post-speak echo guard
                // (e.g. for Bluetooth A2DP tail) so Jimmy never hears himself.
                self.wait_silence = None;
                let _ = self
                    .utterance
                    .take_if(|utterance| utterance.wake_required);
                self.pre_roll.clear();
                self.echo_guard = samples(self.settings.post_speak_guard_ms);
            } else {
                // Under active AEC, drop any stale wait_silence or wake attempt
                // while keeping a 200 ms pre-roll lead-in in case the user began
                // speaking right as the reply finished.
                self.listen_afresh();
            }
        }
    }

    fn speech_error(&mut self, error: String) {
        self.error("tts", error);
        self.end_speak(EndReason::Error);
        self.clear_speech();
        self.open = self.utterance.is_some() || self.ptt;
    }

    fn clear_speech(&mut self) {
        self.playback_revision = self.playback_revision.wrapping_add(1);
        self.stream = None;
        self.output.clear();
        self.speak.clear();
        self.spoken_text.clear();
        self.queued_text = 0;
        self.chunker = Chunker::default();
        self.flush = false;
    }

    fn error(&mut self, code: &str, message: impl Into<String>) {
        self.events
            .push_back(ServerEvent::error(Some(self.turn), code, message));
    }
}

fn samples(ms: u32) -> usize {
    ms as usize * (INPUT_RATE as usize / 1000)
}

/// Transcribes `pcm` in one pass when within `stt.max_chunk_secs()`, or splits
/// along quiet frames near the chunk boundary and merges word timestamps.
fn transcribe_chunked<S: Stt>(
    stt: &mut S,
    pcm: &[i16],
    options: &Recognition,
) -> Result<Transcript, String> {
    let chunk_samples = stt.max_chunk_secs().max(10) * INPUT_RATE as usize;
    if pcm.len() <= chunk_samples {
        let mut transcript = stt.transcribe(pcm, options)?;
        filter_hallucination(pcm, &mut transcript);
        return Ok(transcript);
    }
    let mut merged = Transcript::default();
    let mut offset = 0;
    while offset < pcm.len() {
        let left = &pcm[offset..];
        let mut end = left.len().min(chunk_samples);
        if end < left.len() {
            let earliest = end.saturating_sub(4 * INPUT_RATE as usize);
            if let Some((index, _)) = left[earliest..end]
                .as_chunks::<FRAME>()
                .0
                .iter()
                .enumerate()
                .filter_map(|(i, frame)| {
                    let peak = frame.iter().map(|x| x.unsigned_abs()).max()?;
                    (peak < 350).then_some((i, peak))
                })
                .next_back()
            {
                end = earliest + (index + 1) * FRAME;
            }
        }
        let mut part = stt.transcribe(&left[..end], options)?;
        filter_hallucination(&left[..end], &mut part);
        if !part.text.is_empty() {
            if !merged.text.is_empty() {
                merged.text.push(' ');
            }
            merged.text.push_str(&part.text);
        }
        if merged.language.is_empty() {
            merged.language = part.language;
        }
        let seconds = offset as f32 / INPUT_RATE as f32;
        merged.words.extend(part.words.into_iter().map(|mut word| {
            word.start += seconds;
            word.end += seconds;
            word
        }));
        offset += end;
    }
    Ok(merged)
}

fn frame_rms(frame: &[i16]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let (sum, energy) = frame.iter().fold((0.0f32, 0.0f32), |(sum, energy), &s| {
        let s = f32::from(s);
        (sum + s, energy + s * s)
    });
    let mean = sum / frame.len() as f32;
    (energy / frame.len() as f32 - mean * mean).max(0.0).sqrt()
}

fn words_text(words: &[Word]) -> String {
    words
        .iter()
        .map(|word| word.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

fn word_list(t: &Transcript) -> Vec<Word> {
    if !t.words.is_empty() {
        return t.words.clone();
    }
    t.text
        .split_whitespace()
        .map(|text| Word {
            text: text.to_owned(),
            start: 0.0,
            end: 0.0,
            probability: 0.0,
        })
        .collect()
}

fn normalized(word: &str) -> String {
    word.chars()
        .filter(|ch| ch.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

struct WakeMatch {
    index: usize,
    count: usize,
    end: f32,
    confidence: f32,
}

/// Finds the first occurrence of the wake phrase. Speech just before it, such
/// as "um" or an unanswered sentence, must not hide it.
fn find_wake(phrase: &str, words: &[Word]) -> Option<WakeMatch> {
    let wanted: Vec<_> = phrase
        .split_whitespace()
        .map(normalized)
        .filter(|word| !word.is_empty())
        .collect();
    if wanted.is_empty() {
        return None;
    }
    words
        .windows(wanted.len())
        .enumerate()
        .find_map(|(index, heard)| {
            let mut probability = 1.0f32;
            for (target, word) in wanted.iter().zip(heard) {
                let spoken = normalized(&word.text);
                let alias = matches!(
                    (target.as_str(), spoken.as_str()),
                    ("hey", "hay") | ("jimmy", "jimmie")
                );
                if target != &spoken && !alias {
                    return None;
                }
                probability = probability.min(word.probability);
            }
            Some(WakeMatch {
                index,
                count: wanted.len(),
                end: heard.last()?.end.max(0.0),
                confidence: probability,
            })
        })
}

/// Matches `<assistant_name> repeat` (e.g. `"Jimmy repeat"`, `"Anna repeat"`)
/// directly against the trailing assistant name extracted from `wake_phrase`,
/// so users can trigger an instant local repeat without needing `"Hey"` while
/// keeping bare assistant names from false-waking during normal conversation.
fn find_name_repeat_wake(phrase: &str, words: &[Word]) -> Option<(String, WakeMatch)> {
    let wake_words: Vec<_> = phrase
        .split_whitespace()
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    if wake_words.len() < 2 {
        return None;
    }
    let name = wake_words.last()?.as_str();
    words.windows(2).enumerate().find_map(|(index, pair)| {
        let first = normalized(&pair[0].text);
        let second = normalized(&pair[1].text);
        let name_matches = first == name || (name == "jimmy" && first == "jimmie");
        if !name_matches || second != "repeat" {
            return None;
        }
        Some((
            name.to_owned(),
            WakeMatch {
                index,
                count: 1,
                end: pair[0].end.max(0.0),
                confidence: pair[0].probability.min(pair[1].probability),
            },
        ))
    })
}

/// Returns `true` when `words` is a crisp standalone repeat shortcut (such as
/// `"repeat"`, `"repeat that"`, `"anna repeat"`, `"jimmy repeat that"`), so it
/// finalizes quickly after a brief pause instead of waiting out a long endpoint.
fn is_quick_repeat_command(words: &[Word], wake_phrase: &str) -> bool {
    let mut norm: Vec<String> = words
        .iter()
        .map(|w| normalized(&w.text))
        .filter(|w| !w.is_empty())
        .collect();
    let wake_name = wake_phrase
        .split_whitespace()
        .map(normalized)
        .rfind(|w| !w.is_empty());
    if let (Some(first), Some(name)) = (norm.first(), wake_name.as_deref())
        && (first == name || (name == "jimmy" && first == "jimmie"))
        && norm.len() > 1
    {
        norm.remove(0);
    }
    matches!(
        norm.iter().map(String::as_str).collect::<Vec<_>>().as_slice(),
        ["repeat"] | ["repeat", "that"]
    )
}

/// Returns `true` when `words` heard while Jimmy is actively playing TTS under
/// AEC represent genuine human barge-in speech rather than hesitation fillers,
/// polite acknowledgments ("thank you"), short stray TV phrases, or residual
/// echo of `spoken_text`.
fn is_barge_in_speech(words: &[Word], spoken_text: &str, wake_phrase: &str) -> bool {
    let heard: Vec<String> = words
        .iter()
        .map(|w| normalized(&w.text))
        .filter(|w| {
            !w.is_empty()
                && !matches!(
                    w.as_str(),
                    "um" | "umm" | "uh" | "uhh" | "hmm" | "hm" | "er" | "ah" | "mm" | "mhm"
                )
        })
        .collect();
    if heard.is_empty() {
        return false;
    }
    let joined = heard.join(" ");
    if matches!(
        joined.as_str(),
        "thank you"
            | "thanks"
            | "thank you so much"
            | "thanks a lot"
            | "youre welcome"
            | "you re welcome"
            | "no problem"
            | "got it"
            | "sounds good"
            | "all good"
            | "uh huh"
            | "mm hmm"
    ) {
        return false;
    }
    let wake_name = wake_phrase
        .split_whitespace()
        .map(normalized)
        .rfind(|w| !w.is_empty());
    let has_explicit_interrupt = heard.iter().any(|w| {
        matches!(
            w.as_str(),
            "wait" | "stop" | "hold" | "pause" | "quiet" | "actually" | "hang" | "excuse"
        ) || wake_name
            .as_deref()
            .is_some_and(|n| w == n || (n == "jimmy" && w == "jimmie"))
    });
    if !has_explicit_interrupt && heard.len() < 3 {
        return false;
    }
    !is_echo_of_spoken(&heard, spoken_text)
}

fn is_echo_of_spoken(heard: &[String], spoken_text: &str) -> bool {
    if heard.is_empty() || spoken_text.is_empty() {
        return false;
    }
    let spoken_words: Vec<String> = spoken_text
        .split_whitespace()
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    if spoken_words.is_empty() {
        return false;
    }
    let overlap = heard
        .iter()
        .filter(|w| spoken_words.iter().any(|s| s == *w))
        .count();
    overlap * 10 >= heard.len() * 4
}

/// Strips a configured trailing stop phrase (e.g. `"over"`, `"send it"`) from `words`
/// when at least one real command word precedes it. Returns `true` if a stop phrase
/// was matched and removed.
fn strip_trailing_stop_word(words: &mut Vec<Word>, stop_words: &[String]) -> bool {
    for phrase in stop_words {
        let wanted: Vec<_> = phrase
            .split_whitespace()
            .map(normalized)
            .filter(|w| !w.is_empty())
            .collect();
        if wanted.is_empty() || words.len() <= wanted.len() {
            continue;
        }
        let start = words.len() - wanted.len();
        if words[start..]
            .iter()
            .zip(&wanted)
            .all(|(word, target)| normalized(&word.text) == *target)
        {
            words.truncate(start);
            return true;
        }
    }
    false
}
