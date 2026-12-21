//! Synchronous voice turn state machine, shared by native and browser hosts.
mod agc;
mod resample;
mod text;
mod vad;

pub use agc::SpeechAgc;
pub use resample::Resampler;
pub use text::speech_text;
pub use vad::{EnergyVad, filter_hallucination};

use jimmy_proto::{
    ClientEvent, Codec, Configure, EndReason, INPUT_RATE, Mode, OUTPUT_RATE, PROTOCOL, ServerEvent,
    Transcript, Turn, Word,
};
use std::collections::{HashSet, VecDeque};
use text::Chunker;

const FRAME: usize = 320;
const PRE_ROLL: usize = 12_800;
const WAKE_ROLLING_MAX: usize = 51_200; // 3.2 s rolling wake/barge-in window during TTS
const WAKE_ROLLING_KEEP: usize = 25_600; // retain newest 1.6 s when sliding window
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
    /// Smoothed peak RMS of active speech in this utterance (post-AGC).
    peak_rms: f32,
    /// Smoothed peak RMS of active speech measured on RAW pre-AGC mic frames,
    /// used to reject faint residual Bluetooth/speaker echo during TTS playback.
    raw_peak_rms: f32,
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
    /// True when this follow-up utterance began within the ~1.2 s Bluetooth A2DP
    /// post-TTS tail window, so `finish_speech` can still drop trailing speaker
    /// echo even after a 4 s endpoint wait.
    started_near_speak_end: bool,
    /// True once a short follow-up pause has been checked for a bare wake phrase.
    followup_wake_checked: bool,
    /// True once we've checked for a trailing stop word during the current silence pause.
    stop_word_checked: bool,
    /// Number of command words already acknowledged by a mid-turn courtesy bleep.
    chunk_ack_words: usize,
    /// Sample offset already acknowledged by a mid-turn courtesy bleep.
    chunk_ack_samples: usize,
    /// Consecutive non-explicit barge-in passes that passed strict echo/confidence
    /// checks during active TTS, preventing single-pass residual AEC blips from
    /// cutting off Jimmy while preserving every opening word of real user speech.
    barge_in_confirm_count: u8,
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
            raw_peak_rms: 0.0,
            fg_level: None,
            bare_wake_pending: false,
            wake_end_samples: 0,
            followup_remaining: 0,
            followup_turn: false,
            started_near_speak_end: false,
            followup_wake_checked: false,
            stop_word_checked: false,
            chunk_ack_words: 0,
            chunk_ack_samples: 0,
            barge_in_confirm_count: 0,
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
    /// Total samples spent waiting in suppression during continuous audio.
    elapsed: usize,
    /// Typical active RMS of the background speech that triggered suppression.
    level: f32,
    /// Consecutive voiced frames substantially louder than `level`.
    surge: u8,
}

pub struct Session<S, T, V = EnergyVad> {
    stt: S,
    tts: T,
    vad: V,
    agc: SpeechAgc,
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
    /// Recently finished TTS text kept briefly (~1.2 s) after `SpeakEnd(Done)`
    /// to reject delayed Bluetooth A2DP acoustic tails even under active AEC.
    recent_spoken_text: String,
    recent_spoken_remaining: usize,
    chunker: Chunker,
    queued_text: usize,
    speak: VecDeque<SpeakItem>,
    stream: Option<Box<dyn AudioStream>>,
    output: VecDeque<i16>,
    speaking: bool,
    flush: bool,
    last_audio: Option<(Turn, Vec<i16>)>,
    /// Short non-interrupting user utterances (1-2 words or quick reactions)
    /// captured while TTS was actively playing under AEC; delivered as `Final`
    /// right after TTS finishes so they never cut off Jimmy mid-sentence.
    deferred_finals: VecDeque<(Transcript, Option<Vec<i16>>)>,
    /// Set to `true` right after a short post-speech pause (~600 ms) confirms new
    /// transcribed words while Jimmy still waits out a generous `endpoint_ms`
    /// pause window; polled by local audio output to play a quick courtesy bleep.
    chunk_heard: bool,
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
            agc: SpeechAgc::default(),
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
            recent_spoken_text: String::new(),
            recent_spoken_remaining: 0,
            chunker: Chunker::default(),
            queued_text: 0,
            speak: VecDeque::new(),
            stream: None,
            output: VecDeque::new(),
            speaking: false,
            flush: false,
            last_audio: None,
            deferred_finals: VecDeque::new(),
            chunk_heard: false,
        }
    }

    pub fn turn(&self) -> Turn {
        self.turn
    }
    pub fn playback_revision(&self) -> u32 {
        self.playback_revision
    }

    /// True while Jimmy has an active, wake-activated (or PTT) turn open and is
    /// waiting for the user to speak or finish their thought (stays true across
    /// mid-sentence pauses until the turn endpoints).
    pub fn is_turn_open(&self) -> bool {
        self.ptt
            || self
                .utterance
                .as_ref()
                .is_some_and(|u| !u.wake_required)
    }

    /// True while Jimmy is actively picking up the user's voice right now:
    /// - inside an open post-wake / follow-up / PTT turn (`silence < 400 ms`), OR
    /// - during active TTS playback when clear foreground speech (`raw_peak_rms >= 180`)
    ///   is detected (barge-in capture).
    ///
    /// Never triggers on random room noise during standby before `"Hey Jimmy"` activates.
    pub fn is_hearing_speech(&self) -> bool {
        self.utterance.as_ref().is_some_and(|u| {
            u.silence < samples(400)
                && (!u.wake_required
                    || (self.is_actively_playing() && u.raw_peak_rms >= 180.0))
        })
    }

    /// Returns `true` once right after a short pause (~600 ms) confirms a newly
    /// transcribed chunk of speech while Jimmy is still waiting out a generous
    /// `endpoint_ms` silence window (so the local audio runner can play a subtle
    /// courtesy bleep).
    pub fn take_chunk_heard(&mut self) -> bool {
        std::mem::take(&mut self.chunk_heard)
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
                let was_speaking = self.speaking;
                if !was_speaking {
                    // Rescue any opening speech that VAD already moved into a
                    // `wake_required` buffer (e.g. during Mouse 3's 160 ms
                    // hold-debounce) before resetting the turn for PTT.
                    self.listen_afresh();
                }
                if self.open {
                    let saved_pre_roll = (!was_speaking).then(|| self.pre_roll.clone());
                    self.cancel();
                    if let Some(pr) = saved_pre_roll {
                        self.pre_roll = pr;
                    }
                }
                if was_speaking {
                    self.pre_roll.clear();
                } else {
                    // Preserve up to 300 ms of recent non-speaking pre-roll so
                    // hold-debounced push-to-talk (e.g. Mouse 3) never clips
                    // the user's opening syllable.
                    let keep = samples(300);
                    if self.pre_roll.len() > keep {
                        let drop = self.pre_roll.len() - keep;
                        self.pre_roll.drain(..drop);
                    }
                }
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

    /// True while TTS audio is actively playing out to the speaker (including
    /// after synthesis finishes ahead of the playback ring buffer on a flushed
    /// reply), and false during the silent LLM-thinking gap after an unflushed
    /// 1-word ack.
    fn is_actively_playing(&self) -> bool {
        self.speaking
            && (self.flush
                || self.stream.is_some()
                || !self.output.is_empty()
                || !self.speak.is_empty())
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
            self.agc.reset();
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
        if self.recent_spoken_remaining > 0 {
            self.recent_spoken_remaining = self.recent_spoken_remaining.saturating_sub(FRAME);
            if self.recent_spoken_remaining == 0
                && !self
                    .utterance
                    .as_ref()
                    .is_some_and(|u| u.started_near_speak_end)
            {
                self.recent_spoken_text.clear();
            }
        }
        let voiced = self.vad.speech(frame);
        let followup = self.followup > 0;
        self.followup = self.followup.saturating_sub(FRAME);

        // Real-time streaming Speech AGC + soft limiter (runs AFTER VAD so
        // stationary room noise can never trick VAD into false triggers).
        // CRITICAL: NEVER boost upward during active TTS playback (`!self.speaking`)
        // and damp leftover far-field gain down to `PLAYBACK_MAX_GAIN` (2.0x) so
        // residual Bluetooth/speaker echo through AEC3 is never pumped up to full
        // voice volume and mistaken for a user barge-in.
        let raw_rms = frame_rms(frame);
        let projected_rms = raw_rms * self.agc.gain();
        let is_followup_candidate =
            !self.ptt && self.settings.mode == Mode::Wake && followup && !self.speaking;
        let allow_boost = self.wait_silence.is_none()
            && !self.speaking
            && !self
                .utterance
                .as_ref()
                .is_some_and(|u| u.fg_level.is_some_and(|fg| projected_rms < fg * 0.13))
            && !(self.utterance.is_none()
                && is_followup_candidate
                && self
                    .speaker_level
                    .is_some_and(|lvl| projected_rms < lvl * 0.14));
        let gain_cap = if self.speaking {
            agc::PLAYBACK_MAX_GAIN
        } else {
            agc::MAX_GAIN
        };
        let mut leveled_buf = [0i16; FRAME];
        let frame: &[i16] = if frame.len() == FRAME {
            self.agc
                .process_with_cap(frame, voiced, allow_boost, gain_cap, &mut leveled_buf);
            &leveled_buf
        } else {
            frame
        };
        if let Some(wait) = &mut self.wait_silence {
            let mut breakout = false;
            wait.elapsed += FRAME;
            if voiced {
                wait.silence = 0;
                let rms = frame_rms(frame);
                // Cap the breakout ceiling so loud microphones (e.g. near full
                // scale) never become mathematically impossible to break out of.
                let surge_thresh = (wait.level * 1.8).min(14_000.0).max(wait.level * 1.35);
                if rms >= 400.0 && rms > surge_thresh {
                    wait.surge = wait.surge.saturating_add(1);
                    if wait.surge >= 3 {
                        breakout = true;
                    }
                } else {
                    wait.surge = 0;
                    wait.level = (wait.level * 0.96 + rms * 0.04).max(50.0);
                }
                // Under continuous real background audio (e.g. TV), periodically
                // re-arm wake checks so "Hey Jimmy" is never permanently locked out.
                if wait.level >= 200.0 && wait.elapsed >= samples(1_600) {
                    breakout = true;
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
            // During a wake-mode follow-up window, ignore audio far quieter than the
            // person who woke Jimmy (e.g. a TV in another room) for wake-free follow-up,
            // but still allow it to run as a wake-word check so walking across the room
            // and saying "Hey Jimmy" quietly still wakes immediately.
            let followup_allowed = !is_followup
                || self
                    .speaker_level
                    .is_none_or(|level| frame_rms(frame) >= level * 0.14);
            let use_followup = is_followup && followup_allowed;
            let wake_required =
                !self.ptt && ((self.settings.mode == Mode::Wake && !use_followup) || speaker);
            if listening && voiced {
                if !wake_required && self.speaking {
                    self.cancel();
                }
                let saved_followup = if use_followup {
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
                    utterance.followup_turn = use_followup;
                    utterance.started_near_speak_end =
                        use_followup && self.recent_spoken_remaining > 0;
                    if use_followup && let Some(level) = self.speaker_level {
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
            if raw_rms > utterance.raw_peak_rms {
                utterance.raw_peak_rms = 0.5 * utterance.raw_peak_rms + 0.5 * raw_rms;
            }
            if let Some(fg) = &mut utterance.fg_level {
                // Track the foreground speaker bidirectionally and cap at 4,500
                // so a single loud cough/syllable can never ratchet fg_level up
                // and cut off quieter trailing clauses mid-sentence.
                *fg = (*fg * 0.92 + rms * 0.08).clamp(250.0, 4_500.0);
            }
        } else {
            utterance.silence += FRAME;
        }
        let endpoint_ms = if utterance.bare_wake_pending
            && self.settings.wake_reply
            && self.tts.available()
        {
            self.settings.endpoint_ms.min(600)
        } else {
            self.settings.endpoint_ms
        };
        let endpoint = !self.ptt && utterance.silence >= samples(endpoint_ms);
        let max_samples =
            self.settings.max_utterance_secs.clamp(5, 600) as usize * INPUT_RATE as usize;
        let rollover = utterance.audio.len() >= max_samples;
        if utterance.wake_required {
            // In fast-wake mode (Plaud), run an immediate wake pass ~200 ms after
            // speech stops so bare "Hey Jimmy" doesn't wait for the next timer tick.
            let pause_wake_trigger = self.settings.wake_pass_ms < 400
                && utterance.silence == samples(200)
                && utterance.elapsed >= samples(350);
            if utterance.elapsed >= utterance.next_pass || endpoint || pause_wake_trigger {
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
            && utterance.silence >= samples(self.settings.endpoint_ms.min(600))
            && utterance.audio.len() <= samples(3_200)
        {
            self.check_followup_bare_wake();
        } else if !self.ptt
            && !utterance.stop_word_checked
            && utterance.silence >= samples(600)
            && utterance.audio.len() > samples(600)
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
        if wake_required {
            if self.is_actively_playing() && self.settings.echo_cancelled {
                // Snappy ~350 ms first barge-in pass so stopping/interrupting feels instant.
                utterance.next_pass = samples(350);
            } else if self.settings.wake_pass_ms < 400 {
                // Fast-wake mode (e.g. Plaud): check at 450 ms instead of 800 ms
                // so saying "Hey Jimmy" responds nearly instantaneously.
                utterance.next_pass = samples(450);
            }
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
        let active_aec_barge = self.is_actively_playing() && self.settings.echo_cancelled;
        let result = self
            .stt
            .transcribe(&utterance.audio, &self.settings.recognition)
            .map(|mut t| {
                filter_hallucination(&utterance.audio, &mut t);
                t
            });
        if let Ok(transcript) = &result {
            let active_spoken = combined_spoken_text(&self.spoken_text, &self.recent_spoken_text);
            let heard_words = word_list(transcript);
            let heard_norm: Vec<String> = heard_words
                .iter()
                .map(|w| normalized(&w.text))
                .filter(|w| !w.is_empty())
                .collect();
            let wake_candidate = find_wake(&self.settings.wake, &transcript.words)
                .map(|m| (self.settings.wake.clone(), m, false))
                .or_else(|| {
                    find_name_repeat_wake(&self.settings.wake, &transcript.words)
                        .map(|(p, m)| (p, m, true))
                });
            // When TTS is actively playing, ensure Jimmy's own Bluetooth/speaker
            // echo (e.g. "Jimmy session 80..." or "...okay Jimmy...") never
            // triggers `find_wake` unless the user clearly said a non-echo wake.
            let wake_blocked_by_echo = active_aec_barge
                && (utterance.raw_peak_rms > 0.0 && utterance.raw_peak_rms < 180.0
                    || (is_echo_of_spoken(&heard_norm, &active_spoken)
                        && !explicit_non_echo_wake(
                            &heard_words,
                            &self.settings.wake,
                            &active_spoken,
                        )));
            if !wake_blocked_by_echo
                && let Some((matched_phrase, matched, _is_repeat)) = wake_candidate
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
                    let level = utterance.active_rms().clamp(250.0, 4_500.0);
                    utterance.fg_level = Some(level);
                    self.speaker_level = Some(level);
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
            // Strict double-locked barge-in while TTS is actively playing under AEC:
            // - Explicit stop/pause phrases ("stop", "hold on", "wait a second",
            //   "wait a minute", "pause", "jimmy stop") cut off TTS IMMEDIATELY.
            // - Natural multi-word speech requires >=3 real non-echo words with
            //   strong confidence AND either >=5 words or 2 consecutive passes,
            //   so 1-pass distorted Bluetooth echo blips (like "phases one through"
            //   misheard as "This is one thing") NEVER self-interrupt while real
            //   user interruptions keep 100% of their opening words.
            if active_aec_barge {
                match classify_barge_in(
                    &heard_words,
                    &active_spoken,
                    &self.settings.wake,
                    utterance.raw_peak_rms,
                    utterance.peak_rms,
                    self.speaker_level,
                ) {
                    BargeInVerdict::Immediate(trim_before_secs) => {
                        self.cancel();
                        self.open_turn();
                        self.events
                            .push_back(ServerEvent::SpeechStart { turn: self.turn });
                        if let Some(secs) = trim_before_secs {
                            let cut =
                                ((secs - 0.25).max(0.0) * INPUT_RATE as f32).round() as usize;
                            if cut > 0 && cut < utterance.audio.len() {
                                utterance.audio.drain(..cut);
                            }
                        }
                        utterance.wake_required = false;
                        utterance.wake_match = None;
                        utterance.wake_end_samples = 0;
                        utterance.bare_wake_pending = false;
                        utterance.barge_in_confirm_count = 0;
                        if utterance.peak_rms >= 250.0 {
                            let level = utterance.active_rms().clamp(250.0, 4_500.0);
                            utterance.fg_level = Some(level);
                            self.speaker_level = Some(level);
                        } else {
                            utterance.fg_level = None;
                            self.speaker_level = None;
                        }
                        utterance.next_pass = utterance.elapsed + samples(self.settings.partial_ms);
                        self.utterance = Some(utterance);
                        return;
                    }
                    BargeInVerdict::ConfirmMultiWord => {
                        utterance.barge_in_confirm_count =
                            utterance.barge_in_confirm_count.saturating_add(1);
                        if utterance.barge_in_confirm_count >= 2 {
                            self.cancel();
                            self.open_turn();
                            self.events
                                .push_back(ServerEvent::SpeechStart { turn: self.turn });
                            utterance.wake_required = false;
                            utterance.wake_match = None;
                            utterance.wake_end_samples = 0;
                            utterance.bare_wake_pending = false;
                            utterance.barge_in_confirm_count = 0;
                            if utterance.peak_rms >= 250.0 {
                                let level = utterance.active_rms().clamp(250.0, 4_500.0);
                                utterance.fg_level = Some(level);
                                self.speaker_level = Some(level);
                            } else {
                                utterance.fg_level = None;
                                self.speaker_level = None;
                            }
                            utterance.next_pass =
                                utterance.elapsed + samples(self.settings.partial_ms);
                            self.utterance = Some(utterance);
                            return;
                        }
                    }
                    BargeInVerdict::None => {
                        utterance.barge_in_confirm_count = 0;
                    }
                }
            }
            // Non-interrupting short utterance completed while TTS keeps playing:
            // queue it cleanly for delivery right after TTS finishes so brief
            // answers ("yes", "option two", "that's cool") are never dropped and
            // never interrupt Jimmy mid-sentence.
            if active_aec_barge
                && (endpoint || utterance.silence >= samples(900))
                && let Some(deferred) = extract_deferred_short_utterance(
                    transcript,
                    &active_spoken,
                    &utterance,
                    self.speaker_level,
                )
            {
                let audio = self.settings.retain_audio.then(|| {
                    let trim = utterance.silence.saturating_sub(samples(100));
                    let kept = utterance.audio.len().saturating_sub(trim);
                    utterance.audio[..kept].to_vec()
                });
                if self.deferred_finals.len() < 4 {
                    self.deferred_finals.push_back((deferred, audio));
                }
                return;
            }
        }
        if let Err(error) = result {
            self.error("stt", error);
        }
        if active_aec_barge && !endpoint {
            // If the user finished a brief non-speech/echo burst during TTS,
            // release the buffer cleanly rather than accumulating stale silence.
            if utterance.silence >= samples(900) {
                return;
            }
            // Never go deaf in WaitSilence while Jimmy is actively talking:
            // maintain a rolling 3.2 s window so Ryan can interrupt at any second
            // of a long reply without clipping his opening words.
            if utterance.audio.len() > WAKE_ROLLING_MAX {
                let drop = utterance.audio.len() - WAKE_ROLLING_KEEP;
                utterance.audio.drain(..drop);
            }
            let step = self.settings.wake_pass_ms.clamp(200, 350);
            utterance.next_pass = utterance.elapsed + samples(step);
            self.utterance = Some(utterance);
        } else if endpoint || utterance.elapsed >= samples(2_400) {
            self.wait_silence = (utterance.silence < samples(500)).then_some(WaitSilence {
                silence: utterance.silence,
                elapsed: 0,
                level: utterance.active_rms(),
                surge: 0,
            });
        } else {
            let step = if active_aec_barge {
                self.settings.wake_pass_ms.clamp(200, 350)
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
        if kept > 0 {
            let max_full = samples(15_000);
            let is_tail_slice = kept > max_full;
            let slice_start = if is_tail_slice {
                kept.saturating_sub(samples(12_000))
                    .max(utterance.wake_end_samples.min(kept))
            } else {
                0
            };
            if let Ok(Some(mut transcript)) = self
                .stt
                .try_partial(&utterance.audio[slice_start..kept], &self.settings.recognition)
            {
                filter_hallucination(&utterance.audio[slice_start..kept], &mut transcript);
                let mut words = if is_tail_slice {
                    word_list(&transcript)
                } else {
                    utterance.command_words(&transcript)
                };
                let early_repeat = !is_tail_slice
                    && utterance.audio.len() <= samples(4_000)
                    && is_quick_repeat_command(&words, &self.settings.wake);
                // If a post-wake turn contains ONLY a repeated bare wake phrase
                // (e.g. Ryan said "Hey Jimmy... Hey Jimmy" or cleared his throat
                // after waking), finalize immediately instead of waiting out the
                // full 4 s Plaud endpoint_ms!
                let repeated_bare_wake = !is_tail_slice
                    && utterance.wake_match.is_some()
                    && utterance.audio.len() <= samples(6_000)
                    && (words.is_empty()
                        || find_wake(&self.settings.wake, &words)
                            .is_some_and(|m| m.index == 0 && m.count == words.len()));
                if early_repeat
                    || repeated_bare_wake
                    || strip_trailing_stop_word(&mut words, &self.settings.stop_words)
                {
                    utterance.stop_word_checked = true;
                    self.utterance = Some(utterance);
                    self.finish_speech(true);
                    return;
                }
                // Courtesy "heard that chunk" cue: when we have a generous
                // endpoint delay (>= 1.5 s) and Parakeet just confirmed real
                // new words in this pause, signal a quick subtle bleep so the
                // user knows Jimmy heard them while it waits in case they add more.
                let new_chunk_heard = if is_tail_slice {
                    !words.is_empty() && kept >= utterance.chunk_ack_samples + samples(600)
                } else {
                    !words.is_empty() && words.len() > utterance.chunk_ack_words
                };
                if new_chunk_heard {
                    if !is_tail_slice {
                        utterance.chunk_ack_words = words.len();
                    }
                    utterance.chunk_ack_samples = kept;
                    if self.settings.endpoint_ms >= 1_500 && !self.ptt && !self.is_speaking() {
                        self.chunk_heard = true;
                    }
                }
            }
        }
        utterance.stop_word_checked = true;
        self.utterance = Some(utterance);
    }

    fn finish_speech(&mut self, endpoint: bool) {
        self.chunk_heard = false;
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
                    && matched.index <= 1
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
                // Bluetooth A2DP speakers can emit up to ~1.5 s of buffered audio
                // tail right after `SpeakEnd(Done)`. If a follow-up utterance
                // started within 2.2 s of playback ending:
                // 1) If the entire utterance (up to 16 words) matches the just-
                //    spoken TTS reply (e.g. "Uh we'll make it feel way more alive"),
                //    drop it as tail echo and restore the follow-up window.
                // 2) Otherwise, if it BEGINS with a 3+ word echoed suffix of
                //    Jimmy's reply (e.g. "and proposed how to represent it. Yeah..."),
                //    strip ONLY the echoed prefix so none of Ryan's words are lost!
                if !self.ptt
                    && utterance.started_near_speak_end
                    && !self.recent_spoken_text.is_empty()
                    && !transcript.words.is_empty()
                {
                    // 1. Strip any echoed Bluetooth tail glued to the start of
                    //    real user speech FIRST so we never drop Ryan's words!
                    strip_leading_echo_prefix(&mut transcript.words, &self.recent_spoken_text);
                    // 2. If what remains is itself a pure Bluetooth post-TTS tail
                    //    (short <=4 words at >=35%, or longer 5..=16 words at >=60%),
                    //    drop it and restore the follow-up window.
                    let norm_tail: Vec<String> = transcript
                        .words
                        .iter()
                        .map(|w| normalized(&w.text))
                        .filter(|w| !w.is_empty())
                        .collect();
                    let is_pure_tail = if norm_tail.len() <= 4 {
                        is_echo_of_spoken(&norm_tail, &self.recent_spoken_text)
                    } else if norm_tail.len() <= 16 {
                        echo_overlap_percent(&norm_tail, &self.recent_spoken_text) >= 60
                    } else {
                        false
                    };
                    if is_pure_tail {
                        transcript.words.clear();
                    }
                }
                if self.recent_spoken_remaining == 0 {
                    self.recent_spoken_text.clear();
                }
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
                    let level = utterance.active_rms().clamp(250.0, 4_500.0);
                    self.speaker_level = Some(match self.speaker_level {
                        Some(prev) => prev * 0.5 + level * 0.5,
                        None => level,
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
        self.deferred_finals.clear();
        self.chunk_heard = false;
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
        let prev_spoken = std::mem::take(&mut self.spoken_text);
        if !prev_spoken.is_empty() {
            self.recent_spoken_text = prev_spoken.clone();
            self.recent_spoken_remaining = samples(2_200);
        }
        self.events.push_back(ServerEvent::SpeakEnd {
            turn: self.turn,
            reason,
        });
        self.speaking = false;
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
                // If the user finished a short non-interrupting utterance right
                // before TTS ended (not yet past 900ms silence), harvest it now
                // so brief answers like "yes" or "option two" are queued cleanly.
                if let Some(utterance) = self
                    .utterance
                    .as_ref()
                    .filter(|u| u.wake_required && u.silence >= samples(250) && u.elapsed >= samples(250))
                    && let Ok(mut transcript) =
                        self.stt.transcribe(&utterance.audio, &self.settings.recognition)
                {
                    filter_hallucination(&utterance.audio, &mut transcript);
                    if let Some(deferred) = extract_deferred_short_utterance(
                        &transcript,
                        &prev_spoken,
                        utterance,
                        self.speaker_level,
                    ) {
                        let audio = self.settings.retain_audio.then(|| {
                            let trim = utterance.silence.saturating_sub(samples(100));
                            let kept = utterance.audio.len().saturating_sub(trim);
                            utterance.audio[..kept].to_vec()
                        });
                        if self.deferred_finals.len() < 4 {
                            self.deferred_finals.push_back((deferred, audio));
                        }
                        self.utterance = None;
                    }
                }
                // Under active AEC, drop any stale wait_silence or wake attempt
                // while keeping a 200 ms pre-roll lead-in in case the user began
                // speaking right as the reply finished.
                self.listen_afresh();
                // Deliver any queued short utterances spoken while Jimmy was talking.
                while let Some((transcript, audio)) = self.deferred_finals.pop_front() {
                    self.open = false;
                    self.open_turn();
                    if let Some(pcm) = audio {
                        self.last_audio = Some((self.turn, pcm));
                    }
                    self.events.push_back(ServerEvent::Final {
                        turn: self.turn,
                        transcript,
                    });
                }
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
    let multi = wanted.len() >= 2;
    let window_match = words
        .windows(wanted.len())
        .enumerate()
        .find_map(|(index, heard)| {
            let mut probability = 1.0f32;
            for (pos, (target, word)) in wanted.iter().zip(heard).enumerate() {
                let spoken = normalized(&word.text);
                let alias = if multi && pos == 0 && target == "hey" {
                    matches!(
                        spoken.as_str(),
                        "hey" | "hay" | "hi" | "eh" | "ok" | "okay" | "yo"
                    )
                } else if multi && target == "jimmy" {
                    matches!(
                        spoken.as_str(),
                        "jimmy" | "jimmie" | "jimmi" | "jim" | "gimme" | "gimmy" | "jamie"
                    )
                } else {
                    matches!(
                        (target.as_str(), spoken.as_str()),
                        ("hey", "hay") | ("jimmy", "jimmie")
                    )
                };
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
        });
    if window_match.is_some() {
        return window_match;
    }
    if multi {
        // Handle fused single-token STT outputs like "heyjimmy" / "heyanna".
        let fused = wanted.concat();
        return words.iter().enumerate().find_map(|(index, word)| {
            let spoken = normalized(&word.text);
            let fused_match = spoken == fused
                || (wanted[0] == "hey"
                    && wanted.len() == 2
                    && wanted[1] == "jimmy"
                    && matches!(spoken.as_str(), "heyjimmy" | "heyjimmie" | "hijimmy"));
            fused_match.then(|| WakeMatch {
                index,
                count: 1,
                end: word.end.max(0.0),
                confidence: word.probability,
            })
        });
    }
    None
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

fn is_non_interrupting_backchannel(joined: &str) -> bool {
    matches!(
        joined,
        "okay"
            | "ok"
            | "alright"
            | "all right"
            | "cool"
            | "nice"
            | "neat"
            | "awesome"
            | "sweet"
            | "interesting"
            | "oh interesting"
            | "thats cool"
            | "that s cool"
            | "huh thats cool"
            | "huh that s cool"
            | "oh thats cool"
            | "oh that s cool"
            | "oh cool"
            | "oh nice"
            | "oh okay"
            | "oh ok"
            | "thank you"
            | "thanks"
            | "thank you so much"
            | "thanks a lot"
            | "youre welcome"
            | "you re welcome"
            | "no problem"
            | "got it"
            | "sounds good"
            | "all good"
            | "makes sense"
            | "that makes sense"
            | "good to know"
            | "i see"
            | "oh i see"
            | "fair enough"
            | "right"
            | "yeah"
            | "yep"
            | "yup"
            | "sure"
            | "uh huh"
            | "mm hmm"
            | "excellent"
            | "perfect"
            | "great"
            | "wonderful"
            | "wow"
            | "whoa"
            | "huh"
            | "yes"
            | "no"
            | "true"
            | "word"
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BargeInVerdict {
    None,
    /// Clear explicit stop/pause command or strong >=5-word foreground speech:
    /// cut off TTS right now (with optional pre-interrupt trim offset in seconds).
    Immediate(Option<f32>),
    /// 3-4 non-echo words with solid confidence: require 2 consecutive passes
    /// (~600 ms) so single-pass distorted Bluetooth echo glitches never self-cut
    /// while sustained user interruptions capture 100% of opening words.
    ConfirmMultiWord,
}

/// Evaluates whether `words` heard while Jimmy is actively playing TTS under
/// AEC should cut off Jimmy's speech.
///
/// Strict anti-ambient / anti-echo / anti-backchannel policy:
/// - Ambient noises, faint room audio, residual Bluetooth/speaker echo, and
///   short reactions/backchannels ("okay", "huh, that's cool", "yes", "nice")
///   NEVER cut off TTS. (Genuine short utterances are instead queued by
///   `extract_deferred_short_utterance` for delivery after TTS finishes.)
/// - Interrupts TTS IMMEDIATELY on:
///   1. Explicit dedicated stop/pause phrases ("stop", "hold on", "wait a second",
///      "wait a minute", "hang on", "pause", "cancel", "shut up", or
///      "<assistant_name> stop/pause/hold/wait"), OR
///   2. Strong multi-word speech (>= 5 real non-filler, non-backchannel, non-echo
///      foreground words with high confidence).
/// - Requires 2-pass confirmation on 3-4 word non-explicit bursts so distorted
///   1-pass speaker echo never cuts Jimmy off.
fn classify_barge_in(
    words: &[Word],
    spoken_text: &str,
    wake_phrase: &str,
    raw_peak_rms: f32,
    leveled_peak_rms: f32,
    speaker_level: Option<f32>,
) -> BargeInVerdict {
    // Reject faint raw residual speaker echo / room clicks BEFORE AGC gain.
    if raw_peak_rms > 0.0 && raw_peak_rms < 180.0 {
        return BargeInVerdict::None;
    }
    if leveled_peak_rms > 0.0 && leveled_peak_rms < 320.0 {
        return BargeInVerdict::None;
    }
    let mut heard: Vec<(String, f32, f32)> = Vec::new();
    for w in words {
        let norm = normalized(&w.text);
        if norm.is_empty()
            || matches!(
                norm.as_str(),
                "um" | "umm" | "uh" | "uhh" | "hmm" | "hm" | "er" | "ah" | "mm" | "mhm" | "oh"
            )
        {
            continue;
        }
        heard.push((norm, w.start.max(0.0), w.probability));
    }
    if heard.is_empty() {
        return BargeInVerdict::None;
    }
    let probs: Vec<f32> = heard.iter().map(|(_, _, p)| *p).filter(|&p| p > 0.0).collect();
    let avg_prob = if probs.is_empty() {
        1.0
    } else {
        probs.iter().sum::<f32>() / probs.len() as f32
    };
    if avg_prob < 0.45 {
        return BargeInVerdict::None;
    }
    let norm_words: Vec<String> = heard.iter().map(|(w, _, _)| w.clone()).collect();
    let joined = norm_words.join(" ");
    if is_non_interrupting_backchannel(&joined) {
        return BargeInVerdict::None;
    }
    // Reject quiet distant TV chatter far below the foreground speaker's level.
    if let Some(level) = speaker_level
        && leveled_peak_rms > 0.0
        && leveled_peak_rms < level * 0.28
    {
        return BargeInVerdict::None;
    }

    let wake_name = wake_phrase
        .split_whitespace()
        .map(normalized)
        .rfind(|w| !w.is_empty());

    // 1. Check whether the utterance BEGINS with a crisp explicit stop/pause
    //    command that is NOT part of Jimmy's own spoken text (e.g. "Hold on,
    //    tell session 80 to also run clippy" while Jimmy is talking about #80).
    if let Some((first_w, _, _)) = heard.first() {
        let second_w = heard.get(1).map(|(nw, _, _)| nw.as_str());
        if let Some(stop_tokens) = explicit_stop_tokens(first_w, second_w, wake_name.as_deref())
            && !spoken_contains_sequence(spoken_text, &stop_tokens)
        {
            return BargeInVerdict::Immediate(None);
        }
    }

    // 2. Reject speaker/Bluetooth echo of Jimmy's own TTS reply (handles digits
    //    like "80" <-> "eighty", compounds like "real-time" <-> "real time",
    //    contractions, content-word overlap, and 1-edit acoustic garbling).
    if is_echo_of_spoken(&norm_words, spoken_text) {
        return BargeInVerdict::None;
    }

    // 3. Explicit dedicated stop / pause commands anywhere in a non-echo burst
    //    (e.g. after brief room audio before the user says "hold on").
    for (idx, (w, start_secs, _)) in heard.iter().enumerate() {
        let next = heard.get(idx + 1).map(|(nw, _, _)| nw.as_str());
        if let Some(stop_tokens) = explicit_stop_tokens(w, next, wake_name.as_deref())
            && !spoken_contains_sequence(spoken_text, &stop_tokens)
        {
            let trim = (idx > 0 && *start_secs > 0.6).then_some(*start_secs);
            return BargeInVerdict::Immediate(trim);
        }
    }

    // 4. Real multi-word user speech during active TTS: require stronger STT
    //    confidence (>= 0.62) so distorted speaker residual doesn't cut Jimmy off.
    if avg_prob < 0.62 {
        return BargeInVerdict::None;
    }
    if norm_words.len() >= 5 {
        return BargeInVerdict::Immediate(None);
    }
    if norm_words.len() >= 3 {
        return BargeInVerdict::ConfirmMultiWord;
    }
    BargeInVerdict::None
}

fn explicit_stop_tokens<'a>(
    w: &'a str,
    next: Option<&'a str>,
    wake_name: Option<&str>,
) -> Option<Vec<&'a str>> {
    if matches!(w, "stop" | "pause" | "cancel") {
        return Some(vec![w]);
    }
    if matches!(
        (w, next),
        ("hold", Some("on" | "up"))
            | ("hang", Some("on"))
            | ("wait", Some("a" | "one" | "up" | "stop" | "hold" | "minute"))
            | ("shut", Some("up"))
            | ("excuse", Some("me"))
            | ("never", Some("mind"))
    ) {
        return Some(vec![w, next.unwrap()]);
    }
    // Only treat "<assistant_name> <cmd>" as a stop phrase when `<cmd>` is an
    // explicit stop/pause/repeat word — NEVER bare "<name> session ..." which
    // appears verbatim in Jimmy's own proactive updates!
    if wake_name.is_some_and(|n| w == n || (n == "jimmy" && w == "jimmie"))
        && let Some(cmd @ ("stop" | "pause" | "wait" | "hold" | "hang" | "quiet" | "shut" | "cancel" | "repeat")) = next
    {
        return Some(vec![w, cmd]);
    }
    None
}

fn explicit_non_echo_wake(words: &[Word], wake_phrase: &str, spoken_text: &str) -> bool {
    let wanted: Vec<String> = wake_phrase
        .split_whitespace()
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    if wanted.is_empty() {
        return false;
    }
    let refs: Vec<&str> = wanted.iter().map(String::as_str).collect();
    if spoken_contains_sequence(spoken_text, &refs) {
        return false;
    }
    // Require exact wake words (not loose aliases) when overriding an echo match.
    let norm: Vec<String> = words
        .iter()
        .map(|w| normalized(&w.text))
        .filter(|w| !w.is_empty())
        .collect();
    norm.windows(wanted.len()).any(|win| win == wanted.as_slice())
}

fn combined_spoken_text(current: &str, recent: &str) -> String {
    match (current.is_empty(), recent.is_empty()) {
        (true, true) => String::new(),
        (false, true) => current.to_owned(),
        (true, false) => recent.to_owned(),
        (false, false) => format!("{recent} {current}"),
    }
}

/// Extracts a genuine short non-interrupting user utterance spoken while Jimmy
/// was talking (e.g. "yes", "option two", "okay", "that's cool") so it can be
/// queued for the operator right after TTS finishes without cutting off speech.
fn extract_deferred_short_utterance(
    transcript: &Transcript,
    spoken_text: &str,
    utterance: &Utterance,
    speaker_level: Option<f32>,
) -> Option<Transcript> {
    if utterance.raw_peak_rms > 0.0 && utterance.raw_peak_rms < 180.0 {
        return None;
    }
    if utterance.peak_rms > 0.0 && utterance.peak_rms < 320.0 {
        return None;
    }
    if let Some(level) = speaker_level
        && utterance.peak_rms > 0.0
        && utterance.peak_rms < level * 0.28
    {
        return None;
    }
    let words = word_list(transcript);
    let norm_words: Vec<String> = words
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
    if norm_words.is_empty() {
        return None;
    }
    let probs: Vec<f32> = words
        .iter()
        .map(|w| w.probability)
        .filter(|&p| p > 0.0)
        .collect();
    if !probs.is_empty() {
        let avg_prob = probs.iter().sum::<f32>() / probs.len() as f32;
        if avg_prob < 0.50 {
            return None;
        }
    }
    if is_echo_of_spoken(&norm_words, spoken_text) {
        return None;
    }
    let mut clean = transcript.clone();
    clean.text = words_text(&words);
    clean.words = words;
    (!clean.text.is_empty()).then_some(clean)
}

fn spoken_contains_sequence(spoken_text: &str, seq: &[&str]) -> bool {
    if seq.is_empty() || spoken_text.is_empty() {
        return false;
    }
    let tokens: Vec<String> = spoken_text
        .split(|c: char| !c.is_alphanumeric())
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    tokens
        .windows(seq.len())
        .any(|win| win.iter().zip(seq).all(|(a, b)| a == b))
}

fn push_number_words(n: u32, out: &mut HashSet<String>) {
    const ONES: &[&str] = &[
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen",
    ];
    const TENS: &[&str] = &[
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if n < 20 {
        out.insert(ONES[n as usize].to_owned());
        if n == 0 {
            out.insert("oh".to_owned());
        }
        return;
    }
    if n < 100 {
        out.insert(TENS[(n / 10) as usize].to_owned());
        if !n.is_multiple_of(10) {
            out.insert(ONES[(n % 10) as usize].to_owned());
        }
        return;
    }
    if n < 1000 {
        out.insert(ONES[(n / 100) as usize].to_owned());
        out.insert("hundred".to_owned());
        let rem = n % 100;
        if rem > 0 {
            push_number_words(rem, out);
        }
        return;
    }
    if n < 10_000 {
        // Support both "two thousand twenty six" and "twenty twenty six" forms.
        out.insert(ONES[(n / 1000) as usize].to_owned());
        out.insert("thousand".to_owned());
        let rem = n % 1000;
        if rem > 0 {
            push_number_words(rem, out);
        }
        let hi = n / 100;
        let lo = n % 100;
        if hi >= 10 {
            push_number_words(hi, out);
            if lo > 0 {
                push_number_words(lo, out);
            }
        }
    }
}

fn expand_spoken_tokens(spoken_text: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for raw in spoken_text.split_whitespace() {
        let glued = normalized(raw);
        if !glued.is_empty() {
            set.insert(glued.clone());
        }
        if raw.contains('#') {
            set.insert("number".to_owned());
        }
        if raw.contains('.') && raw.chars().any(|c| c.is_ascii_digit()) {
            set.insert("point".to_owned());
        }
        if raw.contains('%') {
            set.insert("percent".to_owned());
        }
        // Split hyphenated/dotted/slashed tokens ("real-time" -> "real", "time";
        // "v0.2.1" -> "v", "0", "2", "1") and expand embedded numbers to words.
        for sub in raw.split(|c: char| !c.is_alphanumeric()) {
            let s = normalized(sub);
            if s.is_empty() {
                continue;
            }
            set.insert(s.clone());
            // Split alpha/digit runs like "v0" or "3d" into "v" + "0" / "3" + "d".
            let mut cur = String::new();
            let mut cur_digit = None;
            for ch in s.chars() {
                let d = ch.is_ascii_digit();
                if cur_digit.is_some_and(|prev| prev != d) && !cur.is_empty() {
                    if let Ok(num) = cur.parse::<u32>() {
                        push_number_words(num, &mut set);
                    }
                    set.insert(std::mem::take(&mut cur));
                }
                cur.push(ch);
                cur_digit = Some(d);
            }
            if !cur.is_empty() {
                if let Ok(num) = cur.parse::<u32>() {
                    push_number_words(num, &mut set);
                }
                set.insert(cur);
            }
        }
        // Expand common contractions so TTS "it's" matches STT "it is" / "its".
        match glued.as_str() {
            "its" => {
                set.insert("it".into());
                set.insert("is".into());
            }
            "dont" => {
                set.insert("do".into());
                set.insert("not".into());
            }
            "doesnt" => {
                set.insert("does".into());
                set.insert("not".into());
            }
            "didnt" => {
                set.insert("did".into());
                set.insert("not".into());
            }
            "cant" => {
                set.insert("can".into());
                set.insert("not".into());
            }
            "wont" => {
                set.insert("will".into());
                set.insert("not".into());
            }
            "youre" => {
                set.insert("you".into());
                set.insert("are".into());
            }
            "thats" => {
                set.insert("that".into());
                set.insert("is".into());
            }
            "whats" => {
                set.insert("what".into());
                set.insert("is".into());
            }
            "ill" => {
                set.insert("i".into());
                set.insert("will".into());
            }
            "ive" => {
                set.insert("i".into());
                set.insert("have".into());
            }
            "im" => {
                set.insert("i".into());
                set.insert("am".into());
            }
            _ => {}
        }
    }
    set
}

fn within_one_edit(a: &str, b: &str) -> bool {
    if !a.is_ascii() || !b.is_ascii() {
        return false;
    }
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len().abs_diff(bb.len()) > 1 {
        return false;
    }
    let (mut i, mut j, mut edits) = (0, 0, 0);
    while i < ab.len() && j < bb.len() {
        if ab[i] == bb[j] {
            i += 1;
            j += 1;
        } else {
            edits += 1;
            if edits > 1 {
                return false;
            }
            if ab.len() > bb.len() {
                i += 1;
            } else if bb.len() > ab.len() {
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
    }
    true
}

fn word_matches_spoken(word: &str, spoken_set: &HashSet<String>) -> bool {
    if spoken_set.contains(word) {
        return true;
    }
    // Symmetric contraction matching: heard "it's" matches spoken "it", etc.
    let contracted_root = match word {
        "its" => Some("it"),
        "thats" => Some("that"),
        "whats" => Some("what"),
        "dont" => Some("do"),
        "doesnt" => Some("does"),
        "didnt" => Some("did"),
        "cant" => Some("can"),
        "wont" => Some("will"),
        "youre" => Some("you"),
        "ill" | "ive" | "im" => Some("i"),
        _ => None,
    };
    if contracted_root.is_some_and(|root| spoken_set.contains(root)) {
        return true;
    }
    // Expand digits in heard word too (e.g. STT emitted "80" vs spoken "eighty").
    if let Ok(num) = word.parse::<u32>() {
        let mut expanded = HashSet::new();
        push_number_words(num, &mut expanded);
        if expanded.iter().any(|w| spoken_set.contains(w)) {
            return true;
        }
    }
    let w_chars = word.chars().count();
    if w_chars >= 3 {
        for s in spoken_set {
            let s_chars = s.chars().count();
            if s_chars >= 4
                && (within_one_edit(word, s)
                    || (w_chars >= 4
                        && (w_chars >= 5 || s_chars >= 5)
                        && word.chars().take(4).eq(s.chars().take(4))))
            {
                return true;
            }
        }
    }
    false
}

fn is_echo_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "it"
            | "its"
            | "this"
            | "that"
            | "to"
            | "of"
            | "in"
            | "on"
            | "at"
            | "for"
            | "and"
            | "or"
            | "uh"
            | "um"
            | "oh"
    )
}

fn echo_overlap_percent(heard: &[String], spoken_text: &str) -> usize {
    if heard.is_empty() || spoken_text.is_empty() {
        return 0;
    }
    let spoken_set = expand_spoken_tokens(spoken_text);
    if spoken_set.is_empty() {
        return 0;
    }
    let overlap = heard
        .iter()
        .filter(|w| word_matches_spoken(w, &spoken_set))
        .count();
    (overlap * 100) / heard.len()
}

fn is_echo_of_spoken(heard: &[String], spoken_text: &str) -> bool {
    if heard.is_empty() || spoken_text.is_empty() {
        return false;
    }
    let spoken_set = expand_spoken_tokens(spoken_text);
    if spoken_set.is_empty() {
        return false;
    }
    let overlap = heard
        .iter()
        .filter(|w| word_matches_spoken(w, &spoken_set))
        .count();
    if overlap * 100 >= heard.len() * 35 || (heard.len() <= 4 && overlap >= 2) {
        return true;
    }
    // Also check content words (ignoring filler/function stopwords like "this is")
    // so short garbled speaker bleeds like "this is one thing" vs "phases one through"
    // are caught without false-rejecting real multi-word user interruptions.
    let content: Vec<&String> = heard.iter().filter(|w| !is_echo_stopword(w)).collect();
    if content.len() >= 2 && content.len() <= 5 {
        let content_matches = content
            .iter()
            .filter(|w| word_matches_spoken(w, &spoken_set))
            .count();
        if content_matches * 100 >= content.len() * 50 {
            return true;
        }
    }
    false
}

/// Strips a leading Bluetooth post-TTS echo prefix (3..=10 words at the very
/// start of a follow-up utterance that align in order with the trailing words
/// of Jimmy's just-finished reply, e.g. `"and proposed how to represent it. Yeah..."`)
/// while preserving 100% of the user's real follow-up words immediately after.
fn strip_leading_echo_prefix(words: &mut Vec<Word>, recent_spoken_text: &str) {
    if words.len() < 5 || recent_spoken_text.is_empty() {
        return;
    }
    let spoken_tail: Vec<String> = recent_spoken_text
        .split(|c: char| !c.is_alphanumeric())
        .map(normalized)
        .filter(|w| !w.is_empty())
        .collect();
    if spoken_tail.len() < 3 {
        return;
    }
    // Focus on the final 14 ordered words of Jimmy's just-finished reply.
    let tail_start = spoken_tail.len().saturating_sub(14);
    let tail = &spoken_tail[tail_start..];
    let tail_set: HashSet<String> = tail.iter().cloned().collect();
    let max_prefix = words.len().saturating_sub(2).min(10);

    // Walk forward word-by-word from the start of the utterance, advancing a
    // monotonic cursor along `tail`. Stops immediately when user speech begins
    // (never eating across non-echo words like "Yeah,").
    let mut best_cut = 0usize;
    let mut matched = 0usize;
    let mut misses = 0usize;
    let mut tail_cursor = 0usize;
    for (idx, word) in words.iter().take(max_prefix).enumerate() {
        let w = normalized(&word.text);
        if w.is_empty() {
            continue;
        }
        // Search forward from `tail_cursor` (up to 4 tokens ahead) for an ordered match.
        let search_end = if matched == 0 {
            tail.len()
        } else {
            (tail_cursor + 4).min(tail.len())
        };
        let found = (tail_cursor..search_end).find(|&ti| {
            let s = &tail[ti];
            w == *s
                || (w.chars().count() >= 4
                    && s.chars().count() >= 4
                    && (within_one_edit(&w, s)
                        || ((w.chars().count() >= 5 || s.chars().count() >= 5)
                            && w.chars().take(4).eq(s.chars().take(4)))))
        });
        if let Some(ti) = found {
            matched += 1;
            tail_cursor = ti + 1;
            if matched >= 3 && (matched * 100) >= (idx + 1) * 75 {
                best_cut = idx + 1;
            }
            if tail_cursor >= tail.len() {
                break;
            }
        } else if matched == 0 && idx == 0 && matches!(w.as_str(), "uh" | "um" | "oh") {
            // Allow a single leading filler before the echo tail begins.
            misses += 1;
        } else if matched > 0 && misses == 0 && word_matches_spoken(&w, &tail_set) {
            misses += 1;
        } else {
            // Reached genuine new user speech — stop immediately!
            break;
        }
    }
    if best_cut >= 3 {
        words.drain(..best_cut);
    }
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
