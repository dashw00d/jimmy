//! Synchronous voice turn state machine, shared by native and browser hosts.
mod agc;
mod echo;
mod resample;
mod text;
mod vad;
mod voice;
mod wake;

pub use agc::SpeechAgc;
pub use resample::Resampler;
pub use text::speech_text;
pub use vad::{EnergyVad, filter_hallucination};
pub use voice::{Note, Speaker, TurnInfo, TurnSource, VoiceMatch};

use jimmy_proto::{
    ClientEvent, Codec, Configure, EndReason, INPUT_RATE, Mode, OUTPUT_RATE, PROTOCOL, ServerEvent,
    Transcript, Turn, Word,
};
use std::collections::VecDeque;
use text::Chunker;

use echo::{
    combined_spoken_text, echo_overlap_percent, is_late_echo, strip_leading_echo_prefix,
};
use voice::excerpt;
use wake::{
    Call, Listening, begins_with_stop, find_call, find_clipped_name, find_wake, is_filler, is_quick_repeat_command,
    mentions_name, strip_trailing_stop_word, without_name,
};

const FRAME: usize = 320;
const PRE_ROLL: usize = 12_800;
const WAKE_ROLLING_MAX: usize = 51_200; // 3.2 s rolling wake/barge-in window during TTS
const WAKE_ROLLING_KEEP: usize = 25_600; // retain newest 1.6 s when sliding window
const DEFAULT_MAX_UTTERANCE_SECS: u32 = 25;
/// Longest hands-free turn that is not known to be the user still talking.
/// Without a limit a television can hold a turn open for minutes.
const MAX_UNVERIFIED_SECS: u32 = 120;
/// Quiet after which a hands-free host stops looking for a wake phrase in what
/// it heard and starts over with the next sound.
const WAKE_QUIET_MS: u32 = 900;
/// Stretch of a turn that is checked for whose voice it is, and how often.
/// Lead kept before a voice that is much louder than the sound before it.
const LOUDER_LEAD_MS: u32 = 500;
/// How long such a voice is also listened to on its own.
const LOUDER_LISTEN_MS: u32 = 1_800;
const VOICE_WINDOW_MS: u32 = 3_000;
const VOICE_STEP_MS: u32 = 2_000;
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
    /// How long after an announcement the name alone is enough to reply (ms).
    /// Announcements never open the microphone by themselves.
    pub name_window_ms: u32,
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
    /// Say "the assistant" instead of the wake name, so that the name in the
    /// microphone always means that somebody else said it.
    pub avoid_own_name: bool,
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
            name_window_ms: 12_000,
            partial_ms: 300,
            wake_pass_ms: 400,
            max_utterance_secs: DEFAULT_MAX_UTTERANCE_SECS,
            retain_audio: false,
            post_speak_guard_ms: 0,
            stop_words: Vec::new(),
            avoid_own_name: false,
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
    source: TurnSource,
    /// The call interrupted Jimmy, so it listens instead of asking "What's up?".
    quiet_call: bool,
    /// `fg_level` when the turn began. The level may drift from it only so far,
    /// or background sound would slowly become the foreground.
    fg_anchor: Option<f32>,
    /// Speech arrived since the last wake pass.
    heard_since_pass: bool,
    /// A missed call in this stretch of sound has been noted.
    noted: bool,
    voice: VoiceWatch,
    /// How loud speech has been lately at its peaks, before any gain.
    usual_level: f32,
    /// Frames in a row far above `usual_level`.
    louder_frames: u32,
    /// The request to stop that opened the turn, and what Jimmy was saying.
    stopped: Option<(String, String)>,
    /// Where in `audio` a louder voice came in.
    louder_from: Option<usize>,
    /// The next wake pass takes only the louder voice.
    louder_pass: bool,
}

/// Follows whose voice an open turn holds.
#[derive(Default)]
struct VoiceWatch {
    /// Samples of the turn that have been judged.
    checked: usize,
    /// Where the last stretch ended that did not sound like someone else.
    end: usize,
    /// Consecutive stretches in someone else's voice.
    others: u8,
    /// The user has been heard in this turn.
    user: bool,
    /// Samples up to which the turn was searched for a new wake phrase.
    wake_checked: usize,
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
            source: TurnSource::FollowUp,
            quiet_call: false,
            fg_anchor: None,
            heard_since_pass: false,
            noted: false,
            voice: VoiceWatch::default(),
            usual_level: 0.0,
            louder_frames: 0,
            stopped: None,
            louder_from: None,
            louder_pass: false,
        }
    }

    /// Follows the level of voiced frames. True once a voice has come in that
    /// is much louder than the sound so far.
    fn louder_voice(&mut self, raw_rms: f32) -> bool {
        if self.usual_level == 0.0 {
            self.usual_level = raw_rms;
        }
        if raw_rms < 400.0 || raw_rms < self.usual_level * 2.0 {
            let pace = if raw_rms > self.usual_level { 0.2 } else { 0.02 };
            self.usual_level += (raw_rms - self.usual_level) * pace;
            self.louder_frames = 0;
            return false;
        }
        self.louder_frames += 1;
        if self.louder_frames < 4 {
            return false;
        }
        self.usual_level = raw_rms;
        self.louder_frames = 0;
        true
    }

    fn active_rms(&self) -> f32 {
        if self.rms_frames == 0 {
            return 50.0;
        }
        ((self.rms_sum / self.rms_frames as f64) as f32).max(50.0)
    }

    /// Takes the level of the person who called as the foreground of the turn.
    /// A far or quiet voice sets none, so that nothing it says is filtered.
    fn set_foreground(&mut self) -> Option<f32> {
        self.fg_level =
            (self.peak_rms >= 250.0).then(|| self.active_rms().clamp(250.0, 4_500.0));
        self.fg_anchor = self.fg_level;
        self.fg_level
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
    /// The current speech is an announcement nobody asked for.
    announcing: bool,
    /// Whether a turn was waiting for its reply when the announcement began.
    open_before: bool,
    /// Samples left in which the name alone counts as a wake phrase.
    name_window: usize,
    /// Samples left in which a longer lead-in is kept, because the user was
    /// already talking when the reply ended.
    carry: usize,
    voice: Option<Box<dyn VoiceMatch>>,
    notes: VecDeque<Note>,
    last_turn: Option<TurnInfo>,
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
            announcing: false,
            open_before: false,
            name_window: 0,
            carry: 0,
            voice: None,
            notes: VecDeque::new(),
            last_turn: None,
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

    /// Lets the session tell the user's voice from others.
    pub fn set_voice_match(&mut self, voice: Option<Box<dyn VoiceMatch>>) {
        self.voice = voice;
    }

    /// Takes the next explanation of what the session decided about a sound.
    pub fn take_note(&mut self) -> Option<Note> {
        self.notes.pop_front()
    }

    /// Takes where the most recently finalized turn came from.
    pub fn take_turn_info(&mut self) -> Option<TurnInfo> {
        self.last_turn.take()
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
                if let Some(utterance) = &mut self.utterance {
                    utterance.source = TurnSource::PushToTalk;
                }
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
            ClientEvent::Announce { text } if !text.trim().is_empty() => self.announce(&text),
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
            self.open = self.is_turn_open();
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
                            // A turn still waits for its reply after an announcement.
                            let waiting = self.announcing && self.open_before;
                            self.end_speak(EndReason::Done);
                            self.open = waiting || self.is_turn_open();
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
        self.name_window = self.name_window.saturating_sub(FRAME);
        if self.carry > 0 {
            self.carry = self.carry.saturating_sub(FRAME);
        }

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
                if wait.silence >= samples(500) {
                    self.wait_silence = None;
                }
                self.remember(frame);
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
                        utterance.fg_anchor = utterance.fg_level;
                    }
                }
            } else {
                if listening {
                    self.remember(frame);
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
                    self.remember(frame);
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
        if utterance.wake_required
            && voiced
            && utterance.louder_voice(raw_rms)
            && utterance.louder_from.is_none()
        {
            // Someone speaks up over a television or Jimmy's echo. Together
            // the recognizer often makes out only one of them, or neither.
            let lead = samples(LOUDER_LEAD_MS);
            utterance.louder_from = Some(utterance.audio.len().saturating_sub(lead));
            utterance.louder_pass = true;
            utterance.next_pass = utterance.elapsed + samples(350);
        }
        if active_speech {
            if utterance.bare_wake_pending
                && utterance.audio.len() > utterance.wake_end_samples + samples(250)
            {
                utterance.bare_wake_pending = false;
            }
            utterance.silence = 0;
            utterance.heard_since_pass = true;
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
                // and cut off quieter trailing clauses mid-sentence. Staying near
                // the level the turn began at keeps a television that talks on
                // after the user from slowly becoming the foreground.
                let anchor = utterance.fg_anchor.unwrap_or(*fg);
                let low = (anchor * 0.6).clamp(250.0, 4_500.0);
                let high = (anchor * 1.6).clamp(low, 4_500.0);
                *fg = (*fg * 0.92 + rms * 0.08).clamp(low, high);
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
        let mut max_secs = self.settings.max_utterance_secs.clamp(5, 600);
        if !self.ptt && !(utterance.voice.user && utterance.voice.others == 0) {
            max_secs = max_secs.min(MAX_UNVERIFIED_SECS);
        }
        let rollover = utterance.audio.len() >= max_secs as usize * INPUT_RATE as usize;
        if utterance.wake_required {
            // In fast-wake mode (Plaud), run an immediate wake pass ~200 ms after
            // speech stops so bare "Hey Jimmy" doesn't wait for the next timer tick.
            let hands_free = self.settings.wake_pass_ms < 400;
            let pause_wake_trigger = hands_free
                && utterance.silence == samples(200)
                && utterance.elapsed >= samples(350);
            // Nothing new was said since the last pass, so it would hear the same.
            let stale = hands_free && !utterance.heard_since_pass && !endpoint;
            if hands_free && utterance.silence >= samples(WAKE_QUIET_MS) {
                self.drop_quiet_wake_audio();
            } else if pause_wake_trigger || utterance.elapsed >= utterance.next_pass && !stale
                || endpoint
            {
                self.check_wake(endpoint);
                if endpoint {
                    self.finish_speech(true);
                }
            }
        } else if endpoint || rollover {
            if rollover && !endpoint && !self.ptt {
                self.notes.push_back(Note::Ended {
                    why: "reached the longest hands-free turn",
                });
            }
            self.finish_speech(endpoint);
            if rollover && self.ptt {
                self.start_speech(false);
                if let Some(utterance) = &mut self.utterance {
                    utterance.source = TurnSource::PushToTalk;
                }
            }
        } else if self.voice_due() {
            self.watch_voice();
        } else if self.wake_retry_due() {
            self.check_wake_retry();
        } else if let Some(utterance) = &self.utterance
            && utterance.followup_turn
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
        } else if let Some(utterance) = &self.utterance
            && !self.ptt
            && !utterance.stop_word_checked
            && utterance.silence >= samples(600)
            && utterance.audio.len() > samples(600)
        {
            self.check_stop_word();
        } else if self.settings.partial_ms > 0
            && self
                .utterance
                .as_ref()
                .is_some_and(|utterance| utterance.elapsed >= utterance.next_pass)
        {
            self.partial();
        }
    }

    /// Whether the name or a stop is listened for while Jimmy talks. Without
    /// echo cancellation only hands-free listening does, which compares all it
    /// hears with what Jimmy says.
    fn can_be_talked_over(&self) -> bool {
        self.is_actively_playing()
            && (self.settings.echo_cancelled || self.settings.wake_pass_ms < 400)
    }

    fn start_speech(&mut self, wake_required: bool) {
        let mut utterance = Utterance::new(
            self.pre_roll.drain(..).collect(),
            wake_required,
            self.settings.partial_ms,
        );
        if wake_required {
            if self.can_be_talked_over() {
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

    /// Speaks something nobody asked for. It never opens the microphone: only
    /// the wake phrase, the name or push-to-talk begin a turn afterwards.
    fn announce(&mut self, text: &str) {
        if self.is_turn_open() {
            // The user has the floor. The host hears that this was not said.
            self.events.push_back(ServerEvent::SpeakEnd {
                turn: self.turn,
                reason: EndReason::Cancelled,
            });
            return;
        }
        if self.queued_text + self.chunker.buffered() + text.len() > MAX_QUEUED_TEXT {
            self.error("queue_full", "Speech queue is full");
            return;
        }
        if !self.is_speaking() && self.chunker.buffered() == 0 {
            self.announcing = true;
            self.open_before = self.open;
        }
        self.open_turn();
        self.chunker.append(text);
        self.enqueue_text(true);
        self.flush = true;
    }

    /// Keeps the newest sound as lead-in for the next turn, so that its first
    /// syllable is not lost.
    fn remember(&mut self, frame: &[i16]) {
        let limit = if self.carry > 0 {
            WAKE_ROLLING_MAX
        } else {
            PRE_ROLL
        };
        self.pre_roll.extend(frame);
        let extra = self.pre_roll.len().saturating_sub(limit);
        self.pre_roll.drain(..extra);
    }

    fn drop_quiet_wake_audio(&mut self) {
        if let Some(utterance) = self.utterance.take() {
            let lead = utterance.audio.len().saturating_sub(PRE_ROLL);
            self.pre_roll.clear();
            self.pre_roll.extend(&utterance.audio[lead..]);
        }
    }

    fn check_wake(&mut self, endpoint: bool) {
        let mut utterance = self.utterance.take().expect("wake audio");
        utterance.heard_since_pass = false;
        let playing = self.can_be_talked_over();
        // Take turns between all of the sound and only the louder voice in it.
        let louder = utterance.louder_from.filter(|_| utterance.louder_pass && !endpoint);
        utterance.louder_pass = louder.is_none();
        let from = louder.unwrap_or(0);
        let audio = &utterance.audio[from..];
        match self.stt.transcribe(audio, &self.settings.recognition) {
            Ok(mut transcript) => {
                filter_hallucination(audio, &mut transcript);
                transcript.words = word_list(&transcript);
                let call = self.heard_call(&utterance, &transcript, playing).or_else(|why| {
                    let clipped = playing.then(|| self.clipped_name(audio, &transcript.words));
                    clipped.flatten().ok_or(why)
                });
                let call = call.and_then(|call| {
                    if self.means_to_stop(&call, &utterance, audio) {
                        Ok(call)
                    } else {
                        Err(None)
                    }
                });
                match call {
                    Ok(call) => {
                        utterance.audio.drain(..from);
                        self.answer_call(utterance, call, &transcript, playing);
                        return;
                    }
                    Err(Some(why)) if !utterance.noted => {
                        utterance.noted = true;
                        self.notes.push_back(Note::NotCalled {
                            why,
                            heard: excerpt(&transcript),
                        });
                    }
                    Err(_) => {}
                }
            }
            Err(error) => self.error("stt", error),
        }
        self.keep_listening(utterance, endpoint, playing);
    }

    /// Looks for a call in what was heard. An error may say why a mention of
    /// the name did not count.
    /// Echo cancellation can swallow the first sound of someone who talks over
    /// Jimmy, and "Jimmy" arrives as "Amy". That is only good enough when the
    /// voice is the user's.
    fn clipped_name(&mut self, audio: &[i16], words: &[Word]) -> Option<Call> {
        let voice = self.voice.as_mut()?;
        let (name, matched) = find_clipped_name(words, &self.settings.wake)?;
        let start = (words[matched.index].start.max(0.0) * INPUT_RATE as f32) as usize;
        let audio = audio.get(start..)?;
        matches!(voice.identify(audio), Speaker::User(_)).then_some(Call::Name(name, matched))
    }

    /// A television says "hold on" too, and then goes on talking. Once Jimmy
    /// knows the user's voice, a stop counts when it is all that was said, or
    /// when it is the user who goes on.
    fn means_to_stop(&mut self, call: &Call, utterance: &Utterance, audio: &[i16]) -> bool {
        let Call::Stop { from, alone_until, .. } = call else {
            return true;
        };
        let Some(voice) = self.voice.as_mut().filter(|voice| voice.knows_user()) else {
            return true;
        };
        let heard = audio.len() as f32 / INPUT_RATE as f32;
        let over = alone_until
            .is_some_and(|end| utterance.silence >= samples(200) || heard - end >= 0.4);
        let start = (from.unwrap_or(0.0).max(0.0) * INPUT_RATE as f32) as usize;
        over || voice.identify(audio.get(start..).unwrap_or(audio)).is_user()
    }

    fn heard_call(
        &self,
        utterance: &Utterance,
        transcript: &Transcript,
        playing: bool,
    ) -> Result<Call, Option<&'static str>> {
        let words = &transcript.words;
        let mentioned = mentions_name(words, &self.settings.wake);
        // Judge the microphone's own level. Gain can make a trace of speaker
        // echo as loud as a voice.
        let raw = utterance.raw_peak_rms;
        if playing && raw > 0.0 && raw < 180.0 {
            return Err(mentioned.then_some("too quiet while Jimmy talks"));
        }
        let spoken = combined_spoken_text(&self.spoken_text, &self.recent_spoken_text);
        let call = find_call(
            words,
            Listening {
                wake_phrase: &self.settings.wake,
                spoken: &spoken,
                talking: playing,
                echoes: playing || self.recent_spoken_remaining > 0,
                name_wakes: self.name_window > 0,
            },
        );
        match call {
            // Only the name may come from far away. A quiet "stop" is likely
            // to be a television or someone in another room.
            Some(Call::Stop { .. })
                if utterance.peak_rms > 0.0
                    && (utterance.peak_rms < 320.0
                        || self
                            .speaker_level
                            .is_some_and(|level| utterance.peak_rms < level * 0.28)) =>
            {
                Err(None)
            }
            Some(call) => Ok(call),
            None if playing => Err(mentioned.then_some("sounded like Jimmy's own speech")),
            None => Err(mentioned.then_some("the name without the wake phrase")),
        }
    }

    /// Opens a turn for a call, stopping Jimmy's speech if there is any.
    fn answer_call(
        &mut self,
        mut utterance: Utterance,
        call: Call,
        transcript: &Transcript,
        playing: bool,
    ) {
        if playing {
            self.notes.push_back(Note::Interrupted {
                by: match &call {
                    Call::Wake(..) => "the wake phrase",
                    Call::Name(..) => "its name",
                    Call::Stop { .. } => "a request to stop",
                },
                heard: excerpt(transcript),
            });
        }
        let spoken = combined_spoken_text(&self.spoken_text, &self.recent_spoken_text);
        if self.open {
            self.cancel();
        }
        self.name_window = 0;
        self.open_turn();
        utterance.wake_required = false;
        utterance.quiet_call = playing;
        utterance.source = match &call {
            Call::Wake(..) => TurnSource::Wake,
            Call::Name(..) => TurnSource::Name,
            Call::Stop { .. } => TurnSource::Stop,
        };
        match call {
            Call::Wake(phrase, matched) | Call::Name(phrase, matched) => {
                self.events.push_back(ServerEvent::Wake {
                    turn: self.turn,
                    phrase: phrase.clone(),
                    confidence: matched.confidence,
                });
                // Keep the phrase as recognition context. Decoding its clipped tail
                // in isolation can turn the last syllable into spurious command words.
                utterance.wake_match = Some((phrase, matched.end));
                utterance.wake_end_samples = (matched.end * INPUT_RATE as f32).round() as usize;
                utterance.bare_wake_pending = utterance.command_words(transcript).is_empty();
            }
            Call::Stop { from, said, .. } => {
                utterance.stopped = Some((said, spoken));
                if let Some(start) = from {
                    let cut = ((start - 0.25).max(0.0) * INPUT_RATE as f32).round() as usize;
                    utterance.audio.drain(..cut.min(utterance.audio.len()));
                }
            }
        }
        self.events
            .push_back(ServerEvent::SpeechStart { turn: self.turn });
        self.speaker_level = utterance.set_foreground();
        utterance.next_pass = utterance.elapsed + samples(self.settings.partial_ms);
        self.utterance = Some(utterance);
    }

    /// Goes on looking for a call after a pass that found none.
    fn keep_listening(&mut self, mut utterance: Utterance, endpoint: bool, playing: bool) {
        let hands_free = self.settings.wake_pass_ms < 400;
        if endpoint || !(playing || hands_free) && utterance.elapsed >= samples(2_400) {
            self.wait_silence = (utterance.silence < samples(500)).then_some(WaitSilence {
                silence: utterance.silence,
                elapsed: 0,
                level: utterance.active_rms(),
                surge: 0,
            });
            return;
        }
        if playing && utterance.silence >= samples(WAKE_QUIET_MS) {
            return;
        }
        if playing || hands_free {
            // Slide a window over sound that does not stop, such as a
            // television or a long reply, so that no moment goes unheard.
            if utterance.audio.len() > WAKE_ROLLING_MAX {
                let extra = utterance.audio.len() - WAKE_ROLLING_KEEP;
                utterance.audio.drain(..extra);
                utterance.louder_from = utterance.louder_from.and_then(|at| at.checked_sub(extra));
            }
        }
        utterance.louder_from = utterance
            .louder_from
            .filter(|from| utterance.audio.len() - from <= samples(LOUDER_LISTEN_MS));
        let step = if playing || utterance.louder_from.is_some() {
            self.settings.wake_pass_ms.clamp(200, 350)
        } else if hands_free && utterance.elapsed >= samples(2_400) {
            // The window holds each phrase for longer than this.
            800
        } else {
            self.settings.wake_pass_ms.max(200)
        };
        utterance.next_pass = utterance.elapsed + samples(step);
        self.utterance = Some(utterance);
    }

    fn voice_due(&self) -> bool {
        !self.ptt
            && self.voice.is_some()
            && self.utterance.as_ref().is_some_and(|utterance| {
                utterance.audio.len() >= samples(VOICE_WINDOW_MS)
                    && utterance.audio.len() >= utterance.voice.checked + samples(VOICE_STEP_MS)
            })
    }

    /// Notices when somebody else has taken over an open turn, and ends it
    /// where the user stopped.
    fn watch_voice(&mut self) {
        let (Some(utterance), Some(voice)) = (&mut self.utterance, &mut self.voice) else {
            return;
        };
        let watch = &mut utterance.voice;
        watch.checked = utterance.audio.len();
        let window = utterance.audio.len() - samples(VOICE_WINDOW_MS);
        let speaker = voice.identify(&utterance.audio[window..]);
        if !speaker.is_other() {
            watch.others = 0;
            watch.end = watch.checked;
            watch.user |= speaker.is_user();
            return;
        }
        watch.others += 1;
        if watch.others < 2 {
            return;
        }
        let end = watch.end.max(utterance.wake_end_samples);
        if !watch.user && end > 0 {
            // A short command may be over before the first full stretch.
            let until = end.max(samples(VOICE_WINDOW_MS)).min(utterance.audio.len());
            watch.user = voice.identify(&utterance.audio[..until]).is_user();
        }
        if watch.user {
            let end = end.max(samples(VOICE_WINDOW_MS));
            utterance.audio.truncate(end);
            utterance.silence = 0;
        } else if !utterance.followup_turn {
            // Whoever called is not someone Jimmy knows. Let them finish.
            return;
        }
        self.notes.push_back(Note::Ended {
            why: "someone else was talking",
        });
        self.finish_speech(true);
    }

    fn wake_retry_due(&self) -> bool {
        self.settings.wake_pass_ms < 400
            && !self.ptt
            && self.utterance.as_ref().is_some_and(|utterance| {
                utterance.followup_turn
                    && !utterance.voice.user
                    && utterance.heard_since_pass
                    && utterance.audio.len() >= samples(3_000)
                    && utterance.audio.len() >= utterance.voice.wake_checked + samples(1_000)
            })
    }

    /// Hears the wake phrase in a turn that background sound opened. Without
    /// this the user would be talking into a turn that never ends.
    fn check_wake_retry(&mut self) {
        let Some(mut utterance) = self.utterance.take() else {
            return;
        };
        utterance.heard_since_pass = false;
        utterance.voice.wake_checked = utterance.audio.len();
        let start = utterance.audio.len() - samples(2_600);
        if let Ok(Some(mut transcript)) = self
            .stt
            .try_partial(&utterance.audio[start..], &self.settings.recognition)
        {
            filter_hallucination(&utterance.audio[start..], &mut transcript);
            transcript.words = word_list(&transcript);
            let words = &transcript.words;
            if let Some(matched) = find_wake(&self.settings.wake, words)
                && let Some(first) = words.get(matched.index)
                && (matched.index == 0 && first.start >= 0.5
                    || matched.index > 0 && first.start - words[matched.index - 1].end >= 0.5)
            {
                let cut = start + ((first.start - 0.2).max(0.0) * INPUT_RATE as f32) as usize;
                let offset = (cut - start) as f32 / INPUT_RATE as f32;
                utterance.audio.drain(..cut);
                for word in &mut transcript.words {
                    word.start -= offset;
                    word.end -= offset;
                }
                let matched = wake::WakeMatch {
                    end: (matched.end - offset).max(0.0),
                    ..matched
                };
                utterance.followup_turn = false;
                utterance.started_near_speak_end = false;
                utterance.voice = VoiceWatch::default();
                self.notes.push_back(Note::Ignored {
                    why: "the wake phrase came after it",
                    heard: "background sound in an open turn".into(),
                });
                self.events
                    .push_back(ServerEvent::SpeechEnd { turn: self.turn });
                let call = Call::Wake(self.settings.wake.clone(), matched);
                self.answer_call(utterance, call, &transcript, false);
                return;
            }
        }
        self.utterance = Some(utterance);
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
            if let Some(Call::Wake(_, matched) | Call::Name(_, matched)) = self.addressed(&words)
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

    /// Finds Jimmy's name at the start of a follow-up, with or without the rest
    /// of the wake phrase. The words belong to the call, not to the command.
    fn addressed(&self, words: &[Word]) -> Option<Call> {
        let call = find_call(
            words,
            Listening {
                wake_phrase: &self.settings.wake,
                spoken: &self.recent_spoken_text,
                talking: false,
                echoes: true,
                name_wakes: true,
            },
        )?;
        let early = match &call {
            Call::Wake(_, matched) => matched.index <= 1,
            Call::Name(_, matched) => words[..matched.index]
                .iter()
                .all(|word| is_filler(&normalized(&word.text))),
            Call::Stop { .. } => false,
        };
        early.then_some(call)
    }

    fn finish_speech(&mut self, endpoint: bool) {
        self.chunk_heard = false;
        let Some(mut utterance) = self.utterance.take() else {
            return;
        };
        if utterance.wake_required {
            return;
        }
        let trim = if utterance.wake_match.is_some() {
            utterance.silence.saturating_sub(samples(100))
        } else {
            0
        };
        let kept = utterance.audio.len().saturating_sub(trim);
        let speaker = match &mut self.voice {
            Some(voice) => voice.identify(&utterance.audio[..kept]),
            None => Speaker::Unsure,
        };
        let mut late_call = None;
        let mut misheard = None;
        let result = transcribe_chunked(
            &mut self.stt,
            &utterance.audio[..kept],
            &self.settings.recognition,
        )
        .map(|mut transcript| {
            // The first second of "she yearned to see her" can sound like "hey
            // Jimmy". Someone else's words need the name in the whole of it.
            if utterance.wake_match.is_some()
                && speaker.is_other()
                && !mentions_name(&word_list(&transcript), &self.settings.wake)
            {
                misheard = Some(excerpt(&transcript));
                transcript.words.clear();
                return transcript;
            }
            let mut words = utterance.command_words(&transcript);
            if utterance.followup_turn
                && utterance.wake_match.is_none()
                && !self.ptt
                && let Some((source, matched)) = match self.addressed(&words) {
                    Some(Call::Wake(_, matched)) => Some((TurnSource::Wake, matched)),
                    // A name alone does not make up for the wrong voice.
                    Some(Call::Name(_, matched)) if !speaker.is_other() => {
                        Some((TurnSource::Name, matched))
                    }
                    _ => None,
                }
            {
                utterance.wake_match = Some((self.settings.wake.clone(), matched.end));
                utterance.source = source;
                words.drain(..matched.index + matched.count);
                late_call = Some(matched.confidence);
            }
            transcript.words = std::mem::take(&mut utterance.agreement).finish(words);
            strip_trailing_stop_word(&mut transcript.words, &self.settings.stop_words);
            transcript
        });
        let wake = utterance.wake_match.is_some();
        let bare_wake = wake
            && misheard.is_none()
            && endpoint
            && result
                .as_ref()
                .is_ok_and(|transcript| transcript.words.is_empty());
        let wake_reply = bare_wake
            && !utterance.quiet_call
            && self.settings.wake_reply
            && self.tts.available()
            && !self.is_speaking()
            && self.chunker.buffered() == 0;
        if let Some(confidence) = late_call {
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
        let mut transcript = match result {
            Ok(_) if wake_reply => {
                let reply = WAKE_REPLIES[self.next_wake_reply];
                self.next_wake_reply = (self.next_wake_reply + 1) % WAKE_REPLIES.len();
                self.enqueue_speech(reply.into());
                self.flush = true;
                return;
            }
            Ok(transcript) => transcript,
            Err(error) => {
                self.error("stt", error);
                return;
            }
        };
        if let Some(heard) = misheard {
            self.notes.push_back(Note::Ignored {
                why: "not your voice, and no name when read again",
                heard,
            });
        }
        if utterance.source == TurnSource::FollowUp
            && utterance.followup_turn
            && !transcript.words.is_empty()
        {
            self.drop_stray_words(&utterance, &mut transcript, speaker);
        }
        if let Some((said, spoken)) = &utterance.stopped
            && !begins_with_stop(&transcript.words, &self.settings.wake)
        {
            // The second reading lost the stop, among Jimmy's last words or
            // because it is so short. Only a real request may replace it.
            let heard: Vec<_> = transcript.words.iter().map(|w| normalized(&w.text)).collect();
            if heard.len() <= 4 || echo_overlap_percent(&heard, spoken) >= 50 {
                transcript.words = vec![Word {
                    text: said.clone(),
                    start: 0.0,
                    end: 0.0,
                    probability: 0.0,
                }];
            }
        }
        if self.recent_spoken_remaining == 0 {
            self.recent_spoken_text.clear();
        }
        transcript.text = words_text(&transcript.words);
        if transcript.words.is_empty() {
            if utterance.quiet_call {
                // The user stopped Jimmy by name and has not said why yet.
                self.followup = samples(self.settings.followup_ms);
            } else if utterance.followup_remaining > 0 {
                // Brief speaker reverb or background sound inside the follow-up
                // window — restore the remaining window so the user can still
                // answer without repeating the wake phrase.
                self.followup = utterance
                    .followup_remaining
                    .saturating_sub(utterance.elapsed);
            }
        } else {
            if utterance.peak_rms >= 250.0 {
                let level = utterance.active_rms().clamp(250.0, 4_500.0);
                self.speaker_level = Some(match self.speaker_level {
                    Some(prev) => prev * 0.5 + level * 0.5,
                    None => level,
                });
            }
            let info = TurnInfo {
                turn: self.turn,
                source: utterance.source,
                speaker,
                capped: !endpoint && !self.ptt && utterance.source != TurnSource::PushToTalk,
            };
            if info.deliberate()
                && info.source != TurnSource::FollowUp
                && let Some(voice) = &mut self.voice
            {
                voice.learn(&utterance.audio[..kept]);
            }
            self.last_turn = Some(info);
            if self.settings.retain_audio {
                let mut audio = utterance.audio;
                audio.truncate(kept);
                self.last_audio = Some((self.turn, audio));
            }
        }
        self.events.push_back(ServerEvent::Final {
            turn: self.turn,
            transcript,
        });
    }

    /// Removes what the user did not say from an answer given without a wake
    /// phrase: other voices, and the end of Jimmy's own reply.
    fn drop_stray_words(
        &mut self,
        utterance: &Utterance,
        transcript: &mut Transcript,
        speaker: Speaker,
    ) {
        if speaker.is_other() {
            self.notes.push_back(Note::Ignored {
                why: "not your voice",
                heard: excerpt(transcript),
            });
            transcript.words.clear();
            return;
        }
        // Bluetooth speakers can go on for a second or more after `speak.end`.
        if !utterance.started_near_speak_end || self.recent_spoken_text.is_empty() {
            return;
        }
        // Strip the end of the reply off the front of what the user said. If
        // the rest is still only the reply, there was nothing else.
        strip_leading_echo_prefix(&mut transcript.words, &self.recent_spoken_text);
        if speaker.is_user() {
            return;
        }
        let rest: Vec<String> = transcript
            .words
            .iter()
            .map(|word| normalized(&word.text))
            .filter(|word| !word.is_empty())
            .collect();
        if is_late_echo(&rest, &self.recent_spoken_text) {
            self.notes.push_back(Note::Ignored {
                why: "sounded like Jimmy's own speech",
                heard: excerpt(transcript),
            });
            transcript.words.clear();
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

    fn enqueue_speech(&mut self, mut text: String) {
        if self.settings.avoid_own_name {
            text = without_name(&text, &self.settings.wake);
        }
        self.followup = 0;
        self.name_window = 0;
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
        self.name_window = 0;
        self.pre_roll.clear();
        self.frame.clear();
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
        let announced = std::mem::take(&mut self.announcing);
        if reason != EndReason::Done {
            return;
        }
        if announced {
            self.name_window = samples(self.settings.name_window_ms);
        } else {
            self.followup = samples(self.settings.followup_ms);
        }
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
        } else if announced {
            // Whoever is calling Jimmy right now still has to say its name.
            self.wait_silence = None;
        } else if let Some(utterance) = self.utterance.take_if(|utterance| {
            utterance.wake_required
                && utterance.silence < samples(400)
                && !(utterance.raw_peak_rms > 0.0 && utterance.raw_peak_rms < 180.0)
        }) {
            // The user began to answer before the reply was over. What they
            // have said so far leads into the follow-up.
            let lead = utterance.audio.len().saturating_sub(WAKE_ROLLING_MAX);
            self.pre_roll.clear();
            self.pre_roll.extend(&utterance.audio[lead..]);
            self.carry = samples(600);
            self.wait_silence = None;
        } else {
            self.listen_afresh();
        }
    }

    fn speech_error(&mut self, error: String) {
        self.error("tts", error);
        self.end_speak(EndReason::Error);
        self.clear_speech();
        self.open = self.is_turn_open();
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
        self.announcing = false;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Says after how many frames a louder voice was noticed.
    fn noticed(levels: &[(f32, usize)]) -> Vec<usize> {
        let mut utterance = Utterance::new(Vec::new(), true, 0);
        let frames = levels.iter().flat_map(|&(level, count)| std::iter::repeat_n(level, count));
        frames
            .enumerate()
            .filter_map(|(at, level)| utterance.louder_voice(level).then_some(at))
            .collect()
    }

    #[test]
    fn a_voice_above_the_background_is_noticed_once() {
        // A television for two seconds, then someone in front of the microphone.
        assert_eq!(noticed(&[(300.0, 100), (4_000.0, 50)]), [103]);
    }

    #[test]
    fn the_ups_and_downs_of_one_voice_are_not_another_voice() {
        let syllables = [(3_000.0, 8), (900.0, 5), (4_500.0, 7), (700.0, 6)];
        assert!(noticed(&syllables.repeat(10)).is_empty());
        // Nor is a crackle, or a whisper after silence.
        assert!(noticed(&[(300.0, 50), (9_000.0, 2), (300.0, 50)]).is_empty());
        assert!(noticed(&[(40.0, 50), (350.0, 50)]).is_empty());
    }
}
