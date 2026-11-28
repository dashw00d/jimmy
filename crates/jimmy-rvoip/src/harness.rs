//! Native `rvoip-harness` adapters allowing any `rvoip::Orchestrator` application
//! (SIP, WebRTC, or UCTP) to use Jimmy's offline Whistle STT, Phonon TTS, and
//! full `jimmy_core::Session` state machine as drop-in in-process providers.
use crate::dsp::BandLimitedResampler;
use async_trait::async_trait;
use bytes::Bytes;
use chrono::Utc;
use jimmy_core::{AudioStep, AudioStream, Session, Settings, Speech, Stt, Tts};
use jimmy_proto::{
    ClientEvent, INPUT_RATE, Mode, OUTPUT_RATE, ServerEvent, decode_pcm16, pcm16_bytes,
};
use rvoip_core::error::RvoipError;
use rvoip_core_traits::{
    error::Result as RvoipResult,
    harness::{
        AsrConfig, AsrProvider, AsrResult, AsrStream, TtsAudioFormat, TtsPlayback, TtsProvider,
        TtsRequest,
    },
    ids::{ConnectionId, StreamId},
    stream::{MediaFrame, StreamKind},
};
use rvoip_harness::{
    InProcessAiLifecycleState, InProcessAiMedia, InProcessAiSession, InProcessAiSessionFactory,
    InProcessAiSessionLifecycle, InProcessAiSessionRequest,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    time::Duration,
};
use tokio::sync::{Mutex as TokioMutex, mpsc};
use tokio_util::sync::CancellationToken;

/// No-op TTS used internally by [`JimmyAsrStream`] when driving `jimmy_core::Session`
/// strictly for streaming VAD + Whistle transcription.
struct NullTts;

impl Tts for NullTts {
    fn available(&self) -> bool {
        false
    }

    fn start(&mut self, _text: &str, _options: &Speech) -> Result<Box<dyn AudioStream>, String> {
        Err("TTS disabled in JimmyAsrStream".into())
    }
}

/// `rvoip_harness::AsrProvider` backed by Jimmy's VAD, streaming agreement, and
/// any `jimmy_core::Stt` engine (such as `jimmy_whistle::Whistle`).
#[derive(Clone)]
pub struct JimmyAsrProvider<S> {
    stt: S,
    base_settings: Settings,
    input_sample_rate_hz: u32,
}

impl<S> JimmyAsrProvider<S>
where
    S: Stt + Clone + Send + Sync + 'static,
{
    /// Creates an ASR provider expecting mono `pcm_s16le` frames at `input_sample_rate_hz`
    /// (e.g. `16_000` for `InProcessAiAdapter` or `8_000` for narrowband SIP).
    #[must_use]
    pub fn new(stt: S, input_sample_rate_hz: u32) -> Self {
        let base_settings = Settings {
            mode: Mode::Open,
            echo_cancelled: true,
            input_rate: INPUT_RATE,
            ..Settings::default()
        };
        Self {
            stt,
            base_settings,
            input_sample_rate_hz: input_sample_rate_hz.max(8_000),
        }
    }

    /// Overrides the default Jimmy [`Settings`] (e.g. endpointing, keywords, language).
    #[must_use]
    pub fn with_settings(mut self, settings: Settings) -> Self {
        self.base_settings = settings;
        self
    }
}

struct JimmyAsrStream {
    stream_id: StreamId,
    input_tx: mpsc::UnboundedSender<AsrWorkerMsg>,
    results_rx: TokioMutex<mpsc::UnboundedReceiver<AsrResult>>,
}

enum AsrWorkerMsg {
    Frame(MediaFrame),
    Close,
}

#[async_trait]
impl<S> AsrProvider for JimmyAsrProvider<S>
where
    S: Stt + Clone + Send + Sync + 'static,
{
    async fn open_stream(
        &self,
        _conn: ConnectionId,
        config: AsrConfig,
    ) -> RvoipResult<Box<dyn AsrStream>> {
        let mut settings = self.base_settings.clone();
        settings.mode = Mode::Open;
        settings.echo_cancelled = true;
        settings.input_rate = INPUT_RATE;
        if let Some(lang) = config.language {
            settings.recognition.language = Some(lang);
        }

        let stt = self.stt.clone();
        let input_rate = self.input_sample_rate_hz;
        let stream_id = StreamId::new();
        let out_stream_id = stream_id.clone();

        let (input_tx, mut input_rx) = mpsc::unbounded_channel::<AsrWorkerMsg>();
        let (results_tx, results_rx) = mpsc::unbounded_channel::<AsrResult>();

        std::thread::Builder::new()
            .name("jimmy-rvoip-asr".into())
            .spawn(move || {
                let mut session = Session::new(stt, NullTts, settings);
                let mut resampler = BandLimitedResampler::new(input_rate, INPUT_RATE);
                let mut pcm_16k = Vec::with_capacity(1_024);

                // Drain initial Ready event.
                while session.poll().is_some() {}

                while let Some(msg) = input_rx.blocking_recv() {
                    match msg {
                        AsrWorkerMsg::Close => {
                            session.push_event(ClientEvent::ListenStop);
                            drain_asr_events(&mut session, &out_stream_id, &results_tx);
                            break;
                        }
                        AsrWorkerMsg::Frame(frame) => {
                            let Some(samples) = decode_pcm16(&frame.payload) else {
                                continue;
                            };
                            pcm_16k.clear();
                            resampler.push(&samples, &mut pcm_16k);
                            if !pcm_16k.is_empty() {
                                session.push_audio(&pcm_16k);
                                drain_asr_events(&mut session, &out_stream_id, &results_tx);
                            }
                        }
                    }
                }
            })
            .map_err(|_| RvoipError::InvalidState("failed to spawn Jimmy ASR worker thread"))?;

        Ok(Box::new(JimmyAsrStream {
            stream_id,
            input_tx,
            results_rx: TokioMutex::new(results_rx),
        }))
    }
}

fn drain_asr_events<S: Stt>(
    session: &mut Session<S, NullTts>,
    stream_id: &StreamId,
    tx: &mpsc::UnboundedSender<AsrResult>,
) {
    while let Some(event) = session.poll() {
        match event {
            ServerEvent::Partial {
                committed, pending, ..
            } => {
                let text = match (committed.trim(), pending.trim()) {
                    ("", "") => continue,
                    (c, "") => c.to_owned(),
                    ("", p) => p.to_owned(),
                    (c, p) => format!("{c} {p}"),
                };
                let _ = tx.send(AsrResult {
                    stream_id: stream_id.clone(),
                    speaker: None,
                    text,
                    confidence: 0.75,
                    is_final: false,
                });
            }
            ServerEvent::Final { transcript, .. } => {
                let text = transcript.text.trim().to_owned();
                if text.is_empty() {
                    continue;
                }
                let confidence = if transcript.words.is_empty() {
                    1.0
                } else {
                    transcript
                        .words
                        .iter()
                        .map(|w| w.probability)
                        .sum::<f32>()
                        / transcript.words.len() as f32
                };
                let _ = tx.send(AsrResult {
                    stream_id: stream_id.clone(),
                    speaker: None,
                    text,
                    confidence,
                    is_final: true,
                });
            }
            _ => {}
        }
    }
}

#[async_trait]
impl AsrStream for JimmyAsrStream {
    async fn push(&self, frame: MediaFrame) -> RvoipResult<()> {
        let _ = &self.stream_id;
        self.input_tx
            .send(AsrWorkerMsg::Frame(frame))
            .map_err(|_| RvoipError::InvalidState("Jimmy ASR stream is closed"))
    }

    async fn next(&self) -> Option<AsrResult> {
        self.results_rx.lock().await.recv().await
    }

    async fn close(&self) -> RvoipResult<()> {
        let _ = self.input_tx.send(AsrWorkerMsg::Close);
        Ok(())
    }
}

/// `rvoip_harness::TtsProvider` backed by any `jimmy_core::Tts` engine (such as
/// `jimmy_phonon::Phonon`), emitting native 24 kHz `PcmS16Le` (or resampling to
/// `request.sample_rate_hz` when requested).
#[derive(Clone)]
pub struct JimmyTtsProvider<T> {
    tts: T,
    default_voice: Option<String>,
    default_rate: f32,
}

impl<T> JimmyTtsProvider<T>
where
    T: Tts + Clone + Send + Sync + 'static,
{
    #[must_use]
    pub fn new(tts: T) -> Self {
        Self {
            tts,
            default_voice: None,
            default_rate: 1.0,
        }
    }

    #[must_use]
    pub fn with_voice(mut self, voice: impl Into<String>) -> Self {
        self.default_voice = Some(voice.into());
        self
    }

    #[must_use]
    pub fn with_rate(mut self, rate: f32) -> Self {
        self.default_rate = rate.clamp(0.5, 2.0);
        self
    }
}

struct JimmyTtsPlayback {
    sample_rate_hz: u32,
    frames_rx: TokioMutex<mpsc::Receiver<MediaFrame>>,
    cancelled: Arc<AtomicBool>,
}

#[async_trait]
impl<T> TtsProvider for JimmyTtsProvider<T>
where
    T: Tts + Clone + Send + Sync + 'static,
{
    async fn synthesize(&self, request: TtsRequest) -> RvoipResult<Box<dyn TtsPlayback>> {
        let target_rate = request
            .sample_rate_hz
            .filter(|&r| matches!(r, 8_000 | 16_000 | 24_000 | 32_000 | 48_000))
            .unwrap_or(OUTPUT_RATE);
        let speech = Speech {
            voice: request.voice.or_else(|| self.default_voice.clone()),
            rate: self.default_rate,
        };
        let mut tts = self.tts.clone();
        let text = request.text;
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancelled.clone();
        let (tx, rx) = mpsc::channel::<MediaFrame>(32);

        std::thread::Builder::new()
            .name("jimmy-rvoip-tts".into())
            .spawn(move || {
                let Ok(mut stream) = tts.start(&text, &speech) else {
                    return;
                };
                let stream_id = StreamId::new();
                let mut resampler = BandLimitedResampler::new(OUTPUT_RATE, target_rate);
                let mut out_samples = Vec::with_capacity(1_024);
                let mut rtp_ts: u32 = 0;

                loop {
                    if worker_cancel.load(Ordering::Acquire) {
                        break;
                    }
                    match stream.next_frame() {
                        Ok(AudioStep::Pending) => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Ok(AudioStep::Frame(pcm_24k)) => {
                            out_samples.clear();
                            resampler.push(&pcm_24k, &mut out_samples);
                            if out_samples.is_empty() {
                                continue;
                            }
                            let frame = MediaFrame {
                                stream_id: stream_id.clone(),
                                kind: StreamKind::Audio,
                                payload: Bytes::from(pcm16_bytes(&out_samples)),
                                timestamp_rtp: rtp_ts,
                                captured_at: Utc::now(),
                                payload_type: None,
                            };
                            rtp_ts = rtp_ts.wrapping_add(out_samples.len() as u32);
                            if tx.blocking_send(frame).is_err() {
                                break;
                            }
                        }
                        Ok(AudioStep::Done) => {
                            out_samples.clear();
                            resampler.finish(&mut out_samples);
                            if !out_samples.is_empty() && !worker_cancel.load(Ordering::Acquire) {
                                let frame = MediaFrame {
                                    stream_id: stream_id.clone(),
                                    kind: StreamKind::Audio,
                                    payload: Bytes::from(pcm16_bytes(&out_samples)),
                                    timestamp_rtp: rtp_ts,
                                    captured_at: Utc::now(),
                                    payload_type: None,
                                };
                                let _ = tx.blocking_send(frame);
                            }
                            break;
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(|_| RvoipError::InvalidState("failed to spawn Jimmy TTS worker thread"))?;

        Ok(Box::new(JimmyTtsPlayback {
            sample_rate_hz: target_rate,
            frames_rx: TokioMutex::new(rx),
            cancelled,
        }))
    }
}

#[async_trait]
impl TtsPlayback for JimmyTtsPlayback {
    fn audio_format(&self) -> TtsAudioFormat {
        TtsAudioFormat::PcmS16Le {
            sample_rate_hz: self.sample_rate_hz,
        }
    }

    async fn next_frame(&self) -> Option<MediaFrame> {
        if self.cancelled.load(Ordering::Acquire) {
            return None;
        }
        self.frames_rx.lock().await.recv().await
    }

    async fn cancel(&self) -> RvoipResult<()> {
        self.cancelled.store(true, Ordering::Release);
        Ok(())
    }
}

/// Callback turning a finalized caller transcript into a spoken reply inside
/// [`JimmyAiSessionFactory`].
pub type TurnCallback = Arc<dyn Fn(&str) -> Option<String> + Send + Sync + 'static>;

/// `rvoip_harness::InProcessAiSessionFactory` that mounts a full Jimmy voice
/// pipeline (`jimmy_core::Session` + `Stt` + `Tts`) directly inside an
/// `rvoip::Orchestrator` via `InProcessAiAdapter`.
///
/// The `InProcessAiAdapter` boundary carries 16 kHz mono `pcm_s16le` frames,
/// matching Whistle's native rate directly and downsampling Phonon's 24 kHz
/// output to 16 kHz with [`BandLimitedResampler`].
#[derive(Clone)]
pub struct JimmyAiSessionFactory<S, T> {
    stt: S,
    tts: T,
    settings: Settings,
    on_turn: TurnCallback,
}

impl<S, T> JimmyAiSessionFactory<S, T>
where
    S: Stt + Clone + Send + Sync + 'static,
    T: Tts + Clone + Send + Sync + 'static,
{
    #[must_use]
    pub fn new(stt: S, tts: T, settings: Settings, on_turn: TurnCallback) -> Self {
        Self {
            stt,
            tts,
            settings,
            on_turn,
        }
    }
}

struct JimmyAiSession<S, T> {
    stt: S,
    tts: T,
    settings: Settings,
    on_turn: TurnCallback,
    stream_id: StreamId,
}

#[async_trait]
impl<S, T> InProcessAiSessionFactory for JimmyAiSessionFactory<S, T>
where
    S: Stt + Clone + Send + Sync + 'static,
    T: Tts + Clone + Send + Sync + 'static,
{
    async fn create(
        &self,
        _request: InProcessAiSessionRequest,
    ) -> RvoipResult<Box<dyn InProcessAiSession>> {
        let mut settings = self.settings.clone();
        settings.mode = Mode::Open;
        settings.echo_cancelled = true;
        settings.input_rate = INPUT_RATE;
        Ok(Box::new(JimmyAiSession {
            stt: self.stt.clone(),
            tts: self.tts.clone(),
            settings,
            on_turn: self.on_turn.clone(),
            stream_id: StreamId::new(),
        }))
    }
}

enum AiWorkerCmd {
    Audio(Vec<i16>),
    Pause,
    Stop,
}

#[async_trait]
impl<S, T> InProcessAiSession for JimmyAiSession<S, T>
where
    S: Stt + Send + 'static,
    T: Tts + Send + 'static,
{
    async fn run(
        self: Box<Self>,
        mut media: InProcessAiMedia,
        mut lifecycle: InProcessAiSessionLifecycle,
        cancellation: CancellationToken,
    ) -> RvoipResult<()> {
        let stt = self.stt;
        let tts = self.tts;
        let settings = self.settings;
        let on_turn = self.on_turn;
        let stream_id = self.stream_id;

        let (cmd_tx, cmd_rx) = std_mpsc::sync_channel::<AiWorkerCmd>(128);
        let (audio_out_tx, mut audio_out_rx) = mpsc::unbounded_channel::<Vec<i16>>();

        let worker = std::thread::Builder::new()
            .name("jimmy-rvoip-ai".into())
            .spawn(move || {
                let mut session = Session::new(stt, tts, settings);
                let mut resampler = BandLimitedResampler::new(OUTPUT_RATE, INPUT_RATE);
                let mut out_24k = [0i16; 480];
                let mut out_16k = Vec::with_capacity(320);

                while session.poll().is_some() {}

                loop {
                    let wait = if session.is_speaking() {
                        Duration::from_millis(4)
                    } else {
                        Duration::from_millis(12)
                    };
                    match cmd_rx.recv_timeout(wait) {
                        Ok(AiWorkerCmd::Stop) | Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                            break;
                        }
                        Ok(AiWorkerCmd::Pause) => {
                            session.push_event(ClientEvent::SpeakStop { turn: None });
                            resampler.reset();
                        }
                        Ok(AiWorkerCmd::Audio(samples)) => {
                            session.push_audio(&samples);
                        }
                        Err(std_mpsc::RecvTimeoutError::Timeout) => {}
                    }

                    while let Some(ev) = session.poll() {
                        if let ServerEvent::Final { turn, transcript } = ev {
                            let text = transcript.text.trim();
                            if !text.is_empty()
                                && let Some(reply) = on_turn(text)
                            {
                                session.push_event(ClientEvent::SpeakAppend {
                                    text: reply,
                                    turn: Some(turn),
                                });
                                session.push_event(ClientEvent::SpeakFlush { turn: Some(turn) });
                            }
                        }
                    }

                    for _ in 0..8 {
                        let n = session.pull_audio(&mut out_24k);
                        if n == 0 {
                            break;
                        }
                        out_16k.clear();
                        resampler.push(&out_24k[..n], &mut out_16k);
                        if !out_16k.is_empty() && audio_out_tx.send(out_16k.clone()).is_err() {
                            return;
                        }
                    }
                }
            })
            .map_err(|_| RvoipError::InvalidState("failed to spawn Jimmy AI worker thread"))?;

        let mut rtp_ts: u32 = 0;
        let mut paused = false;

        let result: RvoipResult<()> = loop {
            tokio::select! {
                biased;

                _ = cancellation.cancelled() => break Ok(()),

                req = lifecycle.recv() => {
                    let Some(req) = req else {
                        break Ok(());
                    };
                    match req.state() {
                        InProcessAiLifecycleState::Paused => {
                            paused = true;
                            let _ = cmd_tx.try_send(AiWorkerCmd::Pause);
                            while audio_out_rx.try_recv().is_ok() {}
                            req.acknowledge();
                        }
                        InProcessAiLifecycleState::Running => {
                            paused = false;
                            req.acknowledge();
                        }
                        InProcessAiLifecycleState::Stopped => {
                            req.acknowledge();
                            break Ok(());
                        }
                    }
                }

                frame = media.recv(), if !paused => {
                    let Some(frame) = frame else {
                        break Ok(());
                    };
                    if let Some(samples) = decode_pcm16(&frame.payload) {
                        let _ = cmd_tx.try_send(AiWorkerCmd::Audio(samples));
                    }
                }

                chunk = audio_out_rx.recv(), if !paused => {
                    let Some(chunk) = chunk else {
                        break Ok(());
                    };
                    let len = chunk.len() as u32;
                    let frame = MediaFrame {
                        stream_id: stream_id.clone(),
                        kind: StreamKind::Audio,
                        payload: Bytes::from(pcm16_bytes(&chunk)),
                        timestamp_rtp: rtp_ts,
                        captured_at: Utc::now(),
                        payload_type: Some(120),
                    };
                    rtp_ts = rtp_ts.wrapping_add(len);
                    if media.send(frame).await.is_err() {
                        break Ok(());
                    }
                }
            }
        };

        let _ = cmd_tx.send(AiWorkerCmd::Stop);
        let _ = tokio::task::spawn_blocking(move || {
            let _ = worker.join();
        })
        .await;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jimmy_core::Recognition;
    use jimmy_proto::{Transcript, Word};

    #[derive(Clone)]
    struct MockStt;

    impl Stt for MockStt {
        fn transcribe(&mut self, _audio: &[i16], _options: &Recognition) -> Result<Transcript, String> {
            Ok(Transcript {
                text: "hello from rvoip".into(),
                language: "en".into(),
                words: vec![
                    Word { text: "hello".into(), start: 0.0, end: 0.2, probability: 0.95 },
                    Word { text: "from".into(), start: 0.2, end: 0.4, probability: 0.98 },
                    Word { text: "rvoip".into(), start: 0.4, end: 0.7, probability: 0.99 },
                ],
            })
        }
    }

    #[derive(Clone)]
    struct MockTts;

    struct ToneStream {
        remaining: usize,
    }

    impl AudioStream for ToneStream {
        fn next_frame(&mut self) -> Result<AudioStep, String> {
            if self.remaining == 0 {
                return Ok(AudioStep::Done);
            }
            let take = self.remaining.min(480);
            self.remaining -= take;
            Ok(AudioStep::Frame(vec![1_000i16; take]))
        }
    }

    impl Tts for MockTts {
        fn start(&mut self, _text: &str, _options: &Speech) -> Result<Box<dyn AudioStream>, String> {
            Ok(Box::new(ToneStream { remaining: 2_400 }))
        }
    }

    #[tokio::test]
    async fn tts_provider_streams_native_24k_and_resampled_8k_frames() {
        let tts = JimmyTtsProvider::new(MockTts);
        let playback = tts
            .synthesize(TtsRequest {
                text: "Test synthesis".into(),
                voice: None,
                sample_rate_hz: None,
                destination_codec: None,
            })
            .await
            .unwrap();
        assert_eq!(
            playback.audio_format(),
            TtsAudioFormat::PcmS16Le {
                sample_rate_hz: 24_000
            }
        );
        let mut total_bytes = 0usize;
        while let Some(frame) = playback.next_frame().await {
            total_bytes += frame.payload.len();
        }
        assert_eq!(total_bytes, 2_400 * 2);

        // Request explicit 8 kHz telephony PCM.
        let playback_8k = tts
            .synthesize(TtsRequest {
                text: "Telephone rate".into(),
                voice: None,
                sample_rate_hz: Some(8_000),
                destination_codec: None,
            })
            .await
            .unwrap();
        assert_eq!(
            playback_8k.audio_format(),
            TtsAudioFormat::PcmS16Le {
                sample_rate_hz: 8_000
            }
        );
        let mut bytes_8k = 0usize;
        while let Some(frame) = playback_8k.next_frame().await {
            bytes_8k += frame.payload.len();
        }
        assert!((bytes_8k as isize - 1_600).abs() <= 4);
    }

    #[tokio::test]
    async fn asr_provider_streams_audio_and_emits_final_transcript() {
        let asr = JimmyAsrProvider::new(MockStt, 16_000);
        let stream = asr
            .open_stream(ConnectionId::new(), AsrConfig::default())
            .await
            .unwrap();

        // Feed ~400 ms of speech-like multi-formant audio followed by 800 ms of silence
        // so Jimmy's adaptive VAD detects speech and endpoints cleanly.
        let speech_frame: Vec<i16> = (0..320)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                let wave = 0.5 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
                    + 0.35 * (2.0 * std::f32::consts::PI * 850.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 1900.0 * t).sin();
                (wave * 6_000.0) as i16
            })
            .collect();
        let silence_frame = vec![0i16; 320];

        let stream_id = StreamId::new();
        for i in 0..25u32 {
            stream
                .push(MediaFrame {
                    stream_id: stream_id.clone(),
                    kind: StreamKind::Audio,
                    payload: Bytes::from(pcm16_bytes(&speech_frame)),
                    timestamp_rtp: i * 320,
                    captured_at: Utc::now(),
                    payload_type: None,
                })
                .await
                .unwrap();
        }
        for i in 25..75u32 {
            stream
                .push(MediaFrame {
                    stream_id: stream_id.clone(),
                    kind: StreamKind::Audio,
                    payload: Bytes::from(pcm16_bytes(&silence_frame)),
                    timestamp_rtp: i * 320,
                    captured_at: Utc::now(),
                    payload_type: None,
                })
                .await
                .unwrap();
        }
        stream.close().await.unwrap();

        let mut finals = Vec::new();
        while let Some(res) = stream.next().await {
            if res.is_final {
                finals.push(res);
            }
        }
        assert!(
            finals.iter().any(|r| r.text.contains("hello from rvoip")),
            "expected final transcript, got {finals:?}"
        );
    }
}
