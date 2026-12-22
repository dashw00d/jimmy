//! CPU-only NVIDIA Parakeet TDT 0.6B speech-to-text backend via ONNX Runtime (`parakeet-rs`).
//!
//! Runs INT8 ONNX models strictly on the CPU (0 MB VRAM) with word-level
//! timestamps, punctuation/capitalization, and native hotword boosting.
use anyhow::{Context, Result, ensure};
use jimmy_core::{Recognition, Stt};
use jimmy_proto::{INPUT_RATE, Transcript, Word};
use parakeet_rs::{ExecutionConfig, ExecutionProvider, ParakeetTDT, TimestampMode, Transcriber};
use std::{
    path::Path,
    sync::{
        Arc, Mutex, OnceLock, TryLockError,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Pinned ONNX file descriptor (`filename`, `sha256`).
pub type ModelFile = (&'static str, &'static str);

/// Supported NVIDIA Parakeet TDT 0.6B INT8 ONNX checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// English-only `parakeet-tdt-0.6b-v2` INT8 ONNX (~646 MB).
    V2,
    /// Multilingual (25 European languages) `parakeet-tdt-0.6b-v3` INT8 ONNX (~660 MB).
    V3,
}

impl Variant {
    pub const fn model_name(self) -> &'static str {
        match self {
            Self::V2 => "parakeet-tdt-0.6b-v2",
            Self::V3 => "parakeet-tdt-0.6b-v3",
        }
    }

    pub const fn cache_subdir(self) -> &'static str {
        match self {
            Self::V2 => "parakeet-tdt-0.6b-v2",
            Self::V3 => "parakeet-tdt-0.6b-v3",
        }
    }

    pub const fn hf_base(self) -> &'static str {
        match self {
            Self::V2 => {
                "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/adf8a747f5575a5305f17542fba5c695b2adea18"
            }
            Self::V3 => {
                "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/96a516af41686ac16739edcdf3f3292d8cab5789"
            }
        }
    }

    pub const fn files(self) -> &'static [ModelFile] {
        match self {
            Self::V2 => &[
                (
                    "encoder-model.int8.onnx",
                    "3e0581fda6ab843888b51e56d7ee78b6d5bc3237ec113af1f732d1d5286aa155",
                ),
                (
                    "decoder_joint-model.int8.onnx",
                    "a449f49acd68979d418651dd2dcb737cc0f1bf0225e009e29ee326354edbf7d3",
                ),
                (
                    "vocab.txt",
                    "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
                ),
            ],
            Self::V3 => &[
                (
                    "encoder-model.int8.onnx",
                    "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09",
                ),
                (
                    "decoder_joint-model.int8.onnx",
                    "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70",
                ),
                (
                    "vocab.txt",
                    "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
                ),
            ],
        }
    }
}

pub const MAX_CHUNK_SECS: usize = 60;
const MAX_PASS_SECS: usize = 120;

pub use parakeet_rs::ort::environment::Environment;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();
static ORT_ENV_SETUP: Mutex<()> = Mutex::new(());

/// The ONNX Runtime environment of this process. There can be only one, so
/// every other ONNX model has to be loaded with this one too.
pub fn environment() -> Result<Environment> {
    // Two models may load at the same time.
    let _setup = ORT_ENV_SETUP.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let env = parakeet_rs::ort::init()
        .with_name("jimmy-parakeet")
        .build()
        .map_err(|e| anyhow::anyhow!("initialize ONNX Runtime environment: {e}"))?;
    let _ = ORT_ENV.set(env.clone());
    Ok(ORT_ENV.get().cloned().unwrap_or(env))
}

fn configured_threads() -> usize {
    std::env::var("JIMMY_PARAKEET_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&threads| threads > 0)
        .unwrap_or_else(|| num_cpus::get_physical().clamp(1, 4))
}

struct State {
    tdt: ParakeetTDT,
    last_hotwords: Vec<String>,
}

struct Inner {
    variant: Variant,
    state: Mutex<State>,
    required: AtomicUsize,
}

/// Shareable handle to a loaded CPU-only Parakeet TDT 0.6B model.
#[derive(Clone)]
pub struct Parakeet {
    inner: Arc<Inner>,
}

impl Parakeet {
    pub fn load(model_dir: &Path, variant: Variant) -> Result<Self> {
        ensure!(
            model_dir.is_dir(),
            "Parakeet model directory does not exist: {}",
            model_dir.display()
        );
        let env = environment()?;
        let threads = configured_threads();
        let config = ExecutionConfig::new()
            .with_environment(env)
            .with_execution_provider(ExecutionProvider::Cpu)
            .with_intra_threads(threads)
            .with_inter_threads(1);
        let tdt = ParakeetTDT::from_pretrained(model_dir, Some(config))
            .with_context(|| format!("load {} from {}", variant.model_name(), model_dir.display()))?;
        Ok(Self {
            inner: Arc::new(Inner {
                variant,
                state: Mutex::new(State {
                    tdt,
                    last_hotwords: Vec::new(),
                }),
                required: AtomicUsize::new(0),
            }),
        })
    }

    pub fn variant(&self) -> Variant {
        self.inner.variant
    }

    fn recognize(
        &self,
        state: &mut State,
        audio: &[i16],
        options: &Recognition,
    ) -> Result<Transcript> {
        if audio.is_empty() {
            return Ok(Transcript::default());
        }
        ensure!(
            audio.len() <= MAX_PASS_SECS * INPUT_RATE as usize,
            "Parakeet accepts at most {MAX_PASS_SECS} seconds per pass"
        );
        if state.last_hotwords != options.keywords {
            if options.keywords.is_empty() {
                state.tdt.set_hotwords(&[], 1.5);
            } else {
                let refs: Vec<&str> = options.keywords.iter().map(String::as_str).collect();
                let alpha = if refs.len() > 100 { 1.0 } else { 1.5 };
                state.tdt.set_hotwords(&refs, alpha);
            }
            state.last_hotwords = options.keywords.clone();
        }
        let samples = condition_for_stt(audio);
        let raw = state
            .tdt
            .transcribe_samples(samples, INPUT_RATE, 1, Some(TimestampMode::Words))
            .map_err(|e| anyhow::anyhow!("Parakeet transcription failed: {e}"))?;

        let words = merge_punctuation_words(&raw.tokens);
        let text = if words.is_empty() {
            raw.text.trim().to_owned()
        } else {
            words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let language = match self.inner.variant {
            Variant::V2 => "en".to_owned(),
            Variant::V3 => options
                .language
                .clone()
                .filter(|lang| !lang.is_empty() && lang != "auto")
                .unwrap_or_else(|| "en".to_owned()),
        };
        Ok(Transcript {
            text,
            language,
            words,
        })
    }
}

impl Stt for Parakeet {
    fn model_name(&self) -> &str {
        self.inner.variant.model_name()
    }

    fn max_chunk_secs(&self) -> usize {
        MAX_CHUNK_SECS
    }

    fn transcribe(&mut self, audio: &[i16], options: &Recognition) -> Result<Transcript, String> {
        self.inner.required.fetch_add(1, Ordering::AcqRel);
        let guard = self.inner.state.lock();
        self.inner.required.fetch_sub(1, Ordering::AcqRel);
        let mut guard = guard.map_err(|_| "Parakeet lock poisoned".to_owned())?;
        self.recognize(&mut guard, audio, options)
            .map_err(|e| format!("{e:#}"))
    }

    fn try_partial(
        &mut self,
        audio: &[i16],
        options: &Recognition,
    ) -> Result<Option<Transcript>, String> {
        if self.inner.required.load(Ordering::Acquire) > 0 {
            return Ok(None);
        }
        let mut guard = match self.inner.state.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Poisoned(_)) => return Err("Parakeet lock poisoned".into()),
        };
        self.recognize(&mut guard, audio, options)
            .map(Some)
            .map_err(|e| format!("{e:#}"))
    }
}

/// Conditions 16 kHz mono PCM16 audio for far-field speech-to-text:
/// 1. Mean DC removal + 85 Hz 2nd-order Butterworth high-pass filter (removes
///    mains hum, HVAC rumble, and desk/bed thumps).
/// 2. SNR-adaptive 256-pt sqrt-Hann STFT stationary Wiener denoiser (50%
///    overlap-add): bypasses speech-band subtraction on clean close-mic audio
///    (`SNR >= 24 dB`) so quiet consonants stay untouched, smoothly ramps in
///    up to `-12 dB` speech-band denoising on noisy far-field audio (`< 24 dB`),
///    and independently damps stationary `6–8 kHz` preamp hiss up to `-18 dB`.
/// 3. Speech-targeted RMS normalization (92nd-percentile 20 ms frame RMS aimed
///    at `-18 dBFS`, up to `+24 dB` far-field boost, noise-floor capped and
///    gated on SNR > 1.6 so silence/noise is never amplified into hallucinations)
///    plus a `C^1` soft-knee `tanh` limiter above `-3 dBFS`.
///
/// Set `JIMMY_RAW_AUDIO=1` to bypass conditioning for A/B benchmarking.
fn condition_for_stt(audio: &[i16]) -> Vec<f32> {
    let mut samples: Vec<f32> = audio.iter().map(|&s| f32::from(s) / 32768.0).collect();
    if samples.is_empty()
        || std::env::var_os("JIMMY_RAW_AUDIO")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return samples;
    }
    highpass_85hz(&mut samples);
    spectral_denoise(&mut samples);
    normalize_and_limit(&mut samples);
    samples
}

fn highpass_85hz(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    // Remove static DC offset first to prevent any onset step transient.
    let mean = (samples.iter().map(|&x| f64::from(x)).sum::<f64>() / samples.len() as f64) as f32;
    for s in samples.iter_mut() {
        *s -= mean;
    }

    // 2nd-order Butterworth high-pass at fc = 85 Hz, fs = 16000 Hz, Q = 1/sqrt(2).
    let w0 = 2.0 * std::f32::consts::PI * 85.0 / INPUT_RATE as f32;
    let cos_w0 = w0.cos();
    let sin_w0 = w0.sin();
    let alpha = sin_w0 / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 + cos_w0) * 0.5) / a0;
    let b1 = -(1.0 + cos_w0) / a0;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let mut z1 = 0.0f32;
    let mut z2 = 0.0f32;
    for s in samples.iter_mut() {
        let x = *s;
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        *s = y;
    }
}

const STFT_LEN: usize = 256;
const STFT_HOP: usize = STFT_LEN / 2;
const STFT_BINS: usize = STFT_LEN / 2 + 1;
/// 96 * (16000 / 256) = 6000 Hz; Yeti Nano preamp hiss concentrates in 6–8 kHz.
const HISS_START_BIN: usize = 96;
const MIN_DENOISE_SAMPLES: usize = 6_400; // 0.4s at 16 kHz

struct StftTables {
    sqrt_hann: [f32; STFT_LEN],
    bitrev: [usize; STFT_LEN],
    cos: [f32; STFT_LEN / 2],
    sin: [f32; STFT_LEN / 2],
}

fn stft_tables() -> &'static StftTables {
    static TABLES: OnceLock<StftTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut sqrt_hann = [0.0f32; STFT_LEN];
        for (i, slot) in sqrt_hann.iter_mut().enumerate() {
            let hann = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / STFT_LEN as f32).cos();
            *slot = hann.max(0.0).sqrt();
        }
        let mut bitrev = [0usize; STFT_LEN];
        let bits = STFT_LEN.trailing_zeros();
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut cos = [0.0f32; STFT_LEN / 2];
        let mut sin = [0.0f32; STFT_LEN / 2];
        for i in 0..(STFT_LEN / 2) {
            let angle = -2.0 * std::f32::consts::PI * i as f32 / STFT_LEN as f32;
            cos[i] = angle.cos();
            sin[i] = angle.sin();
        }
        StftTables {
            sqrt_hann,
            bitrev,
            cos,
            sin,
        }
    })
}

fn fft_in_place(re: &mut [f32; STFT_LEN], im: &mut [f32; STFT_LEN], t: &StftTables) {
    for i in 0..STFT_LEN {
        let j = t.bitrev[i];
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut size = 2;
    while size <= STFT_LEN {
        let half = size / 2;
        let step = STFT_LEN / size;
        let mut start = 0;
        while start < STFT_LEN {
            for k in 0..half {
                let tw = k * step;
                let wr = t.cos[tw];
                let wi = t.sin[tw];
                let u = start + k;
                let v = u + half;
                let tr = wr * re[v] - wi * im[v];
                let ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
            start += size;
        }
        size *= 2;
    }
}

fn spectral_denoise(samples: &mut [f32]) {
    if samples.len() < MIN_DENOISE_SAMPLES {
        return;
    }
    let t = stft_tables();
    let len = samples.len();
    let max_k = (STFT_HOP + len - 1) / STFT_HOP;
    let num_frames = max_k + 1;
    let padded_len = (max_k + 2) * STFT_HOP;
    let mut padded = vec![0.0f32; padded_len];
    padded[STFT_HOP..STFT_HOP + len].copy_from_slice(samples);

    let mut spectra: Vec<([f32; STFT_LEN], [f32; STFT_LEN])> = Vec::with_capacity(num_frames);
    let mut frame_energies: Vec<(f32, usize)> = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let pos = f * STFT_HOP;
        let mut re = [0.0f32; STFT_LEN];
        let mut im = [0.0f32; STFT_LEN];
        for i in 0..STFT_LEN {
            re[i] = padded[pos + i] * t.sqrt_hann[i];
        }
        fft_in_place(&mut re, &mut im, t);
        // Speech-band energy (187 Hz – 6000 Hz, bins 3..96) distinguishes
        // quieter noise/pause frames from active speech frames.
        let mut speech_e = 0.0f32;
        for k in 3..HISS_START_BIN {
            speech_e += re[k] * re[k] + im[k] * im[k];
        }
        frame_energies.push((speech_e, f));
        spectra.push((re, im));
    }

    frame_energies.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let e_lo = frame_energies[num_frames / 10].0;
    let e_hi = frame_energies[(num_frames * 9 / 10).min(num_frames - 1)].0;
    // Skip subtraction if the clip has no clear noise-vs-speech contrast
    // (pure silence, pure steady noise, or wall-to-wall continuous speech).
    if e_hi <= e_lo * 2.0 || e_hi <= 1e-9 {
        return;
    }

    let noise_count = (num_frames * 15 / 100).clamp(4, 40).min(num_frames);
    let mut noise_psd = [0.0f32; STFT_BINS];
    for &(_, idx) in &frame_energies[..noise_count] {
        let (re, im) = &spectra[idx];
        for (k, slot) in noise_psd.iter_mut().enumerate() {
            *slot += re[k] * re[k] + im[k] * im[k];
        }
    }
    let inv_noise = 1.0 / noise_count as f32;
    for slot in &mut noise_psd {
        *slot *= inv_noise;
    }

    // Adaptive SNR-gated blending:
    // - On clean close-mic audio (speech-band SNR >= 24 dB), leave speech bins
    //   (< 6 kHz) completely untouched so quiet stop-consonant releases stay
    //   100% crisp for Parakeet's neural encoder.
    // - On far-field / omni room-noise audio (SNR < 24 dB), smoothly ramp in
    //   stationary Wiener denoising up to full strength by <= 14 dB SNR.
    // - Independently damp stationary 6–8 kHz preamp hiss whenever present.
    let speech_snr_db = 10.0 * (e_hi / e_lo.max(1e-12)).log10();
    let speech_blend = ((24.0 - speech_snr_db) / 10.0).clamp(0.0, 1.0);
    let hiss_noise_e: f32 = noise_psd[HISS_START_BIN..].iter().sum();
    let damp_hiss = hiss_noise_e > e_hi * 1e-4;
    if speech_blend <= 0.0 && !damp_hiss {
        return;
    }

    let mut out = vec![0.0f32; padded_len];
    let mut prev_gain = [1.0f32; STFT_BINS];
    let inv_n = 1.0 / STFT_LEN as f32;

    for (f, (mut re, mut im)) in spectra.into_iter().enumerate() {
        for k in 0..STFT_BINS {
            let g = if k >= HISS_START_BIN {
                if !damp_hiss {
                    1.0
                } else {
                    let power = re[k] * re[k] + im[k] * im[k];
                    let inst_gain = if power > 1e-12 {
                        ((power - 1.25 * noise_psd[k]) / power).clamp(0.12, 1.0)
                    } else {
                        0.12
                    };
                    if inst_gain > prev_gain[k] {
                        0.25 * prev_gain[k] + 0.75 * inst_gain
                    } else {
                        0.65 * prev_gain[k] + 0.35 * inst_gain
                    }
                }
            } else if speech_blend <= 0.0 {
                1.0
            } else {
                let power = re[k] * re[k] + im[k] * im[k];
                let floor = 1.0 - speech_blend * 0.75; // 1.0 -> 0.25 (-12 dB)
                let alpha = speech_blend;
                let inst_gain = if power > 1e-12 {
                    ((power - alpha * noise_psd[k]) / power).clamp(floor, 1.0)
                } else {
                    floor
                };
                // Fast attack preserves consonant onsets; smooth release avoids musical noise.
                if inst_gain > prev_gain[k] {
                    0.25 * prev_gain[k] + 0.75 * inst_gain
                } else {
                    0.65 * prev_gain[k] + 0.35 * inst_gain
                }
            };
            prev_gain[k] = g;
            re[k] *= g;
            im[k] *= g;
            if k > 0 && k < STFT_LEN / 2 {
                let mirror = STFT_LEN - k;
                re[mirror] *= g;
                im[mirror] *= g;
            }
        }
        // Inverse FFT via conjugate-FFT-scale.
        for v in &mut im {
            *v = -*v;
        }
        fft_in_place(&mut re, &mut im, t);
        let pos = f * STFT_HOP;
        for i in 0..STFT_LEN {
            out[pos + i] += re[i] * inv_n * t.sqrt_hann[i];
        }
    }
    samples.copy_from_slice(&out[STFT_HOP..STFT_HOP + len]);
}

fn normalize_and_limit(samples: &mut [f32]) {
    const FRAME_LEN: usize = 320; // 20 ms at 16 kHz
    const TARGET_RMS: f32 = 0.125; // -18 dBFS
    const MAX_NOISE_FLOOR: f32 = 0.025; // -32 dBFS cap on boosted noise floor
    const MIN_SPEECH_RMS: f32 = 0.0008; // ~-62 dBFS
    const MIN_SNR_RATIO: f32 = 1.6;
    const MIN_GAIN: f32 = 0.25; // -12 dB
    const MAX_GAIN: f32 = 16.0; // +24 dB

    let mut frame_rms: Vec<f32> = samples
        .as_chunks::<FRAME_LEN>()
        .0
        .iter()
        .map(|chunk| {
            let energy: f32 = chunk.iter().map(|&x| x * x).sum();
            (energy / FRAME_LEN as f32).sqrt()
        })
        .collect();

    let gain = if frame_rms.len() >= 4 {
        frame_rms.sort_unstable_by(f32::total_cmp);
        let n = frame_rms.len();
        let noise_rms = frame_rms[n * 15 / 100];
        let speech_rms = frame_rms[(n * 92 / 100).min(n - 1)];
        if speech_rms > MIN_SPEECH_RMS && speech_rms > noise_rms * MIN_SNR_RATIO {
            let max_boost = (MAX_NOISE_FLOOR / noise_rms.max(1e-5)).clamp(1.0, MAX_GAIN);
            (TARGET_RMS / speech_rms)
                .min(max_boost)
                .clamp(MIN_GAIN, MAX_GAIN)
        } else {
            1.0
        }
    } else {
        1.0
    };

    for s in samples.iter_mut() {
        *s = soft_limit(*s * gain);
    }
}

/// `C^1` continuous soft-knee limiter: linear up to `0.70` (`-3 dBFS`),
/// smoothly compressed via `tanh` asymptotically below `0.98`.
fn soft_limit(x: f32) -> f32 {
    const KNEE: f32 = 0.70;
    const HEADROOM: f32 = 0.28;
    let a = x.abs();
    if a <= KNEE {
        x
    } else {
        x.signum() * (KNEE + HEADROOM * ((a - KNEE) / HEADROOM).tanh())
    }
}

fn is_trailing_punctuation(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '"'))
}

/// Converts `parakeet-rs` word tokens into `jimmy_proto::Word` entries while
/// attaching standalone trailing punctuation tokens onto the preceding word so
/// downstream word-window wake matching and space-joined transcripts stay clean.
fn merge_punctuation_words(tokens: &[parakeet_rs::TimedToken]) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::with_capacity(tokens.len());
    for token in tokens {
        let piece = token.text.trim();
        if piece.is_empty() {
            continue;
        }
        if is_trailing_punctuation(piece)
            && let Some(prev) = words.last_mut()
        {
            prev.text.push_str(piece);
            prev.end = prev.end.max(token.end);
            continue;
        }
        words.push(Word {
            text: piece.to_owned(),
            start: token.start.max(0.0),
            end: token.end.max(token.start.max(0.0)),
            probability: 1.0,
        });
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use parakeet_rs::TimedToken;

    #[test]
    fn merges_standalone_punctuation_onto_preceding_word() {
        let tokens = vec![
            TimedToken {
                text: "Hey".into(),
                start: 0.0,
                end: 0.2,
            },
            TimedToken {
                text: ",".into(),
                start: 0.2,
                end: 0.22,
            },
            TimedToken {
                text: "Jimmy".into(),
                start: 0.25,
                end: 0.6,
            },
            TimedToken {
                text: ",".into(),
                start: 0.6,
                end: 0.62,
            },
            TimedToken {
                text: "check".into(),
                start: 0.7,
                end: 1.0,
            },
            TimedToken {
                text: "Oathproof".into(),
                start: 1.0,
                end: 1.5,
            },
            TimedToken {
                text: ".".into(),
                start: 1.5,
                end: 1.52,
            },
        ];
        let words = merge_punctuation_words(&tokens);
        assert_eq!(words.len(), 4);
        assert_eq!(words[0].text, "Hey,");
        assert_eq!(words[0].end, 0.22);
        assert_eq!(words[1].text, "Jimmy,");
        assert_eq!(words[2].text, "check");
        assert_eq!(words[3].text, "Oathproof.");
        assert_eq!(words[3].end, 1.52);
    }

    #[test]
    fn keeps_leading_punctuation_when_no_prior_word() {
        let tokens = vec![TimedToken {
            text: "...".into(),
            start: 0.0,
            end: 0.1,
        }];
        let words = merge_punctuation_words(&tokens);
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, "...");
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        (samples.iter().map(|&x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
    }

    fn sine_wave(len: usize, freq: f32, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / INPUT_RATE as f32).sin())
            .collect()
    }

    #[test]
    fn highpass_removes_dc_and_attenuates_60hz_hum_while_preserving_speech() {
        let mut hum: Vec<f32> = sine_wave(16_000, 60.0, 0.25)
            .into_iter()
            .map(|x| x + 0.30) // +DC offset
            .collect();
        highpass_85hz(&mut hum);
        // Skip first 50ms filter settling.
        let mean = hum[800..].iter().sum::<f32>() / (hum.len() - 800) as f32;
        assert!(mean.abs() < 1e-3, "DC not removed: mean={mean}");
        let hum_rms = rms(&hum[800..]);
        let orig_rms = 0.25 / std::f32::consts::SQRT_2;
        assert!(
            hum_rms < orig_rms * 0.55,
            "60 Hz hum should be attenuated >5 dB, got {hum_rms} vs {orig_rms}"
        );

        let mut speech = sine_wave(16_000, 800.0, 0.20);
        let before = rms(&speech[800..]);
        highpass_85hz(&mut speech);
        let after = rms(&speech[800..]);
        assert!(
            (after / before - 1.0).abs() < 0.02,
            "800 Hz speech must pass untouched: before={before}, after={after}"
        );
    }

    #[test]
    fn spectral_denoise_attenuates_stationary_hiss_and_preserves_speech() {
        // 0.5s pure 7 kHz hiss + 0.5s speech (500 Hz + 1400 Hz) over 7 kHz hiss + 0.5s hiss.
        let len = 24_000;
        let mut sig = sine_wave(len, 7000.0, 0.04);
        for (i, slot) in sig[8_000..16_000].iter_mut().enumerate() {
            let t = i as f32 / INPUT_RATE as f32;
            *slot += 0.15 * (2.0 * std::f32::consts::PI * 500.0 * t).sin()
                + 0.10 * (2.0 * std::f32::consts::PI * 1400.0 * t).sin();
        }
        let hiss_before = rms(&sig[1_000..7_000]);
        let speech_before = rms(&sig[9_000..15_000]);
        spectral_denoise(&mut sig);
        let hiss_after = rms(&sig[1_000..7_000]);
        let speech_after = rms(&sig[9_000..15_000]);
        assert!(
            hiss_after < hiss_before * 0.25,
            "7 kHz hiss should drop >12 dB: before={hiss_before}, after={hiss_after}"
        );
        assert!(
            speech_after > speech_before * 0.80,
            "speech should remain strong: before={speech_before}, after={speech_after}"
        );
    }

    #[test]
    fn conditioner_boosts_quiet_far_field_speech_without_boosting_pure_noise() {
        // Simulated -49 dBFS far-field speech burst (0.5s silence, 1.0s speech, 0.5s silence).
        let mut far_field = vec![0i16; 32_000];
        for (i, slot) in far_field[8_000..24_000].iter_mut().enumerate() {
            let t = i as f32 / INPUT_RATE as f32;
            let env = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
            let v = env
                * (0.6 * (2.0 * std::f32::consts::PI * 350.0 * t).sin()
                    + 0.4 * (2.0 * std::f32::consts::PI * 1100.0 * t).sin());
            *slot = (v * 350.0) as i16; // ~-49 dBFS overall speech RMS
        }
        let raw_speech_rms = rms(&far_field[9_000..23_000]
            .iter()
            .map(|&s| f32::from(s) / 32768.0)
            .collect::<Vec<_>>());
        let conditioned = condition_for_stt(&far_field);
        let peak = conditioned.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let speech_rms = rms(&conditioned[9_000..23_000]);
        assert!(
            speech_rms > raw_speech_rms * 14.0,
            "far-field speech should get near full +24 dB boost: raw={raw_speech_rms}, out={speech_rms}"
        );
        assert!(peak < 0.99, "soft limiter must prevent clipping: peak={peak}");

        // Pure stationary room noise (no speech) must NOT be boosted into hallucinations.
        let mut state = 123456789u64;
        let noise: Vec<i16> = (0..32_000)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
                (u * 200.0) as i16
            })
            .collect();
        let noise_in_rms = rms(&noise
            .iter()
            .map(|&s| f32::from(s) / 32768.0)
            .collect::<Vec<_>>());
        let noise_out = condition_for_stt(&noise);
        let noise_out_rms = rms(&noise_out);
        assert!(
            noise_out_rms <= noise_in_rms * 1.15,
            "pure room noise must not be amplified: in={noise_in_rms}, out={noise_out_rms}"
        );
    }
}
