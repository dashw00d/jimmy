//! Telephony DSP utilities: band-limited resampling, 20 ms RTP framing,
//! click-free barge-in fade-out, and synchronized dual-channel WAV call recording.
use anyhow::{Context, Result};
use jimmy_core::Resampler;
use std::{
    collections::VecDeque,
    f64::consts::PI,
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
};

/// Standard RTP packetization interval in milliseconds.
pub const RTP_FRAME_MS: u32 = 20;

/// Number of mono PCM samples per 20 ms frame at the given sample rate.
#[must_use]
pub const fn frame_samples(sample_rate: u32) -> usize {
    (sample_rate as usize * RTP_FRAME_MS as usize) / 1_000
}

/// Second-order Direct Form II Transposed biquad low-pass filter.
#[derive(Debug, Clone)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn lowpass(sample_rate: f64, cutoff_hz: f64, q: f64) -> Self {
        let clamped = cutoff_hz.clamp(100.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * clamped / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Fourth-order Butterworth low-pass filter (two cascaded 2nd-order sections).
///
/// Band-limits PCM to the narrower passband before decimation or after
/// upsampling so sibilants from 24 kHz Phonon TTS do not alias into 8 kHz
/// G.711 telephony audio, and linear upsampling images are attenuated cleanly.
#[derive(Debug, Clone)]
pub struct ButterworthLowpass {
    s1: Biquad,
    s2: Biquad,
}

impl ButterworthLowpass {
    /// Creates a 4th-order Butterworth low-pass filter at `cutoff_hz`.
    #[must_use]
    pub fn new(sample_rate: u32, cutoff_hz: f64) -> Self {
        // Pole Q values for 4th-order Butterworth: 1 / (2 * cos(pi/8)) and 1 / (2 * cos(3*pi/8)).
        const Q1: f64 = 0.541_196_100_146_197;
        const Q2: f64 = 1.306_562_964_876_376_6;
        let sr = f64::from(sample_rate);
        Self {
            s1: Biquad::lowpass(sr, cutoff_hz, Q1),
            s2: Biquad::lowpass(sr, cutoff_hz, Q2),
        }
    }

    /// Filters `samples` in place, clamping safely to `i16`.
    pub fn process_in_place(&mut self, samples: &mut [i16]) {
        for sample in samples {
            let x = f64::from(*sample);
            let y = self.s2.process(self.s1.process(x));
            *sample = y.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
        }
    }

    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }
}

/// Anti-aliased streaming resampler tailored for telephony ↔ Jimmy rates
/// (8/16/48 kHz RTP ↔ 16 kHz Whistle / 24 kHz Phonon).
#[derive(Debug)]
pub struct BandLimitedResampler {
    from: u32,
    to: u32,
    pre_filter: Option<ButterworthLowpass>,
    post_filter: Option<ButterworthLowpass>,
    resampler: Resampler,
    scratch: Vec<i16>,
}

impl BandLimitedResampler {
    /// Creates a band-limited streaming resampler from `from` Hz to `to` Hz.
    #[must_use]
    pub fn new(from: u32, to: u32) -> Self {
        assert!(from > 0 && to > 0, "sample rates must be positive");
        let cutoff = telephony_cutoff_hz(from.min(to));
        let pre_filter = (from > to).then(|| ButterworthLowpass::new(from, cutoff));
        let post_filter = (from < to).then(|| ButterworthLowpass::new(to, cutoff));
        Self {
            from,
            to,
            pre_filter,
            post_filter,
            resampler: Resampler::new(from, to),
            scratch: Vec::new(),
        }
    }

    #[must_use]
    pub const fn from_rate(&self) -> u32 {
        self.from
    }

    #[must_use]
    pub const fn to_rate(&self) -> u32 {
        self.to
    }

    /// Resamples `input` and appends output samples to `out`.
    pub fn push(&mut self, input: &[i16], out: &mut Vec<i16>) {
        if input.is_empty() {
            return;
        }
        if self.from == self.to {
            out.extend_from_slice(input);
            return;
        }
        let start = out.len();
        if let Some(pre) = &mut self.pre_filter {
            self.scratch.clear();
            self.scratch.extend_from_slice(input);
            pre.process_in_place(&mut self.scratch);
            self.resampler.push(&self.scratch, out);
        } else {
            self.resampler.push(input, out);
        }
        if let Some(post) = &mut self.post_filter {
            post.process_in_place(&mut out[start..]);
        }
    }

    /// Flushes any trailing fractional sample at stream end.
    pub fn finish(&mut self, out: &mut Vec<i16>) {
        let start = out.len();
        self.resampler.finish(out);
        if let Some(post) = &mut self.post_filter {
            post.process_in_place(&mut out[start..]);
        }
    }

    /// Resets filter and resampler state (e.g. after barge-in flush).
    pub fn reset(&mut self) {
        if let Some(pre) = &mut self.pre_filter {
            pre.reset();
        }
        if let Some(post) = &mut self.post_filter {
            post.reset();
        }
        self.resampler = Resampler::new(self.from, self.to);
        self.scratch.clear();
    }
}

fn telephony_cutoff_hz(min_rate: u32) -> f64 {
    match min_rate {
        ..=8_000 => 3_400.0,
        8_001..=16_000 => 7_200.0,
        _ => f64::from(min_rate) * 0.44,
    }
}

/// Outbound RTP frame pacer with smooth click-free barge-in fade-out.
///
/// Accumulates arbitrary TTS chunks at the negotiated call rate and emits exact
/// 20 ms frames (`frame_samples(rate)`). On cancellation or barge-in, clears
/// queued speech immediately and emits a 5 ms linear ramp down from the last
/// transmitted sample so the remote handset never hears an audible click.
pub struct OutboundFrameQueue {
    rate: u32,
    frame_len: usize,
    max_samples: usize,
    pre_roll_samples: usize,
    primed: bool,
    queue: VecDeque<i16>,
    last_sample: i16,
    fade_pending: bool,
    underruns: u64,
    frames_sent: u64,
}

impl OutboundFrameQueue {
    /// Creates an outbound frame queue capped at `max_seconds` of buffered audio.
    #[must_use]
    pub fn new(rate: u32, max_seconds: usize) -> Self {
        let frame_len = frame_samples(rate).max(1);
        let max_samples = rate as usize * max_seconds.max(1);
        // Hold 120 ms of synthesized speech before starting an utterance so slow
        // first-chunk synthesis never chops the opening syllable; short utterances
        // flush immediately once synthesis finishes (`speaking == false`).
        let pre_roll_samples = frame_len * 6;
        Self {
            rate,
            frame_len,
            max_samples,
            pre_roll_samples,
            primed: false,
            queue: VecDeque::with_capacity(frame_len * 16),
            last_sample: 0,
            fade_pending: false,
            underruns: 0,
            frames_sent: 0,
        }
    }

    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.rate
    }

    #[must_use]
    pub const fn frame_len(&self) -> usize {
        self.frame_len
    }

    #[must_use]
    pub fn buffered_samples(&self) -> usize {
        self.queue.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    #[must_use]
    pub const fn underruns(&self) -> u64 {
        self.underruns
    }

    #[must_use]
    pub const fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    /// Pushes PCM samples at `self.rate`. Drops oldest overflow only if the
    /// bounded cap is exceeded.
    pub fn push(&mut self, samples: &[i16]) {
        if samples.is_empty() {
            return;
        }
        let overflow = (self.queue.len() + samples.len()).saturating_sub(self.max_samples);
        if overflow > 0 {
            let drain = overflow.min(self.queue.len());
            self.queue.drain(..drain);
        }
        self.queue.extend(samples.iter().copied());
    }

    /// Drops all queued speech immediately and arms a 5 ms fade-out from the
    /// last emitted sample.
    pub fn flush_for_barge_in(&mut self) {
        self.queue.clear();
        self.primed = false;
        if self.last_sample.abs() > 32 {
            self.fade_pending = true;
        }
    }

    /// Produces the next exact 20 ms frame for RTP transmission.
    ///
    /// While `speaking` is `true`, waits for a short pre-roll before starting a
    /// new utterance; once synthesis ends (`speaking == false`), drains any
    /// remaining buffered tail immediately. On underrun, fades smoothly to
    /// silence rather than hard-clipping. Returns `(frame, had_speech)`.
    pub fn next_frame(&mut self, speaking: bool) -> (Vec<i16>, bool) {
        self.frames_sent += 1;
        let mut frame = vec![0i16; self.frame_len];

        if self.fade_pending {
            self.fade_pending = false;
            let ramp = (self.rate as usize / 200).clamp(8, self.frame_len); // ~5 ms
            let start = f32::from(self.last_sample);
            for (i, slot) in frame.iter_mut().take(ramp).enumerate() {
                let gain = 1.0 - (i as f32 + 1.0) / (ramp as f32);
                *slot = (start * gain).round() as i16;
            }
            self.last_sample = 0;
            return (frame, false);
        }

        if self.queue.is_empty() {
            if self.primed && speaking {
                self.underruns += 1;
                if self.last_sample.abs() > 32 {
                    let ramp = (self.rate as usize / 200).clamp(8, self.frame_len);
                    let start = f32::from(self.last_sample);
                    for (i, slot) in frame.iter_mut().take(ramp).enumerate() {
                        let gain = 1.0 - (i as f32 + 1.0) / (ramp as f32);
                        *slot = (start * gain).round() as i16;
                    }
                }
            }
            if !speaking {
                self.primed = false;
            }
            self.last_sample = 0;
            return (frame, false);
        }

        if !self.primed {
            if speaking && self.queue.len() < self.pre_roll_samples {
                return (frame, false);
            }
            self.primed = true;
        }

        let take = self.queue.len().min(self.frame_len);
        for slot in frame.iter_mut().take(take) {
            *slot = self.queue.pop_front().unwrap_or(0);
        }
        if take < self.frame_len && speaking {
            self.underruns += 1;
            let tail_start = f32::from(frame[take.saturating_sub(1)]);
            let rem = self.frame_len - take;
            let ramp = rem.min((self.rate as usize / 200).max(4));
            for i in 0..ramp {
                let gain = 1.0 - (i as f32 + 1.0) / (ramp as f32);
                frame[take + i] = (tail_start * gain).round() as i16;
            }
        }
        self.last_sample = *frame.last().unwrap_or(&0);
        (frame, true)
    }
}

/// Synchronized dual-channel (stereo) WAV call recorder.
///
/// Channel 0 (Left) = remote caller audio; Channel 1 (Right) = Jimmy TTS audio,
/// both normalized to `sample_rate` (16 kHz by default).
pub struct CallRecorder {
    path: PathBuf,
    sample_rate: u32,
    writer: Option<hound::WavWriter<BufWriter<File>>>,
    caller_buf: VecDeque<i16>,
    agent_buf: VecDeque<i16>,
    frames_written: u64,
}

impl CallRecorder {
    /// Creates a new stereo 16-bit PCM WAV file at `path`.
    pub fn create(path: impl AsRef<Path>, sample_rate: u32) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create recording directory {}", parent.display()))?;
        }
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let writer = hound::WavWriter::create(&path, spec)
            .with_context(|| format!("create WAV recording {}", path.display()))?;
        Ok(Self {
            path,
            sample_rate,
            writer: Some(writer),
            caller_buf: VecDeque::new(),
            agent_buf: VecDeque::new(),
            frames_written: 0,
        })
    }

    pub fn push_caller(&mut self, samples: &[i16]) -> Result<()> {
        self.caller_buf.extend(samples.iter().copied());
        self.flush_aligned()
    }

    pub fn push_agent(&mut self, samples: &[i16]) -> Result<()> {
        self.agent_buf.extend(samples.iter().copied());
        self.flush_aligned()
    }

    fn flush_aligned(&mut self) -> Result<()> {
        let Some(writer) = &mut self.writer else {
            return Ok(());
        };
        let paired = self.caller_buf.len().min(self.agent_buf.len());
        for _ in 0..paired {
            let left = self.caller_buf.pop_front().unwrap_or(0);
            let right = self.agent_buf.pop_front().unwrap_or(0);
            writer.write_sample(left)?;
            writer.write_sample(right)?;
            self.frames_written += 1;
        }
        // Keep skew bounded if one side stops sending (e.g. unilateral hold).
        let max_skew = self.sample_rate as usize / 5; // 200 ms
        while self.caller_buf.len() > max_skew {
            let left = self.caller_buf.pop_front().unwrap_or(0);
            writer.write_sample(left)?;
            writer.write_sample(0i16)?;
            self.frames_written += 1;
        }
        while self.agent_buf.len() > max_skew {
            let right = self.agent_buf.pop_front().unwrap_or(0);
            writer.write_sample(0i16)?;
            writer.write_sample(right)?;
            self.frames_written += 1;
        }
        Ok(())
    }

    /// Drains remaining samples (zero-padding the shorter channel), finalizes
    /// the WAV header, and returns `(path, duration_seconds)`.
    pub fn finish(mut self) -> Result<(PathBuf, f64)> {
        if let Some(mut writer) = self.writer.take() {
            let remaining = self.caller_buf.len().max(self.agent_buf.len());
            for _ in 0..remaining {
                let left = self.caller_buf.pop_front().unwrap_or(0);
                let right = self.agent_buf.pop_front().unwrap_or(0);
                writer.write_sample(left)?;
                writer.write_sample(right)?;
                self.frames_written += 1;
            }
            writer.finalize().context("finalize WAV recording")?;
        }
        let duration = self.frames_written as f64 / f64::from(self.sample_rate);
        Ok((self.path, duration))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, freq_hz: f64, samples: usize, amp: f64) -> Vec<i16> {
        (0..samples)
            .map(|i| (amp * (2.0 * PI * freq_hz * i as f64 / f64::from(rate)).sin()).round() as i16)
            .collect()
    }

    fn rms(samples: &[i16]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples.iter().map(|&s| f64::from(s).powi(2)).sum();
        (sum / samples.len() as f64).sqrt()
    }

    #[test]
    fn butterworth_preserves_voice_passband_and_attenuates_aliasing_tones() {
        let mut lp = ButterworthLowpass::new(24_000, 3_400.0);
        let mut voice = sine(24_000, 1_000.0, 2_400, 10_000.0);
        let voice_in_rms = rms(&voice[400..]);
        lp.process_in_place(&mut voice);
        let voice_out_rms = rms(&voice[400..]);
        assert!(
            voice_out_rms > voice_in_rms * 0.92,
            "1 kHz voice tone attenuated too much: {voice_out_rms} vs {voice_in_rms}"
        );

        let mut lp = ButterworthLowpass::new(24_000, 3_400.0);
        let mut high = sine(24_000, 9_000.0, 2_400, 10_000.0);
        let high_in_rms = rms(&high[400..]);
        lp.process_in_place(&mut high);
        let high_out_rms = rms(&high[400..]);
        assert!(
            high_out_rms < high_in_rms * 0.05,
            "9 kHz out-of-band tone not suppressed: {high_out_rms} vs {high_in_rms}"
        );
    }

    #[test]
    fn band_limited_resampler_bridges_24k_to_8k_and_8k_to_16k() {
        let mut down = BandLimitedResampler::new(24_000, 8_000);
        let src = sine(24_000, 600.0, 4_800, 12_000.0);
        let mut out_8k = Vec::new();
        for chunk in src.chunks(480) {
            down.push(chunk, &mut out_8k);
        }
        down.finish(&mut out_8k);
        assert!((out_8k.len() as isize - 1_600).abs() <= 2);
        assert!(rms(&out_8k[160..]) > 6_000.0);

        let mut up = BandLimitedResampler::new(8_000, 16_000);
        let mut out_16k = Vec::new();
        for chunk in out_8k.chunks(160) {
            up.push(chunk, &mut out_16k);
        }
        up.finish(&mut out_16k);
        assert!((out_16k.len() as isize - 3_200).abs() <= 4);
        assert!(rms(&out_16k[320..]) > 5_500.0);
    }

    #[test]
    fn outbound_queue_paces_20ms_frames_and_fades_on_barge_in() {
        let mut q = OutboundFrameQueue::new(8_000, 4);
        assert_eq!(q.frame_len(), 160);
        // Push enough audio to exceed the 120 ms (6-frame = 960 sample) pre-roll.
        q.push(&vec![12_000i16; 1_200]);

        let (f1, voiced1) = q.next_frame(true);
        assert!(voiced1);
        assert_eq!(f1.len(), 160);
        assert_eq!(f1[159], 12_000);

        // Barge-in immediately discards queued audio and ramps down smoothly.
        q.flush_for_barge_in();
        assert!(q.is_empty());

        let (fade, voiced2) = q.next_frame(false);
        assert!(!voiced2);
        assert_eq!(fade.len(), 160);
        assert!(fade[0] < 12_000 && fade[0] > 0, "expected smooth ramp start, got {}", fade[0]);
        assert_eq!(fade[159], 0);
    }

    #[test]
    fn stereo_call_recorder_writes_valid_dual_channel_wav() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("call.wav");
        let mut rec = CallRecorder::create(&path, 16_000).unwrap();
        rec.push_caller(&[1_000i16; 320]).unwrap();
        rec.push_agent(&[-2_000i16; 320]).unwrap();
        let (written, secs) = rec.finish().unwrap();
        assert_eq!(written, path);
        assert!((secs - 0.02).abs() < 1e-6);

        let mut reader = hound::WavReader::open(&path).unwrap();
        assert_eq!(reader.spec().channels, 2);
        assert_eq!(reader.spec().sample_rate, 16_000);
        let samples: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(samples.len(), 640);
        assert_eq!(samples[0], 1_000);
        assert_eq!(samples[1], -2_000);
    }
}
