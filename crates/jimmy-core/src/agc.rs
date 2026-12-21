//! Real-time streaming Speech Automatic Gain Control (AGC) and soft-knee limiter
//! for 16 kHz mono PCM.
//!
//! Keeps speech in a consistent target range (~-19 dBFS / RMS 3,600) whether the
//! user is speaking softly across the room or loudly right in front of the mic:
//! - Fast downward attack (~55 ms) + smooth C^1 tanh soft-knee limiter prevents
//!   loud close-mic speech from saturating or skewing downstream thresholds.
//! - Smooth upward boost (up to +21.6 dB) during confirmed speech brings quiet
//!   far-field voices up to full clarity without pumping stationary room noise
//!   (noise-floor gated and ceiling-capped at ~-37 dBFS).
//! - Zero per-frame heap allocations, zero lookahead latency, identical on
//!   Linux, Windows, and macOS.

/// Target leveled speech RMS (~-19.2 dBFS, leaving ~16 dB peak headroom).
pub const TARGET_RMS: f32 = 3_600.0;
const MIN_GAIN: f32 = 0.12; // -18.4 dB attenuation for loud close-mic voice
pub const MAX_GAIN: f32 = 12.0; // +21.6 dB boost for quiet across-the-room voice
pub const PLAYBACK_MAX_GAIN: f32 = 2.0; // cap gain during TTS playback so residual echo is never pumped
const MAX_NOISE_FLOOR_OUT: f32 = 480.0; // ~-36.7 dBFS noise ceiling
const MIN_ADAPT_RMS: f32 = 35.0; // pass-through below ~-59 dBFS / synthetic DC
const LIMITER_KNEE: f32 = 22_000.0; // -3.5 dBFS soft-knee start
const LIMITER_CEIL: f32 = 31_500.0; // -0.3 dBFS hard ceiling

/// Per-20ms-frame exponential smoothing coefficients.
const ALPHA_DOWN: f32 = 0.50; // ~35 ms fast compression on loud speech
const ALPHA_UP: f32 = 0.14; // ~140 ms smooth boost on quiet far-field speech
const ALPHA_IDLE_RECOVER: f32 = 0.03; // recover from close-mic ducking during silence
const ALPHA_IDLE_RELAX: f32 = 0.008; // gently relax boost during extended silence

pub struct SpeechAgc {
    gain: f32,
    noise_rms: f32,
    noise_initialized: bool,
}

impl Default for SpeechAgc {
    fn default() -> Self {
        Self {
            gain: 1.0,
            noise_rms: 40.0,
            noise_initialized: false,
        }
    }
}

impl SpeechAgc {
    pub fn gain(&self) -> f32 {
        self.gain
    }

    /// Resets dynamic gain (e.g. after switching input devices).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Processes one 16 kHz mono frame (`input.len() == out.len()`) in place into `out`.
    ///
    /// - `voiced`: VAD decision computed on the raw pre-AGC `input` frame.
    /// - `allow_boost`: whether upward gain adaptation is permitted on this frame
    ///   (set `false` while suppressing quieter background talkers/TV, during
    ///   `wait_silence`, or while TTS is actively playing so distant noise /
    ///   residual speaker echo never gets pumped up).
    pub fn process(&mut self, input: &[i16], voiced: bool, allow_boost: bool, out: &mut [i16]) {
        self.process_with_cap(input, voiced, allow_boost, MAX_GAIN, out);
    }

    /// Like [`Self::process`], with an explicit upper gain ceiling (`gain_cap`).
    /// During active TTS playback, pass `allow_boost = false` and
    /// `gain_cap = PLAYBACK_MAX_GAIN` so residual far-field gain from an earlier
    /// bed turn smoothly damps down and never amplifies Bluetooth speaker echo.
    pub fn process_with_cap(
        &mut self,
        input: &[i16],
        voiced: bool,
        allow_boost: bool,
        gain_cap: f32,
        out: &mut [i16],
    ) {
        debug_assert_eq!(input.len(), out.len());
        if input.is_empty() {
            return;
        }
        let rms = ac_rms(input);
        let prev_gain = self.gain;
        let cap = gain_cap.clamp(MIN_GAIN, MAX_GAIN);

        if self.gain > cap {
            // Smoothly damp leftover high far-field gain down to playback cap.
            self.gain += (cap - self.gain) * ALPHA_DOWN;
        } else if !voiced {
            if rms >= 5.0 {
                if !self.noise_initialized {
                    self.noise_rms = rms;
                    self.noise_initialized = true;
                } else {
                    let alpha = if rms < self.noise_rms { 0.15 } else { 0.04 };
                    self.noise_rms = (1.0 - alpha) * self.noise_rms + alpha * rms;
                }
            }
            // Gently drift back toward unity during pauses so moving between
            // desk and bed re-locks quickly without pumping background noise.
            let alpha = if self.gain < 1.0 {
                ALPHA_IDLE_RECOVER
            } else {
                ALPHA_IDLE_RELAX
            };
            self.gain += (1.0 - self.gain) * alpha;
        } else if rms >= MIN_ADAPT_RMS {
            let max_gain = (MAX_NOISE_FLOOR_OUT / self.noise_rms.max(40.0)).clamp(1.0, cap);
            let desired = (TARGET_RMS / rms).clamp(MIN_GAIN, max_gain);
            if desired < self.gain {
                // Always allow fast downward compression when loud close-mic speech hits.
                self.gain += (desired - self.gain) * ALPHA_DOWN;
            } else if allow_boost {
                // Only boost above unity when speech stands clearly above the room noise floor.
                let snr_ok = !self.noise_initialized || rms >= self.noise_rms * 1.8;
                if snr_ok {
                    self.gain += (desired - self.gain) * ALPHA_UP;
                }
            } else if self.gain < 1.0 {
                // Never leave close-mic ducking latched when the speaker leans back or
                // drops their voice mid-sentence: always allow recovery back to unity.
                let recover_target = desired.min(1.0);
                if recover_target > self.gain {
                    self.gain += (recover_target - self.gain) * ALPHA_DOWN;
                }
            }
        }

        self.gain = self.gain.clamp(MIN_GAIN, MAX_GAIN);

        // Smooth sample-by-sample gain ramp across the frame eliminates clicks.
        let inv_len = 1.0 / input.len() as f32;
        let delta = self.gain - prev_gain;
        for (i, (&s, dst)) in input.iter().zip(out.iter_mut()).enumerate() {
            let g = prev_gain + delta * (i as f32 * inv_len);
            let scaled = f32::from(s) * g;
            *dst = soft_limit(scaled).round().clamp(-32_768.0, 32_767.0) as i16;
        }
    }
}

fn ac_rms(frame: &[i16]) -> f32 {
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

/// Smooth C^1 soft-knee tanh limiter: transparent below `LIMITER_KNEE`,
/// smoothly saturates toward `LIMITER_CEIL` above the knee.
fn soft_limit(x: f32) -> f32 {
    let abs = x.abs();
    if abs <= LIMITER_KNEE {
        return x;
    }
    let headroom = LIMITER_CEIL - LIMITER_KNEE;
    let excess = (abs - LIMITER_KNEE) / headroom;
    x.signum() * (LIMITER_KNEE + headroom * excess.tanh())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_frame(amp: f32, freq: f32, frame_idx: usize) -> [i16; 320] {
        let mut buf = [0i16; 320];
        for (i, slot) in buf.iter_mut().enumerate() {
            let n = frame_idx * 320 + i;
            let s = (std::f32::consts::TAU * freq * n as f32 / 16_000.0).sin() * amp;
            *slot = s.round().clamp(-32_768.0, 32_767.0) as i16;
        }
        buf
    }

    #[test]
    fn boosts_quiet_far_field_speech_and_tames_loud_close_mic_speech() {
        let mut agc = SpeechAgc::default();
        let mut out = [0i16; 320];

        // Seed quiet room floor (~RMS 40).
        for f in 0..20 {
            let noise = sine_frame(56.0, 200.0, f);
            agc.process(&noise, false, true, &mut out);
        }

        // 1. Quiet across-the-room voice (~RMS 300) gets boosted smoothly near TARGET_RMS.
        let mut quiet_out_rms = 0.0;
        for f in 0..30 {
            let quiet_voice = sine_frame(424.0, 440.0, f);
            agc.process(&quiet_voice, true, true, &mut out);
            quiet_out_rms = ac_rms(&out);
        }
        assert!(
            (2_500.0..=4_500.0).contains(&quiet_out_rms),
            "quiet far-field voice should level near TARGET_RMS, got {quiet_out_rms:.0}"
        );

        // 2. Sudden loud close-mic speech (~RMS 20,000) gets tamed quickly without clipping.
        let mut loud_out_rms = 0.0;
        let mut max_peak = 0i16;
        for f in 0..20 {
            let loud_voice = sine_frame(28_280.0, 440.0, f);
            agc.process(&loud_voice, true, true, &mut out);
            loud_out_rms = ac_rms(&out);
            max_peak = max_peak.max(out.iter().map(|s| s.saturating_abs()).max().unwrap_or(0));
        }
        assert!(
            (2_500.0..=5_000.0).contains(&loud_out_rms),
            "loud close-mic voice should compress near TARGET_RMS, got {loud_out_rms:.0}"
        );
        assert!(
            max_peak <= LIMITER_CEIL as i16 + 1,
            "soft limiter must prevent hard clipping, peak={max_peak}"
        );
    }

    #[test]
    fn does_not_pump_stationary_room_noise_during_silence_or_suppressed_background() {
        let mut agc = SpeechAgc::default();
        let mut out = [0i16; 320];

        // High room noise floor (~RMS 300) during silence.
        for f in 0..40 {
            let noise = sine_frame(424.0, 180.0, f);
            agc.process(&noise, false, true, &mut out);
        }
        assert!(
            agc.gain() <= 1.05,
            "silence must never pump gain upward, got {:.2}",
            agc.gain()
        );

        // Even with voiced=true and allow_boost=false (suppressed TV), gain must not rise.
        let gain_before = agc.gain();
        for f in 0..20 {
            let tv = sine_frame(500.0, 500.0, f);
            agc.process(&tv, true, false, &mut out);
        }
        assert!(
            agc.gain() <= gain_before + 1e-4,
            "suppressed background must never ramp gain up"
        );
    }

    #[test]
    fn caps_boost_so_elevated_room_noise_floor_stays_clean() {
        let mut agc = SpeechAgc::default();
        let mut out = [0i16; 320];

        // Room noise floor at RMS ~240 (e.g. loud fan/AC).
        for f in 0..30 {
            let noise = sine_frame(340.0, 220.0, f);
            agc.process(&noise, false, true, &mut out);
        }
        // Quiet speech at RMS ~500 (> 1.8x noise floor).
        for f in 0..40 {
            let speech = sine_frame(707.0, 440.0, f);
            agc.process(&speech, true, true, &mut out);
        }
        // Output noise floor (noise_rms * gain) must stay below MAX_NOISE_FLOOR_OUT (~480).
        let amplified_noise = 240.0 * agc.gain();
        assert!(
            amplified_noise <= MAX_NOISE_FLOOR_OUT + 40.0,
            "noise floor ceiling exceeded: {amplified_noise:.0} (gain={:.2})",
            agc.gain()
        );
    }
}
