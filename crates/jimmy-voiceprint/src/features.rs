//! Speech selection and the log mel features the model was trained on.
use realfft::{RealFftPlanner, RealToComplex};
use std::{borrow::Cow, sync::Arc};

pub const BINS: usize = 80;
const WINDOW: usize = 400;
const HOP: usize = 160;
const FFT: usize = 512;
const FRAME: usize = 320;

/// Keeps the parts of a recording where somebody speaks. Pauses and room noise
/// would otherwise make a short "yes" look like nobody in particular.
pub fn voiced(audio: &[i16]) -> Vec<i16> {
    let (frames, _) = audio.as_chunks::<FRAME>();
    let levels: Vec<f32> = frames.iter().map(|frame| level(frame)).collect();
    let mut sorted = levels.clone();
    sorted.sort_by(f32::total_cmp);
    let Some(peak) = sorted.get(sorted.len() * 98 / 100) else {
        return Vec::new();
    };
    let threshold = (peak * 0.22).max(90.0);
    let loud: Vec<bool> = levels.iter().map(|&level| level > threshold).collect();
    frames
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            // Bridge short dips inside a word, and drop lone clicks.
            let near = &loud[i.saturating_sub(3)..(i + 4).min(loud.len())];
            near.iter().filter(|&&loud| loud).count() >= 3
        })
        .flat_map(|(_, frame)| frame)
        .copied()
        .collect()
}

fn level(frame: &[i16]) -> f32 {
    let count = frame.len() as f32;
    let mean = frame.iter().map(|&s| f32::from(s)).sum::<f32>() / count;
    let power = frame.iter().map(|&s| (f32::from(s) - mean).powi(2)).sum::<f32>();
    (power / count).sqrt()
}

/// Takes the beginning and the end of speech that is longer than `limit`.
pub fn shorten(speech: &[i16], limit: usize) -> Cow<'_, [i16]> {
    if speech.len() <= limit {
        return Cow::Borrowed(speech);
    }
    let half = limit / 2;
    Cow::Owned([&speech[..half], &speech[speech.len() - half..]].concat())
}

pub struct Features {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    /// First FFT bin and weights of each mel filter.
    filters: Vec<(usize, Vec<f32>)>,
}

impl Features {
    pub fn new() -> Self {
        let window = (0..WINDOW)
            .map(|i| 0.54 - 0.46 * (std::f32::consts::TAU * i as f32 / (WINDOW - 1) as f32).cos())
            .collect();
        let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
        let (low, high) = (mel(20.0), mel(8_000.0));
        let edge = |i: usize| low + (high - low) * i as f32 / (BINS + 1) as f32;
        let filters = (0..BINS)
            .map(|i| {
                let (left, center, right) = (edge(i), edge(i + 1), edge(i + 2));
                let weights: Vec<f32> = (0..=FFT / 2)
                    .map(|bin| {
                        let at = mel(bin as f32 * 16_000.0 / FFT as f32);
                        ((at - left) / (center - left))
                            .min((right - at) / (right - center))
                            .max(0.0)
                    })
                    .collect();
                let first = weights.iter().position(|&w| w > 0.0).unwrap_or(0);
                let last = weights.iter().rposition(|&w| w > 0.0).unwrap_or(first);
                (first, weights[first..=last].to_vec())
            })
            .collect();
        Self {
            fft: RealFftPlanner::new().plan_fft_forward(FFT),
            window,
            filters,
        }
    }

    /// Returns the number of frames and their features, with the average over
    /// all frames taken out so that the microphone matters less.
    pub fn compute(&self, speech: &[i16]) -> (usize, Vec<f32>) {
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut features = Vec::new();
        for frame in speech.windows(WINDOW).step_by(HOP) {
            let mean = frame.iter().map(|&s| f32::from(s)).sum::<f32>() / WINDOW as f32;
            let mut previous = f32::from(frame[0]) - mean;
            for ((slot, &sample), window) in input.iter_mut().zip(frame).zip(&self.window) {
                let sample = f32::from(sample) - mean;
                *slot = (sample - 0.97 * previous) * window;
                previous = sample;
            }
            input[WINDOW..].fill(0.0);
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("buffers come from the plan");
            features.extend(self.filters.iter().map(|(first, weights)| {
                let energy: f32 = weights
                    .iter()
                    .zip(&spectrum[*first..])
                    .map(|(weight, bin)| weight * bin.norm_sqr())
                    .sum();
                energy.max(f32::EPSILON).ln()
            }));
        }
        let frames = features.len() / BINS;
        for bin in 0..BINS {
            let values = features.iter().skip(bin).step_by(BINS);
            let mean = values.sum::<f32>() / frames.max(1) as f32;
            for value in features.iter_mut().skip(bin).step_by(BINS) {
                *value -= mean;
            }
        }
        (frames, features)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, ms: usize, gain: f32) -> Vec<i16> {
        (0..ms * 16)
            .map(|i| ((std::f32::consts::TAU * hz * i as f32 / 16_000.0).sin() * gain) as i16)
            .collect()
    }

    #[test]
    fn silence_and_clicks_are_not_speech() {
        assert!(voiced(&[]).is_empty());
        assert!(voiced(&[0; 16_000]).is_empty());
        assert!(voiced(&tone(200.0, 1_000, 60.0)).is_empty());
        let mut audio = vec![0; 16_000];
        audio.extend(tone(200.0, 1_000, 4_000.0));
        audio.extend(vec![0; 32_000]);
        let speech = voiced(&audio).len();
        assert!((15_000..18_000).contains(&speech), "{speech}");
    }

    #[test]
    fn features_peak_where_the_sound_is_and_average_to_zero() {
        let mut audio = tone(300.0, 500, 8_000.0);
        audio.extend(tone(3_000.0, 500, 8_000.0));
        let (frames, features) = Features::new().compute(&audio);
        assert_eq!(features.len(), frames * BINS);
        assert_eq!(frames, (audio.len() - WINDOW) / HOP + 1);
        let loudest = |frame: usize| {
            let row = &features[frame * BINS..][..BINS];
            (0..BINS).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap()
        };
        assert!(loudest(10) < loudest(frames - 10));
        let sum: f32 = features.iter().step_by(BINS).sum();
        assert!(sum.abs() < 0.1, "{sum}");
    }

    #[test]
    fn long_speech_keeps_its_beginning_and_end() {
        let speech: Vec<i16> = (0..100).collect();
        assert_eq!(shorten(&speech, 200).len(), 100);
        assert_eq!(*shorten(&speech, 4), [0, 1, 98, 99]);
    }
}
