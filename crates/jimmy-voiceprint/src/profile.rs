//! The learned voice.
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    path::Path,
};

/// Voice samples kept. New ones replace the oldest, so the profile follows a
/// new microphone or room.
pub const KEPT: usize = 48;
/// Samples needed before the profile is used.
const NEEDED: usize = 8;
/// How closely the samples have to agree with their average.
const AGREEMENT: f32 = 0.45;
/// How closely a new sample has to match a finished profile to be added.
const FAMILIAR: f32 = 0.35;

#[derive(Default, Serialize, Deserialize)]
pub struct Profile {
    samples: Vec<Vec<f32>>,
    /// The average voice, once the samples agree on one.
    #[serde(skip)]
    voice: Option<Vec<f32>>,
}

impl Profile {
    pub fn new(samples: Vec<Vec<f32>>) -> Self {
        let voice = average(&samples);
        Self { samples, voice }
    }

    /// A missing or damaged file is an empty profile: Jimmy learns again.
    pub fn read(path: &Path) -> Self {
        let stored: Self = fs::read(path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        let length = stored.samples.first().map_or(0, Vec::len);
        let samples = stored
            .samples
            .iter()
            .filter(|sample| sample.len() == length)
            .filter_map(|sample| unit(sample))
            .collect();
        Self::new(samples)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let dir = path.parent().context("voice profile has no directory")?;
        fs::create_dir_all(dir)?;
        // Temporary files are readable by their owner only, and so is this one.
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer(&mut file, self)?;
        file.flush()?;
        file.persist(path)
            .with_context(|| format!("save {}", path.display()))?;
        Ok(())
    }

    pub fn ready(&self) -> bool {
        self.voice.is_some()
    }

    pub fn samples(&self) -> usize {
        self.samples.len()
    }

    pub fn compare(&self, voice: &[f32]) -> Option<f32> {
        self.voice.as_deref().map(|known| dot(known, voice))
    }

    /// Adds a sample unless it is clearly another voice.
    pub fn add(&mut self, sample: Vec<f32>) -> bool {
        if self.compare(&sample).is_some_and(|score| score < FAMILIAR) {
            return false;
        }
        if self.samples.len() >= KEPT {
            self.samples.remove(0);
        }
        self.samples.push(sample);
        self.voice = average(&self.samples).or(self.voice.take());
        true
    }
}

/// Averages the samples that agree. The odd recording of a television or a
/// guest falls out along the way.
fn average(samples: &[Vec<f32>]) -> Option<Vec<f32>> {
    if samples.len() < NEEDED {
        return None;
    }
    let mut voice = mean(samples.iter())?;
    let mut middle = 0.0;
    for _ in 0..4 {
        let mut scores: Vec<f32> = samples.iter().map(|sample| dot(&voice, sample)).collect();
        let floor = {
            scores.sort_by(f32::total_cmp);
            middle = scores[scores.len() / 2];
            scores[scores.len() / 4]
        };
        voice = mean(samples.iter().filter(|sample| dot(&voice, sample) >= floor))?;
    }
    (middle >= AGREEMENT).then_some(voice)
}

fn mean<'a>(samples: impl Iterator<Item = &'a Vec<f32>>) -> Option<Vec<f32>> {
    let mut sum: Vec<f32> = Vec::new();
    for sample in samples {
        sum.resize(sample.len(), 0.0);
        for (total, value) in sum.iter_mut().zip(sample) {
            *total += value;
        }
    }
    unit(&sum)
}

/// Scales a vector to length one.
pub fn unit(vector: &[f32]) -> Option<Vec<f32>> {
    let length = dot(vector, vector).sqrt();
    (length.is_finite() && length > 0.0).then(|| vector.iter().map(|x| x / length).collect())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A voice near one of eight axes, with some variation.
    fn sample(axis: usize, seed: usize) -> Vec<f32> {
        let mut vector = vec![0.0; 16];
        vector[axis] = 1.0;
        vector[8 + seed % 8] = 0.5;
        unit(&vector).unwrap()
    }

    #[test]
    fn a_few_strangers_among_the_recordings_do_not_matter() {
        let mut samples: Vec<_> = (0..12).map(|i| sample(0, i)).collect();
        samples.extend([sample(3, 1), sample(5, 2), sample(3, 3)]);
        let profile = Profile::new(samples);
        assert!(profile.ready());
        assert!(profile.compare(&sample(0, 4)).unwrap() > 0.8);
        assert!(profile.compare(&sample(3, 4)).unwrap() < 0.2);
    }

    #[test]
    fn recordings_of_many_people_make_no_profile() {
        let samples = (0..16).map(|i| sample(i % 8, i / 8)).collect();
        assert!(!Profile::new(samples).ready());
    }

    #[test]
    fn a_finished_profile_only_learns_from_its_own_voice() {
        let mut profile = Profile::default();
        for i in 0..NEEDED {
            assert!(!profile.ready());
            assert!(profile.add(sample(0, i)));
        }
        assert!(profile.ready());
        assert!(!profile.add(sample(4, 0)));
        for i in 0..KEPT {
            assert!(profile.add(sample(0, i)));
        }
        assert_eq!(profile.samples(), KEPT);
    }

    #[test]
    fn the_file_round_trips_and_damage_starts_over() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("voice/profile.json");
        let profile = Profile::new((0..10).map(|i| sample(0, i)).collect());
        profile.write(&path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0, "others must not read it");
        }
        let read = Profile::read(&path);
        assert!(read.ready());
        assert_eq!(read.samples(), 10);
        fs::write(&path, "{\"samples\":[[1.0],[0.0,").unwrap();
        assert!(!Profile::read(&path).ready());
    }
}
