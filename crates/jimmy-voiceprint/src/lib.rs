//! Tells the person who uses Jimmy apart from televisions, other people and
//! Jimmy itself.
//!
//! A small speaker recognition model turns speech into a vector that depends on
//! the voice and not on the words. Everything runs on this computer, and the
//! learned voice is kept in one private file that can be deleted at any time.
//!
//! The model is WeSpeaker's CAM++ trained on VoxCeleb (CC BY 4.0).
mod features;
mod profile;

use anyhow::{Context, Result, anyhow, ensure};
use features::Features;
use jimmy_core::{Speaker, VoiceMatch};
pub use ort::environment::Environment;
use ort::{session::Session, value::Tensor};
pub use profile::Profile;
use std::path::{Path, PathBuf};

pub const MODEL: &str = "wespeaker_en_voxceleb_CAM++.onnx";
pub const MODEL_BASE: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models";
pub const MODEL_SHA256: &str = "00eddc01af58afef93d870df1138e41711619b4b7c1c505b48106ee003daa833";

const RATE: usize = 16_000;
/// Speech the model is given at most. More costs time and adds nothing.
const LONGEST: usize = 6 * RATE;
/// Speech below this says too little about a voice.
const SHORTEST: usize = RATE * 2 / 5;
/// Speech worth learning from.
const LEARNABLE: usize = 2 * RATE;

// Measured on 230 recordings of one user, two audiobook recordings and Jimmy's
// own voice. With 1.5 seconds of speech or more, 90% of the user's recordings
// scored above 0.26 and nine in ten of all others below 0.08.
const USER: f32 = 0.25;
const OTHER: f32 = 0.15;
/// Short speech varies more, so it takes more to rule the user out.
const OTHER_SHORT: f32 = 0.08;

pub struct Voiceprint {
    session: Session,
    features: Features,
    profile: Profile,
    path: PathBuf,
}

impl Voiceprint {
    /// Loads the model, and the voice learned so far from `path` if it exists.
    /// `environment` is the one the whole process uses. ONNX Runtime refuses a
    /// second one.
    pub fn load(environment: &Environment, model: &Path, path: &Path) -> Result<Self> {
        let session = Session::builder(environment)
            .and_then(|builder| Ok(builder.with_intra_threads(2)?))
            .and_then(|mut builder| builder.commit_from_file(model))
            .map_err(|error| anyhow!("load {}: {error}", model.display()))?;
        Ok(Self {
            session,
            features: Features::new(),
            profile: Profile::read(path),
            path: path.to_owned(),
        })
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// How closely speech matches the learned voice, from about 0 for somebody
    /// else to 0.9, with the seconds of speech that were heard.
    pub fn similarity(&mut self, audio: &[i16]) -> Result<Option<(f32, f32)>> {
        let speech = features::voiced(audio);
        if !self.profile.ready() || speech.len() < SHORTEST {
            return Ok(None);
        }
        let voice = self.embed(&speech)?;
        let seconds = speech.len() as f32 / RATE as f32;
        Ok(self.profile.compare(&voice).map(|score| (score, seconds)))
    }

    /// Learns the voice from recordings that are mostly of the user. Those of
    /// other voices are recognized as outliers. Returns how many were usable.
    pub fn enroll(&mut self, recordings: impl IntoIterator<Item = Vec<i16>>) -> Result<usize> {
        let mut voices = Vec::new();
        for recording in recordings {
            let speech = features::voiced(&recording);
            if speech.len() >= LEARNABLE {
                voices.push(self.embed(&speech)?);
            }
            if voices.len() >= profile::KEPT {
                break;
            }
        }
        let count = voices.len();
        let profile = Profile::new(voices);
        ensure!(
            profile.ready(),
            "{count} usable recordings do not agree on one voice yet"
        );
        self.profile = profile;
        self.profile.write(&self.path)?;
        Ok(count)
    }

    fn embed(&mut self, speech: &[i16]) -> Result<Vec<f32>> {
        let speech = features::shorten(speech, LONGEST);
        let (frames, bins) = self.features.compute(&speech);
        let input = Tensor::from_array(([1, frames, features::BINS], bins))
            .map_err(|error| anyhow!("voice features: {error}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["feats" => input])
            .map_err(|error| anyhow!("recognize voice: {error}"))?;
        let (_, voice) = outputs
            .get("embs")
            .context("voice model has no output")?
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow!("voice vector: {error}"))?;
        profile::unit(voice).context("voice model returned nothing")
    }
}

fn judge(score: f32, seconds: f32) -> Speaker {
    if score >= USER {
        Speaker::User(score)
    } else if seconds >= 1.5 && score < OTHER || seconds >= 0.8 && score < OTHER_SHORT {
        Speaker::Other(score)
    } else {
        Speaker::Unsure
    }
}

impl VoiceMatch for Voiceprint {
    fn identify(&mut self, audio: &[i16]) -> Speaker {
        match self.similarity(audio) {
            Ok(Some((score, seconds))) => judge(score, seconds),
            Ok(None) => Speaker::Unsure,
            Err(error) => {
                eprintln!("jimmy: voice match failed ({error:#})");
                Speaker::Unsure
            }
        }
    }

    fn knows_user(&self) -> bool {
        self.profile.ready()
    }

    fn learn(&mut self, audio: &[i16]) {
        let speech = features::voiced(audio);
        if speech.len() < LEARNABLE {
            return;
        }
        let learned = self.embed(&speech).and_then(|voice| {
            if self.profile.add(voice) {
                self.profile.write(&self.path)?;
            }
            Ok(())
        });
        if let Err(error) = learned {
            eprintln!("jimmy: could not learn from this turn ({error:#})");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_enough_speech_rules_the_user_out() {
        assert_eq!(judge(0.6, 1.0), Speaker::User(0.6));
        assert_eq!(judge(0.3, 0.5), Speaker::User(0.3));
        assert_eq!(judge(0.0, 0.5), Speaker::Unsure);
        assert_eq!(judge(0.1, 1.0), Speaker::Unsure);
        assert_eq!(judge(0.0, 1.0), Speaker::Other(0.0));
        assert_eq!(judge(0.1, 2.0), Speaker::Other(0.1));
        assert_eq!(judge(0.2, 5.0), Speaker::Unsure);
    }
}
