//! Learns and loads the user's voice without holding up the microphone.
use crate::models::Models;
use anyhow::{Context, Result};
use jimmy_core::VoiceMatch;
use jimmy_voiceprint::Voiceprint;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver},
    thread,
};

pub type Ready = Receiver<Box<dyn VoiceMatch + Send>>;

/// Recordings read at most when learning from the notes.
const RECORDINGS: usize = 160;

pub fn profile_path(notes: &Path) -> PathBuf {
    notes.join(".voice-profile.json")
}

/// Loads the voice match in the background. Until it arrives, or if it cannot
/// be loaded, Jimmy works without telling voices apart.
pub fn load(models: Models, notes: PathBuf) -> Ready {
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || match prepare(&models, &notes) {
        Ok(voice) => {
            let _ = tx.send(Box::new(voice) as Box<dyn VoiceMatch + Send>);
        }
        Err(error) => eprintln!("jimmy: voice recognition is off ({error:#})"),
    });
    rx
}

fn open(models: &Models, profile: &Path) -> Result<Voiceprint> {
    let model = models.voice_match()?;
    Voiceprint::load(&jimmy_parakeet::environment()?, &model, profile)
}

fn prepare(models: &Models, notes: &Path) -> Result<Voiceprint> {
    let mut voice = open(models, &profile_path(notes))?;
    if !voice.profile().ready() {
        match learn(&mut voice, notes) {
            Ok(count) => eprintln!("jimmy: learned your voice from {count} recordings"),
            Err(error) => eprintln!("jimmy: still learning your voice ({error:#})"),
        }
    }
    Ok(voice)
}

/// Learns the voice from the turns that are kept with the notes.
pub fn learn(voice: &mut Voiceprint, notes: &Path) -> Result<usize> {
    let mut paths: Vec<PathBuf> = fs::read_dir(notes)
        .with_context(|| format!("read {}", notes.display()))?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "wav"))
        .collect();
    // Names begin with the date. Spread over the newest ones, since a run of
    // recordings can all be from one evening with the television on.
    paths.sort();
    let newest = paths.split_off(paths.len().saturating_sub(RECORDINGS * 2));
    let step = newest.len().div_ceil(RECORDINGS).max(1);
    voice.enroll(newest.iter().rev().step_by(step).filter_map(|path| {
        jimmy_audio::read_wav(File::open(path).ok()?, jimmy_proto::INPUT_RATE).ok()
    }))
}

#[derive(clap::Subcommand, Debug, Clone)]
pub enum VoiceCommand {
    /// Show whether Jimmy knows your voice.
    Status,
    /// Learn your voice again from your saved recordings.
    Learn,
    /// Delete what Jimmy knows about your voice.
    Forget,
}

pub fn run(command: &VoiceCommand, models: &Models, notes: &Path) -> Result<()> {
    let path = profile_path(notes);
    match command {
        VoiceCommand::Status => {
            let profile = jimmy_voiceprint::Profile::read(&path);
            if profile.ready() {
                println!("Knows your voice from {} samples.", profile.samples());
            } else {
                println!("Has not learned your voice yet.");
            }
            println!("Kept only on this computer: {}", path.display());
        }
        VoiceCommand::Learn => {
            let mut voice = open(models, &path)?;
            println!("Learned your voice from {} recordings.", learn(&mut voice, notes)?);
        }
        VoiceCommand::Forget => match fs::remove_file(&path) {
            Ok(()) => println!("Forgot your voice. A running Jimmy forgets it when restarted."),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                println!("There was nothing to forget.");
            }
            Err(error) => {
                return Err(error).with_context(|| format!("delete {}", path.display()));
            }
        },
    }
    Ok(())
}
