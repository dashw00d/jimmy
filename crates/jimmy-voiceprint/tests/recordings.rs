//! Checks the voice match against real recordings, which stay on the computer
//! they were made on. Run with
//! `JIMMY_VOICE_MODEL=model.onnx JIMMY_RECORDINGS=dir cargo test -p jimmy-voiceprint -- --ignored --nocapture`
//! Recordings of other voices are named in `JIMMY_STRANGERS`, by comma
//! separated file name prefixes.
use jimmy_core::{Speaker, VoiceMatch};
use jimmy_voiceprint::Voiceprint;
use std::{env, fs, path::Path};

fn read(path: &Path) -> Option<Vec<i16>> {
    let bytes = fs::read(path).ok()?;
    let start = bytes.windows(4).position(|tag| tag == b"data")? + 8;
    let samples = bytes[start..].as_chunks::<2>().0.iter();
    Some(samples.map(|&bytes| i16::from_le_bytes(bytes)).collect())
}

#[test]
#[ignore = "needs the model and private recordings"]
fn the_user_is_told_apart_from_everyone_else() {
    let dir = env::var("JIMMY_RECORDINGS").unwrap();
    let strangers = env::var("JIMMY_STRANGERS").unwrap_or_default();
    let mut paths: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wav"))
        .collect();
    paths.sort();
    let name = |path: &Path| path.file_name().unwrap().to_string_lossy().into_owned();
    let (others, own): (Vec<_>, Vec<_>) = paths.iter().partition(|path| {
        strangers
            .split(',')
            .any(|prefix| !prefix.is_empty() && name(path).starts_with(prefix))
    });
    let profile = tempfile::tempdir().unwrap();
    let environment = ort::init().build().unwrap();
    let mut voice = Voiceprint::load(
        &environment,
        env::var("JIMMY_VOICE_MODEL").unwrap().as_ref(),
        &profile.path().join("voice.json"),
    )
    .unwrap();
    let learned = own.iter().step_by(6).filter_map(|path| read(path));
    println!("learned from {}", voice.enroll(learned).unwrap());
    let started = std::time::Instant::now();
    let (mut user, mut unsure, mut other) = (0, 0, 0);
    let tested: Vec<_> = own.iter().skip(1).step_by(3).collect();
    for path in &tested {
        match voice.identify(&read(path).unwrap()) {
            Speaker::User(_) => user += 1,
            Speaker::Unsure => unsure += 1,
            Speaker::Other(score) => {
                other += 1;
                println!("  taken for someone else ({score:.2}): {}", name(path));
            }
        }
    }
    let each = started.elapsed() / tested.len().max(1) as u32;
    println!("user {user}, unsure {unsure}, other {other}, {each:?} each");
    assert!(other * 25 <= tested.len(), "too many of the user's own turns");
    for path in others {
        let judged = voice.identify(&read(path).unwrap());
        println!("  stranger {}: {judged:?}", name(path));
        assert!(!judged.is_user());
    }
}
