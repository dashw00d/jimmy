use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use jimmy_core::{AudioStep, Recognition, Resampler, Speech, Stt, Tts};
use jimmy_parakeet::{Parakeet, Variant as ParakeetVariant};
use jimmy_phonon::Phonon;
use jimmy_proto::{INPUT_RATE, OUTPUT_RATE, Transcript};
#[cfg(feature = "whistle")]
use jimmy_whistle::Whistle;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

#[cfg(feature = "whistle")]
const WHISTLE_BASE: &str = "https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07";
const PHONON_BASE: &str =
    "https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f";
const PHONON: &[(&str, &str)] = &[
    (
        "config.json",
        "b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85",
    ),
    (
        "default-voice.safetensors",
        "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a",
    ),
    (
        "tokenizer.json",
        "691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936",
    ),
    (
        "model.q8.gguf",
        "a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae",
    ),
];

/// Max single checkpoint file download size (1 GiB, covers 636 MB INT8 Parakeet encoder).
const MAX_DOWNLOAD_BYTES: u64 = 1_024 * 1_024 * 1_024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum SttChoice {
    /// NVIDIA Parakeet TDT 0.6B v3 INT8 ONNX on CPU (default, 25 languages, 0 VRAM).
    Parakeet,
    /// NVIDIA Parakeet TDT 0.6B v2 INT8 ONNX on CPU (English-only, 0 VRAM).
    #[value(name = "parakeet-v2")]
    ParakeetV2,
    /// NVIDIA Parakeet TDT 0.6B v3 INT8 ONNX on CPU (25 languages, 0 VRAM).
    #[value(name = "parakeet-v3")]
    ParakeetV3,
    /// Legacy Cactus 4.1.4 Whistle 16.9 MB model on CPU.
    Whistle,
}

impl SttChoice {
    pub const fn default_for_build() -> Self {
        if cfg!(feature = "bundled") {
            Self::Whistle
        } else {
            Self::Parakeet
        }
    }

    pub const fn parakeet_variant(self) -> Option<ParakeetVariant> {
        match self {
            Self::Parakeet | Self::ParakeetV3 => Some(ParakeetVariant::V3),
            Self::ParakeetV2 => Some(ParakeetVariant::V2),
            Self::Whistle => None,
        }
    }
}

#[derive(Clone)]
pub enum SttEngine {
    Parakeet(Parakeet),
    #[cfg(feature = "whistle")]
    Whistle(Whistle),
}

impl SttEngine {
    #[cfg(feature = "whistle")]
    pub fn is_whistle(&self) -> bool {
        matches!(self, Self::Whistle(_))
    }
}

impl Stt for SttEngine {
    fn model_name(&self) -> &str {
        match self {
            Self::Parakeet(engine) => engine.model_name(),
            #[cfg(feature = "whistle")]
            Self::Whistle(engine) => engine.model_name(),
        }
    }

    fn max_chunk_secs(&self) -> usize {
        match self {
            Self::Parakeet(engine) => engine.max_chunk_secs(),
            #[cfg(feature = "whistle")]
            Self::Whistle(engine) => engine.max_chunk_secs(),
        }
    }

    fn transcribe(&mut self, audio: &[i16], options: &Recognition) -> Result<Transcript, String> {
        match self {
            Self::Parakeet(engine) => engine.transcribe(audio, options),
            #[cfg(feature = "whistle")]
            Self::Whistle(engine) => engine.transcribe(audio, options),
        }
    }

    fn try_partial(
        &mut self,
        audio: &[i16],
        options: &Recognition,
    ) -> Result<Option<Transcript>, String> {
        match self {
            Self::Parakeet(engine) => engine.try_partial(audio, options),
            #[cfg(feature = "whistle")]
            Self::Whistle(engine) => engine.try_partial(audio, options),
        }
    }
}

#[derive(Clone)]
pub struct Models {
    root: PathBuf,
    local: bool,
}

impl Models {
    pub fn new(local: Option<PathBuf>) -> Result<Self> {
        if let Some(root) = local {
            return Ok(Self { root, local: true });
        }
        let dirs = directories::ProjectDirs::from("", "", "jimmy")
            .context("Cannot find a user model cache")?;
        Ok(Self {
            root: dirs.cache_dir().join("models"),
            local: false,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn stt(&self, choice: SttChoice) -> Result<SttEngine> {
        match choice.parakeet_variant() {
            Some(variant) => Ok(SttEngine::Parakeet(self.parakeet(variant)?)),
            None => {
                #[cfg(feature = "whistle")]
                {
                    Ok(SttEngine::Whistle(self.whistle()?))
                }
                #[cfg(not(feature = "whistle"))]
                {
                    anyhow::bail!(
                        "Whistle (Cactus) support was not compiled into this binary. Rebuild with `--features whistle` or use `--stt parakeet`."
                    )
                }
            }
        }
    }

    pub fn parakeet(&self, variant: ParakeetVariant) -> Result<Parakeet> {
        Parakeet::load(&self.ensure_parakeet(variant)?, variant)
    }

    #[cfg(feature = "whistle")]
    pub fn whistle(&self) -> Result<Whistle> {
        Whistle::load(&self.ensure_whistle()?)
    }

    pub fn phonon(&self, voice: Option<&Path>, concurrency: usize) -> Result<Phonon> {
        Phonon::load(&self.ensure_phonon()?, voice, concurrency)
    }

    pub fn pull(&self, choice: SttChoice) -> Result<()> {
        match choice.parakeet_variant() {
            Some(variant) => {
                self.ensure_parakeet(variant)?;
            }
            None => {
                #[cfg(feature = "whistle")]
                {
                    self.ensure_whistle()?;
                }
                #[cfg(not(feature = "whistle"))]
                {
                    anyhow::bail!(
                        "Whistle (Cactus) support was not compiled into this binary. Rebuild with `--features whistle` or use `--stt parakeet`."
                    )
                }
            }
        }
        self.ensure_phonon()?;
        Ok(())
    }

    fn ensure_parakeet(&self, variant: ParakeetVariant) -> Result<PathBuf> {
        let dir = self.root.join(variant.cache_subdir());
        if self.local {
            // Allow pointing --model-dir either at the cache root containing the
            // model subdir OR directly at the Parakeet directory itself.
            if self.root.join("vocab.txt").is_file() {
                return Ok(self.root.clone());
            }
            ensure!(
                dir.is_dir(),
                "Missing local {} checkpoint {}",
                variant.model_name(),
                dir.display()
            );
            return Ok(dir);
        }
        for (name, hash) in variant.files() {
            self.ensure(&dir.join(name), variant.hf_base(), hash)?;
        }
        Ok(dir)
    }

    #[cfg(feature = "whistle")]
    fn ensure_whistle(&self) -> Result<PathBuf> {
        let path = self.root.join(jimmy_whistle::MODEL);
        self.ensure(&path, WHISTLE_BASE, jimmy_whistle::SHA256)?;
        Ok(path)
    }

    /// The model that tells voices apart. It is optional, so it is fetched only
    /// when something asks for it.
    pub fn voice_match(&self) -> Result<PathBuf> {
        let path = self.root.join("voice").join(jimmy_voiceprint::MODEL);
        self.ensure(
            &path,
            jimmy_voiceprint::MODEL_BASE,
            jimmy_voiceprint::MODEL_SHA256,
        )?;
        Ok(path)
    }

    fn ensure_phonon(&self) -> Result<PathBuf> {
        let dir = self.root.join("phonon");
        if self.local {
            ensure!(
                dir.is_dir(),
                "Missing local Phonon checkpoint {}",
                dir.display()
            );
        } else {
            for (name, hash) in PHONON {
                self.ensure(&dir.join(name), PHONON_BASE, hash)?;
            }
        }
        Ok(dir)
    }

    fn ensure(&self, path: &Path, base: &str, hash: &str) -> Result<()> {
        if self.local {
            ensure!(
                path.is_file(),
                "Missing local model file {}",
                path.display()
            );
            return Ok(());
        }
        if let Ok(file) = fs::File::open(path)
            && hash_reader(file)? == hash
        {
            return Ok(());
        }
        let dir = path.parent().context("Model file has no parent")?;
        fs::create_dir_all(dir)?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .context("Invalid model filename")?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        #[cfg(feature = "bundled")]
        {
            if let Some(bytes) = bundled(name) {
                tmp.write_all(bytes)?;
            } else {
                download_file(base, name, &mut tmp)?;
            }
        }
        #[cfg(not(feature = "bundled"))]
        {
            download_file(base, name, &mut tmp)?;
        }
        tmp.flush()?;
        ensure!(
            hash_reader(fs::File::open(tmp.path())?)? == hash,
            "SHA-256 mismatch for {name}"
        );
        tmp.persist(path)?;
        Ok(())
    }
}

fn download_file(base: &str, name: &str, out: &mut impl Write) -> Result<()> {
    eprintln!("Fetching {name}...");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .timeout_recv_response(Some(std::time::Duration::from_secs(60)))
        .timeout_recv_body(Some(std::time::Duration::from_secs(1800)))
        .build()
        .into();
    let response = agent
        .get(format!("{base}/{name}?download=true"))
        .call()
        .with_context(|| format!("fetch {name}"))?;
    let total = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());
    let mut reader = response.into_body().into_reader().take(MAX_DOWNLOAD_BYTES + 1);
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded = 0u64;
    let mut last_report = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        downloaded += n as u64;
        ensure!(
            downloaded <= MAX_DOWNLOAD_BYTES,
            "Download for {name} exceeds {MAX_DOWNLOAD_BYTES} bytes"
        );
        out.write_all(&buf[..n])?;
        if downloaded.saturating_sub(last_report) >= 32 * 1024 * 1024 {
            last_report = downloaded;
            if let Some(total) = total {
                let pct = (downloaded as f64 / total as f64 * 100.0).min(100.0);
                eprintln!(
                    "  {name}: {:.1} / {:.1} MB ({pct:.0}%)",
                    downloaded as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0
                );
            } else {
                eprintln!("  {name}: {:.1} MB", downloaded as f64 / 1_048_576.0);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "bundled")]
fn bundled(name: &str) -> Option<&'static [u8]> {
    let data: &[u8] = match name {
        "whistle.cact" => include_bytes!(concat!(env!("JIMMY_BUNDLE_DIR"), "/whistle.cact")),
        "config.json" => include_bytes!(concat!(env!("JIMMY_BUNDLE_DIR"), "/phonon/config.json")),
        "tokenizer.json" => {
            include_bytes!(concat!(env!("JIMMY_BUNDLE_DIR"), "/phonon/tokenizer.json"))
        }
        "model.q8.gguf" => {
            include_bytes!(concat!(env!("JIMMY_BUNDLE_DIR"), "/phonon/model.q8.gguf"))
        }
        "default-voice.safetensors" => include_bytes!(concat!(
            env!("JIMMY_BUNDLE_DIR"),
            "/phonon/default-voice.safetensors"
        )),
        _ => return None,
    };
    Some(data)
}

fn hash_reader(mut reader: impl Read) -> Result<String> {
    let mut sha = Sha256::new();
    std::io::copy(&mut reader, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

pub fn transcribe(stt: &mut impl Stt, pcm: &[i16], options: &Recognition) -> Result<Transcript> {
    let chunk_samples = stt.max_chunk_secs().max(10) * INPUT_RATE as usize;
    let mut result = Transcript::default();
    let mut offset = 0;
    while offset < pcm.len() {
        let left = &pcm[offset..];
        let mut end = left.len().min(chunk_samples);
        if end < left.len() {
            let frame = INPUT_RATE as usize / 50;
            let earliest = end.saturating_sub(4 * INPUT_RATE as usize);
            // Prefer a quiet frame near the maximum pass size.
            if let Some((index, _)) = left[earliest..end]
                .chunks_exact(frame)
                .enumerate()
                .filter_map(|(i, pcm)| {
                    let peak = pcm.iter().map(|x| x.unsigned_abs()).max()?;
                    (peak < 350).then_some((i, peak))
                })
                .next_back()
            {
                end = earliest + (index + 1) * frame;
            }
        }
        let mut part = stt
            .transcribe(&left[..end], options)
            .map_err(anyhow::Error::msg)?;
        jimmy_core::filter_hallucination(&left[..end], &mut part);
        if !part.text.is_empty() {
            if !result.text.is_empty() {
                result.text.push(' ');
            }
            result.text.push_str(&part.text);
        }
        if result.language.is_empty() {
            result.language = part.language;
        }
        let seconds = offset as f32 / INPUT_RATE as f32;
        result.words.extend(part.words.into_iter().map(|mut word| {
            word.start += seconds;
            word.end += seconds;
            word
        }));
        offset += end;
    }
    Ok(result)
}

pub fn synthesize(tts: &mut impl Tts, text: &str, options: &Speech) -> Result<Vec<i16>> {
    let text = jimmy_core::speech_text(text);
    ensure!(!text.is_empty(), "Speech input contains no speakable text");
    let mut stream = tts.start(&text, options).map_err(anyhow::Error::msg)?;
    let mut pcm = Vec::new();
    loop {
        match stream.next_frame().map_err(anyhow::Error::msg)? {
            AudioStep::Pending => std::thread::sleep(std::time::Duration::from_millis(2)),
            AudioStep::Frame(frame) => {
                pcm.extend(frame);
                ensure!(
                    pcm.len() <= 600 * OUTPUT_RATE as usize,
                    "Speech output exceeds ten minutes"
                );
            }
            AudioStep::Done => return Ok(pcm),
        }
    }
}

pub fn at_input_rate(pcm: &[i16]) -> Vec<i16> {
    let mut resampler = Resampler::new(OUTPUT_RATE, INPUT_RATE);
    let mut out = Vec::new();
    resampler.push(pcm, &mut out);
    resampler.finish(&mut out);
    out
}
