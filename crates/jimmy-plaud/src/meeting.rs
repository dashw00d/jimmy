//! Dual-track meeting recorder, offline CPU diarized transcriber, and structured
//! Markdown/JSON meeting-notes generator ("Hey Jimmy, start meeting").
//!
//! Captures two synchronized 16 kHz mono PCM16 tracks directly to disk:
//! - `mic.wav`: the user's microphone (`You`, echo-cancelled under PipeWire AEC3)
//! - `system.wav`: incoming system/Discord/call audio (`Other` or named participant)
//! - `mixed.wav`: stereo review file (Left = You, Right = Other) generated on stop
//!
//! On stop, slices both tracks into natural speech segments, transcribes locally
//! via the already-loaded CPU Parakeet model (0 MB GPU VRAM), deduplicates any
//! non-AEC acoustic bleed across tracks, merges chronologically with `[MM:SS]`
//! timestamps and speaker labels, and generates a structured meeting summary
//! (executive summary, key points, decisions, action items, open questions) in
//! `<vault>/meetings/<meeting_id>/meeting.md`.

use crate::operator::{OperatorBackend, StreamCallbacks};
use anyhow::{Context, Result, bail, ensure};
use chrono::Local;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};

pub const MEETING_SAMPLE_RATE: u32 = 16_000;
const MEETINGS_SUBDIR: &str = "meetings";

/// Shared lightweight microphone tap hooked into `local::run`.
///
/// When no meeting is recording, [`Self::push_16k`] executes a single relaxed
/// atomic load and returns immediately with zero allocation.
#[derive(Default)]
pub struct MicTap {
    active: AtomicBool,
    sender: Mutex<Option<SyncSender<Vec<i16>>>>,
}

impl MicTap {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Installs a streaming receiver channel for an active meeting.
    pub fn attach(&self, tx: SyncSender<Vec<i16>>) {
        *self.sender.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
        self.active.store(true, Ordering::Release);
    }

    /// Detaches the active meeting channel cleanly.
    pub fn detach(&self) {
        self.active.store(false, Ordering::Release);
        *self.sender.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Pushes 16 kHz mono microphone samples when a meeting is actively recording.
    pub fn push_16k(&self, samples: &[i16]) {
        if !self.active.load(Ordering::Relaxed) || samples.is_empty() {
            return;
        }
        if let Ok(guard) = self.sender.try_lock()
            && let Some(tx) = guard.as_ref()
        {
            // Non-blocking try_send so live voice capture can never stall.
            let _ = tx.try_send(samples.to_vec());
        }
    }
}

/// Completed raw audio capture produced when a meeting stops.
#[derive(Debug, Clone)]
pub struct RecordedMeeting {
    pub id: String,
    pub dir: PathBuf,
    pub created_at: String,
    pub duration_secs: f32,
    pub other_label: String,
    pub title_hint: Option<String>,
    pub mic_wav: PathBuf,
    pub system_wav: Option<PathBuf>,
    pub mixed_wav: Option<PathBuf>,
}

enum TrackMsg {
    Mic(Vec<i16>),
    System(Vec<i16>),
    Stop,
}

/// Active dual-track streaming WAV recorder.
pub struct MeetingRecorder {
    id: String,
    dir: PathBuf,
    created_at: String,
    started_at: Instant,
    other_label: String,
    title_hint: Option<String>,
    has_loopback: bool,
    mic_tap: Arc<MicTap>,
    stop_flag: Arc<AtomicBool>,
    tx: SyncSender<TrackMsg>,
    mic_bridge: Option<thread::JoinHandle<()>>,
    loopback_thread: Option<thread::JoinHandle<()>>,
    writer_thread: Option<thread::JoinHandle<Result<(usize, usize)>>>,
}

impl MeetingRecorder {
    /// Starts streaming `mic.wav` (from `mic_tap`) and optional `system.wav`
    /// (from `loopback_pump`) straight to `<vault_root>/meetings/<id>/`.
    pub fn start<F>(
        vault_root: &Path,
        mic_tap: Arc<MicTap>,
        title_hint: Option<String>,
        other_label: Option<String>,
        loopback_pump: Option<F>,
    ) -> Result<Self>
    where
        F: FnMut(&mut [i16]) -> Result<usize> + Send + 'static,
    {
        let now = Local::now();
        let clean_other = other_label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Other")
            .to_owned();
        let slug = title_hint
            .as_deref()
            .or_else(|| (clean_other != "Other").then_some(clean_other.as_str()))
            .map(slugify)
            .filter(|s| !s.is_empty());
        let id = match slug {
            Some(s) => format!("mtg-{}-{s}", now.format("%Y%m%d-%H%M%S")),
            None => format!("mtg-{}", now.format("%Y%m%d-%H%M%S")),
        };
        let dir = vault_root.join(MEETINGS_SUBDIR).join(&id);
        fs::create_dir_all(&dir)
            .with_context(|| format!("create meeting directory {}", dir.display()))?;

        let mic_path = dir.join("mic.wav");
        let has_loopback = loopback_pump.is_some();
        let sys_path = has_loopback.then(|| dir.join("system.wav"));

        let spec = WavSpec {
            channels: 1,
            sample_rate: MEETING_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut mic_writer = WavWriter::create(&mic_path, spec)
            .with_context(|| format!("create {}", mic_path.display()))?;
        let mut sys_writer = sys_path
            .as_ref()
            .map(|p| WavWriter::create(p, spec).with_context(|| format!("create {}", p.display())))
            .transpose()?;

        let (tx, rx) = mpsc::sync_channel::<TrackMsg>(512);
        let stop_flag = Arc::new(AtomicBool::new(false));

        // Writer thread drains mic & system chunks directly to disk.
        let writer_thread = thread::Builder::new()
            .name("jimmy-meeting-writer".into())
            .spawn(move || -> Result<(usize, usize)> {
                let mut mic_samples = 0usize;
                let mut sys_samples = 0usize;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        TrackMsg::Mic(chunk) => {
                            for s in chunk {
                                mic_writer.write_sample(s)?;
                                mic_samples += 1;
                            }
                        }
                        TrackMsg::System(chunk) => {
                            if let Some(w) = sys_writer.as_mut() {
                                for s in chunk {
                                    w.write_sample(s)?;
                                    sys_samples += 1;
                                }
                            }
                        }
                        TrackMsg::Stop => break,
                    }
                }
                mic_writer.finalize()?;
                if let Some(w) = sys_writer {
                    w.finalize()?;
                }
                Ok((mic_samples, sys_samples))
            })
            .context("spawn meeting WAV writer thread")?;

        // Bridge `MicTap` -> `TrackMsg::Mic`.
        let (mic_tx, mic_rx) = mpsc::sync_channel::<Vec<i16>>(256);
        mic_tap.attach(mic_tx);
        let bridge_tx = tx.clone();
        let mic_bridge = thread::Builder::new()
            .name("jimmy-meeting-mic-tap".into())
            .spawn(move || {
                while let Ok(chunk) = mic_rx.recv() {
                    if bridge_tx.send(TrackMsg::Mic(chunk)).is_err() {
                        break;
                    }
                }
            })
            .context("spawn meeting mic bridge thread")?;

        // Optional system/Discord loopback pump thread -> `TrackMsg::System`.
        let loopback_thread = if let Some(mut pump) = loopback_pump {
            let lb_stop = stop_flag.clone();
            let lb_tx = tx.clone();
            Some(
                thread::Builder::new()
                    .name("jimmy-meeting-loopback".into())
                    .spawn(move || {
                        let mut buf = [0i16; 1_600];
                        while !lb_stop.load(Ordering::Acquire) {
                            match pump(&mut buf) {
                                Ok(0) => thread::sleep(Duration::from_millis(10)),
                                Ok(n) => {
                                    if lb_tx.try_send(TrackMsg::System(buf[..n].to_vec())).is_err()
                                    {
                                        // Channel momentarily full; continue capturing.
                                    }
                                }
                                Err(_) => {
                                    // Loopback stream broke; keep mic recording cleanly.
                                    break;
                                }
                            }
                        }
                    })
                    .context("spawn meeting loopback reader thread")?,
            )
        } else {
            None
        };

        Ok(Self {
            id,
            dir,
            created_at: now.to_rfc3339(),
            started_at: Instant::now(),
            other_label: clean_other,
            title_hint,
            has_loopback,
            mic_tap,
            stop_flag,
            tx,
            mic_bridge: Some(mic_bridge),
            loopback_thread,
            writer_thread: Some(writer_thread),
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn elapsed(&self) -> Duration {
        self.started_at.elapsed()
    }

    pub fn has_loopback(&self) -> bool {
        self.has_loopback
    }

    pub fn other_label(&self) -> &str {
        &self.other_label
    }

    /// Stops recording, finalizes `mic.wav` + `system.wav`, and builds a stereo
    /// `mixed.wav` (Left = You, Right = Other) for easy playback.
    pub fn stop(mut self) -> Result<RecordedMeeting> {
        self.stop_flag.store(true, Ordering::Release);
        self.mic_tap.detach();
        if let Some(h) = self.mic_bridge.take() {
            let _ = h.join();
        }
        if let Some(h) = self.loopback_thread.take() {
            let _ = h.join();
        }
        let _ = self.tx.send(TrackMsg::Stop);
        let (mic_samples, sys_samples) = match self.writer_thread.take() {
            Some(h) => h.join().unwrap_or(Ok((0, 0)))?,
            None => (0, 0),
        };
        let duration_secs = mic_samples.max(sys_samples) as f32 / MEETING_SAMPLE_RATE as f32;
        let mic_wav = self.dir.join("mic.wav");
        let system_wav = (self.has_loopback && sys_samples > 0).then(|| self.dir.join("system.wav"));
        let mixed_wav = if let Some(ref sys) = system_wav {
            let out_path = self.dir.join("mixed.wav");
            if write_stereo_mix(&mic_wav, sys, &out_path).is_ok() {
                Some(out_path)
            } else {
                None
            }
        } else {
            None
        };
        Ok(RecordedMeeting {
            id: self.id.clone(),
            dir: self.dir.clone(),
            created_at: self.created_at.clone(),
            duration_secs,
            other_label: self.other_label.clone(),
            title_hint: self.title_hint.clone(),
            mic_wav,
            system_wav,
            mixed_wav,
        })
    }
}

impl Drop for MeetingRecorder {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        self.mic_tap.detach();
        let _ = self.tx.try_send(TrackMsg::Stop);
    }
}

fn write_stereo_mix(mic_wav: &Path, sys_wav: &Path, out_path: &Path) -> Result<()> {
    let mic = read_mono_pcm16(mic_wav)?;
    let sys = read_mono_pcm16(sys_wav)?;
    let len = mic.len().max(sys.len());
    let spec = WavSpec {
        channels: 2,
        sample_rate: MEETING_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(out_path, spec)?;
    for i in 0..len {
        let l = mic.get(i).copied().unwrap_or(0);
        let r = sys.get(i).copied().unwrap_or(0);
        writer.write_sample(l)?;
        writer.write_sample(r)?;
    }
    writer.finalize()?;
    Ok(())
}

pub fn read_mono_pcm16(path: &Path) -> Result<Vec<i16>> {
    let mut reader =
        WavReader::open(path).with_context(|| format!("open WAV {}", path.display()))?;
    let spec = reader.spec();
    ensure!(
        spec.sample_format == SampleFormat::Int && spec.bits_per_sample == 16,
        "expected 16-bit PCM WAV at {}",
        path.display()
    );
    let ch = usize::from(spec.channels).max(1);
    let raw: Vec<i16> = reader
        .samples::<i16>()
        .collect::<std::result::Result<_, _>>()?;
    if ch == 1 {
        return Ok(raw);
    }
    let mut mono = Vec::with_capacity(raw.len() / ch);
    for frame in raw.chunks_exact(ch) {
        let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
        mono.push((sum / ch as i32) as i16);
    }
    Ok(mono)
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioSegment {
    pub start_sample: usize,
    pub end_sample: usize,
    pub rms: f32,
}

impl AudioSegment {
    pub fn start_secs(&self, rate: u32) -> f32 {
        self.start_sample as f32 / rate as f32
    }

    pub fn end_secs(&self, rate: u32) -> f32 {
        self.end_sample as f32 / rate as f32
    }
}

/// Adaptive speech segmenter for long mono 16 kHz tracks (both microphone and
/// clean digital system loopback).
///
/// - Computes a robust low-percentile noise floor so quiet rooms and digital
///   zero-floor loopback streams both segment cleanly.
/// - Pads segments by 180 ms lead/tail, bridges short pauses (< 700 ms), drops
///   sub-240 ms transients, and splits continuous speech > 22 s at the quietest
///   dip so CPU Parakeet stays fast and accurate.
pub fn segment_speech_track(pcm: &[i16], rate: u32) -> Vec<AudioSegment> {
    let frame_len = (rate as usize / 50).max(1); // 20 ms frames
    let num_frames = pcm.len() / frame_len;
    if num_frames == 0 {
        return Vec::new();
    }

    let mut frame_rms = Vec::with_capacity(num_frames);
    for f in 0..num_frames {
        let slice = &pcm[f * frame_len..(f + 1) * frame_len];
        let sq: f64 = slice.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        frame_rms.push((sq / slice.len() as f64).sqrt() as f32);
    }

    // 5th-percentile RMS approximates ambient noise floor (0.0 for digital loopback),
    // capped at 500.0 so tracks with >95% continuous speech never blind the VAD.
    let mut sorted = frame_rms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let floor = sorted[(sorted.len() / 20).min(sorted.len() - 1)].min(500.0);
    let threshold = (floor * 2.4).max(floor + 90.0).max(130.0);

    // Hysteresis VAD pass.
    let mut raw_ranges: Vec<(usize, usize)> = Vec::new();
    let mut in_speech = false;
    let mut start_f = 0usize;
    let mut quiet_run = 0usize;
    let bridge_frames = 35usize; // 700 ms pause bridging
    let pad_frames = 9usize; // 180 ms pre/post padding
    let min_speech_frames = 12usize; // 240 ms minimum

    for (i, &rms) in frame_rms.iter().enumerate() {
        let active = if in_speech {
            rms >= threshold * 0.65
        } else {
            rms >= threshold
        };
        if active {
            if !in_speech {
                in_speech = true;
                start_f = i;
            }
            quiet_run = 0;
        } else if in_speech {
            quiet_run += 1;
            if quiet_run >= bridge_frames {
                let end_f = i.saturating_sub(quiet_run - 1);
                if end_f.saturating_sub(start_f) >= min_speech_frames {
                    raw_ranges.push((
                        start_f.saturating_sub(pad_frames),
                        (end_f + pad_frames).min(num_frames),
                    ));
                }
                in_speech = false;
                quiet_run = 0;
            }
        }
    }
    if in_speech {
        let end_f = num_frames.saturating_sub(quiet_run);
        if end_f.saturating_sub(start_f) >= min_speech_frames {
            raw_ranges.push((
                start_f.saturating_sub(pad_frames),
                (end_f + pad_frames).min(num_frames),
            ));
        }
    }

    // Merge any overlapping padded ranges.
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in raw_ranges {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }

    // Split any segment exceeding 22 s at the quietest energy dip in [12s..22s].
    let max_frames = 22 * 50;
    let min_split = 12 * 50;
    let mut final_ranges: Vec<(usize, usize)> = Vec::new();
    for (mut s, e) in merged {
        while e - s > max_frames {
            let search_lo = s + min_split;
            let search_hi = (s + max_frames).min(e);
            let split_at = (search_lo..search_hi)
                .min_by(|&a, &b| frame_rms[a].total_cmp(&frame_rms[b]))
                .unwrap_or(search_hi);
            final_ranges.push((s, split_at));
            s = split_at;
        }
        if e > s {
            final_ranges.push((s, e));
        }
    }

    final_ranges
        .into_iter()
        .map(|(s, e)| {
            let avg_rms = frame_rms[s..e].iter().sum::<f32>() / (e - s).max(1) as f32;
            AudioSegment {
                start_sample: s * frame_len,
                end_sample: (e * frame_len).min(pcm.len()),
                rms: avg_rms,
            }
        })
        .collect()
}

/// One diarized turn inside a transcribed meeting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeetingTurn {
    pub start_secs: f32,
    pub end_secs: f32,
    pub speaker: String,
    pub text: String,
    #[serde(default, skip_serializing)]
    pub rms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MeetingActionItem {
    #[serde(default)]
    pub owner: String,
    pub task: String,
    #[serde(default)]
    pub due: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MeetingSummary {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub participants: Vec<String>,
    #[serde(default)]
    pub executive_summary: String,
    #[serde(default)]
    pub key_points: Vec<String>,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub action_items: Vec<MeetingActionItem>,
    #[serde(default)]
    pub open_questions: Vec<String>,
    #[serde(default)]
    pub spoken_summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingRecord {
    pub id: String,
    pub created_at: String,
    pub duration_secs: f32,
    pub has_system_audio: bool,
    pub title: String,
    pub participants: Vec<String>,
    pub summary: MeetingSummary,
    pub transcript: Vec<MeetingTurn>,
    pub markdown_path: PathBuf,
    pub mic_wav: String,
    pub system_wav: Option<String>,
    pub mixed_wav: Option<String>,
}

/// Transcribes `mic.wav` (`"You"`) and optional `system.wav` (`other_label`),
/// removes any cross-track speaker bleed, merges adjacent same-speaker turns,
/// and returns a chronologically sorted diarized transcript.
pub fn transcribe_meeting_tracks<F>(
    recorded: &RecordedMeeting,
    mut transcribe_chunk: F,
) -> Result<Vec<MeetingTurn>>
where
    F: FnMut(&[i16]) -> Result<String>,
{
    let mic_pcm = read_mono_pcm16(&recorded.mic_wav)?;
    let mic_segs = segment_speech_track(&mic_pcm, MEETING_SAMPLE_RATE);

    let mut mic_turns = Vec::new();
    for seg in mic_segs {
        let text = transcribe_chunk(&mic_pcm[seg.start_sample..seg.end_sample])?;
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            mic_turns.push(MeetingTurn {
                start_secs: seg.start_secs(MEETING_SAMPLE_RATE),
                end_secs: seg.end_secs(MEETING_SAMPLE_RATE),
                speaker: "You".into(),
                text: trimmed.to_owned(),
                rms: seg.rms,
            });
        }
    }

    let mut sys_turns = Vec::new();
    if let Some(sys_path) = &recorded.system_wav {
        let sys_pcm = read_mono_pcm16(sys_path)?;
        let sys_segs = segment_speech_track(&sys_pcm, MEETING_SAMPLE_RATE);
        for seg in sys_segs {
            let text = transcribe_chunk(&sys_pcm[seg.start_sample..seg.end_sample])?;
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                sys_turns.push(MeetingTurn {
                    start_secs: seg.start_secs(MEETING_SAMPLE_RATE),
                    end_secs: seg.end_secs(MEETING_SAMPLE_RATE),
                    speaker: recorded.other_label.clone(),
                    text: trimmed.to_owned(),
                    rms: seg.rms,
                });
            }
        }
    }

    Ok(merge_and_dedup_turns(mic_turns, sys_turns))
}

/// Drops acoustic bleed where a mic turn closely overlaps a system-audio turn
/// with >= 75% word overlap (e.g. speakers without AEC), merges consecutive
/// same-speaker turns within 1.5 s, and sorts chronologically.
pub fn merge_and_dedup_turns(
    mic_turns: Vec<MeetingTurn>,
    sys_turns: Vec<MeetingTurn>,
) -> Vec<MeetingTurn> {
    let filtered_mic: Vec<MeetingTurn> = mic_turns
        .into_iter()
        .filter(|m| {
            let m_words = normalized_word_set(&m.text);
            if m_words.is_empty() {
                return false;
            }
            let is_bleed = sys_turns.iter().any(|s| {
                let overlaps =
                    m.start_secs <= s.end_secs + 0.6 && s.start_secs <= m.end_secs + 0.6;
                if !overlaps {
                    return false;
                }
                let s_words = normalized_word_set(&s.text);
                let shared = m_words.intersection(&s_words).count();
                let overlap_ratio = shared as f32 / m_words.len() as f32;
                overlap_ratio >= 0.75 && m.rms <= s.rms * 1.15
            });
            !is_bleed
        })
        .collect();

    let mut all = filtered_mic;
    all.extend(sys_turns);
    all.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));

    let mut merged: Vec<MeetingTurn> = Vec::with_capacity(all.len());
    for turn in all {
        if let Some(prev) = merged.last_mut()
            && prev.speaker == turn.speaker
            && turn.start_secs - prev.end_secs <= 1.5
        {
            prev.text.push(' ');
            prev.text.push_str(&turn.text);
            prev.end_secs = prev.end_secs.max(turn.end_secs);
            continue;
        }
        merged.push(turn);
    }
    merged
}

fn normalized_word_set(text: &str) -> HashSet<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

pub fn format_timestamp(secs: f32) -> String {
    let total = secs.max(0.0).floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

pub fn format_transcript_plain(turns: &[MeetingTurn]) -> String {
    let mut out = String::new();
    for t in turns {
        out.push_str(&format!(
            "[{}] {}: {}\n",
            format_timestamp(t.start_secs),
            t.speaker,
            t.text
        ));
    }
    out
}

pub const MEETING_SUMMARIZER_INSTRUCTIONS: &str = "\
You are Jimmy's Meeting Notes Analyst.
You receive a timestamped, speaker-labeled meeting transcript (`You` = the user's mic, `Other` or a named person = incoming call/Discord audio).
Produce ONE valid JSON object (no markdown fences, no commentary outside JSON):
{
  \"title\": \"Short descriptive meeting title (4-8 words)\",
  \"participants\": [\"You\", \"Detected name or Other speaker\"],
  \"executive_summary\": \"2 to 4 crisp sentences capturing the core purpose and outcome of the meeting.\",
  \"key_points\": [\"Concise takeaway 1\", \"Concise takeaway 2\"],
  \"decisions\": [\"Concrete decision agreed upon (empty array if none)\"],
  \"action_items\": [
    {\"owner\": \"You or Name\", \"task\": \"Clear next step\", \"due\": null}
  ],
  \"open_questions\": [\"Unresolved question or follow-up (empty array if none)\"],
  \"spoken_summary\": \"1 to 2 natural plain-English spoken sentences (under 40 words) summarizing the meeting and top action item so Jimmy can announce it aloud.\"
}
If participant names are mentioned naturally in conversation (e.g. 'Hey Alex', 'Thanks Sarah'), use their real name in `participants` and `action_items`. Never fabricate facts not present in the transcript.";

/// Summarizes a diarized meeting transcript using an `OperatorBackend`.
/// Falls back cleanly to a basic metadata summary if the transcript is empty
/// or the LLM backend returns non-JSON text.
pub fn summarize_meeting_transcript<B: OperatorBackend + ?Sized>(
    recorded: &RecordedMeeting,
    turns: &[MeetingTurn],
    backend: Option<&mut B>,
    cancel: &AtomicBool,
) -> MeetingSummary {
    let default_title = recorded
        .title_hint
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            if recorded.other_label != "Other" {
                format!("Meeting with {}", recorded.other_label)
            } else {
                format!("Meeting {}", Local::now().format("%b %d %I:%M %p"))
            }
        });

    if turns.is_empty() {
        return MeetingSummary {
            title: default_title.clone(),
            participants: vec!["You".into(), recorded.other_label.clone()],
            executive_summary: "No speech was detected in this recording.".into(),
            spoken_summary: format!(
                "Stopped recording {default_title}, but no speech was detected."
            ),
            ..MeetingSummary::default()
        };
    }

    let plain = format_transcript_plain(turns);
    let truncated: String = plain.chars().take(48_000).collect();

    if let Some(backend) = backend {
        let prompt = format!(
            "[Meeting Recording Summary Request · duration={} · title_hint={} · other_track_label={}]\n\nDIARIZED TRANSCRIPT:\n{}\n\nReturn ONE valid JSON object following the schema.",
            format_timestamp(recorded.duration_secs),
            default_title,
            recorded.other_label,
            truncated
        );
        let mut on_delta = |_: &str| {};
        let mut on_tool = |_: &str| {};
        if let Ok(turn) = backend.run_turn(
            &prompt,
            cancel,
            StreamCallbacks {
                on_delta: &mut on_delta,
                on_tool: &mut on_tool,
            },
        ) {
            let mut parsed = parse_meeting_summary(&turn.response, &default_title);
            if parsed.title.trim().is_empty() {
                parsed.title = default_title;
            }
            if parsed.participants.is_empty() {
                parsed.participants = vec!["You".into(), recorded.other_label.clone()];
            }
            if parsed.spoken_summary.trim().is_empty() {
                parsed.spoken_summary = format!(
                    "Meeting notes saved for {}. {}",
                    parsed.title,
                    parsed
                        .executive_summary
                        .split('.')
                        .next()
                        .unwrap_or("Full transcript is in your vault")
                );
            }
            return parsed;
        }
    }

    MeetingSummary {
        title: default_title.clone(),
        participants: vec!["You".into(), recorded.other_label.clone()],
        executive_summary: format!(
            "Transcribed {} turns over {}. Full diarized transcript saved below.",
            turns.len(),
            format_timestamp(recorded.duration_secs)
        ),
        spoken_summary: format!(
            "Saved the {} transcript for {default_title} with {} spoken turns to your notes vault.",
            format_timestamp(recorded.duration_secs),
            turns.len()
        ),
        ..MeetingSummary::default()
    }
}

pub fn parse_meeting_summary(raw: &str, fallback_title: &str) -> MeetingSummary {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
        .map(str::trim_start)
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(trimmed);
    if let (Some(start), Some(end)) = (stripped.find('{'), stripped.rfind('}'))
        && end > start
        && let Ok(parsed) = serde_json::from_str::<MeetingSummary>(&stripped[start..=end])
    {
        return parsed;
    }
    MeetingSummary {
        title: fallback_title.to_owned(),
        executive_summary: trimmed.to_owned(),
        spoken_summary: trimmed
            .split('.')
            .take(2)
            .collect::<Vec<_>>()
            .join(".")
            .trim()
            .to_owned(),
        ..MeetingSummary::default()
    }
}

/// Saves `meeting.json` and formatted `meeting.md` into `recorded.dir`.
pub fn save_meeting_record(
    recorded: &RecordedMeeting,
    turns: Vec<MeetingTurn>,
    summary: MeetingSummary,
) -> Result<MeetingRecord> {
    let md_path = recorded.dir.join("meeting.md");
    let json_path = recorded.dir.join("meeting.json");
    let record = MeetingRecord {
        id: recorded.id.clone(),
        created_at: recorded.created_at.clone(),
        duration_secs: recorded.duration_secs,
        has_system_audio: recorded.system_wav.is_some(),
        title: summary.title.clone(),
        participants: summary.participants.clone(),
        summary,
        transcript: turns,
        markdown_path: md_path.clone(),
        mic_wav: "mic.wav".into(),
        system_wav: recorded.system_wav.as_ref().map(|_| "system.wav".into()),
        mixed_wav: recorded.mixed_wav.as_ref().map(|_| "mixed.wav".into()),
    };

    let md = render_meeting_markdown(&record);
    write_atomic(&md_path, md.as_bytes())?;
    let json_bytes = serde_json::to_vec_pretty(&record)?;
    write_atomic(&json_path, &json_bytes)?;
    Ok(record)
}

pub fn render_meeting_markdown(record: &MeetingRecord) -> String {
    let mut out = String::new();
    out.push_str(&format!("# {}\n\n", record.title));
    out.push_str(&format!("- **ID:** `{}`\n", record.id));
    out.push_str(&format!("- **Recorded:** {}\n", record.created_at));
    out.push_str(&format!(
        "- **Duration:** {}\n",
        format_timestamp(record.duration_secs)
    ));
    if !record.participants.is_empty() {
        out.push_str(&format!(
            "- **Participants:** {}\n",
            record.participants.join(", ")
        ));
    }
    let audio_mode = if record.has_system_audio {
        "Dual-track (Microphone + System/Discord Loopback)"
    } else {
        "Microphone only"
    };
    out.push_str(&format!("- **Audio:** {audio_mode}\n\n"));

    if !record.summary.executive_summary.trim().is_empty() {
        out.push_str("## Executive Summary\n\n");
        out.push_str(record.summary.executive_summary.trim());
        out.push_str("\n\n");
    }
    if !record.summary.key_points.is_empty() {
        out.push_str("## Key Takeaways\n\n");
        for pt in &record.summary.key_points {
            out.push_str(&format!("- {}\n", pt.trim()));
        }
        out.push('\n');
    }
    if !record.summary.decisions.is_empty() {
        out.push_str("## Decisions\n\n");
        for dec in &record.summary.decisions {
            out.push_str(&format!("- {}\n", dec.trim()));
        }
        out.push('\n');
    }
    if !record.summary.action_items.is_empty() {
        out.push_str("## Action Items\n\n");
        for item in &record.summary.action_items {
            let owner = if item.owner.trim().is_empty() {
                String::new()
            } else {
                format!("**{}:** ", item.owner.trim())
            };
            let due = item
                .due
                .as_deref()
                .filter(|d| !d.trim().is_empty())
                .map(|d| format!(" _(due: {})_", d.trim()))
                .unwrap_or_default();
            out.push_str(&format!("- [ ] {owner}{}{due}\n", item.task.trim()));
        }
        out.push('\n');
    }
    if !record.summary.open_questions.is_empty() {
        out.push_str("## Open Questions\n\n");
        for q in &record.summary.open_questions {
            out.push_str(&format!("- {}\n", q.trim()));
        }
        out.push('\n');
    }

    out.push_str("## Diarized Transcript\n\n");
    if record.transcript.is_empty() {
        out.push_str("_(No speech detected)_\n");
    } else {
        for turn in &record.transcript {
            out.push_str(&format!(
                "- **`[{}]` {}:** {}\n",
                format_timestamp(turn.start_secs),
                turn.speaker,
                turn.text
            ));
        }
    }
    out
}

/// Read-only helper for listing and viewing saved meetings (`jimmy notes meetings`).
#[derive(Clone, Debug)]
pub struct MeetingVault {
    dir: PathBuf,
}

impl MeetingVault {
    pub fn for_vault(vault_root: &Path) -> Self {
        Self {
            dir: vault_root.join(MEETINGS_SUBDIR),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn list(&self, limit: usize) -> Result<Vec<MeetingRecord>> {
        let mut records = Vec::new();
        if !self.dir.is_dir() {
            return Ok(records);
        }
        for entry in fs::read_dir(&self.dir)? {
            let path = entry?.path().join("meeting.json");
            if path.is_file()
                && let Ok(bytes) = fs::read(&path)
                && let Ok(rec) = serde_json::from_slice::<MeetingRecord>(&bytes)
            {
                records.push(rec);
            }
        }
        records.sort_by(|a, b| b.id.cmp(&a.id));
        if limit > 0 && records.len() > limit {
            records.truncate(limit);
        }
        Ok(records)
    }

    pub fn get(&self, id_or_prefix: &str) -> Result<MeetingRecord> {
        let query = id_or_prefix.trim();
        let all = self.list(0)?;
        if query.is_empty()
            || query.eq_ignore_ascii_case("last")
            || query.eq_ignore_ascii_case("latest")
        {
            return all
                .into_iter()
                .next()
                .context("No recorded meetings found yet");
        }
        if let Some(exact) = all.iter().find(|r| r.id == query) {
            return Ok(exact.clone());
        }
        let matches: Vec<_> = all
            .into_iter()
            .filter(|r| r.id.starts_with(query) || r.id.contains(query))
            .collect();
        match matches.len() {
            0 => bail!("No meeting found matching '{query}'"),
            1 => Ok(matches.into_iter().next().unwrap()),
            n => bail!("'{query}' matches {n} meetings; provide a more specific ID"),
        }
    }
}

fn slugify(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 28 {
            break;
        }
    }
    out.trim_end_matches('-').to_owned()
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("path has no parent")?;
    fs::create_dir_all(parent)?;
    let tmp = path.with_extension("tmp");
    {
        let mut f = BufWriter::new(File::create(&tmp)?);
        f.write_all(bytes)?;
        f.flush()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn tone(ms: usize, amp: f32) -> Vec<i16> {
        let n = (MEETING_SAMPLE_RATE as usize * ms) / 1000;
        (0..n)
            .map(|i| {
                let t = i as f32 / MEETING_SAMPLE_RATE as f32;
                (amp * (TAU * 320.0 * t).sin()) as i16
            })
            .collect()
    }

    fn silence(ms: usize) -> Vec<i16> {
        vec![0i16; (MEETING_SAMPLE_RATE as usize * ms) / 1000]
    }

    #[test]
    fn segments_speech_and_splits_long_monologues() {
        let mut pcm = Vec::new();
        pcm.extend(silence(1_000));
        pcm.extend(tone(1_200, 3_000.0));
        pcm.extend(silence(1_500));
        // 26-second continuous speech must be split cleanly below 22s chunks.
        pcm.extend(tone(14_000, 3_200.0));
        pcm.extend(tone(400, 400.0)); // dip
        pcm.extend(tone(12_000, 3_200.0));
        pcm.extend(silence(1_000));

        let segs = segment_speech_track(&pcm, MEETING_SAMPLE_RATE);
        assert!(
            segs.len() >= 3,
            "expected first utterance + split long monologue, got {} segs",
            segs.len()
        );
        for seg in &segs {
            let dur = seg.end_secs(MEETING_SAMPLE_RATE) - seg.start_secs(MEETING_SAMPLE_RATE);
            assert!(dur <= 23.0, "segment too long for Parakeet chunking: {dur:.1}s");
        }
    }

    #[test]
    fn merges_dual_tracks_chronologically_and_deduplicates_speaker_bleed() {
        let mic = vec![
            MeetingTurn {
                start_secs: 1.0,
                end_secs: 3.0,
                speaker: "You".into(),
                text: "Hey Alex, ready to review the launch?".into(),
                rms: 2400.0,
            },
            // Bleed echo picked up by mic while Alex speaks loudly over speakers!
            MeetingTurn {
                start_secs: 4.1,
                end_secs: 6.5,
                speaker: "You".into(),
                text: "Yes let's ship the Windows installer on Friday".into(),
                rms: 900.0,
            },
            MeetingTurn {
                start_secs: 8.0,
                end_secs: 9.5,
                speaker: "You".into(),
                text: "Awesome.".into(),
                rms: 2300.0,
            },
            MeetingTurn {
                start_secs: 10.2,
                end_secs: 12.0,
                speaker: "You".into(),
                text: "I'll update the release notes tonight.".into(),
                rms: 2300.0,
            },
        ];
        let sys = vec![MeetingTurn {
            start_secs: 4.0,
            end_secs: 6.6,
            speaker: "Alex".into(),
            text: "Yes, let's ship the Windows installer on Friday.".into(),
            rms: 2600.0,
        }];

        let merged = merge_and_dedup_turns(mic, sys);
        assert_eq!(merged.len(), 3, "bleed dropped + adjacent You turns merged: {merged:?}");
        assert_eq!(merged[0].speaker, "You");
        assert_eq!(merged[1].speaker, "Alex");
        assert_eq!(merged[2].speaker, "You");
        assert!(merged[2].text.contains("Awesome.") && merged[2].text.contains("release notes"));
    }

    #[test]
    fn dual_track_recording_persists_wavs_markdown_and_json() {
        let dir = tempfile::tempdir().unwrap();
        let tap = MicTap::new();

        // Scripted loopback delivers 500 ms speech + 500 ms silence across arbitrary buffer reads.
        let mut lb_audio = tone(500, 2_500.0);
        lb_audio.extend(silence(500));
        let mut lb_pos = 0usize;
        let recorder = MeetingRecorder::start(
            dir.path(),
            tap.clone(),
            Some("Discord Sync".into()),
            Some("Alex".into()),
            Some(move |buf: &mut [i16]| {
                if lb_pos >= lb_audio.len() {
                    return Ok(0);
                }
                let n = (lb_audio.len() - lb_pos).min(buf.len());
                buf[..n].copy_from_slice(&lb_audio[lb_pos..lb_pos + n]);
                lb_pos += n;
                Ok(n)
            }),
        )
        .unwrap();

        tap.push_16k(&tone(500, 2_200.0));
        tap.push_16k(&silence(400));
        thread::sleep(Duration::from_millis(80));
        let recorded = recorder.stop().unwrap();

        assert!(recorded.mic_wav.is_file());
        assert!(recorded.system_wav.as_ref().is_some_and(|p| p.is_file()));
        assert!(recorded.mixed_wav.as_ref().is_some_and(|p| p.is_file()));

        let mut call_idx = 0usize;
        let turns = transcribe_meeting_tracks(&recorded, |_| {
            call_idx += 1;
            Ok(if call_idx == 1 {
                "Let's finalize the build today.".into()
            } else {
                "Sounds good, I'll test Windows tonight.".into()
            })
        })
        .unwrap();
        assert_eq!(turns.len(), 2);

        let summary = parse_meeting_summary(
            r#"```json
{"title":"Discord Release Sync","participants":["You","Alex"],"executive_summary":"Agreed to finalize the build today and test Windows tonight.","key_points":["Finalize build"],"decisions":["Ship after Windows test"],"action_items":[{"owner":"Alex","task":"Test Windows build","due":"tonight"}],"open_questions":[],"spoken_summary":"Saved notes for Discord Release Sync. Alex will test the Windows build tonight."}
```"#,
            "Fallback",
        );
        let saved = save_meeting_record(&recorded, turns, summary).unwrap();
        assert!(saved.markdown_path.is_file());
        let md = fs::read_to_string(&saved.markdown_path).unwrap();
        assert!(md.contains("# Discord Release Sync"));
        assert!(md.contains("**Alex:** Test Windows build _(due: tonight)_"));
        assert!(md.contains("**`[00:00]` You:**"));

        let mv = MeetingVault::for_vault(dir.path());
        assert_eq!(mv.list(10).unwrap().len(), 1);
        assert_eq!(mv.get("last").unwrap().id, saved.id);
    }
}
