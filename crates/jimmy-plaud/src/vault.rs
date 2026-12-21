//! Persistent local Plaud vault storing audio WAVs, JSON metadata, and Markdown notes.
use anyhow::{Context, Result, bail, ensure};
use chrono::Local;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const INPUT_RATE: u32 = 16_000;
static NOTE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoteStatus {
    Pending,
    Sent,
    Inbox,
    Ambiguous,
    Cancelled,
    Error,
}

impl NoteStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Sent => "sent",
            Self::Inbox => "inbox",
            Self::Ambiguous => "ambiguous",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutedTarget {
    pub session_number: u32,
    pub session_title: String,
    pub project: String,
    pub confidence: f32,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateTarget {
    pub session_number: u32,
    pub label: String,
    #[serde(default)]
    pub project: String,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteRecord {
    pub id: String,
    pub created_at: String,
    pub duration_secs: f32,
    pub audio_file: Option<String>,
    pub raw_transcript: String,
    pub title: Option<String>,
    pub summary: Option<String>,
    pub cleaned_message: Option<String>,
    pub status: NoteStatus,
    pub routed_session: Option<RoutedTarget>,
    #[serde(default)]
    pub candidates: Vec<CandidateTarget>,
    #[serde(default)]
    pub actions: Vec<String>,
    #[serde(default)]
    pub reply: Option<String>,
    pub error: Option<String>,
}

impl NoteRecord {
    pub fn display_title(&self) -> &str {
        self.title
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.raw_transcript)
    }
}

#[derive(Clone, Debug)]
pub struct Vault {
    root: PathBuf,
}

impl Vault {
    pub fn default_dir() -> Result<PathBuf> {
        let dirs = directories::ProjectDirs::from("", "", "jimmy")
            .context("Cannot determine local data directory for Jimmy notes")?;
        Ok(dirs.data_dir().join("notes"))
    }

    pub fn open(root: PathBuf) -> Result<Self> {
        fs::create_dir_all(&root)
            .with_context(|| format!("create Plaud vault directory {}", root.display()))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn save_new(&self, pcm: Option<&[i16]>, transcript: &str) -> Result<NoteRecord> {
        let now = Local::now();
        let seq = NOTE_SEQ.fetch_add(1, Ordering::Relaxed) % 10_000;
        let pid = std::process::id() % 10_000;
        let id = format!("{}-{pid:04}-{seq:04}", now.format("%Y%m%d-%H%M%S"));
        let duration_secs = pcm.map_or(0.0, |samples| samples.len() as f32 / INPUT_RATE as f32);
        let audio_file = if let Some(samples) = pcm
            && !samples.is_empty()
        {
            let filename = format!("{id}.wav");
            write_pcm16_wav(&self.root.join(&filename), samples, INPUT_RATE)?;
            Some(filename)
        } else {
            None
        };
        let note = NoteRecord {
            id,
            created_at: now.to_rfc3339(),
            duration_secs,
            audio_file,
            raw_transcript: transcript.trim().to_owned(),
            title: None,
            summary: None,
            cleaned_message: None,
            status: NoteStatus::Pending,
            routed_session: None,
            candidates: Vec::new(),
            actions: Vec::new(),
            reply: None,
            error: None,
        };
        self.update(&note)?;
        Ok(note)
    }

    pub fn update(&self, note: &NoteRecord) -> Result<()> {
        let json_path = self.root.join(format!("{}.json", note.id));
        let md_path = self.root.join(format!("{}.md", note.id));
        let json_bytes = serde_json::to_vec_pretty(note)?;
        write_atomic(&json_path, &json_bytes)?;
        let md = render_markdown(note);
        write_atomic(&md_path, md.as_bytes())?;
        Ok(())
    }

    pub fn list(&self, filter: Option<NoteStatus>, limit: usize) -> Result<Vec<NoteRecord>> {
        let mut notes = self.load_all()?;
        if let Some(status) = filter {
            notes.retain(|n| n.status == status);
        }
        if limit > 0 && notes.len() > limit {
            notes.truncate(limit);
        }
        Ok(notes)
    }

    pub fn get(&self, id_or_prefix: &str) -> Result<NoteRecord> {
        let query = id_or_prefix.trim();
        ensure!(!query.is_empty(), "Note ID cannot be empty");
        let all = self.load_all()?;
        if query.eq_ignore_ascii_case("last") || query.eq_ignore_ascii_case("latest") {
            return all
                .into_iter()
                .next()
                .context("No notes saved in the vault yet");
        }
        if let Some(exact) = all.iter().find(|n| n.id == query) {
            return Ok(exact.clone());
        }
        let matches: Vec<_> = all
            .into_iter()
            .filter(|n| n.id.starts_with(query))
            .collect();
        match matches.len() {
            0 => bail!("No note found matching '{query}'"),
            1 => Ok(matches.into_iter().next().unwrap()),
            n => bail!("'{query}' matches {n} notes; provide a longer prefix"),
        }
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<NoteRecord>> {
        let needle = query.trim().to_ascii_lowercase();
        ensure!(!needle.is_empty(), "Search query cannot be empty");
        let mut results: Vec<_> = self
            .load_all()?
            .into_iter()
            .filter(|n| {
                n.raw_transcript.to_ascii_lowercase().contains(&needle)
                    || n.title
                        .as_deref()
                        .is_some_and(|t| t.to_ascii_lowercase().contains(&needle))
                    || n.summary
                        .as_deref()
                        .is_some_and(|s| s.to_ascii_lowercase().contains(&needle))
                    || n.routed_session.as_ref().is_some_and(|r| {
                        r.session_title.to_ascii_lowercase().contains(&needle)
                            || r.project.to_ascii_lowercase().contains(&needle)
                    })
            })
            .collect();
        if limit > 0 && results.len() > limit {
            results.truncate(limit);
        }
        Ok(results)
    }

    pub fn recent_context(&self, limit: usize) -> Vec<NoteRecord> {
        self.list(None, limit).unwrap_or_default()
    }

    fn load_all(&self) -> Result<Vec<NoteRecord>> {
        let mut notes = Vec::new();
        if !self.root.is_dir() {
            return Ok(notes);
        }
        for entry in fs::read_dir(&self.root)? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "json") {
                match fs::read(&path)
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<NoteRecord>(&bytes).ok())
                {
                    Some(note) => notes.push(note),
                    None => continue,
                }
            }
        }
        notes.sort_by(|a, b| b.id.cmp(&a.id));
        Ok(notes)
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("path has no parent directory")?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    tmp.persist(path)?;
    Ok(())
}

fn write_pcm16_wav(path: &Path, pcm: &[i16], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &sample in pcm {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(())
}

fn render_markdown(note: &NoteRecord) -> String {
    let mut out = String::new();
    out.push_str("---\n");
    out.push_str(&format!("id: {}\n", note.id));
    out.push_str(&format!("created_at: {}\n", note.created_at));
    out.push_str(&format!("status: {}\n", note.status.as_str()));
    out.push_str(&format!("duration_secs: {:.2}\n", note.duration_secs));
    if let Some(audio) = &note.audio_file {
        out.push_str(&format!("audio: {audio}\n"));
    }
    if let Some(target) = &note.routed_session {
        out.push_str(&format!("plexa_session: {}\n", target.session_number));
        out.push_str(&format!("project: {:?}\n", target.project));
        out.push_str(&format!("session_title: {:?}\n", target.session_title));
        out.push_str(&format!("confidence: {:.2}\n", target.confidence));
    }
    out.push_str("---\n\n");
    out.push_str(&format!("# {}\n\n", note.display_title()));
    if let Some(summary) = &note.summary {
        out.push_str("## Summary\n\n");
        out.push_str(summary.trim());
        out.push_str("\n\n");
    }
    if let Some(target) = &note.routed_session {
        out.push_str(&format!(
            "**Routed to:** Plexa session #{} — {} (`{}`)\n\n",
            target.session_number, target.session_title, target.project
        ));
    }
    if let Some(cleaned) = &note.cleaned_message {
        out.push_str("## Message\n\n");
        out.push_str(cleaned.trim());
        out.push_str("\n\n");
    }
    out.push_str("## Raw Transcript\n\n");
    out.push_str(note.raw_transcript.trim());
    out.push('\n');
    if !note.actions.is_empty() {
        out.push_str("\n## Actions\n\n");
        for action in &note.actions {
            out.push_str(&format!("- `{action}`\n"));
        }
    }
    if let Some(reply) = &note.reply {
        out.push_str("\n## Jimmy Reply\n\n");
        out.push_str(reply.trim());
        out.push('\n');
    }
    if !note.candidates.is_empty() {
        out.push_str("\n## Candidates\n\n");
        for cand in &note.candidates {
            out.push_str(&format!(
                "- #{} {} ({}) — {}\n",
                cand.session_number, cand.label, cand.project, cand.reason
            ));
        }
    }
    if let Some(err) = &note.error {
        out.push_str(&format!("\n## Error\n\n{err}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vault_saves_updates_lists_gets_and_searches_notes() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(dir.path().to_path_buf()).unwrap();
        let mut n1 = vault
            .save_new(Some(&[100i16; 16_000]), "Armored enemies should stagger on heavy parries")
            .unwrap();
        assert_eq!(n1.status, NoteStatus::Pending);
        assert!((n1.duration_secs - 1.0).abs() < 0.01);
        assert!(dir.path().join(n1.audio_file.as_ref().unwrap()).is_file());

        n1.status = NoteStatus::Sent;
        n1.title = Some("Armored enemy stagger".into());
        n1.routed_session = Some(RoutedTarget {
            session_number: 76,
            session_title: "Designing Vermintide-Style Enemies".into(),
            project: "/hq/projects/dev/games/oathproof".into(),
            confidence: 0.94,
            reason: "Direct topic match".into(),
        });
        vault.update(&n1).unwrap();

        let mut n2 = vault
            .save_new(None, "Pick up coffee beans tomorrow morning")
            .unwrap();
        n2.status = NoteStatus::Inbox;
        n2.title = Some("Buy coffee beans".into());
        vault.update(&n2).unwrap();

        assert_eq!(vault.list(None, 10).unwrap().len(), 2);
        assert_eq!(vault.list(Some(NoteStatus::Inbox), 10).unwrap().len(), 1);
        assert_eq!(vault.get("last").unwrap().id, n2.id);
        assert_eq!(vault.get(&n1.id).unwrap().id, n1.id);
        assert_eq!(vault.search("oathproof", 10).unwrap().len(), 1);
        assert_eq!(vault.search("coffee", 10).unwrap().len(), 1);

        let md = fs::read_to_string(dir.path().join(format!("{}.md", n1.id))).unwrap();
        assert!(md.contains("plexa_session: 76"));
        assert!(md.contains("Armored enemy stagger"));
    }
}
