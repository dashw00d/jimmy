//! Standards-compliant IETF vCon (`draft-ietf-vcon-vcon-core` 0.4.0) export for
//! Jimmy SIP calls.
//!
//! Emits structured JSON envelopes containing call parties, timestamped
//! caller/agent transcript turns, DTMF events, media quality statistics, and
//! optional SHA-256 content-hashed recording references.
use crate::call::{CallDirection, CallSummary, Speaker};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
use uuid::Uuid;

pub const VCON_VERSION: &str = "0.4.0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VconDocument {
    pub vcon: String,
    pub uuid: String,
    pub created_at: String,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    pub parties: Vec<VconParty>,
    pub dialog: Vec<VconDialog>,
    pub analysis: Vec<VconAnalysis>,
    pub attachments: Vec<VconAttachment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VconParty {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tel: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mailto: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sip: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VconDialog {
    #[serde(rename = "type")]
    pub kind: String,
    pub start: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    pub parties: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub originator: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mediatype: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VconAnalysis {
    #[serde(rename = "type")]
    pub kind: String,
    pub dialog: Vec<u32>,
    pub vendor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub product: Option<String>,
    pub encoding: String,
    pub body: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VconAttachment {
    #[serde(rename = "type")]
    pub kind: String,
    pub start: String,
    pub encoding: String,
    pub body: serde_json::Value,
}

/// Builds an IETF vCon 0.4.0 document from a completed [`CallSummary`].
pub fn build_vcon(summary: &CallSummary) -> Result<VconDocument> {
    let remote_party = VconParty {
        name: Some("Remote Caller".into()),
        tel: None,
        mailto: None,
        sip: Some(summary.remote_uri.clone()),
        role: Some(match summary.direction {
            CallDirection::Inbound => "caller".into(),
            CallDirection::Outbound => "callee".into(),
        }),
        uuid: Some(format!("sip:{}", summary.call_id)),
    };
    let jimmy_party = VconParty {
        name: Some(summary.agent_name.clone()),
        tel: None,
        mailto: None,
        sip: Some(summary.local_uri.clone()),
        role: Some("ai-agent".into()),
        uuid: Some("jimmy-local-agent".into()),
    };

    let mut dialog = Vec::new();
    let mut recording_indices = Vec::new();

    if let Some(rec_path) = &summary.recording_path {
        let hash = sha256_file(rec_path).ok();
        let filename = rec_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(String::from);
        recording_indices.push(dialog.len() as u32);
        dialog.push(VconDialog {
            kind: "recording".into(),
            start: summary.started_at.to_rfc3339(),
            duration: Some(summary.duration_secs),
            parties: vec![0, 1],
            originator: Some(match summary.direction {
                CallDirection::Inbound => 0,
                CallDirection::Outbound => 1,
            }),
            mediatype: Some("audio/wav".into()),
            filename,
            url: Some(format!("file://{}", rec_path.display())),
            content_hash: hash.map(|h| format!("sha256-{h}")),
            body: None,
            encoding: None,
        });
    }

    for entry in &summary.transcript {
        let party = match entry.speaker {
            Speaker::Remote => 0,
            Speaker::Jimmy => 1,
        };
        dialog.push(VconDialog {
            kind: "text".into(),
            start: entry.timestamp.to_rfc3339(),
            duration: None,
            parties: vec![party],
            originator: Some(party),
            mediatype: Some("text/plain".into()),
            filename: None,
            url: None,
            content_hash: None,
            body: Some(serde_json::Value::String(entry.text.clone())),
            encoding: Some("none".into()),
        });
    }

    let mut analysis = Vec::new();
    if !summary.transcript.is_empty() {
        analysis.push(VconAnalysis {
            kind: "transcript".into(),
            dialog: recording_indices.clone(),
            vendor: "jimmy".into(),
            product: Some("whistle+phonon".into()),
            encoding: "json".into(),
            body: serde_json::to_value(&summary.transcript)?,
        });
    }

    let mut attachments = vec![VconAttachment {
        kind: "jimmy_call_telemetry".into(),
        start: summary.started_at.to_rfc3339(),
        encoding: "json".into(),
        body: serde_json::json!({
            "call_id": summary.call_id,
            "direction": summary.direction,
            "negotiated_codec": summary.negotiated_codec,
            "negotiated_rate_hz": summary.negotiated_rate_hz,
            "turns": summary.turns,
            "barge_ins": summary.barge_ins,
            "dtmf_events": summary.dtmf_events,
            "transferred_to": summary.transferred_to,
            "end_reason": summary.end_reason,
            "media_quality": summary.media_quality,
            "outbound_frames": summary.outbound_frames,
            "outbound_underruns": summary.outbound_underruns,
        }),
    }];

    if !summary.dtmf_events.is_empty() {
        attachments.push(VconAttachment {
            kind: "dtmf_log".into(),
            start: summary.started_at.to_rfc3339(),
            encoding: "json".into(),
            body: serde_json::to_value(&summary.dtmf_events)?,
        });
    }

    Ok(VconDocument {
        vcon: VCON_VERSION.into(),
        uuid: Uuid::new_v4().to_string(),
        created_at: summary.started_at.to_rfc3339(),
        updated_at: summary.ended_at.to_rfc3339(),
        subject: Some(format!(
            "Jimmy {} call ({})",
            match summary.direction {
                CallDirection::Inbound => "inbound",
                CallDirection::Outbound => "outbound",
            },
            summary.remote_uri
        )),
        parties: vec![remote_party, jimmy_party],
        dialog,
        analysis,
        attachments,
    })
}

/// Writes a formatted vCon JSON file into `dir` and returns the written path.
pub fn write_vcon(dir: impl AsRef<Path>, summary: &CallSummary) -> Result<PathBuf> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)
        .with_context(|| format!("create vCon directory {}", dir.display()))?;
    let doc = build_vcon(summary)?;
    let safe_id: String = summary
        .call_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let filename = format!(
        "{}_{}.vcon.json",
        summary.started_at.format("%Y%m%dT%H%M%SZ"),
        safe_id
    );
    let path = dir.join(filename);
    let json = serde_json::to_string_pretty(&doc)?;
    fs::write(&path, json).with_context(|| format!("write vCon {}", path.display()))?;
    Ok(path)
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    let digest = Sha256::digest(&bytes);
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}
