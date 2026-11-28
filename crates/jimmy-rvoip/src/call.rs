//! Shared call types, events, actions, responder traits, and call summaries.
use chrono::{DateTime, Utc};
use jimmy_proto::{ClientEvent, ServerEvent, Turn};
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::Arc,
    time::Duration,
};
use tokio::sync::mpsc;

/// Call direction from Jimmy's perspective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallDirection {
    Inbound,
    Outbound,
}

/// Speaker attribution for a transcript entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Speaker {
    Remote,
    Jimmy,
}

/// One finalized utterance or spoken reply in a call's transcript timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptEntry {
    pub timestamp: DateTime<Utc>,
    pub speaker: Speaker,
    pub turn: Turn,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
}

/// One RFC 4733 DTMF digit pressed during the call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DtmfEntry {
    pub timestamp: DateTime<Utc>,
    pub digit: char,
}

/// Serializable snapshot of RTP/RTCP quality metrics for a call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CallMediaQuality {
    pub packets_sent: u64,
    pub packets_received: u64,
    pub packets_lost: u64,
    pub packet_loss_percent: f32,
    pub jitter_ms: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mos: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<f32>,
}

/// Rich structured summary emitted when a SIP call finishes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallSummary {
    pub call_id: String,
    pub direction: CallDirection,
    pub local_uri: String,
    pub remote_uri: String,
    pub agent_name: String,
    pub started_at: DateTime<Utc>,
    pub ended_at: DateTime<Utc>,
    pub duration_secs: f64,
    pub negotiated_codec: String,
    pub negotiated_rate_hz: u32,
    pub turns: u32,
    pub barge_ins: u32,
    pub outbound_frames: u64,
    pub outbound_underruns: u64,
    pub dtmf_events: Vec<DtmfEntry>,
    pub transcript: Vec<TranscriptEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transferred_to: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_quality: Option<CallMediaQuality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recording_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vcon_path: Option<PathBuf>,
}

/// High-level call-control actions a [`CallResponder`] can request alongside
/// Jimmy speech events.
#[derive(Debug, Clone)]
pub enum CallCommand {
    /// Deliver a standard Jimmy protocol event (`SpeakAppend`, `SpeakFlush`,
    /// `SpeakStop`, `Cancel`, `Configure`, etc.) to the call's `Session`.
    Jimmy(ClientEvent),
    /// Blind-transfer the remote caller to another SIP URI (RFC 3515 REFER).
    TransferBlind(String),
    /// Send an RFC 4733 DTMF digit to the remote party.
    SendDtmf(char),
    /// Place the SIP call on hold.
    Hold,
    /// Resume the SIP call from hold.
    Resume,
    /// Hang up the call cleanly with an optional reason.
    Hangup(Option<String>),
}

/// Events delivered from an active [`crate::bridge::CallBridge`] to its responder.
#[derive(Debug, Clone)]
pub enum CallEvent {
    /// Call audio bridge is active and ready.
    Connected {
        call_id: String,
        remote_uri: String,
        direction: CallDirection,
        negotiated_codec: String,
        negotiated_rate_hz: u32,
    },
    /// Any Jimmy `ServerEvent` emitted by `jimmy_core::Session`.
    Jimmy(ServerEvent),
    /// Remote party pressed an RFC 4733 DTMF digit.
    Dtmf(char),
    /// Remote party put the call on hold or resumed it.
    RemoteHold(bool),
    /// Call terminated and summary is finalized.
    Ended(Box<CallSummary>),
}

/// Sender handed to a [`CallResponder`] to speak or control the live call.
#[derive(Clone)]
pub struct CallControl {
    tx: mpsc::UnboundedSender<CallCommand>,
}

impl CallControl {
    pub(crate) fn new(tx: mpsc::UnboundedSender<CallCommand>) -> Self {
        Self { tx }
    }

    /// Sends a raw [`CallCommand`]. Returns `false` if the call has already ended.
    pub fn send(&self, cmd: CallCommand) -> bool {
        self.tx.send(cmd).is_ok()
    }

    /// Appends text to Jimmy's streaming TTS queue for the current or given turn.
    pub fn speak_append(&self, text: impl Into<String>, turn: Option<Turn>) -> bool {
        self.send(CallCommand::Jimmy(ClientEvent::SpeakAppend {
            text: text.into(),
            turn,
        }))
    }

    /// Flushes buffered TTS text immediately (even mid-sentence).
    pub fn speak_flush(&self, turn: Option<Turn>) -> bool {
        self.send(CallCommand::Jimmy(ClientEvent::SpeakFlush { turn }))
    }

    /// Speaks a complete sentence/utterance and flushes immediately.
    pub fn say(&self, text: impl Into<String>, turn: Option<Turn>) -> bool {
        self.speak_append(text, turn) && self.speak_flush(turn)
    }

    /// Stops current TTS playback immediately and flushes queued RTP frames.
    pub fn speak_stop(&self, turn: Option<Turn>) -> bool {
        self.send(CallCommand::Jimmy(ClientEvent::SpeakStop { turn }))
    }

    /// Cancels the current turn (listening and speaking).
    pub fn cancel(&self, turn: Option<Turn>) -> bool {
        self.send(CallCommand::Jimmy(ClientEvent::Cancel { turn }))
    }

    /// Blind-transfers the caller to `target_uri`.
    pub fn transfer_blind(&self, target_uri: impl Into<String>) -> bool {
        self.send(CallCommand::TransferBlind(target_uri.into()))
    }

    /// Emits an RFC 4733 DTMF tone to the remote party.
    pub fn send_dtmf(&self, digit: char) -> bool {
        self.send(CallCommand::SendDtmf(digit))
    }

    /// Requests a graceful SIP BYE hangup.
    pub fn hangup(&self, reason: Option<String>) -> bool {
        self.send(CallCommand::Hangup(reason))
    }
}

/// Per-call bridge configuration.
#[derive(Debug, Clone)]
pub struct CallBridgeConfig {
    /// Human-readable agent name recorded in logs and vCon metadata.
    pub agent_name: String,
    /// Optional opening greeting spoken automatically right after answer.
    pub greeting: Option<String>,
    /// DTMF digits that trigger immediate barge-in (default: `['*', '#']`).
    pub interrupt_digits: Vec<char>,
    /// Optional `(digit, sip_uri)` pair for one-key blind transfer (e.g. `('0', "sip:operator@...")`).
    pub transfer_route: Option<(char, String)>,
    /// Optional directory where dual-channel 16 kHz stereo WAV call recordings are written.
    pub record_dir: Option<PathBuf>,
    /// Optional directory where IETF vCon 0.4.0 JSON records are written on call end.
    pub vcon_dir: Option<PathBuf>,
    /// Maximum call duration before automatic graceful hangup (`None` = unlimited).
    pub max_duration: Option<Duration>,
    /// Fallback sample rate if SDP negotiation metadata is unavailable (default: 8000 Hz).
    pub fallback_rate_hz: u32,
}

impl Default for CallBridgeConfig {
    fn default() -> Self {
        Self {
            agent_name: "Jimmy".into(),
            greeting: None,
            interrupt_digits: vec!['*', '#'],
            transfer_route: None,
            record_dir: None,
            vcon_dir: None,
            max_duration: None,
            fallback_rate_hz: 8_000,
        }
    }
}

/// Handles events for one active call.
pub trait CallResponder: Send + 'static {
    fn on_event(&mut self, event: CallEvent, control: &CallControl);
}

/// Factory creating a fresh [`CallResponder`] for each inbound or outbound call.
pub trait CallResponderFactory: Send + Sync + 'static {
    fn create(&self, call_id: &str, remote_uri: &str, direction: CallDirection) -> Box<dyn CallResponder>;
}

impl<F> CallResponderFactory for F
where
    F: Fn(&str, &str, CallDirection) -> Box<dyn CallResponder> + Send + Sync + 'static,
{
    fn create(&self, call_id: &str, remote_uri: &str, direction: CallDirection) -> Box<dyn CallResponder> {
        self(call_id, remote_uri, direction)
    }
}

/// Simple responder that echoes every finalized user utterance back with an
/// optional prefix — handy for latency verification and loopback tests.
pub struct EchoResponder {
    prefix: String,
}

impl EchoResponder {
    #[must_use]
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    #[must_use]
    pub fn factory(prefix: impl Into<String>) -> Arc<dyn CallResponderFactory> {
        let prefix = prefix.into();
        Arc::new(move |_id: &str, _remote: &str, _dir: CallDirection| {
            Box::new(EchoResponder::new(prefix.clone())) as Box<dyn CallResponder>
        })
    }
}

impl CallResponder for EchoResponder {
    fn on_event(&mut self, event: CallEvent, control: &CallControl) {
        if let CallEvent::Jimmy(ServerEvent::Final { turn, transcript }) = event {
            let text = transcript.text.trim();
            if !text.is_empty() {
                let reply = if self.prefix.is_empty() {
                    text.to_owned()
                } else {
                    format!("{} {text}", self.prefix)
                };
                control.say(reply, Some(turn));
            }
        }
    }
}

/// Closure-based [`CallResponder`] adapter.
pub struct FnResponder<F>(pub F);

impl<F> CallResponder for FnResponder<F>
where
    F: FnMut(CallEvent, &CallControl) + Send + 'static,
{
    fn on_event(&mut self, event: CallEvent, control: &CallControl) {
        (self.0)(event, control);
    }
}
