//! `jimmy-rvoip`: Full-duplex SIP telephony gateway, outbound dialer, IETF vCon
//! call recording, and `rvoip-harness` AI providers for Jimmy.
//!
//! Keeps `jimmy-core` pure, synchronous, and Wasm-clean while giving Jimmy a
//! native Rust telephony surface powered by [`rvoip-sip`](https://github.com/eisenzopf/rvoip):
//!
//! - **Inbound SIP gateway** (`SipGateway`) — answers SIP calls over UDP/TCP/TLS,
//!   bridges 8/16/48 kHz RTP audio into `jimmy_core::Session` with 4th-order
//!   Butterworth anti-aliasing, generation-aware instant barge-in, RFC 4733 DTMF
//!   interrupt & blind transfer, stereo WAV recording, and IETF vCon 0.4.0 export.
//! - **Outbound SIP dialer** (`SipDialer`) — dials SIP URIs or PBX extensions
//!   (with optional Digest registration) and runs the same live voice pipeline.
//! - **`rvoip-harness` providers** (`JimmyAsrProvider`, `JimmyTtsProvider`,
//!   `JimmyAiSessionFactory`) — plugs Jimmy's local Whistle STT and Phonon TTS
//!   directly into any `rvoip::Orchestrator` application across SIP, WebRTC, or UCTP.

pub mod call;
pub mod dsp;
pub mod vcon;

#[cfg(feature = "sip")]
pub mod bridge;
#[cfg(feature = "sip")]
pub mod gateway;
#[cfg(feature = "harness")]
pub mod harness;

pub use call::{
    CallBridgeConfig, CallCommand, CallControl, CallDirection, CallEvent, CallMediaQuality,
    CallResponder, CallResponderFactory, CallSummary, DtmfEntry, EchoResponder, FnResponder,
    Speaker, TranscriptEntry,
};
pub use dsp::{BandLimitedResampler, ButterworthLowpass, CallRecorder, OutboundFrameQueue};
pub use vcon::{VCON_VERSION, VconDocument, build_vcon, write_vcon};

#[cfg(feature = "sip")]
pub use bridge::{BridgeSignal, run_call_bridge};
#[cfg(feature = "sip")]
pub use gateway::{RegistrarConfig, SipDialConfig, SipDialer, SipGateway, SipGatewayConfig};
#[cfg(feature = "harness")]
pub use harness::{JimmyAiSessionFactory, JimmyAsrProvider, JimmyTtsProvider, TurnCallback};
