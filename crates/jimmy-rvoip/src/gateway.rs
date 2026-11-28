//! High-level inbound [`SipGateway`] (`CallbackPeer`) and outbound [`SipDialer`]
//! (`Endpoint`) powered by `rvoip-sip`.
use crate::{
    bridge::{BridgeSignal, run_call_bridge},
    call::{CallBridgeConfig, CallDirection, CallResponder, CallResponderFactory, CallSummary},
};
use anyhow::{Context, Result};
use async_trait::async_trait;
use jimmy_core::{Settings, Stt, Tts};
use jimmy_proto::Mode;
use rvoip_sip::{
    CallHandler, CallHandlerDecision, CallId, CallbackPeer, Config, EndReason, Endpoint,
    EndpointProfile, IncomingCall, PlayoutConfig, SessionHandle, ShutdownHandle,
};
use std::{
    collections::HashMap,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

/// Optional PBX / SIP trunk registration credentials.
#[derive(Debug, Clone)]
pub struct RegistrarConfig {
    /// Registrar SIP URI, e.g. `sip:pbx.example.com:5060` or `sips:pbx.example.com:5061`.
    pub registrar_uri: String,
    /// SIP account / username for Digest auth.
    pub account: String,
    /// SIP password for Digest auth.
    pub password: String,
}

/// Configuration for an inbound [`SipGateway`].
#[derive(Debug, Clone)]
pub struct SipGatewayConfig {
    /// Local SIP username advertised in Contact/From URIs (default: `"jimmy"`).
    pub username: String,
    /// Local bind address for SIP signaling (default: `127.0.0.1:5060`).
    pub bind_addr: SocketAddr,
    /// Optional public/NAT advertised address for SIP Via/Contact headers.
    pub advertised_addr: Option<SocketAddr>,
    /// RTP port range `(start, end)` (default: `20000..21000`).
    pub media_ports: (u16, u16),
    /// Maximum concurrent active calls (excess callers receive `486 Busy Here`).
    pub max_calls: usize,
    /// Optional list of allowed caller URI substrings. Empty = accept all callers.
    pub allow_from: Vec<String>,
    /// Enable `rvoip-sip`'s adaptive inbound jitter buffer / PLC (default: `true`).
    pub playout_jitter_buffer: bool,
    /// Target playout depth in 20 ms frames (default: `2` = 40 ms).
    pub playout_target_frames: usize,
    /// Jimmy session settings (default mode is overridden to `Mode::Open` for calls
    /// unless explicitly kept in `Wake` mode).
    pub settings: Settings,
    /// Per-call bridge configuration (greeting, DTMF routes, recording, vCon).
    pub call: CallBridgeConfig,
}

impl Default for SipGatewayConfig {
    fn default() -> Self {
        let settings = Settings {
            mode: Mode::Open,
            echo_cancelled: true,
            ..Settings::default()
        };
        Self {
            username: "jimmy".into(),
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 5060),
            advertised_addr: None,
            media_ports: (20_000, 21_000),
            max_calls: 16,
            allow_from: Vec::new(),
            playout_jitter_buffer: true,
            playout_target_frames: 2,
            settings,
            call: CallBridgeConfig::default(),
        }
    }
}

impl SipGatewayConfig {
    /// Local SIP URI of this gateway (`sip:<user>@<addr>`).
    #[must_use]
    pub fn local_uri(&self) -> String {
        let addr = self.advertised_addr.unwrap_or(self.bind_addr);
        format!("sip:{}@{addr}", self.username)
    }

    fn to_rvoip_config(&self) -> Config {
        let mut cfg = Config::local(&self.username, self.bind_addr.port());
        cfg.local_ip = self.bind_addr.ip();
        cfg.bind_addr = self.bind_addr;
        cfg.sip_port = self.bind_addr.port();
        cfg.sip_advertised_addr = self.advertised_addr;
        cfg.local_uri = self.local_uri();
        cfg.media_port_start = self.media_ports.0;
        cfg.media_port_end = self.media_ports.1;
        cfg.playout = self.playout_jitter_buffer.then(|| PlayoutConfig {
            target_depth_frames: self.playout_target_frames.max(1),
            ..PlayoutConfig::default()
        });
        cfg
    }
}

struct ActiveCall {
    remote_uri: String,
    signal_tx: mpsc::UnboundedSender<BridgeSignal>,
    _permit: Option<OwnedSemaphorePermit>,
}

struct GatewayHandler<S, T> {
    stt: S,
    tts: T,
    config: SipGatewayConfig,
    responder_factory: Arc<dyn CallResponderFactory>,
    slots: Arc<Semaphore>,
    pending: Mutex<HashMap<CallId, (String, OwnedSemaphorePermit)>>,
    active: Arc<Mutex<HashMap<CallId, ActiveCall>>>,
    summaries_tx: mpsc::UnboundedSender<CallSummary>,
}

#[async_trait]
impl<S, T> CallHandler for GatewayHandler<S, T>
where
    S: Stt + Clone + Send + Sync + 'static,
    T: Tts + Clone + Send + Sync + 'static,
{
    async fn on_incoming_call(&self, call: IncomingCall) -> CallHandlerDecision {
        if !self.config.allow_from.is_empty()
            && !self
                .config
                .allow_from
                .iter()
                .any(|allowed| call.from.contains(allowed))
        {
            return CallHandlerDecision::Reject {
                status: 403,
                reason: "Caller not allowed".into(),
            };
        }
        let Ok(permit) = self.slots.clone().try_acquire_owned() else {
            return CallHandlerDecision::Reject {
                status: 486,
                reason: "Busy Here".into(),
            };
        };
        if let Ok(mut pending) = self.pending.lock() {
            pending.insert(call.call_id.clone(), (call.from.clone(), permit));
        }
        CallHandlerDecision::Accept
    }

    async fn on_call_established(&self, handle: SessionHandle) {
        let call_id = handle.id().clone();
        let (remote_uri, permit) = self
            .pending
            .lock()
            .ok()
            .and_then(|mut map| map.remove(&call_id))
            .map_or_else(
                || ("sip:unknown@remote".to_owned(), None),
                |(from, permit)| (from, Some(permit)),
            );

        let (signal_tx, signal_rx) = mpsc::unbounded_channel();
        if let Ok(mut active) = self.active.lock() {
            active.insert(
                call_id.clone(),
                ActiveCall {
                    remote_uri: remote_uri.clone(),
                    signal_tx,
                    _permit: permit,
                },
            );
        }

        let stt = self.stt.clone();
        let tts = self.tts.clone();
        let settings = self.config.settings.clone();
        let call_cfg = self.config.call.clone();
        let local_uri = self.config.local_uri();
        let responder = self.responder_factory.create(
            &call_id.to_string(),
            &remote_uri,
            CallDirection::Inbound,
        );
        let active_map = self.active.clone();
        let summaries_tx = self.summaries_tx.clone();

        tokio::spawn(async move {
            let result = run_call_bridge(
                handle,
                CallDirection::Inbound,
                local_uri,
                remote_uri,
                stt,
                tts,
                settings,
                call_cfg,
                responder,
                signal_rx,
            )
            .await;
            if let Ok(mut active) = active_map.lock() {
                active.remove(&call_id);
            }
            if let Ok(summary) = result {
                let _ = summaries_tx.send(summary);
            }
        });
    }

    async fn on_dtmf(&self, handle: SessionHandle, digit: char) {
        if let Ok(active) = self.active.lock()
            && let Some(call) = active.get(handle.id())
        {
            let _ = call.signal_tx.send(BridgeSignal::Dtmf(digit));
        }
    }

    async fn on_remote_call_on_hold(&self, handle: SessionHandle) {
        if let Ok(active) = self.active.lock()
            && let Some(call) = active.get(handle.id())
        {
            let _ = call.signal_tx.send(BridgeSignal::RemoteHold(true));
        }
    }

    async fn on_remote_call_resumed(&self, handle: SessionHandle) {
        if let Ok(active) = self.active.lock()
            && let Some(call) = active.get(handle.id())
        {
            let _ = call.signal_tx.send(BridgeSignal::RemoteHold(false));
        }
    }

    async fn on_call_ended(&self, call_id: CallId, reason: EndReason) {
        if let Ok(mut pending) = self.pending.lock() {
            pending.remove(&call_id);
        }
        if let Ok(active) = self.active.lock()
            && let Some(call) = active.get(&call_id)
        {
            let _ = call
                .signal_tx
                .send(BridgeSignal::Ended(format!("{reason:?}")));
        }
    }

    async fn on_call_failed(&self, call_id: CallId, _status: u16, _reason: String) {
        if let Ok(mut pending) = self.pending.lock() {
            pending.remove(&call_id);
        }
    }
}

/// Running inbound SIP voice gateway backed by `rvoip_sip::CallbackPeer`.
pub struct SipGateway<S, T>
where
    S: Stt + Clone + Send + Sync + 'static,
    T: Tts + Clone + Send + Sync + 'static,
{
    peer: CallbackPeer<GatewayHandler<S, T>>,
    local_uri: String,
    active: Arc<Mutex<HashMap<CallId, ActiveCall>>>,
    summaries_rx: mpsc::UnboundedReceiver<CallSummary>,
}

impl<S, T> SipGateway<S, T>
where
    S: Stt + Clone + Send + Sync + 'static,
    T: Tts + Clone + Send + Sync + 'static,
{
    /// Binds the SIP listener and prepares the gateway without starting the loop yet.
    pub async fn bind(
        stt: S,
        tts: T,
        config: SipGatewayConfig,
        responder_factory: Arc<dyn CallResponderFactory>,
    ) -> Result<Self> {
        let local_uri = config.local_uri();
        let rvoip_cfg = config.to_rvoip_config();
        let max_calls = config.max_calls.max(1);
        let active = Arc::new(Mutex::new(HashMap::new()));
        let (summaries_tx, summaries_rx) = mpsc::unbounded_channel();

        let handler = GatewayHandler {
            stt,
            tts,
            config,
            responder_factory,
            slots: Arc::new(Semaphore::new(max_calls)),
            pending: Mutex::new(HashMap::new()),
            active: active.clone(),
            summaries_tx,
        };

        let peer = CallbackPeer::new(handler, rvoip_cfg)
            .await
            .context("bind rvoip-sip CallbackPeer")?;

        Ok(Self {
            peer,
            local_uri,
            active,
            summaries_rx,
        })
    }

    #[must_use]
    pub fn local_uri(&self) -> &str {
        &self.local_uri
    }

    #[must_use]
    pub fn shutdown_handle(&self) -> ShutdownHandle {
        self.peer.shutdown_handle()
    }

    /// Takes the channel of completed [`CallSummary`] records emitted as calls end.
    pub fn take_summary_receiver(&mut self) -> mpsc::UnboundedReceiver<CallSummary> {
        let (_tx, replacement) = mpsc::unbounded_channel();
        std::mem::replace(&mut self.summaries_rx, replacement)
    }

    /// Returns the number of currently active SIP calls.
    #[must_use]
    pub fn active_call_count(&self) -> usize {
        self.active.lock().map_or(0, |m| m.len())
    }

    /// Returns `(call_id, remote_uri)` pairs for active calls.
    #[must_use]
    pub fn active_calls(&self) -> Vec<(String, String)> {
        self.active.lock().map_or_else(
            |_| Vec::new(),
            |m| {
                m.iter()
                    .map(|(id, c)| (id.to_string(), c.remote_uri.clone()))
                    .collect()
            },
        )
    }

    /// Runs the SIP gateway event loop until shut down.
    pub async fn run(self) -> Result<()> {
        self.peer
            .run()
            .await
            .context("run rvoip-sip CallbackPeer")
    }
}

/// Configuration for an outbound [`SipDialer`] call.
#[derive(Debug, Clone)]
pub struct SipDialConfig {
    /// Local SIP username (default: `"jimmy"`).
    pub username: String,
    /// Local SIP bind port (`0` picks a default local port 5070).
    pub local_port: u16,
    /// Local bind IP (default: `127.0.0.1`).
    pub local_ip: IpAddr,
    /// RTP port range `(start, end)`.
    pub media_ports: (u16, u16),
    /// Optional PBX registration credentials for calling through a registrar.
    pub registrar: Option<RegistrarConfig>,
    /// Timeout waiting for the remote party to answer (default: 30 s).
    pub answer_timeout: Duration,
    /// Jimmy session settings.
    pub settings: Settings,
    /// Per-call bridge configuration.
    pub call: CallBridgeConfig,
}

impl Default for SipDialConfig {
    fn default() -> Self {
        let settings = Settings {
            mode: Mode::Open,
            echo_cancelled: true,
            ..Settings::default()
        };
        Self {
            username: "jimmy".into(),
            local_port: 5070,
            local_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            media_ports: (22_000, 22_500),
            registrar: None,
            answer_timeout: Duration::from_secs(30),
            settings,
            call: CallBridgeConfig::default(),
        }
    }
}

/// Outbound SIP caller that dials a target URI or extension and connects it to Jimmy.
pub struct SipDialer;

impl SipDialer {
    /// Places an outbound SIP call to `target_uri`, bridges it to Jimmy once answered,
    /// and returns the finalized [`CallSummary`] when the call ends.
    pub async fn dial<S, T>(
        target_uri: &str,
        stt: S,
        tts: T,
        config: SipDialConfig,
        responder: Box<dyn CallResponder>,
    ) -> Result<CallSummary>
    where
        S: Stt + Send + 'static,
        T: Tts + Send + 'static,
    {
        let mut rvoip_cfg = Config::local(&config.username, config.local_port);
        rvoip_cfg.local_ip = config.local_ip;
        rvoip_cfg.bind_addr = SocketAddr::new(config.local_ip, config.local_port);
        rvoip_cfg.sip_port = config.local_port;
        rvoip_cfg.local_uri = format!("sip:{}@{}:{}", config.username, config.local_ip, config.local_port);
        rvoip_cfg.media_port_start = config.media_ports.0;
        rvoip_cfg.media_port_end = config.media_ports.1;
        rvoip_cfg.playout = Some(PlayoutConfig::default());
        let local_uri = rvoip_cfg.local_uri.clone();

        let mut builder = Endpoint::builder().name(&config.username);
        if let Some(reg) = &config.registrar {
            builder = builder
                .account(&reg.account)
                .password(&reg.password)
                .registrar(&reg.registrar_uri);
        } else {
            builder = builder.profile(EndpointProfile::Custom(rvoip_cfg));
        }

        let mut endpoint = builder.build().await.context("build rvoip-sip Endpoint")?;
        if config.registrar.is_some() {
            endpoint
                .register()
                .await
                .context("register SIP endpoint with registrar")?;
        }

        let call = endpoint
            .call_and_wait(target_uri, Some(config.answer_timeout))
            .await
            .with_context(|| format!("dial {target_uri}"))?;

        let handle = call.as_session_handle().clone();
        let (signal_tx, signal_rx) = mpsc::unbounded_channel();

        // Forward per-call DTMF / hold / termination events into the bridge.
        if let Ok(mut events) = handle.events().await {
            tokio::spawn(async move {
                while let Some(event) = events.next().await {
                    match event {
                        rvoip_sip::Event::DtmfReceived { digit, .. } => {
                            let _ = signal_tx.send(BridgeSignal::Dtmf(digit));
                        }
                        rvoip_sip::Event::RemoteCallOnHold { .. } => {
                            let _ = signal_tx.send(BridgeSignal::RemoteHold(true));
                        }
                        rvoip_sip::Event::RemoteCallResumed { .. } => {
                            let _ = signal_tx.send(BridgeSignal::RemoteHold(false));
                        }
                        rvoip_sip::Event::CallEnded { reason, .. } => {
                            let _ = signal_tx.send(BridgeSignal::Ended(format!("{reason:?}")));
                            break;
                        }
                        _ => {}
                    }
                }
            });
        }

        let summary = run_call_bridge(
            handle,
            CallDirection::Outbound,
            local_uri,
            target_uri.to_owned(),
            stt,
            tts,
            config.settings,
            config.call,
            responder,
            signal_rx,
        )
        .await;

        let _ = endpoint.shutdown().await;
        summary
    }
}
