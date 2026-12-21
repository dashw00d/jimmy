//! Optional SIP telephony CLI subcommands (`jimmy sip serve`, `jimmy sip dial`,
//! `jimmy sip doctor`), enabled via `--features sip`.
use crate::{
    models::{Models, SttChoice, SttEngine},
    print_json, talk,
};
use anyhow::{Context, Result, ensure};
use clap::Subcommand;
use jimmy_core::Settings;
use jimmy_proto::{ClientEvent, Mode};
use jimmy_rvoip::{
    CallBridgeConfig, CallCommand, CallControl, CallDirection, CallEvent, CallResponder,
    CallResponderFactory, CallSummary, EchoResponder, RegistrarConfig, SipDialConfig, SipDialer,
    SipGateway, SipGatewayConfig,
};
use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

#[derive(Subcommand)]
pub enum SipCommand {
    /// Answer inbound SIP calls and bridge callers directly to a local agent.
    Serve {
        /// Local SIP bind address (default: 127.0.0.1:5060).
        #[arg(long, env = "JIMMY_SIP_BIND", default_value = "127.0.0.1:5060")]
        sip_bind: SocketAddr,
        /// Optional public/NAT address advertised in SIP Via/Contact headers.
        #[arg(long, env = "JIMMY_SIP_ADVERTISE")]
        advertise: Option<SocketAddr>,
        /// Local SIP username (default: jimmy).
        #[arg(long, env = "JIMMY_SIP_USER", default_value = "jimmy")]
        user: String,
        /// Maximum concurrent SIP calls (excess callers get 486 Busy Here).
        #[arg(long, default_value_t = 8)]
        max_calls: usize,
        /// Optional comma-separated list of allowed caller URI substrings.
        #[arg(long, value_delimiter = ',')]
        allow_from: Vec<String>,
        /// Opening greeting spoken automatically when a call is answered.
        #[arg(long, env = "JIMMY_SIP_GREETING")]
        greeting: Option<String>,
        /// DTMF digit that blind-transfers the caller to --transfer-target (default: 0).
        #[arg(long, default_value_t = '0')]
        transfer_digit: char,
        /// Optional SIP URI to blind-transfer the caller to when --transfer-digit is pressed.
        #[arg(long)]
        transfer_target: Option<String>,
        /// Write dual-channel (caller=left, jimmy=right) 16 kHz WAV recordings here.
        #[arg(long)]
        record_dir: Option<PathBuf>,
        /// Write IETF vCon 0.4.0 JSON call records here.
        #[arg(long)]
        vcon_dir: Option<PathBuf>,
        /// Maximum call duration in seconds before graceful hangup.
        #[arg(long)]
        max_call_secs: Option<u64>,
        /// Disable the adaptive inbound RTP jitter buffer.
        #[arg(long)]
        no_playout_buffer: bool,
        /// Echo caller speech instead of invoking an agent (useful for testing).
        #[arg(long)]
        echo: bool,
        /// Agent backend: codex, claude, ollama, http(s) URL, or shell command.
        #[arg(env = "JIMMY_AGENT")]
        agent: Option<String>,
        /// Model for codex, claude, ollama, or a URL.
        #[arg(long, env = "JIMMY_AGENT_MODEL")]
        model: Option<String>,
        /// Bearer token for a URL agent.
        #[arg(long, env = "JIMMY_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// A program and its arguments, after --.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Place an outbound SIP call and talk to the callee via a local agent.
    Dial {
        /// Destination SIP URI (e.g. sip:alice@127.0.0.1:5060) or PBX extension.
        target: String,
        /// Local SIP bind port for the outbound endpoint.
        #[arg(long, default_value_t = 5070)]
        local_port: u16,
        /// Local SIP username.
        #[arg(long, env = "JIMMY_SIP_USER", default_value = "jimmy")]
        user: String,
        /// Optional SIP registrar URI for calling through a PBX/trunk.
        #[arg(long, env = "JIMMY_SIP_REGISTRAR")]
        registrar: Option<String>,
        /// SIP account username when using --registrar.
        #[arg(long, env = "JIMMY_SIP_ACCOUNT")]
        account: Option<String>,
        /// SIP account password when using --registrar.
        #[arg(long, env = "JIMMY_SIP_PASSWORD", hide_env_values = true)]
        password: Option<String>,
        /// Opening greeting spoken as soon as the callee answers.
        #[arg(long, env = "JIMMY_SIP_GREETING")]
        greeting: Option<String>,
        /// Write a dual-channel WAV recording to this directory.
        #[arg(long)]
        record_dir: Option<PathBuf>,
        /// Write an IETF vCon 0.4.0 JSON call record to this directory.
        #[arg(long)]
        vcon_dir: Option<PathBuf>,
        /// Maximum call duration in seconds before hanging up.
        #[arg(long)]
        max_call_secs: Option<u64>,
        /// Echo remote speech instead of invoking an agent.
        #[arg(long)]
        echo: bool,
        /// Agent backend: codex, claude, ollama, http(s) URL, or shell command.
        #[arg(env = "JIMMY_AGENT")]
        agent: Option<String>,
        /// Model for codex, claude, ollama, or a URL.
        #[arg(long, env = "JIMMY_AGENT_MODEL")]
        model: Option<String>,
        /// Bearer token for a URL agent.
        #[arg(long, env = "JIMMY_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// A program and its arguments, after --.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Run an offline loopback SIP + RTP + Whistle + Phonon call self-test on localhost.
    Doctor,
}

/// Bridges `jimmy::talk::Agent` into `jimmy_rvoip::CallResponder`.
struct TalkCallResponder {
    call_id: String,
    remote_uri: String,
    json: bool,
    agent: Option<talk::Agent>,
    mode: Mode,
    link: Option<talk::Link>,
}

struct SipLogReport {
    call_id: String,
    json: bool,
    buf: String,
    name: String,
}

impl talk::Report for SipLogReport {
    fn line(&mut self, text: &str) {
        if self.json {
            let _ = print_json(&serde_json::json!({
                "event": "call.log",
                "call_id": self.call_id,
                "message": text,
            }));
        } else {
            eprintln!("[sip:{}] {text}", self.call_id);
        }
    }

    fn problem(&mut self, text: &str) {
        if self.json {
            let _ = print_json(&serde_json::json!({
                "event": "call.error",
                "call_id": self.call_id,
                "message": text,
            }));
        } else {
            eprintln!("[sip:{}] error: {text}", self.call_id);
        }
    }

    fn reply_start(&mut self, name: &str) {
        self.name = name.to_owned();
        self.buf.clear();
    }

    fn reply_chunk(&mut self, text: &str) {
        self.buf.push_str(text);
    }

    fn reply_end(&mut self) {
        let reply = self.buf.trim().to_owned();
        self.buf.clear();
        if !reply.is_empty() {
            if self.json {
                let _ = print_json(&serde_json::json!({
                    "event": "call.reply",
                    "call_id": self.call_id,
                    "agent": self.name,
                    "text": reply,
                }));
            } else {
                eprintln!("[sip:{}] {}: {reply}", self.call_id, self.name);
            }
        }
    }
}

impl CallResponder for TalkCallResponder {
    fn on_event(&mut self, event: CallEvent, control: &CallControl) {
        match event {
            CallEvent::Connected {
                negotiated_codec,
                negotiated_rate_hz,
                direction,
                ..
            } => {
                if self.json {
                    let _ = print_json(&serde_json::json!({
                        "event": "call.connected",
                        "call_id": self.call_id,
                        "remote_uri": self.remote_uri,
                        "direction": direction,
                        "codec": negotiated_codec,
                        "sample_rate_hz": negotiated_rate_hz,
                    }));
                } else {
                    eprintln!(
                        "[sip:{}] connected ({direction:?}) {} [{negotiated_codec} @ {negotiated_rate_hz} Hz]",
                        self.call_id, self.remote_uri
                    );
                }
                if let Some(agent) = self.agent.take() {
                    let ctrl = control.clone();
                    let report = SipLogReport {
                        call_id: self.call_id.clone(),
                        json: self.json,
                        buf: String::new(),
                        name: agent.name.clone(),
                    };
                    self.link = Some(agent.start(
                        self.mode,
                        move |ev: ClientEvent| {
                            ctrl.send(CallCommand::Jimmy(ev));
                        },
                        report,
                    ));
                }
            }
            CallEvent::Jimmy(ev) => {
                if let Some(link) = &self.link {
                    link.event(&ev);
                }
            }
            CallEvent::Dtmf(digit) => {
                if self.json {
                    let _ = print_json(&serde_json::json!({
                        "event": "call.dtmf",
                        "call_id": self.call_id,
                        "digit": digit.to_string(),
                    }));
                } else {
                    eprintln!("[sip:{}] DTMF '{digit}'", self.call_id);
                }
            }
            CallEvent::RemoteHold(held) => {
                if !self.json {
                    eprintln!(
                        "[sip:{}] remote {}",
                        self.call_id,
                        if held { "hold" } else { "resumed" }
                    );
                }
            }
            CallEvent::Ended(summary) => {
                self.link = None;
                report_summary(&summary, self.json);
            }
        }
    }
}

struct TalkResponderFactory {
    agent: talk::Agent,
    mode: Mode,
    json: bool,
}

impl CallResponderFactory for TalkResponderFactory {
    fn create(
        &self,
        call_id: &str,
        remote_uri: &str,
        _direction: CallDirection,
    ) -> Box<dyn CallResponder> {
        Box::new(TalkCallResponder {
            call_id: call_id.to_owned(),
            remote_uri: remote_uri.to_owned(),
            json: self.json,
            agent: Some(self.agent.clone()),
            mode: self.mode,
            link: None,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    command: SipCommand,
    models: &Models,
    stt_choice: SttChoice,
    voice_file: Option<&Path>,
    settings: Settings,
    default_agent: Option<String>,
    default_agent_model: Option<String>,
    json: bool,
) -> Result<()> {
    let cores = num_cpus::get_physical().max(1);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cores.clamp(2, 6))
        .enable_all()
        .build()
        .context("build Tokio runtime for SIP")?;

    match command {
        SipCommand::Serve {
            sip_bind,
            advertise,
            user,
            max_calls,
            allow_from,
            greeting,
            transfer_digit,
            transfer_target,
            record_dir,
            vcon_dir,
            max_call_secs,
            no_playout_buffer,
            echo,
            agent,
            model,
            api_key,
            command,
        } => {
            let stt = models.stt(stt_choice)?;
            let tts = models.phonon(voice_file, cores.min(8))?;
            let mut call_settings = settings;
            call_settings.mode = Mode::Open;
            call_settings.echo_cancelled = true;

            let (agent_name, factory): (String, Arc<dyn CallResponderFactory>) = if echo {
                ("Jimmy Echo".into(), EchoResponder::factory("You said:"))
            } else {
                let resolved = talk::resolve(
                    agent.or(default_agent).as_deref(),
                    &command,
                    model.or(default_agent_model).as_deref(),
                    api_key,
                )?;
                let name = resolved.name.clone();
                let f = Arc::new(TalkResponderFactory {
                    agent: resolved,
                    mode: call_settings.mode,
                    json,
                });
                (name, f)
            };

            let gw_cfg = SipGatewayConfig {
                username: user,
                bind_addr: sip_bind,
                advertised_addr: advertise,
                max_calls: max_calls.max(1),
                allow_from,
                playout_jitter_buffer: !no_playout_buffer,
                settings: call_settings,
                call: CallBridgeConfig {
                    agent_name,
                    greeting,
                    transfer_route: transfer_target.map(|uri| (transfer_digit, uri)),
                    record_dir,
                    vcon_dir,
                    max_duration: max_call_secs.map(Duration::from_secs),
                    ..CallBridgeConfig::default()
                },
                ..SipGatewayConfig::default()
            };

            runtime.block_on(async move {
                let gateway = SipGateway::bind(stt, tts, gw_cfg, factory).await?;
                let uri = gateway.local_uri().to_owned();
                let shutdown = gateway.shutdown_handle();
                if json {
                    let _ = print_json(&serde_json::json!({
                        "event": "sip.listening",
                        "local_uri": uri,
                    }));
                } else {
                    eprintln!("Jimmy SIP gateway listening on {uri} (Ctrl+C to stop)");
                }
                tokio::spawn(async move {
                    let _ = tokio::signal::ctrl_c().await;
                    shutdown.shutdown();
                });
                gateway.run().await
            })
        }

        SipCommand::Dial {
            target,
            local_port,
            user,
            registrar,
            account,
            password,
            greeting,
            record_dir,
            vcon_dir,
            max_call_secs,
            echo,
            agent,
            model,
            api_key,
            command,
        } => {
            let stt = models.stt(stt_choice)?;
            let tts = models.phonon(voice_file, cores.min(4))?;
            let mut call_settings = settings;
            call_settings.mode = Mode::Open;
            call_settings.echo_cancelled = true;

            let reg = match (registrar, account, password) {
                (Some(registrar_uri), Some(account), Some(password)) => Some(RegistrarConfig {
                    registrar_uri,
                    account,
                    password,
                }),
                (None, None, None) => None,
                _ => anyhow::bail!(
                    "When registering with a PBX, pass --registrar, --account, and --password together"
                ),
            };

            let (agent_name, responder): (String, Box<dyn CallResponder>) = if echo {
                ("Jimmy Echo".into(), Box::new(EchoResponder::new("You said:")))
            } else {
                let resolved = talk::resolve(
                    agent.or(default_agent).as_deref(),
                    &command,
                    model.or(default_agent_model).as_deref(),
                    api_key,
                )?;
                let name = resolved.name.clone();
                let r = Box::new(TalkCallResponder {
                    call_id: "outbound".into(),
                    remote_uri: target.clone(),
                    json,
                    agent: Some(resolved),
                    mode: call_settings.mode,
                    link: None,
                });
                (name, r)
            };

            let dial_cfg = SipDialConfig {
                username: user,
                local_port,
                local_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
                registrar: reg,
                settings: call_settings,
                call: CallBridgeConfig {
                    agent_name,
                    greeting,
                    record_dir,
                    vcon_dir,
                    max_duration: max_call_secs.map(Duration::from_secs),
                    ..CallBridgeConfig::default()
                },
                ..SipDialConfig::default()
            };

            runtime.block_on(async move {
                let summary = SipDialer::dial(&target, stt, tts, dial_cfg, responder).await?;
                if echo {
                    report_summary(&summary, json);
                }
                Ok(())
            })
        }

        SipCommand::Doctor => {
            let stt = models.stt(stt_choice)?;
            let tts = models.phonon(voice_file, cores.min(4))?;
            runtime.block_on(run_sip_doctor(stt, tts, json))
        }
    }
}

async fn run_sip_doctor(
    stt: SttEngine,
    tts: jimmy_phonon::Phonon,
    json: bool,
) -> Result<()> {
    let gw_port = pick_free_udp_port()?;
    let dial_port = pick_free_udp_port()?;
    let mut gw_cfg = SipGatewayConfig {
        username: "jimmy-gw".into(),
        bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), gw_port),
        media_ports: (24_000, 24_200),
        call: CallBridgeConfig {
            agent_name: "Jimmy SIP Doctor".into(),
            greeting: Some("Hello from Jimmy over SIP.".into()),
            max_duration: Some(Duration::from_secs(12)),
            ..CallBridgeConfig::default()
        },
        ..SipGatewayConfig::default()
    };
    gw_cfg.settings.endpoint_ms = 500;

    let mut gateway = SipGateway::bind(
        stt.clone(),
        tts.clone(),
        gw_cfg,
        EchoResponder::factory("Heard:"),
    )
    .await?;
    let target_uri = gateway.local_uri().to_owned();
    let shutdown = gateway.shutdown_handle();
    let mut summaries = gateway.take_summary_receiver();

    let server_task = tokio::spawn(async move { gateway.run().await });
    tokio::time::sleep(Duration::from_millis(250)).await;

    let mut dial_cfg = SipDialConfig {
        username: "jimmy-caller".into(),
        local_port: dial_port,
        media_ports: (24_300, 24_500),
        call: CallBridgeConfig {
            agent_name: "Jimmy Doctor Caller".into(),
            max_duration: Some(Duration::from_secs(8)),
            ..CallBridgeConfig::default()
        },
        ..SipDialConfig::default()
    };
    dial_cfg.settings.endpoint_ms = 500;

    let caller_summary = SipDialer::dial(
        &target_uri,
        stt,
        tts,
        dial_cfg,
        Box::new(jimmy_rvoip::FnResponder(|event, control: &CallControl| {
            if let CallEvent::Jimmy(jimmy_proto::ServerEvent::Final { transcript, .. }) = event
                && !transcript.text.trim().is_empty()
            {
                control.hangup(Some("doctor_verified".into()));
            }
        })),
    )
    .await?;

    shutdown.shutdown();
    let _ = server_task.await;
    let gw_summary = tokio::time::timeout(Duration::from_secs(3), summaries.recv())
        .await
        .ok()
        .flatten();

    let heard: Vec<String> = caller_summary
        .transcript
        .iter()
        .map(|t| t.text.clone())
        .collect();
    ensure!(
        !heard.is_empty(),
        "SIP loopback doctor did not transcribe greeting over RTP"
    );

    if json {
        print_json(&serde_json::json!({
            "status": "ok",
            "caller": caller_summary,
            "gateway": gw_summary,
        }))?;
    } else {
        println!(
            "SIP loopback OK ({} @ {} Hz, {:.2}s)\nCaller heard: {}",
            caller_summary.negotiated_codec,
            caller_summary.negotiated_rate_hz,
            caller_summary.duration_secs,
            heard.join(" | ")
        );
    }
    Ok(())
}

fn pick_free_udp_port() -> Result<u16> {
    let sock = std::net::UdpSocket::bind("127.0.0.1:0")?;
    Ok(sock.local_addr()?.port())
}

fn report_summary(summary: &CallSummary, json: bool) {
    if json {
        let _ = print_json(&serde_json::json!({
            "event": "call.ended",
            "summary": summary,
        }));
    } else {
        eprintln!(
            "[sip:{}] ended ({:.1}s, {} turns, {} barge-ins, {} @ {} Hz{})",
            summary.call_id,
            summary.duration_secs,
            summary.turns,
            summary.barge_ins,
            summary.negotiated_codec,
            summary.negotiated_rate_hz,
            summary
                .vcon_path
                .as_ref()
                .map(|p| format!(", vCon: {}", p.display()))
                .unwrap_or_default()
        );
    }
}
