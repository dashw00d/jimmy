//! Full-duplex per-call bridge connecting an `rvoip_sip::SessionHandle` to a
//! `jimmy_core::Session`.
use crate::{
    call::{
        CallBridgeConfig, CallCommand, CallControl, CallDirection, CallEvent, CallMediaQuality,
        CallResponder, CallSummary, DtmfEntry, Speaker, TranscriptEntry,
    },
    dsp::{BandLimitedResampler, CallRecorder, OutboundFrameQueue, RTP_FRAME_MS},
    vcon,
};
use anyhow::{Context, Result};
use chrono::Utc;
use jimmy_core::{Session, Settings, Stt, Tts};
use jimmy_proto::{ClientEvent, INPUT_RATE, OUTPUT_RATE, ServerEvent};
use rvoip_media_core::types::AudioFrame;
use rvoip_sip::SessionHandle;
use std::{
    path::PathBuf,
    sync::mpsc as std_mpsc,
    thread,
    time::{Duration, Instant},
};
use tokio::{
    sync::mpsc,
    time::{MissedTickBehavior, interval},
};

/// External SIP signaling events delivered into a running [`run_call_bridge`].
#[derive(Debug, Clone)]
pub enum BridgeSignal {
    /// Remote party sent an RFC 4733 DTMF digit.
    Dtmf(char),
    /// Remote party placed the call on hold (`true`) or resumed (`false`).
    RemoteHold(bool),
    /// Remote or transport layer ended the call with a reason string.
    Ended(String),
}

enum WorkerIn {
    Audio(Vec<i16>),
    Event(ClientEvent),
    Shutdown,
}

enum WorkerOut {
    Event(ServerEvent),
    Audio {
        generation: u64,
        samples_24k: Vec<i16>,
    },
    FlushAudio {
        generation: u64,
    },
}

/// Runs a full-duplex Jimmy voice session over an established SIP call until
/// hangup, remote teardown, or `config.max_duration`.
#[allow(clippy::too_many_arguments)]
pub async fn run_call_bridge<S, T>(
    handle: SessionHandle,
    direction: CallDirection,
    local_uri: String,
    remote_uri: String,
    stt: S,
    tts: T,
    mut settings: Settings,
    config: CallBridgeConfig,
    mut responder: Box<dyn CallResponder>,
    mut signals: mpsc::UnboundedReceiver<BridgeSignal>,
) -> Result<CallSummary>
where
    S: Stt + Send + 'static,
    T: Tts + Send + 'static,
{
    let started_at = Utc::now();
    let started_mono = Instant::now();
    let call_id = handle.id().to_string();

    let stream = handle
        .audio()
        .await
        .context("attach audio stream to SIP session")?;
    let (audio_tx, mut audio_rx) = stream.split();

    let negotiated = handle.negotiated_media().await.ok().flatten();
    let negotiated_codec = negotiated
        .as_ref()
        .map_or_else(|| "PCMU".into(), |m| m.codec.clone());
    let mut call_rate = negotiated
        .as_ref()
        .map(|m| m.clock_rate)
        .filter(|&r| r > 0)
        .unwrap_or(config.fallback_rate_hz.max(8_000));

    // Phone handsets perform their own echo cancellation, so open-mic barge-in
    // works cleanly over SIP. Inbound frames are band-limited resampled to
    // INPUT_RATE (16 kHz) before entering jimmy_core::Session.
    settings.echo_cancelled = true;
    settings.input_rate = INPUT_RATE;

    let (worker_tx, worker_rx) = std_mpsc::sync_channel::<WorkerIn>(256);
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<WorkerOut>();

    let worker_thread = thread::Builder::new()
        .name(format!("jimmy-sip-{call_id}"))
        .spawn(move || session_worker(stt, tts, settings, worker_rx, out_tx))
        .context("spawn Jimmy SIP session worker")?;

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<CallCommand>();
    let control = CallControl::new(cmd_tx);

    let mut in_resampler = BandLimitedResampler::new(call_rate, INPUT_RATE);
    let mut out_resampler = BandLimitedResampler::new(OUTPUT_RATE, call_rate);
    let mut rec_agent_resampler = BandLimitedResampler::new(OUTPUT_RATE, INPUT_RATE);
    let mut outbound_queue = OutboundFrameQueue::new(call_rate, 12);

    let mut recorder = match &config.record_dir {
        Some(dir) => {
            let safe_id = sanitize_filename(&call_id);
            let filename = format!("{}_{safe_id}.wav", started_at.format("%Y%m%dT%H%M%SZ"));
            let path = dir.join(filename);
            Some(CallRecorder::create(path, INPUT_RATE)?)
        }
        None => None,
    };

    responder.on_event(
        CallEvent::Connected {
            call_id: call_id.clone(),
            remote_uri: remote_uri.clone(),
            direction,
            negotiated_codec: negotiated_codec.clone(),
            negotiated_rate_hz: call_rate,
        },
        &control,
    );

    let mut greeting_pending = config.greeting.clone();
    let mut remote_on_hold = false;
    let mut speaking = false;
    let mut current_generation: u64 = 1;
    let _ = audio_tx.advance_generation(current_generation);
    let mut rtp_timestamp: u32 = 0;

    let mut turns: u32 = 0;
    let mut barge_ins: u32 = 0;
    let mut dtmf_events: Vec<DtmfEntry> = Vec::new();
    let mut transcript: Vec<TranscriptEntry> = Vec::new();
    let mut spoken_turn_buf = String::new();
    let mut spoken_turn_id = 0u32;
    let mut transferred_to: Option<String> = None;
    let mut end_reason: Option<String> = None;

    let mut pacer = interval(Duration::from_millis(u64::from(RTP_FRAME_MS)));
    pacer.set_missed_tick_behavior(MissedTickBehavior::Skip);

    let mut caller_pcm_16k = Vec::with_capacity(1_024);
    let mut tts_pcm_call = Vec::with_capacity(1_024);
    let mut tts_pcm_16k = Vec::with_capacity(1_024);

    loop {
        if let Some(max_dur) = config.max_duration
            && started_mono.elapsed() >= max_dur
        {
            end_reason = Some("max_duration_reached".into());
            let _ = handle.hangup().await;
            break;
        }

        tokio::select! {
            biased;

            // 1. Outbound 20 ms RTP pacer — drift-free real-time clock.
            _ = pacer.tick() => {
                if !remote_on_hold {
                    let (samples, _voiced) = outbound_queue.next_frame(speaking);
                    let len = samples.len() as u32;
                    let frame = AudioFrame::new(samples, call_rate, 1, rtp_timestamp);
                    rtp_timestamp = rtp_timestamp.wrapping_add(len);
                    let _ = audio_tx.try_send_generation(current_generation, frame);
                }
            }

            // 2. External SIP signaling (DTMF, remote hold/resume, BYE).
            sig = signals.recv() => {
                match sig {
                    Some(BridgeSignal::Dtmf(digit)) => {
                        dtmf_events.push(DtmfEntry {
                            timestamp: Utc::now(),
                            digit,
                        });
                        if config.interrupt_digits.contains(&digit) && (speaking || !outbound_queue.is_empty()) {
                            barge_ins += 1;
                            current_generation += 1;
                            outbound_queue.flush_for_barge_in();
                            out_resampler.reset();
                            let _ = audio_tx.advance_generation(current_generation);
                            let _ = worker_tx.try_send(WorkerIn::Event(ClientEvent::SpeakStop { turn: None }));
                        }
                        if let Some((route_digit, target)) = &config.transfer_route
                            && *route_digit == digit
                        {
                            transferred_to = Some(target.clone());
                            let _ = handle.transfer_blind(target).await;
                        }
                        responder.on_event(CallEvent::Dtmf(digit), &control);
                    }
                    Some(BridgeSignal::RemoteHold(held)) => {
                        remote_on_hold = held;
                        if held {
                            outbound_queue.flush_for_barge_in();
                            current_generation += 1;
                            let _ = audio_tx.advance_generation(current_generation);
                        }
                        responder.on_event(CallEvent::RemoteHold(held), &control);
                    }
                    Some(BridgeSignal::Ended(reason)) => {
                        end_reason = Some(reason);
                        break;
                    }
                    None => {
                        // Signal channel closed; wait for audio_rx teardown or hangup.
                    }
                }
            }

            // 3. Commands from CallResponder (speech, DTMF, hold, transfer, hangup).
            cmd = cmd_rx.recv() => {
                if let Some(cmd) = cmd {
                    match cmd {
                        CallCommand::Jimmy(event) => {
                            if let ClientEvent::SpeakAppend { text, turn } = &event {
                                if !text.is_empty() {
                                    if let Some(t) = turn {
                                        spoken_turn_id = *t;
                                    }
                                    spoken_turn_buf.push_str(text);
                                }
                            } else if matches!(event, ClientEvent::SpeakStop { .. } | ClientEvent::Cancel { .. }) {
                                flush_spoken_buf(&mut transcript, &mut spoken_turn_buf, spoken_turn_id);
                                current_generation += 1;
                                outbound_queue.flush_for_barge_in();
                                out_resampler.reset();
                                let _ = audio_tx.advance_generation(current_generation);
                            }
                            let _ = worker_tx.try_send(WorkerIn::Event(event));
                        }
                        CallCommand::TransferBlind(target) => {
                            transferred_to = Some(target.clone());
                            let _ = handle.transfer_blind(&target).await;
                        }
                        CallCommand::SendDtmf(digit) => {
                            let _ = handle.send_dtmf(digit).await;
                        }
                        CallCommand::Hold => {
                            remote_on_hold = true;
                            let _ = handle.hold().await;
                        }
                        CallCommand::Resume => {
                            remote_on_hold = false;
                            let _ = handle.resume().await;
                        }
                        CallCommand::Hangup(reason) => {
                            end_reason = reason.or_else(|| Some("local_hangup".into()));
                            let _ = handle.hangup().await;
                            break;
                        }
                    }
                }
            }

            // 4. Events and synthesized audio from the Jimmy Session worker thread.
            worker_msg = out_rx.recv() => {
                match worker_msg {
                    Some(WorkerOut::FlushAudio { generation }) => {
                        if generation > current_generation {
                            current_generation = generation;
                        } else {
                            current_generation += 1;
                        }
                        outbound_queue.flush_for_barge_in();
                        out_resampler.reset();
                        let _ = audio_tx.advance_generation(current_generation);
                    }
                    Some(WorkerOut::Audio { generation, samples_24k }) => {
                        if generation < current_generation || remote_on_hold {
                            continue;
                        }
                        tts_pcm_call.clear();
                        out_resampler.push(&samples_24k, &mut tts_pcm_call);
                        outbound_queue.push(&tts_pcm_call);
                        if let Some(rec) = &mut recorder {
                            tts_pcm_16k.clear();
                            rec_agent_resampler.push(&samples_24k, &mut tts_pcm_16k);
                            let _ = rec.push_agent(&tts_pcm_16k);
                        }
                    }
                    Some(WorkerOut::Event(event)) => {
                        match &event {
                            ServerEvent::Ready { .. } => {
                                if let Some(greeting) = greeting_pending.take() {
                                    let trimmed = greeting.trim().to_owned();
                                    if !trimmed.is_empty() {
                                        spoken_turn_buf.push_str(&trimmed);
                                        let _ = worker_tx.try_send(WorkerIn::Event(
                                            ClientEvent::SpeakAppend { text: trimmed, turn: None },
                                        ));
                                        let _ = worker_tx.try_send(WorkerIn::Event(
                                            ClientEvent::SpeakFlush { turn: None },
                                        ));
                                    }
                                }
                            }
                            ServerEvent::SpeakStart { turn, .. } => {
                                speaking = true;
                                spoken_turn_id = *turn;
                            }
                            ServerEvent::SpeakEnd { turn, reason } => {
                                speaking = false;
                                if *reason == jimmy_proto::EndReason::Cancelled {
                                    barge_ins += 1;
                                }
                                flush_spoken_buf(&mut transcript, &mut spoken_turn_buf, *turn);
                            }
                            ServerEvent::Final { turn, transcript: t } => {
                                let text = t.text.trim();
                                if !text.is_empty() {
                                    turns += 1;
                                    transcript.push(TranscriptEntry {
                                        timestamp: Utc::now(),
                                        speaker: Speaker::Remote,
                                        turn: *turn,
                                        text: text.to_owned(),
                                        language: (!t.language.is_empty()).then(|| t.language.clone()),
                                    });
                                }
                            }
                            _ => {}
                        }
                        responder.on_event(CallEvent::Jimmy(event), &control);
                    }
                    None => {
                        end_reason = Some("worker_stopped".into());
                        break;
                    }
                }
            }

            // 5. Inbound decoded RTP audio from the remote caller.
            inbound = audio_rx.recv() => {
                match inbound {
                    Some(frame) => {
                        if frame.samples.is_empty() {
                            continue;
                        }
                        if frame.sample_rate > 0 && frame.sample_rate != call_rate {
                            call_rate = frame.sample_rate;
                            in_resampler = BandLimitedResampler::new(call_rate, INPUT_RATE);
                            out_resampler = BandLimitedResampler::new(OUTPUT_RATE, call_rate);
                            outbound_queue = OutboundFrameQueue::new(call_rate, 12);
                        }
                        if remote_on_hold {
                            continue;
                        }
                        let mono = downmix_mono(&frame.samples, u32::from(frame.channels));
                        caller_pcm_16k.clear();
                        in_resampler.push(&mono, &mut caller_pcm_16k);
                        if let Some(rec) = &mut recorder {
                            let _ = rec.push_caller(&caller_pcm_16k);
                        }
                        if !caller_pcm_16k.is_empty() {
                            let _ = worker_tx.try_send(WorkerIn::Audio(caller_pcm_16k.clone()));
                        }
                    }
                    None => {
                        end_reason.get_or_insert_with(|| "remote_hangup".into());
                        break;
                    }
                }
            }
        }
    }

    flush_spoken_buf(&mut transcript, &mut spoken_turn_buf, spoken_turn_id);
    audio_tx.close_and_flush();
    let _ = worker_tx.send(WorkerIn::Shutdown);
    let _ = tokio::task::spawn_blocking(move || {
        let _ = worker_thread.join();
    })
    .await;

    let ended_at = Utc::now();
    let duration_secs = started_mono.elapsed().as_secs_f64();

    let recording_path: Option<PathBuf> = if let Some(rec) = recorder {
        rec.finish().ok().map(|(path, _)| path)
    } else {
        None
    };

    let media_quality = handle.media_quality().await.map(|q| CallMediaQuality {
        packets_sent: q.packets_sent,
        packets_received: q.packets_received,
        packets_lost: q.packets_lost,
        packet_loss_percent: q.packet_loss_percent,
        jitter_ms: q.jitter_ms,
        mos: q.mos,
        rtt_ms: q.rtt_ms,
    });

    let mut summary = CallSummary {
        call_id,
        direction,
        local_uri,
        remote_uri,
        agent_name: config.agent_name,
        started_at,
        ended_at,
        duration_secs,
        negotiated_codec,
        negotiated_rate_hz: call_rate,
        turns,
        barge_ins,
        outbound_frames: outbound_queue.frames_sent(),
        outbound_underruns: outbound_queue.underruns(),
        dtmf_events,
        transcript,
        transferred_to,
        end_reason,
        media_quality,
        recording_path,
        vcon_path: None,
    };

    if let Some(vcon_dir) = &config.vcon_dir
        && let Ok(path) = vcon::write_vcon(vcon_dir, &summary)
    {
        summary.vcon_path = Some(path);
    }

    responder.on_event(CallEvent::Ended(Box::new(summary.clone())), &control);
    Ok(summary)
}

fn session_worker<S: Stt, T: Tts>(
    stt: S,
    tts: T,
    settings: Settings,
    rx: std_mpsc::Receiver<WorkerIn>,
    tx: mpsc::UnboundedSender<WorkerOut>,
) {
    let mut session = Session::new(stt, tts, settings);
    let mut generation: u64 = 1;
    let mut last_key = (session.turn(), session.playback_revision());
    let mut pcm_out = [0i16; 480];

    // Emit initial SessionReady immediately.
    while let Some(event) = session.poll() {
        if tx.send(WorkerOut::Event(event)).is_err() {
            return;
        }
    }

    loop {
        let timeout = if session.is_speaking() {
            Duration::from_millis(4)
        } else {
            Duration::from_millis(12)
        };

        match rx.recv_timeout(timeout) {
            Ok(WorkerIn::Shutdown) | Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            Ok(WorkerIn::Audio(samples)) => session.push_audio(&samples),
            Ok(WorkerIn::Event(event)) => session.push_event(event),
            Err(std_mpsc::RecvTimeoutError::Timeout) => {}
        }

        // Drain any additional queued messages quickly before pulling audio.
        for _ in 0..32 {
            match rx.try_recv() {
                Ok(WorkerIn::Shutdown) | Err(std_mpsc::TryRecvError::Disconnected) => return,
                Ok(WorkerIn::Audio(samples)) => session.push_audio(&samples),
                Ok(WorkerIn::Event(event)) => session.push_event(event),
                Err(std_mpsc::TryRecvError::Empty) => break,
            }
        }

        let key = (session.turn(), session.playback_revision());
        if key != last_key {
            if key.1 != last_key.1 {
                generation += 1;
                if tx.send(WorkerOut::FlushAudio { generation }).is_err() {
                    return;
                }
            }
            last_key = key;
        }

        while let Some(event) = session.poll() {
            if tx.send(WorkerOut::Event(event)).is_err() {
                return;
            }
        }

        for _ in 0..8 {
            let count = session.pull_audio(&mut pcm_out);
            let new_key = (session.turn(), session.playback_revision());
            if new_key != last_key {
                if new_key.1 != last_key.1 {
                    generation += 1;
                    if tx.send(WorkerOut::FlushAudio { generation }).is_err() {
                        return;
                    }
                }
                last_key = new_key;
            }
            while let Some(event) = session.poll() {
                if tx.send(WorkerOut::Event(event)).is_err() {
                    return;
                }
            }
            if count == 0 {
                break;
            }
            if tx
                .send(WorkerOut::Audio {
                    generation,
                    samples_24k: pcm_out[..count].to_vec(),
                })
                .is_err()
            {
                return;
            }
        }
    }
}

fn flush_spoken_buf(transcript: &mut Vec<TranscriptEntry>, buf: &mut String, turn: u32) {
    let text = buf.trim().to_owned();
    buf.clear();
    if !text.is_empty() {
        transcript.push(TranscriptEntry {
            timestamp: Utc::now(),
            speaker: Speaker::Jimmy,
            turn,
            text,
            language: Some("en".into()),
        });
    }
}

fn downmix_mono(samples: &[i16], channels: u32) -> Vec<i16> {
    if channels <= 1 {
        return samples.to_vec();
    }
    let ch = channels as usize;
    samples
        .chunks_exact(ch)
        .map(|frame| {
            let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
            (sum / ch as i32) as i16
        })
        .collect()
}

fn sanitize_filename(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
