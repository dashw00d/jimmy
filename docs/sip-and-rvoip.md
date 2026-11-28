# Jimmy + rvoip: SIP Telephony, vCon Call Records, and `rvoip-harness` Providers

`jimmy-rvoip` connects Jimmy's local offline voice engines (**Whistle** STT + **Phonon 31m** TTS + `jimmy-core` turn state machine) with [`rvoip`](https://github.com/eisenzopf/rvoip)'s pure-Rust SIP/RTP/SRTP stack and voice-AI harness.

`jimmy-core` stays synchronous, zero-I/O, and Wasm-clean. Default `jimmy` builds carry zero `rvoip` dependencies; enable SIP telephony in the CLI with `--features sip`.

## Architecture

```text
Remote SIP Phone / PBX / Trunk (UDP/TCP/TLS + RTP/SRTP, 8/16/48 kHz)
                          │
                     rvoip-sip (CallbackPeer / Endpoint)
                          │  AudioFrame (20 ms) + RFC 4733 DTMF + Hold/Transfer
                          ▼
               jimmy-rvoip::bridge::CallBridge
       ┌──────────────────┴──────────────────┐
       │ Inbound                             │ Outbound (20 ms drift-free pacer)
       │ 4th-order Butterworth + Resampler   │ 4th-order Butterworth + Resampler
       │ (call rate -> 16 kHz)               │ (24 kHz -> call rate)
       │ + stereo WAV recorder (Left)        │ + smooth 5 ms barge-in fade-out
       │                                     │ + AudioSender::advance_generation
       ▼                                     │ + stereo WAV recorder (Right)
  jimmy_core::Session (dedicated OS thread) ─┘
       │  Whistle STT (16 kHz) + Phonon TTS (24 kHz)
       │  echo_cancelled = true (handset AEC -> natural open-mic barge-in)
       ▼
  CallResponder (Codex / Claude / Ollama / OpenAI HTTP / shell / custom Rust)
       │
       ▼  on call end
  CallSummary + Stereo WAV + IETF vCon 0.4.0 JSON (SHA-256 hashed recording)
```

## CLI usage (`--features sip`)

Build Jimmy with SIP support:

```sh
cargo build --release -p jimmy --features sip
```

### 1. Run the offline SIP + RTP loopback self-test

Dials a local SIP gateway on `127.0.0.1`, speaks a greeting with real Phonon over real 8 kHz G.711 RTP, transcribes it on the caller side with real Whistle, and reports negotiated codec, latency, and recognized text:

```sh
target/release/jimmy sip doctor
target/release/jimmy sip doctor --json
```

### 2. Answer inbound SIP calls with any agent

```sh
# Answer sip:jimmy@127.0.0.1:5060 with Claude, a greeting, operator transfer on '0',
# stereo WAV recording, and IETF vCon 0.4.0 call logs:
target/release/jimmy sip serve claude \
  --sip-bind 127.0.0.1:5060 \
  --greeting "Hey, this is Jimmy. How can I help?" \
  --transfer-digit 0 \
  --transfer-target sip:operator@127.0.0.1:5080 \
  --record-dir ./calls/wav \
  --vcon-dir ./calls/vcon

# Or use Codex, Ollama, an OpenAI-compatible URL, a shell command, or --echo:
target/release/jimmy sip serve ollama --model llama3.2
target/release/jimmy sip serve --echo --json
```

During a call:
- **Voice barge-in** works naturally (remote handset handles echo cancellation; `AudioSender::advance_generation` synchronously flushes queued RTP frames and `OutboundFrameQueue` applies a 5 ms fade-out so callers hear no click).
- **DTMF `*` or `#`** interrupts speech immediately.
- **DTMF `0`** (or `--transfer-digit`) blind-transfers the caller via RFC 3515 `REFER` when `--transfer-target` is set.
- Excess calls past `--max-calls` are rejected cleanly with SIP `486 Busy Here`; callers outside `--allow-from` get `403 Caller not allowed`.

### 3. Place an outbound SIP call

```sh
# Direct SIP URI
target/release/jimmy sip dial sip:alice@127.0.0.1:5080 claude \
  --greeting "Hi Alice, Jimmy calling with your build summary."

# Through a registered PBX / SIP trunk
target/release/jimmy sip dial 1002 ollama \
  --registrar sips:pbx.example.com:5061 \
  --account 1001 \
  --password "$SIP_PASSWORD"
```

## Using Jimmy inside `rvoip::Orchestrator` (`rvoip-harness`)

`jimmy-rvoip` also exposes native implementations of `rvoip-harness` traits so any `rvoip` application (SIP, WebRTC, or UCTP) can use Jimmy as a zero-API-cost local voice engine:

- `JimmyAsrProvider` (`rvoip_harness::AsrProvider` + `AsrStream`): wraps `jimmy_core::Session` + Whistle (adaptive VAD, streaming partials, finals, hallucination filtering, automatic resampling).
- `JimmyTtsProvider` (`rvoip_harness::TtsProvider` + `TtsPlayback`): wraps Phonon, emitting native 24 kHz `TtsAudioFormat::PcmS16Le { sample_rate_hz: 24_000 }` (or resampling to `request.sample_rate_hz`) with immediate cooperative `cancel()`.
- `JimmyAiSessionFactory` (`rvoip_harness::InProcessAiSessionFactory` + `InProcessAiSession`): mounts a full `jimmy_core::Session` directly onto `rvoip_harness::InProcessAiAdapter` (16 kHz mono `pcm_s16le` boundary, full `Paused` / `Running` / `Stopped` lifecycle acknowledgement).

## Running tests

```sh
cargo test -p jimmy-rvoip
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p jimmy --features sip --all-targets -- -D warnings
```
