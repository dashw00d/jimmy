<div align="center">

<img src="crates/jimmy/assets/jimmy-icon.png" alt="Jimmy Logo" width="180" />

# Jimmy

### Always-on, zero-config local voice assistant, thought-capture daemon & Plexa operator

[![Latest Release](https://img.shields.io/github/v/release/dashw00d/jimmy?label=release&color=22c55e)](https://github.com/dashw00d/jimmy/releases/latest)
[![Build and test](https://github.com/dashw00d/jimmy/actions/workflows/check.yml/badge.svg)](https://github.com/dashw00d/jimmy/actions/workflows/check.yml)
[![VRAM: 0 MB](https://img.shields.io/badge/GPU%20VRAM-0%20MB%20(CPU%20Only)-0ea5e9)](README.md#how-it-works)
[![Backends](https://img.shields.io/badge/AI%20CLIs-Claude%20Code%20%7C%20Codex%20%7C%20OpenCode%20%7C%20Agy%20%7C%20Plexa-f59e0b)](#zero-config-onboarding)
[![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-64748b)](#install)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

[Download Latest Release](https://github.com/dashw00d/jimmy/releases/latest) · [Tray Icon Guide](#system-tray--status-guide) · [Meeting Recorder](#meeting-recorder) · [Zero-Config Onboarding](#zero-config-onboarding) · [Features](#features) · [CLI & Server](#usage-examples)

</div>

---

**Jimmy is a 100% local, CPU-only voice assistant and hands-free AI operator written in Rust.** Say **"Hey Jimmy"** from bed or while gaming (or hold **Mouse 3** to push-to-talk), and Jimmy transcribes locally with **NVIDIA Parakeet TDT 0.6B INT8** (0 MB GPU VRAM), speaks replies locally with **Phonon 31m**, and seamlessly drives whichever AI CLI you already have installed — **Claude Code** (defaults to **Sonnet**), **Codex**, **OpenCode**, **Antigravity (Agy)**, or full multi-session **Plexa** orchestration.

<div align="center">

![Jimmy System Tray — Glanceable Traffic-Light Status](docs/assets/tray-states-banner.png)

</div>

## Zero-Config Onboarding

Just install and open Jimmy — no API keys, no config files, no terminal required:

1. **Auto-detects your installed AI CLI** on startup:
   - **Claude Code installed:** Automatically picks **Claude Code on Sonnet** in Standalone Assistant mode, greets you aloud on first launch, and starts listening immediately.
   - **Codex or OpenCode installed:** Automatically connects using your existing login & default model.
   - **Plexa + Agy installed:** Automatically launches the full 24/7 **Plexa Voice Operator** (multi-session routing, swarms, proactive finished / needs-you updates, and unresolved go-ahead tracking).
2. **Live tray switcher:** Right-click the Jimmy tray icon anytime on Windows or Linux to switch **Assistant Backend**, **Assistant Model**, listening mode, pause tolerance, audio cues, or **Keep Awake**.
3. **Zero GPU VRAM:** Both Parakeet STT and Phonon TTS download automatically on first launch and run strictly on CPU so your GPU stays free for games and local ML models.

## System Tray & Status Guide

Jimmy's traffic-light tray icon answers **"Can I talk right now?"** at a glance — even at 24px in your taskbar — and layers concurrent badges cleanly without mystery dots:

| Icon | State | What It Means |
| :---: | :--- | :--- |
| <img src="docs/assets/tray-standby.png" width="44" alt="Standby" /> | **Standby** | Calm slate gray — say **"Hey Jimmy"** or hold **Mouse 3** (middle-click) to talk. |
| <img src="docs/assets/tray-talk-now.png" width="44" alt="Talk Now" /> | **TALK NOW** | Bright green — wake word active, mid-sentence pause, or 12s follow-up window open. Just talk! |
| <img src="docs/assets/tray-hearing.png" width="44" alt="Hearing You" /> | **Hearing You** | Green + `\|‖\|` bars — actively picking up your voice; plays a soft courtesy *boop* ~0.6s after you pause so you know your chunk was transcribed. |
| <img src="docs/assets/tray-thinking.png" width="44" alt="Thinking" /> | **Thinking** | Warm amber + `•••` — Voice Jimmy is routing or preparing your spoken answer. |
| <img src="docs/assets/tray-speaking.png" width="44" alt="Speaking" /> | **Speaking** | Sky blue + `•))` — Jimmy is speaking aloud. Say **"Jimmy"** or **"stop"** to interrupt; Jimmy keeps track of the word it was at. |
| <img src="docs/assets/tray-multi.png" width="44" alt="Multi-State" /> | **Concurrent Badges** | Red top-left `●` = recording meeting (mic + system audio); Gold bottom-right `▸` = background **Action Jimmy** executing a queued task; Orange bottom-left `!` = paused speech or unresolved go-ahead waiting on you. |
| <img src="docs/assets/tray-muted.png" width="44" alt="Mic Muted" /> | **Mic Muted** | Red slash — mic off. Toggle anytime with **`Ctrl+Alt+M`** or left-clicking the tray icon. |

## Companion App

```sh
jimmy app
```

This opens one window for all of your agent sessions. While `jimmy plaud` runs, the window, your voice and `jimmy chat` in a terminal are the same Jimmy with the same conversation. Without it, `jimmy app` starts a Jimmy that only reads and writes, and the voice daemon takes over the open window when it starts.

- **Needs you** collects every question, plan and permission prompt your sessions are waiting on, with buttons to answer them in place. A card says so when a yes would push, deploy, delete or the like.
- **Sessions** are listed by project with what each is doing. Open one to read its conversation, watch its screen, or see the files it changed.
- **Messages to a session** go straight to it. No assistant reads or rewords them, and the app shows whether the session started on it, read it in the middle of other work, or still has it waiting. *Interrupt and send* stops the current turn first.
- **Messages to Jimmy** are for questions and work across sessions, like speaking to it.

When you ask Jimmy to pass something on, it says what became of it. "Session 56 is working on it" means the agent began a turn with your message. If the agent is busy, for example with a long command that a stop doesn't end, Jimmy says that your message is waiting and tells you when the agent starts on it.

Press `?` in the app for its keyboard shortcuts.

The app can do anything you can do to your agents, so it only listens on this computer (port 7777, change it with `--app-port`, turn it off with `--no-app`). Every request needs a secret that is stored for your user only, and requests from other websites are refused. `jimmy app --link` prints a link that opens the app once, for a second browser.

Sessions come from Plexa. Other tools can be added behind the `AgentSource` trait in [agents.rs](crates/jimmy/src/agents.rs).

## Meeting Recorder

Record 1-on-1 Discord calls, Zoom/Meet sessions, or quick voice syncs hands-free with automatic dual-track speaker separation (your microphone vs. computer audio) and structured Markdown notes:

- **Start recording:** Say **"Hey Jimmy, start meeting"** (or **"start meeting with Alex"**, **"record this conversation"**, **"record this call"**), or click **Start Meeting Recording** in the system tray menu.
- **Captures both sides cleanly:** Records your echo-cancelled microphone (`You` → `mic.wav`) and incoming computer/Discord loopback audio (`Other` or named participant → `system.wav`) simultaneously on **Linux (PipeWire)** and **Windows (WASAPI)**, keeping tracks time-aligned even if you mute your mic mid-call.
- **Stays quiet during the call:** Displays a crimson top-left **`●`** REC badge on the tray icon and automatically holds proactive updates, Action Jimmy announcements, and reminders so Jimmy never talks over your meeting.
- **Stop & auto-summarize:** Say **"Hey Jimmy, stop meeting"** (or **"stop recording"** / tray menu). Jimmy finalizes a stereo `mixed.wav` (Left = `You`, Right = `Other`), transcribes both tracks offline on **CPU with Parakeet TDT 0.6B** (0 MB VRAM, deduplicating any speaker bleed), and saves a timestamped **`meeting.md`** + **`meeting.json`** with title, executive summary, key points, decisions, action items, open questions, and `[MM:SS]` diarized transcript under `~/.local/share/jimmy/notes/meetings/<id>/` (`%LOCALAPPDATA%\jimmy\notes\meetings\<id>\` on Windows) before reading a quick spoken recap aloud.

```sh
jimmy notes meetings              # list recorded meetings
jimmy notes meetings --show last  # print the latest Markdown meeting note
```

## Install

### Windows (Official Installer + Auto-Updates)

Download and run **`Jimmy-Setup-x86_64.exe`** from [GitHub Releases](https://github.com/dashw00d/jimmy/releases/latest) (no admin prompt required — installs per-user with Start Menu / optional Desktop & Sign-in shortcuts, native Windows system tray icon, global hotkeys, and **automatic SHA-256 verified background updates**). Voice models download automatically on first launch.

Or install the CLI via PowerShell:

```powershell
irm https://raw.githubusercontent.com/dashw00d/jimmy/main/scripts/install.ps1 | iex
```

### Linux / macOS

```sh
curl -fsSL https://raw.githubusercontent.com/dashw00d/jimmy/main/scripts/install.sh | sh
```

This downloads the latest release for Linux or macOS, checks its SHA-256, and installs `jimmy` to `~/.local/bin`. Run `jimmy` to start right away, `jimmy pull` to pre-fetch voice models, `jimmy update` to check/install new releases, or `jimmy service install --keep-awake` on Linux for 24/7 systemd background operation.

## Features

- **Zero-VRAM CPU Speech-to-Text:** NVIDIA **Parakeet TDT 0.6B INT8 ONNX** (~20–25x real-time on modern CPUs) with streaming AGC for both quiet across-the-room and close-mic speech, SNR-adaptive Wiener denoising, word timestamps, and hotword boosting (`--stt parakeet` / `parakeet-v3` default, `parakeet-v2` English-only, or legacy Cactus Whistle via `--features whistle`).
- **Two-Agent Decoupled Architecture (Voice Jimmy + Action Jimmy):** A fast, tool-free **Voice Jimmy** stays free to converse with you while an independent background **Action Jimmy** executes shell, file, skill, or Plexa tasks strictly sequentially in a FIFO queue so nothing you say is ever dropped.
- **Natural Hands-Free UX:** Instant `"Hey Jimmy"` wake reply (customizable `--wake` names + local `<name> repeat`), generous 4s pause tolerance with a **~0.6s post-speech courtesy bleep**, 12s follow-up window, safe non-F-key global hotkeys (**`Ctrl+Alt+M`** mute, **Hold `Mouse3`** push-to-talk), and word-level interruption resume.
- **24/7 Plexa Voice Operator + Standalone Assistant:** Automatically connects to **Plexa** when installed (live session routing, `/swarm` launches, SHA-256 deduplicated proactive finished/`needs_you` updates, unresolved go-ahead reminders) or runs cleanly in **Standalone Assistant** mode with **Claude Code (`sonnet`)**, **Codex**, **OpenCode**, or **Agy**.
- **Echo Cancellation & Bluetooth Smarts (Linux):** Built-in **PipeWire WebRTC AEC3** with automatic Bluetooth A2DP play-delay calibration cancels TV, game, and speaker audio out of your mic, plus automatic fallback when a Bluetooth headset is in playback-only A2DP mode.
- **Dual-Track Meeting Recorder (`"Hey Jimmy, start meeting"`):** Simultaneously captures your microphone (`You`) and computer/Discord loopback audio (`Other`) on Linux (PipeWire) and Windows (WASAPI), stays quiet during calls with a crimson **`●`** tray badge, transcribes offline on CPU with bleed deduplication, and saves structured Markdown + JSON summaries, action items, and WAV tracks (`jimmy notes meetings`).
- **Local Thought Vault & Action Log (`jimmy notes`):** Saves every spoken turn as WAV + JSON + Markdown under `~/.local/share/jimmy/notes` (`%LOCALAPPDATA%\jimmy\notes` on Windows) alongside a persistent `action-log.jsonl` and `unresolved.json` tracker.
- **Native Tray & Keep Awake:** Windows Win32 and Linux KDE Plasma system tray apps with live backend/model switching, mute/cue toggles, and optional **Keep Awake** (`--keep-awake`, 1px virtual mouse nudge every 60s).
- **Text-to-speech** with **Phonon 31m** (24 kHz English, custom voices via `--voice-file`, speed 0.5–2.0x).
- **Voice Gateway, Server, Browser & SIP:** Also works as a JSONL sidecar (`jimmy pipe`), WebSocket `/v1/stream` + OpenAI-compatible HTTP server (`jimmy serve`), browser WebAssembly Worker (`jimmy-web`), Rust library (`jimmy-core`), and optional SIP/RTP telephony gateway (`--features sip`, see [docs/sip-and-rvoip.md](docs/sip-and-rvoip.md)).

![Terminal session: jimmy say writes a WAV file, jimmy transcribe reads it back as text and as JSON](docs/screenshots/cli-say-transcribe.png)

## Quick start

To build from source instead, use Rust 1.99 or later. On Debian or Ubuntu, install the ALSA headers first (LLVM 21 `libc++` is only needed if building with `--features whistle`):

```sh
sudo apt-get install -y libasound2-dev
```

Then build and try it:

```sh
cargo build --locked --release -p jimmy
target/release/jimmy pull                      # download and verify Parakeet TDT 0.6B INT8 + Phonon
target/release/jimmy say "Hello from Jimmy." -o hello.wav
target/release/jimmy transcribe hello.wav
target/release/jimmy doctor --json             # full synthesis and transcription self-test
target/release/jimmy plaud                     # local Plaud mode: say "Hey Jimmy" to route thoughts to Plexa
target/release/jimmy notes list                # inspect local Plaud vault & inbox notes
target/release/jimmy notes meetings            # list recorded dual-track meetings & summaries
target/release/jimmy talk                      # say "Hey Jimmy", then ask a question
target/release/jimmy serve --bind 127.0.0.1:7071
```

`jimmy talk` needs a microphone, speakers, and an agent (Codex CLI, Claude Code CLI, or Ollama). Run `jimmy devices` to list capture and playback devices.

![Output of jimmy --help listing the talk, say, transcribe, listen, pipe, serve, pull, doctor, voices, and devices commands](docs/screenshots/cli-help.png)

### Build details

Linux needs the CPAL ALSA development package and LLVM 21 or newer C++ and C++ ABI static libraries. Set `JIMMY_CXX_LIB_DIR` if those archives are outside the standard LLVM directory. The x64 Linux and Windows builds target x86-64-v3, which includes AVX2.

Windows uses the Rust `x86_64-pc-windows-gnullvm` target with LLVM-MinGW. Set the Cargo linker to the toolchain's `x86_64-w64-mingw32-clang` and `JIMMY_CXX_LIB_DIR` to its `x86_64-w64-mingw32/lib` directory. Intel macOS embeds the vendor's dylib from its macOS wheel. The other supported builds link the vendor archive. See the [build matrix](.github/workflows/check.yml).

`cargo install --locked --path crates/jimmy` installs from this workspace. Release packaging includes a shell installer, a PowerShell installer, a Homebrew formula generator, and SBOM and checksum generation. See [scripts](scripts).

Models download to the user cache on first use. `--model-dir DIR` uses only local files. Put `whistle.cact` at the root and a Phonon checkpoint under `phonon/`. `jimmy pull --json` reports the cache directory. For an offline executable, set `JIMMY_BUNDLE_DIR` to the absolute path of that pinned cache and build with `--features bundled`. Bundled builds populate the cache from embedded assets. `JIMMY_CACTUS_ARTIFACTS` can point the build script to a local copy of the pinned Cactus runtime artifact tree.

Flags take precedence over `JIMMY_*` variables and `jimmy.toml`. `jimmy --help` lists the settings. Use `--voice-file path.safetensors` to load a custom voice and `jimmy voices` to list names. Voice defaults to the English checkpoint's own default. Rates from 0.5 to 2 are applied to the PCM stream, which changes pitch with speed.

## Usage examples

Transcribe a WAV file to text, or to JSON with word timings:

```sh
jimmy transcribe meeting.wav
jimmy transcribe meeting.wav --json --keyword Whistle,Phonon
```

Synthesize speech to a file, or from standard input:

```sh
echo "Build finished." | jimmy say -o done.wav
jimmy say "Slower and lower." --rate 0.8
```

Run the server and call it over HTTP. Speech takes JSON with `input`, optional `voice`, optional `speed`, and `response_format` of `wav` or `pcm`. Transcription takes a multipart WAV file.

```sh
jimmy serve --bind 127.0.0.1:7071

curl -s http://127.0.0.1:7071/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"input":"The build finished with no errors.","response_format":"wav"}' -o speech.wav
curl -s http://127.0.0.1:7071/v1/audio/transcriptions -F file=@speech.wav -F response_format=text
```

![Terminal session: jimmy serve running, curl synthesizing a WAV from text and transcribing it back through the HTTP endpoints](docs/screenshots/http-api.png)

Stream over a WebSocket. The server sends `session.ready` first, then JSON control events and binary audio frames (details under [Interfaces and protocol](#interfaces-and-protocol)):

![WebSocket trace: session.ready, session.configure, speak.append, speak.flush, speak.start, binary PCM audio frames, speak.end](docs/screenshots/websocket-session.png)

The screenshots above are real output from the release binary. `scripts/screenshots.py` regenerates them.

## How it works

```text
microphone / AEC3 --> Streaming AGC + VAD --> Parakeet TDT 0.6B INT8 (CPU) --> transcript & wake match
                                                                                      |
                     Voice Jimmy (fast chat) ---> FIFO Queue ---> Action Jimmy (tools / Plexa)
                                 |
text to speak --------------> Phonon 31m (CPU TTS) --> 24 kHz PCM16 audio
```

- **Parakeet TDT 0.6B INT8** (speech-to-text, 0 MB VRAM) and **Phonon 31m** (text-to-speech) run strictly on CPU (with optional legacy Whistle via `--features whistle`). Pinned versions, revisions, and licenses are in [THIRD_PARTY.md](THIRD_PARTY.md).
- Jimmy implements the full real-time voice layer itself: WebRTC AEC3 speaker cancellation, streaming AGC, voice activity detection, wake matching, post-speech courtesy bleep, follow-up windows, and word-level interruption resume.
- The workspace is split into crates: `jimmy-proto` (the wire protocol), `jimmy-core` (the session state machine, AGC, and VAD), `jimmy-parakeet`, `jimmy-plaud` (multi-backend Voice + Action Jimmy, CLI auto-detection, Plexa operator, vault, action log, and unresolved tracker), `jimmy-phonon`, `jimmy-audio` (capture, PipeWire AEC3, playback, WAV), `jimmy-whistle` (optional legacy STT), `jimmy-rvoip` (optional SIP gateway), `jimmy-web` (WebAssembly), and `jimmy` (CLI, system tray, hotkeys, self-updater, and server).
- `web/` holds the `jimmy-web` npm package. See the [design notes](Jimmy%20build%20plan.md) for the reasoning behind these choices.

## Requirements

- Rust 1.99 or later to build from source. Release downloads need no toolchain.
- Linux: the ALSA development package and LLVM 21 or newer libc++ and libc++abi. x86-64 builds target x86-64-v3 (AVX2).
- Disk space for the models: Whistle 16.9 MB and Phonon 31m 64.5 MB.
- For `jimmy talk`: a microphone, speakers, and Codex CLI, Claude Code CLI, Ollama, an OpenAI-compatible server, or your own program.
- For `jimmy-web`: a secure browser context with Wasm SIMD, and Node 22 or later to build.

## Wake replies

Run `jimmy talk` or `jimmy listen`, say “Hey Jimmy,” and pause. Jimmy rotates through “What's up?”, “How can I help?”, “Go ahead,” and “I'm here” after the default 600 ms silence timeout. Phonon speaks the greeting locally. By default, you have eight seconds after the greeting to ask your question without repeating the wake phrase. If you say “Hey Jimmy, what's the weather?” in one breath, Jimmy transcribes the question directly. `jimmy talk` sends the question to an agent. With `jimmy listen` or the other interfaces, the caller answers.

Use `jimmy listen --wake-reply=false` to keep wake mode silent. Sidecar, WebSocket, and browser clients can set `wake_reply: false` in `session.configure` to supply their own greeting. The option applies in wake mode. Without a spoken reply, Jimmy keeps the turn open for up to 3 seconds of silence after a standalone “Hey Jimmy”, so “Hey Jimmy … what's going on?” arrives as one `transcript.final`. If no command follows, the turn ends with an empty `transcript.final`, the signal to play your own greeting.

The wake phrase is matched anywhere in what Jimmy hears, so “Um, hey Jimmy, …” or a retry right after other speech still wakes it. Words before the phrase are dropped.

## Who Jimmy listens to

`jimmy plaud` listens all day, often next to a speaker that plays its own voice. These are the rules it goes by:

| When | What Jimmy reacts to |
| --- | --- |
| Quiet | “Hey Jimmy”, or push-to-talk |
| Jimmy is talking | Its name alone, “hey Jimmy”, a request to stop (“stop”, “hold on”, “wait a second”), or push-to-talk. Anything else lets it finish. |
| Right after it answered you | Your next words, without a wake phrase |
| Right after it told you something unprompted | Its name alone, for 12 seconds. News never opens the microphone by itself. |

With another wake phrase the name is its last word, so `--wake "hey nova"` answers to “Nova”. “Stop” drops what Jimmy was saying. “Hold on” pauses it.

Jimmy also learns the sound of your voice from your own recordings, and then ignores a television or another person when it waits for your answer. Everybody can still wake it with the full phrase. The voice profile is one file next to your notes, it never leaves the computer, and nothing else uses it. `jimmy voice status` shows it, `jimmy voice learn` learns it again, `jimmy voice forget` deletes it, and `--no-voice-match` turns this off. The model is [WeSpeaker](https://github.com/wenet-e2e/wespeaker) CAM++, trained on VoxCeleb and licensed under CC BY 4.0. Jimmy fetches it (29 MB) the first time.

When Jimmy did not react, or stopped by itself, its log says why: `journalctl --user -u jimmy-plaud | grep -E 'did not wake|ignored|interrupted by'`.

A host with its own updates can send `speak.announce` to get the same behavior. It is refused with a cancelled `speak.end` while the user is talking.

## What Jimmy asks you first

Some things can't be undone: a push, a merge, a release, a deploy, deleting, throwing away work, closing sessions, spending money, using credentials, and messages other people will read. Jimmy checks for these in code, on everything it sends to a session, every prompt it answers and every command it runs. It doesn't leave that to a model's judgment.

- It goes ahead when you named the thing yourself: “Jimmy, tell session five to push”. Approving “push” does not approve “deploy”.
- Otherwise it holds the action and tells you what it would do. Say **“Jimmy, confirm”**, or use the card in the companion app. A plain “yes” is not enough, and neither is a voice it can't place. “Never mind” drops it, and after 10 minutes it lapses.
- `jimmy notes approvals` lists what is being held.

Auto-pilot answers routine prompts and nudges agents that stop early. It is off until you turn it on, stays the way you left it after a restart, and leaves everything above to you.

This prevents mistakes. It is not a sandbox: Claude Code and Antigravity run each command past Jimmy first, but Codex and OpenCode have no such hook, so a command they start by its full path isn't checked. Agents you talk to directly in Plexa follow their own permission settings.

## Playback on your speakers

`jimmy talk`, `jimmy pipe` and `jimmy say` play through the default output device. Phonon makes speech at roughly the speed it is spoken, and slower on a busy machine, so Jimmy does not play each sample the moment it exists:

- Synthesis runs ahead of the speaker into a queue of up to eight seconds, across sentence boundaries.
- A reply starts once about a quarter of a second is queued. A reply shorter than that plays at once.
- When synthesis falls behind, Jimmy holds open the pauses the speech already has until it has caught up, instead of breaking words apart. If the queue still runs dry, it waits for a reserve before it carries on.
- `speak.stop`, `cancel` and a wake phrase silence the speaker at once and drop what is queued. `speak.end` is sent when the speaker goes quiet, not when synthesis finishes.

On Linux Jimmy asks the sound server for about 43 ms of audio at a time, with a device buffer of twice that. Set `JIMMY_AUDIO_PERIOD` to a number of frames to change it, or to `0` for the device's default. If an output device still keeps running dry, Jimmy reopens it with a longer period between replies and says so on standard error.

Set `JIMMY_PLAYBACK_LOG=1` to get one line on standard error per reply with the underrun counts, the silence added to pauses, the synthesis speed, and the microphone audio lost. [The device rig](docs/device-rig.md) explains each field.

## Talk to an agent

```sh
jimmy talk
```

Say “Hey Jimmy,” then your question. Jimmy transcribes it on the device, sends it to an agent, and speaks the reply as it arrives. For eight seconds after a reply, you can ask a follow-up without the wake phrase. Running `jimmy` with no command does the same thing.

With no agent named, Jimmy uses the first one it finds: the Codex CLI, then the Claude Code CLI, then a local Ollama server. Name one to choose.

| Command | Agent |
| --- | --- |
| `jimmy talk codex` | Codex CLI, GPT-6.1 Terra at medium effort, read-only with tools off |
| `jimmy talk claude` | Claude Code CLI, Haiku with tools off |
| `jimmy talk ollama` | Ollama at `localhost:11434`, first installed model |
| `jimmy talk http://localhost:1234/v1` | Any OpenAI-compatible chat completions server. Set `JIMMY_API_KEY` if it needs a key. |
| `jimmy talk "python3 bot.py"` | Any shell command |
| `jimmy talk -- my-agent --flag` | Any program, run without a shell |

Add `--model NAME` to pick a model. To make a choice stick, put `agent = "claude"` and `agent_model = "sonnet"` in `jimmy.toml`, or set `JIMMY_AGENT` and `JIMMY_AGENT_MODEL`.

### Hook up your own program

A program only has to read stdin and print its answer. Jimmy runs it once per question and speaks its output while it prints. Jimmy passes:

- **stdin**: your words, with up to eight recent exchanges for context once there are any
- **`JIMMY_TEXT`**: only your latest words
- **`JIMMY_HISTORY`**: the recent exchanges as JSON, `[{"user": "...", "assistant": "..."}]`
- **`JIMMY_TURN`**: the turn number

```sh
jimmy talk 'echo "You said $JIMMY_TEXT"'
```

If the reply takes more than two seconds to start, Jimmy says “Hmm” once to fill the pause. If you speak again, it stops the reply in progress. If the program fails, Jimmy says so aloud and prints the error output.

`jimmy listen` only prints transcripts and never answers. For full control over turns and audio, use the [interfaces](#interfaces) below.

To test a two-turn conversation end to end on Linux, run the following. It plays speech into a virtual microphone and records a virtual speaker, so your real devices are not used.

```sh
python3 scripts/tests/talk.py target/release/jimmy          # or add: claude, ollama, -- my-agent
```

The older WebSocket Codex bridge, `scripts/jimmy_codex.py`, still works, and `scripts/tests/conversation.py` tests it.

## SIP telephony

Build with `--features sip` to add SIP/RTP calling powered by `jimmy-rvoip` and `rvoip-sip` (no external PBX or media server required):

```sh
cargo build --locked --release -p jimmy --features sip
target/release/jimmy sip doctor
```

Answer inbound SIP calls and route them straight to any `jimmy talk` agent, with optional stereo WAV recording (caller left, Jimmy right), IETF vCon 0.4.0 call logs, and one-key blind transfer:

```sh
target/release/jimmy sip serve claude \
  --sip-bind 127.0.0.1:5060 \
  --greeting "Hey, this is Jimmy. How can I help?" \
  --transfer-digit 0 --transfer-target sip:operator@127.0.0.1:5080 \
  --record-dir ./calls/wav --vcon-dir ./calls/vcon
```

Or place an outbound call directly to a SIP URI or through a registered PBX/trunk:

```sh
target/release/jimmy sip dial sip:alice@127.0.0.1:5080 ollama
target/release/jimmy sip dial 1002 claude \
  --registrar sips:pbx.example.com:5061 --account 1001 --password "$SIP_PASSWORD"
```

During a call, natural voice barge-in and DTMF `*`/`#` flush queued RTP frames immediately with a 5 ms fade-out. From Rust, `jimmy-rvoip` also exposes `JimmyAsrProvider`, `JimmyTtsProvider`, and `JimmyAiSessionFactory` so any `rvoip::Orchestrator` app can use Whistle and Phonon offline. See [docs/sip-and-rvoip.md](docs/sip-and-rvoip.md).

## Interfaces and protocol

- `listen` and `pipe` default to wake mode. Use `--mode open` for continuous speech detection or `--mode ptt` for push-to-talk. In interactive `listen --mode ptt`, Enter toggles the microphone turn.
- `jimmy pipe --cue-dir ./cues` exchanges JSONL on stdin and stdout. Jimmy handles the device and caches WAV cues using the filenames as IDs. On native speakers, use the wake phrase or PTT to interrupt output. A client that has echo cancellation can enable open-mic interruption.
- `jimmy serve` exposes `/v1/stream`, `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, and `GET /health`. Public binds require a bearer token and an exact origin allowlist. For a public HTTPS service, terminate TLS in front of Jimmy.
- HTTP speech takes JSON with `input`, optional `voice`, optional `speed`, and `response_format` of `wav` or `pcm`. HTTP transcription takes multipart WAV with optional `language`, `prompt` for keyword boosting, and `response_format` of `json`, `verbose_json`, or `text`.
- Rust hosts create a `jimmy_core::Session` with implementations of `Stt` and `Tts`. Call `push_audio`, `push_event`, `poll`, and `pull_audio` on the session's worker.
- With `--features sip`, `jimmy sip serve|dial|doctor` exposes SIP/RTP calling on top of `jimmy-rvoip`; see [SIP and rvoip](docs/sip-and-rvoip.md).
- See [jimmy-web](web/README.md) for the local Worker and remote WebSocket client.

The server sends `session.ready` with `protocol: 1`. WebSocket input audio is raw mono PCM16 little-endian at 16 kHz unless configured otherwise. Output audio has a little-endian turn ID and sequence number, four bytes each, followed by mono 24 kHz PCM16. Build with `--features opus` to enable Opus output on the server. Control types live in [jimmy-proto](crates/jimmy-proto/src/lib.rs). Clients should clear the old turn's buffered playback when `speak.end` reports `cancelled`.

```json
{"type":"session.configure","mode":"wake","wake":"hey jimmy"}
{"type":"speak.append","text":"The weather is clear."}
{"type":"speak.flush"}
{"type":"speak.announce","text":"Your build finished."}
{"type":"speak.stop","turn":1}
{"type":"cue.play","id":"chime"}
{"type":"cancel","turn":1}
```

## Tests

```sh
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked -p jimmy --features sip --all-targets -- -D warnings
python scripts/tests/native.py target/release/jimmy /path/to/models
python scripts/tests/roundtrip.py target/release/jimmy /path/to/models
python scripts/tests/integration.py target/release/jimmy /path/to/models --browser /path/to/chromium --audio-worklet
```

The Python harnesses use `pyarrow`, `websockets`, `playwright`, and FFmpeg. The native conformance test uses ALSA's null device. On other operating systems, pass `--skip-pipe`. Add `--strict-latency` to enforce the desktop WebSocket target. See [test results](TEST_RESULTS.md).

To test `jimmy pipe` through its real microphone and speaker path on Linux, use the device rig. It runs Jimmy on a private PipeWire server with a virtual microphone and speaker, so your own audio is not touched and nothing is audible. It measures breaks in a long spoken reply, `speak.stop` latency, and wake and transcript rates across microphone levels, pauses and background sound. See [the device rig](docs/device-rig.md).

```sh
python3 scripts/tests/device_rig.py playback target/release/jimmy --load 16
python3 scripts/tests/device_rig.py stop target/release/jimmy
python3 scripts/tests/device_rig.py wake target/release/jimmy
```

To score a recorded wake soak, prepare a continuous audio file with known wake phrases and put each start time in seconds on a separate line in `markers.txt`.

```sh
cargo build --release -p jimmy --example wake_soak
ffmpeg -v error -i soak.wav -f s16le -ac 1 -ar 16000 - \
  | target/release/examples/wake_soak /path/to/models/whistle.cact > wakes.jsonl
python scripts/tests/score_soak.py wakes.jsonl markers.txt
```

Vendor versions and licenses are recorded in [Third-party engines and checkpoints](THIRD_PARTY.md).

## License

Jimmy is licensed under the [Apache License 2.0](LICENSE). Third-party engines and checkpoints keep their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).
