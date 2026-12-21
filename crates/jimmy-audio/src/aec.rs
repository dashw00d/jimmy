//! System-wide Acoustic Echo Cancellation (AEC) via PipeWire WebRTC AEC3 on Linux.
//!
//! Spawns a lightweight, isolated PipeWire client (`pipewire -c <temp.conf>`)
//! loading `libpipewire-module-echo-cancel` with `library.name = aec/libspa-aec-webrtc`
//! and `monitor.mode = true`. This taps the monitor loopback of whichever output
//! sink is active (Bluetooth speakers, wired speakers, HDMI, etc.) and subtracts
//! speaker/TV/game/TTS waveforms out of the microphone before Jimmy hears them —
//! without altering or restarting the user's main PipeWire daemon or touching
//! other apps (Discord, browsers, games, media players).

#[cfg(target_os = "linux")]
mod imp {
    use anyhow::{Context, Result, bail};
    use rtrb::Producer;
    use std::{
        env, fs,
        io::Read,
        path::{Path, PathBuf},
        process::{Child, Command, Stdio},
        sync::{
            Arc, OnceLock,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    const AEC_READY_TIMEOUT: Duration = Duration::from_secs(3);

    fn command_exists(name: &str) -> bool {
        let Some(paths) = env::var_os("PATH") else {
            return false;
        };
        env::split_paths(&paths).any(|dir| dir.join(name).is_file())
    }

    fn pipewire_libs_present() -> bool {
        const BASES: &[&str] = &[
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib64",
            "/usr/lib",
        ];
        let has_ec = BASES
            .iter()
            .any(|b| Path::new(b).join("pipewire-0.3/libpipewire-module-echo-cancel.so").is_file());
        let has_webrtc = BASES
            .iter()
            .any(|b| Path::new(b).join("spa-0.2/aec/libspa-aec-webrtc.so").is_file());
        has_ec && has_webrtc
    }

    /// Returns `true` when PipeWire's WebRTC AEC3 module and CLI helpers are installed.
    pub fn available() -> bool {
        command_exists("pipewire")
            && command_exists("pw-record")
            && command_exists("pw-link")
            && pipewire_libs_present()
    }

    fn runtime_conf_path(pid: u32) -> PathBuf {
        let base = env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .unwrap_or_else(env::temp_dir);
        base.join(format!("jimmy-aec-{pid}.conf"))
    }

    /// Detects whether the current PipeWire default output sink is a Bluetooth
    /// A2DP speaker (which adds ~140-240 ms of wireless codec/radio delay after
    /// the digital monitor tap) and returns the matching `buffer.play_delay` in ms.
    /// Can be overridden via `JIMMY_AEC_PLAY_DELAY_MS` (`0` disables play_delay).
    fn detect_play_delay_ms() -> Option<u32> {
        if let Ok(raw) = env::var("JIMMY_AEC_PLAY_DELAY_MS")
            && let Ok(ms) = raw.trim().parse::<u32>()
        {
            return (ms > 0).then(|| ms.min(800));
        }
        let out = Command::new("wpctl")
            .args(["inspect", "@DEFAULT_AUDIO_SINK@"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        parse_bluetooth_play_delay_ms(&String::from_utf8_lossy(&out.stdout))
    }

    fn parse_bluetooth_play_delay_ms(wpctl_inspect: &str) -> Option<u32> {
        let lower = wpctl_inspect.to_ascii_lowercase();
        let is_bt = lower.contains("bluez_output.")
            || lower.contains("device.api = \"bluez5\"")
            || lower.contains("a2dp-sink");
        if !is_bt {
            return None;
        }
        // Low-latency aptX-LL / FastStream codecs sit around ~140 ms; standard
        // SBC / AAC / LDAC A2DP speakers sit around ~210-240 ms.
        if lower.contains("aptx_ll") || lower.contains("faststream") {
            Some(140)
        } else {
            Some(220)
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct CaptureTargetOverride {
        node_name: String,
        description: String,
        reason: String,
    }

    /// Inspects `@DEFAULT_AUDIO_SOURCE@` and detects when PipeWire has selected
    /// a Bluetooth headset's virtual loopback mic (`bluez_input.*`) while the
    /// headset card is actually on an output-only `a2dp-sink` (or `off`) profile.
    ///
    /// On Linux with PipeWire + WirePlumber, attaching an echo-cancel filter chain
    /// to an A2DP `bluez_input.*` loopback hits an upstream WirePlumber Lua bug
    /// (`autoswitch-bluetooth-profile.lua`) and streams pure digital zeros forever.
    /// When that happens, fall back to the highest-priority real physical mic
    /// (e.g. USB Yeti Nano) while leaving the user's Bluetooth headphones in
    /// high-fidelity stereo A2DP mode.
    ///
    /// Users can also pin any PipeWire source explicitly via `JIMMY_MIC_TARGET`.
    fn detect_capture_target_override() -> Option<CaptureTargetOverride> {
        if let Ok(raw) = env::var("JIMMY_MIC_TARGET") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(CaptureTargetOverride {
                    node_name: trimmed.to_owned(),
                    description: trimmed.to_owned(),
                    reason: "JIMMY_MIC_TARGET override".into(),
                });
            }
        }
        let src_out = Command::new("wpctl")
            .args(["inspect", "@DEFAULT_AUDIO_SOURCE@"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !src_out.status.success() {
            return None;
        }
        let bt_source = parse_bluez_loopback_source(&String::from_utf8_lossy(&src_out.stdout))?;
        let cards_out = Command::new("pactl")
            .args(["list", "cards"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !cards_out.status.success() {
            return None;
        }
        let active_profile = find_bluez_card_active_profile(
            &String::from_utf8_lossy(&cards_out.stdout),
            &bt_source.card_name,
        )?;
        if !is_output_only_bt_profile(&active_profile) {
            return None;
        }
        let sources_out = Command::new("pactl")
            .args(["list", "sources"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !sources_out.status.success() {
            return None;
        }
        let (node_name, description) =
            pick_best_physical_mic(&String::from_utf8_lossy(&sources_out.stdout))?;
        Some(CaptureTargetOverride {
            node_name,
            description,
            reason: format!(
                "Bluetooth headset \"{}\" is in {} playback-only mode (no active mic)",
                bt_source.description, active_profile
            ),
        })
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct BluezLoopbackSource {
        card_name: String,
        description: String,
    }

    fn parse_bluez_loopback_source(wpctl_inspect: &str) -> Option<BluezLoopbackSource> {
        let mut node_name: Option<String> = None;
        let mut description: Option<String> = None;
        let mut is_loopback = false;
        for raw_line in wpctl_inspect.lines() {
            let line = raw_line.trim().trim_start_matches('*').trim();
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim().trim_matches('"');
            match key {
                "node.name" => node_name = Some(val.to_owned()),
                "node.description" => description = Some(val.to_owned()),
                "bluez5.loopback" if val.eq_ignore_ascii_case("true") => is_loopback = true,
                _ => {}
            }
        }
        let name = node_name?;
        let rest = name.strip_prefix("bluez_input.")?;
        if !is_loopback && !name.starts_with("bluez_input.") {
            return None;
        }
        // `bluez_input.2F:62:DE:92:6C:5A` or `bluez_input.2F_62_DE_92_6C_5A.0` -> `bluez_card.2F_62_DE_92_6C_5A`
        let addr_part = rest.split('.').next().unwrap_or(rest).replace(':', "_");
        if addr_part.is_empty() {
            return None;
        }
        Some(BluezLoopbackSource {
            card_name: format!("bluez_card.{addr_part}"),
            description: description.unwrap_or(name),
        })
    }

    fn find_bluez_card_active_profile(pactl_cards: &str, card_name: &str) -> Option<String> {
        let mut in_target = false;
        for raw_line in pactl_cards.lines() {
            let line = raw_line.trim();
            if line.starts_with("Card #") {
                in_target = false;
            } else if let Some(name) = line.strip_prefix("Name:") {
                in_target = name.trim().eq_ignore_ascii_case(card_name);
            } else if in_target && let Some(profile) = line.strip_prefix("Active Profile:") {
                return Some(profile.trim().to_owned());
            }
        }
        None
    }

    fn is_output_only_bt_profile(profile: &str) -> bool {
        let lower = profile.to_ascii_lowercase();
        lower == "off" || lower.starts_with("a2dp-sink") || lower.starts_with("a2dp_sink")
    }

    /// Selects the highest-priority unmuted real hardware microphone from `pactl list sources`,
    /// ignoring `.monitor` sinks, Jimmy's own virtual AEC sources, and Bluetooth loopbacks.
    fn pick_best_physical_mic(pactl_sources: &str) -> Option<(String, String)> {
        #[derive(Default)]
        struct Candidate {
            name: String,
            description: String,
            priority: i64,
            muted: bool,
            bluez_loopback: bool,
        }
        let mut best: Option<(i64, String, String)> = None;
        let mut cur: Option<Candidate> = None;

        let flush = |cand: Option<Candidate>, best: &mut Option<(i64, String, String)>| {
            let Some(c) = cand else { return };
            if c.name.is_empty()
                || c.muted
                || c.bluez_loopback
                || c.name.ends_with(".monitor")
                || c.name.starts_with("jimmy_aec_")
                || c.name.starts_with("bluez_input.")
            {
                return;
            }
            let desc = if c.description.is_empty() {
                c.name.clone()
            } else {
                c.description
            };
            if best.as_ref().is_none_or(|(p, _, _)| c.priority > *p) {
                *best = Some((c.priority, c.name, desc));
            }
        };

        for raw_line in pactl_sources.lines() {
            let line = raw_line.trim();
            if line.starts_with("Source #") {
                flush(cur.take(), &mut best);
                cur = Some(Candidate::default());
                continue;
            }
            let Some(c) = cur.as_mut() else { continue };
            if let Some(v) = line.strip_prefix("Name:") {
                c.name = v.trim().to_owned();
            } else if let Some(v) = line.strip_prefix("Description:") {
                c.description = v.trim().to_owned();
            } else if let Some(v) = line.strip_prefix("Mute:") {
                c.muted = v.trim().eq_ignore_ascii_case("yes");
            } else if let Some((k, v)) = line.split_once('=') {
                let key = k.trim();
                let val = v.trim().trim_matches('"');
                if key == "priority.session"
                    && let Ok(p) = val.parse::<i64>()
                {
                    c.priority = p;
                } else if key == "bluez5.loopback" && val.eq_ignore_ascii_case("true") {
                    c.bluez_loopback = true;
                }
            }
        }
        flush(cur.take(), &mut best);
        best.map(|(_, name, desc)| (name, desc))
    }

    fn render_aec_config(
        source_name: &str,
        capture_name: &str,
        monitor_name: &str,
        play_delay_ms: Option<u32>,
        capture_target: Option<&str>,
    ) -> String {
        let play_delay_line = play_delay_ms
            .map(|ms| format!("            buffer.play_delay = {ms}/1000\n"))
            .unwrap_or_default();
        let capture_target_line = capture_target
            .map(|target| {
                let escaped = target.replace('\\', "\\\\").replace('"', "\\\"");
                format!("                target.object = \"{escaped}\"\n")
            })
            .unwrap_or_default();
        format!(
            r#"# Temporary PipeWire WebRTC AEC3 filter client managed by Jimmy
context.properties = {{
    log.level = 1
}}
context.spa-libs = {{
    audio.convert.* = audioconvert/libspa-audioconvert
    support.*       = support/libspa-support
}}
context.modules = [
    {{ name = libpipewire-module-rt
        flags = [ ifexists nofail ]
    }}
    {{ name = libpipewire-module-protocol-native }}
    {{ name = libpipewire-module-client-node }}
    {{ name = libpipewire-module-adapter }}
    {{ name = libpipewire-module-echo-cancel
        args = {{
            library.name = aec/libspa-aec-webrtc
            monitor.mode = true
            audio.rate = 48000
            audio.channels = 2
            audio.position = [ FL FR ]
            buffer.max_size = 1000
{play_delay_line}            aec.args = {{
                webrtc.high_pass_filter = true
                webrtc.noise_suppression = false
                webrtc.gain_control = false
                webrtc.voice_detection = false
                webrtc.transient_suppression = false
            }}
            capture.props = {{
                node.name = "{capture_name}"
                node.description = "Jimmy AEC Mic Input"
                node.passive = true
{capture_target_line}            }}
            sink.props = {{
                node.name = "{monitor_name}"
                node.description = "Jimmy AEC Speaker Reference"
                node.passive = true
            }}
            source.props = {{
                node.name = "{source_name}"
                node.description = "Jimmy Echo-Cancelled Mic"
                media.class = Audio/Source
                node.virtual = true
                priority.session = 0
                priority.driver = 0
            }}
        }}
    }}
]
"#
        )
    }

    struct PipeWireAecFilter {
        child: Child,
        conf_path: PathBuf,
        source_name: String,
        target_override: Option<String>,
    }

    impl PipeWireAecFilter {
        fn start() -> Result<Self> {
            let pid = std::process::id();
            let source_name = format!("jimmy_aec_source_{pid}");
            let capture_name = format!("jimmy_aec_capture_{pid}");
            let monitor_name = format!("jimmy_aec_monitor_{pid}");
            let conf_path = runtime_conf_path(pid);
            let play_delay_ms = detect_play_delay_ms();
            let capture_override = detect_capture_target_override();
            if let Some(ov) = &capture_override {
                eprintln!(
                    "jimmy: {}; using \"{}\" instead (switch headset to Headset/HFP profile in audio settings to use its built-in mic)",
                    ov.reason, ov.description
                );
            }
            let conf = render_aec_config(
                &source_name,
                &capture_name,
                &monitor_name,
                play_delay_ms,
                capture_override.as_ref().map(|o| o.node_name.as_str()),
            );
            fs::write(&conf_path, conf)
                .with_context(|| format!("write PipeWire AEC config {}", conf_path.display()))?;

            let child = match Command::new("pipewire")
                .args(["-c", &conf_path.to_string_lossy()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                Ok(child) => child,
                Err(err) => {
                    let _ = fs::remove_file(&conf_path);
                    return Err(err).context("spawn PipeWire WebRTC AEC3 client");
                }
            };

            let mut filter = Self {
                child,
                conf_path,
                source_name,
                target_override: capture_override.map(|o| o.node_name),
            };

            let deadline = Instant::now() + AEC_READY_TIMEOUT;
            let needle = format!("{}:", filter.source_name);
            loop {
                if let Some(status) = filter.child.try_wait()? {
                    bail!("PipeWire AEC client exited early ({status})");
                }
                if let Ok(out) = Command::new("pw-link")
                    .arg("-o")
                    .stdin(Stdio::null())
                    .stderr(Stdio::null())
                    .output()
                    && out.status.success()
                    && String::from_utf8_lossy(&out.stdout).contains(&needle)
                {
                    return Ok(filter);
                }
                if Instant::now() >= deadline {
                    bail!("timed out waiting for PipeWire AEC source {}", filter.source_name);
                }
                thread::sleep(Duration::from_millis(40));
            }
        }
    }

    impl Drop for PipeWireAecFilter {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = fs::remove_file(&self.conf_path);
        }
    }

    pub struct PipeWireAecCapture {
        stop: Arc<AtomicBool>,
        recorder: Child,
        reader: Option<thread::JoinHandle<()>>,
        _filter: PipeWireAecFilter,
    }

    impl PipeWireAecCapture {
        pub fn start(
            rate: u32,
            mut producer: Producer<i16>,
            lost: Arc<AtomicUsize>,
            error: Arc<OnceLock<String>>,
        ) -> Result<Self> {
            let filter = PipeWireAecFilter::start()?;
            let mut recorder = Command::new("pw-record")
                .args([
                    "--raw",
                    "--rate",
                    &rate.to_string(),
                    "--channels",
                    "1",
                    "--format",
                    "s16",
                    "--latency",
                    "30ms",
                    "--target",
                    &filter.source_name,
                    "-",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .context("spawn pw-record on PipeWire AEC source")?;

            let mut stdout = recorder
                .stdout
                .take()
                .context("pw-record stdout pipe missing")?;
            let stop = Arc::new(AtomicBool::new(false));
            let reader_stop = stop.clone();
            let current_target = filter.target_override.clone();
            let zero_check_threshold = (rate as usize).saturating_mul(3);

            let reader = thread::spawn(move || {
                // 20 ms at 16 kHz mono s16 = 320 samples = 640 bytes.
                let mut buf = [0u8; 640];
                let mut leftover: Option<u8> = None;
                let mut consecutive_zeros: usize = 0;
                let mut next_dead_check = Instant::now() + Duration::from_secs(3);
                while !reader_stop.load(Ordering::Acquire) {
                    match stdout.read(&mut buf) {
                        Ok(0) => {
                            if !reader_stop.load(Ordering::Acquire) {
                                let _ = error.set("PipeWire AEC stream ended".into());
                            }
                            break;
                        }
                        Ok(n) => {
                            let mut idx = 0usize;
                            let mut dropped = 0usize;
                            let mut any_nonzero = false;
                            let mut chunk_samples = 0usize;
                            if let Some(prev) = leftover.take() {
                                let sample = i16::from_le_bytes([prev, buf[0]]);
                                any_nonzero |= sample != 0;
                                chunk_samples += 1;
                                if producer.push(sample).is_err() {
                                    dropped += 1;
                                }
                                idx = 1;
                            }
                            while idx + 1 < n {
                                let sample = i16::from_le_bytes([buf[idx], buf[idx + 1]]);
                                any_nonzero |= sample != 0;
                                chunk_samples += 1;
                                if producer.push(sample).is_err() {
                                    dropped += 1;
                                }
                                idx += 2;
                            }
                            if idx < n {
                                leftover = Some(buf[idx]);
                            }
                            if dropped > 0 {
                                lost.fetch_add(dropped, Ordering::Relaxed);
                            }
                            if any_nonzero {
                                consecutive_zeros = 0;
                            } else {
                                consecutive_zeros = consecutive_zeros.saturating_add(chunk_samples);
                                if consecutive_zeros >= zero_check_threshold
                                    && Instant::now() >= next_dead_check
                                {
                                    next_dead_check = Instant::now() + Duration::from_secs(5);
                                    if let Some(ov) = detect_capture_target_override()
                                        && current_target.as_deref() != Some(ov.node_name.as_str())
                                    {
                                        let _ = error.set(format!(
                                            "{}; reconnecting to \"{}\"",
                                            ov.reason, ov.description
                                        ));
                                        break;
                                    }
                                }
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            if !reader_stop.load(Ordering::Acquire) {
                                let _ = error.set(format!("PipeWire AEC read failed: {err}"));
                            }
                            break;
                        }
                    }
                }
            });

            Ok(Self {
                stop,
                recorder,
                reader: Some(reader),
                _filter: filter,
            })
        }
    }

    impl Drop for PipeWireAecCapture {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = self.recorder.kill();
            let _ = self.recorder.wait();
            if let Some(handle) = self.reader.take() {
                let _ = handle.join();
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn renders_48khz_stereo_monitor_mode_webrtc_aec_config() {
            let wired = render_aec_config("src_1", "cap_1", "mon_1", None, None);
            assert!(wired.contains("library.name = aec/libspa-aec-webrtc"));
            assert!(wired.contains("monitor.mode = true"));
            assert!(wired.contains("audio.rate = 48000"));
            assert!(wired.contains("audio.channels = 2"));
            assert!(wired.contains("buffer.max_size = 1000"));
            assert!(!wired.contains("buffer.play_delay"));
            assert!(!wired.contains("target.object"));
            assert!(wired.contains("webrtc.noise_suppression = false"));
            assert!(wired.contains("priority.session = 0"));
            assert!(wired.contains("node.name = \"src_1\""));

            let bt = render_aec_config(
                "src_2",
                "cap_2",
                "mon_2",
                Some(220),
                Some("alsa_input.usb-Yeti_Nano.analog-stereo"),
            );
            assert!(bt.contains("buffer.play_delay = 220/1000"));
            assert!(bt.contains("target.object = \"alsa_input.usb-Yeti_Nano.analog-stereo\""));

            assert_eq!(
                parse_bluetooth_play_delay_ms(
                    "api.bluez5.codec = \"sbc\"\ndevice.api = \"bluez5\"\nnode.name = \"bluez_output.08_EB.1\""
                ),
                Some(220)
            );
            assert_eq!(
                parse_bluetooth_play_delay_ms("node.name = \"alsa_output.pci.analog-stereo\""),
                None
            );
        }

        #[test]
        fn detects_dead_bluetooth_a2dp_loopback_and_picks_highest_priority_physical_mic() {
            let inspect = r#"
id 99, type PipeWire:Interface:Node
    bluez5.loopback = "true"
  * node.description = "i35"
  * node.name = "bluez_input.2F:62:DE:92:6C:5A"
"#;
            let bt = parse_bluez_loopback_source(inspect).expect("bt loopback");
            assert_eq!(bt.card_name, "bluez_card.2F_62_DE_92_6C_5A");
            assert_eq!(bt.description, "i35");

            let cards_a2dp = r#"
Card #20614
	Name: bluez_card.2F_62_DE_92_6C_5A
	Active Profile: a2dp-sink
"#;
            let prof =
                find_bluez_card_active_profile(cards_a2dp, &bt.card_name).expect("active profile");
            assert!(is_output_only_bt_profile(&prof));
            assert!(!is_output_only_bt_profile("headset-head-unit"));
            assert!(!is_output_only_bt_profile("headset-head-unit-cvsd"));

            let sources = r#"
Source #11768
	Name: alsa_input.pci-0000_09_00.4.analog-stereo
	Description: Starship/Matisse HD Audio Controller Analog Stereo
	Mute: no
		priority.session = "2009"
Source #11770
	Name: alsa_input.usb-Blue_Microphones_Yeti_Nano.analog-stereo
	Description: Yeti Nano Analog Stereo
	Mute: no
		priority.session = "2109"
Source #20618
	Name: bluez_input.2F:62:DE:92:6C:5A
	Description: i35
	Mute: no
		bluez5.loopback = "true"
		priority.session = "2500"
Source #20621
	Name: bluez_output.2F:62:DE:92:6C:5A.monitor
	Description: Monitor of i35
	Mute: no
		priority.session = "2999"
"#;
            let picked = pick_best_physical_mic(sources).expect("fallback mic");
            assert_eq!(
                picked.0,
                "alsa_input.usb-Blue_Microphones_Yeti_Nano.analog-stereo"
            );
            assert_eq!(picked.1, "Yeti Nano Analog Stereo");
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    pub fn available() -> bool {
        false
    }
}

pub use imp::available as pipewire_aec_available;
#[cfg(target_os = "linux")]
pub(crate) use imp::PipeWireAecCapture;
