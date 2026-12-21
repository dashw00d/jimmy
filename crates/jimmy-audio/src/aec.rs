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

    fn render_aec_config(
        source_name: &str,
        capture_name: &str,
        monitor_name: &str,
        play_delay_ms: Option<u32>,
    ) -> String {
        let play_delay_line = play_delay_ms
            .map(|ms| format!("            buffer.play_delay = {ms}/1000\n"))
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
            }}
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
    }

    impl PipeWireAecFilter {
        fn start() -> Result<Self> {
            let pid = std::process::id();
            let source_name = format!("jimmy_aec_source_{pid}");
            let capture_name = format!("jimmy_aec_capture_{pid}");
            let monitor_name = format!("jimmy_aec_monitor_{pid}");
            let conf_path = runtime_conf_path(pid);
            let play_delay_ms = detect_play_delay_ms();
            let conf = render_aec_config(&source_name, &capture_name, &monitor_name, play_delay_ms);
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

            let reader = thread::spawn(move || {
                // 20 ms at 16 kHz mono s16 = 320 samples = 640 bytes.
                let mut buf = [0u8; 640];
                let mut leftover: Option<u8> = None;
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
                            if let Some(prev) = leftover.take() {
                                let sample = i16::from_le_bytes([prev, buf[0]]);
                                if producer.push(sample).is_err() {
                                    dropped += 1;
                                }
                                idx = 1;
                            }
                            while idx + 1 < n {
                                let sample = i16::from_le_bytes([buf[idx], buf[idx + 1]]);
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
            let wired = render_aec_config("src_1", "cap_1", "mon_1", None);
            assert!(wired.contains("library.name = aec/libspa-aec-webrtc"));
            assert!(wired.contains("monitor.mode = true"));
            assert!(wired.contains("audio.rate = 48000"));
            assert!(wired.contains("audio.channels = 2"));
            assert!(wired.contains("buffer.max_size = 1000"));
            assert!(!wired.contains("buffer.play_delay"));
            assert!(wired.contains("webrtc.noise_suppression = false"));
            assert!(wired.contains("priority.session = 0"));
            assert!(wired.contains("node.name = \"src_1\""));

            let bt = render_aec_config("src_2", "cap_2", "mon_2", Some(220));
            assert!(bt.contains("buffer.play_delay = 220/1000"));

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
