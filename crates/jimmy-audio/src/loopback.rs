//! System output audio loopback capture for meeting recording (Discord, Zoom,
//! browser calls, etc.).
//!
//! - **Linux (PipeWire):** Spawns `pw-record -P stream.capture.sink=true` at
//!   16 kHz mono PCM16, automatically tapping whichever output sink is active
//!   (Bluetooth headphones, speakers, HDMI, USB) without virtual cables.
//! - **Windows (WASAPI):** Opens a native CPAL input stream directly on the
//!   default output device (`AUDCLNT_STREAMFLAGS_LOOPBACK`), downmixing and
//!   resampling to 16 kHz mono PCM16.
//! - **Other platforms:** Returns a clear unavailable error so meeting
//!   recording can still proceed cleanly in microphone-only mode.

use anyhow::Result;
use rtrb::Consumer;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use rtrb::RingBuffer;

const LOOPBACK_RATE: u32 = 16_000;
#[cfg(any(target_os = "linux", target_os = "windows"))]
const LOOPBACK_BUFFER_SECONDS: usize = 8;

/// Live 16 kHz mono PCM16 system audio loopback stream.
pub struct LoopbackCapture {
    #[allow(dead_code)]
    backend: imp::LoopbackBackend,
    ring: Consumer<i16>,
    pub rate: u32,
    failure: Arc<OnceLock<String>>,
    lost: Arc<AtomicUsize>,
}

impl LoopbackCapture {
    /// Opens system audio loopback capture at 16 kHz mono PCM16.
    pub fn open() -> Result<Self> {
        imp::open()
    }

    /// Reads available 16 kHz mono PCM16 loopback samples without blocking.
    pub fn read(&mut self, out: &mut [i16]) -> Result<usize> {
        if let Some(err) = self.failure.get() {
            anyhow::bail!("System loopback stopped: {err}");
        }
        let count = self.ring.slots().min(out.len());
        for slot in &mut out[..count] {
            *slot = self.ring.pop().expect("SPSC readable sample");
        }
        Ok(count)
    }

    pub fn lost(&self) -> usize {
        self.lost.load(Ordering::Relaxed)
    }
}

/// Returns `true` when native system output loopback capture is available on
/// this platform.
pub fn system_loopback_available() -> bool {
    imp::available()
}

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use anyhow::{Context, bail};
    use std::{
        env,
        io::Read,
        process::{Child, Command, Stdio},
        sync::atomic::AtomicBool,
        thread,
    };

    pub(super) struct LoopbackBackend {
        stop: Arc<AtomicBool>,
        child: Child,
        reader: Option<thread::JoinHandle<()>>,
    }

    impl Drop for LoopbackBackend {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = self.child.kill();
            let _ = self.child.wait();
            if let Some(handle) = self.reader.take() {
                let _ = handle.join();
            }
        }
    }

    fn command_exists(name: &str) -> bool {
        let Some(paths) = env::var_os("PATH") else {
            return false;
        };
        env::split_paths(&paths).any(|dir| dir.join(name).is_file())
    }

    pub(super) fn available() -> bool {
        command_exists("pw-record")
    }

    pub(super) fn open() -> Result<LoopbackCapture> {
        if !available() {
            bail!("pw-record not found in PATH; PipeWire system loopback unavailable");
        }
        let (mut producer, ring) =
            RingBuffer::new(LOOPBACK_RATE as usize * LOOPBACK_BUFFER_SECONDS);
        let failure = Arc::new(OnceLock::new());
        let lost = Arc::new(AtomicUsize::new(0));

        let mut child = Command::new("pw-record")
            .args([
                "--raw",
                "--rate",
                &LOOPBACK_RATE.to_string(),
                "--channels",
                "1",
                "--format",
                "s16",
                "--latency",
                "30ms",
                "-P",
                "stream.capture.sink=true",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("spawn pw-record for PipeWire system audio loopback")?;

        let mut stdout = child
            .stdout
            .take()
            .context("pw-record loopback stdout pipe missing")?;
        let stop = Arc::new(AtomicBool::new(false));
        let reader_stop = stop.clone();
        let reader_lost = lost.clone();
        let reader_err = failure.clone();

        let reader = thread::Builder::new()
            .name("jimmy-loopback-pw".into())
            .spawn(move || {
                let mut buf = [0u8; 640];
                let mut leftover: Option<u8> = None;
                while !reader_stop.load(Ordering::Acquire) {
                    match stdout.read(&mut buf) {
                        Ok(0) => {
                            if !reader_stop.load(Ordering::Acquire) {
                                let _ = reader_err.set("PipeWire loopback stream ended".into());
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
                                reader_lost.fetch_add(dropped, Ordering::Relaxed);
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            if !reader_stop.load(Ordering::Acquire) {
                                let _ = reader_err.set(format!("PipeWire loopback read failed: {err}"));
                            }
                            break;
                        }
                    }
                }
            })
            .context("spawn PipeWire loopback reader thread")?;

        Ok(LoopbackCapture {
            backend: LoopbackBackend {
                stop,
                child,
                reader: Some(reader),
            },
            ring,
            rate: LOOPBACK_RATE,
            failure,
            lost,
        })
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use anyhow::{Context, bail};
    use cpal::{
        Sample, SampleFormat, Stream,
        traits::{DeviceTrait, HostTrait, StreamTrait},
    };
    use jimmy_core::Resampler;
    use rtrb::Producer;

    pub(super) struct LoopbackBackend {
        _stream: Stream,
    }

    pub(super) fn available() -> bool {
        cpal::default_host().default_output_device().is_some()
    }

    pub(super) fn open() -> Result<LoopbackCapture> {
        let device = cpal::default_host()
            .default_output_device()
            .context("No default Windows output device for WASAPI loopback")?;
        let supported = device
            .default_output_config()
            .context("Query default Windows output device config for loopback")?;
        let config = supported.config();
        let src_rate = config.sample_rate;
        let channels = usize::from(config.channels).max(1);
        let (mut producer, ring) =
            RingBuffer::new(LOOPBACK_RATE as usize * LOOPBACK_BUFFER_SECONDS);
        let failure = Arc::new(OnceLock::new());
        let lost = Arc::new(AtomicUsize::new(0));
        let mut resampler = Resampler::new(src_rate, LOOPBACK_RATE);
        let mut mono_buf: Vec<i16> = Vec::with_capacity(2048);
        let mut out_buf: Vec<i16> = Vec::with_capacity(2048);

        let push_chunk = |mono: &[i16],
                          resampler: &mut Resampler,
                          out_buf: &mut Vec<i16>,
                          producer: &mut Producer<i16>,
                          lost: &AtomicUsize| {
            out_buf.clear();
            resampler.push(mono, out_buf);
            let mut dropped = 0usize;
            for &sample in out_buf.iter() {
                if producer.push(sample).is_err() {
                    dropped += 1;
                }
            }
            if dropped > 0 {
                lost.fetch_add(dropped, Ordering::Relaxed);
            }
        };

        macro_rules! build_loopback {
            ($sample:ty) => {{
                let lost_cb = lost.clone();
                let fail_cb = failure.clone();
                device.build_input_stream(
                    config,
                    move |samples: &[$sample], _| {
                        mono_buf.clear();
                        for frame in samples.chunks_exact(channels) {
                            let avg = frame
                                .iter()
                                .map(|&s| f32::from_sample(s))
                                .sum::<f32>()
                                / channels as f32;
                            mono_buf.push(
                                (avg * 32767.0).clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                                    as i16,
                            );
                        }
                        push_chunk(
                            &mono_buf,
                            &mut resampler,
                            &mut out_buf,
                            &mut producer,
                            &lost_cb,
                        );
                    },
                    move |err| {
                        let _ = fail_cb.set(err.to_string());
                    },
                    None,
                )?
            }};
        }

        let stream = match supported.sample_format() {
            SampleFormat::F32 => build_loopback!(f32),
            SampleFormat::I16 => build_loopback!(i16),
            SampleFormat::I32 => build_loopback!(i32),
            SampleFormat::U16 => build_loopback!(u16),
            fmt => bail!("Unsupported Windows loopback sample format {fmt}"),
        };
        stream.play()?;

        Ok(LoopbackCapture {
            backend: LoopbackBackend { _stream: stream },
            ring,
            rate: LOOPBACK_RATE,
            failure,
            lost,
        })
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    use super::*;
    use anyhow::bail;

    pub(super) struct LoopbackBackend;

    pub(super) fn available() -> bool {
        false
    }

    pub(super) fn open() -> Result<LoopbackCapture> {
        bail!("System audio loopback is currently supported on Linux (PipeWire) and Windows (WASAPI)")
    }
}
