//! Keep Awake: virtual `/dev/uinput` pointer nudge to keep displays on and prevent desktop idle.
//!
//! Emits a 1-pixel out-and-back relative mouse movement (`+dir`, `-dir`, alternating direction)
//! every 60 seconds so KWin / Wayland compositors treat it as real user input without pointer
//! drift over hours.

use anyhow::Result;
use std::time::Duration;

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use anyhow::{Context, bail};
    use std::{
        ffi::CString,
        io,
        mem::size_of,
        sync::mpsc,
        thread::{self, JoinHandle},
    };

    // linux/uinput.h and linux/input-event-codes.h
    const UI_SET_EVBIT: libc::Ioctl = 0x4004_5564 as libc::Ioctl;
    const UI_SET_KEYBIT: libc::Ioctl = 0x4004_5565 as libc::Ioctl;
    const UI_SET_RELBIT: libc::Ioctl = 0x4004_5566 as libc::Ioctl;
    const UI_DEV_SETUP: libc::Ioctl = 0x405C_5503 as libc::Ioctl;
    const UI_DEV_CREATE: libc::Ioctl = 0x5501 as libc::Ioctl;
    const UI_DEV_DESTROY: libc::Ioctl = 0x5502 as libc::Ioctl;

    const EV_SYN: u16 = 0x00;
    const EV_KEY: u16 = 0x01;
    const EV_REL: u16 = 0x02;
    const SYN_REPORT: u16 = 0x00;
    const REL_X: u16 = 0x00;
    const REL_Y: u16 = 0x01;
    const BTN_LEFT: u16 = 0x110;
    const BUS_VIRTUAL: u16 = 0x06;

    #[repr(C)]
    struct UinputSetup {
        bus_type: u16,
        vendor: u16,
        product: u16,
        version: u16,
        name: [u8; 80],
        ff_effects_max: u32,
    }

    #[repr(C)]
    struct InputEvent {
        tv_sec: libc::c_long,
        tv_usec: libc::c_long,
        type_: u16,
        code: u16,
        value: i32,
    }

    struct VirtualMouse {
        fd: libc::c_int,
        direction: i32,
    }

    impl VirtualMouse {
        fn open() -> Result<Self> {
            let path = CString::new("/dev/uinput").expect("static path");
            let fd = unsafe {
                libc::open(
                    path.as_ptr(),
                    libc::O_WRONLY | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                let err = io::Error::last_os_error();
                bail!(
                    "Cannot open /dev/uinput ({err}). Ensure your user has write access to /dev/uinput."
                );
            }
            if let Err(err) = Self::configure(fd) {
                unsafe {
                    libc::close(fd);
                }
                return Err(err);
            }
            Ok(Self { fd, direction: 1 })
        }

        fn configure(fd: libc::c_int) -> Result<()> {
            ioctl_int(fd, UI_SET_EVBIT, libc::c_int::from(EV_KEY)).context("UI_SET_EVBIT EV_KEY")?;
            // A button is required for udev/libinput to classify the device as a pointer.
            ioctl_int(fd, UI_SET_KEYBIT, libc::c_int::from(BTN_LEFT))
                .context("UI_SET_KEYBIT BTN_LEFT")?;
            ioctl_int(fd, UI_SET_EVBIT, libc::c_int::from(EV_REL)).context("UI_SET_EVBIT EV_REL")?;
            ioctl_int(fd, UI_SET_RELBIT, libc::c_int::from(REL_X)).context("UI_SET_RELBIT REL_X")?;
            ioctl_int(fd, UI_SET_RELBIT, libc::c_int::from(REL_Y)).context("UI_SET_RELBIT REL_Y")?;

            let mut name = [0u8; 80];
            let label = b"Jimmy Keep Awake virtual mouse";
            name[..label.len()].copy_from_slice(label);
            let setup = UinputSetup {
                bus_type: BUS_VIRTUAL,
                vendor: 0x1209,
                product: 0x4B41,
                version: 1,
                name,
                ff_effects_max: 0,
            };
            let rc = unsafe { libc::ioctl(fd, UI_DEV_SETUP, &setup) };
            if rc < 0 {
                return Err(io::Error::last_os_error()).context("UI_DEV_SETUP");
            }
            let rc = unsafe { libc::ioctl(fd, UI_DEV_CREATE) };
            if rc < 0 {
                return Err(io::Error::last_os_error()).context("UI_DEV_CREATE");
            }
            Ok(())
        }

        fn emit(&self, type_: u16, code: u16, value: i32) {
            let ev = InputEvent {
                tv_sec: 0,
                tv_usec: 0,
                type_,
                code,
                value,
            };
            unsafe {
                let _ = libc::write(
                    self.fd,
                    (&ev as *const InputEvent).cast(),
                    size_of::<InputEvent>(),
                );
            }
        }

        fn nudge(&mut self) {
            // Out and back by 1 unit, alternating direction so pointer acceleration
            // rounding never creeps the cursor in one direction over hours.
            for dx in [self.direction, -self.direction] {
                self.emit(EV_REL, REL_X, dx);
                self.emit(EV_SYN, SYN_REPORT, 0);
            }
            self.direction = -self.direction;
        }
    }

    impl Drop for VirtualMouse {
        fn drop(&mut self) {
            unsafe {
                let _ = libc::ioctl(self.fd, UI_DEV_DESTROY);
                libc::close(self.fd);
            }
        }
    }

    fn ioctl_int(fd: libc::c_int, request: libc::Ioctl, val: libc::c_int) -> io::Result<()> {
        let rc = unsafe { libc::ioctl(fd, request, val) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    struct ActiveRunner {
        stop_tx: mpsc::Sender<()>,
        thread: Option<JoinHandle<()>>,
    }

    impl Drop for ActiveRunner {
        fn drop(&mut self) {
            let _ = self.stop_tx.send(());
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    pub struct KeepAwake {
        interval: Duration,
        active: Option<ActiveRunner>,
    }

    impl KeepAwake {
        pub fn new(interval: Duration) -> Self {
            Self {
                interval,
                active: None,
            }
        }

        pub fn is_enabled(&self) -> bool {
            self.active.is_some()
        }

        pub fn set_enabled(&mut self, enabled: bool) -> Result<()> {
            if enabled {
                if self.active.is_some() {
                    return Ok(());
                }
                let mut mouse = VirtualMouse::open()?;
                let (stop_tx, stop_rx) = mpsc::channel();
                let interval = self.interval;
                let thread = thread::spawn(move || {
                    // Brief settle delay so libinput registers the new virtual pointer,
                    // then emit an immediate nudge (helpful when triggered by voice from bed).
                    if stop_rx
                        .recv_timeout(Duration::from_millis(500))
                        .is_err_and(|e| matches!(e, mpsc::RecvTimeoutError::Timeout))
                    {
                        mouse.nudge();
                    } else {
                        return;
                    }
                    while let Err(mpsc::RecvTimeoutError::Timeout) =
                        stop_rx.recv_timeout(interval)
                    {
                        mouse.nudge();
                    }
                });
                self.active = Some(ActiveRunner {
                    stop_tx,
                    thread: Some(thread),
                });
            } else {
                self.active = None;
            }
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn uinput_struct_sizes_match_linux_abi() {
            assert_eq!(size_of::<UinputSetup>(), 92);
            #[cfg(target_pointer_width = "64")]
            assert_eq!(size_of::<InputEvent>(), 24);
            #[cfg(target_pointer_width = "32")]
            assert_eq!(size_of::<InputEvent>(), 16);
        }
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::{
        mem::size_of,
        sync::mpsc,
        thread::{self, JoinHandle},
    };

    const ES_CONTINUOUS: u32 = 0x8000_0000;
    const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
    const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;
    const INPUT_MOUSE: u32 = 0;
    const MOUSEEVENTF_MOVE: u32 = 0x0001;

    #[repr(C)]
    struct MouseInput {
        dx: i32,
        dy: i32,
        mouse_data: u32,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    struct Input {
        kind: u32,
        mi: MouseInput,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetThreadExecutionState(es_flags: u32) -> u32;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn SendInput(c_inputs: u32, p_inputs: *const Input, cb_size: i32) -> u32;
    }

    fn nudge(dir: i32) {
        for dx in [dir, -dir] {
            let input = Input {
                kind: INPUT_MOUSE,
                mi: MouseInput {
                    dx,
                    dy: 0,
                    mouse_data: 0,
                    dw_flags: MOUSEEVENTF_MOVE,
                    time: 0,
                    dw_extra_info: 0,
                },
            };
            unsafe {
                let _ = SendInput(1, &input, size_of::<Input>() as i32);
            }
        }
    }

    struct ActiveRunner {
        stop_tx: mpsc::Sender<()>,
        thread: Option<JoinHandle<()>>,
    }

    impl Drop for ActiveRunner {
        fn drop(&mut self) {
            let _ = self.stop_tx.send(());
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    pub struct KeepAwake {
        interval: Duration,
        active: Option<ActiveRunner>,
    }

    impl KeepAwake {
        pub fn new(interval: Duration) -> Self {
            Self {
                interval,
                active: None,
            }
        }

        pub fn is_enabled(&self) -> bool {
            self.active.is_some()
        }

        pub fn set_enabled(&mut self, enabled: bool) -> Result<()> {
            if enabled {
                if self.active.is_some() {
                    return Ok(());
                }
                let (stop_tx, stop_rx) = mpsc::channel();
                let interval = self.interval;
                let thread = thread::spawn(move || {
                    unsafe {
                        SetThreadExecutionState(
                            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED,
                        );
                    }
                    let mut dir = 1i32;
                    nudge(dir);
                    dir = -dir;
                    while let Err(mpsc::RecvTimeoutError::Timeout) =
                        stop_rx.recv_timeout(interval)
                    {
                        nudge(dir);
                        dir = -dir;
                    }
                    unsafe {
                        SetThreadExecutionState(ES_CONTINUOUS);
                    }
                });
                self.active = Some(ActiveRunner {
                    stop_tx,
                    thread: Some(thread),
                });
            } else {
                self.active = None;
            }
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn win32_input_struct_size_matches_abi() {
            #[cfg(target_pointer_width = "64")]
            assert_eq!(size_of::<Input>(), 40);
            #[cfg(target_pointer_width = "32")]
            assert_eq!(size_of::<Input>(), 28);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    use super::*;

    pub struct KeepAwake;

    impl KeepAwake {
        pub fn new(_interval: Duration) -> Self {
            Self
        }

        pub fn is_enabled(&self) -> bool {
            false
        }

        pub fn set_enabled(&mut self, enabled: bool) -> Result<()> {
            if enabled {
                anyhow::bail!("Keep Awake is only supported on Linux and Windows");
            }
            Ok(())
        }
    }
}

pub use imp::KeepAwake;
