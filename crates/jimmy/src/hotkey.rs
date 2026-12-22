//! Global hotkeys for mute/unmute and hold-to-talk (KDE Plasma 6 KGlobalAccel +
//! Linux evdev/X11 mouse watcher on Linux, Win32 RegisterHotKey + GetAsyncKeyState
//! mouse watcher on Windows) plus a local Unix control socket for CLI triggers.

use anyhow::{Result, bail};

pub const DEFAULT_MUTE_HOTKEY: &str = "Ctrl+Alt+M";
pub const DEFAULT_PTT_HOTKEY: &str = "Mouse3";
/// Minimum hold time before a mouse button (e.g. Mouse3 / middle click) enters
/// push-to-talk so normal quick middle-clicks on links or tabs are never hijacked.
/// (`Session::push_event(ListenStart)` preserves 300 ms of pre-roll so zero
/// opening syllables are lost during this 160 ms debounce.)
#[cfg(any(target_os = "linux", target_os = "windows"))]
const MOUSE_PTT_HOLD_DEBOUNCE_MS: u64 = 160;

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlAction {
    ToggleMute,
    SetMute(bool),
    PttStart,
    PttStop,
    RunWatchdog,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hotkey {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub meta: bool,
    pub key: HotkeyKey,
    pub display: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyKey {
    Char(u8), // ASCII 'A'..='Z' or '0'..='9'
    Fn(u8),   // 1..=24
    Space,
    Tab,
    Escape,
    Pause,
    ScrollLock,
    Insert,
    Delete,
    Home,
    End,
    PageUp,
    PageDown,
    Mouse3, // Middle mouse button (scroll wheel press)
    Mouse4, // Side / Back button (XButton1)
    Mouse5, // Side / Forward button (XButton2)
}

impl Hotkey {
    pub fn is_mouse(&self) -> bool {
        matches!(
            self.key,
            HotkeyKey::Mouse3 | HotkeyKey::Mouse4 | HotkeyKey::Mouse5
        )
    }

    /// Parses specs like `"Ctrl+Alt+M"`, `"Mouse3"`, `"Ctrl+Alt+Space"`, `"Meta+Shift+M"`, or returns
    /// `Ok(None)` for `"none"` / `"off"` / `""`.
    pub fn parse_opt(spec: &str) -> Result<Option<Self>> {
        let trimmed = spec.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("disabled")
        {
            return Ok(None);
        }
        Self::parse(trimmed).map(Some)
    }

    pub fn parse(spec: &str) -> Result<Self> {
        let mut ctrl = false;
        let mut alt = false;
        let mut shift = false;
        let mut meta = false;
        let mut key = None;

        for raw in spec.split('+').map(str::trim).filter(|s| !s.is_empty()) {
            let lower = raw.to_ascii_lowercase();
            match lower.as_str() {
                "ctrl" | "control" => ctrl = true,
                "alt" | "option" => alt = true,
                "shift" => shift = true,
                "meta" | "super" | "win" | "windows" | "cmd" => meta = true,
                _ => {
                    if key.is_some() {
                        bail!("Invalid hotkey \"{spec}\": multiple non-modifier keys");
                    }
                    key = Some(parse_key(&lower, spec)?);
                }
            }
        }
        let Some(key) = key else {
            bail!("Invalid hotkey \"{spec}\": missing key (e.g. Ctrl+Alt+M or Ctrl+Alt+Space)");
        };
        let display = format_hotkey(ctrl, alt, shift, meta, key);
        Ok(Self {
            ctrl,
            alt,
            shift,
            meta,
            key,
            display,
        })
    }

    #[cfg(any(target_os = "linux", test))]
    pub fn to_qt_key(&self) -> i32 {
        let mut code = 0i32;
        if self.shift {
            code |= 0x0200_0000;
        }
        if self.ctrl {
            code |= 0x0400_0000;
        }
        if self.alt {
            code |= 0x0800_0000;
        }
        if self.meta {
            code |= 0x1000_0000;
        }
        code | match self.key {
            HotkeyKey::Char(b) => i32::from(b),
            HotkeyKey::Fn(n) => 0x0100_0030 + i32::from(n - 1),
            HotkeyKey::Space => 0x20,
            HotkeyKey::Tab => 0x0100_0001,
            HotkeyKey::Escape => 0x0100_0000,
            HotkeyKey::Pause => 0x0100_0008,
            HotkeyKey::ScrollLock => 0x0100_0026,
            HotkeyKey::Insert => 0x0100_0006,
            HotkeyKey::Delete => 0x0100_0007,
            HotkeyKey::Home => 0x0100_0010,
            HotkeyKey::End => 0x0100_0011,
            HotkeyKey::PageUp => 0x0100_0016,
            HotkeyKey::PageDown => 0x0100_0017,
            HotkeyKey::Mouse3 | HotkeyKey::Mouse4 | HotkeyKey::Mouse5 => 0,
        }
    }

    #[cfg(any(target_os = "windows", test))]
    pub fn to_win32(&self) -> (u32, u32) {
        let mut mods = 0x4000u32; // MOD_NOREPEAT
        if self.alt {
            mods |= 0x0001;
        }
        if self.ctrl {
            mods |= 0x0002;
        }
        if self.shift {
            mods |= 0x0004;
        }
        if self.meta {
            mods |= 0x0008;
        }
        let vk = match self.key {
            HotkeyKey::Char(b) => u32::from(b),
            HotkeyKey::Fn(n) => 0x70 + u32::from(n - 1),
            HotkeyKey::Space => 0x20,
            HotkeyKey::Tab => 0x09,
            HotkeyKey::Escape => 0x1B,
            HotkeyKey::Pause => 0x13,
            HotkeyKey::ScrollLock => 0x91,
            HotkeyKey::Insert => 0x2D,
            HotkeyKey::Delete => 0x2E,
            HotkeyKey::Home => 0x24,
            HotkeyKey::End => 0x23,
            HotkeyKey::PageUp => 0x21,
            HotkeyKey::PageDown => 0x22,
            HotkeyKey::Mouse3 => 0x04, // VK_MBUTTON
            HotkeyKey::Mouse4 => 0x05, // VK_XBUTTON1
            HotkeyKey::Mouse5 => 0x06, // VK_XBUTTON2
        };
        (mods, vk)
    }
}

fn parse_key(lower: &str, original: &str) -> Result<HotkeyKey> {
    if lower.len() == 1 {
        let b = lower.as_bytes()[0].to_ascii_uppercase();
        if b.is_ascii_uppercase() || b.is_ascii_digit() {
            return Ok(HotkeyKey::Char(b));
        }
    }
    if let Some(rest) = lower.strip_prefix('f')
        && let Ok(n) = rest.parse::<u8>()
        && (1..=24).contains(&n)
    {
        return Ok(HotkeyKey::Fn(n));
    }
    match lower {
        "space" | "spacebar" => Ok(HotkeyKey::Space),
        "tab" => Ok(HotkeyKey::Tab),
        "esc" | "escape" => Ok(HotkeyKey::Escape),
        "pause" => Ok(HotkeyKey::Pause),
        "scrolllock" | "scroll_lock" => Ok(HotkeyKey::ScrollLock),
        "ins" | "insert" => Ok(HotkeyKey::Insert),
        "del" | "delete" => Ok(HotkeyKey::Delete),
        "home" => Ok(HotkeyKey::Home),
        "end" => Ok(HotkeyKey::End),
        "pgup" | "pageup" | "page_up" => Ok(HotkeyKey::PageUp),
        "pgdn" | "pagedown" | "page_down" => Ok(HotkeyKey::PageDown),
        "mouse3" | "mouse_3" | "m3" | "mb3" | "middle" | "middlemouse" | "middle_mouse"
        | "middleclick" | "middle_click" | "scrollclick" | "scroll_click" => {
            Ok(HotkeyKey::Mouse3)
        }
        "mouse4" | "mouse_4" | "m4" | "mb4" | "xbutton1" => Ok(HotkeyKey::Mouse4),
        "mouse5" | "mouse_5" | "m5" | "mb5" | "xbutton2" => Ok(HotkeyKey::Mouse5),
        _ => bail!("Unsupported key \"{lower}\" in hotkey \"{original}\""),
    }
}

fn format_hotkey(ctrl: bool, alt: bool, shift: bool, meta: bool, key: HotkeyKey) -> String {
    let mut parts = Vec::new();
    if ctrl {
        parts.push("Ctrl".to_owned());
    }
    if alt {
        parts.push("Alt".to_owned());
    }
    if shift {
        parts.push("Shift".to_owned());
    }
    if meta {
        parts.push("Meta".to_owned());
    }
    let key_name = match key {
        HotkeyKey::Char(b) => (b as char).to_string(),
        HotkeyKey::Fn(n) => format!("F{n}"),
        HotkeyKey::Space => "Space".into(),
        HotkeyKey::Tab => "Tab".into(),
        HotkeyKey::Escape => "Esc".into(),
        HotkeyKey::Pause => "Pause".into(),
        HotkeyKey::ScrollLock => "ScrollLock".into(),
        HotkeyKey::Insert => "Insert".into(),
        HotkeyKey::Delete => "Delete".into(),
        HotkeyKey::Home => "Home".into(),
        HotkeyKey::End => "End".into(),
        HotkeyKey::PageUp => "PageUp".into(),
        HotkeyKey::PageDown => "PageDown".into(),
        HotkeyKey::Mouse3 => "Mouse3".into(),
        HotkeyKey::Mouse4 => "Mouse4".into(),
        HotkeyKey::Mouse5 => "Mouse5".into(),
    };
    parts.push(key_name);
    parts.join("+")
}

#[cfg(any(target_os = "linux", test))]
fn format_qt_key(code: i32) -> String {
    let shift = (code & 0x0200_0000) != 0;
    let ctrl = (code & 0x0400_0000) != 0;
    let alt = (code & 0x0800_0000) != 0;
    let meta = (code & 0x1000_0000) != 0;
    let base = code & 0x01FF_FFFF;
    let mut parts = Vec::new();
    if ctrl {
        parts.push("Ctrl".to_owned());
    }
    if alt {
        parts.push("Alt".to_owned());
    }
    if shift {
        parts.push("Shift".to_owned());
    }
    if meta {
        parts.push("Meta".to_owned());
    }
    let key = match base {
        0x41..=0x5A | 0x30..=0x39 => ((base as u8) as char).to_string(),
        0x0100_0030..=0x0100_0047 => format!("F{}", base - 0x0100_0030 + 1),
        0x20 => "Space".into(),
        0x0100_0000 => "Esc".into(),
        0x0100_0001 => "Tab".into(),
        0x0100_0006 => "Insert".into(),
        0x0100_0007 => "Delete".into(),
        0x0100_0008 => "Pause".into(),
        0x0100_0010 => "Home".into(),
        0x0100_0011 => "End".into(),
        0x0100_0016 => "PageUp".into(),
        0x0100_0017 => "PageDown".into(),
        0x0100_0026 => "ScrollLock".into(),
        other => format!("0x{other:X}"),
    };
    parts.push(key);
    parts.join("+")
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use anyhow::Context;
    use std::{
        env,
        ffi::{CStr, CString, c_char, c_int, c_uint, c_ulong, c_void},
        fs,
        io::{BufRead, BufReader, Write},
        os::unix::{
            ffi::OsStrExt,
            fs::PermissionsExt,
            net::{UnixListener, UnixStream},
        },
        path::PathBuf,
        ptr,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering},
        },
        thread::{self, JoinHandle},
        time::{Duration, Instant},
    };
    use zbus::{
        MatchRule,
        blocking::{Connection, MessageIterator},
        message::Type as MessageType,
        zvariant::OwnedObjectPath,
    };

    const MUTE_ACTION: [&str; 4] = ["jimmy", "toggle_mute", "Jimmy", "Toggle Mute Microphone"];
    const PTT_ACTION: [&str; 4] = ["jimmy", "push_to_talk", "Jimmy", "Push-to-Talk (Hold)"];

    const EV_KEY: u16 = 0x01;
    const BTN_MIDDLE: u16 = 0x112; // 274
    const BTN_SIDE: u16 = 0x113; // 275
    const BTN_EXTRA: u16 = 0x114; // 276

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct InputEvent {
        time: libc::timeval,
        type_: u16,
        code: u16,
        value: i32,
    }

    pub struct HotkeyHandle {
        pub active_mute: Option<String>,
        pub active_ptt: Option<String>,
        pub ptt_note: Option<String>,
        stop: Arc<AtomicBool>,
        has_kde_mute: bool,
        has_kde_ptt: bool,
        conn: Option<Connection>,
        thread: Option<JoinHandle<()>>,
        mouse_thread: Option<JoinHandle<()>>,
    }

    impl Drop for HotkeyHandle {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(conn) = self.conn.take() {
                if self.has_kde_mute {
                    let _ = conn.call_method(
                        Some("org.kde.kglobalaccel"),
                        "/kglobalaccel",
                        Some("org.kde.KGlobalAccel"),
                        "setInactive",
                        &(&MUTE_ACTION[..],),
                    );
                }
                if self.has_kde_ptt {
                    let _ = conn.call_method(
                        Some("org.kde.kglobalaccel"),
                        "/kglobalaccel",
                        Some("org.kde.KGlobalAccel"),
                        "setInactive",
                        &(&PTT_ACTION[..],),
                    );
                }
                let _ = conn.close();
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            if let Some(handle) = self.mouse_thread.take() {
                let _ = handle.join();
            }
        }
    }

    fn evdev_button_code(key: HotkeyKey) -> Option<u16> {
        match key {
            HotkeyKey::Mouse3 => Some(BTN_MIDDLE),
            HotkeyKey::Mouse4 => Some(BTN_SIDE),
            HotkeyKey::Mouse5 => Some(BTN_EXTRA),
            _ => None,
        }
    }

    fn eviocgbit(ev: u32, len: usize) -> u64 {
        (2u64 << 30) | ((len as u64) << 16) | ((b'E' as u64) << 8) | (0x20 + u64::from(ev))
    }

    fn open_evdev_mice(target_codes: &[u16]) -> Vec<c_int> {
        let mut fds = Vec::new();
        let Ok(entries) = fs::read_dir("/dev/input") else {
            return fds;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if !name_str.starts_with("event") {
                continue;
            }
            let path = entry.path();
            let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
                continue;
            };
            let fd = unsafe {
                libc::open(
                    cpath.as_ptr(),
                    libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                continue;
            }
            let mut key_bits = [0u8; 96];
            let rc = unsafe {
                libc::ioctl(
                    fd,
                    eviocgbit(u32::from(EV_KEY), key_bits.len()) as _,
                    key_bits.as_mut_ptr(),
                )
            };
            let matches = rc >= 0
                && target_codes.iter().any(|&code| {
                    let idx = usize::from(code) / 8;
                    let bit = usize::from(code) % 8;
                    idx < key_bits.len() && (key_bits[idx] & (1 << bit)) != 0
                });
            if matches {
                fds.push(fd);
            } else {
                unsafe {
                    libc::close(fd);
                }
            }
        }
        fds
    }

    fn close_fds(fds: &mut Vec<c_int>) {
        for fd in fds.drain(..) {
            unsafe {
                libc::close(fd);
            }
        }
    }

    fn kwin_mouse_eavesdrop_enabled() -> bool {
        let home = env::var_os("HOME").map(PathBuf::from);
        let Some(path) = home.map(|h| h.join(".config/kwinrc")) else {
            return false;
        };
        let Ok(raw) = fs::read_to_string(path) else {
            return false;
        };
        raw.lines().any(|line| {
            let l = line.trim();
            l.eq_ignore_ascii_case("XwaylandEavesdropsMouse=true")
        })
    }

    struct X11PointerPoller {
        lib: *mut c_void,
        display: *mut c_void,
        root: c_ulong,
        query_pointer: unsafe extern "C" fn(
            *mut c_void,
            c_ulong,
            *mut c_ulong,
            *mut c_ulong,
            *mut c_int,
            *mut c_int,
            *mut c_int,
            *mut c_int,
            *mut c_uint,
        ) -> c_int,
        close_display: unsafe extern "C" fn(*mut c_void) -> c_int,
    }

    // Only moved once onto the dedicated mouse watcher thread.
    unsafe impl Send for X11PointerPoller {}

    impl X11PointerPoller {
        fn open() -> Option<Self> {
            unsafe {
                let lib = libc::dlopen(c"libX11.so.6".as_ptr(), libc::RTLD_LAZY);
                if lib.is_null() {
                    return None;
                }
                let sym = |name: &CStr| -> Option<*mut c_void> {
                    let p = libc::dlsym(lib, name.as_ptr());
                    (!p.is_null()).then_some(p)
                };
                let open_display: unsafe extern "C" fn(*const c_char) -> *mut c_void =
                    std::mem::transmute(sym(c"XOpenDisplay")?);
                let default_root: unsafe extern "C" fn(*mut c_void) -> c_ulong =
                    std::mem::transmute(sym(c"XDefaultRootWindow")?);
                let query_pointer: unsafe extern "C" fn(
                    *mut c_void,
                    c_ulong,
                    *mut c_ulong,
                    *mut c_ulong,
                    *mut c_int,
                    *mut c_int,
                    *mut c_int,
                    *mut c_int,
                    *mut c_uint,
                ) -> c_int = std::mem::transmute(sym(c"XQueryPointer")?);
                let close_display: unsafe extern "C" fn(*mut c_void) -> c_int =
                    std::mem::transmute(sym(c"XCloseDisplay")?);

                let mut display = open_display(ptr::null());
                if display.is_null() {
                    display = open_display(c":0".as_ptr());
                }
                if display.is_null() {
                    libc::dlclose(lib);
                    return None;
                }
                let root = default_root(display);
                Some(Self {
                    lib,
                    display,
                    root,
                    query_pointer,
                    close_display,
                })
            }
        }

        fn mask(&self) -> Option<u32> {
            let (mut r_ret, mut c_ret) = (0 as c_ulong, 0 as c_ulong);
            let (mut rx, mut ry, mut wx, mut wy) = (0, 0, 0, 0);
            let mut mask: c_uint = 0;
            let ok = unsafe {
                (self.query_pointer)(
                    self.display,
                    self.root,
                    &mut r_ret,
                    &mut c_ret,
                    &mut rx,
                    &mut ry,
                    &mut wx,
                    &mut wy,
                    &mut mask,
                )
            };
            (ok != 0).then_some(mask)
        }
    }

    impl Drop for X11PointerPoller {
        fn drop(&mut self) {
            unsafe {
                (self.close_display)(self.display);
                libc::dlclose(self.lib);
            }
        }
    }

    fn x11_chord_held(mask: u32, hk: &Hotkey) -> bool {
        let btn_mask = match hk.key {
            HotkeyKey::Mouse3 => 0x0200u32, // Button2Mask (middle mouse button)
            _ => return false,
        };
        if (mask & btn_mask) == 0 {
            return false;
        }
        if hk.shift && (mask & 0x01) == 0 {
            return false;
        }
        if hk.ctrl && (mask & 0x04) == 0 {
            return false;
        }
        if hk.alt && (mask & 0x08) == 0 {
            return false;
        }
        if hk.meta && (mask & 0x40) == 0 {
            return false;
        }
        true
    }

    struct MouseWatcher {
        active_mute: Option<String>,
        active_ptt: Option<String>,
        note: Option<String>,
        handle: JoinHandle<()>,
    }

    fn spawn_linux_mouse_watcher(
        mute: Option<Hotkey>,
        ptt: Option<Hotkey>,
        stop: Arc<AtomicBool>,
        on_action: Arc<Mutex<dyn Fn(ControlAction) + Send>>,
    ) -> Result<MouseWatcher> {
        let mut codes = Vec::new();
        if let Some(ref hk) = mute
            && let Some(c) = evdev_button_code(hk.key)
        {
            codes.push(c);
        }
        if let Some(ref hk) = ptt
            && let Some(c) = evdev_button_code(hk.key)
        {
            codes.push(c);
        }
        let initial_fds = open_evdev_mice(&codes);
        let active_mute = mute.as_ref().map(|h| h.display.clone());
        let active_ptt = ptt.as_ref().map(|h| h.display.clone());

        if !initial_fds.is_empty() {
            let mute_code = mute.as_ref().and_then(|h| evdev_button_code(h.key));
            let ptt_code = ptt.as_ref().and_then(|h| evdev_button_code(h.key));
            let handle = thread::Builder::new()
                .name("jimmy-mouse-evdev".into())
                .spawn(move || {
                    let mut fds = initial_fds;
                    let mut last_rescan = Instant::now();
                    let mut ptt_down_since: Option<Instant> = None;
                    let mut ptt_started = false;
                    let debounce = Duration::from_millis(MOUSE_PTT_HOLD_DEBOUNCE_MS);
                    let mut ev = InputEvent {
                        time: libc::timeval {
                            tv_sec: 0,
                            tv_usec: 0,
                        },
                        type_: 0,
                        code: 0,
                        value: 0,
                    };
                    while !stop.load(Ordering::Acquire) {
                        if last_rescan.elapsed() >= Duration::from_secs(3) {
                            last_rescan = Instant::now();
                            let refreshed = open_evdev_mice(&codes);
                            if !refreshed.is_empty() {
                                close_fds(&mut fds);
                                fds = refreshed;
                            }
                        }
                        let mut pollfds: Vec<libc::pollfd> = fds
                            .iter()
                            .map(|&fd| libc::pollfd {
                                fd,
                                events: libc::POLLIN,
                                revents: 0,
                            })
                            .collect();
                        let rc = unsafe {
                            libc::poll(pollfds.as_mut_ptr(), pollfds.len() as libc::nfds_t, 20)
                        };
                        if rc > 0 {
                            for pfd in &pollfds {
                                if (pfd.revents & libc::POLLIN) == 0 {
                                    continue;
                                }
                                loop {
                                    let n = unsafe {
                                        libc::read(
                                            pfd.fd,
                                            (&mut ev as *mut InputEvent).cast::<c_void>(),
                                            std::mem::size_of::<InputEvent>(),
                                        )
                                    };
                                    if n != std::mem::size_of::<InputEvent>() as isize {
                                        break;
                                    }
                                    if ev.type_ != EV_KEY {
                                        continue;
                                    }
                                    if Some(ev.code) == mute_code && ev.value == 1 {
                                        (on_action.lock().unwrap_or_else(|e| e.into_inner()))(
                                            ControlAction::ToggleMute,
                                        );
                                    }
                                    if Some(ev.code) == ptt_code {
                                        if ev.value == 1 && ptt_down_since.is_none() {
                                            ptt_down_since = Some(Instant::now());
                                        } else if ev.value == 0 {
                                            ptt_down_since = None;
                                            if ptt_started {
                                                ptt_started = false;
                                                (on_action
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner()))(
                                                    ControlAction::PttStop,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !ptt_started
                            && let Some(since) = ptt_down_since
                            && since.elapsed() >= debounce
                        {
                            ptt_started = true;
                            (on_action.lock().unwrap_or_else(|e| e.into_inner()))(
                                ControlAction::PttStart,
                            );
                        }
                    }
                    close_fds(&mut fds);
                })
                .context("spawn Linux evdev mouse thread")?;
            return Ok(MouseWatcher {
                active_mute,
                active_ptt,
                note: Some("via evdev".into()),
                handle,
            });
        }

        // Fallback to dynamic libX11 XQueryPointer (supports Mouse3 on X11 and KDE Wayland
        // with Legacy X11 App Support -> "Include mouse buttons").
        let Some(x11) = X11PointerPoller::open() else {
            bail!(
                "Cannot read /dev/input/event* (add user to `input` group) and X11 display is unavailable"
            );
        };
        let is_wayland = env::var("XDG_SESSION_TYPE")
            .map(|v| v.eq_ignore_ascii_case("wayland"))
            .unwrap_or(false)
            || env::var_os("WAYLAND_DISPLAY").is_some();
        let note = if is_wayland && !kwin_mouse_eavesdrop_enabled() {
            "via X11 — for Wayland-native windows, enable KDE System Settings > Application Permissions > Legacy X11 App Support > \"Include mouse buttons\" or run `sudo usermod -aG input $USER` and re-login".to_owned()
        } else {
            "via X11".to_owned()
        };
        let handle = thread::Builder::new()
            .name("jimmy-mouse-x11".into())
            .spawn(move || {
                let mut mute_was_down = false;
                let mut ptt_down_since: Option<Instant> = None;
                let mut ptt_started = false;
                let debounce = Duration::from_millis(MOUSE_PTT_HOLD_DEBOUNCE_MS);
                while !stop.load(Ordering::Acquire) {
                    if let Some(mask) = x11.mask() {
                        if let Some(ref hk) = mute {
                            let down = x11_chord_held(mask, hk);
                            if down && !mute_was_down {
                                (on_action.lock().unwrap_or_else(|e| e.into_inner()))(
                                    ControlAction::ToggleMute,
                                );
                            }
                            mute_was_down = down;
                        }
                        if let Some(ref hk) = ptt {
                            let down = x11_chord_held(mask, hk);
                            if down {
                                let since = *ptt_down_since.get_or_insert_with(Instant::now);
                                if !ptt_started && since.elapsed() >= debounce {
                                    ptt_started = true;
                                    (on_action.lock().unwrap_or_else(|e| e.into_inner()))(
                                        ControlAction::PttStart,
                                    );
                                }
                            } else {
                                ptt_down_since = None;
                                if ptt_started {
                                    ptt_started = false;
                                    (on_action.lock().unwrap_or_else(|e| e.into_inner()))(
                                        ControlAction::PttStop,
                                    );
                                }
                            }
                        }
                    }
                    thread::sleep(Duration::from_millis(15));
                }
            })
            .context("spawn Linux X11 mouse thread")?;

        Ok(MouseWatcher {
            active_mute,
            active_ptt,
            note: Some(note),
            handle,
        })
    }

    fn register_kde_action(
        conn: &Connection,
        action_id: &[&str; 4],
        hotkey: &Hotkey,
        explicit: bool,
    ) -> Result<String> {
        conn.call_method(
            Some("org.kde.kglobalaccel"),
            "/kglobalaccel",
            Some("org.kde.KGlobalAccel"),
            "doRegister",
            &(&action_id[..],),
        )
        .with_context(|| format!("register {} with org.kde.kglobalaccel", action_id[1]))?;

        let desired = vec![hotkey.to_qt_key()];
        let flag = if explicit { 2u32 } else { 0u32 };
        let mut active_keys: Vec<i32> = conn
            .call_method(
                Some("org.kde.kglobalaccel"),
                "/kglobalaccel",
                Some("org.kde.KGlobalAccel"),
                "setShortcut",
                &(&action_id[..], &desired, flag),
            )
            .with_context(|| format!("register KDE shortcut {}", action_id[1]))?
            .body()
            .deserialize()
            .unwrap_or_default();
        if active_keys.is_empty() && !explicit {
            active_keys = conn
                .call_method(
                    Some("org.kde.kglobalaccel"),
                    "/kglobalaccel",
                    Some("org.kde.KGlobalAccel"),
                    "setShortcut",
                    &(&action_id[..], &desired, 2u32),
                )
                .with_context(|| format!("activate default KDE shortcut {}", action_id[1]))?
                .body()
                .deserialize()
                .unwrap_or_default();
        }
        Ok(active_keys
            .first()
            .copied()
            .filter(|&k| k != 0)
            .map(format_qt_key)
            .unwrap_or_else(|| hotkey.display.clone()))
    }

    pub fn spawn_hotkeys(
        mute: Option<(&Hotkey, bool)>,
        ptt: Option<(&Hotkey, bool)>,
        on_action: impl Fn(ControlAction) + Send + 'static,
    ) -> Result<HotkeyHandle> {
        if mute.is_none() && ptt.is_none() {
            return Ok(HotkeyHandle {
                active_mute: None,
                active_ptt: None,
                ptt_note: None,
                stop: Arc::new(AtomicBool::new(false)),
                has_kde_mute: false,
                has_kde_ptt: false,
                conn: None,
                thread: None,
                mouse_thread: None,
            });
        }
        let kde_mute = mute.filter(|(h, _)| !h.is_mouse());
        let kde_ptt = ptt.filter(|(h, _)| !h.is_mouse());
        let mouse_mute = mute.filter(|(h, _)| h.is_mouse()).map(|(h, _)| h.clone());
        let mouse_ptt = ptt.filter(|(h, _)| h.is_mouse()).map(|(h, _)| h.clone());

        let stop = Arc::new(AtomicBool::new(false));
        let shared_cb: Arc<Mutex<dyn Fn(ControlAction) + Send>> = Arc::new(Mutex::new(on_action));

        let mut active_mute = None;
        let mut active_ptt = None;
        let mut ptt_note = None;
        let mut conn_opt = None;
        let mut thread_opt = None;
        let mut has_kde_mute = false;
        let mut has_kde_ptt = false;

        if kde_mute.is_some() || kde_ptt.is_some() {
            let conn = Connection::session().context("connect to session D-Bus")?;
            if let Some((hk, explicit)) = kde_mute {
                active_mute = Some(register_kde_action(&conn, &MUTE_ACTION, hk, explicit)?);
                has_kde_mute = true;
            }
            if let Some((hk, explicit)) = kde_ptt {
                active_ptt = Some(register_kde_action(&conn, &PTT_ACTION, hk, explicit)?);
                has_kde_ptt = true;
            }
            let component_path: OwnedObjectPath = conn
                .call_method(
                    Some("org.kde.kglobalaccel"),
                    "/kglobalaccel",
                    Some("org.kde.KGlobalAccel"),
                    "getComponent",
                    &("jimmy",),
                )
                .context("get /component/jimmy from KGlobalAccel")?
                .body()
                .deserialize()
                .context("deserialize KGlobalAccel component path")?;

            let rule = MatchRule::builder()
                .msg_type(MessageType::Signal)
                .interface("org.kde.kglobalaccel.Component")?
                .path(component_path.as_str())?
                .build();
            let iter = MessageIterator::for_match_rule(rule, &conn, Some(32))
                .context("subscribe to KGlobalAccel component signals")?;

            let thread_stop = stop.clone();
            let cb = shared_cb.clone();
            let thread = thread::spawn(move || {
                let mut ptt_held = false;
                for msg in iter {
                    if thread_stop.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(msg) = msg else { break };
                    let member = msg.header().member().map(|m| m.as_str().to_owned());
                    let Ok((component, action, _ts)) =
                        msg.body().deserialize::<(String, String, i64)>()
                    else {
                        continue;
                    };
                    if component != "jimmy" {
                        continue;
                    }
                    match (member.as_deref(), action.as_str()) {
                        (Some("globalShortcutPressed"), "toggle_mute") => {
                            (cb.lock().unwrap_or_else(|e| e.into_inner()))(
                                ControlAction::ToggleMute,
                            );
                        }
                        (Some("globalShortcutPressed"), "push_to_talk") if !ptt_held => {
                            ptt_held = true;
                            (cb.lock().unwrap_or_else(|e| e.into_inner()))(ControlAction::PttStart);
                        }
                        (Some("globalShortcutReleased"), "push_to_talk") if ptt_held => {
                            ptt_held = false;
                            (cb.lock().unwrap_or_else(|e| e.into_inner()))(ControlAction::PttStop);
                        }
                        _ => {}
                    }
                }
            });
            conn_opt = Some(conn);
            thread_opt = Some(thread);
        }

        let mut mouse_thread = None;
        if mouse_mute.is_some() || mouse_ptt.is_some() {
            match spawn_linux_mouse_watcher(mouse_mute, mouse_ptt, stop.clone(), shared_cb) {
                Ok(watcher) => {
                    if watcher.active_mute.is_some() {
                        active_mute = watcher.active_mute;
                    }
                    if watcher.active_ptt.is_some() {
                        active_ptt = watcher.active_ptt;
                    }
                    ptt_note = watcher.note;
                    mouse_thread = Some(watcher.handle);
                }
                Err(err) => {
                    if active_mute.is_none() && active_ptt.is_none() {
                        return Err(err);
                    }
                    ptt_note = Some(format!("mouse PTT unavailable: {err:#}"));
                }
            }
        }

        Ok(HotkeyHandle {
            has_kde_mute,
            has_kde_ptt,
            active_mute,
            active_ptt,
            ptt_note,
            stop,
            conn: conn_opt,
            thread: thread_opt,
            mouse_thread,
        })
    }

    pub fn control_socket_path() -> PathBuf {
        if let Some(runtime) = env::var_os("XDG_RUNTIME_DIR") {
            return PathBuf::from(runtime).join("jimmy-plaud.sock");
        }
        let uid = unsafe { libc::geteuid() };
        env::temp_dir().join(format!("jimmy-plaud-{uid}.sock"))
    }

    pub struct ControlServer {
        path: PathBuf,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl Drop for ControlServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = UnixStream::connect(&self.path);
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            let _ = fs::remove_file(&self.path);
        }
    }

    pub fn spawn_control_server(
        mic_muted: Arc<AtomicBool>,
        on_action: impl Fn(ControlAction) + Send + 'static,
    ) -> Result<ControlServer> {
        let path = control_socket_path();
        if path.exists() {
            let _ = fs::remove_file(&path);
        }
        let listener = UnixListener::bind(&path)
            .with_context(|| format!("bind control socket {}", path.display()))?;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let thread = thread::spawn(move || {
            for stream in listener.incoming() {
                if thread_stop.load(Ordering::Acquire) {
                    break;
                }
                let Ok(mut stream) = stream else { continue };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut line = String::new();
                let mut reader = BufReader::new(&stream);
                if reader.read_line(&mut line).is_err() {
                    continue;
                }
                let reply = match line.trim() {
                    "toggle-mute" => {
                        let next = !mic_muted.load(Ordering::Acquire);
                        mic_muted.store(next, Ordering::Release);
                        on_action(ControlAction::SetMute(next));
                        if next { "muted\n" } else { "unmuted\n" }
                    }
                    "mute" => {
                        mic_muted.store(true, Ordering::Release);
                        on_action(ControlAction::SetMute(true));
                        "muted\n"
                    }
                    "unmute" => {
                        mic_muted.store(false, Ordering::Release);
                        on_action(ControlAction::SetMute(false));
                        "unmuted\n"
                    }
                    "ptt-start" => {
                        on_action(ControlAction::PttStart);
                        "recording\n"
                    }
                    "ptt-stop" => {
                        on_action(ControlAction::PttStop);
                        "stopped\n"
                    }
                    "watchdog" => {
                        on_action(ControlAction::RunWatchdog);
                        "triggered\n"
                    }
                    "status" => {
                        if mic_muted.load(Ordering::Acquire) {
                            "muted\n"
                        } else {
                            "unmuted\n"
                        }
                    }
                    _ => "error: unknown command\n",
                };
                let _ = stream.write_all(reply.as_bytes());
            }
        });
        Ok(ControlServer {
            path,
            stop,
            thread: Some(thread),
        })
    }

    pub fn send_control(command: &str) -> Result<String> {
        let path = control_socket_path();
        let mut stream = UnixStream::connect(&path).with_context(|| {
            format!(
                "Cannot connect to running `jimmy plaud` ({}). Is Jimmy running?",
                path.display()
            )
        })?;
        stream.set_read_timeout(Some(Duration::from_secs(3)))?;
        writeln!(stream, "{command}")?;
        stream.flush()?;
        let mut reply = String::new();
        BufReader::new(stream).read_line(&mut reply)?;
        Ok(reply.trim().to_owned())
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::*;
    use std::{
        ffi::c_void,
        ptr::null_mut,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread::{self, JoinHandle},
        time::Duration,
    };

    const WM_HOTKEY: u32 = 0x0312;
    const WM_QUIT: u32 = 0x0012;
    const MUTE_HOTKEY_ID: i32 = 1;
    const PTT_HOTKEY_ID: i32 = 2;

    const VK_SHIFT: i32 = 0x10;
    const VK_CONTROL: i32 = 0x11;
    const VK_MENU: i32 = 0x12;
    const VK_LWIN: i32 = 0x5B;
    const VK_RWIN: i32 = 0x5C;

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: *mut c_void,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
        l_private: u32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterHotKey(h_wnd: *mut c_void, id: i32, fs_modifiers: u32, vk: u32) -> i32;
        fn UnregisterHotKey(h_wnd: *mut c_void, id: i32) -> i32;
        fn GetAsyncKeyState(v_key: i32) -> i16;
        fn GetMessageW(
            lp_msg: *mut Msg,
            h_wnd: *mut c_void,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
        ) -> i32;
        fn PostThreadMessageW(
            id_thread: u32,
            msg: u32,
            w_param: usize,
            l_param: isize,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }

    fn key_down(vk: i32) -> bool {
        (unsafe { GetAsyncKeyState(vk) } as u16 & 0x8000) != 0
    }

    fn chord_held(hk: &Hotkey) -> bool {
        let (_, vk) = hk.to_win32();
        if !key_down(vk as i32) {
            return false;
        }
        if hk.ctrl && !key_down(VK_CONTROL) {
            return false;
        }
        if hk.alt && !key_down(VK_MENU) {
            return false;
        }
        if hk.shift && !key_down(VK_SHIFT) {
            return false;
        }
        if hk.meta && !key_down(VK_LWIN) && !key_down(VK_RWIN) {
            return false;
        }
        true
    }

    pub struct HotkeyHandle {
        pub active_mute: Option<String>,
        pub active_ptt: Option<String>,
        pub ptt_note: Option<String>,
        stop: Arc<AtomicBool>,
        thread_id: u32,
        thread: Option<JoinHandle<()>>,
        mouse_thread: Option<JoinHandle<()>>,
    }

    impl Drop for HotkeyHandle {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if self.thread_id != 0 {
                unsafe {
                    let _ = PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0);
                }
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            if let Some(handle) = self.mouse_thread.take() {
                let _ = handle.join();
            }
        }
    }

    pub fn spawn_hotkeys(
        mute: Option<(&Hotkey, bool)>,
        ptt: Option<(&Hotkey, bool)>,
        on_action: impl Fn(ControlAction) + Send + 'static,
    ) -> Result<HotkeyHandle> {
        if mute.is_none() && ptt.is_none() {
            return Ok(HotkeyHandle {
                active_mute: None,
                active_ptt: None,
                ptt_note: None,
                stop: Arc::new(AtomicBool::new(false)),
                thread_id: 0,
                thread: None,
                mouse_thread: None,
            });
        }
        let kb_mute = mute.filter(|(h, _)| !h.is_mouse()).map(|(h, _)| h.clone());
        let kb_ptt = ptt.filter(|(h, _)| !h.is_mouse()).map(|(h, _)| h.clone());
        let mouse_mute = mute.filter(|(h, _)| h.is_mouse()).map(|(h, _)| h.clone());
        let mouse_ptt = ptt.filter(|(h, _)| h.is_mouse()).map(|(h, _)| h.clone());

        let stop = Arc::new(AtomicBool::new(false));
        let on_action: Arc<Mutex<dyn Fn(ControlAction) + Send>> = Arc::new(Mutex::new(on_action));

        let mut active_mute = None;
        let mut active_ptt = None;
        let mut thread_id = 0u32;
        let mut kb_thread = None;

        if kb_mute.is_some() || kb_ptt.is_some() {
            let thread_stop = stop.clone();
            let cb = on_action.clone();
            let (ready_tx, ready_rx) =
                mpsc::sync_channel::<Result<(u32, Option<String>, Option<String>)>>(1);

            let thread = thread::spawn(move || {
                let tid = unsafe { GetCurrentThreadId() };
                let mut reg_mute = None;
                let mut reg_ptt = None;

                if let Some(ref hk) = kb_mute {
                    let (mods, vk) = hk.to_win32();
                    if unsafe { RegisterHotKey(null_mut(), MUTE_HOTKEY_ID, mods, vk) } != 0 {
                        reg_mute = Some(hk.display.clone());
                    }
                }
                if let Some(ref hk) = kb_ptt {
                    let (mods, vk) = hk.to_win32();
                    if unsafe { RegisterHotKey(null_mut(), PTT_HOTKEY_ID, mods, vk) } != 0 {
                        reg_ptt = Some(hk.display.clone());
                    }
                }
                if reg_mute.is_none() && reg_ptt.is_none() {
                    let err = std::io::Error::last_os_error();
                    let _ = ready_tx.send(Err(anyhow::anyhow!(
                        "RegisterHotKey failed ({err}); another app may already hold the shortcut"
                    )));
                    return;
                }
                let _ = ready_tx.send(Ok((tid, reg_mute.clone(), reg_ptt.clone())));

                let ptt_active = Arc::new(AtomicBool::new(false));
                let mut msg = Msg {
                    hwnd: null_mut(),
                    message: 0,
                    w_param: 0,
                    l_param: 0,
                    time: 0,
                    pt: Point { x: 0, y: 0 },
                    l_private: 0,
                };
                while unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) } > 0 {
                    if msg.message != WM_HOTKEY {
                        continue;
                    }
                    if msg.w_param == MUTE_HOTKEY_ID as usize {
                        (cb.lock().unwrap_or_else(|e| e.into_inner()))(ControlAction::ToggleMute);
                    } else if msg.w_param == PTT_HOTKEY_ID as usize
                        && let Some(ref hk) = kb_ptt
                        && !ptt_active.swap(true, Ordering::AcqRel)
                    {
                        (cb.lock().unwrap_or_else(|e| e.into_inner()))(ControlAction::PttStart);
                        let hk = hk.clone();
                        let ptt_flag = ptt_active.clone();
                        let stop_flag = thread_stop.clone();
                        let cb2 = cb.clone();
                        thread::spawn(move || {
                            while !stop_flag.load(Ordering::Acquire) && chord_held(&hk) {
                                thread::sleep(Duration::from_millis(25));
                            }
                            if ptt_flag.swap(false, Ordering::AcqRel) {
                                (cb2.lock().unwrap_or_else(|e| e.into_inner()))(
                                    ControlAction::PttStop,
                                );
                            }
                        });
                    }
                }
                if reg_mute.is_some() {
                    unsafe {
                        let _ = UnregisterHotKey(null_mut(), MUTE_HOTKEY_ID);
                    }
                }
                if reg_ptt.is_some() {
                    unsafe {
                        let _ = UnregisterHotKey(null_mut(), PTT_HOTKEY_ID);
                    }
                }
            });

            match ready_rx.recv() {
                Ok(Ok((tid, m, p))) => {
                    thread_id = tid;
                    active_mute = m;
                    active_ptt = p;
                    kb_thread = Some(thread);
                }
                Ok(Err(err)) => {
                    let _ = thread.join();
                    if mouse_mute.is_none() && mouse_ptt.is_none() {
                        return Err(err);
                    }
                }
                Err(_) => {
                    let _ = thread.join();
                    if mouse_mute.is_none() && mouse_ptt.is_none() {
                        bail!("Hotkey thread terminated unexpectedly");
                    }
                }
            }
        }

        let mut mouse_thread = None;
        if mouse_mute.is_some() || mouse_ptt.is_some() {
            if let Some(ref hk) = mouse_mute {
                active_mute = Some(hk.display.clone());
            }
            if let Some(ref hk) = mouse_ptt {
                active_ptt = Some(hk.display.clone());
            }
            let mouse_stop = stop.clone();
            let cb = on_action;
            mouse_thread = Some(thread::spawn(move || {
                let mut mute_was_down = false;
                let mut ptt_down_since: Option<std::time::Instant> = None;
                let mut ptt_started = false;
                let debounce = Duration::from_millis(MOUSE_PTT_HOLD_DEBOUNCE_MS);
                while !mouse_stop.load(Ordering::Acquire) {
                    if let Some(ref hk) = mouse_mute {
                        let down = chord_held(hk);
                        if down && !mute_was_down {
                            (cb.lock().unwrap_or_else(|e| e.into_inner()))(
                                ControlAction::ToggleMute,
                            );
                        }
                        mute_was_down = down;
                    }
                    if let Some(ref hk) = mouse_ptt {
                        let down = chord_held(hk);
                        if down {
                            let since = *ptt_down_since.get_or_insert_with(std::time::Instant::now);
                            if !ptt_started && since.elapsed() >= debounce {
                                ptt_started = true;
                                (cb.lock().unwrap_or_else(|e| e.into_inner()))(
                                    ControlAction::PttStart,
                                );
                            }
                        } else {
                            ptt_down_since = None;
                            if ptt_started {
                                ptt_started = false;
                                (cb.lock().unwrap_or_else(|e| e.into_inner()))(
                                    ControlAction::PttStop,
                                );
                            }
                        }
                    }
                    thread::sleep(Duration::from_millis(15));
                }
            }));
        }

        Ok(HotkeyHandle {
            active_mute,
            active_ptt,
            ptt_note: None,
            stop,
            thread_id,
            thread: kb_thread,
            mouse_thread,
        })
    }

    pub struct ControlServer;

    pub fn spawn_control_server(
        _mic_muted: std::sync::Arc<std::sync::atomic::AtomicBool>,
        _on_action: impl Fn(ControlAction) + Send + 'static,
    ) -> Result<ControlServer> {
        Ok(ControlServer)
    }

    pub fn send_control(_command: &str) -> Result<String> {
        bail!("Remote mute CLI control is only supported on Linux; use the global hotkey on Windows.")
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod platform {
    use super::*;

    pub struct HotkeyHandle {
        pub active_mute: Option<String>,
        pub active_ptt: Option<String>,
        pub ptt_note: Option<String>,
    }

    pub fn spawn_hotkeys(
        _mute: Option<(&Hotkey, bool)>,
        _ptt: Option<(&Hotkey, bool)>,
        _on_action: impl Fn(ControlAction) + Send + 'static,
    ) -> Result<HotkeyHandle> {
        bail!("Global hotkeys are only supported on Linux (KDE) and Windows")
    }

    pub struct ControlServer;

    pub fn spawn_control_server(
        _mic_muted: std::sync::Arc<std::sync::atomic::AtomicBool>,
        _on_action: impl Fn(ControlAction) + Send + 'static,
    ) -> Result<ControlServer> {
        Ok(ControlServer)
    }

    pub fn send_control(_command: &str) -> Result<String> {
        bail!("Remote mute CLI control is only supported on Linux")
    }
}

pub use platform::{ControlServer, HotkeyHandle, send_control, spawn_control_server, spawn_hotkeys};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hotkeys_and_encodes_qt_and_win32_keys() {
        let hk = Hotkey::parse("Ctrl+Alt+M").unwrap();
        assert_eq!(hk.display, "Ctrl+Alt+M");
        assert_eq!(hk.to_qt_key(), 0x0C00_004D);
        assert_eq!(format_qt_key(0x0C00_004D), "Ctrl+Alt+M");
        assert_eq!(hk.to_win32(), (0x4003, 0x4D));

        let ptt = Hotkey::parse("Ctrl+Alt+N").unwrap();
        assert_eq!(ptt.display, "Ctrl+Alt+N");
        assert_eq!(ptt.to_qt_key(), 0x0C00_004E);
        assert_eq!(format_qt_key(0x0C00_004E), "Ctrl+Alt+N");
        assert_eq!(ptt.to_win32(), (0x4003, 0x4E));
        assert!(!ptt.is_mouse());

        for spec in ["Mouse3", "middle", "middle_click", "scroll_click", "m3"] {
            let m3 = Hotkey::parse(spec).unwrap();
            assert_eq!(m3.display, "Mouse3");
            assert!(m3.is_mouse());
            assert_eq!(m3.to_win32(), (0x4000, 0x04));
        }
        let m4 = Hotkey::parse("Mouse4").unwrap();
        assert_eq!(m4.display, "Mouse4");
        assert_eq!(m4.to_win32(), (0x4000, 0x05));
        let m5 = Hotkey::parse("Ctrl+Mouse5").unwrap();
        assert_eq!(m5.display, "Ctrl+Mouse5");
        assert_eq!(m5.to_win32(), (0x4002, 0x06));

        assert_eq!(DEFAULT_PTT_HOTKEY, "Mouse3");

        // Matches live KDE KWin "Kill Window" encoding (352321536 == 0x15000000).
        let kill = Hotkey::parse("Ctrl+Meta+Esc").unwrap();
        assert_eq!(kill.to_qt_key(), 352_321_536);
        assert_eq!(format_qt_key(352_321_536), "Ctrl+Meta+Esc");

        assert!(Hotkey::parse_opt("none").unwrap().is_none());
        assert!(Hotkey::parse("Ctrl+Alt").is_err());
    }
}
