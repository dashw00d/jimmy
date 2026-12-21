//! Global hotkeys for mute/unmute and hold-to-talk (KDE Plasma 6 KGlobalAccel on Linux,
//! Win32 RegisterHotKey on Windows) plus a local Unix control socket for CLI triggers.

use anyhow::{Result, bail};

pub const DEFAULT_MUTE_HOTKEY: &str = "Ctrl+Alt+M";
pub const DEFAULT_PTT_HOTKEY: &str = "Ctrl+Alt+N";

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlAction {
    ToggleMute,
    SetMute(bool),
    PttStart,
    PttStop,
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
}

impl Hotkey {
    /// Parses specs like `"Ctrl+Alt+M"`, `"Ctrl+Alt+Space"`, `"Meta+Shift+M"`, or returns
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
        env, fs,
        io::{BufRead, BufReader, Write},
        os::unix::{
            fs::PermissionsExt,
            net::{UnixListener, UnixStream},
        },
        path::PathBuf,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        thread::{self, JoinHandle},
        time::Duration,
    };
    use zbus::{
        MatchRule,
        blocking::{Connection, MessageIterator},
        message::Type as MessageType,
        zvariant::OwnedObjectPath,
    };

    const MUTE_ACTION: [&str; 4] = ["jimmy", "toggle_mute", "Jimmy", "Toggle Mute Microphone"];
    const PTT_ACTION: [&str; 4] = ["jimmy", "push_to_talk", "Jimmy", "Push-to-Talk (Hold)"];

    pub struct HotkeyHandle {
        pub active_mute: Option<String>,
        pub active_ptt: Option<String>,
        stop: Arc<AtomicBool>,
        has_mute: bool,
        has_ptt: bool,
        conn: Option<Connection>,
        thread: Option<JoinHandle<()>>,
    }

    impl Drop for HotkeyHandle {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(conn) = self.conn.take() {
                if self.has_mute {
                    let _ = conn.call_method(
                        Some("org.kde.kglobalaccel"),
                        "/kglobalaccel",
                        Some("org.kde.KGlobalAccel"),
                        "setInactive",
                        &(&MUTE_ACTION[..],),
                    );
                }
                if self.has_ptt {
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
        }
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
                stop: Arc::new(AtomicBool::new(false)),
                has_mute: false,
                has_ptt: false,
                conn: None,
                thread: None,
            });
        }
        let conn = Connection::session().context("connect to session D-Bus")?;
        let active_mute = match mute {
            Some((hk, explicit)) => Some(register_kde_action(&conn, &MUTE_ACTION, hk, explicit)?),
            None => None,
        };
        let active_ptt = match ptt {
            Some((hk, explicit)) => Some(register_kde_action(&conn, &PTT_ACTION, hk, explicit)?),
            None => None,
        };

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

        // Subscribe to all signals on /component/jimmy (both globalShortcutPressed and globalShortcutReleased).
        let rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .interface("org.kde.kglobalaccel.Component")?
            .path(component_path.as_str())?
            .build();
        let iter = MessageIterator::for_match_rule(rule, &conn, Some(32))
            .context("subscribe to KGlobalAccel component signals")?;

        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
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
                        on_action(ControlAction::ToggleMute);
                    }
                    (Some("globalShortcutPressed"), "push_to_talk") if !ptt_held => {
                        ptt_held = true;
                        on_action(ControlAction::PttStart);
                    }
                    (Some("globalShortcutReleased"), "push_to_talk") if ptt_held => {
                        ptt_held = false;
                        on_action(ControlAction::PttStop);
                    }
                    _ => {}
                }
            }
        });

        Ok(HotkeyHandle {
            has_mute: active_mute.is_some(),
            has_ptt: active_ptt.is_some(),
            active_mute,
            active_ptt,
            stop,
            conn: Some(conn),
            thread: Some(thread),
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
        stop: Arc<AtomicBool>,
        thread_id: u32,
        thread: Option<JoinHandle<()>>,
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
                stop: Arc::new(AtomicBool::new(false)),
                thread_id: 0,
                thread: None,
            });
        }
        let mute_cfg = mute.map(|(h, _)| h.clone());
        let ptt_cfg = ptt.map(|(h, _)| h.clone());
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let on_action = Arc::new(Mutex::new(on_action));
        let (ready_tx, ready_rx) =
            mpsc::sync_channel::<Result<(u32, Option<String>, Option<String>)>>(1);

        let thread = thread::spawn(move || {
            let tid = unsafe { GetCurrentThreadId() };
            let mut active_mute = None;
            let mut active_ptt = None;

            if let Some(ref hk) = mute_cfg {
                let (mods, vk) = hk.to_win32();
                if unsafe { RegisterHotKey(null_mut(), MUTE_HOTKEY_ID, mods, vk) } != 0 {
                    active_mute = Some(hk.display.clone());
                }
            }
            if let Some(ref hk) = ptt_cfg {
                let (mods, vk) = hk.to_win32();
                if unsafe { RegisterHotKey(null_mut(), PTT_HOTKEY_ID, mods, vk) } != 0 {
                    active_ptt = Some(hk.display.clone());
                }
            }
            if active_mute.is_none() && active_ptt.is_none() {
                let err = std::io::Error::last_os_error();
                let _ = ready_tx.send(Err(anyhow::anyhow!(
                    "RegisterHotKey failed ({err}); another app may already hold the shortcut"
                )));
                return;
            }
            let _ = ready_tx.send(Ok((tid, active_mute.clone(), active_ptt.clone())));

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
                    (on_action.lock().unwrap_or_else(|e| e.into_inner()))(
                        ControlAction::ToggleMute,
                    );
                } else if msg.w_param == PTT_HOTKEY_ID as usize
                    && let Some(ref hk) = ptt_cfg
                    && !ptt_active.swap(true, Ordering::AcqRel)
                {
                    (on_action.lock().unwrap_or_else(|e| e.into_inner()))(ControlAction::PttStart);
                    let hk = hk.clone();
                    let ptt_flag = ptt_active.clone();
                    let stop_flag = thread_stop.clone();
                    let cb = on_action.clone();
                    thread::spawn(move || {
                        while !stop_flag.load(Ordering::Acquire) && chord_held(&hk) {
                            thread::sleep(Duration::from_millis(25));
                        }
                        if ptt_flag.swap(false, Ordering::AcqRel) {
                            (cb.lock().unwrap_or_else(|e| e.into_inner()))(ControlAction::PttStop);
                        }
                    });
                }
            }
            if active_mute.is_some() {
                unsafe {
                    let _ = UnregisterHotKey(null_mut(), MUTE_HOTKEY_ID);
                }
            }
            if active_ptt.is_some() {
                unsafe {
                    let _ = UnregisterHotKey(null_mut(), PTT_HOTKEY_ID);
                }
            }
        });

        match ready_rx.recv() {
            Ok(Ok((thread_id, active_mute, active_ptt))) => Ok(HotkeyHandle {
                active_mute,
                active_ptt,
                stop,
                thread_id,
                thread: Some(thread),
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => {
                let _ = thread.join();
                bail!("Hotkey thread terminated unexpectedly")
            }
        }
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

        // Matches live KDE KWin "Kill Window" encoding (352321536 == 0x15000000).
        let kill = Hotkey::parse("Ctrl+Meta+Esc").unwrap();
        assert_eq!(kill.to_qt_key(), 352_321_536);
        assert_eq!(format_qt_key(352_321_536), "Ctrl+Meta+Esc");

        assert!(Hotkey::parse_opt("none").unwrap().is_none());
        assert!(Hotkey::parse("Ctrl+Alt").is_err());
    }
}
