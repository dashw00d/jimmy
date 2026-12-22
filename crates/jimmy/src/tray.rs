//! System tray icon & interactive control menu for `jimmy plaud` (Linux StatusNotifierItem / KDE Plasma & Windows Win32).
use crate::plaud::UpdateScope;
use jimmy_plaud::BackendKind;
use jimmy_proto::Mode;
use std::{
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};
#[cfg(any(target_os = "linux", target_os = "windows"))]
use std::sync::atomic::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayActivity {
    Listening,
    FollowUp,
    Hearing,
    Thinking,
    Speaking,
}

/// Concurrent live subsystem indicators rendered on Jimmy's tray icon.
///
/// Primary circle background answers **"Can I talk right now?"**:
/// - **Slate Gray:** Standby — say `"Hey Jimmy"` (or hold Mouse 3) to wake
/// - **Bright Green:** TALK NOW — `"Hey Jimmy"` is active or follow-up window is open
/// - **Warm Amber:** Thinking — processing what you just said
/// - **Sky Blue:** Speaking — Jimmy is talking aloud
/// - **Red Slash:** Mic Muted
///
/// Recognizable white-on-pill mini-glyphs show live activity without mystery dots:
/// - Top-Left `●` (crimson): recording dual-track meeting (mic + system audio)
/// - Top-Right `|‖|` (green): actively hearing / transcribing your voice
/// - Top-Right `•••` (amber): Voice Jimmy thinking
/// - Top-Right `))` (blue): Jimmy speaking aloud
/// - Bottom-Right `»` (gold): Background Action Jimmy executing a Plexa task
/// - Bottom-Left `!` (orange): paused speech or unresolved go-ahead waiting on you
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrayStatusFlags {
    pub turn_open: bool,
    pub transcribing: bool,
    pub interrupted: bool,
    pub voice_thinking: bool,
    pub action_acting: bool,
    pub speaking: bool,
    pub follow_up: bool,
    pub meeting_recording: bool,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Debug)]
pub enum TrayCommand {
    SetMicMuted(bool),
    ToggleMeetingRecording,
    SetUpdatesMuted(bool),
    SetAutoPilot(bool),
    SetTtsMuted(bool),
    SetCueEnabled(bool),
    SetKeepAwake(bool),
    SetAecEnabled(bool),
    SetWakeReply(bool),
    SetMode(Mode),
    SetEndpointMs(u32),
    SetUpdateScope(UpdateScope),
    SetBackend(BackendKind),
    SetModel(String),
    SetStaleHours(u64),
    RefreshHotwords,
    ResetContext,
    DismissAllUnresolved,
    CheckForUpdates,
    InstallUpdate,
    Quit,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Debug)]
pub struct TrayState {
    pub activity: TrayActivity,
    pub flags: TrayStatusFlags,
    pub mic_muted: bool,
    pub updates_muted: bool,
    pub auto_pilot: bool,
    pub tts_muted: bool,
    pub cue_enabled: bool,
    pub keep_awake: bool,
    pub aec_enabled: bool,
    pub aec_available: bool,
    pub wake_reply: bool,
    pub dry_run: bool,
    pub plexa_enabled: bool,
    pub backend: Option<BackendKind>,
    pub available_backends: Vec<BackendKind>,
    pub update_scope: UpdateScope,
    pub model: String,
    pub stale_hours: u64,
    pub wake_phrase: String,
    pub mute_hotkey: Option<String>,
    pub ptt_hotkey: Option<String>,
    pub mode: Mode,
    pub endpoint_ms: u32,
    pub queued_updates: usize,
    pub queued_tasks: usize,
    pub unresolved_count: usize,
    pub sessions_count: usize,
    pub last_summary: Option<String>,
    pub available_update: Option<String>,
    pub notes_dir: PathBuf,
    pub instructions_path: Option<PathBuf>,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
const ICON_LISTENING_32: &[u8] = include_bytes!("../assets/tray-listening-32.argb");
#[cfg(target_os = "linux")]
const ICON_LISTENING_64: &[u8] = include_bytes!("../assets/tray-listening-64.argb");
#[cfg(any(target_os = "linux", target_os = "windows"))]
const ICON_ACTIVE_32: &[u8] = include_bytes!("../assets/tray-active-32.argb");
#[cfg(target_os = "linux")]
const ICON_ACTIVE_64: &[u8] = include_bytes!("../assets/tray-active-64.argb");
#[cfg(any(target_os = "linux", target_os = "windows"))]
const ICON_QUIET_32: &[u8] = include_bytes!("../assets/tray-quiet-32.argb");
#[cfg(target_os = "linux")]
const ICON_QUIET_64: &[u8] = include_bytes!("../assets/tray-quiet-64.argb");
#[cfg(any(target_os = "linux", target_os = "windows"))]
const ICON_MUTED_32: &[u8] = include_bytes!("../assets/tray-muted-32.argb");
#[cfg(target_os = "linux")]
const ICON_MUTED_64: &[u8] = include_bytes!("../assets/tray-muted-64.argb");

/// True when the user can speak freely right now without saying the wake phrase
/// (either `"Hey Jimmy"` / PTT activated a turn, the post-reply follow-up window
/// is open, or Open Mic mode is selected).
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn can_talk_now(state: &TrayState) -> bool {
    if state.mic_muted {
        return false;
    }
    let f = state.flags;
    let voice_thinking = f.voice_thinking || state.activity == TrayActivity::Thinking;
    let speaking = f.speaking || state.activity == TrayActivity::Speaking;
    if voice_thinking || speaking {
        return false;
    }
    f.turn_open
        || f.follow_up
        || state.activity == TrayActivity::Hearing
        || state.activity == TrayActivity::FollowUp
        || state.mode == Mode::Open
}

/// Formats a plain-English live status line answering "Can I talk right now?"
/// plus any active background work (Action Jimmy / unresolved go-aheads).
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn describe_concurrent_states(state: &TrayState) -> String {
    if state.mic_muted {
        return if state.flags.meeting_recording {
            "Mic Muted · REC Meeting".into()
        } else {
            "Mic Muted".into()
        };
    }
    let f = state.flags;
    let hearing = f.transcribing;
    let voice_thinking = f.voice_thinking || state.activity == TrayActivity::Thinking;
    let speaking = f.speaking || state.activity == TrayActivity::Speaking;
    let follow_up = f.follow_up || state.activity == TrayActivity::FollowUp;
    let turn_open = f.turn_open || state.activity == TrayActivity::Hearing;
    let action_acting = f.action_acting || state.queued_tasks > 0;

    let mut parts: Vec<String> = Vec::new();
    if f.meeting_recording {
        parts.push("REC Meeting".into());
    }
    if voice_thinking {
        parts.push("Thinking...".into());
    } else if speaking {
        if hearing {
            parts.push("Speaking · Hearing you".into());
        } else {
            parts.push("Speaking".into());
        }
    } else if turn_open {
        if hearing {
            parts.push("TALK NOW · Hearing your voice".into());
        } else {
            parts.push("TALK NOW (Listening for more)".into());
        }
    } else if follow_up {
        parts.push("TALK NOW (Follow-up open)".into());
    } else if state.mode == Mode::Open {
        parts.push("TALK NOW (Open mic)".into());
    } else if state.mode == Mode::Ptt {
        let ptt = state.ptt_hotkey.as_deref().unwrap_or("PTT");
        parts.push(format!("Standby — Hold {ptt} to talk"));
    } else {
        parts.push(format!("Standby — Say \"{}\"", state.wake_phrase));
    }

    if action_acting {
        if state.queued_tasks > 0 {
            parts.push(format!("Action Jimmy ({})", state.queued_tasks));
        } else {
            parts.push("Action Jimmy".into());
        }
    }
    if f.interrupted {
        parts.push("Paused speech".into());
    }
    if state.unresolved_count > 0 {
        parts.push(format!("Unresolved ({})", state.unresolved_count));
    }
    parts.join(" · ")
}

/// Composites a clear, traffic-light ARGB32 tray icon (32x32 or 64x64):
/// - **Slate Gray circle:** Standby (say `"Hey Jimmy"` or hold Mouse 3)
/// - **Bright Green circle:** TALK NOW (`"Hey Jimmy"` activated / follow-up open)
/// - **Warm Amber circle:** Thinking
/// - **Sky Blue circle:** Jimmy speaking
/// - **Red Slash:** Mic muted
///
/// Plus crisp recognizable white-on-pill mini-glyphs (`|‖|` hearing voice,
/// `•••` thinking, `))` speaking, `»` Action Jimmy working, `!` waiting on you).
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn compose_argb_icon(size: usize, state: &TrayState) -> Vec<u8> {
    let f = state.flags;
    let hearing = !state.mic_muted && f.transcribing;
    let voice_thinking = !state.mic_muted && (f.voice_thinking || state.activity == TrayActivity::Thinking);
    let speaking = !state.mic_muted && (f.speaking || state.activity == TrayActivity::Speaking);
    let talk_now = can_talk_now(state);
    let action_acting = f.action_acting || state.queued_tasks > 0;
    let waiting_on_user =
        !state.mic_muted && (f.interrupted || state.queued_updates > 0 || state.unresolved_count > 0);

    let mut standby_desaturate = false;
    let base: &[u8] = if state.mic_muted {
        #[cfg(target_os = "linux")]
        {
            if size == 64 { ICON_MUTED_64 } else { ICON_MUTED_32 }
        }
        #[cfg(target_os = "windows")]
        {
            ICON_MUTED_32
        }
    } else if voice_thinking {
        // Warm amber circle = Thinking
        #[cfg(target_os = "linux")]
        {
            if size == 64 { ICON_QUIET_64 } else { ICON_QUIET_32 }
        }
        #[cfg(target_os = "windows")]
        {
            ICON_QUIET_32
        }
    } else if speaking {
        // Sky blue circle = Speaking
        #[cfg(target_os = "linux")]
        {
            if size == 64 { ICON_ACTIVE_64 } else { ICON_ACTIVE_32 }
        }
        #[cfg(target_os = "windows")]
        {
            ICON_ACTIVE_32
        }
    } else if talk_now {
        // Vivid green circle = TALK NOW! ("Hey Jimmy" active / follow-up open)
        #[cfg(target_os = "linux")]
        {
            if size == 64 { ICON_LISTENING_64 } else { ICON_LISTENING_32 }
        }
        #[cfg(target_os = "windows")]
        {
            ICON_LISTENING_32
        }
    } else {
        // Standby = Calm Slate Gray circle (recolored cleanly from ICON_LISTENING)
        standby_desaturate = true;
        #[cfg(target_os = "linux")]
        {
            if size == 64 { ICON_LISTENING_64 } else { ICON_LISTENING_32 }
        }
        #[cfg(target_os = "windows")]
        {
            ICON_LISTENING_32
        }
    };

    let mut buf = base.to_vec();
    let s = size as f32;
    let c = (s - 1.0) * 0.5;

    if standby_desaturate {
        // Chroma-key the bright green background circle to calm slate gray
        // while keeping Jimmy's face, glasses, headset, cigarette, and cup intact.
        for px in buf.as_chunks_mut::<4>().0 {
            if px[0] < 40 {
                continue;
            }
            let (r, g, b) = (px[1] as f32, px[2] as f32, px[3] as f32);
            let max_rb = r.max(b);
            if g > max_rb + 10.0 {
                let w = ((g - max_rb - 10.0) / 85.0).clamp(0.0, 1.0);
                // Preserve luminance variation while shifting green -> cool slate.
                let lum = (0.299 * r + 0.587 * g + 0.114 * b) / 140.0;
                let sr = (66.0 * lum).clamp(32.0, 108.0);
                let sg = (78.0 * lum).clamp(38.0, 122.0);
                let sb = (96.0 * lum).clamp(48.0, 144.0);
                px[1] = (r * (1.0 - w) + sr * w).round() as u8;
                px[2] = (g * (1.0 - w) + sg * w).round() as u8;
                px[3] = (b * (1.0 - w) + sb * w).round() as u8;
            }
        }
    }

    // Crisp vivid outer ring reinforces the primary state even on tiny 22px panels.
    let ring_rgb: Option<(u8, u8, u8)> = if state.mic_muted {
        None
    } else if voice_thinking {
        Some((245, 158, 11)) // warm amber
    } else if speaking {
        Some((14, 165, 233)) // bright sky blue
    } else if talk_now {
        Some((34, 197, 94)) // vivid neon green = GO / TALK NOW
    } else if state.updates_muted || state.dry_run {
        Some((148, 163, 184)) // muted light slate
    } else {
        Some((100, 116, 139)) // calm slate gray = Standby
    };
    if let Some((rr, rg, rb)) = ring_rgb {
        let r_inner = s * 0.42;
        let r_outer = s * 0.495;
        for y in 0..size {
            for x in 0..size {
                let d = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
                if d >= r_inner && d <= r_outer {
                    let i = (y * size + x) * 4;
                    if buf[i] > 140 {
                        buf[i] = 255;
                        buf[i + 1] = rr;
                        buf[i + 2] = rg;
                        buf[i + 3] = rb;
                    }
                }
            }
        }
    }

    // Iconic white-on-pill mini-badges (recognizable symbols instead of mystery dots!):
    let top_rad = s * 0.22;
    let top_margin = s * 0.235;
    let bot_rad = s * 0.175;
    let bot_margin = s * 0.195;

    // Top-Right primary activity glyph:
    //   `|‖|` (emerald pill) = Actively hearing your voice right now
    //   `•••` (amber pill)   = Voice Jimmy thinking
    //   `))`  (sky blue)     = Jimmy speaking aloud
    if hearing {
        draw_glyph_badge(
            &mut buf,
            size,
            s - top_margin,
            top_margin,
            top_rad,
            (22, 163, 74),
            BadgeGlyph::AudioBars,
        );
    } else if voice_thinking {
        draw_glyph_badge(
            &mut buf,
            size,
            s - top_margin,
            top_margin,
            top_rad,
            (217, 119, 6),
            BadgeGlyph::ThinkingDots,
        );
    } else if speaking {
        draw_glyph_badge(
            &mut buf,
            size,
            s - top_margin,
            top_margin,
            top_rad,
            (2, 132, 199),
            BadgeGlyph::SpeakerWaves,
        );
    }

    // Bottom-Right secondary badge: Gold `»` ONLY while Background Action Jimmy is working
    if action_acting {
        draw_glyph_badge(
            &mut buf,
            size,
            s - bot_margin,
            s - bot_margin,
            bot_rad,
            (202, 138, 4),
            BadgeGlyph::ActionArrow,
        );
    }

    // Bottom-Left secondary badge: Orange `!` ONLY when paused speech / unresolved go-ahead waits
    if waiting_on_user {
        draw_glyph_badge(
            &mut buf,
            size,
            bot_margin,
            s - bot_margin,
            bot_rad,
            (234, 88, 12),
            BadgeGlyph::Exclamation,
        );
    }

    // Top-Left tally badge: Crimson `●` ONLY while recording a dual-track meeting
    if f.meeting_recording {
        draw_glyph_badge(
            &mut buf,
            size,
            bot_margin,
            bot_margin,
            bot_rad,
            (220, 38, 38),
            BadgeGlyph::RecDot,
        );
    }

    buf
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[derive(Clone, Copy)]
enum BadgeGlyph {
    AudioBars,    // `|‖|` — hearing your voice
    ThinkingDots, // `•••` — thinking
    SpeakerWaves, // `))`  — Jimmy speaking
    ActionArrow,  // `»`   — Action Jimmy running background task
    Exclamation,  // `!`   — paused speech or unresolved go-ahead waiting
    RecDot,       // `●`   — recording dual-track meeting
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn draw_glyph_badge(
    buf: &mut [u8],
    size: usize,
    cx: f32,
    cy: f32,
    radius: f32,
    fill_rgb: (u8, u8, u8),
    glyph: BadgeGlyph,
) {
    let halo_r = radius + (size as f32 * 0.045).max(1.2);
    let rim_r = radius;
    let core_r = radius * 0.84;

    let min_x = (cx - halo_r - 1.0).floor().max(0.0) as usize;
    let max_x = (cx + halo_r + 1.0).ceil().min((size - 1) as f32) as usize;
    let min_y = (cy - halo_r - 1.0).floor().max(0.0) as usize;
    let max_y = (cy + halo_r + 1.0).ceil().min((size - 1) as f32) as usize;

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            if d > halo_r + 0.5 {
                continue;
            }
            let (r, g, b, a) = if d <= core_r {
                let nx = dx / core_r; // normalized [-1..1]
                let ny = dy / core_r;
                let is_white = match glyph {
                    BadgeGlyph::AudioBars => {
                        // 3 crisp vertical equalizer bars: short-tall-medium (`|‖|`)
                        let bar1 = (-0.64..=-0.36).contains(&nx) && (-0.34..=0.42).contains(&ny);
                        let bar2 = (-0.15..=0.15).contains(&nx) && (-0.66..=0.66).contains(&ny);
                        let bar3 = (0.36..=0.64).contains(&nx) && (-0.48..=0.48).contains(&ny);
                        bar1 || bar2 || bar3
                    }
                    BadgeGlyph::ThinkingDots => {
                        // 3 crisp horizontal ellipsis dots (`•••`) with clean separation
                        let dot_r2 = 0.17 * 0.17;
                        ((nx + 0.57).powi(2) + ny * ny <= dot_r2)
                            || (nx * nx + ny * ny <= dot_r2)
                            || ((nx - 0.57).powi(2) + ny * ny <= dot_r2)
                    }
                    BadgeGlyph::SpeakerWaves => {
                        // Crisp speaker dot on left + two right-facing sound arcs (`•))`)
                        let left_dot = (nx + 0.45).powi(2) + ny * ny <= 0.22 * 0.22;
                        let rd = ((nx + 0.45).powi(2) + ny * ny).sqrt();
                        let angle_ok = nx > -0.25 && ny.abs() <= (nx + 0.48) * 0.85;
                        let arc1 = angle_ok && (0.42..=0.62).contains(&rd);
                        let arc2 = angle_ok && (0.78..=0.98).contains(&rd);
                        left_dot || arc1 || arc2
                    }
                    BadgeGlyph::ActionArrow => {
                        // Crisp right-pointing play/action chevron (`▸`)
                        (-0.35..=0.48).contains(&nx) && ny.abs() <= (0.50 - nx) * 0.72
                    }
                    BadgeGlyph::Exclamation => {
                        // Crisp exclamation mark (`!`)
                        let stem = (-0.17..=0.17).contains(&nx) && (-0.64..=0.14).contains(&ny);
                        let dot = nx * nx + (ny - 0.48).powi(2) <= 0.19 * 0.19;
                        stem || dot
                    }
                    BadgeGlyph::RecDot => {
                        // Crisp white inner tally dot (`●`) centered in the vivid crimson badge
                        nx * nx + ny * ny <= 0.42 * 0.42
                    }
                };
                if is_white {
                    (255u8, 255u8, 255u8, 255u8)
                } else {
                    (fill_rgb.0, fill_rgb.1, fill_rgb.2, 255u8)
                }
            } else if d <= rim_r {
                (255u8, 255u8, 255u8, 255u8)
            } else {
                let cov = (halo_r + 0.5 - d).clamp(0.0, 1.0);
                (15u8, 23u8, 42u8, (cov * 255.0).round() as u8)
            };
            let i = (y * size + x) * 4;
            blend_argb(&mut buf[i..i + 4], a, r, g, b);
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn blend_argb(dst: &mut [u8], sa: u8, sr: u8, sg: u8, sb: u8) {
    if sa == 255 || dst[0] == 0 {
        dst[0] = sa;
        dst[1] = sr;
        dst[2] = sg;
        dst[3] = sb;
        return;
    }
    let af = f32::from(sa) / 255.0;
    let inv = 1.0 - af;
    let out_a = (af + (f32::from(dst[0]) / 255.0) * inv).clamp(0.0, 1.0);
    dst[0] = (out_a * 255.0).round() as u8;
    dst[1] = (f32::from(sr) * af + f32::from(dst[1]) * inv).round() as u8;
    dst[2] = (f32::from(sg) * af + f32::from(dst[2]) * inv).round() as u8;
    dst[3] = (f32::from(sb) * af + f32::from(dst[3]) * inv).round() as u8;
}

#[cfg(target_os = "linux")]
const STALE_OPTIONS: &[(&str, u64)] = &[
    ("Last 1 Hour", 1),
    ("Last 2 Hours (Default)", 2),
    ("Last 6 Hours", 6),
    ("Last 24 Hours", 24),
    ("Show All Open Sessions", 0),
];

#[cfg(target_os = "linux")]
const PAUSE_OPTIONS: &[(&str, u32)] = &[
    ("2.5s (Fast)", 2_500),
    ("4.0s (Generous — Default)", 4_000),
    ("6.0s (Extra Patient)", 6_000),
];

#[cfg(target_os = "linux")]
const STARTER_INSTRUCTIONS: &str = "\
# Custom instructions for Jimmy (Plexa Voice Middleman)
#
# Anything you put here is appended to Jimmy's system instructions whenever
# the operator starts or rotates. Examples:
#
# - When I say \"the shooter\", I mean Oathproof.
# - Default to Claude for UI polish tasks and Agy for Rust work.
# - Keep updates extra brief (one sentence max) after 11 PM.
";

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use ksni::{
        Category, Icon, MenuItem, Status, ToolTip, Tray,
        blocking::{Handle, TrayMethods},
        menu::{CheckmarkItem, RadioGroup, RadioItem, StandardItem, SubMenu},
    };
    use std::{fs, process::Command, sync::mpsc};

    pub struct TrayHandle {
        handle: Handle<JimmyTray>,
    }

    impl TrayHandle {
        pub fn update(&self, f: impl FnOnce(&mut TrayState) + Send + 'static) {
            let _ = self.handle.update(move |tray: &mut JimmyTray| {
                f(&mut tray.state);
            });
        }
    }

    impl Drop for TrayHandle {
        fn drop(&mut self) {
            self.handle.shutdown();
        }
    }

    pub struct JimmyTray {
        state: TrayState,
        tx: mpsc::Sender<TrayCommand>,
        mic_muted_flag: Arc<AtomicBool>,
        stop_flag: Arc<AtomicBool>,
    }

    impl JimmyTray {
        fn emit(&self, cmd: TrayCommand) {
            let _ = self.tx.send(cmd);
        }

        fn status_text(&self) -> String {
            if self.state.mic_muted {
                return "Mic Muted".into();
            }
            let base = describe_concurrent_states(&self.state);
            let mut tags = Vec::new();
            if self.state.mode == Mode::Ptt {
                tags.push("PTT only");
            }
            if self.state.keep_awake {
                tags.push("keep awake");
            }
            if self.state.dry_run {
                tags.push("dry-run");
            }
            if self.state.updates_muted {
                tags.push("updates muted");
            }
            if self.state.tts_muted {
                tags.push("silent");
            }
            if tags.is_empty() {
                base
            } else {
                format!("{base} ({})", tags.join(", "))
            }
        }

        fn active_model_choices(&self) -> &'static [(&'static str, &'static str)] {
            self.state
                .backend
                .map(BackendKind::model_choices)
                .unwrap_or(&[])
        }

        fn selected_model_index(&self) -> usize {
            let current = if self.state.model == "default" {
                ""
            } else {
                self.state.model.as_str()
            };
            self.active_model_choices()
                .iter()
                .position(|(_, id)| *id == current)
                .unwrap_or(0)
        }

        fn selected_backend_index(&self) -> usize {
            let Some(active) = self.state.backend else {
                return 0;
            };
            self.state
                .available_backends
                .iter()
                .position(|&b| b == active)
                .unwrap_or(0)
        }

        fn selected_stale_index(&self) -> usize {
            STALE_OPTIONS
                .iter()
                .position(|(_, h)| *h == self.state.stale_hours)
                .unwrap_or(1)
        }

        fn selected_pause_index(&self) -> usize {
            PAUSE_OPTIONS
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, ms))| ms.abs_diff(self.state.endpoint_ms))
                .map(|(i, _)| i)
                .unwrap_or(1)
        }
    }

    impl Tray for JimmyTray {
        fn id(&self) -> String {
            "jimmy-plaud".into()
        }

        fn category(&self) -> Category {
            Category::ApplicationStatus
        }

        fn status(&self) -> Status {
            let f = self.state.flags;
            if f.transcribing
                || f.interrupted
                || f.voice_thinking
                || f.action_acting
                || f.speaking
                || f.follow_up
                || f.meeting_recording
                || self.state.queued_tasks > 0
                || !matches!(self.state.activity, TrayActivity::Listening)
            {
                Status::NeedsAttention
            } else {
                Status::Active
            }
        }

        fn title(&self) -> String {
            format!("Jimmy — {}", self.status_text())
        }

        fn icon_pixmap(&self) -> Vec<Icon> {
            vec![
                Icon {
                    width: 32,
                    height: 32,
                    data: compose_argb_icon(32, &self.state),
                },
                Icon {
                    width: 64,
                    height: 64,
                    data: compose_argb_icon(64, &self.state),
                },
            ]
        }

        fn tool_tip(&self) -> ToolTip {
            let scope = match self.state.update_scope {
                UpdateScope::All => "All sessions",
                UpdateScope::Touched => "Touched only",
            };
            let updates = if self.state.updates_muted {
                "Muted"
            } else {
                scope
            };
            let awake = if self.state.keep_awake { "ON" } else { "OFF" };
            let aec = if self.state.aec_enabled { "ON" } else { "OFF" };
            let mode_str = match self.state.mode {
                Mode::Wake => format!("Wake (\"{}\")", self.state.wake_phrase),
                Mode::Ptt => "Push-to-Talk Only".into(),
                Mode::Open => "Open Mic".into(),
            };
            let backend_label = self
                .state
                .backend
                .map(BackendKind::display_name)
                .unwrap_or("No AI CLI detected");
            let model_disp = if self.state.model.trim().is_empty() {
                "default"
            } else {
                self.state.model.as_str()
            };
            let mut desc = if self.state.plexa_enabled {
                format!(
                    "{mode_str} · {backend_label} ({model_disp}) · Plexa: {} sessions · Updates: {} · Auto-Pilot: {} · Keep Awake: {}",
                    self.state.sessions_count,
                    updates,
                    if self.state.auto_pilot { "ON" } else { "OFF" },
                    awake
                )
            } else {
                format!(
                    "{mode_str} · {backend_label} ({model_disp}) · Standalone · Keep Awake: {}",
                    awake
                )
            };
            if self.state.aec_available {
                desc.push_str(&format!(" · AEC: {aec}"));
            }
            if self.state.queued_tasks > 0 {
                desc.push_str(&format!(" · Action queue: {}", self.state.queued_tasks));
            }
            if self.state.queued_updates > 0 {
                desc.push_str(&format!(" · Queued updates: {}", self.state.queued_updates));
            }
            if self.state.unresolved_count > 0 {
                desc.push_str(&format!(
                    " · Unresolved go-aheads: {}",
                    self.state.unresolved_count
                ));
            }
            if let Some(last) = &self.state.last_summary {
                desc.push_str("\nLast: ");
                desc.push_str(last);
            }
            let mut hints = Vec::new();
            if let Some(hk) = &self.state.mute_hotkey {
                hints.push(format!("Mute: {hk} / Left-click"));
            } else {
                hints.push("Mute: Left-click".into());
            }
            if let Some(ptt) = &self.state.ptt_hotkey {
                hints.push(format!("Push-to-Talk: Hold {ptt}"));
            }
            hints.push("Middle-click: Mute updates".into());
            desc.push('\n');
            desc.push_str(&format!(
                "Colors: Gray = Say \"{}\" · Green = Talk Now · Amber = Thinking · Blue = Speaking · Red = Muted",
                self.state.wake_phrase
            ));
            desc.push('\n');
            desc.push_str(&hints.join(" · "));
            ToolTip {
                icon_name: String::new(),
                icon_pixmap: Vec::new(),
                title: self.title(),
                description: desc,
            }
        }

        fn activate(&mut self, _x: i32, _y: i32) {
            let next = !self.state.mic_muted;
            self.state.mic_muted = next;
            self.mic_muted_flag.store(next, Ordering::Release);
            self.emit(TrayCommand::SetMicMuted(next));
        }

        fn secondary_activate(&mut self, _x: i32, _y: i32) {
            let next = !self.state.updates_muted;
            self.state.updates_muted = next;
            self.emit(TrayCommand::SetUpdatesMuted(next));
        }

        fn menu(&self) -> Vec<MenuItem<Self>> {
            let mut items: Vec<MenuItem<Self>> = vec![
                StandardItem {
                    label: format!("Jimmy — {}", self.status_text()),
                    enabled: false,
                    ..Default::default()
                }
                .into(),
                SubMenu {
                    label: "Icon Guide (What Colors Mean)".into(),
                    icon_name: "help-about".into(),
                    submenu: vec![
                        StandardItem {
                            label: format!("Gray Circle — Standby (say \"{}\" or hold PTT)", self.state.wake_phrase),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                        StandardItem {
                            label: "Bright Green Circle — TALK NOW (mic open, no wake word needed)".into(),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                        StandardItem {
                            label: "Green ||| Badge — Actively picking up your voice".into(),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                        StandardItem {
                            label: "Amber Circle (...) — Thinking".into(),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                        StandardItem {
                            label: "Sky Blue Circle ()) — Jimmy speaking".into(),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                        StandardItem {
                            label: "Red Slash — Mic muted".into(),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                        StandardItem {
                            label: "Gold Corner (▸) — Background Action Jimmy running a task".into(),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                        StandardItem {
                            label: "Orange Corner (!) — Paused speech or unresolved go-ahead waiting".into(),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                        StandardItem {
                            label: "Red Top-Left (●) — Recording meeting (mic + system audio)".into(),
                            enabled: false,
                            ..Default::default()
                        }
                        .into(),
                    ],
                    ..Default::default()
                }
                .into(),
            ];
            if let Some(last) = &self.state.last_summary {
                let preview: String = last.chars().take(64).collect();
                items.push(
                    StandardItem {
                        label: format!("Last: {preview}"),
                        enabled: false,
                        ..Default::default()
                    }
                    .into(),
                );
            }
            items.push(MenuItem::Separator);

            let mute_label = match &self.state.mute_hotkey {
                Some(hk) => format!("Mute Microphone ({hk})"),
                None => "Mute Microphone".into(),
            };
            items.push(
                CheckmarkItem {
                    label: mute_label,
                    checked: self.state.mic_muted,
                    activate: Box::new(|this: &mut Self| {
                        let next = !this.state.mic_muted;
                        this.state.mic_muted = next;
                        this.mic_muted_flag.store(next, Ordering::Release);
                        this.emit(TrayCommand::SetMicMuted(next));
                    }),
                    ..Default::default()
                }
                .into(),
            );
            let meeting_rec = self.state.flags.meeting_recording;
            items.push(
                StandardItem {
                    label: if meeting_rec {
                        "Stop Meeting Recording & Summarize".into()
                    } else {
                        "Start Meeting Recording (Mic + System)".into()
                    },
                    icon_name: if meeting_rec {
                        "media-playback-stop".into()
                    } else {
                        "media-record".into()
                    },
                    activate: Box::new(|this: &mut Self| {
                        this.emit(TrayCommand::ToggleMeetingRecording);
                    }),
                    ..Default::default()
                }
                .into(),
            );
            if self.state.plexa_enabled {
                items.push(
                    CheckmarkItem {
                        label: "Auto-Pilot (Keep Models Working)".into(),
                        checked: self.state.auto_pilot,
                        activate: Box::new(|this: &mut Self| {
                            let next = !this.state.auto_pilot;
                            this.state.auto_pilot = next;
                            this.emit(TrayCommand::SetAutoPilot(next));
                        }),
                        ..Default::default()
                    }
                    .into(),
                );
                items.push(
                    CheckmarkItem {
                        label: "Mute Auto-Updates".into(),
                        checked: self.state.updates_muted,
                        activate: Box::new(|this: &mut Self| {
                            let next = !this.state.updates_muted;
                            this.state.updates_muted = next;
                            this.emit(TrayCommand::SetUpdatesMuted(next));
                        }),
                        ..Default::default()
                    }
                    .into(),
                );
            }
            items.push(
                CheckmarkItem {
                    label: "Mute Voice Replies (Silent)".into(),
                    checked: self.state.tts_muted,
                    activate: Box::new(|this: &mut Self| {
                        let next = !this.state.tts_muted;
                        this.state.tts_muted = next;
                        this.emit(TrayCommand::SetTtsMuted(next));
                    }),
                    ..Default::default()
                }
                .into(),
            );
            items.push(
                CheckmarkItem {
                    label: "Transcription Audio Cue".into(),
                    checked: self.state.cue_enabled,
                    activate: Box::new(|this: &mut Self| {
                        let next = !this.state.cue_enabled;
                        this.state.cue_enabled = next;
                        this.emit(TrayCommand::SetCueEnabled(next));
                    }),
                    ..Default::default()
                }
                .into(),
            );
            items.push(
                CheckmarkItem {
                    label: "Keep Awake (Prevent Idle / Sleep)".into(),
                    checked: self.state.keep_awake,
                    activate: Box::new(|this: &mut Self| {
                        let next = !this.state.keep_awake;
                        this.state.keep_awake = next;
                        this.emit(TrayCommand::SetKeepAwake(next));
                    }),
                    ..Default::default()
                }
                .into(),
            );
            if self.state.aec_available {
                items.push(
                    CheckmarkItem {
                        label: "Echo Cancellation (Cancel Speakers / TV)".into(),
                        checked: self.state.aec_enabled,
                        activate: Box::new(|this: &mut Self| {
                            let next = !this.state.aec_enabled;
                            this.state.aec_enabled = next;
                            this.emit(TrayCommand::SetAecEnabled(next));
                        }),
                        ..Default::default()
                    }
                    .into(),
                );
            }
            items.push(
                CheckmarkItem {
                    label: "Wake Greeting (\"What's up?\")".into(),
                    checked: self.state.wake_reply,
                    activate: Box::new(|this: &mut Self| {
                        let next = !this.state.wake_reply;
                        this.state.wake_reply = next;
                        this.emit(TrayCommand::SetWakeReply(next));
                    }),
                    ..Default::default()
                }
                .into(),
            );

            items.push(MenuItem::Separator);

            let ptt_hint = self
                .state
                .ptt_hotkey
                .as_deref()
                .map(|hk| format!(" (Hold {hk})"))
                .unwrap_or_default();
            items.push(
                SubMenu {
                    label: "Listening Mode".into(),
                    submenu: vec![
                        RadioGroup {
                            selected: usize::from(self.state.mode == Mode::Ptt),
                            select: Box::new(|this: &mut Self, idx| {
                                let next = if idx == 1 { Mode::Ptt } else { Mode::Wake };
                                this.state.mode = next;
                                this.emit(TrayCommand::SetMode(next));
                            }),
                            options: vec![
                                RadioItem {
                                    label: format!(
                                        "Wake Word (\"{}\") + Push-to-Talk{ptt_hint}",
                                        self.state.wake_phrase
                                    ),
                                    ..Default::default()
                                },
                                RadioItem {
                                    label: format!("Push-to-Talk Only{ptt_hint}"),
                                    ..Default::default()
                                },
                            ],
                        }
                        .into(),
                    ],
                    ..Default::default()
                }
                .into(),
            );

            items.push(
                SubMenu {
                    label: format!(
                        "Pause Tolerance ({:.1}s)",
                        f64::from(self.state.endpoint_ms) / 1000.0
                    ),
                    submenu: vec![
                        RadioGroup {
                            selected: self.selected_pause_index(),
                            select: Box::new(|this: &mut Self, idx| {
                                if let Some((_, ms)) = PAUSE_OPTIONS.get(idx) {
                                    this.state.endpoint_ms = *ms;
                                    this.emit(TrayCommand::SetEndpointMs(*ms));
                                }
                            }),
                            options: PAUSE_OPTIONS
                                .iter()
                                .map(|(label, _)| RadioItem {
                                    label: (*label).to_owned(),
                                    ..Default::default()
                                })
                                .collect(),
                        }
                        .into(),
                    ],
                    ..Default::default()
                }
                .into(),
            );

            if self.state.plexa_enabled {
                items.push(
                    SubMenu {
                        label: "Plexa Watch Mode".into(),
                        submenu: vec![
                            RadioGroup {
                                selected: if self.state.updates_muted {
                                    2
                                } else {
                                    match self.state.update_scope {
                                        UpdateScope::All => 0,
                                        UpdateScope::Touched => 1,
                                    }
                                },
                                select: Box::new(|this: &mut Self, idx| match idx {
                                    0 => {
                                        this.state.updates_muted = false;
                                        this.state.update_scope = UpdateScope::All;
                                        this.emit(TrayCommand::SetUpdatesMuted(false));
                                        this.emit(TrayCommand::SetUpdateScope(UpdateScope::All));
                                    }
                                    1 => {
                                        this.state.updates_muted = false;
                                        this.state.update_scope = UpdateScope::Touched;
                                        this.emit(TrayCommand::SetUpdatesMuted(false));
                                        this.emit(TrayCommand::SetUpdateScope(UpdateScope::Touched));
                                    }
                                    _ => {
                                        this.state.updates_muted = true;
                                        this.emit(TrayCommand::SetUpdatesMuted(true));
                                    }
                                }),
                                options: vec![
                                    RadioItem {
                                        label: "All Sessions (Finished, Questions, Errors)".into(),
                                        ..Default::default()
                                    },
                                    RadioItem {
                                        label: "Only Sessions I Talked To".into(),
                                        ..Default::default()
                                    },
                                    RadioItem {
                                        label: "Quiet (On-Demand Only)".into(),
                                        ..Default::default()
                                    },
                                ],
                            }
                            .into(),
                        ],
                        ..Default::default()
                    }
                    .into(),
                );
            }

            if !self.state.available_backends.is_empty() {
                let active_label = self
                    .state
                    .backend
                    .map(BackendKind::display_name)
                    .unwrap_or("Auto");
                items.push(
                    SubMenu {
                        label: format!("Assistant Backend ({active_label})"),
                        submenu: vec![
                            RadioGroup {
                                selected: self.selected_backend_index(),
                                select: Box::new(|this: &mut Self, idx| {
                                    if let Some(&kind) = this.state.available_backends.get(idx) {
                                        this.state.backend = Some(kind);
                                        let def_model = kind.default_model();
                                        this.state.model = if def_model.is_empty() {
                                            "default".into()
                                        } else {
                                            def_model.to_owned()
                                        };
                                        this.emit(TrayCommand::SetBackend(kind));
                                    }
                                }),
                                options: self
                                    .state
                                    .available_backends
                                    .iter()
                                    .map(|b| RadioItem {
                                        label: b.display_name().to_owned(),
                                        ..Default::default()
                                    })
                                    .collect(),
                            }
                            .into(),
                        ],
                        ..Default::default()
                    }
                    .into(),
                );
            }

            let model_choices = self.active_model_choices();
            if !model_choices.is_empty() {
                let model_disp = if self.state.model.trim().is_empty() {
                    "default"
                } else {
                    self.state.model.as_str()
                };
                items.push(
                    SubMenu {
                        label: format!("Assistant Model ({model_disp})"),
                        submenu: vec![
                            RadioGroup {
                                selected: self.selected_model_index(),
                                select: Box::new(|this: &mut Self, idx| {
                                    let choices = this.active_model_choices();
                                    if let Some((_, id)) = choices.get(idx) {
                                        this.state.model = if id.is_empty() {
                                            "default".into()
                                        } else {
                                            (*id).to_owned()
                                        };
                                        this.emit(TrayCommand::SetModel((*id).to_owned()));
                                    }
                                }),
                                options: model_choices
                                    .iter()
                                    .map(|(label, _)| RadioItem {
                                        label: (*label).to_owned(),
                                        ..Default::default()
                                    })
                                    .collect(),
                            }
                            .into(),
                        ],
                        ..Default::default()
                    }
                    .into(),
                );
            }

            if self.state.plexa_enabled {
                items.push(
                    SubMenu {
                        label: "Stale Session Filter".into(),
                        submenu: vec![
                            RadioGroup {
                                selected: self.selected_stale_index(),
                                select: Box::new(|this: &mut Self, idx| {
                                    if let Some((_, hours)) = STALE_OPTIONS.get(idx) {
                                        this.state.stale_hours = *hours;
                                        this.emit(TrayCommand::SetStaleHours(*hours));
                                    }
                                }),
                                options: STALE_OPTIONS
                                    .iter()
                                    .map(|(label, _)| RadioItem {
                                        label: (*label).to_owned(),
                                        ..Default::default()
                                    })
                                    .collect(),
                            }
                            .into(),
                        ],
                        ..Default::default()
                    }
                    .into(),
                );
            }

            items.push(MenuItem::Separator);

            if self.state.plexa_enabled {
                items.push(
                    StandardItem {
                        label: "Refresh Plexa Hotwords".into(),
                        icon_name: "view-refresh".into(),
                        activate: Box::new(|this: &mut Self| {
                            this.emit(TrayCommand::RefreshHotwords);
                        }),
                        ..Default::default()
                    }
                    .into(),
                );
            }
            if self.state.unresolved_count > 0 {
                items.push(
                    StandardItem {
                        label: format!(
                            "Dismiss All Unresolved ({})",
                            self.state.unresolved_count
                        ),
                        icon_name: "dialog-ok-apply".into(),
                        activate: Box::new(|this: &mut Self| {
                            this.state.unresolved_count = 0;
                            this.emit(TrayCommand::DismissAllUnresolved);
                        }),
                        ..Default::default()
                    }
                    .into(),
                );
            }
            items.push(
                StandardItem {
                    label: "Reset Operator Context".into(),
                    icon_name: "edit-clear-history".into(),
                    activate: Box::new(|this: &mut Self| {
                        this.emit(TrayCommand::ResetContext);
                    }),
                    ..Default::default()
                }
                .into(),
            );
            items.push(
                StandardItem {
                    label: "Open Notes Vault".into(),
                    icon_name: "folder-open".into(),
                    activate: Box::new(|this: &mut Self| {
                        let _ = Command::new("xdg-open").arg(&this.state.notes_dir).spawn();
                    }),
                    ..Default::default()
                }
                .into(),
            );
            items.push(
                StandardItem {
                    label: "Edit Operator Instructions".into(),
                    icon_name: "document-edit".into(),
                    activate: Box::new(|this: &mut Self| {
                        let path = this
                            .state
                            .instructions_path
                            .clone()
                            .or_else(jimmy_plaud::operator::default_custom_instructions_path);
                        if let Some(path) = path {
                            if !path.is_file() {
                                if let Some(parent) = path.parent() {
                                    let _ = fs::create_dir_all(parent);
                                }
                                let _ = fs::write(&path, STARTER_INSTRUCTIONS);
                            }
                            let _ = Command::new("xdg-open").arg(&path).spawn();
                        }
                    }),
                    ..Default::default()
                }
                .into(),
            );

            items.push(MenuItem::Separator);
            let update_label = match &self.state.available_update {
                Some(ver) => format!("Install Update (v{ver})"),
                None => format!("Check for Updates (v{})", crate::updater::CURRENT_VERSION),
            };
            let has_update = self.state.available_update.is_some();
            items.push(
                StandardItem {
                    label: update_label,
                    icon_name: "system-software-update".into(),
                    activate: Box::new(move |this: &mut Self| {
                        this.emit(if has_update {
                            TrayCommand::InstallUpdate
                        } else {
                            TrayCommand::CheckForUpdates
                        });
                    }),
                    ..Default::default()
                }
                .into(),
            );
            items.push(
                StandardItem {
                    label: "Quit Jimmy".into(),
                    icon_name: "application-exit".into(),
                    activate: Box::new(|this: &mut Self| {
                        this.stop_flag.store(true, Ordering::Release);
                        this.emit(TrayCommand::Quit);
                    }),
                    ..Default::default()
                }
                .into(),
            );
            items
        }
    }

    pub fn spawn(
        state: TrayState,
        tx: mpsc::Sender<TrayCommand>,
        mic_muted_flag: Arc<AtomicBool>,
        stop_flag: Arc<AtomicBool>,
    ) -> anyhow::Result<TrayHandle> {
        let tray = JimmyTray {
            state,
            tx,
            mic_muted_flag,
            stop_flag,
        };
        let handle = tray
            .spawn()
            .map_err(|e| anyhow::anyhow!("spawn system tray icon: {e}"))?;
        Ok(TrayHandle { handle })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn sample_state() -> TrayState {
            TrayState {
                activity: TrayActivity::Listening,
                flags: TrayStatusFlags::default(),
                mic_muted: false,
                updates_muted: false,
                auto_pilot: true,
                tts_muted: false,
                cue_enabled: true,
                keep_awake: true,
                aec_enabled: true,
                aec_available: true,
                wake_reply: true,
                dry_run: false,
                plexa_enabled: true,
                backend: Some(BackendKind::Agy),
                available_backends: vec![BackendKind::Agy, BackendKind::Claude],
                update_scope: UpdateScope::All,
                model: "gemini-helium-low".into(),
                stale_hours: 24,
                wake_phrase: "hey jimmy".into(),
                mute_hotkey: None,
                ptt_hotkey: None,
                mode: Mode::Wake,
                endpoint_ms: 4_000,
                queued_updates: 0,
                queued_tasks: 0,
                unresolved_count: 0,
                sessions_count: 1,
                last_summary: None,
                available_update: None,
                notes_dir: PathBuf::from("/tmp"),
                instructions_path: None,
            }
        }

        #[test]
        fn renders_valid_32x32_and_64x64_argb_icons_for_all_states_and_concurrent_badges() {
            let standby = sample_state();
            let standby64 = compose_argb_icon(64, &standby);
            assert_eq!(standby64.len(), 64 * 64 * 4);
            // Center pixel is opaque.
            assert_eq!(standby64[(32 * 64 + 32) * 4], 255);
            assert!(!can_talk_now(&standby));
            assert!(describe_concurrent_states(&standby).contains("Standby"));

            // "Hey Jimmy" activated (turn_open = true): bright green TALK NOW state!
            let mut talk_now = sample_state();
            talk_now.flags.turn_open = true;
            assert!(can_talk_now(&talk_now));
            let talk64 = compose_argb_icon(64, &talk_now);
            assert_ne!(
                talk64, standby64,
                "TALK NOW (bright green) must be visually distinct from Standby (slate gray)"
            );
            assert!(describe_concurrent_states(&talk_now).contains("TALK NOW"));

            // Hearing voice + background Action Jimmy + paused/unresolved waiting + meeting REC:
            let mut multi = sample_state();
            multi.flags = TrayStatusFlags {
                turn_open: true,
                transcribing: true,
                voice_thinking: false,
                action_acting: true,
                interrupted: true,
                speaking: false,
                follow_up: false,
                meeting_recording: true,
            };
            multi.queued_tasks = 2;
            multi.unresolved_count = 1;
            let multi32 = compose_argb_icon(32, &multi);
            let multi64 = compose_argb_icon(64, &multi);
            assert_eq!(multi32.len(), 32 * 32 * 4);
            assert_eq!(multi64.len(), 64 * 64 * 4);
            assert_ne!(multi64, talk64, "voice bars & corner badges must visibly change icon");
            let desc = describe_concurrent_states(&multi);
            assert!(desc.contains("REC Meeting"), "{desc}");
            assert!(desc.contains("TALK NOW"), "{desc}");
            assert!(desc.contains("Hearing your voice"), "{desc}");
            assert!(desc.contains("Action Jimmy (2)"), "{desc}");
            assert!(desc.contains("Paused speech"), "{desc}");
            assert!(desc.contains("Unresolved (1)"), "{desc}");
        }
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::{
        ffi::c_void,
        mem::size_of,
        process::Command,
        ptr,
        sync::{Mutex, mpsc},
        thread,
    };

    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_APP: u32 = 0x8000;
    const WM_TRAY_CALLBACK: u32 = WM_APP + 1;
    const WM_TRAY_REFRESH: u32 = WM_APP + 2;
    const WM_LBUTTONUP: usize = 0x0202;
    const WM_RBUTTONUP: usize = 0x0205;
    const WM_CONTEXTMENU: usize = 0x007B;

    const NIM_ADD: u32 = 0x0000_0000;
    const NIM_MODIFY: u32 = 0x0000_0001;
    const NIM_DELETE: u32 = 0x0000_0002;
    const NIF_MESSAGE: u32 = 0x0000_0001;
    const NIF_ICON: u32 = 0x0000_0002;
    const NIF_TIP: u32 = 0x0000_0004;

    const IMAGE_ICON: u32 = 1;
    const LR_DEFAULTSIZE: u32 = 0x0000_0040;
    const LR_SHARED: u32 = 0x0000_8000;
    const IDI_APPLICATION: usize = 32512;

    const MF_STRING: u32 = 0x0000_0000;
    const MF_GRAYED: u32 = 0x0000_0001;
    const MF_CHECKED: u32 = 0x0000_0008;
    const MF_POPUP: u32 = 0x0000_0010;
    const MF_SEPARATOR: u32 = 0x0000_0800;
    const TPM_RIGHTALIGN: u32 = 0x0008;
    const TPM_BOTTOMALIGN: u32 = 0x0020;
    const TPM_RETURNCMD: u32 = 0x0100;
    const TPM_NONOTIFY: u32 = 0x0080;

    const GWLP_USERDATA: i32 = -21;

    const ID_MUTE: usize = 1001;
    const ID_UPDATES_MUTE: usize = 1002;
    const ID_TTS_MUTE: usize = 1003;
    const ID_KEEP_AWAKE: usize = 1004;
    const ID_MODE_WAKE: usize = 1005;
    const ID_MODE_PTT: usize = 1006;
    const ID_UPDATE: usize = 1007;
    const ID_OPEN_NOTES: usize = 1008;
    const ID_QUIT: usize = 1009;
    const ID_CUE: usize = 1010;
    const ID_DISMISS_UNRESOLVED: usize = 1011;
    const ID_MEETING_REC: usize = 1012;
    const ID_AUTO_PILOT: usize = 1013;
    const ID_BACKEND_BASE: usize = 2000;
    const ID_MODEL_BASE: usize = 3000;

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

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: *mut c_void,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    struct NotifyIconDataW {
        cb_size: u32,
        hwnd: *mut c_void,
        u_id: u32,
        u_flags: u32,
        u_callback_message: u32,
        h_icon: *mut c_void,
        sz_tip: [u16; 128],
        dw_state: u32,
        dw_state_mask: u32,
        sz_info: [u16; 256],
        u_timeout_or_version: u32,
        sz_info_title: [u16; 64],
        dw_info_flags: u32,
        guid_item: Guid,
        h_balloon_icon: *mut c_void,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
    }

    #[repr(C)]
    struct IconInfo {
        f_icon: i32,
        x_hotspot: u32,
        y_hotspot: u32,
        hbm_mask: *mut c_void,
        hbm_color: *mut c_void,
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateBitmap(
            n_width: i32,
            n_height: i32,
            n_planes: u32,
            n_bit_count: u32,
            lp_bits: *const c_void,
        ) -> *mut c_void;
        fn DeleteObject(ho: *mut c_void) -> i32;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn CreateIconIndirect(piconinfo: *const IconInfo) -> *mut c_void;
        fn DestroyIcon(h_icon: *mut c_void) -> i32;
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            hwnd_parent: *mut c_void,
            h_menu: *mut c_void,
            h_instance: *mut c_void,
            lp_param: *mut c_void,
        ) -> *mut c_void;
        fn DestroyWindow(hwnd: *mut c_void) -> i32;
        fn DefWindowProcW(hwnd: *mut c_void, msg: u32, w_param: usize, l_param: isize) -> isize;
        fn GetMessageW(lp_msg: *mut Msg, hwnd: *mut c_void, min: u32, max: u32) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> isize;
        fn PostMessageW(hwnd: *mut c_void, msg: u32, w_param: usize, l_param: isize) -> i32;
        fn PostQuitMessage(exit_code: i32);
        fn SetWindowLongPtrW(hwnd: *mut c_void, index: i32, new_long: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: *mut c_void, index: i32) -> isize;
        fn LoadImageW(
            h_inst: *mut c_void,
            name: *const u16,
            r#type: u32,
            cx: i32,
            cy: i32,
            fu_load: u32,
        ) -> *mut c_void;
        fn LoadIconW(h_inst: *mut c_void, icon_name: *const u16) -> *mut c_void;
        fn RegisterWindowMessageW(lp_string: *const u16) -> u32;
        fn CreatePopupMenu() -> *mut c_void;
        fn AppendMenuW(
            h_menu: *mut c_void,
            u_flags: u32,
            u_id_new_item: usize,
            lp_new_item: *const u16,
        ) -> i32;
        fn TrackPopupMenu(
            h_menu: *mut c_void,
            u_flags: u32,
            x: i32,
            y: i32,
            n_reserved: i32,
            hwnd: *mut c_void,
            prc_rect: *const c_void,
        ) -> i32;
        fn DestroyMenu(h_menu: *mut c_void) -> i32;
        fn GetCursorPos(lp_point: *mut Point) -> i32;
        fn SetForegroundWindow(hwnd: *mut c_void) -> i32;
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn Shell_NotifyIconW(dw_message: u32, lp_data: *mut NotifyIconDataW) -> i32;
    }

    struct SharedTray {
        state: Mutex<TrayState>,
        tx: mpsc::Sender<TrayCommand>,
        mic_muted_flag: Arc<AtomicBool>,
        stop_flag: Arc<AtomicBool>,
        icon_listening: usize,
        icon_transcribing: usize,
        icon_muted: usize,
        dynamic_icon: Mutex<usize>,
        taskbar_created_msg: u32,
    }

    pub struct TrayHandle {
        shared: Arc<SharedTray>,
        hwnd: usize,
        thread: Option<thread::JoinHandle<()>>,
    }

    impl TrayHandle {
        pub fn update(&self, f: impl FnOnce(&mut TrayState) + Send + 'static) {
            if let Ok(mut guard) = self.shared.state.lock() {
                f(&mut guard);
            }
            if self.hwnd != 0 {
                unsafe {
                    PostMessageW(self.hwnd as *mut c_void, WM_TRAY_REFRESH, 0, 0);
                }
            }
        }
    }

    impl Drop for TrayHandle {
        fn drop(&mut self) {
            if self.hwnd != 0 {
                unsafe {
                    PostMessageW(self.hwnd as *mut c_void, WM_CLOSE, 0, 0);
                }
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    fn wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn fill_tip(buf: &mut [u16; 128], text: &str) {
        buf.fill(0);
        for (slot, ch) in buf.iter_mut().take(127).zip(text.encode_utf16()) {
            *slot = ch;
        }
    }

    fn tooltip_for(state: &TrayState) -> String {
        let status = describe_concurrent_states(state);
        if let Some(ver) = &state.available_update {
            format!("Jimmy — {status} (Update v{ver} ready)")
        } else {
            format!("Jimmy — {status} (v{})", crate::updater::CURRENT_VERSION)
        }
    }

    unsafe fn create_hicon_from_argb(size: usize, argb: &[u8]) -> *mut c_void {
        if argb.len() != size * size * 4 {
            return ptr::null_mut();
        }
        // Convert ARGB -> BGRA for 32-bit Windows DIB icon bitmap.
        let mut bgra = Vec::with_capacity(argb.len());
        for px in argb.as_chunks::<4>().0 {
            bgra.push(px[3]); // B
            bgra.push(px[2]); // G
            bgra.push(px[1]); // R
            bgra.push(px[0]); // A
        }
        let mask_bytes = vec![0u8; (size * size).div_ceil(8)];
        unsafe {
            let color_bmp = CreateBitmap(
                size as i32,
                size as i32,
                1,
                32,
                bgra.as_ptr() as *const c_void,
            );
            if color_bmp.is_null() {
                return ptr::null_mut();
            }
            let mask_bmp = CreateBitmap(
                size as i32,
                size as i32,
                1,
                1,
                mask_bytes.as_ptr() as *const c_void,
            );
            if mask_bmp.is_null() {
                DeleteObject(color_bmp);
                return ptr::null_mut();
            }
            let info = IconInfo {
                f_icon: 1,
                x_hotspot: 0,
                y_hotspot: 0,
                hbm_mask: mask_bmp,
                hbm_color: color_bmp,
            };
            let hicon = CreateIconIndirect(&info);
            DeleteObject(color_bmp);
            DeleteObject(mask_bmp);
            hicon
        }
    }

    fn make_nid(hwnd: *mut c_void, icon: *mut c_void, tip: &str) -> NotifyIconDataW {
        let mut nid = NotifyIconDataW {
            cb_size: size_of::<NotifyIconDataW>() as u32,
            hwnd,
            u_id: 1,
            u_flags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            u_callback_message: WM_TRAY_CALLBACK,
            h_icon: icon,
            sz_tip: [0u16; 128],
            dw_state: 0,
            dw_state_mask: 0,
            sz_info: [0u16; 256],
            u_timeout_or_version: 0,
            sz_info_title: [0u16; 64],
            dw_info_flags: 0,
            guid_item: Guid {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            },
            h_balloon_icon: ptr::null_mut(),
        };
        fill_tip(&mut nid.sz_tip, tip);
        nid
    }

    unsafe fn refresh_icon(hwnd: *mut c_void, shared: &SharedTray, add: bool) {
        let state = shared.state.lock().ok().map(|s| s.clone());
        let (tip, h_icon, new_dynamic) = if let Some(s) = &state {
            let argb = compose_argb_icon(32, s);
            let dyn_icon = unsafe { create_hicon_from_argb(32, &argb) };
            let fallback = if s.mic_muted {
                shared.icon_muted
            } else if s.flags.transcribing || s.activity == TrayActivity::Hearing {
                shared.icon_transcribing
            } else {
                shared.icon_listening
            } as *mut c_void;
            if !dyn_icon.is_null() {
                (tooltip_for(s), dyn_icon, Some(dyn_icon as usize))
            } else {
                (tooltip_for(s), fallback, None)
            }
        } else {
            ("Jimmy".into(), shared.icon_listening as *mut c_void, None)
        };
        let mut nid = make_nid(hwnd, h_icon, &tip);
        unsafe {
            Shell_NotifyIconW(if add { NIM_ADD } else { NIM_MODIFY }, &mut nid);
        }
        if let Some(next_dyn) = new_dynamic
            && let Ok(mut prev) = shared.dynamic_icon.lock()
        {
            let old = std::mem::replace(&mut *prev, next_dyn);
            if old != 0 {
                unsafe {
                    DestroyIcon(old as *mut c_void);
                }
            }
        }
    }

    unsafe fn show_menu(hwnd: *mut c_void, shared: &SharedTray) {
        let state = match shared.state.lock() {
            Ok(g) => g.clone(),
            Err(_) => return,
        };
        unsafe {
            let menu = CreatePopupMenu();
            if menu.is_null() {
                return;
            }
            let title = wide_null(&tooltip_for(&state));
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, title.as_ptr());
            let assistant_line = match state.backend {
                Some(kind) => {
                    let m = if state.model.trim().is_empty() {
                        "default"
                    } else {
                        state.model.as_str()
                    };
                    format!("Assistant: {} ({m})", kind.display_name())
                }
                None => "Assistant: No AI CLI found (install Claude Code / Codex / OpenCode)".into(),
            };
            let assistant_w = wide_null(&assistant_line);
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, assistant_w.as_ptr());
            let key = wide_null("Gray=Standby | Green=Talk Now | Amber=Think | Blue=Speak");
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, key.as_ptr());
            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());

            let mute_label = match &state.mute_hotkey {
                Some(hk) => format!("Mute Microphone ({hk})"),
                None => "Mute Microphone".into(),
            };
            let mute_w = wide_null(&mute_label);
            AppendMenuW(
                menu,
                MF_STRING | if state.mic_muted { MF_CHECKED } else { 0 },
                ID_MUTE,
                mute_w.as_ptr(),
            );

            let meeting_label = if state.flags.meeting_recording {
                "Stop Meeting Recording & Summarize"
            } else {
                "Start Meeting Recording (Mic + System)"
            };
            let meeting_w = wide_null(meeting_label);
            AppendMenuW(
                menu,
                MF_STRING | if state.flags.meeting_recording { MF_CHECKED } else { 0 },
                ID_MEETING_REC,
                meeting_w.as_ptr(),
            );

            if state.plexa_enabled {
                let ap_w = wide_null("Auto-Pilot (Keep Models Working)");
                AppendMenuW(
                    menu,
                    MF_STRING | if state.auto_pilot { MF_CHECKED } else { 0 },
                    ID_AUTO_PILOT,
                    ap_w.as_ptr(),
                );
                let upd_mute_w = wide_null("Mute Auto-Updates");
                AppendMenuW(
                    menu,
                    MF_STRING | if state.updates_muted { MF_CHECKED } else { 0 },
                    ID_UPDATES_MUTE,
                    upd_mute_w.as_ptr(),
                );
            }

            let tts_w = wide_null("Mute Voice Replies");
            AppendMenuW(
                menu,
                MF_STRING | if state.tts_muted { MF_CHECKED } else { 0 },
                ID_TTS_MUTE,
                tts_w.as_ptr(),
            );

            let cue_w = wide_null("Transcription Audio Cue");
            AppendMenuW(
                menu,
                MF_STRING | if state.cue_enabled { MF_CHECKED } else { 0 },
                ID_CUE,
                cue_w.as_ptr(),
            );

            let awake_w = wide_null("Keep Awake");
            AppendMenuW(
                menu,
                MF_STRING | if state.keep_awake { MF_CHECKED } else { 0 },
                ID_KEEP_AWAKE,
                awake_w.as_ptr(),
            );

            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());

            let wake_w = wide_null(&format!("Wake Word (\"{}\") + PTT", state.wake_phrase));
            AppendMenuW(
                menu,
                MF_STRING | if state.mode != Mode::Ptt { MF_CHECKED } else { 0 },
                ID_MODE_WAKE,
                wake_w.as_ptr(),
            );
            let ptt_w = wide_null("Push-to-Talk Only");
            AppendMenuW(
                menu,
                MF_STRING | if state.mode == Mode::Ptt { MF_CHECKED } else { 0 },
                ID_MODE_PTT,
                ptt_w.as_ptr(),
            );

            let mut submenus_to_destroy: Vec<*mut c_void> = Vec::new();
            if !state.available_backends.is_empty() {
                let sub = CreatePopupMenu();
                if !sub.is_null() {
                    for (idx, &kind) in state.available_backends.iter().enumerate() {
                        let label_w = wide_null(kind.display_name());
                        let checked = if state.backend == Some(kind) {
                            MF_CHECKED
                        } else {
                            0
                        };
                        AppendMenuW(sub, MF_STRING | checked, ID_BACKEND_BASE + idx, label_w.as_ptr());
                    }
                    let sub_title = wide_null("Assistant Backend");
                    AppendMenuW(menu, MF_POPUP, sub as usize, sub_title.as_ptr());
                    submenus_to_destroy.push(sub);
                }
            }
            let model_choices = state.backend.map(BackendKind::model_choices).unwrap_or(&[]);
            if !model_choices.is_empty() {
                let sub = CreatePopupMenu();
                if !sub.is_null() {
                    let current = if state.model == "default" {
                        ""
                    } else {
                        state.model.as_str()
                    };
                    for (idx, (label, id)) in model_choices.iter().enumerate() {
                        let label_w = wide_null(label);
                        let checked = if *id == current { MF_CHECKED } else { 0 };
                        AppendMenuW(sub, MF_STRING | checked, ID_MODEL_BASE + idx, label_w.as_ptr());
                    }
                    let sub_title = wide_null("Assistant Model");
                    AppendMenuW(menu, MF_POPUP, sub as usize, sub_title.as_ptr());
                    submenus_to_destroy.push(sub);
                }
            }

            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());

            if state.unresolved_count > 0 {
                let unres_w = wide_null(&format!(
                    "Dismiss All Unresolved ({})",
                    state.unresolved_count
                ));
                AppendMenuW(menu, MF_STRING, ID_DISMISS_UNRESOLVED, unres_w.as_ptr());
            }

            let update_label = match &state.available_update {
                Some(ver) => format!("Install Update (v{ver})"),
                None => format!("Check for Updates (v{})", crate::updater::CURRENT_VERSION),
            };
            let update_w = wide_null(&update_label);
            AppendMenuW(menu, MF_STRING, ID_UPDATE, update_w.as_ptr());

            let notes_w = wide_null("Open Notes Folder");
            AppendMenuW(menu, MF_STRING, ID_OPEN_NOTES, notes_w.as_ptr());

            AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
            let quit_w = wide_null("Quit Jimmy");
            AppendMenuW(menu, MF_STRING, ID_QUIT, quit_w.as_ptr());

            let mut pt = Point { x: 0, y: 0 };
            GetCursorPos(&mut pt);
            SetForegroundWindow(hwnd);
            let cmd = TrackPopupMenu(
                menu,
                TPM_RIGHTALIGN | TPM_BOTTOMALIGN | TPM_RETURNCMD | TPM_NONOTIFY,
                pt.x,
                pt.y,
                0,
                hwnd,
                ptr::null(),
            ) as usize;
            // DestroyMenu destroys attached submenus automatically; drop vec without double-free.
            drop(submenus_to_destroy);
            DestroyMenu(menu);

            match cmd {
                ID_MUTE => {
                    let next = !state.mic_muted;
                    if let Ok(mut g) = shared.state.lock() {
                        g.mic_muted = next;
                    }
                    shared.mic_muted_flag.store(next, Ordering::Release);
                    let _ = shared.tx.send(TrayCommand::SetMicMuted(next));
                    refresh_icon(hwnd, shared, false);
                }
                ID_MEETING_REC => {
                    let _ = shared.tx.send(TrayCommand::ToggleMeetingRecording);
                }
                ID_AUTO_PILOT => {
                    let next = !state.auto_pilot;
                    if let Ok(mut g) = shared.state.lock() {
                        g.auto_pilot = next;
                    }
                    let _ = shared.tx.send(TrayCommand::SetAutoPilot(next));
                }
                ID_UPDATES_MUTE => {
                    let next = !state.updates_muted;
                    if let Ok(mut g) = shared.state.lock() {
                        g.updates_muted = next;
                    }
                    let _ = shared.tx.send(TrayCommand::SetUpdatesMuted(next));
                }
                ID_TTS_MUTE => {
                    let next = !state.tts_muted;
                    if let Ok(mut g) = shared.state.lock() {
                        g.tts_muted = next;
                    }
                    let _ = shared.tx.send(TrayCommand::SetTtsMuted(next));
                }
                ID_CUE => {
                    let next = !state.cue_enabled;
                    if let Ok(mut g) = shared.state.lock() {
                        g.cue_enabled = next;
                    }
                    let _ = shared.tx.send(TrayCommand::SetCueEnabled(next));
                }
                ID_KEEP_AWAKE => {
                    let next = !state.keep_awake;
                    if let Ok(mut g) = shared.state.lock() {
                        g.keep_awake = next;
                    }
                    let _ = shared.tx.send(TrayCommand::SetKeepAwake(next));
                }
                ID_MODE_WAKE => {
                    if let Ok(mut g) = shared.state.lock() {
                        g.mode = Mode::Wake;
                    }
                    let _ = shared.tx.send(TrayCommand::SetMode(Mode::Wake));
                }
                ID_MODE_PTT => {
                    if let Ok(mut g) = shared.state.lock() {
                        g.mode = Mode::Ptt;
                    }
                    let _ = shared.tx.send(TrayCommand::SetMode(Mode::Ptt));
                }
                ID_DISMISS_UNRESOLVED => {
                    if let Ok(mut g) = shared.state.lock() {
                        g.unresolved_count = 0;
                    }
                    let _ = shared.tx.send(TrayCommand::DismissAllUnresolved);
                    refresh_icon(hwnd, shared, false);
                }
                ID_UPDATE => {
                    let _ = shared.tx.send(if state.available_update.is_some() {
                        TrayCommand::InstallUpdate
                    } else {
                        TrayCommand::CheckForUpdates
                    });
                }
                ID_OPEN_NOTES => {
                    let _ = Command::new("explorer.exe").arg(&state.notes_dir).spawn();
                }
                ID_QUIT => {
                    shared.stop_flag.store(true, Ordering::Release);
                    let _ = shared.tx.send(TrayCommand::Quit);
                }
                c if (ID_BACKEND_BASE..ID_BACKEND_BASE + 32).contains(&c) => {
                    let idx = c - ID_BACKEND_BASE;
                    if let Some(&kind) = state.available_backends.get(idx) {
                        let def_model = kind.default_model();
                        if let Ok(mut g) = shared.state.lock() {
                            g.backend = Some(kind);
                            g.model = if def_model.is_empty() {
                                "default".into()
                            } else {
                                def_model.to_owned()
                            };
                        }
                        let _ = shared.tx.send(TrayCommand::SetBackend(kind));
                    }
                }
                c if (ID_MODEL_BASE..ID_MODEL_BASE + 64).contains(&c) => {
                    let idx = c - ID_MODEL_BASE;
                    if let Some((_, id)) = model_choices.get(idx) {
                        if let Ok(mut g) = shared.state.lock() {
                            g.model = if id.is_empty() {
                                "default".into()
                            } else {
                                (*id).to_owned()
                            };
                        }
                        let _ = shared.tx.send(TrayCommand::SetModel((*id).to_owned()));
                    }
                }
                _ => {}
            }
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: *mut c_void,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *const SharedTray;
        if !ptr.is_null() {
            let shared = unsafe { &*ptr };
            if msg == shared.taskbar_created_msg && msg != 0 {
                unsafe { refresh_icon(hwnd, shared, true) };
                return 0;
            }
            match msg {
                WM_TRAY_REFRESH => {
                    unsafe { refresh_icon(hwnd, shared, false) };
                    return 0;
                }
                WM_TRAY_CALLBACK => {
                    let event = (l_param as usize) & 0xFFFF;
                    if event == WM_LBUTTONUP {
                        let next = !shared.mic_muted_flag.load(Ordering::Acquire);
                        shared.mic_muted_flag.store(next, Ordering::Release);
                        if let Ok(mut g) = shared.state.lock() {
                            g.mic_muted = next;
                        }
                        let _ = shared.tx.send(TrayCommand::SetMicMuted(next));
                        unsafe { refresh_icon(hwnd, shared, false) };
                    } else if event == WM_RBUTTONUP || event == WM_CONTEXTMENU {
                        unsafe { show_menu(hwnd, shared) };
                    }
                    return 0;
                }
                WM_CLOSE => {
                    let mut nid = make_nid(hwnd, ptr::null_mut(), "");
                    unsafe {
                        Shell_NotifyIconW(NIM_DELETE, &mut nid);
                        if let Ok(mut prev) = shared.dynamic_icon.lock() {
                            let old = std::mem::take(&mut *prev);
                            if old != 0 {
                                DestroyIcon(old as *mut c_void);
                            }
                        }
                        DestroyWindow(hwnd);
                    }
                    return 0;
                }
                WM_DESTROY => {
                    unsafe { PostQuitMessage(0) };
                    return 0;
                }
                _ => {}
            }
        }
        unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) }
    }

    pub fn spawn(
        state: TrayState,
        tx: mpsc::Sender<TrayCommand>,
        mic_muted_flag: Arc<AtomicBool>,
        stop_flag: Arc<AtomicBool>,
    ) -> anyhow::Result<TrayHandle> {
        let (ready_tx, ready_rx) = mpsc::channel::<anyhow::Result<(Arc<SharedTray>, usize)>>();
        let thread = thread::spawn(move || unsafe {
            let h_instance = GetModuleHandleW(ptr::null());
            let class_name = wide_null("JimmyTrayWindowClass");
            let wc = WndClassExW {
                cb_size: size_of::<WndClassExW>() as u32,
                style: 0,
                lpfn_wnd_proc: wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance,
                h_icon: ptr::null_mut(),
                h_cursor: ptr::null_mut(),
                hbr_background: ptr::null_mut(),
                lpsz_menu_name: ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
                h_icon_sm: ptr::null_mut(),
            };
            RegisterClassExW(&wc);

            let title = wide_null("JimmyTray");
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                h_instance,
                ptr::null_mut(),
            );
            if hwnd.is_null() {
                let _ = ready_tx.send(Err(anyhow::anyhow!("CreateWindowExW failed for tray")));
                return;
            }

            // Load embedded Jimmy mascot icons (ID 1: listening, ID 2: transcribing, ID 3: muted).
            let mut icon_listening = LoadImageW(
                h_instance,
                ptr::without_provenance(1),
                IMAGE_ICON,
                0,
                0,
                LR_DEFAULTSIZE | LR_SHARED,
            );
            if icon_listening.is_null() {
                icon_listening =
                    LoadIconW(ptr::null_mut(), ptr::without_provenance(IDI_APPLICATION));
            }
            let mut icon_transcribing = LoadImageW(
                h_instance,
                ptr::without_provenance(2),
                IMAGE_ICON,
                0,
                0,
                LR_DEFAULTSIZE | LR_SHARED,
            );
            if icon_transcribing.is_null() {
                icon_transcribing = icon_listening;
            }
            let mut icon_muted = LoadImageW(
                h_instance,
                ptr::without_provenance(3),
                IMAGE_ICON,
                0,
                0,
                LR_DEFAULTSIZE | LR_SHARED,
            );
            if icon_muted.is_null() {
                icon_muted = icon_listening;
            }
            let taskbar_msg_w = wide_null("TaskbarCreated");
            let taskbar_created_msg = RegisterWindowMessageW(taskbar_msg_w.as_ptr());

            let shared = Arc::new(SharedTray {
                state: Mutex::new(state),
                tx,
                mic_muted_flag,
                stop_flag,
                icon_listening: icon_listening as usize,
                icon_transcribing: icon_transcribing as usize,
                icon_muted: icon_muted as usize,
                dynamic_icon: Mutex::new(0),
                taskbar_created_msg,
            });
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, Arc::as_ptr(&shared) as isize);
            refresh_icon(hwnd, &shared, true);
            let _ = ready_tx.send(Ok((shared.clone(), hwnd as usize)));

            let mut msg = Msg {
                hwnd: ptr::null_mut(),
                message: 0,
                w_param: 0,
                l_param: 0,
                time: 0,
                pt: Point { x: 0, y: 0 },
                l_private: 0,
            };
            while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        });

        let (shared, hwnd) = ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("Windows tray thread exited before init"))??;
        Ok(TrayHandle {
            shared,
            hwnd,
            thread: Some(thread),
        })
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    use super::*;
    use std::sync::mpsc;

    pub struct TrayHandle;

    impl TrayHandle {
        pub fn update(&self, _f: impl FnOnce(&mut TrayState) + Send + 'static) {}
    }

    pub fn spawn(
        _state: TrayState,
        _tx: mpsc::Sender<TrayCommand>,
        _mic_muted_flag: Arc<AtomicBool>,
        _stop_flag: Arc<AtomicBool>,
    ) -> anyhow::Result<TrayHandle> {
        anyhow::bail!("System tray is only supported on Linux and Windows")
    }
}

pub use imp::{TrayHandle, spawn};
