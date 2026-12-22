//! Manage the always-on 24/7 `jimmy-plaud` systemd user service on Linux.
#[cfg(target_os = "linux")]
use anyhow::Context;
use anyhow::{Result, bail};
use clap::Subcommand;
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::{env, fs, path::Path, process::Command};

#[cfg(target_os = "linux")]
const UNIT_NAME: &str = "jimmy-plaud.service";
#[cfg(target_os = "linux")]
const WATCHDOG_SERVICE_NAME: &str = "jimmy-watchdog.service";
#[cfg(target_os = "linux")]
const WATCHDOG_TIMER_NAME: &str = "jimmy-watchdog.timer";

#[allow(clippy::large_enum_variant)]
#[derive(Subcommand, Debug, Clone)]
pub enum ServiceCommand {
    /// Install and enable the 24/7 `jimmy-plaud` systemd user service.
    Install {
        /// Binary path to execute (defaults to `~/.local/bin/jimmy` if present, else current exe).
        #[arg(long)]
        binary: Option<PathBuf>,
        /// Antigravity model for the Plexa voice operator (e.g. gemini-helium-low, gemini-4-neon-low).
        #[arg(long, env = "JIMMY_ROUTER_MODEL")]
        router_model: Option<String>,
        /// Custom wake phrase (default: "hey jimmy").
        #[arg(long)]
        wake: Option<String>,
        /// Override local Plaud notes vault directory.
        #[arg(long, env = "JIMMY_NOTES_DIR")]
        notes_dir: Option<PathBuf>,
        /// Optional extra operator instructions file.
        #[arg(long, env = "JIMMY_OPERATOR_INSTRUCTIONS")]
        instructions_file: Option<PathBuf>,
        /// Hide idle sessions older than this many hours (0 = show all).
        #[arg(long, env = "JIMMY_STALE_HOURS")]
        stale_hours: Option<u64>,
        /// Disable automatic spoken summaries when Plexa sessions finish or need input.
        #[arg(long)]
        no_auto_updates: bool,
        /// Which sessions trigger automatic updates (`all` or `touched`).
        #[arg(long)]
        auto_updates_scope: Option<String>,
        /// Disable spoken replies (log-only).
        #[arg(long)]
        no_tts: bool,
        /// Disable the desktop system tray icon.
        #[arg(long)]
        no_tray: bool,
        /// Start with Keep Awake enabled (1px virtual mouse nudge every 60s).
        #[arg(long)]
        keep_awake: bool,
        /// Global hotkey to toggle mic mute/unmute (e.g. "Ctrl+Alt+M", "Meta+Shift+M", or "none").
        #[arg(long, env = "JIMMY_MUTE_HOTKEY")]
        mute_hotkey: Option<String>,
        /// Global hold-to-talk hotkey (e.g. "Ctrl+Alt+N", or "none").
        #[arg(long, env = "JIMMY_PTT_HOTKEY")]
        ptt_hotkey: Option<String>,
        /// Run in dry-run mode (read-only Plexa queries).
        #[arg(long)]
        dry_run: bool,
        /// Write and enable the unit without starting it immediately.
        #[arg(long)]
        no_start: bool,
    },
    /// Stop, disable, and remove the `jimmy-plaud` systemd user service.
    Uninstall,
    /// Show `systemctl --user status jimmy-plaud.service`.
    Status,
    /// Restart the running `jimmy-plaud` service.
    Restart,
    /// Show recent journal logs for `jimmy-plaud.service`.
    Logs {
        /// Number of recent log lines to print.
        #[arg(short = 'n', long, default_value_t = 50)]
        lines: usize,
        /// Follow live logs (`journalctl -f`).
        #[arg(short = 'f', long)]
        follow: bool,
    },
    /// Install and enable the periodic `jimmy-watchdog.timer` systemd user timer for overnight Auto-Pilot sweeps.
    InstallWatchdog {
        /// Binary path to execute (defaults to `~/.local/bin/jimmy` if present, else current exe).
        #[arg(long)]
        binary: Option<PathBuf>,
        /// How often (in minutes) to run the Auto-Pilot Watchdog sweep (default: 5).
        #[arg(long, default_value_t = 5)]
        interval_mins: u64,
        /// Write and enable the timer without starting it immediately.
        #[arg(long)]
        no_start: bool,
    },
    /// Stop, disable, and remove `jimmy-watchdog.timer` and `jimmy-watchdog.service`.
    UninstallWatchdog,
}

pub fn run(command: ServiceCommand) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = command;
        bail!("`jimmy service` manages systemd user units and is only supported on Linux.");
    }
    #[cfg(target_os = "linux")]
    match command {
        ServiceCommand::Install {
            binary,
            router_model,
            wake,
            notes_dir,
            instructions_file,
            stale_hours,
            no_auto_updates,
            auto_updates_scope,
            no_tts,
            no_tray,
            keep_awake,
            mute_hotkey,
            ptt_hotkey,
            dry_run,
            no_start,
        } => {
            let unit_path = unit_file_path()?;
            let bin = resolve_binary(binary)?;
            let exec_start = build_exec_start(
                &bin,
                router_model.as_deref(),
                wake.as_deref(),
                notes_dir.as_deref(),
                instructions_file.as_deref(),
                stale_hours,
                no_auto_updates,
                auto_updates_scope.as_deref(),
                no_tts,
                no_tray,
                keep_awake,
                mute_hotkey.as_deref(),
                ptt_hotkey.as_deref(),
                dry_run,
            );
            let path_env = build_path_env();
            let threads = env::var("JIMMY_PARAKEET_THREADS").unwrap_or_else(|_| "4".into());
            let unit = render_unit(&exec_start, &path_env, &threads, !no_tray);
            if let Some(parent) = unit_path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&unit_path, unit)
                .with_context(|| format!("write {}", unit_path.display()))?;
            systemctl(&["--user", "daemon-reload"])?;
            if no_start {
                systemctl(&["--user", "enable", UNIT_NAME])?;
                println!(
                    "Installed and enabled {} (not started).\nStart anytime with: systemctl --user start {UNIT_NAME}",
                    unit_path.display()
                );
            } else {
                systemctl(&["--user", "enable", "--now", UNIT_NAME])?;
                println!(
                    "Installed, enabled, and started {}.\nView logs with: jimmy service logs -f",
                    unit_path.display()
                );
            }
            Ok(())
        }
        ServiceCommand::Uninstall => {
            let unit_path = unit_file_path()?;
            let _ = Command::new("systemctl")
                .args(["--user", "disable", "--now", UNIT_NAME])
                .status();
            if unit_path.is_file() {
                fs::remove_file(&unit_path)?;
            }
            let _ = Command::new("systemctl")
                .args(["--user", "daemon-reload"])
                .status();
            println!("Removed {}", unit_path.display());
            Ok(())
        }
        ServiceCommand::Status => {
            let status = Command::new("systemctl")
                .args(["--user", "status", "--no-pager", UNIT_NAME])
                .status()
                .context("run systemctl --user status")?;
            if let Ok(timer_path) = unit_file_path_for(WATCHDOG_TIMER_NAME)
                && timer_path.is_file()
            {
                let _ = Command::new("systemctl")
                    .args(["--user", "status", "--no-pager", WATCHDOG_TIMER_NAME])
                    .status();
            }
            if !status.success() {
                std::process::exit(status.code().unwrap_or(1));
            }
            Ok(())
        }
        ServiceCommand::Restart => {
            systemctl(&["--user", "restart", UNIT_NAME])?;
            println!("Restarted {UNIT_NAME}");
            Ok(())
        }
        ServiceCommand::Logs { lines, follow } => {
            let mut cmd = Command::new("journalctl");
            cmd.args(["--user", "-u", UNIT_NAME, "-n", &lines.to_string(), "--no-pager"]);
            if follow {
                cmd.arg("-f");
            }
            let status = cmd.status().context("run journalctl")?;
            if !status.success() {
                bail!("journalctl exited with status {status}");
            }
            Ok(())
        }
        ServiceCommand::InstallWatchdog {
            binary,
            interval_mins,
            no_start,
        } => {
            let interval = interval_mins.max(1);
            let bin = resolve_binary(binary)?;
            let path_env = build_path_env();
            let svc_path = unit_file_path_for(WATCHDOG_SERVICE_NAME)?;
            let timer_path = unit_file_path_for(WATCHDOG_TIMER_NAME)?;
            if let Some(parent) = svc_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let svc_unit = render_watchdog_service(&bin, &path_env);
            let timer_unit = render_watchdog_timer(interval);
            fs::write(&svc_path, svc_unit)
                .with_context(|| format!("write {}", svc_path.display()))?;
            fs::write(&timer_path, timer_unit)
                .with_context(|| format!("write {}", timer_path.display()))?;
            systemctl(&["--user", "daemon-reload"])?;
            if no_start {
                systemctl(&["--user", "enable", WATCHDOG_TIMER_NAME])?;
                println!(
                    "Installed and enabled {} (every {interval}m, not started).\nStart anytime with: systemctl --user start {WATCHDOG_TIMER_NAME}",
                    timer_path.display()
                );
            } else {
                systemctl(&["--user", "enable", "--now", WATCHDOG_TIMER_NAME])?;
                println!(
                    "Installed, enabled, and started {} (every {interval}m).\nTrigger a manual sweep anytime with: jimmy watchdog --dry-run",
                    timer_path.display()
                );
            }
            Ok(())
        }
        ServiceCommand::UninstallWatchdog => {
            let _ = Command::new("systemctl")
                .args(["--user", "disable", "--now", WATCHDOG_TIMER_NAME])
                .status();
            for name in [WATCHDOG_TIMER_NAME, WATCHDOG_SERVICE_NAME] {
                let p = unit_file_path_for(name)?;
                if p.is_file() {
                    fs::remove_file(&p)?;
                }
            }
            let _ = Command::new("systemctl")
                .args(["--user", "daemon-reload"])
                .status();
            println!("Removed {WATCHDOG_TIMER_NAME} and {WATCHDOG_SERVICE_NAME}");
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
fn unit_file_path() -> Result<PathBuf> {
    unit_file_path_for(UNIT_NAME)
}

#[cfg(target_os = "linux")]
fn unit_file_path_for(unit_name: &str) -> Result<PathBuf> {
    let base = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .context("Cannot determine ~/.config directory")?;
    Ok(base.join("systemd/user").join(unit_name))
}

#[cfg(target_os = "linux")]
fn resolve_binary(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(fs::canonicalize(&path).unwrap_or(path));
    }
    if let Some(home) = env::var_os("HOME") {
        let local_bin = PathBuf::from(home).join(".local/bin/jimmy");
        if local_bin.is_file() {
            return Ok(local_bin);
        }
    }
    env::current_exe().context("resolve current jimmy executable")
}

#[cfg(target_os = "linux")]
fn build_path_env() -> String {
    let mut entries = Vec::new();
    if let Some(home) = env::var_os("HOME") {
        entries.push(PathBuf::from(home).join(".local/bin").display().to_string());
    }
    if let Ok(path) = env::var("PATH") {
        for part in path.split(':').filter(|s| !s.is_empty()) {
            if !entries.iter().any(|e| e == part) {
                entries.push(part.to_owned());
            }
        }
    }
    for fallback in ["/usr/local/bin", "/usr/bin", "/bin"] {
        if !entries.iter().any(|e| e == fallback) {
            entries.push(fallback.to_owned());
        }
    }
    entries.join(":")
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn build_exec_start(
    bin: &Path,
    router_model: Option<&str>,
    wake: Option<&str>,
    notes_dir: Option<&Path>,
    instructions_file: Option<&Path>,
    stale_hours: Option<u64>,
    no_auto_updates: bool,
    auto_updates_scope: Option<&str>,
    no_tts: bool,
    no_tray: bool,
    keep_awake: bool,
    mute_hotkey: Option<&str>,
    ptt_hotkey: Option<&str>,
    dry_run: bool,
) -> String {
    let mut parts = vec![systemd_quote(&bin.display().to_string()), "plaud".into()];
    if let Some(model) = router_model {
        parts.push("--router-model".into());
        parts.push(systemd_quote(model));
    }
    if let Some(wake) = wake {
        parts.push("--wake".into());
        parts.push(systemd_quote(wake));
    }
    if let Some(dir) = notes_dir {
        parts.push("--notes-dir".into());
        parts.push(systemd_quote(&dir.display().to_string()));
    }
    if let Some(file) = instructions_file {
        parts.push("--instructions-file".into());
        parts.push(systemd_quote(&file.display().to_string()));
    }
    if let Some(hours) = stale_hours {
        parts.push("--stale-hours".into());
        parts.push(hours.to_string());
    }
    if no_auto_updates {
        parts.push("--no-auto-updates".into());
    }
    if let Some(scope) = auto_updates_scope {
        parts.push("--auto-updates-scope".into());
        parts.push(systemd_quote(scope));
    }
    if no_tts {
        parts.push("--no-tts".into());
    }
    if no_tray {
        parts.push("--no-tray".into());
    }
    if keep_awake {
        parts.push("--keep-awake".into());
    }
    if let Some(hotkey) = mute_hotkey {
        parts.push("--mute-hotkey".into());
        parts.push(systemd_quote(hotkey));
    }
    if let Some(hotkey) = ptt_hotkey {
        parts.push("--ptt-hotkey".into());
        parts.push(systemd_quote(hotkey));
    }
    if dry_run {
        parts.push("--dry-run".into());
    }
    parts.join(" ")
}

#[cfg(target_os = "linux")]
fn systemd_quote(value: &str) -> String {
    if value
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | ':'))
    {
        return value.to_owned();
    }
    let escaped = value.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

#[cfg(target_os = "linux")]
fn render_unit(
    exec_start: &str,
    path_env: &str,
    parakeet_threads: &str,
    graphical: bool,
) -> String {
    let (part_of, wanted_by) = if graphical {
        ("PartOf=graphical-session.target\n", "graphical-session.target")
    } else {
        ("", "default.target")
    };
    format!(
        "\
[Unit]
Description=Jimmy 24/7 Local Plaud and Plexa Voice Operator
{part_of}After=graphical-session.target pipewire.service pipewire-pulse.service
Wants=pipewire.service pipewire-pulse.service

[Service]
Type=simple
ExecStart={exec_start}
Restart=on-failure
RestartSec=3
TimeoutStopSec=10
Environment=\"PATH={path_env}\"
Environment=\"JIMMY_PARAKEET_THREADS={parakeet_threads}\"

[Install]
WantedBy={wanted_by}
"
    )
}

#[cfg(target_os = "linux")]
fn render_watchdog_service(bin: &Path, path_env: &str) -> String {
    // Only the running Jimmy sweeps, so his on/off switch and limits apply. The
    // dash keeps the unit from counting as failed while he isn't running.
    let exec = format!(
        "-{} watchdog --daemon-only",
        systemd_quote(&bin.display().to_string())
    );
    format!(
        "\
[Unit]
Description=Jimmy Auto-Pilot Watchdog Sweep (poke stalled/idle Plexa agents)
After=graphical-session.target jimmy-plaud.service

[Service]
Type=oneshot
ExecStart={exec}
TimeoutStartSec=120
Environment=\"PATH={path_env}\"
"
    )
}

#[cfg(target_os = "linux")]
fn render_watchdog_timer(interval_mins: u64) -> String {
    let mins = interval_mins.max(1);
    format!(
        "\
[Unit]
Description=Periodic Jimmy Auto-Pilot Watchdog (every {mins} minutes)

[Timer]
OnBootSec=3min
OnUnitActiveSec={mins}min
AccuracySec=15s
Persistent=false

[Install]
WantedBy=timers.target
"
    )
}

#[cfg(target_os = "linux")]
fn systemctl(args: &[&str]) -> Result<()> {
    let status = Command::new("systemctl")
        .args(args)
        .status()
        .with_context(|| format!("run systemctl {}", args.join(" ")))?;
    if !status.success() {
        bail!("systemctl {} failed with status {status}", args.join(" "));
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn renders_clean_systemd_unit_with_quoted_wake_phrase() {
        let exec = build_exec_start(
            Path::new("/home/ryan/.local/bin/jimmy"),
            Some("gemini-4-neon-low"),
            Some("hey jimmy"),
            None,
            None,
            Some(24),
            false,
            Some("touched"),
            false,
            false,
            true,
            Some("Ctrl+Alt+M"),
            Some("Ctrl+Alt+N"),
            false,
        );
        assert!(exec.contains("--router-model gemini-4-neon-low"));
        assert!(exec.contains("--wake \"hey jimmy\""));
        assert!(exec.contains("--stale-hours 24"));
        assert!(exec.contains("--auto-updates-scope touched"));
        assert!(exec.contains("--keep-awake"));
        assert!(exec.contains("--mute-hotkey"));
        assert!(exec.contains("--ptt-hotkey"));
        let unit = render_unit(&exec, "/home/ryan/.local/bin:/usr/bin", "4", true);
        assert!(unit.contains("Restart=on-failure"));
        assert!(unit.contains("WantedBy=graphical-session.target"));
        assert!(unit.contains("PartOf=graphical-session.target"));
        assert!(unit.contains("JIMMY_PARAKEET_THREADS=4"));

        let wd_svc = render_watchdog_service(
            Path::new("/home/ryan/.local/bin/jimmy"),
            "/home/ryan/.local/bin:/usr/bin",
        );
        assert!(wd_svc.contains("Type=oneshot"));
        assert!(wd_svc.contains("ExecStart=-/home/ryan/.local/bin/jimmy watchdog --daemon-only\n"));
        let wd_timer = render_watchdog_timer(5);
        assert!(wd_timer.contains("OnUnitActiveSec=5min"));
        assert!(wd_timer.contains("Persistent=false"));
        assert!(wd_timer.contains("WantedBy=timers.target"));
    }
}
