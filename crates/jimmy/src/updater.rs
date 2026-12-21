//! Self-updater for official Jimmy GitHub Releases (`dashw00d/jimmy`).
//!
//! Fetches `latest.json` from GitHub Releases (CDN direct download — no GitHub API
//! rate limit), compares semantic versions, streams the platform binary with
//! SHA-256 verification, and replaces the running executable atomically (using the
//! Windows `.old` rename swap on Windows and atomic `rename(2)` on Unix).
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_MANIFEST_URL: &str =
    "https://github.com/dashw00d/jimmy/releases/latest/download/latest.json";

const MAX_BINARY_BYTES: u64 = 256 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 256 * 1024;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReleaseManifest {
    pub version: String,
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub published_at: String,
    #[serde(default)]
    pub notes_url: String,
    #[serde(default)]
    pub targets: HashMap<String, TargetAsset>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TargetAsset {
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub installer_url: Option<String>,
    #[serde(default)]
    pub installer_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub notes_url: String,
    pub target: String,
    pub asset_url: String,
    pub sha256: String,
}

pub fn manifest_url() -> String {
    env::var("JIMMY_UPDATE_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_MANIFEST_URL.to_owned())
}

pub const fn current_target() -> Option<&'static str> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        Some("x86_64-pc-windows-msvc")
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        Some("x86_64-unknown-linux-gnu")
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        Some("aarch64-unknown-linux-gnu")
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        Some("aarch64-apple-darwin")
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        Some("x86_64-apple-darwin")
    }
    #[cfg(not(any(
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
    )))]
    {
        None
    }
}

/// Parses `v?MAJOR.MINOR.PATCH(-prerelease)?` into `(major, minor, patch, is_stable)`.
pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64, bool)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let (core, rest) = match trimmed.split_once(['-', '+']) {
        Some((core, rest)) => (core, Some(rest)),
        None => (trimmed, None),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    let is_stable = rest.is_none_or(|r| trimmed.contains('+') && !r.contains('-'));
    Some((major, minor, patch, is_stable))
}

/// Returns `true` when `candidate` is strictly newer than `current`.
pub fn is_newer(current: &str, candidate: &str) -> bool {
    match (parse_semver(current), parse_semver(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => false,
    }
}

fn validate_url(url: &str) -> Result<()> {
    let lower = url.to_ascii_lowercase();
    let allowed = lower.starts_with("https://")
        || lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://localhost");
    ensure!(allowed, "refusing non-HTTPS update URL: {url}");
    Ok(())
}

fn http_agent(body_timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_recv_body(Some(Duration::from_secs(body_timeout_secs)))
        .user_agent(format!("jimmy/{CURRENT_VERSION}"))
        .build()
        .into()
}

pub fn check_for_update() -> Result<UpdateInfo> {
    let target = current_target()
        .context("Self-updates are not configured for this CPU/OS target")?;
    let url = manifest_url();
    validate_url(&url)?;
    let agent = http_agent(30);
    let response = agent
        .get(&url)
        .call()
        .with_context(|| format!("fetch release manifest from {url}"))?;
    let mut body = Vec::new();
    response
        .into_body()
        .into_reader()
        .take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut body)
        .context("read release manifest body")?;
    ensure!(
        body.len() as u64 <= MAX_MANIFEST_BYTES,
        "release manifest exceeds {MAX_MANIFEST_BYTES} bytes"
    );
    let manifest: ReleaseManifest =
        serde_json::from_slice(&body).context("parse release manifest JSON")?;
    let asset = manifest
        .targets
        .get(target)
        .with_context(|| format!("release {} has no binary for target {target}", manifest.version))?;
    validate_url(&asset.url)?;
    let latest = manifest.version.trim().trim_start_matches(['v', 'V']).to_owned();
    let notes_url = if manifest.notes_url.is_empty() {
        format!(
            "https://github.com/dashw00d/jimmy/releases/tag/v{latest}"
        )
    } else {
        manifest.notes_url
    };
    Ok(UpdateInfo {
        current_version: CURRENT_VERSION.to_owned(),
        update_available: is_newer(CURRENT_VERSION, &latest),
        latest_version: latest,
        notes_url,
        target: target.to_owned(),
        asset_url: asset.url.clone(),
        sha256: asset.sha256.trim().to_ascii_lowercase(),
    })
}

fn old_exe_path(exe: &Path) -> PathBuf {
    let mut os = exe.as_os_str().to_os_string();
    os.push(".old");
    PathBuf::from(os)
}

/// Removes any leftover `jimmy.exe.old` from a prior Windows self-update.
pub fn cleanup_old_binary() {
    if let Ok(exe) = env::current_exe() {
        let old = old_exe_path(&exe);
        if old.is_file() {
            let _ = fs::remove_file(old);
        }
    }
}

/// Downloads the verified target binary and atomically swaps it over the
/// currently running executable.
pub fn download_and_install(info: &UpdateInfo) -> Result<PathBuf> {
    validate_url(&info.asset_url)?;
    ensure!(
        info.sha256.len() == 64 && info.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid expected SHA-256 in release manifest"
    );
    let exe = env::current_exe().context("resolve current executable path")?;
    let target_exe = fs::canonicalize(&exe).unwrap_or(exe);
    let dir = target_exe
        .parent()
        .context("executable has no parent directory")?;
    install_from_url(&info.asset_url, &info.sha256, dir, &target_exe)?;
    Ok(target_exe)
}

fn install_from_url(
    url: &str,
    expected_sha256: &str,
    dir: &Path,
    target_exe: &Path,
) -> Result<()> {
    let mut tmp = tempfile::Builder::new()
        .prefix(".jimmy-update-")
        .suffix(".tmp")
        .tempfile_in(dir)
        .with_context(|| format!("create temp update file in {}", dir.display()))?;

    let agent = http_agent(600);
    let response = agent
        .get(url)
        .call()
        .with_context(|| format!("download update from {url}"))?;
    let mut reader = response
        .into_body()
        .into_reader()
        .take(MAX_BINARY_BYTES + 1);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf).context("read update binary stream")?;
        if n == 0 {
            break;
        }
        total += n as u64;
        ensure!(
            total <= MAX_BINARY_BYTES,
            "update binary exceeds {MAX_BINARY_BYTES} bytes"
        );
        hasher.update(&buf[..n]);
        tmp.write_all(&buf[..n]).context("write update temp file")?;
    }
    tmp.flush().context("flush update temp file")?;
    let actual_hex = format!("{:x}", hasher.finalize());
    ensure!(
        actual_hex == expected_sha256.to_ascii_lowercase(),
        "update SHA-256 mismatch (expected {expected_sha256}, got {actual_hex})"
    );

    replace_executable(tmp, target_exe)
}

#[cfg(unix)]
fn replace_executable(tmp: tempfile::NamedTempFile, target_exe: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let perms = fs::Permissions::from_mode(0o755);
    fs::set_permissions(tmp.path(), perms).context("mark updated binary executable")?;
    tmp.persist(target_exe)
        .map_err(|e| anyhow::anyhow!("replace {}: {}", target_exe.display(), e.error))?;
    Ok(())
}

#[cfg(windows)]
fn replace_executable(tmp: tempfile::NamedTempFile, target_exe: &Path) -> Result<()> {
    let staged_path = target_exe.with_extension("exe.new");
    if staged_path.exists() {
        let _ = fs::remove_file(&staged_path);
    }
    tmp.persist(&staged_path)
        .map_err(|e| anyhow::anyhow!("stage {}: {}", staged_path.display(), e.error))?;
    let old_path = old_exe_path(target_exe);
    if old_path.exists() {
        let _ = fs::remove_file(&old_path);
    }
    if target_exe.exists() {
        fs::rename(target_exe, &old_path).with_context(|| {
            let _ = fs::remove_file(&staged_path);
            format!(
                "move running binary {} -> {}",
                target_exe.display(),
                old_path.display()
            )
        })?;
    }
    if let Err(err) = fs::rename(&staged_path, target_exe) {
        // Roll back so the installation is never left without jimmy.exe.
        if old_path.exists() {
            let _ = fs::rename(&old_path, target_exe);
        }
        let _ = fs::remove_file(&staged_path);
        return Err(err)
            .with_context(|| format!("install staged binary to {}", target_exe.display()));
    }
    Ok(())
}

/// Spawns the newly replaced executable (or asks systemd to restart the active
/// `jimmy-plaud.service` on Linux) so `jimmy plaud` restarts seamlessly after update.
pub fn relaunch_after_update() -> Result<()> {
    #[cfg(target_os = "linux")]
    if env::var_os("INVOCATION_ID").is_some() {
        Command::new("systemctl")
            .args(["--user", "restart", "--no-block", "jimmy-plaud.service"])
            .spawn()
            .context("request systemd restart of jimmy-plaud.service")?;
        return Ok(());
    }
    let exe = env::current_exe().context("resolve current executable for relaunch")?;
    let args: Vec<_> = env::args_os().skip(1).collect();
    Command::new(&exe)
        .args(&args)
        .spawn()
        .with_context(|| format!("relaunch {}", exe.display()))?;
    Ok(())
}

/// CLI entrypoint for `jimmy update [--check] [--force]`.
pub fn run_cli(check_only: bool, force: bool, json: bool) -> Result<()> {
    let info = check_for_update()?;
    if check_only || (!info.update_available && !force) {
        if json {
            crate::print_json(&info)?;
        } else if info.update_available {
            println!(
                "Update available: v{} -> v{}\nRelease notes: {}\nRun `jimmy update` to install.",
                info.current_version, info.latest_version, info.notes_url
            );
        } else {
            println!("Jimmy v{} is already up to date.", info.current_version);
        }
        return Ok(());
    }

    if !json {
        eprintln!(
            "Updating Jimmy v{} -> v{} ({})...",
            info.current_version, info.latest_version, info.target
        );
    }
    let installed_path = download_and_install(&info)?;

    #[cfg(target_os = "linux")]
    let restarted_service = restart_active_linux_service();
    #[cfg(not(target_os = "linux"))]
    let restarted_service = false;

    if json {
        crate::print_json(&serde_json::json!({
            "updated": true,
            "from_version": info.current_version,
            "to_version": info.latest_version,
            "path": installed_path,
            "restarted_service": restarted_service,
            "notes_url": info.notes_url,
        }))?;
    } else {
        println!(
            "Updated Jimmy to v{} at {}.",
            info.latest_version,
            installed_path.display()
        );
        if restarted_service {
            println!("Restarted jimmy-plaud.service.");
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn restart_active_linux_service() -> bool {
    let active = Command::new("systemctl")
        .args(["--user", "is-active", "--quiet", "jimmy-plaud.service"])
        .status()
        .is_ok_and(|s| s.success());
    if !active {
        return false;
    }
    Command::new("systemctl")
        .args(["--user", "restart", "jimmy-plaud.service"])
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn compares_semver_versions_correctly() {
        assert!(is_newer("0.1.1", "0.1.2"));
        assert!(is_newer("0.1.2", "0.1.10"));
        assert!(is_newer("0.1.9", "0.2.0"));
        assert!(is_newer("v0.1.1", "v0.2.0"));
        assert!(is_newer("0.2.0-rc.1", "0.2.0"));
        assert!(!is_newer("0.2.0", "0.2.0"));
        assert!(!is_newer("0.2.0", "0.1.9"));
        assert!(!is_newer("0.2.0", "0.2.0-rc.1"));
        assert!(!is_newer("0.1.1", "not-a-version"));
    }

    #[test]
    fn validates_only_https_or_localhost_urls() {
        assert!(validate_url("https://github.com/dashw00d/jimmy/releases/latest").is_ok());
        assert!(validate_url("http://127.0.0.1:8080/latest.json").is_ok());
        assert!(validate_url("http://evil.example.com/jimmy.exe").is_err());
    }

    #[test]
    fn downloads_verifies_sha256_and_replaces_binary_atomically() {
        let payload = b"fake-jimmy-v0.2.0-binary-payload";
        let expected_sha = format!("{:x}", Sha256::digest(payload));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap() > 0 {
                if line == "\r\n" || line == "\n" {
                    break;
                }
                line.clear();
            }
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(payload).unwrap();
        });

        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("jimmy");
        fs::write(&exe, b"old-jimmy-v0.1.1").unwrap();

        let url = format!("http://{addr}/jimmy");
        install_from_url(&url, &expected_sha, dir.path(), &exe).unwrap();
        server.join().unwrap();

        assert_eq!(fs::read(&exe).unwrap(), payload);
    }

    #[test]
    fn rejects_corrupted_sha256_without_touching_existing_binary() {
        let payload = b"corrupted-binary";
        let bad_sha = "0".repeat(64);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap() > 0 {
                if line == "\r\n" || line == "\n" {
                    break;
                }
                line.clear();
            }
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(payload).unwrap();
        });

        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("jimmy");
        fs::write(&exe, b"original-good-binary").unwrap();

        let url = format!("http://{addr}/jimmy");
        let err = install_from_url(&url, &bad_sha, dir.path(), &exe).unwrap_err();
        server.join().unwrap();
        assert!(err.to_string().contains("SHA-256 mismatch"), "got {err}");
        assert_eq!(fs::read(&exe).unwrap(), b"original-good-binary");
    }
}
