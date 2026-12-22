//! Shared rules for Jimmy's small state files: one writer at a time, atomic
//! replacement, a backup before a format change, and never overwriting a file
//! that could not be read.
use anyhow::{Context, Result, bail};
use chrono::Local;
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io::Write,
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

const LOCK_WAIT: Duration = Duration::from_secs(5);

/// Held while a state file is read, changed and written back. The lock lives in
/// a sidecar `<file>.lock`, because the file itself is replaced on every write.
/// Works between threads and between processes, and ends with the process.
#[derive(Debug)]
pub struct StoreLock {
    _file: File,
}

impl StoreLock {
    /// Not reentrant: don't lock the same store twice on one thread.
    pub fn acquire(path: &Path) -> Result<Self> {
        Self::acquire_within(path, LOCK_WAIT)
    }

    fn acquire_within(path: &Path, wait: Duration) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
        }
        let lock_path = sibling(path, "lock");
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("open {}", lock_path.display()))?;
        let deadline = Instant::now() + wait;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(Self { _file: file }),
                Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(TryLockError::WouldBlock) => {
                    bail!("{} is busy in another Jimmy process", path.display())
                }
                Err(TryLockError::Error(err)) => {
                    return Err(err).with_context(|| format!("lock {}", lock_path.display()));
                }
            }
        }
    }
}

/// `unresolved.json` + `lock` -> `unresolved.json.lock`
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".");
    name.push(suffix);
    path.with_file_name(name)
}

/// Replaces `path` in one step, so a reader sees the old or the new content and
/// a crash can't leave half a file. Owner-only, since these files quote prompts.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("state file has no parent directory")?;
    fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_data()?;
    tmp.persist(path)
        .with_context(|| format!("replace {}", path.display()))?;
    Ok(())
}

pub fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(value)?)
}

/// Reads a JSON state file without locking. A missing file is the default.
pub fn read_json<T: DeserializeOwned + Default>(path: &Path) -> Result<T> {
    if !path.is_file() {
        return Ok(T::default());
    }
    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(T::default());
    }
    serde_json::from_str(&raw).with_context(|| format!("{} is unreadable", path.display()))
}

/// Reads, changes and writes a JSON state file under its lock. `change` returns
/// whether anything changed, and a result for the caller. An unreadable file is
/// moved aside as `<file>.corrupt-<time>` instead of being overwritten.
pub fn update_json<T, R>(
    path: &Path,
    change: impl FnOnce(&mut T) -> Result<(bool, R)>,
) -> Result<R>
where
    T: Serialize + DeserializeOwned + Default,
{
    let _lock = StoreLock::acquire(path)?;
    let mut value = read_or_set_aside(path)?;
    let (changed, result) = change(&mut value)?;
    if changed {
        write_json(path, &value)?;
    }
    Ok(result)
}

fn read_or_set_aside<T: DeserializeOwned + Default>(path: &Path) -> Result<T> {
    match read_json(path) {
        Ok(value) => Ok(value),
        Err(err) => {
            let aside = sibling(path, &format!("corrupt-{}", Local::now().format("%Y%m%d-%H%M%S")));
            fs::rename(path, &aside)
                .with_context(|| format!("set aside unreadable {}", path.display()))?;
            eprintln!("jimmy: {err:#}; kept as {}", aside.display());
            Ok(T::default())
        }
    }
}

/// Copies `path` to `<file>.bak-<tag>` before a format change, once.
pub fn backup_once(path: &Path, tag: &str) -> Result<()> {
    let backup = sibling(path, &format!("bak-{tag}"));
    if path.is_file() && !backup.exists() {
        fs::copy(path, &backup)
            .with_context(|| format!("back up {} to {}", path.display(), backup.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_writers_lose_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("count.json");
        thread::scope(|scope| {
            for n in 0..8u32 {
                let path = &path;
                scope.spawn(move || {
                    for i in 0..10u32 {
                        update_json(path, |all: &mut Vec<u32>| {
                            all.push(n * 100 + i);
                            Ok((true, ()))
                        })
                        .unwrap();
                    }
                });
            }
        });
        let all: Vec<u32> = read_json(&path).unwrap();
        assert_eq!(all.len(), 80);
    }

    #[test]
    fn a_held_lock_gives_up_instead_of_hanging() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.json");
        let _held = StoreLock::acquire(&path).unwrap();
        assert!(StoreLock::acquire_within(&path, Duration::from_millis(30)).is_err());
    }

    #[test]
    fn unreadable_state_is_kept_and_backups_are_made_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.json");
        fs::write(&path, "{not json").unwrap();
        assert!(read_json::<Vec<u32>>(&path).is_err());
        update_json(&path, |v: &mut Vec<u32>| {
            v.push(1);
            Ok((true, ()))
        })
        .unwrap();
        let kept = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .find(|e| e.file_name().to_string_lossy().contains("corrupt-"))
            .expect("unreadable file must be kept");
        assert_eq!(fs::read_to_string(kept.path()).unwrap(), "{not json");

        backup_once(&path, "v1").unwrap();
        write_json(&path, &vec![2u32]).unwrap();
        backup_once(&path, "v1").unwrap();
        let backup: Vec<u32> = read_json(&dir.path().join("s.json.bak-v1")).unwrap();
        assert_eq!(backup, vec![1], "a second run must not overwrite the original backup");
    }
}
