//! Cross-process exclusive bundle lockfile guard (`ADR-0023` §3.2, `P2-02`, `ST-05`).
//!
//! Enforces mutual exclusion across `RunArtifactBundle` writers using kernel advisory/mandatory
//! locking via [`fs4::FileExt::try_lock`] (`flock` on Unix, `LockFileEx` on Windows) over a
//! **persistent** inode-safe `.bundle.lock` handle under `#![forbid(unsafe_code)]`.
//!
//! Unlike `create_new` + `Drop::remove_file`, `.bundle.lock` is never unlinked on release,
//! eliminating two-inode unlink/recreate races and guaranteeing automatic kernel cleanup if a
//! writer crashes (`SIGKILL` / abnormal process termination).

use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fs4::{FileExt, TryLockError};

use super::io::{
    file_object_identity_at, open_confined_lock_file, query_opened_file_stats,
    validate_bundle_root, verify_opened_regular_handle_with_policy, FileObjectIdentityV1,
    HardLinkPolicy,
};

/// Canonical lockfile name inside `runs/<run_id>/`.
pub const BUNDLE_LOCK_FILE_NAME: &str = ".bundle.lock";

static LEASE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Policy controlling how [`BundleLockGuard::acquire`] handles lock contention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockAcquisitionPolicy {
    /// Immediately return [`BundleLockError::BundleBusy`] if `.bundle.lock` is held.
    FailFast,
    /// Poll until `timeout` elapses before returning [`BundleLockError::BundleBusy`].
    BoundedWait {
        /// Maximum total wait duration.
        timeout: Duration,
        /// Sleep interval between acquisition attempts.
        poll_interval: Duration,
    },
}

impl Default for LockAcquisitionPolicy {
    fn default() -> Self {
        Self::BoundedWait {
            timeout: Duration::from_millis(2_000),
            poll_interval: Duration::from_millis(5),
        }
    }
}

/// Error returned when acquiring a [`BundleLockGuard`].
#[derive(Debug)]
pub enum BundleLockError {
    /// Another writer currently holds `.bundle.lock`.
    BundleBusy {
        /// Path to the contested `.bundle.lock` file.
        lock_path: PathBuf,
    },
    /// Underlying filesystem error.
    Io(io::Error),
}

impl core::fmt::Display for BundleLockError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BundleBusy { lock_path } => {
                write!(
                    f,
                    "bundle is locked by another writer: {}",
                    lock_path.display()
                )
            }
            Self::Io(e) => write!(f, "bundle lock I/O error: {e}"),
        }
    }
}

impl std::error::Error for BundleLockError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::BundleBusy { .. } => None,
            Self::Io(e) => Some(e),
        }
    }
}

impl From<BundleLockError> for io::Error {
    fn from(err: BundleLockError) -> Self {
        match err {
            BundleLockError::BundleBusy { lock_path } => io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "bundle is locked by another writer: {}",
                    lock_path.display()
                ),
            ),
            BundleLockError::Io(e) => e,
        }
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct LockMetadataV1 {
    schema_version: u32,
    pid: u32,
    acquired_unix_nanos: u64,
    lease_nonce: u64,
}

/// RAII guard for the cross-process exclusive `.bundle.lock` file (`ADR-0023` §3.2, `ST-05`).
///
/// Retains an exclusively locked persistent [`File`] handle while alive, calling
/// [`fs4::FileExt::unlock`] on [`Drop`] without unlinking `.bundle.lock`.
#[derive(Debug)]
pub struct BundleLockGuard {
    lock_path: PathBuf,
    canonical_run_dir: PathBuf,
    file: Option<File>,
    identity: FileObjectIdentityV1,
    lease_nonce: u64,
}

/// Sealed, bundle-scoped write capability minted exclusively from a live [`BundleLockGuard`]
/// bound to `run_dir` (`REV-01`, `REV-16`).
///
/// Private fields prevent forging a write capability without holding an active, identity-verified
/// `.bundle.lock` guard on the exact target bundle directory.
#[derive(Debug)]
pub(crate) struct BundleWriteCap<'a> {
    guard: &'a BundleLockGuard,
}

impl BundleWriteCap<'_> {
    /// Verify that the lock behind this capability is still held and protects `target_run_dir`
    /// (`REV-01`, `REV-16`). Every write calls this first, because one capability can serve many.
    pub(crate) fn verify_target(&self, target_run_dir: &Path) -> io::Result<()> {
        self.guard.verify_matches_run_dir(target_run_dir)
    }
}

/// Whether `path` still names the file with this identity. A missing file is an answer, not an error.
fn file_is_still_at(path: &Path, identity: FileObjectIdentityV1) -> io::Result<bool> {
    match file_object_identity_at(path) {
        Ok(now) => Ok(now == identity),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

impl BundleLockGuard {
    /// Acquire an exclusive kernel lock on `run_dir/.bundle.lock` according to `policy`.
    pub fn acquire(run_dir: &Path, policy: LockAcquisitionPolicy) -> Result<Self, BundleLockError> {
        let lock_path = run_dir.join(BUNDLE_LOCK_FILE_NAME);
        let start = Instant::now();

        loop {
            match Self::try_acquire_lock(run_dir) {
                Ok(guard) => return Ok(guard),
                Err(BundleLockError::BundleBusy { .. }) => match policy {
                    LockAcquisitionPolicy::FailFast => {
                        return Err(BundleLockError::BundleBusy { lock_path });
                    }
                    LockAcquisitionPolicy::BoundedWait {
                        timeout,
                        poll_interval,
                    } => {
                        let elapsed = start.elapsed();
                        if elapsed >= timeout {
                            return Err(BundleLockError::BundleBusy { lock_path });
                        }
                        let remaining = timeout.saturating_sub(elapsed);
                        let sleep_for = poll_interval.max(Duration::from_millis(1)).min(remaining);
                        thread::sleep(sleep_for);
                    }
                },
                Err(e) => return Err(e),
            }
        }
    }

    fn try_acquire_lock(run_dir: &Path) -> Result<Self, BundleLockError> {
        // Confined non-following open (`O_NOFOLLOW` / `FILE_FLAG_OPEN_REPARSE_POINT` + handle
        // regular-file verification) guarantees `.bundle.lock` never opens, locks, or truncates
        // a symlink or Windows reparse-point target (`H-01` / `AUD-H07`).
        let (mut file, lock_path) =
            open_confined_lock_file(run_dir, BUNDLE_LOCK_FILE_NAME).map_err(BundleLockError::Io)?;
        let canonical_run_dir = std::fs::canonicalize(run_dir).map_err(BundleLockError::Io)?;

        #[cfg(test)]
        before_lock_probe::run(&lock_path);
        match FileExt::try_lock(&file) {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(BundleLockError::BundleBusy { lock_path });
            }
            Err(TryLockError::Error(e)) => return Err(BundleLockError::Io(e)),
        }

        // The file may have been deleted or replaced between opening and locking it. Then this lock
        // protects nothing, and whoever locks the new file would be a second writer. Report "busy"
        // so that a caller who is willing to wait tries again with the new file.
        let checked = query_opened_file_stats(&file, &lock_path).and_then(|opened| {
            Ok(file_is_still_at(&lock_path, opened.identity)?.then_some(opened.identity))
        });
        let identity = match checked {
            Ok(Some(identity)) => identity,
            Ok(None) => {
                let _ = FileExt::unlock(&file);
                return Err(BundleLockError::BundleBusy { lock_path });
            }
            Err(e) => {
                let _ = FileExt::unlock(&file);
                return Err(BundleLockError::Io(e));
            }
        };

        // Revalidate single-link regular-file ownership strictly UNDER the exclusive kernel lock
        // before calling `set_len(0)` (`REV-03`).
        if let Err(e) = verify_opened_regular_handle_with_policy(
            &file,
            &lock_path,
            HardLinkPolicy::RequireSingleLink,
        ) {
            let _ = FileExt::unlock(&file);
            return Err(BundleLockError::Io(e));
        }

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let acquired_unix_nanos = now.as_nanos().min(u64::MAX as u128) as u64;
        let lease_nonce = LEASE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let meta = LockMetadataV1 {
            schema_version: 1,
            pid: std::process::id(),
            acquired_unix_nanos,
            lease_nonce,
        };
        let payload =
            serde_json::to_vec(&meta).map_err(|e| BundleLockError::Io(io::Error::other(e)))?;

        // Write diagnostic metadata strictly AFTER holding the exclusive kernel lock.
        let write_res: io::Result<()> = (|| {
            file.set_len(0)?;
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&payload)?;
            file.write_all(b"\n")?;
            file.flush()?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = FileExt::unlock(&file);
            return Err(BundleLockError::Io(e));
        }

        Ok(Self {
            lock_path,
            canonical_run_dir,
            file: Some(file),
            identity,
            lease_nonce,
        })
    }

    /// Path to the active `.bundle.lock` file.
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// Monotonic process-local lease nonce written to the lockfile.
    pub const fn lease_nonce(&self) -> u64 {
        self.lease_nonce
    }

    /// Verify that this lock guard is active, bound to the exact canonical directory `run_dir`, and
    /// still owns the lock file there (`REV-01`, `REV-16`).
    ///
    /// Deleting or replacing `.bundle.lock`, or the whole run folder, lets another writer lock the
    /// new file. The old guard must then stop writing.
    pub(crate) fn verify_matches_run_dir(&self, run_dir: &Path) -> io::Result<()> {
        if self.file.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "bundle lock guard has already been released",
            ));
        }
        validate_bundle_root(run_dir)?;
        let canonical = std::fs::canonicalize(run_dir)?;
        if canonical != self.canonical_run_dir {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "bundle lock guard for {} (lease {}) does not match target run_dir {}",
                    self.canonical_run_dir.display(),
                    self.lease_nonce,
                    canonical.display()
                ),
            ));
        }
        let lock_path = self.canonical_run_dir.join(BUNDLE_LOCK_FILE_NAME);
        if !file_is_still_at(&lock_path, self.identity)? {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "lost the lock on {} (lease {}): its lock file was deleted or replaced",
                    self.canonical_run_dir.display(),
                    self.lease_nonce
                ),
            ));
        }
        Ok(())
    }

    /// Mint a bundle-scoped [`BundleWriteCap`] tied to the lifetime of this active lock guard
    /// after verifying identity against `run_dir` (`REV-01`, `REV-16`).
    pub(crate) fn write_cap(&self, run_dir: &Path) -> io::Result<BundleWriteCap<'_>> {
        self.verify_matches_run_dir(run_dir)?;
        Ok(BundleWriteCap { guard: self })
    }
}

impl Drop for BundleLockGuard {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            let _ = FileExt::unlock(&file);
            drop(file);
        }
    }
}

/// Test-only probe run between opening the lock file and locking it, to replace the file there.
#[cfg(test)]
pub(crate) mod before_lock_probe {
    use std::cell::Cell;
    use std::path::Path;

    thread_local! {
        static PROBE: Cell<Option<fn(&Path)>> = const { Cell::new(None) };
    }

    /// Install `probe` for the next lock attempt on this thread.
    pub(crate) fn install(probe: fn(&Path)) {
        PROBE.with(|p| p.set(Some(probe)));
    }

    pub(super) fn run(lock_path: &Path) {
        if let Some(probe) = PROBE.with(|p| p.take()) {
            probe(lock_path);
        }
    }
}
