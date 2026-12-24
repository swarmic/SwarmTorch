use std::borrow::Cow;
#[cfg(test)]
use std::cell::{Cell, RefCell};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use super::lock::BUNDLE_LOCK_FILE_NAME;

/// Win32 `FILE_ATTRIBUTE_REPARSE_POINT` (covers symlinks, NTFS directory junctions, mount points).
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
/// Win32 `FILE_FLAG_OPEN_REPARSE_POINT` (open the reparse point itself rather than following it).
#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

/// Maximum permitted byte size for `manifest.json` (`4 MiB`).
pub const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
/// Default maximum permitted byte size for a single artifact file (`64 MiB`).
pub const MAX_SINGLE_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;
/// Default maximum total bundle byte size loaded into `VerifiedBundleV1` (`256 MiB`).
pub const MAX_TOTAL_BUNDLE_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum byte length of a single NDJSON line (`512 KiB`).
pub const MAX_NDJSON_LINE_BYTES: usize = 512 * 1024;
/// Maximum number of lines accepted in a single NDJSON artifact (`250,000`).
pub const MAX_NDJSON_LINES: usize = 250_000;
/// Maximum byte length of a single portable ASCII physical manifest path segment (`REV-08`).
pub(crate) const MAX_MANIFEST_SEGMENT_LEN: usize = 255;

/// Authorized SwarmTorch bundle-relative writable directories permitted to hold transient
/// `.staging.<stem>.tmp` files (`REV-06`, `REV-08`, `F4-C`).
pub(crate) const AUTHORIZED_STAGING_PARENT_DIRS: &[&str] = &[
    "",
    "datasets",
    "checkpoints",
    "checkpoints/manifests",
    "dp",
    "blobs/sha256",
    "publications/v1",
];

static STAGING_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
thread_local! {
    static TEST_CAS_PUBLISH_FAULT: Cell<Option<io::ErrorKind>> = const { Cell::new(None) };
    static TEST_CAS_DIR_SYNC_FAULT: Cell<bool> = const { Cell::new(false) };
    static TEST_ENSURE_DIR_SYNC_FAULT: Cell<bool> = const { Cell::new(false) };
    static TEST_CAS_BYPASS_EXISTENCE_FAST_PATH: Cell<bool> = const { Cell::new(false) };
    static TEST_CAS_EXISTING_SYNC_COUNT: Cell<usize> = const { Cell::new(0) };
    static TEST_ENSURE_DIR_SYNC_COUNT: Cell<usize> = const { Cell::new(0) };
    static TEST_CAS_ANCESTOR_SYNC_DIRS: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) };
}

/// Role-specific hard-link enforcement policy (`REV-03`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HardLinkPolicy {
    /// Strictly require `nlink == 1` on the opened non-following handle (bundle `.bundle.lock`,
    /// mutable NDJSON journals, mutable control files, and freshly created staging files;
    /// `dp_authority.rs` authority/domain lockfiles migrate in `17B-4a-4c`).
    /// Fails closed (`Unsupported`) if the host filesystem cannot report handle link counts.
    RequireSingleLink,
    /// Permit immutable CAS objects (`blobs/sha256/<64_lower_hex>`) that may legitimately retain
    /// a transient or orphaned F4-C `.staging.*.tmp` hard link (`nlink >= 1`) alongside exact
    /// content SHA-256 verification and guarded namespace ownership.
    AllowF4cCasLifecycle,
}

/// Handle-derived physical filesystem object identity (`REV-03`).
///
/// - Unix: `(st_dev, st_ino)` via `std::os::unix::fs::MetadataExt`.
/// - Windows (NTFS): `(volume_serial_number, file_index)` via synchronous
///   `winapi_util::file::information(&File)` (`GetFileInformationByHandle`, 64-bit `file_index`;
///   ReFS 128-bit `GetFileInformationByHandleEx(FileIdInfo)` is explicitly tracked as a future
///   Windows qualification beyond NTFS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FileObjectIdentityV1 {
    pub(crate) volume_or_dev: u64,
    pub(crate) object_id: u64,
}

/// Handle-derived verified regular-file metadata returned by [`query_opened_file_stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OpenedFileStats {
    pub(crate) len: u64,
    pub(crate) link_count: u64,
    pub(crate) identity: FileObjectIdentityV1,
}

/// Explicit host/RTOS filesystem security capability descriptor (`REV-03`, Amendment G `A2`).
///
/// Scaffolds POSIX, Windows NTFS, and future `no_std`/RTOS VFS capability reporting so targets
/// lacking handle link-count or object-identity queries fail closed with `ErrorKind::Unsupported`
/// instead of silently skipping security invariants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct PlatformFsCapabilities {
    pub(crate) supports_handle_link_count: bool,
    pub(crate) supports_file_object_identity: bool,
    pub(crate) supports_parent_dir_fsync: bool,
    pub(crate) supports_write_through_cas_rename: bool,
    pub(crate) supports_open_nofollow: bool,
    pub(crate) identity_width_bits: u8,
}

/// Return the compiled target's filesystem security capability profile.
pub(crate) const fn platform_fs_capabilities() -> PlatformFsCapabilities {
    #[cfg(unix)]
    {
        PlatformFsCapabilities {
            supports_handle_link_count: true,
            supports_file_object_identity: true,
            supports_parent_dir_fsync: true,
            supports_write_through_cas_rename: false,
            supports_open_nofollow: true,
            identity_width_bits: 64,
        }
    }
    #[cfg(windows)]
    {
        PlatformFsCapabilities {
            supports_handle_link_count: true,
            supports_file_object_identity: true,
            supports_parent_dir_fsync: false,
            supports_write_through_cas_rename: false,
            supports_open_nofollow: true,
            identity_width_bits: 64,
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        PlatformFsCapabilities {
            supports_handle_link_count: false,
            supports_file_object_identity: false,
            supports_parent_dir_fsync: false,
            supports_write_through_cas_rename: false,
            supports_open_nofollow: false,
            identity_width_bits: 0,
        }
    }
}

/// Pure capability-gated link-count enforcement helper (`REV-03`, RTOS fail-closed scaffold).
pub(crate) fn enforce_hard_link_policy_with_caps(
    caps: PlatformFsCapabilities,
    link_count: Option<u64>,
    policy: HardLinkPolicy,
    path: &Path,
) -> io::Result<()> {
    match policy {
        HardLinkPolicy::RequireSingleLink => {
            if !caps.supports_handle_link_count {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "platform filesystem does not support mandatory handle link-count verification for {}",
                        path.display()
                    ),
                ));
            }
            let nlink = link_count.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("handle link count unavailable for {}", path.display()),
                )
            })?;
            if nlink != 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "refusing hard-linked or unlinked file (nlink={nlink}, required=1) at {}",
                        path.display()
                    ),
                ));
            }
            Ok(())
        }
        HardLinkPolicy::AllowF4cCasLifecycle => {
            if !caps.supports_handle_link_count {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "platform filesystem does not support handle metadata verification for CAS object {}",
                        path.display()
                    ),
                ));
            }
            let nlink = link_count.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("handle link count unavailable for {}", path.display()),
                )
            })?;
            if nlink == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("refusing unlinked CAS file (nlink=0) at {}", path.display()),
                ));
            }
            Ok(())
        }
    }
}

/// Return `true` if `b` is allowed inside a strict portable ASCII physical manifest path segment
/// (`REV-08` ABNF: `1*255(ALPHA / DIGIT / "." / "_" / "-")`).
pub(crate) const fn is_portable_ascii_segment_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')
}

/// Return `true` if `rel` names a canonical CAS blob path `blobs/sha256/<64_lower_hex>`.
pub(crate) fn is_cas_blob_rel_path(rel: &Path) -> bool {
    let mut comps = rel.components();
    let (
        Some(Component::Normal(c0)),
        Some(Component::Normal(c1)),
        Some(Component::Normal(c2)),
        None,
    ) = (comps.next(), comps.next(), comps.next(), comps.next())
    else {
        return false;
    };
    if c0 != OsStr::new("blobs") || c1 != OsStr::new("sha256") {
        return false;
    }
    c2.to_str()
        .is_some_and(|hex| decode_hex_exact::<32>(hex).is_ok())
}

/// Derive the canonical [`HardLinkPolicy`] for a bundle-relative path (`REV-03`).
pub(crate) fn hard_link_policy_for_rel_path(rel: &Path) -> HardLinkPolicy {
    if is_cas_blob_rel_path(rel) {
        HardLinkPolicy::AllowF4cCasLifecycle
    } else {
        HardLinkPolicy::RequireSingleLink
    }
}

/// Return `true` if `name` strictly matches SwarmTorch's `.staging.<stem>.tmp` staging basename
/// contract (`REV-06`, `REV-08`, `F4-C`).
pub(crate) fn is_staging_file_basename(name: &str) -> bool {
    if name.len() > MAX_MANIFEST_SEGMENT_LEN {
        return false;
    }
    let Some(rest) = name.strip_prefix(".staging.") else {
        return false;
    };
    let Some(stem) = rest.strip_suffix(".tmp") else {
        return false;
    };
    !stem.is_empty() && stem.bytes().all(is_portable_ascii_segment_byte)
}

/// Return `true` if `rel_path` (normalized `/`-separated bundle-relative path) is an authorized
/// SwarmTorch transient staging file or the root `.bundle.lock` file (`REV-06`, `REV-08`, `F4-C`).
///
/// Arbitrary `*.tmp` files, `.staging.*` files outside authorized SwarmTorch writable directories,
/// and non-root `.bundle.lock` files are NEVER excluded from manifest enumeration.
pub(crate) fn is_excluded_transient_or_lock_rel_path(rel_path: &str) -> bool {
    if rel_path == BUNDLE_LOCK_FILE_NAME {
        return true;
    }
    let (parent, name) = match rel_path.rsplit_once('/') {
        Some((p, n)) => (p, n),
        None => ("", rel_path),
    };
    AUTHORIZED_STAGING_PARENT_DIRS.contains(&parent) && is_staging_file_basename(name)
}

/// Return `true` if `folded_segments` (ASCII-lowercased segments) matches a reserved SwarmTorch
/// staging path inside an authorized writable directory (`REV-08`).
pub(crate) fn is_reserved_staging_folded_segments(folded_segments: &[String]) -> bool {
    let Some((leaf, parent_segs)) = folded_segments.split_last() else {
        return false;
    };
    let parent = parent_segs.join("/");
    AUTHORIZED_STAGING_PARENT_DIRS.contains(&parent.as_str()) && is_staging_file_basename(leaf)
}

/// Return `true` if `meta` describes a symlink or (on Windows) any reparse point such as an
/// NTFS directory junction or mount point (`H-01` / `AUD-H07`).
pub(crate) fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        meta.file_type().is_symlink()
    }
}

fn apply_no_follow_flags(opts: &mut OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = opts;
    }
}

fn is_unix_nofollow_symlink_err(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        let Some(code) = err.raw_os_error() else {
            return false;
        };
        #[cfg(target_os = "freebsd")]
        {
            code == libc::ELOOP || code == libc::EMLINK
        }
        #[cfg(target_os = "netbsd")]
        {
            code == libc::ELOOP || code == libc::EFTYPE
        }
        #[cfg(not(any(target_os = "freebsd", target_os = "netbsd")))]
        {
            code == libc::ELOOP
        }
    }
    #[cfg(not(unix))]
    {
        let _ = err;
        false
    }
}

fn open_no_follow(opts: &OpenOptions, path: &Path) -> io::Result<File> {
    opts.open(path).map_err(|err| {
        if is_unix_nofollow_symlink_err(&err) {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("refusing to follow symlink at {}", path.display()),
            )
        } else {
            err
        }
    })
}

/// Query handle-derived regular-file metadata (`len`, `link_count`, `FileObjectIdentityV1`) on an
/// already-opened non-following [`File`] handle (`H-01`, `REV-03`).
pub(crate) fn query_opened_file_stats(file: &File, path: &Path) -> io::Result<OpenedFileStats> {
    let opened_meta = file.metadata()?;
    if is_symlink_or_reparse(&opened_meta) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "refusing to follow symlink or reparse point at {}",
                path.display()
            ),
        ));
    }
    if !opened_meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("opened path {} is not a regular file", path.display()),
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(OpenedFileStats {
            len: opened_meta.len(),
            link_count: opened_meta.nlink(),
            identity: FileObjectIdentityV1 {
                volume_or_dev: opened_meta.dev(),
                object_id: opened_meta.ino(),
            },
        })
    }

    #[cfg(windows)]
    {
        // `REV-03`: confined single synchronous query; `HandleRef` & `as_file_mut()` are banned
        // repository-wide via `clippy.toml` and `.github/scripts/check-supply-chain-policy.sh`.
        let info = winapi_util::file::information(file)?;
        if (info.file_attributes() & u64::from(FILE_ATTRIBUTE_REPARSE_POINT)) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "refusing to follow symlink or reparse point at {}",
                    path.display()
                ),
            ));
        }
        Ok(OpenedFileStats {
            len: info.file_size(),
            link_count: info.number_of_links(),
            identity: FileObjectIdentityV1 {
                volume_or_dev: info.volume_serial_number(),
                object_id: info.file_index(),
            },
        })
    }

    #[cfg(not(any(unix, windows)))]
    {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "handle link-count and object-identity queries are unsupported on this target for {}",
                path.display()
            ),
        ))
    }
}

/// Identity of the regular file now at `path`, without following a symlink at `path` itself.
pub(crate) fn file_object_identity_at(path: &Path) -> io::Result<FileObjectIdentityV1> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = fs::symlink_metadata(path)?;
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} is not a regular file", path.display()),
            ));
        }
        Ok(FileObjectIdentityV1 {
            volume_or_dev: meta.dev(),
            object_id: meta.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        let mut opts = OpenOptions::new();
        opts.read(true);
        apply_no_follow_flags(&mut opts);
        let file = open_no_follow(&opts, path)?;
        Ok(query_opened_file_stats(&file, path)?.identity)
    }
}

/// Verify an already-opened handle is a regular, non-reparse file satisfying `policy` (`REV-03`).
pub(crate) fn verify_opened_regular_handle_with_policy(
    file: &File,
    path: &Path,
    policy: HardLinkPolicy,
) -> io::Result<OpenedFileStats> {
    let stats = query_opened_file_stats(file, path)?;
    enforce_hard_link_policy_with_caps(
        platform_fs_capabilities(),
        Some(stats.link_count),
        policy,
        path,
    )?;
    Ok(stats)
}

/// Strip any trailing path separators so `fs::symlink_metadata` inspects a symlink/reparse leaf
/// itself rather than following it via POSIX `lstat("link/")` directory resolution (`H-01`).
fn strip_trailing_sep(path: &Path) -> PathBuf {
    path.components().collect()
}

pub(crate) fn reject_if_symlink(path: &Path) -> io::Result<()> {
    let probe = strip_trailing_sep(path);
    match fs::symlink_metadata(&probe) {
        Ok(meta) if is_symlink_or_reparse(&meta) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "refusing to follow symlink or reparse point at {}",
                path.display()
            ),
        )),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

pub(crate) fn path_is_present_no_symlink(path: &Path) -> io::Result<bool> {
    let probe = strip_trailing_sep(path);
    match fs::symlink_metadata(&probe) {
        Ok(meta) if is_symlink_or_reparse(&meta) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "refusing to follow symlink or reparse point at {}",
                path.display()
            ),
        )),
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn reject_existing_parent_symlink(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            reject_if_symlink(parent)?;
        }
    }
    Ok(())
}

pub(crate) fn reject_path_or_parent_symlink(path: &Path) -> io::Result<()> {
    reject_existing_parent_symlink(path)?;
    reject_if_symlink(path)
}

/// Verify that `root` exists, is a real directory, and is neither a symlink nor a Windows reparse
/// point (`H-01` / `AUD-H07`). Does not inspect OS-level parent links above `root` (e.g., macOS
/// `/var -> /private/var`).
pub(crate) fn validate_bundle_root(root: &Path) -> io::Result<()> {
    let probe = strip_trailing_sep(root);
    let meta = fs::symlink_metadata(&probe)?;
    if is_symlink_or_reparse(&meta) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "refusing symlink or reparse point at bundle root {}",
                root.display()
            ),
        ));
    }
    if !meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected directory at bundle root {}", root.display()),
        ));
    }
    Ok(())
}

/// Return `true` if `root` or any existing component along `root/rel` is a symlink or Windows
/// reparse point (`H-01`).
pub(crate) fn has_symlink_or_reparse_along(root: &Path, rel: &Path) -> bool {
    let root_probe = strip_trailing_sep(root);
    if fs::symlink_metadata(&root_probe)
        .map(|m| is_symlink_or_reparse(&m))
        .unwrap_or(false)
    {
        return true;
    }
    let Ok(comps) = collect_normal_rel_components(rel) else {
        return false;
    };
    let mut cur = root_probe;
    for comp in comps {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) if is_symlink_or_reparse(&meta) => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
    }
    false
}

fn collect_normal_rel_components(rel: &Path) -> io::Result<Vec<&OsStr>> {
    let mut comps = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(c) => comps.push(c),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "bundle-relative path contains non-normal component: {}",
                        rel.display()
                    ),
                ));
            }
        }
    }
    if comps.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bundle-relative path must not be empty",
        ));
    }
    Ok(comps)
}

/// Walk `rel_dir` component-by-component under `root`, creating missing subdirectories with
/// `create_dir` and failing closed if `root` or any existing component is a symlink, Windows
/// reparse point / junction, or non-directory (`H-01` / `AUD-H07`).
pub(crate) fn ensure_dir_confined(root: &Path, rel_dir: &Path) -> io::Result<PathBuf> {
    validate_bundle_root(root)?;
    let comps = collect_normal_rel_components(rel_dir)?;
    let mut cur = root.to_path_buf();
    for comp in comps {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "refusing symlink or reparse point ancestor at {}",
                            cur.display()
                        ),
                    ));
                }
                if !meta.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("expected directory ancestor at {}", cur.display()),
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => match fs::create_dir(&cur) {
                Ok(()) => {
                    sync_parent_dir_for_created_dir(&cur)?;
                }
                Err(create_err) if create_err.kind() == io::ErrorKind::AlreadyExists => {
                    let meta = fs::symlink_metadata(&cur)?;
                    if is_symlink_or_reparse(&meta) || !meta.is_dir() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "refusing symlink, reparse point, or non-directory ancestor at {}",
                                cur.display()
                            ),
                        ));
                    }
                    sync_parent_dir_for_created_dir(&cur)?;
                }
                Err(create_err) => return Err(create_err),
            },
            Err(e) => return Err(e),
        }
    }
    Ok(cur)
}

/// Atomically create a single new child directory `<root>/<single_component>` without swallowing
/// `AlreadyExists` (`REV-15`), rejecting symlinks/reparse points and syncing `<root>` on POSIX.
///
/// Unlike [`ensure_dir_confined`], this primitive is strictly **exclusive**: if the target entry
/// already exists (whether as a complete bundle, a partial-init leftover from a prior crash, a
/// file, or a symlink/junction), it fails closed without mutating or auto-deleting the existing
/// entry (returning `InvalidData` for symlinks/reparse points and `AlreadyExists` otherwise).
pub(crate) fn create_dir_exclusive_confined(
    root: &Path,
    single_component: &str,
) -> io::Result<PathBuf> {
    validate_bundle_root(root)?;
    let comps = collect_normal_rel_components(Path::new(single_component))?;
    if comps.len() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("expected single normal directory name, got {single_component:?}"),
        ));
    }
    let target = root.join(comps[0]);
    match fs::create_dir(&target) {
        Ok(()) => {
            sync_parent_dir_for_created_dir(&target)?;
            Ok(target)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if let Ok(meta) = fs::symlink_metadata(&target) {
                if is_symlink_or_reparse(&meta) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "refusing symlink or reparse point at exclusive bundle target {}",
                            target.display()
                        ),
                    ));
                }
            }
            Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("run artifact bundle already exists: {}", target.display()),
            ))
        }
        Err(e) => Err(e),
    }
}

/// Validate `root` and every existing ancestor and leaf component of `rel` under `root` (`H-01` /
/// `AUD-H07`), rejecting symlinks, Windows reparse points / junctions, and non-directory
/// ancestors.
fn resolve_confined_path(root: &Path, rel: &Path) -> io::Result<PathBuf> {
    validate_bundle_root(root)?;
    let comps = collect_normal_rel_components(rel)?;
    let mut cur = strip_trailing_sep(root);
    for (idx, comp) in comps.iter().enumerate() {
        cur.push(comp);
        let is_leaf = idx + 1 == comps.len();
        let meta = fs::symlink_metadata(&cur)?;
        if is_symlink_or_reparse(&meta) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "refusing to follow symlink or reparse point at {}",
                    cur.display()
                ),
            ));
        }
        if !is_leaf && !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected directory ancestor at {}", cur.display()),
            ));
        }
    }
    Ok(cur)
}

/// Check whether `root/rel` exists without following symlinks or Windows reparse points along
/// `root`, any ancestor component, or the leaf (`H-01` / `AUD-H07`).
pub(crate) fn path_is_present_confined(root: &Path, rel: &Path) -> io::Result<bool> {
    validate_bundle_root(root)?;
    let comps = collect_normal_rel_components(rel)?;
    let mut cur = root.to_path_buf();
    for (idx, comp) in comps.iter().enumerate() {
        cur.push(comp);
        let is_leaf = idx + 1 == comps.len();
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "refusing to follow symlink or reparse point at {}",
                            cur.display()
                        ),
                    ));
                }
                if !is_leaf && !meta.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("expected directory ancestor at {}", cur.display()),
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn open_regular_no_symlink_with_policy(
    path: &Path,
    policy: HardLinkPolicy,
) -> io::Result<(File, OpenedFileStats)> {
    let probe = strip_trailing_sep(path);
    let meta = fs::symlink_metadata(&probe)?;
    if is_symlink_or_reparse(&meta) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "refusing to follow symlink or reparse point at {}",
                path.display()
            ),
        ));
    }
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected regular file at {}", path.display()),
        ));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    apply_no_follow_flags(&mut opts);
    let file = open_no_follow(&opts, &probe)?;
    let stats = verify_opened_regular_handle_with_policy(&file, &probe, policy)?;
    Ok((file, stats))
}

pub(crate) fn open_regular_no_symlink(path: &Path) -> io::Result<(File, u64)> {
    let (file, stats) =
        open_regular_no_symlink_with_policy(path, HardLinkPolicy::RequireSingleLink)?;
    Ok((file, stats.len))
}

/// Open a regular file at `root/rel` for reading after component-by-component ancestor & leaf
/// symlink/reparse verification, kernel non-following open (`O_NOFOLLOW` /
/// `FILE_FLAG_OPEN_REPARSE_POINT`), handle regular-file + [`HardLinkPolicy`] verification, and
/// canonical root containment verification (`H-01`, `REV-03`).
pub(crate) fn open_confined_regular_read_with_stats(
    root: &Path,
    rel: &Path,
    canonical_root: Option<&Path>,
    policy: HardLinkPolicy,
) -> io::Result<(File, OpenedFileStats, PathBuf)> {
    let full = resolve_confined_path(root, rel)?;
    let (file, stats) = open_regular_no_symlink_with_policy(&full, policy)?;
    let canon_root: Cow<'_, Path> = match canonical_root {
        Some(c) => Cow::Borrowed(c),
        None => Cow::Owned(root.canonicalize()?),
    };
    let canonical = full.canonicalize()?;
    if !canonical.starts_with(canon_root.as_ref()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest path escapes bundle root: {}", rel.display()),
        ));
    }
    Ok((file, stats, full))
}

/// Open a regular file at `root/rel` for reading using the canonical role-specific
/// [`HardLinkPolicy`] derived from `rel` (`AllowF4cCasLifecycle` for `blobs/sha256/<64_hex>`,
/// `RequireSingleLink` for all other bundle files) (`H-01`, `REV-03`).
pub(crate) fn open_confined_regular_read(
    root: &Path,
    rel: &Path,
    canonical_root: Option<&Path>,
) -> io::Result<(File, u64, PathBuf)> {
    let policy = hard_link_policy_for_rel_path(rel);
    let (file, stats, full) =
        open_confined_regular_read_with_stats(root, rel, canonical_root, policy)?;
    Ok((file, stats.len, full))
}

/// Open (or create without truncation) the bundle lockfile `root/lock_name` without following
/// symlinks or Windows reparse points on `root` or the lockfile leaf, and verifying `nlink == 1`
/// before returning the handle for locking/truncation (`H-01`, `REV-03`).
pub(crate) fn open_confined_lock_file(root: &Path, lock_name: &str) -> io::Result<(File, PathBuf)> {
    validate_bundle_root(root)?;
    let comps = collect_normal_rel_components(Path::new(lock_name))?;
    if comps.len() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "lockfile name must be a single path component",
        ));
    }
    let lock_path = root.join(comps[0]);
    match fs::symlink_metadata(&lock_path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "refusing to follow symlink or reparse point at {}",
                        lock_path.display()
                    ),
                ));
            }
            if !meta.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected regular lockfile at {}", lock_path.display()),
                ));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    // Never pass `.truncate(true)` here: truncation before holding the kernel lock (or before
    // verifying the opened handle is a single-link non-reparse regular file) would clobber active
    // metadata, a hard-link alias, or a symlink target.
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    apply_no_follow_flags(&mut opts);
    let file = open_no_follow(&opts, &lock_path)?;
    let _ = verify_opened_regular_handle_with_policy(
        &file,
        &lock_path,
        HardLinkPolicy::RequireSingleLink,
    )?;
    Ok((file, lock_path))
}

/// Open an existing mutable regular file at `root/rel` with write permission solely for
/// `File::sync_all()`, enforcing ancestor & leaf confinement, non-following open flags, and
/// `HardLinkPolicy::RequireSingleLink` (`H-01`, `REV-03`).
pub(crate) fn open_confined_sync_handle(root: &Path, rel: &Path) -> io::Result<File> {
    let full = resolve_confined_path(root, rel)?;
    let meta = fs::symlink_metadata(&full)?;
    if is_symlink_or_reparse(&meta) || !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("refusing symlink or non-regular file at {}", full.display()),
        ));
    }
    let mut opts = OpenOptions::new();
    opts.write(true);
    apply_no_follow_flags(&mut opts);
    let file = open_no_follow(&opts, &full)?;
    let _ =
        verify_opened_regular_handle_with_policy(&file, &full, HardLinkPolicy::RequireSingleLink)?;
    Ok(file)
}

/// Open an existing verified CAS blob at `root/rel` with non-truncating `write(true)` permission
/// solely for Windows `FlushFileBuffers` (`File::sync_all()`), asserting the opened handle refers
/// to the exact `expected_identity` already verified by SHA-256 (`REV-05`, `REV-03`).
#[cfg(windows)]
fn open_confined_cas_sync_handle(
    root: &Path,
    rel: &Path,
    expected_identity: FileObjectIdentityV1,
) -> io::Result<File> {
    let full = resolve_confined_path(root, rel)?;
    let meta = fs::symlink_metadata(&full)?;
    if is_symlink_or_reparse(&meta) || !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("refusing symlink or non-regular file at {}", full.display()),
        ));
    }
    let mut opts = OpenOptions::new();
    opts.write(true).truncate(false);
    apply_no_follow_flags(&mut opts);
    let file = open_no_follow(&opts, &full)?;
    let stats = verify_opened_regular_handle_with_policy(
        &file,
        &full,
        HardLinkPolicy::AllowF4cCasLifecycle,
    )?;
    if stats.identity != expected_identity {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "CAS blob identity changed before durability sync at {}",
                full.display()
            ),
        ));
    }
    Ok(file)
}

fn ensure_parent_dir_confined(root: &Path, rel: &Path) -> io::Result<PathBuf> {
    let comps = collect_normal_rel_components(rel)?;
    if comps.len() > 1 {
        let mut parent_rel = PathBuf::new();
        for c in &comps[..comps.len() - 1] {
            parent_rel.push(c);
        }
        let parent_dir = ensure_dir_confined(root, &parent_rel)?;
        Ok(parent_dir.join(comps[comps.len() - 1]))
    } else {
        validate_bundle_root(root)?;
        Ok(root.join(comps[0]))
    }
}

pub(crate) fn ensure_file_confined(root: &Path, rel: &Path) -> io::Result<()> {
    let path = ensure_parent_dir_confined(root, rel)?;
    match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) || !meta.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("refusing symlink or non-regular file at {}", path.display()),
                ));
            }
            let _ = open_regular_no_symlink_with_policy(&path, HardLinkPolicy::RequireSingleLink)?;
            return Ok(());
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    apply_no_follow_flags(&mut opts);
    let f = open_no_follow(&opts, &path)?;
    let _ = verify_opened_regular_handle_with_policy(&f, &path, HardLinkPolicy::RequireSingleLink)?;
    f.sync_all()?;
    sync_parent_dir(&path)?;
    Ok(())
}

pub(crate) fn write_json_pretty_atomic<T: serde::Serialize>(
    path: &Path,
    value: &T,
) -> io::Result<()> {
    let json = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    atomic_write(path, &json)
}

pub(crate) fn write_json_pretty_atomic_confined<T: serde::Serialize>(
    root: &Path,
    rel: &Path,
    value: &T,
) -> io::Result<()> {
    let json = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    atomic_write_confined(root, rel, &json)
}

#[cfg(test)]
pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> io::Result<T> {
    let bytes = read_bytes_bounded(path, MAX_SINGLE_ARTIFACT_BYTES)?;
    parse_json_slice(&bytes)
}

pub(crate) fn read_json_confined<T: serde::de::DeserializeOwned>(
    root: &Path,
    rel: &Path,
) -> io::Result<T> {
    let bytes = read_bytes_bounded_confined(root, rel, MAX_SINGLE_ARTIFACT_BYTES)?;
    parse_json_slice(&bytes)
}

pub(crate) fn parse_json_slice<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> io::Result<T> {
    serde_json::from_slice(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Parse `bytes` as exactly one JSON document into a [`serde_json::Value`] tree, rejecting
/// duplicate object member names at every nesting depth (`M-06`).
///
/// `serde_json::Value` keeps only the last duplicate member and `serde` derive skips duplicate
/// unknown members, so original bytes are checked here before any typed decode. Callers bound
/// `bytes.len()`; nesting depth is bounded by `serde_json`'s recursion limit; trailing
/// non-whitespace bytes are rejected.
pub(crate) fn parse_json_value_unique_keys(bytes: &[u8]) -> io::Result<serde_json::Value> {
    use serde::de::DeserializeSeed;

    let mut de = serde_json::Deserializer::from_slice(bytes);
    let value = UniqueKeysValueSeed
        .deserialize(&mut de)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    de.end()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(value)
}

struct UniqueKeysValueSeed;

impl<'de> serde::de::DeserializeSeed<'de> for UniqueKeysValueSeed {
    type Value = serde_json::Value;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(UniqueKeysValueVisitor)
    }
}

struct UniqueKeysValueVisitor;

impl<'de> serde::de::Visitor<'de> for UniqueKeysValueVisitor {
    type Value = serde_json::Value;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value without duplicate object keys")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(serde_json::Value::Null)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(serde_json::Value::Null)
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        Ok(serde_json::Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(serde_json::Value::from(v))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(serde_json::Value::from(v))
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        serde_json::Number::from_f64(v)
            .map(serde_json::Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(serde_json::Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(serde_json::Value::String(v))
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut out = Vec::new();
        while let Some(item) = seq.next_element_seed(UniqueKeysValueSeed)? {
            out.push(item);
        }
        Ok(serde_json::Value::Array(out))
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if out.contains_key(&key) {
                let shown: String = key.chars().take(64).collect();
                return Err(<A::Error as serde::de::Error>::custom(format!(
                    "duplicate JSON object key {shown:?}"
                )));
            }
            let value = map.next_value_seed(UniqueKeysValueSeed)?;
            out.insert(key, value);
        }
        Ok(serde_json::Value::Object(out))
    }
}

pub(crate) fn parse_ndjson_slice_bounded<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
    max_line_bytes: usize,
    max_lines: usize,
) -> io::Result<Vec<T>> {
    let mut out = Vec::new();
    for (line_idx, raw_line) in bytes.split(|&b| b == b'\n').enumerate() {
        let line_bytes = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line_bytes.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        if line_bytes.len() > max_line_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "ndjson line {} length {} exceeds maximum {}",
                    line_idx + 1,
                    line_bytes.len(),
                    max_line_bytes
                ),
            ));
        }
        if out.len() >= max_lines {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ndjson line count exceeds maximum {max_lines}"),
            ));
        }
        let v = serde_json::from_slice::<T>(line_bytes).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid ndjson at line {}: {}", line_idx + 1, e),
            )
        })?;
        out.push(v);
    }
    Ok(out)
}

/// Read an already-opened verified regular file handle into memory enforcing `max_bytes`.
pub(crate) fn read_bytes_bounded_from_file(
    file: File,
    meta_len: u64,
    path: &Path,
    max_bytes: u64,
) -> io::Result<Vec<u8>> {
    if meta_len > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "file {} size {} exceeds maximum {} bytes",
                path.display(),
                meta_len,
                max_bytes
            ),
        ));
    }
    let cap = (meta_len as usize).min(64 * 1024);
    let mut out = Vec::with_capacity(cap);
    let mut limited = file.take(max_bytes.saturating_add(1));
    limited.read_to_end(&mut out)?;
    if (out.len() as u64) > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "file {} grew beyond maximum {} bytes during read",
                path.display(),
                max_bytes
            ),
        ));
    }
    Ok(out)
}

/// Read a file into memory enforcing a hard pre-allocation and streaming byte cap (`max_bytes`).
pub(crate) fn read_bytes_bounded(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    let (file, meta_len) = open_regular_no_symlink(path)?;
    read_bytes_bounded_from_file(file, meta_len, path, max_bytes)
}

/// Read `root/rel` via a single confined non-following handle enforcing `max_bytes` (`H-01`).
pub(crate) fn read_bytes_bounded_confined(
    root: &Path,
    rel: &Path,
    max_bytes: u64,
) -> io::Result<Vec<u8>> {
    let (file, meta_len, full) = open_confined_regular_read(root, rel, None)?;
    read_bytes_bounded_from_file(file, meta_len, &full, max_bytes)
}

/// Stream-hash an already-opened verified regular file handle using a fixed stack buffer (zero
/// full-file heap allocation) while checking exact `expected_bytes` without consuming `file`.
fn hash_and_verify_len_from_file_ref(
    mut file: &File,
    meta_len: u64,
    path: &Path,
    expected_bytes: u64,
    max_bytes: u64,
) -> io::Result<[u8; 32]> {
    if expected_bytes > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "expected size {} for {} exceeds maximum {} bytes",
                expected_bytes,
                path.display(),
                max_bytes
            ),
        ));
    }
    if meta_len != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "size mismatch for {} (expected {}, got {})",
                path.display(),
                expected_bytes,
                meta_len
            ),
        ));
    }

    let mut hasher = Sha256::new();
    let mut read_total: u64 = 0;
    let mut limited = (&mut file).take(expected_bytes.saturating_add(1));
    let mut buf = [0u8; 8192];
    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        read_total = read_total.checked_add(n as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "file byte count overflow")
        })?;
        if read_total > expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "size mismatch for {} (expected {}, read > {})",
                    path.display(),
                    expected_bytes,
                    expected_bytes
                ),
            ));
        }
    }

    if read_total != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "size mismatch for {} (expected {}, read {})",
                path.display(),
                expected_bytes,
                read_total
            ),
        ));
    }

    let digest = hasher.finalize();
    let mut sha = [0u8; 32];
    sha.copy_from_slice(&digest[..]);
    Ok(sha)
}

/// Read an already-opened verified regular file handle in one streaming pass while checking
/// `expected_bytes` and computing SHA-256.
pub(crate) fn read_and_hash_bounded_from_file(
    mut file: File,
    meta_len: u64,
    path: &Path,
    expected_bytes: u64,
    max_bytes: u64,
) -> io::Result<(Vec<u8>, [u8; 32])> {
    if expected_bytes > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "expected size {} for {} exceeds maximum {} bytes",
                expected_bytes,
                path.display(),
                max_bytes
            ),
        ));
    }
    if meta_len != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "size mismatch for {} (expected {}, got {})",
                path.display(),
                expected_bytes,
                meta_len
            ),
        ));
    }

    let mut hasher = Sha256::new();
    let mut out = Vec::with_capacity((expected_bytes as usize).min(1024 * 1024));
    let mut limited = (&mut file).take(expected_bytes.saturating_add(1));
    let mut buf = [0u8; 8192];
    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.extend_from_slice(&buf[..n]);
        if (out.len() as u64) > expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "size mismatch for {} (expected {}, read > {})",
                    path.display(),
                    expected_bytes,
                    expected_bytes
                ),
            ));
        }
    }

    if (out.len() as u64) != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "size mismatch for {} (expected {}, read {})",
                path.display(),
                expected_bytes,
                out.len()
            ),
        ));
    }

    let digest = hasher.finalize();
    let mut sha = [0u8; 32];
    sha.copy_from_slice(&digest[..]);
    Ok((out, sha))
}

/// Persistence durability policy for append-only NDJSON streams (`ST-05`, `ADR-0023` §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DurabilityPolicyV1 {
    /// Write, flush userspace buffers, invoke `File::sync_all()`, and sync the parent directory
    /// on POSIX (`sync_parent_dir`) after every appended record.
    ///
    /// Default for privacy release ledgers (`dp/ledger.ndjson`) and DataOps state streams.
    #[default]
    SyncEachAppend,
    /// Write and flush userspace buffers on each append; defer `File::sync_all()` until commit
    /// or `super::RunArtifactBundle::sync_required_v1` prior to manifest signing.
    SyncAtCommit,
}

fn append_ndjson_at_checked_path<T: serde::Serialize>(
    path: &Path,
    record: &T,
    policy: DurabilityPolicyV1,
) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if is_symlink_or_reparse(&meta) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "refusing to follow symlink or reparse point at {}",
                    path.display()
                ),
            ));
        }
        Ok(meta) if meta.is_dir() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("refusing append: path is a directory at {}", path.display()),
            ));
        }
        Ok(meta) if !meta.is_file() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("refusing non-regular file at {}", path.display()),
            ));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    apply_no_follow_flags(&mut opts);
    let mut file = open_no_follow(&opts, path)?;
    let _ =
        verify_opened_regular_handle_with_policy(&file, path, HardLinkPolicy::RequireSingleLink)?;
    let line = serde_json::to_string(record).map_err(io::Error::other)?;
    let mut buf = line.into_bytes();
    buf.push(b'\n');
    file.write_all(&buf)?;
    file.flush()?;
    if policy == DurabilityPolicyV1::SyncEachAppend {
        file.sync_all()?;
        sync_parent_dir(path)?;
    }
    Ok(())
}

pub(crate) fn append_ndjson_with_policy<T: serde::Serialize>(
    path: &Path,
    record: &T,
    policy: DurabilityPolicyV1,
) -> io::Result<()> {
    reject_existing_parent_symlink(path)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    append_ndjson_at_checked_path(path, record, policy)
}

pub(crate) fn append_ndjson_confined<T: serde::Serialize>(
    root: &Path,
    rel: &Path,
    record: &T,
    policy: DurabilityPolicyV1,
) -> io::Result<()> {
    let path = ensure_parent_dir_confined(root, rel)?;
    append_ndjson_at_checked_path(&path, record, policy)
}

fn collect_files_recursive_inner(
    base: &Path,
    dir: &Path,
    out: &mut Vec<PathBuf>,
) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if is_symlink_or_reparse(&meta) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "refusing symlink or reparse point inside bundle at {}",
                    path.display()
                ),
            ));
        }
        if meta.is_dir() {
            collect_files_recursive_inner(base, &path, out)?;
        } else if meta.is_file() {
            let rel = rel_path_string(&path, base)?;
            if is_excluded_transient_or_lock_rel_path(&rel) {
                continue;
            }
            out.push(path);
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "refusing non-regular file inside bundle at {}",
                    path.display()
                ),
            ));
        }
    }
    Ok(())
}

pub(crate) fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    collect_files_recursive_inner(dir, dir, out)
}

pub(crate) fn rel_path_string(path: &Path, base: &Path) -> io::Result<String> {
    let rel = path.strip_prefix(base).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "path is not within bundle root",
        )
    })?;

    let mut parts = Vec::new();
    for c in rel.components() {
        let Component::Normal(seg) = c else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bundle path contains non-normal component",
            ));
        };
        let seg_str = seg.to_str().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "bundle path contains non-UTF-8 bytes",
            )
        })?;
        parts.push(seg_str);
    }
    Ok(parts.join("/"))
}

/// Stream-hash `root/rel` via a single confined non-following handle, enforcing `policy` and
/// returning `(sha256, OpenedFileStats)` while failing closed if the file changes length during
/// hashing (`H-01`, `REV-03`).
pub(crate) fn sha256_and_stats_confined(
    root: &Path,
    rel: &Path,
    canonical_root: Option<&Path>,
    policy: HardLinkPolicy,
) -> io::Result<([u8; 32], OpenedFileStats)> {
    let (mut file, stats, full) =
        open_confined_regular_read_with_stats(root, rel, canonical_root, policy)?;
    if stats.len > MAX_SINGLE_ARTIFACT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "artifact {} size {} exceeds maximum {} bytes",
                full.display(),
                stats.len,
                MAX_SINGLE_ARTIFACT_BYTES
            ),
        ));
    }
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    let mut hashed_len: u64 = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        hashed_len = hashed_len.checked_add(n as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "file byte count overflow")
        })?;
        if hashed_len > MAX_SINGLE_ARTIFACT_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "artifact {} exceeded maximum {} bytes during hashing",
                    full.display(),
                    MAX_SINGLE_ARTIFACT_BYTES
                ),
            ));
        }
    }
    if hashed_len != stats.len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "file {} changed size during hashing ({} -> {hashed_len})",
                full.display(),
                stats.len
            ),
        ));
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest[..]);
    Ok((out, stats))
}

/// Stream-hash `root/rel` via a single confined non-following handle and return `(sha256, bytes)`,
/// failing closed if the file changes length during hashing (`H-01`, `REV-03`).
pub(crate) fn sha256_and_len_confined(
    root: &Path,
    rel: &Path,
    canonical_root: Option<&Path>,
) -> io::Result<([u8; 32], u64)> {
    let policy = hard_link_policy_for_rel_path(rel);
    let (digest, stats) = sha256_and_stats_confined(root, rel, canonical_root, policy)?;
    Ok((digest, stats.len))
}

/// Sync the parent directory of `path` on Unix/POSIX (`File::open(parent)?.sync_all()`).
///
/// On non-Unix platforms (including Windows NTFS), `File::sync_all()` on regular file handles
/// invokes `FlushFileBuffers`, whereas directory handles opened via `CreateFile` +
/// `FILE_FLAG_BACKUP_SEMANTICS` do not guarantee uniform filesystem-level directory-entry flush
/// semantics across all Windows drivers and filesystems. Callers must not assume POSIX-identical
/// directory `fsync` guarantees on Windows; durability on Windows rests on regular-file
/// `FlushFileBuffers` (`sync_all()`), kernel handle locking (`LockFileEx`), and atomic staging
/// renames.
#[cfg(unix)]
pub(crate) fn sync_parent_dir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let parent_probe = strip_trailing_sep(parent);
            let mut opts = OpenOptions::new();
            opts.read(true);
            apply_no_follow_flags(&mut opts);
            let dir = open_no_follow(&opts, &parent_probe)?;
            dir.sync_all()?;
        }
    }
    Ok(())
}

/// Non-Unix (`Windows` / other) parent directory sync boundary (`ST-05`).
///
/// Intentionally a documented no-op rather than misrepresenting Windows directory handle behavior;
/// regular files still call `File::sync_all()` (`FlushFileBuffers` on Windows).
#[cfg(not(unix))]
pub(crate) fn sync_parent_dir(_path: &Path) -> io::Result<()> {
    Ok(())
}

fn sync_parent_dir_for_created_dir(created_dir: &Path) -> io::Result<()> {
    #[cfg(test)]
    {
        if TEST_ENSURE_DIR_SYNC_FAULT.with(|f| f.replace(false)) {
            return Err(io::Error::other(
                "injected ancestor directory creation parent-sync failure",
            ));
        }
        TEST_ENSURE_DIR_SYNC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
    }
    sync_parent_dir(created_dir)
}

fn sync_parent_dir_cas(blob_path: &Path) -> io::Result<()> {
    #[cfg(test)]
    {
        let inject = TEST_CAS_DIR_SYNC_FAULT.with(|f| f.replace(false));
        if inject {
            return Err(io::Error::other(
                "injected post-publication CAS parent directory sync failure",
            ));
        }
    }
    sync_parent_dir(blob_path)
}

/// Synchronize the full bounded CAS directory ancestor chain (`run_dir` -> `run_dir/blobs` ->
/// `run_dir/blobs/sha256`) at the durable CAS publication and verified-existing recovery boundary
/// (`REV-05`).
///
/// Guarantees that if an earlier call created `blobs/` or `blobs/sha256/` and then failed its
/// parent-directory sync (leaving the directory visible on disk so a retry enters
/// `ensure_dir_confined`'s existing-directory branch), the retry STILL establishes full ancestor
/// directory durability before reporting `Ok`.
fn sync_cas_ancestor_chain_durability(run_dir: &Path, blob_path: &Path) -> io::Result<()> {
    let blobs_dir = run_dir.join("blobs");
    let cas_dir = blobs_dir.join("sha256");

    // 1. Sync `run_dir` (parent of `blobs/`).
    sync_parent_dir(&blobs_dir)?;
    #[cfg(test)]
    if let Some(p) = blobs_dir.parent() {
        TEST_CAS_ANCESTOR_SYNC_DIRS.with(|v| v.borrow_mut().push(p.to_path_buf()));
    }

    // 2. Sync `run_dir/blobs` (parent of `blobs/sha256/`).
    sync_parent_dir(&cas_dir)?;
    #[cfg(test)]
    if let Some(p) = cas_dir.parent() {
        TEST_CAS_ANCESTOR_SYNC_DIRS.with(|v| v.borrow_mut().push(p.to_path_buf()));
    }

    // 3. Sync `run_dir/blobs/sha256` (parent of `<hex>`), preserving the post-publish fault hook.
    sync_parent_dir_cas(blob_path)?;
    #[cfg(test)]
    if let Some(p) = blob_path.parent() {
        TEST_CAS_ANCESTOR_SYNC_DIRS.with(|v| v.borrow_mut().push(p.to_path_buf()));
    }
    Ok(())
}

/// RAII ownership guard for a staging file created exclusively via `create_new(true)` (`REV-06`).
///
/// Constructed STRICTLY AFTER `create_new(true)` succeeds so an `AlreadyExists` collision NEVER
/// unlinks a pre-existing file this operation did not create.
struct OwnedStagingFile {
    path: PathBuf,
    armed: bool,
}

impl OwnedStagingFile {
    fn new_after_create_new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for OwnedStagingFile {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn reject_hard_linked_existing_target(path: &Path) -> io::Result<()> {
    let probe = strip_trailing_sep(path);
    match fs::symlink_metadata(&probe) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "refusing to follow symlink or reparse point at {}",
                        path.display()
                    ),
                ));
            }
            if !meta.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected regular file at {}", path.display()),
                ));
            }
            let _ = open_regular_no_symlink_with_policy(&probe, HardLinkPolicy::RequireSingleLink)?;
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn next_unique_staging_path(target_path: &Path) -> io::Result<PathBuf> {
    let file_name = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid file name"))?;
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_name = format!(".staging.{file_name}.{pid}.{seq}.tmp");
    Ok(target_path.with_file_name(tmp_name))
}

pub(crate) fn atomic_write_at_checked_path_with_staging(
    path: &Path,
    tmp_path: &Path,
    bytes: &[u8],
) -> io::Result<()> {
    reject_hard_linked_existing_target(path)?;

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    apply_no_follow_flags(&mut opts);
    // Declare `staging_guard` BEFORE opening `f` so `f` is ALWAYS closed before
    // `OwnedStagingFile::drop` unlinks `tmp_path` on any error path (important on Windows
    // SMB/AV-filtered volumes), while still constructing `OwnedStagingFile` strictly AFTER
    // `create_new(true)` succeeds so an `AlreadyExists` collision NEVER unlinks an unowned file
    // (`REV-06`).
    let mut staging_guard;
    {
        let mut f = open_no_follow(&opts, tmp_path)?;
        staging_guard = OwnedStagingFile::new_after_create_new(tmp_path.to_path_buf());
        let _ = verify_opened_regular_handle_with_policy(
            &f,
            tmp_path,
            HardLinkPolicy::RequireSingleLink,
        )?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
    }

    reject_hard_linked_existing_target(path)?;
    fs::rename(tmp_path, path)?;
    staging_guard.disarm();

    sync_parent_dir(path)?;
    Ok(())
}

fn atomic_write_at_checked_path(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp_path = next_unique_staging_path(path)?;
    atomic_write_at_checked_path_with_staging(path, &tmp_path, bytes)
}

/// Write `bytes` to a unique staging file, check `sync_all()`, rename to `path`, and sync parent dir.
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    reject_path_or_parent_symlink(path)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    atomic_write_at_checked_path(path, bytes)
}

/// Write `bytes` atomically to `root/rel` after component-by-component ancestor & leaf
/// confinement checks (`H-01` / `AUD-H07`).
pub(crate) fn atomic_write_confined(root: &Path, rel: &Path, bytes: &[u8]) -> io::Result<()> {
    let path = ensure_parent_dir_confined(root, rel)?;
    atomic_write_at_checked_path(&path, bytes)
}

fn verify_and_sync_existing_cas_blob(
    run_dir: &Path,
    blob_rel: &Path,
    expected_len: u64,
    expected_sha256: &[u8; 32],
    hex_digest: &str,
) -> io::Result<()> {
    if expected_len > MAX_SINGLE_ARTIFACT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "CAS blob {hex_digest} expected size {expected_len} exceeds maximum {MAX_SINGLE_ARTIFACT_BYTES} bytes"
            ),
        ));
    }
    let (file, stats, full) = open_confined_regular_read_with_stats(
        run_dir,
        blob_rel,
        None,
        HardLinkPolicy::AllowF4cCasLifecycle,
    )?;
    if stats.len > MAX_SINGLE_ARTIFACT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "existing CAS blob {hex_digest} size {} exceeds maximum {MAX_SINGLE_ARTIFACT_BYTES} bytes",
                stats.len
            ),
        ));
    }
    let disk_sha = hash_and_verify_len_from_file_ref(
        &file,
        stats.len,
        &full,
        expected_len,
        MAX_SINGLE_ARTIFACT_BYTES,
    )?;
    if &disk_sha != expected_sha256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("existing CAS blob {hex_digest} failed SHA-256 verification"),
        ));
    }

    // `REV-05`: establish file-content durability on the verified existing CAS object BEFORE
    // reporting success. On Unix, `fsync` (`sync_all`) works directly on the already-verified
    // `O_RDONLY` file descriptor (zero reopen / zero TOCTOU). On Windows, Win32 `FlushFileBuffers`
    // requires `GENERIC_WRITE` and returns `ERROR_ACCESS_DENIED` on read-only handles, so we keep
    // the verified `file` handle open across `open_confined_cas_sync_handle` (preventing NTFS MFT
    // file-index reuse during reopen) and assert exact `FileObjectIdentityV1` agreement before
    // calling `sync_all()` (failing closed if durability cannot be established).
    #[cfg(unix)]
    {
        file.sync_all()?;
        drop(file);
    }
    #[cfg(windows)]
    {
        let sync_handle = open_confined_cas_sync_handle(run_dir, blob_rel, stats.identity)?;
        drop(file);
        sync_handle.sync_all()?;
        drop(sync_handle);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("verified-existing CAS durability sync unsupported for {hex_digest}"),
        ));
    }

    #[cfg(test)]
    TEST_CAS_EXISTING_SYNC_COUNT.with(|c| c.set(c.get().saturating_add(1)));

    // Common durability completion: sync the full bounded CAS ancestor chain (`run_dir`,
    // `run_dir/blobs`, `run_dir/blobs/sha256`) on POSIX (documented no-op on Windows) after
    // verifying and syncing the existing object (`F4-C` Point 3, `REV-05`).
    sync_cas_ancestor_chain_durability(run_dir, &full)?;
    Ok(())
}

fn persist_cas_temp_path(
    temp_path: tempfile::TempPath,
    blob_path: &Path,
) -> Result<(), tempfile::PathPersistError> {
    #[cfg(test)]
    {
        if let Some(kind) = TEST_CAS_PUBLISH_FAULT.with(|f| f.replace(None)) {
            return Err(tempfile::PathPersistError {
                error: io::Error::new(kind, "injected CAS persist_noclobber failure"),
                path: temp_path,
            });
        }
    }
    temp_path.persist_noclobber(blob_path)
}

/// Write-once content-addressed blob publication under `runs/<run_id>/blobs/sha256/<hex_digest>`
/// (`ADR-0023` §2.2, `ST-05`, `H-02` / `F4-C`, `REV-03`, `REV-05`, `REV-06`).
///
/// - Verifies `SHA-256(bytes) == expected_sha256`.
/// - Confines `run_dir`, `blobs/`, and `blobs/sha256/` component-by-component against symlinks
///   and Windows reparse points (`H-01` / `AUD-H07`), syncing newly created ancestor directories
///   on POSIX (`REV-05`).
/// - Stages inside `&cas_dir` using `tempfile = "=3.24.0"` with prefix `.staging.` and suffix
///   `.tmp` (creation-time mode `0o666` filtered by process umask on Unix; zero post-creation
///   `chmod`), verifies `HardLinkPolicy::RequireSingleLink`, calls `write_all` -> `flush` ->
///   `sync_all`, closes the write handle, and publishes via `TempPath::persist_noclobber` with
///   **zero replacing-rename fallback** (`F4-C`).
/// - On `AlreadyExists` (either before staging or under concurrent publication), cleans up ONLY
///   this call's owned staging file (`REV-06`) and routes through
///   `verify_and_sync_existing_cas_blob` (confined regular-file read, exact byte length + SHA-256
///   verification, file-content `sync_all()`, and common `sync_cas_ancestor_chain_durability` completion).
/// - If publication succeeds and `sync_cas_ancestor_chain_durability` fails, retains the published blob on disk
///   (never deleting a potentially observed CAS object as rollback) and returns `Err`.
/// - **Platform & threat-model honesty (`F4-C` Points 5–6):** Wave 17 assumes administrator-owned
///   non-adversarial CAS ancestor directories. On Windows, `sync_parent_dir` is a documented
///   no-op and `tempfile 3.24.0` invokes `MoveFileExW(..., 0)` without `MOVEFILE_WRITE_THROUGH`;
///   non-clobbering publication, atomic reader visibility, and power-loss crash durability are
///   tracked as distinct guarantees.
pub(crate) fn write_once_cas_blob(
    run_dir: &Path,
    expected_sha256: &[u8; 32],
    bytes: &[u8],
) -> io::Result<PathBuf> {
    let expected_len = u64::try_from(bytes.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "CAS blob byte size exceeds u64 range",
        )
    })?;
    if expected_len > MAX_SINGLE_ARTIFACT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "CAS blob size {expected_len} exceeds maximum {MAX_SINGLE_ARTIFACT_BYTES} bytes"
            ),
        ));
    }
    let actual_digest = Sha256::digest(bytes);
    if actual_digest.as_slice() != expected_sha256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CAS blob content does not match expected SHA-256 digest",
        ));
    }

    let hex_digest = hex_lower(expected_sha256);
    let cas_dir = ensure_dir_confined(run_dir, Path::new("blobs/sha256"))?;
    let blob_rel = Path::new("blobs").join("sha256").join(&hex_digest);
    let blob_path = cas_dir.join(&hex_digest);

    #[cfg(test)]
    let bypass_fast_path = TEST_CAS_BYPASS_EXISTENCE_FAST_PATH.with(|f| f.replace(false));
    #[cfg(not(test))]
    let bypass_fast_path = false;

    if !bypass_fast_path {
        match fs::symlink_metadata(&blob_path) {
            Ok(_) => {
                verify_and_sync_existing_cas_blob(
                    run_dir,
                    &blob_rel,
                    expected_len,
                    expected_sha256,
                    &hex_digest,
                )?;
                return Ok(blob_path);
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }

    let mut builder = tempfile::Builder::new();
    builder.prefix(".staging.").suffix(".tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Creation-time mode `0o666` filtered by process umask (matching `OpenOptions::create_new`
        // rather than `tempfile`'s `0o600` default, with zero post-creation `chmod`).
        builder.permissions(fs::Permissions::from_mode(0o666));
    }
    let mut tmp = builder.tempfile_in(&cas_dir)?;
    let _ = verify_opened_regular_handle_with_policy(
        tmp.as_file(),
        tmp.path(),
        HardLinkPolicy::RequireSingleLink,
    )?;
    tmp.as_file_mut().write_all(bytes)?;
    tmp.as_file_mut().flush()?;
    tmp.as_file_mut().sync_all()?;

    // Close the write handle explicitly before non-clobbering publication (and before any failure
    // cleanup unlink on Windows).
    let temp_path = tmp.into_temp_path();
    match persist_cas_temp_path(temp_path, &blob_path) {
        Ok(()) => {
            // If ancestor or parent-dir sync fails after publication succeeded, retain the
            // published blob and return `Err` so retry completes durability idempotently
            // (`F4-C` Point 3, `REV-05`).
            sync_cas_ancestor_chain_durability(run_dir, &blob_path)?;
            Ok(blob_path)
        }
        Err(persist_err) if persist_err.error.kind() == io::ErrorKind::AlreadyExists => {
            // Drops ONLY our own `TempPath` staging file (`REV-06`).
            drop(persist_err.path);
            verify_and_sync_existing_cas_blob(
                run_dir,
                &blob_rel,
                expected_len,
                expected_sha256,
                &hex_digest,
            )?;
            Ok(blob_path)
        }
        Err(persist_err) => {
            // Fail closed on all non-`AlreadyExists` errors (`PermissionDenied`, `Unsupported`,
            // etc.) with ZERO replacing-rename fallback (`F4-C`).
            drop(persist_err.path);
            Err(persist_err.error)
        }
    }
}

pub(crate) fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn decode_hex_exact<const N: usize>(s: &str) -> io::Result<[u8; N]> {
    if s.len() != N * 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected {}-char hex string, got {} chars", N * 2, s.len()),
        ));
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = match bytes[i * 2] {
            b'0'..=b'9' => bytes[i * 2] - b'0',
            b'a'..=b'f' => bytes[i * 2] - b'a' + 10,
            b'A'..=b'F' => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "uppercase hex character rejected; canonical lowercase hex required",
                ))
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid hex character",
                ))
            }
        };
        let lo = match bytes[i * 2 + 1] {
            b'0'..=b'9' => bytes[i * 2 + 1] - b'0',
            b'a'..=b'f' => bytes[i * 2 + 1] - b'a' + 10,
            b'A'..=b'F' => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "uppercase hex character rejected; canonical lowercase hex required",
                ))
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid hex character",
                ))
            }
        };
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

/// Strictly decode a canonical 64-character lowercase Ed25519 verifying key hex string (`ST-15A`).
pub fn parse_ed25519_public_key_hex(hex: &str) -> Result<[u8; 32], String> {
    decode_hex_exact::<32>(hex).map_err(|e| e.to_string())
}

fn cmp_i64_f64(lhs: i64, rhs: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if !rhs.is_finite() {
        return None;
    }
    if rhs < -9_223_372_036_854_775_808.0 {
        return Some(Ordering::Greater);
    }
    if rhs >= 9_223_372_036_854_775_808.0 {
        return Some(Ordering::Less);
    }
    let trunc_i = rhs.trunc() as i64;
    let frac = rhs.fract();
    Some(match lhs.cmp(&trunc_i) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    })
}

fn cmp_u64_f64(lhs: u64, rhs: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if !rhs.is_finite() {
        return None;
    }
    if rhs < 0.0 {
        return Some(Ordering::Greater);
    }
    if rhs >= 18_446_744_073_709_551_616.0 {
        return Some(Ordering::Less);
    }
    let trunc_u = rhs.trunc() as u64;
    let frac = rhs.fract();
    Some(match lhs.cmp(&trunc_u) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            if frac > 0.0 {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        }
    })
}

/// Lossless comparison across JSON numbers (`i64`, `u64`, and finite `f64`), preserving exact
/// integer ordering above `2^53`. Returns `None` on non-finite floats.
pub(crate) fn cmp_json_numbers(
    lhs: &serde_json::Number,
    rhs: &serde_json::Number,
) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        return Some(a.cmp(&b));
    }
    if let (Some(a), Some(b)) = (lhs.as_u64(), rhs.as_u64()) {
        return Some(a.cmp(&b));
    }
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_u64()) {
        return Some(if a < 0 {
            Ordering::Less
        } else {
            (a as u64).cmp(&b)
        });
    }
    if let (Some(a), Some(b)) = (lhs.as_u64(), rhs.as_i64()) {
        return Some(if b < 0 {
            Ordering::Greater
        } else {
            a.cmp(&(b as u64))
        });
    }
    if let (Some(a), Some(bf)) = (lhs.as_i64(), rhs.as_f64()) {
        return cmp_i64_f64(a, bf);
    }
    if let (Some(af), Some(b)) = (lhs.as_f64(), rhs.as_i64()) {
        return cmp_i64_f64(b, af).map(Ordering::reverse);
    }
    if let (Some(a), Some(bf)) = (lhs.as_u64(), rhs.as_f64()) {
        return cmp_u64_f64(a, bf);
    }
    if let (Some(af), Some(b)) = (lhs.as_f64(), rhs.as_u64()) {
        return cmp_u64_f64(b, af).map(Ordering::reverse);
    }
    let af = lhs.as_f64()?;
    let bf = rhs.as_f64()?;
    if !af.is_finite() || !bf.is_finite() {
        return None;
    }
    af.partial_cmp(&bf)
}

pub(crate) fn parse_finite_json_number_str(raw: &str) -> Option<serde_json::Number> {
    if let Ok(i) = raw.parse::<i64>() {
        return Some(serde_json::Number::from(i));
    }
    if let Ok(u) = raw.parse::<u64>() {
        return Some(serde_json::Number::from(u));
    }
    let f = raw.parse::<f64>().ok()?;
    if !f.is_finite() {
        return None;
    }
    serde_json::Number::from_f64(f)
}

#[cfg(test)]
pub(crate) mod cas_test_hooks {
    use super::{
        TEST_CAS_ANCESTOR_SYNC_DIRS, TEST_CAS_BYPASS_EXISTENCE_FAST_PATH, TEST_CAS_DIR_SYNC_FAULT,
        TEST_CAS_EXISTING_SYNC_COUNT, TEST_CAS_PUBLISH_FAULT, TEST_ENSURE_DIR_SYNC_COUNT,
        TEST_ENSURE_DIR_SYNC_FAULT,
    };
    use std::io;
    use std::path::PathBuf;

    pub(crate) struct CasTestHookResetGuard;

    impl Drop for CasTestHookResetGuard {
        fn drop(&mut self) {
            TEST_CAS_PUBLISH_FAULT.with(|f| f.set(None));
            TEST_CAS_DIR_SYNC_FAULT.with(|f| f.set(false));
            TEST_ENSURE_DIR_SYNC_FAULT.with(|f| f.set(false));
            TEST_CAS_BYPASS_EXISTENCE_FAST_PATH.with(|f| f.set(false));
        }
    }

    pub(crate) fn arm_next_publish_fault(kind: io::ErrorKind) -> CasTestHookResetGuard {
        TEST_CAS_PUBLISH_FAULT.with(|f| f.set(Some(kind)));
        CasTestHookResetGuard
    }

    pub(crate) fn arm_next_dir_sync_fault() -> CasTestHookResetGuard {
        TEST_CAS_DIR_SYNC_FAULT.with(|f| f.set(true));
        CasTestHookResetGuard
    }

    pub(crate) fn arm_next_ensure_dir_sync_fault() -> CasTestHookResetGuard {
        TEST_ENSURE_DIR_SYNC_FAULT.with(|f| f.set(true));
        CasTestHookResetGuard
    }

    pub(crate) fn arm_next_bypass_existence_fast_path() -> CasTestHookResetGuard {
        TEST_CAS_BYPASS_EXISTENCE_FAST_PATH.with(|f| f.set(true));
        CasTestHookResetGuard
    }

    pub(crate) fn reset_and_get_existing_sync_count() -> usize {
        TEST_CAS_EXISTING_SYNC_COUNT.with(|c| c.replace(0))
    }

    pub(crate) fn existing_sync_count() -> usize {
        TEST_CAS_EXISTING_SYNC_COUNT.with(|c| c.get())
    }

    pub(crate) fn reset_and_get_ensure_dir_sync_count() -> usize {
        TEST_ENSURE_DIR_SYNC_COUNT.with(|c| c.replace(0))
    }

    pub(crate) fn ensure_dir_sync_count() -> usize {
        TEST_ENSURE_DIR_SYNC_COUNT.with(|c| c.get())
    }

    pub(crate) fn take_cas_ancestor_sync_dirs() -> Vec<PathBuf> {
        TEST_CAS_ANCESTOR_SYNC_DIRS.with(|v| std::mem::take(&mut *v.borrow_mut()))
    }
}
