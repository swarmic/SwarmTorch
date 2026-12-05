use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use super::lock::BUNDLE_LOCK_FILE_NAME;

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

static STAGING_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) fn reject_if_symlink(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("refusing to follow symlink at {}", path.display()),
        )),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

pub(crate) fn path_is_present_no_symlink(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("refusing to follow symlink at {}", path.display()),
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

pub(crate) fn open_regular_no_symlink(path: &Path) -> io::Result<(File, u64)> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("refusing to follow symlink at {}", path.display()),
        ));
    }
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected regular file at {}", path.display()),
        ));
    }
    let file = File::open(path)?;
    let opened_meta = file.metadata()?;
    if !opened_meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("opened path {} is not a regular file", path.display()),
        ));
    }
    Ok((file, opened_meta.len()))
}

pub(crate) fn ensure_file(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("refusing symlink or non-regular file at {}", path.display()),
                ));
            }
            return Ok(());
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let f = OpenOptions::new().write(true).create_new(true).open(path)?;
    f.sync_all()?;
    sync_parent_dir(path)?;
    Ok(())
}

pub(crate) fn write_json_pretty_atomic<T: serde::Serialize>(
    path: &Path,
    value: &T,
) -> io::Result<()> {
    let json = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    atomic_write(path, &json)
}

pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> io::Result<T> {
    let bytes = read_bytes_bounded(path, MAX_SINGLE_ARTIFACT_BYTES)?;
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

/// Read a file into memory enforcing a hard pre-allocation and streaming byte cap (`max_bytes`).
pub(crate) fn read_bytes_bounded(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    let (file, meta_len) = open_regular_no_symlink(path)?;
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

/// Read a file in a single streaming pass while verifying `expected_bytes` and computing SHA-256.
pub(crate) fn read_and_hash_bounded(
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
    let (file, meta_len) = open_regular_no_symlink(path)?;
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
    let mut limited = file.take(expected_bytes.saturating_add(1));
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
    /// or [`super::RunArtifactBundle::sync_required_v1`] prior to manifest signing.
    SyncAtCommit,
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
    reject_if_symlink(path)?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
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

pub(crate) fn is_transient_or_lock_file_name(file_name: &str) -> bool {
    file_name == BUNDLE_LOCK_FILE_NAME
        || file_name.ends_with(".tmp")
        || file_name.starts_with(".staging.")
}

pub(crate) fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ty = entry.file_type()?;
        if ty.is_dir() {
            collect_files_recursive(&path, out)?;
        } else if ty.is_file() {
            if path
                .file_name()
                .and_then(|s| s.to_str())
                .map(is_transient_or_lock_file_name)
                .unwrap_or(false)
            {
                continue;
            }
            out.push(path);
        }
    }
    Ok(())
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
        parts.push(c.as_os_str().to_string_lossy().to_string());
    }
    Ok(parts.join("/"))
}

pub(crate) fn sha256_file(path: &Path) -> io::Result<[u8; 32]> {
    let (mut file, _len) = open_regular_no_symlink(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest[..]);
    Ok(out)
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
            let dir = File::open(parent)?;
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

/// Write `bytes` to a unique staging file, check `sync_all()`, rename to `path`, and sync parent dir.
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    reject_path_or_parent_symlink(path)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let tmp_path = next_unique_staging_path(path)?;
    let write_res = (|| -> io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    sync_parent_dir(path)?;
    Ok(())
}

fn verify_existing_cas_blob(
    blob_path: &Path,
    expected_len: u64,
    expected_sha256: &[u8; 32],
    hex_digest: &str,
) -> io::Result<()> {
    let meta = fs::symlink_metadata(blob_path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("existing CAS entry {hex_digest} is not a regular file"),
        ));
    }
    let (_, disk_sha) = read_and_hash_bounded(
        blob_path,
        expected_len,
        expected_len.max(MAX_SINGLE_ARTIFACT_BYTES),
    )?;
    if &disk_sha != expected_sha256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("existing CAS blob {hex_digest} failed SHA-256 verification"),
        ));
    }
    Ok(())
}

/// Write-once content-addressed blob publication under `runs/<run_id>/blobs/sha256/<hex_digest>`
/// (`ADR-0023` §2.2, `ST-05`).
///
/// - Verifies `SHA-256(bytes) == expected_sha256`.
/// - If the target CAS object already exists on disk (either prior to staging or via concurrent
///   collision), verifies that it is a regular non-symlink file with exact byte length and
///   SHA-256 digest before returning `Ok(blob_path)` (never overwriting an existing CAS object,
///   and failing closed with `InvalidData` if corrupt).
/// - Otherwise writes to a unique `.staging.*` file, calls `flush()` + `sync_all()`, and
///   publishes via `hard_link` (never clobbering existing targets) before unlinking staging.
pub(crate) fn write_once_cas_blob(
    run_dir: &Path,
    expected_sha256: &[u8; 32],
    bytes: &[u8],
) -> io::Result<PathBuf> {
    let actual_digest = Sha256::digest(bytes);
    if actual_digest.as_slice() != expected_sha256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CAS blob content does not match expected SHA-256 digest",
        ));
    }

    let hex_digest = hex_lower(expected_sha256);
    let expected_len = bytes.len() as u64;
    let cas_dir = run_dir.join("blobs").join("sha256");
    fs::create_dir_all(&cas_dir)?;
    let blob_path = cas_dir.join(&hex_digest);

    match fs::symlink_metadata(&blob_path) {
        Ok(_) => {
            verify_existing_cas_blob(&blob_path, expected_len, expected_sha256, &hex_digest)?;
            return Ok(blob_path);
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    let tmp_path = next_unique_staging_path(&blob_path)?;
    let write_res = (|| -> io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    // Prefer `hard_link` + unlink so existing targets can never be overwritten even under races.
    match fs::hard_link(&tmp_path, &blob_path) {
        Ok(()) => {
            let _ = fs::remove_file(&tmp_path);
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(&tmp_path);
            verify_existing_cas_blob(&blob_path, expected_len, expected_sha256, &hex_digest)?;
            return Ok(blob_path);
        }
        Err(link_err) => {
            // Re-check destination before any fallback rename: never clobber an existing CAS blob
            // (corrupt or valid) on filesystems where `hard_link` returns another error (e.g.
            // `Unsupported` on FAT/overlay mounts).
            if fs::symlink_metadata(&blob_path).is_ok() {
                let _ = fs::remove_file(&tmp_path);
                verify_existing_cas_blob(&blob_path, expected_len, expected_sha256, &hex_digest)?;
                return Ok(blob_path);
            }
            if link_err.kind() == io::ErrorKind::Unsupported {
                if let Err(rename_err) = fs::rename(&tmp_path, &blob_path) {
                    let _ = fs::remove_file(&tmp_path);
                    if fs::symlink_metadata(&blob_path).is_ok() {
                        verify_existing_cas_blob(
                            &blob_path,
                            expected_len,
                            expected_sha256,
                            &hex_digest,
                        )?;
                        return Ok(blob_path);
                    }
                    return Err(rename_err);
                }
            } else {
                let _ = fs::remove_file(&tmp_path);
                return Err(link_err);
            }
        }
    }

    sync_parent_dir(&blob_path)?;
    Ok(blob_path)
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
