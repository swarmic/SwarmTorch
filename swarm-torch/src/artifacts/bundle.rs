use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use swarm_torch_core::crypto::{
    KeyPair, MessageAuth, Signature, MANIFEST_ENTRIES_DOMAIN_TAG_V1,
    MANIFEST_SIGNATURE_DOMAIN_TAG_V1,
};
#[cfg(test)]
use swarm_torch_core::dataops::MaterializationRecordV1;
use swarm_torch_core::dataops::{
    DatasetEntryV1, DatasetLineageV1, DatasetRegistryV1, LineageEdgeV1,
    MaterializationRecordCompat, MaterializationRecordV2,
};
use swarm_torch_core::observe::{
    validate_event_record, validate_metric_record, validate_span_record, EventRecord, MetricRecord,
    RunId, SpanRecord,
};
use swarm_torch_core::run_graph::{validate_graph_v1, validate_node_v1, GraphV1};

use super::cas::{
    get_verified_coordinator_resume_state_v2, is_unhashed_checkpoint_head_rel_path,
    read_committed_head_v1, CheckpointContentDigestV1, CommittedHeadV1, CoordinatorResumeStateV2,
    COMMITTED_HEAD_REL_PATH,
};
use super::dp_ledger::DP_LEDGER_REL_PATH;
use super::io::{
    append_ndjson_confined, atomic_write_confined, collect_files_recursive,
    create_dir_exclusive_confined, decode_hex_exact, ensure_dir_confined, ensure_file_confined,
    hard_link_policy_for_rel_path, has_symlink_or_reparse_along, hex_lower,
    is_portable_ascii_segment_byte, is_reserved_staging_folded_segments,
    open_confined_regular_read_with_stats, open_confined_sync_handle, parse_json_slice,
    parse_json_value_unique_keys, parse_ndjson_slice_bounded, path_is_present_confined,
    path_is_present_no_symlink, read_and_hash_bounded_from_file, read_bytes_bounded_confined,
    read_bytes_bounded_from_file, read_json_confined, reject_if_symlink, rel_path_string,
    sha256_and_stats_confined, sync_parent_dir, validate_bundle_root,
    write_json_pretty_atomic_confined, DurabilityPolicyV1, FileObjectIdentityV1, OpenedFileStats,
    MAX_MANIFEST_BYTES, MAX_MANIFEST_SEGMENT_LEN, MAX_NDJSON_LINES, MAX_NDJSON_LINE_BYTES,
    MAX_SINGLE_ARTIFACT_BYTES, MAX_TOTAL_BUNDLE_BYTES,
};
use super::lock::{BundleLockGuard, BundleWriteCap, LockAcquisitionPolicy, BUNDLE_LOCK_FILE_NAME};
use super::record_validation_error_to_io;
use super::schema_check::{validate_json_value_against_schema, MANIFEST_SCHEMA_JSON};
use super::session::{SnapshotPairCommitV1, SNAPSHOT_PAIR_SCHEMA_V1};

pub const SCHEMA_VERSION_V1: u32 = 1;

/// Bundle-root-relative path of the bundle manifest. Only this exact path is excluded from
/// manifest entry hashing; nested `.../manifest.json` artifacts are ordinary hashed entries
/// (`M-06`).
pub(crate) const MANIFEST_REL_PATH: &str = "manifest.json";

/// Domain-separated Ed25519 signature block for `manifest.json` (`ADR-0023` §3.1, `W10-02`).
///
/// Signs `"swarmtorch.manifest.sig.v1" || u32_le(schema_version) || run_id_raw_16_bytes || u64_le(signed_unix_nanos) || entries_hash`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestSignatureV1 {
    /// Signer's Ed25519 verifying key (64 lowercase hex chars = 32 bytes).
    pub signer_public_key: String,
    /// Signing timestamp in Unix nanoseconds.
    pub signed_unix_nanos: u64,
    /// Lowercase hex SHA-256 of canonical length-delimited `entries`.
    pub entries_hash: String,
    /// Lowercase hex Ed25519 signature (128 lowercase hex chars = 64 bytes).
    pub signature: String,
}

/// Top-level `manifest.json` contract (`ADR-0016`, `ADR-0023` §3.1).
///
/// On-disk bytes are decoded only through the canonical validating parser, which rejects
/// duplicate keys and unknown fields before typed decoding (`M-06`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestV1 {
    pub schema_version: u32,
    pub run_id: RunId,
    pub hash_algo: String,
    pub entries: Vec<ManifestEntryV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<ManifestSignatureV1>,
}

/// Single path-addressed entry in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestEntryV1 {
    /// Path relative to `runs/<run_id>/`.
    pub path: String,
    /// Lowercase hex SHA-256 digest (64 chars).
    pub sha256: String,
    /// File length in bytes.
    pub bytes: u64,
    /// Whether this path is required by the baseline v1 contract.
    pub required: bool,
}

/// Top-level `run.json` contract (`ADR-0016`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RunFileV1 {
    pub schema_version: u32,
    pub run_id: RunId,
    pub created_unix_nanos: u64,
    pub swarmtorch_version: String,
}

/// Consumer trust policy for artifact bundle loading, checkpoint restoration, and cache reuse
/// (`ADR-0023` §3.1, `P2-10`, `W10-02`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrustPolicy {
    /// Verified-consumer default: requires an external trusted Ed25519 verifying key,
    /// valid [`ManifestSignatureV1`] over raw 16-byte [`RunId`], optional expected `RunId`
    /// and minimum `signed_unix_nanos` freshness anchor, and single-pass digest/size verification.
    Strict {
        /// Allowed Ed25519 verifying keys (`[u8; 32]`). Must be non-empty.
        trusted_public_keys: Vec<[u8; 32]>,
        /// Optional expected `RunId` pin.
        expected_run_id: Option<RunId>,
        /// Optional rollback protection floor on `signed_unix_nanos`.
        min_signed_unix_nanos: Option<u64>,
    },
    /// Explicit historical-inspection mode for unsigned bundles. Returns
    /// [`VerificationStatus::UnverifiedLegacyPermissive`] and cannot authorize verified
    /// checkpoint restore or strict cache admission.
    LegacyPermissive,
}

impl TrustPolicy {
    /// Construct a [`TrustPolicy::Strict`] policy with a single trusted public key.
    pub fn strict_with_key(public_key: [u8; 32]) -> Self {
        Self::Strict {
            trusted_public_keys: vec![public_key],
            expected_run_id: None,
            min_signed_unix_nanos: None,
        }
    }
}

/// Machine-readable verification status attached to a [`VerifiedBundleV1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum VerificationStatus {
    /// Signed manifest verified against an authorized external key under [`TrustPolicy::Strict`].
    VerifiedStrict {
        /// Verified Ed25519 public key that signed the manifest.
        signer_public_key: [u8; 32],
        /// Signed timestamp in Unix nanoseconds.
        signed_unix_nanos: u64,
    },
    /// Loaded under [`TrustPolicy::LegacyPermissive`] without an external trust anchor.
    UnverifiedLegacyPermissive,
}

impl VerificationStatus {
    /// Returns `true` only when verified under [`TrustPolicy::Strict`].
    pub const fn is_strict(&self) -> bool {
        matches!(self, Self::VerifiedStrict { .. })
    }
}

/// Authenticated in-memory snapshot of a verified run artifact bundle (`ADR-0023` §3.1, `W10-02`).
///
/// Consumers read exclusively from [`VerifiedBundleV1::get_bytes`] / [`VerifiedBundleV1::require_bytes`],
/// eliminating TOCTOU path reopens and ignoring unlisted files on disk.
#[derive(Debug, Clone)]
pub struct VerifiedBundleV1 {
    run_dir: PathBuf,
    run_id: RunId,
    manifest: ManifestV1,
    manifest_bytes: Vec<u8>,
    status: VerificationStatus,
    files: BTreeMap<String, Vec<u8>>,
}

impl VerifiedBundleV1 {
    /// Root directory of the run bundle.
    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// Verified [`RunId`] of the bundle.
    pub const fn run_id(&self) -> RunId {
        self.run_id
    }

    /// Verified [`ManifestV1`].
    pub const fn manifest(&self) -> &ManifestV1 {
        &self.manifest
    }

    /// Original size-bounded `manifest.json` bytes that [`Self::manifest`] was decoded from by the
    /// canonical validating parser (`M-06`).
    pub fn manifest_bytes(&self) -> &[u8] {
        &self.manifest_bytes
    }

    /// Verification status (`VerifiedStrict` vs. `UnverifiedLegacyPermissive`).
    pub const fn status(&self) -> VerificationStatus {
        self.status
    }

    /// Returns `true` if the bundle satisfied [`TrustPolicy::Strict`].
    pub const fn is_strict_verified(&self) -> bool {
        self.status.is_strict()
    }

    /// Look up verified bytes for a manifest-listed relative path (`/`-separated).
    ///
    /// Returns `None` if `rel_path` was not listed in the authenticated `manifest.json`
    /// (even if an unlisted file exists at that path on disk).
    pub fn get_bytes(&self, rel_path: &str) -> Option<&[u8]> {
        self.files.get(rel_path).map(Vec::as_slice)
    }

    /// Require verified bytes for a manifest-listed relative path.
    pub fn require_bytes(&self, rel_path: &str) -> io::Result<&[u8]> {
        self.get_bytes(rel_path).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("file not present in verified manifest: {rel_path}"),
            )
        })
    }

    /// Iterate over all verified `(path, bytes)` entries.
    pub fn files(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.files
    }
}

/// Canonical validating parser for original `manifest.json` bytes (`M-06`).
///
/// Every manifest reader ([`RunArtifactBundle::verify_and_load`] and both the active and archived
/// branches of [`RunArtifactBundle::verify_committed_head`]) and the manifest writer's pre-commit
/// self-check route through this function. Before any typed decode it bounds `raw` by
/// [`MAX_MANIFEST_BYTES`], rejects duplicate object keys at every depth, and validates the
/// original-byte JSON tree against the embedded `manifest.schema.json` (`additionalProperties:
/// false` at the top level, on each entry, and on the signature object), so unknown fields and
/// non-object encodings that `serde` derive would otherwise accept fail closed. The `ManifestV1`
/// wire format and `schema_version` are unchanged.
pub(crate) fn parse_manifest_v1_bytes(raw: &[u8]) -> io::Result<ManifestV1> {
    let len = u64::try_from(raw.len()).unwrap_or(u64::MAX);
    if len > MAX_MANIFEST_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest.json size {len} exceeds maximum {MAX_MANIFEST_BYTES} bytes"),
        ));
    }
    let tree = parse_json_value_unique_keys(raw).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid manifest.json: {e}"),
        )
    })?;
    validate_json_value_against_schema(&tree, MANIFEST_SCHEMA_JSON).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid manifest.json: {e}"),
        )
    })?;
    <ManifestV1 as serde::Deserialize>::deserialize(&tree).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid manifest.json: {e}"),
        )
    })
}

/// Compute the canonical SHA-256 `entries_hash` over sorted [`ManifestEntryV1`] items.
pub fn compute_manifest_entries_hash_v1(entries: &[ManifestEntryV1]) -> io::Result<[u8; 32]> {
    let count = u32::try_from(entries.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "too many manifest entries"))?;
    let mut hasher = Sha256::new();
    hasher.update(MANIFEST_ENTRIES_DOMAIN_TAG_V1);
    hasher.update(count.to_le_bytes());

    for entry in entries {
        let path_bytes = entry.path.as_bytes();
        let path_len = u32::try_from(path_bytes.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "manifest entry path too long")
        })?;
        let sha_raw = decode_hex_exact::<32>(&entry.sha256)?;
        hasher.update(path_len.to_le_bytes());
        hasher.update(path_bytes);
        hasher.update(sha_raw);
        hasher.update(entry.bytes.to_le_bytes());
        hasher.update([u8::from(entry.required)]);
    }

    Ok(hasher.finalize().into())
}

/// Sign a [`ManifestV1`] in-place using `signer` (`ADR-0023` §3.1).
pub fn sign_manifest_v1(
    manifest: &mut ManifestV1,
    signer: &KeyPair,
    signed_unix_nanos: u64,
) -> io::Result<ManifestSignatureV1> {
    let entries_hash = compute_manifest_entries_hash_v1(&manifest.entries)?;
    let auth = MessageAuth::new(signer.clone());
    let sig = auth.sign_manifest_v1(
        manifest.schema_version,
        manifest.run_id.as_bytes(),
        signed_unix_nanos,
        &entries_hash,
    );
    let sig_block = ManifestSignatureV1 {
        signer_public_key: hex_lower(signer.public_key()),
        signed_unix_nanos,
        entries_hash: hex_lower(&entries_hash),
        signature: hex_lower(sig.as_bytes()),
    };
    manifest.signature = Some(sig_block.clone());
    Ok(sig_block)
}

/// Verify a [`ManifestSignatureV1`] on `manifest` against `entries_hash` (`ADR-0023` §3.1).
pub fn verify_manifest_signature_v1(
    manifest: &ManifestV1,
    entries_hash: &[u8; 32],
) -> io::Result<([u8; 32], u64)> {
    let _ = MANIFEST_SIGNATURE_DOMAIN_TAG_V1;
    let sig_block = manifest.signature.as_ref().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            "manifest signature is missing",
        )
    })?;
    let signer_pk = decode_hex_exact::<32>(&sig_block.signer_public_key)?;
    let claimed_entries_hash = decode_hex_exact::<32>(&sig_block.entries_hash)?;
    if &claimed_entries_hash != entries_hash {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "manifest signature entries_hash mismatch",
        ));
    }
    let sig_bytes = decode_hex_exact::<64>(&sig_block.signature)?;
    let sig = Signature::from_bytes(sig_bytes);
    MessageAuth::verify_manifest_v1(
        &signer_pk,
        manifest.schema_version,
        manifest.run_id.as_bytes(),
        sig_block.signed_unix_nanos,
        entries_hash,
        &sig,
    )
    .map_err(|e| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("manifest signature verification failed: {e}"),
        )
    })?;
    Ok((signer_pk, sig_block.signed_unix_nanos))
}

/// Reads and verifies a single run artifact bundle (`runs/<run_id>/...`). To change one, use
/// [`RunArtifactSink`](super::RunArtifactSink) or [`DataOpsSession`](super::DataOpsSession).
#[derive(Debug, Clone)]
pub struct RunArtifactBundle {
    run_dir: PathBuf,
    run_id: RunId,
}

impl RunArtifactBundle {
    /// Open an existing bundle directory (`runs/<run_id>/...`) by reading `run.json`.
    pub fn open(run_dir: impl AsRef<Path>) -> io::Result<Self> {
        let run_dir = run_dir.as_ref().to_path_buf();
        validate_bundle_root(&run_dir)?;
        let run_file: RunFileV1 = read_json_confined(&run_dir, Path::new("run.json"))?;
        Ok(Self {
            run_dir,
            run_id: run_file.run_id,
        })
    }

    /// Internal exclusive creator returning the `.bundle.lock` guard taken (per `lock_policy`)
    /// before the first baseline file is written, so a caller (`RunArtifactSink::create_locked` /
    /// `DataOpsSession::create`) can keep one continuous hold from creation to its own ownership
    /// with no window for a second writer (`H-03`, `REV-15`).
    ///
    /// **Exclusive creation & partial-init disposition (`REV-15`):**
    /// - Shared ancestor `runs/` uses idempotent [`ensure_dir_confined`].
    /// - The final `<run_id>` directory uses non-idempotent [`create_dir_exclusive_confined`], so
    ///   concurrent creators racing on the same `RunId` (even under `BoundedWait`) can never both
    ///   enter initialization or clobber an existing bundle: exactly one succeeds and all losers
    ///   fail closed with `AlreadyExists` (or `InvalidData` on symlink/reparse point).
    /// - If a creator crashes after `<run_id>` is created but before baseline files finish, the
    ///   incomplete directory is left intact and never destructively auto-cleaned; subsequent
    ///   `create` attempts fail closed with `AlreadyExists` until explicitly remediated or retried
    ///   under a fresh `RunId`.
    pub(crate) fn create_locked(
        base: impl AsRef<Path>,
        run_id: RunId,
        lock_policy: LockAcquisitionPolicy,
    ) -> io::Result<(Self, BundleLockGuard)> {
        if !run_id.is_valid() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "run_id must be non-zero",
            ));
        }

        let base_path = base.as_ref();
        reject_if_symlink(base_path)?;
        if !path_is_present_no_symlink(base_path)? {
            fs::create_dir_all(base_path)?;
        }
        validate_bundle_root(base_path)?;

        let run_id_hex = run_id.to_string();
        let runs_dir = ensure_dir_confined(base_path, Path::new("runs"))?;
        let run_dir = create_dir_exclusive_confined(&runs_dir, &run_id_hex)?;
        let _ = ensure_dir_confined(&run_dir, Path::new("datasets"))?;
        let _ = ensure_dir_confined(&run_dir, Path::new("artifacts"))?;
        let _ = ensure_dir_confined(&run_dir, Path::new("blobs/sha256"))?;

        let lock = BundleLockGuard::acquire(&run_dir, lock_policy)?;
        let cap = lock.write_cap(&run_dir)?;

        // Baseline JSON files.
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let created_unix_nanos = now.as_nanos().min(u64::MAX as u128) as u64;

        let run_file = RunFileV1 {
            schema_version: SCHEMA_VERSION_V1,
            run_id,
            created_unix_nanos,
            swarmtorch_version: env!("CARGO_PKG_VERSION").to_string(),
        };
        write_json_pretty_atomic_confined(&run_dir, Path::new("run.json"), &run_file)?;

        let graph = GraphV1 {
            graph_id: Some(run_id.to_string()),
            ..GraphV1::default()
        };
        write_json_pretty_atomic_confined(&run_dir, Path::new("graph.json"), &graph)?;

        // DataOps baselines (ADR-0016).
        let registry = DatasetRegistryV1::default();
        write_json_pretty_atomic_confined(
            &run_dir,
            Path::new("datasets/registry.json"),
            &registry,
        )?;

        let lineage = DatasetLineageV1::default();
        write_json_pretty_atomic_confined(&run_dir, Path::new("datasets/lineage.json"), &lineage)?;

        // NDJSON baselines (empty files are valid).
        ensure_file_confined(&run_dir, Path::new("spans.ndjson"))?;
        ensure_file_confined(&run_dir, Path::new("events.ndjson"))?;
        ensure_file_confined(&run_dir, Path::new("metrics.ndjson"))?;
        ensure_file_confined(&run_dir, Path::new("datasets/materializations.ndjson"))?;
        ensure_file_confined(&run_dir, Path::new("datasets/registry_updates.ndjson"))?;
        ensure_file_confined(&run_dir, Path::new("datasets/lineage_edges.ndjson"))?;

        let bundle = Self { run_dir, run_id };
        // Emit an initial manifest while holding the verified lock capability.
        bundle.finalize_manifest_unlocked(&cap, None)?;
        Ok((bundle, lock))
    }

    pub fn run_id(&self) -> RunId {
        self.run_id
    }

    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// Acquire the cross-process exclusive `.bundle.lock` guard (`ADR-0023` §3.2, `P2-02`).
    pub fn acquire_lock(&self, policy: LockAcquisitionPolicy) -> io::Result<BundleLockGuard> {
        BundleLockGuard::acquire(&self.run_dir, policy).map_err(io::Error::from)
    }

    /// Write (replace) `graph.json` with a normalized graph under a verified [`BundleWriteCap`]
    /// (`REV-01`, `REV-16`).
    pub(crate) fn write_graph_unlocked(
        &self,
        cap: &BundleWriteCap<'_>,
        graph: &GraphV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        let mut g = graph.clone();
        for node in &g.nodes {
            validate_node_v1(node)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        }
        validate_graph_v1(&g)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        for node in &mut g.nodes {
            if node.code_ref.as_deref().unwrap_or("").is_empty() {
                node.code_ref = Some(format!("swarm-torch@{}", env!("CARGO_PKG_VERSION")));
            }
        }
        let normalized = g
            .normalize()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        validate_graph_v1(&normalized)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        write_json_pretty_atomic_confined(&self.run_dir, Path::new("graph.json"), &normalized)
    }

    pub(crate) fn append_span(
        &self,
        cap: &BundleWriteCap<'_>,
        span: &SpanRecord,
    ) -> io::Result<()> {
        self.append_span_with_durability(cap, span, DurabilityPolicyV1::SyncAtCommit)
    }

    pub(crate) fn append_span_with_durability(
        &self,
        cap: &BundleWriteCap<'_>,
        span: &SpanRecord,
        durability: DurabilityPolicyV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        validate_span_record(span).map_err(record_validation_error_to_io)?;
        append_ndjson_confined(&self.run_dir, Path::new("spans.ndjson"), span, durability)
    }

    pub(crate) fn append_event(
        &self,
        cap: &BundleWriteCap<'_>,
        event: &EventRecord,
    ) -> io::Result<()> {
        self.append_event_with_durability(cap, event, DurabilityPolicyV1::SyncAtCommit)
    }

    pub(crate) fn append_event_with_durability(
        &self,
        cap: &BundleWriteCap<'_>,
        event: &EventRecord,
        durability: DurabilityPolicyV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        validate_event_record(event).map_err(record_validation_error_to_io)?;
        append_ndjson_confined(&self.run_dir, Path::new("events.ndjson"), event, durability)
    }

    pub(crate) fn append_metric(
        &self,
        cap: &BundleWriteCap<'_>,
        metric: &MetricRecord,
    ) -> io::Result<()> {
        self.append_metric_with_durability(cap, metric, DurabilityPolicyV1::SyncAtCommit)
    }

    pub(crate) fn append_metric_with_durability(
        &self,
        cap: &BundleWriteCap<'_>,
        metric: &MetricRecord,
        durability: DurabilityPolicyV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        validate_metric_record(metric).map_err(record_validation_error_to_io)?;
        append_ndjson_confined(
            &self.run_dir,
            Path::new("metrics.ndjson"),
            metric,
            durability,
        )
    }

    /// Old v1 rows are still read, but only tests write them.
    #[cfg(test)]
    pub(crate) fn append_materialization(
        &self,
        cap: &BundleWriteCap<'_>,
        materialization: &MaterializationRecordV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        append_ndjson_confined(
            &self.run_dir,
            Path::new("datasets/materializations.ndjson"),
            materialization,
            DurabilityPolicyV1::SyncEachAppend,
        )
    }

    pub(crate) fn append_materialization_v2(
        &self,
        cap: &BundleWriteCap<'_>,
        materialization: &MaterializationRecordV2,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        append_ndjson_confined(
            &self.run_dir,
            Path::new("datasets/materializations.ndjson"),
            materialization,
            DurabilityPolicyV1::SyncEachAppend,
        )
    }

    pub(crate) fn append_registry_update(
        &self,
        cap: &BundleWriteCap<'_>,
        dataset: &DatasetEntryV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        append_ndjson_confined(
            &self.run_dir,
            Path::new("datasets/registry_updates.ndjson"),
            dataset,
            DurabilityPolicyV1::SyncEachAppend,
        )
    }

    /// Atomically replace `datasets/registry_updates.ndjson` with the current active entries
    /// (for example after `invalidate_node_outputs` removes stale outputs so crash-recovery or
    /// `load_report` replay cannot resurrect invalidated assets).
    pub(crate) fn rewrite_registry_updates(
        &self,
        cap: &BundleWriteCap<'_>,
        entries: &[DatasetEntryV1],
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        let mut buf = Vec::new();
        for entry in entries {
            let line = serde_json::to_vec(entry).map_err(io::Error::other)?;
            buf.extend_from_slice(&line);
            buf.push(b'\n');
        }
        atomic_write_confined(
            &self.run_dir,
            Path::new("datasets/registry_updates.ndjson"),
            &buf,
        )
    }

    pub(crate) fn append_lineage_edge_update(
        &self,
        cap: &BundleWriteCap<'_>,
        edge: &LineageEdgeV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        append_ndjson_confined(
            &self.run_dir,
            Path::new("datasets/lineage_edges.ndjson"),
            edge,
            DurabilityPolicyV1::SyncEachAppend,
        )
    }

    pub(crate) fn write_dataset_registry(
        &self,
        cap: &BundleWriteCap<'_>,
        registry: &DatasetRegistryV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        write_json_pretty_atomic_confined(
            &self.run_dir,
            Path::new("datasets/registry.json"),
            registry,
        )
    }

    pub(crate) fn write_dataset_lineage(
        &self,
        cap: &BundleWriteCap<'_>,
        lineage: &DatasetLineageV1,
    ) -> io::Result<()> {
        cap.verify_target(&self.run_dir)?;
        write_json_pretty_atomic_confined(
            &self.run_dir,
            Path::new("datasets/lineage.json"),
            lineage,
        )
    }

    /// Durability hook: flush and sync all required v1 files and `dp/ledger.ndjson` (if present),
    /// propagating any I/O failure (`ADR-0023` §2.2, `ST-05`).
    pub(crate) fn sync_required_v1(&self) -> io::Result<()> {
        validate_bundle_root(&self.run_dir)?;
        for rel in required_paths_v1() {
            let f = open_confined_sync_handle(&self.run_dir, Path::new(rel))?;
            f.sync_all()?;
        }
        let dp_ledger_rel = Path::new(DP_LEDGER_REL_PATH);
        if path_is_present_confined(&self.run_dir, dp_ledger_rel)? {
            let f = open_confined_sync_handle(&self.run_dir, dp_ledger_rel)?;
            f.sync_all()?;
            sync_parent_dir(&self.run_dir.join(dp_ledger_rel))?;
        }
        sync_parent_dir(&self.run_dir.join("run.json"))?;
        sync_parent_dir(&self.run_dir.join("datasets").join("registry.json"))?;
        Ok(())
    }

    /// Internal manifest writer for callers holding a verified [`BundleWriteCap`].
    pub(crate) fn finalize_manifest_unlocked(
        &self,
        cap: &BundleWriteCap<'_>,
        signer: Option<&KeyPair>,
    ) -> io::Result<ManifestV1> {
        let (manifest, _, _) = self.finalize_manifest_with_sha256_unlocked(cap, signer)?;
        Ok(manifest)
    }

    /// Internal manifest writer returning `(ManifestV1, raw_json_bytes, manifest_sha256_hex)`.
    pub(crate) fn finalize_manifest_with_sha256_unlocked(
        &self,
        cap: &BundleWriteCap<'_>,
        signer: Option<&KeyPair>,
    ) -> io::Result<(ManifestV1, Vec<u8>, String)> {
        cap.verify_target(&self.run_dir)?;
        validate_bundle_root(&self.run_dir)?;
        let canonical_root = self.run_dir.canonicalize()?;

        // Ensure baseline v1 required files exist and are non-symlinks before hashing.
        for p in required_paths_v1() {
            if !path_is_present_confined(&self.run_dir, Path::new(p))? {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("missing required bundle file: {p}"),
                ));
            }
        }
        self.sync_required_v1()?;

        let mut files = Vec::new();
        collect_files_recursive(&self.run_dir, &mut files)?;

        let mut collision_tracker = ManifestPathCollisionTracker::default();
        let mut seen_identities: BTreeMap<FileObjectIdentityV1, String> = BTreeMap::new();
        let mut entries = Vec::new();
        for file_path in files {
            let rel = rel_path_string(&file_path, &self.run_dir)?;
            // Only the exact lowercase bundle-root `manifest.json` is self-excluded; nested
            // `.../manifest.json` artifacts are hashed, and root aliases (`MANIFEST.JSON`,
            // `manifest.json.`, `manifeſt.json`) are rejected by `parse_validated_manifest_path`
            // (`M-06`, `H-01`, `REV-08`).
            if rel == MANIFEST_REL_PATH || is_unhashed_checkpoint_head_rel_path(&rel) {
                continue;
            }
            let validated = parse_validated_manifest_path(&rel)?;
            collision_tracker.insert(&validated)?;
            let rel_path_ref = Path::new(&rel);
            let policy = hard_link_policy_for_rel_path(rel_path_ref);
            let (digest, stats) = sha256_and_stats_confined(
                &self.run_dir,
                rel_path_ref,
                Some(&canonical_root),
                policy,
            )?;
            if let Some(prev) = seen_identities.insert(stats.identity, rel.clone()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "distinct bundle paths alias the same filesystem object: {rel} and {prev}"
                    ),
                ));
            }
            entries.push(ManifestEntryV1 {
                required: is_required_path_v1(&rel),
                path: rel,
                sha256: hex_lower(&digest),
                bytes: stats.len,
            });
        }
        entries.sort_by(|a, b| a.path.cmp(&b.path));

        let mut manifest = ManifestV1 {
            schema_version: SCHEMA_VERSION_V1,
            run_id: self.run_id,
            hash_algo: "sha256".to_string(),
            entries,
            signature: None,
        };

        if let Some(key_pair) = signer {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            let signed_unix_nanos = now.as_nanos().min(u64::MAX as u128) as u64;
            sign_manifest_v1(&mut manifest, key_pair, signed_unix_nanos)?;
        }

        let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(io::Error::other)?;
        // Validate before commit: never persist bytes the canonical reader would reject.
        parse_manifest_v1_bytes(&manifest_bytes)?;
        let manifest_sha256 = hex_lower(&Sha256::digest(&manifest_bytes));
        atomic_write_confined(&self.run_dir, Path::new(MANIFEST_REL_PATH), &manifest_bytes)?;
        Ok((manifest, manifest_bytes, manifest_sha256))
    }

    fn verify_manifest_header_and_policy(
        &self,
        manifest: &ManifestV1,
        policy: &TrustPolicy,
    ) -> io::Result<VerificationStatus> {
        if manifest.schema_version != SCHEMA_VERSION_V1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported manifest schema_version",
            ));
        }
        if manifest.run_id != self.run_id {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "manifest run_id mismatch",
            ));
        }
        if manifest.hash_algo != "sha256" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported hash algorithm",
            ));
        }

        let entries_hash = compute_manifest_entries_hash_v1(&manifest.entries)?;

        match policy {
            TrustPolicy::Strict {
                trusted_public_keys,
                expected_run_id,
                min_signed_unix_nanos,
            } => {
                if trusted_public_keys.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "TrustPolicy::Strict requires at least one trusted public key",
                    ));
                }
                if let Some(expected_id) = expected_run_id {
                    if *expected_id != manifest.run_id {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "manifest run_id {} does not match expected run_id {}",
                                manifest.run_id, expected_id
                            ),
                        ));
                    }
                }
                let (signer_pk, signed_unix_nanos) =
                    verify_manifest_signature_v1(manifest, &entries_hash)?;
                if !trusted_public_keys.iter().any(|k| k == &signer_pk) {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "manifest signer public key is not in trusted_public_keys",
                    ));
                }
                if let Some(min_ts) = min_signed_unix_nanos {
                    if signed_unix_nanos < *min_ts {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "manifest signed_unix_nanos {signed_unix_nanos} is older than minimum {min_ts}"
                            ),
                        ));
                    }
                }
                Ok(VerificationStatus::VerifiedStrict {
                    signer_public_key: signer_pk,
                    signed_unix_nanos,
                })
            }
            TrustPolicy::LegacyPermissive => {
                if manifest.signature.is_some() {
                    let _ = verify_manifest_signature_v1(manifest, &entries_hash)?;
                }
                Ok(VerificationStatus::UnverifiedLegacyPermissive)
            }
        }
    }

    /// Validate `manifest.json` and load all manifest-listed files in a single bounded pass
    /// (`ADR-0023` §3.1, `W10-02`).
    ///
    /// Eliminates TOCTOU path reopens and unlisted file consultation.
    pub fn verify_and_load(&self, policy: &TrustPolicy) -> io::Result<VerifiedBundleV1> {
        validate_bundle_root(&self.run_dir)?;
        let manifest_bytes = read_bytes_bounded_confined(
            &self.run_dir,
            Path::new(MANIFEST_REL_PATH),
            MAX_MANIFEST_BYTES,
        )?;
        let manifest = parse_manifest_v1_bytes(&manifest_bytes)?;
        let canonical_root = self.run_dir.canonicalize()?;
        let status = self.verify_manifest_header_and_policy(&manifest, policy)?;
        let seen_required_paths = validate_manifest_entries_paths_and_flags(&manifest)?;

        let mut loaded_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut total_bytes: u64 = 0;

        for entry in &manifest.entries {
            total_bytes = total_bytes.checked_add(entry.bytes).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "total bundle byte size overflow",
                )
            })?;
            if total_bytes > MAX_TOTAL_BUNDLE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "total bundle bytes {total_bytes} exceed maximum {MAX_TOTAL_BUNDLE_BYTES}"
                    ),
                ));
            }
        }

        let mut seen_identities: BTreeMap<FileObjectIdentityV1, String> = BTreeMap::new();
        for entry in &manifest.entries {
            let (file, stats, path) = open_bundle_entry_confined(
                &self.run_dir,
                &canonical_root,
                &entry.path,
                &format!("missing file listed in manifest: {}", entry.path),
            )?;
            if let Some(prev) = seen_identities.insert(stats.identity, entry.path.clone()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "distinct manifest paths alias the same filesystem object: {} and {prev}",
                        entry.path
                    ),
                ));
            }

            let (bytes, digest) = read_and_hash_bounded_from_file(
                file,
                stats.len,
                &path,
                entry.bytes,
                MAX_SINGLE_ARTIFACT_BYTES,
            )?;
            let actual = hex_lower(&digest);
            if actual != entry.sha256 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("sha256 mismatch for {}", entry.path),
                ));
            }
            loaded_files.insert(entry.path.clone(), bytes);
        }

        for required in required_paths_v1() {
            if !seen_required_paths.contains(*required) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("required manifest entry missing: {required}"),
                ));
            }
        }

        // Verify that the loaded `run.json` agrees with `manifest.run_id`.
        if let Some(run_json_bytes) = loaded_files.get("run.json") {
            let run_file: RunFileV1 = parse_json_slice(run_json_bytes)?;
            if run_file.run_id != manifest.run_id {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "run.json run_id does not match manifest run_id",
                ));
            }
        }

        Ok(VerifiedBundleV1 {
            run_dir: self.run_dir.clone(),
            run_id: self.run_id,
            manifest,
            manifest_bytes,
            status,
            files: loaded_files,
        })
    }

    /// Validate `manifest.json` against current on-disk bytes.
    pub fn validate_manifest(&self) -> io::Result<()> {
        self.verify_and_load(&TrustPolicy::LegacyPermissive)
            .map(|_| ())
    }

    /// Authenticate `checkpoints/committed_head.json`, verify its pinned manifest (active
    /// `manifest.json` or crash-consistent archived generation manifest matching `head.manifest_sha256`),
    /// verify all listed CAS dependencies for [`CoordinatorResumeStateV2`], and return the
    /// verified resume envelope (`ST-04`).
    pub fn verify_committed_head(
        &self,
        policy: &TrustPolicy,
    ) -> io::Result<(
        CommittedHeadV1,
        ManifestV1,
        VerificationStatus,
        CoordinatorResumeStateV2,
    )> {
        let head = read_committed_head_v1(&self.run_dir)?;
        if head.run_id != self.run_id {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "committed_head.json run_id {} does not match bundle run_id {}",
                    head.run_id, self.run_id
                ),
            ));
        }

        validate_bundle_root(&self.run_dir)?;
        let active_manifest = match read_bytes_bounded_confined(
            &self.run_dir,
            Path::new(MANIFEST_REL_PATH),
            MAX_MANIFEST_BYTES,
        ) {
            Ok(bytes) => {
                let sha = hex_lower(&Sha256::digest(&bytes));
                Some((bytes, sha))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        let active_manifest_sha = active_manifest.as_ref().map(|(_, sha)| sha.clone());
        let crash_recovery_manifest =
            active_manifest_sha.as_deref() != Some(head.manifest_sha256.as_str());
        let (manifest, status) = match active_manifest {
            Some((manifest_bytes, actual_sha)) if !crash_recovery_manifest => {
                if actual_sha != head.manifest_sha256 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "active manifest.json sha256 {} != committed_head.manifest_sha256 {}",
                            actual_sha, head.manifest_sha256
                        ),
                    ));
                }
                let active = parse_manifest_v1_bytes(&manifest_bytes)?;
                let status = self.verify_manifest_header_and_policy(&active, policy)?;
                validate_manifest_entries_well_formed(&active)?;
                (active, status)
            }
            _ => {
                // Crash-recovery path: a subsequent round may have updated manifest.json before
                // committed_head.json advanced; verify the generation's archived manifest matching
                // the pinned `head.manifest_sha256` hash and policy signature instead.
                let archive_rel = super::cas::committed_manifest_archive_rel_path(head.generation);
                let archive_bytes = read_bytes_bounded_confined(
                    &self.run_dir,
                    Path::new(&archive_rel),
                    MAX_MANIFEST_BYTES,
                )
                .map_err(|e| {
                    if e.kind() == io::ErrorKind::NotFound {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "active manifest.json sha256 ({:?}) != committed_head.manifest_sha256 ({}) and archived manifest {} is missing",
                                active_manifest_sha, head.manifest_sha256, archive_rel
                            ),
                        )
                    } else {
                        e
                    }
                })?;
                let archive_sha = hex_lower(&Sha256::digest(&archive_bytes));
                if archive_sha != head.manifest_sha256 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "archived manifest {} sha256 {} != committed_head.manifest_sha256 {}",
                            archive_rel, archive_sha, head.manifest_sha256
                        ),
                    ));
                }
                let archived = parse_manifest_v1_bytes(&archive_bytes)?;
                let status = self.verify_manifest_header_and_policy(&archived, policy)?;
                validate_manifest_entries_well_formed(&archived)?;
                (archived, status)
            }
        };
        self.verify_manifest_entries_for_committed_head(&manifest, crash_recovery_manifest)?;

        let (resume_v2, resume_digest) =
            get_verified_coordinator_resume_state_v2(&self.run_dir, &head.resume_state_cas_uri)?;
        if resume_v2.run_id != head.run_id
            || resume_v2.generation != head.generation
            || resume_v2.round_id != head.round_id
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CoordinatorResumeStateV2 metadata disagrees with committed_head.json",
            ));
        }
        let expected_next_round = head.round_id.checked_add(1).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "committed_head.json round_id overflows next_round_id",
            )
        })?;
        if resume_v2.next_round_id != expected_next_round {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "CoordinatorResumeStateV2 next_round_id {} != expected {}",
                    resume_v2.next_round_id, expected_next_round
                ),
            ));
        }

        // Every immutable CAS artifact referenced by the resume envelope MUST be authenticated in
        // the verified manifest (and physical blob SHA-256 verified before use).
        verify_cas_entry_in_manifest(&manifest, &resume_digest, None)?;
        verify_cas_entry_in_manifest(
            &manifest,
            &resume_v2.model_digest,
            Some(resume_v2.model_blob_bytes),
        )?;
        verify_cas_entry_in_manifest(
            &manifest,
            &resume_v2.historical_anchors_digest,
            Some(resume_v2.historical_anchors_bytes),
        )?;
        if let Some(opt_digest) = resume_v2.optimizer_state_digest.as_ref() {
            verify_cas_entry_in_manifest(&manifest, opt_digest, resume_v2.optimizer_state_bytes)?;
        }
        if let Some(cclip_digest) = resume_v2.cclip_center_digest.as_ref() {
            verify_cas_entry_in_manifest(&manifest, cclip_digest, resume_v2.cclip_center_bytes)?;
        }

        // Keep `COMMITTED_HEAD_REL_PATH` referenced cleanly for manifest consistency checks.
        let _ = COMMITTED_HEAD_REL_PATH;

        Ok((head, manifest, status, resume_v2))
    }

    /// Read an append-only `.ndjson` manifest entry from disk, verify its committed byte prefix
    /// `[..entry.bytes]` matches the SHA-256 recorded in `manifest`, and return
    /// `Ok(Some((committed_prefix_len, full_file_bytes)))` (or `Ok(None)` if absent from `manifest`).
    pub fn read_verified_ndjson_committed_prefix(
        &self,
        manifest: &ManifestV1,
        rel_path: &str,
    ) -> io::Result<Option<(usize, Vec<u8>)>> {
        validate_manifest_path(rel_path)?;
        let Some(entry) = manifest.entries.iter().find(|e| e.path == rel_path) else {
            return Ok(None);
        };
        validate_bundle_root(&self.run_dir)?;
        let canonical_root = self.run_dir.canonicalize()?;
        let (file, stats, file_path) = open_bundle_entry_confined(
            &self.run_dir,
            &canonical_root,
            &entry.path,
            &format!("manifest entry file missing: {}", entry.path),
        )?;
        read_and_verify_ndjson_prefix_from_file(file, stats.len, &file_path, entry).map(Some)
    }

    fn verify_manifest_entries_for_committed_head(
        &self,
        manifest: &ManifestV1,
        crash_recovery_manifest: bool,
    ) -> io::Result<()> {
        validate_bundle_root(&self.run_dir)?;
        let canonical_root = self.run_dir.canonicalize()?;
        let mut total_bytes: u64 = 0;
        let mut dataops_tail_grew = false;
        let mut seen_identities: BTreeMap<FileObjectIdentityV1, String> = BTreeMap::new();

        // Pass 1: Bound total bundle size and verify every append-only `.ndjson` committed byte
        // prefix `[..entry.bytes]` via confined handles BEFORE validating snapshots.
        for entry in &manifest.entries {
            total_bytes = total_bytes.checked_add(entry.bytes).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "total bundle byte size overflow",
                )
            })?;
            if total_bytes > MAX_TOTAL_BUNDLE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "total bundle bytes {total_bytes} exceed maximum {MAX_TOTAL_BUNDLE_BYTES}"
                    ),
                ));
            }

            if entry.path.ends_with(".ndjson") {
                let (file, stats, file_path) = open_bundle_entry_confined(
                    &self.run_dir,
                    &canonical_root,
                    &entry.path,
                    &format!("manifest entry file missing: {}", entry.path),
                )?;
                if let Some(prev) = seen_identities.insert(stats.identity, entry.path.clone()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "distinct manifest paths alias the same filesystem object: {} and {prev}",
                            entry.path
                        ),
                    ));
                }
                let (prefix_len, full_bytes) =
                    read_and_verify_ndjson_prefix_from_file(file, stats.len, &file_path, entry)?;
                let tail = &full_bytes[prefix_len..];
                if !tail.is_empty() && validate_dataops_ndjson_tail_records(&entry.path, tail)? {
                    dataops_tail_grew = true;
                }
            }
        }

        let allow_snapshot_drift = crash_recovery_manifest || dataops_tail_grew;
        let mut recovery_registry_sha: Option<String> = None;
        let mut recovery_lineage_sha: Option<String> = None;

        // Pass 2: Verify exact size + SHA-256 on every non-append file (`run.json`, `graph.json`,
        // `blobs/sha256/*`, `artifacts/*`, and DataOps snapshots unless crash recovery is active).
        for entry in &manifest.entries {
            if entry.path.ends_with(".ndjson") {
                continue;
            }
            let (file, stats, file_path) = open_bundle_entry_confined(
                &self.run_dir,
                &canonical_root,
                &entry.path,
                &format!("manifest entry file missing: {}", entry.path),
            )?;
            if let Some(prev) = seen_identities.insert(stats.identity, entry.path.clone()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "distinct manifest paths alias the same filesystem object: {} and {prev}",
                        entry.path
                    ),
                ));
            }
            if allow_snapshot_drift && is_crash_recovery_mutable_snapshot(&entry.path) {
                let bytes = read_bytes_bounded_from_file(
                    file,
                    stats.len,
                    &file_path,
                    MAX_SINGLE_ARTIFACT_BYTES,
                )?;
                match entry.path.as_str() {
                    "datasets/registry.json" => {
                        let reg: DatasetRegistryV1 = parse_json_slice(&bytes)?;
                        if reg.schema_version != swarm_torch_core::dataops::DATAOPS_SCHEMA_V1 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "unsupported schema_version in datasets/registry.json",
                            ));
                        }
                        recovery_registry_sha = Some(hex_lower(&Sha256::digest(&bytes)));
                    }
                    "datasets/lineage.json" => {
                        let lin: DatasetLineageV1 = parse_json_slice(&bytes)?;
                        if lin.schema_version != swarm_torch_core::dataops::DATAOPS_SCHEMA_V1 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "unsupported schema_version in datasets/lineage.json",
                            ));
                        }
                        recovery_lineage_sha = Some(hex_lower(&Sha256::digest(&bytes)));
                    }
                    _ => {}
                }
            } else {
                let (_bytes, actual_sha) = read_and_hash_bounded_from_file(
                    file,
                    stats.len,
                    &file_path,
                    entry.bytes,
                    MAX_SINGLE_ARTIFACT_BYTES,
                )?;
                let actual_hex = hex_lower(&actual_sha);
                if actual_hex != entry.sha256 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "sha256 mismatch for {}: expected {}, got {}",
                            entry.path, entry.sha256, actual_hex
                        ),
                    ));
                }
            }
        }

        if allow_snapshot_drift {
            let pair_rel = Path::new("datasets/snapshot_pair_commit.json");
            if path_is_present_confined(&self.run_dir, pair_rel)? {
                let marker_bytes = read_bytes_bounded_confined(
                    &self.run_dir,
                    pair_rel,
                    MAX_SINGLE_ARTIFACT_BYTES,
                )?;
                let marker: SnapshotPairCommitV1 = parse_json_slice(&marker_bytes)?;
                if marker.schema_version != SNAPSHOT_PAIR_SCHEMA_V1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unsupported schema_version in datasets/snapshot_pair_commit.json",
                    ));
                }
                if let Some(ref reg_sha) = recovery_registry_sha {
                    if &marker.registry_sha256 != reg_sha {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "datasets/snapshot_pair_commit.json registry_sha256 disagrees with datasets/registry.json",
                        ));
                    }
                }
                if let Some(ref lin_sha) = recovery_lineage_sha {
                    if &marker.lineage_sha256 != lin_sha {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "datasets/snapshot_pair_commit.json lineage_sha256 disagrees with datasets/lineage.json",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn is_crash_recovery_mutable_snapshot(path: &str) -> bool {
    matches!(
        path,
        "datasets/registry.json" | "datasets/lineage.json" | "datasets/snapshot_pair_commit.json"
    )
}

fn validate_manifest_entries_paths_and_flags(
    manifest: &ManifestV1,
) -> io::Result<BTreeSet<String>> {
    let mut collision_tracker = ManifestPathCollisionTracker::default();
    let mut seen_required = BTreeSet::new();
    for entry in &manifest.entries {
        let validated = parse_validated_manifest_path(&entry.path)?;
        collision_tracker.insert(&validated)?;
        let req = is_required_path_v1(&entry.path);
        if req && !entry.required {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "required path marked non-required in manifest: {}",
                    entry.path
                ),
            ));
        }
        if req {
            seen_required.insert(entry.path.clone());
        }
    }
    Ok(seen_required)
}

fn validate_manifest_entries_well_formed(manifest: &ManifestV1) -> io::Result<()> {
    let seen_required = validate_manifest_entries_paths_and_flags(manifest)?;
    for required in required_paths_v1() {
        if !seen_required.contains(*required) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("required manifest entry missing: {required}"),
            ));
        }
    }
    Ok(())
}

fn verify_cas_entry_in_manifest(
    manifest: &ManifestV1,
    digest: &CheckpointContentDigestV1,
    expected_bytes: Option<u64>,
) -> io::Result<()> {
    let rel_path = digest.rel_blob_path();
    let expected_hex = digest.to_hex();
    let entry = manifest
        .entries
        .iter()
        .find(|e| e.path == rel_path)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("CAS object {rel_path} is not authenticated by manifest"),
            )
        })?;
    if entry.sha256 != expected_hex {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "manifest entry digest {} does not match expected CAS digest {}",
                entry.sha256, expected_hex
            ),
        ));
    }
    if let Some(exp_len) = expected_bytes {
        if entry.bytes != exp_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "manifest entry byte length {} for {} does not match expected {}",
                    entry.bytes, rel_path, exp_len
                ),
            ));
        }
    }
    Ok(())
}

pub(crate) fn required_paths_v1() -> &'static [&'static str] {
    &[
        "run.json",
        "graph.json",
        "spans.ndjson",
        "events.ndjson",
        "metrics.ndjson",
        "datasets/registry.json",
        "datasets/lineage.json",
        "datasets/materializations.ndjson",
        "datasets/registry_updates.ndjson",
        "datasets/lineage_edges.ndjson",
    ]
}

fn is_required_path_v1(p: &str) -> bool {
    required_paths_v1().contains(&p)
}

const MAX_MANIFEST_PATH_LEN: usize = 1024;

/// Return `true` if `segment` names a Windows reserved DOS device (case-insensitive, with or
/// without any `.ext`, per Microsoft Learn "Naming Files, Paths, and Namespaces") (`H-01`, `REV-08`).
fn is_windows_reserved_device_name(segment: &str) -> bool {
    let stem = segment.split('.').next().unwrap_or(segment);
    let upper = stem.to_ascii_uppercase();
    if matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return true;
    }
    if let Some(rest) = upper
        .strip_prefix("COM")
        .or_else(|| upper.strip_prefix("LPT"))
    {
        if rest.len() == 1 && rest.as_bytes()[0].is_ascii_digit() {
            return true;
        }
    }
    false
}

/// Unified validated representation of a strict portable ASCII physical manifest path (`REV-08`,
/// Amendment G `A3`, closing `R2-NB-1`).
///
/// ABNF:
/// `portable-path = segment ( "/" segment )*`
/// `segment       = 1*255(ALPHA / DIGIT / "." / "_" / "-")`
///
/// Manifest validation, collision tracking, reserved-namespace classification, and bundle
/// enumeration all operate over this single validated segment representation so root-alias checks
/// and collision tracking can never diverge.
struct ValidatedManifestPath<'a> {
    raw: &'a str,
    segments: Vec<&'a str>,
    folded_segments: Vec<String>,
}

fn parse_validated_manifest_path(path: &str) -> io::Result<ValidatedManifestPath<'_>> {
    if path.is_empty() || path.len() > MAX_MANIFEST_PATH_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest path length invalid: {} bytes", path.len()),
        ));
    }

    if path.bytes().any(|b| b == b'\0' || b < 0x20 || b == 0x7F) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest path contains forbidden control byte: {path}"),
        ));
    }

    let bytes = path.as_bytes();
    let has_drive_prefix = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let parsed = Path::new(path);
    if parsed.is_absolute() || path.starts_with('/') || path.starts_with('\\') || has_drive_prefix {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest path must be relative: {path}"),
        ));
    }

    if path.ends_with('/') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest path contains empty or trailing separator: {path}"),
        ));
    }

    // Strict portable ASCII grammar (`REV-08` / Amendment G `A3`):
    // Rejects all non-ASCII (NFC/NFD/Unicode folding ambiguities such as `manifeſt.json`
    // `U+017F`, `café`, `Å`, Greek sigma), spaces, `\`, `:`, `~`, and Windows forbidden
    // characters identically on Linux, macOS APFS, and Windows NTFS.
    for &b in bytes {
        if b != b'/' && !is_portable_ascii_segment_byte(b) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("manifest path contains character outside portable ASCII grammar: {path}"),
            ));
        }
    }

    let mut segments = Vec::new();
    let mut folded_segments = Vec::new();
    for segment in path.split('/') {
        if segment.is_empty() || segment.len() > MAX_MANIFEST_SEGMENT_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "manifest path segment length invalid ({} bytes): {path}",
                    segment.len()
                ),
            ));
        }
        if segment == ".." {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("manifest path must not contain '..': {path}"),
            ));
        }
        if segment == "." {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("manifest path must not contain '.': {path}"),
            ));
        }
        if segment.ends_with('.') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("manifest path segment has forbidden trailing dot: {path}"),
            ));
        }
        if is_windows_reserved_device_name(segment) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("manifest path contains reserved Windows device name: {path}"),
            ));
        }
        segments.push(segment);
        folded_segments.push(segment.to_ascii_lowercase());
    }

    // Unified reserved-namespace rejection over the shared folded segment representation:
    // 1. Bundle-root `manifest.json` (and case-folded/prefix aliases like `MANIFEST.JSON` or
    //    `MANIFEST.JSON/child.txt`); nested `sub/manifest.json` remains an ordinary hashed entry.
    if folded_segments[0] == MANIFEST_REL_PATH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "manifest entry must not list the bundle-root manifest.json",
        ));
    }
    // 2. Bundle-root `.bundle.lock` (and case-folded/prefix aliases); nested `sub/.bundle.lock`
    //    is treated as an ordinary hashed file.
    if folded_segments[0] == BUNDLE_LOCK_FILE_NAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "manifest entry must not list the reserved bundle-root .bundle.lock",
        ));
    }
    // 3. Reserved transient `.staging.<stem>.tmp` files (and prefix children) inside authorized
    //    SwarmTorch writable directories (`REV-06`, `REV-08`, `F4-C`).
    for depth in 1..=folded_segments.len() {
        if is_reserved_staging_folded_segments(&folded_segments[..depth]) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("manifest entry must not list reserved staging path: {path}"),
            ));
        }
    }

    let mut has_normal_component = false;
    for component in parsed.components() {
        match component {
            Component::Normal(_) => has_normal_component = true,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("manifest path contains non-normal component: {path}"),
                ));
            }
        }
    }
    if !has_normal_component {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest path is invalid: {path}"),
        ));
    }

    Ok(ValidatedManifestPath {
        raw: path,
        segments,
        folded_segments,
    })
}

/// Cross-platform collision tracker rejecting exact duplicates, case-folded path duplicates
/// (`Foo` vs `foo`, `sub/A.json` vs `sub/a.json`), conflicting directory casing (`Sub/a.json` vs
/// `sub/b.json`), and file-vs-directory prefix collisions (`foo` vs `foo/bar.json`) identically
/// across Unix and Windows using the shared [`ValidatedManifestPath`] representation (`H-01`,
/// `REV-08`).
#[derive(Default)]
struct ManifestPathCollisionTracker {
    exact_files: BTreeSet<String>,
    folded_files: BTreeMap<String, String>,
    folded_dirs: BTreeMap<String, String>,
}

impl ManifestPathCollisionTracker {
    fn insert(&mut self, validated: &ValidatedManifestPath<'_>) -> io::Result<()> {
        let path = validated.raw;
        if !self.exact_files.insert(path.to_string()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("duplicate manifest path entry: {path}"),
            ));
        }
        let segments = &validated.segments;
        let folded_segments = &validated.folded_segments;
        let folded = folded_segments.join("/");
        if let Some(prev) = self.folded_files.get(&folded) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("case-folded duplicate manifest path entry: {path} collides with {prev}"),
            ));
        }
        if let Some(prev_dir) = self.folded_dirs.get(&folded) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "manifest file path collides with directory prefix: {path} collides with {prev_dir}"
                ),
            ));
        }

        let mut dir_exact = String::new();
        let mut dir_folded = String::new();
        for (seg, folded_seg) in segments
            .iter()
            .zip(folded_segments.iter())
            .take(segments.len().saturating_sub(1))
        {
            if !dir_exact.is_empty() {
                dir_exact.push('/');
                dir_folded.push('/');
            }
            dir_exact.push_str(seg);
            dir_folded.push_str(folded_seg);
            if let Some(prev_file) = self.folded_files.get(&dir_folded) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "manifest directory prefix collides with file entry: {path} collides with {prev_file}"
                    ),
                ));
            }
            match self.folded_dirs.get(&dir_folded) {
                Some(existing_exact) if existing_exact != &dir_exact => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "case-folded directory collision in manifest: {dir_exact} collides with {existing_exact}"
                        ),
                    ));
                }
                Some(_) => {}
                None => {
                    self.folded_dirs
                        .insert(dir_folded.clone(), dir_exact.clone());
                }
            }
        }

        self.folded_files.insert(folded, path.to_string());
        Ok(())
    }
}

pub(crate) fn validate_manifest_path(path: &str) -> io::Result<()> {
    parse_validated_manifest_path(path).map(|_| ())
}

/// Fail with `InvalidInput` if `path` is inside a run folder (`REPORT-OVERWRITE`).
///
/// Looks at what the folders above `path` contain, not at how they are spelled, so links, `..`, short
/// names and letter case make no difference. A run folder has a `.bundle.lock` or, if it was copied
/// without one, a valid `run.json`.
pub(crate) fn reject_path_inside_run_folder(path: &Path) -> io::Result<()> {
    let full = std::path::absolute(path)?;
    let mut above = full.ancestors().skip(1);
    // Folders that do not exist yet hold nothing: start at the nearest one that does.
    let real = loop {
        let Some(folder) = above.next() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("no folder to write {} into", path.display()),
            ));
        };
        match folder.canonicalize() {
            Ok(real) => break real,
            // `missing/..` would lead somewhere this loop never looks at.
            Err(e) if e.kind() == io::ErrorKind::NotFound && folder.file_name().is_some() => {}
            Err(e) => return Err(e),
        }
    };
    for folder in real.ancestors() {
        if path_is_present_no_symlink(&folder.join(BUNDLE_LOCK_FILE_NAME))?
            || RunArtifactBundle::open(folder).is_ok()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "refusing to write {}: it is inside the run folder {}",
                    path.display(),
                    folder.display()
                ),
            ));
        }
    }
    Ok(())
}

/// Open a manifest entry at `run_dir/rel` in a single confined non-following handle (`H-01`,
/// `REV-03`), enforcing the role-specific [`HardLinkPolicy`] and returning [`OpenedFileStats`]
/// without ever dereferencing rejected symlinks / Windows reparse points.
fn open_bundle_entry_confined(
    run_dir: &Path,
    canonical_root: &Path,
    rel: &str,
    missing_msg: &str,
) -> io::Result<(fs::File, OpenedFileStats, PathBuf)> {
    let rel_path = Path::new(rel);
    let policy = hard_link_policy_for_rel_path(rel_path);
    match open_confined_regular_read_with_stats(run_dir, rel_path, Some(canonical_root), policy) {
        Ok(opened) => Ok(opened),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Err(io::Error::new(
            io::ErrorKind::NotFound,
            missing_msg.to_string(),
        )),
        Err(e) => {
            if e.kind() == io::ErrorKind::InvalidData
                && has_symlink_or_reparse_along(run_dir, rel_path)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("refusing symlink or reparse point (escapes bundle root): {rel}"),
                ));
            }
            Err(e)
        }
    }
}

fn read_and_verify_ndjson_prefix_from_file(
    file: fs::File,
    meta_len: u64,
    file_path: &Path,
    entry: &ManifestEntryV1,
) -> io::Result<(usize, Vec<u8>)> {
    let bytes = read_bytes_bounded_from_file(file, meta_len, file_path, MAX_SINGLE_ARTIFACT_BYTES)?;
    let prefix_len = usize::try_from(entry.bytes).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest entry byte length overflow for {}", entry.path),
        )
    })?;
    if bytes.len() < prefix_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "append-only manifest entry {} was truncated below committed length ({} < {})",
                entry.path,
                bytes.len(),
                prefix_len
            ),
        ));
    }
    let prefix_sha = hex_lower(&Sha256::digest(&bytes[..prefix_len]));
    if prefix_sha != entry.sha256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "sha256 mismatch for committed prefix of {}: expected {}, got {}",
                entry.path, entry.sha256, prefix_sha
            ),
        ));
    }
    Ok((prefix_len, bytes))
}

fn validate_dataops_ndjson_tail_records(rel_path: &str, tail: &[u8]) -> io::Result<bool> {
    match rel_path {
        "datasets/materializations.ndjson" => {
            let rows: Vec<MaterializationRecordCompat> =
                parse_ndjson_slice_bounded(tail, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?;
            Ok(!rows.is_empty())
        }
        "datasets/registry_updates.ndjson" => {
            let rows: Vec<DatasetEntryV1> =
                parse_ndjson_slice_bounded(tail, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?;
            Ok(!rows.is_empty())
        }
        "datasets/lineage_edges.ndjson" => {
            let rows: Vec<LineageEdgeV1> =
                parse_ndjson_slice_bounded(tail, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?;
            Ok(!rows.is_empty())
        }
        _ => Ok(false),
    }
}
