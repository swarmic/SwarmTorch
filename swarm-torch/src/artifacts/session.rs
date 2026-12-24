use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;
use std::sync::Arc;

use sha2::{Digest, Sha256};
use swarm_torch_core::crypto::KeyPair;
use swarm_torch_core::dataops::{
    cache_hit_from_decision, cache_key_v0, dataset_entry_v1, dataset_fingerprint_v0,
    derived_source_fingerprint_v0, no_schema_hash_v0, predict_output_fingerprints, recipe_hash_v0,
    sanitize_source_descriptor_v0, schema_hash_v0, AuthModeMarker, CacheDecisionV0,
    DatasetEntryError, DatasetEntryV1, DatasetLineageV1, DatasetRegistryV1, LineageEdgeV1,
    MaterializationRecordCompat, MaterializationRecordV2, MaterializationStatusV0, OutputSpecCore,
    PredictedOutput, SchemaDescriptorV0, SourceDescriptorV0, TransformAuditV0, TrustClass,
    UnsafeReasonV0, DATAOPS_SCHEMA_V1, MATERIALIZATION_SCHEMA_V2,
};
use swarm_torch_core::execution::AssetInstanceV1;
use swarm_torch_core::observe::RunId;
use swarm_torch_core::run_graph::{
    node_def_hash_v1, node_id_from_key, CachePolicyV0, ExecutionTrust, NodeV1,
};

use super::bundle::ManifestV1;
use super::cas::{
    parse_cas_uri_digest, read_verified_round_resume_state, verify_cas_uri_exists,
    RoundResumeStateV1,
};
use super::io::{
    decode_hex_exact, hex_lower, parse_json_slice, parse_ndjson_slice_bounded,
    path_is_present_confined, read_bytes_bounded_confined, sha256_and_len_confined,
    write_json_pretty_atomic_confined, MAX_NDJSON_LINES, MAX_NDJSON_LINE_BYTES,
    MAX_SINGLE_ARTIFACT_BYTES,
};
use super::lock::{BundleLockGuard, LockAcquisitionPolicy};
use super::{ArtifactWriteProfile, RunArtifactBundle, RunArtifactSink, SnapshotProfile};

/// Error type for `DataOpsSession::predict()`.
///
/// Returned when prediction cannot proceed due to missing/invalid inputs.
/// Both variants include the asset_key for auditability.
#[derive(Debug)]
pub enum PredictError {
    /// An input asset_key declared by the node is not in the registry.
    MissingInput(String),
    /// An input's fingerprint in the registry is not valid hex.
    InvalidFingerprint(String),
    /// Prediction output list violated node output contract.
    OutputContract(String),
}

/// Output specification for `materialize_node_outputs`.
#[derive(Debug, Clone)]
pub struct OutputSpec {
    pub asset_key: String,
    pub schema: Option<SchemaDescriptorV0>,
    pub rows: Option<u64>,
    pub bytes: Option<u64>,
}

/// Receipt returned when a [`DataOpsSession`] is durably committed and sealed (`ADR-0023` §2.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionCommitReceiptV1 {
    pub run_id: RunId,
    pub sealed_generation: u64,
    pub manifest: ManifestV1,
}

pub(crate) const SNAPSHOT_PAIR_SCHEMA_V1: u32 = 1;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct SnapshotPairCommitV1 {
    pub(crate) schema_version: u32,
    pub(crate) pair_seq: u64,
    pub(crate) registry_sha256: String,
    pub(crate) lineage_sha256: String,
}

/// Staged `registry.json` + `lineage.json` snapshot pair and its `snapshot_pair_commit.json`
/// marker, written only inside a sink unit that already holds the bundle lock (`H-03`).
struct SnapshotPairWrite {
    registry: DatasetRegistryV1,
    lineage: DatasetLineageV1,
    pair_seq: u64,
}

impl SnapshotPairWrite {
    fn write(
        &self,
        bundle: &RunArtifactBundle,
        cap: &super::lock::BundleWriteCap<'_>,
    ) -> io::Result<()> {
        cap.verify_target(bundle.run_dir())?;
        bundle.write_dataset_registry(cap, &self.registry)?;
        bundle.write_dataset_lineage(cap, &self.lineage)?;
        let run_dir = bundle.run_dir();
        let (reg_sha, _) =
            sha256_and_len_confined(run_dir, Path::new("datasets/registry.json"), None)?;
        let (lin_sha, _) =
            sha256_and_len_confined(run_dir, Path::new("datasets/lineage.json"), None)?;
        let marker = SnapshotPairCommitV1 {
            schema_version: SNAPSHOT_PAIR_SCHEMA_V1,
            pair_seq: self.pair_seq,
            registry_sha256: hex_lower(&reg_sha),
            lineage_sha256: hex_lower(&lin_sha),
        };
        write_json_pretty_atomic_confined(
            run_dir,
            Path::new("datasets/snapshot_pair_commit.json"),
            &marker,
        )
    }
}

/// Test-only probe run inside [`DataOpsSession::create`] between bundle creation and sink
/// construction, to prove the creation lock is still held there (`H-03`).
#[cfg(test)]
pub(crate) mod create_handoff_probe {
    use std::cell::Cell;
    use std::path::Path;

    thread_local! {
        static PROBE: Cell<Option<fn(&Path)>> = const { Cell::new(None) };
    }

    /// Install `probe` for the next [`super::DataOpsSession::create`] on this thread.
    pub(crate) fn install(probe: fn(&Path)) {
        PROBE.with(|p| p.set(Some(probe)));
    }

    pub(super) fn run(run_dir: &Path) {
        if let Some(probe) = PROBE.with(|p| p.take()) {
            probe(run_dir);
        }
    }
}

/// DataOps session: manages registry/lineage with trust propagation, cross-process lock
/// coordination, physical CAS verification, and crash-safe persistence (`ADR-0023` §2).
#[derive(Debug)]
pub struct DataOpsSession {
    sink: Arc<RunArtifactSink>,
    /// asset_key -> DatasetEntryV1 (uniqueness enforced)
    registry: BTreeMap<String, DatasetEntryV1>,
    /// (input_fp, output_fp, node_id_str) -> LineageEdgeV1 (dedupe key)
    lineage: BTreeMap<(String, String, String), LineageEdgeV1>,
    /// Monotonic materialization record sequence number.
    next_record_seq: u64,
    /// Snapshot persistence profile for registry/lineage snapshots.
    snapshot_profile: SnapshotProfile,
    /// Monotonic snapshot pair commit marker sequence.
    next_snapshot_pair_seq: u64,
    /// Monotonic DataOps mutation counter used for streaming compaction cadence.
    dataops_write_count: u64,
    /// Transform audits to attach to the next materialization record(s).
    pending_transform_audits: Vec<TransformAuditV0>,
    /// Latest recorded physical `(rows, bytes)` keyed by `(asset_key, fingerprint_v0)`.
    cached_output_metrics: BTreeMap<(String, String), (Option<u64>, Option<u64>)>,
    /// Latest recorded canonical `cache_key_v0` (binds `execution_profile`) keyed by `(asset_key, fingerprint_v0)`.
    cached_cache_keys: BTreeMap<(String, String), String>,
}

impl DataOpsSession {
    /// Create a new session wrapping an artifact sink.
    pub fn new(sink: Arc<RunArtifactSink>) -> Self {
        let profile = sink.profile().snapshot_profile;
        Self::with_profile(sink, profile)
    }

    /// Create a new session with an explicit snapshot profile.
    pub fn with_profile(sink: Arc<RunArtifactSink>, snapshot_profile: SnapshotProfile) -> Self {
        Self {
            sink,
            registry: BTreeMap::new(),
            lineage: BTreeMap::new(),
            next_record_seq: 1,
            snapshot_profile,
            next_snapshot_pair_seq: 1,
            dataops_write_count: 0,
            pending_transform_audits: Vec::new(),
            cached_output_metrics: BTreeMap::new(),
            cached_cache_keys: BTreeMap::new(),
        }
    }

    /// Create a new run bundle on disk, acquire an exclusive `.bundle.lock`, and return
    /// an active [`DataOpsSession`] (`ADR-0023` §2.1, `W10-01`).
    ///
    /// The lock taken (per `lock_policy`) before the first baseline file is written is handed to
    /// the session's sink without being released, so no second writer can acquire it between
    /// bundle creation and session ownership (`H-03`).
    pub fn create(
        base_dir: impl AsRef<Path>,
        run_id: RunId,
        profile: ArtifactWriteProfile,
        lock_policy: LockAcquisitionPolicy,
    ) -> io::Result<Self> {
        let (bundle, lock_guard) = RunArtifactBundle::create_locked(base_dir, run_id, lock_policy)?;
        #[cfg(test)]
        create_handoff_probe::run(bundle.run_dir());
        let snapshot_profile = profile.snapshot_profile;
        let sink = Arc::new(RunArtifactSink::with_profile_and_lock(
            bundle, profile, lock_guard,
        )?);
        Ok(Self::with_profile(sink, snapshot_profile))
    }

    /// Open an existing run bundle directory, acquire an exclusive `.bundle.lock`, and
    /// replay persisted registry, lineage, and materialization state (`ADR-0023` §2.1, `W10-01`).
    pub fn open(
        run_dir: impl AsRef<Path>,
        profile: ArtifactWriteProfile,
        lock_policy: LockAcquisitionPolicy,
    ) -> io::Result<Self> {
        let run_dir = run_dir.as_ref();
        let lock_guard = BundleLockGuard::acquire(run_dir, lock_policy).map_err(io::Error::from)?;
        let bundle = RunArtifactBundle::open(run_dir)?;
        let snapshot_profile = profile.snapshot_profile;

        let reg_snap_bytes = read_bytes_bounded_confined(
            run_dir,
            Path::new("datasets/registry.json"),
            MAX_SINGLE_ARTIFACT_BYTES,
        )?;
        let reg_snap: DatasetRegistryV1 = parse_json_slice(&reg_snap_bytes)?;

        let reg_updates_rel = Path::new("datasets/registry_updates.ndjson");
        let reg_updates: Vec<DatasetEntryV1> =
            if path_is_present_confined(run_dir, reg_updates_rel)? {
                let bytes = read_bytes_bounded_confined(
                    run_dir,
                    reg_updates_rel,
                    MAX_SINGLE_ARTIFACT_BYTES,
                )?;
                parse_ndjson_slice_bounded(&bytes, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?
            } else {
                Vec::new()
            };

        let mut registry = BTreeMap::new();
        for entry in reg_snap.datasets {
            registry.insert(entry.asset_key.clone(), entry);
        }
        for entry in reg_updates {
            registry.insert(entry.asset_key.clone(), entry);
        }

        let lin_snap_bytes = read_bytes_bounded_confined(
            run_dir,
            Path::new("datasets/lineage.json"),
            MAX_SINGLE_ARTIFACT_BYTES,
        )?;
        let lin_snap: DatasetLineageV1 = parse_json_slice(&lin_snap_bytes)?;

        let lin_updates_rel = Path::new("datasets/lineage_edges.ndjson");
        let lin_updates: Vec<LineageEdgeV1> = if path_is_present_confined(run_dir, lin_updates_rel)?
        {
            let bytes =
                read_bytes_bounded_confined(run_dir, lin_updates_rel, MAX_SINGLE_ARTIFACT_BYTES)?;
            parse_ndjson_slice_bounded(&bytes, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?
        } else {
            Vec::new()
        };

        let mut lineage = BTreeMap::new();
        for edge in lin_snap.edges.into_iter().chain(lin_updates) {
            let key = (
                edge.input_fingerprint_v0.clone(),
                edge.output_fingerprint_v0.clone(),
                edge.node_id.to_string(),
            );
            lineage.insert(key, edge);
        }

        let mat_rel = Path::new("datasets/materializations.ndjson");
        let mut max_seq = 0u64;
        let mut cached_output_metrics = BTreeMap::new();
        let mut cached_cache_keys = BTreeMap::new();
        if path_is_present_confined(run_dir, mat_rel)? {
            let bytes = read_bytes_bounded_confined(run_dir, mat_rel, MAX_SINGLE_ARTIFACT_BYTES)?;
            let rows: Vec<MaterializationRecordCompat> =
                parse_ndjson_slice_bounded(&bytes, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?;
            for (idx, row) in rows.into_iter().enumerate() {
                let v2 = row.into_v2();
                if v2.status == MaterializationStatusV0::Ok {
                    if v2.rows.is_some() || v2.bytes.is_some() {
                        cached_output_metrics.insert(
                            (v2.asset_key.clone(), v2.fingerprint_v0.clone()),
                            (v2.rows, v2.bytes),
                        );
                    }
                    if let Some(ref key) = v2.cache_key_v0 {
                        cached_cache_keys.insert(
                            (v2.asset_key.clone(), v2.fingerprint_v0.clone()),
                            key.clone(),
                        );
                    }
                } else {
                    cached_output_metrics.retain(|(asset, _), _| asset != &v2.asset_key);
                    cached_cache_keys.retain(|(asset, _), _| asset != &v2.asset_key);
                }
                let seq = if v2.record_seq == 0 {
                    (idx as u64) + 1
                } else {
                    v2.record_seq
                };
                max_seq = max_seq.max(seq);
            }
        }

        let pair_marker_rel = Path::new("datasets/snapshot_pair_commit.json");
        let next_snapshot_pair_seq = if path_is_present_confined(run_dir, pair_marker_rel)? {
            let bytes =
                read_bytes_bounded_confined(run_dir, pair_marker_rel, MAX_SINGLE_ARTIFACT_BYTES)?;
            let marker: SnapshotPairCommitV1 = parse_json_slice(&bytes)?;
            marker.pair_seq.checked_add(1).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "snapshot_pair_commit pair_seq overflow",
                )
            })?
        } else {
            1
        };

        let sink = Arc::new(RunArtifactSink::with_profile_and_lock(
            bundle, profile, lock_guard,
        )?);
        let next_record_seq = max_seq.checked_add(1).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "materializations record_seq overflow",
            )
        })?;
        Ok(Self {
            sink,
            registry,
            lineage,
            next_record_seq,
            snapshot_profile,
            next_snapshot_pair_seq,
            dataops_write_count: 0,
            pending_transform_audits: Vec::new(),
            cached_output_metrics,
            cached_cache_keys,
        })
    }

    /// Open an existing run bundle and load its verified [`RoundResumeStateV1`] if present
    /// (`ADR-0023` §2.2, `W10-01`).
    pub fn resume(
        run_dir: impl AsRef<Path>,
        profile: ArtifactWriteProfile,
        lock_policy: LockAcquisitionPolicy,
    ) -> io::Result<(Self, Option<RoundResumeStateV1>)> {
        let run_dir_ref = run_dir.as_ref();
        let session = Self::open(run_dir_ref, profile, lock_policy)?;
        let resume_state = read_verified_round_resume_state(run_dir_ref)?;
        Ok((session, resume_state))
    }

    /// Flush snapshots, sync required v1 files, finalize (and optionally sign) `manifest.json`,
    /// seal the underlying [`RunArtifactSink`] against late writes from cloned `Arc` handles,
    /// and release `.bundle.lock` (`ADR-0023` §2.1, `W10-01`).
    ///
    /// Every check (sink generation overflow, snapshot-pair sequence overflow, and the `H-03`
    /// refusal of an unsigned close over a signed active or `committed_head.json`-pinned
    /// manifest) runs before the final snapshot flush writes anything.
    pub fn commit_and_close(self, signer: Option<&KeyPair>) -> io::Result<SessionCommitReceiptV1> {
        let (pair, _) = self.pending_snapshot_pair()?;
        let (sealed_generation, manifest) = self
            .sink
            .seal_and_finalize_after(signer, |bundle, cap| pair.write(bundle, cap))?;
        Ok(SessionCommitReceiptV1 {
            run_id: self.sink.bundle().run_id(),
            sealed_generation,
            manifest,
        })
    }

    /// Record an applied update transform for the next materialization emission.
    ///
    /// These audits are attached to the next `materialize_node_outputs` call and then cleared.
    pub fn record_transform_applied(&mut self, audit: &TransformAuditV0) {
        self.pending_transform_audits.push(audit.clone());
    }

    pub(crate) fn pending_transform_audit_len(&self) -> usize {
        self.pending_transform_audits.len()
    }

    pub(crate) fn truncate_pending_transform_audits(&mut self, len: usize) {
        self.pending_transform_audits.truncate(len);
    }

    /// Look up fingerprint (64-char hex) for an asset_key.
    pub fn fingerprint(&self, asset_key: &str) -> Option<&str> {
        self.registry
            .get(asset_key)
            .map(|e| e.fingerprint_v0.as_str())
    }

    /// Look up fingerprint bytes for an asset_key.
    pub fn fingerprint_bytes(&self, asset_key: &str) -> Option<[u8; 32]> {
        self.registry
            .get(asset_key)
            .and_then(|e| decode_hex_exact::<32>(&e.fingerprint_v0).ok())
    }

    /// Validate/sanitize a CAS `SourceDescriptorV0` and verify the backing blob exists on disk.
    fn build_verified_cas_source_descriptor(
        run_dir: &Path,
        cas_uri: &str,
        content_type: &str,
    ) -> io::Result<SourceDescriptorV0> {
        let sanitized = sanitize_source_descriptor_v0(&SourceDescriptorV0 {
            uri: cas_uri.to_string(),
            content_type: content_type.to_string(),
            auth_mode: AuthModeMarker::None,
            etag_or_version: None,
        })
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        verify_cas_uri_exists(run_dir, &sanitized.uri, None)?;
        Ok(sanitized)
    }

    /// Attach a verified physical CAS URI (`cas://sha256/<64_hex>`) to an already-materialized
    /// asset in the registry so downstream consumers and `verify_cache_hit` can verify its
    /// content-addressed backing blob (`ADR-0023` §2.2–2.3).
    pub fn bind_output_cas_uri(
        &mut self,
        asset_key: &str,
        cas_uri: &str,
        content_type: &str,
    ) -> io::Result<()> {
        let sanitized = Self::build_verified_cas_source_descriptor(
            self.sink.bundle().run_dir(),
            cas_uri,
            content_type,
        )?;
        let entry = self.registry.get(asset_key).cloned().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("cannot bind CAS URI to unknown asset {asset_key}"),
            )
        })?;
        let mut updated = entry;
        updated.source = Some(sanitized);
        let (next_dataops_write_count, will_flush, next_pair_seq) =
            self.check_dataops_counters(false)?;
        let maybe_pair = if will_flush {
            let datasets = self
                .registry
                .iter()
                .map(|(k, v)| {
                    if k == asset_key {
                        updated.clone()
                    } else {
                        v.clone()
                    }
                })
                .collect();
            Some(self.build_snapshot_pair(datasets, self.lineage.values().cloned().collect()))
        } else {
            None
        };
        let (total_write_ops, force_unsigned_manifest) = self.batch_write_plan(1, will_flush)?;
        self.sink
            .mutate_batch(total_write_ops, force_unsigned_manifest, |bundle, cap| {
                bundle.append_registry_update(cap, &updated)?;
                if let Some(ref pair) = maybe_pair {
                    pair.write(bundle, cap)?;
                }
                Ok(())
            })?;
        self.registry.insert(asset_key.to_string(), updated);
        self.dataops_write_count = next_dataops_write_count;
        if let Some(seq) = next_pair_seq {
            self.next_snapshot_pair_seq = seq;
        }
        Ok(())
    }

    /// Register a source dataset (no upstream; uses ingest_node for recipe_hash).
    pub fn register_source(
        &mut self,
        asset_key: &str,
        trust: TrustClass,
        source: SourceDescriptorV0,
        schema: Option<SchemaDescriptorV0>,
        ingest_node: &NodeV1,
    ) -> io::Result<()> {
        // recipe_hash for source = hash(ingest_node_def, [])
        let recipe = recipe_hash_v0(ingest_node, &[])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;

        let entry =
            dataset_entry_v1(asset_key, trust, Some(source), schema, recipe).map_err(|e| {
                let kind = match e {
                    DatasetEntryError::Source(_) => io::ErrorKind::InvalidInput,
                    DatasetEntryError::Encoding(_) => io::ErrorKind::InvalidData,
                };
                io::Error::new(kind, e.to_string())
            })?;

        let (next_dataops_write_count, will_flush, next_pair_seq) =
            self.check_dataops_counters(false)?;
        let maybe_pair = if will_flush {
            let mut next_reg = self.registry.clone();
            next_reg.insert(asset_key.to_string(), entry.clone());
            Some(self.build_snapshot_pair(
                next_reg.into_values().collect(),
                self.lineage.values().cloned().collect(),
            ))
        } else {
            None
        };
        let (total_write_ops, force_unsigned_manifest) = self.batch_write_plan(1, will_flush)?;
        self.sink
            .mutate_batch(total_write_ops, force_unsigned_manifest, |bundle, cap| {
                bundle.append_registry_update(cap, &entry)?;
                if let Some(ref pair) = maybe_pair {
                    pair.write(bundle, cap)?;
                }
                Ok(())
            })?;
        self.registry.insert(asset_key.to_string(), entry);
        self.dataops_write_count = next_dataops_write_count;
        if let Some(seq) = next_pair_seq {
            self.next_snapshot_pair_seq = seq;
        }
        Ok(())
    }

    /// Materialize node outputs: derives fingerprints, propagates trust, emits records, flushes.
    pub fn materialize_node_outputs(
        &mut self,
        node: &NodeV1,
        outputs: &[OutputSpec],
        ts_unix_nanos: u64,
        cache_decision: impl Into<CacheDecisionV0>,
        duration_ms: u64,
    ) -> io::Result<()> {
        let empty = BTreeMap::new();
        self.materialize_node_outputs_with_cas_bindings(
            node,
            outputs,
            &empty,
            ts_unix_nanos,
            cache_decision,
            duration_ms,
        )
    }

    /// Atomically validate and bind physical CAS URIs alongside node output materialization so
    /// snapshots, `registry_updates.ndjson`, and manifests never observe intermediate unbound
    /// outputs (`ST-10`).
    pub fn materialize_node_outputs_with_cas_bindings(
        &mut self,
        node: &NodeV1,
        outputs: &[OutputSpec],
        cas_bindings: &BTreeMap<String, (String, String)>,
        ts_unix_nanos: u64,
        cache_decision: impl Into<CacheDecisionV0>,
        duration_ms: u64,
    ) -> io::Result<()> {
        self.materialize_node_outputs_with_cas_bindings_and_profile(
            node,
            outputs,
            cas_bindings,
            ts_unix_nanos,
            cache_decision,
            duration_ms,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn materialize_node_outputs_with_cas_bindings_and_profile(
        &mut self,
        node: &NodeV1,
        outputs: &[OutputSpec],
        cas_bindings: &BTreeMap<String, (String, String)>,
        ts_unix_nanos: u64,
        cache_decision: impl Into<CacheDecisionV0>,
        duration_ms: u64,
        execution_profile_override: Option<&str>,
    ) -> io::Result<()> {
        // ── PRE-VALIDATION ──────────────────────────────────────────────

        let mut provided: std::collections::HashSet<String> = std::collections::HashSet::new();
        {
            for output in outputs {
                if !provided.insert(output.asset_key.clone()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("duplicate output asset_key: {}", output.asset_key),
                    ));
                }
            }
        }

        {
            let mut declared: std::collections::HashSet<String> = std::collections::HashSet::new();
            for node_output in &node.outputs {
                if !declared.insert(node_output.asset_key.clone()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "duplicate node output asset_key {} for node {}",
                            node_output.asset_key, node.node_key,
                        ),
                    ));
                }
            }
            for output_key in &provided {
                if !declared.contains(output_key) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "output {} not declared in node.outputs for node {}",
                            output_key, node.node_key,
                        ),
                    ));
                }
            }
            for declared_key in declared {
                if !provided.contains(&declared_key) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "missing declared node output {} for node {}",
                            declared_key, node.node_key,
                        ),
                    ));
                }
            }
        }

        let run_dir = self.sink.bundle().run_dir();
        let mut validated_cas_sources: BTreeMap<String, SourceDescriptorV0> = BTreeMap::new();
        for (asset_key, (cas_uri, content_type)) in cas_bindings {
            if !provided.contains(asset_key) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid CAS binding for output asset {asset_key}"),
                ));
            }
            let sanitized =
                Self::build_verified_cas_source_descriptor(run_dir, cas_uri, content_type)?;
            validated_cas_sources.insert(asset_key.clone(), sanitized);
        }

        // ── SNAPSHOT INPUTS (pre-mutation) ───────────────────────────────

        let mut upstream_fps: Vec<[u8; 32]> = Vec::new();
        let mut any_untrusted_input = false;
        let mut input_snapshots: Vec<(String, String)> = Vec::new();

        for input in &node.inputs {
            let entry = self.registry.get(&input.asset_key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "missing input asset {} for node {}",
                        input.asset_key, node.node_key,
                    ),
                )
            })?;
            let fp_bytes = decode_hex_exact::<32>(&entry.fingerprint_v0).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid fingerprint for input asset {}: {}",
                        input.asset_key, entry.fingerprint_v0,
                    ),
                )
            })?;
            upstream_fps.push(fp_bytes);
            input_snapshots.push((input.asset_key.clone(), entry.fingerprint_v0.clone()));
            if matches!(entry.trust, TrustClass::Untrusted) {
                any_untrusted_input = true;
            }
        }

        // ── DERIVE + EMIT ───────────────────────────────────────────────

        let recipe = recipe_hash_v0(node, &upstream_fps)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;

        let mut unsafe_reasons = Vec::new();
        if any_untrusted_input {
            unsafe_reasons.push(UnsafeReasonV0::UntrustedInput);
        }
        if !matches!(node.execution_trust, ExecutionTrust::Core) {
            unsafe_reasons.push(UnsafeReasonV0::UnsafeExtension);
        }
        let applied_transforms = self.pending_transform_audits.clone();
        if applied_transforms.iter().any(|audit| !audit.core_trusted)
            && !unsafe_reasons.contains(&UnsafeReasonV0::UnsafeExtension)
        {
            unsafe_reasons.push(UnsafeReasonV0::UnsafeExtension);
        }
        let unsafe_surface = !unsafe_reasons.is_empty();
        let output_trust = if unsafe_surface {
            TrustClass::Untrusted
        } else {
            TrustClass::Trusted
        };
        let cache_decision = cache_decision.into();
        let execution_profile = execution_profile_override
            .unwrap_or_else(|| default_execution_profile(node.execution_trust));
        let cache_key = cache_key_v0(node, &upstream_fps, execution_profile)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;

        let node_id = node
            .node_id
            .unwrap_or_else(|| node_id_from_key(&node.node_key));
        let node_id_str = node_id.to_string();
        let node_hash = hex_lower(
            &node_def_hash_v1(node)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?,
        );
        let input_asset_keys: Vec<String> = input_snapshots
            .iter()
            .map(|(asset_key, _)| asset_key.clone())
            .collect();
        let input_fingerprints_v0: Vec<String> =
            input_snapshots.iter().map(|(_, fp)| fp.clone()).collect();
        let mut staged_entries: Vec<DatasetEntryV1> = Vec::with_capacity(outputs.len());
        let mut staged_new_edges: Vec<((String, String, String), LineageEdgeV1)> = Vec::new();
        let mut staged_materializations: Vec<MaterializationRecordV2> =
            Vec::with_capacity(outputs.len());
        let mut staged_edge_keys: BTreeSet<(String, String, String)> = BTreeSet::new();
        let mut next_record_seq = self.next_record_seq;

        for output in outputs {
            let schema_fp = match output.schema.as_ref() {
                Some(s) => schema_hash_v0(s)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?,
                None => no_schema_hash_v0()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?,
            };

            let source_fp = derived_source_fingerprint_v0(&output.asset_key)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            let dataset_fp = dataset_fingerprint_v0(source_fp, schema_fp, recipe)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            let fp_hex = hex_lower(&dataset_fp);

            // Preserve existing source descriptor, schema, and physical metrics on verified cache hits.
            let existing_same_fp = self
                .registry
                .get(&output.asset_key)
                .filter(|existing| existing.fingerprint_v0 == fp_hex);
            let preserved_source =
                if let Some(sanitized) = validated_cas_sources.get(&output.asset_key) {
                    Some(sanitized.clone())
                } else {
                    existing_same_fp.and_then(|existing| existing.source.clone())
                };
            let preserved_schema = output
                .schema
                .clone()
                .or_else(|| existing_same_fp.and_then(|existing| existing.schema.clone()));
            let (cached_rows, cached_bytes) = if cache_decision == CacheDecisionV0::Hit {
                self.cached_output_metrics
                    .get(&(output.asset_key.clone(), fp_hex.clone()))
                    .copied()
                    .unwrap_or((None, None))
            } else {
                (None, None)
            };
            let effective_rows = output.rows.or(cached_rows);
            let effective_bytes = output.bytes.or(cached_bytes);

            let entry = DatasetEntryV1 {
                asset_key: output.asset_key.clone(),
                fingerprint_v0: fp_hex.clone(),
                source_fingerprint_v0: hex_lower(&source_fp),
                schema_hash_v0: hex_lower(&schema_fp),
                recipe_hash_v0: hex_lower(&recipe),
                trust: output_trust,
                source: preserved_source,
                schema: preserved_schema,
                license_flags: Vec::new(),
                pii_tags: Vec::new(),
            };
            staged_entries.push(entry);

            for (_, in_fp) in &input_snapshots {
                let edge_key = (in_fp.clone(), fp_hex.clone(), node_id_str.clone());
                let edge = LineageEdgeV1 {
                    input_fingerprint_v0: in_fp.clone(),
                    output_fingerprint_v0: fp_hex.clone(),
                    node_id,
                    op_kind: node.op_kind,
                };
                if !self.lineage.contains_key(&edge_key)
                    && staged_edge_keys.insert(edge_key.clone())
                {
                    staged_new_edges.push((edge_key, edge));
                }
            }

            let mat = MaterializationRecordV2 {
                schema_version: MATERIALIZATION_SCHEMA_V2,
                record_seq: next_record_seq,
                ts_unix_nanos,
                asset_key: output.asset_key.clone(),
                fingerprint_v0: fp_hex,
                node_id,
                node_def_hash: node_hash.clone(),
                op_type: node.op_type.clone(),
                input_asset_keys: input_asset_keys.clone(),
                input_fingerprints_v0: input_fingerprints_v0.clone(),
                rows: effective_rows,
                bytes: effective_bytes,
                cache_decision,
                cache_reason: None,
                cache_key_v0: Some(cache_key.clone()),
                cache_hit: cache_hit_from_decision(cache_decision),
                duration_ms: Some(duration_ms),
                unsafe_surface,
                unsafe_reasons: unsafe_reasons.clone(),
                applied_transforms: applied_transforms.clone(),
                status: MaterializationStatusV0::Ok,
                error_code: None,
                quality: None,
            };
            staged_materializations.push(mat);
            next_record_seq = next_record_seq.checked_add(1).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "materializations record_seq overflow",
                )
            })?;
        }

        let leading_write_ops = u64::try_from(staged_entries.len())
            .ok()
            .and_then(|n| n.checked_add(u64::try_from(staged_new_edges.len()).ok()?))
            .and_then(|n| n.checked_add(u64::try_from(staged_materializations.len()).ok()?))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "sink write counter overflow")
            })?;
        let (next_dataops_write_count, will_flush, next_pair_seq) =
            self.check_dataops_counters(false)?;
        let maybe_pair = if will_flush {
            let mut next_reg = self.registry.clone();
            for entry in &staged_entries {
                next_reg.insert(entry.asset_key.clone(), entry.clone());
            }
            let mut next_lin = self.lineage.clone();
            for (edge_key, edge) in &staged_new_edges {
                next_lin.insert(edge_key.clone(), edge.clone());
            }
            Some(self.build_snapshot_pair(
                next_reg.into_values().collect(),
                next_lin.into_values().collect(),
            ))
        } else {
            None
        };
        let (total_write_ops, force_unsigned_manifest) =
            self.batch_write_plan(leading_write_ops, will_flush)?;
        self.sink
            .mutate_batch(total_write_ops, force_unsigned_manifest, |bundle, cap| {
                for entry in &staged_entries {
                    bundle.append_registry_update(cap, entry)?;
                }
                for (_, edge) in &staged_new_edges {
                    bundle.append_lineage_edge_update(cap, edge)?;
                }
                for mat in &staged_materializations {
                    bundle.append_materialization_v2(cap, mat)?;
                }
                if let Some(ref pair) = maybe_pair {
                    pair.write(bundle, cap)?;
                }
                Ok(())
            })?;

        for mat in &staged_materializations {
            if mat.rows.is_some() || mat.bytes.is_some() {
                self.cached_output_metrics.insert(
                    (mat.asset_key.clone(), mat.fingerprint_v0.clone()),
                    (mat.rows, mat.bytes),
                );
            }
            if let Some(ref key) = mat.cache_key_v0 {
                self.cached_cache_keys.insert(
                    (mat.asset_key.clone(), mat.fingerprint_v0.clone()),
                    key.clone(),
                );
            }
        }
        for entry in staged_entries {
            self.registry.insert(entry.asset_key.clone(), entry);
        }
        for (edge_key, edge) in staged_new_edges {
            self.lineage.insert(edge_key, edge);
        }
        self.next_record_seq = next_record_seq;
        self.pending_transform_audits.clear();
        self.dataops_write_count = next_dataops_write_count;
        if let Some(seq) = next_pair_seq {
            self.next_snapshot_pair_seq = seq;
        }
        Ok(())
    }

    /// Compatibility wrapper for legacy call-sites that pass `cache_hit: bool`.
    pub fn materialize_node_outputs_cache_hit(
        &mut self,
        node: &NodeV1,
        outputs: &[OutputSpec],
        ts_unix_nanos: u64,
        cache_hit: bool,
        duration_ms: u64,
    ) -> io::Result<()> {
        self.materialize_node_outputs(
            node,
            outputs,
            ts_unix_nanos,
            CacheDecisionV0::from(cache_hit),
            duration_ms,
        )
    }

    /// Checked next `(dataops_write_count, will_flush, next_snapshot_pair_seq)` before any
    /// DataOps write or in-memory mutation (`H-03`).
    fn check_dataops_counters(&self, force_flush: bool) -> io::Result<(u64, bool, Option<u64>)> {
        let next_dataops_write_count =
            self.dataops_write_count.checked_add(1).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "dataops write counter overflow")
            })?;
        let will_flush = force_flush
            || match self.snapshot_profile {
                SnapshotProfile::Strict => true,
                SnapshotProfile::Streaming {
                    snapshot_every_n_writes,
                } => next_dataops_write_count % snapshot_every_n_writes.max(1) == 0,
            };
        let next_pair_seq = if will_flush {
            Some(self.next_snapshot_pair_seq.checked_add(1).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "snapshot_pair_commit pair_seq overflow",
                )
            })?)
        } else {
            None
        };
        Ok((next_dataops_write_count, will_flush, next_pair_seq))
    }

    fn batch_write_plan(
        &self,
        leading_write_ops: u64,
        will_flush: bool,
    ) -> io::Result<(u64, bool)> {
        let final_only = matches!(
            self.sink.profile().manifest_policy,
            super::ManifestRefreshPolicy::FinalOnly
        );
        let flush_write_ops = u64::from(will_flush && final_only);
        let total_write_ops = leading_write_ops
            .checked_add(flush_write_ops)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "sink write counter overflow")
            })?;
        let force_unsigned_manifest = will_flush && !final_only;
        Ok((total_write_ops, force_unsigned_manifest))
    }

    fn build_snapshot_pair(
        &self,
        datasets: Vec<DatasetEntryV1>,
        edges: Vec<LineageEdgeV1>,
    ) -> SnapshotPairWrite {
        SnapshotPairWrite {
            registry: DatasetRegistryV1 {
                schema_version: DATAOPS_SCHEMA_V1,
                datasets,
            },
            lineage: DatasetLineageV1 {
                schema_version: DATAOPS_SCHEMA_V1,
                edges,
            },
            pair_seq: self.next_snapshot_pair_seq,
        }
    }

    /// Read-only preflight for a coordinator round/genesis commit that will execute one DataOps
    /// mutation (`leading_dataops_writes` sink appends plus any profile-driven snapshot flush)
    /// followed by `telemetry_writes` sink emits (`H-03`).
    ///
    /// Rejects `dataops_write_count`, `next_snapshot_pair_seq`, `next_record_seq`, and
    /// `sink.write_count` overflows as well as any policy-driven unsigned manifest refresh over
    /// a signed active or `committed_head.json`-pinned manifest before the coordinator runs
    /// irreversible DP debits or CAS writes.
    pub(crate) fn preflight_coordinator_writes(
        &self,
        leading_dataops_writes: u64,
        record_materialization: bool,
        telemetry_writes: u64,
    ) -> io::Result<()> {
        if record_materialization {
            let _ = self.next_record_seq.checked_add(1).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "materializations record_seq overflow",
                )
            })?;
        }
        let (_, will_flush, _) = self.check_dataops_counters(false)?;
        let (dataops_write_ops, force_unsigned_manifest) =
            self.batch_write_plan(leading_dataops_writes, will_flush)?;
        let total_write_ops = dataops_write_ops
            .checked_add(telemetry_writes)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "sink write counter overflow")
            })?;
        self.sink
            .preflight_writes(total_write_ops, force_unsigned_manifest)
    }

    /// Stage the registry/lineage snapshot pair and its commit marker, returning it with the
    /// checked next marker sequence so every caller validates before its first write (`H-03`).
    fn pending_snapshot_pair(&self) -> io::Result<(SnapshotPairWrite, u64)> {
        let next_pair_seq = self.next_snapshot_pair_seq.checked_add(1).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot_pair_commit pair_seq overflow",
            )
        })?;
        let pair = self.build_snapshot_pair(
            self.registry.values().cloned().collect(),
            self.lineage.values().cloned().collect(),
        );
        Ok((pair, next_pair_seq))
    }

    /// Finalize session: writes final snapshots and manifest.
    ///
    /// The unsigned manifest rewrite is validated before the snapshot flush writes anything: on a
    /// bundle whose active or `committed_head.json`-pinned manifest is signed it fails closed with
    /// `PermissionDenied` and no effect (`H-03`); use [`Self::commit_and_close`] with the signer.
    pub fn finalize(&mut self) -> io::Result<()> {
        let (pair, next_pair_seq) = self.pending_snapshot_pair()?;
        self.sink
            .finalize_manifest_after(|bundle, cap| pair.write(bundle, cap))?;
        self.next_snapshot_pair_seq = next_pair_seq;
        Ok(())
    }

    /// Get a reference to the underlying sink for span/event/metric emission.
    pub fn sink(&self) -> &Arc<RunArtifactSink> {
        &self.sink
    }

    /// Snapshot clone of the current in-memory dataset registry.
    pub fn registry_snapshot(&self) -> DatasetRegistryV1 {
        DatasetRegistryV1 {
            schema_version: DATAOPS_SCHEMA_V1,
            datasets: self.registry.values().cloned().collect(),
        }
    }

    /// Resolve an input asset instance for scheduler execution.
    pub fn resolve_asset_instance(&self, asset_key: &str) -> Option<AssetInstanceV1> {
        self.registry.get(asset_key).map(|entry| AssetInstanceV1 {
            asset_key: entry.asset_key.clone(),
            fingerprint_v0: entry.fingerprint_v0.clone(),
            uri: entry.source.as_ref().map(|source| source.uri.clone()),
        })
    }

    /// Append `MaterializationStatusV0::Error` records for all declared node outputs.
    pub fn record_node_error(
        &mut self,
        node: &NodeV1,
        ts_unix_nanos: u64,
        duration_ms: u64,
        error_code: impl Into<String>,
    ) -> io::Result<()> {
        self.record_node_status(
            node,
            MaterializationStatusV0::Error,
            Some(error_code.into()),
            ts_unix_nanos,
            duration_ms,
        )
    }

    /// Append `MaterializationStatusV0::Skipped` records for all declared node outputs.
    pub fn record_node_skipped(
        &mut self,
        node: &NodeV1,
        ts_unix_nanos: u64,
        error_code: impl Into<String>,
    ) -> io::Result<()> {
        self.record_node_status(
            node,
            MaterializationStatusV0::Skipped,
            Some(error_code.into()),
            ts_unix_nanos,
            0,
        )
    }

    fn record_node_status(
        &mut self,
        node: &NodeV1,
        status: MaterializationStatusV0,
        error_code: Option<String>,
        ts_unix_nanos: u64,
        duration_ms: u64,
    ) -> io::Result<()> {
        let node_id = node
            .node_id
            .unwrap_or_else(|| node_id_from_key(&node.node_key));
        let node_hash = hex_lower(
            &node_def_hash_v1(node)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?,
        );

        let mut input_asset_keys = Vec::with_capacity(node.inputs.len());
        let mut input_fingerprints_v0 = Vec::with_capacity(node.inputs.len());
        let mut any_untrusted_input = false;
        let mut any_missing_input = false;
        for input in &node.inputs {
            input_asset_keys.push(input.asset_key.clone());
            if let Some(entry) = self.registry.get(&input.asset_key) {
                input_fingerprints_v0.push(entry.fingerprint_v0.clone());
                if matches!(entry.trust, TrustClass::Untrusted) {
                    any_untrusted_input = true;
                }
            } else {
                any_missing_input = true;
            }
        }

        let mut unsafe_reasons = Vec::new();
        if any_untrusted_input {
            unsafe_reasons.push(UnsafeReasonV0::UntrustedInput);
        }
        if !matches!(node.execution_trust, ExecutionTrust::Core) {
            unsafe_reasons.push(UnsafeReasonV0::UnsafeExtension);
        }
        if any_missing_input {
            unsafe_reasons.push(UnsafeReasonV0::MissingProvenance);
        }
        let unsafe_surface = !unsafe_reasons.is_empty();

        let mut staged = Vec::with_capacity(node.outputs.len());
        let mut next_record_seq = self.next_record_seq;
        for output in &node.outputs {
            let mut hasher = Sha256::new();
            hasher.update(b"swarmtorch.materialization.status.v0");
            hasher.update(node_id.as_bytes());
            hasher.update(output.asset_key.as_bytes());
            hasher.update(next_record_seq.to_be_bytes());
            hasher.update(match status {
                MaterializationStatusV0::Ok => b"ok".as_slice(),
                MaterializationStatusV0::Error => b"error".as_slice(),
                MaterializationStatusV0::Skipped => b"skipped".as_slice(),
            });
            let digest = hasher.finalize();
            let fingerprint_v0 = hex_lower(&digest);

            staged.push(MaterializationRecordV2 {
                schema_version: MATERIALIZATION_SCHEMA_V2,
                record_seq: next_record_seq,
                ts_unix_nanos,
                asset_key: output.asset_key.clone(),
                fingerprint_v0,
                node_id,
                node_def_hash: node_hash.clone(),
                op_type: node.op_type.clone(),
                input_asset_keys: input_asset_keys.clone(),
                input_fingerprints_v0: input_fingerprints_v0.clone(),
                rows: None,
                bytes: None,
                cache_decision: CacheDecisionV0::Unknown,
                cache_reason: None,
                cache_key_v0: None,
                cache_hit: None,
                duration_ms: Some(duration_ms),
                unsafe_surface,
                unsafe_reasons: unsafe_reasons.clone(),
                applied_transforms: Vec::new(),
                status,
                error_code: error_code.clone(),
                quality: None,
            });
            next_record_seq = next_record_seq.checked_add(1).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "materializations record_seq overflow",
                )
            })?;
        }

        let write_ops = u64::try_from(staged.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "sink write counter overflow")
        })?;
        self.sink.mutate_batch(write_ops, false, |bundle, cap| {
            for record in &staged {
                bundle.append_materialization_v2(cap, record)?;
            }
            Ok(())
        })?;
        self.next_record_seq = next_record_seq;
        Ok(())
    }

    // ── Cache-hit prediction & CAS verification (alpha.6+ / Wave 10) ──

    /// Predict output fingerprints for a node before execution.
    pub fn predict(
        &self,
        node: &NodeV1,
        outputs: &[OutputSpecCore],
    ) -> Result<Vec<PredictedOutput>, PredictError> {
        let mut provided: std::collections::HashSet<String> = std::collections::HashSet::new();
        for output in outputs {
            if !provided.insert(output.asset_key.clone()) {
                return Err(PredictError::OutputContract(format!(
                    "duplicate output asset_key {}",
                    output.asset_key
                )));
            }
        }

        let mut declared: std::collections::HashSet<String> = std::collections::HashSet::new();
        for node_output in &node.outputs {
            if !declared.insert(node_output.asset_key.clone()) {
                return Err(PredictError::OutputContract(format!(
                    "duplicate node output asset_key {} for node {}",
                    node_output.asset_key, node.node_key,
                )));
            }
        }
        for output_key in &provided {
            if !declared.contains(output_key) {
                return Err(PredictError::OutputContract(format!(
                    "output {} not declared in node.outputs for node {}",
                    output_key, node.node_key,
                )));
            }
        }
        for declared_key in declared {
            if !provided.contains(&declared_key) {
                return Err(PredictError::OutputContract(format!(
                    "missing declared node output {} for node {}",
                    declared_key, node.node_key,
                )));
            }
        }

        let mut upstream_fps: Vec<[u8; 32]> = Vec::new();

        for input in &node.inputs {
            let entry = self
                .registry
                .get(&input.asset_key)
                .ok_or_else(|| PredictError::MissingInput(input.asset_key.clone()))?;
            let fp_bytes = decode_hex_exact::<32>(&entry.fingerprint_v0)
                .map_err(|_| PredictError::InvalidFingerprint(input.asset_key.clone()))?;
            upstream_fps.push(fp_bytes);
        }

        let predicted = predict_output_fingerprints(node, outputs, &upstream_fps)
            .map_err(|e| PredictError::InvalidFingerprint(e.to_string()))?;
        Ok(predicted)
    }

    /// Asset-key scoped cache hit check.
    pub fn is_cache_hit(&self, asset_key: &str, predicted_fp: &str) -> bool {
        self.registry
            .get(asset_key)
            .map(|e| e.fingerprint_v0 == predicted_fp)
            .unwrap_or(false)
    }

    /// Return the declared `content_type` for `asset_key` if registered with a [`SourceDescriptorV0`].
    pub fn asset_content_type(&self, asset_key: &str) -> Option<&str> {
        self.registry
            .get(asset_key)
            .and_then(|entry| entry.source.as_ref())
            .map(|source| source.content_type.as_str())
    }

    /// Return cached schema, row count, and byte count for a registered `asset_key`.
    pub fn cached_output_spec(&self, asset_key: &str) -> Option<OutputSpec> {
        let entry = self.registry.get(asset_key)?;
        let (rows, bytes) = self
            .cached_output_metrics
            .get(&(asset_key.to_string(), entry.fingerprint_v0.clone()))
            .copied()
            .unwrap_or((None, None));
        Some(OutputSpec {
            asset_key: asset_key.to_string(),
            schema: entry.schema.clone(),
            rows,
            bytes,
        })
    }

    /// Remove declared `node.outputs` from active registry/cache state and synchronize on-disk
    /// snapshots + `registry_updates.ndjson` when execution or admission fails/denies a node,
    /// preventing downstream steps or reopened sessions from consuming stale prior artifacts (`ST-10`).
    pub fn invalidate_node_outputs(&mut self, node: &NodeV1) -> io::Result<()> {
        let removed_keys: BTreeSet<&str> = node
            .outputs
            .iter()
            .filter(|out| self.registry.contains_key(&out.asset_key))
            .map(|out| out.asset_key.as_str())
            .collect();
        if removed_keys.is_empty() {
            for out in &node.outputs {
                self.cached_output_metrics
                    .retain(|(asset, _), _| asset != &out.asset_key);
                self.cached_cache_keys
                    .retain(|(asset, _), _| asset != &out.asset_key);
            }
            return Ok(());
        }
        let (next_dataops_write_count, _will_flush, next_pair_seq) =
            self.check_dataops_counters(true)?;
        let remaining_entries: Vec<DatasetEntryV1> = self
            .registry
            .values()
            .filter(|entry| !removed_keys.contains(entry.asset_key.as_str()))
            .cloned()
            .collect();
        let pair = self.build_snapshot_pair(
            remaining_entries.clone(),
            self.lineage.values().cloned().collect(),
        );
        let (total_write_ops, force_unsigned_manifest) = self.batch_write_plan(1, true)?;
        // Destructive invalidation must flush snapshots immediately even under Streaming profile
        // so `registry.json` and `registry_updates.ndjson` remain consistent on disk.
        self.sink
            .mutate_batch(total_write_ops, force_unsigned_manifest, |bundle, cap| {
                bundle.rewrite_registry_updates(cap, &remaining_entries)?;
                pair.write(bundle, cap)
            })?;
        for out in &node.outputs {
            let _ = self.registry.remove(&out.asset_key);
            self.cached_output_metrics
                .retain(|(asset, _), _| asset != &out.asset_key);
            self.cached_cache_keys
                .retain(|(asset, _), _| asset != &out.asset_key);
        }
        self.dataops_write_count = next_dataops_write_count;
        if let Some(seq) = next_pair_seq {
            self.next_snapshot_pair_seq = seq;
        }
        Ok(())
    }

    /// Evaluate whether `node` can reuse all of its declared `outputs` from cache
    /// (`ADR-0023` §2.3, `W10-01`).
    ///
    /// - Respects [`CachePolicyV0::Bypass`] by returning [`CacheDecisionV0::Bypass`].
    /// - Requires `node.outputs` to be non-empty, every predicted output to match the current
    ///   registry entry's `fingerprint_v0`, AND the expected trust class / `execution_profile`
    ///   derived from `node.execution_trust` and input trust (`ST-10`).
    /// - Returns `Ok(CacheDecisionV0::Miss)` when no matching cached output is registered or when
    ///   trust/execution profile changed.
    /// - When a recorded cache entry matches and binds a `cas://sha256/...` or
    ///   `blobs/sha256/...` URI, verifies that the physical CAS blob exists and its SHA-256
    ///   matches, returning `Err(io::Error)` on missing/corrupt CAS integrity failure instead
    ///   of silently downgrading to `Miss`.
    pub fn verify_cache_hit(
        &self,
        node: &NodeV1,
        outputs: &[OutputSpecCore],
    ) -> io::Result<CacheDecisionV0> {
        self.verify_cache_hit_with_profile(node, outputs, None)
    }

    pub(crate) fn verify_cache_hit_with_profile(
        &self,
        node: &NodeV1,
        outputs: &[OutputSpecCore],
        execution_profile_override: Option<&str>,
    ) -> io::Result<CacheDecisionV0> {
        if matches!(node.cache_policy, Some(CachePolicyV0::Bypass)) {
            return Ok(CacheDecisionV0::Bypass);
        }
        if outputs.is_empty() {
            return Ok(CacheDecisionV0::Miss);
        }
        let Ok(predicted) = self.predict(node, outputs) else {
            return Ok(CacheDecisionV0::Miss);
        };

        let mut upstream_fps = Vec::with_capacity(node.inputs.len());
        let mut any_untrusted_input = false;
        for inp in &node.inputs {
            let Some(entry) = self.registry.get(&inp.asset_key) else {
                return Ok(CacheDecisionV0::Miss);
            };
            let Ok(fp_bytes) = decode_hex_exact::<32>(&entry.fingerprint_v0) else {
                return Ok(CacheDecisionV0::Miss);
            };
            upstream_fps.push(fp_bytes);
            if matches!(entry.trust, TrustClass::Untrusted) {
                any_untrusted_input = true;
            }
        }
        let expected_output_trust =
            if any_untrusted_input || !matches!(node.execution_trust, ExecutionTrust::Core) {
                TrustClass::Untrusted
            } else {
                TrustClass::Trusted
            };
        let execution_profile = execution_profile_override
            .unwrap_or_else(|| default_execution_profile(node.execution_trust));
        let expected_cache_key = cache_key_v0(node, &upstream_fps, execution_profile)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;

        let run_dir = self.sink.bundle().run_dir();
        for pred in &predicted {
            let Some(entry) = self.registry.get(&pred.asset_key) else {
                return Ok(CacheDecisionV0::Miss);
            };
            if entry.fingerprint_v0 != pred.fingerprint_v0 {
                return Ok(CacheDecisionV0::Miss);
            }
            if entry.trust != expected_output_trust {
                return Ok(CacheDecisionV0::Miss);
            }
            if let Some(prev_key) = self
                .cached_cache_keys
                .get(&(pred.asset_key.clone(), pred.fingerprint_v0.clone()))
            {
                if prev_key != &expected_cache_key {
                    return Ok(CacheDecisionV0::Miss);
                }
            }
            if let Some(ref src) = entry.source {
                if parse_cas_uri_digest(&src.uri).is_some() {
                    verify_cas_uri_exists(run_dir, &src.uri, None)?;
                }
            }
        }
        Ok(CacheDecisionV0::Hit)
    }

    #[cfg(test)]
    pub(crate) fn test_registry_entry_mut(
        &mut self,
        asset_key: &str,
    ) -> Option<&mut DatasetEntryV1> {
        self.registry.get_mut(asset_key)
    }

    #[cfg(test)]
    pub(crate) fn test_set_counters(
        &mut self,
        dataops_write_count: u64,
        next_snapshot_pair_seq: u64,
    ) {
        self.dataops_write_count = dataops_write_count;
        self.next_snapshot_pair_seq = next_snapshot_pair_seq;
    }
}

fn default_execution_profile(trust: ExecutionTrust) -> &'static str {
    match trust {
        ExecutionTrust::Core => "core",
        ExecutionTrust::SandboxedExtension => "sandboxed_extension",
        ExecutionTrust::UnsafeExtension => "unsafe_extension",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifacts::test_support::{create_bundle, finalize_unsigned};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use swarm_torch_core::observe::RunId;
    use swarm_torch_core::run_graph::{AssetRefV1, CanonParams, OpKind};

    use crate::artifacts::cas::{CommittedHeadV1, COMMITTED_HEAD_SCHEMA_V1};
    use crate::artifacts::io::write_once_cas_blob;
    use crate::artifacts::lock::{BundleLockError, BundleLockGuard};
    use crate::artifacts::test_support::snapshot_dir;
    use crate::artifacts::ManifestRefreshPolicy;

    fn temp_base(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "swarmtorch_{prefix}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_source_node(key: &str, output_asset: &str) -> NodeV1 {
        NodeV1 {
            node_key: key.to_string(),
            node_id: None,
            op_kind: OpKind::Data,
            op_type: "ingest".to_string(),
            inputs: Vec::new(),
            outputs: vec![AssetRefV1 {
                asset_key: output_asset.to_string(),
                fingerprint: None,
            }],
            params: CanonParams::new(),
            code_ref: None,
            unsafe_surface: false,
            execution_trust: ExecutionTrust::Core,
            node_def_hash: None,
            cache_policy: None,
            materialization_policy: None,
            resources: None,
            op_hash: None,
            execution_hint: None,
        }
    }

    fn test_transform_node(key: &str, input_asset: &str, outputs: &[&str]) -> NodeV1 {
        NodeV1 {
            node_key: key.to_string(),
            node_id: None,
            op_kind: OpKind::Data,
            op_type: "transform".to_string(),
            inputs: vec![AssetRefV1 {
                asset_key: input_asset.to_string(),
                fingerprint: None,
            }],
            outputs: outputs
                .iter()
                .map(|a| AssetRefV1 {
                    asset_key: (*a).to_string(),
                    fingerprint: None,
                })
                .collect(),
            params: CanonParams::new(),
            code_ref: None,
            unsafe_surface: false,
            execution_trust: ExecutionTrust::Core,
            node_def_hash: None,
            cache_policy: None,
            materialization_policy: None,
            resources: None,
            op_hash: None,
            execution_hint: None,
        }
    }

    fn test_source() -> SourceDescriptorV0 {
        SourceDescriptorV0 {
            uri: "s3://bucket/raw.parquet".to_string(),
            content_type: "application/parquet".to_string(),
            auth_mode: AuthModeMarker::None,
            etag_or_version: Some("v1".to_string()),
        }
    }

    fn assert_kind<T: core::fmt::Debug>(result: io::Result<T>, expected: io::ErrorKind) {
        let err = result.expect_err("expected failure");
        assert_eq!(err.kind(), expected, "unexpected error: {err}");
    }

    /// Compare two directory snapshots across a call that consumes `self` and therefore drops the
    /// live `.bundle.lock` guard. Every file other than `.bundle.lock` must match byte-for-byte
    /// (including `mtime`); `.bundle.lock` must keep the exact same `(is_dir, len, mtime)`, exact
    /// bytes whenever readable pre-drop (Unix), and the exact pre-call monotonic `lease_nonce`
    /// (deterministically catching same-tick re-acquisition on both Windows and Unix).
    fn assert_unchanged_after_lock_drop(
        before: &crate::artifacts::test_support::DirSnapshot,
        after: &crate::artifacts::test_support::DirSnapshot,
        expected_lease_nonce: u64,
        context: &str,
    ) {
        let lock_key = crate::artifacts::BUNDLE_LOCK_FILE_NAME;
        let lock_before = before.get(lock_key).expect("before missing .bundle.lock");
        let lock_after = after.get(lock_key).expect("after missing .bundle.lock");
        assert_eq!(
            (lock_after.0, lock_after.1, lock_after.2),
            (lock_before.0, lock_before.1, lock_before.2),
            "{context}: .bundle.lock metadata changed"
        );
        if lock_before.3.is_some() {
            assert_eq!(
                lock_after.3, lock_before.3,
                "{context}: .bundle.lock bytes changed"
            );
        }
        let after_bytes = lock_after
            .3
            .as_deref()
            .expect("after missing readable .bundle.lock bytes");
        let parsed: serde_json::Value =
            serde_json::from_slice(after_bytes).expect(".bundle.lock must remain valid JSON");
        assert_eq!(
            parsed.get("lease_nonce").and_then(|v| v.as_u64()),
            Some(expected_lease_nonce),
            "{context}: .bundle.lock lease_nonce changed (lock was re-acquired)"
        );
        let mut before_rest = before.clone();
        let mut after_rest = after.clone();
        before_rest.remove(lock_key);
        after_rest.remove(lock_key);
        assert_eq!(after_rest, before_rest, "{context}");
    }

    /// `H-03` (state `17B-4a-2`): `DataOpsSession::create` hands `.bundle.lock` from
    /// `RunArtifactBundle::create_locked` directly into `RunArtifactSink` without releasing it.
    #[test]
    fn t_session_create_holds_bundle_lock_continuously_without_handoff_gap() {
        static PROBE_RAN: AtomicBool = AtomicBool::new(false);
        static HANDOFF_LOCK_HELD: AtomicBool = AtomicBool::new(false);

        fn probe_lock_at_handoff(run_dir: &Path) {
            PROBE_RAN.store(true, Ordering::SeqCst);
            let probe_dir = run_dir.to_path_buf();
            let busy = std::thread::spawn(move || {
                matches!(
                    BundleLockGuard::acquire(&probe_dir, LockAcquisitionPolicy::FailFast),
                    Err(BundleLockError::BundleBusy { .. })
                )
            })
            .join()
            .unwrap();
            HANDOFF_LOCK_HELD.store(busy, Ordering::SeqCst);
        }

        PROBE_RAN.store(false, Ordering::SeqCst);
        HANDOFF_LOCK_HELD.store(false, Ordering::SeqCst);
        create_handoff_probe::install(probe_lock_at_handoff);

        let base = temp_base("h03_session_create_lock");
        let run_id = RunId::from_bytes([0xD1; 16]);
        let session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::strict_final_only(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        assert!(
            PROBE_RAN.load(Ordering::SeqCst),
            "handoff probe did not run"
        );
        assert!(
            HANDOFF_LOCK_HELD.load(Ordering::SeqCst),
            "second writer acquired .bundle.lock during DataOpsSession::create handoff"
        );

        let run_dir = session.sink().bundle().run_dir().to_path_buf();
        let probe_dir = run_dir.clone();
        let busy_after_create = std::thread::spawn(move || {
            matches!(
                BundleLockGuard::acquire(&probe_dir, LockAcquisitionPolicy::FailFast),
                Err(BundleLockError::BundleBusy { .. })
            )
        })
        .join()
        .unwrap();
        assert!(busy_after_create);

        session.commit_and_close(None).unwrap();
        drop(BundleLockGuard::acquire(&run_dir, LockAcquisitionPolicy::FailFast).unwrap());
        let _ = fs::remove_dir_all(&base);
    }

    /// `H-03` (state `17B-4a-2`): `DataOpsSession::{commit_and_close(None), finalize}` and every
    /// sibling DataOps mutator (`register_source`, `bind_output_cas_uri`,
    /// `materialize_node_outputs`, `invalidate_node_outputs`, `record_node_error`) fail closed
    /// with zero file writes and zero in-memory mutation when an unsigned manifest rewrite would
    /// strip a signed manifest or when session counters would overflow.
    #[test]
    fn t_session_unsigned_close_finalize_and_sibling_mutators_have_zero_effect_on_signed_bundle() {
        let base = temp_base("h03_session_zero_effect");
        let signer = KeyPair::from_seed([0x44; 32]).unwrap();

        // 1. `commit_and_close(None)` on a signed active bundle must refuse before flushing
        //    registry.json / lineage.json / snapshot_pair_commit.json; signed close still succeeds.
        {
            let run_id = RunId::from_bytes([0xD2; 16]);
            let mut session = DataOpsSession::create(
                base.join("close_active"),
                run_id,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let ingest = test_source_node("ingest/raw", "dataset://ns/raw");
            session
                .register_source(
                    "dataset://ns/raw",
                    TrustClass::Trusted,
                    test_source(),
                    None,
                    &ingest,
                )
                .unwrap();
            let run_dir = session.sink().bundle().run_dir().to_path_buf();
            session.commit_and_close(Some(&signer)).unwrap();

            // Reopen the signed bundle, register a new in-memory/delta change under FinalOnly,
            // then attempt unsigned `commit_and_close(None)`.
            let mut reopened = DataOpsSession::open(
                &run_dir,
                ArtifactWriteProfile {
                    snapshot_profile: SnapshotProfile::streaming(100),
                    manifest_policy: ManifestRefreshPolicy::FinalOnly,
                },
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let ingest2 = test_source_node("ingest/extra", "dataset://ns/extra");
            reopened
                .register_source(
                    "dataset://ns/extra",
                    TrustClass::Trusted,
                    test_source(),
                    None,
                    &ingest2,
                )
                .unwrap();
            let expected_lease = reopened
                .sink()
                .test_lock_lease_nonce()
                .expect("reopened session owns .bundle.lock");
            let before = snapshot_dir(&run_dir);
            let err = reopened
                .commit_and_close(None)
                .expect_err("unsigned commit_and_close on signed bundle must fail");
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied, "{err}");
            assert_unchanged_after_lock_drop(
                &before,
                &snapshot_dir(&run_dir),
                expected_lease,
                "commit_and_close(None) wrote snapshot files before failing closed",
            );

            // Signed close on a freshly opened session succeeds and preserves signature.
            let reopened_signed = DataOpsSession::open(
                &run_dir,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let receipt = reopened_signed.commit_and_close(Some(&signer)).unwrap();
            assert!(receipt.manifest.signature.is_some());
        }

        // 2. `commit_and_close(None)` and `finalize()` on a bundle whose committed_head pins a
        //    signed archived manifest (even when active manifest.json is unsigned) fail closed
        //    with zero effect; `next_snapshot_pair_seq == u64::MAX` also fails with zero effect.
        {
            let run_id = RunId::from_bytes([0xD3; 16]);
            let bundle = create_bundle(base.join("close_pinned"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            {
                let sink =
                    RunArtifactSink::new_locked(bundle.clone(), LockAcquisitionPolicy::FailFast)
                        .unwrap();
                let (_, pinned_sha) = sink.finalize_checkpoint_manifest(0, Some(&signer)).unwrap();
                sink.write_committed_head_v1(&CommittedHeadV1 {
                    schema_version: COMMITTED_HEAD_SCHEMA_V1,
                    run_id,
                    generation: 0,
                    round_id: 0,
                    manifest_sha256: pinned_sha,
                    resume_state_cas_uri: format!("cas://sha256/{}", "ab".repeat(32)),
                    committed_unix_nanos: 1,
                })
                .unwrap();
            }
            finalize_unsigned(&bundle).unwrap();

            let mut session = DataOpsSession::open(
                &run_dir,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let before = snapshot_dir(&run_dir);
            assert_kind(session.finalize(), io::ErrorKind::PermissionDenied);
            assert_eq!(snapshot_dir(&run_dir), before);

            // Counter overflow on `next_snapshot_pair_seq` must reject even signed close before
            // writing anything.
            session.test_set_counters(0, u64::MAX);
            assert_kind(session.finalize(), io::ErrorKind::InvalidData);
            assert_eq!(snapshot_dir(&run_dir), before);
            let expected_lease = session
                .sink()
                .test_lock_lease_nonce()
                .expect("session owns .bundle.lock");
            let err = session
                .commit_and_close(Some(&signer))
                .expect_err("pair_seq overflow must reject signed commit_and_close");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
            assert_unchanged_after_lock_drop(
                &before,
                &snapshot_dir(&run_dir),
                expected_lease,
                "pair_seq overflow commit_and_close wrote files before failing closed",
            );
        }

        // 3. Sibling DataOps mutators on a signed bundle under `IntervalN(2)` (where write #1
        //    alone would NOT refresh the manifest, so only preflight stops a partial disk write
        //    before `flush_snapshots()` or write #2 hits `PermissionDenied`).
        {
            let run_id = RunId::from_bytes([0xD4; 16]);
            let mut setup = DataOpsSession::create(
                base.join("siblings"),
                run_id,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let run_dir = setup.sink().bundle().run_dir().to_path_buf();
            let ingest = test_source_node("ingest/base", "dataset://ns/base");
            setup
                .register_source(
                    "dataset://ns/base",
                    TrustClass::Trusted,
                    test_source(),
                    None,
                    &ingest,
                )
                .unwrap();
            let xform_one =
                test_transform_node("transform/one", "dataset://ns/base", &["dataset://ns/out1"]);
            setup
                .materialize_node_outputs(
                    &xform_one,
                    &[OutputSpec {
                        asset_key: "dataset://ns/out1".to_string(),
                        schema: None,
                        rows: Some(1),
                        bytes: Some(8),
                    }],
                    10,
                    false,
                    1,
                )
                .unwrap();
            let cas_digest: [u8; 32] = Sha256::digest(b"cas-payload").into();
            write_once_cas_blob(&run_dir, &cas_digest, b"cas-payload").unwrap();
            let cas_uri = format!("cas://sha256/{}", hex_lower(&cas_digest));
            setup.commit_and_close(Some(&signer)).unwrap();

            // Reopen signed bundle with Strict snapshots + IntervalN(2) manifest refresh.
            let mut session = DataOpsSession::open(
                &run_dir,
                ArtifactWriteProfile {
                    snapshot_profile: SnapshotProfile::Strict,
                    manifest_policy: ManifestRefreshPolicy::IntervalN(2),
                },
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let before = snapshot_dir(&run_dir);
            let reg_before = session.registry_snapshot();

            // register_source: write #1 + Strict flush -> must refuse before writing anything.
            let ingest_new = test_source_node("ingest/new", "dataset://ns/new");
            assert_kind(
                session.register_source(
                    "dataset://ns/new",
                    TrustClass::Trusted,
                    test_source(),
                    None,
                    &ingest_new,
                ),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(session.registry_snapshot(), reg_before);

            // bind_output_cas_uri: write #1 + Strict flush -> must refuse before writing anything.
            assert_kind(
                session.bind_output_cas_uri(
                    "dataset://ns/out1",
                    &cas_uri,
                    "application/octet-stream",
                ),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(session.registry_snapshot(), reg_before);

            // materialize_node_outputs: multi-write + Strict flush -> zero files & zero memory mutation.
            let xform_two = test_transform_node(
                "transform/two",
                "dataset://ns/base",
                &["dataset://ns/out2a", "dataset://ns/out2b"],
            );
            assert_kind(
                session.materialize_node_outputs(
                    &xform_two,
                    &[
                        OutputSpec {
                            asset_key: "dataset://ns/out2a".to_string(),
                            schema: None,
                            rows: Some(2),
                            bytes: Some(16),
                        },
                        OutputSpec {
                            asset_key: "dataset://ns/out2b".to_string(),
                            schema: None,
                            rows: Some(3),
                            bytes: Some(24),
                        },
                    ],
                    20,
                    false,
                    2,
                ),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(session.registry_snapshot(), reg_before);

            // invalidate_node_outputs: rewrite_registry_updates + forced flush -> zero files &
            // in-memory registry entry must remain intact!
            assert_kind(
                session.invalidate_node_outputs(&xform_one),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(session.registry_snapshot(), reg_before);
            assert!(session.fingerprint("dataset://ns/out1").is_some());

            // record_node_error on a 2-output node under IntervalN(2): write #2 would trigger a
            // manifest refresh, so preflight must refuse before write #1 lands!
            assert_kind(
                session.record_node_error(&xform_two, 30, 5, "boom"),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);

            // dataops_write_count overflow must reject before writing anything, even on FinalOnly.
            drop(session);
            let mut overflow_session = DataOpsSession::open(
                &run_dir,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            overflow_session.test_set_counters(u64::MAX, 1);
            let before_ovf = snapshot_dir(&run_dir);
            assert_kind(
                overflow_session.register_source(
                    "dataset://ns/ovf",
                    TrustClass::Trusted,
                    test_source(),
                    None,
                    &ingest_new,
                ),
                io::ErrorKind::InvalidData,
            );
            assert_kind(
                overflow_session.invalidate_node_outputs(&xform_one),
                io::ErrorKind::InvalidData,
            );
            assert_eq!(snapshot_dir(&run_dir), before_ovf);
            assert!(overflow_session.fingerprint("dataset://ns/out1").is_some());
        }

        let _ = fs::remove_dir_all(&base);
    }
}
