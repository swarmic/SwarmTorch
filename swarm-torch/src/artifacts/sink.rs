use std::io;
use std::path::Path;
use std::sync::Mutex;

use sha2::{Digest, Sha256};
use swarm_torch_core::crypto::KeyPair;
use swarm_torch_core::dataops::{
    DatasetEntryV1, DatasetLineageV1, DatasetRegistryV1, LineageEdgeV1, MaterializationRecordV1,
    MaterializationRecordV2,
};
use swarm_torch_core::observe::{
    validate_event_record, validate_metric_record, validate_span_record, EventRecord, MetricRecord,
    SpanRecord,
};
use swarm_torch_core::run_graph::GraphV1;

use super::bundle::{parse_manifest_v1_bytes, ManifestV1, MANIFEST_REL_PATH};
use super::cas::{
    committed_manifest_archive_rel_path, read_committed_head_v1,
    write_archived_generation_manifest_bytes, write_committed_head_v1, CommittedHeadV1,
    COMMITTED_HEAD_REL_PATH,
};
use super::lock::{BundleLockGuard, LockAcquisitionPolicy};
use super::{
    hex_lower, path_is_present_confined, read_bytes_bounded_confined,
    record_validation_error_to_io, RunArtifactBundle, MAX_MANIFEST_BYTES,
};

/// Snapshot persistence policy for DataOps state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotProfile {
    /// Rewrite snapshot JSON files on every DataOps mutation.
    Strict,
    /// Append deltas and compact snapshots every N DataOps mutations.
    Streaming { snapshot_every_n_writes: u64 },
}

impl SnapshotProfile {
    pub fn strict() -> Self {
        Self::Strict
    }

    pub fn streaming(snapshot_every_n_writes: u64) -> Self {
        Self::Streaming {
            snapshot_every_n_writes,
        }
    }
}

/// Manifest refresh policy for artifact writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestRefreshPolicy {
    /// Refresh only when explicitly finalized.
    FinalOnly,
    /// Refresh every N writes.
    IntervalN(u64),
    /// Refresh after every write.
    Always,
}

/// Combined write profile used by artifact sinks/sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArtifactWriteProfile {
    pub snapshot_profile: SnapshotProfile,
    pub manifest_policy: ManifestRefreshPolicy,
}

impl ArtifactWriteProfile {
    pub fn strict_final_only() -> Self {
        Self {
            snapshot_profile: SnapshotProfile::Strict,
            manifest_policy: ManifestRefreshPolicy::FinalOnly,
        }
    }
}

impl Default for ArtifactWriteProfile {
    fn default() -> Self {
        Self::strict_final_only()
    }
}

#[derive(Debug, Default)]
struct SinkState {
    write_count: u64,
    sealed: bool,
    generation: u64,
    lock_guard: Option<BundleLockGuard>,
}

/// Archived generation manifest that a `manifest.json`-rewriting sink path also overwrites
/// (`H-03`).
#[derive(Debug, Clone, Copy)]
enum ArchiveRewrite {
    /// Only `manifest.json` is rewritten.
    None,
    /// `checkpoints/manifests/gen_<G>.manifest.json` for this explicit generation is rewritten.
    Generation(u64),
    /// The committed head's archived generation manifest is rewritten and re-pinned.
    CommittedHead,
}

/// Thread-safe artifact sink (`ADR-0023` §2.1).
///
/// Every mutation runs under the in-process sink mutex and under the cross-process
/// `.bundle.lock` for its whole duration (data write plus any manifest refresh), with seal and
/// generation fencing. A sink built by [`Self::new_locked`] / [`Self::with_profile_locked`] (or
/// by [`super::DataOpsSession::create`] / [`super::DataOpsSession::open`]) owns `.bundle.lock`
/// from construction until it is sealed, so no other writer can interleave between its
/// mutations either (`H-03`).
#[derive(Debug)]
pub struct RunArtifactSink {
    bundle: RunArtifactBundle,
    profile: ArtifactWriteProfile,
    lock: Mutex<SinkState>,
}

impl swarm_torch_core::observe::RunEventEmitter for RunArtifactSink {
    type Error = io::Error;

    fn emit_span(&self, span: &SpanRecord) -> Result<(), Self::Error> {
        validate_span_record(span).map_err(record_validation_error_to_io)?;
        self.append_span(span)
    }

    fn emit_event(&self, event: &EventRecord) -> Result<(), Self::Error> {
        validate_event_record(event).map_err(record_validation_error_to_io)?;
        self.append_event(event)
    }

    fn emit_metric(&self, metric: &MetricRecord) -> Result<(), Self::Error> {
        validate_metric_record(metric).map_err(record_validation_error_to_io)?;
        self.append_metric(metric)
    }
}

impl RunArtifactSink {
    /// Create a sink that does not own `.bundle.lock` between mutations.
    ///
    /// Each mutation still acquires `.bundle.lock` (default [`LockAcquisitionPolicy`]) for its
    /// own duration, but another writer can take the lock and interleave between two mutations,
    /// and every mutation pays a lock acquisition.
    #[deprecated(
        note = "unlocked sink: `.bundle.lock` is held only per mutation, so another writer can interleave between mutations; use RunArtifactSink::new_locked (H-03)"
    )]
    pub fn new(bundle: RunArtifactBundle) -> Self {
        Self::unlocked(bundle, ArtifactWriteProfile::default())
    }

    /// Create a sink with an explicit write profile that does not own `.bundle.lock` between
    /// mutations (see [`Self::new`]).
    #[deprecated(
        note = "unlocked sink: `.bundle.lock` is held only per mutation, so another writer can interleave between mutations; use RunArtifactSink::with_profile_locked (H-03)"
    )]
    pub fn with_profile(bundle: RunArtifactBundle, profile: ArtifactWriteProfile) -> Self {
        Self::unlocked(bundle, profile)
    }

    /// Acquire `.bundle.lock` per `lock_policy` and create a sink that owns it until it is sealed
    /// ([`Self::seal`] / [`Self::seal_and_finalize`]) or dropped (`ADR-0023` §2.1, `H-03`).
    pub fn new_locked(
        bundle: RunArtifactBundle,
        lock_policy: LockAcquisitionPolicy,
    ) -> io::Result<Self> {
        Self::with_profile_locked(bundle, ArtifactWriteProfile::default(), lock_policy)
    }

    /// [`Self::new_locked`] with an explicit write profile.
    pub fn with_profile_locked(
        bundle: RunArtifactBundle,
        profile: ArtifactWriteProfile,
        lock_policy: LockAcquisitionPolicy,
    ) -> io::Result<Self> {
        let lock_guard = bundle.acquire_lock(lock_policy)?;
        Ok(Self::with_profile_and_lock(bundle, profile, lock_guard))
    }

    fn unlocked(bundle: RunArtifactBundle, profile: ArtifactWriteProfile) -> Self {
        Self {
            bundle,
            profile,
            lock: Mutex::new(SinkState::default()),
        }
    }

    pub(crate) fn with_profile_and_lock(
        bundle: RunArtifactBundle,
        profile: ArtifactWriteProfile,
        lock_guard: BundleLockGuard,
    ) -> Self {
        Self {
            bundle,
            profile,
            lock: Mutex::new(SinkState {
                write_count: 0,
                sealed: false,
                generation: 1,
                lock_guard: Some(lock_guard),
            }),
        }
    }

    pub fn bundle(&self) -> &RunArtifactBundle {
        &self.bundle
    }

    pub fn profile(&self) -> ArtifactWriteProfile {
        self.profile
    }

    /// Return whether this sink has been sealed (`ADR-0023` §2.1).
    pub fn is_sealed(&self) -> io::Result<bool> {
        let state = self.guard_any()?;
        Ok(state.sealed)
    }

    /// Return the current monotonic fencing generation of this sink (`ADR-0023` §2.1).
    pub fn generation(&self) -> io::Result<u64> {
        let state = self.guard_any()?;
        Ok(state.generation)
    }

    /// Return the monotonic lease nonce of the `.bundle.lock` guard owned by this sink, if any.
    #[cfg(test)]
    pub(crate) fn test_lock_lease_nonce(&self) -> Option<u64> {
        self.lock
            .lock()
            .ok()
            .and_then(|state| state.lock_guard.as_ref().map(BundleLockGuard::lease_nonce))
    }

    /// Seal the sink without re-writing the manifest, fencing off any further mutations
    /// from cloned `Arc<RunArtifactSink>` handles and releasing any held `.bundle.lock`.
    pub fn seal(&self) -> io::Result<u64> {
        let mut state = self.guard_unsealed()?;
        let next_gen = next_sink_generation(state.generation)?;
        state.sealed = true;
        state.generation = next_gen;
        let _ = state.lock_guard.take();
        Ok(next_gen)
    }

    /// Finalize (and optionally sign) `manifest.json` during an active round commit and archive the
    /// exact serialized manifest bytes for generation `generation` (`ST-04`).
    ///
    /// An unsigned call (`signer == None`) fails closed with `PermissionDenied`, before any
    /// effect, if it would replace or re-pin a signed manifest (`H-03`).
    ///
    /// Returns `(manifest, manifest_sha256_hex)`.
    pub(crate) fn finalize_checkpoint_manifest(
        &self,
        generation: u64,
        signer: Option<&KeyPair>,
    ) -> io::Result<(ManifestV1, String)> {
        let state = self.guard_unsealed()?;
        let _op_lock = self.mutation_lock(&state)?;
        self.prepare_manifest_rewrite(signer, ArchiveRewrite::Generation(generation))?;
        let (manifest, manifest_bytes, manifest_sha256) =
            self.bundle.finalize_manifest_with_sha256_unlocked(signer)?;
        write_archived_generation_manifest_bytes(
            self.bundle.run_dir(),
            generation,
            &manifest_bytes,
        )?;
        Ok((manifest, manifest_sha256))
    }

    /// Finalize (and optionally sign) `manifest.json`, seal the sink against any late writes
    /// from cloned `Arc<RunArtifactSink>` handles, and release any held `.bundle.lock`
    /// (`ADR-0023` §2.1, `W10-01`).
    ///
    /// Fails closed before any file is written or any sink state changes if the sink generation
    /// would overflow (`InvalidData`) or if an unsigned close (`signer == None`) would strip a
    /// signature from the active `manifest.json` or the `committed_head.json`-pinned manifest
    /// (`PermissionDenied`) (`H-03`).
    pub fn seal_and_finalize(&self, signer: Option<&KeyPair>) -> io::Result<(u64, ManifestV1)> {
        self.seal_and_finalize_after(signer, |_| Ok(()))
    }

    /// [`Self::seal_and_finalize`] that runs `writes` (for example the session's final snapshot
    /// flush) after every check passes and before `manifest.json` is finalized, in the same
    /// mutex hold and bundle-lock hold. `writes` gets no policy-driven manifest refresh, because
    /// the close finalizes the manifest right after (`H-03`).
    pub(crate) fn seal_and_finalize_after(
        &self,
        signer: Option<&KeyPair>,
        writes: impl FnOnce(&RunArtifactBundle) -> io::Result<()>,
    ) -> io::Result<(u64, ManifestV1)> {
        let mut state = self.guard_unsealed()?;
        // Prepare: overflow is rejected before the lock is taken or any file is written.
        let next_gen = next_sink_generation(state.generation)?;
        let _op_lock = self.mutation_lock(&state)?;
        // Validate: read the committed head and refuse an unsigned signature strip.
        let head = self.prepare_manifest_rewrite(signer, ArchiveRewrite::CommittedHead)?;
        // Commit.
        writes(&self.bundle)?;
        let (manifest, manifest_bytes, manifest_sha256) =
            self.bundle.finalize_manifest_with_sha256_unlocked(signer)?;
        // If `checkpoints/committed_head.json` exists, re-pin its `manifest_sha256` and archived
        // generation manifest to the newly finalized (possibly signed) bundle manifest so subsequent
        // strict checkpoint resume stays consistent with `manifest.json` (`ST-04`).
        if let Some(mut head) = head {
            write_archived_generation_manifest_bytes(
                self.bundle.run_dir(),
                head.generation,
                &manifest_bytes,
            )?;
            head.manifest_sha256 = manifest_sha256;
            write_committed_head_v1(self.bundle.run_dir(), &head)?;
        }
        state.sealed = true;
        state.generation = next_gen;
        let _ = state.lock_guard.take();
        Ok((next_gen, manifest))
    }

    /// Read-only check that an unsigned (`signer == None`) manifest rewrite, optionally also
    /// overwriting archived generation `archive_generation`, would not strip a signature. Run
    /// under the mutation lock with no file effect, so multi-step callers (coordinator round
    /// commits that debit DP budget and write CAS blobs before Step 3) can fail closed before
    /// their first effect; the finalize itself re-checks under its own hold (`H-03`).
    pub(crate) fn preflight_manifest_rewrite(
        &self,
        signer: Option<&KeyPair>,
        archive_generation: Option<u64>,
    ) -> io::Result<()> {
        let state = self.guard_unsealed()?;
        if signer.is_some() {
            return Ok(());
        }
        let _op_lock = self.mutation_lock(&state)?;
        let archive = archive_generation.map_or(ArchiveRewrite::None, ArchiveRewrite::Generation);
        self.prepare_manifest_rewrite(signer, archive).map(|_| ())
    }

    /// Read-only preflight for a sequence of `write_ops` [`Self::mutate`] calls, optionally
    /// followed by an unsigned manifest rewrite (`force_unsigned_manifest`). Checks seal state,
    /// `write_count` overflow, and whether any write or finalization would strip a signed
    /// manifest before the caller writes a single byte (`H-03`).
    pub(crate) fn preflight_writes(
        &self,
        write_ops: u64,
        force_unsigned_manifest: bool,
    ) -> io::Result<()> {
        let state = self.guard_unsealed()?;
        let end_write_count = state.write_count.checked_add(write_ops).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "sink write counter overflow")
        })?;
        let policy_refreshes = match self.profile.manifest_policy {
            ManifestRefreshPolicy::FinalOnly => false,
            ManifestRefreshPolicy::Always => write_ops > 0,
            ManifestRefreshPolicy::IntervalN(n) => {
                let period = n.max(1);
                (state.write_count / period) < (end_write_count / period)
            }
        };
        if force_unsigned_manifest || policy_refreshes {
            let _op_lock = self.mutation_lock(&state)?;
            self.prepare_manifest_rewrite(None, ArchiveRewrite::None)?;
        }
        Ok(())
    }

    /// Return the bundle lock covering one whole sink mutation: `None` when this sink already
    /// owns `.bundle.lock`, otherwise a freshly acquired guard that the caller must bind (as
    /// `_op_lock`, never `_`) until the mutation ends (`H-03`).
    fn mutation_lock(&self, state: &SinkState) -> io::Result<Option<BundleLockGuard>> {
        if state.lock_guard.is_some() {
            Ok(None)
        } else {
            self.bundle
                .acquire_lock(LockAcquisitionPolicy::default())
                .map(Some)
        }
    }

    /// Validate step shared by every sink path that rewrites `manifest.json` (`H-03`).
    ///
    /// Must run under the mutation lock and before any effect. For an unsigned rewrite it fails
    /// closed with `PermissionDenied` when the active `manifest.json`, the manifest pinned by
    /// `checkpoints/committed_head.json`, or an archived generation manifest this path would
    /// overwrite carries a signature, so an unsigned finalize never strips authentication. A
    /// manifest whose signature state cannot be established (unreadable or malformed, or a head
    /// pin matching neither the active nor the archived manifest) fails closed too.
    ///
    /// Returns the committed head whenever it was read (always for an unsigned rewrite or for
    /// [`ArchiveRewrite::CommittedHead`]); `None` if absent or not needed.
    fn prepare_manifest_rewrite(
        &self,
        signer: Option<&KeyPair>,
        archive: ArchiveRewrite,
    ) -> io::Result<Option<CommittedHeadV1>> {
        let run_dir = self.bundle.run_dir();
        let unsigned = signer.is_none();
        let head = if unsigned || matches!(archive, ArchiveRewrite::CommittedHead) {
            if path_is_present_confined(run_dir, Path::new(COMMITTED_HEAD_REL_PATH))? {
                Some(read_committed_head_v1(run_dir)?)
            } else {
                None
            }
        } else {
            None
        };
        if !unsigned {
            return Ok(head);
        }

        let active = read_manifest_if_present(run_dir, MANIFEST_REL_PATH)?;
        if let Some((manifest, _)) = active.as_ref() {
            reject_unsigned_rewrite_of_signed(MANIFEST_REL_PATH, manifest)?;
        }
        if let Some(head) = head.as_ref() {
            let pinned_is_active = active
                .as_ref()
                .is_some_and(|(_, sha)| *sha == head.manifest_sha256);
            if !pinned_is_active {
                let rel = committed_manifest_archive_rel_path(head.generation);
                match read_manifest_if_present(run_dir, &rel)? {
                    Some((pinned, sha)) if sha == head.manifest_sha256 => {
                        reject_unsigned_rewrite_of_signed(&rel, &pinned)?;
                    }
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "refusing unsigned manifest rewrite: {COMMITTED_HEAD_REL_PATH} pins manifest sha256 {} that matches neither {MANIFEST_REL_PATH} nor {rel}, so its signature state cannot be established (H-03)",
                                head.manifest_sha256
                            ),
                        ));
                    }
                }
            }
        }
        let rewritten_archive = match archive {
            ArchiveRewrite::None => None,
            ArchiveRewrite::Generation(generation) => Some(generation),
            ArchiveRewrite::CommittedHead => head.as_ref().map(|h| h.generation),
        };
        if let Some(generation) = rewritten_archive {
            let rel = committed_manifest_archive_rel_path(generation);
            if let Some((archived, _)) = read_manifest_if_present(run_dir, &rel)? {
                reject_unsigned_rewrite_of_signed(&rel, &archived)?;
            }
        }
        Ok(head)
    }

    /// Run one data mutation plus any policy-driven manifest refresh as a single
    /// prepare -> validate -> commit unit under the mutation lock (`H-03`).
    pub(crate) fn mutate(
        &self,
        write: impl FnOnce(&RunArtifactBundle) -> io::Result<()>,
    ) -> io::Result<()> {
        self.mutate_batch(1, false, write)
    }

    /// Run a batch of `write_ops` bundle mutations (optionally forcing an unsigned manifest
    /// refresh) as a single prepare -> validate -> commit unit under one continuous `self.lock`
    /// and `.bundle.lock` hold (`H-03`).
    ///
    /// Rejects sealed sinks, `write_count` overflow, or any unsigned manifest refresh over a
    /// signed active or `committed_head.json`-pinned manifest before invoking `writes`.
    pub(crate) fn mutate_batch(
        &self,
        write_ops: u64,
        force_unsigned_manifest: bool,
        writes: impl FnOnce(&RunArtifactBundle) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut state = self.guard_unsealed()?;
        // Prepare: counter arithmetic and the refresh decision, before the lock or any effect.
        let end_write_count = state.write_count.checked_add(write_ops).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "sink write counter overflow")
        })?;
        let policy_refreshes = match self.profile.manifest_policy {
            ManifestRefreshPolicy::FinalOnly => false,
            ManifestRefreshPolicy::Always => write_ops > 0,
            ManifestRefreshPolicy::IntervalN(n) => {
                let period = n.max(1);
                (state.write_count / period) < (end_write_count / period)
            }
        };
        let refresh = force_unsigned_manifest || policy_refreshes;
        let _op_lock = self.mutation_lock(&state)?;
        // Validate: any refresh is unsigned, so it must not strip a signature.
        if refresh {
            self.prepare_manifest_rewrite(None, ArchiveRewrite::None)?;
        }
        // Commit.
        writes(&self.bundle)?;
        state.write_count = end_write_count;
        if refresh {
            self.bundle.finalize_manifest_unlocked(None)?;
        }
        Ok(())
    }

    fn guard_any(&self) -> io::Result<std::sync::MutexGuard<'_, SinkState>> {
        self.lock
            .lock()
            .map_err(|_| io::Error::other("artifact sink mutex poisoned"))
    }

    fn guard_unsealed(&self) -> io::Result<std::sync::MutexGuard<'_, SinkState>> {
        let guard = self.guard_any()?;
        if guard.sealed {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "artifact sink for run {} is sealed (generation {})",
                    self.bundle.run_id(),
                    guard.generation
                ),
            ));
        }
        Ok(guard)
    }

    pub fn write_graph(&self, graph: &GraphV1) -> io::Result<()> {
        self.mutate(|bundle| bundle.write_graph_unlocked(graph))
    }

    pub fn append_span(&self, span: &SpanRecord) -> io::Result<()> {
        self.mutate(|bundle| bundle.append_span(span))
    }

    pub fn append_event(&self, event: &EventRecord) -> io::Result<()> {
        self.mutate(|bundle| bundle.append_event(event))
    }

    pub fn append_metric(&self, metric: &MetricRecord) -> io::Result<()> {
        self.mutate(|bundle| bundle.append_metric(metric))
    }

    pub fn append_materialization(&self, m: &MaterializationRecordV1) -> io::Result<()> {
        self.mutate(|bundle| bundle.append_materialization(m))
    }

    pub fn append_materialization_v2(&self, m: &MaterializationRecordV2) -> io::Result<()> {
        self.mutate(|bundle| bundle.append_materialization_v2(m))
    }

    pub fn append_registry_update(&self, dataset: &DatasetEntryV1) -> io::Result<()> {
        self.mutate(|bundle| bundle.append_registry_update(dataset))
    }

    pub fn rewrite_registry_updates(&self, entries: &[DatasetEntryV1]) -> io::Result<()> {
        self.mutate(|bundle| bundle.rewrite_registry_updates(entries))
    }

    pub fn append_lineage_edge_update(&self, edge: &LineageEdgeV1) -> io::Result<()> {
        self.mutate(|bundle| bundle.append_lineage_edge_update(edge))
    }

    pub fn write_dataset_registry(&self, r: &DatasetRegistryV1) -> io::Result<()> {
        self.mutate(|bundle| bundle.write_dataset_registry(r))
    }

    pub fn write_dataset_lineage(&self, l: &DatasetLineageV1) -> io::Result<()> {
        self.mutate(|bundle| bundle.write_dataset_lineage(l))
    }

    /// Recompute and write an unsigned `manifest.json` under the mutation lock.
    ///
    /// Fails closed with `PermissionDenied`, before any effect, if the active or
    /// `committed_head.json`-pinned manifest is signed (`H-03`); use
    /// [`Self::seal_and_finalize`] with the signer instead.
    pub fn finalize_manifest(&self) -> io::Result<()> {
        self.finalize_manifest_after(|_| Ok(()))
    }

    /// [`Self::finalize_manifest`] that runs `writes` (for example a session snapshot flush)
    /// after the signature-strip check passes and before the unsigned manifest is written, in
    /// the same mutex hold and bundle-lock hold (`H-03`).
    pub(crate) fn finalize_manifest_after(
        &self,
        writes: impl FnOnce(&RunArtifactBundle) -> io::Result<()>,
    ) -> io::Result<()> {
        let state = self.guard_unsealed()?;
        let _op_lock = self.mutation_lock(&state)?;
        self.prepare_manifest_rewrite(None, ArchiveRewrite::None)?;
        writes(&self.bundle)?;
        self.bundle.finalize_manifest_unlocked(None).map(|_| ())
    }

    pub fn validate_manifest(&self) -> io::Result<()> {
        let _g = self.guard_any()?;
        self.bundle.validate_manifest()
    }
}

/// Checked successor of the sink fencing generation (`ADR-0023` §2.1, `H-03`).
fn next_sink_generation(current: u64) -> io::Result<u64> {
    current.checked_add(1).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "sink generation counter overflow",
        )
    })
}

/// Read `run_dir/rel` through the canonical bounded manifest parser, returning the parsed
/// manifest and the SHA-256 of its original bytes, or `None` if the file is absent (`H-03`).
fn read_manifest_if_present(run_dir: &Path, rel: &str) -> io::Result<Option<(ManifestV1, String)>> {
    let bytes = match read_bytes_bounded_confined(run_dir, Path::new(rel), MAX_MANIFEST_BYTES) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let manifest = parse_manifest_v1_bytes(&bytes).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "refusing unsigned manifest rewrite: cannot establish whether {rel} is signed: {e} (H-03)"
            ),
        )
    })?;
    Ok(Some((manifest, hex_lower(&Sha256::digest(&bytes)))))
}

/// Reject an unsigned rewrite of a signed manifest with `PermissionDenied` (`H-03`).
fn reject_unsigned_rewrite_of_signed(rel: &str, manifest: &ManifestV1) -> io::Result<()> {
    if manifest.signature.is_some() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing unsigned manifest rewrite: {rel} is signed and would lose its authentication; finalize with the signer instead (H-03)"
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use swarm_torch_core::observe::{AttrMap, MetricRecord, RunId, TraceId};

    use crate::artifacts::test_support::snapshot_dir;
    use crate::artifacts::{BundleLockError, TrustPolicy, COMMITTED_HEAD_SCHEMA_V1};

    fn temp_base(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "swarm_torch_sink_{prefix}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        base
    }

    fn metric(name: &str) -> MetricRecord {
        MetricRecord {
            schema_version: 1,
            ts_unix_nanos: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: None,
            name: name.to_string(),
            value: 0.1,
            unit: None,
            attrs: AttrMap::new(),
        }
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        hex_lower(&Sha256::digest(bytes))
    }

    fn read_rel(run_dir: &Path, rel: &str) -> Vec<u8> {
        fs::read(run_dir.join(rel)).unwrap()
    }

    fn always_profile() -> ArtifactWriteProfile {
        ArtifactWriteProfile {
            snapshot_profile: SnapshotProfile::Strict,
            manifest_policy: ManifestRefreshPolicy::Always,
        }
    }

    fn write_test_head(run_dir: &Path, run_id: RunId, generation: u64, manifest_sha256: &str) {
        write_committed_head_v1(
            run_dir,
            &CommittedHeadV1 {
                schema_version: COMMITTED_HEAD_SCHEMA_V1,
                run_id,
                generation,
                round_id: generation,
                manifest_sha256: manifest_sha256.to_string(),
                resume_state_cas_uri: format!("cas://sha256/{}", "ab".repeat(32)),
                committed_unix_nanos: 1,
            },
        )
        .unwrap();
    }

    fn set_counters(sink: &RunArtifactSink, generation: u64, write_count: u64) {
        let mut state = sink.lock.lock().unwrap();
        state.generation = generation;
        state.write_count = write_count;
    }

    fn assert_kind<T: core::fmt::Debug>(result: io::Result<T>, kind: io::ErrorKind) -> io::Error {
        let err = result.unwrap_err();
        assert_eq!(err.kind(), kind, "unexpected error: {err}");
        err
    }

    #[test]
    fn sink_seal_and_seal_and_finalize_fail_closed_on_generation_overflow_without_mutating_sealed()
    {
        let base = temp_base("overflow");
        let run_id = RunId::from_bytes([0xE4; 16]);
        let bundle = RunArtifactBundle::create(&base, run_id).unwrap();
        let sink = RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();

        set_counters(&sink, u64::MAX, 0);
        assert_kind(sink.seal(), io::ErrorKind::InvalidData);
        assert!(!sink.is_sealed().unwrap());
        assert_eq!(sink.generation().unwrap(), u64::MAX);

        assert_kind(sink.seal_and_finalize(None), io::ErrorKind::InvalidData);
        assert!(!sink.is_sealed().unwrap());
        assert_eq!(sink.generation().unwrap(), u64::MAX);

        set_counters(&sink, 1, u64::MAX);
        assert_kind(
            sink.append_metric(&metric("loss")),
            io::ErrorKind::InvalidData,
        );

        let _ = fs::remove_dir_all(&base);
    }

    /// `H-03` (state `17B-4a-2`): an unsigned finalize never strips a signature from the active or
    /// `committed_head.json`-pinned manifest, and every overflow fails before any effect.
    #[test]
    fn t_sink_seal_none_cannot_strip_signed_committed_head_and_overflow_touches_zero_files() {
        let base = temp_base("h03_strip_overflow");
        let signer = KeyPair::from_seed([0xA7; 32]).unwrap();
        let strict = TrustPolicy::strict_with_key(*signer.public_key());
        let archive0 = committed_manifest_archive_rel_path(0);

        // (a1) Signed manifest.json, no committed head.
        {
            let run_id = RunId::from_bytes([0xA1; 16]);
            let bundle = RunArtifactBundle::create(base.join("a1"), run_id).unwrap();
            bundle.finalize_signed_manifest(&signer).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            let sink =
                RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();
            let manifest_before = read_rel(&run_dir, MANIFEST_REL_PATH);
            let before = snapshot_dir(&run_dir);

            assert_kind(
                sink.seal_and_finalize(None),
                io::ErrorKind::PermissionDenied,
            );
            // Every sibling unsigned rewrite path fails closed the same way.
            assert_kind(sink.finalize_manifest(), io::ErrorKind::PermissionDenied);
            assert_kind(
                sink.finalize_checkpoint_manifest(1, None),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(read_rel(&run_dir, MANIFEST_REL_PATH), manifest_before);
            assert!(!run_dir.join(COMMITTED_HEAD_REL_PATH).exists());
            assert!(!sink.is_sealed().unwrap());
            assert_eq!(sink.generation().unwrap(), 1);

            // (c) Signed re-finalization still works and stays strictly verifiable.
            sink.append_metric(&metric("after_signed")).unwrap();
            let (generation, manifest) = sink.seal_and_finalize(Some(&signer)).unwrap();
            assert_eq!(generation, 2);
            assert!(manifest.signature.is_some());
            assert_ne!(read_rel(&run_dir, MANIFEST_REL_PATH), manifest_before);
            let verified = RunArtifactBundle::open(&run_dir)
                .unwrap()
                .verify_and_load(&strict)
                .unwrap();
            assert!(verified.is_strict_verified());
        }

        // (a2) Signed manifest.json pinned by `committed_head.json` (active == pinned).
        {
            let run_id = RunId::from_bytes([0xA2; 16]);
            let bundle = RunArtifactBundle::create(base.join("a2"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            let sink =
                RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();
            let (_, pinned_sha) = sink.finalize_checkpoint_manifest(0, Some(&signer)).unwrap();
            write_test_head(&run_dir, run_id, 0, &pinned_sha);
            let manifest_before = read_rel(&run_dir, MANIFEST_REL_PATH);
            let archive_before = read_rel(&run_dir, &archive0);
            let head_before = read_rel(&run_dir, COMMITTED_HEAD_REL_PATH);
            let before = snapshot_dir(&run_dir);

            assert_kind(
                sink.seal_and_finalize(None),
                io::ErrorKind::PermissionDenied,
            );
            assert_kind(sink.finalize_manifest(), io::ErrorKind::PermissionDenied);
            assert_kind(
                sink.finalize_checkpoint_manifest(1, None),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(read_rel(&run_dir, MANIFEST_REL_PATH), manifest_before);
            assert_eq!(read_rel(&run_dir, &archive0), archive_before);
            assert_eq!(read_rel(&run_dir, COMMITTED_HEAD_REL_PATH), head_before);
            assert!(!sink.is_sealed().unwrap());

            // (c) Signed re-finalization re-pins the head exactly as before (17B-4b unchanged).
            sink.append_metric(&metric("post_checkpoint")).unwrap();
            let (generation, manifest) = sink.seal_and_finalize(Some(&signer)).unwrap();
            assert_eq!(generation, 2);
            assert!(manifest.signature.is_some());
            let manifest_after = read_rel(&run_dir, MANIFEST_REL_PATH);
            assert_ne!(manifest_after, manifest_before);
            let head = read_committed_head_v1(&run_dir).unwrap();
            assert_eq!(head.generation, 0);
            assert_eq!(head.manifest_sha256, sha256_hex(&manifest_after));
            assert_eq!(read_rel(&run_dir, &archive0), manifest_after);
        }

        // (a3) Head pins a signed archived manifest while manifest.json was rewritten unsigned
        // out of band: the pinned manifest alone must still block the strip.
        {
            let run_id = RunId::from_bytes([0xA3; 16]);
            let bundle = RunArtifactBundle::create(base.join("a3"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            {
                let sink =
                    RunArtifactSink::new_locked(bundle.clone(), LockAcquisitionPolicy::FailFast)
                        .unwrap();
                let (_, pinned_sha) = sink.finalize_checkpoint_manifest(0, Some(&signer)).unwrap();
                write_test_head(&run_dir, run_id, 0, &pinned_sha);
            }
            bundle.finalize_manifest().unwrap();
            let sink =
                RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();
            let manifest_before = read_rel(&run_dir, MANIFEST_REL_PATH);
            let archive_before = read_rel(&run_dir, &archive0);
            let head_before = read_rel(&run_dir, COMMITTED_HEAD_REL_PATH);
            assert_ne!(sha256_hex(&manifest_before), sha256_hex(&archive_before));
            let before = snapshot_dir(&run_dir);

            let err = assert_kind(
                sink.seal_and_finalize(None),
                io::ErrorKind::PermissionDenied,
            );
            assert!(err.to_string().contains(&archive0), "{err}");
            assert_kind(sink.finalize_manifest(), io::ErrorKind::PermissionDenied);
            assert_kind(
                sink.finalize_checkpoint_manifest(1, None),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(read_rel(&run_dir, MANIFEST_REL_PATH), manifest_before);
            assert_eq!(read_rel(&run_dir, &archive0), archive_before);
            assert_eq!(read_rel(&run_dir, COMMITTED_HEAD_REL_PATH), head_before);
            assert!(!sink.is_sealed().unwrap());
        }

        // (a4) A head pin matching neither manifest.json nor its archive cannot prove the
        // pinned manifest unsigned: fail closed with zero effect; the signed path is unchanged.
        {
            let run_id = RunId::from_bytes([0xA4; 16]);
            let bundle = RunArtifactBundle::create(base.join("a4"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            write_test_head(&run_dir, run_id, 7, &"11".repeat(32));
            let sink =
                RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();
            let before = snapshot_dir(&run_dir);
            assert_kind(sink.seal_and_finalize(None), io::ErrorKind::InvalidData);
            assert_eq!(snapshot_dir(&run_dir), before);
            let (_, manifest) = sink.seal_and_finalize(Some(&signer)).unwrap();
            assert!(manifest.signature.is_some());
        }

        // (a5) Policy-driven unsigned refreshes are validated before the data write.
        {
            let run_id = RunId::from_bytes([0xA5; 16]);
            let bundle = RunArtifactBundle::create(base.join("a5"), run_id).unwrap();
            bundle.finalize_signed_manifest(&signer).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            {
                let sink = RunArtifactSink::with_profile_locked(
                    bundle.clone(),
                    always_profile(),
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let before = snapshot_dir(&run_dir);
                assert_kind(
                    sink.append_metric(&metric("always")),
                    io::ErrorKind::PermissionDenied,
                );
                assert_eq!(snapshot_dir(&run_dir), before);
            }
            let sink = RunArtifactSink::with_profile_locked(
                bundle,
                ArtifactWriteProfile {
                    snapshot_profile: SnapshotProfile::Strict,
                    manifest_policy: ManifestRefreshPolicy::IntervalN(2),
                },
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            // Boundary: write 1 does not refresh and proceeds; write 2 would refresh and is
            // refused before its append.
            sink.append_metric(&metric("interval_1")).unwrap();
            let metrics_after_first = read_rel(&run_dir, "metrics.ndjson");
            let before = snapshot_dir(&run_dir);
            assert_kind(
                sink.append_metric(&metric("interval_2")),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(read_rel(&run_dir, "metrics.ndjson"), metrics_after_first);
        }

        // (b) Generation and write counters at u64::MAX: every path fails before any effect.
        {
            let run_id = RunId::from_bytes([0xB1; 16]);
            let bundle = RunArtifactBundle::create(base.join("b"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            {
                let sink =
                    RunArtifactSink::new_locked(bundle.clone(), LockAcquisitionPolicy::FailFast)
                        .unwrap();
                let (_, pinned_sha) = sink.finalize_checkpoint_manifest(0, None).unwrap();
                write_test_head(&run_dir, run_id, 0, &pinned_sha);
            }

            // Unlocked sink: the overflow is rejected before even the per-mutation lock
            // acquisition, which would rewrite `.bundle.lock`.
            #[allow(deprecated)]
            let unlocked = RunArtifactSink::with_profile(bundle.clone(), always_profile());
            set_counters(&unlocked, u64::MAX, 0);
            let before = snapshot_dir(&run_dir);
            assert!(before[crate::artifacts::BUNDLE_LOCK_FILE_NAME].3.is_some());
            assert_kind(unlocked.seal_and_finalize(None), io::ErrorKind::InvalidData);
            assert_kind(
                unlocked.seal_and_finalize(Some(&signer)),
                io::ErrorKind::InvalidData,
            );
            assert_kind(unlocked.seal(), io::ErrorKind::InvalidData);
            set_counters(&unlocked, 0, u64::MAX);
            assert_kind(
                unlocked.append_metric(&metric("overflow")),
                io::ErrorKind::InvalidData,
            );
            assert_kind(
                unlocked.write_graph(&GraphV1::default()),
                io::ErrorKind::InvalidData,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert!(!unlocked.is_sealed().unwrap());
            drop(unlocked);

            // Locked sink (the session shape): same zero-effect guarantee.
            let sink = RunArtifactSink::with_profile_locked(
                bundle,
                always_profile(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            set_counters(&sink, u64::MAX, 0);
            let before = snapshot_dir(&run_dir);
            assert_kind(sink.seal_and_finalize(None), io::ErrorKind::InvalidData);
            assert_kind(
                sink.seal_and_finalize(Some(&signer)),
                io::ErrorKind::InvalidData,
            );
            assert_kind(sink.seal(), io::ErrorKind::InvalidData);
            set_counters(&sink, 1, u64::MAX);
            assert_kind(
                sink.append_metric(&metric("overflow")),
                io::ErrorKind::InvalidData,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert!(!sink.is_sealed().unwrap());

            // (c) Boundary on an unsigned bundle: an Always-policy unsigned refresh still works,
            // and generation u64::MAX - 1 seals to u64::MAX, re-pinning the head as today.
            set_counters(&sink, u64::MAX - 1, 0);
            sink.append_metric(&metric("unsigned_ok")).unwrap();
            sink.validate_manifest().unwrap();
            let (generation, manifest) = sink.seal_and_finalize(None).unwrap();
            assert_eq!(generation, u64::MAX);
            assert!(manifest.signature.is_none());
            let manifest_after = read_rel(&run_dir, MANIFEST_REL_PATH);
            let head = read_committed_head_v1(&run_dir).unwrap();
            assert_eq!(head.manifest_sha256, sha256_hex(&manifest_after));
            assert_eq!(read_rel(&run_dir, &archive0), manifest_after);
            assert_kind(sink.seal(), io::ErrorKind::PermissionDenied);
        }

        let _ = fs::remove_dir_all(&base);
    }

    /// `H-03` (state `17B-4a-2`): a second writer cannot interleave a sink mutation.
    #[test]
    fn t_sink_mutation_holds_bundle_lock_and_second_writer_cannot_interleave() {
        let base = temp_base("h03_lock_ownership");

        // A locked sink owns `.bundle.lock` across mutations until sealed.
        {
            let run_id = RunId::from_bytes([0xC1; 16]);
            let bundle = RunArtifactBundle::create(base.join("locked"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            let sink =
                RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();
            sink.append_metric(&metric("first")).unwrap();
            let probe_dir = run_dir.clone();
            let second_writer_busy = std::thread::spawn(move || {
                matches!(
                    BundleLockGuard::acquire(&probe_dir, LockAcquisitionPolicy::FailFast),
                    Err(BundleLockError::BundleBusy { .. })
                )
            })
            .join()
            .unwrap();
            assert!(second_writer_busy);
            assert_kind(
                RunArtifactSink::new_locked(
                    RunArtifactBundle::open(&run_dir).unwrap(),
                    LockAcquisitionPolicy::FailFast,
                ),
                io::ErrorKind::WouldBlock,
            );
            sink.append_metric(&metric("second")).unwrap();
            sink.seal().unwrap();
            drop(BundleLockGuard::acquire(&run_dir, LockAcquisitionPolicy::FailFast).unwrap());
        }

        // An unlocked sink holds the lock for the whole data write plus manifest refresh.
        let run_id = RunId::from_bytes([0xC2; 16]);
        let bundle = RunArtifactBundle::create(base.join("unlocked"), run_id).unwrap();
        let run_dir = bundle.run_dir().to_path_buf();
        #[allow(deprecated)]
        let sink = RunArtifactSink::with_profile(bundle, always_profile());
        let probe_dir = run_dir.clone();
        sink.mutate(|bundle| {
            let busy_mid_mutation = std::thread::spawn(move || {
                matches!(
                    BundleLockGuard::acquire(&probe_dir, LockAcquisitionPolicy::FailFast),
                    Err(BundleLockError::BundleBusy { .. })
                )
            })
            .join()
            .unwrap();
            assert!(
                busy_mid_mutation,
                "second writer acquired the lock mid-mutation"
            );
            bundle.append_metric(&metric("probed"))
        })
        .unwrap();
        sink.validate_manifest().unwrap();
        drop(BundleLockGuard::acquire(&run_dir, LockAcquisitionPolicy::FailFast).unwrap());

        // A second writer holding the lock blocks an unlocked-sink mutation before any effect
        // (previously the append landed unlocked and only the refresh contended).
        let held = BundleLockGuard::acquire(&run_dir, LockAcquisitionPolicy::FailFast).unwrap();
        let before = snapshot_dir(&run_dir);
        assert_kind(
            sink.append_metric(&metric("blocked")),
            io::ErrorKind::WouldBlock,
        );
        assert_kind(sink.finalize_manifest(), io::ErrorKind::WouldBlock);
        assert_eq!(snapshot_dir(&run_dir), before);
        drop(held);
        sink.append_metric(&metric("after_release")).unwrap();
        sink.validate_manifest().unwrap();

        let _ = fs::remove_dir_all(&base);
    }

    /// `H-03` (state `17B-4a-2` T-Agent Finding 4): corrupt/duplicate-key `manifest.json` fails
    /// closed with `InvalidData` and zero effect on unsigned rewrites; standalone
    /// `ArchiveRewrite::Generation(G)` guards a signed `gen_G.manifest.json` even when active
    /// `manifest.json` is unsigned and `committed_head.json` is absent; `IntervalN(0)` and
    /// `IntervalN(1)` refresh on every write and fail closed before the first write on signed
    /// bundles.
    #[test]
    fn t_sink_corrupt_manifest_standalone_archive_and_interval_zero_one_boundaries() {
        let base = temp_base("h03_sink_extra_boundaries");
        let signer = KeyPair::from_seed([0x55; 32]).unwrap();

        // 1. Corrupt JSON manifest.json fails closed with InvalidData and zero file changes.
        {
            let run_id = RunId::from_bytes([0xE1; 16]);
            let bundle = RunArtifactBundle::create(base.join("corrupt"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            fs::write(run_dir.join(MANIFEST_REL_PATH), b"{not-valid-json").unwrap();
            let sink = RunArtifactSink::with_profile_locked(
                bundle,
                always_profile(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let before = snapshot_dir(&run_dir);
            assert_kind(sink.finalize_manifest(), io::ErrorKind::InvalidData);
            assert_kind(sink.seal_and_finalize(None), io::ErrorKind::InvalidData);
            assert_kind(
                sink.append_metric(&metric("corrupt")),
                io::ErrorKind::InvalidData,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert!(!sink.is_sealed().unwrap());
        }

        // 2. Duplicate-key manifest.json (rejected by canonical parser) also fails closed with
        //    InvalidData and zero effect on unsigned rewrite.
        {
            let run_id = RunId::from_bytes([0xE2; 16]);
            let bundle = RunArtifactBundle::create(base.join("dup_key"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            let raw = fs::read_to_string(run_dir.join(MANIFEST_REL_PATH)).unwrap();
            let dup = raw.replacen(
                "\"schema_version\": 1,",
                "\"schema_version\": 1, \"schema_version\": 1,",
                1,
            );
            assert_ne!(dup, raw);
            fs::write(run_dir.join(MANIFEST_REL_PATH), dup).unwrap();
            let sink =
                RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();
            let before = snapshot_dir(&run_dir);
            assert_kind(sink.finalize_manifest(), io::ErrorKind::InvalidData);
            assert_kind(sink.seal_and_finalize(None), io::ErrorKind::InvalidData);
            assert_eq!(snapshot_dir(&run_dir), before);
        }

        // 3. Standalone ArchiveRewrite::Generation(G): active manifest.json is unsigned and
        //    committed_head.json does NOT exist, yet checkpoints/manifests/gen_3.manifest.json
        //    is signed -> finalize_checkpoint_manifest(3, None) fails closed with PermissionDenied
        //    and zero effect, while generation 4 (unsigned/absent) still succeeds.
        {
            let run_id = RunId::from_bytes([0xE3; 16]);
            let bundle = RunArtifactBundle::create(base.join("standalone_arch"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            {
                let sink =
                    RunArtifactSink::new_locked(bundle.clone(), LockAcquisitionPolicy::FailFast)
                        .unwrap();
                let _ = sink.finalize_checkpoint_manifest(3, Some(&signer)).unwrap();
            }
            // Overwrite active manifest.json unsigned and ensure no committed_head.json exists.
            bundle.finalize_manifest().unwrap();
            assert!(!run_dir.join(COMMITTED_HEAD_REL_PATH).exists());

            let sink =
                RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();
            let before = snapshot_dir(&run_dir);
            let err = assert_kind(
                sink.finalize_checkpoint_manifest(3, None),
                io::ErrorKind::PermissionDenied,
            );
            assert!(
                err.to_string()
                    .contains(&committed_manifest_archive_rel_path(3)),
                "{err}"
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            // Distinct un-signed archive slot (gen 4) is unaffected.
            let (m4, _) = sink.finalize_checkpoint_manifest(4, None).unwrap();
            assert!(m4.signature.is_none());
        }

        // 4. IntervalN(0) and IntervalN(1) both clamp period to 1, refresh on every write for
        //    unsigned bundles, and reject write #1 before touching disk on signed bundles.
        for (idx, interval) in [0u64, 1u64].into_iter().enumerate() {
            let run_id = RunId::from_bytes([0xE4 + (idx as u8); 16]);
            let bundle =
                RunArtifactBundle::create(base.join(format!("interval_{interval}")), run_id)
                    .unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            let profile = ArtifactWriteProfile {
                snapshot_profile: SnapshotProfile::Strict,
                manifest_policy: ManifestRefreshPolicy::IntervalN(interval),
            };
            {
                let sink = RunArtifactSink::with_profile_locked(
                    bundle.clone(),
                    profile,
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                sink.append_metric(&metric("unsigned_first")).unwrap();
                sink.validate_manifest().unwrap();
                sink.seal_and_finalize(Some(&signer)).unwrap();
            }
            let sink = RunArtifactSink::with_profile_locked(
                bundle,
                profile,
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let before = snapshot_dir(&run_dir);
            assert_kind(
                sink.append_metric(&metric("signed_first")),
                io::ErrorKind::PermissionDenied,
            );
            assert_eq!(snapshot_dir(&run_dir), before);
        }

        let _ = fs::remove_dir_all(&base);
    }
}
