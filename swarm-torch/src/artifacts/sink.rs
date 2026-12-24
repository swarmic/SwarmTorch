use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::Mutex;

use sha2::{Digest, Sha256};
use swarm_torch_core::crypto::KeyPair;
use swarm_torch_core::dataops::{
    DatasetEntryV1, DatasetLineageV1, DatasetRegistryV1, LineageEdgeV1, MaterializationRecordV1,
    MaterializationRecordV2,
};
use swarm_torch_core::dp::{DpMechanismProfileV1, RdpAccountantV1, VerifiedDpMechanismRoundV1};
use swarm_torch_core::observe::{
    validate_event_record, validate_metric_record, validate_span_record, EventRecord, MetricRecord,
    RunId, SpanRecord,
};
use swarm_torch_core::run_graph::GraphV1;
use swarm_torch_core::traits::{OptimizerStateSnapshotV1, SwarmModel};

use super::bundle::{parse_manifest_v1_bytes, ManifestV1, MANIFEST_REL_PATH};
use super::cas::{
    committed_manifest_archive_rel_path, put_cas_bytes, put_cclip_center_v1, put_checkpoint_model,
    put_coordinator_resume_state_v2, put_historical_anchors_v1, put_optimizer_state_snapshot_v1,
    put_safetensors_checkpoint_v1, put_safetensors_checkpoint_with_layout_v1,
    read_committed_head_v1, write_archived_generation_manifest_bytes, write_committed_head_v1,
    write_round_resume_state, CheckpointContentDigestV1, CommittedHeadV1, CoordinatorResumeStateV2,
    RoundResumeStateV1, COMMITTED_HEAD_REL_PATH,
};
use super::dp_ledger::{
    append_dp_release_record_v2_durable, migrate_legacy_v1_dp_ledger_to_v2,
    pre_release_debit_dp_accountant, pre_release_debit_verified_dp_accountant,
    project_dp_debit_authorization_v2_durable, read_validated_dp_ledger_v2, CryptoErrorOrIo,
    DpDebitAuthorizationV1, DpLedgerEntryV2,
};
use super::io::DurabilityPolicyV1;
use super::lock::{BundleLockGuard, BundleWriteCap, LockAcquisitionPolicy};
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

/// Thread-safe artifact sink (`ADR-0023` §2.1, `REV-01`, `REV-16`).
///
/// Every `RunArtifactSink` owns an identity-verified cross-process `.bundle.lock` guard from
/// construction (`Self::create_locked`, `Self::new_locked`, `Self::with_profile_locked`, or
/// [`super::DataOpsSession::create`] / [`super::DataOpsSession::open`]) until it is sealed or
/// dropped. Every mutation executes under the in-process sink mutex AND a bundle-scoped
/// `BundleWriteCap` minted from that owned lock guard, with seal and generation fencing.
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
    /// Exclusively create a new run bundle at `<base>/runs/<run_id>/`, retain its `.bundle.lock`
    /// without releasing it, and return a locked [`RunArtifactSink`] (`H-03`, `REV-01`, `REV-15`).
    pub fn create_locked(
        base: impl AsRef<Path>,
        run_id: RunId,
        profile: ArtifactWriteProfile,
        lock_policy: LockAcquisitionPolicy,
    ) -> io::Result<Self> {
        let (bundle, lock_guard) = RunArtifactBundle::create_locked(base, run_id, lock_policy)?;
        Self::with_profile_and_lock(bundle, profile, lock_guard)
    }

    /// Acquire `.bundle.lock` per `lock_policy` and create a sink that owns it until it is sealed
    /// ([`Self::seal`] / [`Self::seal_and_finalize`]) or dropped (`ADR-0023` §2.1, `H-03`, `REV-01`).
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
        Self::with_profile_and_lock(bundle, profile, lock_guard)
    }

    /// Construct a locked sink from an existing bundle and lock guard, verifying that `lock_guard`
    /// actually locks `bundle.run_dir()` (`REV-01`, `REV-16`), and that the folder still holds the
    /// run that `bundle` was opened for.
    pub(crate) fn with_profile_and_lock(
        bundle: RunArtifactBundle,
        profile: ArtifactWriteProfile,
        lock_guard: BundleLockGuard,
    ) -> io::Result<Self> {
        lock_guard.verify_matches_run_dir(bundle.run_dir())?;
        let found = RunArtifactBundle::open(bundle.run_dir())?.run_id();
        if found != bundle.run_id() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{} now holds run {found}, not run {}",
                    bundle.run_dir().display(),
                    bundle.run_id()
                ),
            ));
        }
        Ok(Self {
            bundle,
            profile,
            lock: Mutex::new(SinkState {
                write_count: 0,
                sealed: false,
                generation: 1,
                lock_guard: Some(lock_guard),
            }),
        })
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
        let cap = self.write_cap(&state)?;
        self.prepare_manifest_rewrite(signer, ArchiveRewrite::Generation(generation))?;
        let (manifest, manifest_bytes, manifest_sha256) = self
            .bundle
            .finalize_manifest_with_sha256_unlocked(&cap, signer)?;
        write_archived_generation_manifest_bytes(
            &cap,
            self.bundle.run_dir(),
            generation,
            &manifest_bytes,
        )?;
        Ok((manifest, manifest_sha256))
    }

    /// Persist `checkpoints/committed_head.json` under the sink mutex and owned [`BundleWriteCap`]
    /// (`REV-01`, `REV-16`).
    pub(crate) fn write_committed_head_v1(&self, head: &CommittedHeadV1) -> io::Result<()> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        write_committed_head_v1(&cap, self.bundle.run_dir(), head)
    }

    /// Persist `checkpoints/round_resume_state.json` under the sink mutex and owned
    /// [`BundleWriteCap`] (`REV-01`, `REV-16`).
    pub(crate) fn write_round_resume_state(&self, resume: &RoundResumeStateV1) -> io::Result<()> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        write_round_resume_state(&cap, self.bundle.run_dir(), resume)
    }

    /// Serialize `model` and publish it to `blobs/sha256/<hex>` under the sink mutex and owned
    /// `BundleWriteCap` (`REV-01`, `REV-16`).
    pub fn put_checkpoint_model<M: SwarmModel>(
        &self,
        model: &M,
    ) -> io::Result<(CheckpointContentDigestV1, String, u64)> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        put_checkpoint_model(&cap, self.bundle.run_dir(), model)
    }

    /// Store a graph node's output bytes as a write-once CAS blob under the sink mutex and owned
    /// `BundleWriteCap`. Returns the SHA-256 in hex, the URI and the length.
    pub(crate) fn put_cas_bytes(&self, bytes: &[u8]) -> io::Result<(String, String, u64)> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        put_cas_bytes(&cap, self.bundle.run_dir(), bytes)
    }

    /// Persist [`OptimizerStateSnapshotV1`] into write-once CAS storage under the sink mutex and
    /// owned `BundleWriteCap` (`REV-01`, `REV-16`).
    pub fn put_optimizer_state_snapshot_v1(
        &self,
        snapshot: &OptimizerStateSnapshotV1,
    ) -> io::Result<(CheckpointContentDigestV1, String, u64)> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        put_optimizer_state_snapshot_v1(&cap, self.bundle.run_dir(), snapshot)
    }

    /// Persist a CenteredClipping center vector into write-once CAS storage under the sink mutex
    /// and owned `BundleWriteCap` (`REV-01`, `REV-16`).
    pub fn put_cclip_center_v1(
        &self,
        center: &[f32],
    ) -> io::Result<(CheckpointContentDigestV1, String, u64)> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        put_cclip_center_v1(&cap, self.bundle.run_dir(), center)
    }

    /// Persist bounded historical parameter anchors into write-once CAS storage under the sink
    /// mutex and owned `BundleWriteCap` (`REV-01`, `REV-16`).
    pub fn put_historical_anchors_v1(
        &self,
        anchors: &BTreeMap<u64, Vec<f32>>,
    ) -> io::Result<(CheckpointContentDigestV1, String, u64)> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        put_historical_anchors_v1(&cap, self.bundle.run_dir(), anchors)
    }

    /// Persist [`CoordinatorResumeStateV2`] into write-once CAS storage under the sink mutex and
    /// owned `BundleWriteCap` (`REV-01`, `REV-16`).
    pub fn put_coordinator_resume_state_v2(
        &self,
        resume_state: &CoordinatorResumeStateV2,
    ) -> io::Result<(CheckpointContentDigestV1, String, u64)> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        put_coordinator_resume_state_v2(&cap, self.bundle.run_dir(), resume_state)
    }

    /// Export `model` as a `SwarmTorchCheckpointV1` SafeTensors v1 binary payload into write-once
    /// CAS storage under the sink mutex and owned `BundleWriteCap` (`REV-01`, `REV-16`).
    pub fn put_safetensors_checkpoint_v1<M: SwarmModel>(
        &self,
        model: &M,
        schema: &swarm_torch_models::safetensors_v1::ModelTensorSchemaV1,
        limits: &swarm_torch_models::safetensors_v1::SafeTensorsLimitsV1,
    ) -> io::Result<(CheckpointContentDigestV1, String, u64)> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        put_safetensors_checkpoint_v1(&cap, self.bundle.run_dir(), model, schema, limits)
    }

    /// Export `model` as a `SwarmTorchCheckpointV1` SafeTensors v1 payload with an explicit flat
    /// tensor layout into write-once CAS storage under the sink mutex and owned `BundleWriteCap`
    /// (`REV-01`, `REV-16`).
    pub fn put_safetensors_checkpoint_with_layout_v1<M: SwarmModel>(
        &self,
        model: &M,
        layout: &swarm_torch_models::safetensors_v1::ModelFlatTensorLayoutV1,
        limits: &swarm_torch_models::safetensors_v1::SafeTensorsLimitsV1,
    ) -> io::Result<(CheckpointContentDigestV1, String, u64)> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        put_safetensors_checkpoint_with_layout_v1(
            &cap,
            self.bundle.run_dir(),
            model,
            layout,
            limits,
        )
    }

    /// Start this run's DP ledger from a legacy v1 ledger
    /// ([`migrate_legacy_v1_dp_ledger_to_v2`](super::migrate_legacy_v1_dp_ledger_to_v2)), so the
    /// privacy already spent keeps counting.
    ///
    /// `legacy_bytes` is the old run's `dp/ledger.ndjson`. Take it from a bundle verified under a
    /// strict [`TrustPolicy`](super::TrustPolicy): a shortened ledger looks valid and would hide
    /// spend. Create a new run for the result: this fails with `InvalidData` if this run already has
    /// a different DP ledger, or a legacy one. Repeating it returns the row that is already stored.
    ///
    /// A run started this way cannot use a private DP authority, which keeps its own spend record
    /// and knows nothing about the legacy spend.
    pub fn migrate_legacy_v1_dp_ledger(
        &self,
        legacy_bytes: &[u8],
        profile: DpMechanismProfileV1,
        ts_unix_ns: u64,
    ) -> Result<DpLedgerEntryV2, CryptoErrorOrIo> {
        let state = self.guard_unsealed().map_err(CryptoErrorOrIo::Io)?;
        let cap = self.write_cap(&state).map_err(CryptoErrorOrIo::Io)?;
        let entry = migrate_legacy_v1_dp_ledger_to_v2(legacy_bytes, profile, ts_unix_ns)?;
        let run_dir = self.bundle.run_dir();
        if append_dp_release_record_v2_durable(&cap, run_dir, &entry)
            .map_err(CryptoErrorOrIo::Io)?
        {
            return Ok(entry);
        }
        read_validated_dp_ledger_v2(run_dir)
            .map_err(CryptoErrorOrIo::Io)?
            .entries_v2
            .into_iter()
            .find(|stored| stored.receipt_id == entry.receipt_id)
            .ok_or_else(|| {
                CryptoErrorOrIo::Io(io::Error::other("migrated DP ledger row disappeared"))
            })
    }

    /// Project a single authenticated DP debit authorization into `dp/ledger.ndjson` under the
    /// sink mutex and owned [`BundleWriteCap`] (`REV-01`, `REV-16`).
    pub(crate) fn project_dp_debit_authorization_v2_durable(
        &self,
        auth: &DpDebitAuthorizationV1,
        abandoned_override: Option<bool>,
    ) -> io::Result<bool> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        project_dp_debit_authorization_v2_durable(
            &cap,
            self.bundle.run_dir(),
            auth,
            abandoned_override,
        )
    }

    /// Project an ordered domain authorization sequence into `dp/ledger.ndjson` under the sink
    /// mutex and owned [`BundleWriteCap`] (`REV-01`, `REV-16`).
    pub(crate) fn project_ordered_domain_authorizations_v2(
        &self,
        ordered_auths: &[DpDebitAuthorizationV1],
        target_override: Option<(&str, bool, bool)>,
    ) -> Result<(), crate::dp_authority::DpAuthorityError> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        crate::dp_authority::project_ordered_domain_authorizations_v2_with_cap(
            &cap,
            self.bundle.run_dir(),
            ordered_auths,
            target_override,
        )
    }

    /// Preview, durably debit in `dp/ledger.ndjson`, and advance an experimental DP accountant
    /// under the sink mutex and owned [`BundleWriteCap`] (`REV-01`, `REV-16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pre_release_debit_dp_accountant(
        &self,
        run_id: RunId,
        round_id: u64,
        parent_digest_hex: &str,
        accountant: &mut RdpAccountantV1,
        tau: f32,
        subsampling_rate_q: f64,
        ts_unix_ns: u64,
    ) -> Result<(bool, DpLedgerEntryV2), CryptoErrorOrIo> {
        let state = self.guard_unsealed().map_err(CryptoErrorOrIo::Io)?;
        let cap = self.write_cap(&state).map_err(CryptoErrorOrIo::Io)?;
        pre_release_debit_dp_accountant(
            &cap,
            self.bundle.run_dir(),
            run_id,
            round_id,
            parent_digest_hex,
            accountant,
            tau,
            subsampling_rate_q,
            ts_unix_ns,
        )
    }

    /// Preview, durably debit in `dp/ledger.ndjson`, and advance a verified DP accountant under
    /// the sink mutex and owned [`BundleWriteCap`] (`REV-01`, `REV-16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pre_release_debit_verified_dp_accountant(
        &self,
        run_id: RunId,
        round_id: u64,
        parent_digest_hex: &str,
        accountant: &mut RdpAccountantV1,
        proof: &VerifiedDpMechanismRoundV1,
        ts_unix_ns: u64,
    ) -> Result<(bool, DpLedgerEntryV2), CryptoErrorOrIo> {
        let state = self.guard_unsealed().map_err(CryptoErrorOrIo::Io)?;
        let cap = self.write_cap(&state).map_err(CryptoErrorOrIo::Io)?;
        pre_release_debit_verified_dp_accountant(
            &cap,
            self.bundle.run_dir(),
            run_id,
            round_id,
            parent_digest_hex,
            accountant,
            proof,
            ts_unix_ns,
        )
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
        self.seal_and_finalize_after(signer, |_, _| Ok(()))
    }

    /// [`Self::seal_and_finalize`] that runs `writes` (for example the session's final snapshot
    /// flush) after every check passes and before `manifest.json` is finalized, in the same
    /// mutex hold and bundle-lock hold. `writes` gets no policy-driven manifest refresh, because
    /// the close finalizes the manifest right after (`H-03`).
    pub(crate) fn seal_and_finalize_after(
        &self,
        signer: Option<&KeyPair>,
        writes: impl FnOnce(&RunArtifactBundle, &BundleWriteCap<'_>) -> io::Result<()>,
    ) -> io::Result<(u64, ManifestV1)> {
        let mut state = self.guard_unsealed()?;
        // Prepare: overflow is rejected before any file is written.
        let next_gen = next_sink_generation(state.generation)?;
        let manifest = {
            let cap = self.write_cap(&state)?;
            // Validate: read the committed head and refuse an unsigned signature strip.
            let head = self.prepare_manifest_rewrite(signer, ArchiveRewrite::CommittedHead)?;
            // Commit.
            writes(&self.bundle, &cap)?;
            let (manifest, manifest_bytes, manifest_sha256) = self
                .bundle
                .finalize_manifest_with_sha256_unlocked(&cap, signer)?;
            // If `checkpoints/committed_head.json` exists, re-pin its `manifest_sha256` and archived
            // generation manifest to the newly finalized (possibly signed) bundle manifest so subsequent
            // strict checkpoint resume stays consistent with `manifest.json` (`ST-04`).
            if let Some(mut head) = head {
                write_archived_generation_manifest_bytes(
                    &cap,
                    self.bundle.run_dir(),
                    head.generation,
                    &manifest_bytes,
                )?;
                head.manifest_sha256 = manifest_sha256;
                write_committed_head_v1(&cap, self.bundle.run_dir(), &head)?;
            }
            manifest
        };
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
        let _cap = self.write_cap(&state)?;
        if signer.is_some() {
            return Ok(());
        }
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
        let _cap = self.write_cap(&state)?;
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
            self.prepare_manifest_rewrite(None, ArchiveRewrite::None)?;
        }
        Ok(())
    }

    /// Mint a bundle-scoped [`BundleWriteCap`] from this sink's owned `.bundle.lock` guard after
    /// verifying it matches `self.bundle.run_dir()` (`REV-01`, `REV-16`).
    fn write_cap<'a>(&'a self, state: &'a SinkState) -> io::Result<BundleWriteCap<'a>> {
        let guard = state.lock_guard.as_ref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "artifact sink for run {} holds no active .bundle.lock guard",
                    self.bundle.run_id()
                ),
            )
        })?;
        guard.write_cap(self.bundle.run_dir())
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
    /// prepare -> validate -> commit unit under the mutation lock (`H-03`, `REV-01`).
    pub(crate) fn mutate(
        &self,
        write: impl FnOnce(&RunArtifactBundle, &BundleWriteCap<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        self.mutate_batch(1, false, write)
    }

    /// Run a batch of `write_ops` bundle mutations (optionally forcing an unsigned manifest
    /// refresh) as a single prepare -> validate -> commit unit under one continuous `self.lock`
    /// and `.bundle.lock` hold (`H-03`, `REV-01`).
    ///
    /// Rejects sealed sinks, `write_count` overflow, or any unsigned manifest refresh over a
    /// signed active or `committed_head.json`-pinned manifest before invoking `writes`.
    pub(crate) fn mutate_batch(
        &self,
        write_ops: u64,
        force_unsigned_manifest: bool,
        writes: impl FnOnce(&RunArtifactBundle, &BundleWriteCap<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut state = self.guard_unsealed()?;
        // Prepare: counter arithmetic and the refresh decision, before any effect.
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
        {
            let cap = self.write_cap(&state)?;
            // Validate: any refresh is unsigned, so it must not strip a signature.
            if refresh {
                self.prepare_manifest_rewrite(None, ArchiveRewrite::None)?;
            }
            // Commit.
            writes(&self.bundle, &cap)?;
            if refresh {
                self.bundle.finalize_manifest_unlocked(&cap, None)?;
            }
        }
        // Advance `write_count` strictly AFTER both data writes and any manifest refresh succeed.
        state.write_count = end_write_count;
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
        self.mutate(|bundle, cap| bundle.write_graph_unlocked(cap, graph))
    }

    pub fn append_span(&self, span: &SpanRecord) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_span(cap, span))
    }

    pub fn append_span_with_durability(
        &self,
        span: &SpanRecord,
        durability: DurabilityPolicyV1,
    ) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_span_with_durability(cap, span, durability))
    }

    pub fn append_event(&self, event: &EventRecord) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_event(cap, event))
    }

    pub fn append_event_with_durability(
        &self,
        event: &EventRecord,
        durability: DurabilityPolicyV1,
    ) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_event_with_durability(cap, event, durability))
    }

    pub fn append_metric(&self, metric: &MetricRecord) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_metric(cap, metric))
    }

    pub fn append_metric_with_durability(
        &self,
        metric: &MetricRecord,
        durability: DurabilityPolicyV1,
    ) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_metric_with_durability(cap, metric, durability))
    }

    pub fn append_materialization(&self, m: &MaterializationRecordV1) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_materialization(cap, m))
    }

    pub fn append_materialization_v2(&self, m: &MaterializationRecordV2) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_materialization_v2(cap, m))
    }

    pub fn append_registry_update(&self, dataset: &DatasetEntryV1) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_registry_update(cap, dataset))
    }

    pub fn rewrite_registry_updates(&self, entries: &[DatasetEntryV1]) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.rewrite_registry_updates(cap, entries))
    }

    pub fn append_lineage_edge_update(&self, edge: &LineageEdgeV1) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.append_lineage_edge_update(cap, edge))
    }

    pub fn write_dataset_registry(&self, r: &DatasetRegistryV1) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.write_dataset_registry(cap, r))
    }

    pub fn write_dataset_lineage(&self, l: &DatasetLineageV1) -> io::Result<()> {
        self.mutate(|bundle, cap| bundle.write_dataset_lineage(cap, l))
    }

    /// Recompute and write an unsigned `manifest.json` under the mutation lock.
    ///
    /// Fails closed with `PermissionDenied`, before any effect, if the active or
    /// `committed_head.json`-pinned manifest is signed (`H-03`); use
    /// [`Self::seal_and_finalize`] with the signer instead.
    pub fn finalize_manifest(&self) -> io::Result<()> {
        self.finalize_manifest_after(|_, _| Ok(()))
    }

    /// [`Self::finalize_manifest`] that runs `writes` (for example a session snapshot flush)
    /// after the signature-strip check passes and before the unsigned manifest is written, in
    /// the same mutex hold and bundle-lock hold (`H-03`).
    pub(crate) fn finalize_manifest_after(
        &self,
        writes: impl FnOnce(&RunArtifactBundle, &BundleWriteCap<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        self.prepare_manifest_rewrite(None, ArchiveRewrite::None)?;
        writes(&self.bundle, &cap)?;
        self.bundle
            .finalize_manifest_unlocked(&cap, None)
            .map(|_| ())
    }

    /// Run `f` while holding this sink's mutex and write capability. Fails before `f` starts if
    /// the sink is sealed. `f` must not call back into this sink: the mutex is not reentrant.
    pub(crate) fn with_write_cap<R, E: From<io::Error>>(
        &self,
        f: impl FnOnce(&RunArtifactBundle, &BundleWriteCap<'_>) -> Result<R, E>,
    ) -> Result<R, E> {
        let state = self.guard_unsealed()?;
        let cap = self.write_cap(&state)?;
        f(&self.bundle, &cap)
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
    use crate::artifacts::test_support::{
        create_bundle, finalize_signed, finalize_unsigned, with_lock,
    };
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

    fn test_head(run_id: RunId, generation: u64, manifest_sha256: &str) -> CommittedHeadV1 {
        CommittedHeadV1 {
            schema_version: COMMITTED_HEAD_SCHEMA_V1,
            run_id,
            generation,
            round_id: generation,
            manifest_sha256: manifest_sha256.to_string(),
            resume_state_cas_uri: format!("cas://sha256/{}", "ab".repeat(32)),
            committed_unix_nanos: 1,
        }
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
        let bundle = create_bundle(&base, run_id).unwrap();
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
            let bundle = create_bundle(base.join("a1"), run_id).unwrap();
            finalize_signed(&bundle, &signer).unwrap();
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
            let bundle = create_bundle(base.join("a2"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            let sink =
                RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();
            let (_, pinned_sha) = sink.finalize_checkpoint_manifest(0, Some(&signer)).unwrap();
            sink.write_committed_head_v1(&test_head(run_id, 0, &pinned_sha))
                .unwrap();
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
            let bundle = create_bundle(base.join("a3"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            {
                let sink =
                    RunArtifactSink::new_locked(bundle.clone(), LockAcquisitionPolicy::FailFast)
                        .unwrap();
                let (_, pinned_sha) = sink.finalize_checkpoint_manifest(0, Some(&signer)).unwrap();
                sink.write_committed_head_v1(&test_head(run_id, 0, &pinned_sha))
                    .unwrap();
            }
            finalize_unsigned(&bundle).unwrap();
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
            let bundle = create_bundle(base.join("a4"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            let dangling = test_head(run_id, 7, &"11".repeat(32));
            with_lock(&run_dir, |cap| {
                write_committed_head_v1(cap, &run_dir, &dangling)
            })
            .unwrap();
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
            let bundle = create_bundle(base.join("a5"), run_id).unwrap();
            finalize_signed(&bundle, &signer).unwrap();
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
            let bundle = create_bundle(base.join("b"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            {
                let sink =
                    RunArtifactSink::new_locked(bundle.clone(), LockAcquisitionPolicy::FailFast)
                        .unwrap();
                let (_, pinned_sha) = sink.finalize_checkpoint_manifest(0, None).unwrap();
                sink.write_committed_head_v1(&test_head(run_id, 0, &pinned_sha))
                    .unwrap();
            }

            // Every sink owns the lock now, so this is the only shape left to check.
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
            assert_kind(
                sink.write_graph(&GraphV1::default()),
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
            let bundle = create_bundle(base.join("locked"), run_id).unwrap();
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

        // The lock is held for the whole data write plus manifest refresh.
        let run_id = RunId::from_bytes([0xC2; 16]);
        let bundle = create_bundle(base.join("probed"), run_id).unwrap();
        let run_dir = bundle.run_dir().to_path_buf();
        let open_sink = || {
            RunArtifactSink::with_profile_locked(
                RunArtifactBundle::open(&run_dir).unwrap(),
                always_profile(),
                LockAcquisitionPolicy::FailFast,
            )
        };
        let sink = open_sink().unwrap();
        let probe_dir = run_dir.clone();
        sink.mutate(|bundle, cap| {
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
            bundle.append_metric(cap, &metric("probed"))
        })
        .unwrap();
        sink.validate_manifest().unwrap();
        drop(sink);

        // While a second writer holds the lock, no sink can exist, so nothing can be written.
        // (A sink without a lock used to be possible; its mutations were what this step blocked.)
        let held = BundleLockGuard::acquire(&run_dir, LockAcquisitionPolicy::FailFast).unwrap();
        let before = snapshot_dir(&run_dir);
        assert_kind(open_sink(), io::ErrorKind::WouldBlock);
        assert_eq!(snapshot_dir(&run_dir), before);
        drop(held);
        let sink = open_sink().unwrap();
        sink.append_metric(&metric("after_release")).unwrap();
        sink.validate_manifest().unwrap();
        drop(sink);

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
            let bundle = create_bundle(base.join("corrupt"), run_id).unwrap();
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
            let bundle = create_bundle(base.join("dup_key"), run_id).unwrap();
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
            let bundle = create_bundle(base.join("standalone_arch"), run_id).unwrap();
            let run_dir = bundle.run_dir().to_path_buf();
            {
                let sink =
                    RunArtifactSink::new_locked(bundle.clone(), LockAcquisitionPolicy::FailFast)
                        .unwrap();
                let _ = sink.finalize_checkpoint_manifest(3, Some(&signer)).unwrap();
            }
            // Overwrite active manifest.json unsigned and ensure no committed_head.json exists.
            finalize_unsigned(&bundle).unwrap();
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
            let bundle = create_bundle(base.join(format!("interval_{interval}")), run_id).unwrap();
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
