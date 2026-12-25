//! Run artifact bundle writer/validator (std-only).
//!
//! This implements the on-disk "artifact spine" described in ADR-0016:
//! `runs/<run_id>/...` with a path-addressed SHA-256 `manifest.json` and
//! NDJSON baselines for spans/events/metrics/materializations.
//!
//! ## Mutation-Authority Boundary (`REV-01`, `REV-16`)
//!
//! [`RunArtifactBundle`][crate::artifacts::RunArtifactBundle] is a strictly read-only inspection and verification handle for downstream
//! callers. All mutable bundle operations, manifest finalization, checkpoint head publication, and
//! DP ledger appends are confined behind locked writer lifecycles ([`RunArtifactSink`][crate::artifacts::RunArtifactSink],
//! [`DataOpsSession`][crate::artifacts::DataOpsSession], and coordinator/authority controllers) backed by a bundle-scoped exclusive
//! `.bundle.lock` capability.
//!
//! Dataset files are confined further: only [`DataOpsSession`][crate::artifacts::DataOpsSession] writes them, because it decides
//! which data is trusted. `closed_api.rs` checks that the functions that bypassed these rules stay out
//! of the public API.

mod bundle;
pub mod cas;
#[cfg(doctest)]
mod closed_api;
mod io;
pub mod lock;
pub mod schema_check;
mod session;
mod sink;

pub mod dp_ledger;

pub(crate) use bundle::reject_path_inside_run_folder;
pub use bundle::{
    compute_manifest_entries_hash_v1, sign_manifest_v1, verify_manifest_signature_v1,
    ManifestEntryV1, ManifestSignatureV1, ManifestV1, RunArtifactBundle, RunFileV1, TrustPolicy,
    VerificationStatus, VerifiedBundleV1, SCHEMA_VERSION_V1,
};
pub use cas::{
    get_verified_cclip_center_v1, get_verified_checkpoint_model,
    get_verified_coordinator_resume_state_v2, get_verified_historical_anchors_v1,
    get_verified_optimizer_state_snapshot_v1, get_verified_safetensors_checkpoint_v1,
    parse_cas_uri_digest, read_committed_head_v1, read_verified_round_resume_state,
    verify_cas_uri_exists, CenteredClippingCenterBlobV1, CheckpointContentDigestV1,
    CheckpointRecipeKeyV1, CommittedHeadV1, CoordinatorResumeStateV2, DpAuthorityBindingModeV1,
    HistoricalAnchorsBlobV1, RestoreModeV1, RoundResumeStateV1, CCLIP_CENTER_BLOB_SCHEMA_V1,
    CHECKPOINT_MANIFESTS_DIR_REL_PREFIX, CHECKPOINT_RECIPE_DOMAIN_TAG_V1, COMMITTED_HEAD_REL_PATH,
    COMMITTED_HEAD_SCHEMA_V1, COORDINATOR_RESUME_STATE_SCHEMA_V2,
    HISTORICAL_ANCHORS_BLOB_SCHEMA_V1, ROUND_RESUME_STATE_REL_PATH, ROUND_RESUME_STATE_SCHEMA_V1,
};
#[cfg(test)]
pub(crate) use cas::{
    put_coordinator_resume_state_v2, write_committed_head_v1, write_round_resume_state,
};
pub(crate) use dp_ledger::project_dp_debit_authorization_v2_durable;
#[allow(deprecated)]
pub use dp_ledger::reconstruct_dp_accountant_from_ledger;
#[cfg(test)]
pub(crate) use dp_ledger::{
    append_dp_release_record_v2_durable, pre_release_debit_dp_accountant,
    pre_release_debit_verified_dp_accountant,
};
pub use dp_ledger::{
    derive_dp_attempt_receipt_id, derive_dp_receipt_id, dp_mechanism_notice_v1,
    migrate_legacy_v1_dp_ledger_to_v2, parse_and_validate_dp_ledger_slice,
    parse_and_validate_dp_ledger_v2_slice, read_dp_ledger_entries, read_dp_ledger_entries_v2,
    read_validated_dp_ledger_v2, reconstruct_dp_accountant_from_committed_head,
    reconstruct_dp_accountant_from_verified_bundle, CanonicalDpProfileIdentityV2, CryptoErrorOrIo,
    DpDebitAuthorizationV1, DpExecutionAttestationV1, DpLedgerEntryV1, DpLedgerEntryV2,
    DpLedgerReplayModeV1, LegacyDpMigrationProvenanceV1, ValidatedDpLedgerV2,
    DP_COMPOSITION_VERSION_V2, DP_CONVERSION_VERSION_V2, DP_LEDGER_REL_PATH, DP_LEDGER_SCHEMA_V1,
    DP_LEDGER_SCHEMA_V2, DP_MECHANISM_BOUND_VERSION_V1, DP_ORDER_GRID_VERSION_V1,
    EXPERIMENTAL_DP_CLASSIFICATION_V1, VERIFIED_DP_CLASSIFICATION_V1,
};
pub(crate) use io::atomic_write as write_bytes_atomic_no_symlink;
pub use io::{
    parse_ed25519_public_key_hex, DurabilityPolicyV1, MAX_MANIFEST_BYTES, MAX_NDJSON_LINES,
    MAX_NDJSON_LINE_BYTES, MAX_SINGLE_ARTIFACT_BYTES, MAX_TOTAL_BUNDLE_BYTES,
};
pub use lock::{BundleLockError, BundleLockGuard, LockAcquisitionPolicy, BUNDLE_LOCK_FILE_NAME};
pub use session::{DataOpsSession, OutputSpec, PredictError, SessionCommitReceiptV1};
pub(crate) use session::{SnapshotPairCommitV1, SNAPSHOT_PAIR_SCHEMA_V1};
pub use sink::{ArtifactWriteProfile, ManifestRefreshPolicy, RunArtifactSink, SnapshotProfile};

pub(crate) use io::{
    append_ndjson_with_policy, cmp_json_numbers, decode_hex_exact, hex_lower,
    open_regular_no_symlink, parse_finite_json_number_str, parse_json_slice,
    parse_ndjson_slice_bounded, path_is_present_confined, read_bytes_bounded,
    read_bytes_bounded_confined, reject_if_symlink, reject_path_or_parent_symlink, sync_parent_dir,
    write_json_pretty_atomic,
};
#[cfg(test)]
pub(crate) use io::{read_json, write_once_cas_blob};

pub(crate) fn record_validation_error_to_io<E: core::fmt::Display>(e: E) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string())
}

#[cfg(test)]
mod capability_tests;
#[cfg(test)]
mod tests;

/// Shared test helpers for zero-effect assertions (`H-03`).
#[cfg(test)]
pub(crate) mod test_support {
    use std::collections::BTreeMap;
    use std::fs;
    use std::io;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::SystemTime;

    use swarm_torch_core::crypto::KeyPair;
    use swarm_torch_core::observe::RunId;

    use super::bundle::{ManifestV1, RunArtifactBundle};
    use super::lock::{BundleLockGuard, BundleWriteCap, LockAcquisitionPolicy};
    use super::{ArtifactWriteProfile, DataOpsSession, RunArtifactSink};

    /// Create a bundle and release its lock, leaving an unlocked directory for a test to inspect,
    /// damage or reopen. Production code always keeps the lock ([`RunArtifactSink::create_locked`]).
    pub(crate) fn create_bundle(
        base: impl AsRef<Path>,
        run_id: RunId,
    ) -> io::Result<RunArtifactBundle> {
        RunArtifactBundle::create_locked(base, run_id, LockAcquisitionPolicy::FailFast)
            .map(|(bundle, _lock)| bundle)
    }

    /// A session on a new bundle, and a second handle to its sink.
    pub(crate) fn create_session(
        base: impl AsRef<Path>,
        run_id: RunId,
        profile: ArtifactWriteProfile,
    ) -> (Arc<RunArtifactSink>, DataOpsSession) {
        let session =
            DataOpsSession::create(base, run_id, profile, LockAcquisitionPolicy::FailFast).unwrap();
        (Arc::clone(session.sink()), session)
    }

    /// Run `write` under a real `.bundle.lock` on `run_dir`, held only for this call, and return
    /// exactly what `write` returns. Failing to get the lock panics, so it can never be mistaken
    /// for an error the test expects from `write`.
    #[track_caller]
    pub(crate) fn with_lock<R>(run_dir: &Path, write: impl FnOnce(&BundleWriteCap<'_>) -> R) -> R {
        let lock = BundleLockGuard::acquire(run_dir, LockAcquisitionPolicy::default())
            .expect("test could not take the bundle lock");
        let cap = lock
            .write_cap(run_dir)
            .expect("test could not mint a write capability");
        write(&cap)
    }

    /// Write an unsigned `manifest.json` under a real lock, without sealing anything.
    #[track_caller]
    pub(crate) fn finalize_unsigned(bundle: &RunArtifactBundle) -> io::Result<ManifestV1> {
        with_lock(bundle.run_dir(), |cap| {
            bundle.finalize_manifest_unlocked(cap, None)
        })
    }

    /// Write a signed `manifest.json` under a real lock, without sealing anything.
    #[track_caller]
    pub(crate) fn finalize_signed(
        bundle: &RunArtifactBundle,
        signer: &KeyPair,
    ) -> io::Result<ManifestV1> {
        with_lock(bundle.run_dir(), |cap| {
            bundle.finalize_manifest_unlocked(cap, Some(signer))
        })
    }

    /// `(is_dir, len, mtime, bytes)` per root-relative `/`-separated path.
    pub(crate) type DirSnapshot =
        BTreeMap<String, (bool, u64, Option<SystemTime>, Option<Vec<u8>>)>;

    /// Full recursive snapshot of every directory and file under `root`, including `mtime`, so a
    /// rewrite with identical bytes or a created-then-removed staging file is still detected.
    /// `.bundle.lock` bytes are recorded as `None` only when the read fails because a live guard
    /// holds the (mandatory on Windows) kernel lock; its length and `mtime` are always recorded.
    pub(crate) fn snapshot_dir(root: &Path) -> DirSnapshot {
        fn walk(root: &Path, dir: &Path, out: &mut DirSnapshot) {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                let meta = fs::symlink_metadata(&path).unwrap();
                let rel = path
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = if meta.is_dir() {
                    None
                } else {
                    match fs::read(&path) {
                        Ok(bytes) => Some(bytes),
                        // Windows `ERROR_LOCK_VIOLATION` (33) when a live `BundleLockGuard` holds
                        // the mandatory kernel lock on the root `.bundle.lock` file.
                        Err(ref e)
                            if cfg!(windows)
                                && rel == super::BUNDLE_LOCK_FILE_NAME
                                && e.raw_os_error() == Some(33) =>
                        {
                            None
                        }
                        Err(e) => panic!("snapshot read {rel}: {e}"),
                    }
                };
                out.insert(
                    rel,
                    (meta.is_dir(), meta.len(), meta.modified().ok(), bytes),
                );
                if meta.is_dir() {
                    walk(root, &path, out);
                }
            }
        }
        let mut out = DirSnapshot::new();
        walk(root, root, &mut out);
        out
    }
}
