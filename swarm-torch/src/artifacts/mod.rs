//! Run artifact bundle writer/validator (std-only).
//!
//! This implements the on-disk "artifact spine" described in ADR-0016:
//! `runs/<run_id>/...` with a path-addressed SHA-256 `manifest.json` and
//! NDJSON baselines for spans/events/metrics/materializations.

mod bundle;
pub mod cas;
mod io;
pub mod lock;
pub mod schema_check;
mod session;
mod sink;

pub mod dp_ledger;

pub use bundle::{
    compute_manifest_entries_hash_v1, sign_manifest_v1, verify_manifest_signature_v1,
    ManifestEntryV1, ManifestSignatureV1, ManifestV1, RunArtifactBundle, RunFileV1, TrustPolicy,
    VerificationStatus, VerifiedBundleV1, SCHEMA_VERSION_V1,
};
pub use cas::{
    get_verified_cclip_center_v1, get_verified_checkpoint_model,
    get_verified_coordinator_resume_state_v2, get_verified_historical_anchors_v1,
    get_verified_optimizer_state_snapshot_v1, get_verified_safetensors_checkpoint_v1,
    parse_cas_uri_digest, put_cclip_center_v1, put_checkpoint_model,
    put_coordinator_resume_state_v2, put_historical_anchors_v1, put_optimizer_state_snapshot_v1,
    put_safetensors_checkpoint_v1, read_committed_head_v1, read_verified_round_resume_state,
    verify_cas_uri_exists, write_committed_head_v1, write_round_resume_state,
    CenteredClippingCenterBlobV1, CheckpointContentDigestV1, CheckpointRecipeKeyV1,
    CommittedHeadV1, CoordinatorResumeStateV2, DpAuthorityBindingModeV1, HistoricalAnchorsBlobV1,
    RestoreModeV1, RoundResumeStateV1, CCLIP_CENTER_BLOB_SCHEMA_V1,
    CHECKPOINT_MANIFESTS_DIR_REL_PREFIX, CHECKPOINT_RECIPE_DOMAIN_TAG_V1, COMMITTED_HEAD_REL_PATH,
    COMMITTED_HEAD_SCHEMA_V1, COORDINATOR_RESUME_STATE_SCHEMA_V2,
    HISTORICAL_ANCHORS_BLOB_SCHEMA_V1, ROUND_RESUME_STATE_REL_PATH, ROUND_RESUME_STATE_SCHEMA_V1,
};
#[allow(deprecated)]
pub use dp_ledger::{append_dp_release_record_durable, reconstruct_dp_accountant_from_ledger};
pub use dp_ledger::{
    append_dp_release_record_v2_durable, derive_dp_attempt_receipt_id, derive_dp_receipt_id,
    dp_mechanism_notice_v1, migrate_legacy_v1_dp_ledger_to_v2, parse_and_validate_dp_ledger_slice,
    parse_and_validate_dp_ledger_v2_slice, pre_release_debit_abandoned_dp_attempt_v2,
    pre_release_debit_dp_accountant, pre_release_debit_verified_dp_accountant,
    pre_release_debit_verified_dp_accountant_for_attempt,
    project_dp_debit_authorization_v2_durable, read_dp_ledger_entries, read_dp_ledger_entries_v2,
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

#[cfg(test)]
pub(crate) use io::read_json;
pub(crate) use io::{
    append_ndjson_with_policy, cmp_json_numbers, decode_hex_exact, hex_lower,
    open_regular_no_symlink, parse_finite_json_number_str, parse_json_slice,
    parse_ndjson_slice_bounded, path_is_present_confined, read_bytes_bounded,
    read_bytes_bounded_confined, reject_if_symlink, reject_path_or_parent_symlink, sync_parent_dir,
    write_json_pretty_atomic, write_once_cas_blob,
};

pub(crate) fn record_validation_error_to_io<E: core::fmt::Display>(e: E) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string())
}

#[cfg(test)]
mod tests;

/// Shared test helpers for zero-effect assertions (`H-03`).
#[cfg(test)]
pub(crate) mod test_support {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;
    use std::time::SystemTime;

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
