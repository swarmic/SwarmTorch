//! Unified Durable DP Attempt State Machine, Private Transactional Authority, and Independent
//! Spend Anchor (`ADR-0023`, Amendment D, Plan Addendum #1 & #2, `Wave 17B-3`).
//!
//! ## Architecture & Observer Boundary
//! - **Single Private Transactional Authority ([`crate::dp_authority::DpAttemptAuthorityStoreV1`]):** Persists signed,
//!   hash-chained attempt records and Encrypt-then-MAC encrypted private blobs (realized Poisson
//!   cohorts, accepted client updates, admission receipts, equivocation sets, and staged sanitized
//!   packages) strictly **outside** public run artifact bundles (`runs/<run_id>/...`).
//! - **Independent Private Spend Anchor ([`crate::dp_authority::DpSpendAnchorStoreV1`]):** Persists domain-wide
//!   `(privacy_domain_id, spend_sequence, authority_state_digest, cumulative_rdp_orders, committed_rounds)`
//!   at a separate out-of-bundle location with exclusive domain-wide locking, preventing backup
//!   rollback even when public model generation does not advance and serializing concurrent
//!   lineages competing for shared privacy-domain budget.
//! - **Sanitized Public Projection:** Public `dp/ledger.ndjson` receives only bit-exact
//!   [`crate::artifacts::DpDebitAuthorizationV1`] projections (including `abandoned_attempt = true` on
//!   `SpentAbandoned` transitions), never private sampling cohorts, participant counts, or raw
//!   updates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use fs4::{FileExt, TryLockError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use swarm_torch_core::crypto::{
    fill_os_random_bytes, os_random_32_nonzero, sha256_slices, CryptoError, KeyPair, MessageAuth,
    Signature,
};
use swarm_torch_core::dp::{
    compose_rdp_schedules_upper_v2, compute_round_rdp_schedule_enclosure_v2,
    convert_rdp_to_approx_dp_enclosure_v2, decode_f64_canonical_le_hex,
    encode_f64_canonical_le_hex, verified_dp_adjacency_subsampling_supported_v1,
    DpMechanismProfileV1, RdpAccountantV1, SampledDpCohortRecoveryRecordV1, SampledDpCohortV1,
    VerifiedDpMechanismRoundRecoveryRecordV1, VerifiedDpMechanismRoundV1,
    DP_COHORT_RECOVERY_DOMAIN_V1, DP_MAX_CHARGED_ATTEMPTS_V2, DP_OUTPUT_DIGEST_DOMAIN_V1,
    DP_PROOF_RECOVERY_DOMAIN_V1, RDP_GRID_LEN,
};
use swarm_torch_core::observe::RunId;
use swarm_torch_core::traits::{GradientUpdate, PeerId};

use crate::artifacts::{
    append_ndjson_with_policy, decode_hex_exact, hex_lower, open_regular_no_symlink,
    parse_json_slice, parse_ndjson_slice_bounded, project_dp_debit_authorization_v2_durable,
    read_bytes_bounded, read_committed_head_v1, read_validated_dp_ledger_v2, reject_if_symlink,
    reject_path_or_parent_symlink, sync_parent_dir, write_bytes_atomic_no_symlink,
    write_json_pretty_atomic, CanonicalDpProfileIdentityV2, DpDebitAuthorizationV1,
    DpExecutionAttestationV1, DurabilityPolicyV1, RunArtifactBundle, TrustPolicy, MAX_NDJSON_LINES,
    MAX_NDJSON_LINE_BYTES, MAX_SINGLE_ARTIFACT_BYTES,
};

/// Schema identifier for signed hash-chained private authority journal records.
pub const DP_AUTHORITY_JOURNAL_SCHEMA_V1: &str = "swarmtorch.dp_authority.journal.v1";

/// Schema identifier for independent private spend anchor records (Plan Addendum #1).
pub const DP_SPEND_ANCHOR_SCHEMA_V1: &str = "swarmtorch.dp_spend_anchor.v1";

/// Domain tag for signing private authority journal records.
const DP_AUTHORITY_RECORD_SIG_DOMAIN_V1: &[u8] = b"swarmtorch.dp_authority.record.sig.v1";

/// Domain tag for signing independent spend anchor records.
const DP_SPEND_ANCHOR_SIG_DOMAIN_V1: &[u8] = b"swarmtorch.dp_spend_anchor.sig.v1";

/// Magic header for Encrypt-then-MAC encrypted private blobs (`STDPENC1`).
const PRIVATE_BLOB_MAGIC_V1: &[u8; 8] = b"STDPENC1";

/// Maximum bounded size of a single encrypted private authority blob (`64 MiB`).
pub const MAX_PRIVATE_AUTHORITY_BLOB_BYTES: u64 = MAX_SINGLE_ARTIFACT_BYTES;

/// Frozen initialization-bound DP crash-recovery profile (`Amendment D` §1, Plan Addendum #2).
///
/// Frozen at Round-0 `Configured` and verified unchanged on every subsequent journal transition;
/// recovery handlers never alter the active profile post-crash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "profile", rename_all = "snake_case")]
pub enum DpRecoveryProfileV1 {
    /// Recommended default: reserve budget at sampling, debit idempotently at evaluation claim
    /// (`DebitDurable`), retain private collection state so pre-evaluation restarts resume the
    /// exact same attempt and cohort with 1 eventual debit.
    #[default]
    ResumeWithDeferredExpenditure,
    /// Conservative charging with resumable collection: debit idempotently at `AttemptSampled`,
    /// retain private cohort/admissions so pre-evaluation restarts resume on the existing charge
    /// without double-charging.
    ChargeAtSamplingResumable,
    /// Conservative charging with minimal private retention: debit idempotently at `AttemptSampled`
    /// without persisting private cohort/update blobs; a pre-evaluation crash preserves the charge,
    /// marks `SpentAbandoned`, and requires a fresh charged attempt.
    ChargeAtSamplingLowRetention,
    /// Optional strict policy: halt certified continuation after any mid-round crash before
    /// `Committed` (preserving any already-committed spend and reporting committed-vs-halted state
    /// explicitly if crashed after authoritative publication).
    HaltAfterMidRoundCrash {
        /// Whether expenditure is debited at `AttemptSampled` (`true`) or at `DebitDurable` (`false`).
        charge_at_sampling: bool,
    },
}

impl DpRecoveryProfileV1 {
    /// Whether privacy expenditure becomes permanently debited at `AttemptSampled`.
    pub const fn charges_at_sampling(&self) -> bool {
        matches!(
            self,
            Self::ChargeAtSamplingResumable
                | Self::ChargeAtSamplingLowRetention
                | Self::HaltAfterMidRoundCrash {
                    charge_at_sampling: true
                }
        )
    }

    /// Whether private cohort & accepted-update state is retained across pre-evaluation restarts.
    pub const fn retains_private_collection_state(&self) -> bool {
        !matches!(self, Self::ChargeAtSamplingLowRetention)
    }

    /// Whether any mid-round crash halts certified continuation under the frozen policy.
    pub const fn halts_on_mid_round_crash(&self) -> bool {
        matches!(self, Self::HaltAfterMidRoundCrash { .. })
    }
}

/// Explicit persisted collection cutoff bound to a coordinator clock epoch (`Plan Addendum #2`).
///
/// Restarts reuse the exact persisted `(clock_epoch_id, deadline_unix_secs)` and never reset or
/// reinterpret relative timeouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpCollectionCutoffV1 {
    /// Declared clock epoch authority identifier (must match across restarts).
    pub clock_epoch_id: u64,
    /// Absolute deadline in Unix seconds (or epoch ticks) after which collection closes.
    pub deadline_unix_secs: u64,
}

impl DpCollectionCutoffV1 {
    /// Evaluate whether the persisted cutoff has been reached under `(clock_epoch_id, now_unix_secs)`.
    ///
    /// Fails closed on mismatched `clock_epoch_id` so stale clocks never alter collection cutoffs.
    pub fn is_reached(
        &self,
        clock_epoch_id: u64,
        now_unix_secs: u64,
    ) -> Result<bool, DpAuthorityError> {
        if clock_epoch_id != self.clock_epoch_id {
            return Err(DpAuthorityError::ClockEpochMismatch {
                expected: self.clock_epoch_id,
                got: clock_epoch_id,
            });
        }
        Ok(now_unix_secs >= self.deadline_unix_secs)
    }
}

/// Multi-host fencing token separating coordinator ownership generation from model generation
/// (`Global Invariant II`, `Amendment D` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinatorOwnershipGenerationV1 {
    /// Strictly monotonic ownership lease generation (`>= 1`).
    pub generation: u64,
    /// Unique 32-byte coordinator instance / lease holder identifier.
    pub holder_id: [u8; 32],
}

impl CoordinatorOwnershipGenerationV1 {
    /// Construct a validated ownership generation (`generation >= 1`, non-zero `holder_id`).
    pub fn new(generation: u64, holder_id: [u8; 32]) -> Result<Self, DpAuthorityError> {
        if generation == 0 || holder_id == [0u8; 32] {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "generation >= 1 and non-zero holder_id".to_string(),
                actual: format!("generation={generation}"),
            });
        }
        Ok(Self {
            generation,
            holder_id,
        })
    }
}

/// Structured reason why certified DP continuation has halted (`Amendment D`, Plan Addendum #1 & #2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum DpAuthorityHaltReasonV1 {
    /// Frozen `HaltAfterMidRoundCrash` policy triggered on restart from an incomplete state.
    FrozenMidRoundHaltPolicy { crashed_state: String },
    /// Independent private spend anchor is ahead of the private journal (backup rollback detected!).
    SpendAnchorRollbackDetected {
        anchor_spend_sequence: u64,
        journal_spend_sequence: u64,
    },
    /// Independent private spend anchor diverges from private journal metadata or cumulative spend.
    SpendAnchorDivergence { detail: String },
    /// Private journal signature, hash chain, or canonical profile verification failed.
    JournalIntegrityViolation { detail: String },
    /// Required encrypted private blob is missing, truncated, or failed MAC/SHA-256 verification.
    MissingOrCorruptedBlob { detail: String },
    /// Underlying storage reported disk-full or unrecoverable I/O failure during critical commit.
    StorageIoFailure { detail: String },
    /// Stale coordinator ownership generation detected.
    StaleCoordinatorOwnership {
        expected_generation: u64,
        observed_generation: u64,
    },
    /// Privacy budget or charged attempt cap $T_{\max}$ exhausted.
    PrivacyBudgetExhausted,
}

/// Unified durable state of a certified DP training lineage (`Amendment D`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum DpAttemptStateV1 {
    /// Round-0 configured profile, domain binding, and zero-unresolved-attempt baseline.
    Configured,
    /// Cohort sampled (and budget reserved or debited per frozen profile); collecting updates.
    AttemptSampled,
    /// Evaluation inputs frozen and permanent privacy spend durably committed before mechanism run.
    DebitDurable,
    /// Charged attempt terminated without durable sanitized output; spend permanently preserved.
    SpentAbandoned,
    /// Exact noisy aggregate and authenticated mechanism proof durably stored prior to post-processing.
    SanitizedDurable,
    /// Approved post-processing (model/optimizer/fitness/package) durably staged for idempotent outbox delivery.
    PublicationReady,
    /// Immutable package authoritatively published to `committed_head.json` and reconciled.
    Committed,
    /// Certified continuation permanently halted pending explicit operator intervention.
    Halted { reason: DpAuthorityHaltReasonV1 },
}

/// Error returned by private DP authority, spend anchor, or controller operations.
#[derive(Debug)]
pub enum DpAuthorityError {
    Halted(DpAuthorityHaltReasonV1),
    InvalidBoundaryPath(String),
    LockUnavailable(String),
    StaleOwnershipGeneration {
        expected: u64,
        got: u64,
    },
    UnresolvedAttemptActive {
        active_attempt_id: String,
        state: DpAttemptStateV1,
    },
    InvalidStateTransition {
        expected: String,
        actual: String,
    },
    AttemptMismatch {
        expected: String,
        got: String,
    },
    EquivocationDetected {
        sender_hex: String,
    },
    ClockEpochMismatch {
        expected: u64,
        got: u64,
    },
    PrivacyBudgetExhausted,
    Crypto(CryptoError),
    Io(io::Error),
}

impl core::fmt::Display for DpAuthorityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Halted(reason) => write!(f, "certified DP continuation halted: {reason:?}"),
            Self::InvalidBoundaryPath(msg) => write!(f, "invalid private authority path: {msg}"),
            Self::LockUnavailable(msg) => write!(f, "private authority lock unavailable: {msg}"),
            Self::StaleOwnershipGeneration { expected, got } => write!(
                f,
                "stale coordinator ownership generation: expected >= {expected}, got {got}"
            ),
            Self::UnresolvedAttemptActive {
                active_attempt_id,
                state,
            } => write!(
                f,
                "cannot start new DP attempt while attempt {active_attempt_id} is unresolved in state {state:?}"
            ),
            Self::InvalidStateTransition { expected, actual } => write!(
                f,
                "invalid DP attempt state transition: expected {expected}, actual {actual}"
            ),
            Self::AttemptMismatch { expected, got } => {
                write!(f, "DP attempt_id mismatch: expected {expected}, got {got}")
            }
            Self::EquivocationDetected { sender_hex } => {
                write!(
                    f,
                    "conflicting payload equivocation recorded privately for peer {sender_hex}"
                )
            }
            Self::ClockEpochMismatch { expected, got } => write!(
                f,
                "DP collection cutoff clock_epoch_id mismatch: expected {expected}, got {got}"
            ),
            Self::PrivacyBudgetExhausted => write!(f, "privacy domain DP budget exhausted"),
            Self::Crypto(e) => write!(f, "DP authority cryptographic error: {e}"),
            Self::Io(e) => write!(f, "DP authority I/O error: {e}"),
        }
    }
}

impl std::error::Error for DpAuthorityError {}

impl From<io::Error> for DpAuthorityError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<CryptoError> for DpAuthorityError {
    fn from(e: CryptoError) -> Self {
        if matches!(e, CryptoError::PrivacyBudgetExhausted) {
            Self::PrivacyBudgetExhausted
        } else {
            Self::Crypto(e)
        }
    }
}

/// Private cryptographic credentials for signing journal/anchor records and Encrypt-then-MAC
/// encrypting private blobs (`Amendment D` §3).
///
/// Secret key material is redacted in `Debug`.
#[derive(Clone)]
pub struct DpAuthorityCredentialsV1 {
    signing_key: KeyPair,
    enc_key: [u8; 32],
    mac_key: [u8; 32],
}

impl core::fmt::Debug for DpAuthorityCredentialsV1 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DpAuthorityCredentialsV1")
            .field("public_key_hex", &hex_lower(self.signing_key.public_key()))
            .field("enc_key", &"[REDACTED]")
            .field("mac_key", &"[REDACTED]")
            .finish()
    }
}

impl DpAuthorityCredentialsV1 {
    /// Derive independent Ed25519 signing, encryption, and MAC keys from a non-zero 256-bit master seed.
    pub fn from_master_seed(master_seed: [u8; 32]) -> Result<Self, CryptoError> {
        if master_seed == [0u8; 32] {
            return Err(CryptoError::AllZeroSeed);
        }
        let sign_seed = sha256_slices(&[b"swarmtorch.dp_authority.ed25519.v1", &master_seed]);
        let enc_key = sha256_slices(&[b"swarmtorch.dp_authority.enc.v1", &master_seed]);
        let mac_key = sha256_slices(&[b"swarmtorch.dp_authority.mac.v1", &master_seed]);
        let signing_key = KeyPair::from_seed(sign_seed)?;
        Ok(Self {
            signing_key,
            enc_key,
            mac_key,
        })
    }

    /// Construct credentials from separate signing keypair and 256-bit data-encryption key.
    pub fn from_keypair_and_encryption_key(
        signing_key: KeyPair,
        encryption_key: [u8; 32],
    ) -> Result<Self, CryptoError> {
        if encryption_key == [0u8; 32] {
            return Err(CryptoError::AllZeroSeed);
        }
        let enc_key = sha256_slices(&[b"swarmtorch.dp_authority.enc.v1", &encryption_key]);
        let mac_key = sha256_slices(&[b"swarmtorch.dp_authority.mac.v1", &encryption_key]);
        Ok(Self {
            signing_key,
            enc_key,
            mac_key,
        })
    }

    /// Generate fresh credentials from host OS CSPRNG (`getrandom`).
    pub fn generate_os_csprng() -> Result<Self, CryptoError> {
        let seed = os_random_32_nonzero()?;
        Self::from_master_seed(seed)
    }

    /// Ed25519 verifying public key bytes.
    pub const fn public_key_bytes(&self) -> &[u8; 32] {
        self.signing_key.public_key()
    }

    /// Lowercase 64-char hex Ed25519 public key.
    pub fn public_key_hex(&self) -> String {
        hex_lower(self.signing_key.public_key())
    }

    fn sign_domain(&self, domain_tag: &[u8], digest: &[u8; 32]) -> [u8; 64] {
        let auth = MessageAuth::new(self.signing_key.clone());
        *auth.sign_prehashed_domain(domain_tag, digest).as_bytes()
    }

    fn encrypt_blob(&self, aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, DpAuthorityError> {
        let mut nonce = [0u8; 24];
        fill_os_random_bytes(&mut nonce)?;
        let aad_hash = sha256_slices(&[b"swarmtorch.dp_authority.aad.v1", aad]);

        let mut ciphertext = vec![0u8; plaintext.len()];
        let mut counter: u64 = 0;
        let mut offset = 0usize;
        while offset < plaintext.len() {
            let ks = sha256_slices(&[
                b"swarmtorch.dp_authority.ctr.v1",
                &self.enc_key,
                &nonce,
                &aad_hash,
                &counter.to_le_bytes(),
            ]);
            counter = counter.checked_add(1).ok_or(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ))?;
            let chunk = (plaintext.len() - offset).min(32);
            for i in 0..chunk {
                ciphertext[offset + i] = plaintext[offset + i] ^ ks[i];
            }
            offset += chunk;
        }

        let tag = hmac_sha256(
            &self.mac_key,
            &[
                b"swarmtorch.dp_authority.mac.v1",
                PRIVATE_BLOB_MAGIC_V1,
                &nonce,
                &aad_hash,
                &(ciphertext.len() as u64).to_le_bytes(),
                &ciphertext,
            ],
        );

        let mut out = Vec::with_capacity(8 + 24 + 32 + ciphertext.len());
        out.extend_from_slice(PRIVATE_BLOB_MAGIC_V1);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&tag);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    fn decrypt_blob(&self, aad: &[u8], envelope: &[u8]) -> Result<Vec<u8>, DpAuthorityError> {
        if envelope.len() < 8 + 24 + 32 || &envelope[..8] != PRIVATE_BLOB_MAGIC_V1 {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "invalid encrypted private blob header".to_string(),
                },
            ));
        }
        let nonce = &envelope[8..32];
        let expected_tag = &envelope[32..64];
        let ciphertext = &envelope[64..];
        let aad_hash = sha256_slices(&[b"swarmtorch.dp_authority.aad.v1", aad]);
        let computed_tag = hmac_sha256(
            &self.mac_key,
            &[
                b"swarmtorch.dp_authority.mac.v1",
                PRIVATE_BLOB_MAGIC_V1,
                nonce,
                &aad_hash,
                &(ciphertext.len() as u64).to_le_bytes(),
                ciphertext,
            ],
        );
        if !ct_eq_32(expected_tag, &computed_tag) {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "encrypted private blob MAC authentication failed".to_string(),
                },
            ));
        }

        let mut plaintext = vec![0u8; ciphertext.len()];
        let mut counter: u64 = 0;
        let mut offset = 0usize;
        while offset < ciphertext.len() {
            let ks = sha256_slices(&[
                b"swarmtorch.dp_authority.ctr.v1",
                &self.enc_key,
                nonce,
                &aad_hash,
                &counter.to_le_bytes(),
            ]);
            counter = counter.checked_add(1).ok_or(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ))?;
            let chunk = (ciphertext.len() - offset).min(32);
            for i in 0..chunk {
                plaintext[offset + i] = ciphertext[offset + i] ^ ks[i];
            }
            offset += chunk;
        }
        Ok(plaintext)
    }
}

fn hmac_sha256(key: &[u8; 32], slices: &[&[u8]]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    for s in slices {
        inner.update(s);
    }
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    outer.finalize().into()
}

#[inline]
fn ct_eq_32(a: &[u8], b: &[u8; 32]) -> bool {
    if a.len() != 32 {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Normalize a path for containment checks without requiring every leaf component to exist yet.
fn normalize_path_for_boundary_check(path: &Path) -> io::Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut existing = abs.as_path();
    let mut tail = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        match existing.parent() {
            Some(p) if !p.as_os_str().is_empty() => existing = p,
            _ => break,
        }
    }
    let mut base = if existing.exists() {
        fs::canonicalize(existing)?
    } else {
        existing.to_path_buf()
    };
    for comp in tail.into_iter().rev() {
        base.push(comp);
    }
    // Strip any remaining `.` or `..` components cleanly.
    let mut clean = PathBuf::new();
    for c in base.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    Ok(clean)
}

fn paths_overlap(a: &Path, b: &Path) -> io::Result<bool> {
    let na = normalize_path_for_boundary_check(a)?;
    let nb = normalize_path_for_boundary_check(b)?;
    #[cfg(windows)]
    {
        let sa = na.to_string_lossy().to_ascii_lowercase();
        let sb = nb.to_string_lossy().to_ascii_lowercase();
        let pa = PathBuf::from(sa);
        let pb = PathBuf::from(sb);
        Ok(pa == pb || pa.starts_with(&pb) || pb.starts_with(&pa))
    }
    #[cfg(not(windows))]
    {
        Ok(na == nb || na.starts_with(&nb) || nb.starts_with(&na))
    }
}

fn reject_symlink_chain(path: &Path) -> io::Result<()> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        cur.push(comp.as_os_str());
        // Always probe with `symlink_metadata` (not `.exists()`) so dangling symlinks are caught too.
        reject_if_symlink(&cur)?;
    }
    Ok(())
}

/// Validate that `private_dir` is strictly outside `bundle_dir` (neither equal, inside, nor an
/// ancestor of the public run bundle) and contains no symlinks (`Amendment D` §3).
pub fn validate_private_dir_outside_bundle(
    private_dir: &Path,
    bundle_dir: &Path,
) -> Result<(), DpAuthorityError> {
    reject_symlink_chain(private_dir)?;
    reject_symlink_chain(bundle_dir)?;
    if paths_overlap(private_dir, bundle_dir)? {
        return Err(DpAuthorityError::InvalidBoundaryPath(format!(
            "private DP directory {} must be strictly disjoint from public bundle directory {}",
            private_dir.display(),
            bundle_dir.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn enforce_private_dir_mode(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

#[cfg(not(unix))]
fn enforce_private_dir_mode(_dir: &Path) -> io::Result<()> {
    Ok(())
}

#[cfg(unix)]
fn enforce_private_file_mode(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
}

#[cfg(not(unix))]
fn enforce_private_file_mode(_path: &Path) -> io::Result<()> {
    Ok(())
}

/// Reference to a verified, Encrypt-then-MAC encrypted blob stored in the private authority.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncryptedBlobRefV1 {
    /// Logical blob kind (`"cohort"`, `"update"`, `"sanitized"`, `"publication"`).
    pub kind: String,
    /// Relative filename inside `<authority_dir>/blobs/<blob_id_hex>.enc`.
    pub blob_id_hex: String,
    /// SHA-256 hex digest of decrypted plaintext bytes.
    pub plaintext_sha256_hex: String,
    /// SHA-256 hex digest of on-disk encrypted envelope bytes.
    pub ciphertext_sha256_hex: String,
    /// Exact plaintext byte length.
    pub plaintext_bytes: u64,
    /// Exact on-disk ciphertext byte length.
    pub ciphertext_bytes: u64,
}

/// Receipt recorded privately before acknowledging an accepted client update (`Amendment D` Case 3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncryptedUpdateReceiptV1 {
    pub sender_hex: String,
    pub canonical_payload_digest_hex: String,
    pub sequence: u64,
    pub blob_ref: EncryptedBlobRefV1,
}

/// Immutable publication identity bound inside `PublicationReady` and `Committed` (`Amendment D` §3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpPublicationIdentityV1 {
    pub model_generation: u64,
    pub round_id: u64,
    pub checkpoint_digest_hex: String,
    pub manifest_sha256: Option<String>,
    pub package_digest_hex: String,
}

/// Encrypted private cohort blob payload (`AttemptSampled`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrivateCohortBlobPayloadV1 {
    cohort_record: SampledDpCohortRecoveryRecordV1,
    cohort_signature_hex: String,
    authorized_peers_hex: Vec<String>,
}

/// Encrypted private client update blob payload (`AttemptSampled`), storing IEEE-754 `f32` bits
/// losslessly as `u32` so JSON serialization never drifts without `serde_json/float_roundtrip`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrivateUpdateBlobPayloadV1 {
    sender: [u8; 32],
    sequence: u64,
    round_id: u64,
    gradients_bits: Vec<u32>,
}

impl PrivateUpdateBlobPayloadV1 {
    fn from_update(update: &GradientUpdate) -> Result<Self, DpAuthorityError> {
        let mut gradients_bits = Vec::with_capacity(update.gradients.len());
        for &g in &update.gradients {
            if !g.is_finite() {
                return Err(DpAuthorityError::Crypto(
                    CryptoError::InvalidPrivacyParameter,
                ));
            }
            gradients_bits.push(g.to_bits());
        }
        Ok(Self {
            sender: update.sender,
            sequence: update.sequence,
            round_id: update.round_id,
            gradients_bits,
        })
    }

    fn into_update(self) -> Result<GradientUpdate, DpAuthorityError> {
        let mut gradients = Vec::with_capacity(self.gradients_bits.len());
        for bits in self.gradients_bits {
            let v = f32::from_bits(bits);
            if !v.is_finite() {
                return Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                        detail: "private update blob contained non-finite gradient bits"
                            .to_string(),
                    },
                ));
            }
            gradients.push(v);
        }
        Ok(GradientUpdate {
            sender: self.sender,
            sequence: self.sequence,
            gradients,
            round_id: self.round_id,
        })
    }
}

/// Encrypted private sanitized mechanism result blob (`SanitizedDurable`).
///
/// Stores `noisy_mean_update` bit-exact as IEEE-754 `u32` words so JSON roundtrips preserve exact
/// `.to_bits()` digest parity without requiring `serde_json/float_roundtrip`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrivateSanitizedBlobPayloadV1 {
    pub attempt_id: String,
    pub round_id: u64,
    pub parent_model_digest_hex: String,
    pub parent_optimizer_digest_hex: Option<String>,
    pub noisy_mean_update_bits: Vec<u32>,
    pub proof_record: VerifiedDpMechanismRoundRecoveryRecordV1,
    pub proof_signature_hex: String,
}

impl PrivateSanitizedBlobPayloadV1 {
    /// Decode bit-exact `noisy_mean_update` coordinates, rejecting non-finite or `-0.0` bit patterns.
    pub fn decode_noisy_mean_update(&self) -> Result<Vec<f32>, DpAuthorityError> {
        let mut out = Vec::with_capacity(self.noisy_mean_update_bits.len());
        for &bits in &self.noisy_mean_update_bits {
            let v = f32::from_bits(bits);
            if !v.is_finite() || (v == 0.0 && v.is_sign_negative()) {
                return Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                        detail:
                            "SanitizedDurable blob contained non-finite or -0.0 coordinate bits"
                                .to_string(),
                    },
                ));
            }
            out.push(v);
        }
        Ok(out)
    }
}

/// Encrypted private staged publication package (`PublicationReady`, transactional outbox).
///
/// Stores model parameters and optional fitness score as lossless IEEE-754 `u32` bit patterns so
/// JSON roundtrips match `checkpoint_digest_hex` and `package_digest_hex` bit-for-bit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrivatePublicationPackageV1 {
    pub attempt_id: String,
    pub round_id: u64,
    pub next_model_generation: u64,
    pub parent_model_digest_hex: String,
    pub parent_optimizer_digest_hex: Option<String>,
    pub candidate_model_parameter_bits: Vec<u32>,
    pub candidate_optimizer_snapshot_json: Option<String>,
    pub fitness_score_bits: Option<u32>,
    pub checkpoint_digest_hex: String,
    pub package_digest_hex: String,
    pub ts_unix_ns: u64,
}

impl PrivatePublicationPackageV1 {
    /// Decode bit-exact `candidate_model` parameters, rejecting any non-finite IEEE-754 bit pattern.
    pub fn decode_candidate_model_parameters(&self) -> Result<Vec<f32>, DpAuthorityError> {
        let mut out = Vec::with_capacity(self.candidate_model_parameter_bits.len());
        for &bits in &self.candidate_model_parameter_bits {
            let v = f32::from_bits(bits);
            if !v.is_finite() {
                return Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                        detail: "PublicationReady blob contained non-finite model parameter bits"
                            .to_string(),
                    },
                ));
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Decode bit-exact optional `fitness_score`, rejecting any non-finite IEEE-754 bit pattern.
    pub fn decode_fitness_score(&self) -> Result<Option<f32>, DpAuthorityError> {
        match self.fitness_score_bits {
            Some(bits) => {
                let v = f32::from_bits(bits);
                if !v.is_finite() {
                    return Err(DpAuthorityError::Halted(
                        DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                            detail: "PublicationReady blob contained non-finite fitness_score bits"
                                .to_string(),
                        },
                    ));
                }
                Ok(Some(v))
            }
            None => Ok(None),
        }
    }
}

/// Signed, hash-chained private authority journal entry binding all 8 Amendment D fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpAuthorityJournalRecordV1 {
    pub schema_version: String,
    pub record_index: u64,
    pub prev_record_digest_hex: String,
    /// Binding 1: privacy domain shared across runs/branches consuming the same protected population.
    pub privacy_domain_id_hex: String,
    /// Binding 2: `(run_id, round_id, attempt_id)`.
    pub run_id: RunId,
    pub round_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_id: Option<String>,
    /// Binding 3: monotonic spend sequence & ownership generation (separate from model generation).
    pub spend_sequence: u64,
    pub model_generation: u64,
    pub ownership: CoordinatorOwnershipGenerationV1,
    /// Binding 4: frozen recovery profile, canonical DP profile, & subsampling rate $q$.
    pub recovery_profile: DpRecoveryProfileV1,
    pub profile_identity: CanonicalDpProfileIdentityV2,
    pub subsampling_rate_q_hex: String,
    pub committed_rounds: u64,
    pub cumulative_rdp_orders_hex: Vec<String>,
    /// Current state in the unified state machine.
    pub state: DpAttemptStateV1,
    /// Binding 5: frozen parent model & optimizer digests.
    pub parent_model_digest_hex: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_optimizer_digest_hex: Option<String>,
    /// Binding 6: private sample blob ref, persisted cutoff, admission receipts, & private equivocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collection_cutoff: Option<DpCollectionCutoffV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cohort_blob_ref: Option<EncryptedBlobRefV1>,
    #[serde(default)]
    pub admitted_update_refs: BTreeMap<String, EncryptedUpdateReceiptV1>,
    #[serde(default)]
    pub equivocated_peers_hex: Vec<String>,
    /// Pre-execution expenditure authorization (separated from execution attestation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub debit_authorization: Option<DpDebitAuthorizationV1>,
    /// Binding 7: `SanitizedDurable` blob digest & completed-execution attestation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sanitized_blob_ref: Option<EncryptedBlobRefV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_attestation: Option<DpExecutionAttestationV1>,
    /// Binding 8: `PublicationReady` package blob ref & immutable commit identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub publication_blob_ref: Option<EncryptedBlobRefV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub publication_identity: Option<DpPublicationIdentityV1>,
    pub ts_unix_ns: u64,
    pub record_digest_hex: String,
    pub signer_public_key_hex: String,
    pub signature_hex: String,
}

impl DpAuthorityJournalRecordV1 {
    fn compute_canonical_digest(&self) -> io::Result<[u8; 32]> {
        // Canonicalize every substantive field excluding `record_digest_hex` & `signature_hex`.
        let mut clone = self.clone();
        clone.record_digest_hex.clear();
        clone.signature_hex.clear();
        let payload = serde_json::to_vec(&clone).map_err(io::Error::other)?;
        Ok(sha256_slices(&[
            b"swarmtorch.dp_authority.record.digest.v1\0",
            &payload,
        ]))
    }

    fn sign_in_place(&mut self, creds: &DpAuthorityCredentialsV1) -> io::Result<()> {
        self.signer_public_key_hex = creds.public_key_hex();
        let digest = self.compute_canonical_digest()?;
        self.record_digest_hex = hex_lower(&digest);
        let sig = creds.sign_domain(DP_AUTHORITY_RECORD_SIG_DOMAIN_V1, &digest);
        self.signature_hex = hex_lower(&sig);
        Ok(())
    }

    fn verify_signature(
        &self,
        expected_pubkey_bytes: &[u8; 32],
    ) -> Result<[u8; 32], DpAuthorityError> {
        if self.schema_version != DP_AUTHORITY_JOURNAL_SCHEMA_V1 {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail: format!(
                        "unsupported journal schema_version '{}'",
                        self.schema_version
                    ),
                },
            ));
        }
        let pub_bytes = decode_hex_exact::<32>(&self.signer_public_key_hex).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "invalid signer_public_key_hex".to_string(),
            })
        })?;
        if &pub_bytes != expected_pubkey_bytes {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail: "journal record signer public key mismatch".to_string(),
                },
            ));
        }
        let recorded_digest = decode_hex_exact::<32>(&self.record_digest_hex).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "invalid record_digest_hex".to_string(),
            })
        })?;
        let computed_digest = self.compute_canonical_digest().map_err(|e| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: format!("failed to canonicalize journal record: {e}"),
            })
        })?;
        if recorded_digest != computed_digest {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail: "journal record digest mismatch".to_string(),
                },
            ));
        }
        let sig_bytes = decode_hex_exact::<64>(&self.signature_hex).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "invalid signature_hex".to_string(),
            })
        })?;
        MessageAuth::verify_prehashed_domain(
            expected_pubkey_bytes,
            DP_AUTHORITY_RECORD_SIG_DOMAIN_V1,
            &computed_digest,
            &Signature::from_bytes(sig_bytes),
        )
        .map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "journal record Ed25519 signature verification failed".to_string(),
            })
        })?;
        Ok(computed_digest)
    }
}

/// Active domain-wide budget reservation held by an in-flight `AttemptSampled` lineage
/// (`Plan Addendum #1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpDomainReservationV1 {
    pub attempt_id: String,
    pub run_id: RunId,
    pub round_id: u64,
    pub subsampling_rate_q_hex: String,
    pub step_rdp_orders_hex: Vec<String>,
    pub ownership: CoordinatorOwnershipGenerationV1,
    pub ts_unix_ns: u64,
}

/// Per-lineage spend watermark recorded inside the independent spend anchor so restoring an older
/// journal backup is always detected even when another lineage shares the same privacy domain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpLineageSpendWatermarkV1 {
    pub run_id: RunId,
    pub spend_sequence: u64,
    pub last_attempt_id: String,
    /// Monotonic phase label: `"configured"` < `"sampled_debited"` < `"eval_claimed"` <
    /// `"sanitized"` < `"publication_ready"` < `"committed"` / `"abandoned"`.
    pub last_attempt_phase: String,
    pub ownership: CoordinatorOwnershipGenerationV1,
    pub authority_state_digest_hex: String,
}

fn lineage_phase_rank(phase: &str) -> Option<u8> {
    match phase {
        "configured" => Some(0),
        "sampled_debited" => Some(1),
        "eval_claimed" => Some(2),
        "sanitized" => Some(3),
        "publication_ready" => Some(4),
        "committed" | "abandoned" => Some(5),
        _ => None,
    }
}

fn journal_state_phase_name(tip: &DpAuthorityJournalRecordV1) -> &'static str {
    match tip.state {
        DpAttemptStateV1::Configured => "configured",
        DpAttemptStateV1::AttemptSampled => {
            if tip.debit_authorization.is_some() {
                "sampled_debited"
            } else {
                "configured"
            }
        }
        DpAttemptStateV1::DebitDurable => "eval_claimed",
        DpAttemptStateV1::SanitizedDurable => "sanitized",
        DpAttemptStateV1::PublicationReady => "publication_ready",
        DpAttemptStateV1::Committed => "committed",
        DpAttemptStateV1::SpentAbandoned => "abandoned",
        DpAttemptStateV1::Halted { .. } => "halted",
    }
}

fn check_ownership_fencing(
    existing: CoordinatorOwnershipGenerationV1,
    incoming: CoordinatorOwnershipGenerationV1,
) -> Result<(), DpAuthorityError> {
    if incoming.generation < existing.generation {
        return Err(DpAuthorityError::StaleOwnershipGeneration {
            expected: existing.generation,
            got: incoming.generation,
        });
    }
    if incoming.generation == existing.generation && incoming.holder_id != existing.holder_id {
        return Err(DpAuthorityError::StaleOwnershipGeneration {
            expected: existing.generation.saturating_add(1),
            got: incoming.generation,
        });
    }
    Ok(())
}

/// Independently persisted private spend anchor binding `(privacy_domain_id, spend_sequence,
/// authority_state_digest, cumulative_rdp_orders, committed_rounds)` (`Plan Addendum #1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpSpendAnchorRecordV1 {
    pub schema_version: String,
    pub privacy_domain_id_hex: String,
    pub profile_identity: CanonicalDpProfileIdentityV2,
    pub spend_sequence: u64,
    pub committed_rounds: u64,
    pub cumulative_rdp_orders_hex: Vec<String>,
    pub authority_state_digest_hex: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_attempt_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_ownership: Option<CoordinatorOwnershipGenerationV1>,
    #[serde(default)]
    pub active_reservations: BTreeMap<String, DpDomainReservationV1>,
    #[serde(default)]
    pub committed_attempts: BTreeMap<String, DpDebitAuthorizationV1>,
    #[serde(default)]
    pub lineage_watermarks: BTreeMap<String, DpLineageSpendWatermarkV1>,
    pub ts_unix_ns: u64,
    pub record_digest_hex: String,
    pub signer_public_key_hex: String,
    pub signature_hex: String,
}

impl DpSpendAnchorRecordV1 {
    fn compute_canonical_digest(&self) -> io::Result<[u8; 32]> {
        let mut clone = self.clone();
        clone.record_digest_hex.clear();
        clone.signature_hex.clear();
        let payload = serde_json::to_vec(&clone).map_err(io::Error::other)?;
        Ok(sha256_slices(&[
            b"swarmtorch.dp_spend_anchor.digest.v1\0",
            &payload,
        ]))
    }

    fn sign_in_place(&mut self, creds: &DpAuthorityCredentialsV1) -> io::Result<()> {
        self.signer_public_key_hex = creds.public_key_hex();
        let digest = self.compute_canonical_digest()?;
        self.record_digest_hex = hex_lower(&digest);
        let sig = creds.sign_domain(DP_SPEND_ANCHOR_SIG_DOMAIN_V1, &digest);
        self.signature_hex = hex_lower(&sig);
        Ok(())
    }

    fn verify_signature(&self, expected_pubkey_bytes: &[u8; 32]) -> Result<(), DpAuthorityError> {
        if self.schema_version != DP_SPEND_ANCHOR_SCHEMA_V1 {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: format!("unsupported spend anchor schema '{}'", self.schema_version),
                },
            ));
        }
        let pub_bytes = decode_hex_exact::<32>(&self.signer_public_key_hex).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                detail: "invalid spend anchor signer_public_key_hex".to_string(),
            })
        })?;
        if &pub_bytes != expected_pubkey_bytes {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor signer public key mismatch".to_string(),
                },
            ));
        }
        let recorded = decode_hex_exact::<32>(&self.record_digest_hex).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                detail: "invalid spend anchor digest".to_string(),
            })
        })?;
        let computed = self.compute_canonical_digest().map_err(|e| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                detail: format!("failed to canonicalize spend anchor: {e}"),
            })
        })?;
        if recorded != computed {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor digest mismatch".to_string(),
                },
            ));
        }
        let sig_bytes = decode_hex_exact::<64>(&self.signature_hex).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                detail: "invalid spend anchor signature hex".to_string(),
            })
        })?;
        MessageAuth::verify_prehashed_domain(
            expected_pubkey_bytes,
            DP_SPEND_ANCHOR_SIG_DOMAIN_V1,
            &computed,
            &Signature::from_bytes(sig_bytes),
        )
        .map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                detail: "spend anchor Ed25519 signature verification failed".to_string(),
            })
        })
    }

    fn decode_cumulative_orders(&self) -> Result<[f64; RDP_GRID_LEN], DpAuthorityError> {
        decode_hex_orders_checked(&self.cumulative_rdp_orders_hex)
    }
}

fn encode_hex_orders(orders: &[f64; RDP_GRID_LEN]) -> Result<Vec<String>, DpAuthorityError> {
    let mut out = Vec::with_capacity(RDP_GRID_LEN);
    for &v in orders {
        out.push(encode_f64_canonical_le_hex(v)?);
    }
    Ok(out)
}

fn decode_hex_orders_checked(hexes: &[String]) -> Result<[f64; RDP_GRID_LEN], DpAuthorityError> {
    if hexes.len() != RDP_GRID_LEN {
        return Err(DpAuthorityError::Halted(
            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: format!("expected {RDP_GRID_LEN} RDP orders, got {}", hexes.len()),
            },
        ));
    }
    let mut out = [0.0f64; RDP_GRID_LEN];
    for (i, h) in hexes.iter().enumerate() {
        let v = decode_f64_canonical_le_hex(h).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: format!("invalid canonical float hex in RDP order {i}"),
            })
        })?;
        if !v.is_finite() || v.is_sign_negative() {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail: format!("non-finite or negative RDP order at {i}"),
                },
            ));
        }
        out[i] = v;
    }
    Ok(out)
}

/// Deterministic fault-injection hooks for exercising Amendment D & Plan Addendum #1–#2 crash seams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DpAuthorityFaultHookV1 {
    /// Fail immediately after writing Round-0 `Configured`.
    FailAfterConfigure,
    /// Fail immediately after committing `AttemptSampled`.
    FailAfterSampledCommit,
    /// Fail immediately after durably recording an accepted client update.
    FailAfterUpdateDurable,
    /// Commit the spend anchor debit durably, then fail BEFORE writing `DebitDurable` to the
    /// lineage journal (simulates lost debit acknowledgement, Amendment D Case 5!).
    UncertainDebitAck,
    /// Fail after `DebitDurable` is durably written, before mechanism output reaches `SanitizedDurable`.
    FailAfterDebitBeforeSanitized,
    /// Fail after `SanitizedDurable` is durably verified on disk, before post-processing begins.
    FailAfterSanitizedBeforePostProcess,
    /// Fail during post-processing / staging before `PublicationReady`.
    FailDuringPostProcessStaging,
    /// Fail after `PublicationReady` is durably committed, before public head publication.
    FailAfterPublicationReadyBeforePublish,
    /// Fail immediately AFTER authoritative public `committed_head.json` publication succeeds,
    /// before transitioning the private authority journal from `PublicationReady` to `Committed`
    /// (`Plan Addendum #2` crash position 4).
    FailAfterPublicCommitBeforeJournalCommitted,
    /// Simulate disk full (`ENOSPC` / `WriteZero`) before committing a critical record.
    SimulateDiskFull,
}

/// Abstract storage trait for the private per-lineage transactional authority (`Amendment D` §3).
pub trait DpAttemptAuthorityStoreV1 {
    /// Read and return all raw journal records in persisted order.
    fn load_journal_records(&self) -> Result<Vec<DpAuthorityJournalRecordV1>, DpAuthorityError>;

    /// Append a new journal record enforcing expected-parent hash-chain atomicity.
    fn append_journal_record(
        &mut self,
        expected_prev_digest_hex: &str,
        record: &DpAuthorityJournalRecordV1,
    ) -> Result<(), DpAuthorityError>;

    /// Encrypt, write, sync, re-read, and SHA-256-verify a private blob BEFORE referencing it in the journal.
    fn put_verified_private_blob(
        &mut self,
        kind: &str,
        aad: &[u8],
        plaintext: &[u8],
        creds: &DpAuthorityCredentialsV1,
    ) -> Result<EncryptedBlobRefV1, DpAuthorityError>;

    /// Load, MAC-authenticate, decrypt, and SHA-256-verify a referenced private blob.
    fn get_verified_private_blob(
        &self,
        blob_ref: &EncryptedBlobRefV1,
        aad: &[u8],
        creds: &DpAuthorityCredentialsV1,
    ) -> Result<Vec<u8>, DpAuthorityError>;

    /// Remove a transient private blob (e.g. raw client updates after `Committed`).
    fn remove_private_blob(
        &mut self,
        blob_ref: &EncryptedBlobRefV1,
    ) -> Result<(), DpAuthorityError>;
}

/// Abstract storage trait for the independent domain-wide private spend anchor (`Plan Addendum #1`).
pub trait DpSpendAnchorStoreV1 {
    /// Load and verify the current spend anchor for `privacy_domain_id_hex`, if initialized.
    fn load_anchor(
        &self,
        privacy_domain_id_hex: &str,
        expected_pubkey_bytes: &[u8; 32],
    ) -> Result<Option<DpSpendAnchorRecordV1>, DpAuthorityError>;

    /// Initialize the domain spend anchor if absent, or verify existing profile compatibility.
    fn ensure_domain_initialized(
        &self,
        privacy_domain_id_hex: &str,
        profile_identity: &CanonicalDpProfileIdentityV2,
        authority_state_digest_hex: &str,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError>;

    /// Register a lineage's initial Round-0 `Configured` watermark in the domain spend anchor
    /// so independent lineages sharing one `privacy_domain_id` track separate watermarks cleanly.
    #[allow(clippy::too_many_arguments)]
    fn register_lineage_watermark(
        &self,
        privacy_domain_id_hex: &str,
        run_id: RunId,
        spend_sequence: u64,
        ownership: CoordinatorOwnershipGenerationV1,
        authority_state_digest_hex: &str,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError>;

    /// Atomically reserve budget across the entire `privacy_domain_id` under exclusive domain lock.
    #[allow(clippy::too_many_arguments)]
    fn reserve_domain_budget(
        &self,
        privacy_domain_id_hex: &str,
        profile: DpMechanismProfileV1,
        run_id: RunId,
        round_id: u64,
        attempt_id: &str,
        subsampling_rate_q: f64,
        ownership: CoordinatorOwnershipGenerationV1,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError>;

    /// Release an uncommitted reservation held by `(run_id, attempt_id)` (never touching any
    /// already-committed spend or another lineage's reservation).
    #[allow(clippy::too_many_arguments)]
    fn release_domain_reservation(
        &self,
        privacy_domain_id_hex: &str,
        run_id: RunId,
        attempt_id: &str,
        ownership: CoordinatorOwnershipGenerationV1,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError>;

    /// Clean up any orphaned uncommitted reservations owned by `run_id` other than `keep_attempt_id`.
    #[allow(clippy::too_many_arguments)]
    fn release_stale_lineage_reservations(
        &self,
        privacy_domain_id_hex: &str,
        run_id: RunId,
        keep_attempt_id: Option<&str>,
        ownership: CoordinatorOwnershipGenerationV1,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError>;

    /// Atomically commit permanent privacy spend across the entire `privacy_domain_id` (idempotent
    /// by `attempt_id`, never refunding, advancing `spend_sequence` monotonically, and updating
    /// per-lineage monotonic phase watermark `initial_phase`).
    #[allow(clippy::too_many_arguments)]
    fn commit_domain_spend(
        &self,
        privacy_domain_id_hex: &str,
        profile: DpMechanismProfileV1,
        run_id: RunId,
        round_id: u64,
        attempt_id: &str,
        parent_digest_hex: &str,
        subsampling_rate_q: f64,
        ownership: CoordinatorOwnershipGenerationV1,
        initial_phase: &str,
        authority_state_digest_hex: &str,
        abandoned_attempt: bool,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<(DpDebitAuthorizationV1, DpSpendAnchorRecordV1), DpAuthorityError>;

    /// Advance a lineage's monotonic phase watermark (`"sampled_debited"`, `"eval_claimed"`,
    /// `"sanitized"`, `"publication_ready"`, `"abandoned"`, or `"committed"`) and authoritative
    /// journal state digest without adding an extra spend charge.
    ///
    /// When `phase == "abandoned"`, also marks `committed_attempts[attempt_id].abandoned_attempt = true`
    /// so anchor and private journal remain bit-identical across subsequent restarts.
    #[allow(clippy::too_many_arguments)]
    fn update_lineage_watermark(
        &self,
        privacy_domain_id_hex: &str,
        run_id: RunId,
        attempt_id: &str,
        phase: &str,
        ownership: CoordinatorOwnershipGenerationV1,
        authority_state_digest_hex: &str,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError>;
}

/// Local filesystem implementation of [`DpAttemptAuthorityStoreV1`] with exclusive `fs4` locking,
/// out-of-bundle path validation, `0o700`/`0o600` Unix permissions, symlink rejection, and
/// write-then-verify encrypted private blobs (`Amendment D` §3).
pub struct FileDpAuthorityStoreV1 {
    root_dir: PathBuf,
    journal_path: PathBuf,
    blobs_dir: PathBuf,
    _lock_file: File,
}

impl FileDpAuthorityStoreV1 {
    /// Open or create a private lineage authority directory strictly outside `bundle_dir`,
    /// acquiring an exclusive non-blocking local lock (`authority.lock`).
    pub fn open_exclusive(
        authority_dir: impl AsRef<Path>,
        bundle_dir: impl AsRef<Path>,
    ) -> Result<Self, DpAuthorityError> {
        let authority_dir = authority_dir.as_ref();
        validate_private_dir_outside_bundle(authority_dir, bundle_dir.as_ref())?;
        fs::create_dir_all(authority_dir)?;
        enforce_private_dir_mode(authority_dir)?;
        let blobs_dir = authority_dir.join("blobs");
        reject_if_symlink(&blobs_dir)?;
        fs::create_dir_all(&blobs_dir)?;
        enforce_private_dir_mode(&blobs_dir)?;

        let lock_path = authority_dir.join("authority.lock");
        reject_if_symlink(&lock_path)?;
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        enforce_private_file_mode(&lock_path)?;
        match FileExt::try_lock(&lock_file) {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(DpAuthorityError::LockUnavailable(format!(
                    "private DP authority {} is already locked by another active coordinator",
                    authority_dir.display()
                )));
            }
            Err(TryLockError::Error(e)) => return Err(DpAuthorityError::Io(e)),
        }

        let journal_path = authority_dir.join("journal.ndjson");
        reject_if_symlink(&journal_path)?;
        Ok(Self {
            root_dir: authority_dir.to_path_buf(),
            journal_path,
            blobs_dir,
            _lock_file: lock_file,
        })
    }

    /// Root directory of this private lineage authority store.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }
}

impl Drop for FileDpAuthorityStoreV1 {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self._lock_file);
    }
}

impl DpAttemptAuthorityStoreV1 for FileDpAuthorityStoreV1 {
    fn load_journal_records(&self) -> Result<Vec<DpAuthorityJournalRecordV1>, DpAuthorityError> {
        match open_regular_no_symlink(&self.journal_path) {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(DpAuthorityError::Io(e)),
        }
        let bytes = read_bytes_bounded(&self.journal_path, MAX_SINGLE_ARTIFACT_BYTES)?;
        parse_ndjson_slice_bounded(&bytes, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES).map_err(|e| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: format!("failed to parse private authority journal: {e}"),
            })
        })
    }

    fn append_journal_record(
        &mut self,
        expected_prev_digest_hex: &str,
        record: &DpAuthorityJournalRecordV1,
    ) -> Result<(), DpAuthorityError> {
        let existing = self.load_journal_records()?;
        let actual_prev = existing
            .last()
            .map(|r| r.record_digest_hex.as_str())
            .unwrap_or("0000000000000000000000000000000000000000000000000000000000000000");
        if actual_prev != expected_prev_digest_hex {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail: format!(
                        "expected-parent transition conflict: expected {expected_prev_digest_hex}, actual {actual_prev}"
                    ),
                },
            ));
        }
        append_ndjson_with_policy(
            &self.journal_path,
            record,
            DurabilityPolicyV1::SyncEachAppend,
        )?;
        enforce_private_file_mode(&self.journal_path)?;
        Ok(())
    }

    fn put_verified_private_blob(
        &mut self,
        kind: &str,
        aad: &[u8],
        plaintext: &[u8],
        creds: &DpAuthorityCredentialsV1,
    ) -> Result<EncryptedBlobRefV1, DpAuthorityError> {
        if (plaintext.len() as u64) > MAX_PRIVATE_AUTHORITY_BLOB_BYTES {
            return Err(DpAuthorityError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "private authority blob exceeds bounded size limit",
            )));
        }
        let plaintext_sha = sha256_slices(&[plaintext]);
        let encrypted = creds.encrypt_blob(aad, plaintext)?;
        let ciphertext_sha = sha256_slices(&[&encrypted]);
        let blob_id_hex = hex_lower(&ciphertext_sha);
        let blob_path = self.blobs_dir.join(format!("{blob_id_hex}.enc"));

        write_bytes_atomic_no_symlink(&blob_path, &encrypted)?;
        enforce_private_file_mode(&blob_path)?;

        // Mandatory write-then-verify before any journal commit references this blob (Amendment D §3).
        let read_back = read_bytes_bounded(&blob_path, MAX_PRIVATE_AUTHORITY_BLOB_BYTES + 1024)?;
        let read_back_cipher_sha = sha256_slices(&[&read_back]);
        if read_back_cipher_sha != ciphertext_sha {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!(
                        "on-disk encrypted blob {blob_id_hex} failed post-write digest verify"
                    ),
                },
            ));
        }
        let decrypted = creds.decrypt_blob(aad, &read_back)?;
        if sha256_slices(&[&decrypted]) != plaintext_sha {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!(
                        "on-disk encrypted blob {blob_id_hex} failed post-write plaintext verify"
                    ),
                },
            ));
        }

        Ok(EncryptedBlobRefV1 {
            kind: kind.to_string(),
            blob_id_hex,
            plaintext_sha256_hex: hex_lower(&plaintext_sha),
            ciphertext_sha256_hex: hex_lower(&ciphertext_sha),
            plaintext_bytes: plaintext.len() as u64,
            ciphertext_bytes: encrypted.len() as u64,
        })
    }

    fn get_verified_private_blob(
        &self,
        blob_ref: &EncryptedBlobRefV1,
        aad: &[u8],
        creds: &DpAuthorityCredentialsV1,
    ) -> Result<Vec<u8>, DpAuthorityError> {
        let expected_cipher_sha =
            decode_hex_exact::<32>(&blob_ref.ciphertext_sha256_hex).map_err(|_| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "invalid ciphertext_sha256_hex in blob ref".to_string(),
                })
            })?;
        let expected_plain_sha =
            decode_hex_exact::<32>(&blob_ref.plaintext_sha256_hex).map_err(|_| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "invalid plaintext_sha256_hex in blob ref".to_string(),
                })
            })?;
        let _ = decode_hex_exact::<32>(&blob_ref.blob_id_hex).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                detail: "invalid blob_id_hex".to_string(),
            })
        })?;
        let blob_path = self.blobs_dir.join(format!("{}.enc", blob_ref.blob_id_hex));
        let encrypted = read_bytes_bounded(&blob_path, MAX_PRIVATE_AUTHORITY_BLOB_BYTES + 1024)
            .map_err(|e| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!("failed to read private blob {}: {e}", blob_ref.blob_id_hex),
                })
            })?;
        if (encrypted.len() as u64) != blob_ref.ciphertext_bytes
            || sha256_slices(&[&encrypted]) != expected_cipher_sha
        {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!("encrypted blob {} corrupted on disk", blob_ref.blob_id_hex),
                },
            ));
        }
        let plaintext = creds.decrypt_blob(aad, &encrypted)?;
        if (plaintext.len() as u64) != blob_ref.plaintext_bytes
            || sha256_slices(&[&plaintext]) != expected_plain_sha
        {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!(
                        "decrypted blob {} plaintext digest mismatch",
                        blob_ref.blob_id_hex
                    ),
                },
            ));
        }
        Ok(plaintext)
    }

    fn remove_private_blob(
        &mut self,
        blob_ref: &EncryptedBlobRefV1,
    ) -> Result<(), DpAuthorityError> {
        let _ = decode_hex_exact::<32>(&blob_ref.blob_id_hex).map_err(|_| {
            DpAuthorityError::InvalidBoundaryPath("invalid blob_id_hex".to_string())
        })?;
        let blob_path = self.blobs_dir.join(format!("{}.enc", blob_ref.blob_id_hex));
        reject_path_or_parent_symlink(&blob_path)?;
        match fs::remove_file(&blob_path) {
            Ok(()) => {
                sync_parent_dir(&blob_path)?;
                Ok(())
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(DpAuthorityError::Io(e)),
        }
    }
}

struct DomainLockGuard(File);

impl Drop for DomainLockGuard {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.0);
    }
}

/// Independent filesystem implementation of [`DpSpendAnchorStoreV1`] (`Plan Addendum #1`).
///
/// Stored strictly disjoint from both the public run bundle AND the private lineage authority
/// directory, using an exclusive domain-wide lock (`domain_<id>.lock`) so concurrent lineages
/// sharing one `privacy_domain_id` serialize budget reservations and spends atomically.
#[derive(Debug, Clone)]
pub struct FileDpSpendAnchorStoreV1 {
    anchor_dir: PathBuf,
    lock_wait_timeout: Duration,
}

impl FileDpSpendAnchorStoreV1 {
    /// Open or create an independent spend anchor directory validated disjoint from `bundle_dir`
    /// and `authority_dir`.
    pub fn open_disjoint(
        anchor_dir: impl AsRef<Path>,
        bundle_dir: impl AsRef<Path>,
        authority_dir: impl AsRef<Path>,
    ) -> Result<Self, DpAuthorityError> {
        let anchor_dir = anchor_dir.as_ref();
        validate_private_dir_outside_bundle(anchor_dir, bundle_dir.as_ref())?;
        validate_private_dir_outside_bundle(anchor_dir, authority_dir.as_ref())?;
        fs::create_dir_all(anchor_dir)?;
        enforce_private_dir_mode(anchor_dir)?;
        Ok(Self {
            anchor_dir: anchor_dir.to_path_buf(),
            lock_wait_timeout: Duration::from_secs(5),
        })
    }

    /// Root directory of this independent spend anchor store.
    pub fn anchor_dir(&self) -> &Path {
        &self.anchor_dir
    }

    fn domain_paths(
        &self,
        privacy_domain_id_hex: &str,
    ) -> Result<(PathBuf, PathBuf), DpAuthorityError> {
        let _ = decode_hex_exact::<32>(privacy_domain_id_hex).map_err(|_| {
            DpAuthorityError::InvalidBoundaryPath("invalid privacy_domain_id_hex".to_string())
        })?;
        let lock_path = self
            .anchor_dir
            .join(format!("domain_{privacy_domain_id_hex}.lock"));
        let anchor_path = self
            .anchor_dir
            .join(format!("domain_{privacy_domain_id_hex}.anchor.json"));
        reject_if_symlink(&lock_path)?;
        reject_if_symlink(&anchor_path)?;
        Ok((lock_path, anchor_path))
    }

    fn acquire_domain_lock(&self, lock_path: &Path) -> Result<DomainLockGuard, DpAuthorityError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        enforce_private_file_mode(lock_path)?;
        let start = Instant::now();
        loop {
            match FileExt::try_lock(&file) {
                Ok(()) => return Ok(DomainLockGuard(file)),
                Err(TryLockError::WouldBlock) => {
                    if start.elapsed() >= self.lock_wait_timeout {
                        return Err(DpAuthorityError::LockUnavailable(format!(
                            "timed out acquiring domain spend anchor lock {}",
                            lock_path.display()
                        )));
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(TryLockError::Error(e)) => return Err(DpAuthorityError::Io(e)),
            }
        }
    }

    fn read_anchor_locked(
        &self,
        anchor_path: &Path,
        expected_pubkey_bytes: &[u8; 32],
    ) -> Result<Option<DpSpendAnchorRecordV1>, DpAuthorityError> {
        match open_regular_no_symlink(anchor_path) {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(DpAuthorityError::Io(e)),
        }
        let bytes = read_bytes_bounded(anchor_path, MAX_SINGLE_ARTIFACT_BYTES)?;
        let record: DpSpendAnchorRecordV1 = parse_json_slice(&bytes).map_err(|e| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                detail: format!("failed to parse spend anchor JSON: {e}"),
            })
        })?;
        record.verify_signature(expected_pubkey_bytes)?;
        let _ = record.profile_identity.validate_and_decode().map_err(|e| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                detail: format!("spend anchor profile_identity invalid: {e}"),
            })
        })?;
        let _ = record.decode_cumulative_orders()?;
        Ok(Some(record))
    }

    fn write_anchor_locked(
        &self,
        anchor_path: &Path,
        record: &mut DpSpendAnchorRecordV1,
        creds: &DpAuthorityCredentialsV1,
    ) -> Result<(), DpAuthorityError> {
        record.sign_in_place(creds)?;
        write_json_pretty_atomic(anchor_path, record)?;
        enforce_private_file_mode(anchor_path)?;
        Ok(())
    }
}

impl DpSpendAnchorStoreV1 for FileDpSpendAnchorStoreV1 {
    fn load_anchor(
        &self,
        privacy_domain_id_hex: &str,
        expected_pubkey_bytes: &[u8; 32],
    ) -> Result<Option<DpSpendAnchorRecordV1>, DpAuthorityError> {
        let (lock_path, anchor_path) = self.domain_paths(privacy_domain_id_hex)?;
        let _guard = self.acquire_domain_lock(&lock_path)?;
        self.read_anchor_locked(&anchor_path, expected_pubkey_bytes)
    }

    fn ensure_domain_initialized(
        &self,
        privacy_domain_id_hex: &str,
        profile_identity: &CanonicalDpProfileIdentityV2,
        authority_state_digest_hex: &str,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError> {
        let (lock_path, anchor_path) = self.domain_paths(privacy_domain_id_hex)?;
        let _guard = self.acquire_domain_lock(&lock_path)?;
        if let Some(existing) = self.read_anchor_locked(&anchor_path, creds.public_key_bytes())? {
            if existing.profile_identity != *profile_identity
                || existing.privacy_domain_id_hex != privacy_domain_id_hex
            {
                return Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                        detail: "existing privacy domain spend anchor profile mismatches configured profile".to_string(),
                    },
                ));
            }
            return Ok(existing);
        }
        let mut record = DpSpendAnchorRecordV1 {
            schema_version: DP_SPEND_ANCHOR_SCHEMA_V1.to_string(),
            privacy_domain_id_hex: privacy_domain_id_hex.to_string(),
            profile_identity: profile_identity.clone(),
            spend_sequence: 0,
            committed_rounds: 0,
            cumulative_rdp_orders_hex: encode_hex_orders(&[0.0; RDP_GRID_LEN])?,
            authority_state_digest_hex: authority_state_digest_hex.to_string(),
            last_attempt_id: None,
            last_ownership: None,
            active_reservations: BTreeMap::new(),
            committed_attempts: BTreeMap::new(),
            lineage_watermarks: BTreeMap::new(),
            ts_unix_ns,
            record_digest_hex: String::new(),
            signer_public_key_hex: String::new(),
            signature_hex: String::new(),
        };
        self.write_anchor_locked(&anchor_path, &mut record, creds)?;
        Ok(record)
    }

    fn register_lineage_watermark(
        &self,
        privacy_domain_id_hex: &str,
        run_id: RunId,
        spend_sequence: u64,
        ownership: CoordinatorOwnershipGenerationV1,
        authority_state_digest_hex: &str,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError> {
        let (lock_path, anchor_path) = self.domain_paths(privacy_domain_id_hex)?;
        let _guard = self.acquire_domain_lock(&lock_path)?;
        let mut anchor = self
            .read_anchor_locked(&anchor_path, creds.public_key_bytes())?
            .ok_or_else(|| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor not initialized for privacy domain".to_string(),
                })
            })?;
        let run_key = hex_lower(run_id.as_bytes());
        if let Some(existing) = anchor.lineage_watermarks.get(&run_key) {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: format!(
                        "lineage {run_key} already registered in spend anchor at spend_sequence {}",
                        existing.spend_sequence
                    ),
                },
            ));
        }
        anchor.lineage_watermarks.insert(
            run_key,
            DpLineageSpendWatermarkV1 {
                run_id,
                spend_sequence,
                last_attempt_id: String::new(),
                last_attempt_phase: "configured".to_string(),
                ownership,
                authority_state_digest_hex: authority_state_digest_hex.to_string(),
            },
        );
        anchor.ts_unix_ns = ts_unix_ns;
        self.write_anchor_locked(&anchor_path, &mut anchor, creds)?;
        Ok(anchor)
    }

    fn reserve_domain_budget(
        &self,
        privacy_domain_id_hex: &str,
        profile: DpMechanismProfileV1,
        run_id: RunId,
        round_id: u64,
        attempt_id: &str,
        subsampling_rate_q: f64,
        ownership: CoordinatorOwnershipGenerationV1,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError> {
        let profile_identity = CanonicalDpProfileIdentityV2::from_profile(profile)?;
        if !verified_dp_adjacency_subsampling_supported_v1(profile.adjacency, subsampling_rate_q) {
            return Err(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
        let (lock_path, anchor_path) = self.domain_paths(privacy_domain_id_hex)?;
        let _guard = self.acquire_domain_lock(&lock_path)?;
        let mut anchor = self
            .read_anchor_locked(&anchor_path, creds.public_key_bytes())?
            .ok_or_else(|| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor not initialized for privacy domain".to_string(),
                })
            })?;
        if anchor.profile_identity != profile_identity {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor profile mismatch on reservation".to_string(),
                },
            ));
        }
        let run_key = hex_lower(run_id.as_bytes());
        if let Some(wm) = anchor.lineage_watermarks.get(&run_key) {
            check_ownership_fencing(wm.ownership, ownership)?;
        }
        if anchor.committed_attempts.contains_key(attempt_id) {
            return Ok(anchor);
        }
        if let Some(existing) = anchor.active_reservations.get(attempt_id) {
            if existing.run_id == run_id && existing.round_id == round_id {
                return Ok(anchor);
            }
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: format!("conflicting reservation for attempt_id {attempt_id}"),
                },
            ));
        }

        // Compute conservative upper bound across cumulative spend + ALL active reservations + this attempt.
        let mut projected = anchor.decode_cumulative_orders()?;
        let mut projected_count = anchor.committed_rounds;
        for res in anchor.active_reservations.values() {
            let step = decode_hex_orders_checked(&res.step_rdp_orders_hex)?;
            projected = compose_rdp_schedules_upper_v2(&projected, &step)?;
            projected_count = projected_count
                .checked_add(1)
                .ok_or(DpAuthorityError::PrivacyBudgetExhausted)?;
        }
        let new_step = compute_round_rdp_schedule_enclosure_v2(
            subsampling_rate_q,
            profile.effective_noise_multiplier(),
        )?;
        projected = compose_rdp_schedules_upper_v2(&projected, &new_step.orders)?;
        projected_count = projected_count
            .checked_add(1)
            .ok_or(DpAuthorityError::PrivacyBudgetExhausted)?;
        if projected_count > DP_MAX_CHARGED_ATTEMPTS_V2 {
            return Err(DpAuthorityError::PrivacyBudgetExhausted);
        }
        let conv = convert_rdp_to_approx_dp_enclosure_v2(
            &projected,
            profile.target_delta,
            profile.conversion_formula,
        )?;
        if conv.epsilon_upper > profile.max_epsilon {
            return Err(DpAuthorityError::PrivacyBudgetExhausted);
        }

        anchor.active_reservations.insert(
            attempt_id.to_string(),
            DpDomainReservationV1 {
                attempt_id: attempt_id.to_string(),
                run_id,
                round_id,
                subsampling_rate_q_hex: encode_f64_canonical_le_hex(subsampling_rate_q)?,
                step_rdp_orders_hex: encode_hex_orders(&new_step.orders)?,
                ownership,
                ts_unix_ns,
            },
        );
        if let Some(wm) = anchor.lineage_watermarks.get_mut(&run_key) {
            wm.ownership = ownership;
        }
        anchor.ts_unix_ns = ts_unix_ns;
        self.write_anchor_locked(&anchor_path, &mut anchor, creds)?;
        Ok(anchor)
    }

    fn release_domain_reservation(
        &self,
        privacy_domain_id_hex: &str,
        run_id: RunId,
        attempt_id: &str,
        ownership: CoordinatorOwnershipGenerationV1,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError> {
        let (lock_path, anchor_path) = self.domain_paths(privacy_domain_id_hex)?;
        let _guard = self.acquire_domain_lock(&lock_path)?;
        let mut anchor = self
            .read_anchor_locked(&anchor_path, creds.public_key_bytes())?
            .ok_or_else(|| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor not initialized".to_string(),
                })
            })?;
        let run_key = hex_lower(run_id.as_bytes());
        if let Some(wm) = anchor.lineage_watermarks.get(&run_key) {
            check_ownership_fencing(wm.ownership, ownership)?;
        }
        let should_remove = anchor
            .active_reservations
            .get(attempt_id)
            .is_some_and(|r| r.run_id == run_id);
        if should_remove {
            anchor.active_reservations.remove(attempt_id);
            if let Some(wm) = anchor.lineage_watermarks.get_mut(&run_key) {
                wm.ownership = ownership;
            }
            anchor.ts_unix_ns = ts_unix_ns;
            self.write_anchor_locked(&anchor_path, &mut anchor, creds)?;
        }
        Ok(anchor)
    }

    fn release_stale_lineage_reservations(
        &self,
        privacy_domain_id_hex: &str,
        run_id: RunId,
        keep_attempt_id: Option<&str>,
        ownership: CoordinatorOwnershipGenerationV1,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError> {
        let (lock_path, anchor_path) = self.domain_paths(privacy_domain_id_hex)?;
        let _guard = self.acquire_domain_lock(&lock_path)?;
        let mut anchor = self
            .read_anchor_locked(&anchor_path, creds.public_key_bytes())?
            .ok_or_else(|| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor not initialized".to_string(),
                })
            })?;
        let run_key = hex_lower(run_id.as_bytes());
        if let Some(wm) = anchor.lineage_watermarks.get(&run_key) {
            check_ownership_fencing(wm.ownership, ownership)?;
        }
        let before_len = anchor.active_reservations.len();
        anchor.active_reservations.retain(|aid, res| {
            if res.run_id != run_id {
                return true;
            }
            keep_attempt_id.is_some_and(|keep| keep == aid.as_str())
        });
        if anchor.active_reservations.len() != before_len {
            if let Some(wm) = anchor.lineage_watermarks.get_mut(&run_key) {
                wm.ownership = ownership;
            }
            anchor.ts_unix_ns = ts_unix_ns;
            self.write_anchor_locked(&anchor_path, &mut anchor, creds)?;
        }
        Ok(anchor)
    }

    fn commit_domain_spend(
        &self,
        privacy_domain_id_hex: &str,
        profile: DpMechanismProfileV1,
        run_id: RunId,
        round_id: u64,
        attempt_id: &str,
        parent_digest_hex: &str,
        subsampling_rate_q: f64,
        ownership: CoordinatorOwnershipGenerationV1,
        initial_phase: &str,
        authority_state_digest_hex: &str,
        abandoned_attempt: bool,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<(DpDebitAuthorizationV1, DpSpendAnchorRecordV1), DpAuthorityError> {
        let profile_identity = CanonicalDpProfileIdentityV2::from_profile(profile)?;
        if !verified_dp_adjacency_subsampling_supported_v1(profile.adjacency, subsampling_rate_q) {
            return Err(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
        let target_rank = lineage_phase_rank(initial_phase).ok_or_else(|| {
            DpAuthorityError::InvalidStateTransition {
                expected: "valid lineage phase".to_string(),
                actual: initial_phase.to_string(),
            }
        })?;
        let (lock_path, anchor_path) = self.domain_paths(privacy_domain_id_hex)?;
        let _guard = self.acquire_domain_lock(&lock_path)?;
        let mut anchor = self
            .read_anchor_locked(&anchor_path, creds.public_key_bytes())?
            .ok_or_else(|| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor not initialized for privacy domain".to_string(),
                })
            })?;
        if anchor.profile_identity != profile_identity {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor profile mismatch on commit".to_string(),
                },
            ));
        }
        let run_key = hex_lower(run_id.as_bytes());
        if let Some(wm) = anchor.lineage_watermarks.get(&run_key) {
            check_ownership_fencing(wm.ownership, ownership)?;
        }

        // Idempotent by attempt_id: NEVER double-charge, NEVER refund, fail closed on conflicting
        // payload or phase regression (e.g., re-claiming an attempt already past eval_claimed)!
        if let Some(existing_auth) = anchor.committed_attempts.get(attempt_id).cloned() {
            let expected_q_hex = encode_f64_canonical_le_hex(subsampling_rate_q)?;
            if existing_auth.run_id != run_id
                || existing_auth.round_id != round_id
                || existing_auth.parent_digest_hex != parent_digest_hex
                || existing_auth.subsampling_rate_q_hex != expected_q_hex
                || existing_auth.profile_identity != profile_identity
                || existing_auth.abandoned_attempt
            {
                return Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                        detail: format!(
                            "conflicting debit commit payload for already-charged attempt_id {attempt_id}"
                        ),
                    },
                ));
            }
            if let Some(wm) = anchor.lineage_watermarks.get_mut(&run_key) {
                let current_rank = lineage_phase_rank(&wm.last_attempt_phase).unwrap_or(u8::MAX);
                if wm.last_attempt_id != attempt_id || current_rank > target_rank {
                    return Err(DpAuthorityError::Halted(
                        DpAuthorityHaltReasonV1::SpendAnchorRollbackDetected {
                            anchor_spend_sequence: wm.spend_sequence,
                            journal_spend_sequence: existing_auth.spend_sequence,
                        },
                    ));
                }
                if target_rank > current_rank
                    || wm.ownership != ownership
                    || wm.authority_state_digest_hex != authority_state_digest_hex
                {
                    wm.last_attempt_phase = initial_phase.to_string();
                    wm.ownership = ownership;
                    wm.authority_state_digest_hex = authority_state_digest_hex.to_string();
                    anchor.authority_state_digest_hex = authority_state_digest_hex.to_string();
                    anchor.last_ownership = Some(ownership);
                    anchor.ts_unix_ns = ts_unix_ns;
                    self.write_anchor_locked(&anchor_path, &mut anchor, creds)?;
                }
            }
            return Ok((existing_auth, anchor));
        }

        // Verify domain-wide budget accounting for OTHER active reservations + this spend.
        let prev_cum = anchor.decode_cumulative_orders()?;
        let next_spend_seq = anchor
            .spend_sequence
            .checked_add(1)
            .ok_or(DpAuthorityError::PrivacyBudgetExhausted)?;
        let auth = DpDebitAuthorizationV1::derive(
            privacy_domain_id_hex.to_string(),
            run_id,
            round_id,
            attempt_id.to_string(),
            parent_digest_hex,
            profile,
            profile.clipping_radius_tau,
            subsampling_rate_q,
            &prev_cum,
            anchor.committed_rounds,
            next_spend_seq,
            ts_unix_ns,
            abandoned_attempt,
        )?;

        let new_cum = decode_hex_orders_checked(&auth.cumulative_rdp_orders_hex)?;
        let mut with_other_res = new_cum;
        let mut total_rounds = auth.committed_rounds;
        for (res_id, res) in &anchor.active_reservations {
            if res_id == attempt_id {
                continue;
            }
            let step = decode_hex_orders_checked(&res.step_rdp_orders_hex)?;
            with_other_res = compose_rdp_schedules_upper_v2(&with_other_res, &step)?;
            total_rounds = total_rounds
                .checked_add(1)
                .ok_or(DpAuthorityError::PrivacyBudgetExhausted)?;
        }
        if total_rounds > DP_MAX_CHARGED_ATTEMPTS_V2 {
            return Err(DpAuthorityError::PrivacyBudgetExhausted);
        }
        let conv_all = convert_rdp_to_approx_dp_enclosure_v2(
            &with_other_res,
            profile.target_delta,
            profile.conversion_formula,
        )?;
        if conv_all.epsilon_upper > profile.max_epsilon {
            return Err(DpAuthorityError::PrivacyBudgetExhausted);
        }

        anchor.active_reservations.remove(attempt_id);
        anchor.spend_sequence = next_spend_seq;
        anchor.committed_rounds = auth.committed_rounds;
        anchor.cumulative_rdp_orders_hex = auth.cumulative_rdp_orders_hex.clone();
        anchor.authority_state_digest_hex = authority_state_digest_hex.to_string();
        anchor.last_attempt_id = Some(attempt_id.to_string());
        anchor.last_ownership = Some(ownership);
        anchor
            .committed_attempts
            .insert(attempt_id.to_string(), auth.clone());
        anchor.lineage_watermarks.insert(
            run_key,
            DpLineageSpendWatermarkV1 {
                run_id,
                spend_sequence: next_spend_seq,
                last_attempt_id: attempt_id.to_string(),
                last_attempt_phase: if abandoned_attempt {
                    "abandoned".to_string()
                } else {
                    initial_phase.to_string()
                },
                ownership,
                authority_state_digest_hex: authority_state_digest_hex.to_string(),
            },
        );
        anchor.ts_unix_ns = ts_unix_ns;
        self.write_anchor_locked(&anchor_path, &mut anchor, creds)?;
        Ok((auth, anchor))
    }

    fn update_lineage_watermark(
        &self,
        privacy_domain_id_hex: &str,
        run_id: RunId,
        attempt_id: &str,
        phase: &str,
        ownership: CoordinatorOwnershipGenerationV1,
        authority_state_digest_hex: &str,
        creds: &DpAuthorityCredentialsV1,
        ts_unix_ns: u64,
    ) -> Result<DpSpendAnchorRecordV1, DpAuthorityError> {
        let new_rank =
            lineage_phase_rank(phase).ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "valid lineage phase".to_string(),
                actual: phase.to_string(),
            })?;
        let (lock_path, anchor_path) = self.domain_paths(privacy_domain_id_hex)?;
        let _guard = self.acquire_domain_lock(&lock_path)?;
        let mut anchor = self
            .read_anchor_locked(&anchor_path, creds.public_key_bytes())?
            .ok_or_else(|| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "spend anchor not initialized".to_string(),
                })
            })?;
        let run_key = hex_lower(run_id.as_bytes());
        if let Some(wm) = anchor.lineage_watermarks.get(&run_key) {
            check_ownership_fencing(wm.ownership, ownership)?;
            if wm.last_attempt_id == attempt_id {
                let old_rank = lineage_phase_rank(&wm.last_attempt_phase).unwrap_or(u8::MAX);
                if new_rank < old_rank || (old_rank == 5 && wm.last_attempt_phase != phase) {
                    return Err(DpAuthorityError::Halted(
                        DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                            detail: format!(
                                "illegal phase transition {} -> {} for attempt {}",
                                wm.last_attempt_phase, phase, attempt_id
                            ),
                        },
                    ));
                }
            }
        }
        if phase == "abandoned" {
            if let Some(committed_auth) = anchor.committed_attempts.get_mut(attempt_id) {
                if committed_auth.run_id != run_id {
                    return Err(DpAuthorityError::Halted(
                        DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                            detail: format!(
                                "attempt_id {attempt_id} belongs to a different run_id in spend anchor"
                            ),
                        },
                    ));
                }
                committed_auth.abandoned_attempt = true;
            }
        } else if phase == "committed" {
            if let Some(committed_auth) = anchor.committed_attempts.get(attempt_id) {
                if committed_auth.abandoned_attempt {
                    return Err(DpAuthorityError::Halted(
                        DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                            detail: format!(
                                "attempt_id {attempt_id} already marked abandoned; cannot mark committed"
                            ),
                        },
                    ));
                }
            }
        }
        anchor.authority_state_digest_hex = authority_state_digest_hex.to_string();
        anchor.last_ownership = Some(ownership);
        if let Some(wm) = anchor.lineage_watermarks.get_mut(&run_key) {
            if wm.last_attempt_id == attempt_id {
                wm.last_attempt_phase = phase.to_string();
                wm.ownership = ownership;
                wm.authority_state_digest_hex = authority_state_digest_hex.to_string();
            }
        }
        anchor.ts_unix_ns = ts_unix_ns;
        self.write_anchor_locked(&anchor_path, &mut anchor, creds)?;
        Ok(anchor)
    }
}

/// Recovered pre-evaluation collection attempt (`AttemptSampled -> AttemptSampled`).
#[derive(Debug, Clone)]
pub struct ResumedAttemptV1 {
    pub attempt_id: String,
    pub round_id: u64,
    pub sampled_cohort: SampledDpCohortV1,
    pub collection_cutoff: DpCollectionCutoffV1,
    pub parent_model_digest_hex: String,
    pub parent_optimizer_digest_hex: Option<String>,
    pub admitted_updates: BTreeMap<PeerId, GradientUpdate>,
    /// Exact persisted canonical V2 submission digests keyed by `PeerId` (`[C1]`).
    pub admitted_payload_digests: BTreeMap<PeerId, [u8; 32]>,
    pub equivocated_peers: BTreeSet<PeerId>,
    pub already_charged: bool,
    pub debit_authorization: Option<DpDebitAuthorizationV1>,
}

/// Recovered abandoned attempt requiring a fresh attempt draw & fresh charge (`SpentAbandoned`).
#[derive(Debug, Clone)]
pub struct AbandonedAttemptRecoveryV1 {
    pub abandoned_attempt_id: String,
    pub round_id: u64,
    pub debit_authorization: DpDebitAuthorizationV1,
    /// Privately persisted equivocation set carried across rounds under certified DP (`[M1]`).
    pub equivocated_peers: BTreeSet<PeerId>,
}

/// Recovered `SanitizedDurable` result for approved post-processing without re-running the DP mechanism.
#[derive(Debug, Clone)]
pub struct SanitizedAttemptRecoveryV1 {
    pub attempt_id: String,
    pub round_id: u64,
    pub parent_model_digest_hex: String,
    pub parent_optimizer_digest_hex: Option<String>,
    pub noisy_mean_update: Vec<f32>,
    pub verified_proof: VerifiedDpMechanismRoundV1,
    pub debit_authorization: DpDebitAuthorizationV1,
    pub execution_attestation: DpExecutionAttestationV1,
}

/// Recovered `PublicationReady` transactional outbox package for idempotent redelivery.
#[derive(Debug, Clone)]
pub struct PublicationPackageRecoveryV1 {
    pub attempt_id: String,
    pub round_id: u64,
    pub package: PrivatePublicationPackageV1,
    pub publication_identity: DpPublicationIdentityV1,
    pub debit_authorization: DpDebitAuthorizationV1,
    pub execution_attestation: DpExecutionAttestationV1,
}

/// Reconciled committed package identity when a crash occurred after `committed_head.json` publication.
#[derive(Debug, Clone)]
pub struct CommittedAttemptRecoveryV1 {
    pub attempt_id: String,
    pub round_id: u64,
    pub publication_identity: DpPublicationIdentityV1,
}

/// Typed outcome of startup / restart recovery across the 4-profile × 4-crash-position matrix.
#[derive(Debug, Clone)]
pub enum DpRecoveryOutcomeV1 {
    /// Lineage is cleanly at `Configured` or `Committed` and ready to sample the next round.
    ReadyForNextRound {
        committed_rounds: u64,
        spend_sequence: u64,
        model_generation: u64,
        /// Privately persisted equivocation set carried across rounds under certified DP (`[M1]`).
        equivocated_peers: BTreeSet<PeerId>,
    },
    /// Pre-evaluation crash under a resumable profile: continue the exact same attempt & cohort.
    ResumeCollection(ResumedAttemptV1),
    /// Charge preserved as `SpentAbandoned`; caller must begin a fresh attempt with a fresh draw.
    AbandonedNeedsFreshAttempt(AbandonedAttemptRecoveryV1),
    /// Crash after `SanitizedDurable`: reuse exact noisy aggregate & frozen parent without re-running DP.
    ResumePostProcessing(SanitizedAttemptRecoveryV1),
    /// Crash after `PublicationReady` before public head commit: redeliver exact immutable package.
    RedeliverPublication(PublicationPackageRecoveryV1),
    /// Crash after authoritative public head commit: reconciled identical committed package.
    ReconciledCommitted(CommittedAttemptRecoveryV1),
    /// Under `HaltAfterMidRoundCrash`, authoritative public publication already succeeded and was
    /// reconciled, while next-round certified continuation is explicitly halted (Plan Addendum #2).
    CommittedThenHalted {
        committed: CommittedAttemptRecoveryV1,
        reason: DpAuthorityHaltReasonV1,
    },
    /// Certified continuation is halted (either by frozen `HaltAfterMidRoundCrash` policy or by an
    /// integrity/rollback/missing-blob violation).
    Halted(DpAuthorityHaltReasonV1),
}

/// Unified Durable DP Attempt Controller orchestrating the private authority journal, independent
/// domain spend anchor, encrypted private blobs, and sanitized public ledger projection
/// (`Amendment D`, Plan Addendum #1 & #2, `Wave 17B-3`).
pub struct DpAttemptControllerV1<A: DpAttemptAuthorityStoreV1, S: DpSpendAnchorStoreV1> {
    authority_store: A,
    spend_anchor: S,
    creds: DpAuthorityCredentialsV1,
    ownership: CoordinatorOwnershipGenerationV1,
    tip: Option<DpAuthorityJournalRecordV1>,
    fault_hook: Option<DpAuthorityFaultHookV1>,
}

impl<A: DpAttemptAuthorityStoreV1, S: DpSpendAnchorStoreV1> DpAttemptControllerV1<A, S> {
    /// Construct a controller bound to `authority_store`, `spend_anchor`, `creds`, and `ownership`.
    pub fn new(
        authority_store: A,
        spend_anchor: S,
        creds: DpAuthorityCredentialsV1,
        ownership: CoordinatorOwnershipGenerationV1,
    ) -> Self {
        Self {
            authority_store,
            spend_anchor,
            creds,
            ownership,
            tip: None,
            fault_hook: None,
        }
    }

    /// Install a one-shot deterministic fault hook for crash-recovery testing.
    pub fn set_fault_hook(&mut self, hook: Option<DpAuthorityFaultHookV1>) {
        self.fault_hook = hook;
    }

    /// Borrow the latest verified journal tip record, if configured/recovered.
    pub fn tip(&self) -> Option<&DpAuthorityJournalRecordV1> {
        self.tip.as_ref()
    }

    /// Borrow the active coordinator ownership generation.
    pub const fn ownership(&self) -> CoordinatorOwnershipGenerationV1 {
        self.ownership
    }

    /// Borrow the underlying spend anchor store.
    pub const fn spend_anchor(&self) -> &S {
        &self.spend_anchor
    }

    fn take_fault(&mut self, expected: DpAuthorityFaultHookV1) -> Result<(), DpAuthorityError> {
        if self.fault_hook == Some(expected) {
            self.fault_hook = None;
            return Err(DpAuthorityError::Io(io::Error::other(format!(
                "injected DP authority fault at {expected:?}"
            ))));
        }
        if self.fault_hook == Some(DpAuthorityFaultHookV1::SimulateDiskFull) {
            self.fault_hook = None;
            return Err(DpAuthorityError::Io(io::Error::new(
                io::ErrorKind::WriteZero,
                "injected disk full (ENOSPC) during DP authority write",
            )));
        }
        Ok(())
    }

    fn blob_aad(
        privacy_domain_id_hex: &str,
        run_id: RunId,
        round_id: u64,
        attempt_id: &str,
        kind: &str,
    ) -> Vec<u8> {
        let mut aad = Vec::with_capacity(160);
        aad.extend_from_slice(b"swarmtorch.dp_authority.blob.aad.v1\0");
        aad.extend_from_slice(privacy_domain_id_hex.as_bytes());
        aad.push(0);
        aad.extend_from_slice(run_id.as_bytes());
        aad.extend_from_slice(&round_id.to_le_bytes());
        aad.extend_from_slice(attempt_id.as_bytes());
        aad.push(0);
        aad.extend_from_slice(kind.as_bytes());
        aad
    }

    /// Decode the privately persisted equivocation set from the current journal tip (`[M1]`).
    pub fn tip_equivocated_peers(&self) -> Result<BTreeSet<PeerId>, DpAuthorityError> {
        let Some(tip) = self.tip.as_ref() else {
            return Ok(BTreeSet::new());
        };
        decode_equivocated_peers_hex(&tip.equivocated_peers_hex)
    }

    /// Return all domain-wide committed debit authorizations up through `up_to_spend_sequence`
    /// sorted strictly by `spend_sequence` ascending (`1..=up_to_spend_sequence`, `[C3]`).
    pub fn ordered_domain_authorizations_up_to(
        &self,
        up_to_spend_sequence: u64,
    ) -> Result<Vec<DpDebitAuthorizationV1>, DpAuthorityError> {
        let tip = self
            .tip
            .as_ref()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "initialized authority".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        let anchor = self
            .spend_anchor
            .load_anchor(&tip.privacy_domain_id_hex, self.creds.public_key_bytes())?
            .ok_or_else(|| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "missing spend anchor for domain ledger projection".to_string(),
                })
            })?;
        ordered_authorizations_from_anchor(&anchor, up_to_spend_sequence)
    }

    /// Idempotently project all contiguous domain-wide spend authorizations (`1..=target_auth.spend_sequence`)
    /// from the independent private spend anchor into `run_dir/dp/ledger.ndjson` (`[C3]`, `[H3]`).
    ///
    /// Because [`DpDebitAuthorizationV1`] contains only sanitized accounting metadata (never private
    /// cohort membership, raw updates, or participant counts), projecting prior domain spends keeps
    /// every lineage bundle's `dp/ledger.ndjson` contiguous (`1..=T`) and bit-exact under `AddUpper_v`.
    pub fn project_domain_ledger_v2_durable(
        &self,
        run_dir: &Path,
        target_auth: &DpDebitAuthorizationV1,
        target_abandoned_override: Option<bool>,
        allow_existing_non_abandoned_self: bool,
    ) -> Result<(), DpAuthorityError> {
        let ordered = self.ordered_domain_authorizations_up_to(target_auth.spend_sequence)?;
        if ordered.last().map(|a| a.attempt_id.as_str()) != Some(target_auth.attempt_id.as_str()) {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: format!(
                        "target attempt {} missing or out of sequence in domain spend anchor",
                        target_auth.attempt_id
                    ),
                },
            ));
        }
        project_ordered_domain_authorizations_v2(
            run_dir,
            &ordered,
            Some((
                target_auth.attempt_id.as_str(),
                target_abandoned_override.unwrap_or(target_auth.abandoned_attempt),
                allow_existing_non_abandoned_self,
            )),
        )
    }

    /// Initialize Round-0 `Configured` state, freezing `recovery_profile`, `profile`, `q`,
    /// `privacy_domain_id`, and the independent spend anchor (`Amendment D` Case 1).
    #[allow(clippy::too_many_arguments)]
    pub fn configure_genesis(
        &mut self,
        privacy_domain_id: [u8; 32],
        run_id: RunId,
        profile: DpMechanismProfileV1,
        subsampling_rate_q: f64,
        recovery_profile: DpRecoveryProfileV1,
        genesis_model_digest_hex: &str,
        genesis_optimizer_digest_hex: Option<String>,
        ts_unix_ns: u64,
    ) -> Result<DpAuthorityJournalRecordV1, DpAuthorityError> {
        let existing = self.authority_store.load_journal_records()?;
        if !existing.is_empty() {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "empty journal for configure_genesis".to_string(),
                actual: format!("{} existing records", existing.len()),
            });
        }
        let profile_identity = CanonicalDpProfileIdentityV2::from_profile(profile)?;
        if !profile_identity.guarantees_differential_privacy
            || !verified_dp_adjacency_subsampling_supported_v1(
                profile.adjacency,
                subsampling_rate_q,
            )
        {
            return Err(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
        let _ = decode_hex_exact::<32>(genesis_model_digest_hex)
            .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        if let Some(ref opt_hex) = genesis_optimizer_digest_hex {
            let _ = decode_hex_exact::<32>(opt_hex)
                .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        }

        let privacy_domain_id_hex = hex_lower(&privacy_domain_id);
        let q_hex = encode_f64_canonical_le_hex(subsampling_rate_q)?;
        let zero_prev =
            "0000000000000000000000000000000000000000000000000000000000000000".to_string();

        // Check/initialize domain spend anchor (inherits existing domain spend if another lineage
        // already spent budget in this shared privacy_domain_id!).
        let anchor = self.spend_anchor.ensure_domain_initialized(
            &privacy_domain_id_hex,
            &profile_identity,
            &zero_prev,
            &self.creds,
            ts_unix_ns,
        )?;

        let mut record = DpAuthorityJournalRecordV1 {
            schema_version: DP_AUTHORITY_JOURNAL_SCHEMA_V1.to_string(),
            record_index: 0,
            prev_record_digest_hex: zero_prev.clone(),
            privacy_domain_id_hex: privacy_domain_id_hex.clone(),
            run_id,
            round_id: 0,
            attempt_id: None,
            spend_sequence: anchor.spend_sequence,
            model_generation: 0,
            ownership: self.ownership,
            recovery_profile,
            profile_identity,
            subsampling_rate_q_hex: q_hex,
            committed_rounds: anchor.committed_rounds,
            cumulative_rdp_orders_hex: anchor.cumulative_rdp_orders_hex.clone(),
            state: DpAttemptStateV1::Configured,
            parent_model_digest_hex: genesis_model_digest_hex.to_string(),
            parent_optimizer_digest_hex: genesis_optimizer_digest_hex,
            collection_cutoff: None,
            cohort_blob_ref: None,
            admitted_update_refs: BTreeMap::new(),
            equivocated_peers_hex: Vec::new(),
            debit_authorization: None,
            sanitized_blob_ref: None,
            execution_attestation: None,
            publication_blob_ref: None,
            publication_identity: None,
            ts_unix_ns,
            record_digest_hex: String::new(),
            signer_public_key_hex: String::new(),
            signature_hex: String::new(),
        };
        record.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&zero_prev, &record)?;
        self.spend_anchor.register_lineage_watermark(
            &privacy_domain_id_hex,
            run_id,
            record.spend_sequence,
            self.ownership,
            &record.record_digest_hex,
            &self.creds,
            ts_unix_ns,
        )?;
        self.tip = Some(record.clone());
        self.take_fault(DpAuthorityFaultHookV1::FailAfterConfigure)?;
        Ok(record)
    }

    fn record_halt(
        &mut self,
        tip: &DpAuthorityJournalRecordV1,
        reason: DpAuthorityHaltReasonV1,
        ts_unix_ns: u64,
    ) -> Result<DpAuthorityHaltReasonV1, DpAuthorityError> {
        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal record_index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        next.state = DpAttemptStateV1::Halted {
            reason: reason.clone(),
        };
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        let _ = self
            .authority_store
            .append_journal_record(&tip.record_digest_hex, &next);
        self.tip = Some(next);
        Ok(reason)
    }

    fn halt_with_optional_spend_projection(
        &mut self,
        tip: &DpAuthorityJournalRecordV1,
        reason: DpAuthorityHaltReasonV1,
        public_run_dir: Option<&Path>,
        allow_existing_non_abandoned_self: bool,
        ts_unix_ns: u64,
    ) -> Result<DpAuthorityHaltReasonV1, DpAuthorityError> {
        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal record_index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        let abandoned_auth = if let Some(ref auth) = tip.debit_authorization {
            let mut ab = auth.clone();
            ab.abandoned_attempt = true;
            next.debit_authorization = Some(ab.clone());
            Some(ab)
        } else {
            None
        };
        next.state = DpAttemptStateV1::Halted {
            reason: reason.clone(),
        };
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.tip = Some(next.clone());
        if let Some(ref ab) = abandoned_auth {
            self.spend_anchor.update_lineage_watermark(
                &next.privacy_domain_id_hex,
                next.run_id,
                &ab.attempt_id,
                "abandoned",
                self.ownership,
                &next.record_digest_hex,
                &self.creds,
                ts_unix_ns,
            )?;
            if let Some(run_dir) = public_run_dir {
                self.project_domain_ledger_v2_durable(
                    run_dir,
                    ab,
                    Some(true),
                    allow_existing_non_abandoned_self,
                )?;
            }
        }
        Ok(reason)
    }

    /// Load, cryptographically verify, reconcile against the independent spend anchor and optional
    /// public run bundle under `trust_policy`, and apply the frozen `DpRecoveryProfileV1`
    /// state-machine rules (`Amendment D`, Plan Addendum #1 & #2).
    pub fn recover_and_reconcile(
        &mut self,
        expected_authorized_peers: &[PeerId],
        public_run_dir: Option<&Path>,
        trust_policy: &TrustPolicy,
        ts_unix_ns: u64,
    ) -> Result<DpRecoveryOutcomeV1, DpAuthorityError> {
        let records = match self.authority_store.load_journal_records() {
            Ok(r) => r,
            Err(DpAuthorityError::Halted(reason)) => {
                return Ok(DpRecoveryOutcomeV1::Halted(reason))
            }
            Err(e) => return Err(e),
        };
        if records.is_empty() {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail: "private DP authority journal is empty or missing".to_string(),
                },
            ));
        }

        // Step 1: Verify entire signed hash chain and frozen invariants from Round-0 Configured.
        let mut expected_prev =
            "0000000000000000000000000000000000000000000000000000000000000000".to_string();
        let genesis = &records[0];
        if genesis.state != DpAttemptStateV1::Configured {
            return Ok(DpRecoveryOutcomeV1::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail: "journal genesis record is not Configured".to_string(),
                },
            ));
        }
        let frozen_profile = genesis.recovery_profile;
        let frozen_identity = genesis.profile_identity.clone();
        let frozen_q_hex = genesis.subsampling_rate_q_hex.clone();
        let frozen_domain_hex = genesis.privacy_domain_id_hex.clone();
        let frozen_run_id = genesis.run_id;
        let mut prev_spend_seq = 0u64;
        let mut prev_ownership_gen = 0u64;

        for (idx, rec) in records.iter().enumerate() {
            if rec.record_index != idx as u64 || rec.prev_record_digest_hex != expected_prev {
                return Ok(DpRecoveryOutcomeV1::Halted(
                    DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: format!("hash chain broken at journal index {idx}"),
                    },
                ));
            }
            if let Err(DpAuthorityError::Halted(reason)) =
                rec.verify_signature(self.creds.public_key_bytes())
            {
                return Ok(DpRecoveryOutcomeV1::Halted(reason));
            }
            if rec.recovery_profile != frozen_profile
                || rec.profile_identity != frozen_identity
                || rec.subsampling_rate_q_hex != frozen_q_hex
                || rec.privacy_domain_id_hex != frozen_domain_hex
                || rec.run_id != frozen_run_id
            {
                return Ok(DpRecoveryOutcomeV1::Halted(
                    DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: format!("frozen profile/domain mutated at journal index {idx}"),
                    },
                ));
            }
            if rec.spend_sequence < prev_spend_seq || rec.ownership.generation < prev_ownership_gen
            {
                return Ok(DpRecoveryOutcomeV1::Halted(
                    DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: format!(
                            "non-monotonic spend_sequence or ownership generation at index {idx}"
                        ),
                    },
                ));
            }
            prev_spend_seq = rec.spend_sequence;
            prev_ownership_gen = rec.ownership.generation;
            expected_prev = rec.record_digest_hex.clone();
        }

        let mut tip = records.last().expect("checked non-empty").clone();

        // Check multi-host ownership generation & split-brain fencing (`Amendment D` Case 11, `[M3]`).
        check_ownership_fencing(tip.ownership, self.ownership)?;

        if let DpAttemptStateV1::Halted { ref reason } = tip.state {
            self.tip = Some(tip.clone());
            return Ok(DpRecoveryOutcomeV1::Halted(reason.clone()));
        }

        // Step 2: Verify against Independent Private Spend Anchor (Plan Addendum #1, Case 5, `[C4]`).
        let anchor_opt = match self
            .spend_anchor
            .load_anchor(&frozen_domain_hex, self.creds.public_key_bytes())
        {
            Ok(a) => a,
            Err(DpAuthorityError::Halted(reason)) => {
                let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                return Ok(DpRecoveryOutcomeV1::Halted(r));
            }
            Err(e) => return Err(e),
        };
        let Some(mut anchor) = anchor_opt else {
            let reason = self.record_halt(
                &tip,
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "independent private spend anchor missing for initialized domain"
                        .to_string(),
                },
                ts_unix_ns,
            )?;
            return Ok(DpRecoveryOutcomeV1::Halted(reason));
        };

        // Never allow a rolled-back spend anchor behind the private journal (`[C4a]`)!
        if anchor.spend_sequence < tip.spend_sequence
            || anchor.committed_rounds < tip.committed_rounds
        {
            let reason = self.record_halt(
                &tip,
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: format!(
                        "spend anchor behind journal (anchor seq={} rounds={}, journal seq={} rounds={})",
                        anchor.spend_sequence,
                        anchor.committed_rounds,
                        tip.spend_sequence,
                        tip.committed_rounds
                    ),
                },
                ts_unix_ns,
            )?;
            return Ok(DpRecoveryOutcomeV1::Halted(reason));
        }

        let run_key = hex_lower(frozen_run_id.as_bytes());
        let lineage_wm = anchor.lineage_watermarks.get(&run_key);

        if let Some(wm) = lineage_wm {
            // Enforce per-lineage ownership fencing recorded in the spend anchor (`[C4]`, `[M3]`).
            check_ownership_fencing(wm.ownership, self.ownership)?;

            if wm.spend_sequence < tip.spend_sequence {
                let reason = self.record_halt(
                    &tip,
                    DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                        detail: format!(
                            "lineage spend watermark {} behind journal spend_sequence {}",
                            wm.spend_sequence, tip.spend_sequence
                        ),
                    },
                    ts_unix_ns,
                )?;
                return Ok(DpRecoveryOutcomeV1::Halted(reason));
            }

            // Every watermark `authority_state_digest_hex` written by this lineage MUST exist in
            // the verified journal chain `records`; absence proves backup rollback or fork (`[C4b]`).
            if !records
                .iter()
                .any(|r| r.record_digest_hex == wm.authority_state_digest_hex)
            {
                let reason = self.record_halt(
                    &tip,
                    DpAuthorityHaltReasonV1::SpendAnchorRollbackDetected {
                        anchor_spend_sequence: wm.spend_sequence,
                        journal_spend_sequence: tip.spend_sequence,
                    },
                    ts_unix_ns,
                )?;
                return Ok(DpRecoveryOutcomeV1::Halted(reason));
            }

            if wm.spend_sequence > tip.spend_sequence {
                // Only legitimate uncertain-ack case for deferred expenditure: journal is in
                // uncharged AttemptSampled with attempt_id X, anchor recorded debit for X in phase
                // "eval_claimed", and journal crashed before persisting DebitDurable!
                let is_uncertain_debit_ack = tip.state == DpAttemptStateV1::AttemptSampled
                    && tip.debit_authorization.is_none()
                    && tip.attempt_id.as_deref() == Some(wm.last_attempt_id.as_str())
                    && wm.last_attempt_phase == "eval_claimed"
                    && anchor.committed_attempts.contains_key(&wm.last_attempt_id);

                if is_uncertain_debit_ack {
                    let recovered_auth = anchor
                        .committed_attempts
                        .get(&wm.last_attempt_id)
                        .expect("checked above")
                        .clone();
                    let mut reconciled = tip.clone();
                    reconciled.record_index = tip.record_index.checked_add(1).ok_or(
                        DpAuthorityError::Io(io::Error::other("journal index overflow")),
                    )?;
                    reconciled.prev_record_digest_hex = tip.record_digest_hex.clone();
                    reconciled.ownership = self.ownership;
                    reconciled.spend_sequence = recovered_auth.spend_sequence;
                    reconciled.committed_rounds = recovered_auth.committed_rounds;
                    reconciled.cumulative_rdp_orders_hex =
                        recovered_auth.cumulative_rdp_orders_hex.clone();
                    reconciled.debit_authorization = Some(recovered_auth);
                    reconciled.state = DpAttemptStateV1::DebitDurable;
                    reconciled.ts_unix_ns = ts_unix_ns;
                    reconciled.sign_in_place(&self.creds)?;
                    self.authority_store
                        .append_journal_record(&tip.record_digest_hex, &reconciled)?;
                    tip = reconciled;
                } else {
                    let reason = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::SpendAnchorRollbackDetected {
                            anchor_spend_sequence: wm.spend_sequence,
                            journal_spend_sequence: tip.spend_sequence,
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                }
            } else if wm.spend_sequence > 0 && !wm.last_attempt_id.is_empty() {
                // Same spend_sequence: enforce monotonic phase progression across ALL profiles
                // (including `ChargeAtSampling*`, closing `[C4b]`!).
                if tip.attempt_id.as_deref() == Some(wm.last_attempt_id.as_str()) {
                    let Some(wm_rank) = lineage_phase_rank(&wm.last_attempt_phase) else {
                        let reason = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                                detail: format!(
                                    "unknown lineage watermark phase '{}'",
                                    wm.last_attempt_phase
                                ),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(reason));
                    };
                    let tip_phase = journal_state_phase_name(&tip);
                    let tip_rank = lineage_phase_rank(tip_phase).unwrap_or(0);

                    if tip.state == DpAttemptStateV1::AttemptSampled
                        && tip.debit_authorization.is_some()
                        && wm.last_attempt_phase == "eval_claimed"
                    {
                        // `ChargeAtSampling*` uncertain-ack on `claim_evaluation_debit`: reconcile
                        // journal forward to `DebitDurable` (never silently re-run `AttemptSampled`).
                        let mut reconciled = tip.clone();
                        reconciled.record_index = tip.record_index.checked_add(1).ok_or(
                            DpAuthorityError::Io(io::Error::other("journal index overflow")),
                        )?;
                        reconciled.prev_record_digest_hex = tip.record_digest_hex.clone();
                        reconciled.ownership = self.ownership;
                        reconciled.state = DpAttemptStateV1::DebitDurable;
                        reconciled.ts_unix_ns = ts_unix_ns;
                        reconciled.sign_in_place(&self.creds)?;
                        self.authority_store
                            .append_journal_record(&tip.record_digest_hex, &reconciled)?;
                        tip = reconciled;
                    } else if wm_rank > tip_rank {
                        let reason = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::SpendAnchorRollbackDetected {
                                anchor_spend_sequence: wm.spend_sequence,
                                journal_spend_sequence: tip.spend_sequence,
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(reason));
                    } else if wm_rank == tip_rank && wm.last_attempt_phase != tip_phase {
                        let reason = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                                detail: format!(
                                    "conflicting terminal phase: anchor '{}' vs journal '{}'",
                                    wm.last_attempt_phase, tip_phase
                                ),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(reason));
                    }
                } else {
                    // Different attempt_id at same spend_sequence is ONLY valid when the prior
                    // attempt reached a terminal state ("committed" / "abandoned") and a fresh
                    // uncharged deferred-expenditure `AttemptSampled` started afterward.
                    let allowed_new_deferred_attempt = (wm.last_attempt_phase == "committed"
                        || wm.last_attempt_phase == "abandoned")
                        && tip.state == DpAttemptStateV1::AttemptSampled
                        && tip.debit_authorization.is_none();
                    if !allowed_new_deferred_attempt {
                        let reason = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::SpendAnchorRollbackDetected {
                                anchor_spend_sequence: wm.spend_sequence,
                                journal_spend_sequence: tip.spend_sequence,
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(reason));
                    }
                }
            }
        } else if tip.state != DpAttemptStateV1::Configured
            || tip.record_index != 0
            || tip.debit_authorization.is_some()
        {
            // Only permissible when crashing between `configure_genesis` journal append and
            // `register_lineage_watermark`; any active/post-genesis lineage missing its watermark
            // indicates spend-anchor rollback or divergence (`[C4c]`).
            let reason = self.record_halt(
                &tip,
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "missing lineage spend watermark for non-genesis journal".to_string(),
                },
                ts_unix_ns,
            )?;
            return Ok(DpRecoveryOutcomeV1::Halted(reason));
        } else {
            // Forward-only idempotent reconciliation for a crash between genesis journal append
            // (`record_index == 0`) and `register_lineage_watermark` (`F-05.3`).
            anchor = self.spend_anchor.register_lineage_watermark(
                &frozen_domain_hex,
                frozen_run_id,
                tip.spend_sequence,
                self.ownership,
                &tip.record_digest_hex,
                &self.creds,
                ts_unix_ns,
            )?;
        }

        // Verify any charged attempt recorded in the tip matches anchor's committed record bit-for-bit.
        if let Some(ref auth) = tip.debit_authorization {
            match anchor.committed_attempts.get(&auth.attempt_id) {
                Some(anchor_auth) if anchor_auth == auth => {}
                Some(anchor_auth)
                    if tip.state == DpAttemptStateV1::SpentAbandoned
                        && auth.abandoned_attempt
                        && {
                            let mut pre_abandon = auth.clone();
                            pre_abandon.abandoned_attempt = false;
                            anchor_auth == &pre_abandon
                        }
                        && anchor.lineage_watermarks.get(&run_key).is_some_and(|wm| {
                            wm.last_attempt_id == auth.attempt_id
                                && wm.last_attempt_phase != "committed"
                        }) =>
                {
                    // Forward-only idempotent reconciliation for a crash between appending
                    // `SpentAbandoned` to the journal and updating the spend anchor watermark
                    // + `abandoned_attempt = true` (`F-05.1`).
                    anchor = self.spend_anchor.update_lineage_watermark(
                        &frozen_domain_hex,
                        frozen_run_id,
                        &auth.attempt_id,
                        "abandoned",
                        self.ownership,
                        &tip.record_digest_hex,
                        &self.creds,
                        ts_unix_ns,
                    )?;
                }
                _ => {
                    let reason = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                            detail: format!(
                                "journal debit_authorization for attempt {} disagrees with spend anchor",
                                auth.attempt_id
                            ),
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                }
            }
        }

        // Clean up any orphaned uncommitted reservations owned by this lineage (e.g., crash between
        // `reserve_domain_budget` and `append_journal_record`, `[H2]`).
        let keep_res_attempt = if tip.state == DpAttemptStateV1::AttemptSampled
            && tip.debit_authorization.is_none()
            && !frozen_profile.halts_on_mid_round_crash()
        {
            tip.attempt_id.as_deref()
        } else {
            None
        };
        let _ = self.spend_anchor.release_stale_lineage_reservations(
            &frozen_domain_hex,
            frozen_run_id,
            keep_res_attempt,
            self.ownership,
            &self.creds,
            ts_unix_ns,
        )?;

        self.tip = Some(tip.clone());
        let equivocated_peers = decode_equivocated_peers_hex(&tip.equivocated_peers_hex)?;

        // Step 3: Dispatch per state & frozen `DpRecoveryProfileV1` (Plan Addendum #2 4×4 matrix!).
        match tip.state.clone() {
            DpAttemptStateV1::Configured | DpAttemptStateV1::Committed => {
                // Forward-only idempotent reconciliation for a crash between appending `Committed`
                // to the journal and advancing the spend anchor watermark `"publication_ready"` ->
                // `"committed"` (`F-05.2`).
                if tip.state == DpAttemptStateV1::Committed {
                    if let (Some(attempt_id), Some(wm)) = (
                        tip.attempt_id.as_deref(),
                        anchor.lineage_watermarks.get(&run_key),
                    ) {
                        if wm.last_attempt_id == attempt_id
                            && matches!(
                                wm.last_attempt_phase.as_str(),
                                "sanitized" | "publication_ready"
                            )
                        {
                            anchor = self.spend_anchor.update_lineage_watermark(
                                &frozen_domain_hex,
                                frozen_run_id,
                                attempt_id,
                                "committed",
                                self.ownership,
                                &tip.record_digest_hex,
                                &self.creds,
                                ts_unix_ns,
                            )?;
                        }
                    }
                }
                Ok(DpRecoveryOutcomeV1::ReadyForNextRound {
                    committed_rounds: anchor.committed_rounds,
                    spend_sequence: anchor.spend_sequence,
                    model_generation: tip.model_generation,
                    equivocated_peers,
                })
            }
            DpAttemptStateV1::SpentAbandoned => {
                let attempt_id = tip.attempt_id.clone().ok_or_else(|| {
                    DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: "SpentAbandoned missing attempt_id".to_string(),
                    })
                })?;
                let auth = tip.debit_authorization.clone().ok_or_else(|| {
                    DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: "SpentAbandoned missing debit_authorization".to_string(),
                    })
                })?;
                if let Some(run_dir) = public_run_dir {
                    self.project_domain_ledger_v2_durable(run_dir, &auth, Some(true), false)?;
                }
                Ok(DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(
                    AbandonedAttemptRecoveryV1 {
                        abandoned_attempt_id: attempt_id,
                        round_id: tip.round_id,
                        debit_authorization: auth,
                        equivocated_peers,
                    },
                ))
            }
            DpAttemptStateV1::AttemptSampled => {
                if frozen_profile.halts_on_mid_round_crash() {
                    // `[H2]` reservation already cleaned up above when `debit_authorization.is_none()`;
                    // `[H3]` if `charge_at_sampling: true`, mark abandoned and project to public ledger!
                    let reason = self.halt_with_optional_spend_projection(
                        &tip,
                        DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy {
                            crashed_state: "attempt_sampled".to_string(),
                        },
                        public_run_dir,
                        false,
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                }
                let attempt_id = tip.attempt_id.clone().ok_or_else(|| {
                    DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: "AttemptSampled missing attempt_id".to_string(),
                    })
                })?;
                if !frozen_profile.retains_private_collection_state() {
                    // ChargeAtSamplingLowRetention: preserve existing charge -> SpentAbandoned -> fresh attempt!
                    let auth = tip.debit_authorization.clone().ok_or_else(|| {
                        DpAuthorityError::Halted(
                            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                detail: "ChargeAtSamplingLowRetention AttemptSampled missing debit_authorization".to_string(),
                            },
                        )
                    })?;
                    let mut ab_auth = auth.clone();
                    ab_auth.abandoned_attempt = true;
                    self.transition_to_spent_abandoned(&tip, &auth, public_run_dir, ts_unix_ns)?;
                    return Ok(DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(
                        AbandonedAttemptRecoveryV1 {
                            abandoned_attempt_id: attempt_id,
                            round_id: tip.round_id,
                            debit_authorization: ab_auth,
                            equivocated_peers,
                        },
                    ));
                }
                // Resumable profiles (`ResumeWithDeferredExpenditure` & `ChargeAtSamplingResumable`):
                let Some(ref cohort_ref) = tip.cohort_blob_ref else {
                    let reason = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                            detail: "resumable AttemptSampled missing cohort_blob_ref".to_string(),
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                };
                let Some(cutoff) = tip.collection_cutoff else {
                    let reason = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                            detail: "AttemptSampled missing persisted collection_cutoff"
                                .to_string(),
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                };
                let cohort_aad = Self::blob_aad(
                    &frozen_domain_hex,
                    frozen_run_id,
                    tip.round_id,
                    &attempt_id,
                    "cohort",
                );
                let cohort_bytes = match self.authority_store.get_verified_private_blob(
                    cohort_ref,
                    &cohort_aad,
                    &self.creds,
                ) {
                    Ok(b) => b,
                    Err(DpAuthorityError::Halted(reason)) => {
                        let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    Err(e) => return Err(e),
                };
                let cohort_payload: PrivateCohortBlobPayloadV1 =
                    match parse_json_slice(&cohort_bytes) {
                        Ok(p) => p,
                        Err(e) => {
                            let r = self.record_halt(
                                &tip,
                                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                                    detail: format!("corrupt cohort blob JSON: {e}"),
                                },
                                ts_unix_ns,
                            )?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                    };
                let cohort_sig = match decode_hex_exact::<64>(&cohort_payload.cohort_signature_hex)
                {
                    Ok(s) => s,
                    Err(_) => {
                        let r = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                                detail: "invalid cohort recovery signature hex".to_string(),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                };
                let sampled_cohort = match SampledDpCohortV1::rehydrate_authenticated_v1(
                    &cohort_payload.cohort_record,
                    self.creds.public_key_bytes(),
                    &cohort_sig,
                    expected_authorized_peers,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        let r = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                detail: format!("failed authenticated cohort rehydration: {e}"),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                };

                let mut admitted_updates = BTreeMap::new();
                let mut admitted_payload_digests = BTreeMap::new();
                for (peer_hex, receipt) in &tip.admitted_update_refs {
                    let peer_bytes = decode_hex_exact::<32>(peer_hex).map_err(|_| {
                        DpAuthorityError::Halted(
                            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                detail: "invalid peer hex in admitted_update_refs".to_string(),
                            },
                        )
                    })?;
                    if receipt.sender_hex != *peer_hex {
                        let r = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                detail: "admitted_update_refs key mismatches receipt sender_hex"
                                    .to_string(),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    let canonical_digest =
                        match decode_hex_exact::<32>(&receipt.canonical_payload_digest_hex) {
                            Ok(d) => d,
                            Err(_) => {
                                let r = self.record_halt(
                                    &tip,
                                    DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                        detail: "invalid canonical_payload_digest_hex in receipt"
                                            .to_string(),
                                    },
                                    ts_unix_ns,
                                )?;
                                return Ok(DpRecoveryOutcomeV1::Halted(r));
                            }
                        };
                    let peer = PeerId::new(peer_bytes);
                    let upd_aad = Self::blob_aad(
                        &frozen_domain_hex,
                        frozen_run_id,
                        tip.round_id,
                        &attempt_id,
                        &format!("update:{peer_hex}"),
                    );
                    let upd_bytes = match self.authority_store.get_verified_private_blob(
                        &receipt.blob_ref,
                        &upd_aad,
                        &self.creds,
                    ) {
                        Ok(b) => b,
                        Err(DpAuthorityError::Halted(reason)) => {
                            let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                        Err(e) => return Err(e),
                    };
                    let upd_payload: PrivateUpdateBlobPayloadV1 = match parse_json_slice(&upd_bytes)
                    {
                        Ok(u) => u,
                        Err(e) => {
                            let r = self.record_halt(
                                &tip,
                                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                                    detail: format!("corrupt private update blob: {e}"),
                                },
                                ts_unix_ns,
                            )?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                    };
                    let grad_update = match upd_payload.into_update() {
                        Ok(u) => u,
                        Err(DpAuthorityError::Halted(reason)) => {
                            let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                        Err(e) => return Err(e),
                    };
                    if grad_update.sender != peer_bytes || grad_update.round_id != tip.round_id {
                        let r = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                                detail: "private update blob sender or round_id mismatch"
                                    .to_string(),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    admitted_updates.insert(peer, grad_update);
                    admitted_payload_digests.insert(peer, canonical_digest);
                }

                Ok(DpRecoveryOutcomeV1::ResumeCollection(ResumedAttemptV1 {
                    attempt_id,
                    round_id: tip.round_id,
                    sampled_cohort,
                    collection_cutoff: cutoff,
                    parent_model_digest_hex: tip.parent_model_digest_hex.clone(),
                    parent_optimizer_digest_hex: tip.parent_optimizer_digest_hex.clone(),
                    admitted_updates,
                    admitted_payload_digests,
                    equivocated_peers,
                    already_charged: tip.debit_authorization.is_some(),
                    debit_authorization: tip.debit_authorization.clone(),
                }))
            }
            DpAttemptStateV1::DebitDurable => {
                let auth = tip.debit_authorization.clone().ok_or_else(|| {
                    DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: "DebitDurable missing debit_authorization".to_string(),
                    })
                })?;
                if frozen_profile.halts_on_mid_round_crash() {
                    let reason = self.halt_with_optional_spend_projection(
                        &tip,
                        DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy {
                            crashed_state: "debit_durable".to_string(),
                        },
                        public_run_dir,
                        false,
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                }
                let attempt_id = auth.attempt_id.clone();
                let mut ab_auth = auth.clone();
                ab_auth.abandoned_attempt = true;
                self.transition_to_spent_abandoned(&tip, &auth, public_run_dir, ts_unix_ns)?;
                Ok(DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(
                    AbandonedAttemptRecoveryV1 {
                        abandoned_attempt_id: attempt_id,
                        round_id: tip.round_id,
                        debit_authorization: ab_auth,
                        equivocated_peers,
                    },
                ))
            }
            DpAttemptStateV1::SanitizedDurable => {
                // Verify sanitized blob integrity BEFORE deciding resume vs halt.
                let attempt_id = tip.attempt_id.clone().ok_or_else(|| {
                    DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: "SanitizedDurable missing attempt_id".to_string(),
                    })
                })?;
                let (Some(san_ref), Some(auth), Some(att)) = (
                    tip.sanitized_blob_ref.as_ref(),
                    tip.debit_authorization.as_ref(),
                    tip.execution_attestation.as_ref(),
                ) else {
                    let r = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                            detail: "SanitizedDurable missing blob ref, auth, or attestation"
                                .to_string(),
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                };
                if att.validate_against_authorization(auth).is_err() {
                    let r = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                            detail:
                                "SanitizedDurable execution attestation mismatches authorization"
                                    .to_string(),
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                }
                let aad = Self::blob_aad(
                    &frozen_domain_hex,
                    frozen_run_id,
                    tip.round_id,
                    &attempt_id,
                    "sanitized",
                );
                let bytes =
                    match self
                        .authority_store
                        .get_verified_private_blob(san_ref, &aad, &self.creds)
                    {
                        Ok(b) => b,
                        Err(DpAuthorityError::Halted(reason)) => {
                            let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                        Err(e) => return Err(e),
                    };
                let payload: PrivateSanitizedBlobPayloadV1 = match parse_json_slice(&bytes) {
                    Ok(p) => p,
                    Err(e) => {
                        let r = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                                detail: format!("corrupt SanitizedDurable blob JSON: {e}"),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                };
                let noisy_mean_update = match payload.decode_noisy_mean_update() {
                    Ok(v) => v,
                    Err(DpAuthorityError::Halted(reason)) => {
                        let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    Err(e) => return Err(e),
                };
                let sig = match decode_hex_exact::<64>(&payload.proof_signature_hex) {
                    Ok(s) => s,
                    Err(_) => {
                        let r = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                                detail: "invalid SanitizedDurable proof signature hex".to_string(),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                };
                let proof = match VerifiedDpMechanismRoundV1::rehydrate_authenticated_v1(
                    &payload.proof_record,
                    &noisy_mean_update,
                    self.creds.public_key_bytes(),
                    &sig,
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        let r = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                detail: format!("SanitizedDurable proof rehydration failed: {e}"),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                };
                let recomputed_att =
                    DpExecutionAttestationV1::from_verified_proof(attempt_id.clone(), &proof)?;
                if &recomputed_att != att {
                    let r = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                            detail:
                                "rehydrated proof disagrees with persisted execution_attestation"
                                    .to_string(),
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                }

                // Plan Addendum #2 cell 3×4 + `[H3]`: HaltAfterMidRoundCrash halts cleanly at the
                // declared post-sanitization boundary AND projects spend to public `dp/ledger.ndjson`.
                if frozen_profile.halts_on_mid_round_crash() {
                    let reason = self.halt_with_optional_spend_projection(
                        &tip,
                        DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy {
                            crashed_state: "sanitized_durable_post_sanitization_boundary"
                                .to_string(),
                        },
                        public_run_dir,
                        false,
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                }

                Ok(DpRecoveryOutcomeV1::ResumePostProcessing(
                    SanitizedAttemptRecoveryV1 {
                        attempt_id,
                        round_id: tip.round_id,
                        parent_model_digest_hex: payload.parent_model_digest_hex,
                        parent_optimizer_digest_hex: payload.parent_optimizer_digest_hex,
                        noisy_mean_update,
                        verified_proof: proof,
                        debit_authorization: auth.clone(),
                        execution_attestation: att.clone(),
                    },
                ))
            }
            DpAttemptStateV1::PublicationReady => {
                let attempt_id = tip.attempt_id.clone().ok_or_else(|| {
                    DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: "PublicationReady missing attempt_id".to_string(),
                    })
                })?;
                let (Some(pub_ref), Some(pub_id), Some(auth), Some(att)) = (
                    tip.publication_blob_ref.as_ref(),
                    tip.publication_identity.as_ref(),
                    tip.debit_authorization.as_ref(),
                    tip.execution_attestation.as_ref(),
                ) else {
                    let r = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                            detail: "PublicationReady missing package/identity/auth/attestation"
                                .to_string(),
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                };
                let aad = Self::blob_aad(
                    &frozen_domain_hex,
                    frozen_run_id,
                    tip.round_id,
                    &attempt_id,
                    "publication",
                );
                let bytes =
                    match self
                        .authority_store
                        .get_verified_private_blob(pub_ref, &aad, &self.creds)
                    {
                        Ok(b) => b,
                        Err(DpAuthorityError::Halted(reason)) => {
                            let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                        Err(e) => return Err(e),
                    };
                let package: PrivatePublicationPackageV1 = match parse_json_slice(&bytes) {
                    Ok(p) => p,
                    Err(e) => {
                        let r = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                                detail: format!("corrupt PublicationReady blob: {e}"),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                };
                let _ = match package.decode_candidate_model_parameters() {
                    Ok(p) => p,
                    Err(DpAuthorityError::Halted(reason)) => {
                        let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    Err(e) => return Err(e),
                };
                let fitness_score = match package.decode_fitness_score() {
                    Ok(f) => f,
                    Err(DpAuthorityError::Halted(reason)) => {
                        let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    Err(e) => return Err(e),
                };
                let recomputed_pkg_digest = compute_publication_package_digest_hex(
                    &package.attempt_id,
                    package.round_id,
                    package.next_model_generation,
                    &package.checkpoint_digest_hex,
                    package.candidate_optimizer_snapshot_json.as_deref(),
                    fitness_score,
                );
                if package.package_digest_hex != pub_id.package_digest_hex
                    || package.package_digest_hex != recomputed_pkg_digest
                    || package.checkpoint_digest_hex != pub_id.checkpoint_digest_hex
                    || package.attempt_id != attempt_id
                    || package.round_id != tip.round_id
                    || package.next_model_generation != pub_id.model_generation
                {
                    let r = self.record_halt(
                        &tip,
                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                            detail: "PublicationReady package digest or identity mismatch"
                                .to_string(),
                        },
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                }

                // Authenticate `committed_head.json` + CAS `CoordinatorResumeStateV2` under
                // `trust_policy` to verify whether authoritative public publication already
                // committed this exact `checkpoint_digest_hex` (`[H4]`)!
                let mut already_published_manifest_sha: Option<(u64, String)> = None;
                if let Some(run_dir) = public_run_dir {
                    match read_committed_head_v1(run_dir) {
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => {
                            let r = self.record_halt(
                                &tip,
                                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                    detail: format!(
                                        "failed to read committed_head.json during PublicationReady reconciliation: {e}"
                                    ),
                                },
                                ts_unix_ns,
                            )?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                        Ok(_) => {
                            let bundle = match RunArtifactBundle::open(run_dir) {
                                Ok(b) => b,
                                Err(e) => {
                                    let r = self.record_halt(
                                        &tip,
                                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                            detail: format!(
                                                "failed to open public bundle during PublicationReady reconciliation: {e}"
                                            ),
                                        },
                                        ts_unix_ns,
                                    )?;
                                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                                }
                            };
                            let (head, _manifest, _status, resume_v2) = match bundle
                                .verify_committed_head(trust_policy)
                            {
                                Ok(v) => v,
                                Err(e) => {
                                    let r = self.record_halt(
                                            &tip,
                                            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                                detail: format!(
                                                    "authenticated committed_head verification failed during PublicationReady reconciliation: {e}"
                                                ),
                                            },
                                            ts_unix_ns,
                                        )?;
                                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                                }
                            };
                            if head.run_id != frozen_run_id {
                                let r = self.record_halt(
                                    &tip,
                                    DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                        detail:
                                            "committed_head run_id mismatches private authority lineage"
                                                .to_string(),
                                    },
                                    ts_unix_ns,
                                )?;
                                return Ok(DpRecoveryOutcomeV1::Halted(r));
                            }
                            if head.generation == pub_id.model_generation
                                && head.round_id == tip.round_id
                            {
                                if resume_v2.model_digest.to_hex() != pub_id.checkpoint_digest_hex {
                                    let r = self.record_halt(
                                        &tip,
                                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                            detail: format!(
                                                "committed_head checkpoint digest {} mismatches PublicationReady package {}",
                                                resume_v2.model_digest.to_hex(),
                                                pub_id.checkpoint_digest_hex
                                            ),
                                        },
                                        ts_unix_ns,
                                    )?;
                                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                                }
                                already_published_manifest_sha =
                                    Some((head.generation, head.manifest_sha256));
                            } else if head.generation < pub_id.model_generation
                                && head.round_id < tip.round_id
                            {
                                if resume_v2.model_digest.to_hex() != tip.parent_model_digest_hex {
                                    let r = self.record_halt(
                                        &tip,
                                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                            detail: format!(
                                                "pre-publish committed_head digest {} mismatches PublicationReady parent {}",
                                                resume_v2.model_digest.to_hex(),
                                                tip.parent_model_digest_hex
                                            ),
                                        },
                                        ts_unix_ns,
                                    )?;
                                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                                }
                            } else {
                                let r = self.record_halt(
                                    &tip,
                                    DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                        detail: format!(
                                            "committed_head (gen={}, round={}) inconsistent with PublicationReady (gen={}, round={})",
                                            head.generation,
                                            head.round_id,
                                            pub_id.model_generation,
                                            tip.round_id
                                        ),
                                    },
                                    ts_unix_ns,
                                )?;
                                return Ok(DpRecoveryOutcomeV1::Halted(r));
                            }
                        }
                    }
                }

                if let Some((published_gen, published_manifest_sha)) =
                    already_published_manifest_sha
                {
                    let mut final_id = pub_id.clone();
                    final_id.model_generation = published_gen;
                    final_id.manifest_sha256 = Some(published_manifest_sha);
                    self.record_committed_inner(&tip, final_id.clone(), ts_unix_ns)?;
                    let committed = CommittedAttemptRecoveryV1 {
                        attempt_id,
                        round_id: tip.round_id,
                        publication_identity: final_id,
                    };
                    if frozen_profile.halts_on_mid_round_crash() {
                        // Plan Addendum #2 cell 4×4: explicitly report committed package vs halted
                        // next-round continuation!
                        let committed_tip =
                            self.tip.clone().expect("set by record_committed_inner");
                        let reason = self.record_halt(
                            &committed_tip,
                            DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy {
                                crashed_state: "post_publication_next_round_halted".to_string(),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::CommittedThenHalted { committed, reason });
                    }
                    return Ok(DpRecoveryOutcomeV1::ReconciledCommitted(committed));
                }

                if frozen_profile.halts_on_mid_round_crash() {
                    let reason = self.halt_with_optional_spend_projection(
                        &tip,
                        DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy {
                            crashed_state: "publication_ready_before_publish".to_string(),
                        },
                        public_run_dir,
                        true,
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                }

                Ok(DpRecoveryOutcomeV1::RedeliverPublication(
                    PublicationPackageRecoveryV1 {
                        attempt_id,
                        round_id: tip.round_id,
                        package,
                        publication_identity: pub_id.clone(),
                        debit_authorization: auth.clone(),
                        execution_attestation: att.clone(),
                    },
                ))
            }
            DpAttemptStateV1::Halted { reason } => Ok(DpRecoveryOutcomeV1::Halted(reason)),
        }
    }

    fn transition_to_spent_abandoned(
        &mut self,
        tip: &DpAuthorityJournalRecordV1,
        auth: &DpDebitAuthorizationV1,
        public_run_dir: Option<&Path>,
        ts_unix_ns: u64,
    ) -> Result<DpAuthorityJournalRecordV1, DpAuthorityError> {
        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        let mut abandoned_auth = auth.clone();
        abandoned_auth.abandoned_attempt = true;
        next.debit_authorization = Some(abandoned_auth.clone());
        next.state = DpAttemptStateV1::SpentAbandoned;
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.spend_anchor.update_lineage_watermark(
            &next.privacy_domain_id_hex,
            next.run_id,
            &abandoned_auth.attempt_id,
            "abandoned",
            self.ownership,
            &next.record_digest_hex,
            &self.creds,
            ts_unix_ns,
        )?;
        self.tip = Some(next.clone());
        if let Some(run_dir) = public_run_dir {
            self.project_domain_ledger_v2_durable(run_dir, &abandoned_auth, Some(true), false)?;
        }
        // Clean up transient private cohort/update blobs for abandoned attempt.
        if let Some(ref c_ref) = tip.cohort_blob_ref {
            let _ = self.authority_store.remove_private_blob(c_ref);
        }
        for rec in tip.admitted_update_refs.values() {
            let _ = self.authority_store.remove_private_blob(&rec.blob_ref);
        }
        Ok(next)
    }

    /// Begin a new certified DP attempt (`Configured`/`Committed`/`SpentAbandoned` -> `AttemptSampled`).
    ///
    /// Enforces:
    /// - Max 1 unresolved attempt per lineage,
    /// - Domain-wide atomic budget reservation (or immediate permanent debit under `ChargeAtSampling*`),
    /// - Fresh OS CSPRNG `attempt_id` and `SampledDpCohortV1`,
    /// - Persisted explicit `DpCollectionCutoffV1`,
    /// - Encrypted cohort persistence for resumable profiles (omitted for `ChargeAtSamplingLowRetention`).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_attempt(
        &mut self,
        round_id: u64,
        authorized_peers: &[PeerId],
        parent_model_digest_hex: &str,
        parent_optimizer_digest_hex: Option<String>,
        collection_cutoff: DpCollectionCutoffV1,
        public_run_dir: Option<&Path>,
        ts_unix_ns: u64,
    ) -> Result<(String, SampledDpCohortV1, Option<DpDebitAuthorizationV1>), DpAuthorityError> {
        let tip = self
            .tip
            .clone()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "configured or recovered authority".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        match &tip.state {
            DpAttemptStateV1::Configured
            | DpAttemptStateV1::Committed
            | DpAttemptStateV1::SpentAbandoned => {}
            DpAttemptStateV1::Halted { reason } => {
                return Err(DpAuthorityError::Halted(reason.clone()))
            }
            other => {
                return Err(DpAuthorityError::UnresolvedAttemptActive {
                    active_attempt_id: tip.attempt_id.clone().unwrap_or_default(),
                    state: other.clone(),
                });
            }
        }

        let _ = decode_hex_exact::<32>(parent_model_digest_hex)
            .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        if let Some(ref opt_hex) = parent_optimizer_digest_hex {
            let _ = decode_hex_exact::<32>(opt_hex)
                .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        }
        let profile = tip.profile_identity.validate_and_decode().map_err(|e| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: e.to_string(),
            })
        })?;
        let q = decode_f64_canonical_le_hex(&tip.subsampling_rate_q_hex)?;
        // Validate authorized_peers strictly BEFORE committing any permanent domain spend
        // under `ChargeAtSampling*` (`prepare -> validate -> commit`, `[F-06.1]`).
        if authorized_peers.is_empty()
            || (q * (authorized_peers.len() as f64)) < 1.0
            || authorized_peers
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
                != authorized_peers.len()
        {
            return Err(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
        let attempt_id = hex_lower(&os_random_32_nonzero()?);

        // Domain-wide atomic reservation OR immediate permanent charge depending on frozen profile!
        // Note: public `dp/ledger.ndjson` is an immutable append-only projection and is updated
        // only once the attempt reaches an immutable terminal outcome (`SpentAbandoned` or
        // publication commit), preventing premature external timing disclosure and ensuring
        // `abandoned_attempt` never conflicts on crash recovery (`Amendment D` §3).
        let _ = public_run_dir;
        let reserved_uncommitted = !tip.recovery_profile.charges_at_sampling();
        let (debit_auth, spend_sequence, committed_rounds, cum_orders_hex) =
            if tip.recovery_profile.charges_at_sampling() {
                let (auth, anchor) = self.spend_anchor.commit_domain_spend(
                    &tip.privacy_domain_id_hex,
                    profile,
                    tip.run_id,
                    round_id,
                    &attempt_id,
                    parent_model_digest_hex,
                    q,
                    self.ownership,
                    "sampled_debited",
                    &tip.record_digest_hex,
                    false,
                    &self.creds,
                    ts_unix_ns,
                )?;
                (
                    Some(auth),
                    anchor.spend_sequence,
                    anchor.committed_rounds,
                    anchor.cumulative_rdp_orders_hex,
                )
            } else {
                let _anchor = self.spend_anchor.reserve_domain_budget(
                    &tip.privacy_domain_id_hex,
                    profile,
                    tip.run_id,
                    round_id,
                    &attempt_id,
                    q,
                    self.ownership,
                    &self.creds,
                    ts_unix_ns,
                )?;
                // An uncommitted deferred reservation does NOT advance THIS lineage's committed
                // spend watermark; preserve `tip`'s spend counters so a pre-evaluation crash
                // after a sibling lineage spends never triggers false `wm < tip` divergence (`[F-01]`).
                (
                    None,
                    tip.spend_sequence,
                    tip.committed_rounds,
                    tip.cumulative_rdp_orders_hex.clone(),
                )
            };

        let commit_sampled_res: Result<
            (SampledDpCohortV1, DpAuthorityJournalRecordV1),
            DpAuthorityError,
        > =
            (|| {
                let sampled_cohort = SampledDpCohortV1::sample_poisson_os_rng_v1(
                    authorized_peers,
                    q,
                    *tip.run_id.as_bytes(),
                    round_id,
                )?;

                let cohort_blob_ref = if tip.recovery_profile.retains_private_collection_state() {
                    let cohort_rec = sampled_cohort.to_recovery_record()?;
                    let cohort_digest = cohort_rec.canonical_recovery_signing_bytes()?;
                    let cohort_sig = self
                        .creds
                        .sign_domain(DP_COHORT_RECOVERY_DOMAIN_V1, &cohort_digest);
                    let blob_payload = PrivateCohortBlobPayloadV1 {
                        cohort_record: cohort_rec,
                        cohort_signature_hex: hex_lower(&cohort_sig),
                        authorized_peers_hex: authorized_peers
                            .iter()
                            .map(|p| hex_lower(p.as_bytes()))
                            .collect(),
                    };
                    let plain = serde_json::to_vec(&blob_payload).map_err(io::Error::other)?;
                    let aad = Self::blob_aad(
                        &tip.privacy_domain_id_hex,
                        tip.run_id,
                        round_id,
                        &attempt_id,
                        "cohort",
                    );
                    Some(self.authority_store.put_verified_private_blob(
                        "cohort",
                        &aad,
                        &plain,
                        &self.creds,
                    )?)
                } else {
                    None
                };

                let mut next = tip.clone();
                next.record_index = tip.record_index.checked_add(1).ok_or(DpAuthorityError::Io(
                    io::Error::other("journal index overflow"),
                ))?;
                next.prev_record_digest_hex = tip.record_digest_hex.clone();
                next.round_id = round_id;
                next.attempt_id = Some(attempt_id.clone());
                next.spend_sequence = spend_sequence;
                next.committed_rounds = committed_rounds;
                next.cumulative_rdp_orders_hex = cum_orders_hex;
                next.ownership = self.ownership;
                next.state = DpAttemptStateV1::AttemptSampled;
                next.parent_model_digest_hex = parent_model_digest_hex.to_string();
                next.parent_optimizer_digest_hex = parent_optimizer_digest_hex;
                next.collection_cutoff = Some(collection_cutoff);
                next.cohort_blob_ref = cohort_blob_ref;
                next.admitted_update_refs = BTreeMap::new();
                next.debit_authorization = debit_auth.clone();
                next.sanitized_blob_ref = None;
                next.execution_attestation = None;
                next.publication_blob_ref = None;
                next.publication_identity = None;
                next.ts_unix_ns = ts_unix_ns;
                next.sign_in_place(&self.creds)?;
                self.take_fault(DpAuthorityFaultHookV1::SimulateDiskFull)?;
                self.authority_store
                    .append_journal_record(&tip.record_digest_hex, &next)?;
                Ok((sampled_cohort, next))
            })();

        let (sampled_cohort, next) = match commit_sampled_res {
            Ok(v) => v,
            Err(err) => {
                if reserved_uncommitted {
                    let _ = self.spend_anchor.release_domain_reservation(
                        &tip.privacy_domain_id_hex,
                        tip.run_id,
                        &attempt_id,
                        self.ownership,
                        &self.creds,
                        ts_unix_ns,
                    );
                }
                return Err(err);
            }
        };

        if debit_auth.is_some() {
            self.spend_anchor.update_lineage_watermark(
                &next.privacy_domain_id_hex,
                next.run_id,
                &attempt_id,
                "sampled_debited",
                self.ownership,
                &next.record_digest_hex,
                &self.creds,
                ts_unix_ns,
            )?;
        }
        self.tip = Some(next);
        self.take_fault(DpAuthorityFaultHookV1::FailAfterSampledCommit)?;
        Ok((attempt_id, sampled_cohort, debit_auth))
    }

    /// Persist an accepted client update and deduplication receipt privately BEFORE returning
    /// acknowledgement (`Amendment D` Case 3).
    ///
    /// Returns `Ok(true)` on first durable acceptance, `Ok(false)` on byte-identical duplicate
    /// retransmission, and records private equivocation + returns
    /// `Err(DpAuthorityError::EquivocationDetected { .. })` on conflicting payload!
    pub fn record_admitted_update(
        &mut self,
        attempt_id: &str,
        sender: PeerId,
        canonical_payload_digest: [u8; 32],
        update: &GradientUpdate,
        ts_unix_ns: u64,
    ) -> Result<bool, DpAuthorityError> {
        let tip = self
            .tip
            .clone()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        if tip.state != DpAttemptStateV1::AttemptSampled {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: format!("{:?}", tip.state),
            });
        }
        if tip.attempt_id.as_deref() != Some(attempt_id) {
            return Err(DpAuthorityError::AttemptMismatch {
                expected: tip.attempt_id.unwrap_or_default(),
                got: attempt_id.to_string(),
            });
        }
        if update.sender != *sender.as_bytes()
            || update.round_id != tip.round_id
            || update.gradients.is_empty()
        {
            return Err(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
        let sender_hex = hex_lower(sender.as_bytes());
        if tip.equivocated_peers_hex.contains(&sender_hex) {
            return Err(DpAuthorityError::EquivocationDetected { sender_hex });
        }
        let digest_hex = hex_lower(&canonical_payload_digest);
        if let Some(existing) = tip.admitted_update_refs.get(&sender_hex) {
            if existing.canonical_payload_digest_hex == digest_hex {
                return Ok(false);
            }
            // Conflicting payload -> private equivocation! Commit journal transition strictly
            // BEFORE unlinking the superseded private blob (`prepare -> validate -> commit`, `[R-01]`).
            let mut next = tip.clone();
            next.record_index =
                tip.record_index
                    .checked_add(1)
                    .ok_or(DpAuthorityError::Io(io::Error::other(
                        "journal index overflow",
                    )))?;
            next.prev_record_digest_hex = tip.record_digest_hex.clone();
            next.ownership = self.ownership;
            let removed_blob = next.admitted_update_refs.remove(&sender_hex);
            next.equivocated_peers_hex.push(sender_hex.clone());
            next.equivocated_peers_hex.sort();
            next.equivocated_peers_hex.dedup();
            next.ts_unix_ns = ts_unix_ns;
            next.sign_in_place(&self.creds)?;
            self.authority_store
                .append_journal_record(&tip.record_digest_hex, &next)?;
            self.tip = Some(next);
            if let Some(removed) = removed_blob {
                let _ = self.authority_store.remove_private_blob(&removed.blob_ref);
            }
            return Err(DpAuthorityError::EquivocationDetected { sender_hex });
        }

        if !tip.recovery_profile.retains_private_collection_state() {
            return Ok(true);
        }

        let payload = PrivateUpdateBlobPayloadV1::from_update(update)?;
        let plain = serde_json::to_vec(&payload).map_err(io::Error::other)?;
        let aad = Self::blob_aad(
            &tip.privacy_domain_id_hex,
            tip.run_id,
            tip.round_id,
            attempt_id,
            &format!("update:{sender_hex}"),
        );
        let blob_ref =
            self.authority_store
                .put_verified_private_blob("update", &aad, &plain, &self.creds)?;
        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        next.admitted_update_refs.insert(
            sender_hex.clone(),
            EncryptedUpdateReceiptV1 {
                sender_hex,
                canonical_payload_digest_hex: digest_hex,
                sequence: update.sequence,
                blob_ref,
            },
        );
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.tip = Some(next);
        self.take_fault(DpAuthorityFaultHookV1::FailAfterUpdateDurable)?;
        Ok(true)
    }

    /// Durably record private Byzantine equivocation for `sender` across ALL recovery profiles
    /// (including `ChargeAtSamplingLowRetention`), removing any retained update blob and persisting
    /// `equivocated_peers_hex` in the private authority journal (`[F-02]`).
    pub fn record_equivocation(
        &mut self,
        attempt_id: &str,
        sender: PeerId,
        ts_unix_ns: u64,
    ) -> Result<(), DpAuthorityError> {
        let tip = self
            .tip
            .clone()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        if tip.state != DpAttemptStateV1::AttemptSampled {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: format!("{:?}", tip.state),
            });
        }
        if tip.attempt_id.as_deref() != Some(attempt_id) {
            return Err(DpAuthorityError::AttemptMismatch {
                expected: tip.attempt_id.unwrap_or_default(),
                got: attempt_id.to_string(),
            });
        }
        let sender_hex = hex_lower(sender.as_bytes());
        if tip.equivocated_peers_hex.contains(&sender_hex)
            && !tip.admitted_update_refs.contains_key(&sender_hex)
        {
            return Ok(());
        }
        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        let removed_blob = next.admitted_update_refs.remove(&sender_hex);
        next.equivocated_peers_hex.push(sender_hex);
        next.equivocated_peers_hex.sort();
        next.equivocated_peers_hex.dedup();
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.tip = Some(next);
        // Unlink superseded blob strictly AFTER durable journal commit (`[R-01]`).
        if let Some(removed) = removed_blob {
            let _ = self.authority_store.remove_private_blob(&removed.blob_ref);
        }
        Ok(())
    }

    /// Freeze collected inputs and transition `AttemptSampled -> DebitDurable`, committing permanent
    /// spend in the independent spend anchor (or verifying existing spend for `ChargeAtSampling*`,
    /// NEVER double-charging!).
    pub fn claim_evaluation_debit(
        &mut self,
        attempt_id: &str,
        public_run_dir: Option<&Path>,
        ts_unix_ns: u64,
    ) -> Result<DpDebitAuthorizationV1, DpAuthorityError> {
        let tip = self
            .tip
            .clone()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        if tip.state != DpAttemptStateV1::AttemptSampled {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: format!("{:?}", tip.state),
            });
        }
        if tip.attempt_id.as_deref() != Some(attempt_id) {
            return Err(DpAuthorityError::AttemptMismatch {
                expected: tip.attempt_id.unwrap_or_default(),
                got: attempt_id.to_string(),
            });
        }

        let profile = tip.profile_identity.validate_and_decode().map_err(|e| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: e.to_string(),
            })
        })?;
        let q = decode_f64_canonical_le_hex(&tip.subsampling_rate_q_hex)?;

        // Commit spend idempotently in independent spend anchor (if already charged at sampling,
        // `commit_domain_spend` verifies exact match, advances phase `"sampled_debited" -> "eval_claimed"`,
        // and returns existing authorization with ZERO extra charge!).
        let (auth, anchor) = self.spend_anchor.commit_domain_spend(
            &tip.privacy_domain_id_hex,
            profile,
            tip.run_id,
            tip.round_id,
            attempt_id,
            &tip.parent_model_digest_hex,
            q,
            self.ownership,
            "eval_claimed",
            &tip.record_digest_hex,
            false,
            &self.creds,
            ts_unix_ns,
        )?;

        // Fault hook: simulates crash AFTER anchor committed spend but BEFORE journal ack!
        self.take_fault(DpAuthorityFaultHookV1::UncertainDebitAck)?;

        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        next.spend_sequence = anchor.spend_sequence;
        next.committed_rounds = anchor.committed_rounds;
        next.cumulative_rdp_orders_hex = anchor.cumulative_rdp_orders_hex;
        next.debit_authorization = Some(auth.clone());
        next.state = DpAttemptStateV1::DebitDurable;
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.spend_anchor.update_lineage_watermark(
            &next.privacy_domain_id_hex,
            next.run_id,
            attempt_id,
            "eval_claimed",
            self.ownership,
            &next.record_digest_hex,
            &self.creds,
            ts_unix_ns,
        )?;
        self.tip = Some(next);

        let _ = public_run_dir;
        self.take_fault(DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized)?;
        Ok(auth)
    }

    /// Persist the exact sanitized DP output and authenticated mechanism proof into an encrypted
    /// verified blob and transition `DebitDurable -> SanitizedDurable` strictly BEFORE fallible
    /// optimizer/fitness post-processing (`Amendment D` §3, Case 7).
    pub fn record_sanitized_result(
        &mut self,
        attempt_id: &str,
        noisy_mean_update: &[f32],
        proof: &VerifiedDpMechanismRoundV1,
        ts_unix_ns: u64,
    ) -> Result<DpExecutionAttestationV1, DpAuthorityError> {
        let tip = self
            .tip
            .clone()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "DebitDurable".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        if tip.state != DpAttemptStateV1::DebitDurable {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "DebitDurable".to_string(),
                actual: format!("{:?}", tip.state),
            });
        }
        if tip.attempt_id.as_deref() != Some(attempt_id) {
            return Err(DpAuthorityError::AttemptMismatch {
                expected: tip.attempt_id.unwrap_or_default(),
                got: attempt_id.to_string(),
            });
        }
        let auth = tip.debit_authorization.as_ref().ok_or_else(|| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "DebitDurable missing debit_authorization".to_string(),
            })
        })?;
        let attestation =
            DpExecutionAttestationV1::from_verified_proof(attempt_id.to_string(), proof)?;
        attestation.validate_against_authorization(auth)?;

        let mut noisy_mean_update_bits = Vec::with_capacity(noisy_mean_update.len());
        let mut out_hasher = Sha256::new();
        out_hasher.update(DP_OUTPUT_DIGEST_DOMAIN_V1);
        out_hasher.update(proof.run_id_bytes());
        out_hasher.update(proof.round_id().to_le_bytes());
        out_hasher.update((noisy_mean_update.len() as u64).to_le_bytes());
        for &v in noisy_mean_update {
            if !v.is_finite() || (v == 0.0 && v.is_sign_negative()) {
                return Err(DpAuthorityError::Crypto(
                    CryptoError::InvalidPrivacyParameter,
                ));
            }
            let bits = v.to_bits();
            out_hasher.update(bits.to_le_bytes());
            noisy_mean_update_bits.push(bits);
        }
        let computed_out_digest: [u8; 32] = out_hasher.finalize().into();
        if computed_out_digest != *proof.sanitized_output_digest_sha256() {
            return Err(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }

        let proof_record = proof.to_recovery_record()?;
        let proof_digest = proof_record.canonical_recovery_signing_bytes()?;
        let proof_sig = self
            .creds
            .sign_domain(DP_PROOF_RECOVERY_DOMAIN_V1, &proof_digest);
        let blob_payload = PrivateSanitizedBlobPayloadV1 {
            attempt_id: attempt_id.to_string(),
            round_id: tip.round_id,
            parent_model_digest_hex: tip.parent_model_digest_hex.clone(),
            parent_optimizer_digest_hex: tip.parent_optimizer_digest_hex.clone(),
            noisy_mean_update_bits,
            proof_record,
            proof_signature_hex: hex_lower(&proof_sig),
        };
        let plain = serde_json::to_vec(&blob_payload).map_err(io::Error::other)?;
        let aad = Self::blob_aad(
            &tip.privacy_domain_id_hex,
            tip.run_id,
            tip.round_id,
            attempt_id,
            "sanitized",
        );
        let sanitized_blob_ref = self.authority_store.put_verified_private_blob(
            "sanitized",
            &aad,
            &plain,
            &self.creds,
        )?;

        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        next.sanitized_blob_ref = Some(sanitized_blob_ref);
        next.execution_attestation = Some(attestation.clone());
        next.state = DpAttemptStateV1::SanitizedDurable;
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.spend_anchor.update_lineage_watermark(
            &next.privacy_domain_id_hex,
            next.run_id,
            attempt_id,
            "sanitized",
            self.ownership,
            &next.record_digest_hex,
            &self.creds,
            ts_unix_ns,
        )?;
        self.tip = Some(next);
        self.take_fault(DpAuthorityFaultHookV1::FailAfterSanitizedBeforePostProcess)?;
        Ok(attestation)
    }

    /// Persist approved post-processing outputs into an encrypted verified transactional outbox
    /// package and transition `SanitizedDurable -> PublicationReady` (`Amendment D` Case 8).
    pub fn record_publication_ready(
        &mut self,
        package: &PrivatePublicationPackageV1,
        ts_unix_ns: u64,
    ) -> Result<DpPublicationIdentityV1, DpAuthorityError> {
        self.take_fault(DpAuthorityFaultHookV1::FailDuringPostProcessStaging)?;
        let tip = self
            .tip
            .clone()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "SanitizedDurable".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        if tip.state != DpAttemptStateV1::SanitizedDurable {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "SanitizedDurable".to_string(),
                actual: format!("{:?}", tip.state),
            });
        }
        if tip.attempt_id.as_deref() != Some(package.attempt_id.as_str()) {
            return Err(DpAuthorityError::AttemptMismatch {
                expected: tip.attempt_id.unwrap_or_default(),
                got: package.attempt_id.clone(),
            });
        }
        if package.round_id != tip.round_id
            || package.parent_model_digest_hex != tip.parent_model_digest_hex
            || package.parent_optimizer_digest_hex != tip.parent_optimizer_digest_hex
            || package.next_model_generation <= tip.model_generation
        {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: format!(
                    "PublicationPackage(round={}, gen>{}, parent={})",
                    tip.round_id, tip.model_generation, tip.parent_model_digest_hex
                ),
                actual: format!(
                    "PublicationPackage(round={}, gen={}, parent={})",
                    package.round_id,
                    package.next_model_generation,
                    package.parent_model_digest_hex
                ),
            });
        }
        let _ = decode_hex_exact::<32>(&package.checkpoint_digest_hex)
            .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        let params = package.decode_candidate_model_parameters()?;
        if params.is_empty() {
            return Err(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
        let fitness_score = package.decode_fitness_score()?;
        let expected_pkg_digest = compute_publication_package_digest_hex(
            &package.attempt_id,
            package.round_id,
            package.next_model_generation,
            &package.checkpoint_digest_hex,
            package.candidate_optimizer_snapshot_json.as_deref(),
            fitness_score,
        );
        if package.package_digest_hex != expected_pkg_digest {
            return Err(DpAuthorityError::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
        let plain = serde_json::to_vec(package).map_err(io::Error::other)?;
        let aad = Self::blob_aad(
            &tip.privacy_domain_id_hex,
            tip.run_id,
            tip.round_id,
            &package.attempt_id,
            "publication",
        );
        let pub_blob_ref = self.authority_store.put_verified_private_blob(
            "publication",
            &aad,
            &plain,
            &self.creds,
        )?;
        let pub_id = DpPublicationIdentityV1 {
            model_generation: package.next_model_generation,
            round_id: package.round_id,
            checkpoint_digest_hex: package.checkpoint_digest_hex.clone(),
            manifest_sha256: None,
            package_digest_hex: package.package_digest_hex.clone(),
        };

        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        next.publication_blob_ref = Some(pub_blob_ref);
        next.publication_identity = Some(pub_id.clone());
        next.state = DpAttemptStateV1::PublicationReady;
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.spend_anchor.update_lineage_watermark(
            &next.privacy_domain_id_hex,
            next.run_id,
            &package.attempt_id,
            "publication_ready",
            self.ownership,
            &next.record_digest_hex,
            &self.creds,
            ts_unix_ns,
        )?;
        self.tip = Some(next);
        self.take_fault(DpAuthorityFaultHookV1::FailAfterPublicationReadyBeforePublish)?;
        Ok(pub_id)
    }

    fn record_committed_inner(
        &mut self,
        tip: &DpAuthorityJournalRecordV1,
        publication_identity: DpPublicationIdentityV1,
        ts_unix_ns: u64,
    ) -> Result<DpAuthorityJournalRecordV1, DpAuthorityError> {
        let attempt_id =
            tip.attempt_id
                .clone()
                .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                    expected: "active attempt_id".to_string(),
                    actual: "None".to_string(),
                })?;
        let mut next = tip.clone();
        next.record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        next.model_generation = publication_identity.model_generation;
        next.parent_model_digest_hex = publication_identity.checkpoint_digest_hex.clone();
        next.publication_identity = Some(publication_identity);
        next.state = DpAttemptStateV1::Committed;
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.spend_anchor.update_lineage_watermark(
            &next.privacy_domain_id_hex,
            next.run_id,
            &attempt_id,
            "committed",
            self.ownership,
            &next.record_digest_hex,
            &self.creds,
            ts_unix_ns,
        )?;
        // Bounded retention: purge transient raw client update blobs & cohort once Committed.
        if let Some(ref c_ref) = tip.cohort_blob_ref {
            let _ = self.authority_store.remove_private_blob(c_ref);
        }
        for rec in tip.admitted_update_refs.values() {
            let _ = self.authority_store.remove_private_blob(&rec.blob_ref);
        }
        self.tip = Some(next.clone());
        Ok(next)
    }

    /// Finalize `PublicationReady -> Committed` once the public immutable package is durably
    /// committed to `committed_head.json`, purging transient raw client updates (`Amendment D` Case 9).
    pub fn record_committed(
        &mut self,
        attempt_id: &str,
        model_generation: u64,
        manifest_sha256: String,
        checkpoint_digest_hex: String,
        ts_unix_ns: u64,
    ) -> Result<DpAuthorityJournalRecordV1, DpAuthorityError> {
        self.take_fault(DpAuthorityFaultHookV1::FailAfterPublicCommitBeforeJournalCommitted)?;
        let tip = self
            .tip
            .clone()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "PublicationReady".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        if tip.state != DpAttemptStateV1::PublicationReady {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "PublicationReady".to_string(),
                actual: format!("{:?}", tip.state),
            });
        }
        if tip.attempt_id.as_deref() != Some(attempt_id) {
            return Err(DpAuthorityError::AttemptMismatch {
                expected: tip.attempt_id.unwrap_or_default(),
                got: attempt_id.to_string(),
            });
        }
        let mut pub_id = tip.publication_identity.clone().ok_or_else(|| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "PublicationReady missing publication_identity".to_string(),
            })
        })?;
        let _ = decode_hex_exact::<32>(&manifest_sha256)
            .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        if pub_id.model_generation != model_generation {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail: format!(
                        "committed model_generation {} disagrees with PublicationReady package generation {}",
                        model_generation, pub_id.model_generation
                    ),
                },
            ));
        }
        if pub_id.checkpoint_digest_hex != checkpoint_digest_hex {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                    detail:
                        "committed checkpoint_digest_hex disagrees with PublicationReady package"
                            .to_string(),
                },
            ));
        }
        pub_id.manifest_sha256 = Some(manifest_sha256);
        self.record_committed_inner(&tip, pub_id, ts_unix_ns)
    }

    /// Reconstruct a verified [`RdpAccountantV1`] directly from the independent private spend anchor.
    pub fn reconstruct_domain_accountant(&self) -> Result<RdpAccountantV1, DpAuthorityError> {
        let tip = self
            .tip
            .as_ref()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "initialized authority".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        let profile = tip.profile_identity.validate_and_decode().map_err(|e| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: e.to_string(),
            })
        })?;
        let anchor = self
            .spend_anchor
            .load_anchor(&tip.privacy_domain_id_hex, self.creds.public_key_bytes())?
            .ok_or_else(|| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: "missing spend anchor".to_string(),
                })
            })?;
        let orders = anchor.decode_cumulative_orders()?;
        Ok(RdpAccountantV1::restore_verified_mechanism_from_orders(
            profile,
            orders,
            anchor.committed_rounds,
        )?)
    }
}

/// Deterministic SHA-256 package digest helper for [`PrivatePublicationPackageV1`].
pub fn compute_publication_package_digest_hex(
    attempt_id: &str,
    round_id: u64,
    next_model_generation: u64,
    checkpoint_digest_hex: &str,
    candidate_optimizer_snapshot_json: Option<&str>,
    fitness_score: Option<f32>,
) -> String {
    let mut h = Sha256::new();
    h.update(b"swarmtorch.dp_authority.publication_package.v1\0");
    h.update(attempt_id.as_bytes());
    h.update(round_id.to_le_bytes());
    h.update(next_model_generation.to_le_bytes());
    h.update(checkpoint_digest_hex.as_bytes());
    match candidate_optimizer_snapshot_json {
        Some(j) => {
            h.update([1u8]);
            h.update((j.len() as u64).to_le_bytes());
            h.update(j.as_bytes());
        }
        None => h.update([0u8]),
    }
    match fitness_score {
        Some(f) => {
            h.update([1u8]);
            h.update(f.to_bits().to_le_bytes());
        }
        None => h.update([0u8]),
    }
    let out: [u8; 32] = h.finalize().into();
    hex_lower(&out)
}

fn decode_equivocated_peers_hex(hexes: &[String]) -> Result<BTreeSet<PeerId>, DpAuthorityError> {
    let mut out = BTreeSet::new();
    for eq_hex in hexes {
        let bytes = decode_hex_exact::<32>(eq_hex).map_err(|_| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "invalid peer hex in equivocated_peers_hex".to_string(),
            })
        })?;
        out.insert(PeerId::new(bytes));
    }
    Ok(out)
}

fn ordered_authorizations_from_anchor(
    anchor: &DpSpendAnchorRecordV1,
    up_to_spend_sequence: u64,
) -> Result<Vec<DpDebitAuthorizationV1>, DpAuthorityError> {
    let mut ordered: Vec<DpDebitAuthorizationV1> = anchor
        .committed_attempts
        .values()
        .filter(|a| a.spend_sequence <= up_to_spend_sequence)
        .cloned()
        .collect();
    ordered.sort_by_key(|a| a.spend_sequence);
    if ordered.len() as u64 != up_to_spend_sequence {
        return Err(DpAuthorityError::Halted(
            DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                detail: format!(
                    "domain spend anchor missing contiguous attempts up to spend_sequence {up_to_spend_sequence} (found {})",
                    ordered.len()
                ),
            },
        ));
    }
    for (idx, auth) in ordered.iter().enumerate() {
        let expected_seq = (idx as u64) + 1;
        if auth.spend_sequence != expected_seq || auth.committed_rounds != expected_seq {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence {
                    detail: format!(
                        "non-contiguous domain spend anchor sequence at index {idx}: seq={}, rounds={}",
                        auth.spend_sequence, auth.committed_rounds
                    ),
                },
            ));
        }
    }
    Ok(ordered)
}

/// Idempotently project an ordered contiguous slice of domain-wide [`DpDebitAuthorizationV1`]
/// records into `run_dir/dp/ledger.ndjson` (`[C3]`, `[H3]`).
///
/// For prior entries already present in `run_dir/dp/ledger.ndjson`:
/// - All canonical accounting fields (`receipt_id`, `attempt_id`, `round_id`, `committed_rounds`,
///   `parent_digest_hex`, `profile_identity`, `subsampling_rate_q_hex`, `step/cumulative RDP`,
///   `converted_epsilon_hex`, `optimal_order_index`, `optimal_alpha_hex`) MUST match bit-for-bit.
/// - For another lineage's prior attempt projected while in-flight and later marked abandoned in the
///   shared domain anchor (or when `allow_existing_non_abandoned_self` is set for a `PublicationReady`
///   crash after interrupted Step 2a), an existing `abandoned_attempt == false` row with identical
///   accounting fields is accepted without rewriting append-only ledger history.
pub(crate) fn project_ordered_domain_authorizations_v2(
    run_dir: &Path,
    ordered_auths: &[DpDebitAuthorizationV1],
    target_override: Option<(&str, bool, bool)>,
) -> Result<(), DpAuthorityError> {
    if ordered_auths.is_empty() {
        return Ok(());
    }
    let existing = read_validated_dp_ledger_v2(run_dir)?;
    let target_run_id = ordered_auths.last().map(|a| a.run_id);

    for auth in ordered_auths {
        let (abandoned_flag, allow_existing_non_abandoned) = match target_override {
            Some((target_id, flag, allow_self)) if auth.attempt_id == target_id => {
                (flag, allow_self)
            }
            _ => (
                auth.abandoned_attempt,
                target_run_id.is_some_and(|rid| auth.run_id != rid),
            ),
        };
        let desired = auth.to_ledger_entry_v2(Some(abandoned_flag));
        if let Some(prev) = existing
            .entries_v2
            .iter()
            .find(|e| e.receipt_id == desired.receipt_id || e.attempt_id == desired.attempt_id)
        {
            let accounting_matches = prev.schema_version == desired.schema_version
                && prev.receipt_id == desired.receipt_id
                && prev.attempt_id == desired.attempt_id
                && prev.round_id == desired.round_id
                && prev.committed_rounds == desired.committed_rounds
                && prev.parent_digest_hex == desired.parent_digest_hex
                && prev.profile_identity == desired.profile_identity
                && prev.subsampling_rate_q_hex == desired.subsampling_rate_q_hex
                && prev.step_clipping_radius_tau_hex == desired.step_clipping_radius_tau_hex
                && prev.step_rdp_orders_hex == desired.step_rdp_orders_hex
                && prev.cumulative_rdp_orders_hex == desired.cumulative_rdp_orders_hex
                && prev.converted_epsilon_hex == desired.converted_epsilon_hex
                && prev.optimal_order_index == desired.optimal_order_index
                && prev.optimal_alpha_hex == desired.optimal_alpha_hex
                && prev.legacy_migration_provenance == desired.legacy_migration_provenance;
            let abandoned_compatible = prev.abandoned_attempt == desired.abandoned_attempt
                || (allow_existing_non_abandoned
                    && !prev.abandoned_attempt
                    && desired.abandoned_attempt);
            if !accounting_matches || !abandoned_compatible {
                return Err(DpAuthorityError::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "conflicting duplicate receipt_id or attempt_id in dp/ledger.ndjson",
                )));
            }
            continue;
        }
        let _ = project_dp_debit_authorization_v2_durable(run_dir, auth, Some(abandoned_flag))?;
    }
    Ok(())
}
