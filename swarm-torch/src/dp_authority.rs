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

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use fs4::{FileExt, TryLockError};
use hkdf::Hkdf;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256, Sha384};
use subtle::ConstantTimeEq;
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
use zeroize::{Zeroize, Zeroizing};

use crate::artifacts::lock::BundleWriteCap;
use crate::artifacts::{
    append_ndjson_with_policy, decode_hex_exact, hex_lower, open_regular_no_symlink,
    parse_json_slice, parse_ndjson_slice_bounded, project_dp_debit_authorization_v2_durable,
    read_bytes_bounded, read_committed_head_v1, read_validated_dp_ledger_v2, reject_if_symlink,
    reject_path_or_parent_symlink, sync_parent_dir, write_bytes_atomic_no_symlink,
    write_json_pretty_atomic, CanonicalDpProfileIdentityV2, DpDebitAuthorizationV1,
    DpExecutionAttestationV1, DurabilityPolicyV1, LockAcquisitionPolicy, RunArtifactBundle,
    RunArtifactSink, TrustPolicy, MAX_NDJSON_LINES, MAX_NDJSON_LINE_BYTES,
    MAX_SINGLE_ARTIFACT_BYTES,
};

/// Schema identifier for signed hash-chained private authority journal records.
pub const DP_AUTHORITY_JOURNAL_SCHEMA_V1: &str = "swarmtorch.dp_authority.journal.v1";

/// Schema identifier for independent private spend anchor records (Plan Addendum #1).
pub const DP_SPEND_ANCHOR_SCHEMA_V1: &str = "swarmtorch.dp_spend_anchor.v1";

/// Domain tag for signing private authority journal records.
const DP_AUTHORITY_RECORD_SIG_DOMAIN_V1: &[u8] = b"swarmtorch.dp_authority.record.sig.v1";

/// Domain tag for signing independent spend anchor records.
const DP_SPEND_ANCHOR_SIG_DOMAIN_V1: &[u8] = b"swarmtorch.dp_spend_anchor.sig.v1";

/// Magic header for legacy read-only Encrypt-then-MAC private blobs (`STDPENC1`).
const PRIVATE_BLOB_MAGIC_V1: &[u8; 8] = b"STDPENC1";

/// Magic header for `AF-1` (`A1`) standard AEAD + HKDF-SHA-384 private blobs (`STDPENC2`).
pub const PRIVATE_BLOB_MAGIC_V2: &[u8; 8] = b"STDPENC2";

/// Binary format version byte inside `STDPENC2` envelope headers.
pub const STDPENC2_FORMAT_VERSION: u8 = 2;

/// `STDPENC2` suite identifier: `AES-256-GCM` (`aes-gcm 0.10.3`) + RFC 5869 `HKDF-SHA-384`.
pub const STDPENC2_SUITE_AES256GCM_HKDF_SHA384: u16 = 0x0001;

/// Initial encryption key epoch for continuity-preserving `STDPENC2` blobs derived from `enc_key`.
pub const STDPENC2_DEFAULT_KEY_EPOCH: u32 = 1;

/// Per-blob OS-CSPRNG HKDF salt length in bytes (`STDPENC2`).
pub const STDPENC2_SALT_LEN: usize = 32;

/// Per-blob OS-CSPRNG AES-256-GCM nonce length in bytes (`STDPENC2`).
pub const STDPENC2_NONCE_LEN: usize = 12;

/// AES-256-GCM authentication tag length in bytes (`STDPENC2`).
pub const STDPENC2_TAG_LEN: usize = 16;

/// Fixed binary header length in bytes for `STDPENC2`:
/// `magic(8) || version(1) || suite_id(2) || key_epoch(4) || creation_record_index(8) || prev_record_digest(32) || salt(32) || nonce(12) = 99`.
pub const STDPENC2_HEADER_LEN: usize =
    8 + 1 + 2 + 4 + 8 + 32 + STDPENC2_SALT_LEN + STDPENC2_NONCE_LEN;

/// Domain separation label for `STDPENC2` RFC 5869 `HKDF-SHA-384` `info`.
const STDPENC2_HKDF_INFO_DOMAIN_V1: &[u8] = b"swarmtorch.dp_authority.stdpenc2.hkdf_sha384.v1\0";

/// Domain separation label for `STDPENC2` AES-256-GCM AAD.
const STDPENC2_AEAD_AAD_DOMAIN_V1: &[u8] = b"swarmtorch.dp_authority.stdpenc2.aad.v1\0";

/// Honest dependency-internal zeroization disclosure for the qualified `A1` stack (`AF-1`).
pub const STDPENC2_A1_DEPENDENCY_ZEROIZE_NOTE: &str = "Dependency-internal secret-state remanence remains in the qualified A1 stack, including retained GHASH/POLYVAL state (polyval 0.6.2 ManuallyDrop) and HKDF/HMAC 0.12 state and output temporaries (and release panic = \"abort\" skipping destructors). Application-owned cleanup and AES round-key cleanup (aes/zeroize) are separately verified.";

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

/// Authenticated clock reading supplied at the effectful evaluation/debit boundary (`T1-C02`).
///
/// Separates the coordinator's declared collection-cutoff clock authority (`clock_epoch_id`,
/// `now_unix_secs`) from log/event timestamps (`ts_unix_ns`) so effectful evaluation claims
/// enforce persisted cutoffs directly rather than relying on caller-invoked `has_quorum_at`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpCollectionClockReadingV1 {
    /// Declared clock epoch authority identifier (must match the attempt's persisted cutoff).
    pub clock_epoch_id: u64,
    /// Current authenticated time in Unix seconds (or epoch ticks) under `clock_epoch_id`.
    pub now_unix_secs: u64,
}

/// Authority-frozen minimum collection cutoff policy for a round (`T1-C02`).
///
/// A coordinator starting an attempt for `round_id` MUST match `clock_epoch_id` and may only
/// lengthen `deadline_unix_secs >= min_deadline_unix_secs` — never shorten it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpAuthorizedCutoffPolicyV1 {
    /// Required clock epoch authority identifier.
    pub clock_epoch_id: u64,
    /// Minimum permitted public collection cutoff deadline under `clock_epoch_id`.
    pub min_deadline_unix_secs: u64,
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
    /// Effectful evaluation/debit attempted before the persisted public collection cutoff (`T1-C02`).
    CollectionCutoffNotReached {
        clock_epoch_id: u64,
        now_unix_secs: u64,
        deadline_unix_secs: u64,
    },
    /// Requested attempt cutoff was earlier than the authority-frozen minimum round cutoff (`T1-C02`).
    CollectionCutoffBeforeAuthorizedMinimum {
        clock_epoch_id: u64,
        min_deadline_unix_secs: u64,
        requested_deadline_unix_secs: u64,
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
            Self::CollectionCutoffNotReached {
                clock_epoch_id,
                now_unix_secs,
                deadline_unix_secs,
            } => write!(
                f,
                "DP collection cutoff not reached under clock epoch {clock_epoch_id}: now {now_unix_secs} < deadline {deadline_unix_secs}"
            ),
            Self::CollectionCutoffBeforeAuthorizedMinimum {
                clock_epoch_id,
                min_deadline_unix_secs,
                requested_deadline_unix_secs,
            } => write!(
                f,
                "DP collection cutoff {requested_deadline_unix_secs} precedes authority-frozen minimum {min_deadline_unix_secs} under clock epoch {clock_epoch_id}"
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

/// Private cryptographic credentials for signing journal/anchor records and authenticating
/// private blobs (`Amendment D` §3, `AF-1` / `A1`).
///
/// Preserves existing Ed25519 `signing_key`, `enc_key`, and `mac_key` derivations for signing
/// identity and read-only `STDPENC1` legacy compatibility; `STDPENC2` uses the retained `enc_key`
/// as RFC 5869 `HKDF-SHA-384` `IKM` under a distinct `STDPENC2` domain-separated `info`.
///
/// Secret key material is redacted in `Debug` and zeroized on `Drop` (`DP-CRYPTO-02`).
#[derive(Clone)]
pub struct DpAuthorityCredentialsV1 {
    signing_key: KeyPair,
    enc_key: [u8; 32],
    mac_key: [u8; 32],
}

impl Drop for DpAuthorityCredentialsV1 {
    fn drop(&mut self) {
        self.enc_key.zeroize();
        self.mac_key.zeroize();
    }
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
        let master_seed = Zeroizing::new(master_seed);
        if *master_seed == [0u8; 32] {
            return Err(CryptoError::AllZeroSeed);
        }
        let sign_seed = Zeroizing::new(sha256_slices(&[
            b"swarmtorch.dp_authority.ed25519.v1",
            master_seed.as_slice(),
        ]));
        // Validate & construct Ed25519 signing key BEFORE deriving symmetric subkeys so any error
        // path never creates un-zeroized stack copies of `enc_key` / `mac_key` (`DP-CRYPTO-02`).
        let signing_key = KeyPair::from_seed(*sign_seed)?;
        let enc_key = sha256_slices(&[b"swarmtorch.dp_authority.enc.v1", master_seed.as_slice()]);
        let mac_key = sha256_slices(&[b"swarmtorch.dp_authority.mac.v1", master_seed.as_slice()]);
        Ok(Self {
            signing_key,
            enc_key,
            mac_key,
        })
    }

    /// Construct credentials from separate signing keypair and 256-bit data-encryption key.
    pub fn from_keypair_and_encryption_key(
        signing_key: KeyPair,
        mut encryption_key: [u8; 32],
    ) -> Result<Self, CryptoError> {
        if encryption_key == [0u8; 32] {
            return Err(CryptoError::AllZeroSeed);
        }
        let enc_key = sha256_slices(&[b"swarmtorch.dp_authority.enc.v1", &encryption_key]);
        let mac_key = sha256_slices(&[b"swarmtorch.dp_authority.mac.v1", &encryption_key]);
        encryption_key.zeroize();
        Ok(Self {
            signing_key,
            enc_key,
            mac_key,
        })
    }

    /// Generate fresh credentials from host OS CSPRNG (`getrandom`).
    pub fn generate_os_csprng() -> Result<Self, CryptoError> {
        let seed = Zeroizing::new(os_random_32_nonzero()?);
        Self::from_master_seed(*seed)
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

    /// Read-only legacy `STDPENC1` authenticated decryption (never invoked for new writes and
    /// never reached via fallback after a `STDPENC2` authentication failure).
    fn open_stdpenc1_legacy(
        &self,
        aad: &[u8],
        envelope: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>, DpAuthorityError> {
        if envelope.len() < 8 + 24 + 32 || &envelope[..8] != PRIVATE_BLOB_MAGIC_V1 {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "invalid legacy STDPENC1 encrypted private blob header".to_string(),
                },
            ));
        }
        let nonce = &envelope[8..32];
        let expected_tag = &envelope[32..64];
        let ciphertext = &envelope[64..];
        let aad_hash = sha256_slices(&[b"swarmtorch.dp_authority.aad.v1", aad]);
        let computed_tag = Zeroizing::new(hmac_sha256_legacy(
            &self.mac_key,
            &[
                b"swarmtorch.dp_authority.mac.v1",
                PRIVATE_BLOB_MAGIC_V1,
                nonce,
                &aad_hash,
                &(ciphertext.len() as u64).to_le_bytes(),
                ciphertext,
            ],
        ));
        if !ct_eq_32(expected_tag, &computed_tag) {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "legacy STDPENC1 encrypted private blob MAC authentication failed"
                        .to_string(),
                },
            ));
        }

        let mut plaintext = Zeroizing::new(vec![0u8; ciphertext.len()]);
        let mut counter: u64 = 0;
        let mut offset = 0usize;
        while offset < ciphertext.len() {
            let ks = Zeroizing::new(sha256_slices(&[
                b"swarmtorch.dp_authority.ctr.v1",
                &self.enc_key,
                nonce,
                &aad_hash,
                &counter.to_le_bytes(),
            ]));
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

/// Immutable blob-creation context bound into every `STDPENC2` envelope and verified against the
/// signed journal chain during recovery (`AF-1`).
///
/// Captures the preceding authenticated signed record digest and the intended creation record index
/// rather than the resulting journal digest, avoiding circular digest dependencies while keeping
/// AAD stable across subsequent journal transitions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrivateBlobCreationContextV1 {
    /// Preceding authenticated signed journal record digest (`tip.record_digest_hex`), or
    /// 64 lowercase `'0'` hex chars if created for genesis record index 0.
    pub prev_record_digest_hex: String,
    /// Intended monotonic journal `record_index` that first references this blob.
    pub creation_record_index: u64,
    /// Encryption key epoch (`STDPENC2_DEFAULT_KEY_EPOCH` = 1).
    pub key_epoch: u32,
}

/// Complete logical context bound into private DP authority blob encryption and verification (`AF-1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivateBlobEnvelopeContextV1 {
    pub privacy_domain_id_hex: String,
    pub run_id: RunId,
    pub round_id: u64,
    pub attempt_id: String,
    pub blob_kind: String,
    pub sender_hex: Option<String>,
    /// Required (`Some`) for all `STDPENC2` seal/open operations; `None` strictly for read-only
    /// legacy `STDPENC1` blob references.
    pub creation: Option<PrivateBlobCreationContextV1>,
}

impl PrivateBlobEnvelopeContextV1 {
    /// Canonical legacy `STDPENC1` AAD encoding (used strictly for read-only legacy reads).
    pub fn legacy_v1_aad(&self) -> Vec<u8> {
        let kind_label = match self.sender_hex.as_deref() {
            Some(sender) if self.blob_kind == "update" => format!("update:{sender}"),
            _ => self.blob_kind.clone(),
        };
        let mut aad = Vec::with_capacity(160);
        aad.extend_from_slice(b"swarmtorch.dp_authority.blob.aad.v1\0");
        aad.extend_from_slice(self.privacy_domain_id_hex.as_bytes());
        aad.push(0);
        aad.extend_from_slice(self.run_id.as_bytes());
        aad.extend_from_slice(&self.round_id.to_le_bytes());
        aad.extend_from_slice(self.attempt_id.as_bytes());
        aad.push(0);
        aad.extend_from_slice(kind_label.as_bytes());
        aad
    }

    fn append_canonical_v2_context(&self, out: &mut Vec<u8>) -> Result<(), DpAuthorityError> {
        fn push_len_prefixed(dst: &mut Vec<u8>, bytes: &[u8]) -> Result<(), DpAuthorityError> {
            let len = u32::try_from(bytes.len())
                .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
            dst.extend_from_slice(&len.to_le_bytes());
            dst.extend_from_slice(bytes);
            Ok(())
        }
        push_len_prefixed(out, self.privacy_domain_id_hex.as_bytes())?;
        out.extend_from_slice(self.run_id.as_bytes());
        out.extend_from_slice(&self.round_id.to_le_bytes());
        push_len_prefixed(out, self.attempt_id.as_bytes())?;
        push_len_prefixed(out, self.blob_kind.as_bytes())?;
        match self.sender_hex.as_deref() {
            Some(sender) => {
                out.push(1u8);
                push_len_prefixed(out, sender.as_bytes())?;
            }
            None => out.push(0u8),
        }
        Ok(())
    }
}

/// Capabilities advertised by an [`AuthorityCipherProviderV1`] implementation (`AF-1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorityCipherCapabilitiesV1 {
    pub provider_id: &'static str,
    pub write_format_magic: [u8; 8],
    pub format_version: u8,
    pub suite_id: u16,
    pub aead_algorithm: &'static str,
    pub kdf_algorithm: &'static str,
    pub supports_legacy_v1_read: bool,
    pub max_plaintext_bytes: u64,
    pub dependency_zeroization_note: &'static str,
}

/// Narrow host-owned cipher provider boundary for private DP authority blobs (`AF-1`).
///
/// Implementations never expose raw derived keys across this boundary; journal signing, cutoff
/// enforcement, spend anchoring, storage bounds, and durability ordering remain owned by
/// [`DpAttemptControllerV1`] and [`DpAttemptAuthorityStoreV1`].
pub trait AuthorityCipherProviderV1 {
    /// Seal `plaintext` into an authenticated `STDPENC2` envelope bound to `context`.
    fn seal(
        &self,
        creds: &DpAuthorityCredentialsV1,
        context: &PrivateBlobEnvelopeContextV1,
        plaintext: &[u8],
    ) -> Result<Vec<u8>, DpAuthorityError>;

    /// Authenticate and open a `STDPENC2` (or read-only legacy `STDPENC1`) envelope bound to `context`.
    ///
    /// A malformed or authentication-failed `STDPENC2` envelope MUST halt immediately and NEVER
    /// fall back to the legacy `STDPENC1` parser.
    fn open(
        &self,
        creds: &DpAuthorityCredentialsV1,
        context: &PrivateBlobEnvelopeContextV1,
        envelope: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>, DpAuthorityError>;

    /// Report advertised algorithms, limits, and honest dependency zeroization scope.
    fn capabilities(&self) -> AuthorityCipherCapabilitiesV1;
}

/// Default qualified `A1` host cipher provider (`AF-1`):
/// `AES-256-GCM` (`aes-gcm 0.10.3`) + RFC 5869 `HKDF-SHA-384` (`hkdf 0.12.4`), fresh 32-byte
/// OS-CSPRNG salt, fresh 12-byte OS-CSPRNG nonce, context-bound key derivation and authenticated
/// envelope binding, V2-only writes, and explicit read-only `STDPENC1` legacy compatibility.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultAuthorityCipherProviderV1;

impl DefaultAuthorityCipherProviderV1 {
    fn build_stdpenc2_header_prefix(
        creation: &PrivateBlobCreationContextV1,
    ) -> Result<[u8; 55], DpAuthorityError> {
        if creation.key_epoch == 0 {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "invalid zero key_epoch in STDPENC2 creation context".to_string(),
                },
            ));
        }
        let prev_digest =
            decode_hex_exact::<32>(&creation.prev_record_digest_hex).map_err(|_| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "invalid prev_record_digest_hex in STDPENC2 creation context"
                        .to_string(),
                })
            })?;
        let mut prefix = [0u8; 55];
        prefix[0..8].copy_from_slice(PRIVATE_BLOB_MAGIC_V2);
        prefix[8] = STDPENC2_FORMAT_VERSION;
        prefix[9..11].copy_from_slice(&STDPENC2_SUITE_AES256GCM_HKDF_SHA384.to_le_bytes());
        prefix[11..15].copy_from_slice(&creation.key_epoch.to_le_bytes());
        prefix[15..23].copy_from_slice(&creation.creation_record_index.to_le_bytes());
        prefix[23..55].copy_from_slice(&prev_digest);
        Ok(prefix)
    }

    fn build_stdpenc2_kdf_info(
        header_prefix_55: &[u8; 55],
        context: &PrivateBlobEnvelopeContextV1,
    ) -> Result<Vec<u8>, DpAuthorityError> {
        let mut info = Vec::with_capacity(256);
        info.extend_from_slice(STDPENC2_HKDF_INFO_DOMAIN_V1);
        info.extend_from_slice(header_prefix_55);
        context.append_canonical_v2_context(&mut info)?;
        Ok(info)
    }

    fn build_stdpenc2_aead_aad(
        full_header_99: &[u8; STDPENC2_HEADER_LEN],
        context: &PrivateBlobEnvelopeContextV1,
    ) -> Result<Vec<u8>, DpAuthorityError> {
        let mut aad = Vec::with_capacity(256);
        aad.extend_from_slice(STDPENC2_AEAD_AAD_DOMAIN_V1);
        aad.extend_from_slice(full_header_99);
        context.append_canonical_v2_context(&mut aad)?;
        Ok(aad)
    }

    fn derive_stdpenc2_key(
        enc_key_ikm: &[u8; 32],
        salt: &[u8; STDPENC2_SALT_LEN],
        kdf_info: &[u8],
    ) -> Result<Zeroizing<[u8; 32]>, DpAuthorityError> {
        // RFC 5869: HKDF-Extract(salt, IKM), then HKDF-Expand(PRK, info, 32).
        let hk = Hkdf::<Sha384>::new(Some(salt.as_slice()), enc_key_ikm.as_slice());
        let mut okm = Zeroizing::new([0u8; 32]);
        hk.expand(kdf_info, okm.as_mut())
            .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        Ok(okm)
    }

    /// Seal using caller-supplied `(salt, nonce)` — used internally by `seal` after OS CSPRNG draw
    /// and directly by KAT / snapshot-misuse unit tests.
    fn seal_with_salt_and_nonce(
        creds: &DpAuthorityCredentialsV1,
        context: &PrivateBlobEnvelopeContextV1,
        plaintext: &[u8],
        salt: [u8; STDPENC2_SALT_LEN],
        nonce: [u8; STDPENC2_NONCE_LEN],
    ) -> Result<Vec<u8>, DpAuthorityError> {
        if (plaintext.len() as u64) > MAX_PRIVATE_AUTHORITY_BLOB_BYTES {
            return Err(DpAuthorityError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "private authority blob exceeds bounded size limit",
            )));
        }
        let creation =
            context
                .creation
                .as_ref()
                .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                    expected: "immutable STDPENC2 creation context".to_string(),
                    actual: "None".to_string(),
                })?;
        let header_prefix = Self::build_stdpenc2_header_prefix(creation)?;
        let mut full_header = [0u8; STDPENC2_HEADER_LEN];
        full_header[0..55].copy_from_slice(&header_prefix);
        full_header[55..87].copy_from_slice(&salt);
        full_header[87..99].copy_from_slice(&nonce);

        let kdf_info = Self::build_stdpenc2_kdf_info(&header_prefix, context)?;
        let aad = Self::build_stdpenc2_aead_aad(&full_header, context)?;
        let okm = Self::derive_stdpenc2_key(&creds.enc_key, &salt, &kdf_info)?;

        let cipher = Aes256Gcm::new_from_slice(okm.as_ref())
            .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        let ciphertext_and_tag = cipher
            .encrypt(
                Nonce::from_slice(&nonce),
                Payload {
                    msg: plaintext,
                    aad: &aad,
                },
            )
            .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;

        let mut out = Vec::with_capacity(STDPENC2_HEADER_LEN + ciphertext_and_tag.len());
        out.extend_from_slice(&full_header);
        out.extend_from_slice(&ciphertext_and_tag);
        Ok(out)
    }

    fn open_stdpenc2(
        creds: &DpAuthorityCredentialsV1,
        context: &PrivateBlobEnvelopeContextV1,
        envelope: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>, DpAuthorityError> {
        if envelope.len() < STDPENC2_HEADER_LEN + STDPENC2_TAG_LEN {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "truncated STDPENC2 private blob envelope".to_string(),
                },
            ));
        }
        let creation = context.creation.as_ref().ok_or_else(|| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                detail: "STDPENC2 blob missing expected immutable creation context".to_string(),
            })
        })?;
        let expected_prefix = Self::build_stdpenc2_header_prefix(creation)?;
        let mut full_header = [0u8; STDPENC2_HEADER_LEN];
        full_header.copy_from_slice(&envelope[..STDPENC2_HEADER_LEN]);

        if full_header[8] != STDPENC2_FORMAT_VERSION {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!("unsupported STDPENC2 format_version {}", full_header[8]),
                },
            ));
        }
        let suite_id = u16::from_le_bytes([full_header[9], full_header[10]]);
        if suite_id != STDPENC2_SUITE_AES256GCM_HKDF_SHA384 {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!("unsupported STDPENC2 suite_id 0x{suite_id:04x}"),
                },
            ));
        }
        if full_header[0..55] != expected_prefix {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "STDPENC2 header key_epoch or immutable creation context mismatch"
                        .to_string(),
                },
            ));
        }
        let mut salt = [0u8; STDPENC2_SALT_LEN];
        salt.copy_from_slice(&full_header[55..87]);
        let mut nonce = [0u8; STDPENC2_NONCE_LEN];
        nonce.copy_from_slice(&full_header[87..99]);

        let kdf_info = Self::build_stdpenc2_kdf_info(&expected_prefix, context)?;
        let aad = Self::build_stdpenc2_aead_aad(&full_header, context)?;
        let okm = Self::derive_stdpenc2_key(&creds.enc_key, &salt, &kdf_info)?;

        let cipher = Aes256Gcm::new_from_slice(okm.as_ref())
            .map_err(|_| DpAuthorityError::Crypto(CryptoError::InvalidPrivacyParameter))?;
        let plaintext = cipher
            .decrypt(
                Nonce::from_slice(&nonce),
                Payload {
                    msg: &envelope[STDPENC2_HEADER_LEN..],
                    aad: &aad,
                },
            )
            .map_err(|_| {
                DpAuthorityError::Halted(DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "STDPENC2 AES-256-GCM authentication failed".to_string(),
                })
            })?;
        Ok(Zeroizing::new(plaintext))
    }
}

impl AuthorityCipherProviderV1 for DefaultAuthorityCipherProviderV1 {
    fn seal(
        &self,
        creds: &DpAuthorityCredentialsV1,
        context: &PrivateBlobEnvelopeContextV1,
        plaintext: &[u8],
    ) -> Result<Vec<u8>, DpAuthorityError> {
        let mut salt = [0u8; STDPENC2_SALT_LEN];
        fill_os_random_bytes(&mut salt)?;
        if salt == [0u8; STDPENC2_SALT_LEN] {
            return Err(DpAuthorityError::Crypto(CryptoError::AllZeroSeed));
        }
        let mut nonce = [0u8; STDPENC2_NONCE_LEN];
        fill_os_random_bytes(&mut nonce)?;
        if nonce == [0u8; STDPENC2_NONCE_LEN] {
            return Err(DpAuthorityError::Crypto(CryptoError::AllZeroSeed));
        }
        Self::seal_with_salt_and_nonce(creds, context, plaintext, salt, nonce)
    }

    fn open(
        &self,
        creds: &DpAuthorityCredentialsV1,
        context: &PrivateBlobEnvelopeContextV1,
        envelope: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>, DpAuthorityError> {
        match envelope.get(..8) {
            Some(magic) if magic == PRIVATE_BLOB_MAGIC_V2 => {
                // Explicit V2 dispatch: ANY failure halts immediately; NEVER falls back to V1!
                Self::open_stdpenc2(creds, context, envelope)
            }
            Some(magic) if magic == PRIVATE_BLOB_MAGIC_V1 => {
                // Explicit read-only V1 legacy dispatch: disallowed whenever a V2 creation context
                // was bound in the signed journal reference (blocks V2 -> V1 downgrade).
                if context.creation.is_some() {
                    return Err(DpAuthorityError::Halted(
                        DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                            detail:
                                "unexpected legacy STDPENC1 envelope for STDPENC2 blob reference"
                                    .to_string(),
                        },
                    ));
                }
                let legacy_aad = context.legacy_v1_aad();
                creds.open_stdpenc1_legacy(&legacy_aad, envelope)
            }
            _ => Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "unknown or truncated encrypted private blob magic".to_string(),
                },
            )),
        }
    }

    fn capabilities(&self) -> AuthorityCipherCapabilitiesV1 {
        AuthorityCipherCapabilitiesV1 {
            provider_id: "swarmtorch.authority_cipher.a1.rustcrypto_aes256gcm_hkdf_sha384.v1",
            write_format_magic: *PRIVATE_BLOB_MAGIC_V2,
            format_version: STDPENC2_FORMAT_VERSION,
            suite_id: STDPENC2_SUITE_AES256GCM_HKDF_SHA384,
            aead_algorithm: "AES-256-GCM (aes-gcm 0.10.3)",
            kdf_algorithm: "RFC 5869 HKDF-SHA-384 (hkdf 0.12.4)",
            supports_legacy_v1_read: true,
            max_plaintext_bytes: MAX_PRIVATE_AUTHORITY_BLOB_BYTES,
            dependency_zeroization_note: STDPENC2_A1_DEPENDENCY_ZEROIZE_NOTE,
        }
    }
}

fn hmac_sha256_legacy(key: &[u8; 32], slices: &[&[u8]]) -> [u8; 32] {
    let mut ipad = Zeroizing::new([0x36u8; 64]);
    let mut opad = Zeroizing::new([0x5cu8; 64]);
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad.as_slice());
    for s in slices {
        inner.update(s);
    }
    let inner_digest = Zeroizing::new(<[u8; 32]>::from(inner.finalize()));

    let mut outer = Sha256::new();
    outer.update(opad.as_slice());
    outer.update(inner_digest.as_slice());
    outer.finalize().into()
}

#[inline]
fn ct_eq_32(a: &[u8], b: &[u8; 32]) -> bool {
    if a.len() != 32 {
        return false;
    }
    bool::from(a.ct_eq(b.as_slice()))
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

#[cfg(target_os = "macos")]
fn is_macos_system_root_symlink(path: &Path) -> bool {
    let expected_target = match path.to_str() {
        Some("/var") => "private/var",
        Some("/tmp") => "private/tmp",
        Some("/etc") => "private/etc",
        _ => return false,
    };
    fs::read_link(path).is_ok_and(|target| target == Path::new(expected_target))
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
        #[cfg(target_os = "macos")]
        if is_macos_system_root_symlink(&cur) {
            continue;
        }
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

/// Reference to a verified, authenticated encrypted blob stored in the private authority.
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
    /// Immutable creation context bound into `STDPENC2` envelopes (`AF-1`).
    /// `None` strictly for read-only legacy `STDPENC1` blob references.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creation_context: Option<PrivateBlobCreationContextV1>,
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

impl Drop for PrivateCohortBlobPayloadV1 {
    fn drop(&mut self) {
        self.cohort_record.run_id_bytes.zeroize();
        self.cohort_record.authorized_cohort_digest_sha256.zeroize();
        self.cohort_record.subsampling_rate_q_hex.zeroize();
        for peer in &mut self.cohort_record.sampled_peers {
            peer.0.zeroize();
        }
        self.cohort_record.sampled_peers.clear();
        self.cohort_record.sampled_cohort_digest_sha256.zeroize();
        self.cohort_record.sampling_seed_commitment_sha256.zeroize();
        self.cohort_signature_hex.zeroize();
        for peer in &mut self.authorized_peers_hex {
            peer.zeroize();
        }
        self.authorized_peers_hex.clear();
    }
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

impl Drop for PrivateUpdateBlobPayloadV1 {
    fn drop(&mut self) {
        self.sender.zeroize();
        self.gradients_bits.zeroize();
    }
}

impl PrivateUpdateBlobPayloadV1 {
    fn from_update(update: &GradientUpdate) -> Result<Self, DpAuthorityError> {
        let mut gradients_bits = Vec::with_capacity(update.gradients.len());
        for &g in &update.gradients {
            if !g.is_finite() {
                gradients_bits.zeroize();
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

    fn to_update(&self) -> Result<GradientUpdate, DpAuthorityError> {
        let mut gradients = Vec::with_capacity(self.gradients_bits.len());
        for &bits in &self.gradients_bits {
            let v = f32::from_bits(bits);
            if !v.is_finite() {
                // Volatile zeroization of partial sensitive gradient conversions (`DP-CRYPTO-02`).
                gradients.zeroize();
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

impl Drop for PrivateSanitizedBlobPayloadV1 {
    fn drop(&mut self) {
        self.attempt_id.zeroize();
        self.parent_model_digest_hex.zeroize();
        if let Some(ref mut opt) = self.parent_optimizer_digest_hex {
            opt.zeroize();
        }
        self.noisy_mean_update_bits.zeroize();
        self.proof_record.run_id_bytes.zeroize();
        self.proof_record.parent_digest_bytes.zeroize();
        self.proof_record.clipping_radius_tau_hex.zeroize();
        self.proof_record.noise_multiplier_hex.zeroize();
        self.proof_record.target_delta_hex.zeroize();
        self.proof_record.max_epsilon_hex.zeroize();
        self.proof_record.subsampling_rate_q_hex.zeroize();
        self.proof_record
            .fixed_sensitivity_denominator_hex
            .zeroize();
        self.proof_record.per_coordinate_noise_stddev_hex.zeroize();
        self.proof_record.sampled_cohort_digest_sha256.zeroize();
        self.proof_record.sanitized_output_digest_sha256.zeroize();
        self.proof_record.noise_seed_commitment_sha256.zeroize();
        self.proof_signature_hex.zeroize();
    }
}

impl PrivateSanitizedBlobPayloadV1 {
    /// Decode bit-exact `noisy_mean_update` coordinates, rejecting non-finite or `-0.0` bit patterns.
    pub fn decode_noisy_mean_update(&self) -> Result<Vec<f32>, DpAuthorityError> {
        let mut out = Vec::with_capacity(self.noisy_mean_update_bits.len());
        for &bits in &self.noisy_mean_update_bits {
            let v = f32::from_bits(bits);
            if !v.is_finite() || (v == 0.0 && v.is_sign_negative()) {
                out.zeroize();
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

impl Drop for PrivatePublicationPackageV1 {
    fn drop(&mut self) {
        self.attempt_id.zeroize();
        self.parent_model_digest_hex.zeroize();
        if let Some(ref mut opt) = self.parent_optimizer_digest_hex {
            opt.zeroize();
        }
        self.candidate_model_parameter_bits.zeroize();
        if let Some(ref mut opt_json) = self.candidate_optimizer_snapshot_json {
            opt_json.zeroize();
        }
        if let Some(ref mut fit) = self.fitness_score_bits {
            fit.zeroize();
        }
        self.checkpoint_digest_hex.zeroize();
        self.package_digest_hex.zeroize();
    }
}

impl PrivatePublicationPackageV1 {
    /// Decode bit-exact `candidate_model` parameters, rejecting any non-finite IEEE-754 bit pattern.
    pub fn decode_candidate_model_parameters(&self) -> Result<Vec<f32>, DpAuthorityError> {
        let mut out = Vec::with_capacity(self.candidate_model_parameter_bits.len());
        for &bits in &self.candidate_model_parameter_bits {
            let v = f32::from_bits(bits);
            if !v.is_finite() {
                out.zeroize();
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
    /// Optional authority-frozen minimum cutoff policy enforced for this round (`T1-C02`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorized_min_cutoff: Option<DpAuthorizedCutoffPolicyV1>,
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
///
/// Public only so the crash tests can run the shipped code. A hook can only make an operation fail.
#[doc(hidden)]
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
    /// Fail during legacy `STDPENC1 -> STDPENC2` blob migration AFTER writing new V2 blobs on disk
    /// and BEFORE committing the replacement journal transition (`AF-1`).
    FailBeforeMigrationJournalCommit,
    /// Fail during legacy `STDPENC1 -> STDPENC2` blob migration AFTER committing the replacement
    /// journal transition and BEFORE unlinking old `STDPENC1` blobs (`AF-1`).
    FailAfterMigrationJournalBeforeV1Unlink,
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

    /// Encrypt, write, sync, re-read, and verify a private blob BEFORE referencing it in the journal.
    fn put_verified_private_blob(
        &mut self,
        context: &PrivateBlobEnvelopeContextV1,
        plaintext: &[u8],
        creds: &DpAuthorityCredentialsV1,
        cipher: &dyn AuthorityCipherProviderV1,
    ) -> Result<EncryptedBlobRefV1, DpAuthorityError>;

    /// Load, authenticate, decrypt, and SHA-256-verify a referenced private blob.
    fn get_verified_private_blob(
        &self,
        blob_ref: &EncryptedBlobRefV1,
        context: &PrivateBlobEnvelopeContextV1,
        creds: &DpAuthorityCredentialsV1,
        cipher: &dyn AuthorityCipherProviderV1,
    ) -> Result<Zeroizing<Vec<u8>>, DpAuthorityError>;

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
        context: &PrivateBlobEnvelopeContextV1,
        plaintext: &[u8],
        creds: &DpAuthorityCredentialsV1,
        cipher: &dyn AuthorityCipherProviderV1,
    ) -> Result<EncryptedBlobRefV1, DpAuthorityError> {
        let caps = cipher.capabilities();
        let max_len = MAX_PRIVATE_AUTHORITY_BLOB_BYTES.min(caps.max_plaintext_bytes);
        if (plaintext.len() as u64) > max_len {
            return Err(DpAuthorityError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "private authority blob exceeds bounded size limit",
            )));
        }
        let creation =
            context
                .creation
                .clone()
                .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                    expected: "immutable STDPENC2 creation context".to_string(),
                    actual: "None".to_string(),
                })?;
        let plaintext_sha = sha256_slices(&[plaintext]);
        let encrypted = cipher.seal(creds, context, plaintext)?;
        if !encrypted.starts_with(PRIVATE_BLOB_MAGIC_V2) {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: "cipher provider refused to emit STDPENC2 format for new private blob"
                        .to_string(),
                },
            ));
        }
        let ciphertext_sha = sha256_slices(&[&encrypted]);
        let blob_id_hex = hex_lower(&ciphertext_sha);
        let blob_path = self.blobs_dir.join(format!("{blob_id_hex}.enc"));

        write_bytes_atomic_no_symlink(&blob_path, &encrypted)?;
        enforce_private_file_mode(&blob_path)?;

        // Mandatory write-then-verify before any journal commit references this blob (Amendment D §3).
        // `decrypted` is wrapped in `Zeroizing<Vec<u8>>` so the post-write verification copy is
        // zeroized on both success and error paths (`DP-CRYPTO-02`).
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
        let decrypted = cipher.open(creds, context, &read_back)?;
        if sha256_slices(&[decrypted.as_slice()]) != plaintext_sha {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!(
                        "on-disk encrypted blob {blob_id_hex} failed post-write plaintext verify"
                    ),
                },
            ));
        }

        Ok(EncryptedBlobRefV1 {
            kind: context.blob_kind.clone(),
            blob_id_hex,
            plaintext_sha256_hex: hex_lower(&plaintext_sha),
            ciphertext_sha256_hex: hex_lower(&ciphertext_sha),
            plaintext_bytes: plaintext.len() as u64,
            ciphertext_bytes: encrypted.len() as u64,
            creation_context: Some(creation),
        })
    }

    fn get_verified_private_blob(
        &self,
        blob_ref: &EncryptedBlobRefV1,
        context: &PrivateBlobEnvelopeContextV1,
        creds: &DpAuthorityCredentialsV1,
        cipher: &dyn AuthorityCipherProviderV1,
    ) -> Result<Zeroizing<Vec<u8>>, DpAuthorityError> {
        if blob_ref.kind != context.blob_kind {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!(
                        "blob {} kind '{}' disagrees with expected slot kind '{}'",
                        blob_ref.blob_id_hex, blob_ref.kind, context.blob_kind
                    ),
                },
            ));
        }
        if blob_ref.creation_context != context.creation {
            return Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob {
                    detail: format!(
                        "blob {} creation_context disagrees with expected envelope context",
                        blob_ref.blob_id_hex
                    ),
                },
            ));
        }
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
        let plaintext = cipher.open(creds, context, &encrypted)?;
        if (plaintext.len() as u64) != blob_ref.plaintext_bytes
            || sha256_slices(&[plaintext.as_slice()]) != expected_plain_sha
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

impl Drop for ResumedAttemptV1 {
    fn drop(&mut self) {
        self.attempt_id.zeroize();
        self.parent_model_digest_hex.zeroize();
        if let Some(ref mut opt) = self.parent_optimizer_digest_hex {
            opt.zeroize();
        }
        for upd in self.admitted_updates.values_mut() {
            upd.sender.zeroize();
            upd.gradients.zeroize();
        }
        self.admitted_updates.clear();
        for digest in self.admitted_payload_digests.values_mut() {
            digest.zeroize();
        }
        self.admitted_payload_digests.clear();
    }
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
    cipher_provider: Box<dyn AuthorityCipherProviderV1 + Send + Sync>,
    ownership: CoordinatorOwnershipGenerationV1,
    tip: Option<DpAuthorityJournalRecordV1>,
    authorized_round_cutoff_policies: BTreeMap<u64, DpAuthorizedCutoffPolicyV1>,
    fault_hook: Option<DpAuthorityFaultHookV1>,
}

impl<A: DpAttemptAuthorityStoreV1, S: DpSpendAnchorStoreV1> DpAttemptControllerV1<A, S> {
    /// Construct a controller bound to `authority_store`, `spend_anchor`, `creds`, and `ownership`,
    /// using the default qualified `A1` [`DefaultAuthorityCipherProviderV1`] (`STDPENC2`).
    pub fn new(
        authority_store: A,
        spend_anchor: S,
        creds: DpAuthorityCredentialsV1,
        ownership: CoordinatorOwnershipGenerationV1,
    ) -> Self {
        Self::new_with_cipher_provider(
            authority_store,
            spend_anchor,
            creds,
            ownership,
            Box::new(DefaultAuthorityCipherProviderV1),
        )
    }

    /// Construct a controller with an explicit host-owned [`AuthorityCipherProviderV1`] (`AF-1`).
    pub fn new_with_cipher_provider(
        authority_store: A,
        spend_anchor: S,
        creds: DpAuthorityCredentialsV1,
        ownership: CoordinatorOwnershipGenerationV1,
        cipher_provider: Box<dyn AuthorityCipherProviderV1 + Send + Sync>,
    ) -> Self {
        Self {
            authority_store,
            spend_anchor,
            creds,
            cipher_provider,
            ownership,
            tip: None,
            authorized_round_cutoff_policies: BTreeMap::new(),
            fault_hook: None,
        }
    }

    /// Advertised cipher capabilities of the active [`AuthorityCipherProviderV1`].
    pub fn cipher_capabilities(&self) -> AuthorityCipherCapabilitiesV1 {
        self.cipher_provider.capabilities()
    }

    /// Freeze an authority-origin minimum collection cutoff policy for `round_id` (`T1-C02`).
    ///
    /// Once authorized for `round_id`, any subsequent [`Self::begin_attempt`] for `round_id` MUST
    /// match `policy.clock_epoch_id` and satisfy `collection_cutoff.deadline_unix_secs >= policy.min_deadline_unix_secs`.
    pub fn authorize_round_cutoff_policy(
        &mut self,
        round_id: u64,
        policy: DpAuthorizedCutoffPolicyV1,
    ) -> Result<(), DpAuthorityError> {
        if let Some(&existing) = self.authorized_round_cutoff_policies.get(&round_id) {
            if existing != policy {
                return Err(DpAuthorityError::InvalidStateTransition {
                    expected: format!("immutable round {round_id} cutoff policy {existing:?}"),
                    actual: format!("{policy:?}"),
                });
            }
        }
        self.authorized_round_cutoff_policies
            .insert(round_id, policy);
        Ok(())
    }

    /// Install a one-shot deterministic fault hook for crash-recovery testing.
    #[doc(hidden)]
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

    fn blob_context(
        privacy_domain_id_hex: &str,
        run_id: RunId,
        round_id: u64,
        attempt_id: &str,
        blob_kind: &str,
        sender_hex: Option<String>,
        creation: Option<PrivateBlobCreationContextV1>,
    ) -> PrivateBlobEnvelopeContextV1 {
        PrivateBlobEnvelopeContextV1 {
            privacy_domain_id_hex: privacy_domain_id_hex.to_string(),
            run_id,
            round_id,
            attempt_id: attempt_id.to_string(),
            blob_kind: blob_kind.to_string(),
            sender_hex,
            creation,
        }
    }

    fn verify_blob_creation_context_in_journal(
        records: &[DpAuthorityJournalRecordV1],
        tip: &DpAuthorityJournalRecordV1,
        attempt_id: &str,
        expected_kind: &str,
        blob_ref: &EncryptedBlobRefV1,
        sender_hex: Option<&str>,
    ) -> Result<(), DpAuthorityHaltReasonV1> {
        if blob_ref.kind != expected_kind {
            return Err(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: format!(
                    "blob {} kind '{}' disagrees with expected journal slot '{}'",
                    blob_ref.blob_id_hex, blob_ref.kind, expected_kind
                ),
            });
        }
        let Some(ref creation) = blob_ref.creation_context else {
            // Read-only legacy STDPENC1 reference has no creation_context.
            return Ok(());
        };
        let idx = usize::try_from(creation.creation_record_index).map_err(|_| {
            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "STDPENC2 creation_record_index exceeds addressable journal length"
                    .to_string(),
            }
        })?;
        let Some(created_rec) = records.get(idx) else {
            return Err(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: format!(
                    "STDPENC2 creation_record_index {} out of verified journal bounds (len={})",
                    creation.creation_record_index,
                    records.len()
                ),
            });
        };
        if created_rec.record_index != creation.creation_record_index
            || created_rec.prev_record_digest_hex != creation.prev_record_digest_hex
            || created_rec.run_id != tip.run_id
            || created_rec.round_id != tip.round_id
            || created_rec.attempt_id.as_deref() != Some(attempt_id)
        {
            return Err(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: format!(
                    "STDPENC2 creation context for {} disagrees with verified journal record {}",
                    blob_ref.blob_id_hex, creation.creation_record_index
                ),
            });
        }
        let ref_present_in_created_rec = match expected_kind {
            "cohort" => created_rec.cohort_blob_ref.as_ref() == Some(blob_ref),
            "update" => sender_hex
                .and_then(|s| created_rec.admitted_update_refs.get(s))
                .is_some_and(|r| &r.blob_ref == blob_ref),
            "sanitized" => created_rec.sanitized_blob_ref.as_ref() == Some(blob_ref),
            "publication" => created_rec.publication_blob_ref.as_ref() == Some(blob_ref),
            _ => false,
        };
        if !ref_present_in_created_rec {
            return Err(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: format!(
                    "STDPENC2 blob {} not anchored at declared creation_record_index {}",
                    blob_ref.blob_id_hex, creation.creation_record_index
                ),
            });
        }
        Ok(())
    }

    /// Remove any superseded legacy `STDPENC1` blob files referenced in earlier journal records
    /// that are no longer referenced by `active_tip` (`AF-1`, closes post-migration crash orphans).
    fn cleanup_superseded_legacy_v1_blobs(
        &mut self,
        records: &[DpAuthorityJournalRecordV1],
        active_tip: &DpAuthorityJournalRecordV1,
    ) {
        let mut active_ids: BTreeSet<&str> = BTreeSet::new();
        let retain_active_refs = !matches!(
            active_tip.state,
            DpAttemptStateV1::Committed | DpAttemptStateV1::SpentAbandoned
        );
        if retain_active_refs {
            if let Some(ref r) = active_tip.cohort_blob_ref {
                active_ids.insert(r.blob_id_hex.as_str());
            }
            for rec in active_tip.admitted_update_refs.values() {
                active_ids.insert(rec.blob_ref.blob_id_hex.as_str());
            }
            if let Some(ref r) = active_tip.sanitized_blob_ref {
                active_ids.insert(r.blob_id_hex.as_str());
            }
            if let Some(ref r) = active_tip.publication_blob_ref {
                active_ids.insert(r.blob_id_hex.as_str());
            }
        }
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for rec in records {
            let mut candidates: Vec<&EncryptedBlobRefV1> = Vec::new();
            if let Some(ref r) = rec.cohort_blob_ref {
                candidates.push(r);
            }
            for u in rec.admitted_update_refs.values() {
                candidates.push(&u.blob_ref);
            }
            if let Some(ref r) = rec.sanitized_blob_ref {
                candidates.push(r);
            }
            if let Some(ref r) = rec.publication_blob_ref {
                candidates.push(r);
            }
            for r in candidates {
                if r.creation_context.is_none()
                    && !active_ids.contains(r.blob_id_hex.as_str())
                    && seen.insert(r.blob_id_hex.clone())
                {
                    let _ = self.authority_store.remove_private_blob(r);
                }
            }
        }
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
    /// from the independent private spend anchor into `run_dir/dp/ledger.ndjson` (`[C3]`, `[H3]`, `REV-01`).
    ///
    /// Because [`DpDebitAuthorizationV1`] contains only sanitized accounting metadata (never private
    /// cohort membership, raw updates, or participant counts), projecting prior domain spends keeps
    /// every lineage bundle's `dp/ledger.ndjson` contiguous (`1..=T`) and bit-exact under `AddUpper_v`.
    fn project_domain_ledger_v2_durable(
        &self,
        public_bundle: LockedPublicBundle<'_>,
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
        let target_override = Some((
            target_auth.attempt_id.as_str(),
            target_abandoned_override.unwrap_or(target_auth.abandoned_attempt),
            allow_existing_non_abandoned_self,
        ));
        project_ordered_domain_authorizations_v2_with_cap(
            public_bundle.cap,
            public_bundle.bundle.run_dir(),
            &ordered,
            target_override,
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
            authorized_min_cutoff: None,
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
        public_bundle: Option<LockedPublicBundle<'_>>,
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
            if let Some(target) = public_bundle {
                self.project_domain_ledger_v2_durable(
                    target,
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
    ///
    /// `public_run_dir` is locked (`FailFast`) before any private record changes and stays locked
    /// until recovery ends, so the bundle that is checked is the bundle that is updated. If the
    /// lock is taken, this returns `WouldBlock` in every state, with no effect, and can be retried.
    /// A bundle of another run is refused, also with no effect.
    ///
    /// A process that has this bundle open in a [`DataOpsSession`](crate::artifacts::DataOpsSession)
    /// or [`RunArtifactSink`] already holds that lock and must call
    /// [`Self::recover_and_reconcile_with_sink`] instead.
    pub fn recover_and_reconcile(
        &mut self,
        expected_authorized_peers: &[PeerId],
        public_run_dir: Option<&Path>,
        trust_policy: &TrustPolicy,
        ts_unix_ns: u64,
    ) -> Result<DpRecoveryOutcomeV1, DpAuthorityError> {
        let Some(run_dir) = public_run_dir else {
            return self.recover_and_reconcile_inner(
                expected_authorized_peers,
                None,
                trust_policy,
                ts_unix_ns,
            );
        };
        let lock =
            RunArtifactBundle::open(run_dir)?.acquire_lock(LockAcquisitionPolicy::FailFast)?;
        let cap = lock.write_cap(run_dir)?;
        // Read the run id again now that nobody else can change the folder.
        let bundle = RunArtifactBundle::open(run_dir)?;
        self.recover_and_reconcile_inner(
            expected_authorized_peers,
            Some(LockedPublicBundle {
                bundle: &bundle,
                cap: &cap,
            }),
            trust_policy,
            ts_unix_ns,
        )
    }

    /// [`Self::recover_and_reconcile`] for a process that already has the bundle open: uses the
    /// lock `public_sink` owns (`REV-01`, `REV-16`). The sink accepts no other write until recovery
    /// ends. A sealed sink returns `PermissionDenied` before any private record changes.
    pub fn recover_and_reconcile_with_sink(
        &mut self,
        expected_authorized_peers: &[PeerId],
        public_sink: Option<&RunArtifactSink>,
        trust_policy: &TrustPolicy,
        ts_unix_ns: u64,
    ) -> Result<DpRecoveryOutcomeV1, DpAuthorityError> {
        let Some(sink) = public_sink else {
            return self.recover_and_reconcile_inner(
                expected_authorized_peers,
                None,
                trust_policy,
                ts_unix_ns,
            );
        };
        sink.with_write_cap(|bundle, cap| {
            self.recover_and_reconcile_inner(
                expected_authorized_peers,
                Some(LockedPublicBundle { bundle, cap }),
                trust_policy,
                ts_unix_ns,
            )
        })
    }

    fn recover_and_reconcile_inner(
        &mut self,
        expected_authorized_peers: &[PeerId],
        public_bundle: Option<LockedPublicBundle<'_>>,
        trust_policy: &TrustPolicy,
        ts_unix_ns: u64,
    ) -> Result<DpRecoveryOutcomeV1, DpAuthorityError> {
        let mut records = match self.authority_store.load_journal_records() {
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

        // Spend of this run must never be written into another run's ledger.
        if let Some(public) = public_bundle {
            let found = public.bundle.run_id();
            if found != frozen_run_id {
                return Err(DpAuthorityError::InvalidStateTransition {
                    expected: format!("public bundle of run {frozen_run_id}"),
                    actual: format!("public bundle of run {found}"),
                });
            }
        }

        // Rehydrate authority-frozen per-round minimum cutoff policies from the verified journal
        // chain (`T1-C02`), rejecting any conflicting policies for the same round so post-crash
        // retries can NEVER shorten an already-authorized round cutoff.
        let mut recovered_cutoff_policies: BTreeMap<u64, DpAuthorizedCutoffPolicyV1> =
            BTreeMap::new();
        for rec in &records {
            if let Some(policy) = rec.authorized_min_cutoff {
                if let Some(&existing) = recovered_cutoff_policies.get(&rec.round_id) {
                    if existing != policy {
                        return Ok(DpRecoveryOutcomeV1::Halted(
                            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                detail: format!(
                                    "conflicting authorized_min_cutoff policies in journal for round {}",
                                    rec.round_id
                                ),
                            },
                        ));
                    }
                } else {
                    recovered_cutoff_policies.insert(rec.round_id, policy);
                }
            }
        }
        for (round_id, policy) in recovered_cutoff_policies {
            if let Some(&existing) = self.authorized_round_cutoff_policies.get(&round_id) {
                if existing != policy {
                    return Ok(DpRecoveryOutcomeV1::Halted(
                        DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                            detail: format!(
                                "caller cutoff policy for round {round_id} conflicts with verified journal policy"
                            ),
                        },
                    ));
                }
            } else {
                self.authorized_round_cutoff_policies
                    .insert(round_id, policy);
            }
        }

        let mut tip = records.last().expect("checked non-empty").clone();

        // Check multi-host ownership generation & split-brain fencing (`Amendment D` Case 11, `[M3]`).
        check_ownership_fencing(tip.ownership, self.ownership)?;

        // Sweep any superseded legacy STDPENC1 blobs left orphaned if a previous migration crashed
        // after durable journal commit and before post-commit V1 unlink (`AF-1`).
        self.cleanup_superseded_legacy_v1_blobs(&records, &tip);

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
                    records.push(reconciled.clone());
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
                        records.push(reconciled.clone());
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
                if let Some(target) = public_bundle {
                    self.project_domain_ledger_v2_durable(target, &auth, Some(true), false)?;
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
                        public_bundle,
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
                    self.transition_to_spent_abandoned(&tip, &auth, public_bundle, ts_unix_ns)?;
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
                if let Some(min_policy) = tip.authorized_min_cutoff {
                    if cutoff.clock_epoch_id != min_policy.clock_epoch_id
                        || cutoff.deadline_unix_secs < min_policy.min_deadline_unix_secs
                    {
                        let reason = self.record_halt(
                            &tip,
                            DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                                detail: "AttemptSampled collection_cutoff violates authorized_min_cutoff"
                                    .to_string(),
                            },
                            ts_unix_ns,
                        )?;
                        return Ok(DpRecoveryOutcomeV1::Halted(reason));
                    }
                }
                if let Err(reason) = Self::verify_blob_creation_context_in_journal(
                    &records,
                    &tip,
                    &attempt_id,
                    "cohort",
                    cohort_ref,
                    None,
                ) {
                    let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                }
                let cohort_ctx = Self::blob_context(
                    &frozen_domain_hex,
                    frozen_run_id,
                    tip.round_id,
                    &attempt_id,
                    "cohort",
                    None,
                    cohort_ref.creation_context.clone(),
                );
                let cohort_bytes = match self.authority_store.get_verified_private_blob(
                    cohort_ref,
                    &cohort_ctx,
                    &self.creds,
                    self.cipher_provider.as_ref(),
                ) {
                    Ok(b) => b,
                    Err(DpAuthorityError::Halted(reason)) => {
                        let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    Err(e) => return Err(e),
                };
                let cohort_payload: PrivateCohortBlobPayloadV1 =
                    match parse_json_slice(cohort_bytes.as_slice()) {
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

                struct ZeroizeAdmittedUpdatesGuard(BTreeMap<PeerId, GradientUpdate>);
                impl Drop for ZeroizeAdmittedUpdatesGuard {
                    fn drop(&mut self) {
                        for upd in self.0.values_mut() {
                            upd.sender.zeroize();
                            upd.gradients.zeroize();
                        }
                    }
                }
                let mut admitted_updates_guard = ZeroizeAdmittedUpdatesGuard(BTreeMap::new());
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
                    if let Err(reason) = Self::verify_blob_creation_context_in_journal(
                        &records,
                        &tip,
                        &attempt_id,
                        "update",
                        &receipt.blob_ref,
                        Some(peer_hex.as_str()),
                    ) {
                        let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    let upd_ctx = Self::blob_context(
                        &frozen_domain_hex,
                        frozen_run_id,
                        tip.round_id,
                        &attempt_id,
                        "update",
                        Some(peer_hex.clone()),
                        receipt.blob_ref.creation_context.clone(),
                    );
                    let upd_bytes = match self.authority_store.get_verified_private_blob(
                        &receipt.blob_ref,
                        &upd_ctx,
                        &self.creds,
                        self.cipher_provider.as_ref(),
                    ) {
                        Ok(b) => b,
                        Err(DpAuthorityError::Halted(reason)) => {
                            let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                        Err(e) => return Err(e),
                    };
                    let upd_payload: PrivateUpdateBlobPayloadV1 =
                        match parse_json_slice(upd_bytes.as_slice()) {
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
                    let mut grad_update = match upd_payload.to_update() {
                        Ok(u) => u,
                        Err(DpAuthorityError::Halted(reason)) => {
                            let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                            return Ok(DpRecoveryOutcomeV1::Halted(r));
                        }
                        Err(e) => return Err(e),
                    };
                    if grad_update.sender != peer_bytes || grad_update.round_id != tip.round_id {
                        grad_update.sender.zeroize();
                        grad_update.gradients.zeroize();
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
                    admitted_updates_guard.0.insert(peer, grad_update);
                    admitted_payload_digests.insert(peer, canonical_digest);
                }
                let admitted_updates = core::mem::take(&mut admitted_updates_guard.0);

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
                        public_bundle,
                        false,
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                }
                let attempt_id = auth.attempt_id.clone();
                let mut ab_auth = auth.clone();
                ab_auth.abandoned_attempt = true;
                self.transition_to_spent_abandoned(&tip, &auth, public_bundle, ts_unix_ns)?;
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
                if let Err(reason) = Self::verify_blob_creation_context_in_journal(
                    &records,
                    &tip,
                    &attempt_id,
                    "sanitized",
                    san_ref,
                    None,
                ) {
                    let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                }
                let san_ctx = Self::blob_context(
                    &frozen_domain_hex,
                    frozen_run_id,
                    tip.round_id,
                    &attempt_id,
                    "sanitized",
                    None,
                    san_ref.creation_context.clone(),
                );
                let bytes = match self.authority_store.get_verified_private_blob(
                    san_ref,
                    &san_ctx,
                    &self.creds,
                    self.cipher_provider.as_ref(),
                ) {
                    Ok(b) => b,
                    Err(DpAuthorityError::Halted(reason)) => {
                        let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    Err(e) => return Err(e),
                };
                let payload: PrivateSanitizedBlobPayloadV1 =
                    match parse_json_slice(bytes.as_slice()) {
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
                        public_bundle,
                        false,
                        ts_unix_ns,
                    )?;
                    return Ok(DpRecoveryOutcomeV1::Halted(reason));
                }

                Ok(DpRecoveryOutcomeV1::ResumePostProcessing(
                    SanitizedAttemptRecoveryV1 {
                        attempt_id,
                        round_id: tip.round_id,
                        parent_model_digest_hex: payload.parent_model_digest_hex.clone(),
                        parent_optimizer_digest_hex: payload.parent_optimizer_digest_hex.clone(),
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
                if let Err(reason) = Self::verify_blob_creation_context_in_journal(
                    &records,
                    &tip,
                    &attempt_id,
                    "publication",
                    pub_ref,
                    None,
                ) {
                    let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                    return Ok(DpRecoveryOutcomeV1::Halted(r));
                }
                let pub_ctx = Self::blob_context(
                    &frozen_domain_hex,
                    frozen_run_id,
                    tip.round_id,
                    &attempt_id,
                    "publication",
                    None,
                    pub_ref.creation_context.clone(),
                );
                let bytes = match self.authority_store.get_verified_private_blob(
                    pub_ref,
                    &pub_ctx,
                    &self.creds,
                    self.cipher_provider.as_ref(),
                ) {
                    Ok(b) => b,
                    Err(DpAuthorityError::Halted(reason)) => {
                        let r = self.record_halt(&tip, reason, ts_unix_ns)?;
                        return Ok(DpRecoveryOutcomeV1::Halted(r));
                    }
                    Err(e) => return Err(e),
                };
                let package: PrivatePublicationPackageV1 = match parse_json_slice(bytes.as_slice())
                {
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
                if let Some(run_dir) = public_bundle.map(|b| b.bundle.run_dir()) {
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
                        public_bundle,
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
        public_bundle: Option<LockedPublicBundle<'_>>,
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
        if let Some(target) = public_bundle {
            self.project_domain_ledger_v2_durable(target, &abandoned_auth, Some(true), false)?;
        }
        // Clean up transient private cohort/update blobs for abandoned attempt + any orphaned V1 blobs.
        if let Some(ref c_ref) = tip.cohort_blob_ref {
            let _ = self.authority_store.remove_private_blob(c_ref);
        }
        for rec in tip.admitted_update_refs.values() {
            let _ = self.authority_store.remove_private_blob(&rec.blob_ref);
        }
        if let Ok(all_records) = self.authority_store.load_journal_records() {
            self.cleanup_superseded_legacy_v1_blobs(&all_records, &next);
        }
        Ok(next)
    }

    /// Every spend in the public ledger must also be in the private anchor.
    ///
    /// Rows from elsewhere (a migrated legacy ledger, or rounds run without this authority) cannot
    /// be continued: the new spend would not follow them, so it could be paid for but never
    /// published. Checked before any budget is reserved or spent.
    fn check_public_spend_is_ours(
        &self,
        tip: &DpAuthorityJournalRecordV1,
        run_dir: &Path,
    ) -> Result<(), DpAuthorityError> {
        let public = read_validated_dp_ledger_v2(run_dir)?;
        if public.entries_v1_view.is_empty() {
            return Ok(());
        }
        let anchor = self
            .spend_anchor
            .load_anchor(&tip.privacy_domain_id_hex, self.creds.public_key_bytes())?;
        let known = |attempt_id: &str| {
            let anchor = anchor.as_ref();
            anchor.is_some_and(|a| a.committed_attempts.contains_key(attempt_id))
        };
        // A legacy v1 ledger has no v2 rows, so no row of it can be known.
        if !public.entries_v2.is_empty() && public.entries_v2.iter().all(|e| known(&e.attempt_id)) {
            return Ok(());
        }
        Err(DpAuthorityError::InvalidStateTransition {
            expected: "a public DP ledger written by this private authority".to_string(),
            actual: "dp/ledger.ndjson has spends that the private spend anchor does not know"
                .to_string(),
        })
    }

    /// Begin a new certified DP attempt (`Configured`/`Committed`/`SpentAbandoned` -> `AttemptSampled`).
    ///
    /// Enforces:
    /// - A public ledger without spends unknown to the private anchor, if `public_run_dir` is given,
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
        if round_id == 0 {
            return Err(DpAuthorityError::InvalidStateTransition {
                expected: "round_id >= 1".to_string(),
                actual: "0".to_string(),
            });
        }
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
        let authorized_min_cutoff = self
            .authorized_round_cutoff_policies
            .get(&round_id)
            .copied();
        if let Some(min_policy) = authorized_min_cutoff {
            if collection_cutoff.clock_epoch_id != min_policy.clock_epoch_id {
                return Err(DpAuthorityError::ClockEpochMismatch {
                    expected: min_policy.clock_epoch_id,
                    got: collection_cutoff.clock_epoch_id,
                });
            }
            if collection_cutoff.deadline_unix_secs < min_policy.min_deadline_unix_secs {
                return Err(DpAuthorityError::CollectionCutoffBeforeAuthorizedMinimum {
                    clock_epoch_id: min_policy.clock_epoch_id,
                    min_deadline_unix_secs: min_policy.min_deadline_unix_secs,
                    requested_deadline_unix_secs: collection_cutoff.deadline_unix_secs,
                });
            }
        }
        if let Some(run_dir) = public_run_dir {
            self.check_public_spend_is_ours(&tip, run_dir)?;
        }
        let attempt_id = hex_lower(&os_random_32_nonzero()?);

        // Domain-wide atomic reservation OR immediate permanent charge depending on frozen profile!
        // Note: public `dp/ledger.ndjson` is an immutable append-only projection and is updated
        // only once the attempt reaches an immutable terminal outcome (`SpentAbandoned` or
        // publication commit), preventing premature external timing disclosure and ensuring
        // `abandoned_attempt` never conflicts on crash recovery (`Amendment D` §3).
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

                let next_record_index = tip.record_index.checked_add(1).ok_or(
                    DpAuthorityError::Io(io::Error::other("journal index overflow")),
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
                    let plain = Zeroizing::new(
                        serde_json::to_vec(&blob_payload).map_err(io::Error::other)?,
                    );
                    let ctx = Self::blob_context(
                        &tip.privacy_domain_id_hex,
                        tip.run_id,
                        round_id,
                        &attempt_id,
                        "cohort",
                        None,
                        Some(PrivateBlobCreationContextV1 {
                            prev_record_digest_hex: tip.record_digest_hex.clone(),
                            creation_record_index: next_record_index,
                            key_epoch: STDPENC2_DEFAULT_KEY_EPOCH,
                        }),
                    );
                    Some(self.authority_store.put_verified_private_blob(
                        &ctx,
                        plain.as_slice(),
                        &self.creds,
                        self.cipher_provider.as_ref(),
                    )?)
                } else {
                    None
                };

                let mut next = tip.clone();
                next.record_index = next_record_index;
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
                next.authorized_min_cutoff = authorized_min_cutoff;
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

        let next_record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        let payload = PrivateUpdateBlobPayloadV1::from_update(update)?;
        let plain = Zeroizing::new(serde_json::to_vec(&payload).map_err(io::Error::other)?);
        let ctx = Self::blob_context(
            &tip.privacy_domain_id_hex,
            tip.run_id,
            tip.round_id,
            attempt_id,
            "update",
            Some(sender_hex.clone()),
            Some(PrivateBlobCreationContextV1 {
                prev_record_digest_hex: tip.record_digest_hex.clone(),
                creation_record_index: next_record_index,
                key_epoch: STDPENC2_DEFAULT_KEY_EPOCH,
            }),
        );
        let blob_ref = self.authority_store.put_verified_private_blob(
            &ctx,
            plain.as_slice(),
            &self.creds,
            self.cipher_provider.as_ref(),
        )?;
        let mut next = tip.clone();
        next.record_index = next_record_index;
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

    /// Freeze collected inputs and transition `AttemptSampled -> DebitDurable`, enforcing the
    /// persisted public collection cutoff (`T1-C02`) and committing permanent spend in the
    /// independent spend anchor (or verifying existing spend for `ChargeAtSampling*`, NEVER
    /// double-charging!).
    pub fn claim_evaluation_debit(
        &mut self,
        attempt_id: &str,
        clock: DpCollectionClockReadingV1,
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

        // Enforce persisted public collection cutoff & authority-frozen minimum STRICTLY BEFORE
        // committing any permanent privacy spend or executing the DP mechanism (`T1-C02`).
        let cutoff = tip.collection_cutoff.ok_or_else(|| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "AttemptSampled missing persisted collection_cutoff".to_string(),
            })
        })?;
        if let Some(min_policy) = tip.authorized_min_cutoff {
            if cutoff.clock_epoch_id != min_policy.clock_epoch_id
                || cutoff.deadline_unix_secs < min_policy.min_deadline_unix_secs
            {
                return Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                        detail: "AttemptSampled collection_cutoff violates authorized_min_cutoff"
                            .to_string(),
                    },
                ));
            }
        }
        if let Some(&policy) = self.authorized_round_cutoff_policies.get(&tip.round_id) {
            if cutoff.clock_epoch_id != policy.clock_epoch_id {
                return Err(DpAuthorityError::ClockEpochMismatch {
                    expected: policy.clock_epoch_id,
                    got: cutoff.clock_epoch_id,
                });
            }
            if cutoff.deadline_unix_secs < policy.min_deadline_unix_secs {
                return Err(DpAuthorityError::CollectionCutoffBeforeAuthorizedMinimum {
                    clock_epoch_id: policy.clock_epoch_id,
                    min_deadline_unix_secs: policy.min_deadline_unix_secs,
                    requested_deadline_unix_secs: cutoff.deadline_unix_secs,
                });
            }
        }
        if !cutoff.is_reached(clock.clock_epoch_id, clock.now_unix_secs)? {
            return Err(DpAuthorityError::CollectionCutoffNotReached {
                clock_epoch_id: clock.clock_epoch_id,
                now_unix_secs: clock.now_unix_secs,
                deadline_unix_secs: cutoff.deadline_unix_secs,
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
        let next_record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        let plain = Zeroizing::new(serde_json::to_vec(&blob_payload).map_err(io::Error::other)?);
        let ctx = Self::blob_context(
            &tip.privacy_domain_id_hex,
            tip.run_id,
            tip.round_id,
            attempt_id,
            "sanitized",
            None,
            Some(PrivateBlobCreationContextV1 {
                prev_record_digest_hex: tip.record_digest_hex.clone(),
                creation_record_index: next_record_index,
                key_epoch: STDPENC2_DEFAULT_KEY_EPOCH,
            }),
        );
        let sanitized_blob_ref = self.authority_store.put_verified_private_blob(
            &ctx,
            plain.as_slice(),
            &self.creds,
            self.cipher_provider.as_ref(),
        )?;

        let mut next = tip.clone();
        next.record_index = next_record_index;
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
        let next_record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        let plain = Zeroizing::new(serde_json::to_vec(package).map_err(io::Error::other)?);
        let ctx = Self::blob_context(
            &tip.privacy_domain_id_hex,
            tip.run_id,
            tip.round_id,
            &package.attempt_id,
            "publication",
            None,
            Some(PrivateBlobCreationContextV1 {
                prev_record_digest_hex: tip.record_digest_hex.clone(),
                creation_record_index: next_record_index,
                key_epoch: STDPENC2_DEFAULT_KEY_EPOCH,
            }),
        );
        let pub_blob_ref = self.authority_store.put_verified_private_blob(
            &ctx,
            plain.as_slice(),
            &self.creds,
            self.cipher_provider.as_ref(),
        )?;
        let pub_id = DpPublicationIdentityV1 {
            model_generation: package.next_model_generation,
            round_id: package.round_id,
            checkpoint_digest_hex: package.checkpoint_digest_hex.clone(),
            manifest_sha256: None,
            package_digest_hex: package.package_digest_hex.clone(),
        };

        let mut next = tip.clone();
        next.record_index = next_record_index;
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
        // Bounded retention: purge transient raw client update blobs & cohort + any orphaned V1 blobs once Committed.
        if let Some(ref c_ref) = tip.cohort_blob_ref {
            let _ = self.authority_store.remove_private_blob(c_ref);
        }
        for rec in tip.admitted_update_refs.values() {
            let _ = self.authority_store.remove_private_blob(&rec.blob_ref);
        }
        if let Ok(all_records) = self.authority_store.load_journal_records() {
            self.cleanup_superseded_legacy_v1_blobs(&all_records, &next);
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

    /// Transactionally re-encrypt any reachable legacy `STDPENC1` blobs referenced by the current
    /// journal tip into `STDPENC2` (`AF-1`), preserving existing spend sequence, debit
    /// authorizations, signing identity, and old `STDPENC1` files until AFTER the replacement
    /// signed journal transition is durably committed.
    ///
    /// Returns the number of legacy `STDPENC1` blobs migrated (`0` if already `STDPENC2` or no
    /// private blobs are active at the current tip).
    pub fn migrate_legacy_v1_blobs_to_v2(
        &mut self,
        ts_unix_ns: u64,
    ) -> Result<usize, DpAuthorityError> {
        let tip = self
            .tip
            .clone()
            .ok_or_else(|| DpAuthorityError::InvalidStateTransition {
                expected: "initialized authority".to_string(),
                actual: "uninitialized".to_string(),
            })?;
        if !matches!(
            tip.state,
            DpAttemptStateV1::AttemptSampled
                | DpAttemptStateV1::DebitDurable
                | DpAttemptStateV1::SanitizedDurable
                | DpAttemptStateV1::PublicationReady
        ) {
            return Ok(0);
        }
        let attempt_id = tip.attempt_id.clone().ok_or_else(|| {
            DpAuthorityError::Halted(DpAuthorityHaltReasonV1::JournalIntegrityViolation {
                detail: "active DP state missing attempt_id during V1->V2 migration".to_string(),
            })
        })?;
        let next_record_index =
            tip.record_index
                .checked_add(1)
                .ok_or(DpAuthorityError::Io(io::Error::other(
                    "journal index overflow",
                )))?;
        let target_creation = PrivateBlobCreationContextV1 {
            prev_record_digest_hex: tip.record_digest_hex.clone(),
            creation_record_index: next_record_index,
            key_epoch: STDPENC2_DEFAULT_KEY_EPOCH,
        };

        let mut next = tip.clone();
        let mut old_v1_refs_to_unlink: Vec<EncryptedBlobRefV1> = Vec::new();
        let mut migrated = 0usize;

        if let Some(ref cohort_ref) = tip.cohort_blob_ref {
            if cohort_ref.creation_context.is_none() {
                let v1_ctx = Self::blob_context(
                    &tip.privacy_domain_id_hex,
                    tip.run_id,
                    tip.round_id,
                    &attempt_id,
                    "cohort",
                    None,
                    None,
                );
                let plain = self.authority_store.get_verified_private_blob(
                    cohort_ref,
                    &v1_ctx,
                    &self.creds,
                    self.cipher_provider.as_ref(),
                )?;
                let v2_ctx = Self::blob_context(
                    &tip.privacy_domain_id_hex,
                    tip.run_id,
                    tip.round_id,
                    &attempt_id,
                    "cohort",
                    None,
                    Some(target_creation.clone()),
                );
                let new_ref = self.authority_store.put_verified_private_blob(
                    &v2_ctx,
                    plain.as_slice(),
                    &self.creds,
                    self.cipher_provider.as_ref(),
                )?;
                next.cohort_blob_ref = Some(new_ref);
                old_v1_refs_to_unlink.push(cohort_ref.clone());
                migrated += 1;
            }
        }

        for (peer_hex, receipt) in &tip.admitted_update_refs {
            if receipt.blob_ref.creation_context.is_none() {
                let v1_ctx = Self::blob_context(
                    &tip.privacy_domain_id_hex,
                    tip.run_id,
                    tip.round_id,
                    &attempt_id,
                    "update",
                    Some(peer_hex.clone()),
                    None,
                );
                let plain = self.authority_store.get_verified_private_blob(
                    &receipt.blob_ref,
                    &v1_ctx,
                    &self.creds,
                    self.cipher_provider.as_ref(),
                )?;
                let v2_ctx = Self::blob_context(
                    &tip.privacy_domain_id_hex,
                    tip.run_id,
                    tip.round_id,
                    &attempt_id,
                    "update",
                    Some(peer_hex.clone()),
                    Some(target_creation.clone()),
                );
                let new_ref = self.authority_store.put_verified_private_blob(
                    &v2_ctx,
                    plain.as_slice(),
                    &self.creds,
                    self.cipher_provider.as_ref(),
                )?;
                let mut updated = receipt.clone();
                updated.blob_ref = new_ref;
                next.admitted_update_refs.insert(peer_hex.clone(), updated);
                old_v1_refs_to_unlink.push(receipt.blob_ref.clone());
                migrated += 1;
            }
        }

        if let Some(ref san_ref) = tip.sanitized_blob_ref {
            if san_ref.creation_context.is_none() {
                let v1_ctx = Self::blob_context(
                    &tip.privacy_domain_id_hex,
                    tip.run_id,
                    tip.round_id,
                    &attempt_id,
                    "sanitized",
                    None,
                    None,
                );
                let plain = self.authority_store.get_verified_private_blob(
                    san_ref,
                    &v1_ctx,
                    &self.creds,
                    self.cipher_provider.as_ref(),
                )?;
                let v2_ctx = Self::blob_context(
                    &tip.privacy_domain_id_hex,
                    tip.run_id,
                    tip.round_id,
                    &attempt_id,
                    "sanitized",
                    None,
                    Some(target_creation.clone()),
                );
                let new_ref = self.authority_store.put_verified_private_blob(
                    &v2_ctx,
                    plain.as_slice(),
                    &self.creds,
                    self.cipher_provider.as_ref(),
                )?;
                next.sanitized_blob_ref = Some(new_ref);
                old_v1_refs_to_unlink.push(san_ref.clone());
                migrated += 1;
            }
        }

        if let Some(ref pub_ref) = tip.publication_blob_ref {
            if pub_ref.creation_context.is_none() {
                let v1_ctx = Self::blob_context(
                    &tip.privacy_domain_id_hex,
                    tip.run_id,
                    tip.round_id,
                    &attempt_id,
                    "publication",
                    None,
                    None,
                );
                let plain = self.authority_store.get_verified_private_blob(
                    pub_ref,
                    &v1_ctx,
                    &self.creds,
                    self.cipher_provider.as_ref(),
                )?;
                let v2_ctx = Self::blob_context(
                    &tip.privacy_domain_id_hex,
                    tip.run_id,
                    tip.round_id,
                    &attempt_id,
                    "publication",
                    None,
                    Some(target_creation.clone()),
                );
                let new_ref = self.authority_store.put_verified_private_blob(
                    &v2_ctx,
                    plain.as_slice(),
                    &self.creds,
                    self.cipher_provider.as_ref(),
                )?;
                next.publication_blob_ref = Some(new_ref);
                old_v1_refs_to_unlink.push(pub_ref.clone());
                migrated += 1;
            }
        }

        if migrated == 0 {
            if let Ok(all_records) = self.authority_store.load_journal_records() {
                self.cleanup_superseded_legacy_v1_blobs(&all_records, &tip);
            }
            return Ok(0);
        }

        self.take_fault(DpAuthorityFaultHookV1::FailBeforeMigrationJournalCommit)?;

        // Commit replacement V2 references in the private journal WITHOUT altering the spend anchor!
        next.record_index = next_record_index;
        next.prev_record_digest_hex = tip.record_digest_hex.clone();
        next.ownership = self.ownership;
        next.ts_unix_ns = ts_unix_ns;
        next.sign_in_place(&self.creds)?;
        self.authority_store
            .append_journal_record(&tip.record_digest_hex, &next)?;
        self.tip = Some(next);

        self.take_fault(DpAuthorityFaultHookV1::FailAfterMigrationJournalBeforeV1Unlink)?;

        // Strictly AFTER durable journal commit, unlink superseded STDPENC1 legacy blobs.
        for old_ref in &old_v1_refs_to_unlink {
            let _ = self.authority_store.remove_private_blob(old_ref);
        }
        Ok(migrated)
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

/// A public bundle whose lock is already held. Recovery accepts nothing else, so it cannot reach a
/// public write and only then find out that the bundle is busy.
#[derive(Clone, Copy)]
struct LockedPublicBundle<'a> {
    bundle: &'a RunArtifactBundle,
    cap: &'a BundleWriteCap<'a>,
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
pub(crate) fn project_ordered_domain_authorizations_v2_with_cap(
    cap: &BundleWriteCap<'_>,
    run_dir: &Path,
    ordered_auths: &[DpDebitAuthorizationV1],
    target_override: Option<(&str, bool, bool)>,
) -> Result<(), DpAuthorityError> {
    cap.verify_target(run_dir)?;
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
        let _ =
            project_dp_debit_authorization_v2_durable(cap, run_dir, auth, Some(abandoned_flag))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_hex_vec(hex_str: &str) -> Vec<u8> {
        assert_eq!(hex_str.len() % 2, 0);
        (0..hex_str.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex_str[i..i + 2], 16).expect("valid hex"))
            .collect()
    }

    /// Test-only helper producing an authentic legacy `STDPENC1` envelope using the exact
    /// pre-`AF-1` SHA-256 CTR + HMAC-SHA-256 format so read-only compatibility & no-fallback
    /// tests exercise real legacy bytes without re-exposing V1 writes in production code.
    fn build_legacy_stdpenc1_envelope(
        creds: &DpAuthorityCredentialsV1,
        aad: &[u8],
        plaintext: &[u8],
        nonce: [u8; 24],
    ) -> Vec<u8> {
        let aad_hash = sha256_slices(&[b"swarmtorch.dp_authority.aad.v1", aad]);
        let mut ct = vec![0u8; plaintext.len()];
        let mut counter: u64 = 0;
        let mut offset = 0usize;
        while offset < plaintext.len() {
            let ks = sha256_slices(&[
                b"swarmtorch.dp_authority.ctr.v1",
                &creds.enc_key,
                &nonce,
                &aad_hash,
                &counter.to_le_bytes(),
            ]);
            counter += 1;
            let chunk = (plaintext.len() - offset).min(32);
            for i in 0..chunk {
                ct[offset + i] = plaintext[offset + i] ^ ks[i];
            }
            offset += chunk;
        }
        let ct_len = (ct.len() as u64).to_le_bytes();
        let tag = hmac_sha256_legacy(
            &creds.mac_key,
            &[
                b"swarmtorch.dp_authority.mac.v1",
                PRIVATE_BLOB_MAGIC_V1,
                &nonce,
                &aad_hash,
                &ct_len,
                &ct,
            ],
        );
        let mut out = Vec::with_capacity(8 + 24 + 32 + ct.len());
        out.extend_from_slice(PRIVATE_BLOB_MAGIC_V1);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&tag);
        out.extend_from_slice(&ct);
        out
    }

    fn sample_v2_context() -> PrivateBlobEnvelopeContextV1 {
        PrivateBlobEnvelopeContextV1 {
            privacy_domain_id_hex: hex_lower(&[0x11u8; 32]),
            run_id: RunId::from_bytes([0x22u8; 16]),
            round_id: 7,
            attempt_id: "attempt-0007-alpha".to_string(),
            blob_kind: "update".to_string(),
            sender_hex: Some(hex_lower(&[0x33u8; 32])),
            creation: Some(PrivateBlobCreationContextV1 {
                prev_record_digest_hex: hex_lower(&[0x44u8; 32]),
                creation_record_index: 5,
                key_epoch: STDPENC2_DEFAULT_KEY_EPOCH,
            }),
        }
    }

    #[test]
    fn kat_rfc5869_hkdf_sha384_matches_reference_and_rejects_salt_ikm_swap() {
        // RFC 5869 Test Case 1 inputs evaluated with SHA-384 (independently verified against
        // Python `hmac`/`hashlib.sha384` RFC 5869 reference implementation).
        let ikm = [0x0bu8; 22];
        let salt = decode_hex_vec("000102030405060708090a0b0c");
        let info = decode_hex_vec("f0f1f2f3f4f5f6f7f8f9");
        let expected_prk = decode_hex_vec(
            "704b39990779ce1dc548052c7dc39f303570dd13fb39f7acc564680bef80e8de\
             c70ee9a7e1f3e293ef68eceb072a5ade",
        );
        let expected_okm_42 = decode_hex_vec(
            "9b5097a86038b805309076a44b3a9f38063e25b516dcbf369f394cfab43685f7\
             48b6457763e4f0204fc5",
        );

        let (prk, hk) = Hkdf::<Sha384>::extract(Some(&salt), &ikm);
        assert_eq!(prk.as_slice(), expected_prk.as_slice());
        let mut okm42 = [0u8; 42];
        hk.expand(&info, &mut okm42).expect("HKDF expand 42 bytes");
        assert_eq!(okm42.as_slice(), expected_okm_42.as_slice());

        // Verify `(salt, IKM)` argument order inside `DefaultAuthorityCipherProviderV1::derive_stdpenc2_key`
        // (swapping salt and IKM yields a completely different key).
        let ikm32 = [0x0bu8; 32];
        let salt32 = [0x5au8; 32];
        let derived =
            DefaultAuthorityCipherProviderV1::derive_stdpenc2_key(&ikm32, &salt32, &info).unwrap();
        let swapped =
            DefaultAuthorityCipherProviderV1::derive_stdpenc2_key(&salt32, &ikm32, &info).unwrap();
        assert_ne!(derived.as_ref(), swapped.as_ref());
    }

    #[test]
    fn kat_nist_sp800_38d_aes256_gcm_matches_cavs_vectors() {
        // Official NIST CAVP `gcmEncryptExtIV256.rsp` vectors (256-bit key, 96-bit IV, 128-bit tag).
        let vectors = [
            (
                "a359b9584beec189527f8842dda6b6d4c6a5db2f889635715fa3bcd7967c0a71",
                "8616c4cde11b34a944caba32",
                "33a46b7539d64c6e1bdb91ba221e3007",
                "e1796fca20cb3d3ab0ade69b2a18891e",
                "b0d316e95f3f3390ba10d0274965c62b",
                "aeaedcf8a012cc32ef25a62790e9334c",
            ),
            (
                "83688deb4af8007f9b713b47cfa6c73e35ea7a3aa4ecdb414dded03bf7a0fd3a",
                "0b459724904e010a46901cf3",
                "33d893a2114ce06fc15d55e454cf90c3",
                "794a14ccd178c8ebfd1379dc704c5e208f9d8424",
                "cc66bee423e3fcd4c0865715e9586696",
                "0fb291bd3dba94a1dfd8b286cfb97ac5",
            ),
        ];

        for (key_hex, nonce_hex, pt_hex, aad_hex, ct_hex, tag_hex) in vectors {
            let key = decode_hex_vec(key_hex);
            let nonce = decode_hex_vec(nonce_hex);
            let pt = decode_hex_vec(pt_hex);
            let aad = decode_hex_vec(aad_hex);
            let mut expected = decode_hex_vec(ct_hex);
            expected.extend_from_slice(&decode_hex_vec(tag_hex));

            let cipher = Aes256Gcm::new_from_slice(&key).expect("AES-256-GCM key");
            let actual = cipher
                .encrypt(
                    Nonce::from_slice(&nonce),
                    Payload {
                        msg: &pt,
                        aad: &aad,
                    },
                )
                .expect("AES-256-GCM encrypt");
            assert_eq!(actual, expected);

            let decrypted = cipher
                .decrypt(
                    Nonce::from_slice(&nonce),
                    Payload {
                        msg: &actual,
                        aad: &aad,
                    },
                )
                .expect("AES-256-GCM decrypt");
            assert_eq!(decrypted, pt);
        }
    }

    #[test]
    fn stdpenc2_direct_cipher_roundtrip_fresh_salt_nonce_and_exhaustive_bitflip_rejection() {
        let creds = DpAuthorityCredentialsV1::from_master_seed([0x77u8; 32]).unwrap();
        let provider = DefaultAuthorityCipherProviderV1;
        let ctx = sample_v2_context();
        let plaintext = b"{\"sensitive_dp_update\":[1.25,-0.5,3.75]}";

        let env1 = provider.seal(&creds, &ctx, plaintext).unwrap();
        let env2 = provider.seal(&creds, &ctx, plaintext).unwrap();
        assert_eq!(&env1[..8], PRIVATE_BLOB_MAGIC_V2);
        assert_eq!(
            env1.len(),
            STDPENC2_HEADER_LEN + plaintext.len() + STDPENC2_TAG_LEN
        );
        // Fresh OS-CSPRNG 32-byte salt and 12-byte nonce per blob encryption.
        assert_ne!(&env1[55..87], &env2[55..87]);
        assert_ne!(&env1[87..99], &env2[87..99]);
        assert_ne!(env1, env2);

        let opened = provider.open(&creds, &ctx, &env1).unwrap();
        assert_eq!(opened.as_slice(), plaintext);

        // Exhaustive 1-bit flip across EVERY field of the STDPENC2 envelope (bypasses outer
        // ciphertext SHA-256 digest and exercises the direct AEAD + header binding boundary).
        let probe_offsets = [
            0usize,                        // magic
            7,                             // magic tail
            8,                             // format_version
            9,                             // suite_id low byte
            10,                            // suite_id high byte
            11,                            // key_epoch
            15,                            // creation_record_index
            23,                            // prev_record_digest start
            54,                            // prev_record_digest end
            55,                            // salt start
            86,                            // salt end
            87,                            // nonce start
            98,                            // nonce end
            STDPENC2_HEADER_LEN,           // ciphertext start
            STDPENC2_HEADER_LEN + 10,      // ciphertext middle
            env1.len() - STDPENC2_TAG_LEN, // GCM tag start
            env1.len() - 1,                // GCM tag end
        ];
        for offset in probe_offsets {
            let mut tampered = env1.clone();
            tampered[offset] ^= 0x01;
            let err = provider.open(&creds, &ctx, &tampered).unwrap_err();
            assert!(
                matches!(
                    err,
                    DpAuthorityError::Halted(
                        DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
                    )
                ),
                "bit flip at offset {offset} must halt, got {err:?}"
            );
        }

        // Truncated envelope must also halt.
        assert!(matches!(
            provider.open(
                &creds,
                &ctx,
                &env1[..STDPENC2_HEADER_LEN + STDPENC2_TAG_LEN - 1]
            ),
            Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
            ))
        ));
    }

    #[test]
    fn stdpenc2_direct_cipher_rejects_wrong_key_context_substitution_and_zero_epoch() {
        let creds = DpAuthorityCredentialsV1::from_master_seed([0x77u8; 32]).unwrap();
        let wrong_creds = DpAuthorityCredentialsV1::from_master_seed([0x78u8; 32]).unwrap();
        let provider = DefaultAuthorityCipherProviderV1;
        let ctx = sample_v2_context();
        let plaintext = b"exact context-bound payload";
        let envelope = provider.seal(&creds, &ctx, plaintext).unwrap();

        // Wrong key MUST halt.
        assert!(matches!(
            provider.open(&wrong_creds, &ctx, &envelope),
            Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
            ))
        ));

        // Zero key_epoch MUST fail closed on both seal and open.
        let mut zero_epoch_ctx = ctx.clone();
        zero_epoch_ctx.creation.as_mut().unwrap().key_epoch = 0;
        assert!(provider.seal(&creds, &zero_epoch_ctx, plaintext).is_err());

        // Every context field substitution MUST fail closed.
        let mut mutated_contexts = Vec::new();
        {
            let mut c = ctx.clone();
            c.privacy_domain_id_hex = hex_lower(&[0x99u8; 32]);
            mutated_contexts.push(("privacy_domain_id_hex", c));
        }
        {
            let mut c = ctx.clone();
            c.run_id = RunId::from_bytes([0x23u8; 16]);
            mutated_contexts.push(("run_id", c));
        }
        {
            let mut c = ctx.clone();
            c.round_id = 8;
            mutated_contexts.push(("round_id", c));
        }
        {
            let mut c = ctx.clone();
            c.attempt_id = "attempt-0007-beta".to_string();
            mutated_contexts.push(("attempt_id", c));
        }
        {
            let mut c = ctx.clone();
            c.blob_kind = "cohort".to_string();
            mutated_contexts.push(("blob_kind", c));
        }
        {
            let mut c = ctx.clone();
            c.sender_hex = Some(hex_lower(&[0x34u8; 32]));
            mutated_contexts.push(("sender_hex", c));
        }
        {
            let mut c = ctx.clone();
            c.sender_hex = None;
            mutated_contexts.push(("sender_hex_none", c));
        }
        {
            let mut c = ctx.clone();
            c.creation.as_mut().unwrap().prev_record_digest_hex = hex_lower(&[0x45u8; 32]);
            mutated_contexts.push(("prev_record_digest_hex", c));
        }
        {
            let mut c = ctx.clone();
            c.creation.as_mut().unwrap().creation_record_index = 6;
            mutated_contexts.push(("creation_record_index", c));
        }
        {
            let mut c = ctx.clone();
            c.creation.as_mut().unwrap().key_epoch = 2;
            mutated_contexts.push(("key_epoch", c));
        }
        {
            let mut c = ctx.clone();
            c.creation = None;
            mutated_contexts.push(("creation_none", c));
        }

        for (label, bad_ctx) in mutated_contexts {
            let err = provider.open(&creds, &bad_ctx, &envelope).unwrap_err();
            assert!(
                matches!(
                    err,
                    DpAuthorityError::Halted(
                        DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
                    )
                ),
                "context mutation '{label}' must halt, got {err:?}"
            );
        }
    }

    #[test]
    fn stdpenc2_no_v2_to_v1_fallback_and_v2_downgrade_rejected() {
        let creds = DpAuthorityCredentialsV1::from_master_seed([0x51u8; 32]).unwrap();
        let provider = DefaultAuthorityCipherProviderV1;
        let v2_ctx = sample_v2_context();
        let mut v1_ctx = v2_ctx.clone();
        v1_ctx.creation = None;
        let plaintext = b"legacy payload";

        let valid_v1 = build_legacy_stdpenc1_envelope(
            &creds,
            &v1_ctx.legacy_v1_aad(),
            plaintext,
            [0xabu8; 24],
        );

        // 1. Valid STDPENC1 presented where journal expects STDPENC2 (`creation: Some`) MUST halt
        //    (blocks V2 -> V1 downgrade attack).
        assert!(matches!(
            provider.open(&creds, &v2_ctx, &valid_v1),
            Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
            ))
        ));

        // 2. Relabeled STDPENC1 envelope with STDPENC2 magic MUST halt in V2 parser and NEVER fall
        //    back to V1 decryption even if `creation: None`.
        let mut relabeled = valid_v1.clone();
        relabeled[..8].copy_from_slice(PRIVATE_BLOB_MAGIC_V2);
        assert!(matches!(
            provider.open(&creds, &v1_ctx, &relabeled),
            Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
            ))
        ));
        assert!(matches!(
            provider.open(&creds, &v2_ctx, &relabeled),
            Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
            ))
        ));
    }

    #[test]
    fn stdpenc1_legacy_read_only_compatibility_and_signing_identity_continuity() {
        let seed = [0x61u8; 32];
        let creds_master = DpAuthorityCredentialsV1::from_master_seed(seed).unwrap();
        let signing_kp = KeyPair::from_seed([0x62u8; 32]).unwrap();
        let creds_split =
            DpAuthorityCredentialsV1::from_keypair_and_encryption_key(signing_kp, [0x63u8; 32])
                .unwrap();

        let provider = DefaultAuthorityCipherProviderV1;
        let mut v1_ctx = sample_v2_context();
        v1_ctx.creation = None;
        let plaintext = b"existing pre-AF1 STDPENC1 authority record";

        for creds in [&creds_master, &creds_split] {
            let legacy_env = build_legacy_stdpenc1_envelope(
                creds,
                &v1_ctx.legacy_v1_aad(),
                plaintext,
                [0xcd; 24],
            );
            let opened = provider.open(creds, &v1_ctx, &legacy_env).unwrap();
            assert_eq!(opened.as_slice(), plaintext);

            // Flip 1 bit in legacy HMAC tag (`[32..64]`) -> MUST halt via `subtle::ConstantTimeEq`.
            let mut bad_tag = legacy_env.clone();
            bad_tag[32] ^= 0x80;
            assert!(matches!(
                provider.open(creds, &v1_ctx, &bad_tag),
                Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
                ))
            ));

            // Flip 1 bit in legacy ciphertext (`[64..]`) -> MUST halt.
            let mut bad_ct = legacy_env.clone();
            bad_ct[64] ^= 0x01;
            assert!(matches!(
                provider.open(creds, &v1_ctx, &bad_ct),
                Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
                ))
            ));

            // Mutate AAD (sender_hex) -> MUST halt.
            let mut bad_aad_ctx = v1_ctx.clone();
            bad_aad_ctx.sender_hex = Some(hex_lower(&[0xefu8; 32]));
            assert!(matches!(
                provider.open(creds, &bad_aad_ctx, &legacy_env),
                Err(DpAuthorityError::Halted(
                    DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
                ))
            ));
        }

        // Verify signing key derivation in `from_master_seed` remained bit-identical to pre-AF1.
        let expected_sign_seed = sha256_slices(&[b"swarmtorch.dp_authority.ed25519.v1", &seed]);
        let expected_kp = KeyPair::from_seed(expected_sign_seed).unwrap();
        assert_eq!(creds_master.public_key_bytes(), expected_kp.public_key());
    }

    #[test]
    fn stdpenc2_snapshot_misuse_boundary_and_capabilities_honesty() {
        let creds = DpAuthorityCredentialsV1::from_master_seed([0x88u8; 32]).unwrap();
        let provider = DefaultAuthorityCipherProviderV1;
        let ctx = sample_v2_context();

        // Deterministic `(salt, nonce)` reuse yields identical header + keystream prefix (proving
        // why live `seal` draws fresh OS CSPRNG `(salt, nonce)` per blob and why VM-snapshot
        // rollback reuse is documented as "substantially reduced", not "eliminated").
        let fixed_salt = [0x12u8; STDPENC2_SALT_LEN];
        let fixed_nonce = [0x34u8; STDPENC2_NONCE_LEN];
        let e1 = DefaultAuthorityCipherProviderV1::seal_with_salt_and_nonce(
            &creds,
            &ctx,
            b"AAAA1111",
            fixed_salt,
            fixed_nonce,
        )
        .unwrap();
        let e2 = DefaultAuthorityCipherProviderV1::seal_with_salt_and_nonce(
            &creds,
            &ctx,
            b"AAAA2222",
            fixed_salt,
            fixed_nonce,
        )
        .unwrap();
        assert_eq!(
            &e1[..STDPENC2_HEADER_LEN + 4],
            &e2[..STDPENC2_HEADER_LEN + 4]
        );
        assert_ne!(
            &e1[STDPENC2_HEADER_LEN + 4..],
            &e2[STDPENC2_HEADER_LEN + 4..]
        );

        // Live `seal` draws fresh random salt + nonce so identical plaintexts produce distinct bytes.
        let live1 = provider.seal(&creds, &ctx, b"AAAA1111").unwrap();
        let live2 = provider.seal(&creds, &ctx, b"AAAA1111").unwrap();
        assert_ne!(&live1[55..99], &live2[55..99]);
        assert_ne!(live1, live2);

        // Capabilities report exact qualified A1 suite and honest dependency-remanence scope.
        let caps = provider.capabilities();
        assert_eq!(&caps.write_format_magic, PRIVATE_BLOB_MAGIC_V2);
        assert_eq!(caps.format_version, STDPENC2_FORMAT_VERSION);
        assert_eq!(caps.suite_id, STDPENC2_SUITE_AES256GCM_HKDF_SHA384);
        assert!(caps.supports_legacy_v1_read);
        assert!(caps.dependency_zeroization_note.contains("polyval 0.6.2"));
        assert!(caps.dependency_zeroization_note.contains("HKDF/HMAC 0.12"));

        // `Debug` output for `DpAuthorityCredentialsV1` redacts private key material.
        let dbg = format!("{creds:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&hex_lower(&creds.enc_key)));
    }

    #[test]
    fn dp_crypto_02_private_update_payload_rejects_non_finite_bits() {
        let sender = [0x42u8; 32];
        let bad = PrivateUpdateBlobPayloadV1 {
            sender,
            sequence: 1,
            round_id: 7,
            gradients_bits: vec![1.0f32.to_bits(), f32::NAN.to_bits(), 2.0f32.to_bits()],
        };
        assert!(matches!(
            bad.to_update(),
            Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. }
            ))
        ));
        let good = PrivateUpdateBlobPayloadV1 {
            sender,
            sequence: 2,
            round_id: 7,
            gradients_bits: vec![1.0f32.to_bits(), (-2.5f32).to_bits()],
        };
        let upd = good.to_update().unwrap();
        assert_eq!(upd.sender, sender);
        assert_eq!(upd.sequence, 2);
        assert_eq!(upd.round_id, 7);
        assert_eq!(upd.gradients, vec![1.0f32, -2.5f32]);
    }

    fn rewrite_authority_store_to_authentic_legacy_stdpenc1(
        authority_dir: &Path,
        anchor_dir: &Path,
        creds: &DpAuthorityCredentialsV1,
    ) {
        let journal_path = authority_dir.join("journal.ndjson");
        let raw = fs::read_to_string(&journal_path).expect("read journal.ndjson");
        let mut records: Vec<DpAuthorityJournalRecordV1> = raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("parse journal record"))
            .collect();
        let provider = DefaultAuthorityCipherProviderV1;
        let mut converted: BTreeMap<String, EncryptedBlobRefV1> = BTreeMap::new();
        let mut digest_remap: BTreeMap<String, String> = BTreeMap::new();
        let mut nonce_ctr = 1u8;

        let mut convert_ref = |r: &mut EncryptedBlobRefV1,
                               domain_hex: &str,
                               run_id: RunId,
                               round_id: u64,
                               attempt_id: &str,
                               sender_hex: Option<String>| {
            if let Some(existing) = converted.get(&r.blob_id_hex) {
                *r = existing.clone();
                return;
            }
            if r.creation_context.is_none() {
                return;
            }
            let blob_path = authority_dir
                .join("blobs")
                .join(format!("{}.enc", r.blob_id_hex));
            let v2_bytes = fs::read(&blob_path).expect("read STDPENC2 blob");
            assert_eq!(&v2_bytes[..8], PRIVATE_BLOB_MAGIC_V2);
            let v2_ctx = PrivateBlobEnvelopeContextV1 {
                privacy_domain_id_hex: domain_hex.to_string(),
                run_id,
                round_id,
                attempt_id: attempt_id.to_string(),
                blob_kind: r.kind.clone(),
                sender_hex: sender_hex.clone(),
                creation: r.creation_context.clone(),
            };
            let plain = provider
                .open(creds, &v2_ctx, &v2_bytes)
                .expect("open STDPENC2 blob for legacy fixture conversion");
            let v1_ctx = PrivateBlobEnvelopeContextV1 {
                creation: None,
                ..v2_ctx
            };
            let v1_bytes = build_legacy_stdpenc1_envelope(
                creds,
                &v1_ctx.legacy_v1_aad(),
                plain.as_slice(),
                [nonce_ctr; 24],
            );
            nonce_ctr = nonce_ctr.wrapping_add(1).max(1);
            fs::write(&blob_path, &v1_bytes).expect("write legacy STDPENC1 blob");
            let mut v1_ref = r.clone();
            v1_ref.ciphertext_sha256_hex = hex_lower(&sha256_slices(&[&v1_bytes]));
            v1_ref.ciphertext_bytes = v1_bytes.len() as u64;
            v1_ref.creation_context = None;
            converted.insert(r.blob_id_hex.clone(), v1_ref.clone());
            *r = v1_ref;
        };

        let mut prev_digest =
            "0000000000000000000000000000000000000000000000000000000000000000".to_string();
        for rec in &mut records {
            let old_digest = rec.record_digest_hex.clone();
            let domain_hex = rec.privacy_domain_id_hex.clone();
            let run_id = rec.run_id;
            let round_id = rec.round_id;
            if let Some(attempt_id) = rec.attempt_id.clone() {
                if let Some(ref mut cohort_ref) = rec.cohort_blob_ref {
                    convert_ref(cohort_ref, &domain_hex, run_id, round_id, &attempt_id, None);
                }
                for (sender_hex, receipt) in &mut rec.admitted_update_refs {
                    convert_ref(
                        &mut receipt.blob_ref,
                        &domain_hex,
                        run_id,
                        round_id,
                        &attempt_id,
                        Some(sender_hex.clone()),
                    );
                }
                if let Some(ref mut san_ref) = rec.sanitized_blob_ref {
                    convert_ref(san_ref, &domain_hex, run_id, round_id, &attempt_id, None);
                }
                if let Some(ref mut pub_ref) = rec.publication_blob_ref {
                    convert_ref(pub_ref, &domain_hex, run_id, round_id, &attempt_id, None);
                }
            }
            rec.prev_record_digest_hex = prev_digest.clone();
            rec.sign_in_place(creds).expect("re-sign legacy record");
            digest_remap.insert(old_digest, rec.record_digest_hex.clone());
            prev_digest = rec.record_digest_hex.clone();
        }

        let mut new_journal = String::new();
        for rec in &records {
            new_journal.push_str(&serde_json::to_string(rec).expect("serialize legacy record"));
            new_journal.push('\n');
        }
        fs::write(&journal_path, new_journal).expect("rewrite legacy journal");

        // Re-anchor lineage watermark digest to match the rewritten legacy journal digest.
        let domain_hex = records[0].privacy_domain_id_hex.clone();
        let anchor_path = anchor_dir.join(format!("domain_{domain_hex}.anchor.json"));
        let mut anchor: DpSpendAnchorRecordV1 =
            serde_json::from_str(&fs::read_to_string(&anchor_path).expect("read anchor"))
                .expect("parse anchor");
        if let Some(mapped) = digest_remap.get(&anchor.authority_state_digest_hex) {
            anchor.authority_state_digest_hex = mapped.clone();
        }
        for wm in anchor.lineage_watermarks.values_mut() {
            if let Some(mapped) = digest_remap.get(&wm.authority_state_digest_hex) {
                wm.authority_state_digest_hex = mapped.clone();
            }
        }
        anchor.sign_in_place(creds).expect("re-sign anchor");
        fs::write(
            &anchor_path,
            serde_json::to_vec_pretty(&anchor).expect("serialize anchor"),
        )
        .expect("write re-signed anchor");
    }

    #[test]
    fn stdpenc1_to_stdpenc2_recovery_and_interrupted_migration_preserves_spend_floor() {
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpFedAvgMechanismV1, DpFedAvgRoundInputV1,
            DpMechanismProfileV1, DpNoiseEntropyV1, DpUnitV1, PrivacyAccountingClassificationV1,
        };

        let base =
            std::env::temp_dir().join(format!("swarmtorch_af1_v1_v2_mig_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let creds = DpAuthorityCredentialsV1::from_master_seed([0x91u8; 32]).unwrap();
        let profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 20.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
        };
        let peers: Vec<PeerId> = (1u8..=4).map(|b| PeerId::new([b; 32])).collect();
        let cutoff = DpCollectionCutoffV1 {
            clock_epoch_id: 1,
            deadline_unix_secs: 2_000,
        };
        let at_cutoff = DpCollectionClockReadingV1 {
            clock_epoch_id: 1,
            now_unix_secs: 2_000,
        };
        let parent_digest = hex_lower(&[0x10u8; 32]);

        // Test all 3 blob-bearing recovery states: AttemptSampled, SanitizedDurable, PublicationReady.
        for (stage_idx, target_stage) in
            ["attempt_sampled", "sanitized_durable", "publication_ready"]
                .iter()
                .enumerate()
        {
            let stage_dir = base.join(target_stage);
            let bundle_dir = stage_dir.join("bundle");
            let auth_dir = stage_dir.join("authority");
            let anchor_dir = stage_dir.join("anchor");
            fs::create_dir_all(&bundle_dir).unwrap();

            let run_id = RunId::from_bytes([0x40 + stage_idx as u8; 16]);
            let domain_bytes = [0x50 + stage_idx as u8; 32];
            let domain_hex = hex_lower(&domain_bytes);
            let sampled_for_stage;
            let aid_for_stage;

            // 1. Build a real authority state and advance to target_stage.
            {
                let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
                let anchor =
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                        .unwrap();
                let mut ctrl = DpAttemptControllerV1::new(
                    store,
                    anchor,
                    creds.clone(),
                    CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
                );
                ctrl.configure_genesis(
                    domain_bytes,
                    run_id,
                    profile,
                    1.0,
                    DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                    &parent_digest,
                    None,
                    1_000,
                )
                .unwrap();
                let (aid, sampled, _) = ctrl
                    .begin_attempt(1, &peers, &parent_digest, None, cutoff, None, 1_100)
                    .unwrap();
                let first_peer = *sampled.sampled_peers().iter().next().unwrap();
                let upd = GradientUpdate {
                    sender: *first_peer.as_bytes(),
                    sequence: 1,
                    round_id: 1,
                    gradients: vec![0.25, -0.5, 0.75],
                };
                ctrl.record_admitted_update(&aid, first_peer, [0xaa; 32], &upd, 1_150)
                    .unwrap();

                if *target_stage == "sanitized_durable" || *target_stage == "publication_ready" {
                    ctrl.claim_evaluation_debit(&aid, at_cutoff, None, 1_200)
                        .unwrap();
                    let out = DpFedAvgMechanismV1::execute_round_v1(
                        profile,
                        DpFedAvgRoundInputV1 {
                            run_id_bytes: *run_id.as_bytes(),
                            round_id: 1,
                            parent_digest_bytes: [0x10u8; 32],
                            parameter_dim: 3,
                            sampled_cohort: &sampled,
                            noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
                            client_updates: std::slice::from_ref(&upd),
                        },
                    )
                    .unwrap();
                    ctrl.record_sanitized_result(&aid, &out.noisy_mean_update, &out.proof, 1_250)
                        .unwrap();
                    if *target_stage == "publication_ready" {
                        let ckpt_digest = hex_lower(&[0x77; 32]);
                        let pkg = PrivatePublicationPackageV1 {
                            attempt_id: aid.clone(),
                            round_id: 1,
                            next_model_generation: 1,
                            parent_model_digest_hex: parent_digest.clone(),
                            parent_optimizer_digest_hex: None,
                            candidate_model_parameter_bits: vec![
                                1.0f32.to_bits(),
                                2.0f32.to_bits(),
                                3.0f32.to_bits(),
                            ],
                            candidate_optimizer_snapshot_json: None,
                            fitness_score_bits: Some(0.5f32.to_bits()),
                            checkpoint_digest_hex: ckpt_digest.clone(),
                            package_digest_hex: compute_publication_package_digest_hex(
                                &aid,
                                1,
                                1,
                                &ckpt_digest,
                                None,
                                Some(0.5),
                            ),
                            ts_unix_ns: 1_300,
                        };
                        ctrl.record_publication_ready(&pkg, 1_300).unwrap();
                    }
                }
                sampled_for_stage = Some(sampled);
                aid_for_stage = aid;
            }

            // 2. Convert every on-disk blob and journal reference into an authentic legacy STDPENC1 store.
            rewrite_authority_store_to_authentic_legacy_stdpenc1(&auth_dir, &anchor_dir, &creds);

            // Capture pre-migration spend anchor snapshot (`spend_sequence` + `committed_attempts`).
            let anchor_before =
                FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                    .unwrap()
                    .load_anchor(&domain_hex, creds.public_key_bytes())
                    .unwrap()
                    .unwrap();

            // 3. Re-open with production `DefaultAuthorityCipherProviderV1`:
            //    - Verify legacy STDPENC1 recovery succeeds!
            //    - Inject `FailBeforeMigrationJournalCommit` -> V1 blobs intact, spend floor unchanged!
            {
                let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
                let anchor =
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                        .unwrap();
                let mut ctrl = DpAttemptControllerV1::new(
                    store,
                    anchor,
                    creds.clone(),
                    CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
                );
                let outcome = ctrl
                    .recover_and_reconcile(&peers, None, &TrustPolicy::LegacyPermissive, 1_400)
                    .unwrap();
                match (*target_stage, &outcome) {
                    ("attempt_sampled", DpRecoveryOutcomeV1::ResumeCollection(r)) => {
                        assert_eq!(r.attempt_id, aid_for_stage);
                        assert_eq!(r.admitted_updates.len(), 1);
                    }
                    ("sanitized_durable", DpRecoveryOutcomeV1::ResumePostProcessing(r)) => {
                        assert_eq!(r.attempt_id, aid_for_stage);
                    }
                    ("publication_ready", DpRecoveryOutcomeV1::RedeliverPublication(r)) => {
                        assert_eq!(r.attempt_id, aid_for_stage);
                    }
                    (_, other) => {
                        panic!("unexpected legacy recovery outcome for {target_stage}: {other:?}")
                    }
                }

                // Fault 1: crash BEFORE migration journal commit.
                ctrl.set_fault_hook(Some(
                    DpAuthorityFaultHookV1::FailBeforeMigrationJournalCommit,
                ));
                let err = ctrl.migrate_legacy_v1_blobs_to_v2(1_410).unwrap_err();
                assert!(matches!(err, DpAuthorityError::Io(_)));
            }

            // Recovery after pre-journal migration crash MUST still recover from intact V1 blobs!
            // Then Fault 2: crash AFTER migration journal commit BEFORE unlinking old V1 blobs!
            let migrated_blob_ids: Vec<String>;
            {
                let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
                let anchor =
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                        .unwrap();
                let mut ctrl = DpAttemptControllerV1::new(
                    store,
                    anchor,
                    creds.clone(),
                    CoordinatorOwnershipGenerationV1::new(3, [3u8; 32]).unwrap(),
                );
                let outcome = ctrl
                    .recover_and_reconcile(&peers, None, &TrustPolicy::LegacyPermissive, 1_420)
                    .unwrap();
                assert!(!matches!(outcome, DpRecoveryOutcomeV1::Halted(_)));

                ctrl.set_fault_hook(Some(
                    DpAuthorityFaultHookV1::FailAfterMigrationJournalBeforeV1Unlink,
                ));
                let err = ctrl.migrate_legacy_v1_blobs_to_v2(1_430).unwrap_err();
                assert!(matches!(err, DpAuthorityError::Io(_)));

                // Collect active V2 blob IDs from the committed tip and confirm STDPENC2 magic on disk!
                let tip = ctrl.tip().unwrap();
                let mut ids = Vec::new();
                if let Some(ref r) = tip.cohort_blob_ref {
                    assert!(r.creation_context.is_some());
                    ids.push(r.blob_id_hex.clone());
                }
                for rec in tip.admitted_update_refs.values() {
                    assert!(rec.blob_ref.creation_context.is_some());
                    ids.push(rec.blob_ref.blob_id_hex.clone());
                }
                if let Some(ref r) = tip.sanitized_blob_ref {
                    assert!(r.creation_context.is_some());
                    ids.push(r.blob_id_hex.clone());
                }
                if let Some(ref r) = tip.publication_blob_ref {
                    assert!(r.creation_context.is_some());
                    ids.push(r.blob_id_hex.clone());
                }
                assert!(!ids.is_empty());
                for id in &ids {
                    let bytes = fs::read(auth_dir.join("blobs").join(format!("{id}.enc"))).unwrap();
                    assert_eq!(&bytes[..8], PRIVATE_BLOB_MAGIC_V2);
                }
                migrated_blob_ids = ids;
            }

            // 4. Restart after post-journal migration crash -> recovery MUST verify V2 blobs
            //    against signed journal chain, second migration is idempotent (returns 0),
            //    and spend anchor spend_sequence + committed_attempts are bit-identical!
            {
                let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
                let anchor =
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                        .unwrap();
                let mut ctrl = DpAttemptControllerV1::new(
                    store,
                    anchor,
                    creds.clone(),
                    CoordinatorOwnershipGenerationV1::new(4, [4u8; 32]).unwrap(),
                );
                let outcome = ctrl
                    .recover_and_reconcile(&peers, None, &TrustPolicy::LegacyPermissive, 1_440)
                    .unwrap();
                assert!(!matches!(outcome, DpRecoveryOutcomeV1::Halted(_)));
                // `[H-3]` Restart recovery MUST sweep any orphaned superseded STDPENC1 blobs left
                // behind by a crash at `FailAfterMigrationJournalBeforeV1Unlink`!
                for entry in fs::read_dir(auth_dir.join("blobs")).unwrap() {
                    let path = entry.unwrap().path();
                    if path.extension().and_then(|e| e.to_str()) == Some("enc") {
                        let bytes = fs::read(&path).unwrap();
                        assert_eq!(
                            &bytes[..8],
                            PRIVATE_BLOB_MAGIC_V2,
                            "orphaned STDPENC1 blob {} should have been swept on recovery",
                            path.display()
                        );
                    }
                }
                assert_eq!(ctrl.migrate_legacy_v1_blobs_to_v2(1_450).unwrap(), 0);

                // For AttemptSampled, also verify subsequent journal transitions succeed and
                // immutable creation_context survives journal advancement!
                if *target_stage == "attempt_sampled" {
                    let _ = sampled_for_stage.as_ref().unwrap();
                    ctrl.claim_evaluation_debit(&aid_for_stage, at_cutoff, None, 1_460)
                        .unwrap();
                    assert_eq!(ctrl.tip().unwrap().spend_sequence, 1);
                }
            }

            let anchor_after =
                FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                    .unwrap()
                    .load_anchor(&domain_hex, creds.public_key_bytes())
                    .unwrap()
                    .unwrap();
            if *target_stage != "attempt_sampled" {
                assert_eq!(anchor_after.spend_sequence, anchor_before.spend_sequence);
                assert_eq!(
                    anchor_after.committed_attempts,
                    anchor_before.committed_attempts
                );
            } else {
                // AttemptSampled started at spend_sequence 0 and cleanly debited 1 after migration.
                assert_eq!(anchor_before.spend_sequence, 0);
                assert_eq!(anchor_after.spend_sequence, 1);
            }
            assert!(!migrated_blob_ids.is_empty());
        }

        // 5. Also verify clean uninterrupted migration unlinks old STDPENC1 files after commit!
        {
            let clean_dir = base.join("clean_unlink");
            let bundle_dir = clean_dir.join("bundle");
            let auth_dir = clean_dir.join("authority");
            let anchor_dir = clean_dir.join("anchor");
            fs::create_dir_all(&bundle_dir).unwrap();
            let run_id = RunId::from_bytes([0x66u8; 16]);
            let domain_bytes = [0x67u8; 32];
            let old_cohort_id: String;
            {
                let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
                let anchor =
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                        .unwrap();
                let mut ctrl = DpAttemptControllerV1::new(
                    store,
                    anchor,
                    creds.clone(),
                    CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
                );
                ctrl.configure_genesis(
                    domain_bytes,
                    run_id,
                    profile,
                    1.0,
                    DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                    &parent_digest,
                    None,
                    1_000,
                )
                .unwrap();
                let _ = ctrl
                    .begin_attempt(1, &peers, &parent_digest, None, cutoff, None, 1_100)
                    .unwrap();
                old_cohort_id = ctrl
                    .tip()
                    .unwrap()
                    .cohort_blob_ref
                    .as_ref()
                    .unwrap()
                    .blob_id_hex
                    .clone();
            }
            rewrite_authority_store_to_authentic_legacy_stdpenc1(&auth_dir, &anchor_dir, &creds);
            let old_path = auth_dir.join("blobs").join(format!("{old_cohort_id}.enc"));
            assert_eq!(&fs::read(&old_path).unwrap()[..8], PRIVATE_BLOB_MAGIC_V1);

            let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
            let anchor =
                FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                    .unwrap();
            let mut ctrl = DpAttemptControllerV1::new(
                store,
                anchor,
                creds.clone(),
                CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
            );
            let _ = ctrl
                .recover_and_reconcile(&peers, None, &TrustPolicy::LegacyPermissive, 1_200)
                .unwrap();
            let migrated = ctrl.migrate_legacy_v1_blobs_to_v2(1_250).unwrap();
            assert_eq!(migrated, 1);
            let new_cohort_id = ctrl
                .tip()
                .unwrap()
                .cohort_blob_ref
                .as_ref()
                .unwrap()
                .blob_id_hex
                .clone();
            assert_ne!(new_cohort_id, old_cohort_id);
            assert!(
                !old_path.exists(),
                "superseded STDPENC1 blob must be unlinked after commit"
            );
            let new_path = auth_dir.join("blobs").join(format!("{new_cohort_id}.enc"));
            assert_eq!(&fs::read(&new_path).unwrap()[..8], PRIVATE_BLOB_MAGIC_V2);
        }

        // 6. Verify legacy `STDPENC1` `DebitDurable` crash recovery across BOTH
        //    `ResumeWithDeferredExpenditure` (`AbandonedNeedsFreshAttempt`) AND
        //    `HaltAfterMidRoundCrash` (`Halted(FrozenMidRoundHaltPolicy)`), proving spend floor
        //    (`spend_sequence == 1`) is preserved and legacy `STDPENC1` blobs are purged cleanly!
        for (idx, recovery_profile) in [
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            DpRecoveryProfileV1::HaltAfterMidRoundCrash {
                charge_at_sampling: false,
            },
        ]
        .into_iter()
        .enumerate()
        {
            let dd_dir = base.join(format!("debit_durable_legacy_{idx}"));
            let bundle_dir = dd_dir.join("bundle");
            let auth_dir = dd_dir.join("authority");
            let anchor_dir = dd_dir.join("anchor");
            fs::create_dir_all(&bundle_dir).unwrap();
            let run_id = RunId::from_bytes([0x70 + idx as u8; 16]);
            let domain_bytes = [0x74 + idx as u8; 32];
            let domain_hex = hex_lower(&domain_bytes);
            let aid_dd: String;
            {
                let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
                let anchor =
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                        .unwrap();
                let mut ctrl = DpAttemptControllerV1::new(
                    store,
                    anchor,
                    creds.clone(),
                    CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
                );
                ctrl.configure_genesis(
                    domain_bytes,
                    run_id,
                    profile,
                    1.0,
                    recovery_profile,
                    &parent_digest,
                    None,
                    1_000,
                )
                .unwrap();
                let (aid, sampled, _) = ctrl
                    .begin_attempt(1, &peers, &parent_digest, None, cutoff, None, 1_100)
                    .unwrap();
                let first_peer = *sampled.sampled_peers().iter().next().unwrap();
                let upd = GradientUpdate {
                    sender: *first_peer.as_bytes(),
                    sequence: 1,
                    round_id: 1,
                    gradients: vec![0.5, -0.25, 0.125],
                };
                ctrl.record_admitted_update(&aid, first_peer, [0xbb; 32], &upd, 1_150)
                    .unwrap();
                ctrl.claim_evaluation_debit(&aid, at_cutoff, None, 1_200)
                    .unwrap();
                assert_eq!(ctrl.tip().unwrap().state, DpAttemptStateV1::DebitDurable);
                assert_eq!(ctrl.tip().unwrap().spend_sequence, 1);
                aid_dd = aid;
            }
            rewrite_authority_store_to_authentic_legacy_stdpenc1(&auth_dir, &anchor_dir, &creds);
            let anchor_before =
                FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                    .unwrap()
                    .load_anchor(&domain_hex, creds.public_key_bytes())
                    .unwrap()
                    .unwrap();
            assert_eq!(anchor_before.spend_sequence, 1);

            let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
            let anchor =
                FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                    .unwrap();
            let mut ctrl = DpAttemptControllerV1::new(
                store,
                anchor,
                creds.clone(),
                CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
            );
            let outcome = ctrl
                .recover_and_reconcile(&peers, None, &TrustPolicy::LegacyPermissive, 1_300)
                .unwrap();
            if idx == 0 {
                let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab) = outcome else {
                    panic!("expected AbandonedNeedsFreshAttempt for legacy DebitDurable, got {outcome:?}");
                };
                assert_eq!(ab.abandoned_attempt_id, aid_dd);
                assert_eq!(ab.debit_authorization.spend_sequence, 1);
                // All transient legacy STDPENC1 cohort & update blobs MUST be purged on abandonment!
                let remaining_enc: Vec<_> = fs::read_dir(auth_dir.join("blobs"))
                    .unwrap()
                    .filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("enc"))
                    .collect();
                assert!(
                    remaining_enc.is_empty(),
                    "legacy STDPENC1 DebitDurable blobs should be purged after abandonment"
                );
            } else {
                assert!(matches!(
                    outcome,
                    DpRecoveryOutcomeV1::Halted(
                        DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy { .. }
                    )
                ));
            }
            let anchor_after =
                FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                    .unwrap()
                    .load_anchor(&domain_hex, creds.public_key_bytes())
                    .unwrap()
                    .unwrap();
            assert_eq!(anchor_after.spend_sequence, 1);
        }

        let _ = fs::remove_dir_all(&base);
    }
}
