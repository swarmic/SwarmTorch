//! Unified Swarm Round Coordinator (`ADR-0023` §1, `P2-07`..`P2-09`, `P2-12`, `W10-01`).
//!
//! Bridges the cryptographic admission gate (`ReplayProtection` + `CohortAllowlist`),
//! `UpdateTransform` audit pipeline, `RobustAggregator` / `WeightingPolicyV1` math,
//! `SwarmModel` / `SwarmOptimizer` / `FitnessFunction` execution, and `DataOpsSession` +
//! physical CAS checkpoint persistence (`blobs/sha256/<digest>`) into a single deterministic,
//! fail-closed round state machine.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use sha2::{Digest, Sha256};
use swarm_torch_core::aggregation::{
    aggregate_with_bucketing_v1, apply_update_transforms, bucket_updates_v1, AggregationBudget,
    BucketExecutionReport, BucketRemainderPolicy, BucketingConfig, CenteredClipping,
    CoordinateMedian, FedAvg, PostBucketingRule, RobustAggregation, RobustAggregator, TrimmedMean,
};
#[cfg(feature = "robust-aggregation")]
use swarm_torch_core::aggregation::{Bulyan, BulyanProfile, Krum};
use swarm_torch_core::compression::{
    compute_commitments_root_v1, derive_context_bound_round_seed_v1, CompressedGradient,
    PreSeedVectorCommitmentV1, SharedSeedBandwidthReportV1, SharedSeedCommitmentMessageV1,
    SharedSeedCoordinateVerifier, SharedSeedOpeningMessageV1, SharedSeedScalingProfile,
    SparseRoundContextV1, SHARED_SEED_SAMPLER_VERSION_V1,
};
use swarm_torch_core::crypto::{
    os_random_32_nonzero, sha256_slices, KeyPair, MessageAuth, SessionHandshakeChallengeV2,
    Signature,
};
use swarm_torch_core::dataops::{
    AuthModeMarker, CacheDecisionV0, SourceDescriptorV0, TransformAuditV0, TrustClass,
};
use swarm_torch_core::observe::{
    AttrMap, AttrValue, EventRecord, MetricRecord, RunEventEmitter, RunId, SpanId, SpanRecord,
    TraceId,
};
use swarm_torch_core::replay::{
    CohortAllowlist, PreparedReplayAdmission, ReplayError, ReplayProtection, ReplayRecordKeyV2,
};
use swarm_torch_core::run_graph::{
    node_def_hash_v1, node_id_from_key, AssetRefV1, CanonParams, ExecutionTrust, NodeV1, OpKind,
};
use swarm_torch_core::traits::{
    FitnessFunction, GradientUpdate, OptimizerStateSnapshotV1, PeerId, SwarmModel, SwarmOptimizer,
    UpdateTransform,
};
use swarm_torch_core::Error as CoreError;
use swarm_torch_models::lora::LoraAdapterPairV1;
use swarm_torch_net::gossip::{
    BundledGossipDeliveryV2, GossipVerifyError, InnerUpdateV2, PayloadKindV1,
};

use crate::artifacts::{
    get_verified_cclip_center_v1, get_verified_checkpoint_model,
    get_verified_historical_anchors_v1, get_verified_optimizer_state_snapshot_v1,
    path_is_present_confined, read_committed_head_v1,
    reconstruct_dp_accountant_from_committed_head, CheckpointContentDigestV1,
    CheckpointRecipeKeyV1, CommittedHeadV1, CoordinatorResumeStateV2, CryptoErrorOrIo,
    DataOpsSession, DpAuthorityBindingModeV1, DpDebitAuthorizationV1, OutputSpec, RestoreModeV1,
    RoundResumeStateV1, RunArtifactBundle, TrustPolicy, COMMITTED_HEAD_SCHEMA_V1,
    COORDINATOR_RESUME_STATE_SCHEMA_V2, DP_LEDGER_REL_PATH, ROUND_RESUME_STATE_SCHEMA_V1,
};
use crate::dp_authority::{
    compute_publication_package_digest_hex, DpAttemptAuthorityStoreV1, DpAttemptControllerV1,
    DpAuthorityError, DpCollectionClockReadingV1, DpCollectionCutoffV1, DpSpendAnchorStoreV1,
    PrivatePublicationPackageV1, PublicationPackageRecoveryV1, ResumedAttemptV1,
    SanitizedAttemptRecoveryV1,
};

/// Domain tag for canonical peer round submission digests (`ADR-0023` §1.3).
pub const PEER_SUBMISSION_DIGEST_DOMAIN_V1: &[u8] = b"swarmtorch.round.submission.v1";

/// Typed update algebra for federated/swarm rounds (`ADR-0023` §1.1, `W10-01`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum UpdateKindV1 {
    /// Multi-step local model delta $\Delta_i = w_i^{\text{local}} - w_{\text{parent}}$,
    /// applied on the coordinator as $w_{\text{candidate}} = w_{\text{parent}} + \eta_{\text{server}} a$
    /// in widened `f64` precision.
    ///
    /// Local `FedProx` proximal regularization ($\frac{\mu}{2}\|w - w_{\text{parent}}\|^2$)
    /// is applied inside the participant's local objective and never double-penalized at the server.
    ModelDeltaV1 {
        /// Server step size $\eta_{\text{server}}$ (default `1.0`).
        server_learning_rate: f32,
    },
    /// Single-step gradient vector $g_i$, applied once on the coordinator via
    /// [`SwarmOptimizer::step`].
    GradientV1,
}

impl Default for UpdateKindV1 {
    fn default() -> Self {
        Self::ModelDeltaV1 {
            server_learning_rate: 1.0,
        }
    }
}

/// Trust-bounded peer weighting policy (`ADR-0023` §1.2, `W10-01`).
///
/// Prevents Byzantine sample-weight spoofing (`reported_examples` inflation) by never
/// trusting wire-reported sample counts in aggregation math.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, Default)]
pub enum WeightingPolicyV1 {
    /// Uniform 1-vote-per-admitted-peer weighting ($\alpha_i = 1 / |S^{(r)}|$).
    ///
    /// Mandatory for all Byzantine-resilient aggregators (`TrimmedMean`, `Median`, `Krum`,
    /// `MultiKrum`, `Bulyan`) and the default for `FedAvg`.
    #[default]
    EqualPeerVote,
    /// Opt-in coordinator-certified dataset weighting for `FedAvg` only.
    ///
    /// Weights are taken strictly from coordinator-trusted registry metadata (`peer_weights`),
    /// capped per peer at `max_weight_share` in `(0.0, 1.0]`, and normalized in `f64` over the
    /// admitted cohort.
    RegistryCertified {
        /// Coordinator-certified dataset weight ($N_k^{\text{reg}} > 0$) per authorized peer.
        peer_weights: BTreeMap<PeerId, u64>,
        /// Upper bound on any single peer's pre-renormalization weight share in `(0.0, 1.0]`.
        max_weight_share: f64,
    },
}

/// Configuration for [`SwarmRoundCoordinator`] (`ADR-0023` §1).
#[derive(Debug, Clone)]
pub struct RoundCoordinatorConfig {
    /// Update algebra (`ModelDeltaV1` default vs. `GradientV1`).
    pub update_kind: UpdateKindV1,
    /// Robust aggregation strategy.
    pub aggregation: RobustAggregation,
    /// Peer weighting policy (`EqualPeerVote` default vs. `RegistryCertified` for `FedAvg`).
    pub weighting_policy: WeightingPolicyV1,
    /// Authorized cohort allowlist.
    pub authorized_cohort: BTreeSet<PeerId>,
    /// Minimum number of non-equivocating admitted peers required to commit a round.
    pub min_quorum: usize,
    /// Maximum allowed round staleness ($r_{\text{current}} - r_{\text{msg}} \le \tau_{\max}$).
    /// Defaults to `0` (strict synchronous round matching).
    pub max_staleness: u64,
    /// Maximum clock skew in seconds for `ReplayProtection`.
    pub max_clock_skew_secs: u32,
}

/// Configuration validation errors for [`RoundCoordinatorConfig`].
#[derive(Debug, Clone, PartialEq)]
pub enum RoundConfigError {
    EmptyCohort,
    CohortTooLarge {
        cohort_len: usize,
        max_cohort_size: usize,
    },
    InvalidQuorum {
        min_quorum: usize,
        cohort_len: usize,
    },
    InvalidServerLearningRate(f32),
    InvalidAggregation(String),
    InvalidClockSkew(u32),
    IncompatibleWeightingPolicy,
    InvalidMaxWeightShare(f64),
    MissingOrZeroCertifiedWeight(PeerId),
    /// Caller requested certified Differential Privacy enforcement before a noise-injecting mechanism (`DpFedAvgV1`) is active (`ST-02`).
    UnsupportedCertifiedDifferentialPrivacy,
}

impl core::fmt::Display for RoundConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyCohort => write!(f, "authorized_cohort must not be empty"),
            Self::CohortTooLarge {
                cohort_len,
                max_cohort_size,
            } => write!(
                f,
                "authorized_cohort size ({cohort_len}) exceeds MAX_COHORT_SIZE ({max_cohort_size})"
            ),
            Self::InvalidQuorum {
                min_quorum,
                cohort_len,
            } => write!(
                f,
                "min_quorum ({min_quorum}) must be in 1..={cohort_len}"
            ),
            Self::InvalidServerLearningRate(lr) => {
                write!(f, "server_learning_rate must be finite and > 0.0, got {lr}")
            }
            Self::InvalidAggregation(detail) => {
                write!(f, "invalid aggregation configuration: {detail}")
            }
            Self::InvalidClockSkew(skew) => {
                write!(f, "max_clock_skew_secs must be >= 1, got {skew}")
            }
            Self::IncompatibleWeightingPolicy => write!(
                f,
                "WeightingPolicyV1::RegistryCertified is only permitted with RobustAggregation::FedAvg"
            ),
            Self::InvalidMaxWeightShare(s) => {
                write!(f, "max_weight_share must be finite and in (0.0, 1.0], got {s}")
            }
            Self::MissingOrZeroCertifiedWeight(peer) => {
                write!(f, "missing or zero certified weight for cohort peer {peer:?}")
            }
            Self::UnsupportedCertifiedDifferentialPrivacy => write!(
                f,
                "certified Differential Privacy enforcement is unsupported in experimental accounting mode"
            ),
        }
    }
}

impl std::error::Error for RoundConfigError {}

impl RoundCoordinatorConfig {
    /// Validate configuration invariants (`ADR-0023` §1.1–1.3, `F2-A`, `M-04`).
    pub fn validate(&self) -> Result<(), RoundConfigError> {
        if self.authorized_cohort.is_empty() {
            return Err(RoundConfigError::EmptyCohort);
        }
        if self.authorized_cohort.len() > swarm_torch_core::aggregation::MAX_COHORT_SIZE {
            return Err(RoundConfigError::CohortTooLarge {
                cohort_len: self.authorized_cohort.len(),
                max_cohort_size: swarm_torch_core::aggregation::MAX_COHORT_SIZE,
            });
        }
        if self.min_quorum == 0 || self.min_quorum > self.authorized_cohort.len() {
            return Err(RoundConfigError::InvalidQuorum {
                min_quorum: self.min_quorum,
                cohort_len: self.authorized_cohort.len(),
            });
        }
        if self.max_clock_skew_secs == 0 {
            return Err(RoundConfigError::InvalidClockSkew(self.max_clock_skew_secs));
        }
        self.aggregation
            .validate()
            .map_err(|e| RoundConfigError::InvalidAggregation(format!("{e:?}")))?;
        if let UpdateKindV1::ModelDeltaV1 {
            server_learning_rate,
        } = self.update_kind
        {
            if !server_learning_rate.is_finite() || server_learning_rate <= 0.0 {
                return Err(RoundConfigError::InvalidServerLearningRate(
                    server_learning_rate,
                ));
            }
        }
        if let WeightingPolicyV1::RegistryCertified {
            ref peer_weights,
            max_weight_share,
        } = self.weighting_policy
        {
            if !matches!(self.aggregation, RobustAggregation::FedAvg) {
                return Err(RoundConfigError::IncompatibleWeightingPolicy);
            }
            if !max_weight_share.is_finite() || max_weight_share <= 0.0 || max_weight_share > 1.0 {
                return Err(RoundConfigError::InvalidMaxWeightShare(max_weight_share));
            }
            for peer in &self.authorized_cohort {
                match peer_weights.get(peer) {
                    Some(&w) if w > 0 => {}
                    _ => return Err(RoundConfigError::MissingOrZeroCertifiedWeight(*peer)),
                }
            }
        }
        Ok(())
    }
}

/// Unverified round submission DTO kept only as a legacy compatibility boundary (`ST-01`).
///
/// [`SwarmRoundCoordinator`] rejects unauthenticated [`PeerRoundSubmissionV1`] inputs fail-closed;
/// callers must deliver signed [`BundledGossipDeliveryV2`] payloads through the 3-stage pipeline
/// (`prepare_verified_delivery` -> [`ExpectedRoundContextV1`] -> [`VerifiedRoundSubmissionV1`]).
#[deprecated(
    note = "unverified ingress DTO; use prepare_verified_delivery -> ExpectedRoundContextV1 -> VerifiedRoundSubmissionV1"
)]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PeerRoundSubmissionV1 {
    /// Run identifier this update is bound to.
    pub run_id: RunId,
    /// Target training round identifier.
    pub round_id: u64,
    /// Expected parent checkpoint content digest for `round_id`.
    pub base_checkpoint_digest: CheckpointContentDigestV1,
    /// Authenticated sender `PeerId`.
    pub sender: PeerId,
    /// Monotonic replay sequence number.
    pub sequence: u64,
    /// Sender timestamp in Unix seconds (for `ReplayProtection`).
    pub timestamp_secs: u64,
    /// Update kind (`ModelDeltaV1` or `GradientV1`).
    pub update_kind: UpdateKindV1,
    /// Flat parameter delta or gradient coordinates.
    pub values: Vec<f32>,
    /// Advisory wire-reported example count (logged for telemetry only; never trusted for weights).
    pub reported_examples: Option<u64>,
}

#[allow(deprecated)]
impl PeerRoundSubmissionV1 {
    /// Compute the canonical SHA-256 digest of this submission's round-bound payload.
    pub fn canonical_payload_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(PEER_SUBMISSION_DIGEST_DOMAIN_V1);
        hasher.update(self.run_id.as_bytes());
        hasher.update(self.round_id.to_le_bytes());
        hasher.update(self.base_checkpoint_digest.as_bytes());
        hasher.update(self.sender.as_bytes());
        let kind_tag: u8 = match self.update_kind {
            UpdateKindV1::ModelDeltaV1 { .. } => 1,
            UpdateKindV1::GradientV1 => 2,
        };
        hasher.update([kind_tag]);
        hasher.update((self.values.len() as u64).to_le_bytes());
        for &v in &self.values {
            hasher.update(v.to_bits().to_le_bytes());
        }
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest[..]);
        out
    }
}

/// Compression schema version `0`: raw contiguous little-endian `f32` coordinates (`num_elements * 4` bytes).
pub const COMPRESSION_SCHEMA_DENSE_F32_LE_V1: u16 = 0;
/// Compression schema version `1`: JSON-serialized [`CompressedGradient`] (`swarm-torch-core`).
pub const COMPRESSION_SCHEMA_COMPRESSED_GRADIENT_V1: u16 = 1;
/// Compression schema version `2`: JSON-serialized [`LoraAdapterPairV1`] (`swarm-torch-models`).
pub const COMPRESSION_SCHEMA_LORA_PAIR_V1: u16 = 2;
/// Compression schema version `3`: Postcard-serialized [`SharedSeedCommitmentMessageV1`] (`ST-12`).
pub const COMPRESSION_SCHEMA_SHARED_SEED_COMMITMENT_V1: u16 = 3;
/// Compression schema version `4`: Postcard-serialized [`SharedSeedOpeningMessageV1`] (`ST-12`).
pub const COMPRESSION_SCHEMA_SHARED_SEED_OPENING_V1: u16 = 4;

const ROUND_SUBMISSION_DIGEST_DOMAIN_V2: &[u8] = b"swarmtorch.round.submission.v2";
const CONTEXT_POLICY_DIGEST_DOMAIN_V1: &[u8] = b"swarmtorch.coordinator.policy.v1";
const SPARSE_COMMITMENT_DIGEST_DOMAIN_V1: &[u8] = b"swarmtorch.round.sparse_commitment.v1";
const SPARSE_OPENING_DIGEST_DOMAIN_V1: &[u8] = b"swarmtorch.round.sparse_opening.v1";

/// Encode a dense `f32` slice into canonical little-endian bytes (`compression_schema_version = 0`).
pub fn encode_dense_update_payload_v2(values: &[f32]) -> Result<Vec<u8>, RoundError> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(4));
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(RoundError::NonFiniteInput {
                sender: PeerId::new([0u8; 32]),
                coord_index: idx,
            });
        }
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Encode a [`CompressedGradient`] for [`InnerUpdateV2`] (`compression_schema_version = 1`).
pub fn encode_compressed_update_payload_v2(
    compressed: &CompressedGradient,
) -> Result<Vec<u8>, RoundError> {
    compressed
        .validate_shape_and_bounds(swarm_torch_core::compression::DEFAULT_MAX_COMPRESSION_ELEMENTS)
        .map_err(|e| {
            RoundError::InvalidWirePayload(format!("invalid compressed gradient: {e:?}"))
        })?;
    serde_json::to_vec(compressed).map_err(|e| {
        RoundError::InvalidWirePayload(format!("failed to serialize compressed gradient: {e}"))
    })
}

/// Encode a validated [`LoraAdapterPairV1`] for [`InnerUpdateV2`] (`compression_schema_version = 2`).
pub fn encode_lora_update_payload_v2(pair: &LoraAdapterPairV1) -> Result<Vec<u8>, RoundError> {
    let _ = LoraAdapterPairV1::try_new(
        pair.descriptor.clone(),
        pair.d_in,
        pair.d_out,
        pair.a_weights.clone(),
        pair.b_weights.clone(),
    )
    .map_err(|e| RoundError::InvalidWirePayload(format!("invalid LoRA adapter pair: {e:?}")))?;
    serde_json::to_vec(pair).map_err(|e| {
        RoundError::InvalidWirePayload(format!("failed to serialize LoRA adapter pair: {e}"))
    })
}

/// Encode a Phase-1 [`SharedSeedCommitmentMessageV1`] for [`InnerUpdateV2`]
/// (`compression_schema_version = 3`, `ST-12`).
pub fn encode_shared_seed_commitment_payload_v2(
    msg: &SharedSeedCommitmentMessageV1,
) -> Result<Vec<u8>, RoundError> {
    msg.to_bytes().map_err(|e| {
        RoundError::InvalidWirePayload(format!("failed to serialize sparse commitment: {e:?}"))
    })
}

/// Encode a Phase-2 [`SharedSeedOpeningMessageV1`] for [`InnerUpdateV2`]
/// (`compression_schema_version = 4`, `ST-12`).
pub fn encode_shared_seed_opening_payload_v2(
    msg: &SharedSeedOpeningMessageV1,
) -> Result<Vec<u8>, RoundError> {
    msg.to_bytes().map_err(|e| {
        RoundError::InvalidWirePayload(format!("failed to serialize sparse opening: {e:?}"))
    })
}

/// Current phase of an active two-phase collective `SharedSeedSparse` round (`ST-12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseRoundPhaseV1 {
    /// Context published; collecting authenticated Phase-1 pre-seed Merkle commitments.
    CollectingCommitments,
    /// `commitments_root` frozen and collective `shared_round_seed` derived from verified beacon;
    /// collecting authenticated Phase-2 projected openings on common support $S_{\text{round}}$.
    CollectingOpenings,
}

/// Cryptographic policy governing the post-commitment beacon reveal in two-phase `SharedSeedSparse`
/// (`ST-12`). Prevents seed grinding after Phase-1 commitments close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseBeaconPolicyV1 {
    /// Pre-committed SHA-256 hash lock published before Phase-1 commitments open.
    PrecommittedHashLock { commitment_digest: [u8; 32] },
    /// Designated Ed25519 beacon signer endorsing `(context_digest, commitments_root, beacon_r)`.
    Ed25519TranscriptBeacon { beacon_public_key: [u8; 32] },
}

impl SparseBeaconPolicyV1 {
    /// Domain separation tag for [`Self::precommit_digest`].
    pub const BEACON_COMMIT_DOMAIN_V1: &[u8] = b"swarmtorch.sparse_round.beacon_commit.v1";
    /// Domain separation tag for [`Self::sign_transcript_beacon`].
    pub const BEACON_SIG_DOMAIN_V1: &[u8] = b"swarmtorch.sparse_round.beacon_sig.v1";

    /// Compute the canonical pre-commitment digest binding `(swarm_instance_id, run_id, round_id, beacon_r)`.
    pub fn precommit_digest(
        swarm_instance_id: &[u8; 16],
        run_id: RunId,
        round_id: u64,
        beacon_r: &[u8; 32],
    ) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(Self::BEACON_COMMIT_DOMAIN_V1);
        hasher.update(swarm_instance_id);
        hasher.update(run_id.as_bytes());
        hasher.update(round_id.to_le_bytes());
        hasher.update(beacon_r);
        hasher.finalize().into()
    }

    fn transcript_digest(
        context_digest: &[u8; 32],
        commitments_root: &[u8; 32],
        beacon_r: &[u8; 32],
    ) -> [u8; 32] {
        sha256_slices(&[
            Self::BEACON_SIG_DOMAIN_V1,
            context_digest,
            commitments_root,
            beacon_r,
        ])
    }

    /// Sign a post-commitment beacon transcript using an Ed25519 [`MessageAuth`].
    pub fn sign_transcript_beacon(
        auth: &MessageAuth,
        context_digest: &[u8; 32],
        commitments_root: &[u8; 32],
        beacon_r: &[u8; 32],
    ) -> Signature {
        let digest = Self::transcript_digest(context_digest, commitments_root, beacon_r);
        auth.sign_prehashed_domain(Self::BEACON_SIG_DOMAIN_V1, &digest)
    }
}

/// Post-commitment randomness beacon reveal verified against [`SparseBeaconPolicyV1`] (`ST-12`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseBeaconRevealV1 {
    /// 32-byte post-commitment beacon entropy mixed into `derive_context_bound_round_seed_v1`.
    pub beacon_r: [u8; 32],
    /// Optional 64-byte Ed25519 signature required by [`SparseBeaconPolicyV1::Ed25519TranscriptBeacon`].
    pub signature: Option<[u8; 64]>,
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    use subtle::ConstantTimeEq;
    bool::from(a.ct_eq(b))
}

impl SparseBeaconRevealV1 {
    /// Verify this beacon reveal against `policy` before freezing the collective round seed.
    pub fn verify(
        &self,
        policy: &SparseBeaconPolicyV1,
        swarm_instance_id: &[u8; 16],
        run_id: RunId,
        round_id: u64,
        context_digest: &[u8; 32],
        commitments_root: &[u8; 32],
    ) -> Result<(), RoundError> {
        match policy {
            SparseBeaconPolicyV1::PrecommittedHashLock { commitment_digest } => {
                let actual = SparseBeaconPolicyV1::precommit_digest(
                    swarm_instance_id,
                    run_id,
                    round_id,
                    &self.beacon_r,
                );
                if !ct_eq_32(&actual, commitment_digest) {
                    return Err(RoundError::InvalidWirePayload(
                        "sparse round beacon pre-commitment verification failed".to_string(),
                    ));
                }
                Ok(())
            }
            SparseBeaconPolicyV1::Ed25519TranscriptBeacon { beacon_public_key } => {
                let sig_bytes = self.signature.ok_or_else(|| {
                    RoundError::InvalidWirePayload(
                        "missing Ed25519 beacon signature for Ed25519TranscriptBeacon".to_string(),
                    )
                })?;
                let sig = Signature::from_bytes(sig_bytes);
                let digest = SparseBeaconPolicyV1::transcript_digest(
                    context_digest,
                    commitments_root,
                    &self.beacon_r,
                );
                MessageAuth::verify_prehashed_domain(
                    beacon_public_key,
                    SparseBeaconPolicyV1::BEACON_SIG_DOMAIN_V1,
                    &digest,
                    &sig,
                )
                .map_err(|_| {
                    RoundError::InvalidWirePayload(
                        "sparse round beacon Ed25519 signature verification failed".to_string(),
                    )
                })
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn canonical_sparse_commitment_digest_v2(
    swarm_instance_id: &[u8; 16],
    run_id: RunId,
    round_id: u64,
    base_checkpoint_digest: &CheckpointContentDigestV1,
    context_policy_digest: &[u8; 32],
    sender: PeerId,
    msg: &SharedSeedCommitmentMessageV1,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(SPARSE_COMMITMENT_DIGEST_DOMAIN_V1);
    hasher.update(swarm_instance_id);
    hasher.update(run_id.as_bytes());
    hasher.update(round_id.to_le_bytes());
    hasher.update(base_checkpoint_digest.as_bytes());
    hasher.update(context_policy_digest);
    hasher.update(sender.as_bytes());
    hasher.update(msg.context_digest);
    hasher.update(msg.commitment.original_len.to_le_bytes());
    hasher.update(msg.commitment.merkle_root);
    hasher.finalize().into()
}

#[allow(clippy::too_many_arguments)]
fn canonical_sparse_opening_digest_v2(
    swarm_instance_id: &[u8; 16],
    run_id: RunId,
    round_id: u64,
    base_checkpoint_digest: &CheckpointContentDigestV1,
    context_policy_digest: &[u8; 32],
    sender: PeerId,
    msg: &SharedSeedOpeningMessageV1,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(SPARSE_OPENING_DIGEST_DOMAIN_V1);
    hasher.update(swarm_instance_id);
    hasher.update(run_id.as_bytes());
    hasher.update(round_id.to_le_bytes());
    hasher.update(base_checkpoint_digest.as_bytes());
    hasher.update(context_policy_digest);
    hasher.update(sender.as_bytes());
    hasher.update(msg.context_digest);
    hasher.update(msg.commitments_root);
    hasher.update(msg.shared_round_seed);
    hasher.update(msg.payload.original_len.to_le_bytes());
    hasher.update(msg.payload.k.to_le_bytes());
    hasher.update((msg.payload.values.len() as u64).to_le_bytes());
    for &v in &msg.payload.values {
        hasher.update(f32_canonical_bits(v).to_le_bytes());
    }
    hasher.finalize().into()
}

#[inline]
fn f32_canonical_bits(v: f32) -> u32 {
    if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

#[allow(clippy::too_many_arguments)]
fn canonical_dense_submission_digest_v2(
    swarm_instance_id: &[u8; 16],
    run_id: RunId,
    round_id: u64,
    base_checkpoint_digest: &CheckpointContentDigestV1,
    context_policy_digest: &[u8; 32],
    sender: PeerId,
    payload_kind: PayloadKindV1,
    values: &[f32],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(ROUND_SUBMISSION_DIGEST_DOMAIN_V2);
    hasher.update(swarm_instance_id);
    hasher.update(run_id.as_bytes());
    hasher.update(round_id.to_le_bytes());
    hasher.update(base_checkpoint_digest.as_bytes());
    hasher.update(context_policy_digest);
    hasher.update(sender.as_bytes());
    hasher.update([payload_kind as u8]);
    hasher.update((values.len() as u64).to_le_bytes());
    for &v in values {
        hasher.update(f32_canonical_bits(v).to_le_bytes());
    }
    hasher.finalize().into()
}

#[allow(clippy::too_many_arguments)]
fn canonical_lora_submission_digest_v2(
    swarm_instance_id: &[u8; 16],
    run_id: RunId,
    round_id: u64,
    base_checkpoint_digest: &CheckpointContentDigestV1,
    context_policy_digest: &[u8; 32],
    sender: PeerId,
    pair: &LoraAdapterPairV1,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"swarmtorch.lora.submission.v1");
    hasher.update(swarm_instance_id);
    hasher.update(run_id.as_bytes());
    hasher.update(round_id.to_le_bytes());
    hasher.update(base_checkpoint_digest.as_bytes());
    hasher.update(context_policy_digest);
    hasher.update(sender.as_bytes());
    for s in [
        pair.descriptor.target_module.as_str(),
        pair.descriptor.tensor_a_name.as_str(),
        pair.descriptor.tensor_b_name.as_str(),
    ] {
        hasher.update((s.len() as u64).to_le_bytes());
        hasher.update(s.as_bytes());
    }
    hasher.update(pair.descriptor.rank.to_le_bytes());
    hasher.update(f32_canonical_bits(pair.descriptor.alpha).to_le_bytes());
    hasher.update((pair.d_in as u64).to_le_bytes());
    hasher.update((pair.d_out as u64).to_le_bytes());
    for slice in [&pair.a_weights, &pair.b_weights] {
        hasher.update((slice.len() as u64).to_le_bytes());
        for &v in slice {
            hasher.update(f32_canonical_bits(v).to_le_bytes());
        }
    }
    hasher.finalize().into()
}

fn check_update_kind_compatible(
    expected: UpdateKindV1,
    kind: PayloadKindV1,
) -> Result<(), RoundError> {
    match (expected, kind) {
        (UpdateKindV1::ModelDeltaV1 { .. }, PayloadKindV1::ModelDeltaV1)
        | (UpdateKindV1::GradientV1, PayloadKindV1::GradientV1) => Ok(()),
        (UpdateKindV1::ModelDeltaV1 { .. }, PayloadKindV1::GradientV1) => {
            Err(RoundError::UpdateKindMismatch {
                expected,
                got: UpdateKindV1::GradientV1,
            })
        }
        (UpdateKindV1::GradientV1, PayloadKindV1::ModelDeltaV1) => {
            Err(RoundError::UpdateKindMismatch {
                expected,
                got: UpdateKindV1::ModelDeltaV1 {
                    server_learning_rate: 1.0,
                },
            })
        }
        (_, PayloadKindV1::Ef21InnovationV1) => Err(RoundError::InvalidWirePayload(
            "EF21 innovation payload is unsupported on dense/LoRA coordinator ingress".to_string(),
        )),
        (_, PayloadKindV1::SharedSeedCommitmentV1 | PayloadKindV1::SharedSeedOpeningV1) => {
            Err(RoundError::InvalidWirePayload(
                "two-phase SharedSeedSparse payload must enter the sparse submission pipeline"
                    .to_string(),
            ))
        }
    }
}

#[derive(Debug, Clone)]
enum PreparedPayloadV2 {
    Dense {
        values: Vec<f32>,
        canonical_payload_digest: [u8; 32],
    },
    Lora {
        pair: LoraAdapterPairV1,
        canonical_payload_digest: [u8; 32],
    },
    SparseCommitment {
        msg: SharedSeedCommitmentMessageV1,
        canonical_payload_digest: [u8; 32],
        wire_bytes: usize,
    },
    SparseOpening {
        msg: SharedSeedOpeningMessageV1,
        canonical_payload_digest: [u8; 32],
        wire_bytes: usize,
    },
}

/// Stage A output: cryptographically authenticated, payload-decoded submission holding
/// a read-only [`PreparedReplayAdmission`] proof (`ST-01`, `ST-03`).
///
/// Producing [`PreparedSubmissionV1`] performs zero mutation to coordinator or replay state.
#[derive(Debug)]
pub struct PreparedSubmissionV1 {
    sender: PeerId,
    swarm_instance_id: [u8; 16],
    run_id: RunId,
    round_id: u64,
    base_checkpoint_digest: CheckpointContentDigestV1,
    context_policy_digest: [u8; 32],
    payload_kind: PayloadKindV1,
    reported_examples: Option<u64>,
    payload: PreparedPayloadV2,
    replay_admission: PreparedReplayAdmission,
}

impl PreparedSubmissionV1 {
    /// Authenticated sender `PeerId` derived from Ed25519 public key.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Swarm deployment/cohort instance identifier carried inside the signed inner update.
    pub const fn swarm_instance_id(&self) -> [u8; 16] {
        self.swarm_instance_id
    }

    /// Run identifier bound inside both the wrapper and inner update.
    pub const fn run_id(&self) -> RunId {
        self.run_id
    }

    /// Round identifier bound inside both the wrapper and inner update.
    pub const fn round_id(&self) -> u64 {
        self.round_id
    }

    /// Parent checkpoint content digest bound inside the signed inner update.
    pub const fn base_checkpoint_digest(&self) -> CheckpointContentDigestV1 {
        self.base_checkpoint_digest
    }

    /// Context/aggregation policy digest bound inside the signed inner update.
    pub const fn context_policy_digest(&self) -> [u8; 32] {
        self.context_policy_digest
    }

    /// Payload kind discriminator bound inside the signed inner update.
    pub const fn payload_kind(&self) -> PayloadKindV1 {
        self.payload_kind
    }

    /// Advisory reported local example count (telemetry only).
    pub const fn reported_examples(&self) -> Option<u64> {
        self.reported_examples
    }

    /// Authenticated delivery sequence number.
    pub fn sequence(&self) -> u64 {
        self.replay_admission.sequence()
    }

    /// Authenticated delivery timestamp in Unix seconds.
    pub fn timestamp_secs(&self) -> u32 {
        self.replay_admission.timestamp()
    }

    /// Receiver-bound v2 session identifier validated during Stage A.
    pub fn session_id(&self) -> Option<[u8; 32]> {
        self.replay_admission.session_id()
    }
}

#[derive(Debug, Clone)]
struct ExpectedSparseRoundSnapshotV1 {
    context: SparseRoundContextV1,
    context_digest: [u8; 32],
    phase: SparseRoundPhaseV1,
    committed_roots: BTreeMap<PeerId, PreSeedVectorCommitmentV1>,
    verifier: Option<SharedSeedCoordinateVerifier>,
}

/// Originating coordinator identity & policy binding stamped into [`ExpectedRoundContextV1`] and
/// every Stage B / Stage C submission proof token (`Plan Addendum #5.1`, `Wave 17B-3`).
///
/// Prevents a proof token minted by Coordinator A (even with matching generation and round counters)
/// from being accepted by Coordinator B or across mutated policy contexts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoordinatorOriginContextV1 {
    /// Swarm deployment / cohort instance identifier.
    pub swarm_instance_id: [u8; 16],
    /// Bound training run identifier.
    pub run_id: RunId,
    /// Canonical coordinator policy digest at validation time.
    pub policy_digest: [u8; 32],
    /// Per-instance OS CSPRNG coordinator token unique to this live coordinator instance.
    pub coordinator_instance_token: [u8; 32],
}

/// Immutable coordinator context snapshot used in Stage B to validate [`PreparedSubmissionV1`]
/// with zero mutation to coordinator or replay state (`ST-01`).
#[derive(Debug, Clone)]
pub struct ExpectedRoundContextV1 {
    origin_context: CoordinatorOriginContextV1,
    swarm_instance_id: [u8; 16],
    coordinator_peer_id: PeerId,
    run_id: RunId,
    active_round_id: u64,
    max_staleness: u64,
    accepted_parent_digest: CheckpointContentDigestV1,
    historical_digests_snapshot: BTreeMap<u64, CheckpointContentDigestV1>,
    historical_anchor_rounds: BTreeSet<u64>,
    expected_update_kind: UpdateKindV1,
    expected_param_count: usize,
    cohort_allowlist_snapshot: BTreeSet<PeerId>,
    equivocated_snapshot: BTreeSet<PeerId>,
    context_policy_digest: [u8; 32],
    fedasync_policy: Option<swarm_torch_core::aggregation::FedAsyncStalenessDescriptorV1>,
    coordinator_generation: u64,
    active_sparse_round: Option<ExpectedSparseRoundSnapshotV1>,
    dp_certified_subsampling_q: Option<f64>,
    dp_sampled_cohort_snapshot: Option<BTreeSet<PeerId>>,
}

impl ExpectedRoundContextV1 {
    /// Originating coordinator identity and policy binding stamped into all Stage B outputs.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Expected swarm instance identifier.
    pub const fn swarm_instance_id(&self) -> [u8; 16] {
        self.swarm_instance_id
    }

    /// Coordinator local recipient `PeerId`.
    pub const fn coordinator_peer_id(&self) -> PeerId {
        self.coordinator_peer_id
    }

    /// Bound training/coordination run identifier.
    pub const fn run_id(&self) -> RunId {
        self.run_id
    }

    /// Active target round identifier when this snapshot was taken.
    pub const fn active_round_id(&self) -> u64 {
        self.active_round_id
    }

    /// Active checkpoint digest expected for `active_round_id`.
    pub const fn accepted_parent_digest(&self) -> CheckpointContentDigestV1 {
        self.accepted_parent_digest
    }

    /// Context/aggregation policy digest expected on signed v2 updates.
    pub const fn context_policy_digest(&self) -> [u8; 32] {
        self.context_policy_digest
    }

    /// Monotonic coordinator generation when this context was exported.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    fn check_not_equivocated(&self, sender: PeerId) -> Result<(), RoundError> {
        if self.equivocated_snapshot.contains(&sender) {
            return Err(RoundError::EquivocationRejected {
                sender,
                round_id: self.active_round_id,
            });
        }
        Ok(())
    }

    fn validate_common_context(&self, prepared: &PreparedSubmissionV1) -> Result<(), RoundError> {
        if prepared.swarm_instance_id != self.swarm_instance_id {
            return Err(RoundError::SwarmInstanceMismatch {
                expected: self.swarm_instance_id,
                got: prepared.swarm_instance_id,
            });
        }
        if prepared.run_id != self.run_id {
            return Err(RoundError::RunIdMismatch {
                expected: self.run_id,
                got: prepared.run_id,
            });
        }
        if prepared.context_policy_digest != self.context_policy_digest {
            return Err(RoundError::ContextPolicyDigestMismatch {
                expected: self.context_policy_digest,
                got: prepared.context_policy_digest,
            });
        }
        if !self.cohort_allowlist_snapshot.contains(&prepared.sender) {
            return Err(RoundError::UnauthorizedPeer(prepared.sender));
        }
        if !prepared.replay_admission.is_v2() || prepared.replay_admission.session_id().is_none() {
            return Err(RoundError::ReplayRejected(ReplayError::RecoveryRequired {
                peer: prepared.sender,
                current_epoch: 0,
                requested_epoch: 1,
            }));
        }
        self.check_not_equivocated(prepared.sender)?;
        Ok(())
    }

    /// Stage B (synchronous/bounded-staleness round): validate `prepared` against this immutable
    /// round context with zero state mutation (`ST-01`).
    pub fn validate_sync_submission(
        &self,
        prepared: PreparedSubmissionV1,
    ) -> Result<ValidatedRoundSubmissionV1, RoundError> {
        self.validate_common_context(&prepared)?;
        if self.active_sparse_round.is_some() {
            return Err(RoundError::InvalidWirePayload(
                "dense update submission is disallowed while a two-phase SharedSeedSparse round is active"
                    .to_string(),
            ));
        }
        if let Some(q) = self.dp_certified_subsampling_q {
            match self.dp_sampled_cohort_snapshot.as_ref() {
                Some(sampled) => {
                    if !sampled.contains(&prepared.sender) {
                        return Err(RoundError::DpPeerNotSampled {
                            peer: prepared.sender,
                            round_id: self.active_round_id,
                        });
                    }
                }
                None => {
                    if q < 1.0 {
                        return Err(RoundError::DpCohortNotSampled {
                            round_id: self.active_round_id,
                        });
                    }
                }
            }
        }

        if prepared.round_id == 0 {
            return Err(RoundError::StaleRoundRejected {
                submission_round: 0,
                current_round: self.active_round_id,
                max_staleness: self.max_staleness,
            });
        }
        if prepared.round_id > self.active_round_id {
            return Err(RoundError::FutureRoundRejected {
                submission_round: prepared.round_id,
                current_round: self.active_round_id,
            });
        }
        let staleness = self.active_round_id - prepared.round_id;
        if staleness > self.max_staleness {
            return Err(RoundError::StaleRoundRejected {
                submission_round: prepared.round_id,
                current_round: self.active_round_id,
                max_staleness: self.max_staleness,
            });
        }

        let expected_base = if staleness == 0 {
            self.accepted_parent_digest
        } else {
            let prev_round = prepared.round_id.saturating_sub(1);
            self.historical_digests_snapshot
                .get(&prev_round)
                .copied()
                .ok_or(RoundError::StaleAnchorEvicted {
                    base_round: prev_round,
                    current_round: self.active_round_id,
                })?
        };
        if prepared.base_checkpoint_digest != expected_base {
            return Err(RoundError::BaseCheckpointMismatch {
                expected: expected_base,
                got: prepared.base_checkpoint_digest,
            });
        }

        check_update_kind_compatible(self.expected_update_kind, prepared.payload_kind)?;

        let (values, canonical_payload_digest) = match prepared.payload {
            PreparedPayloadV2::Dense {
                values,
                canonical_payload_digest,
            } => (values, canonical_payload_digest),
            PreparedPayloadV2::Lora { .. } => {
                return Err(RoundError::InvalidWirePayload(
                    "LoRA adapter payload must use validate_lora_submission".to_string(),
                ));
            }
            PreparedPayloadV2::SparseCommitment { .. }
            | PreparedPayloadV2::SparseOpening { .. } => {
                return Err(RoundError::InvalidWirePayload(
                    "two-phase SharedSeedSparse payload cannot enter dense validate_sync_submission"
                        .to_string(),
                ));
            }
        };
        if values.len() != self.expected_param_count {
            return Err(RoundError::DimensionMismatch {
                expected: self.expected_param_count,
                got: values.len(),
            });
        }

        Ok(ValidatedRoundSubmissionV1 {
            origin_context: self.origin_context,
            coordinator_generation: self.coordinator_generation,
            target_round_id: self.active_round_id,
            sender: prepared.sender,
            canonical_payload_digest,
            values,
            reported_examples: prepared.reported_examples,
            replay_admission: prepared.replay_admission,
        })
    }

    /// Stage B (`FedAsync`): validate a bounded-staleness asynchronous update against retained
    /// historical anchors with zero state mutation (`ST-01`).
    pub fn validate_fedasync_submission(
        &self,
        prepared: PreparedSubmissionV1,
    ) -> Result<ValidatedFedAsyncSubmissionV1, RoundError> {
        if self.dp_certified_subsampling_q.is_some() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        let policy = self
            .fedasync_policy
            .ok_or(RoundError::Aggregation(CoreError::InvalidThreshold))?;
        self.validate_common_context(&prepared)?;
        if self.active_sparse_round.is_some() {
            return Err(RoundError::InvalidWirePayload(
                "FedAsync submission is disallowed while a two-phase SharedSeedSparse round is active"
                    .to_string(),
            ));
        }

        if !matches!(self.expected_update_kind, UpdateKindV1::ModelDeltaV1 { .. })
            || prepared.payload_kind != PayloadKindV1::ModelDeltaV1
        {
            check_update_kind_compatible(self.expected_update_kind, prepared.payload_kind)?;
            return Err(RoundError::UpdateKindMismatch {
                expected: self.expected_update_kind,
                got: UpdateKindV1::GradientV1,
            });
        }

        let latest_committed = self.active_round_id.saturating_sub(1);
        if prepared.round_id > latest_committed {
            return Err(RoundError::FutureRoundRejected {
                submission_round: prepared.round_id,
                current_round: latest_committed,
            });
        }
        let staleness = latest_committed - prepared.round_id;
        let max_stale = policy.max_staleness_rounds.min(self.max_staleness);
        if staleness > max_stale {
            return Err(RoundError::StaleRoundRejected {
                submission_round: prepared.round_id,
                current_round: latest_committed,
                max_staleness: max_stale,
            });
        }

        let expected_base = self
            .historical_digests_snapshot
            .get(&prepared.round_id)
            .copied()
            .filter(|_| self.historical_anchor_rounds.contains(&prepared.round_id))
            .ok_or(RoundError::StaleAnchorEvicted {
                base_round: prepared.round_id,
                current_round: latest_committed,
            })?;
        if prepared.base_checkpoint_digest != expected_base {
            return Err(RoundError::BaseCheckpointMismatch {
                expected: expected_base,
                got: prepared.base_checkpoint_digest,
            });
        }

        let values = match prepared.payload {
            PreparedPayloadV2::Dense { values, .. } => values,
            PreparedPayloadV2::Lora { .. }
            | PreparedPayloadV2::SparseCommitment { .. }
            | PreparedPayloadV2::SparseOpening { .. } => {
                return Err(RoundError::InvalidWirePayload(
                    "LoRA/SharedSeedSparse payload is unsupported in dense FedAsync step"
                        .to_string(),
                ));
            }
        };
        if values.len() != self.expected_param_count {
            return Err(RoundError::DimensionMismatch {
                expected: self.expected_param_count,
                got: values.len(),
            });
        }

        Ok(ValidatedFedAsyncSubmissionV1 {
            origin_context: self.origin_context,
            coordinator_generation: self.coordinator_generation,
            base_round_id: prepared.round_id,
            sender: prepared.sender,
            values,
            replay_admission: prepared.replay_admission,
        })
    }

    /// Stage B (LoRA/FLoRA cohort): validate a prepared LoRA adapter pair against the active round
    /// context with zero state mutation (`ST-01`).
    pub fn validate_lora_submission(
        &self,
        prepared: PreparedSubmissionV1,
    ) -> Result<ValidatedLoraSubmissionV1, RoundError> {
        if self.dp_certified_subsampling_q.is_some() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        self.validate_common_context(&prepared)?;
        if self.active_sparse_round.is_some() {
            return Err(RoundError::InvalidWirePayload(
                "LoRA submission is disallowed while a two-phase SharedSeedSparse round is active"
                    .to_string(),
            ));
        }

        if prepared.round_id == 0 {
            return Err(RoundError::StaleRoundRejected {
                submission_round: 0,
                current_round: self.active_round_id,
                max_staleness: 0,
            });
        }
        if prepared.round_id > self.active_round_id {
            return Err(RoundError::FutureRoundRejected {
                submission_round: prepared.round_id,
                current_round: self.active_round_id,
            });
        }
        if prepared.round_id < self.active_round_id {
            return Err(RoundError::StaleRoundRejected {
                submission_round: prepared.round_id,
                current_round: self.active_round_id,
                max_staleness: 0,
            });
        }
        if prepared.base_checkpoint_digest != self.accepted_parent_digest {
            return Err(RoundError::BaseCheckpointMismatch {
                expected: self.accepted_parent_digest,
                got: prepared.base_checkpoint_digest,
            });
        }
        if prepared.payload_kind != PayloadKindV1::ModelDeltaV1 {
            return Err(RoundError::InvalidWirePayload(
                "LoRA adapter submissions require PayloadKindV1::ModelDeltaV1".to_string(),
            ));
        }

        let (pair, canonical_payload_digest) = match prepared.payload {
            PreparedPayloadV2::Lora {
                pair,
                canonical_payload_digest,
            } => (pair, canonical_payload_digest),
            PreparedPayloadV2::Dense { .. }
            | PreparedPayloadV2::SparseCommitment { .. }
            | PreparedPayloadV2::SparseOpening { .. } => {
                return Err(RoundError::InvalidWirePayload(
                    "dense/SharedSeedSparse payload cannot enter validate_lora_submission"
                        .to_string(),
                ));
            }
        };

        Ok(ValidatedLoraSubmissionV1 {
            origin_context: self.origin_context,
            coordinator_generation: self.coordinator_generation,
            round_id: prepared.round_id,
            sender: prepared.sender,
            canonical_payload_digest,
            pair,
            replay_admission: prepared.replay_admission,
        })
    }

    fn validate_sparse_round_header(
        &self,
        prepared: &PreparedSubmissionV1,
    ) -> Result<&ExpectedSparseRoundSnapshotV1, RoundError> {
        if self.dp_certified_subsampling_q.is_some() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        self.validate_common_context(prepared)?;

        if prepared.round_id == 0 {
            return Err(RoundError::StaleRoundRejected {
                submission_round: 0,
                current_round: self.active_round_id,
                max_staleness: 0,
            });
        }
        if prepared.round_id > self.active_round_id {
            return Err(RoundError::FutureRoundRejected {
                submission_round: prepared.round_id,
                current_round: self.active_round_id,
            });
        }
        if prepared.round_id < self.active_round_id {
            return Err(RoundError::StaleRoundRejected {
                submission_round: prepared.round_id,
                current_round: self.active_round_id,
                max_staleness: 0,
            });
        }
        if prepared.base_checkpoint_digest != self.accepted_parent_digest {
            return Err(RoundError::BaseCheckpointMismatch {
                expected: self.accepted_parent_digest,
                got: prepared.base_checkpoint_digest,
            });
        }

        let sparse = self.active_sparse_round.as_ref().ok_or_else(|| {
            RoundError::InvalidWirePayload(
                "no two-phase SharedSeedSparse round is active".to_string(),
            )
        })?;
        if !sparse.context.frozen_roster.contains(&prepared.sender) {
            return Err(RoundError::UnauthorizedPeer(prepared.sender));
        }
        Ok(sparse)
    }

    /// Stage B (two-phase `SharedSeedSparse` Phase 1): validate an authenticated pre-seed Merkle
    /// commitment against the active frozen context with zero state mutation (`ST-12`).
    pub fn validate_sparse_commitment_submission(
        &self,
        prepared: PreparedSubmissionV1,
    ) -> Result<ValidatedSparseCommitmentV1, RoundError> {
        let sparse = self.validate_sparse_round_header(&prepared)?;
        if sparse.phase != SparseRoundPhaseV1::CollectingCommitments {
            return Err(RoundError::InvalidWirePayload(
                "Phase-1 commitment window is closed for the active sparse round".to_string(),
            ));
        }
        if prepared.payload_kind != PayloadKindV1::SharedSeedCommitmentV1 {
            return Err(RoundError::InvalidWirePayload(
                "expected PayloadKindV1::SharedSeedCommitmentV1".to_string(),
            ));
        }
        let (msg, canonical_payload_digest, wire_bytes) = match prepared.payload {
            PreparedPayloadV2::SparseCommitment {
                msg,
                canonical_payload_digest,
                wire_bytes,
            } => (msg, canonical_payload_digest, wire_bytes),
            _ => {
                return Err(RoundError::InvalidWirePayload(
                    "non-commitment payload cannot enter validate_sparse_commitment_submission"
                        .to_string(),
                ));
            }
        };
        if msg.context_digest != sparse.context_digest {
            return Err(RoundError::InvalidWirePayload(
                "SharedSeedCommitmentMessageV1 context_digest mismatch".to_string(),
            ));
        }
        if msg.commitment.original_len != sparse.context.original_len {
            return Err(RoundError::DimensionMismatch {
                expected: sparse.context.original_len as usize,
                got: msg.commitment.original_len as usize,
            });
        }

        Ok(ValidatedSparseCommitmentV1 {
            origin_context: self.origin_context,
            coordinator_generation: self.coordinator_generation,
            round_id: self.active_round_id,
            sender: prepared.sender,
            context_digest: msg.context_digest,
            commitment: msg.commitment,
            canonical_payload_digest,
            wire_bytes,
            replay_admission: prepared.replay_admission,
        })
    }

    /// Stage B (two-phase `SharedSeedSparse` Phase 2): cryptographically verify an authenticated
    /// projected opening against the sender's frozen Phase-1 commitment and the single common
    /// support $S_{\text{round}}$ with zero state mutation (`ST-12`).
    pub fn validate_sparse_opening_submission(
        &self,
        prepared: PreparedSubmissionV1,
    ) -> Result<ValidatedSparseOpeningV1, RoundError> {
        let sparse = self.validate_sparse_round_header(&prepared)?;
        if sparse.phase != SparseRoundPhaseV1::CollectingOpenings {
            return Err(RoundError::InvalidWirePayload(
                "Phase-2 opening window has not opened yet for the active sparse round".to_string(),
            ));
        }
        let verifier = sparse.verifier.as_ref().ok_or_else(|| {
            RoundError::InvalidWirePayload(
                "sparse round coordinate verifier is not initialized".to_string(),
            )
        })?;
        if prepared.payload_kind != PayloadKindV1::SharedSeedOpeningV1 {
            return Err(RoundError::InvalidWirePayload(
                "expected PayloadKindV1::SharedSeedOpeningV1".to_string(),
            ));
        }
        let (msg, canonical_payload_digest, wire_bytes) = match prepared.payload {
            PreparedPayloadV2::SparseOpening {
                msg,
                canonical_payload_digest,
                wire_bytes,
            } => (msg, canonical_payload_digest, wire_bytes),
            _ => {
                return Err(RoundError::InvalidWirePayload(
                    "non-opening payload cannot enter validate_sparse_opening_submission"
                        .to_string(),
                ));
            }
        };
        let recorded_commitment = sparse
            .committed_roots
            .get(&prepared.sender)
            .ok_or(RoundError::UnauthorizedPeer(prepared.sender))?;
        verifier
            .verify_opening_message(recorded_commitment, &msg)
            .map_err(|e| {
                RoundError::InvalidWirePayload(format!(
                    "SharedSeedSparse Merkle opening verification failed: {e:?}"
                ))
            })?;

        Ok(ValidatedSparseOpeningV1 {
            origin_context: self.origin_context,
            coordinator_generation: self.coordinator_generation,
            round_id: self.active_round_id,
            sender: prepared.sender,
            msg,
            canonical_payload_digest,
            reported_examples: prepared.reported_examples,
            wire_bytes,
            replay_admission: prepared.replay_admission,
        })
    }
}

/// Stage B output for synchronous round admission (private fields, read-only before Stage C).
#[derive(Debug)]
pub struct ValidatedRoundSubmissionV1 {
    origin_context: CoordinatorOriginContextV1,
    coordinator_generation: u64,
    target_round_id: u64,
    sender: PeerId,
    canonical_payload_digest: [u8; 32],
    values: Vec<f32>,
    reported_examples: Option<u64>,
    replay_admission: PreparedReplayAdmission,
}

impl ValidatedRoundSubmissionV1 {
    /// Originating coordinator identity and policy binding stamped during Stage B.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Coordinator generation stamped during Stage B validation.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Verified originator `PeerId`.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Target coordinator round identifier.
    pub const fn target_round_id(&self) -> u64 {
        self.target_round_id
    }
}

/// Stage B output for `FedAsync` admission (private fields, read-only before Stage C).
#[derive(Debug)]
pub struct ValidatedFedAsyncSubmissionV1 {
    origin_context: CoordinatorOriginContextV1,
    coordinator_generation: u64,
    base_round_id: u64,
    sender: PeerId,
    values: Vec<f32>,
    replay_admission: PreparedReplayAdmission,
}

impl ValidatedFedAsyncSubmissionV1 {
    /// Originating coordinator identity and policy binding stamped during Stage B.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Coordinator generation stamped during Stage B validation.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Verified originator `PeerId`.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Historical anchor base round identifier.
    pub const fn base_round_id(&self) -> u64 {
        self.base_round_id
    }
}

/// Stage B output for LoRA cohort admission (private fields, read-only before Stage C).
#[derive(Debug)]
pub struct ValidatedLoraSubmissionV1 {
    origin_context: CoordinatorOriginContextV1,
    coordinator_generation: u64,
    round_id: u64,
    sender: PeerId,
    canonical_payload_digest: [u8; 32],
    pair: LoraAdapterPairV1,
    replay_admission: PreparedReplayAdmission,
}

impl ValidatedLoraSubmissionV1 {
    /// Originating coordinator identity and policy binding stamped during Stage B.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Coordinator generation stamped during Stage B validation.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Verified originator `PeerId`.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Target round identifier.
    pub const fn round_id(&self) -> u64 {
        self.round_id
    }
}

/// Stage B output for two-phase `SharedSeedSparse` Phase-1 pre-seed commitment (`ST-12`).
#[derive(Debug)]
pub struct ValidatedSparseCommitmentV1 {
    origin_context: CoordinatorOriginContextV1,
    coordinator_generation: u64,
    round_id: u64,
    sender: PeerId,
    context_digest: [u8; 32],
    commitment: PreSeedVectorCommitmentV1,
    canonical_payload_digest: [u8; 32],
    wire_bytes: usize,
    replay_admission: PreparedReplayAdmission,
}

impl ValidatedSparseCommitmentV1 {
    /// Originating coordinator identity and policy binding stamped during Stage B.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Coordinator generation stamped during Stage B validation.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Verified originator `PeerId`.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Target round identifier.
    pub const fn round_id(&self) -> u64 {
        self.round_id
    }
}

/// Stage B output for two-phase `SharedSeedSparse` Phase-2 Merkle-verified opening (`ST-12`).
#[derive(Debug)]
pub struct ValidatedSparseOpeningV1 {
    origin_context: CoordinatorOriginContextV1,
    coordinator_generation: u64,
    round_id: u64,
    sender: PeerId,
    msg: SharedSeedOpeningMessageV1,
    canonical_payload_digest: [u8; 32],
    reported_examples: Option<u64>,
    wire_bytes: usize,
    replay_admission: PreparedReplayAdmission,
}

impl ValidatedSparseOpeningV1 {
    /// Originating coordinator identity and policy binding stamped during Stage B.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Coordinator generation stamped during Stage B validation.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Verified originator `PeerId`.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Target round identifier.
    pub const fn round_id(&self) -> u64 {
        self.round_id
    }
}

/// Stage C sealed token proving replay sequence consumption and round context verification (`ST-01`).
#[derive(Debug)]
pub struct VerifiedRoundSubmissionV1 {
    origin_context: CoordinatorOriginContextV1,
    coordinator_generation: u64,
    round_id: u64,
    sender: PeerId,
    sequence: u64,
    canonical_payload_digest: [u8; 32],
    values: Vec<f32>,
    reported_examples: Option<u64>,
}

impl VerifiedRoundSubmissionV1 {
    /// Originating coordinator identity and policy binding stamped when this token was committed.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Coordinator generation stamped when this token was committed.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Verified originator `PeerId`.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Verified target round identifier.
    pub const fn round_id(&self) -> u64 {
        self.round_id
    }

    /// Consumed replay sequence number.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }
}

/// Stage C sealed token for a verified `FedAsync` update (`ST-01`).
#[derive(Debug)]
pub struct VerifiedFedAsyncSubmissionV1 {
    origin_context: CoordinatorOriginContextV1,
    coordinator_generation: u64,
    base_round_id: u64,
    sender: PeerId,
    values: Vec<f32>,
}

impl VerifiedFedAsyncSubmissionV1 {
    /// Originating coordinator identity and policy binding stamped when this token was committed.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Coordinator generation stamped when this token was committed.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Verified originator `PeerId`.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Historical anchor base round identifier.
    pub const fn base_round_id(&self) -> u64 {
        self.base_round_id
    }
}

/// Stage C sealed token for a verified LoRA cohort contribution (`ST-01`).
#[derive(Debug)]
pub struct VerifiedLoraSubmissionV1 {
    origin_context: CoordinatorOriginContextV1,
    coordinator_generation: u64,
    round_id: u64,
    sender: PeerId,
    canonical_payload_digest: [u8; 32],
    pair: LoraAdapterPairV1,
}

impl VerifiedLoraSubmissionV1 {
    /// Originating coordinator identity and policy binding stamped when this token was committed.
    pub const fn origin_context(&self) -> CoordinatorOriginContextV1 {
        self.origin_context
    }

    /// Coordinator generation stamped when this token was committed.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Verified originator `PeerId`.
    pub const fn sender(&self) -> PeerId {
        self.sender
    }

    /// Target round identifier.
    pub const fn round_id(&self) -> u64 {
        self.round_id
    }
}

/// Outcome of submitting an update to [`SwarmRoundCoordinator`] (`ADR-0023` §1.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmissionDecision {
    /// First valid submission from `sender` for the round; buffered for aggregation.
    Admitted {
        admitted_count: usize,
        min_quorum: usize,
    },
    /// Byte-identical re-transmission from `sender` for the same round; acknowledged idempotently
    /// without double-counting the peer's vote.
    DuplicateIdempotentAck,
}

/// Errors returned when a peer submission or round finalization is rejected (`ADR-0023` §1).
#[derive(Debug)]
pub enum RoundError {
    Config(RoundConfigError),
    RunIdMismatch {
        expected: RunId,
        got: RunId,
    },
    FutureRoundRejected {
        submission_round: u64,
        current_round: u64,
    },
    StaleRoundRejected {
        submission_round: u64,
        current_round: u64,
        max_staleness: u64,
    },
    BaseCheckpointMismatch {
        expected: CheckpointContentDigestV1,
        got: CheckpointContentDigestV1,
    },
    UpdateKindMismatch {
        expected: UpdateKindV1,
        got: UpdateKindV1,
    },
    UnauthorizedPeer(PeerId),
    EquivocationRejected {
        sender: PeerId,
        round_id: u64,
    },
    ReplayRejected(ReplayError),
    DimensionMismatch {
        expected: usize,
        got: usize,
    },
    NonFiniteInput {
        sender: PeerId,
        coord_index: usize,
    },
    InsufficientQuorum {
        admitted: usize,
        min_quorum: usize,
    },
    Aggregation(CoreError),
    OptimizerStep(String),
    FitnessEvaluation(String),
    PrivacyBudget(swarm_torch_core::crypto::CryptoError),
    StaleAnchorEvicted {
        base_round: u64,
        current_round: u64,
    },
    /// Unverified or deprecated ingress path rejected fail-closed (`ST-01`).
    UnverifiedSubmissionRejected,
    /// Wire decoding or Ed25519 signature verification failed (`ST-01`, `ST-03`).
    AuthenticationFailed(GossipVerifyError),
    /// Wire payload `swarm_instance_id` did not match coordinator instance (`ST-01`).
    SwarmInstanceMismatch {
        expected: [u8; 16],
        got: [u8; 16],
    },
    /// Wire payload `context_policy_digest` did not match active coordinator policy (`ST-01`).
    ContextPolicyDigestMismatch {
        expected: [u8; 32],
        got: [u8; 32],
    },
    /// Sealed submission token belongs to a stale or mismatched coordinator generation (`ST-01`).
    StaleCoordinatorGeneration {
        expected: u64,
        got: u64,
    },
    /// Sealed submission token originated from a different coordinator instance, run, swarm
    /// instance, or mutated policy context (`Plan Addendum #5.1`, `Wave 17B-3`).
    CoordinatorContextMismatch {
        expected: Box<CoordinatorOriginContextV1>,
        got: Box<CoordinatorOriginContextV1>,
    },
    /// Private DP authority or independent spend anchor rejected or halted the operation (`Amendment D`).
    DpAuthority(String),
    /// Coordinator is permanently bound to a private DP authority (`DpAuthorityBindingModeV1::PrivateAuthorityBound`);
    /// legacy non-authority finalizers and standalone sampling methods fail closed (`T1-C01`).
    DpAuthorityRequired,
    /// Persisted DP collection cutoff clock epoch disagreed with supplied clock epoch (`Plan Addendum #2`).
    DpCollectionClockEpochMismatch {
        expected: u64,
        got: u64,
    },
    /// Effectful certified DP evaluation/finalization attempted before persisted collection cutoff (`T1-C02`).
    DpCollectionCutoffNotReached {
        clock_epoch_id: u64,
        now_unix_secs: u64,
        deadline_unix_secs: u64,
    },
    /// Requested attempt cutoff was earlier than the authority-frozen minimum cutoff (`T1-C02`).
    DpCollectionCutoffBeforeAuthorizedMinimum {
        clock_epoch_id: u64,
        min_deadline_unix_secs: u64,
        requested_deadline_unix_secs: u64,
    },
    /// Wire payload compression/schema/LoRA decoding failed (`ST-01`).
    InvalidWirePayload(String),
    /// Round identifier reached `u64::MAX` and cannot advance safely (`ST-04`).
    RoundIdOverflow {
        round_id: u64,
    },
    /// Coordinator generation counter reached `u64::MAX` (`ST-04`).
    CoordinatorGenerationOverflow {
        generation: u64,
    },
    /// Required resume state dependency (optimizer state, CClip center, anchors, or manifest)
    /// is missing, mismatched, or incompatible (`ST-04`).
    ResumeStateMismatch(String),
    /// Optimizer state snapshot serialization or restoration failed (`ST-04`).
    OptimizerStateError(String),
    /// Attempted to sample a certified DP Poisson cohort more than once in the same round (`ST-02`, `Wave 16B`).
    DpCohortAlreadySampled {
        round_id: u64,
    },
    /// Attempted to admit or finalize a certified DP round with $q < 1.0$ before calling
    /// `begin_dp_poisson_round_os_rng_v1` (`ST-02`, `Wave 16B`).
    DpCohortNotSampled {
        round_id: u64,
    },
    /// Authenticated peer was not selected in the active round's Poisson DP cohort (`ST-02`, `Wave 16B`).
    DpPeerNotSampled {
        peer: PeerId,
        round_id: u64,
    },
    Io(io::Error),
}

impl core::fmt::Display for RoundError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Config(e) => write!(f, "invalid round coordinator config: {e}"),
            Self::RunIdMismatch { expected, got } => {
                write!(f, "run_id mismatch: expected {expected}, got {got}")
            }
            Self::FutureRoundRejected {
                submission_round,
                current_round,
            } => write!(
                f,
                "future round submission rejected: submission round {submission_round} > current round {current_round}"
            ),
            Self::StaleRoundRejected {
                submission_round,
                current_round,
                max_staleness,
            } => write!(
                f,
                "stale round submission rejected: submission round {submission_round}, current round {current_round}, max_staleness {max_staleness}"
            ),
            Self::BaseCheckpointMismatch { expected, got } => write!(
                f,
                "base_checkpoint_digest mismatch: expected {expected}, got {got}"
            ),
            Self::UpdateKindMismatch { expected, got } => {
                write!(f, "update_kind mismatch: expected {expected:?}, got {got:?}")
            }
            Self::UnauthorizedPeer(peer) => write!(f, "unauthorized cohort peer: {peer:?}"),
            Self::EquivocationRejected { sender, round_id } => write!(
                f,
                "equivocation detected from peer {sender:?} in round {round_id}; peer vote revoked"
            ),
            Self::ReplayRejected(e) => write!(f, "replay protection rejected submission: {e}"),
            Self::DimensionMismatch { expected, got } => {
                write!(f, "parameter dimension mismatch: expected {expected}, got {got}")
            }
            Self::NonFiniteInput {
                sender,
                coord_index,
            } => write!(
                f,
                "non-finite value at coordinate {coord_index} from peer {sender:?}"
            ),
            Self::InsufficientQuorum {
                admitted,
                min_quorum,
            } => write!(
                f,
                "insufficient quorum to finalize round: admitted {admitted} < min_quorum {min_quorum}"
            ),
            Self::Aggregation(e) => write!(f, "aggregation failed: {e}"),
            Self::OptimizerStep(msg) => write!(f, "server optimizer step failed: {msg}"),
            Self::FitnessEvaluation(msg) => write!(f, "fitness evaluation failed: {msg}"),
            Self::PrivacyBudget(e) => write!(f, "differential privacy budget error: {e}"),
            Self::StaleAnchorEvicted {
                base_round,
                current_round,
            } => write!(
                f,
                "stale base round {base_round} evicted from historical anchor window at round {current_round}"
            ),
            Self::UnverifiedSubmissionRejected => write!(
                f,
                "unverified submission rejected: use authenticated BundledGossipDeliveryV2 3-stage pipeline"
            ),
            Self::AuthenticationFailed(e) => write!(
                f,
                "gossip authentication or wire envelope verification failed: {e:?}"
            ),
            Self::SwarmInstanceMismatch { expected, got } => write!(
                f,
                "swarm_instance_id mismatch: expected {expected:02x?}, got {got:02x?}"
            ),
            Self::ContextPolicyDigestMismatch { expected, got } => write!(
                f,
                "context_policy_digest mismatch: expected {expected:02x?}, got {got:02x?}"
            ),
            Self::StaleCoordinatorGeneration { expected, got } => write!(
                f,
                "stale coordinator_generation on verified submission: expected {expected}, got {got}"
            ),
            Self::CoordinatorContextMismatch { expected, got } => write!(
                f,
                "submission proof token originated from a mismatched coordinator context (expected run {}, got run {})",
                expected.run_id, got.run_id
            ),
            Self::DpAuthority(msg) => write!(f, "private DP authority error: {msg}"),
            Self::DpAuthorityRequired => write!(
                f,
                "certified DP lineage is bound to a private authority; use authority-backed DP methods instead of legacy finalize_round"
            ),
            Self::DpCollectionClockEpochMismatch { expected, got } => write!(
                f,
                "DP collection cutoff clock epoch mismatch: expected {expected}, got {got}"
            ),
            Self::DpCollectionCutoffNotReached {
                clock_epoch_id,
                now_unix_secs,
                deadline_unix_secs,
            } => write!(
                f,
                "DP collection cutoff not reached under clock epoch {clock_epoch_id}: now {now_unix_secs} < deadline {deadline_unix_secs}"
            ),
            Self::DpCollectionCutoffBeforeAuthorizedMinimum {
                clock_epoch_id,
                min_deadline_unix_secs,
                requested_deadline_unix_secs,
            } => write!(
                f,
                "DP collection cutoff {requested_deadline_unix_secs} precedes authority-frozen minimum {min_deadline_unix_secs} under clock epoch {clock_epoch_id}"
            ),
            Self::InvalidWirePayload(msg) => write!(f, "invalid wire payload: {msg}"),
            Self::RoundIdOverflow { round_id } => {
                write!(f, "round_id overflow advancing past {round_id}")
            }
            Self::CoordinatorGenerationOverflow { generation } => {
                write!(f, "coordinator_generation overflow advancing past {generation}")
            }
            Self::ResumeStateMismatch(msg) => write!(f, "resume state validation failed: {msg}"),
            Self::OptimizerStateError(msg) => write!(f, "optimizer state error: {msg}"),
            Self::DpCohortAlreadySampled { round_id } => write!(
                f,
                "Poisson DP cohort was already sampled for round {round_id}; re-sampling is forbidden"
            ),
            Self::DpCohortNotSampled { round_id } => write!(
                f,
                "Poisson DP cohort has not been sampled for round {round_id}; call begin_dp_poisson_round_os_rng_v1 first"
            ),
            Self::DpPeerNotSampled { peer, round_id } => write!(
                f,
                "peer {peer:?} is not in the active Poisson-sampled DP cohort for round {round_id}"
            ),
            Self::Io(e) => write!(f, "artifact/CAS I/O error: {e}"),
        }
    }
}

impl std::error::Error for RoundError {}

impl From<GossipVerifyError> for RoundError {
    fn from(e: GossipVerifyError) -> Self {
        match e {
            GossipVerifyError::Replay(replay_err) => Self::ReplayRejected(replay_err),
            other => Self::AuthenticationFailed(other),
        }
    }
}

impl From<io::Error> for RoundError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<RoundConfigError> for RoundError {
    fn from(e: RoundConfigError) -> Self {
        Self::Config(e)
    }
}

impl From<CoreError> for RoundError {
    fn from(e: CoreError) -> Self {
        Self::Aggregation(e)
    }
}

impl From<DpAuthorityError> for RoundError {
    fn from(e: DpAuthorityError) -> Self {
        match e {
            DpAuthorityError::PrivacyBudgetExhausted => {
                Self::PrivacyBudget(swarm_torch_core::crypto::CryptoError::PrivacyBudgetExhausted)
            }
            DpAuthorityError::Crypto(c) => Self::PrivacyBudget(c),
            DpAuthorityError::ClockEpochMismatch { expected, got } => {
                Self::DpCollectionClockEpochMismatch { expected, got }
            }
            DpAuthorityError::CollectionCutoffNotReached {
                clock_epoch_id,
                now_unix_secs,
                deadline_unix_secs,
            } => Self::DpCollectionCutoffNotReached {
                clock_epoch_id,
                now_unix_secs,
                deadline_unix_secs,
            },
            DpAuthorityError::CollectionCutoffBeforeAuthorizedMinimum {
                clock_epoch_id,
                min_deadline_unix_secs,
                requested_deadline_unix_secs,
            } => Self::DpCollectionCutoffBeforeAuthorizedMinimum {
                clock_epoch_id,
                min_deadline_unix_secs,
                requested_deadline_unix_secs,
            },
            DpAuthorityError::Io(io_err) => Self::Io(io_err),
            other => Self::DpAuthority(other.to_string()),
        }
    }
}

#[derive(Debug, Clone)]
struct AdmittedPeerEntry {
    payload_digest: [u8; 32],
    update: GradientUpdate,
    reported_examples: Option<u64>,
}

/// Summary of a durably committed training round (`ADR-0023` §1, `W10-01`).
#[derive(Debug, Clone)]
pub struct RoundCommitSummaryV1 {
    pub round_id: u64,
    pub admitted_peers: Vec<PeerId>,
    pub equivocated_peers: Vec<PeerId>,
    pub checkpoint_asset_key: String,
    pub recipe_key: CheckpointRecipeKeyV1,
    pub content_digest: CheckpointContentDigestV1,
    pub blob_uri: String,
    pub fitness_score: Option<f32>,
    /// Immutable snapshot of each admitted peer's raw pre-transform update vector.
    pub frozen_raw_inputs: BTreeMap<PeerId, Vec<f32>>,
    /// Warnings emitted when a peer's advisory `reported_examples` diverged from `RegistryCertified` weight.
    pub weight_mismatch_warnings: Vec<String>,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub(crate) enum CommitFailPoint {
    AfterCasBeforeManifest,
    AfterManifestBeforeCommittedHead,
    AfterCommittedHeadBeforeMemory,
}

#[derive(Debug, Clone)]
struct AdmittedSparseCommitmentV1 {
    payload_digest: [u8; 32],
    commitment: PreSeedVectorCommitmentV1,
    wire_bytes: usize,
}

#[derive(Debug, Clone)]
struct AdmittedSparseOpeningV1 {
    payload_digest: [u8; 32],
    msg: SharedSeedOpeningMessageV1,
    sequence: u64,
    reported_examples: Option<u64>,
    wire_bytes: usize,
}

#[derive(Debug, Clone)]
struct ActiveSparseRoundV1 {
    context: SparseRoundContextV1,
    context_digest: [u8; 32],
    beacon_policy: SparseBeaconPolicyV1,
    phase: SparseRoundPhaseV1,
    commitments: BTreeMap<PeerId, AdmittedSparseCommitmentV1>,
    verifier: Option<SharedSeedCoordinateVerifier>,
    openings: BTreeMap<PeerId, AdmittedSparseOpeningV1>,
}

/// Unified round coordinator state machine (`ADR-0023` §1, `W10-01`).
pub struct SwarmRoundCoordinator<M: SwarmModel> {
    run_id: RunId,
    swarm_instance_id: [u8; 16],
    coordinator_peer_id: PeerId,
    /// Per-instance OS CSPRNG token bound into every Stage B/C proof token (`Plan Addendum #5.1`).
    coordinator_instance_token: [u8; 32],
    coordinator_generation: u64,
    config: RoundCoordinatorConfig,
    current_round: u64,
    model: M,
    parent_digest: CheckpointContentDigestV1,
    parent_recipe_key: CheckpointRecipeKeyV1,
    parent_asset_key: String,
    historical_digests: BTreeMap<u64, CheckpointContentDigestV1>,
    replay: ReplayProtection,
    admitted: BTreeMap<PeerId, AdmittedPeerEntry>,
    lora_admitted_digests: BTreeMap<PeerId, [u8; 32]>,
    equivocated: BTreeSet<PeerId>,
    /// Persistent previous-round aggregate center $v^{(r-1)}$ for [`CenteredClipping`] (`ADR-0019` §4).
    cclip_center: Option<Vec<f32>>,
    /// Optional `$s$-Bucketing` pre-aggregation configuration (`ADR-0019` §4).
    bucketing: Option<BucketingConfig>,
    /// Execution report from the most recent `$s$-Bucketing` step.
    last_bucketing_report: Option<BucketExecutionReport>,
    /// Active two-phase collective `SharedSeedSparse` round state (`ST-12`).
    sparse_round: Option<ActiveSparseRoundV1>,
    /// Honest two-phase wire bandwidth report from the most recently committed sparse round (`ST-12`).
    last_sparse_bandwidth_report: Option<SharedSeedBandwidthReportV1>,
    /// Optional stateful Rényi Differential Privacy accountant (`ADR-0023` §4.2, `W12-03`).
    dp_accountant: Option<swarm_torch_core::dp::RdpAccountantV1>,
    /// Configured Poisson subsampling rate $q \in (0, 1]$ when certified `DpFedAvgV1` is active (`ST-02`, `Wave 16B`).
    dp_certified_subsampling_q: Option<f64>,
    /// One-shot active Poisson-sampled cohort receipt for `current_round` (`ST-02`, `Wave 16B`).
    dp_active_sampled_cohort: Option<swarm_torch_core::dp::SampledDpCohortV1>,
    /// Persisted explicit public collection cutoff for the active certified DP attempt (`Plan Addendum #2`).
    dp_collection_cutoff: Option<DpCollectionCutoffV1>,
    /// Persisted irreversible DP authority binding mode (`T1-C01`, `Wave 17B-3b`).
    dp_authority_binding_mode: DpAuthorityBindingModeV1,
    /// Optional bounded-staleness asynchronous policy (`ADR-0023` §4.1, `W12-03`).
    fedasync_policy: Option<swarm_torch_core::aggregation::FedAsyncStalenessDescriptorV1>,
    /// Optional hinge threshold (in rounds) before staleness decay begins.
    fedasync_hinge_threshold: u64,
    /// Optional pre-drift $\ell_2$ clipping threshold $\tau$ for `FedAsync` deltas.
    fedasync_clip_norm: Option<f32>,
    /// Bounded historical parameter anchor window (`round_id -> w_round`) for `FedAsync` drift compensation.
    historical_anchors: BTreeMap<u64, Vec<f32>>,
    /// Optional Ed25519 keypair used to sign every round's Step 3 manifest before committing `committed_head.json`.
    manifest_signer: Option<KeyPair>,
    /// One-shot fault injection seam simulating a live-process I/O error on the post-head legacy
    /// `round_resume_state.json` mirror write (`Plan Addendum #3`, `Wave 17B-3`).
    fail_post_head_legacy_resume_once: bool,
    /// Deterministic test fault-injection seam across the 5-step transactional commit boundary (`ST-04`).
    #[cfg(test)]
    fail_point: Option<CommitFailPoint>,
}

struct StagedRoundCommit<M> {
    committed_round: u64,
    next_round: u64,
    next_generation: u64,
    candidate_model: M,
    optimizer_snapshot: Option<OptimizerStateSnapshotV1>,
    next_cclip_center: Option<Vec<f32>>,
    next_historical_anchors: BTreeMap<u64, Vec<f32>>,
    next_historical_digests_without_new: BTreeMap<u64, CheckpointContentDigestV1>,
    next_bucketing_report: Option<BucketExecutionReport>,
    next_sparse_bandwidth_report: Option<SharedSeedBandwidthReportV1>,
    clear_sparse_round: bool,
    checkpoint_asset_key: String,
    node_key: String,
    op_type: String,
    output_rows: Option<u64>,
    admitted_peers: Vec<PeerId>,
    equivocated_peers: Vec<PeerId>,
    frozen_raw_inputs: BTreeMap<PeerId, Vec<f32>>,
    weight_mismatch_warnings: Vec<String>,
    fitness_score: Option<f32>,
    staged_transform_audits: Vec<TransformAuditV0>,
    dp_subsampling_q_override: Option<f64>,
    dp_explicit_tau: Option<f32>,
    dp_verified_proof: Option<swarm_torch_core::dp::VerifiedDpMechanismRoundV1>,
    dp_pre_debited_domain_auths: Option<Vec<DpDebitAuthorizationV1>>,
    /// Whether this staged commit originated from an authority-backed certified DP path (`T1-C01`).
    dp_authority_bound: bool,
    clear_dp_sampled_cohort: bool,
    emit_standard_telemetry: bool,
    clear_round_admitted: bool,
    ts_unix_nanos: u64,
    telemetry_admitted_count: usize,
    telemetry_equivocated_count: usize,
}

fn hex_lower_32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use core::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn hash_round_coordinator_config(hasher: &mut Sha256, config: &RoundCoordinatorConfig) {
    match config.update_kind {
        UpdateKindV1::ModelDeltaV1 {
            server_learning_rate,
        } => {
            hasher.update([1u8]);
            hasher.update(server_learning_rate.to_bits().to_le_bytes());
        }
        UpdateKindV1::GradientV1 => hasher.update([2u8]),
    }

    match &config.aggregation {
        RobustAggregation::FedAvg => hasher.update([1u8]),
        RobustAggregation::Median => hasher.update([2u8]),
        RobustAggregation::TrimmedMean { trim_ratio } => {
            hasher.update([3u8]);
            hasher.update(trim_ratio.to_bits().to_le_bytes());
        }
        #[cfg(feature = "robust-aggregation")]
        RobustAggregation::Krum { num_byzantine } => {
            hasher.update([4u8]);
            hasher.update((*num_byzantine as u64).to_le_bytes());
        }
        #[cfg(feature = "robust-aggregation")]
        RobustAggregation::MultiKrum {
            num_byzantine,
            num_selected,
        } => {
            hasher.update([5u8]);
            hasher.update((*num_byzantine as u64).to_le_bytes());
            hasher.update((*num_selected as u64).to_le_bytes());
        }
        #[cfg(feature = "robust-aggregation")]
        RobustAggregation::Bulyan {
            max_byzantine,
            profile,
        } => {
            hasher.update([6u8]);
            hasher.update((*max_byzantine as u64).to_le_bytes());
            let p_tag: u8 = match profile {
                BulyanProfile::IterativeKrumV1 => 1,
            };
            hasher.update([p_tag]);
        }
        RobustAggregation::CenteredClipping {
            tau,
            max_iterations,
        } => {
            hasher.update([7u8]);
            hasher.update(tau.to_bits().to_le_bytes());
            hasher.update((*max_iterations as u64).to_le_bytes());
        }
    }

    match &config.weighting_policy {
        WeightingPolicyV1::EqualPeerVote => hasher.update([1u8]),
        WeightingPolicyV1::RegistryCertified {
            peer_weights,
            max_weight_share,
        } => {
            hasher.update([2u8]);
            hasher.update(max_weight_share.to_bits().to_le_bytes());
            hasher.update((peer_weights.len() as u64).to_le_bytes());
            for (peer, &weight) in peer_weights {
                hasher.update(peer.as_bytes());
                hasher.update(weight.to_le_bytes());
            }
        }
    }

    hasher.update((config.authorized_cohort.len() as u64).to_le_bytes());
    for peer in &config.authorized_cohort {
        hasher.update(peer.as_bytes());
    }
    hasher.update((config.min_quorum as u64).to_le_bytes());
    hasher.update(config.max_staleness.to_le_bytes());
    hasher.update(config.max_clock_skew_secs.to_le_bytes());
}

fn compute_base_config_policy_digest_hex(
    config: &RoundCoordinatorConfig,
    param_count: usize,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"swarmtorch.coordinator.base_config.v1");
    hasher.update((param_count as u64).to_le_bytes());
    hash_round_coordinator_config(&mut hasher, config);
    let digest: [u8; 32] = hasher.finalize().into();
    hex_lower_32(&digest)
}

fn default_swarm_instance_id(run_id: RunId) -> [u8; 16] {
    let digest = sha256_slices(&[b"swarmtorch.coordinator.instance.v1", run_id.as_bytes()]);
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

fn default_coordinator_peer_id(run_id: RunId) -> PeerId {
    PeerId::new(sha256_slices(&[
        b"swarmtorch.coordinator.peer.v1",
        run_id.as_bytes(),
    ]))
}

impl<M: SwarmModel + Clone> SwarmRoundCoordinator<M> {
    fn build_replay_protection(
        config: &RoundCoordinatorConfig,
        floor_secs: u32,
    ) -> ReplayProtection {
        let allowlist = CohortAllowlist::from_peers(config.authorized_cohort.iter().copied());
        let replay = ReplayProtection::try_with_config(1024, config.max_clock_skew_secs)
            .expect("non-zero capacity")
            .with_cohort_allowlist(allowlist);
        if floor_secs > 0 {
            replay.with_timestamp_floor(floor_secs)
        } else {
            replay
        }
    }

    fn compute_next_historical_anchors(
        &self,
        committed_round: u64,
        committed_weights: Vec<f32>,
    ) -> BTreeMap<u64, Vec<f32>> {
        let mut next = self.historical_anchors.clone();
        next.insert(committed_round, committed_weights);
        let max_keep = self.config.max_staleness.max(
            self.fedasync_policy
                .map(|p| p.max_staleness_rounds)
                .unwrap_or(0),
        );
        let cutoff = committed_round.saturating_sub(max_keep);
        next.retain(|&r, _| r >= cutoff);
        next
    }

    /// Initialize a new [`SwarmRoundCoordinator`] at round 1, persisting the genesis (round 0)
    /// model checkpoint, anchors, `CoordinatorResumeStateV2` CAS spine, finalized manifest, and
    /// authoritative `checkpoints/committed_head.json` (`ADR-0023` §1, §2.2, `ST-04`).
    pub fn initialize(
        run_id: RunId,
        config: RoundCoordinatorConfig,
        initial_model: M,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<Self, RoundError> {
        Self::initialize_with_signer(run_id, config, initial_model, session, ts_unix_nanos, None)
    }

    /// Initialize a new [`SwarmRoundCoordinator`] at round 1, optionally signing the genesis
    /// (round 0) `manifest.json` and retaining `manifest_signer` for all subsequent rounds so
    /// strict [`TrustPolicy`] verification succeeds from genesis through Round-1 crash recovery.
    pub fn initialize_with_signer(
        run_id: RunId,
        config: RoundCoordinatorConfig,
        initial_model: M,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
        manifest_signer: Option<KeyPair>,
    ) -> Result<Self, RoundError> {
        config.validate()?;
        if initial_model.num_parameters() == 0 {
            return Err(RoundError::DimensionMismatch {
                expected: 1,
                got: 0,
            });
        }

        // Genesis Step 2c/3 must not strip a signature or overflow counters; check before the
        // first CAS write (`H-03`).
        session
            .sink()
            .preflight_manifest_rewrite(manifest_signer.as_ref(), Some(0))?;
        session.preflight_coordinator_writes(1, false, 0)?;
        let (genesis_digest, genesis_uri, genesis_bytes) =
            session.sink().put_checkpoint_model(&initial_model)?;
        let genesis_recipe_key = CheckpointRecipeKeyV1::genesis(run_id);
        let genesis_asset_key = "checkpoint://round/0".to_string();

        let ingest_node = NodeV1 {
            node_key: "train/round_0_genesis".to_string(),
            node_id: Some(node_id_from_key("train/round_0_genesis")),
            op_kind: OpKind::Train,
            op_type: "checkpoint_genesis".to_string(),
            inputs: vec![],
            outputs: vec![AssetRefV1 {
                asset_key: genesis_asset_key.clone(),
                fingerprint: Some(genesis_digest.to_hex()),
            }],
            params: CanonParams::new(),
            code_ref: Some(format!("swarm-torch@{}", env!("CARGO_PKG_VERSION"))),
            unsafe_surface: false,
            execution_trust: ExecutionTrust::Core,
            node_def_hash: None,
            execution_hint: None,
            cache_policy: None,
            materialization_policy: None,
            resources: None,
            op_hash: None,
        };

        session.register_source(
            &genesis_asset_key,
            TrustClass::Trusted,
            SourceDescriptorV0 {
                uri: genesis_uri.clone(),
                content_type: "application/x-swarmtorch-model-v1".to_string(),
                auth_mode: AuthModeMarker::None,
                etag_or_version: Some(genesis_digest.to_hex()),
            },
            None,
            &ingest_node,
        )?;

        let mut historical_digests = BTreeMap::new();
        historical_digests.insert(0, genesis_digest);
        let mut historical_anchors = BTreeMap::new();
        historical_anchors.insert(0, initial_model.parameters().to_vec());
        let (anchors_digest, anchors_uri, anchors_bytes) = session
            .sink()
            .put_historical_anchors_v1(&historical_anchors)?;

        let swarm_instance_id = default_swarm_instance_id(run_id);
        let coordinator_peer_id = default_coordinator_peer_id(run_id);
        let config_policy_digest_hex =
            compute_base_config_policy_digest_hex(&config, initial_model.num_parameters());

        let resume_v2 = CoordinatorResumeStateV2 {
            schema_version: COORDINATOR_RESUME_STATE_SCHEMA_V2,
            run_id,
            swarm_instance_id,
            coordinator_peer_id,
            generation: 0,
            round_id: 0,
            next_round_id: 1,
            checkpoint_asset_key: genesis_asset_key.clone(),
            recipe_key: genesis_recipe_key,
            model_digest: genesis_digest,
            model_blob_uri: genesis_uri.clone(),
            model_blob_bytes: genesis_bytes,
            parameter_count: initial_model.num_parameters(),
            optimizer_state_digest: None,
            optimizer_state_cas_uri: None,
            optimizer_state_bytes: None,
            cclip_center_digest: None,
            cclip_center_cas_uri: None,
            cclip_center_bytes: None,
            historical_anchors_digest: anchors_digest,
            historical_anchors_cas_uri: anchors_uri,
            historical_anchors_bytes: anchors_bytes,
            historical_digests: historical_digests.clone(),
            replay_timestamp_floor_secs: 0,
            config_policy_digest_hex,
            fedasync_policy: None,
            fedasync_hinge_threshold: 0,
            fedasync_clip_norm: None,
            bucketing: None,
            dp_profile: None,
            dp_certified_subsampling_q: None,
            dp_authority_binding_mode: DpAuthorityBindingModeV1::StandaloneLegacy,
            equivocated_peers: Vec::new(),
            committed_unix_nanos: ts_unix_nanos,
        };
        let (_resume_v2_digest, resume_v2_uri, _resume_v2_bytes) =
            session.sink().put_coordinator_resume_state_v2(&resume_v2)?;

        let (_manifest, manifest_sha256) = session
            .sink()
            .finalize_checkpoint_manifest(0, manifest_signer.as_ref())?;
        let head = CommittedHeadV1 {
            schema_version: COMMITTED_HEAD_SCHEMA_V1,
            run_id,
            generation: 0,
            round_id: 0,
            manifest_sha256,
            resume_state_cas_uri: resume_v2_uri,
            committed_unix_nanos: ts_unix_nanos,
        };
        session.sink().write_committed_head_v1(&head)?;

        let resume_state = RoundResumeStateV1 {
            schema_version: ROUND_RESUME_STATE_SCHEMA_V1,
            run_id,
            round_id: 0,
            checkpoint_asset_key: genesis_asset_key.clone(),
            recipe_key: genesis_recipe_key,
            content_digest: genesis_digest,
            blob_uri: genesis_uri,
            blob_bytes: genesis_bytes,
            parameter_count: initial_model.num_parameters(),
            committed_unix_nanos: ts_unix_nanos,
        };
        session.sink().write_round_resume_state(&resume_state)?;

        let replay = Self::build_replay_protection(&config, 0);
        let coordinator_instance_token =
            os_random_32_nonzero().map_err(RoundError::PrivacyBudget)?;

        Ok(Self {
            run_id,
            swarm_instance_id,
            coordinator_peer_id,
            coordinator_instance_token,
            coordinator_generation: 0,
            config,
            current_round: 1,
            model: initial_model,
            parent_digest: genesis_digest,
            parent_recipe_key: genesis_recipe_key,
            parent_asset_key: genesis_asset_key,
            historical_digests,
            replay,
            admitted: BTreeMap::new(),
            lora_admitted_digests: BTreeMap::new(),
            equivocated: BTreeSet::new(),
            cclip_center: None,
            bucketing: None,
            last_bucketing_report: None,
            sparse_round: None,
            last_sparse_bandwidth_report: None,
            dp_accountant: None,
            dp_certified_subsampling_q: None,
            dp_active_sampled_cohort: None,
            dp_collection_cutoff: None,
            dp_authority_binding_mode: DpAuthorityBindingModeV1::StandaloneLegacy,
            fedasync_policy: None,
            fedasync_hinge_threshold: 0,
            fedasync_clip_norm: None,
            historical_anchors,
            manifest_signer,
            fail_post_head_legacy_resume_once: false,
            #[cfg(test)]
            fail_point: None,
        })
    }

    /// Restore only verified checkpoint weights onto a clean training lineage (`RestoreModeV1::WeightsOnlyRestore`, `ST-04`).
    ///
    /// Resets `cclip_center = None`, clears `fedasync_policy` and `bucketing`, keeps only the
    /// restored checkpoint as the historical anchor for `round_id`, and forces fresh session
    /// handshake onboarding with a monotonic timestamp floor.
    pub fn restore_weights_only(
        config: RoundCoordinatorConfig,
        model_template: M,
        session: &DataOpsSession,
        trust_policy: &TrustPolicy,
    ) -> Result<Self, RoundError> {
        Self::restore_weights_only_with_signer(config, model_template, session, trust_policy, None)
    }

    /// Perform weights-only recovery (`RestoreModeV1::WeightsOnlyRecovery`) and immediately attach
    /// `manifest_signer` so strict signed bundles never silently downgrade to unsigned manifests
    /// on the next committed round (`M-04`).
    pub fn restore_weights_only_with_signer(
        config: RoundCoordinatorConfig,
        model_template: M,
        session: &DataOpsSession,
        trust_policy: &TrustPolicy,
        manifest_signer: Option<KeyPair>,
    ) -> Result<Self, RoundError> {
        config.validate()?;
        let run_dir = session.sink().bundle().run_dir();
        let (_head, manifest, _status, resume_v2) = session
            .sink()
            .bundle()
            .verify_committed_head(trust_policy)?;
        if resume_v2.run_id != session.sink().bundle().run_id() {
            return Err(RoundError::RunIdMismatch {
                expected: session.sink().bundle().run_id(),
                got: resume_v2.run_id,
            });
        }
        let dp_ledger_in_manifest = manifest
            .entries
            .iter()
            .any(|e| e.path == DP_LEDGER_REL_PATH);
        if resume_v2.dp_profile.is_some()
            || resume_v2.dp_certified_subsampling_q.is_some()
            || resume_v2.dp_authority_binding_mode
                == DpAuthorityBindingModeV1::PrivateAuthorityBound
            || dp_ledger_in_manifest
            || path_is_present_confined(run_dir, std::path::Path::new(DP_LEDGER_REL_PATH))?
        {
            return Err(RoundError::ResumeStateMismatch(
                "restore_weights_only cannot reset dp_accountant on a run with DP budget history; start a fresh run_id bundle or use resume_exact_training_state".to_string(),
            ));
        }
        let model: M = get_verified_checkpoint_model(
            run_dir,
            model_template,
            &resume_v2.model_digest,
            resume_v2.parameter_count,
        )?;
        let replay = Self::build_replay_protection(&config, resume_v2.replay_timestamp_floor_secs);

        let mut historical_digests = BTreeMap::new();
        historical_digests.insert(resume_v2.round_id, resume_v2.model_digest);
        let mut historical_anchors = BTreeMap::new();
        historical_anchors.insert(resume_v2.round_id, model.parameters().to_vec());
        let restored_equivocated: BTreeSet<PeerId> =
            resume_v2.equivocated_peers.iter().copied().collect();
        let coordinator_instance_token =
            os_random_32_nonzero().map_err(RoundError::PrivacyBudget)?;

        Ok(Self {
            run_id: resume_v2.run_id,
            swarm_instance_id: resume_v2.swarm_instance_id,
            coordinator_peer_id: resume_v2.coordinator_peer_id,
            coordinator_instance_token,
            coordinator_generation: resume_v2.generation,
            config,
            current_round: resume_v2.next_round_id,
            model,
            parent_digest: resume_v2.model_digest,
            parent_recipe_key: resume_v2.recipe_key,
            parent_asset_key: resume_v2.checkpoint_asset_key,
            historical_digests,
            replay,
            admitted: BTreeMap::new(),
            lora_admitted_digests: BTreeMap::new(),
            equivocated: restored_equivocated,
            cclip_center: None,
            bucketing: None,
            last_bucketing_report: None,
            sparse_round: None,
            last_sparse_bandwidth_report: None,
            dp_accountant: None,
            dp_certified_subsampling_q: None,
            dp_active_sampled_cohort: None,
            dp_collection_cutoff: None,
            dp_authority_binding_mode: DpAuthorityBindingModeV1::StandaloneLegacy,
            fedasync_policy: None,
            fedasync_hinge_threshold: 0,
            fedasync_clip_norm: None,
            historical_anchors,
            manifest_signer,
            fail_post_head_legacy_resume_once: false,
            #[cfg(test)]
            fail_point: None,
        })
    }

    /// Perform full authenticated resume of model weights, optimizer state, `cclip_center`,
    /// bounded `historical_anchors`, generation counter, and replay floor from
    /// `checkpoints/committed_head.json` (`RestoreModeV1::ExactTrainingResume`, `ST-04`).
    ///
    /// Fails closed if `committed_head.json`, manifest signature/integrity, `CoordinatorResumeStateV2`,
    /// `model`, `optimizer_state` (mandatory for `UpdateKindV1::GradientV1`), `cclip_center`
    /// (mandatory for `CenteredClipping` with `round_id >= 1`), `historical_anchors`, or
    /// `config` policy digest is missing, mismatched, or corrupted. Does not mutate `optimizer`
    /// unless every verification check succeeds.
    /// Reconstruct exact training state (`ExactTrainingResume`) strictly from `checkpoints/committed_head.json`,
    /// its pinned manifest, and CAS `CoordinatorResumeStateV2` (`ADR-0023` §2.3, `ST-04`).
    ///
    /// Fails closed if `dp/ledger.ndjson` exists on disk while `resume_v2.dp_profile` is `None`
    /// (preventing silent DP enforcement loss on Round-1 pre-commit crashes, `C-04`). For a Round-1
    /// crash where DP was configured after Round-0 genesis, call
    /// [`Self::resume_exact_training_state_with_dp_profile`] with the explicit DP profile.
    pub fn resume_exact_training_state<O: SwarmOptimizer<Model = M>>(
        config: RoundCoordinatorConfig,
        model_template: M,
        optimizer: Option<&mut O>,
        session: &DataOpsSession,
        trust_policy: &TrustPolicy,
    ) -> Result<Self, RoundError> {
        Self::resume_exact_training_state_with_dp_profile_and_signer(
            config,
            model_template,
            optimizer,
            session,
            trust_policy,
            None,
            None,
        )
    }

    /// Reconstruct exact training state (`ExactTrainingResume`) and immediately attach
    /// `manifest_signer` so strict signed bundles preserve signing across restart (`M-04`).
    pub fn resume_exact_training_state_with_signer<O: SwarmOptimizer<Model = M>>(
        config: RoundCoordinatorConfig,
        model_template: M,
        optimizer: Option<&mut O>,
        session: &DataOpsSession,
        trust_policy: &TrustPolicy,
        manifest_signer: Option<KeyPair>,
    ) -> Result<Self, RoundError> {
        Self::resume_exact_training_state_with_dp_profile_and_signer(
            config,
            model_template,
            optimizer,
            session,
            trust_policy,
            None,
            manifest_signer,
        )
    }

    /// Reconstruct exact training state (`ExactTrainingResume`) with an optional explicit
    /// `(dp_profile, certified_subsampling_q)` for reconciling a Round-1 pre-commit DP crash where
    /// Round-0 genesis committed `dp_profile: None` while `dp/ledger.ndjson` already exists on disk
    /// (`C-04`).
    pub fn resume_exact_training_state_with_dp_profile<O: SwarmOptimizer<Model = M>>(
        config: RoundCoordinatorConfig,
        model_template: M,
        optimizer: Option<&mut O>,
        session: &DataOpsSession,
        trust_policy: &TrustPolicy,
        expected_dp_profile: Option<(swarm_torch_core::dp::DpMechanismProfileV1, Option<f64>)>,
    ) -> Result<Self, RoundError> {
        Self::resume_exact_training_state_with_dp_profile_and_signer(
            config,
            model_template,
            optimizer,
            session,
            trust_policy,
            expected_dp_profile,
            None,
        )
    }

    /// Reconstruct exact training state (`ExactTrainingResume`) with optional explicit DP profile
    /// reconciliation (`C-04`) and immediate `manifest_signer` attachment (`M-04`).
    pub fn resume_exact_training_state_with_dp_profile_and_signer<O: SwarmOptimizer<Model = M>>(
        config: RoundCoordinatorConfig,
        model_template: M,
        optimizer: Option<&mut O>,
        session: &DataOpsSession,
        trust_policy: &TrustPolicy,
        expected_dp_profile: Option<(swarm_torch_core::dp::DpMechanismProfileV1, Option<f64>)>,
        manifest_signer: Option<KeyPair>,
    ) -> Result<Self, RoundError> {
        config.validate()?;
        let run_dir = session.sink().bundle().run_dir();
        let (_head, manifest, _status, resume_v2) = session
            .sink()
            .bundle()
            .verify_committed_head(trust_policy)?;
        if resume_v2.run_id != session.sink().bundle().run_id() {
            return Err(RoundError::RunIdMismatch {
                expected: session.sink().bundle().run_id(),
                got: resume_v2.run_id,
            });
        }

        let model: M = get_verified_checkpoint_model(
            run_dir,
            model_template,
            &resume_v2.model_digest,
            resume_v2.parameter_count,
        )?;
        let expected_cfg_hex =
            compute_base_config_policy_digest_hex(&config, model.num_parameters());
        if expected_cfg_hex != resume_v2.config_policy_digest_hex {
            return Err(RoundError::ResumeStateMismatch(format!(
                "coordinator config policy digest {} does not match committed checkpoint policy {}",
                expected_cfg_hex, resume_v2.config_policy_digest_hex
            )));
        }

        // Load and verify optimizer snapshot BEFORE mutating caller's `optimizer`!
        let loaded_opt_snapshot = if matches!(config.update_kind, UpdateKindV1::GradientV1) {
            if optimizer.is_none() {
                return Err(RoundError::ResumeStateMismatch(
                    "ExactTrainingResume with UpdateKindV1::GradientV1 requires Some(optimizer)"
                        .to_string(),
                ));
            }
            if resume_v2.round_id >= 1 {
                let opt_digest = resume_v2.optimizer_state_digest.as_ref().ok_or_else(|| {
                    RoundError::ResumeStateMismatch(
                        "missing optimizer_state_digest in committed GradientV1 checkpoint"
                            .to_string(),
                    )
                })?;
                Some(get_verified_optimizer_state_snapshot_v1(
                    run_dir,
                    opt_digest,
                    resume_v2.optimizer_state_bytes,
                )?)
            } else {
                None
            }
        } else if optimizer.is_some() {
            match resume_v2.optimizer_state_digest.as_ref() {
                Some(opt_digest) => Some(get_verified_optimizer_state_snapshot_v1(
                    run_dir,
                    opt_digest,
                    resume_v2.optimizer_state_bytes,
                )?),
                None => None,
            }
        } else {
            None
        };

        // Load and verify `cclip_center` (mandatory for `CenteredClipping` once >= 1 round committed).
        let restored_cclip_center = if matches!(
            config.aggregation,
            RobustAggregation::CenteredClipping { .. }
        ) && resume_v2.round_id >= 1
        {
            let cclip_digest = resume_v2.cclip_center_digest.as_ref().ok_or_else(|| {
                RoundError::ResumeStateMismatch(
                    "missing cclip_center_digest for CenteredClipping ExactTrainingResume"
                        .to_string(),
                )
            })?;
            Some(get_verified_cclip_center_v1(
                run_dir,
                cclip_digest,
                resume_v2.cclip_center_bytes,
                model.num_parameters(),
            )?)
        } else if let Some(cclip_digest) = resume_v2.cclip_center_digest.as_ref() {
            Some(get_verified_cclip_center_v1(
                run_dir,
                cclip_digest,
                resume_v2.cclip_center_bytes,
                model.num_parameters(),
            )?)
        } else {
            None
        };

        // Load and verify bounded `historical_anchors`.
        let restored_anchors = get_verified_historical_anchors_v1(
            run_dir,
            &resume_v2.historical_anchors_digest,
            Some(resume_v2.historical_anchors_bytes),
            model.num_parameters(),
        )?;
        if !restored_anchors.contains_key(&resume_v2.round_id) {
            return Err(RoundError::ResumeStateMismatch(format!(
                "historical_anchors missing anchor for committed round {}",
                resume_v2.round_id
            )));
        }

        // Reconstruct `dp_accountant` pinned to verified committed-head manifest (`AR-14-01`, `Wave 16B`, `C-04`).
        let dp_ledger_in_manifest = manifest
            .entries
            .iter()
            .any(|e| e.path == DP_LEDGER_REL_PATH);
        let dp_ledger_on_disk =
            path_is_present_confined(run_dir, std::path::Path::new(DP_LEDGER_REL_PATH))?;
        let (restored_dp_accountant, restored_dp_certified_q) = match resume_v2.dp_profile {
            Some(profile) => {
                if let Some((exp_prof, exp_q)) = expected_dp_profile {
                    if exp_prof != profile || exp_q != resume_v2.dp_certified_subsampling_q {
                        return Err(RoundError::ResumeStateMismatch(
                            "expected_dp_profile disagrees with committed CoordinatorResumeStateV2 dp_profile"
                                .to_string(),
                        ));
                    }
                }
                let certified_q = validate_dp_resume_profile_and_config_v1(
                    profile,
                    resume_v2.dp_certified_subsampling_q,
                    &config,
                    resume_v2.bucketing.is_some(),
                    resume_v2.fedasync_policy.is_some(),
                )?;
                let acc = reconstruct_dp_accountant_from_committed_head(
                    session.sink().bundle(),
                    &manifest,
                    profile,
                    true,
                )
                .map_err(|err| match err {
                    CryptoErrorOrIo::Crypto(c) => RoundError::PrivacyBudget(c),
                    CryptoErrorOrIo::Io(e) => RoundError::Io(e),
                })?;
                (Some(acc), certified_q)
            }
            None => {
                if resume_v2.dp_certified_subsampling_q.is_some() {
                    return Err(RoundError::ResumeStateMismatch(
                        "dp_certified_subsampling_q set in CoordinatorResumeStateV2 without dp_profile"
                            .to_string(),
                    ));
                }
                if dp_ledger_in_manifest {
                    return Err(RoundError::ResumeStateMismatch(
                        "dp/ledger.ndjson committed in manifest yet dp_profile missing in CoordinatorResumeStateV2"
                            .to_string(),
                    ));
                }
                if dp_ledger_on_disk {
                    // Round-1 pre-commit DP crash (`C-04`): fail closed unless caller explicitly
                    // supplies the reconciling DP profile so DP enforcement can NEVER silently drop!
                    let Some((profile, maybe_q)) = expected_dp_profile else {
                        return Err(RoundError::ResumeStateMismatch(
                            "dp/ledger.ndjson exists on disk while committed CoordinatorResumeStateV2 has dp_profile=None; refusing to resume unprotected"
                                .to_string(),
                        ));
                    };
                    let certified_q = validate_dp_resume_profile_and_config_v1(
                        profile,
                        maybe_q,
                        &config,
                        resume_v2.bucketing.is_some(),
                        resume_v2.fedasync_policy.is_some(),
                    )?;
                    let acc = reconstruct_dp_accountant_from_committed_head(
                        session.sink().bundle(),
                        &manifest,
                        profile,
                        true,
                    )
                    .map_err(|err| match err {
                        CryptoErrorOrIo::Crypto(c) => RoundError::PrivacyBudget(c),
                        CryptoErrorOrIo::Io(e) => RoundError::Io(e),
                    })?;
                    (Some(acc), certified_q)
                } else if let Some((profile, maybe_q)) = expected_dp_profile {
                    // Caller explicitly demanded DP enforcement (`F-04`):
                    // - On already-committed non-DP rounds (`round_id > 0`), fail closed instead of
                    //   silently dropping `expected_dp_profile`!
                    // - On genesis (`round_id == 0`) with no debits yet on disk, validate & attach
                    //   the requested DP accountant immediately so enforcement is live on resume.
                    if resume_v2.round_id > 0 {
                        return Err(RoundError::ResumeStateMismatch(
                            "expected_dp_profile supplied for committed non-DP bundle without dp_profile or dp/ledger.ndjson"
                                .to_string(),
                        ));
                    }
                    let certified_q = validate_dp_resume_profile_and_config_v1(
                        profile,
                        maybe_q,
                        &config,
                        resume_v2.bucketing.is_some(),
                        resume_v2.fedasync_policy.is_some(),
                    )?;
                    let acc = if certified_q.is_some() {
                        swarm_torch_core::dp::RdpAccountantV1::new_verified_mechanism(profile)
                            .map_err(RoundError::PrivacyBudget)?
                    } else {
                        swarm_torch_core::dp::RdpAccountantV1::new(profile)
                            .map_err(RoundError::PrivacyBudget)?
                    };
                    (Some(acc), certified_q)
                } else {
                    (None, None)
                }
            }
        };

        let restored_dp_binding_mode = resume_v2.dp_authority_binding_mode;
        if restored_dp_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            let committed_rounds = restored_dp_accountant
                .as_ref()
                .map(|acc| acc.committed_rounds())
                .unwrap_or(0);
            if resume_v2.dp_profile.is_none()
                || resume_v2.dp_certified_subsampling_q.is_none()
                || resume_v2.round_id == 0
                || !dp_ledger_in_manifest
                || restored_dp_certified_q.is_none()
                || !restored_dp_accountant
                    .as_ref()
                    .is_some_and(|acc| acc.guarantees_differential_privacy())
                || committed_rounds == 0
            {
                return Err(RoundError::ResumeStateMismatch(
                    "dp_authority_binding_mode is PrivateAuthorityBound without committed certified DP profile and manifest-verified dp/ledger.ndjson spend"
                        .to_string(),
                ));
            }
        }

        // Apply optimizer restore ONLY after all other CAS/manifest/config checks succeed.
        if let (Some(opt), Some(ref snapshot)) = (optimizer, loaded_opt_snapshot) {
            opt.restore_state(snapshot)
                .map_err(|e| RoundError::OptimizerStateError(format!("{e:?}")))?;
        }

        let replay = Self::build_replay_protection(&config, resume_v2.replay_timestamp_floor_secs);
        let restored_equivocated: BTreeSet<PeerId> =
            resume_v2.equivocated_peers.iter().copied().collect();
        let coordinator_instance_token =
            os_random_32_nonzero().map_err(RoundError::PrivacyBudget)?;

        Ok(Self {
            run_id: resume_v2.run_id,
            swarm_instance_id: resume_v2.swarm_instance_id,
            coordinator_peer_id: resume_v2.coordinator_peer_id,
            coordinator_instance_token,
            coordinator_generation: resume_v2.generation,
            config,
            current_round: resume_v2.next_round_id,
            model,
            parent_digest: resume_v2.model_digest,
            parent_recipe_key: resume_v2.recipe_key,
            parent_asset_key: resume_v2.checkpoint_asset_key,
            historical_digests: resume_v2.historical_digests,
            replay,
            admitted: BTreeMap::new(),
            lora_admitted_digests: BTreeMap::new(),
            equivocated: restored_equivocated,
            cclip_center: restored_cclip_center,
            bucketing: resume_v2.bucketing,
            last_bucketing_report: None,
            sparse_round: None,
            last_sparse_bandwidth_report: None,
            dp_accountant: restored_dp_accountant,
            dp_certified_subsampling_q: restored_dp_certified_q,
            dp_active_sampled_cohort: None,
            dp_collection_cutoff: None,
            dp_authority_binding_mode: restored_dp_binding_mode,
            fedasync_policy: resume_v2.fedasync_policy,
            fedasync_hinge_threshold: resume_v2.fedasync_hinge_threshold,
            fedasync_clip_norm: resume_v2.fedasync_clip_norm,
            historical_anchors: restored_anchors,
            manifest_signer,
            fail_post_head_legacy_resume_once: false,
            #[cfg(test)]
            fail_point: None,
        })
    }

    /// Dispatch coordinator restoration via an explicit [`RestoreModeV1`] (`ST-04`).
    pub fn restore_with_mode<O: SwarmOptimizer<Model = M>>(
        mode: RestoreModeV1,
        config: RoundCoordinatorConfig,
        model_template: M,
        optimizer: Option<&mut O>,
        session: &DataOpsSession,
        trust_policy: &TrustPolicy,
    ) -> Result<Self, RoundError> {
        match mode {
            RestoreModeV1::WeightsOnlyRestore => {
                Self::restore_weights_only(config, model_template, session, trust_policy)
            }
            RestoreModeV1::ExactTrainingResume => Self::resume_exact_training_state(
                config,
                model_template,
                optimizer,
                session,
                trust_policy,
            ),
        }
    }

    /// Legacy unauthenticated v1 coordinator resume helper — rejected fail-closed (`ST-04`).
    ///
    /// Use [`Self::resume_exact_training_state`] or [`Self::restore_weights_only`] which verify
    /// `checkpoints/committed_head.json`, manifest signatures (`TrustPolicy`), `dp/ledger.ndjson`,
    /// optimizer state, `cclip_center`, and `historical_anchors` (`ST-04`).
    #[deprecated(
        note = "unauthenticated v1 resume fails closed; use resume_exact_training_state or restore_weights_only (ST-04)"
    )]
    pub fn from_resume_state(
        _config: RoundCoordinatorConfig,
        _model_template: M,
        _resume_state: &RoundResumeStateV1,
        _session: &DataOpsSession,
    ) -> Result<Self, RoundError> {
        Err(RoundError::ResumeStateMismatch(
            "unauthenticated from_resume_state fails closed; use resume_exact_training_state or restore_weights_only"
                .to_string(),
        ))
    }

    /// Attach an Ed25519 manifest signing key so Step 3 signs every committed round manifest
    /// prior to publishing `checkpoints/committed_head.json` (`ST-04`).
    pub fn with_manifest_signer(mut self, signer: KeyPair) -> Self {
        self.manifest_signer = Some(signer);
        self
    }

    /// Configure or clear the Step 3 manifest signing key (`ST-04`).
    pub fn set_manifest_signer(&mut self, signer: Option<KeyPair>) {
        self.manifest_signer = signer;
    }

    /// Inject a one-shot live-process I/O error on the post-head legacy `round_resume_state.json`
    /// mirror write (`Plan Addendum #3`, `Wave 17B-3` conformance testing).
    #[doc(hidden)]
    pub fn inject_post_head_legacy_resume_io_error_once(&mut self) {
        self.fail_post_head_legacy_resume_once = true;
    }

    #[cfg(test)]
    pub(crate) fn set_test_commit_fail_point(&mut self, fp: CommitFailPoint) {
        self.fail_point = Some(fp);
    }

    /// Configure conservative `$s$-Bucketing` pre-aggregation for subsequent rounds (`ADR-0019` §4, `W11-01`).
    pub fn set_bucketing(&mut self, bucketing: Option<BucketingConfig>) -> Result<(), RoundError> {
        if bucketing.is_some() && self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        let next_gen = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        self.bucketing = bucketing;
        self.coordinator_generation = next_gen;
        Ok(())
    }

    /// Override the coordinator's [`swarm_instance_id`](Self::swarm_instance_id) and
    /// [`coordinator_peer_id`](Self::coordinator_peer_id), bumping `coordinator_generation`.
    pub fn with_coordinator_identity(
        mut self,
        swarm_instance_id: [u8; 16],
        coordinator_peer_id: PeerId,
    ) -> Result<Self, RoundError> {
        let next_gen = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        self.swarm_instance_id = swarm_instance_id;
        self.coordinator_peer_id = coordinator_peer_id;
        self.coordinator_generation = next_gen;
        Ok(self)
    }

    /// Borrow the `$s$-Bucketing` execution report from the most recently finalized round.
    pub const fn last_bucketing_report(&self) -> Option<&BucketExecutionReport> {
        self.last_bucketing_report.as_ref()
    }

    /// Borrow the current [`CenteredClipping`] reference center $v^{(r-1)}$, if initialized.
    pub fn cclip_center(&self) -> Option<&[f32]> {
        self.cclip_center.as_deref()
    }

    /// Explicitly seed or restore the [`CenteredClipping`] reference center $v^{(r-1)}$ (`ADR-0019` §4).
    pub fn set_cclip_center(&mut self, center: Vec<f32>) -> Result<(), RoundError> {
        let expected = self.model.num_parameters();
        if center.len() != expected {
            return Err(RoundError::DimensionMismatch {
                expected,
                got: center.len(),
            });
        }
        for &val in &center {
            if val.is_nan() {
                return Err(RoundError::Aggregation(CoreError::NanDetected));
            }
            if val.is_infinite() {
                return Err(RoundError::Aggregation(CoreError::InfDetected));
            }
        }
        self.cclip_center = Some(center);
        Ok(())
    }

    /// Bound run identifier.
    pub const fn run_id(&self) -> RunId {
        self.run_id
    }

    /// Scoped swarm instance identifier expected on v2 deliveries and session handshakes.
    pub const fn swarm_instance_id(&self) -> [u8; 16] {
        self.swarm_instance_id
    }

    /// Local coordinator recipient [`PeerId`] expected as `intended_recipient` on v2 deliveries.
    pub const fn coordinator_peer_id(&self) -> PeerId {
        self.coordinator_peer_id
    }

    /// Monotonic coordinator generation incremented on every committed round or policy mutation.
    pub const fn coordinator_generation(&self) -> u64 {
        self.coordinator_generation
    }

    /// Number of active entries currently tracked by `ReplayProtection`.
    pub fn replay_cache_size(&self) -> usize {
        self.replay.cache_size()
    }

    /// Number of registered, pending v2 session recovery challenges.
    pub fn replay_pending_challenge_count(&self) -> usize {
        self.replay.pending_challenge_count()
    }

    /// Number of peers revoked for equivocation in `current_round`.
    pub fn equivocated_count(&self) -> usize {
        self.equivocated.len()
    }

    /// Deterministic SHA-256 context/aggregation policy digest bound into v2 updates & handshakes.
    pub fn context_policy_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(CONTEXT_POLICY_DIGEST_DOMAIN_V1);
        hasher.update(self.swarm_instance_id);
        hasher.update(self.run_id.as_bytes());
        hasher.update(self.coordinator_peer_id.as_bytes());
        hasher.update((self.model.num_parameters() as u64).to_le_bytes());

        hash_round_coordinator_config(&mut hasher, &self.config);

        match self.fedasync_policy {
            Some(p) => {
                hasher.update([1u8]);
                hasher.update(p.base_alpha.to_bits().to_le_bytes());
                hasher.update(p.max_staleness_rounds.to_le_bytes());
                hasher.update(p.polynomial_decay_exponent.to_bits().to_le_bytes());
                hasher.update(self.fedasync_hinge_threshold.to_le_bytes());
                match self.fedasync_clip_norm {
                    Some(tau) => {
                        hasher.update([1u8]);
                        hasher.update(tau.to_bits().to_le_bytes());
                    }
                    None => hasher.update([0u8]),
                }
            }
            None => hasher.update([0u8]),
        }

        match self.bucketing {
            Some(b) => {
                hasher.update([1u8]);
                hasher.update((b.bucket_size as u64).to_le_bytes());
                hasher.update((b.byzantine_count as u64).to_le_bytes());
                hasher.update(b.round_seed);
                let rem_tag: u8 = match b.remainder_policy {
                    BucketRemainderPolicy::StrictExactMultiple => 1,
                    BucketRemainderPolicy::DropRemainderDeterministic => 2,
                };
                hasher.update([rem_tag]);
            }
            None => hasher.update([0u8]),
        }

        if let (Some(q), Some(acc)) = (self.dp_certified_subsampling_q, self.dp_accountant.as_ref())
        {
            if acc.guarantees_differential_privacy() {
                let p = acc.profile();
                hasher.update(b"dp_fedavg_v1");
                hasher.update(p.clipping_radius_tau.to_bits().to_le_bytes());
                hasher.update(p.noise_multiplier.to_bits().to_le_bytes());
                hasher.update(p.target_delta.to_bits().to_le_bytes());
                hasher.update(p.max_epsilon.to_bits().to_le_bytes());
                hasher.update(q.to_bits().to_le_bytes());
                let adj_tag: u8 = match p.adjacency {
                    swarm_torch_core::dp::DpAdjacencyV1::AddRemoveOne => 1,
                    swarm_torch_core::dp::DpAdjacencyV1::ReplaceOne => 2,
                };
                let conv_tag: u8 = match p.conversion_formula {
                    swarm_torch_core::dp::DpConversionFormulaV1::Mironov2017 => 1,
                    swarm_torch_core::dp::DpConversionFormulaV1::Balle2020Tight => 2,
                };
                hasher.update([adj_tag, conv_tag]);
            }
        }

        hasher.finalize().into()
    }

    /// Return the originating coordinator identity and policy binding stamped into Stage B/C proof
    /// tokens (`Plan Addendum #5.1`, `Wave 17B-3`).
    pub fn origin_context(&self) -> CoordinatorOriginContextV1 {
        CoordinatorOriginContextV1 {
            swarm_instance_id: self.swarm_instance_id,
            run_id: self.run_id,
            policy_digest: self.context_policy_digest(),
            coordinator_instance_token: self.coordinator_instance_token,
        }
    }

    fn verify_origin_context(&self, got: &CoordinatorOriginContextV1) -> Result<(), RoundError> {
        let expected = self.origin_context();
        if *got != expected {
            return Err(RoundError::CoordinatorContextMismatch {
                expected: Box::new(expected),
                got: Box::new(*got),
            });
        }
        Ok(())
    }

    /// Export an immutable [`ExpectedRoundContextV1`] snapshot for Stage B validation (`ST-01`).
    pub fn expected_round_context(&self) -> ExpectedRoundContextV1 {
        let active_sparse_round =
            self.sparse_round
                .as_ref()
                .map(|s| ExpectedSparseRoundSnapshotV1 {
                    context: s.context.clone(),
                    context_digest: s.context_digest,
                    phase: s.phase,
                    committed_roots: s
                        .commitments
                        .iter()
                        .map(|(&p, entry)| (p, entry.commitment))
                        .collect(),
                    verifier: s.verifier.clone(),
                });
        let dp_sampled_cohort_snapshot = self
            .dp_active_sampled_cohort
            .as_ref()
            .map(|c| c.sampled_peers().clone());
        let policy_digest = self.context_policy_digest();
        let origin_context = CoordinatorOriginContextV1 {
            swarm_instance_id: self.swarm_instance_id,
            run_id: self.run_id,
            policy_digest,
            coordinator_instance_token: self.coordinator_instance_token,
        };
        ExpectedRoundContextV1 {
            origin_context,
            swarm_instance_id: self.swarm_instance_id,
            coordinator_peer_id: self.coordinator_peer_id,
            run_id: self.run_id,
            active_round_id: self.current_round,
            max_staleness: self.config.max_staleness,
            accepted_parent_digest: self.parent_digest,
            historical_digests_snapshot: self.historical_digests.clone(),
            historical_anchor_rounds: self.historical_anchors.keys().copied().collect(),
            expected_update_kind: self.config.update_kind,
            expected_param_count: self.model.num_parameters(),
            cohort_allowlist_snapshot: self.config.authorized_cohort.clone(),
            equivocated_snapshot: self.equivocated.clone(),
            context_policy_digest: policy_digest,
            fedasync_policy: self.fedasync_policy,
            coordinator_generation: self.coordinator_generation,
            active_sparse_round,
            dp_certified_subsampling_q: if self.is_certified_dp_active() {
                self.dp_certified_subsampling_q
            } else {
                None
            },
            dp_sampled_cohort_snapshot,
        }
    }

    /// Register a receiver-issued v2 session handshake challenge (`ST-03`).
    pub fn register_session_challenge_v2(
        &mut self,
        challenge: SessionHandshakeChallengeV2,
    ) -> Result<(), RoundError> {
        if challenge.swarm_instance_id != self.swarm_instance_id {
            return Err(RoundError::SwarmInstanceMismatch {
                expected: self.swarm_instance_id,
                got: challenge.swarm_instance_id,
            });
        }
        let challenge_run_id = RunId::from_bytes(challenge.run_id);
        if challenge_run_id != self.run_id {
            return Err(RoundError::RunIdMismatch {
                expected: self.run_id,
                got: challenge_run_id,
            });
        }
        if challenge.receiver_peer != self.coordinator_peer_id {
            return Err(RoundError::UnauthorizedPeer(challenge.receiver_peer));
        }
        let expected_policy = self.context_policy_digest();
        if challenge.policy_digest != expected_policy {
            return Err(RoundError::ContextPolicyDigestMismatch {
                expected: expected_policy,
                got: challenge.policy_digest,
            });
        }
        if self.equivocated.contains(&challenge.sender_peer) {
            return Err(RoundError::EquivocationRejected {
                sender: challenge.sender_peer,
                round_id: self.current_round,
            });
        }
        self.replay
            .register_recovery_challenge_v2(challenge)
            .map_err(RoundError::ReplayRejected)
    }

    /// Complete a receiver-bound v2 session handshake atomically (`ST-03`).
    pub fn complete_session_handshake_v2(
        &mut self,
        sender_public_key: &[u8; 32],
        signature: &Signature,
        current_time: u32,
    ) -> Result<ReplayRecordKeyV2, RoundError> {
        self.replay
            .complete_recovery_handshake_v2(
                self.swarm_instance_id,
                *self.run_id.as_bytes(),
                sender_public_key,
                signature,
                current_time,
            )
            .map_err(RoundError::ReplayRejected)
    }

    /// Current active round number (starts at `1` after genesis initialization).
    pub const fn current_round(&self) -> u64 {
        self.current_round
    }

    /// Reference to the current committed global model ($w_{\text{parent}}$).
    pub const fn model(&self) -> &M {
        &self.model
    }

    /// Content digest of the current committed global model checkpoint.
    pub const fn parent_digest(&self) -> CheckpointContentDigestV1 {
        self.parent_digest
    }

    /// Recipe key of the current committed global model checkpoint.
    pub const fn parent_recipe_key(&self) -> CheckpointRecipeKeyV1 {
        self.parent_recipe_key
    }

    /// Number of currently admitted non-equivocating peers for `current_round`
    /// (verified Phase-2 openings when a two-phase sparse round is active).
    pub fn admitted_count(&self) -> usize {
        if let Some(ref sparse) = self.sparse_round {
            sparse.openings.len()
        } else {
            self.admitted.len()
        }
    }

    /// Whether the active round is ready for finalization without conditioning certified DP on
    /// realized quorum (`MED-DP-01`, `Wave 17B-3`):
    /// - For non-DP rounds: `admitted_count() >= config.min_quorum`.
    /// - For certified DP rounds: `dp_sampled_round_complete()` (never conditioning on `min_quorum`;
    ///   use [`Self::has_quorum_at`] to align release with the public persisted collection deadline).
    pub fn has_quorum(&self) -> bool {
        if self.is_certified_dp_active() {
            self.dp_sampled_round_complete()
        } else {
            self.admitted_count() >= self.config.min_quorum
        }
    }

    /// Deadline-aligned readiness check (`MED-DP-01`, `Plan Addendum #2`):
    /// - Under certified DP with Poisson subsampling ($q < 1.0$), returns `true` **strictly** when
    ///   an active sampled cohort exists AND the persisted public collection cutoff has been reached
    ///   (never short-circuiting on private sample completion, so external timing cannot leak
    ///   $|S_t| = 0$ or realized cohort size).
    /// - Under full-participation certified DP ($q = 1.0$), returns `true` when the persisted
    ///   collection cutoff is reached or all non-equivocated peers have submitted.
    /// - For non-DP rounds, returns `admitted_count() >= config.min_quorum`.
    pub fn has_quorum_at(
        &self,
        clock_epoch_id: u64,
        now_unix_secs: u64,
    ) -> Result<bool, RoundError> {
        if self.is_certified_dp_active() {
            if self.dp_certified_subsampling_q.is_some_and(|q| q < 1.0) {
                if self.dp_active_sampled_cohort.is_none() {
                    return Ok(false);
                }
                return self.dp_collection_deadline_reached(clock_epoch_id, now_unix_secs);
            }
            if self.dp_collection_deadline_reached(clock_epoch_id, now_unix_secs)? {
                return Ok(true);
            }
            Ok(self.dp_sampled_round_complete())
        } else {
            Ok(self.admitted_count() >= self.config.min_quorum)
        }
    }

    /// Active two-phase `SharedSeedSparse` round context, if one has begun (`ST-12`).
    pub fn active_sparse_round_context(&self) -> Option<&SparseRoundContextV1> {
        self.sparse_round.as_ref().map(|s| &s.context)
    }

    /// Active two-phase `SharedSeedSparse` phase, if one has begun (`ST-12`).
    pub fn active_sparse_round_phase(&self) -> Option<SparseRoundPhaseV1> {
        self.sparse_round.as_ref().map(|s| s.phase)
    }

    /// Cohort Phase-1 commitment transcript root for the active sparse round once frozen (`ST-12`).
    pub fn active_sparse_commitments_root(&self) -> Option<[u8; 32]> {
        self.sparse_round
            .as_ref()
            .and_then(|s| s.verifier.as_ref().map(|v| v.commitments_root()))
    }

    /// Single cohort-wide shared round seed for the active sparse round once frozen (`ST-12`).
    pub fn active_sparse_shared_seed(&self) -> Option<[u8; 32]> {
        self.sparse_round
            .as_ref()
            .and_then(|s| s.verifier.as_ref().map(|v| v.shared_round_seed()))
    }

    /// Honest two-phase wire bandwidth breakdown for the most recently committed sparse round (`ST-12`).
    pub fn last_sparse_bandwidth_report(&self) -> Option<&SharedSeedBandwidthReportV1> {
        self.last_sparse_bandwidth_report.as_ref()
    }

    /// Legacy unverified round submission entrypoint — rejected fail-closed (`ST-01`).
    ///
    /// Use [`Self::prepare_verified_delivery`] -> [`ExpectedRoundContextV1::validate_sync_submission`]
    /// -> [`Self::commit_prepared_submission`] -> [`Self::submit_verified_update`] (or the
    /// convenience [`Self::submit_verified_delivery`]).
    #[deprecated(
        note = "unverified ingress fails closed; use submit_verified_delivery or the 3-stage pipeline"
    )]
    #[allow(deprecated)]
    pub fn submit_peer_update(
        &mut self,
        _submission: PeerRoundSubmissionV1,
        _now_secs: u64,
    ) -> Result<SubmissionDecision, RoundError> {
        Err(RoundError::UnverifiedSubmissionRejected)
    }

    /// Stage A (`&self`, zero state mutation): bounded-deserialize and cryptographically verify a
    /// signed [`BundledGossipDeliveryV2`] wire frame against `&self.replay` without consuming any
    /// replay sequence state (`ST-01`, `ST-03`).
    pub fn prepare_verified_delivery(
        &self,
        delivery_bytes: &[u8],
        max_delivery_bytes: usize,
        now_secs: u64,
    ) -> Result<PreparedSubmissionV1, RoundError> {
        let delivery =
            BundledGossipDeliveryV2::from_bytes_bounded(delivery_bytes, max_delivery_bytes)?;
        self.prepare_verified_delivery_inner(&delivery, delivery_bytes.len(), now_secs)
    }

    /// Stage A (`&self`, zero state mutation) over an already-deserialized
    /// [`BundledGossipDeliveryV2`] (`ST-01`, `ST-03`).
    pub fn prepare_verified_delivery_struct(
        &self,
        delivery: &BundledGossipDeliveryV2,
        now_secs: u64,
    ) -> Result<PreparedSubmissionV1, RoundError> {
        let wire_bytes = delivery
            .to_bytes()
            .map(|b| b.len())
            .unwrap_or(delivery.inner.encoded_payload.len());
        self.prepare_verified_delivery_inner(delivery, wire_bytes, now_secs)
    }

    fn prepare_verified_delivery_inner(
        &self,
        delivery: &BundledGossipDeliveryV2,
        wire_bytes: usize,
        now_secs: u64,
    ) -> Result<PreparedSubmissionV1, RoundError> {
        let now_u32 = u32::try_from(now_secs).map_err(|_| {
            RoundError::ReplayRejected(ReplayError::Expired {
                ts: delivery.wrapper.timestamp_secs,
                now: u32::MAX,
                window: self.config.max_clock_skew_secs,
            })
        })?;
        let (originator, replay_admission) = delivery.verify_for_recipient_v2_prepared(
            self.coordinator_peer_id,
            &self.replay,
            now_u32,
        )?;
        let max_elements = self
            .model
            .num_parameters()
            .min(swarm_torch_core::compression::DEFAULT_MAX_COMPRESSION_ELEMENTS);
        let payload =
            decode_prepared_payload_v2(&delivery.inner, originator, wire_bytes, max_elements)?;
        Ok(PreparedSubmissionV1 {
            sender: originator,
            swarm_instance_id: delivery.inner.swarm_instance_id,
            run_id: RunId::from_bytes(delivery.inner.run_id),
            round_id: delivery.inner.round_id,
            base_checkpoint_digest: CheckpointContentDigestV1(
                delivery.inner.base_checkpoint_digest,
            ),
            context_policy_digest: delivery.inner.context_policy_digest,
            payload_kind: delivery.inner.payload_kind,
            reported_examples: if delivery.inner.reported_examples == 0 {
                None
            } else {
                Some(delivery.inner.reported_examples)
            },
            payload,
            replay_admission,
        })
    }

    /// Stage C (synchronous round): verify `coordinator_generation` still matches, commit the
    /// prepared replay sequence atomically, and emit a sealed [`VerifiedRoundSubmissionV1`] (`ST-01`).
    ///
    /// Fails closed with [`RoundError::DpAuthorityRequired`] BEFORE mutating replay state when
    /// bound to a private DP authority (`T1-C01`); use [`Self::submit_verified_delivery_with_authority`].
    pub fn commit_prepared_submission(
        &mut self,
        validated: ValidatedRoundSubmissionV1,
    ) -> Result<VerifiedRoundSubmissionV1, RoundError> {
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        self.commit_prepared_submission_inner(validated)
    }

    fn commit_prepared_submission_inner(
        &mut self,
        validated: ValidatedRoundSubmissionV1,
    ) -> Result<VerifiedRoundSubmissionV1, RoundError> {
        self.verify_origin_context(&validated.origin_context)?;
        if validated.coordinator_generation != self.coordinator_generation {
            return Err(RoundError::StaleCoordinatorGeneration {
                expected: self.coordinator_generation,
                got: validated.coordinator_generation,
            });
        }
        if self.sparse_round.is_some() {
            return Err(RoundError::InvalidWirePayload(
                "dense update submission is disallowed while a two-phase SharedSeedSparse round is active"
                    .to_string(),
            ));
        }
        if self.equivocated.contains(&validated.sender) {
            return Err(RoundError::EquivocationRejected {
                sender: validated.sender,
                round_id: self.current_round,
            });
        }
        self.check_dp_sampled_cohort_membership(validated.sender)?;
        let sequence = validated.replay_admission.sequence();
        self.replay
            .commit_prepared_admission(validated.replay_admission)
            .map_err(RoundError::ReplayRejected)?;
        Ok(VerifiedRoundSubmissionV1 {
            origin_context: validated.origin_context,
            coordinator_generation: validated.coordinator_generation,
            round_id: validated.target_round_id,
            sender: validated.sender,
            sequence,
            canonical_payload_digest: validated.canonical_payload_digest,
            values: validated.values,
            reported_examples: validated.reported_examples,
        })
    }

    /// Admit a sealed [`VerifiedRoundSubmissionV1`] produced by Stage C (`ST-01`).
    pub fn submit_verified_update(
        &mut self,
        verified: VerifiedRoundSubmissionV1,
    ) -> Result<SubmissionDecision, RoundError> {
        self.verify_origin_context(&verified.origin_context)?;
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        if self.sparse_round.is_some() {
            return Err(RoundError::InvalidWirePayload(
                "dense update submission is disallowed while a two-phase SharedSeedSparse round is active"
                    .to_string(),
            ));
        }
        if verified.coordinator_generation != self.coordinator_generation {
            return Err(RoundError::StaleCoordinatorGeneration {
                expected: self.coordinator_generation,
                got: verified.coordinator_generation,
            });
        }
        if verified.round_id != self.current_round {
            return Err(RoundError::StaleRoundRejected {
                submission_round: verified.round_id,
                current_round: self.current_round,
                max_staleness: self.config.max_staleness,
            });
        }
        if self.equivocated.contains(&verified.sender) {
            return Err(RoundError::EquivocationRejected {
                sender: verified.sender,
                round_id: self.current_round,
            });
        }
        self.check_dp_sampled_cohort_membership(verified.sender)?;
        if !self.lora_admitted_digests.is_empty() {
            return Err(RoundError::InvalidWirePayload(
                "dense update submission is disallowed while LoRA submissions are active in the same round"
                    .to_string(),
            ));
        }

        if let Some(existing) = self.admitted.get(&verified.sender) {
            if existing.payload_digest == verified.canonical_payload_digest {
                return Ok(SubmissionDecision::DuplicateIdempotentAck);
            }
            self.admitted.remove(&verified.sender);
            self.equivocated.insert(verified.sender);
            return Err(RoundError::EquivocationRejected {
                sender: verified.sender,
                round_id: self.current_round,
            });
        }

        let grad_update = GradientUpdate {
            sender: *verified.sender.as_bytes(),
            sequence: verified.sequence,
            gradients: verified.values,
            round_id: self.current_round,
        };
        self.admitted.insert(
            verified.sender,
            AdmittedPeerEntry {
                payload_digest: verified.canonical_payload_digest,
                update: grad_update,
                reported_examples: verified.reported_examples,
            },
        );

        Ok(SubmissionDecision::Admitted {
            admitted_count: self.admitted.len(),
            min_quorum: self.config.min_quorum,
        })
    }

    /// Begin Step 1 of a two-phase collective `SharedSeedSparse` round inside `current_round`
    /// (`ST-12`), freezing `frozen_roster = config.authorized_cohort` and publishing
    /// [`SparseRoundContextV1`] prior to Phase-1 commitments.
    pub fn begin_sparse_round_v1(
        &mut self,
        sparsity_k: u32,
        scaling: SharedSeedScalingProfile,
        beacon_policy: SparseBeaconPolicyV1,
    ) -> Result<SparseRoundContextV1, RoundError> {
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if self.sparse_round.is_some() {
            return Err(RoundError::InvalidWirePayload(
                "two-phase SharedSeedSparse round is already active in current_round".to_string(),
            ));
        }
        if !self.admitted.is_empty() || !self.lora_admitted_digests.is_empty() {
            return Err(RoundError::InvalidWirePayload(
                "cannot start SharedSeedSparse round after dense or LoRA submissions were admitted"
                    .to_string(),
            ));
        }
        if self.config.authorized_cohort.is_empty() {
            return Err(RoundError::Config(RoundConfigError::EmptyCohort));
        }
        let d_u32 = u32::try_from(self.model.num_parameters()).map_err(|_| {
            RoundError::InvalidWirePayload("model parameter count exceeds u32".to_string())
        })?;
        let context = SparseRoundContextV1 {
            swarm_instance_id: self.swarm_instance_id,
            run_id: *self.run_id.as_bytes(),
            round_id: self.current_round,
            base_checkpoint_digest: *self.parent_digest.as_bytes(),
            frozen_roster: self.config.authorized_cohort.clone(),
            original_len: d_u32,
            sparsity_k,
            scaling,
            sampler_version: SHARED_SEED_SAMPLER_VERSION_V1,
        };
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let context_digest = context.context_digest().map_err(|e| {
            RoundError::InvalidWirePayload(format!("invalid SparseRoundContextV1: {e:?}"))
        })?;
        self.coordinator_generation = next_generation;
        self.sparse_round = Some(ActiveSparseRoundV1 {
            context: context.clone(),
            context_digest,
            beacon_policy,
            phase: SparseRoundPhaseV1::CollectingCommitments,
            commitments: BTreeMap::new(),
            verifier: None,
            openings: BTreeMap::new(),
        });
        Ok(context)
    }

    /// Stage C (two-phase `SharedSeedSparse` Phase 1): verify `coordinator_generation`,
    /// consume replay state, detect equivocation, and record the peer's Phase-1 commitment (`ST-12`).
    pub fn commit_sparse_commitment_submission(
        &mut self,
        validated: ValidatedSparseCommitmentV1,
    ) -> Result<SubmissionDecision, RoundError> {
        self.verify_origin_context(&validated.origin_context)?;
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if validated.coordinator_generation != self.coordinator_generation {
            return Err(RoundError::StaleCoordinatorGeneration {
                expected: self.coordinator_generation,
                got: validated.coordinator_generation,
            });
        }
        let current_round = self.current_round;
        let min_quorum = self.config.min_quorum;
        if validated.round_id != current_round {
            return Err(RoundError::StaleRoundRejected {
                submission_round: validated.round_id,
                current_round,
                max_staleness: 0,
            });
        }
        if self.equivocated.contains(&validated.sender) {
            return Err(RoundError::EquivocationRejected {
                sender: validated.sender,
                round_id: current_round,
            });
        }
        let existing_digest = {
            let sparse = self.sparse_round.as_ref().ok_or_else(|| {
                RoundError::InvalidWirePayload(
                    "no two-phase SharedSeedSparse round is active".to_string(),
                )
            })?;
            if sparse.phase != SparseRoundPhaseV1::CollectingCommitments {
                return Err(RoundError::InvalidWirePayload(
                    "Phase-1 commitment window is closed for the active sparse round".to_string(),
                ));
            }
            if validated.context_digest != sparse.context_digest {
                return Err(RoundError::InvalidWirePayload(
                    "SharedSeedCommitmentMessageV1 context_digest mismatch".to_string(),
                ));
            }
            sparse
                .commitments
                .get(&validated.sender)
                .map(|entry| entry.payload_digest)
        };

        self.replay
            .commit_prepared_admission(validated.replay_admission)
            .map_err(RoundError::ReplayRejected)?;

        let sparse = self.sparse_round.as_mut().ok_or_else(|| {
            RoundError::InvalidWirePayload(
                "no two-phase SharedSeedSparse round is active".to_string(),
            )
        })?;
        if let Some(prev_digest) = existing_digest {
            if prev_digest == validated.canonical_payload_digest {
                return Ok(SubmissionDecision::DuplicateIdempotentAck);
            }
            sparse.commitments.remove(&validated.sender);
            self.equivocated.insert(validated.sender);
            return Err(RoundError::EquivocationRejected {
                sender: validated.sender,
                round_id: current_round,
            });
        }

        sparse.commitments.insert(
            validated.sender,
            AdmittedSparseCommitmentV1 {
                payload_digest: validated.canonical_payload_digest,
                commitment: validated.commitment,
                wire_bytes: validated.wire_bytes,
            },
        );
        Ok(SubmissionDecision::Admitted {
            admitted_count: sparse.commitments.len(),
            min_quorum,
        })
    }

    /// Execute Stages A -> B -> C + admission for a Phase-1 pre-seed commitment wire frame (`ST-12`).
    pub fn submit_sparse_commitment_delivery(
        &mut self,
        delivery_bytes: &[u8],
        max_delivery_bytes: usize,
        now_secs: u64,
    ) -> Result<SubmissionDecision, RoundError> {
        let prepared =
            self.prepare_verified_delivery(delivery_bytes, max_delivery_bytes, now_secs)?;
        let ctx = self.expected_round_context();
        let validated = ctx.validate_sparse_commitment_submission(prepared)?;
        self.commit_sparse_commitment_submission(validated)
    }

    /// Steps 3 & 4 of two-phase `SharedSeedSparse`: freeze Phase-1 commitments into canonical
    /// `commitments_root`, verify the post-commit randomness `beacon` against policy, and derive
    /// the single collective `shared_round_seed` shared by all cohort contributors (`ST-12`).
    pub fn finalize_sparse_commitments_with_beacon(
        &mut self,
        beacon: &SparseBeaconRevealV1,
    ) -> Result<([u8; 32], [u8; 32]), RoundError> {
        let min_quorum = self.config.min_quorum;
        let swarm_instance_id = self.swarm_instance_id;
        let run_id = self.run_id;
        let current_round = self.current_round;

        let sparse = self.sparse_round.as_ref().ok_or_else(|| {
            RoundError::InvalidWirePayload(
                "no two-phase SharedSeedSparse round is active".to_string(),
            )
        })?;
        if sparse.phase != SparseRoundPhaseV1::CollectingCommitments {
            return Err(RoundError::InvalidWirePayload(
                "Phase-1 commitment transcript is already finalized".to_string(),
            ));
        }
        if sparse.commitments.len() < min_quorum {
            return Err(RoundError::InsufficientQuorum {
                admitted: sparse.commitments.len(),
                min_quorum,
            });
        }

        let pairs: Vec<(PeerId, PreSeedVectorCommitmentV1)> = sparse
            .commitments
            .iter()
            .map(|(&p, entry)| (p, entry.commitment))
            .collect();
        let commitments_root = compute_commitments_root_v1(&sparse.context_digest, &pairs)
            .map_err(|e| {
                RoundError::InvalidWirePayload(format!(
                    "failed to compute Phase-1 commitments_root: {e:?}"
                ))
            })?;

        beacon.verify(
            &sparse.beacon_policy,
            &swarm_instance_id,
            run_id,
            current_round,
            &sparse.context_digest,
            &commitments_root,
        )?;

        let shared_round_seed = derive_context_bound_round_seed_v1(
            &sparse.context_digest,
            &commitments_root,
            &beacon.beacon_r,
        );
        let verifier = SharedSeedCoordinateVerifier::try_new(
            sparse.context.clone(),
            commitments_root,
            shared_round_seed,
        )
        .map_err(|e| {
            RoundError::InvalidWirePayload(format!(
                "failed to construct SharedSeedCoordinateVerifier: {e:?}"
            ))
        })?;

        let sparse_mut = self.sparse_round.as_mut().expect("verified above");
        sparse_mut.verifier = Some(verifier);
        sparse_mut.phase = SparseRoundPhaseV1::CollectingOpenings;
        Ok((commitments_root, shared_round_seed))
    }

    /// Stage C (two-phase `SharedSeedSparse` Phase 2): verify `coordinator_generation`,
    /// consume replay state, detect equivocation, and admit a Merkle-verified projected opening
    /// onto common support $S_{\text{round}}$ (`ST-12`).
    pub fn commit_sparse_opening_submission(
        &mut self,
        validated: ValidatedSparseOpeningV1,
    ) -> Result<SubmissionDecision, RoundError> {
        self.verify_origin_context(&validated.origin_context)?;
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if validated.coordinator_generation != self.coordinator_generation {
            return Err(RoundError::StaleCoordinatorGeneration {
                expected: self.coordinator_generation,
                got: validated.coordinator_generation,
            });
        }
        let current_round = self.current_round;
        let min_quorum = self.config.min_quorum;
        if validated.round_id != current_round {
            return Err(RoundError::StaleRoundRejected {
                submission_round: validated.round_id,
                current_round,
                max_staleness: 0,
            });
        }
        if self.equivocated.contains(&validated.sender) {
            return Err(RoundError::EquivocationRejected {
                sender: validated.sender,
                round_id: current_round,
            });
        }
        let existing_digest = {
            let sparse = self.sparse_round.as_ref().ok_or_else(|| {
                RoundError::InvalidWirePayload(
                    "no two-phase SharedSeedSparse round is active".to_string(),
                )
            })?;
            if sparse.phase != SparseRoundPhaseV1::CollectingOpenings {
                return Err(RoundError::InvalidWirePayload(
                    "Phase-2 opening window has not opened yet".to_string(),
                ));
            }
            let verifier = sparse.verifier.as_ref().ok_or_else(|| {
                RoundError::InvalidWirePayload(
                    "sparse round coordinate verifier is not initialized".to_string(),
                )
            })?;
            let recorded_commitment = sparse
                .commitments
                .get(&validated.sender)
                .ok_or(RoundError::UnauthorizedPeer(validated.sender))?;
            verifier
                .verify_opening_message(&recorded_commitment.commitment, &validated.msg)
                .map_err(|e| {
                    RoundError::InvalidWirePayload(format!(
                        "SharedSeedSparse Merkle opening verification failed: {e:?}"
                    ))
                })?;
            sparse
                .openings
                .get(&validated.sender)
                .map(|entry| entry.payload_digest)
        };

        let sequence = validated.replay_admission.sequence();
        self.replay
            .commit_prepared_admission(validated.replay_admission)
            .map_err(RoundError::ReplayRejected)?;

        let sparse = self.sparse_round.as_mut().expect("verified above");
        if let Some(prev_digest) = existing_digest {
            if prev_digest == validated.canonical_payload_digest {
                return Ok(SubmissionDecision::DuplicateIdempotentAck);
            }
            sparse.openings.remove(&validated.sender);
            self.equivocated.insert(validated.sender);
            return Err(RoundError::EquivocationRejected {
                sender: validated.sender,
                round_id: current_round,
            });
        }

        sparse.openings.insert(
            validated.sender,
            AdmittedSparseOpeningV1 {
                payload_digest: validated.canonical_payload_digest,
                msg: validated.msg,
                sequence,
                reported_examples: validated.reported_examples,
                wire_bytes: validated.wire_bytes,
            },
        );
        Ok(SubmissionDecision::Admitted {
            admitted_count: sparse.openings.len(),
            min_quorum,
        })
    }

    /// Execute Stages A -> B -> C + admission for a Phase-2 Merkle-verified opening wire frame (`ST-12`).
    pub fn submit_sparse_opening_delivery(
        &mut self,
        delivery_bytes: &[u8],
        max_delivery_bytes: usize,
        now_secs: u64,
    ) -> Result<SubmissionDecision, RoundError> {
        let prepared =
            self.prepare_verified_delivery(delivery_bytes, max_delivery_bytes, now_secs)?;
        let ctx = self.expected_round_context();
        let validated = ctx.validate_sparse_opening_submission(prepared)?;
        self.commit_sparse_opening_submission(validated)
    }

    /// Step 6 of two-phase `SharedSeedSparse` (`ST-12`) executed with transactional 5-step
    /// commit (`ST-04`): aggregate verified cohort openings on the shared $k$-dimensional
    /// support $S_{\text{round}}$, scatter back to dense $d$ coordinates, step model/optimizer,
    /// commit CAS + `committed_head.json`, and emit `(RoundCommitSummaryV1, SharedSeedBandwidthReportV1)`.
    pub fn finalize_sparse_round<O, F>(
        &mut self,
        transforms: &[&dyn UpdateTransform],
        server_optimizer: Option<&mut O>,
        fitness: Option<&F>,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<(RoundCommitSummaryV1, SharedSeedBandwidthReportV1), RoundError>
    where
        O: SwarmOptimizer<Model = M> + Clone,
        F: FitnessFunction<Model = M>,
    {
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        let sparse = self.sparse_round.as_ref().ok_or_else(|| {
            RoundError::InvalidWirePayload(
                "no two-phase SharedSeedSparse round is active".to_string(),
            )
        })?;
        if sparse.phase != SparseRoundPhaseV1::CollectingOpenings {
            return Err(RoundError::InvalidWirePayload(
                "cannot finalize sparse round before Phase-1 commitments close".to_string(),
            ));
        }
        if sparse.openings.len() < self.config.min_quorum {
            return Err(RoundError::InsufficientQuorum {
                admitted: sparse.openings.len(),
                min_quorum: self.config.min_quorum,
            });
        }
        let verifier = sparse.verifier.as_ref().ok_or_else(|| {
            RoundError::InvalidWirePayload(
                "sparse round coordinate verifier is not initialized".to_string(),
            )
        })?;
        let next_round = self
            .current_round
            .checked_add(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: self.current_round,
            })?;
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;

        let expected_indices = verifier.expected_indices();
        let d = self.model.num_parameters();
        let mut admitted_peers = Vec::with_capacity(sparse.openings.len());
        let mut frozen_raw_inputs = BTreeMap::new();
        let mut working_updates = Vec::with_capacity(sparse.openings.len());
        let mut weight_mismatch_warnings = Vec::new();
        let mut bandwidth_report = SharedSeedBandwidthReportV1::new(
            sparse.context.original_len,
            sparse.context.sparsity_k,
        );

        for (&peer_id, opening_entry) in &sparse.openings {
            let phase1_bytes = sparse
                .commitments
                .get(&peer_id)
                .map(|c| c.wire_bytes)
                .ok_or(RoundError::UnauthorizedPeer(peer_id))?;
            bandwidth_report.record_peer_delivery(
                phase1_bytes,
                opening_entry.wire_bytes,
                &opening_entry.msg.openings,
            );

            admitted_peers.push(peer_id);
            if expected_indices.len() != opening_entry.msg.payload.values.len() {
                return Err(RoundError::DimensionMismatch {
                    expected: expected_indices.len(),
                    got: opening_entry.msg.payload.values.len(),
                });
            }
            let mut scattered_raw = vec![0.0f32; d];
            for (&coord_idx, &val) in expected_indices
                .iter()
                .zip(opening_entry.msg.payload.values.iter())
            {
                scattered_raw[coord_idx as usize] = val;
            }
            frozen_raw_inputs.insert(peer_id, scattered_raw);
            working_updates.push(GradientUpdate {
                sender: *peer_id.as_bytes(),
                sequence: opening_entry.sequence,
                gradients: opening_entry.msg.payload.values.clone(),
                round_id: self.current_round,
            });
            self.check_weight_mismatch_warning(
                peer_id,
                opening_entry.reported_examples,
                &mut weight_mismatch_warnings,
            );
        }

        let (working_updates, staged_transform_audits) =
            apply_update_transforms_for_round(self.current_round, working_updates, transforms);
        let projected_cclip_center: Option<Vec<f32>> = self.cclip_center.as_ref().map(|center| {
            expected_indices
                .iter()
                .map(|&idx| center[idx as usize])
                .collect()
        });
        let (aggregated_k, bucketing_report) = self.aggregate_working_updates_with_center(
            &admitted_peers,
            &working_updates,
            projected_cclip_center.as_deref(),
        )?;

        if expected_indices.len() != aggregated_k.len() {
            return Err(RoundError::DimensionMismatch {
                expected: expected_indices.len(),
                got: aggregated_k.len(),
            });
        }
        let mut aggregated_vec = vec![0.0f32; d];
        for (&coord_idx, &val) in expected_indices.iter().zip(aggregated_k.iter()) {
            aggregated_vec[coord_idx as usize] = val;
        }
        // Preserve unsampled coordinates from any prior cclip_center instead of zeroing untouched entries.
        let mut next_cclip_center_vec =
            self.cclip_center.clone().unwrap_or_else(|| vec![0.0f32; d]);
        if next_cclip_center_vec.len() != d {
            return Err(RoundError::DimensionMismatch {
                expected: d,
                got: next_cclip_center_vec.len(),
            });
        }
        for (&coord_idx, &val) in expected_indices.iter().zip(aggregated_k.iter()) {
            next_cclip_center_vec[coord_idx as usize] = val;
        }

        let (candidate_model, staged_optimizer, optimizer_snapshot, fitness_score) =
            stage_model_and_fitness_step(
                &self.model,
                self.config.update_kind,
                &aggregated_vec,
                server_optimizer.as_deref(),
                fitness,
            )?;

        let committed_round = self.current_round;
        let next_historical_anchors = self.compute_next_historical_anchors(
            committed_round,
            candidate_model.parameters().to_vec(),
        );
        let equivocated_peers: Vec<PeerId> = self.equivocated.iter().copied().collect();
        let telemetry_admitted_count = admitted_peers.len();
        let telemetry_equivocated_count = self.equivocated.len();
        let total_cohort = self.config.authorized_cohort.len().max(1) as f64;
        let subsampling_q = (admitted_peers.len().max(1) as f64 / total_cohort).clamp(0.0, 1.0);
        let checkpoint_asset_key = format!("checkpoint://round/{committed_round}");
        let node_key = format!("train/round_{committed_round}");

        let plan = StagedRoundCommit {
            committed_round,
            next_round,
            next_generation,
            candidate_model,
            optimizer_snapshot,
            next_cclip_center: Some(next_cclip_center_vec),
            next_historical_anchors,
            next_historical_digests_without_new: self.historical_digests.clone(),
            next_bucketing_report: bucketing_report,
            next_sparse_bandwidth_report: Some(bandwidth_report),
            clear_sparse_round: true,
            checkpoint_asset_key,
            node_key,
            op_type: "swarm_sparse_round_aggregate".to_string(),
            output_rows: Some(admitted_peers.len() as u64),
            admitted_peers,
            equivocated_peers,
            frozen_raw_inputs,
            weight_mismatch_warnings,
            fitness_score,
            staged_transform_audits,
            dp_subsampling_q_override: Some(subsampling_q),
            dp_explicit_tau: None,
            dp_verified_proof: None,
            dp_pre_debited_domain_auths: None,
            dp_authority_bound: false,
            clear_dp_sampled_cohort: false,
            emit_standard_telemetry: true,
            clear_round_admitted: true,
            ts_unix_nanos,
            telemetry_admitted_count,
            telemetry_equivocated_count,
        };

        let (summary, _manifest_sha256) = self.commit_round_plan_v1(
            plan,
            session,
            move || {
                if let (Some(opt), Some(committed_opt)) = (server_optimizer, staged_optimizer) {
                    *opt = committed_opt;
                }
            },
            |_, _| Ok(()),
        )?;
        Ok((summary, bandwidth_report))
    }

    fn check_weight_mismatch_warning(
        &self,
        peer_id: PeerId,
        reported_examples: Option<u64>,
        warnings: &mut Vec<String>,
    ) {
        if let WeightingPolicyV1::RegistryCertified {
            ref peer_weights, ..
        } = self.config.weighting_policy
        {
            if let (Some(reported), Some(&certified)) =
                (reported_examples, peer_weights.get(&peer_id))
            {
                if reported != certified {
                    warnings.push(format!(
                        "peer {:?} reported_examples={} differs from certified weight={}; using certified weight",
                        peer_id, reported, certified
                    ));
                }
            }
        }
    }

    /// Execute Stages A -> B -> C + admission atomically for a synchronous signed wire frame (`ST-01`).
    pub fn submit_verified_delivery(
        &mut self,
        delivery_bytes: &[u8],
        max_delivery_bytes: usize,
        now_secs: u64,
    ) -> Result<SubmissionDecision, RoundError> {
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        let prepared =
            self.prepare_verified_delivery(delivery_bytes, max_delivery_bytes, now_secs)?;
        let ctx = self.expected_round_context();
        let validated = ctx.validate_sync_submission(prepared)?;
        let verified = self.commit_prepared_submission_inner(validated)?;
        self.submit_verified_update(verified)
    }

    /// Finalize the current round, applying `transforms`, running the configured
    /// [`RobustAggregation`] / [`WeightingPolicyV1`], updating the global model, evaluating
    /// optional `fitness`, and committing the new checkpoint to the physical CAS store and
    /// Finalize the active round cleanly using transactional 5-step commit (`ADR-0023` §1, §2.2, `ST-04`):
    ///
    /// 1. Validate quorum, bounds, transforms, aggregation, candidate optimizer step, and fitness
    ///    strictly in memory without mutating `self`, `*server_optimizer`, or `session`.
    /// 2. Pre-debit DP ledger if configured and write immutable CAS blobs (`model`, optional
    ///    `optimizer_state`, optional `cclip_center`, `historical_anchors`, `CoordinatorResumeStateV2`),
    ///    followed by DataOps materialization & telemetry.
    /// 3. Finalize (and optionally sign) `manifest.json` + archived generation manifest.
    /// 4. Atomically swap & sync `checkpoints/committed_head.json` (authoritative commit point).
    /// 5. Commit staged state into memory (`self` + `*server_optimizer`) infallibly.
    pub fn finalize_round<O, F>(
        &mut self,
        transforms: &[&dyn UpdateTransform],
        server_optimizer: Option<&mut O>,
        fitness: Option<&F>,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<RoundCommitSummaryV1, RoundError>
    where
        O: SwarmOptimizer<Model = M> + Clone,
        F: FitnessFunction<Model = M>,
    {
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        if self.sparse_round.is_some() {
            return Err(RoundError::InvalidWirePayload(
                "finalize_round is disallowed while a two-phase SharedSeedSparse round is active"
                    .to_string(),
            ));
        }
        let certified_dp_active = self.is_certified_dp_active();
        if certified_dp_active {
            if !transforms.is_empty()
                || !matches!(self.config.aggregation, RobustAggregation::FedAvg)
                || !matches!(
                    self.config.weighting_policy,
                    WeightingPolicyV1::EqualPeerVote
                )
                || self.config.max_staleness != 0
                || self.bucketing.is_some()
                || self.fedasync_policy.is_some()
            {
                return Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
                ));
            }
        } else if self.admitted.len() < self.config.min_quorum {
            // Step 1: Pure in-memory preparation & validation (`ST-04`).
            // Under certified DP (`VerifiedMechanismProtected`), finalize_round enforces the
            // zero-conditioning release rule (`Finding B`): empty or below-quorum Poisson samples
            // and dropouts release calibrated Discrete Gaussian noise with fixed denominator m = q*N
            // rather than aborting/conditioning on realized participation count.
            return Err(RoundError::InsufficientQuorum {
                admitted: self.admitted.len(),
                min_quorum: self.config.min_quorum,
            });
        }
        let next_round = self
            .current_round
            .checked_add(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: self.current_round,
            })?;
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        // Before the certified-DP debit projection below, the first durable effect (`H-03`).
        self.preflight_round_manifest(session, Some(next_generation), true, fitness.is_some())?;

        let mut admitted_peers = Vec::with_capacity(self.admitted.len());
        let mut frozen_raw_inputs = BTreeMap::new();
        let mut working_updates = Vec::with_capacity(self.admitted.len());
        let mut weight_mismatch_warnings = Vec::new();

        for (&peer_id, entry) in &self.admitted {
            if certified_dp_active {
                self.check_dp_sampled_cohort_membership(peer_id)?;
            }
            admitted_peers.push(peer_id);
            frozen_raw_inputs.insert(peer_id, entry.update.gradients.clone());
            working_updates.push(entry.update.clone());

            self.check_weight_mismatch_warning(
                peer_id,
                entry.reported_examples,
                &mut weight_mismatch_warnings,
            );
        }

        let (working_updates, staged_transform_audits) =
            apply_update_transforms_for_round(self.current_round, working_updates, transforms);

        let (aggregated_vec, bucketing_report, dp_verified_proof, dp_pre_debited_domain_auths) =
            if certified_dp_active {
                let (profile, q, committed_before, prev_cum_orders) = {
                    let acc = self.dp_accountant.as_ref().ok_or(RoundError::Config(
                        RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
                    ))?;
                    let q = self.dp_certified_subsampling_q.ok_or(RoundError::Config(
                        RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
                    ))?;
                    (
                        *acc.profile(),
                        q,
                        acc.committed_rounds(),
                        *acc.cumulative_rdp_orders(),
                    )
                };
                let has_active_cohort = match self.dp_active_sampled_cohort.as_ref() {
                    Some(sampled) => {
                        if sampled.round_id() != self.current_round
                            || sampled.run_id_bytes() != self.run_id.as_bytes()
                        {
                            return Err(RoundError::DpCohortNotSampled {
                                round_id: self.current_round,
                            });
                        }
                        true
                    }
                    None => {
                        if q < 1.0 {
                            return Err(RoundError::DpCohortNotSampled {
                                round_id: self.current_round,
                            });
                        }
                        false
                    }
                };
                if let Some(cutoff) = self.dp_collection_cutoff {
                    let now_secs = ts_unix_nanos / 1_000_000_000;
                    if now_secs < cutoff.deadline_unix_secs {
                        return Err(RoundError::DpCollectionCutoffNotReached {
                            clock_epoch_id: cutoff.clock_epoch_id,
                            now_unix_secs: now_secs,
                            deadline_unix_secs: cutoff.deadline_unix_secs,
                        });
                    }
                }
                // C-03: Durably debit `dp/ledger.ndjson` AND advance the in-memory accountant
                // STRICTLY BEFORE drawing CSPRNG noise, executing `DpFedAvgMechanismV1`, or
                // invoking fallible optimizer / `FitnessFunction::evaluate` post-processing so a
                // failing fitness/optimizer check can NEVER create a free noise re-roll oracle!
                let next_spend_seq =
                    committed_before
                        .checked_add(1)
                        .ok_or(RoundError::PrivacyBudget(
                            swarm_torch_core::crypto::CryptoError::PrivacyBudgetExhausted,
                        ))?;
                let parent_hex = self.parent_digest.to_hex();
                let attempt_id = crate::artifacts::derive_dp_receipt_id(
                    self.run_id,
                    self.current_round,
                    &parent_hex,
                    committed_before,
                );
                let domain_hex = hex_lower_32(&sha256_slices(&[
                    b"swarmtorch.dp_domain.single_run.v1",
                    self.run_id.as_bytes(),
                ]));
                let pre_auth = DpDebitAuthorizationV1::derive(
                    domain_hex,
                    self.run_id,
                    self.current_round,
                    attempt_id,
                    &parent_hex,
                    profile,
                    profile.clipping_radius_tau,
                    q,
                    &prev_cum_orders,
                    committed_before,
                    next_spend_seq,
                    ts_unix_nanos,
                    false,
                )
                .map_err(RoundError::PrivacyBudget)?;
                let _ = session
                    .sink()
                    .project_dp_debit_authorization_v2_durable(&pre_auth, Some(false))
                    .map_err(|err| {
                        if err.kind() == io::ErrorKind::Unsupported {
                            RoundError::PrivacyBudget(
                                swarm_torch_core::crypto::CryptoError::UnsupportedPrivacyContractVersion,
                            )
                        } else {
                            RoundError::Io(err)
                        }
                    })?;
                if let Some(acc) = self.dp_accountant.as_mut() {
                    let orders = pre_auth
                        .to_ledger_entry_v2(Some(false))
                        .cumulative_rdp_orders_f64()?;
                    *acc = swarm_torch_core::dp::RdpAccountantV1::restore_verified_mechanism_from_orders(
                        profile,
                        orders,
                        pre_auth.committed_rounds,
                    )
                    .map_err(RoundError::PrivacyBudget)?;
                }
                // F-03: Consume the active sampled cohort, collection cutoff, and admitted set
                // IMMEDIATELY upon permanent pre-debit so any post-debit abort (e.g., failing
                // fitness callback) can NEVER re-run `DpFedAvgMechanismV1` on the same realized
                // Poisson sample under independent-draw accounting (`Mironov et al. 2019`).
                let owned_cohort = if has_active_cohort {
                    self.dp_active_sampled_cohort
                        .take()
                        .ok_or(RoundError::DpCohortNotSampled {
                            round_id: self.current_round,
                        })?
                } else {
                    let peers: Vec<PeerId> =
                        self.config.authorized_cohort.iter().copied().collect();
                    swarm_torch_core::dp::SampledDpCohortV1::full_cohort_v1(
                        &peers,
                        *self.run_id.as_bytes(),
                        self.current_round,
                    )
                    .map_err(RoundError::PrivacyBudget)?
                };
                self.dp_collection_cutoff = None;
                self.admitted.clear();

                let noise_entropy = swarm_torch_core::dp::DpNoiseEntropyV1::generate_os_csprng()
                    .map_err(RoundError::PrivacyBudget)?;
                let dp_outcome = swarm_torch_core::dp::DpFedAvgMechanismV1::execute_round_v1(
                    profile,
                    swarm_torch_core::dp::DpFedAvgRoundInputV1 {
                        run_id_bytes: *self.run_id.as_bytes(),
                        round_id: self.current_round,
                        parent_digest_bytes: *self.parent_digest.as_bytes(),
                        parameter_dim: self.model.num_parameters(),
                        sampled_cohort: &owned_cohort,
                        noise_entropy,
                        client_updates: &working_updates,
                    },
                )
                .map_err(RoundError::PrivacyBudget)?;
                (
                    dp_outcome.noisy_mean_update,
                    None,
                    Some(dp_outcome.proof),
                    Some(vec![pre_auth]),
                )
            } else {
                let (agg, report) =
                    self.aggregate_working_updates(&admitted_peers, &working_updates)?;
                (agg, report, None, None)
            };

        let (candidate_model, staged_optimizer, optimizer_snapshot, fitness_score) =
            stage_model_and_fitness_step(
                &self.model,
                self.config.update_kind,
                &aggregated_vec,
                server_optimizer.as_deref(),
                fitness,
            )?;

        let committed_round = self.current_round;
        let next_historical_anchors = self.compute_next_historical_anchors(
            committed_round,
            candidate_model.parameters().to_vec(),
        );
        let equivocated_peers: Vec<PeerId> = self.equivocated.iter().copied().collect();
        let telemetry_admitted_count = admitted_peers.len();
        let telemetry_equivocated_count = self.equivocated.len();
        let checkpoint_asset_key = format!("checkpoint://round/{committed_round}");
        let node_key = format!("train/round_{committed_round}");
        // Redact realized `output_rows` (`admitted_peers.len()`) from external dataset registry
        // when certified DP is active so external bundle observers never learn `|S_t|` (`Finding A`).
        let output_rows = if certified_dp_active {
            None
        } else {
            Some(admitted_peers.len() as u64)
        };

        let plan = StagedRoundCommit {
            committed_round,
            next_round,
            next_generation,
            candidate_model,
            optimizer_snapshot,
            next_cclip_center: if certified_dp_active {
                None
            } else {
                Some(aggregated_vec)
            },
            next_historical_anchors,
            next_historical_digests_without_new: self.historical_digests.clone(),
            next_bucketing_report: bucketing_report,
            next_sparse_bandwidth_report: self.last_sparse_bandwidth_report,
            clear_sparse_round: false,
            checkpoint_asset_key,
            node_key,
            op_type: if certified_dp_active {
                "swarm_round_dp_fedavg_v1".to_string()
            } else {
                "swarm_round_aggregate".to_string()
            },
            output_rows,
            admitted_peers,
            equivocated_peers,
            frozen_raw_inputs,
            weight_mismatch_warnings,
            fitness_score,
            staged_transform_audits,
            dp_subsampling_q_override: None,
            dp_explicit_tau: None,
            dp_verified_proof,
            dp_pre_debited_domain_auths,
            dp_authority_bound: false,
            clear_dp_sampled_cohort: certified_dp_active,
            emit_standard_telemetry: true,
            clear_round_admitted: true,
            ts_unix_nanos,
            telemetry_admitted_count,
            telemetry_equivocated_count,
        };

        let (summary, _manifest_sha256) = self.commit_round_plan_v1(
            plan,
            session,
            move || {
                if let (Some(opt), Some(committed_opt)) = (server_optimizer, staged_optimizer) {
                    *opt = committed_opt;
                }
            },
            |_, _| Ok(()),
        )?;
        Ok(summary)
    }

    #[cfg(test)]
    fn check_test_fail_point(&mut self, expected: CommitFailPoint) -> Result<(), RoundError> {
        if self.fail_point == Some(expected) {
            self.fail_point = None;
            return Err(RoundError::Io(io::Error::other(format!(
                "injected test fault at {expected:?}"
            ))));
        }
        Ok(())
    }

    /// Fail closed, before any durable round effect (DP debit or projection, CAS writes, DataOps,
    /// telemetry), if either:
    /// - Step 3's manifest finalize would strip a signature (an unsigned coordinator must not
    ///   commit over a signed active, `committed_head.json`-pinned, or target archived generation
    ///   manifest), OR
    /// - Step 2c's DataOps materialization / telemetry writes would trigger an unsigned
    ///   policy-driven manifest refresh (`Always` / `IntervalN`) on a signed bundle or overflow
    ///   session/sink counters (`H-03`).
    fn preflight_round_manifest(
        &self,
        session: &DataOpsSession,
        generation: Option<u64>,
        emit_standard_telemetry: bool,
        has_fitness: bool,
    ) -> Result<(), RoundError> {
        session
            .sink()
            .preflight_manifest_rewrite(self.manifest_signer.as_ref(), generation)?;
        let telemetry_writes = if emit_standard_telemetry {
            2 + u64::from(has_fitness)
        } else {
            0
        };
        session.preflight_coordinator_writes(3, true, telemetry_writes)?;
        Ok(())
    }

    fn commit_round_plan_v1(
        &mut self,
        plan: StagedRoundCommit<M>,
        session: &mut DataOpsSession,
        on_memory_commit: impl FnOnce(),
        on_post_head_authority_commit: impl FnOnce(&str, &str) -> Result<(), RoundError>,
    ) -> Result<(RoundCommitSummaryV1, String), RoundError> {
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound
            && !plan.dp_authority_bound
        {
            return Err(RoundError::DpAuthorityRequired);
        }
        let committed_dp_binding_mode = if plan.dp_authority_bound {
            DpAuthorityBindingModeV1::PrivateAuthorityBound
        } else {
            self.dp_authority_binding_mode
        };
        self.preflight_round_manifest(
            session,
            Some(plan.next_generation),
            plan.emit_standard_telemetry,
            plan.fitness_score.is_some(),
        )?;

        // Step 2a: Pre-release DP debit if enabled (permanently recorded once debited).
        if let Some(ref domain_auths) = plan.dp_pre_debited_domain_auths {
            session
                .sink()
                .project_ordered_domain_authorizations_v2(domain_auths, None)?;
            if let (Some(acc), Some(last_auth)) = (self.dp_accountant.as_mut(), domain_auths.last())
            {
                if acc.committed_rounds() < last_auth.committed_rounds {
                    let profile = *acc.profile();
                    let orders = last_auth
                        .to_ledger_entry_v2(Some(false))
                        .cumulative_rdp_orders_f64()?;
                    *acc = swarm_torch_core::dp::RdpAccountantV1::restore_verified_mechanism_from_orders(
                        profile,
                        orders,
                        last_auth.committed_rounds,
                    )
                    .map_err(RoundError::PrivacyBudget)?;
                }
            }
        } else {
            self.pre_release_dp_debit_if_enabled(
                session,
                plan.committed_round,
                plan.ts_unix_nanos,
                plan.dp_explicit_tau,
                plan.dp_subsampling_q_override,
                plan.dp_verified_proof.as_ref(),
            )?;
        }

        // Step 2b: Write all immutable CAS dependencies via write-once CAS blobs.
        let (content_digest, blob_uri, blob_bytes) =
            session.sink().put_checkpoint_model(&plan.candidate_model)?;

        let (optimizer_state_digest, optimizer_state_cas_uri, optimizer_state_bytes) =
            match plan.optimizer_snapshot.as_ref() {
                Some(snap) => {
                    let (d, u, b) = session.sink().put_optimizer_state_snapshot_v1(snap)?;
                    (Some(d), Some(u), Some(b))
                }
                None => (None, None, None),
            };
        let (cclip_center_digest, cclip_center_cas_uri, cclip_center_bytes) =
            match plan.next_cclip_center.as_deref() {
                Some(center) => {
                    let (d, u, b) = session.sink().put_cclip_center_v1(center)?;
                    (Some(d), Some(u), Some(b))
                }
                None => (None, None, None),
            };
        let (historical_anchors_digest, historical_anchors_cas_uri, historical_anchors_bytes) =
            session
                .sink()
                .put_historical_anchors_v1(&plan.next_historical_anchors)?;

        let round_node = NodeV1 {
            node_key: plan.node_key.clone(),
            node_id: Some(node_id_from_key(&plan.node_key)),
            op_kind: OpKind::Train,
            op_type: plan.op_type,
            inputs: vec![AssetRefV1 {
                asset_key: self.parent_asset_key.clone(),
                fingerprint: Some(self.parent_digest.to_hex()),
            }],
            outputs: vec![AssetRefV1 {
                asset_key: plan.checkpoint_asset_key.clone(),
                fingerprint: Some(content_digest.to_hex()),
            }],
            params: CanonParams::new(),
            code_ref: Some(format!("swarm-torch@{}", env!("CARGO_PKG_VERSION"))),
            unsafe_surface: false,
            execution_trust: ExecutionTrust::Core,
            node_def_hash: None,
            execution_hint: None,
            cache_policy: None,
            materialization_policy: None,
            resources: None,
            op_hash: None,
        };
        let node_def_digest = node_def_hash_v1(&round_node)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let recipe_key = CheckpointRecipeKeyV1::derive(
            self.run_id,
            plan.committed_round,
            &node_def_digest,
            &self.parent_recipe_key,
        );

        let mut next_historical_digests = plan.next_historical_digests_without_new;
        next_historical_digests.insert(plan.committed_round, content_digest);
        let replay_timestamp_floor_secs =
            (plan.ts_unix_nanos / 1_000_000_000).min(u32::MAX as u64) as u32;
        let param_count = plan.candidate_model.num_parameters();
        let config_policy_digest_hex =
            compute_base_config_policy_digest_hex(&self.config, param_count);
        // Under certified DP, scrub private equivocation identities from public CAS resume state
        // so external bundle observers cannot infer sampled participation (`Amendment D` §3).
        let certified_dp_release = plan.dp_verified_proof.is_some()
            || plan
                .dp_pre_debited_domain_auths
                .as_ref()
                .and_then(|v| v.last())
                .is_some_and(|a| a.profile_identity.guarantees_differential_privacy);
        let public_equivocated_peers = if certified_dp_release {
            Vec::new()
        } else {
            self.equivocated.iter().copied().collect()
        };

        let resume_v2 = CoordinatorResumeStateV2 {
            schema_version: COORDINATOR_RESUME_STATE_SCHEMA_V2,
            run_id: self.run_id,
            swarm_instance_id: self.swarm_instance_id,
            coordinator_peer_id: self.coordinator_peer_id,
            generation: plan.next_generation,
            round_id: plan.committed_round,
            next_round_id: plan.next_round,
            checkpoint_asset_key: plan.checkpoint_asset_key.clone(),
            recipe_key,
            model_digest: content_digest,
            model_blob_uri: blob_uri.clone(),
            model_blob_bytes: blob_bytes,
            parameter_count: param_count,
            optimizer_state_digest,
            optimizer_state_cas_uri,
            optimizer_state_bytes,
            cclip_center_digest,
            cclip_center_cas_uri,
            cclip_center_bytes,
            historical_anchors_digest,
            historical_anchors_cas_uri,
            historical_anchors_bytes,
            historical_digests: next_historical_digests.clone(),
            replay_timestamp_floor_secs,
            config_policy_digest_hex,
            fedasync_policy: self.fedasync_policy,
            fedasync_hinge_threshold: self.fedasync_hinge_threshold,
            fedasync_clip_norm: self.fedasync_clip_norm,
            bucketing: self.bucketing,
            dp_profile: self.dp_accountant.as_ref().map(|acc| *acc.profile()),
            dp_certified_subsampling_q: self.dp_certified_subsampling_q,
            dp_authority_binding_mode: committed_dp_binding_mode,
            equivocated_peers: public_equivocated_peers,
            committed_unix_nanos: plan.ts_unix_nanos,
        };
        let (_resume_v2_digest, resume_v2_uri, _resume_v2_bytes) =
            session.sink().put_coordinator_resume_state_v2(&resume_v2)?;

        // Step 2c: Record DataOps materializations & telemetry (preserving pending_transform_audits
        // on failure so un-committed transforms do not leak into subsequent retries).
        let prev_audit_len = session.pending_transform_audit_len();
        for audit in &plan.staged_transform_audits {
            session.record_transform_applied(audit);
        }
        let mut cas_bindings = BTreeMap::new();
        cas_bindings.insert(
            plan.checkpoint_asset_key.clone(),
            (
                blob_uri.clone(),
                "application/x-swarmtorch-model-v1".to_string(),
            ),
        );
        if let Err(err) = session.materialize_node_outputs_with_cas_bindings(
            &round_node,
            &[OutputSpec {
                asset_key: plan.checkpoint_asset_key.clone(),
                schema: None,
                rows: plan.output_rows,
                bytes: Some(blob_bytes),
            }],
            &cas_bindings,
            plan.ts_unix_nanos,
            CacheDecisionV0::Miss,
            1,
        ) {
            session.truncate_pending_transform_audits(prev_audit_len);
            return Err(RoundError::Io(err));
        }

        if plan.emit_standard_telemetry {
            let trace_id = TraceId::from_bytes(*self.run_id.as_bytes());
            let mut span_hasher = Sha256::new();
            span_hasher.update(b"swarmtorch.round.span.v1");
            span_hasher.update(self.run_id.as_bytes());
            span_hasher.update(plan.committed_round.to_le_bytes());
            let span_digest = span_hasher.finalize();
            let mut span_bytes = [0u8; 8];
            span_bytes.copy_from_slice(&span_digest[..8]);
            if span_bytes == [0u8; 8] {
                span_bytes[0] = 1;
            }
            let span_id = SpanId::from_bytes(span_bytes);

            let mut attrs = AttrMap::new();
            attrs.insert(
                "swarmtorch.round_id".to_string(),
                AttrValue::U64(plan.committed_round),
            );
            if certified_dp_release {
                // Redact realized `admitted_peers` AND `equivocated_peers` counts from external
                // bundle telemetry under certified DP so external observers only see
                // data-independent mechanism parameters (`Amendment D` §3, `MED-DP-01`).
                attrs.insert(
                    "swarmtorch.dp_mechanism".to_string(),
                    AttrValue::Str("dp_fedavg_discrete_gaussian_v1".to_string()),
                );
                let fixed_denom = plan
                    .dp_verified_proof
                    .as_ref()
                    .map(|p| p.fixed_sensitivity_denominator())
                    .unwrap_or_else(|| {
                        self.dp_certified_subsampling_q.unwrap_or(1.0)
                            * (self.config.authorized_cohort.len() as f64)
                    });
                attrs.insert(
                    "swarmtorch.dp_fixed_denominator".to_string(),
                    AttrValue::F64(fixed_denom),
                );
            } else {
                attrs.insert(
                    "swarmtorch.admitted_peers".to_string(),
                    AttrValue::I64(plan.telemetry_admitted_count as i64),
                );
                attrs.insert(
                    "swarmtorch.equivocated_peers".to_string(),
                    AttrValue::I64(plan.telemetry_equivocated_count as i64),
                );
            }
            attrs.insert(
                "swarmtorch.checkpoint_digest".to_string(),
                AttrValue::Str(content_digest.to_hex()),
            );

            session.sink().emit_span(&SpanRecord {
                schema_version: 1,
                trace_id,
                span_id,
                parent_span_id: None,
                name: format!("round/{}", plan.committed_round),
                start_unix_nanos: plan.ts_unix_nanos.saturating_sub(1_000_000),
                end_unix_nanos: Some(plan.ts_unix_nanos),
                attrs: attrs.clone(),
            })?;
            session.sink().emit_event(&EventRecord {
                schema_version: 1,
                ts_unix_nanos: plan.ts_unix_nanos,
                trace_id,
                span_id: Some(span_id),
                name: "coordinator/round_committed".to_string(),
                attrs: attrs.clone(),
            })?;
            if let Some(score) = plan.fitness_score {
                session.sink().emit_metric(&MetricRecord {
                    schema_version: 1,
                    ts_unix_nanos: plan.ts_unix_nanos,
                    trace_id,
                    span_id: Some(span_id),
                    name: "round_fitness".to_string(),
                    value: score as f64,
                    unit: Some("score".to_string()),
                    attrs,
                })?;
            }
        }

        #[cfg(test)]
        self.check_test_fail_point(CommitFailPoint::AfterCasBeforeManifest)?;

        // Step 3: Finalize (and optionally sign) `manifest.json` + archived generation manifest.
        let signer_ref = self.manifest_signer.as_ref();
        let (_manifest, manifest_sha256) = session
            .sink()
            .finalize_checkpoint_manifest(plan.next_generation, signer_ref)?;

        #[cfg(test)]
        self.check_test_fail_point(CommitFailPoint::AfterManifestBeforeCommittedHead)?;

        // Step 4: Authoritative Logical Commit Point — atomic swap & sync of `committed_head.json`.
        let head = CommittedHeadV1 {
            schema_version: COMMITTED_HEAD_SCHEMA_V1,
            run_id: self.run_id,
            generation: plan.next_generation,
            round_id: plan.committed_round,
            manifest_sha256: manifest_sha256.clone(),
            resume_state_cas_uri: resume_v2_uri,
            committed_unix_nanos: plan.ts_unix_nanos,
        };
        session.sink().write_committed_head_v1(&head)?;

        #[cfg(test)]
        self.check_test_fail_point(CommitFailPoint::AfterCommittedHeadBeforeMemory)?;

        // Step 5: Infallible in-memory state transition IMMEDIATELY after the authoritative
        // `committed_head.json` commit succeeds and BEFORE any fallible secondary mirror writes
        // (`Plan Addendum #3`, `Wave 17B-3`), guaranteeing live coordinator/optimizer state and
        // durable `committed_head.json` remain coherent even if a live-process post-head I/O error
        // occurs on the legacy `round_resume_state.json` mirror.
        self.model = plan.candidate_model;
        self.parent_digest = content_digest;
        self.parent_recipe_key = recipe_key;
        self.parent_asset_key = plan.checkpoint_asset_key.clone();
        self.historical_digests = next_historical_digests;
        self.cclip_center = plan.next_cclip_center;
        self.historical_anchors = plan.next_historical_anchors;
        self.last_bucketing_report = plan.next_bucketing_report;
        self.current_round = plan.next_round;
        self.coordinator_generation = plan.next_generation;
        if plan.clear_sparse_round {
            self.sparse_round = None;
            self.last_sparse_bandwidth_report = plan.next_sparse_bandwidth_report;
        }
        if plan.clear_dp_sampled_cohort {
            self.dp_active_sampled_cohort = None;
            self.dp_collection_cutoff = None;
        }
        self.dp_authority_binding_mode = committed_dp_binding_mode;
        if plan.clear_round_admitted {
            self.admitted.clear();
            self.lora_admitted_digests.clear();
            // `self.equivocated` persists across rounds and resumes for the entire `run_id` (`ST-01`).
        }
        on_memory_commit();

        // Step 5b: Transition private DP authority (`PublicationReady -> Committed`) strictly AFTER
        // authoritative `committed_head.json` + in-memory promotion and BEFORE fallible legacy
        // `round_resume_state.json` mirror writes (`[H5]`, Plan Addendum #3).
        let content_digest_hex = content_digest.to_hex();
        on_post_head_authority_commit(&manifest_sha256, &content_digest_hex)?;

        // Step 6: Secondary legacy `round_resume_state.json` mirror write (after Step 5/5b so a live
        // returned I/O error cannot leave `self`, `*server_optimizer`, or `DpAttemptControllerV1`
        // behind `committed_head.json`).
        let legacy_resume_state = RoundResumeStateV1 {
            schema_version: ROUND_RESUME_STATE_SCHEMA_V1,
            run_id: self.run_id,
            round_id: plan.committed_round,
            checkpoint_asset_key: plan.checkpoint_asset_key.clone(),
            recipe_key,
            content_digest,
            blob_uri: blob_uri.clone(),
            blob_bytes,
            parameter_count: param_count,
            committed_unix_nanos: plan.ts_unix_nanos,
        };
        if self.fail_post_head_legacy_resume_once {
            self.fail_post_head_legacy_resume_once = false;
            return Err(RoundError::Io(io::Error::other(
                "injected live-process I/O error on post-head legacy round_resume_state.json mirror write",
            )));
        }
        session
            .sink()
            .write_round_resume_state(&legacy_resume_state)?;

        Ok((
            RoundCommitSummaryV1 {
                round_id: plan.committed_round,
                admitted_peers: plan.admitted_peers,
                equivocated_peers: plan.equivocated_peers,
                checkpoint_asset_key: plan.checkpoint_asset_key,
                recipe_key,
                content_digest,
                blob_uri,
                fitness_score: plan.fitness_score,
                frozen_raw_inputs: plan.frozen_raw_inputs,
                weight_mismatch_warnings: plan.weight_mismatch_warnings,
            },
            manifest_sha256,
        ))
    }

    fn aggregate_working_updates(
        &self,
        admitted_peers: &[PeerId],
        updates: &[GradientUpdate],
    ) -> Result<(Vec<f32>, Option<BucketExecutionReport>), RoundError> {
        self.aggregate_working_updates_with_center(
            admitted_peers,
            updates,
            self.cclip_center.as_deref(),
        )
    }

    fn aggregate_working_updates_with_center(
        &self,
        admitted_peers: &[PeerId],
        updates: &[GradientUpdate],
        cclip_center_override: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Option<BucketExecutionReport>), RoundError> {
        if let WeightingPolicyV1::RegistryCertified {
            ref peer_weights,
            max_weight_share,
        } = self.config.weighting_policy
        {
            if !matches!(self.config.aggregation, RobustAggregation::FedAvg)
                || self.bucketing.is_some()
            {
                return Err(RoundError::Config(
                    RoundConfigError::IncompatibleWeightingPolicy,
                ));
            }
            let out = aggregate_registry_certified_fedavg(
                admitted_peers,
                updates,
                peer_weights,
                max_weight_share,
            )?;
            return Ok((out, None));
        }

        if let Some(mut b_cfg) = self.bucketing {
            // Mix round_id into the bucketing round_seed so distinct rounds do not repeat the same permutation.
            let mut seed_hasher = Sha256::new();
            seed_hasher.update(b"swarmtorch.coordinator.bucketing.seed.v1");
            seed_hasher.update(b_cfg.round_seed);
            seed_hasher.update(self.run_id.as_bytes());
            seed_hasher.update(self.current_round.to_le_bytes());
            let seed_digest = seed_hasher.finalize();
            b_cfg.round_seed.copy_from_slice(&seed_digest);

            let budget = AggregationBudget::default_pairwise();
            if matches!(self.config.aggregation, RobustAggregation::FedAvg) {
                let (bucket_updates, report) = bucket_updates_v1(updates, &b_cfg)?;
                let out = FedAvg.aggregate(&bucket_updates)?;
                return Ok((out, Some(report)));
            }

            let post_rule = match &self.config.aggregation {
                RobustAggregation::FedAvg => unreachable!(),
                RobustAggregation::Median => PostBucketingRule::CoordinateMedian,
                RobustAggregation::TrimmedMean { trim_ratio } => PostBucketingRule::TrimmedMean {
                    trim_ratio: *trim_ratio,
                },
                #[cfg(feature = "robust-aggregation")]
                RobustAggregation::Krum { .. } => PostBucketingRule::Krum,
                #[cfg(feature = "robust-aggregation")]
                RobustAggregation::MultiKrum { num_selected, .. } => {
                    PostBucketingRule::MultiKrum { m: *num_selected }
                }
                #[cfg(feature = "robust-aggregation")]
                RobustAggregation::Bulyan { .. } => PostBucketingRule::Bulyan,
                RobustAggregation::CenteredClipping {
                    tau,
                    max_iterations,
                } => PostBucketingRule::CenteredClipping {
                    tau: *tau,
                    max_iterations: *max_iterations,
                },
            };

            let (out, report) = aggregate_with_bucketing_v1(
                updates,
                &b_cfg,
                post_rule,
                cclip_center_override,
                &budget,
            )?;
            return Ok((out, Some(report)));
        }

        let out = match &self.config.aggregation {
            RobustAggregation::FedAvg => FedAvg.aggregate(updates),
            RobustAggregation::Median => CoordinateMedian.aggregate(updates),
            RobustAggregation::TrimmedMean { trim_ratio } => {
                TrimmedMean::try_new(*trim_ratio)?.aggregate(updates)
            }
            #[cfg(feature = "robust-aggregation")]
            RobustAggregation::Krum { num_byzantine } => {
                Krum::new(*num_byzantine).aggregate(updates)
            }
            #[cfg(feature = "robust-aggregation")]
            RobustAggregation::MultiKrum {
                num_byzantine,
                num_selected,
            } => Krum::try_multi(*num_byzantine, *num_selected)?.aggregate(updates),
            #[cfg(feature = "robust-aggregation")]
            RobustAggregation::Bulyan {
                max_byzantine,
                profile,
            } => Bulyan::try_new(*max_byzantine, *profile)?.aggregate(updates),
            RobustAggregation::CenteredClipping {
                tau,
                max_iterations,
            } => {
                let cclip = CenteredClipping::try_new(*tau, *max_iterations, Vec::new())?;
                if let Some(center) = cclip_center_override {
                    cclip.aggregate_with_center(updates, center)
                } else {
                    cclip.aggregate(updates)
                }
            }
        }
        .map_err(RoundError::Aggregation)?;

        Ok((out, None))
    }

    fn pre_release_dp_debit_if_enabled(
        &mut self,
        session: &mut DataOpsSession,
        round_id: u64,
        ts_unix_nanos: u64,
        explicit_tau: Option<f32>,
        subsampling_q_override: Option<f64>,
        verified_proof: Option<&swarm_torch_core::dp::VerifiedDpMechanismRoundV1>,
    ) -> Result<Option<crate::artifacts::DpLedgerEntryV2>, RoundError> {
        let run_dir = session.sink().bundle().run_dir().to_path_buf();
        let Some(acc) = self.dp_accountant.as_mut() else {
            if path_is_present_confined(
                &run_dir,
                std::path::Path::new(crate::artifacts::DP_LEDGER_REL_PATH),
            )? {
                return Err(RoundError::ResumeStateMismatch(
                    "dp/ledger.ndjson exists in bundle but dp_accountant is not configured"
                        .to_string(),
                ));
            }
            return Ok(None);
        };
        if acc.guarantees_differential_privacy() {
            let proof = verified_proof.ok_or(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ))?;
            let (_, entry) = session
                .sink()
                .pre_release_debit_verified_dp_accountant(
                    self.run_id,
                    round_id,
                    &self.parent_digest.to_hex(),
                    acc,
                    proof,
                    ts_unix_nanos,
                )
                .map_err(|err| match err {
                    CryptoErrorOrIo::Crypto(c) => RoundError::PrivacyBudget(c),
                    CryptoErrorOrIo::Io(e) => RoundError::Io(e),
                })?;
            return Ok(Some(entry));
        }
        if verified_proof.is_some() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        let tau = explicit_tau.unwrap_or_else(|| match self.config.aggregation {
            RobustAggregation::CenteredClipping { tau, .. } => tau,
            _ => acc.profile().clipping_radius_tau,
        });
        let q = subsampling_q_override.unwrap_or_else(|| {
            let total = self.config.authorized_cohort.len().max(1) as f64;
            (self.admitted.len().max(1) as f64 / total).clamp(0.0, 1.0)
        });
        let (_, entry) = session
            .sink()
            .pre_release_debit_dp_accountant(
                self.run_id,
                round_id,
                &self.parent_digest.to_hex(),
                acc,
                tau,
                q,
                ts_unix_nanos,
            )
            .map_err(|err| match err {
                CryptoErrorOrIo::Crypto(c) => RoundError::PrivacyBudget(c),
                CryptoErrorOrIo::Io(e) => RoundError::Io(e),
            })?;
        Ok(Some(entry))
    }

    #[inline]
    fn is_certified_dp_active(&self) -> bool {
        self.dp_certified_subsampling_q.is_some()
            && self
                .dp_accountant
                .as_ref()
                .map(|acc| acc.guarantees_differential_privacy())
                .unwrap_or(false)
    }

    fn check_dp_sampled_cohort_membership(&self, sender: PeerId) -> Result<(), RoundError> {
        if !self.is_certified_dp_active() {
            return Ok(());
        }
        let q = self.dp_certified_subsampling_q.ok_or(RoundError::Config(
            RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
        ))?;
        match self.dp_active_sampled_cohort.as_ref() {
            Some(sampled) => {
                if sampled.round_id() != self.current_round
                    || sampled.run_id_bytes() != self.run_id.as_bytes()
                {
                    return Err(RoundError::DpCohortNotSampled {
                        round_id: self.current_round,
                    });
                }
                if !sampled.contains_peer(&sender) {
                    return Err(RoundError::DpPeerNotSampled {
                        peer: sender,
                        round_id: self.current_round,
                    });
                }
                Ok(())
            }
            None => {
                if q < 1.0 {
                    return Err(RoundError::DpCohortNotSampled {
                        round_id: self.current_round,
                    });
                }
                if !self.config.authorized_cohort.contains(&sender) {
                    return Err(RoundError::UnauthorizedPeer(sender));
                }
                Ok(())
            }
        }
    }

    /// Whether this coordinator currently enforces the certified Discrete-Gaussian `DpFedAvgV1`
    /// Differential Privacy mechanism (`true` once [`Self::configure_certified_dp_fedavg_with_policy`]
    /// succeeds; `false` in default or experimental accounting mode, `ST-02`, `Wave 16B`).
    pub fn supports_certified_differential_privacy(&self) -> bool {
        self.is_certified_dp_active()
    }

    /// Configured Poisson subsampling rate $q \in (0, 1]$ when certified `DpFedAvgV1` is active.
    pub const fn dp_certified_subsampling_q(&self) -> Option<f64> {
        self.dp_certified_subsampling_q
    }

    /// Active Poisson-sampled cohort receipt for `current_round`, if sampled.
    pub const fn dp_active_sampled_cohort(
        &self,
    ) -> Option<&swarm_torch_core::dp::SampledDpCohortV1> {
        self.dp_active_sampled_cohort.as_ref()
    }

    /// Persisted public collection cutoff for the active certified DP attempt, if set (`Plan Addendum #2`).
    pub const fn dp_collection_cutoff(&self) -> Option<DpCollectionCutoffV1> {
        self.dp_collection_cutoff
    }

    /// Current certified-DP authority binding mode (`T1-C01`, `Wave 17B-3b`).
    pub const fn dp_authority_binding_mode(&self) -> DpAuthorityBindingModeV1 {
        self.dp_authority_binding_mode
    }

    /// Irreversibly bind this certified-DP coordinator to a private DP authority (`T1-C01`).
    ///
    /// Once bound, legacy [`Self::finalize_round`] and standalone sampling methods fail closed
    /// with [`RoundError::DpAuthorityRequired`], and the binding persists in
    /// [`CoordinatorResumeStateV2`] across restarts.
    pub fn bind_certified_dp_authority(&mut self) -> Result<(), RoundError> {
        if !self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if self.dp_active_sampled_cohort.is_some()
            || !self.admitted.is_empty()
            || !self.lora_admitted_digests.is_empty()
            || self.sparse_round.is_some()
        {
            return Err(RoundError::DpAuthority(
                "cannot bind certified DP authority while a non-authority round or cohort is active"
                    .to_string(),
            ));
        }
        self.dp_authority_binding_mode = DpAuthorityBindingModeV1::PrivateAuthorityBound;
        Ok(())
    }

    /// Configure certified Discrete-Gaussian `DpFedAvgV1` and immediately bind this lineage to
    /// private DP authority enforcement (`T1-C01`).
    pub fn configure_certified_dp_fedavg_bound_to_authority(
        &mut self,
        run_dir: &std::path::Path,
        profile: swarm_torch_core::dp::DpMechanismProfileV1,
        subsampling_rate_q: f64,
        trust_policy: &TrustPolicy,
    ) -> Result<(), RoundError> {
        if self.dp_active_sampled_cohort.is_some()
            || !self.admitted.is_empty()
            || !self.lora_admitted_digests.is_empty()
            || self.sparse_round.is_some()
        {
            return Err(RoundError::DpAuthority(
                "cannot bind certified DP authority while a non-authority round or cohort is active"
                    .to_string(),
            ));
        }
        self.configure_certified_dp_fedavg_with_policy(
            run_dir,
            profile,
            subsampling_rate_q,
            trust_policy,
        )?;
        self.bind_certified_dp_authority()
    }

    /// Evaluate whether the persisted public DP collection cutoff has been reached under
    /// `(clock_epoch_id, now_unix_secs)` (`Plan Addendum #2`).
    pub fn dp_collection_deadline_reached(
        &self,
        clock_epoch_id: u64,
        now_unix_secs: u64,
    ) -> Result<bool, RoundError> {
        match self.dp_collection_cutoff {
            Some(cutoff) => Ok(cutoff.is_reached(clock_epoch_id, now_unix_secs)?),
            None => Ok(false),
        }
    }

    /// Whether every non-equivocated peer in the active sampled DP cohort has been admitted for `current_round`.
    pub fn dp_sampled_round_complete(&self) -> bool {
        if !self.is_certified_dp_active() {
            return false;
        }
        match self.dp_active_sampled_cohort.as_ref() {
            Some(sampled) => sampled
                .sampled_peers()
                .iter()
                .filter(|p| !self.equivocated.contains(p))
                .all(|p| self.admitted.contains_key(p)),
            None => {
                if self.dp_certified_subsampling_q == Some(1.0) {
                    self.config
                        .authorized_cohort
                        .iter()
                        .filter(|p| !self.equivocated.contains(p))
                        .all(|p| self.admitted.contains_key(p))
                } else {
                    false
                }
            }
        }
    }

    /// Configure the certified Discrete-Gaussian `DpFedAvgV1` mechanism (`ST-02`, `Wave 16B`)
    /// under [`TrustPolicy::LegacyPermissive`].
    pub fn configure_certified_dp_fedavg(
        &mut self,
        run_dir: &std::path::Path,
        profile: swarm_torch_core::dp::DpMechanismProfileV1,
        subsampling_rate_q: f64,
    ) -> Result<(), RoundError> {
        self.configure_certified_dp_fedavg_with_policy(
            run_dir,
            profile,
            subsampling_rate_q,
            &TrustPolicy::LegacyPermissive,
        )
    }

    /// Authenticate existing `dp/ledger.ndjson` against `checkpoints/committed_head.json` under
    /// `trust_policy` and enable certified Discrete-Gaussian `DpFedAvgV1` enforcement (`ST-02`, `Wave 16B`).
    ///
    /// Requires synchronous `RobustAggregation::FedAvg`, `WeightingPolicyV1::EqualPeerVote`,
    /// `max_staleness == 0`, no `$s$-Bucketing` / `FedAsync` / `SharedSeedSparse`,
    /// `profile.classification == VerifiedMechanismProtected`, `profile.unit == DpUnitV1::ClientLevel`,
    /// $q \in (0, 1]$ (`ReplaceOne` requires full participation $q = 1.0$), and fixed expected
    /// denominator $m = q \cdot N_{\text{cohort}} \ge 1.0$.
    pub fn configure_certified_dp_fedavg_with_policy(
        &mut self,
        run_dir: &std::path::Path,
        profile: swarm_torch_core::dp::DpMechanismProfileV1,
        subsampling_rate_q: f64,
        trust_policy: &TrustPolicy,
    ) -> Result<(), RoundError> {
        profile.validate().map_err(RoundError::PrivacyBudget)?;
        if profile.classification
            != swarm_torch_core::dp::PrivacyAccountingClassificationV1::VerifiedMechanismProtected
            || profile.unit != swarm_torch_core::dp::DpUnitV1::ClientLevel
            || swarm_torch_core::dp::compute_discrete_sigma_z_v1(profile.noise_multiplier).is_err()
        {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if !matches!(self.config.aggregation, RobustAggregation::FedAvg)
            || !matches!(
                self.config.weighting_policy,
                WeightingPolicyV1::EqualPeerVote
            )
            || self.config.max_staleness != 0
            || self.bucketing.is_some()
            || self.fedasync_policy.is_some()
            || self.sparse_round.is_some()
            || !self.admitted.is_empty()
            || !self.lora_admitted_digests.is_empty()
        {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        let cohort_len = self.config.authorized_cohort.len();
        let fixed_denom = subsampling_rate_q * (cohort_len as f64);
        if !subsampling_rate_q.is_finite()
            || subsampling_rate_q <= 0.0
            || subsampling_rate_q > 1.0
            || cohort_len == 0
            || !fixed_denom.is_finite()
            || fixed_denom < 1.0
        {
            return Err(RoundError::PrivacyBudget(
                swarm_torch_core::crypto::CryptoError::InvalidPrivacyParameter,
            ));
        }
        if !swarm_torch_core::dp::verified_dp_adjacency_subsampling_supported_v1(
            profile.adjacency,
            subsampling_rate_q,
        ) {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }

        let expected_run_id = self.run_id;
        let reconstruct = |profile: swarm_torch_core::dp::DpMechanismProfileV1| -> Result<
            swarm_torch_core::dp::RdpAccountantV1,
            RoundError,
        > {
            let head = read_committed_head_v1(run_dir)?;
            if head.run_id != expected_run_id {
                return Err(RoundError::RunIdMismatch {
                    expected: expected_run_id,
                    got: head.run_id,
                });
            }
            let bundle = RunArtifactBundle::open(run_dir)?;
            let (verified_head, manifest, _status, _resume) =
                bundle.verify_committed_head(trust_policy)?;
            if verified_head.run_id != expected_run_id {
                return Err(RoundError::RunIdMismatch {
                    expected: expected_run_id,
                    got: verified_head.run_id,
                });
            }
            reconstruct_dp_accountant_from_committed_head(&bundle, &manifest, profile, true)
                .map_err(|err| match err {
                    CryptoErrorOrIo::Crypto(c) => RoundError::PrivacyBudget(c),
                    CryptoErrorOrIo::Io(e) => RoundError::Io(e),
                })
        };

        if let Some(existing) = self.dp_accountant.as_ref() {
            if !existing.guarantees_differential_privacy() {
                return Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
                ));
            }
            if existing.profile() != &profile
                || self
                    .dp_certified_subsampling_q
                    .map(|prev_q| (prev_q - subsampling_rate_q).abs() > 1e-12)
                    .unwrap_or(true)
            {
                return Err(RoundError::ResumeStateMismatch(
                    "configured certified DpFedAvgV1 profile or subsampling_rate_q disagrees with active dp_accountant"
                        .to_string(),
                ));
            }
            let acc = reconstruct(profile)?;
            if acc.committed_rounds() < existing.committed_rounds() {
                return Err(RoundError::ResumeStateMismatch(
                    "reconstructed dp_accountant has fewer committed_rounds than active coordinator state"
                        .to_string(),
                ));
            }
            self.dp_accountant = Some(acc);
            return Ok(());
        }

        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let acc = reconstruct(profile)?;
        self.dp_accountant = Some(acc);
        self.dp_certified_subsampling_q = Some(subsampling_rate_q);
        self.dp_active_sampled_cohort = None;
        self.coordinator_generation = next_generation;
        Ok(())
    }

    /// Sample the active round's Poisson($q$) cohort using host OS CSPRNG (`getrandom`) and freeze
    /// it for `current_round` (`ST-02`, `Wave 16B`).
    ///
    /// Enforces a strict **one-shot anti-resampling lock**: calling this method a second time in the
    /// same `current_round` fails closed with [`RoundError::DpCohortAlreadySampled`], preventing
    /// rejection-sampling of empty or small Poisson draws.
    pub fn begin_dp_poisson_round_os_rng_v1(
        &mut self,
    ) -> Result<&swarm_torch_core::dp::SampledDpCohortV1, RoundError> {
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        if !self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        let q = self.dp_certified_subsampling_q.ok_or(RoundError::Config(
            RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
        ))?;
        if self.sparse_round.is_some()
            || !self.admitted.is_empty()
            || !self.lora_admitted_digests.is_empty()
        {
            return Err(RoundError::InvalidWirePayload(
                "cannot sample DP Poisson cohort after round submissions were already admitted"
                    .to_string(),
            ));
        }
        if self.dp_active_sampled_cohort.is_some() {
            return Err(RoundError::DpCohortAlreadySampled {
                round_id: self.current_round,
            });
        }
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let peers: Vec<PeerId> = self.config.authorized_cohort.iter().copied().collect();
        let cohort = swarm_torch_core::dp::SampledDpCohortV1::sample_poisson_os_rng_v1(
            &peers,
            q,
            *self.run_id.as_bytes(),
            self.current_round,
        )
        .map_err(RoundError::PrivacyBudget)?;
        self.coordinator_generation = next_generation;
        self.dp_active_sampled_cohort = Some(cohort);
        Ok(self.dp_active_sampled_cohort.as_ref().expect("set above"))
    }

    /// Sample the active round's Poisson($q$) cohort using host OS CSPRNG (`getrandom`) and bind
    /// an explicit [`DpCollectionCutoffV1`] (`MED-DP-01`, `Plan Addendum #2`).
    pub fn begin_dp_poisson_round_with_cutoff_os_rng_v1(
        &mut self,
        cutoff: DpCollectionCutoffV1,
    ) -> Result<&swarm_torch_core::dp::SampledDpCohortV1, RoundError> {
        self.begin_dp_poisson_round_os_rng_v1()?;
        self.dp_collection_cutoff = Some(cutoff);
        Ok(self.dp_active_sampled_cohort.as_ref().expect("set above"))
    }

    /// Merge privately persisted equivocated peers recovered from [`DpAttemptControllerV1`] into
    /// this coordinator's active equivocation filter so cross-round certified DP restarts retain
    /// equivocation bans even though public bundles scrub them (`[M1]`, `Amendment D` §3).
    pub fn sync_private_equivocated_peers(&mut self, peers: &BTreeSet<PeerId>) {
        for &p in peers {
            self.equivocated.insert(p);
        }
    }

    /// Begin a durable certified DP attempt backed by [`DpAttemptControllerV1`] (`Amendment D`).
    ///
    /// Atomically reserves or charges domain budget per the frozen `DpRecoveryProfileV1`, samples
    /// via OS CSPRNG, persists the encrypted private cohort (for resumable profiles) and explicit
    /// [`DpCollectionCutoffV1`], and returns the durable `attempt_id`.
    pub fn begin_dp_attempt_with_authority<
        A: DpAttemptAuthorityStoreV1,
        S: DpSpendAnchorStoreV1,
    >(
        &mut self,
        controller: &mut DpAttemptControllerV1<A, S>,
        cutoff: DpCollectionCutoffV1,
        parent_optimizer_digest_hex: Option<String>,
        session: &DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<String, RoundError> {
        if !self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if self.sparse_round.is_some()
            || !self.admitted.is_empty()
            || !self.lora_admitted_digests.is_empty()
        {
            return Err(RoundError::InvalidWirePayload(
                "cannot begin DP attempt after round submissions were already admitted".to_string(),
            ));
        }
        if self.dp_active_sampled_cohort.is_some() {
            return Err(RoundError::DpCohortAlreadySampled {
                round_id: self.current_round,
            });
        }
        let _ = self
            .current_round
            .checked_add(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: self.current_round,
            })?;
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let commit_generation =
            next_generation
                .checked_add(1)
                .ok_or(RoundError::CoordinatorGenerationOverflow {
                    generation: next_generation,
                })?;
        // Validate controller lineage/profile/q/parent match BEFORE consuming domain budget (`[H5]`).
        let tip = controller.tip().ok_or_else(|| {
            RoundError::from(DpAuthorityError::InvalidStateTransition {
                expected: "initialized authority".to_string(),
                actual: "uninitialized".to_string(),
            })
        })?;
        let acc = self.dp_accountant.as_ref().ok_or(RoundError::Config(
            RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
        ))?;
        let q = self.dp_certified_subsampling_q.ok_or(RoundError::Config(
            RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
        ))?;
        let expected_identity =
            crate::artifacts::CanonicalDpProfileIdentityV2::from_profile(*acc.profile())
                .map_err(RoundError::PrivacyBudget)?;
        let expected_q_hex = swarm_torch_core::dp::encode_f64_canonical_le_hex(q)
            .map_err(RoundError::PrivacyBudget)?;
        let parent_hex = self.parent_digest.to_hex();
        if tip.run_id != self.run_id
            || tip.profile_identity != expected_identity
            || tip.subsampling_rate_q_hex != expected_q_hex
            || tip.parent_model_digest_hex != parent_hex
        {
            return Err(RoundError::ResumeStateMismatch(
                "DP authority lineage, profile, subsampling rate, or parent digest mismatches coordinator"
                    .to_string(),
            ));
        }
        // Read privately persisted equivocated peers before mutating coordinator state, and
        // preflight before `controller.begin_attempt` so `ChargeAtSamplingLowRetention` cannot
        // burn irreversible DP spend when the subsequent commit (including worst-case fitness
        // telemetry) would strip a signature, hit a policy-driven unsigned manifest refresh, or
        // overflow counters (`H-03`).
        let private_eq = controller.tip_equivocated_peers()?;
        self.preflight_round_manifest(session, Some(commit_generation), true, true)?;
        self.sync_private_equivocated_peers(&private_eq);
        let peers: Vec<PeerId> = self.config.authorized_cohort.iter().copied().collect();
        let run_dir = session.sink().bundle().run_dir();
        let (attempt_id, cohort, debit_auth) = controller.begin_attempt(
            self.current_round,
            &peers,
            &parent_hex,
            parent_optimizer_digest_hex,
            cutoff,
            Some(run_dir),
            ts_unix_nanos,
        )?;
        if let (Some(acc), Some(auth)) = (self.dp_accountant.as_mut(), debit_auth.as_ref()) {
            if acc.committed_rounds() < auth.committed_rounds {
                let profile = *acc.profile();
                let orders = auth
                    .to_ledger_entry_v2(Some(false))
                    .cumulative_rdp_orders_f64()?;
                *acc =
                    swarm_torch_core::dp::RdpAccountantV1::restore_verified_mechanism_from_orders(
                        profile,
                        orders,
                        auth.committed_rounds,
                    )
                    .map_err(RoundError::PrivacyBudget)?;
            }
        }
        self.coordinator_generation = next_generation;
        self.dp_active_sampled_cohort = Some(cohort);
        self.dp_collection_cutoff = Some(cutoff);
        self.dp_authority_binding_mode = DpAuthorityBindingModeV1::PrivateAuthorityBound;
        Ok(attempt_id)
    }

    /// Restore an in-flight pre-evaluation DP attempt recovered from [`DpAttemptControllerV1`]
    /// (`AttemptSampled -> AttemptSampled`), preserving exact sampled cohort, cutoff, accepted
    /// updates, exact canonical V2 deduplication digests, and private equivocation set
    /// (`Amendment D` Cases 2–4, `[C1]`).
    pub fn restore_resumed_dp_attempt(
        &mut self,
        resumed: &ResumedAttemptV1,
    ) -> Result<(), RoundError> {
        if !self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if resumed.round_id != self.current_round
            || resumed.parent_model_digest_hex != self.parent_digest.to_hex()
            || resumed.sampled_cohort.round_id() != self.current_round
            || resumed.sampled_cohort.run_id_bytes() != self.run_id.as_bytes()
        {
            return Err(RoundError::ResumeStateMismatch(
                "resumed DP attempt round_id or parent_model_digest does not match coordinator state"
                    .to_string(),
            ));
        }
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        if resumed.admitted_updates.len() != resumed.admitted_payload_digests.len() {
            return Err(RoundError::ResumeStateMismatch(
                "resumed DP attempt admitted_updates and admitted_payload_digests length mismatch"
                    .to_string(),
            ));
        }
        let expected_dim = self.model.num_parameters();
        let mut staged_admitted = BTreeMap::new();
        for (&peer, upd) in &resumed.admitted_updates {
            if !resumed.sampled_cohort.contains_peer(&peer)
                || resumed.equivocated_peers.contains(&peer)
            {
                return Err(RoundError::ResumeStateMismatch(
                    "resumed admitted update belongs to unsampled or equivocated peer".to_string(),
                ));
            }
            if upd.round_id != self.current_round
                || upd.sender != *peer.as_bytes()
                || upd.gradients.len() != expected_dim
                || upd.gradients.iter().any(|g| !g.is_finite())
            {
                return Err(RoundError::ResumeStateMismatch(
                    "resumed admitted update failed round, sender, dimension, or finiteness check"
                        .to_string(),
                ));
            }
            let &payload_digest = resumed.admitted_payload_digests.get(&peer).ok_or_else(|| {
                RoundError::ResumeStateMismatch(
                    "resumed admitted update missing persisted canonical V2 payload digest"
                        .to_string(),
                )
            })?;
            staged_admitted.insert(
                peer,
                AdmittedPeerEntry {
                    payload_digest,
                    update: upd.clone(),
                    reported_examples: None,
                },
            );
        }
        let restored_acc = if let (Some(acc), Some(auth)) = (
            self.dp_accountant.as_ref(),
            resumed.debit_authorization.as_ref(),
        ) {
            if acc.committed_rounds() < auth.committed_rounds {
                let profile = *acc.profile();
                let orders = auth
                    .to_ledger_entry_v2(Some(false))
                    .cumulative_rdp_orders_f64()?;
                Some(
                    swarm_torch_core::dp::RdpAccountantV1::restore_verified_mechanism_from_orders(
                        profile,
                        orders,
                        auth.committed_rounds,
                    )
                    .map_err(RoundError::PrivacyBudget)?,
                )
            } else {
                None
            }
        } else {
            None
        };

        // Commit all validated restored state atomically in memory (`prepare -> validate -> commit`).
        self.admitted = staged_admitted;
        self.sync_private_equivocated_peers(&resumed.equivocated_peers);
        if let Some(acc) = restored_acc {
            self.dp_accountant = Some(acc);
        }
        self.dp_active_sampled_cohort = Some(resumed.sampled_cohort.clone());
        self.dp_collection_cutoff = Some(resumed.collection_cutoff);
        self.dp_authority_binding_mode = DpAuthorityBindingModeV1::PrivateAuthorityBound;
        self.coordinator_generation = next_generation;
        Ok(())
    }

    /// Execute Stages A -> B -> C + private authority persistence BEFORE acknowledging an accepted
    /// client update (`Amendment D` Case 3, `[C1]`).
    pub fn submit_verified_delivery_with_authority<
        A: DpAttemptAuthorityStoreV1,
        S: DpSpendAnchorStoreV1,
    >(
        &mut self,
        controller: &mut DpAttemptControllerV1<A, S>,
        attempt_id: &str,
        delivery_bytes: &[u8],
        max_delivery_bytes: usize,
        now_secs: u64,
        ts_unix_nanos: u64,
    ) -> Result<SubmissionDecision, RoundError> {
        // Validate controller state BEFORE consuming the peer's replay sequence (`[C1]`)!
        let tip = controller.tip().ok_or_else(|| {
            RoundError::from(DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: "uninitialized".to_string(),
            })
        })?;
        if tip.state != crate::dp_authority::DpAttemptStateV1::AttemptSampled {
            return Err(RoundError::from(DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: format!("{:?}", tip.state),
            }));
        }
        if tip.attempt_id.as_deref() != Some(attempt_id) {
            return Err(RoundError::from(DpAuthorityError::AttemptMismatch {
                expected: tip.attempt_id.clone().unwrap_or_default(),
                got: attempt_id.to_string(),
            }));
        }
        if tip.run_id != self.run_id || tip.round_id != self.current_round {
            return Err(RoundError::ResumeStateMismatch(
                "DP authority tip run_id or round_id disagrees with coordinator".to_string(),
            ));
        }

        let prepared =
            self.prepare_verified_delivery(delivery_bytes, max_delivery_bytes, now_secs)?;
        let ctx = self.expected_round_context();
        let validated = ctx.validate_sync_submission(prepared)?;
        let verified = self.commit_prepared_submission_inner(validated)?;
        if self.equivocated.contains(&verified.sender) {
            return Err(RoundError::EquivocationRejected {
                sender: verified.sender,
                round_id: self.current_round,
            });
        }
        self.check_dp_sampled_cohort_membership(verified.sender)?;
        let grad_update = GradientUpdate {
            sender: *verified.sender.as_bytes(),
            sequence: verified.sequence,
            gradients: verified.values,
            round_id: self.current_round,
        };
        if let Some(existing) = self.admitted.get(&verified.sender) {
            if existing.payload_digest == verified.canonical_payload_digest {
                return Ok(SubmissionDecision::DuplicateIdempotentAck);
            }
            // Persist private equivocation BEFORE mutating local state across ALL recovery profiles
            // (including `ChargeAtSamplingLowRetention`), propagating storage I/O errors (`[C1]`, `[F-02]`).
            controller
                .record_equivocation(attempt_id, verified.sender, ts_unix_nanos)
                .map_err(RoundError::from)?;
            self.admitted.remove(&verified.sender);
            self.equivocated.insert(verified.sender);
            return Err(RoundError::EquivocationRejected {
                sender: verified.sender,
                round_id: self.current_round,
            });
        }
        let first_accept = match controller.record_admitted_update(
            attempt_id,
            verified.sender,
            verified.canonical_payload_digest,
            &grad_update,
            ts_unix_nanos,
        ) {
            Ok(v) => v,
            Err(DpAuthorityError::EquivocationDetected { .. }) => {
                self.equivocated.insert(verified.sender);
                return Err(RoundError::EquivocationRejected {
                    sender: verified.sender,
                    round_id: self.current_round,
                });
            }
            Err(other) => return Err(RoundError::from(other)),
        };
        self.admitted.insert(
            verified.sender,
            AdmittedPeerEntry {
                payload_digest: verified.canonical_payload_digest,
                update: grad_update,
                reported_examples: verified.reported_examples,
            },
        );
        if first_accept {
            Ok(SubmissionDecision::Admitted {
                admitted_count: self.admitted.len(),
                min_quorum: self.config.min_quorum,
            })
        } else {
            Ok(SubmissionDecision::DuplicateIdempotentAck)
        }
    }

    /// Execute the full durable Amendment D certified DP finalization pipeline:
    /// `AttemptSampled -> DebitDurable -> execute_round_v1 -> SanitizedDurable -> post-processing ->
    /// PublicationReady -> committed_head.json -> Committed` (`Amendment D` §2–3).
    ///
    /// **Observer & Fitness Note:** Approved post-processing (optimizer step and optional `fitness`
    /// evaluation) executes strictly **after** `SanitizedDurable` is verified on disk. Any `fitness`
    /// callback evaluating fresh private data requires separate differential privacy accounting.
    #[allow(clippy::too_many_arguments)]
    pub fn finalize_dp_round_with_authority<O, F, A, S>(
        &mut self,
        controller: &mut DpAttemptControllerV1<A, S>,
        attempt_id: &str,
        clock: DpCollectionClockReadingV1,
        server_optimizer: Option<&mut O>,
        fitness: Option<&F>,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<RoundCommitSummaryV1, RoundError>
    where
        O: SwarmOptimizer<Model = M> + Clone,
        F: FitnessFunction<Model = M>,
        A: DpAttemptAuthorityStoreV1,
        S: DpSpendAnchorStoreV1,
    {
        if !self.is_certified_dp_active()
            || self.sparse_round.is_some()
            || !matches!(self.config.aggregation, RobustAggregation::FedAvg)
            || !matches!(
                self.config.weighting_policy,
                WeightingPolicyV1::EqualPeerVote
            )
            || self.config.max_staleness != 0
            || self.bucketing.is_some()
            || self.fedasync_policy.is_some()
        {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }

        let acc = self.dp_accountant.as_ref().ok_or(RoundError::Config(
            RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
        ))?;
        let profile = *acc.profile();
        let q = self.dp_certified_subsampling_q.ok_or(RoundError::Config(
            RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
        ))?;
        let _ = self
            .current_round
            .checked_add(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: self.current_round,
            })?;
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;

        // Validate sampled cohort and authority state STRICTLY BEFORE claiming permanent spend (`[H5]`)!
        let fallback_full_cohort;
        let sampled_cohort_ref = match self.dp_active_sampled_cohort.as_ref() {
            Some(sampled) => {
                if sampled.round_id() != self.current_round
                    || sampled.run_id_bytes() != self.run_id.as_bytes()
                {
                    return Err(RoundError::DpCohortNotSampled {
                        round_id: self.current_round,
                    });
                }
                sampled
            }
            None => {
                if q < 1.0 {
                    return Err(RoundError::DpCohortNotSampled {
                        round_id: self.current_round,
                    });
                }
                let peers: Vec<PeerId> = self.config.authorized_cohort.iter().copied().collect();
                fallback_full_cohort = swarm_torch_core::dp::SampledDpCohortV1::full_cohort_v1(
                    &peers,
                    *self.run_id.as_bytes(),
                    self.current_round,
                )
                .map_err(RoundError::PrivacyBudget)?;
                &fallback_full_cohort
            }
        };
        let tip = controller.tip().ok_or_else(|| {
            RoundError::from(DpAuthorityError::InvalidStateTransition {
                expected: "AttemptSampled".to_string(),
                actual: "uninitialized".to_string(),
            })
        })?;
        if tip.run_id != self.run_id
            || tip.round_id != self.current_round
            || tip.parent_model_digest_hex != self.parent_digest.to_hex()
        {
            return Err(RoundError::ResumeStateMismatch(
                "DP authority tip run_id, round_id, or parent_model_digest mismatches coordinator"
                    .to_string(),
            ));
        }

        // Enforce persisted public collection cutoff internally at the effectful boundary (`T1-C02`).
        let tip_cutoff = tip.collection_cutoff.ok_or_else(|| {
            RoundError::ResumeStateMismatch(
                "DP authority AttemptSampled tip missing persisted collection_cutoff".to_string(),
            )
        })?;
        if self.dp_collection_cutoff != Some(tip_cutoff) {
            return Err(RoundError::ResumeStateMismatch(
                "coordinator dp_collection_cutoff disagrees with private DP authority tip cutoff"
                    .to_string(),
            ));
        }
        if !tip_cutoff.is_reached(clock.clock_epoch_id, clock.now_unix_secs)? {
            return Err(RoundError::DpCollectionCutoffNotReached {
                clock_epoch_id: clock.clock_epoch_id,
                now_unix_secs: clock.now_unix_secs,
                deadline_unix_secs: tip_cutoff.deadline_unix_secs,
            });
        }

        let mut working_updates = Vec::with_capacity(self.admitted.len());
        let mut admitted_peers = Vec::with_capacity(self.admitted.len());
        let mut frozen_raw_inputs = BTreeMap::new();
        for (&peer_id, entry) in &self.admitted {
            self.check_dp_sampled_cohort_membership(peer_id)?;
            admitted_peers.push(peer_id);
            frozen_raw_inputs.insert(peer_id, entry.update.gradients.clone());
            working_updates.push(entry.update.clone());
        }

        // The irreversible evaluation debit below must not precede a Step 2c/3 write that would
        // strip the bundle's or target archived generation's signature (`H-03`).
        self.preflight_round_manifest(session, Some(next_generation), true, fitness.is_some())?;

        // Step 1: Claim permanent evaluation debit (`AttemptSampled -> DebitDurable`) BEFORE
        // running the mechanism.
        let run_dir = session.sink().bundle().run_dir().to_path_buf();
        let debit_auth =
            controller.claim_evaluation_debit(attempt_id, clock, Some(&run_dir), ts_unix_nanos)?;

        // Step 2: Execute exact Discrete-Gaussian `DpFedAvgV1` mechanism.
        let noise_entropy = swarm_torch_core::dp::DpNoiseEntropyV1::generate_os_csprng()
            .map_err(RoundError::PrivacyBudget)?;
        let dp_outcome = swarm_torch_core::dp::DpFedAvgMechanismV1::execute_round_v1(
            profile,
            swarm_torch_core::dp::DpFedAvgRoundInputV1 {
                run_id_bytes: *self.run_id.as_bytes(),
                round_id: self.current_round,
                parent_digest_bytes: *self.parent_digest.as_bytes(),
                parameter_dim: self.model.num_parameters(),
                sampled_cohort: sampled_cohort_ref,
                noise_entropy,
                client_updates: &working_updates,
            },
        )
        .map_err(RoundError::PrivacyBudget)?;

        // Step 3: Durably persist `SanitizedDurable` BEFORE fallible optimizer/fitness staging!
        let _attestation = controller.record_sanitized_result(
            attempt_id,
            &dp_outcome.noisy_mean_update,
            &dp_outcome.proof,
            ts_unix_nanos,
        )?;

        self.stage_and_publish_sanitized_dp_attempt(
            controller,
            attempt_id,
            &dp_outcome.noisy_mean_update,
            dp_outcome.proof,
            debit_auth,
            admitted_peers,
            frozen_raw_inputs,
            server_optimizer,
            fitness,
            session,
            ts_unix_nanos,
        )
    }

    /// Resume approved post-processing and publication from a verified `SanitizedDurable` recovery
    /// record with ZERO new mechanism invocations and ZERO extra privacy debits (`Amendment D` Case 7).
    #[allow(clippy::too_many_arguments)]
    pub fn resume_post_processing_with_authority<O, F, A, S>(
        &mut self,
        controller: &mut DpAttemptControllerV1<A, S>,
        recovery: &SanitizedAttemptRecoveryV1,
        server_optimizer: Option<&mut O>,
        fitness: Option<&F>,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<RoundCommitSummaryV1, RoundError>
    where
        O: SwarmOptimizer<Model = M> + Clone,
        F: FitnessFunction<Model = M>,
        A: DpAttemptAuthorityStoreV1,
        S: DpSpendAnchorStoreV1,
    {
        if !self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if recovery.round_id != self.current_round
            || recovery.parent_model_digest_hex != self.parent_digest.to_hex()
            || recovery.debit_authorization.run_id != self.run_id
            || recovery.verified_proof.run_id_bytes() != self.run_id.as_bytes()
            || recovery.verified_proof.round_id() != self.current_round
        {
            return Err(RoundError::ResumeStateMismatch(
                "SanitizedDurable recovery run_id, round_id, or parent_model_digest does not match coordinator state"
                    .to_string(),
            ));
        }
        if let Some(ref expected_opt_digest) = recovery.parent_optimizer_digest_hex {
            let actual_opt_digest =
                compute_optimizer_snapshot_digest_hex(server_optimizer.as_deref())?;
            if actual_opt_digest.as_deref() != Some(expected_opt_digest.as_str()) {
                return Err(RoundError::ResumeStateMismatch(
                    "SanitizedDurable parent_optimizer_digest_hex does not match live server_optimizer state"
                        .to_string(),
                ));
            }
        }
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let private_eq = controller.tip_equivocated_peers()?;
        self.preflight_round_manifest(session, Some(next_generation), true, fitness.is_some())?;
        self.sync_private_equivocated_peers(&private_eq);

        self.stage_and_publish_sanitized_dp_attempt(
            controller,
            &recovery.attempt_id,
            &recovery.noisy_mean_update,
            recovery.verified_proof.clone(),
            recovery.debit_authorization.clone(),
            Vec::new(),
            BTreeMap::new(),
            server_optimizer,
            fitness,
            session,
            ts_unix_nanos,
        )
    }

    /// Idempotently redeliver a verified `PublicationReady` transactional outbox package to
    /// `committed_head.json` and transition `PublicationReady -> Committed` with ZERO new
    /// mechanism invocations, ZERO extra debits, and ZERO second optimizer applications
    /// (`Amendment D` Cases 8–9).
    pub fn redeliver_publication_with_authority<O, A, S>(
        &mut self,
        controller: &mut DpAttemptControllerV1<A, S>,
        recovery: &PublicationPackageRecoveryV1,
        server_optimizer: Option<&mut O>,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<RoundCommitSummaryV1, RoundError>
    where
        O: SwarmOptimizer<Model = M> + Clone,
        A: DpAttemptAuthorityStoreV1,
        S: DpSpendAnchorStoreV1,
    {
        if !self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if recovery.round_id != self.current_round
            || recovery.package.parent_model_digest_hex != self.parent_digest.to_hex()
            || recovery.debit_authorization.run_id != self.run_id
            || recovery.package.next_model_generation <= self.coordinator_generation
        {
            return Err(RoundError::ResumeStateMismatch(
                "PublicationReady recovery run_id, round_id, generation, or parent_model_digest does not match coordinator state"
                    .to_string(),
            ));
        }
        if let Some(ref expected_opt_digest) = recovery.package.parent_optimizer_digest_hex {
            let actual_opt_digest =
                compute_optimizer_snapshot_digest_hex(server_optimizer.as_deref())?;
            if actual_opt_digest.as_deref() != Some(expected_opt_digest.as_str()) {
                return Err(RoundError::ResumeStateMismatch(
                    "PublicationReady parent_optimizer_digest_hex does not match live server_optimizer state"
                        .to_string(),
                ));
            }
        }
        let private_eq = controller.tip_equivocated_peers()?;

        let candidate_params = recovery.package.decode_candidate_model_parameters()?;
        let fitness_score = recovery.package.decode_fitness_score()?;
        self.preflight_round_manifest(
            session,
            Some(recovery.package.next_model_generation),
            true,
            fitness_score.is_some(),
        )?;
        self.sync_private_equivocated_peers(&private_eq);
        let mut candidate_model = self.model.clone();
        candidate_model
            .load_parameters(&candidate_params)
            .map_err(RoundError::Aggregation)?;
        let expected_state = swarm_torch_models::ModelState::new(
            "swarmtorch.checkpoint.v1",
            candidate_model.parameters().to_vec(),
        );
        let expected_bytes = expected_state.to_bytes().map_err(|e| {
            RoundError::Io(io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
        })?;
        let computed_digest = CheckpointContentDigestV1::from_bytes_slice(&expected_bytes);
        if computed_digest.to_hex() != recovery.package.checkpoint_digest_hex {
            return Err(RoundError::ResumeStateMismatch(
                "PublicationReady candidate_model digest mismatches package checkpoint_digest_hex"
                    .to_string(),
            ));
        }

        let optimizer_snapshot: Option<OptimizerStateSnapshotV1> = match recovery
            .package
            .candidate_optimizer_snapshot_json
            .as_deref()
        {
            Some(j) => Some(serde_json::from_str(j).map_err(|e| {
                RoundError::OptimizerStateError(format!(
                    "failed to decode PublicationReady optimizer snapshot: {e}"
                ))
            })?),
            None => None,
        };
        let staged_optimizer = match (server_optimizer.as_deref(), optimizer_snapshot.as_ref()) {
            (Some(opt), Some(snap)) => {
                let mut cloned = opt.clone();
                cloned
                    .restore_state(snap)
                    .map_err(|e| RoundError::OptimizerStateError(format!("{e:?}")))?;
                Some(cloned)
            }
            _ => None,
        };

        let ordered_domain_auths = controller
            .ordered_domain_authorizations_up_to(recovery.debit_authorization.spend_sequence)?;
        let committed_round = self.current_round;
        let next_round = committed_round
            .checked_add(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: committed_round,
            })?;
        let next_generation = recovery.package.next_model_generation;
        let next_historical_anchors = self.compute_next_historical_anchors(
            committed_round,
            candidate_model.parameters().to_vec(),
        );
        let checkpoint_asset_key = format!("checkpoint://round/{committed_round}");
        let node_key = format!("train/round_{committed_round}");
        let plan = StagedRoundCommit {
            committed_round,
            next_round,
            next_generation,
            candidate_model,
            optimizer_snapshot,
            next_cclip_center: None,
            next_historical_anchors,
            next_historical_digests_without_new: self.historical_digests.clone(),
            next_bucketing_report: None,
            next_sparse_bandwidth_report: self.last_sparse_bandwidth_report,
            clear_sparse_round: false,
            checkpoint_asset_key,
            node_key,
            op_type: "swarm_round_dp_fedavg_v1".to_string(),
            output_rows: None,
            admitted_peers: Vec::new(),
            equivocated_peers: Vec::new(),
            frozen_raw_inputs: BTreeMap::new(),
            weight_mismatch_warnings: Vec::new(),
            fitness_score,
            staged_transform_audits: Vec::new(),
            dp_subsampling_q_override: None,
            dp_explicit_tau: None,
            dp_verified_proof: None,
            dp_pre_debited_domain_auths: Some(ordered_domain_auths),
            dp_authority_bound: true,
            clear_dp_sampled_cohort: true,
            emit_standard_telemetry: true,
            clear_round_admitted: true,
            ts_unix_nanos: recovery.package.ts_unix_ns,
            telemetry_admitted_count: 0,
            telemetry_equivocated_count: 0,
        };

        let attempt_id_ref = recovery.attempt_id.as_str();
        let (summary, _manifest_sha256) = self.commit_round_plan_v1(
            plan,
            session,
            move || {
                if let (Some(opt), Some(committed_opt)) = (server_optimizer, staged_optimizer) {
                    *opt = committed_opt;
                }
            },
            |manifest_sha256, checkpoint_digest_hex| {
                let _ = controller.record_committed(
                    attempt_id_ref,
                    next_generation,
                    manifest_sha256.to_string(),
                    checkpoint_digest_hex.to_string(),
                    ts_unix_nanos,
                )?;
                Ok(())
            },
        )?;
        Ok(summary)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_and_publish_sanitized_dp_attempt<O, F, A, S>(
        &mut self,
        controller: &mut DpAttemptControllerV1<A, S>,
        attempt_id: &str,
        noisy_mean_update: &[f32],
        verified_proof: swarm_torch_core::dp::VerifiedDpMechanismRoundV1,
        debit_auth: DpDebitAuthorizationV1,
        admitted_peers: Vec<PeerId>,
        frozen_raw_inputs: BTreeMap<PeerId, Vec<f32>>,
        server_optimizer: Option<&mut O>,
        fitness: Option<&F>,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<RoundCommitSummaryV1, RoundError>
    where
        O: SwarmOptimizer<Model = M> + Clone,
        F: FitnessFunction<Model = M>,
        A: DpAttemptAuthorityStoreV1,
        S: DpSpendAnchorStoreV1,
    {
        let committed_round = self.current_round;
        let next_round = committed_round
            .checked_add(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: committed_round,
            })?;
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        // Before `record_publication_ready` and the Step 2-3 commit (`H-03`).
        self.preflight_round_manifest(session, Some(next_generation), true, fitness.is_some())?;

        // Approved post-processing executes strictly AFTER `SanitizedDurable`.
        let (candidate_model, staged_optimizer, optimizer_snapshot, fitness_score) =
            stage_model_and_fitness_step(
                &self.model,
                self.config.update_kind,
                noisy_mean_update,
                server_optimizer.as_deref(),
                fitness,
            )?;

        let state = swarm_torch_models::ModelState::new(
            "swarmtorch.checkpoint.v1",
            candidate_model.parameters().to_vec(),
        );
        let state_bytes = state.to_bytes().map_err(|e| {
            RoundError::Io(io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
        })?;
        let checkpoint_digest_hex =
            CheckpointContentDigestV1::from_bytes_slice(&state_bytes).to_hex();
        let opt_json = match optimizer_snapshot.as_ref() {
            Some(snap) => Some(serde_json::to_string(snap).map_err(|e| {
                RoundError::OptimizerStateError(format!(
                    "failed to serialize optimizer snapshot: {e}"
                ))
            })?),
            None => None,
        };
        let package_digest_hex = compute_publication_package_digest_hex(
            attempt_id,
            committed_round,
            next_generation,
            &checkpoint_digest_hex,
            opt_json.as_deref(),
            fitness_score,
        );
        let parent_optimizer_digest_hex = controller
            .tip()
            .and_then(|t| t.parent_optimizer_digest_hex.clone());
        let candidate_model_parameter_bits: Vec<u32> = candidate_model
            .parameters()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let package = PrivatePublicationPackageV1 {
            attempt_id: attempt_id.to_string(),
            round_id: committed_round,
            next_model_generation: next_generation,
            parent_model_digest_hex: self.parent_digest.to_hex(),
            parent_optimizer_digest_hex,
            candidate_model_parameter_bits,
            candidate_optimizer_snapshot_json: opt_json,
            fitness_score_bits: fitness_score.map(|f| f.to_bits()),
            checkpoint_digest_hex: checkpoint_digest_hex.clone(),
            package_digest_hex,
            ts_unix_ns: ts_unix_nanos,
        };
        let _pub_id = controller.record_publication_ready(&package, ts_unix_nanos)?;

        let ordered_domain_auths =
            controller.ordered_domain_authorizations_up_to(debit_auth.spend_sequence)?;
        let next_historical_anchors = self.compute_next_historical_anchors(
            committed_round,
            candidate_model.parameters().to_vec(),
        );
        let checkpoint_asset_key = format!("checkpoint://round/{committed_round}");
        let node_key = format!("train/round_{committed_round}");
        let plan = StagedRoundCommit {
            committed_round,
            next_round,
            next_generation,
            candidate_model,
            optimizer_snapshot,
            next_cclip_center: None,
            next_historical_anchors,
            next_historical_digests_without_new: self.historical_digests.clone(),
            next_bucketing_report: None,
            next_sparse_bandwidth_report: self.last_sparse_bandwidth_report,
            clear_sparse_round: false,
            checkpoint_asset_key,
            node_key,
            op_type: "swarm_round_dp_fedavg_v1".to_string(),
            output_rows: None,
            admitted_peers,
            equivocated_peers: Vec::new(),
            frozen_raw_inputs,
            weight_mismatch_warnings: Vec::new(),
            fitness_score,
            staged_transform_audits: Vec::new(),
            dp_subsampling_q_override: None,
            dp_explicit_tau: None,
            dp_verified_proof: Some(verified_proof),
            dp_pre_debited_domain_auths: Some(ordered_domain_auths),
            dp_authority_bound: true,
            clear_dp_sampled_cohort: true,
            emit_standard_telemetry: true,
            clear_round_admitted: true,
            ts_unix_nanos,
            telemetry_admitted_count: 0,
            telemetry_equivocated_count: 0,
        };

        let (summary, _manifest_sha256) = self.commit_round_plan_v1(
            plan,
            session,
            move || {
                if let (Some(opt), Some(committed_opt)) = (server_optimizer, staged_optimizer) {
                    *opt = committed_opt;
                }
            },
            |manifest_sha256, committed_digest_hex| {
                let _ = controller.record_committed(
                    attempt_id,
                    next_generation,
                    manifest_sha256.to_string(),
                    committed_digest_hex.to_string(),
                    ts_unix_nanos,
                )?;
                Ok(())
            },
        )?;
        Ok(summary)
    }

    /// Configure an **experimental hypothetical** Rényi Differential Privacy budget accountant
    /// backed by `dp/ledger.ndjson` (`ADR-0023` §4.2, `W12-03`, `ST-02`).
    ///
    /// **Important (`ST-02`):** Neither [`SwarmRoundCoordinator`] nor the ledger currently injects
    /// Poisson client subsampling or calibrated Gaussian noise. Fails closed with
    /// [`RoundConfigError::UnsupportedCertifiedDifferentialPrivacy`] if `profile.classification`
    /// requests [`swarm_torch_core::dp::PrivacyAccountingClassificationV1::VerifiedMechanismProtected`].
    ///
    /// Replays any already-committed entries from `run_dir/dp/ledger.ndjson` so a crash or restart
    /// never refunds previously debited hypothetical accounting budget.
    pub fn configure_dp_accountant(
        &mut self,
        run_dir: &std::path::Path,
        profile: swarm_torch_core::dp::DpMechanismProfileV1,
    ) -> Result<(), RoundError> {
        self.configure_dp_accountant_with_policy(run_dir, profile, &TrustPolicy::LegacyPermissive)
    }

    /// Authenticate existing `dp/ledger.ndjson` against `checkpoints/committed_head.json` under
    /// `trust_policy` and configure the active experimental Rényi DP budget accountant (`ST-02`, `AR-14-01`).
    pub fn configure_dp_accountant_with_policy(
        &mut self,
        run_dir: &std::path::Path,
        profile: swarm_torch_core::dp::DpMechanismProfileV1,
        trust_policy: &TrustPolicy,
    ) -> Result<(), RoundError> {
        if profile.classification
            != swarm_torch_core::dp::PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly
            || profile.guarantees_differential_privacy()
            || self.is_certified_dp_active()
        {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        let expected_run_id = self.run_id;
        let reconstruct = |profile: swarm_torch_core::dp::DpMechanismProfileV1| -> Result<
            swarm_torch_core::dp::RdpAccountantV1,
            RoundError,
        > {
            let head = read_committed_head_v1(run_dir)?;
            if head.run_id != expected_run_id {
                return Err(RoundError::RunIdMismatch {
                    expected: expected_run_id,
                    got: head.run_id,
                });
            }
            let bundle = RunArtifactBundle::open(run_dir)?;
            let (verified_head, manifest, _status, _resume) =
                bundle.verify_committed_head(trust_policy)?;
            if verified_head.run_id != expected_run_id {
                return Err(RoundError::RunIdMismatch {
                    expected: expected_run_id,
                    got: verified_head.run_id,
                });
            }
            reconstruct_dp_accountant_from_committed_head(&bundle, &manifest, profile, true)
                .map_err(|err| match err {
                    CryptoErrorOrIo::Crypto(c) => RoundError::PrivacyBudget(c),
                    CryptoErrorOrIo::Io(e) => RoundError::Io(e),
                })
        };
        if let Some(existing) = self.dp_accountant.as_ref() {
            if existing.profile() != &profile {
                return Err(RoundError::ResumeStateMismatch(
                    "configured DpMechanismProfileV1 disagrees with restored dp_accountant profile"
                        .to_string(),
                ));
            }
            let acc = reconstruct(profile)?;
            if acc.committed_rounds() < existing.committed_rounds() {
                return Err(RoundError::ResumeStateMismatch(
                    "reconstructed dp_accountant has fewer committed_rounds than active coordinator state"
                        .to_string(),
                ));
            }
            self.dp_accountant = Some(acc);
            return Ok(());
        }
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let acc = reconstruct(profile)?;
        self.dp_accountant = Some(acc);
        self.coordinator_generation = next_generation;
        Ok(())
    }

    /// Borrow the active stateful Rényi Differential Privacy accountant, if configured.
    pub const fn dp_accountant(&self) -> Option<&swarm_torch_core::dp::RdpAccountantV1> {
        self.dp_accountant.as_ref()
    }

    /// Enable bounded-staleness asynchronous (`FedAsync`) delta mixing with drift compensation
    /// over the historical parameter anchor window (`ADR-0023` §4.1, `W12-03`).
    pub fn enable_fedasync(
        &mut self,
        policy: swarm_torch_core::aggregation::FedAsyncStalenessDescriptorV1,
        hinge_threshold_rounds: u64,
        clip_norm: Option<f32>,
    ) -> Result<(), RoundError> {
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        policy.validate().map_err(RoundError::Aggregation)?;
        if let Some(tau) = clip_norm {
            if !tau.is_finite() || tau <= 0.0 {
                return Err(RoundError::Aggregation(CoreError::InvalidThreshold));
            }
        }
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let latest = self
            .current_round
            .checked_sub(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: self.current_round,
            })?;
        if !self.historical_anchors.contains_key(&latest) {
            self.historical_anchors
                .insert(latest, self.model.parameters().to_vec());
        }
        self.fedasync_policy = Some(policy);
        self.fedasync_hinge_threshold = hinge_threshold_rounds;
        self.fedasync_clip_norm = clip_norm;
        self.coordinator_generation = next_generation;
        Ok(())
    }

    /// Lookup retained server parameter vector for historical anchor round `round_id`, if still in window.
    pub fn historical_anchor_weights(&self, round_id: u64) -> Option<&[f32]> {
        self.historical_anchors.get(&round_id).map(|v| v.as_slice())
    }

    /// Legacy unverified `FedAsync` entrypoint — rejected fail-closed (`ST-01`).
    ///
    /// Use [`Self::prepare_verified_delivery`] -> [`ExpectedRoundContextV1::validate_fedasync_submission`]
    /// -> [`Self::commit_prepared_fedasync_submission`] -> [`Self::step_fedasync_verified_submission`]
    /// (or [`Self::step_fedasync_verified_delivery`]).
    #[deprecated(
        note = "unverified ingress fails closed; use step_fedasync_verified_delivery or the 3-stage pipeline"
    )]
    #[allow(deprecated)]
    pub fn step_fedasync_stale_submission(
        &mut self,
        _submission: PeerRoundSubmissionV1,
        _now_secs: u64,
        _subsampling_rate_q: f64,
        _session: &mut DataOpsSession,
        _ts_unix_nanos: u64,
    ) -> Result<
        (
            swarm_torch_core::aggregation::FedAsyncStaleMixOutcomeV1,
            RoundCommitSummaryV1,
        ),
        RoundError,
    > {
        Err(RoundError::UnverifiedSubmissionRejected)
    }

    /// Stage A -> B -> C convenience execution for a signed [`BundledGossipDeliveryV2`] targeting `FedAsync` (`ST-01`).
    pub fn step_fedasync_verified_delivery(
        &mut self,
        delivery_bytes: &[u8],
        max_delivery_bytes: usize,
        now_secs: u64,
        subsampling_rate_q: f64,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<
        (
            swarm_torch_core::aggregation::FedAsyncStaleMixOutcomeV1,
            RoundCommitSummaryV1,
        ),
        RoundError,
    > {
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        let prepared =
            self.prepare_verified_delivery(delivery_bytes, max_delivery_bytes, now_secs)?;
        let ctx = self.expected_round_context();
        let validated = ctx.validate_fedasync_submission(prepared)?;
        let verified = self.commit_prepared_fedasync_submission(validated)?;
        self.step_fedasync_verified_submission(verified, subsampling_rate_q, session, ts_unix_nanos)
    }

    /// Stage C (`FedAsync`): verify `coordinator_generation`, commit replay sequence atomically,
    /// and emit a sealed [`VerifiedFedAsyncSubmissionV1`] (`ST-01`).
    pub fn commit_prepared_fedasync_submission(
        &mut self,
        validated: ValidatedFedAsyncSubmissionV1,
    ) -> Result<VerifiedFedAsyncSubmissionV1, RoundError> {
        self.verify_origin_context(&validated.origin_context)?;
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if validated.coordinator_generation != self.coordinator_generation {
            return Err(RoundError::StaleCoordinatorGeneration {
                expected: self.coordinator_generation,
                got: validated.coordinator_generation,
            });
        }
        if self.sparse_round.is_some() {
            return Err(RoundError::InvalidWirePayload(
                "FedAsync submission is disallowed while a two-phase SharedSeedSparse round is active"
                    .to_string(),
            ));
        }
        if self.equivocated.contains(&validated.sender) {
            return Err(RoundError::EquivocationRejected {
                sender: validated.sender,
                round_id: self.current_round,
            });
        }
        self.replay
            .commit_prepared_admission(validated.replay_admission)
            .map_err(RoundError::ReplayRejected)?;
        Ok(VerifiedFedAsyncSubmissionV1 {
            origin_context: validated.origin_context,
            coordinator_generation: validated.coordinator_generation,
            base_round_id: validated.base_round_id,
            sender: validated.sender,
            values: validated.values,
        })
    }

    /// Execute one bounded-staleness asynchronous (`FedAsync`) step using a sealed
    /// [`VerifiedFedAsyncSubmissionV1`] token (`ADR-0023` §4.1-4.2, `W12-03`, `ST-01`).
    pub fn step_fedasync_verified_submission(
        &mut self,
        verified: VerifiedFedAsyncSubmissionV1,
        subsampling_rate_q: f64,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<
        (
            swarm_torch_core::aggregation::FedAsyncStaleMixOutcomeV1,
            RoundCommitSummaryV1,
        ),
        RoundError,
    > {
        self.verify_origin_context(&verified.origin_context)?;
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if verified.coordinator_generation != self.coordinator_generation {
            return Err(RoundError::StaleCoordinatorGeneration {
                expected: self.coordinator_generation,
                got: verified.coordinator_generation,
            });
        }
        if self.sparse_round.is_some()
            || !self.admitted.is_empty()
            || !self.lora_admitted_digests.is_empty()
        {
            return Err(RoundError::InvalidWirePayload(
                "FedAsync step is disallowed while dense, LoRA, or SharedSeedSparse round submissions are active"
                    .to_string(),
            ));
        }
        if self.equivocated.contains(&verified.sender) {
            return Err(RoundError::EquivocationRejected {
                sender: verified.sender,
                round_id: self.current_round,
            });
        }
        let policy = self
            .fedasync_policy
            .ok_or(RoundError::Aggregation(CoreError::InvalidThreshold))?;
        let latest_committed = self.current_round.saturating_sub(1);
        if verified.base_round_id > latest_committed {
            return Err(RoundError::FutureRoundRejected {
                submission_round: verified.base_round_id,
                current_round: latest_committed,
            });
        }
        let staleness = latest_committed - verified.base_round_id;
        let max_stale = policy.max_staleness_rounds.min(self.config.max_staleness);
        if staleness > max_stale {
            return Err(RoundError::StaleRoundRejected {
                submission_round: verified.base_round_id,
                current_round: latest_committed,
                max_staleness: max_stale,
            });
        }
        let w_base = self
            .historical_anchors
            .get(&verified.base_round_id)
            .ok_or(RoundError::StaleAnchorEvicted {
                base_round: verified.base_round_id,
                current_round: latest_committed,
            })?
            .clone();

        struct HingePolicy {
            inner: swarm_torch_core::aggregation::FedAsyncStalenessDescriptorV1,
            hinge: u64,
        }
        impl swarm_torch_core::aggregation::StalenessWeightingPolicy for HingePolicy {
            fn compute_mixing_alpha(
                &self,
                base_round_id: u64,
                current_round_id: u64,
            ) -> swarm_torch_core::Result<f32> {
                self.inner
                    .compute_hinge_mixing_alpha(base_round_id, current_round_id, self.hinge)
            }
        }

        let outcome = swarm_torch_core::aggregation::apply_fedasync_stale_delta_v1(
            &HingePolicy {
                inner: policy,
                hinge: self.fedasync_hinge_threshold,
            },
            verified.base_round_id,
            latest_committed,
            self.model.parameters(),
            &w_base,
            &verified.values,
            self.fedasync_clip_norm,
        )
        .map_err(RoundError::Aggregation)?;

        let mut candidate_model = self.model.clone();
        candidate_model
            .load_parameters(&outcome.updated_weights)
            .map_err(RoundError::Aggregation)?;

        let committed_round = self.current_round;
        let next_round = committed_round
            .checked_add(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: committed_round,
            })?;
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let next_historical_anchors = self.compute_next_historical_anchors(
            committed_round,
            candidate_model.parameters().to_vec(),
        );
        let mut frozen_raw_inputs = BTreeMap::new();
        frozen_raw_inputs.insert(verified.sender, verified.values);

        let checkpoint_asset_key = format!("checkpoint://round/{committed_round}");
        let node_key = format!("train/round_{committed_round}_fedasync");

        let equivocated_peers: Vec<PeerId> = self.equivocated.iter().copied().collect();
        let telemetry_equivocated_count = self.equivocated.len();
        let plan = StagedRoundCommit {
            committed_round,
            next_round,
            next_generation,
            candidate_model,
            optimizer_snapshot: None,
            next_cclip_center: self.cclip_center.clone(),
            next_historical_anchors,
            next_historical_digests_without_new: self.historical_digests.clone(),
            next_bucketing_report: self.last_bucketing_report.clone(),
            next_sparse_bandwidth_report: self.last_sparse_bandwidth_report,
            clear_sparse_round: false,
            checkpoint_asset_key,
            node_key,
            op_type: "fedasync_stale_step".to_string(),
            output_rows: Some(1),
            admitted_peers: vec![verified.sender],
            equivocated_peers,
            frozen_raw_inputs,
            weight_mismatch_warnings: Vec::new(),
            fitness_score: None,
            staged_transform_audits: Vec::new(),
            dp_subsampling_q_override: Some(subsampling_rate_q),
            dp_explicit_tau: self.fedasync_clip_norm,
            dp_verified_proof: None,
            dp_pre_debited_domain_auths: None,
            dp_authority_bound: false,
            clear_dp_sampled_cohort: false,
            emit_standard_telemetry: false,
            clear_round_admitted: true,
            ts_unix_nanos,
            telemetry_admitted_count: 1,
            telemetry_equivocated_count,
        };

        let (summary, _manifest_sha256) =
            self.commit_round_plan_v1(plan, session, || {}, |_, _| Ok(()))?;
        Ok((outcome, summary))
    }

    /// Legacy unverified LoRA cohort aggregation entrypoint — rejected fail-closed (`ST-01`).
    ///
    /// Use [`Self::prepare_verified_delivery`] -> [`ExpectedRoundContextV1::validate_lora_submission`]
    /// -> [`Self::commit_prepared_lora_submission`] -> [`Self::aggregate_lora_cohort_verified_round`].
    #[deprecated(
        note = "unverified LoRA ingress fails closed; use aggregate_lora_cohort_verified_round with VerifiedLoraSubmissionV1"
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_lora_cohort_round(
        &mut self,
        _submissions: &[(PeerId, swarm_torch_models::lora::LoraAdapterPairV1)],
        _mode: swarm_torch_models::lora::LoraAggregationModeV1,
        _b_factor_aggregator: &dyn swarm_torch_core::aggregation::RobustAggregator,
        _base_weights_to_merge: Option<&mut [f32]>,
        _subsampling_rate_q: f64,
        _session: &mut DataOpsSession,
        _ts_unix_nanos: u64,
    ) -> Result<swarm_torch_models::lora::LoraAggregationOutcomeV1, RoundError> {
        Err(RoundError::UnverifiedSubmissionRejected)
    }

    /// Stage C (LoRA cohort): verify `coordinator_generation`, commit replay sequence atomically,
    /// and emit a sealed [`VerifiedLoraSubmissionV1`] (`ST-01`).
    pub fn commit_prepared_lora_submission(
        &mut self,
        validated: ValidatedLoraSubmissionV1,
    ) -> Result<VerifiedLoraSubmissionV1, RoundError> {
        self.verify_origin_context(&validated.origin_context)?;
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if validated.coordinator_generation != self.coordinator_generation {
            return Err(RoundError::StaleCoordinatorGeneration {
                expected: self.coordinator_generation,
                got: validated.coordinator_generation,
            });
        }
        if self.sparse_round.is_some()
            || !self.admitted.is_empty()
            || self.fedasync_policy.is_some()
        {
            return Err(RoundError::InvalidWirePayload(
                "LoRA submission is disallowed while dense, FedAsync, or SharedSeedSparse mode is active"
                    .to_string(),
            ));
        }
        if self.equivocated.contains(&validated.sender) {
            return Err(RoundError::EquivocationRejected {
                sender: validated.sender,
                round_id: self.current_round,
            });
        }
        if let Some(existing_digest) = self.lora_admitted_digests.get(&validated.sender) {
            if existing_digest != &validated.canonical_payload_digest {
                self.replay
                    .commit_prepared_admission(validated.replay_admission)
                    .map_err(RoundError::ReplayRejected)?;
                self.lora_admitted_digests.remove(&validated.sender);
                self.equivocated.insert(validated.sender);
                return Err(RoundError::EquivocationRejected {
                    sender: validated.sender,
                    round_id: self.current_round,
                });
            }
        }
        self.replay
            .commit_prepared_admission(validated.replay_admission)
            .map_err(RoundError::ReplayRejected)?;
        self.lora_admitted_digests
            .entry(validated.sender)
            .or_insert(validated.canonical_payload_digest);
        Ok(VerifiedLoraSubmissionV1 {
            origin_context: validated.origin_context,
            coordinator_generation: validated.coordinator_generation,
            round_id: validated.round_id,
            sender: validated.sender,
            canonical_payload_digest: validated.canonical_payload_digest,
            pair: validated.pair,
        })
    }

    /// Coordinate a cohort of cryptographically verified [`VerifiedLoraSubmissionV1`] tokens under
    /// generation binding, authorized cohort gating, quorum checks, staged base-weight merge, and
    /// atomic transactional commit (`dp/ledger.ndjson` + CAS + `committed_head.json`, `ADR-0024` §4, `W12-01`, `ST-01`).
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_lora_cohort_verified_round(
        &mut self,
        submissions: &[VerifiedLoraSubmissionV1],
        mode: swarm_torch_models::lora::LoraAggregationModeV1,
        b_factor_aggregator: &dyn swarm_torch_core::aggregation::RobustAggregator,
        base_weights_to_merge: Option<&mut [f32]>,
        subsampling_rate_q: f64,
        session: &mut DataOpsSession,
        ts_unix_nanos: u64,
    ) -> Result<swarm_torch_models::lora::LoraAggregationOutcomeV1, RoundError> {
        if self.dp_authority_binding_mode == DpAuthorityBindingModeV1::PrivateAuthorityBound {
            return Err(RoundError::DpAuthorityRequired);
        }
        if self.is_certified_dp_active() {
            return Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy,
            ));
        }
        if self.sparse_round.is_some()
            || !self.admitted.is_empty()
            || self.fedasync_policy.is_some()
        {
            return Err(RoundError::InvalidWirePayload(
                "LoRA cohort aggregation is disallowed while dense, FedAsync, or SharedSeedSparse mode is active"
                    .to_string(),
            ));
        }
        let mut seen_peers: BTreeMap<PeerId, [u8; 32]> = BTreeMap::new();
        let mut pairs: Vec<(PeerId, LoraAdapterPairV1)> = Vec::with_capacity(submissions.len());
        for sub in submissions {
            self.verify_origin_context(&sub.origin_context)?;
            if sub.coordinator_generation != self.coordinator_generation {
                return Err(RoundError::StaleCoordinatorGeneration {
                    expected: self.coordinator_generation,
                    got: sub.coordinator_generation,
                });
            }
            if sub.round_id != self.current_round {
                return Err(RoundError::StaleRoundRejected {
                    submission_round: sub.round_id,
                    current_round: self.current_round,
                    max_staleness: 0,
                });
            }
            if !self.config.authorized_cohort.contains(&sub.sender) {
                return Err(RoundError::ReplayRejected(ReplayError::UnauthorizedPeer {
                    peer: sub.sender,
                }));
            }
            if self.equivocated.contains(&sub.sender) {
                return Err(RoundError::EquivocationRejected {
                    sender: sub.sender,
                    round_id: self.current_round,
                });
            }
            if let Some(&prev_digest) = seen_peers.get(&sub.sender) {
                if prev_digest == sub.canonical_payload_digest {
                    // Idempotent duplicate resend of the exact same verified LoRA submission (`M-04`).
                    continue;
                }
                return Err(RoundError::EquivocationRejected {
                    sender: sub.sender,
                    round_id: self.current_round,
                });
            }
            seen_peers.insert(sub.sender, sub.canonical_payload_digest);
            pairs.push((sub.sender, sub.pair.clone()));
        }
        if pairs.len() < self.config.min_quorum {
            return Err(RoundError::InsufficientQuorum {
                admitted: pairs.len(),
                min_quorum: self.config.min_quorum,
            });
        }

        let outcome =
            swarm_torch_models::lora::aggregate_lora_adapters_v1(&pairs, mode, b_factor_aggregator)
                .map_err(|_| RoundError::Aggregation(CoreError::InvalidGradient))?;

        // Prepare & validate the candidate base-weight merge in a staging copy BEFORE attempting
        // transactional commit (DP debit + CAS + `committed_head.json`).
        // Fail closed if `base_weights_to_merge` does not match `self.model.num_parameters()` so
        // merged LoRA weights can NEVER be silently dropped from the persisted CAS checkpoint (`H-05`).
        let staged_base_weights = match base_weights_to_merge.as_deref() {
            Some(base_w) => {
                if base_w.len() != self.model.num_parameters() {
                    return Err(RoundError::DimensionMismatch {
                        expected: self.model.num_parameters(),
                        got: base_w.len(),
                    });
                }
                if base_w.iter().any(|v| v.is_nan()) {
                    return Err(RoundError::Aggregation(CoreError::NanDetected));
                }
                if base_w.iter().any(|v| !v.is_finite()) {
                    return Err(RoundError::Aggregation(CoreError::InfDetected));
                }
                let mut staged = base_w.to_vec();
                match &outcome {
                    swarm_torch_models::lora::LoraAggregationOutcomeV1::FloraStacked { stacked } => {
                        stacked
                            .apply_exact_to_base_weights(&mut staged)
                            .map_err(|_| RoundError::Aggregation(CoreError::InvalidGradient))?;
                    }
                    swarm_torch_models::lora::LoraAggregationOutcomeV1::SingleFactorAggregated {
                        adapter,
                    }
                    | swarm_torch_models::lora::LoraAggregationOutcomeV1::BiasedFactorFedAvg {
                        adapter,
                        ..
                    } => {
                        adapter
                            .apply_to_base_weights(&mut staged)
                            .map_err(|_| RoundError::Aggregation(CoreError::InvalidGradient))?;
                    }
                }
                Some(staged)
            }
            None => None,
        };

        let committed_round = self.current_round;
        let next_round = committed_round
            .checked_add(1)
            .ok_or(RoundError::RoundIdOverflow {
                round_id: committed_round,
            })?;
        let next_generation = self.coordinator_generation.checked_add(1).ok_or(
            RoundError::CoordinatorGenerationOverflow {
                generation: self.coordinator_generation,
            },
        )?;
        let mut candidate_model = self.model.clone();
        if let Some(ref staged) = staged_base_weights {
            if staged.len() != candidate_model.num_parameters() {
                return Err(RoundError::DimensionMismatch {
                    expected: candidate_model.num_parameters(),
                    got: staged.len(),
                });
            }
            candidate_model
                .load_parameters(staged)
                .map_err(RoundError::Aggregation)?;
        }
        let next_historical_anchors = self.compute_next_historical_anchors(
            committed_round,
            candidate_model.parameters().to_vec(),
        );
        let admitted_peers: Vec<PeerId> = pairs.iter().map(|(peer, _)| *peer).collect();
        let equivocated_peers: Vec<PeerId> = self.equivocated.iter().copied().collect();
        let telemetry_admitted_count = admitted_peers.len();
        let telemetry_equivocated_count = equivocated_peers.len();
        let checkpoint_asset_key = format!("checkpoint://round/{committed_round}");
        let node_key = format!("train/round_{committed_round}_lora");

        let plan = StagedRoundCommit {
            committed_round,
            next_round,
            next_generation,
            candidate_model,
            optimizer_snapshot: None,
            next_cclip_center: self.cclip_center.clone(),
            next_historical_anchors,
            next_historical_digests_without_new: self.historical_digests.clone(),
            next_bucketing_report: self.last_bucketing_report.clone(),
            next_sparse_bandwidth_report: self.last_sparse_bandwidth_report,
            clear_sparse_round: false,
            checkpoint_asset_key,
            node_key,
            op_type: "lora_cohort_aggregate".to_string(),
            output_rows: Some(telemetry_admitted_count as u64),
            admitted_peers,
            equivocated_peers,
            frozen_raw_inputs: BTreeMap::new(),
            weight_mismatch_warnings: Vec::new(),
            fitness_score: None,
            staged_transform_audits: Vec::new(),
            dp_subsampling_q_override: Some(subsampling_rate_q),
            dp_explicit_tau: None,
            dp_verified_proof: None,
            dp_pre_debited_domain_auths: None,
            dp_authority_bound: false,
            clear_dp_sampled_cohort: false,
            emit_standard_telemetry: false,
            clear_round_admitted: true,
            ts_unix_nanos,
            telemetry_admitted_count,
            telemetry_equivocated_count,
        };

        let (_summary, _manifest_sha256) = self.commit_round_plan_v1(
            plan,
            session,
            move || {
                if let (Some(base_w), Some(staged)) = (base_weights_to_merge, staged_base_weights) {
                    base_w.copy_from_slice(&staged);
                }
            },
            |_, _| Ok(()),
        )?;

        Ok(outcome)
    }
}

/// Canonical DP profile & coordinator-configuration compatibility validator shared across all
/// `resume_exact_training_state*` branches (`C-04`, `F-04`).
fn validate_dp_resume_profile_and_config_v1(
    profile: swarm_torch_core::dp::DpMechanismProfileV1,
    maybe_q: Option<f64>,
    config: &RoundCoordinatorConfig,
    has_bucketing: bool,
    has_fedasync: bool,
) -> Result<Option<f64>, RoundError> {
    profile.validate().map_err(RoundError::PrivacyBudget)?;
    match profile.classification {
        swarm_torch_core::dp::PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly => {
            if maybe_q.is_some() {
                return Err(RoundError::ResumeStateMismatch(
                    "experimental dp_profile cannot specify dp_certified_subsampling_q"
                        .to_string(),
                ));
            }
            Ok(None)
        }
        swarm_torch_core::dp::PrivacyAccountingClassificationV1::VerifiedMechanismProtected => {
            let q = maybe_q.ok_or_else(|| {
                RoundError::ResumeStateMismatch(
                    "missing dp_certified_subsampling_q for VerifiedMechanismProtected dp_profile"
                        .to_string(),
                )
            })?;
            if profile.unit != swarm_torch_core::dp::DpUnitV1::ClientLevel {
                return Err(RoundError::ResumeStateMismatch(
                    "certified DpFedAvgV1 resume requires DpUnitV1::ClientLevel".to_string(),
                ));
            }
            let _ = swarm_torch_core::dp::compute_discrete_sigma_z_v1(profile.noise_multiplier)
                .map_err(RoundError::PrivacyBudget)?;
            if !swarm_torch_core::dp::verified_dp_adjacency_subsampling_supported_v1(
                profile.adjacency,
                q,
            ) || (q * (config.authorized_cohort.len() as f64)) < 1.0
            {
                return Err(RoundError::ResumeStateMismatch(
                    "invalid dp_certified_subsampling_q or unsupported ReplaceOne+subsampling"
                        .to_string(),
                ));
            }
            if !matches!(config.aggregation, RobustAggregation::FedAvg)
                || !matches!(config.weighting_policy, WeightingPolicyV1::EqualPeerVote)
                || config.max_staleness != 0
                || has_bucketing
                || has_fedasync
            {
                return Err(RoundError::ResumeStateMismatch(
                    "certified DpFedAvgV1 resume requires synchronous FedAvg, EqualPeerVote, and no bucketing or FedAsync"
                        .to_string(),
                ));
            }
            Ok(Some(q))
        }
    }
}

/// Compute the canonical SHA-256 hex digest of an optimizer's [`OptimizerStateSnapshotV1`] for
/// parent-optimizer identity binding across `SanitizedDurable` and `PublicationReady` recovery
/// (`Amendment D` §3, `[M3]`).
pub fn compute_optimizer_snapshot_digest_hex<M, O>(
    server_optimizer: Option<&O>,
) -> Result<Option<String>, RoundError>
where
    M: SwarmModel,
    O: SwarmOptimizer<Model = M>,
{
    match server_optimizer {
        Some(opt) => {
            let snap = opt
                .snapshot_state()
                .map_err(|e| RoundError::OptimizerStateError(format!("{e:?}")))?;
            let bytes = serde_json::to_vec(&snap).map_err(|e| {
                RoundError::OptimizerStateError(format!(
                    "failed to serialize optimizer snapshot for digest: {e}"
                ))
            })?;
            let digest =
                sha256_slices(&[b"swarmtorch.dp_authority.optimizer_snapshot.v1\0", &bytes]);
            Ok(Some(hex_lower_32(&digest)))
        }
        None => Ok(None),
    }
}

fn apply_update_transforms_for_round(
    round_id: u64,
    mut working_updates: Vec<GradientUpdate>,
    transforms: &[&dyn UpdateTransform],
) -> (Vec<GradientUpdate>, Vec<TransformAuditV0>) {
    let mut staged_transform_audits = Vec::with_capacity(transforms.len());
    for &transform in transforms {
        struct DynTransformRef<'a>(&'a dyn UpdateTransform);
        impl UpdateTransform for DynTransformRef<'_> {
            fn transform(&self, update: GradientUpdate) -> GradientUpdate {
                self.0.transform(update)
            }
            fn name(&self) -> &str {
                self.0.name()
            }
            fn is_core_trusted(&self) -> bool {
                self.0.is_core_trusted()
            }
        }
        let wrapper = DynTransformRef(transform);
        let (next_updates, mut audit): (Vec<GradientUpdate>, TransformAuditV0) =
            apply_update_transforms(working_updates, &wrapper);
        audit.round_id = round_id;
        staged_transform_audits.push(audit);
        working_updates = next_updates;
    }
    (working_updates, staged_transform_audits)
}

#[allow(clippy::type_complexity)]
fn stage_model_and_fitness_step<M, O, F>(
    model: &M,
    update_kind: UpdateKindV1,
    aggregated_vec: &[f32],
    server_optimizer: Option<&O>,
    fitness: Option<&F>,
) -> Result<(M, Option<O>, Option<OptimizerStateSnapshotV1>, Option<f32>), RoundError>
where
    M: SwarmModel + Clone,
    O: SwarmOptimizer<Model = M> + Clone,
    F: FitnessFunction<Model = M>,
{
    let mut candidate_model = model.clone();
    let mut staged_optimizer: Option<O> = None;
    match update_kind {
        UpdateKindV1::ModelDeltaV1 {
            server_learning_rate,
        } => {
            let lr_f64 = server_learning_rate as f64;
            let parent_params = model.parameters();
            if parent_params.len() != aggregated_vec.len() {
                return Err(RoundError::DimensionMismatch {
                    expected: parent_params.len(),
                    got: aggregated_vec.len(),
                });
            }
            let mut new_params = Vec::with_capacity(parent_params.len());
            for (&w_parent, &delta) in parent_params.iter().zip(aggregated_vec.iter()) {
                let updated = (w_parent as f64) + lr_f64 * (delta as f64);
                let updated_f32 = updated as f32;
                if !updated_f32.is_finite() {
                    return Err(RoundError::Aggregation(CoreError::InfDetected));
                }
                new_params.push(updated_f32);
            }
            candidate_model
                .load_parameters(&new_params)
                .map_err(RoundError::Aggregation)?;
        }
        UpdateKindV1::GradientV1 => {
            let opt = server_optimizer.ok_or_else(|| {
                RoundError::OptimizerStep(
                    "UpdateKindV1::GradientV1 requires a server SwarmOptimizer".to_string(),
                )
            })?;
            let mut candidate_opt = opt.clone();
            candidate_opt
                .step(&mut candidate_model, aggregated_vec)
                .map_err(|e| RoundError::OptimizerStep(format!("{e:?}")))?;
            if candidate_model.parameters().iter().any(|p| !p.is_finite()) {
                return Err(RoundError::Aggregation(CoreError::NanDetected));
            }
            staged_optimizer = Some(candidate_opt);
        }
    }

    let optimizer_snapshot = match (&staged_optimizer, server_optimizer) {
        (Some(cand), _) => cand
            .snapshot_state()
            .map_err(|e| RoundError::OptimizerStateError(format!("{e:?}")))?,
        (None, Some(opt)) => opt
            .snapshot_state()
            .map_err(|e| RoundError::OptimizerStateError(format!("{e:?}")))?,
        (None, None) => None,
    };

    let fitness_score = match fitness {
        Some(evaluator) => {
            let score = evaluator
                .evaluate(&candidate_model)
                .map_err(|e| RoundError::FitnessEvaluation(format!("{e:?}")))?;
            if !score.is_finite() {
                return Err(RoundError::FitnessEvaluation(
                    "fitness evaluation returned non-finite score".to_string(),
                ));
            }
            Some(score)
        }
        None => None,
    };

    Ok((
        candidate_model,
        staged_optimizer,
        optimizer_snapshot,
        fitness_score,
    ))
}

fn decode_prepared_payload_v2(
    inner: &InnerUpdateV2,
    originator: PeerId,
    wire_bytes: usize,
    max_elements: usize,
) -> Result<PreparedPayloadV2, RoundError> {
    let expected_run = RunId::from_bytes(inner.run_id);
    let expected_base = CheckpointContentDigestV1(inner.base_checkpoint_digest);
    match inner.compression_schema_version {
        COMPRESSION_SCHEMA_DENSE_F32_LE_V1 => {
            if (inner.num_elements as usize) > max_elements {
                return Err(RoundError::DimensionMismatch {
                    expected: max_elements,
                    got: inner.num_elements as usize,
                });
            }
            let expected_bytes = (inner.num_elements as usize)
                .checked_mul(4)
                .ok_or_else(|| {
                    RoundError::InvalidWirePayload("num_elements byte length overflow".to_string())
                })?;
            if inner.encoded_payload.len() != expected_bytes {
                return Err(RoundError::InvalidWirePayload(format!(
                    "dense payload length mismatch: expected {expected_bytes}, got {}",
                    inner.encoded_payload.len()
                )));
            }
            let mut values = Vec::with_capacity(inner.num_elements as usize);
            for (idx, chunk) in inner.encoded_payload.chunks_exact(4).enumerate() {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                let val = f32::from_le_bytes(arr);
                if !val.is_finite() {
                    return Err(RoundError::NonFiniteInput {
                        sender: originator,
                        coord_index: idx,
                    });
                }
                values.push(val);
            }
            let canonical_payload_digest = canonical_dense_submission_digest_v2(
                &inner.swarm_instance_id,
                expected_run,
                inner.round_id,
                &expected_base,
                &inner.context_policy_digest,
                originator,
                inner.payload_kind,
                &values,
            );
            Ok(PreparedPayloadV2::Dense {
                values,
                canonical_payload_digest,
            })
        }
        COMPRESSION_SCHEMA_COMPRESSED_GRADIENT_V1 => {
            // Stage-A OOM defense (`C-01`): enforce coordinator-owned `max_elements` strictly
            // BEFORE deserializing or decompressing untrusted `inner.encoded_payload`!
            if (inner.num_elements as usize) > max_elements {
                return Err(RoundError::DimensionMismatch {
                    expected: max_elements,
                    got: inner.num_elements as usize,
                });
            }
            let compressed: CompressedGradient = serde_json::from_slice(&inner.encoded_payload)
                .map_err(|e| {
                    RoundError::InvalidWirePayload(format!("invalid compressed gradient JSON: {e}"))
                })?;
            compressed
                .validate_shape_and_bounds(max_elements)
                .map_err(|e| {
                    RoundError::InvalidWirePayload(format!(
                        "compressed gradient bounds check failed: {e:?}"
                    ))
                })?;
            if compressed.num_elements != inner.num_elements as usize {
                return Err(RoundError::DimensionMismatch {
                    expected: inner.num_elements as usize,
                    got: compressed.num_elements,
                });
            }
            let values = compressed
                .decompress_with_limit(max_elements)
                .map_err(|e| {
                    RoundError::InvalidWirePayload(format!(
                        "compressed gradient decompression failed: {e:?}"
                    ))
                })?;
            if values.len() != inner.num_elements as usize {
                return Err(RoundError::DimensionMismatch {
                    expected: inner.num_elements as usize,
                    got: values.len(),
                });
            }
            for (idx, &val) in values.iter().enumerate() {
                if !val.is_finite() {
                    return Err(RoundError::NonFiniteInput {
                        sender: originator,
                        coord_index: idx,
                    });
                }
            }
            let canonical_payload_digest = canonical_dense_submission_digest_v2(
                &inner.swarm_instance_id,
                expected_run,
                inner.round_id,
                &expected_base,
                &inner.context_policy_digest,
                originator,
                inner.payload_kind,
                &values,
            );
            Ok(PreparedPayloadV2::Dense {
                values,
                canonical_payload_digest,
            })
        }
        COMPRESSION_SCHEMA_LORA_PAIR_V1 => {
            if (inner.num_elements as usize)
                > swarm_torch_core::compression::DEFAULT_MAX_COMPRESSION_ELEMENTS
            {
                return Err(RoundError::DimensionMismatch {
                    expected: swarm_torch_core::compression::DEFAULT_MAX_COMPRESSION_ELEMENTS,
                    got: inner.num_elements as usize,
                });
            }
            let decoded: LoraAdapterPairV1 = serde_json::from_slice(&inner.encoded_payload)
                .map_err(|e| {
                    RoundError::InvalidWirePayload(format!("invalid LoRA adapter JSON: {e}"))
                })?;
            let pair = LoraAdapterPairV1::try_new(
                decoded.descriptor,
                decoded.d_in,
                decoded.d_out,
                decoded.a_weights,
                decoded.b_weights,
            )
            .map_err(|e| {
                RoundError::InvalidWirePayload(format!("invalid LoRA adapter pair: {e:?}"))
            })?;
            let total_coords = pair.a_weights.len() + pair.b_weights.len();
            if total_coords != inner.num_elements as usize {
                return Err(RoundError::DimensionMismatch {
                    expected: inner.num_elements as usize,
                    got: total_coords,
                });
            }
            let canonical_payload_digest = canonical_lora_submission_digest_v2(
                &inner.swarm_instance_id,
                expected_run,
                inner.round_id,
                &expected_base,
                &inner.context_policy_digest,
                originator,
                &pair,
            );
            Ok(PreparedPayloadV2::Lora {
                pair,
                canonical_payload_digest,
            })
        }
        COMPRESSION_SCHEMA_SHARED_SEED_COMMITMENT_V1 => {
            if (inner.num_elements as usize) > max_elements {
                return Err(RoundError::DimensionMismatch {
                    expected: max_elements,
                    got: inner.num_elements as usize,
                });
            }
            if inner.payload_kind != PayloadKindV1::SharedSeedCommitmentV1 {
                return Err(RoundError::InvalidWirePayload(
                    "compression_schema_version=3 requires PayloadKindV1::SharedSeedCommitmentV1"
                        .to_string(),
                ));
            }
            let msg = SharedSeedCommitmentMessageV1::from_bytes_bounded(
                &inner.encoded_payload,
                inner.encoded_payload.len(),
            )
            .map_err(|e| {
                RoundError::InvalidWirePayload(format!("invalid sparse commitment payload: {e:?}"))
            })?;
            if msg.commitment.original_len != inner.num_elements {
                return Err(RoundError::DimensionMismatch {
                    expected: inner.num_elements as usize,
                    got: msg.commitment.original_len as usize,
                });
            }
            let canonical_payload_digest = canonical_sparse_commitment_digest_v2(
                &inner.swarm_instance_id,
                expected_run,
                inner.round_id,
                &expected_base,
                &inner.context_policy_digest,
                originator,
                &msg,
            );
            Ok(PreparedPayloadV2::SparseCommitment {
                msg,
                canonical_payload_digest,
                wire_bytes,
            })
        }
        COMPRESSION_SCHEMA_SHARED_SEED_OPENING_V1 => {
            if (inner.num_elements as usize) > max_elements {
                return Err(RoundError::DimensionMismatch {
                    expected: max_elements,
                    got: inner.num_elements as usize,
                });
            }
            if inner.payload_kind != PayloadKindV1::SharedSeedOpeningV1 {
                return Err(RoundError::InvalidWirePayload(
                    "compression_schema_version=4 requires PayloadKindV1::SharedSeedOpeningV1"
                        .to_string(),
                ));
            }
            let msg = SharedSeedOpeningMessageV1::from_bytes_bounded(
                &inner.encoded_payload,
                inner.encoded_payload.len(),
            )
            .map_err(|e| {
                RoundError::InvalidWirePayload(format!("invalid sparse opening payload: {e:?}"))
            })?;
            if msg.payload.original_len != inner.num_elements {
                return Err(RoundError::DimensionMismatch {
                    expected: inner.num_elements as usize,
                    got: msg.payload.original_len as usize,
                });
            }
            let canonical_payload_digest = canonical_sparse_opening_digest_v2(
                &inner.swarm_instance_id,
                expected_run,
                inner.round_id,
                &expected_base,
                &inner.context_policy_digest,
                originator,
                &msg,
            );
            Ok(PreparedPayloadV2::SparseOpening {
                msg,
                canonical_payload_digest,
                wire_bytes,
            })
        }
        other => Err(RoundError::InvalidWirePayload(format!(
            "unsupported compression_schema_version {other}"
        ))),
    }
}

fn aggregate_registry_certified_fedavg(
    admitted_peers: &[PeerId],
    updates: &[GradientUpdate],
    peer_weights: &BTreeMap<PeerId, u64>,
    max_weight_share: f64,
) -> Result<Vec<f32>, RoundError> {
    if updates.is_empty() || admitted_peers.len() != updates.len() {
        return Err(RoundError::Aggregation(CoreError::InsufficientUpdates));
    }
    let dim = updates[0].gradients.len();
    let mut raw_weights = Vec::with_capacity(admitted_peers.len());
    let mut raw_sum = 0.0f64;

    for peer in admitted_peers {
        let &w = peer_weights.get(peer).ok_or(RoundError::Config(
            RoundConfigError::MissingOrZeroCertifiedWeight(*peer),
        ))?;
        if w == 0 {
            return Err(RoundError::Config(
                RoundConfigError::MissingOrZeroCertifiedWeight(*peer),
            ));
        }
        let wf = w as f64;
        raw_weights.push(wf);
        raw_sum += wf;
    }

    if !raw_sum.is_finite() || raw_sum <= 0.0 {
        return Err(RoundError::Aggregation(CoreError::InvalidGradient));
    }

    let mut capped_weights = Vec::with_capacity(raw_weights.len());
    let mut capped_sum = 0.0f64;
    for wf in raw_weights {
        let share = (wf / raw_sum).min(max_weight_share);
        capped_weights.push(share);
        capped_sum += share;
    }

    if !capped_sum.is_finite() || capped_sum <= 0.0 {
        return Err(RoundError::Aggregation(CoreError::InvalidGradient));
    }

    let mut normalized_weights = Vec::with_capacity(capped_weights.len());
    for share in capped_weights {
        normalized_weights.push(share / capped_sum);
    }

    let mut acc = vec![0.0f64; dim];
    for (update, &alpha) in updates.iter().zip(normalized_weights.iter()) {
        if update.gradients.len() != dim {
            return Err(RoundError::Aggregation(CoreError::InvalidGradient));
        }
        for (slot, &val) in acc.iter_mut().zip(update.gradients.iter()) {
            if val.is_nan() {
                return Err(RoundError::Aggregation(CoreError::NanDetected));
            }
            if val.is_infinite() {
                return Err(RoundError::Aggregation(CoreError::InfDetected));
            }
            *slot += alpha * (val as f64);
        }
    }

    let mut out = Vec::with_capacity(dim);
    for val_f64 in acc {
        let val_f32 = val_f64 as f32;
        if !val_f32.is_finite() {
            return Err(RoundError::Aggregation(CoreError::InfDetected));
        }
        out.push(val_f32);
    }
    Ok(out)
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
    use swarm_torch_net::gossip::DEFAULT_MAX_GOSSIP_DELIVERY_BYTES;

    use crate::artifacts::{ArtifactWriteProfile, LockAcquisitionPolicy};
    use swarm_torch_models::optim::SgdOptimizer;
    use swarm_torch_models::simple::LinearModel;

    fn linear_model_2_1(params: &[f32]) -> LinearModel {
        let mut m = LinearModel::new(2, 1).unwrap();
        m.load_parameters(params).unwrap();
        m
    }

    fn linear_model_3_1(params: &[f32]) -> LinearModel {
        let mut m = LinearModel::new(3, 1).unwrap();
        m.load_parameters(params).unwrap();
        m
    }

    fn temp_dir(prefix: &str) -> PathBuf {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let mut dir = std::env::temp_dir();
        dir.push(format!("swarmtorch_coordinator_{prefix}_{pid}_{nanos}"));
        dir
    }

    struct TestPeer {
        auth: swarm_torch_core::crypto::MessageAuth,
        peer_id: PeerId,
    }

    impl TestPeer {
        fn new(seed: u8) -> Self {
            let kp = swarm_torch_core::crypto::KeyPair::from_seed([seed; 32]).unwrap();
            let peer_id = kp.peer_id();
            Self {
                auth: swarm_torch_core::crypto::MessageAuth::new(kp),
                peer_id,
            }
        }

        fn establish_session<M: SwarmModel + Clone>(
            &self,
            coord: &mut SwarmRoundCoordinator<M>,
            epoch: u64,
            nonce_seed: u8,
            now_secs: u32,
        ) -> [u8; 32] {
            let challenge = SessionHandshakeChallengeV2 {
                swarm_instance_id: coord.swarm_instance_id(),
                run_id: *coord.run_id().as_bytes(),
                policy_digest: coord.context_policy_digest(),
                receiver_peer: coord.coordinator_peer_id(),
                sender_peer: self.peer_id,
                requested_epoch: epoch,
                initial_sequence: 0,
                receiver_nonce: [nonce_seed; 32],
                issued_at_secs: now_secs,
            };
            let session_id = challenge.derive_session_id().unwrap();
            coord.register_session_challenge_v2(challenge).unwrap();
            let sig = self.auth.sign_session_handshake_v2(&challenge).unwrap();
            coord
                .complete_session_handshake_v2(self.auth.key_pair().public_key(), &sig, now_secs)
                .unwrap();
            session_id
        }

        #[allow(clippy::too_many_arguments)]
        fn build_dense_delivery<M: SwarmModel + Clone>(
            &self,
            coord: &SwarmRoundCoordinator<M>,
            session_id: [u8; 32],
            epoch: u64,
            seq: u64,
            ts_secs: u32,
            round_id: u64,
            base_digest: CheckpointContentDigestV1,
            payload_kind: PayloadKindV1,
            values: &[f32],
            reported_examples: u64,
        ) -> Vec<u8> {
            let mut raw = Vec::with_capacity(values.len() * 4);
            for &v in values {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let inner = InnerUpdateV2 {
                originator_public_key: *self.auth.key_pair().public_key(),
                swarm_instance_id: coord.swarm_instance_id(),
                run_id: *coord.run_id().as_bytes(),
                round_id,
                contribution_id: seq,
                base_checkpoint_digest: *base_digest.as_bytes(),
                context_policy_digest: coord.context_policy_digest(),
                payload_kind,
                compression_schema_version: COMPRESSION_SCHEMA_DENSE_F32_LE_V1,
                num_elements: values.len() as u32,
                reported_examples,
                encoded_payload: raw,
                originator_signature: Vec::new(),
            };
            BundledGossipDeliveryV2::new_signed(
                &self.auth,
                inner,
                coord.coordinator_peer_id(),
                session_id,
                epoch,
                seq,
                ts_secs,
            )
            .to_bytes()
            .unwrap()
        }

        #[allow(clippy::too_many_arguments)]
        fn build_lora_delivery<M: SwarmModel + Clone>(
            &self,
            coord: &SwarmRoundCoordinator<M>,
            session_id: [u8; 32],
            epoch: u64,
            seq: u64,
            ts_secs: u32,
            round_id: u64,
            base_digest: CheckpointContentDigestV1,
            pair: &LoraAdapterPairV1,
        ) -> Vec<u8> {
            let encoded_payload = encode_lora_update_payload_v2(pair).unwrap();
            let inner = InnerUpdateV2 {
                originator_public_key: *self.auth.key_pair().public_key(),
                swarm_instance_id: coord.swarm_instance_id(),
                run_id: *coord.run_id().as_bytes(),
                round_id,
                contribution_id: seq,
                base_checkpoint_digest: *base_digest.as_bytes(),
                context_policy_digest: coord.context_policy_digest(),
                payload_kind: PayloadKindV1::ModelDeltaV1,
                compression_schema_version: COMPRESSION_SCHEMA_LORA_PAIR_V1,
                num_elements: (pair.a_weights.len() + pair.b_weights.len()) as u32,
                reported_examples: 0,
                encoded_payload,
                originator_signature: Vec::new(),
            };
            BundledGossipDeliveryV2::new_signed(
                &self.auth,
                inner,
                coord.coordinator_peer_id(),
                session_id,
                epoch,
                seq,
                ts_secs,
            )
            .to_bytes()
            .unwrap()
        }
    }

    fn verify_lora_delivery<M: SwarmModel + Clone>(
        coord: &mut SwarmRoundCoordinator<M>,
        peer: &TestPeer,
        session_id: [u8; 32],
        epoch: u64,
        seq: u64,
        ts_secs: u32,
        pair: &LoraAdapterPairV1,
    ) -> Result<VerifiedLoraSubmissionV1, RoundError> {
        let round_id = coord.current_round();
        let base_digest = coord.parent_digest();
        let bytes = peer.build_lora_delivery(
            coord,
            session_id,
            epoch,
            seq,
            ts_secs,
            round_id,
            base_digest,
            pair,
        );
        let prepared = coord.prepare_verified_delivery(
            &bytes,
            DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
            ts_secs as u64,
        )?;
        let ctx = coord.expected_round_context();
        let validated = ctx.validate_lora_submission(prepared)?;
        coord.commit_prepared_lora_submission(validated)
    }

    fn peer(seed: u8) -> PeerId {
        let kp = swarm_torch_core::crypto::KeyPair::from_seed([seed; 32]).unwrap();
        PeerId::from_public_key(kp.public_key())
    }

    #[test]
    fn coordinator_rejects_future_round_without_underflow_and_enforces_staleness() {
        let base = temp_dir("future_and_stale");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x11; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(1);
        let p2 = TestPeer::new(2);
        let cohort: BTreeSet<PeerId> = [p1.peer_id, p2.peer_id].into_iter().collect();
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: cohort,
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let model = linear_model_2_1(&[1.0, 2.0, 0.5]);
        let mut coord =
            SwarmRoundCoordinator::initialize(run_id, config, model, &mut session, 1_000).unwrap();
        let s1 = p1.establish_session(&mut coord, 1, 0xA1, 100);

        // Submit future round u64::MAX -> must return FutureRoundRejected without underflow panic
        // and WITHOUT consuming replay sequence 1!
        let future_bytes = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            u64::MAX,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        let err = coord
            .submit_verified_delivery(&future_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap_err();
        assert!(matches!(
            err,
            RoundError::FutureRoundRejected {
                submission_round: u64::MAX,
                current_round: 1
            }
        ));
        assert_eq!(coord.admitted_count(), 0);

        // Submit stale round 0 when max_staleness == 0 -> StaleRoundRejected!
        let stale_bytes = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            0,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        let err = coord
            .submit_verified_delivery(&stale_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap_err();
        assert!(matches!(err, RoundError::StaleRoundRejected { .. }));

        // Sequence 1 was NOT consumed by Stage A/B failures, so valid round 1 with seq=1 succeeds!
        let valid_bytes = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        assert!(matches!(
            coord
                .submit_verified_delivery(&valid_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap(),
            SubmissionDecision::Admitted {
                admitted_count: 1,
                ..
            }
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn coordinator_handles_idempotent_duplicate_and_revokes_equivocating_peer() {
        let base = temp_dir("duplicate_and_equivocation");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x22; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(1);
        let p2 = TestPeer::new(2);
        let cohort: BTreeSet<PeerId> = [p1.peer_id, p2.peer_id].into_iter().collect();
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: cohort,
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let model = linear_model_2_1(&[1.0, 2.0, 0.5]);
        let mut coord =
            SwarmRoundCoordinator::initialize(run_id, config, model, &mut session, 1_000).unwrap();
        let s1 = p1.establish_session(&mut coord, 1, 0xB1, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xB2, 100);

        let sub1_seq1 = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.2, 0.4, 0.6],
            0,
        );
        assert_eq!(
            coord
                .submit_verified_delivery(&sub1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap(),
            SubmissionDecision::Admitted {
                admitted_count: 1,
                min_quorum: 2
            }
        );

        // Exact wire packet replay (seq = 1) must be rejected by ReplayProtection!
        let replay_err = coord
            .submit_verified_delivery(&sub1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap_err();
        assert!(matches!(
            replay_err,
            RoundError::ReplayRejected(ReplayError::Replay { seq: 1, .. })
        ));

        // Identical round content re-sent under fresh seq=2 -> DuplicateIdempotentAck (still 1 vote!).
        let sub1_seq2 = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            2,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.2, 0.4, 0.6],
            0,
        );
        assert_eq!(
            coord
                .submit_verified_delivery(&sub1_seq2, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap(),
            SubmissionDecision::DuplicateIdempotentAck
        );
        assert_eq!(coord.admitted_count(), 1);

        // Admit p2 so quorum (2) is reached.
        let sub2 = p2.build_dense_delivery(
            &coord,
            s2,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.4, 0.2, 0.0],
            0,
        );
        coord
            .submit_verified_delivery(&sub2, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        assert!(coord.has_quorum());

        // Now p1 equivocates by sending a different vector in round 1!
        let conflicting_sub1 = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            3,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[-9.0, -9.0, -9.0],
            0,
        );
        let err = coord
            .submit_verified_delivery(&conflicting_sub1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap_err();
        assert!(matches!(err, RoundError::EquivocationRejected { .. }));
        assert_eq!(
            coord.admitted_count(),
            1,
            "equivocating peer's earlier vote must be revoked"
        );
        assert!(!coord.has_quorum());

        // Attempting to finalize_round after equivocation broke quorum must fail closed!
        let fin_err = coord
            .finalize_round::<SgdOptimizer<LinearModel>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_000,
            )
            .unwrap_err();
        assert!(matches!(
            fin_err,
            RoundError::InsufficientQuorum {
                admitted: 1,
                min_quorum: 2
            }
        ));

        let _ = fs::remove_dir_all(&base);
    }

    struct DummyEvaluator;
    impl FitnessFunction for DummyEvaluator {
        type Model = LinearModel;
        type Error = core::convert::Infallible;
        fn evaluate(&self, model: &Self::Model) -> Result<f32, Self::Error> {
            Ok(model.parameters().iter().sum())
        }
    }

    struct MutatingClipTransform;
    impl UpdateTransform for MutatingClipTransform {
        fn transform(&self, mut update: GradientUpdate) -> GradientUpdate {
            for g in &mut update.gradients {
                *g = g.clamp(-0.5, 0.5);
            }
            update
        }
        fn name(&self) -> &str {
            "clip_0_5"
        }
        fn is_core_trusted(&self) -> bool {
            true
        }
    }

    #[test]
    fn coordinator_commits_cas_checkpoint_preserves_frozen_inputs_and_resumes() {
        let base = temp_dir("commit_and_resume");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x33; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(10);
        let p2 = TestPeer::new(20);
        let cohort: BTreeSet<PeerId> = [p1.peer_id, p2.peer_id].into_iter().collect();

        // Reject RegistryCertified paired with TrimmedMean
        let mut bad_weights = BTreeMap::new();
        bad_weights.insert(p1.peer_id, 100);
        bad_weights.insert(p2.peer_id, 300);
        let bad_cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::TrimmedMean { trim_ratio: 0.2 },
            weighting_policy: WeightingPolicyV1::RegistryCertified {
                peer_weights: bad_weights.clone(),
                max_weight_share: 0.8,
            },
            authorized_cohort: cohort.clone(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        assert_eq!(
            bad_cfg.validate().unwrap_err(),
            RoundConfigError::IncompatibleWeightingPolicy
        );

        // Valid RegistryCertified with FedAvg
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::RegistryCertified {
                peer_weights: bad_weights,
                max_weight_share: 0.75,
            },
            authorized_cohort: cohort,
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let model = linear_model_2_1(&[1.0, 2.0, 0.5]);
        let mut coord =
            SwarmRoundCoordinator::initialize(run_id, config.clone(), model, &mut session, 1_000)
                .unwrap();
        let s1 = p1.establish_session(&mut coord, 1, 0xC1, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xC2, 100);

        // p1 sends raw delta [2.0, 2.0, 2.0] with spoofed reported_examples = 999_999
        let sub1 = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[2.0, 2.0, 2.0],
            999_999,
        );
        coord
            .submit_verified_delivery(&sub1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();

        // p2 sends raw delta [0.2, 0.2, 0.2]
        let sub2 = p2.build_dense_delivery(
            &coord,
            s2,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.2, 0.2, 0.2],
            300,
        );
        coord
            .submit_verified_delivery(&sub2, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();

        let clip = MutatingClipTransform;
        let transforms: [&dyn UpdateTransform; 1] = [&clip];
        let summary = coord
            .finalize_round::<SgdOptimizer<LinearModel>, DummyEvaluator>(
                &transforms,
                None,
                Some(&DummyEvaluator),
                &mut session,
                2_000,
            )
            .unwrap();

        // Frozen raw input for p1 must still be [2.0, 2.0, 2.0] even though MutatingClipTransform clamped to 0.5!
        assert_eq!(summary.frozen_raw_inputs[&p1.peer_id], vec![2.0, 2.0, 2.0]);
        assert_eq!(summary.weight_mismatch_warnings.len(), 1);

        // Certified weights: p1=100 (0.25) * 0.5 + p2=300 (0.75) * 0.2 = 0.125 + 0.15 = 0.275
        let expected_w0 = 1.0f32 + 0.275f32;
        assert!((coord.model().parameters()[0] - expected_w0).abs() < 1e-6);

        // Commit and close session, then test resume from CAS!
        let run_dir = session.sink().bundle().run_dir().to_path_buf();
        let cloned_sink = std::sync::Arc::clone(session.sink());
        let receipt = session.commit_and_close(None).unwrap();
        assert!(receipt.sealed_generation >= 2);

        // Post-seal write on cloned_sink must fail closed with PermissionDenied!
        let late_err = cloned_sink
            .emit_event(&EventRecord {
                schema_version: 1,
                ts_unix_nanos: 3_000,
                trace_id: TraceId::from_bytes([1; 16]),
                span_id: None,
                name: "late_event".to_string(),
                attrs: AttrMap::new(),
            })
            .unwrap_err();
        assert_eq!(late_err.kind(), io::ErrorKind::PermissionDenied);

        // Resume session and coordinator from disk
        let (resumed_session, resume_state) = DataOpsSession::resume(
            &run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let resume_state = resume_state.expect("resume state must exist");
        assert_eq!(resume_state.round_id, 1);

        #[allow(deprecated)]
        let legacy_res = SwarmRoundCoordinator::from_resume_state(
            config.clone(),
            LinearModel::new(2, 1).unwrap(),
            &resume_state,
            &resumed_session,
        );
        assert!(legacy_res.is_err());

        let mut resumed_coord: SwarmRoundCoordinator<LinearModel> =
            SwarmRoundCoordinator::resume_exact_training_state::<SgdOptimizer<LinearModel, 16>>(
                config,
                LinearModel::new(2, 1).unwrap(),
                None,
                &resumed_session,
                &TrustPolicy::LegacyPermissive,
            )
            .unwrap();
        assert_eq!(resumed_coord.current_round(), 2);
        assert_eq!(
            resumed_coord.model().parameters(),
            coord.model().parameters()
        );

        // Post-resume deliveries using pre-crash session s1 MUST fail closed with RecoveryRequired!
        let stale_session_bytes = p1.build_dense_delivery(
            &resumed_coord,
            s1,
            1,
            2,
            110,
            2,
            resumed_coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        let rec_err = resumed_coord
            .submit_verified_delivery(&stale_session_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 110)
            .unwrap_err();
        assert!(matches!(
            rec_err,
            RoundError::ReplayRejected(ReplayError::RecoveryRequired { .. })
        ));

        // Establishing a fresh session handshake at epoch=2 after restart admits Round 2!
        let s1_r2 = p1.establish_session(&mut resumed_coord, 2, 0xD1, 110);
        let r2_bytes = p1.build_dense_delivery(
            &resumed_coord,
            s1_r2,
            2,
            1,
            110,
            2,
            resumed_coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        assert!(resumed_coord
            .submit_verified_delivery(&r2_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 110)
            .is_ok());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn coordinator_stateful_centered_clipping_and_s_bucketing_across_rounds() {
        use swarm_torch_core::aggregation::BucketRemainderPolicy;

        let base = temp_dir("cclip_bucketing");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x66; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let peers: Vec<TestPeer> = (1..=6u8).map(TestPeer::new).collect();
        let cohort: BTreeSet<PeerId> = peers.iter().map(|p| p.peer_id).collect();
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::CenteredClipping {
                tau: 0.5,
                max_iterations: 3,
            },
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: cohort,
            min_quorum: 6,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let model = linear_model_2_1(&[1.0, 2.0, 0.5]);
        let mut coord =
            SwarmRoundCoordinator::initialize(run_id, config, model, &mut session, 1_000).unwrap();
        coord
            .set_bucketing(Some(BucketingConfig {
                bucket_size: 2,
                byzantine_count: 1,
                round_seed: [0x99; 32],
                remainder_policy: BucketRemainderPolicy::StrictExactMultiple,
            }))
            .unwrap();
        assert!(coord.cclip_center().is_none());

        let sessions: Vec<[u8; 32]> = peers
            .iter()
            .enumerate()
            .map(|(i, p)| p.establish_session(&mut coord, 1, 0x30 + i as u8, 100))
            .collect();

        // Round 1: 5 honest peers submit [0.2, 0.2, 0.2], 1 Byzantine peer submits [100.0, 100.0, 100.0].
        for (i, p) in peers.iter().enumerate() {
            let vals = if i < 5 {
                vec![0.2, 0.2, 0.2]
            } else {
                vec![100.0, 100.0, 100.0]
            };
            let bytes = p.build_dense_delivery(
                &coord,
                sessions[i],
                1,
                1,
                100,
                1,
                coord.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &vals,
                0,
            );
            coord
                .submit_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }
        let _r1 = coord
            .finalize_round::<SgdOptimizer<LinearModel>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_000,
            )
            .unwrap();
        let center_r1 = coord
            .cclip_center()
            .expect("cclip_center must be recorded after round 1")
            .to_vec();
        assert_eq!(center_r1.len(), 3);
        let b_rep = coord
            .last_bucketing_report()
            .expect("bucketing report must be recorded");
        assert_eq!(b_rep.num_buckets, 3);
        assert_eq!(b_rep.effective_byzantine_bound, 1);

        // Round 2 clips around center_r1!
        for (i, p) in peers.iter().enumerate() {
            let vals = if i < 5 {
                vec![0.22, 0.22, 0.22]
            } else {
                vec![-500.0, -500.0, -500.0]
            };
            let bytes = p.build_dense_delivery(
                &coord,
                sessions[i],
                1,
                2,
                110,
                2,
                coord.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &vals,
                0,
            );
            coord
                .submit_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 110)
                .unwrap();
        }
        let _r2 = coord
            .finalize_round::<SgdOptimizer<LinearModel>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                3_000,
            )
            .unwrap();
        let center_r2 = coord.cclip_center().unwrap();
        assert!((center_r2[0] - 0.22).abs() < 0.35);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn fedasync_anchor_window_drift_compensation_byzantine_clipping_and_eviction() {
        let base = temp_dir("fedasync_drift");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x77; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(1);
        let p2 = TestPeer::new(2);
        let cohort: BTreeSet<PeerId> = [p1.peer_id, p2.peer_id].into_iter().collect();
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: cohort,
            min_quorum: 2,
            max_staleness: 1,
            max_clock_skew_secs: 120,
        };

        // Round 0 genesis parameters = [1.0, 2.0, 0.5]
        let model = linear_model_2_1(&[1.0, 2.0, 0.5]);
        let mut coord =
            SwarmRoundCoordinator::initialize(run_id, config, model, &mut session, 1_000).unwrap();
        let digest_r0 = coord.parent_digest();
        coord
            .enable_fedasync(
                swarm_torch_core::aggregation::FedAsyncStalenessDescriptorV1 {
                    base_alpha: 0.5,
                    max_staleness_rounds: 1,
                    polynomial_decay_exponent: 1.0,
                },
                0,
                Some(1.0),
            )
            .unwrap();
        let s1 = p1.establish_session(&mut coord, 1, 0xE1, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xE2, 100);

        // Advance synchronous round 1: move weights to [2.0, 3.0, 1.5]
        for (p, s) in [(&p1, s1), (&p2, s2)] {
            let bytes = p.build_dense_delivery(
                &coord,
                s,
                1,
                1,
                100,
                1,
                digest_r0,
                PayloadKindV1::ModelDeltaV1,
                &[1.0, 1.0, 1.0],
                0,
            );
            coord
                .submit_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }
        let _r1 = coord
            .finalize_round::<SgdOptimizer<LinearModel>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_000,
            )
            .unwrap();

        // Now latest committed round is 1 (w_current = [2.0, 3.0, 1.5]). Round 0 anchor is still in window (max_staleness = 1).
        // Byzantine peer 2 submits stale update anchored at round 0 with giant norm [1000.0, 0.0, 0.0].
        // Pre-drift norm clipping MUST bound stale_delta to norm <= 1.0 BEFORE adding server drift (w_0 - w_1)!
        let stale_p2 = p2.build_dense_delivery(
            &coord,
            s2,
            1,
            2,
            105,
            0,
            digest_r0,
            PayloadKindV1::ModelDeltaV1,
            &[1000.0, 0.0, 0.0],
            0,
        );
        let (outcome, _sum2) = coord
            .step_fedasync_verified_delivery(
                &stale_p2,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                105,
                0.5,
                &mut session,
                3_000,
            )
            .unwrap();
        assert!(outcome.was_clipped);
        assert!((outcome.clipped_delta_l2_norm - 1.0).abs() < 1e-4);
        assert_eq!(outcome.staleness_rounds, 1);

        // After advancing one more step, round 0 anchor was evicted (latest_committed = 2, cutoff = 1).
        // Attempting to reuse round 0 fails in Stage B WITHOUT consuming p1's replay sequence 2!
        assert!(coord.historical_anchor_weights(0).is_none());
        let stale_p1 = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            2,
            106,
            0,
            digest_r0,
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        let stale_err = coord
            .step_fedasync_verified_delivery(
                &stale_p1,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                106,
                0.5,
                &mut session,
                4_000,
            )
            .unwrap_err();
        assert!(matches!(stale_err, RoundError::StaleRoundRejected { .. }));

        // Prove p1's sequence 2 was NOT consumed by the rejected stale FedAsync delivery:
        let current_p1 = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            2,
            106,
            3,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        assert!(coord
            .submit_verified_delivery(&current_p1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 106)
            .is_ok());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn dp_pre_release_ledger_debit_is_non_refundable_and_idempotent_across_crash_recovery() {
        use swarm_torch_core::crypto::CryptoError;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };

        let base = temp_dir("dp_ledger_recovery");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x88; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir = session.sink().bundle().run_dir().to_path_buf();

        let p1 = peer(1);
        let p2 = peer(2);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::CenteredClipping {
                tau: 1.0,
                max_iterations: 2,
            },
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1, p2].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };

        let dp_profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 5.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
        };

        let model = linear_model_2_1(&[1.0, 2.0, 0.5]);
        let mut coord =
            SwarmRoundCoordinator::initialize(run_id, config.clone(), model, &mut session, 1_000)
                .unwrap();
        coord.configure_dp_accountant(&run_dir, dp_profile).unwrap();

        // Simulate crash AFTER durable pre-release debit for round 1, BEFORE checkpoint publish:
        let receipt_hex =
            crate::artifacts::derive_dp_receipt_id(run_id, 1, &coord.parent_digest().to_hex(), 0);
        let mut crashed_acc = *coord.dp_accountant().unwrap();
        let (newly_appended, crashed_entry) = session
            .sink()
            .pre_release_debit_dp_accountant(
                run_id,
                1,
                &coord.parent_digest().to_hex(),
                &mut crashed_acc,
                1.0,
                1.0,
                1_500,
            )
            .unwrap();
        assert!(newly_appended);
        assert_eq!(crashed_entry.receipt_id, receipt_hex);

        // Idempotent retry of identical receipt_id does NOT double-debit!
        let replayed = session
            .sink()
            .with_write_cap(|_, cap| {
                crate::artifacts::append_dp_release_record_v2_durable(cap, &run_dir, &crashed_entry)
            })
            .unwrap();
        assert!(!replayed);
        assert_eq!(
            crate::artifacts::read_dp_ledger_entries(&run_dir)
                .unwrap()
                .len(),
            1
        );

        // Recover coordinator from disk: unprotected resume MUST fail closed (`C-04`) when
        // `dp/ledger.ndjson` exists on disk while Round-0 genesis has `dp_profile=None`, and
        // explicit `resume_exact_training_state_with_dp_profile` preserves the spent debit!
        let _resume_state = crate::artifacts::read_verified_round_resume_state(&run_dir)
            .unwrap()
            .unwrap();
        assert!(matches!(
            SwarmRoundCoordinator::<LinearModel>::resume_exact_training_state::<
                SgdOptimizer<LinearModel, 16>,
            >(
                config.clone(),
                linear_model_2_1(&[0.0, 0.0, 0.0]),
                None,
                &session,
                &TrustPolicy::LegacyPermissive,
            ),
            Err(RoundError::ResumeStateMismatch(_))
        ));
        let mut recovered =
            SwarmRoundCoordinator::<LinearModel>::resume_exact_training_state_with_dp_profile::<
                SgdOptimizer<LinearModel, 16>,
            >(
                config,
                linear_model_2_1(&[0.0, 0.0, 0.0]),
                None,
                &session,
                &TrustPolicy::LegacyPermissive,
                Some((dp_profile, None)),
            )
            .unwrap();
        assert_eq!(recovered.dp_accountant().unwrap().committed_rounds(), 1);

        // Further spending eventually hits PrivacyBudgetExhausted BEFORE any checkpoint writes
        for r in 2..=20 {
            let committed_before = recovered.dp_accountant().unwrap().committed_rounds();
            if let Err(RoundError::PrivacyBudget(CryptoError::PrivacyBudgetExhausted)) = recovered
                .pre_release_dp_debit_if_enabled(&mut session, r, 2_000 + r, None, Some(1.0), None)
            {
                assert_eq!(
                    recovered.dp_accountant().unwrap().committed_rounds(),
                    committed_before
                );
                let _ = fs::remove_dir_all(&base);
                return;
            }
        }
        panic!("expected PrivacyBudgetExhausted within budget ceiling");
    }

    #[test]
    fn lora_and_flora_cohort_aggregation_enforces_auth_quorum_and_dp_budget() {
        use swarm_torch_core::aggregation::FedAvg;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::lora::{
            LoraAdapterPairV1, LoraAggregationModeV1, LoraAggregationOutcomeV1,
        };
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let base = temp_dir("lora_coord");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x99; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir = session.sink().bundle().run_dir().to_path_buf();

        let p1 = TestPeer::new(1);
        let p2 = TestPeer::new(2);
        let p_intruder = TestPeer::new(9);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config,
            linear_model_3_1(&[0.0, 1.0, 1.0, 0.0]),
            &mut session,
            1_000,
        )
        .unwrap();
        coord
            .configure_dp_accountant(
                &run_dir,
                DpMechanismProfileV1 {
                    unit: DpUnitV1::ClientLevel,
                    adjacency: DpAdjacencyV1::AddRemoveOne,
                    clipping_radius_tau: 1.0,
                    noise_multiplier: 2.0,
                    target_delta: 1e-5,
                    max_epsilon: 10.0,
                    conversion_formula: DpConversionFormulaV1::Balle2020Tight,
                    classification:
                        PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
                },
            )
            .unwrap();
        let s1 = p1.establish_session(&mut coord, 1, 0xF1, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xF2, 100);

        let pair1 = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![1.0, 0.0],
            vec![2.0, 0.0],
        )
        .unwrap();
        let pair2 = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 2,
                alpha: 2.0,
            },
            2,
            2,
            vec![0.0, 1.0, 1.0, 1.0],
            vec![0.0, 1.0, 1.0, 0.0],
        )
        .unwrap();

        // Intruder peer fails Stage A replay/allowlist check BEFORE DP debit or Stage C!
        let intruder_err =
            verify_lora_delivery(&mut coord, &p_intruder, [0x99; 32], 1, 1, 100, &pair2);
        assert!(matches!(
            intruder_err,
            Err(RoundError::ReplayRejected(
                ReplayError::UnauthorizedPeer { .. }
            ))
        ));
        assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 0);

        // Authorized heterogeneous-rank FLoRA aggregation merges exact base weight into RAM & CAS!
        let v1 = verify_lora_delivery(&mut coord, &p1, s1, 1, 1, 100, &pair1).unwrap();
        let v2 = verify_lora_delivery(&mut coord, &p2, s2, 1, 1, 100, &pair2).unwrap();
        let mut base_w = vec![0.0f32; 4];
        let outcome = coord
            .aggregate_lora_cohort_verified_round(
                &[v1, v2],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 16,
                },
                &FedAvg,
                Some(&mut base_w),
                1.0,
                &mut session,
                2_100,
            )
            .unwrap();
        assert!(matches!(
            outcome,
            LoraAggregationOutcomeV1::FloraStacked { .. }
        ));
        assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 1);
        assert!(base_w.iter().any(|&v| v != 0.0));
        assert_eq!(
            coord.model().parameters(),
            base_w.as_slice(),
            "H-05: merged LoRA weights must persist into coordinator model & CAS bit-for-bit"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn certified_dp_fails_closed_and_lora_preserves_state_on_invalid_merge_or_dp_exhaustion() {
        use swarm_torch_core::aggregation::FedAvg;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::lora::{LoraAdapterPairV1, LoraAggregationModeV1};
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let base = temp_dir("st02_lora_atomicity");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x9a; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir = session.sink().bundle().run_dir().to_path_buf();

        let p1 = TestPeer::new(1);
        let p2 = TestPeer::new(2);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config,
            linear_model_3_1(&[0.0, 1.0, 1.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap();
        assert!(!coord.supports_certified_differential_privacy());

        // Certified DP mode MUST fail closed in v0.2 before configuring any accountant.
        let certified_profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 5.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
        };
        assert!(matches!(
            coord.configure_dp_accountant(&run_dir, certified_profile),
            Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
            ))
        ));
        assert!(coord.dp_accountant().is_none());

        // Configure experimental hypothetical accountant with tight max_epsilon that allows 1 round but rejects round 2.
        coord
            .configure_dp_accountant(
                &run_dir,
                DpMechanismProfileV1 {
                    unit: DpUnitV1::ClientLevel,
                    adjacency: DpAdjacencyV1::AddRemoveOne,
                    clipping_radius_tau: 1.0,
                    noise_multiplier: 1.5,
                    target_delta: 1e-5,
                    max_epsilon: 3.0,
                    conversion_formula: DpConversionFormulaV1::Balle2020Tight,
                    classification:
                        PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
                },
            )
            .unwrap();
        assert!(!coord
            .dp_accountant()
            .unwrap()
            .guarantees_differential_privacy());
        let s1 = p1.establish_session(&mut coord, 1, 0xA1, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xA2, 100);

        let pair1 = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![1.0, 0.0],
            vec![2.0, 0.0],
        )
        .unwrap();
        let pair2 = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![0.0, 1.0],
            vec![0.0, 2.0],
        )
        .unwrap();

        // 1. Mismatched `base_weights_to_merge` length MUST fail BEFORE pre_release_dp_debit_if_enabled!
        let v1_step1 = verify_lora_delivery(&mut coord, &p1, s1, 1, 1, 100, &pair1).unwrap();
        let v2_step1 = verify_lora_delivery(&mut coord, &p2, s2, 1, 1, 100, &pair2).unwrap();
        let mut wrong_len_base = vec![1.25f32; 3];
        let wrong_len_err = coord.aggregate_lora_cohort_verified_round(
            &[v1_step1, v2_step1],
            LoraAggregationModeV1::FloraStackingV1 {
                max_stacked_rank: 8,
            },
            &FedAvg,
            Some(&mut wrong_len_base),
            1.0,
            &mut session,
            2_000,
        );
        assert!(wrong_len_err.is_err());
        assert_eq!(wrong_len_base, vec![1.25f32; 3]);
        assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 0);
        assert!(crate::artifacts::read_dp_ledger_entries(&run_dir)
            .unwrap()
            .is_empty());

        // 2. First valid LoRA round consumes budget cleanly (committed_rounds = 1).
        let v1_step2 = verify_lora_delivery(&mut coord, &p1, s1, 1, 2, 100, &pair1).unwrap();
        let v2_step2 = verify_lora_delivery(&mut coord, &p2, s2, 1, 2, 100, &pair2).unwrap();
        let mut base_w = vec![0.5f32; 4];
        coord
            .aggregate_lora_cohort_verified_round(
                &[v1_step2, v2_step2],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 8,
                },
                &FedAvg,
                Some(&mut base_w),
                1.0,
                &mut session,
                2_100,
            )
            .unwrap();
        assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 1);
        let after_first = base_w.clone();

        // 3. Budget exhaustion on subsequent LoRA round MUST fail WITHOUT mutating `base_w`!
        let mut hit_budget_err = false;
        for step in 0..8u64 {
            let seq = 3 + step;
            let _ = coord.current_round();
            let v1 = verify_lora_delivery(&mut coord, &p1, s1, 1, seq, 100, &pair1).unwrap();
            let v2 = verify_lora_delivery(&mut coord, &p2, s2, 1, seq, 100, &pair2).unwrap();
            let mut candidate_w = after_first.clone();
            match coord.aggregate_lora_cohort_verified_round(
                &[v1, v2],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 8,
                },
                &FedAvg,
                Some(&mut candidate_w),
                1.0,
                &mut session,
                2_200 + step,
            ) {
                Ok(_) => {}
                Err(RoundError::PrivacyBudget(_)) => {
                    assert_eq!(
                        candidate_w, after_first,
                        "DP budget failure must leave base_weights_to_merge untouched"
                    );
                    hit_budget_err = true;
                    break;
                }
                Err(other) => panic!("unexpected error on exhaustion step: {other}"),
            }
        }
        assert!(hit_budget_err, "expected PrivacyBudget exhaustion error");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn stage_ab_failures_leave_replay_coordinator_and_model_untouched() {
        let base = temp_dir("st01_zero_mutation");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x44; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(11);
        let p2 = TestPeer::new(12);
        let intruder = TestPeer::new(99);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap();

        // 0. Delivery BEFORE handshake MUST fail with RecoveryRequired without consuming state.
        let pre_hs_delivery = p1.build_dense_delivery(
            &coord,
            [0x11; 32],
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        assert!(matches!(
            coord.submit_verified_delivery(
                &pre_hs_delivery,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100
            ),
            Err(RoundError::ReplayRejected(
                ReplayError::RecoveryRequired { .. }
            ))
        ));
        assert_eq!(coord.replay_cache_size(), 0);

        let s1 = p1.establish_session(&mut coord, 1, 0x55, 100);
        assert_eq!(coord.replay_cache_size(), 1);
        let gen_before = coord.coordinator_generation();

        // 1. Corrupt signature in Stage A -> AuthenticationFailed, ZERO state change
        let valid_struct = BundledGossipDeliveryV2::new_signed(
            &p1.auth,
            InnerUpdateV2 {
                originator_public_key: *p1.auth.key_pair().public_key(),
                swarm_instance_id: coord.swarm_instance_id(),
                run_id: *run_id.as_bytes(),
                round_id: 1,
                contribution_id: 1,
                base_checkpoint_digest: *coord.parent_digest().as_bytes(),
                context_policy_digest: coord.context_policy_digest(),
                payload_kind: PayloadKindV1::ModelDeltaV1,
                compression_schema_version: COMPRESSION_SCHEMA_DENSE_F32_LE_V1,
                num_elements: 3,
                reported_examples: 0,
                encoded_payload: encode_dense_update_payload_v2(&[0.5, 0.5, 0.5]).unwrap(),
                originator_signature: Vec::new(),
            },
            coord.coordinator_peer_id(),
            s1,
            1,
            1,
            100,
        );
        let mut bad_sig = valid_struct.clone();
        bad_sig.inner.originator_signature[0] ^= 0xFF;
        let bad_sig_bytes = bad_sig.to_bytes().unwrap();
        assert!(matches!(
            coord.submit_verified_delivery(&bad_sig_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100),
            Err(RoundError::AuthenticationFailed(_))
        ));

        // 2. Wrong context_policy_digest (valid signature by p1, seq=1) -> fails Stage B WITHOUT consuming seq=1!
        let mut wrong_policy_inner = valid_struct.inner.clone();
        wrong_policy_inner.context_policy_digest[0] ^= 0xAA;
        let wrong_policy_bytes = BundledGossipDeliveryV2::new_signed(
            &p1.auth,
            wrong_policy_inner,
            coord.coordinator_peer_id(),
            s1,
            1,
            1,
            100,
        )
        .to_bytes()
        .unwrap();
        assert!(matches!(
            coord.submit_verified_delivery(
                &wrong_policy_bytes,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100
            ),
            Err(RoundError::ContextPolicyDigestMismatch { .. })
        ));

        // 3. Wrong base_checkpoint_digest -> BaseCheckpointMismatch, seq=1 still unused!
        let wrong_base_bytes = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            CheckpointContentDigestV1([0x99; 32]),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        assert!(matches!(
            coord.submit_verified_delivery(
                &wrong_base_bytes,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100
            ),
            Err(RoundError::BaseCheckpointMismatch { .. })
        ));

        // 4. Wrong parameter dimension -> DimensionMismatch, seq=1 still unused!
        let wrong_dim_bytes = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1],
            0,
        );
        assert!(matches!(
            coord.submit_verified_delivery(
                &wrong_dim_bytes,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100
            ),
            Err(RoundError::DimensionMismatch {
                expected: 3,
                got: 2
            })
        ));

        // 5. Non-finite payload -> NonFiniteInput in Stage A, seq=1 still unused!
        let nan_bytes = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, f32::NAN, 0.1],
            0,
        );
        assert!(matches!(
            coord.submit_verified_delivery(&nan_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100),
            Err(RoundError::NonFiniteInput { coord_index: 1, .. })
        ));

        // 6. Unauthorized intruder -> UnauthorizedPeer, zero mutation
        let intruder_bytes = intruder.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        assert!(matches!(
            coord.submit_verified_delivery(&intruder_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100),
            Err(RoundError::ReplayRejected(
                ReplayError::UnauthorizedPeer { .. }
            ))
        ));

        assert_eq!(coord.admitted_count(), 0);
        assert_eq!(coord.equivocated_count(), 0);
        assert_eq!(coord.replay_cache_size(), 1);
        assert_eq!(coord.coordinator_generation(), gen_before);

        // Proof that seq=1 was NOT burned by any of errors 1..6: valid p1 submission with seq=1 succeeds!
        let valid_bytes = valid_struct.to_bytes().unwrap();
        assert!(coord
            .submit_verified_delivery(&valid_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .is_ok());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    #[allow(deprecated)]
    fn stale_verified_submission_and_deprecated_entrypoints_fail_closed() {
        use swarm_torch_core::aggregation::FedAvg;
        use swarm_torch_models::lora::{LoraAdapterPairV1, LoraAggregationModeV1};
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let base = temp_dir("st01_stale_gen_and_legacy");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x55; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(21);
        let p2 = TestPeer::new(22);
        let p3 = TestPeer::new(23);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id, p3.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap();

        // All 3 deprecated unverified entrypoints fail closed with UnverifiedSubmissionRejected
        let legacy_sub = PeerRoundSubmissionV1 {
            run_id,
            round_id: 1,
            base_checkpoint_digest: coord.parent_digest(),
            sender: p1.peer_id,
            sequence: 1,
            timestamp_secs: 100,
            update_kind: UpdateKindV1::default(),
            values: vec![0.1, 0.1, 0.1],
            reported_examples: None,
        };
        assert!(matches!(
            coord.submit_peer_update(legacy_sub.clone(), 100),
            Err(RoundError::UnverifiedSubmissionRejected)
        ));
        assert!(matches!(
            coord.step_fedasync_stale_submission(legacy_sub, 100, 1.0, &mut session, 1_100),
            Err(RoundError::UnverifiedSubmissionRejected)
        ));
        let dummy_pair = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q".to_string(),
                tensor_a_name: "a".to_string(),
                tensor_b_name: "b".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            1,
            1,
            vec![1.0],
            vec![1.0],
        )
        .unwrap();
        assert!(matches!(
            coord.aggregate_lora_cohort_round(
                &[(p1.peer_id, dummy_pair.clone()), (p2.peer_id, dummy_pair)],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 4
                },
                &FedAvg,
                None,
                1.0,
                &mut session,
                1_200,
            ),
            Err(RoundError::UnverifiedSubmissionRejected)
        ));
        assert_eq!(coord.admitted_count(), 0);

        // Mint a VerifiedRoundSubmissionV1 for p3 at coordinator_generation=0, then finalize round 1 via p1 + p2.
        let s1 = p1.establish_session(&mut coord, 1, 0x01, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0x02, 100);
        let s3 = p3.establish_session(&mut coord, 1, 0x03, 100);

        let b3 = p3.build_dense_delivery(
            &coord,
            s3,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.5, 0.5, 0.5],
            0,
        );
        let prep3 = coord
            .prepare_verified_delivery(&b3, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let val3 = coord
            .expected_round_context()
            .validate_sync_submission(prep3)
            .unwrap();
        let verified_p3_gen0 = coord.commit_prepared_submission(val3).unwrap();

        for (p, s) in [(&p1, s1), (&p2, s2)] {
            let bytes = p.build_dense_delivery(
                &coord,
                s,
                1,
                1,
                100,
                1,
                coord.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.1, 0.1, 0.1],
                0,
            );
            coord
                .submit_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }
        let _ = coord
            .finalize_round::<SgdOptimizer<LinearModel>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_000,
            )
            .unwrap();
        assert_eq!(coord.coordinator_generation(), 1);

        // Presenting the old VerifiedRoundSubmissionV1 (generation 0) to generation 1 MUST fail!
        let stale_gen_err = coord.submit_verified_update(verified_p3_gen0).unwrap_err();
        assert!(matches!(
            stale_gen_err,
            RoundError::StaleCoordinatorGeneration {
                expected: 1,
                got: 0
            }
        ));
        assert_eq!(coord.admitted_count(), 0);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resumed_coordinator_enforces_fresh_v2_handshake_and_timestamp_floor() {
        let base = temp_dir("st03_timestamp_floor");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x67; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(31);
        let p2 = TestPeer::new(32);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let t_r1_secs = 1_700_000_010u64;
        let t_r1_nanos = t_r1_secs * 1_000_000_000;
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            t_r1_nanos - 1_000_000_000,
        )
        .unwrap();

        let s1 = p1.establish_session(&mut coord, 1, 0x11, t_r1_secs as u32);
        let s2 = p2.establish_session(&mut coord, 1, 0x22, t_r1_secs as u32);
        for (p, s) in [(&p1, s1), (&p2, s2)] {
            let bytes = p.build_dense_delivery(
                &coord,
                s,
                1,
                1,
                t_r1_secs as u32,
                1,
                coord.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.1, 0.1, 0.1],
                0,
            );
            coord
                .submit_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, t_r1_secs)
                .unwrap();
        }
        let _ = coord
            .finalize_round::<SgdOptimizer<LinearModel>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                t_r1_nanos,
            )
            .unwrap();

        let run_dir = session.sink().bundle().run_dir().to_path_buf();
        let _ = session.commit_and_close(None).unwrap();
        let (resumed_session, resume_state) = DataOpsSession::resume(
            &run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let _resume_state = resume_state.unwrap();

        let mut resumed: SwarmRoundCoordinator<LinearModel> =
            SwarmRoundCoordinator::resume_exact_training_state::<SgdOptimizer<LinearModel, 16>>(
                config,
                LinearModel::new(2, 1).unwrap(),
                None,
                &resumed_session,
                &TrustPolicy::LegacyPermissive,
            )
            .unwrap();

        // Pre-floor session challenge/handshake or delivery is rejected after resume!
        let s1_r2 = p1.establish_session(&mut resumed, 2, 0x33, (t_r1_secs + 1) as u32);
        let below_floor_bytes = p1.build_dense_delivery(
            &resumed,
            s1_r2,
            2,
            1,
            (t_r1_secs - 1) as u32,
            2,
            resumed.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        let floor_err = resumed
            .submit_verified_delivery(
                &below_floor_bytes,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                t_r1_secs + 1,
            )
            .unwrap_err();
        assert!(matches!(
            floor_err,
            RoundError::ReplayRejected(ReplayError::TimestampBelowFloor { .. })
        ));

        // Delivery at or above floor succeeds!
        let at_floor_bytes = p1.build_dense_delivery(
            &resumed,
            s1_r2,
            2,
            1,
            (t_r1_secs + 1) as u32,
            2,
            resumed.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        assert!(resumed
            .submit_verified_delivery(
                &at_floor_bytes,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                t_r1_secs + 1
            )
            .is_ok());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st04_finalize_round_failure_in_optimizer_or_fitness_leaves_state_untouched() {
        use swarm_torch_models::optim::SgdOptimizer;

        struct FailingEvaluator;
        impl FitnessFunction for FailingEvaluator {
            type Model = LinearModel;
            type Error = &'static str;
            fn evaluate(&self, _model: &Self::Model) -> Result<f32, Self::Error> {
                Err("injected fitness failure")
            }
        }

        let base = temp_dir("st04_failure_atomicity");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x61; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(41);
        let p2 = TestPeer::new(42);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::GradientV1,
            aggregation: RobustAggregation::CenteredClipping {
                tau: 10.0,
                max_iterations: 2,
            },
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap();

        let mut opt = SgdOptimizer::<LinearModel, 16>::with_hyperparams(0.1, 0.9, 0.0).unwrap();

        // Commit Round 1 cleanly so optimizer velocity, cclip_center, and committed_head advance.
        let s1 = p1.establish_session(&mut coord, 1, 0x01, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0x02, 100);
        for (p, s) in [(&p1, s1), (&p2, s2)] {
            let b = p.build_dense_delivery(
                &coord,
                s,
                1,
                1,
                100,
                1,
                coord.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.5, -0.25, 0.1],
                0,
            );
            coord
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }
        coord
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut opt),
                None,
                &mut session,
                2_000,
            )
            .unwrap();

        let run_dir = session.sink().bundle().run_dir().to_path_buf();
        let head_before = crate::artifacts::read_committed_head_v1(&run_dir).unwrap();
        let model_before = coord.model().parameters().to_vec();
        let vel_before = opt.velocity().to_vec();
        let cclip_before = coord.cclip_center().unwrap().to_vec();
        let gen_before = coord.coordinator_generation();

        // Round 2: admit valid gradients, then fail inside `FailingEvaluator` -> ZERO mutations!
        for (p, s) in [(&p1, s1), (&p2, s2)] {
            let b = p.build_dense_delivery(
                &coord,
                s,
                1,
                2,
                110,
                2,
                coord.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.4, 0.4, -0.2],
                0,
            );
            coord
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 110)
                .unwrap();
        }
        let err = coord
            .finalize_round(
                &[],
                Some(&mut opt),
                Some(&FailingEvaluator),
                &mut session,
                3_000,
            )
            .unwrap_err();
        assert!(matches!(err, RoundError::FitnessEvaluation(_)));
        assert_eq!(coord.current_round(), 2);
        assert_eq!(coord.coordinator_generation(), gen_before);
        assert_eq!(coord.model().parameters(), &model_before[..]);
        assert_eq!(opt.velocity(), &vel_before[..]);
        assert_eq!(coord.cclip_center().unwrap(), &cclip_before[..]);
        assert_eq!(
            crate::artifacts::read_committed_head_v1(&run_dir).unwrap(),
            head_before
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st04_crash_seams_before_and_after_committed_head_preserve_strict_recovery() {
        use swarm_torch_core::crypto::KeyPair;
        use swarm_torch_models::optim::SgdOptimizer;

        let base = temp_dir("st04_crash_seams");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x62; 16]);
        let signer = KeyPair::from_seed([0x88; 32]).unwrap();
        let strict_policy = TrustPolicy::Strict {
            trusted_public_keys: vec![*signer.public_key()],
            expected_run_id: Some(run_id),
            min_signed_unix_nanos: None,
        };

        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(43);
        let p2 = TestPeer::new(44);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::GradientV1,
            aggregation: RobustAggregation::CenteredClipping {
                tau: 10.0,
                max_iterations: 2,
            },
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer.clone());
        let mut opt = SgdOptimizer::<LinearModel, 16>::with_hyperparams(0.05, 0.9, 0.0).unwrap();

        // Commit Round 1 cleanly (signed manifest + committed_head gen=1).
        let s1 = p1.establish_session(&mut coord, 1, 0x01, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0x02, 100);
        for (p, s) in [(&p1, s1), (&p2, s2)] {
            let b = p.build_dense_delivery(
                &coord,
                s,
                1,
                1,
                100,
                1,
                coord.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.2, -0.1, 0.3],
                0,
            );
            coord
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }
        coord
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut opt),
                None,
                &mut session,
                2_000,
            )
            .unwrap();
        let r1_model = coord.model().parameters().to_vec();
        let r1_vel = opt.velocity().to_vec();
        let r1_cclip = coord.cclip_center().unwrap().to_vec();
        let r1_gen = coord.coordinator_generation();
        let run_dir = session.sink().bundle().run_dir().to_path_buf();
        let r1_head = crate::artifacts::read_committed_head_v1(&run_dir).unwrap();
        assert_eq!(r1_head.generation, r1_gen);
        assert_eq!(r1_head.round_id, 1);

        // Round 2 Case A: Inject crash AFTER manifest written/signed BEFORE committed_head swap!
        for (p, s) in [(&p1, s1), (&p2, s2)] {
            let b = p.build_dense_delivery(
                &coord,
                s,
                1,
                2,
                110,
                2,
                coord.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.3, 0.1, -0.2],
                0,
            );
            coord
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 110)
                .unwrap();
        }
        coord.set_test_commit_fail_point(CommitFailPoint::AfterManifestBeforeCommittedHead);
        let crash_before_head = coord
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut opt),
                None,
                &mut session,
                3_000,
            )
            .unwrap_err();
        assert!(matches!(crash_before_head, RoundError::Io(_)));

        // In-memory state AND committed_head still point to Round 1!
        assert_eq!(coord.current_round(), 2);
        assert_eq!(coord.model().parameters(), &r1_model[..]);
        assert_eq!(opt.velocity(), &r1_vel[..]);
        assert_eq!(
            crate::artifacts::read_committed_head_v1(&run_dir).unwrap(),
            r1_head
        );

        // Simulated restart right now under TrustPolicy::Strict MUST recover Round 1 cleanly!
        drop(session);
        let (restarted_session, _) = DataOpsSession::resume(
            &run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut recovered_opt = SgdOptimizer::<LinearModel, 16>::new(0.99).unwrap();
        let mut recovered = SwarmRoundCoordinator::resume_exact_training_state(
            config.clone(),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut recovered_opt),
            &restarted_session,
            &strict_policy,
        )
        .unwrap()
        .with_manifest_signer(signer);
        assert_eq!(recovered.current_round(), 2);
        assert_eq!(recovered.coordinator_generation(), r1_gen);
        assert_eq!(recovered.model().parameters(), &r1_model[..]);
        assert_eq!(recovered_opt.velocity(), &r1_vel[..]);
        assert_eq!(recovered.cclip_center().unwrap(), &r1_cclip[..]);

        // Round 2 Case B: Inject crash AFTER CAS (before manifest) on recovered coordinator, then
        // inject crash AFTER committed_head BEFORE memory -> committed_head advances to Round 2!
        let s1_r2 = p1.establish_session(&mut recovered, 2, 0x11, 120);
        let s2_r2 = p2.establish_session(&mut recovered, 2, 0x12, 120);
        for (p, s) in [(&p1, s1_r2), (&p2, s2_r2)] {
            let b = p.build_dense_delivery(
                &recovered,
                s,
                2,
                1,
                120,
                2,
                recovered.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.3, 0.1, -0.2],
                0,
            );
            recovered
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 120)
                .unwrap();
        }
        let mut sess2 = restarted_session;
        recovered.set_test_commit_fail_point(CommitFailPoint::AfterCasBeforeManifest);
        assert!(recovered
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut recovered_opt),
                None,
                &mut sess2,
                4_000,
            )
            .is_err());
        assert_eq!(recovered.current_round(), 2);

        recovered.set_test_commit_fail_point(CommitFailPoint::AfterCommittedHeadBeforeMemory);
        assert!(recovered
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut recovered_opt),
                None,
                &mut sess2,
                4_000,
            )
            .is_err());
        // Process crashed before Step 5 memory update, but disk committed_head already switched to Round 2!
        assert_eq!(recovered.current_round(), 2);
        let head_after = crate::artifacts::read_committed_head_v1(&run_dir).unwrap();
        assert_eq!(head_after.round_id, 2);

        drop(sess2);
        let (sess3, _) = DataOpsSession::resume(
            &run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut opt_r2 = SgdOptimizer::<LinearModel, 16>::new(0.99).unwrap();
        let rec_r2 = SwarmRoundCoordinator::resume_exact_training_state(
            config,
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_r2),
            &sess3,
            &strict_policy,
        )
        .unwrap();
        assert_eq!(rec_r2.current_round(), 3);
        assert_eq!(rec_r2.coordinator_generation(), r1_gen + 1);
        assert_ne!(rec_r2.model().parameters(), &r1_model[..]);
        assert_ne!(opt_r2.velocity(), &r1_vel[..]);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st04_exact_resume_matches_continuous_run_and_weights_only_clears_lineage() {
        use swarm_torch_core::aggregation::FedAsyncStalenessDescriptorV1;
        use swarm_torch_core::crypto::KeyPair;
        use swarm_torch_models::optim::SgdOptimizer;

        let base_cont = temp_dir("st04_continuous");
        let base_res = temp_dir("st04_resumed");
        let _ = fs::remove_dir_all(&base_cont);
        let _ = fs::remove_dir_all(&base_res);
        fs::create_dir_all(&base_cont).unwrap();
        fs::create_dir_all(&base_res).unwrap();

        let run_id = RunId::from_bytes([0x63; 16]);
        let signer = KeyPair::from_seed([0x7A; 32]).unwrap();
        let strict_policy = TrustPolicy::Strict {
            trusted_public_keys: vec![*signer.public_key()],
            expected_run_id: Some(run_id),
            min_signed_unix_nanos: None,
        };
        let p1 = TestPeer::new(45);
        let p2 = TestPeer::new(46);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::GradientV1,
            aggregation: RobustAggregation::CenteredClipping {
                tau: 10.0,
                max_iterations: 2,
            },
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 2,
            max_clock_skew_secs: 60,
        };
        let fedasync = FedAsyncStalenessDescriptorV1 {
            base_alpha: 0.4,
            max_staleness_rounds: 2,
            polynomial_decay_exponent: 0.5,
        };

        // Run A: Continuous 2 rounds with GradientV1 + CenteredClipping + FedAsync enabled.
        let mut sess_a = DataOpsSession::create(
            &base_cont,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut coord_a = SwarmRoundCoordinator::initialize(
            run_id,
            config.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut sess_a,
            1_000,
        )
        .unwrap();
        coord_a.enable_fedasync(fedasync, 0, None).unwrap();
        let mut opt_a = SgdOptimizer::<LinearModel, 16>::with_hyperparams(0.05, 0.9, 1e-4).unwrap();
        let s1_a = p1.establish_session(&mut coord_a, 1, 0x01, 100);
        let s2_a = p2.establish_session(&mut coord_a, 1, 0x02, 100);
        for r in [1u64, 2] {
            for (p, s) in [(&p1, s1_a), (&p2, s2_a)] {
                let b = p.build_dense_delivery(
                    &coord_a,
                    s,
                    1,
                    r,
                    100 + r as u32,
                    r,
                    coord_a.parent_digest(),
                    PayloadKindV1::GradientV1,
                    &[0.1 * r as f32, -0.2, 0.05],
                    0,
                );
                coord_a
                    .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100 + r)
                    .unwrap();
            }
            coord_a
                .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                    &[],
                    Some(&mut opt_a),
                    None,
                    &mut sess_a,
                    (100 + r) * 1_000_000_000,
                )
                .unwrap();
        }

        // Run B: Same Round 1, then sign/close, ExactTrainingResume, then Round 2!
        let mut sess_b1 = DataOpsSession::create(
            &base_res,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut coord_b1 = SwarmRoundCoordinator::initialize(
            run_id,
            config.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut sess_b1,
            1_000,
        )
        .unwrap();
        coord_b1.enable_fedasync(fedasync, 0, None).unwrap();
        let mut opt_b1 =
            SgdOptimizer::<LinearModel, 16>::with_hyperparams(0.05, 0.9, 1e-4).unwrap();
        let s1_b1 = p1.establish_session(&mut coord_b1, 1, 0x01, 100);
        let s2_b1 = p2.establish_session(&mut coord_b1, 1, 0x02, 100);
        for (p, s) in [(&p1, s1_b1), (&p2, s2_b1)] {
            let b = p.build_dense_delivery(
                &coord_b1,
                s,
                1,
                1,
                101,
                1,
                coord_b1.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.1, -0.2, 0.05],
                0,
            );
            coord_b1
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 101)
                .unwrap();
        }
        coord_b1
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut opt_b1),
                None,
                &mut sess_b1,
                101 * 1_000_000_000,
            )
            .unwrap();
        let run_dir_b = sess_b1.sink().bundle().run_dir().to_path_buf();
        sess_b1.commit_and_close(Some(&signer)).unwrap();

        let (mut sess_b2, _) = DataOpsSession::resume(
            &run_dir_b,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut opt_b2 = SgdOptimizer::<LinearModel, 16>::new(0.5).unwrap();
        // The bundle is signed, so the resumed coordinator must keep signing: an unsigned round
        // commit would strip the committed head's signature and now fails closed (`H-03`).
        let mut coord_b2 = SwarmRoundCoordinator::resume_exact_training_state_with_signer(
            config.clone(),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_b2),
            &sess_b2,
            &strict_policy,
            Some(signer.clone()),
        )
        .unwrap();
        // Round 0 historical anchor from pre-crash is still retained!
        assert!(coord_b2.historical_anchor_weights(0).is_some());
        assert!(coord_b2.cclip_center().is_some());

        let s1_b2 = p1.establish_session(&mut coord_b2, 2, 0x21, 102);
        let s2_b2 = p2.establish_session(&mut coord_b2, 2, 0x22, 102);
        for (p, s) in [(&p1, s1_b2), (&p2, s2_b2)] {
            let b = p.build_dense_delivery(
                &coord_b2,
                s,
                2,
                1,
                102,
                2,
                coord_b2.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.2, -0.2, 0.05],
                0,
            );
            coord_b2
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 102)
                .unwrap();
        }
        coord_b2
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut opt_b2),
                None,
                &mut sess_b2,
                102 * 1_000_000_000,
            )
            .unwrap();

        // Resumed Run B matches continuous Run A bit-for-bit!
        assert_eq!(coord_b2.model().parameters(), coord_a.model().parameters());
        assert_eq!(opt_b2.velocity(), opt_a.velocity());
        assert_eq!(coord_b2.cclip_center(), coord_a.cclip_center());
        assert_eq!(
            coord_b2.coordinator_generation(),
            coord_a.coordinator_generation()
        );

        // Negative ExactTrainingResume tests: untrusted key, None optimizer, changed config fail closed!
        let bad_signer = KeyPair::from_seed([0x99; 32]).unwrap();
        assert!(SwarmRoundCoordinator::resume_exact_training_state(
            config.clone(),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_b2),
            &sess_b2,
            &TrustPolicy::Strict {
                trusted_public_keys: vec![*bad_signer.public_key()],
                expected_run_id: Some(run_id),
                min_signed_unix_nanos: None,
            },
        )
        .is_err());
        assert!(
            SwarmRoundCoordinator::resume_exact_training_state::<SgdOptimizer<LinearModel, 16>>(
                config.clone(),
                LinearModel::new(2, 1).unwrap(),
                None,
                &sess_b2,
                &TrustPolicy::LegacyPermissive,
            )
            .is_err()
        );
        let mut wrong_cfg = config.clone();
        wrong_cfg.max_staleness = 0;
        assert!(SwarmRoundCoordinator::resume_exact_training_state(
            wrong_cfg,
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_b2),
            &sess_b2,
            &TrustPolicy::LegacyPermissive,
        )
        .is_err());

        // WeightsOnlyRestore: clears cclip_center & round 0 anchor, preserves weights cleanly!
        sess_b2.commit_and_close(Some(&signer)).unwrap();
        let (sess_b3, _) = DataOpsSession::resume(
            &run_dir_b,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let weights_only = SwarmRoundCoordinator::restore_weights_only(
            config,
            LinearModel::new(2, 1).unwrap(),
            &sess_b3,
            &strict_policy,
        )
        .unwrap();
        assert_eq!(
            weights_only.model().parameters(),
            coord_b2.model().parameters()
        );
        assert!(weights_only.cclip_center().is_none());
        assert!(weights_only.historical_anchor_weights(0).is_none());
        assert!(weights_only.historical_anchor_weights(2).is_some());

        let _ = fs::remove_dir_all(&base_cont);
        let _ = fs::remove_dir_all(&base_res);
    }

    #[test]
    fn st04_round_id_overflow_fails_closed_without_mutating_state() {
        let base = temp_dir("st04_round_overflow");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x64; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let p1 = TestPeer::new(47);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id].into_iter().collect(),
            min_quorum: 1,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap();
        coord.current_round = u64::MAX;

        let s1 = p1.establish_session(&mut coord, 1, 0x01, 100);
        let b = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            u64::MAX,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        coord
            .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let err = coord
            .finalize_round::<swarm_torch_models::optim::SgdOptimizer<LinearModel>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_000,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            RoundError::RoundIdOverflow { round_id: u64::MAX }
        ));
        assert_eq!(coord.current_round(), u64::MAX);

        let _ = fs::remove_dir_all(&base);
    }

    #[allow(clippy::too_many_arguments)]
    fn build_sparse_commitment_delivery<M: SwarmModel + Clone>(
        peer: &TestPeer,
        coord: &SwarmRoundCoordinator<M>,
        session_id: [u8; 32],
        epoch: u64,
        seq: u64,
        ts_secs: u32,
        msg: &SharedSeedCommitmentMessageV1,
    ) -> Vec<u8> {
        let encoded_payload = encode_shared_seed_commitment_payload_v2(msg).unwrap();
        let inner = InnerUpdateV2 {
            originator_public_key: *peer.auth.key_pair().public_key(),
            swarm_instance_id: coord.swarm_instance_id(),
            run_id: *coord.run_id().as_bytes(),
            round_id: coord.current_round(),
            contribution_id: seq,
            base_checkpoint_digest: *coord.parent_digest().as_bytes(),
            context_policy_digest: coord.context_policy_digest(),
            payload_kind: PayloadKindV1::SharedSeedCommitmentV1,
            compression_schema_version: COMPRESSION_SCHEMA_SHARED_SEED_COMMITMENT_V1,
            num_elements: msg.commitment.original_len,
            reported_examples: 0,
            encoded_payload,
            originator_signature: Vec::new(),
        };
        BundledGossipDeliveryV2::new_signed(
            &peer.auth,
            inner,
            coord.coordinator_peer_id(),
            session_id,
            epoch,
            seq,
            ts_secs,
        )
        .to_bytes()
        .unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    fn build_sparse_opening_delivery<M: SwarmModel + Clone>(
        peer: &TestPeer,
        coord: &SwarmRoundCoordinator<M>,
        session_id: [u8; 32],
        epoch: u64,
        seq: u64,
        ts_secs: u32,
        msg: &SharedSeedOpeningMessageV1,
    ) -> Vec<u8> {
        let encoded_payload = encode_shared_seed_opening_payload_v2(msg).unwrap();
        let inner = InnerUpdateV2 {
            originator_public_key: *peer.auth.key_pair().public_key(),
            swarm_instance_id: coord.swarm_instance_id(),
            run_id: *coord.run_id().as_bytes(),
            round_id: coord.current_round(),
            contribution_id: seq,
            base_checkpoint_digest: *coord.parent_digest().as_bytes(),
            context_policy_digest: coord.context_policy_digest(),
            payload_kind: PayloadKindV1::SharedSeedOpeningV1,
            compression_schema_version: COMPRESSION_SCHEMA_SHARED_SEED_OPENING_V1,
            num_elements: msg.payload.original_len,
            reported_examples: 0,
            encoded_payload,
            originator_signature: Vec::new(),
        };
        BundledGossipDeliveryV2::new_signed(
            &peer.auth,
            inner,
            coord.coordinator_peer_id(),
            session_id,
            epoch,
            seq,
            ts_secs,
        )
        .to_bytes()
        .unwrap()
    }

    #[test]
    fn st12_two_phase_collective_shared_seed_end_to_end_and_adversarials() {
        use swarm_torch_core::compression::SharedSeedResidualCompressor;

        let base = temp_dir("st12_two_phase_sparse_e2e");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x71; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(11);
        let p2 = TestPeer::new(12);
        let p3 = TestPeer::new(13);
        let p4 = TestPeer::new(14);
        let p_byz = TestPeer::new(15);
        let authorized: BTreeSet<PeerId> = [
            p1.peer_id,
            p2.peer_id,
            p3.peer_id,
            p4.peer_id,
            p_byz.peer_id,
        ]
        .into_iter()
        .collect();

        // 4 honest peers + 1 Byzantine peer over a 6-dim LinearModel (4 weights + 2 biases).
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::TrimmedMean { trim_ratio: 0.25 },
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: authorized,
            min_quorum: 3,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let initial = LinearModel::new(2, 2).unwrap(); // d = 6 (4 weights + 2 biases)
        let mut coord =
            SwarmRoundCoordinator::initialize(run_id, config, initial.clone(), &mut session, 1_000)
                .unwrap();

        let s1 = p1.establish_session(&mut coord, 1, 0x01, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0x02, 100);
        let s3 = p3.establish_session(&mut coord, 1, 0x03, 100);
        let s4 = p4.establish_session(&mut coord, 1, 0x04, 100);
        let sb = p_byz.establish_session(&mut coord, 1, 0x05, 100);

        // PrecommittedHashLock beacon for round 1
        let beacon_secret = [0x42u8; 32];
        let beacon_digest = SparseBeaconPolicyV1::precommit_digest(
            &coord.swarm_instance_id(),
            run_id,
            1,
            &beacon_secret,
        );
        let sparse_ctx = coord
            .begin_sparse_round_v1(
                3,
                SharedSeedScalingProfile::UnscaledProjectionV1,
                SparseBeaconPolicyV1::PrecommittedHashLock {
                    commitment_digest: beacon_digest,
                },
            )
            .unwrap();
        let ctx_digest = sparse_ctx.context_digest().unwrap();
        assert_eq!(
            coord.active_sparse_round_phase(),
            Some(SparseRoundPhaseV1::CollectingCommitments)
        );

        // Mutual exclusion: dense frame cannot be submitted while sparse round is active.
        let dense_try = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1; 6],
            0,
        );
        assert!(matches!(
            coord
                .submit_verified_delivery(&dense_try, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap_err(),
            RoundError::InvalidWirePayload(_)
        ));

        let mut comp1 = SharedSeedResidualCompressor::new(6, 3).unwrap();
        let mut comp2 = SharedSeedResidualCompressor::new(6, 3).unwrap();
        let mut comp3 = SharedSeedResidualCompressor::new(6, 3).unwrap();
        let mut compb = SharedSeedResidualCompressor::new(6, 3).unwrap();

        let (u1, c1) = comp1
            .prepare_pre_seed_vector(&[0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
            .unwrap();
        let (u2, c2) = comp2
            .prepare_pre_seed_vector(&[0.4, 0.4, 0.4, 0.4, 0.4, 0.4])
            .unwrap();
        let (u3, c3) = comp3
            .prepare_pre_seed_vector(&[0.6, 0.6, 0.6, 0.6, 0.6, 0.6])
            .unwrap();
        let (ub, cb) = compb
            .prepare_pre_seed_vector(&[-99.0, -99.0, -99.0, -99.0, -99.0, -99.0])
            .unwrap();

        for (peer, sid, comm, seq) in [
            (&p1, s1, c1, 1u64),
            (&p2, s2, c2, 1u64),
            (&p3, s3, c3, 1u64),
            (&p_byz, sb, cb, 1u64),
        ] {
            let wire = build_sparse_commitment_delivery(
                peer,
                &coord,
                sid,
                1,
                seq,
                100,
                &SharedSeedCommitmentMessageV1 {
                    context_digest: ctx_digest,
                    commitment: comm,
                },
            );
            assert!(coord
                .submit_sparse_commitment_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .is_ok());
        }
        // Notice p4 deliberately skipped Phase 1!

        // Negative beacon test: wrong preimage fails without advancing phase or altering state.
        let wrong_beacon = SparseBeaconRevealV1 {
            beacon_r: [0x99u8; 32],
            signature: None,
        };
        assert!(matches!(
            coord
                .finalize_sparse_commitments_with_beacon(&wrong_beacon)
                .unwrap_err(),
            RoundError::InvalidWirePayload(_)
        ));
        assert_eq!(
            coord.active_sparse_round_phase(),
            Some(SparseRoundPhaseV1::CollectingCommitments)
        );

        let good_beacon = SparseBeaconRevealV1 {
            beacon_r: beacon_secret,
            signature: None,
        };
        let (commitments_root, shared_round_seed) = coord
            .finalize_sparse_commitments_with_beacon(&good_beacon)
            .unwrap();
        assert_eq!(
            coord.active_sparse_round_phase(),
            Some(SparseRoundPhaseV1::CollectingOpenings)
        );
        assert_eq!(coord.active_sparse_shared_seed(), Some(shared_round_seed));

        // Prepare openings for p1, p2, p3, p_byz
        let (pl1, op1) = comp1
            .finalize_with_seed(&u1, &c1, shared_round_seed)
            .unwrap();
        let (pl2, op2) = comp2
            .finalize_with_seed(&u2, &c2, shared_round_seed)
            .unwrap();
        let (pl3, op3) = comp3
            .finalize_with_seed(&u3, &c3, shared_round_seed)
            .unwrap();
        let (plb, opb) = compb
            .finalize_with_seed(&ub, &cb, shared_round_seed)
            .unwrap();

        // Negative 1: Late peer p4 who missed Phase-1 commitments_root cannot open in Phase 2.
        let mut comp4 = SharedSeedResidualCompressor::new(6, 3).unwrap();
        let (u4, c4) = comp4.prepare_pre_seed_vector(&[0.5; 6]).unwrap();
        let (pl4, op4) = comp4
            .finalize_with_seed(&u4, &c4, shared_round_seed)
            .unwrap();
        let late_wire = build_sparse_opening_delivery(
            &p4,
            &coord,
            s4,
            1,
            1,
            100,
            &SharedSeedOpeningMessageV1 {
                context_digest: ctx_digest,
                commitments_root,
                shared_round_seed,
                payload: pl4,
                openings: op4,
            },
        );
        assert!(matches!(
            coord
                .submit_sparse_opening_delivery(&late_wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap_err(),
            RoundError::UnauthorizedPeer(id) if id == p4.peer_id
        ));

        // Negative 2: Forged coordinate value fails Stage B Merkle check BEFORE replay consumption!
        let mut forged_pl1 = pl1.clone();
        forged_pl1.values[0] = 555.0;
        let forged_wire = build_sparse_opening_delivery(
            &p1,
            &coord,
            s1,
            1,
            2,
            100,
            &SharedSeedOpeningMessageV1 {
                context_digest: ctx_digest,
                commitments_root,
                shared_round_seed,
                payload: forged_pl1,
                openings: op1.clone(),
            },
        );
        assert!(matches!(
            coord
                .submit_sparse_opening_delivery(
                    &forged_wire,
                    DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                    100
                )
                .unwrap_err(),
            RoundError::InvalidWirePayload(_)
        ));
        assert_eq!(coord.admitted_count(), 0);

        // Negative 3: Per-sender seed divergence fails Stage B check before replay consumption!
        let divergent_seed = [0xAAu8; 32];
        let mut comp1_dup = SharedSeedResidualCompressor::new(6, 3).unwrap();
        let (u1_dup, c1_dup) = comp1_dup
            .prepare_pre_seed_vector(&[0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
            .unwrap();
        let (div_pl, div_op) = comp1_dup
            .finalize_with_seed(&u1_dup, &c1_dup, divergent_seed)
            .unwrap();
        let div_wire = build_sparse_opening_delivery(
            &p1,
            &coord,
            s1,
            1,
            2,
            100,
            &SharedSeedOpeningMessageV1 {
                context_digest: ctx_digest,
                commitments_root,
                shared_round_seed: divergent_seed,
                payload: div_pl,
                openings: div_op,
            },
        );
        assert!(matches!(
            coord
                .submit_sparse_opening_delivery(&div_wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap_err(),
            RoundError::InvalidWirePayload(_)
        ));

        // Now p1's honest opening with the SAME sequence 2 succeeds because Stage B failed without
        // consuming replay state!
        for (peer, sid, pl, op) in [
            (&p1, s1, pl1, op1),
            (&p2, s2, pl2, op2),
            (&p3, s3, pl3, op3),
            (&p_byz, sb, plb, opb),
        ] {
            let wire = build_sparse_opening_delivery(
                peer,
                &coord,
                sid,
                1,
                2,
                100,
                &SharedSeedOpeningMessageV1 {
                    context_digest: ctx_digest,
                    commitments_root,
                    shared_round_seed,
                    payload: pl,
                    openings: op,
                },
            );
            assert!(coord
                .submit_sparse_opening_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .is_ok());
        }
        assert!(coord.has_quorum());
        assert_eq!(coord.admitted_count(), 4);

        // Finalize sparse round using TrimmedMean (trim 20% of 4 = 0, wait: 0.2 * 4 = 0.8 floor = 0,
        // wait: let's check what trim_ratio=0.25 does on 4 peers: trims min (-99.0) and max (0.6) -> mean(0.2, 0.4) = 0.3!).
        // With 0.2 * 4 = 0, let's adjust or still check common support zero-outside! Actually let's check both!
        let (summary, bw) = coord
            .finalize_sparse_round::<swarm_torch_models::optim::SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_000,
            )
            .unwrap();
        assert_eq!(summary.round_id, 1);
        assert_eq!(coord.current_round(), 2);
        assert!(coord.active_sparse_round_context().is_none());
        assert_eq!(bw.peer_count, 4);
        assert_eq!(bw.raw_dense_bytes_total, 4 * 6 * 4);
        assert_eq!(bw.projected_values_bytes_total, 4 * 3 * 4);
        assert_eq!(
            bw.projected_values_bytes_total
                + bw.merkle_proof_bytes_total
                + bw.envelope_and_framing_bytes_total,
            bw.total_two_phase_wire_bytes
        );
        assert_eq!(coord.last_sparse_bandwidth_report(), Some(&bw));

        // Coordinates outside S_round must remain untouched from initial weights (zero outside support).
        let sampled =
            swarm_torch_core::compression::sample_shared_indices_v1(6, 3, &shared_round_seed)
                .unwrap();
        // Coordinates on S_round must reflect TrimmedMean([0.2, 0.4, 0.6, -99.0], trim=1) = 0.3
        // (Byzantine outlier defeated!), while coordinates outside S_round stay untouched.
        for idx in 0..6usize {
            let p_after = coord.model().parameters()[idx];
            if sampled.contains(&(idx as u32)) {
                assert!(
                    (p_after - (initial.parameters()[idx] + 0.3)).abs() < 1e-6,
                    "coord {idx}: expected +0.3 update, got {} -> {}",
                    initial.parameters()[idx],
                    p_after
                );
            } else {
                assert_eq!(p_after, initial.parameters()[idx]);
            }
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st12_ed25519_beacon_equivocation_and_crash_seam_preserve_state() {
        use swarm_torch_core::compression::SharedSeedResidualCompressor;

        let base = temp_dir("st12_beacon_crash_equiv");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0x72; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let signer_kp = KeyPair::from_seed([0x66; 32]).unwrap();
        let signer_pub = *signer_kp.public_key();
        let beacon_auth = MessageAuth::new(KeyPair::from_seed([0x55; 32]).unwrap());
        let p1 = TestPeer::new(21);
        let p2 = TestPeer::new(22);
        let p3 = TestPeer::new(23);
        let authorized: BTreeSet<PeerId> =
            [p1.peer_id, p2.peer_id, p3.peer_id].into_iter().collect();

        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::Median,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: authorized,
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer_kp);

        let s1 = p1.establish_session(&mut coord, 1, 0x01, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0x02, 100);
        let s3 = p3.establish_session(&mut coord, 1, 0x03, 100);

        let ctx = coord
            .begin_sparse_round_v1(
                2,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
                SparseBeaconPolicyV1::Ed25519TranscriptBeacon {
                    beacon_public_key: *beacon_auth.key_pair().public_key(),
                },
            )
            .unwrap();
        let ctx_digest = ctx.context_digest().unwrap();

        let c1_state = SharedSeedResidualCompressor::new(3, 2).unwrap();
        let c2_state = SharedSeedResidualCompressor::new(3, 2).unwrap();
        let c3_state = SharedSeedResidualCompressor::new(3, 2).unwrap();

        let (u1, comm1) = c1_state.prepare_pre_seed_vector(&[0.1, 0.1, 0.1]).unwrap();
        let (u2, comm2) = c2_state.prepare_pre_seed_vector(&[0.3, 0.3, 0.3]).unwrap();
        let (_u3_a, comm3_a) = c3_state.prepare_pre_seed_vector(&[0.2, 0.2, 0.2]).unwrap();
        let (_u3_b, comm3_b) = c3_state.prepare_pre_seed_vector(&[9.0, 9.0, 9.0]).unwrap();

        for (peer, sid, comm) in [(&p1, s1, comm1), (&p2, s2, comm2), (&p3, s3, comm3_a)] {
            let wire = build_sparse_commitment_delivery(
                peer,
                &coord,
                sid,
                1,
                1,
                100,
                &SharedSeedCommitmentMessageV1 {
                    context_digest: ctx_digest,
                    commitment: comm,
                },
            );
            coord
                .submit_sparse_commitment_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }
        // Conflicting second commitment from p3 must trigger EquivocationRejected & evict p3!
        let equiv_wire = build_sparse_commitment_delivery(
            &p3,
            &coord,
            s3,
            1,
            2,
            100,
            &SharedSeedCommitmentMessageV1 {
                context_digest: ctx_digest,
                commitment: comm3_b,
            },
        );
        assert!(matches!(
            coord
                .submit_sparse_commitment_delivery(
                    &equiv_wire,
                    DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                    100
                )
                .unwrap_err(),
            RoundError::EquivocationRejected { sender, round_id: 1 } if sender == p3.peer_id
        ));
        assert_eq!(coord.equivocated_count(), 1);

        let commitments_root =
            compute_commitments_root_v1(&ctx_digest, &[(p1.peer_id, comm1), (p2.peer_id, comm2)])
                .unwrap();
        let beacon_r = [0x77u8; 32];
        let sig = SparseBeaconPolicyV1::sign_transcript_beacon(
            &beacon_auth,
            &ctx_digest,
            &commitments_root,
            &beacon_r,
        );
        // Forged beacon (unsigned / wrong sig) rejected cleanly
        assert!(matches!(
            coord
                .finalize_sparse_commitments_with_beacon(&SparseBeaconRevealV1 {
                    beacon_r,
                    signature: Some([0x11u8; 64]),
                })
                .unwrap_err(),
            RoundError::InvalidWirePayload(_)
        ));
        let (root_out, shared_seed) = coord
            .finalize_sparse_commitments_with_beacon(&SparseBeaconRevealV1 {
                beacon_r,
                signature: Some(*sig.as_bytes()),
            })
            .unwrap();
        assert_eq!(root_out, commitments_root);

        // Open for p1 and p2 (honest un-scaled `open_for_seed` or `ScaledUnbiasedV1`)
        let (pl1, op1) = comm1
            .open_for_seed(
                &u1,
                2,
                shared_seed,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
            )
            .unwrap();
        let (pl2, op2) = comm2
            .open_for_seed(
                &u2,
                2,
                shared_seed,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
            )
            .unwrap();
        for (peer, sid, pl, op) in [(&p1, s1, pl1, op1), (&p2, s2, pl2, op2)] {
            let wire = build_sparse_opening_delivery(
                peer,
                &coord,
                sid,
                1,
                2,
                100,
                &SharedSeedOpeningMessageV1 {
                    context_digest: ctx_digest,
                    commitments_root,
                    shared_round_seed: shared_seed,
                    payload: pl,
                    openings: op,
                },
            );
            coord
                .submit_sparse_opening_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }

        // Inject pre-commit crash seam -> state and current_round must remain untouched!
        coord.fail_point = Some(CommitFailPoint::AfterManifestBeforeCommittedHead);
        assert!(coord
            .finalize_sparse_round::<swarm_torch_models::optim::SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_000,
            )
            .is_err());
        assert_eq!(coord.current_round(), 1);
        assert!(coord.active_sparse_round_context().is_some());
        assert_eq!(coord.model().parameters(), &[1.0, 2.0, 0.5]);

        // Retry after clearing fault succeeds transactionally!
        let (summary, _bw) = coord
            .finalize_sparse_round::<swarm_torch_models::optim::SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_100,
            )
            .unwrap();
        assert_eq!(summary.round_id, 1);
        assert_eq!(coord.current_round(), 2);
        assert!(coord.active_sparse_round_context().is_none());

        // Strict restart recovers committed round-1 model weights cleanly!
        let restored = SwarmRoundCoordinator::restore_with_mode::<
            swarm_torch_models::optim::SgdOptimizer<LinearModel, 16>,
        >(
            RestoreModeV1::ExactTrainingResume,
            config,
            LinearModel::new(2, 1).unwrap(),
            None,
            &session,
            &TrustPolicy::Strict {
                trusted_public_keys: vec![signer_pub],
                expected_run_id: Some(run_id),
                min_signed_unix_nanos: None,
            },
        )
        .unwrap();
        assert_eq!(restored.current_round(), 2);
        assert_eq!(restored.model().parameters(), coord.model().parameters());
        assert_eq!(
            restored.equivocated_count(),
            1,
            "Decision A9: equivocated_peers must persist across round commit and restart"
        );
        // After restart on the same run_id, the Round-1 equivocator (p3) remains barred immediately
        // at session handshake registration in Round 2 (17B-3b hardened handshake gate).
        let mut restored = restored;
        let p3_challenge = SessionHandshakeChallengeV2 {
            swarm_instance_id: restored.swarm_instance_id(),
            run_id: *restored.run_id().as_bytes(),
            policy_digest: restored.context_policy_digest(),
            receiver_peer: restored.coordinator_peer_id(),
            sender_peer: p3.peer_id,
            requested_epoch: 2,
            initial_sequence: 0,
            receiver_nonce: [0x99; 32],
            issued_at_secs: 120,
        };
        assert!(matches!(
            restored
                .register_session_challenge_v2(p3_challenge)
                .unwrap_err(),
            RoundError::EquivocationRejected { sender, round_id: 2 } if sender == p3.peer_id
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn exact_training_resume_restores_dp_accountant_and_survives_after_cas_before_manifest_crash() {
        use swarm_torch_core::aggregation::RobustAggregation;
        use swarm_torch_core::crypto::KeyPair;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::optim::SgdOptimizer;
        use swarm_torch_net::gossip::PayloadKindV1;

        let base = temp_dir("exact_resume_dp_and_after_cas_crash");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let run_id = RunId::from_bytes([0x94; 16]);
        let signer = KeyPair::from_seed([0x95; 32]).unwrap();
        let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());

        let p1 = TestPeer::new(91);
        let p2 = TestPeer::new(92);

        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::GradientV1,
            aggregation: RobustAggregation::CenteredClipping {
                tau: 1.0,
                max_iterations: 3,
            },
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };

        let dp_profile = DpMechanismProfileV1 {
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 10.0,
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
        };

        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir = session.sink().bundle().run_dir().to_path_buf();

        let mut opt = SgdOptimizer::<LinearModel, 16>::with_hyperparams(0.05, 0.9, 0.0).unwrap();
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer.clone());
        coord.configure_dp_accountant(&run_dir, dp_profile).unwrap();

        // Commit Round 1 with DP accounting enabled:
        let s1 = p1.establish_session(&mut coord, 1, 0x21, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0x22, 100);
        for (p, s) in [(&p1, s1), (&p2, s2)] {
            let b = p.build_dense_delivery(
                &coord,
                s,
                1,
                1,
                100,
                1,
                coord.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.2, -0.1, 0.05],
                0,
            );
            coord
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }
        coord
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut opt),
                None,
                &mut session,
                2_000,
            )
            .unwrap();
        assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 1);

        // Resume Round 1 under TrustPolicy::Strict WITHOUT calling configure_dp_accountant:
        // dp_accountant MUST be automatically restored from CoordinatorResumeStateV2 + dp/ledger.ndjson!
        drop(session);
        let (mut session2, _) = DataOpsSession::resume(
            &run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut opt2 = SgdOptimizer::<LinearModel, 16>::with_hyperparams(0.05, 0.9, 0.0).unwrap();
        let mut recovered1 = SwarmRoundCoordinator::resume_exact_training_state(
            config.clone(),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt2),
            &session2,
            &strict_policy,
        )
        .unwrap()
        .with_manifest_signer(signer.clone());
        assert_eq!(recovered1.dp_accountant().unwrap().committed_rounds(), 1);
        assert_eq!(recovered1.dp_accountant().unwrap().profile(), &dp_profile);

        // Round 2: Crash at AfterCasBeforeManifest (AFTER Round 2 debited dp/ledger.ndjson and
        // appended to materializations.ndjson, BEFORE manifest.json updated):
        let s1_r2 = p1.establish_session(&mut recovered1, 2, 0x31, 110);
        let s2_r2 = p2.establish_session(&mut recovered1, 2, 0x32, 110);
        for (p, s) in [(&p1, s1_r2), (&p2, s2_r2)] {
            let b = p.build_dense_delivery(
                &recovered1,
                s,
                2,
                1,
                110,
                2,
                recovered1.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.1, 0.2, -0.1],
                0,
            );
            recovered1
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 110)
                .unwrap();
        }
        recovered1.set_test_commit_fail_point(CommitFailPoint::AfterCasBeforeManifest);
        assert!(recovered1
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut opt2),
                None,
                &mut session2,
                3_000,
            )
            .is_err());

        // Restarting process right after AfterCasBeforeManifest under TrustPolicy::Strict MUST
        // succeed (prefix-verifying append-only NDJSON against Round 1's signed manifest) AND
        // preserve Round 2's non-refundable DP debit (`committed_rounds() == 2`)!
        drop(session2);
        let (session3, _) = DataOpsSession::resume(
            &run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut opt3 = SgdOptimizer::<LinearModel, 16>::with_hyperparams(0.05, 0.9, 0.0).unwrap();
        let recovered2 = SwarmRoundCoordinator::resume_exact_training_state(
            config.clone(),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt3),
            &session3,
            &strict_policy,
        )
        .unwrap();
        assert_eq!(recovered2.current_round(), 2);
        assert_eq!(recovered2.dp_accountant().unwrap().committed_rounds(), 2);

        // Tampering with byte 0 of dp/ledger.ndjson (inside the committed Round 1 prefix) MUST fail closed!
        let ledger_path = run_dir.join(crate::artifacts::DP_LEDGER_REL_PATH);
        let mut ledger_bytes = fs::read(&ledger_path).unwrap();
        ledger_bytes[0] ^= 0x01;
        fs::write(&ledger_path, &ledger_bytes).unwrap();
        let mut opt4 = SgdOptimizer::<LinearModel, 16>::with_hyperparams(0.05, 0.9, 0.0).unwrap();
        assert!(SwarmRoundCoordinator::resume_exact_training_state(
            config,
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt4),
            &session3,
            &strict_policy,
        )
        .is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st15_restore_weights_only_blocks_dp_history_and_lora_commits_cas_head_with_persistent_equivocation(
    ) {
        use swarm_torch_core::aggregation::{
            FedAsyncStalenessDescriptorV1, FedAvg, RobustAggregation,
        };
        use swarm_torch_core::crypto::KeyPair;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::lora::{LoraAdapterPairV1, LoraAggregationModeV1};
        use swarm_torch_models::optim::SgdOptimizer;
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;
        use swarm_torch_net::gossip::PayloadKindV1;

        let base = temp_dir("st15_weights_only_dp_lora_equiv");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let signer = KeyPair::from_seed([0xD1; 32]).unwrap();
        let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());

        let p1 = TestPeer::new(61);
        let p2 = TestPeer::new(62);
        let p_bad = TestPeer::new(63);

        // Part 1: Bundle with DP ledger history MUST block `restore_weights_only`!
        let dp_run_id = RunId::from_bytes([0xD2; 16]);
        let mut dp_sess = DataOpsSession::create(
            base.join("dp_run"),
            dp_run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let dp_run_dir = dp_sess.sink().bundle().run_dir().to_path_buf();
        let dp_cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::GradientV1,
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut dp_coord = SwarmRoundCoordinator::initialize(
            dp_run_id,
            dp_cfg.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut dp_sess,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer.clone());
        dp_coord
            .configure_dp_accountant(
                &dp_run_dir,
                DpMechanismProfileV1 {
                    clipping_radius_tau: 1.0,
                    noise_multiplier: 1.5,
                    target_delta: 1e-5,
                    max_epsilon: 10.0,
                    unit: DpUnitV1::ClientLevel,
                    adjacency: DpAdjacencyV1::AddRemoveOne,
                    conversion_formula: DpConversionFormulaV1::Balle2020Tight,
                    classification:
                        PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
                },
            )
            .unwrap();
        let s1_dp = p1.establish_session(&mut dp_coord, 1, 0x01, 100);
        let s2_dp = p2.establish_session(&mut dp_coord, 1, 0x02, 100);
        for (peer, sid) in [(&p1, s1_dp), (&p2, s2_dp)] {
            let b = peer.build_dense_delivery(
                &dp_coord,
                sid,
                1,
                1,
                100,
                1,
                dp_coord.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.1, 0.1, 0.1],
                0,
            );
            dp_coord
                .submit_verified_delivery(&b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }
        let mut opt_dp = SgdOptimizer::<LinearModel, 16>::new(0.1).unwrap();
        dp_coord
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                Some(&mut opt_dp),
                None,
                &mut dp_sess,
                2_000,
            )
            .unwrap();
        drop(dp_sess);

        let (dp_sess2, _) = DataOpsSession::resume(
            &dp_run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let wo_res = SwarmRoundCoordinator::restore_weights_only(
            dp_cfg,
            LinearModel::new(2, 1).unwrap(),
            &dp_sess2,
            &strict_policy,
        );
        assert!(
            matches!(wo_res, Err(RoundError::ResumeStateMismatch(_))),
            "restore_weights_only must reject bundle with DP budget history"
        );
        drop(dp_sess2);

        // Part 2: LoRA commits atomic CAS head, persists `equivocated_peers`, and bars equivocator across LoRA & FedAsync!
        let lora_run_id = RunId::from_bytes([0xD3; 16]);
        let mut lora_sess = DataOpsSession::create(
            base.join("lora_run"),
            lora_run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let lora_run_dir = lora_sess.sink().bundle().run_dir().to_path_buf();
        let lora_cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id, p_bad.peer_id]
                .into_iter()
                .collect(),
            min_quorum: 2,
            max_staleness: 1,
            max_clock_skew_secs: 60,
        };
        let mut lora_coord = SwarmRoundCoordinator::initialize(
            lora_run_id,
            lora_cfg.clone(),
            linear_model_3_1(&[1.0, 2.0, 0.5, 0.25]),
            &mut lora_sess,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer.clone());

        let s_bad = p_bad.establish_session(&mut lora_coord, 1, 0xB1, 100);
        let pair1 = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![1.0, 0.0],
            vec![2.0, 0.0],
        )
        .unwrap();
        let pair2 = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![0.0, 1.0],
            vec![0.0, 2.0],
        )
        .unwrap();

        // Trigger equivocation from `p_bad` on Round 1 (two conflicting LoRA submissions):
        verify_lora_delivery(&mut lora_coord, &p_bad, s_bad, 1, 1, 100, &pair1).unwrap();
        assert!(matches!(
            verify_lora_delivery(&mut lora_coord, &p_bad, s_bad, 1, 2, 100, &pair2).unwrap_err(),
            RoundError::EquivocationRejected { sender, round_id: 1 } if sender == p_bad.peer_id
        ));

        let s1 = p1.establish_session(&mut lora_coord, 1, 0xB2, 100);
        let s2 = p2.establish_session(&mut lora_coord, 1, 0xB3, 100);
        let v1 = verify_lora_delivery(&mut lora_coord, &p1, s1, 1, 1, 100, &pair1).unwrap();
        let v2 = verify_lora_delivery(&mut lora_coord, &p2, s2, 1, 1, 100, &pair2).unwrap();
        let mut base_w = vec![0.5f32; 4];
        lora_coord
            .aggregate_lora_cohort_verified_round(
                &[v1, v2],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 8,
                },
                &FedAvg,
                Some(&mut base_w),
                1.0,
                &mut lora_sess,
                2_000,
            )
            .unwrap();
        assert_eq!(lora_coord.current_round(), 2);

        // Resume strictly from the atomic CAS checkpoint written by `aggregate_lora_cohort_verified_round`:
        drop(lora_sess);
        let (mut lora_sess2, _) = DataOpsSession::resume(
            &lora_run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut resumed_lora = SwarmRoundCoordinator::resume_exact_training_state_with_signer::<
            SgdOptimizer<LinearModel, 16>,
        >(
            lora_cfg,
            LinearModel::new(3, 1).unwrap(),
            None,
            &lora_sess2,
            &strict_policy,
            Some(signer.clone()),
        )
        .unwrap();
        assert_eq!(resumed_lora.current_round(), 2);
        assert_eq!(resumed_lora.equivocated_count(), 1);
        assert_eq!(
            resumed_lora.model().parameters(),
            base_w.as_slice(),
            "H-05: resumed CAS checkpoint must contain exact merged LoRA weights"
        );

        // Resumed coordinator blocks already-equivocated `p_bad` immediately at `register_session_challenge_v2` (`M-04`)!
        let bad_challenge = SessionHandshakeChallengeV2 {
            swarm_instance_id: resumed_lora.swarm_instance_id(),
            run_id: *resumed_lora.run_id().as_bytes(),
            policy_digest: resumed_lora.context_policy_digest(),
            receiver_peer: resumed_lora.coordinator_peer_id(),
            sender_peer: p_bad.peer_id,
            requested_epoch: 2,
            initial_sequence: 0,
            receiver_nonce: [0xB4; 32],
            issued_at_secs: 120,
        };
        assert!(matches!(
            resumed_lora.register_session_challenge_v2(bad_challenge),
            Err(RoundError::EquivocationRejected { sender, round_id: 2 }) if sender == p_bad.peer_id
        ));

        // Verify a pre-onboarded peer that equivocates in Round 2 is ALSO blocked in BOTH LoRA Stage B and FedAsync:
        let s1_r2 = p1.establish_session(&mut resumed_lora, 2, 0xB5, 120);
        verify_lora_delivery(&mut resumed_lora, &p1, s1_r2, 2, 1, 120, &pair1).unwrap();
        assert!(matches!(
            verify_lora_delivery(&mut resumed_lora, &p1, s1_r2, 2, 2, 120, &pair2).unwrap_err(),
            RoundError::EquivocationRejected { sender, round_id: 2 } if sender == p1.peer_id
        ));
        let prepared_bad_lora = resumed_lora
            .prepare_verified_delivery(
                &p1.build_lora_delivery(
                    &resumed_lora,
                    s1_r2,
                    2,
                    3,
                    120,
                    2,
                    resumed_lora.parent_digest(),
                    &pair1,
                ),
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                120,
            )
            .unwrap();
        assert!(matches!(
            resumed_lora
                .expected_round_context()
                .validate_lora_submission(prepared_bad_lora)
                .unwrap_err(),
            RoundError::EquivocationRejected { sender, round_id: 2 } if sender == p1.peer_id
        ));

        resumed_lora
            .enable_fedasync(
                FedAsyncStalenessDescriptorV1 {
                    base_alpha: 0.4,
                    max_staleness_rounds: 1,
                    polynomial_decay_exponent: 0.5,
                },
                0,
                None,
            )
            .unwrap();
        let stale_anchor = *resumed_lora.historical_digests.get(&1).unwrap();
        let bad_fedasync = p1.build_dense_delivery(
            &resumed_lora,
            s1_r2,
            2,
            4,
            120,
            1,
            stale_anchor,
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1, 0.1],
            0,
        );
        assert!(matches!(
            resumed_lora
                .step_fedasync_verified_delivery(
                    &bad_fedasync,
                    DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                    120,
                    1.0,
                    &mut lora_sess2,
                    3_000,
                )
                .unwrap_err(),
            RoundError::EquivocationRejected { sender, .. } if sender == p1.peer_id
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st15_sparse_begin_bumps_generation_and_preserves_unsampled_cclip_center() {
        use swarm_torch_core::aggregation::RobustAggregation;
        use swarm_torch_core::compression::SharedSeedResidualCompressor;
        use swarm_torch_core::crypto::{KeyPair, MessageAuth};
        use swarm_torch_models::optim::SgdOptimizer;

        let base = temp_dir("st15_sparse_gen_and_cclip");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let run_id = RunId::from_bytes([0xD4; 16]);
        let signer = KeyPair::from_seed([0xD5; 32]).unwrap();
        let beacon_auth = MessageAuth::new(KeyPair::from_seed([0xD6; 32]).unwrap());

        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();

        let p1 = TestPeer::new(71);
        let p2 = TestPeer::new(72);
        let cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::CenteredClipping {
                tau: 10.0,
                max_iterations: 2,
            },
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            cfg,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer);
        // Seed an asymmetric non-zero prior cclip_center directly to verify sparse preservation.
        let initial_center = vec![11.0f32, 22.0f32, 33.0f32];
        coord.cclip_center = Some(initial_center.clone());

        let gen_before_begin = coord.coordinator_generation;
        let pre_begin_ctx = coord.expected_round_context();
        let s1 = p1.establish_session(&mut coord, 1, 0xC1, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xC2, 100);

        let ctx = coord
            .begin_sparse_round_v1(
                1,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
                SparseBeaconPolicyV1::Ed25519TranscriptBeacon {
                    beacon_public_key: *beacon_auth.key_pair().public_key(),
                },
            )
            .unwrap();
        assert_eq!(coord.coordinator_generation, gen_before_begin + 1);
        let stale_gen_ctx = coord.expected_round_context();
        coord.set_bucketing(None).unwrap();
        assert_eq!(coord.coordinator_generation, gen_before_begin + 2);
        let ctx_digest = ctx.context_digest().unwrap();

        let c1 = SharedSeedResidualCompressor::new(3, 1).unwrap();
        let c2 = SharedSeedResidualCompressor::new(3, 1).unwrap();
        let (u1, comm1) = c1.prepare_pre_seed_vector(&[0.5, 0.5, 0.5]).unwrap();
        let (u2, comm2) = c2.prepare_pre_seed_vector(&[0.5, 0.5, 0.5]).unwrap();

        // Pre-`begin_sparse_round_v1` context lacks active sparse snapshot -> rejected!
        // And post-begin context captured before a generation bump fails Stage C with StaleCoordinatorGeneration!
        let comm1_bytes = build_sparse_commitment_delivery(
            &p1,
            &coord,
            s1,
            1,
            1,
            100,
            &SharedSeedCommitmentMessageV1 {
                context_digest: ctx_digest,
                commitment: comm1,
            },
        );
        let prepared1_pre = coord
            .prepare_verified_delivery(&comm1_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        assert!(pre_begin_ctx
            .validate_sparse_commitment_submission(prepared1_pre)
            .is_err());

        let prepared1_stale = coord
            .prepare_verified_delivery(&comm1_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let stale_gen_validated = stale_gen_ctx
            .validate_sparse_commitment_submission(prepared1_stale)
            .unwrap();
        assert!(matches!(
            coord.commit_sparse_commitment_submission(stale_gen_validated),
            Err(RoundError::StaleCoordinatorGeneration { .. })
        ));

        // Fresh context succeeds cleanly for p1 & p2:
        coord
            .submit_sparse_commitment_delivery(&comm1_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let comm2_bytes = build_sparse_commitment_delivery(
            &p2,
            &coord,
            s2,
            1,
            1,
            100,
            &SharedSeedCommitmentMessageV1 {
                context_digest: ctx_digest,
                commitment: comm2,
            },
        );
        coord
            .submit_sparse_commitment_delivery(&comm2_bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();

        let root =
            compute_commitments_root_v1(&ctx_digest, &[(p1.peer_id, comm1), (p2.peer_id, comm2)])
                .unwrap();
        let beacon_r = [0x88u8; 32];
        let sig = SparseBeaconPolicyV1::sign_transcript_beacon(
            &beacon_auth,
            &ctx_digest,
            &root,
            &beacon_r,
        );
        let (_root_out, shared_seed) = coord
            .finalize_sparse_commitments_with_beacon(&SparseBeaconRevealV1 {
                beacon_r,
                signature: Some(*sig.as_bytes()),
            })
            .unwrap();

        let (pl1, op1) = comm1
            .open_for_seed(
                &u1,
                1,
                shared_seed,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
            )
            .unwrap();
        let sampled_idx =
            swarm_torch_core::compression::sample_shared_indices_v1(3, 1, &shared_seed).unwrap()[0]
                as usize;
        let (pl2, op2) = comm2
            .open_for_seed(
                &u2,
                1,
                shared_seed,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
            )
            .unwrap();
        for (peer, sid, pl, op) in [(&p1, s1, pl1, op1), (&p2, s2, pl2, op2)] {
            let wire = build_sparse_opening_delivery(
                peer,
                &coord,
                sid,
                1,
                2,
                100,
                &SharedSeedOpeningMessageV1 {
                    context_digest: ctx_digest,
                    commitments_root: root,
                    shared_round_seed: shared_seed,
                    payload: pl,
                    openings: op,
                },
            );
            coord
                .submit_sparse_opening_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }

        coord
            .finalize_sparse_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut session,
                2_000,
            )
            .unwrap();

        let next_center = coord.cclip_center.as_ref().unwrap();
        for idx in 0..3 {
            if idx != sampled_idx {
                assert_eq!(
                    next_center[idx], initial_center[idx],
                    "unsampled cclip_center[{idx}] must stay untouched across sparse round"
                );
            }
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st15_generation_overflow_lora_nonfinite_merge_and_missing_dp_profile_fail_closed() {
        use swarm_torch_core::aggregation::{FedAvg, RobustAggregation};
        use swarm_torch_core::compression::SharedSeedScalingProfile;
        use swarm_torch_core::crypto::KeyPair;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::lora::{LoraAdapterPairV1, LoraAggregationModeV1};
        use swarm_torch_models::optim::SgdOptimizer;
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let base = temp_dir("st15_gen_overflow_and_dp_mismatch");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let run_id = RunId::from_bytes([0xD7; 16]);
        let signer = KeyPair::from_seed([0xD8; 32]).unwrap();

        let p1 = TestPeer::new(81);
        let p2 = TestPeer::new(82);
        let cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };

        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir = session.sink().bundle().run_dir().to_path_buf();

        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            cfg.clone(),
            linear_model_3_1(&[1.0, 2.0, 0.5, 0.25]),
            &mut session,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer.clone());

        // 1. LoRA base_weights_to_merge with NaN/Inf fails closed before round advances or mutates weights.
        let s1 = p1.establish_session(&mut coord, 1, 0xE1, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xE2, 100);
        let pair = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![1.0, 0.0],
            vec![0.5, 0.0],
        )
        .unwrap();
        let v1 = verify_lora_delivery(&mut coord, &p1, s1, 1, 1, 100, &pair).unwrap();
        let v2 = verify_lora_delivery(&mut coord, &p2, s2, 1, 1, 100, &pair).unwrap();
        let mut nan_base = vec![f32::NAN, 1.0, 1.0, 1.0];
        let err_nan = coord
            .aggregate_lora_cohort_verified_round(
                &[v1, v2],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 4,
                },
                &FedAvg,
                Some(&mut nan_base),
                1.0,
                &mut session,
                1_500,
            )
            .unwrap_err();
        assert!(matches!(
            err_nan,
            RoundError::Aggregation(CoreError::NanDetected)
        ));
        assert_eq!(coord.current_round(), 1);
        assert!(nan_base[0].is_nan());

        // 2. Generation overflow guards on set_bucketing, begin_sparse_round_v1, configure_dp_accountant_with_policy,
        //    and with_coordinator_identity must fail closed without mutating state.
        coord.lora_admitted_digests.clear();
        coord.coordinator_generation = u64::MAX;
        assert!(matches!(
            coord.set_bucketing(Some(BucketingConfig {
                bucket_size: 2,
                byzantine_count: 0,
                round_seed: [0x11; 32],
                remainder_policy: BucketRemainderPolicy::StrictExactMultiple,
            })),
            Err(RoundError::CoordinatorGenerationOverflow {
                generation: u64::MAX
            })
        ));
        assert!(coord.bucketing.is_none());

        assert!(matches!(
            coord.begin_sparse_round_v1(
                1,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
                SparseBeaconPolicyV1::PrecommittedHashLock {
                    commitment_digest: [0x22; 32]
                },
            ),
            Err(RoundError::CoordinatorGenerationOverflow {
                generation: u64::MAX
            })
        ));
        assert!(coord.sparse_round.is_none());

        assert!(matches!(
            coord.configure_dp_accountant_with_policy(
                &run_dir,
                DpMechanismProfileV1 {
                    unit: DpUnitV1::ClientLevel,
                    adjacency: DpAdjacencyV1::AddRemoveOne,
                    clipping_radius_tau: 1.0,
                    noise_multiplier: 1.5,
                    target_delta: 1e-5,
                    max_epsilon: 10.0,
                    conversion_formula: DpConversionFormulaV1::Balle2020Tight,
                    classification:
                        PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
                },
                &TrustPolicy::LegacyPermissive,
            ),
            Err(RoundError::CoordinatorGenerationOverflow {
                generation: u64::MAX
            })
        ));
        assert!(coord.dp_accountant().is_none());

        assert!(matches!(
            coord.with_coordinator_identity([0x33; 16], PeerId::new([0x44; 32])),
            Err(RoundError::CoordinatorGenerationOverflow {
                generation: u64::MAX
            })
        ));

        // 3. Signed manifest committing dp/ledger.ndjson while CoordinatorResumeStateV2 omits dp_profile
        //    MUST fail closed in resume_exact_training_state (`ResumeStateMismatch`).
        let mismatch_base = base.join("mismatch_run");
        fs::create_dir_all(&mismatch_base).unwrap();
        let m_run_id = RunId::from_bytes([0xD9; 16]);
        let mut m_sess = DataOpsSession::create(
            &mismatch_base,
            m_run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let m_run_dir = m_sess.sink().bundle().run_dir().to_path_buf();
        let _m_coord = SwarmRoundCoordinator::initialize(
            m_run_id,
            cfg.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut m_sess,
            1_000,
        )
        .unwrap();
        let dp_prof = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 10.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
        };
        let mut acc = swarm_torch_core::dp::RdpAccountantV1::new(dp_prof).unwrap();
        m_sess
            .sink()
            .pre_release_debit_dp_accountant(
                m_run_id,
                1,
                &"00".repeat(32),
                &mut acc,
                1.0,
                0.5,
                1_100,
            )
            .unwrap();
        drop(m_sess);

        let m_bundle = RunArtifactBundle::open(&m_run_dir).unwrap();
        let m_manifest = finalize_signed(&m_bundle, &signer).unwrap();
        let m_manifest_sha = {
            use sha2::Digest;
            crate::artifacts::hex_lower(&sha2::Sha256::digest(
                serde_json::to_vec_pretty(&m_manifest).unwrap(),
            ))
        };
        let mut m_head = crate::artifacts::read_committed_head_v1(&m_run_dir).unwrap();
        m_head.manifest_sha256 = m_manifest_sha;
        with_lock(&m_run_dir, |cap| {
            crate::artifacts::write_committed_head_v1(cap, &m_run_dir, &m_head)
        })
        .unwrap();

        let (m_sess2, _) = DataOpsSession::resume(
            &m_run_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let res = SwarmRoundCoordinator::resume_exact_training_state::<SgdOptimizer<LinearModel, 16>>(
            cfg,
            LinearModel::new(2, 1).unwrap(),
            None,
            &m_sess2,
            &TrustPolicy::strict_with_key(*signer.public_key()),
        );
        assert!(
            matches!(res, Err(RoundError::ResumeStateMismatch(_))),
            "manifest listing dp/ledger.ndjson without dp_profile must fail closed"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st15_fedasync_clears_round_admitted_reports_equivocated_and_canonicalizes_neg_zero_while_dp_rejects_missing_head(
    ) {
        use swarm_torch_core::aggregation::{FedAsyncStalenessDescriptorV1, RobustAggregation};
        use swarm_torch_core::crypto::KeyPair;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::optim::SgdOptimizer;
        use swarm_torch_net::gossip::PayloadKindV1;

        let base = temp_dir("st15_fedasync_clear_negzero_dp_head");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let signer = KeyPair::from_seed([0xE1; 32]).unwrap();
        let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());

        let p1 = TestPeer::new(81);
        let p2 = TestPeer::new(82);
        let run_id = RunId::from_bytes([0xE2; 16]);
        let mut sess = DataOpsSession::create(
            base.join("run1"),
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir = sess.sink().bundle().run_dir().to_path_buf();
        let cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 1,
            max_staleness: 2,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            cfg.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut sess,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer);
        coord
            .enable_fedasync(
                FedAsyncStalenessDescriptorV1 {
                    base_alpha: 0.5,
                    max_staleness_rounds: 2,
                    polynomial_decay_exponent: 0.5,
                },
                0,
                None,
            )
            .unwrap();

        let s1 = p1.establish_session(&mut coord, 1, 0x11, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0x12, 100);

        // 1. Canonical `-0.0` vs `+0.0` in Dense delivery from p1 MUST treat duplicate as idempotent (not equivocation)!
        let d_pos_zero = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.5, 0.0, -1.0],
            0,
        );
        let d_neg_zero = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            2,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.5, -0.0, -1.0],
            0,
        );
        coord
            .submit_verified_delivery(&d_pos_zero, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        assert_eq!(
            coord
                .submit_verified_delivery(&d_neg_zero, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap(),
            SubmissionDecision::DuplicateIdempotentAck
        );

        // 2. Make p2 equivocate in Round 1, then prove Stage C Dense also rejects p2 BEFORE consuming seq 3!
        let p2_a = p2.build_dense_delivery(
            &coord,
            s2,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        let p2_b = p2.build_dense_delivery(
            &coord,
            s2,
            1,
            2,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[9.0, 9.0, 9.0],
            0,
        );
        coord
            .submit_verified_delivery(&p2_a, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        assert!(matches!(
            coord
                .submit_verified_delivery(&p2_b, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap_err(),
            RoundError::EquivocationRejected { sender, round_id: 1 } if sender == p2.peer_id
        ));

        let p2_stage_c = p2.build_dense_delivery(
            &coord,
            s2,
            1,
            3,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.2, 0.2, 0.2],
            0,
        );
        let prep_p2 = coord
            .prepare_verified_delivery(&p2_stage_c, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        assert!(matches!(
            coord
                .expected_round_context()
                .validate_sync_submission(prep_p2),
            Err(RoundError::EquivocationRejected { sender, round_id: 1 }) if sender == p2.peer_id
        ));

        // 3. While dense round-1 submission from p1 is still uncommitted in `admitted`, FedAsync
        //    step MUST fail closed (`17B-3b` dense/LoRA/Sparse vs FedAsync mutual exclusion).
        let r0_anchor = *coord.historical_digests.get(&0).unwrap();
        let fa_blocked = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            3,
            100,
            0,
            r0_anchor,
            PayloadKindV1::ModelDeltaV1,
            &[0.2, 0.2, 0.2],
            0,
        );
        assert!(matches!(
            coord.step_fedasync_verified_delivery(
                &fa_blocked,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1.0,
                &mut sess,
                1_900,
            ),
            Err(RoundError::InvalidWirePayload(_))
        ));

        // Finalize Round 1 cleanly so `admitted` is drained, then execute FedAsync step on anchor
        // round 0 from honest p1 -> advances to Round 3 and preserves p2 in `equivocated_peers`!
        coord
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut sess,
                1_950,
            )
            .unwrap();
        assert_eq!(coord.current_round(), 2);

        let fa_bytes = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            4,
            100,
            0,
            r0_anchor,
            PayloadKindV1::ModelDeltaV1,
            &[0.2, 0.2, 0.2],
            0,
        );
        let (_outcome, fa_summary) = coord
            .step_fedasync_verified_delivery(
                &fa_bytes,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1.0,
                &mut sess,
                2_000,
            )
            .unwrap();
        assert_eq!(fa_summary.equivocated_peers, vec![p2.peer_id]);
        assert_eq!(coord.current_round(), 3);

        let p1_r3 = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            5,
            101,
            3,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[-0.1, 0.3, 0.2],
            0,
        );
        coord
            .submit_verified_delivery(&p1_r3, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 101)
            .unwrap();
        coord
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut sess,
                2_100,
            )
            .unwrap();

        // 4. Deleting `checkpoints/committed_head.json` MUST make `configure_dp_accountant_with_policy` fail closed!
        fs::remove_file(run_dir.join(crate::artifacts::COMMITTED_HEAD_REL_PATH)).unwrap();
        let dp_prof = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 10.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
        };
        assert!(coord
            .configure_dp_accountant_with_policy(&run_dir, dp_prof, &strict_policy)
            .is_err());
        assert!(coord
            .configure_dp_accountant_with_policy(
                &run_dir,
                dp_prof,
                &TrustPolicy::Strict {
                    trusted_public_keys: strict_policy_keys(&strict_policy),
                    expected_run_id: Some(run_id),
                    min_signed_unix_nanos: None,
                },
            )
            .is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st15_configure_dp_accountant_rejects_missing_legacy_symlink_corrupt_head_and_wrong_run_id() {
        use swarm_torch_core::aggregation::RobustAggregation;
        use swarm_torch_core::crypto::KeyPair;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };

        let base = temp_dir("st15_dp_head_fail_closed_all_modes");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let signer = KeyPair::from_seed([0xF1; 32]).unwrap();
        let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());
        let p1 = TestPeer::new(91);
        let cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id].into_iter().collect(),
            min_quorum: 1,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let dp_prof = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 10.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
        };

        let run_a = RunId::from_bytes([0xF2; 16]);
        let mut sess_a = DataOpsSession::create(
            base.join("a"),
            run_a,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir_a = sess_a.sink().bundle().run_dir().to_path_buf();
        let mut coord_a = SwarmRoundCoordinator::initialize(
            run_a,
            cfg.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut sess_a,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer.clone());

        // Create a second valid signed bundle for a different run_id (`run_b`).
        let run_b = RunId::from_bytes([0xF3; 16]);
        let mut sess_b = DataOpsSession::create(
            base.join("b"),
            run_b,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir_b = sess_b.sink().bundle().run_dir().to_path_buf();
        let mut coord_b = SwarmRoundCoordinator::initialize(
            run_b,
            cfg,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut sess_b,
            1_000,
        )
        .unwrap()
        .with_manifest_signer(signer.clone());
        let sb = p1.establish_session(&mut coord_b, 1, 0x77, 100);
        let b_msg = p1.build_dense_delivery(
            &coord_b,
            sb,
            1,
            1,
            100,
            1,
            coord_b.parent_digest(),
            swarm_torch_net::gossip::PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1],
            0,
        );
        coord_b
            .submit_verified_delivery(&b_msg, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        coord_b
            .finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut sess_b,
                2_000,
            )
            .unwrap();

        // 1. Passing run_dir_b to coord_a MUST fail closed with RunIdMismatch!
        assert!(matches!(
            coord_a.configure_dp_accountant_with_policy(&run_dir_b, dp_prof, &strict_policy),
            Err(RoundError::RunIdMismatch { expected, got }) if expected == run_a && got == run_b
        ));

        // 2. Corrupt committed_head.json MUST fail closed under both Strict and LegacyPermissive!
        let head_path_a = run_dir_a.join(crate::artifacts::COMMITTED_HEAD_REL_PATH);
        let orig_head = fs::read(&head_path_a).unwrap();
        fs::write(&head_path_a, b"{not-valid-json").unwrap();
        assert!(coord_a
            .configure_dp_accountant_with_policy(&run_dir_a, dp_prof, &strict_policy)
            .is_err());
        assert!(coord_a
            .configure_dp_accountant(&run_dir_a, dp_prof)
            .is_err());

        // 3. Symlinked committed_head.json MUST fail closed under both Strict and LegacyPermissive!
        let outside_head = base.join("outside_head.json");
        fs::write(&outside_head, &orig_head).unwrap();
        fs::remove_file(&head_path_a).unwrap();
        #[cfg(unix)]
        let sym_ok = std::os::unix::fs::symlink(&outside_head, &head_path_a).is_ok();
        #[cfg(windows)]
        let sym_ok = std::os::windows::fs::symlink_file(&outside_head, &head_path_a).is_ok();
        if sym_ok {
            assert!(coord_a
                .configure_dp_accountant_with_policy(&run_dir_a, dp_prof, &strict_policy)
                .is_err());
            assert!(coord_a
                .configure_dp_accountant(&run_dir_a, dp_prof)
                .is_err());
            let _ = fs::remove_file(&head_path_a);
        }

        // 4. Missing committed_head.json MUST ALSO fail closed under LegacyPermissive (`configure_dp_accountant`)!
        assert!(coord_a
            .configure_dp_accountant(&run_dir_a, dp_prof)
            .is_err());
        assert!(coord_a.dp_accountant().is_none());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn st15_lora_and_sparse_opening_canonicalize_neg_zero_without_false_equivocation() {
        use swarm_torch_core::aggregation::RobustAggregation;
        use swarm_torch_core::compression::SharedSeedResidualCompressor;
        use swarm_torch_models::lora::LoraAdapterPairV1;
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let base = temp_dir("st15_lora_sparse_neg_zero");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let p1 = TestPeer::new(92);
        let p2 = TestPeer::new(93);
        let cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::ModelDeltaV1 {
                server_learning_rate: 1.0,
            },
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };

        // 1. LoRA `-0.0` vs `+0.0` must produce identical `canonical_payload_digest` and idempotent admission.
        let run_lora = RunId::from_bytes([0xF4; 16]);
        let mut sess_lora = DataOpsSession::create(
            base.join("lora"),
            run_lora,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut coord_lora = SwarmRoundCoordinator::initialize(
            run_lora,
            cfg.clone(),
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut sess_lora,
            1_000,
        )
        .unwrap();
        let s1_lora = p1.establish_session(&mut coord_lora, 1, 0x01, 100);
        let pair_pos = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![1.0, 0.0],
            vec![0.5, 0.0],
        )
        .unwrap();
        let pair_neg = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![1.0, -0.0],
            vec![0.5, -0.0],
        )
        .unwrap();
        verify_lora_delivery(&mut coord_lora, &p1, s1_lora, 1, 1, 100, &pair_pos).unwrap();
        verify_lora_delivery(&mut coord_lora, &p1, s1_lora, 1, 2, 100, &pair_neg).unwrap();
        assert_eq!(coord_lora.equivocated_count(), 0);

        // 2. SparseOpening `-0.0` vs `+0.0` must produce identical `canonical_payload_digest` and return `DuplicateIdempotentAck`.
        let run_sp = RunId::from_bytes([0xF5; 16]);
        let mut sess_sp = DataOpsSession::create(
            base.join("sparse"),
            run_sp,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut coord_sp = SwarmRoundCoordinator::initialize(
            run_sp,
            cfg,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut sess_sp,
            1_000,
        )
        .unwrap();
        let s1 = p1.establish_session(&mut coord_sp, 1, 0x02, 100);
        let s2 = p2.establish_session(&mut coord_sp, 1, 0x03, 100);
        let beacon_r = [0x66u8; 32];
        let ctx = coord_sp
            .begin_sparse_round_v1(
                2,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
                SparseBeaconPolicyV1::PrecommittedHashLock {
                    commitment_digest: SparseBeaconPolicyV1::precommit_digest(
                        &coord_sp.swarm_instance_id(),
                        run_sp,
                        1,
                        &beacon_r,
                    ),
                },
            )
            .unwrap();
        let ctx_digest = ctx.context_digest().unwrap();
        let c1 = SharedSeedResidualCompressor::new(3, 2).unwrap();
        let c2 = SharedSeedResidualCompressor::new(3, 2).unwrap();
        let (u1, comm1) = c1.prepare_pre_seed_vector(&[0.5, 0.0, 0.0]).unwrap();
        let (_u2, comm2) = c2.prepare_pre_seed_vector(&[0.5, 0.0, 0.0]).unwrap();
        coord_sp
            .submit_sparse_commitment_delivery(
                &build_sparse_commitment_delivery(
                    &p1,
                    &coord_sp,
                    s1,
                    1,
                    1,
                    100,
                    &SharedSeedCommitmentMessageV1 {
                        context_digest: ctx_digest,
                        commitment: comm1,
                    },
                ),
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
            )
            .unwrap();
        coord_sp
            .submit_sparse_commitment_delivery(
                &build_sparse_commitment_delivery(
                    &p2,
                    &coord_sp,
                    s2,
                    1,
                    1,
                    100,
                    &SharedSeedCommitmentMessageV1 {
                        context_digest: ctx_digest,
                        commitment: comm2,
                    },
                ),
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
            )
            .unwrap();
        let (root, seed) = coord_sp
            .finalize_sparse_commitments_with_beacon(&SparseBeaconRevealV1 {
                beacon_r,
                signature: None,
            })
            .unwrap();
        let (pl_pos, op_pos) = comm1
            .open_for_seed(&u1, 2, seed, SharedSeedScalingProfile::ScaledUnbiasedV1)
            .unwrap();
        let mut pl_neg = pl_pos.clone();
        for v in &mut pl_neg.values {
            if *v == 0.0 {
                *v = -0.0;
            }
        }
        let msg_pos = SharedSeedOpeningMessageV1 {
            context_digest: ctx_digest,
            commitments_root: root,
            shared_round_seed: seed,
            payload: pl_pos,
            openings: op_pos.clone(),
        };
        let msg_neg = SharedSeedOpeningMessageV1 {
            context_digest: ctx_digest,
            commitments_root: root,
            shared_round_seed: seed,
            payload: pl_neg,
            openings: op_pos,
        };
        let w_pos = build_sparse_opening_delivery(&p1, &coord_sp, s1, 1, 2, 100, &msg_pos);
        let w_neg = build_sparse_opening_delivery(&p1, &coord_sp, s1, 1, 3, 100, &msg_neg);
        coord_sp
            .submit_sparse_opening_delivery(&w_pos, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        assert_eq!(
            coord_sp
                .submit_sparse_opening_delivery(&w_neg, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap(),
            SubmissionDecision::DuplicateIdempotentAck
        );

        let _ = fs::remove_dir_all(&base);
    }

    fn strict_policy_keys(p: &TrustPolicy) -> Vec<[u8; 32]> {
        match p {
            TrustPolicy::Strict {
                trusted_public_keys,
                ..
            } => trusted_public_keys.clone(),
            TrustPolicy::LegacyPermissive => Vec::new(),
        }
    }

    #[test]
    fn wave16b3_certified_dp_fedavg_enforces_config_mutual_exclusion_and_one_shot_poisson_cohort() {
        use swarm_torch_core::aggregation::{
            BucketRemainderPolicy, BucketingConfig, FedAsyncStalenessDescriptorV1,
        };
        use swarm_torch_core::compression::SharedSeedScalingProfile;
        use swarm_torch_core::crypto::CryptoError;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::lora::LoraAdapterPairV1;
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let base = temp_dir("wave16b3_dp_mutex");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0xC1; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir = session.sink().bundle().run_dir().to_path_buf();

        let p1 = TestPeer::new(1);
        let p2 = TestPeer::new(2);
        let p3 = TestPeer::new(3);
        let p4 = TestPeer::new(4);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id, p3.peer_id, p4.peer_id]
                .into_iter()
                .collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config.clone(),
            linear_model_2_1(&[0.0, 1.0, 1.0]),
            &mut session,
            1_000,
        )
        .unwrap();

        let cert_profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.25,
            target_delta: 1e-5,
            max_epsilon: 20.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
        };

        // 1. Experimental profile rejected by configure_certified_dp_fedavg
        let mut exp_profile = cert_profile;
        exp_profile.classification =
            PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly;
        assert!(matches!(
            coord.configure_certified_dp_fedavg(&run_dir, exp_profile, 0.5),
            Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
            ))
        ));

        // 2. ExampleLevel unit rejected by configure_certified_dp_fedavg
        let mut ex_unit_profile = cert_profile;
        ex_unit_profile.unit = DpUnitV1::ExampleLevel;
        assert!(matches!(
            coord.configure_certified_dp_fedavg(&run_dir, ex_unit_profile, 0.5),
            Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
            ))
        ));

        // 3. Expected denominator m = q * N < 1.0 rejected (q = 0.2 * 4 = 0.8 < 1.0)
        assert!(matches!(
            coord.configure_certified_dp_fedavg(&run_dir, cert_profile, 0.2),
            Err(RoundError::PrivacyBudget(
                CryptoError::InvalidPrivacyParameter
            ))
        ));

        // 4. Configure certified DpFedAvgV1 with q = 0.5 (m = 0.5 * 4 = 2.0 >= 1.0)
        assert!(!coord.supports_certified_differential_privacy());
        coord
            .configure_certified_dp_fedavg(&run_dir, cert_profile, 0.5)
            .unwrap();
        assert!(coord.supports_certified_differential_privacy());
        assert_eq!(coord.dp_certified_subsampling_q(), Some(0.5));
        assert!(coord
            .dp_accountant()
            .unwrap()
            .guarantees_differential_privacy());

        // 5. Bidirectional fail-closed mutual exclusion once certified DP is active
        assert!(matches!(
            coord.set_bucketing(Some(BucketingConfig {
                bucket_size: 2,
                byzantine_count: 0,
                round_seed: [0x11; 32],
                remainder_policy: BucketRemainderPolicy::StrictExactMultiple,
            })),
            Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
            ))
        ));
        assert!(matches!(
            coord.enable_fedasync(
                FedAsyncStalenessDescriptorV1 {
                    base_alpha: 0.5,
                    max_staleness_rounds: 2,
                    polynomial_decay_exponent: 0.5,
                },
                0,
                Some(1.0)
            ),
            Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
            ))
        ));
        assert!(matches!(
            coord.configure_dp_accountant(&run_dir, exp_profile),
            Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
            ))
        ));
        assert!(matches!(
            coord.begin_sparse_round_v1(
                2,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
                SparseBeaconPolicyV1::PrecommittedHashLock {
                    commitment_digest: [0xAB; 32]
                }
            ),
            Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
            ))
        ));

        let s1 = p1.establish_session(&mut coord, 1, 0xD1, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xD2, 100);
        let s3 = p3.establish_session(&mut coord, 1, 0xD3, 100);
        let s4 = p4.establish_session(&mut coord, 1, 0xD4, 100);
        let sessions = [
            (p1.peer_id, &p1, s1),
            (p2.peer_id, &p2, s2),
            (p3.peer_id, &p3, s3),
            (p4.peer_id, &p4, s4),
        ];

        // 6. Missing Poisson sample when q < 1.0 rejected in Stage B/C and finalize_round
        let pre_sample_wire = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.2, 0.3],
            0,
        );
        assert!(matches!(
            coord.submit_verified_delivery(
                &pre_sample_wire,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100
            ),
            Err(RoundError::DpCohortNotSampled { round_id: 1 })
        ));
        assert!(matches!(
            coord.finalize_round(
                &[],
                None::<&mut SgdOptimizer<LinearModel, 16>>,
                None::<&DummyEvaluator>,
                &mut session,
                2_000,
            ),
            Err(RoundError::DpCohortNotSampled { round_id: 1 })
        ));

        // 7. LoRA submission rejected when certified DP is active
        let lora_pair = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![1.0, 0.0],
            vec![2.0, 0.0],
        )
        .unwrap();
        assert!(matches!(
            verify_lora_delivery(&mut coord, &p1, s1, 1, 1, 100, &lora_pair),
            Err(RoundError::Config(
                RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
            ))
        ));

        // 8. One-shot Poisson cohort sampling lock: first call succeeds, second call in same round fails closed!
        let sampled_peers = coord
            .begin_dp_poisson_round_os_rng_v1()
            .unwrap()
            .sampled_peers()
            .clone();
        assert!(matches!(
            coord.begin_dp_poisson_round_os_rng_v1(),
            Err(RoundError::DpCohortAlreadySampled { round_id: 1 })
        ));

        // 9. Any unsampled peer is rejected with DpPeerNotSampled without consuming replay sequence;
        // any sampled peer is admitted cleanly.
        for &(pid, peer_ref, sess_id) in &sessions {
            let wire = peer_ref.build_dense_delivery(
                &coord,
                sess_id,
                1,
                1,
                100,
                1,
                coord.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.2, -0.1, 0.05],
                0,
            );
            let res = coord.submit_verified_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100);
            if sampled_peers.contains(&pid) {
                assert!(matches!(res, Ok(SubmissionDecision::Admitted { .. })));
            } else {
                assert!(matches!(
                    res,
                    Err(RoundError::DpPeerNotSampled {
                        peer,
                        round_id: 1
                    }) if peer == pid
                ));
            }
        }
        assert!(coord.dp_sampled_round_complete());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn wave16b3_certified_dp_fedavg_zero_conditioning_release_telemetry_redaction_and_crash_resume()
    {
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };

        let base = temp_dir("wave16b3_dp_release");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let run_id = RunId::from_bytes([0xC2; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let run_dir = session.sink().bundle().run_dir().to_path_buf();

        let p1 = TestPeer::new(1);
        let p2 = TestPeer::new(2);
        let p3 = TestPeer::new(3);
        let p4 = TestPeer::new(4);
        let config = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id, p3.peer_id, p4.peer_id]
                .into_iter()
                .collect(),
            min_quorum: 3,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            config.clone(),
            linear_model_2_1(&[0.0, 0.0, 0.0]),
            &mut session,
            1_000,
        )
        .unwrap();

        let cert_profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 25.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
        };
        coord
            .configure_certified_dp_fedavg(&run_dir, cert_profile, 0.5)
            .unwrap();

        // Round 1: sample Poisson cohort, but simulate 0 admitted peers (either empty draw or all
        // selected peers dropped out, so admitted_count() == 0 < min_quorum == 3).
        // Zero-conditioning invariant: finalize_round MUST NOT abort on min_quorum; it releases
        // 0 + N_Z(0, sigma_Z^2 I_d) / (B * m) and debits dp/ledger.ndjson!
        coord.begin_dp_poisson_round_os_rng_v1().unwrap();
        assert_eq!(coord.admitted_count(), 0);
        let summary1 = coord
            .finalize_round(
                &[],
                None::<&mut SgdOptimizer<LinearModel, 16>>,
                None::<&DummyEvaluator>,
                &mut session,
                2_000,
            )
            .unwrap();
        assert_eq!(summary1.round_id, 1);
        assert!(summary1.admitted_peers.is_empty());
        assert_eq!(coord.current_round(), 2);
        assert!(coord.dp_active_sampled_cohort().is_none());
        assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 1);

        // Verify external bundle telemetry redaction on disk:
        // 1) dp/ledger.ndjson records verified_mechanism_protected & guarantees_differential_privacy == true
        //    and omits any realized cohort or participant count fields.
        let ledger_entries = crate::artifacts::read_dp_ledger_entries(&run_dir).unwrap();
        assert_eq!(ledger_entries.len(), 1);
        assert_eq!(
            ledger_entries[0].accounting_classification,
            crate::artifacts::VERIFIED_DP_CLASSIFICATION_V1
        );
        assert!(ledger_entries[0].guarantees_differential_privacy);
        let ledger_raw = fs::read_to_string(run_dir.join("dp/ledger.ndjson")).unwrap();
        assert!(!ledger_raw.contains("participant_count"));
        assert!(!ledger_raw.contains("clipped_count"));
        assert!(!ledger_raw.contains("sampled_cohort"));
        assert!(!ledger_raw.contains("admitted_peers"));

        // 2) spans.ndjson and events.ndjson omit "swarmtorch.admitted_peers" and emit
        //    "swarmtorch.dp_mechanism" + "swarmtorch.dp_fixed_denominator".
        let spans_raw = fs::read_to_string(run_dir.join("spans.ndjson")).unwrap();
        assert!(!spans_raw.contains("swarmtorch.admitted_peers"));
        assert!(spans_raw.contains("dp_fedavg_discrete_gaussian_v1"));
        assert!(spans_raw.contains("swarmtorch.dp_fixed_denominator"));
        let events_raw = fs::read_to_string(run_dir.join("events.ndjson")).unwrap();
        assert!(!events_raw.contains("swarmtorch.admitted_peers"));
        assert!(events_raw.contains("dp_fedavg_discrete_gaussian_v1"));

        // 3) datasets/materializations.ndjson omits realized output_rows (rows == None) for checkpoint://round/1.
        let mat_raw = fs::read_to_string(run_dir.join("datasets/materializations.ndjson")).unwrap();
        let mat_record: swarm_torch_core::dataops::MaterializationRecordV2 =
            serde_json::from_str(mat_raw.lines().next().unwrap()).unwrap();
        assert_eq!(mat_record.asset_key, "checkpoint://round/1");
        assert_eq!(mat_record.rows, None);

        // Round 2: crash after pre-release DP debit before manifest finalization (`AfterCasBeforeManifest`).
        coord.begin_dp_poisson_round_os_rng_v1().unwrap();
        coord.set_test_commit_fail_point(CommitFailPoint::AfterCasBeforeManifest);
        let crash_err = coord.finalize_round(
            &[],
            None::<&mut SgdOptimizer<LinearModel, 16>>,
            None::<&DummyEvaluator>,
            &mut session,
            3_000,
        );
        assert!(crash_err.is_err());

        // restore_weights_only must fail closed on certified DP history.
        assert!(matches!(
            SwarmRoundCoordinator::<LinearModel>::restore_weights_only(
                config.clone(),
                linear_model_2_1(&[0.0, 0.0, 0.0]),
                &session,
                &TrustPolicy::LegacyPermissive,
            ),
            Err(RoundError::ResumeStateMismatch(_))
        ));

        // resume_exact_training_state must recover round 1 model head + preserve the non-refundable
        // round 2 pre-release DP debit (committed_rounds == 2)!
        let mut recovered = SwarmRoundCoordinator::<LinearModel>::resume_exact_training_state::<
            SgdOptimizer<LinearModel, 16>,
        >(
            config,
            linear_model_2_1(&[0.0, 0.0, 0.0]),
            None,
            &session,
            &TrustPolicy::LegacyPermissive,
        )
        .unwrap();
        assert!(recovered.supports_certified_differential_privacy());
        assert_eq!(recovered.dp_certified_subsampling_q(), Some(0.5));
        assert_eq!(recovered.current_round(), 2);
        assert_eq!(recovered.dp_accountant().unwrap().committed_rounds(), 2);

        // Retrying round 2 after recovery samples a fresh cohort and charges cumulative round 3!
        recovered.begin_dp_poisson_round_os_rng_v1().unwrap();
        let summary2 = recovered
            .finalize_round(
                &[],
                None::<&mut SgdOptimizer<LinearModel, 16>>,
                None::<&DummyEvaluator>,
                &mut session,
                4_000,
            )
            .unwrap();
        assert_eq!(summary2.round_id, 2);
        assert_eq!(recovered.dp_accountant().unwrap().committed_rounds(), 3);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn wave16b3_adversarial_dp_mutual_exclusion_matrix_replay_preservation_q1_and_tampered_resume()
    {
        use std::collections::BTreeMap;
        use swarm_torch_core::aggregation::{
            BucketRemainderPolicy, BucketingConfig, FedAsyncStalenessDescriptorV1, FedAvg,
        };
        use swarm_torch_core::compression::SharedSeedScalingProfile;
        use swarm_torch_core::crypto::CryptoError;
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::lora::{LoraAdapterPairV1, LoraAggregationModeV1};
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let base = temp_dir("wave16b3_dp_adversarial");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let p1 = TestPeer::new(101);
        let p2 = TestPeer::new(102);
        let cert_profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.5,
            target_delta: 1e-5,
            max_epsilon: 20.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
        };
        let exp_profile = DpMechanismProfileV1 {
            classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
            ..cert_profile
        };

        let make_coord = |subdir: &str,
                          run_byte: u8,
                          cfg: RoundCoordinatorConfig|
         -> (
            DataOpsSession,
            std::path::PathBuf,
            SwarmRoundCoordinator<LinearModel>,
        ) {
            let run_id = RunId::from_bytes([run_byte; 16]);
            let dir = base.join(subdir);
            fs::create_dir_all(&dir).unwrap();
            let mut sess = DataOpsSession::create(
                &dir,
                run_id,
                ArtifactWriteProfile::default(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let rdir = sess.sink().bundle().run_dir().to_path_buf();
            let coord = SwarmRoundCoordinator::initialize(
                run_id,
                cfg,
                linear_model_2_1(&[0.0, 0.0, 0.0]),
                &mut sess,
                1_000,
            )
            .unwrap();
            (sess, rdir, coord)
        };

        let base_cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 1,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };

        // 1. Pre-existing incompatible config / state blocks `configure_certified_dp_fedavg`:
        // 1a. Non-FedAvg aggregation (`Median`)
        {
            let mut cfg = base_cfg.clone();
            cfg.aggregation = RobustAggregation::Median;
            let (_s, rdir, mut c) = make_coord("agg_median", 0xA1, cfg);
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
        }
        // 1b. RegistryCertified weighting policy
        {
            let mut cfg = base_cfg.clone();
            let mut weights = BTreeMap::new();
            weights.insert(p1.peer_id, 10);
            weights.insert(p2.peer_id, 10);
            cfg.weighting_policy = WeightingPolicyV1::RegistryCertified {
                peer_weights: weights,
                max_weight_share: 1.0,
            };
            let (_s, rdir, mut c) = make_coord("reg_cert", 0xA2, cfg);
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
        }
        // 1c. max_staleness > 0
        {
            let mut cfg = base_cfg.clone();
            cfg.max_staleness = 1;
            let (_s, rdir, mut c) = make_coord("stale", 0xA3, cfg);
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
        }
        // 1d. Bucketing active, FedAsync active, Sparse active, experimental DP active, or admitted non-empty
        {
            let (_s, rdir, mut c) = make_coord("pre_bucketing", 0xA4, base_cfg.clone());
            c.set_bucketing(Some(BucketingConfig {
                bucket_size: 2,
                byzantine_count: 0,
                round_seed: [0x11; 32],
                remainder_policy: BucketRemainderPolicy::StrictExactMultiple,
            }))
            .unwrap();
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
        }
        {
            let (_s, rdir, mut c) = make_coord("pre_fedasync", 0xA5, base_cfg.clone());
            c.enable_fedasync(
                FedAsyncStalenessDescriptorV1 {
                    base_alpha: 0.5,
                    max_staleness_rounds: 1,
                    polynomial_decay_exponent: 0.5,
                },
                0,
                None,
            )
            .unwrap();
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
        }
        {
            let (_s, rdir, mut c) = make_coord("pre_sparse", 0xA6, base_cfg.clone());
            c.begin_sparse_round_v1(
                1,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
                SparseBeaconPolicyV1::PrecommittedHashLock {
                    commitment_digest: [0x22; 32],
                },
            )
            .unwrap();
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
        }
        {
            let (_s, rdir, mut c) = make_coord("pre_exp_dp", 0xA7, base_cfg.clone());
            c.configure_dp_accountant(&rdir, exp_profile).unwrap();
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
        }
        {
            let (_s, rdir, mut c) = make_coord("pre_admitted", 0xA8, base_cfg.clone());
            let s1 = p1.establish_session(&mut c, 1, 0x33, 100);
            let wire = p1.build_dense_delivery(
                &c,
                s1,
                1,
                1,
                100,
                1,
                c.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.1, 0.1, 0.1],
                0,
            );
            c.submit_verified_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
        }

        // 2. Invalid noise_multiplier (> 256.0 overflows DP_MAX_DISCRETE_SIGMA_Z_V1) and invalid q bounds:
        {
            let (_s, rdir, mut c) = make_coord("bad_params", 0xA9, base_cfg.clone());
            let mut huge_sigma_prof = cert_profile;
            huge_sigma_prof.noise_multiplier = 300.0;
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, huge_sigma_prof, 1.0),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
            for bad_q in [0.0, -0.5, 1.01, f64::NAN, f64::INFINITY] {
                assert!(matches!(
                    c.configure_certified_dp_fedavg(&rdir, cert_profile, bad_q),
                    Err(RoundError::PrivacyBudget(
                        CryptoError::InvalidPrivacyParameter
                    ))
                ));
            }
            // Generation overflow on configure_certified_dp_fedavg fails closed without mutating state:
            c.coordinator_generation = u64::MAX;
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::CoordinatorGenerationOverflow {
                    generation: u64::MAX
                })
            ));
            assert!(!c.supports_certified_differential_privacy());
        }

        // 3. Once certified DP is active, verify context_policy_digest changes, Stage B/C/finalize
        //    mutual exclusions hold across FedAsync/LoRA/Sparse/transforms, and rejected submissions
        //    do NOT consume replay sequence state!
        {
            let (mut sess, rdir, mut c) = make_coord("post_dp_checks", 0xAA, base_cfg.clone());
            let pre_dp_policy_digest = c.context_policy_digest();
            let s1_pre = p1.establish_session(&mut c, 1, 0x41, 100);
            let pre_dp_wire = p1.build_dense_delivery(
                &c,
                s1_pre,
                1,
                1,
                100,
                1,
                c.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.1, 0.2, 0.3],
                0,
            );

            c.configure_certified_dp_fedavg(&rdir, cert_profile, 0.5)
                .unwrap();
            assert_ne!(c.context_policy_digest(), pre_dp_policy_digest);

            // Re-configuring with a different q or profile fails closed with ResumeStateMismatch:
            assert!(matches!(
                c.configure_certified_dp_fedavg(&rdir, cert_profile, 1.0),
                Err(RoundError::ResumeStateMismatch(_))
            ));

            // Pre-DP signed wire frame fails with ContextPolicyDigestMismatch and does NOT consume sequence 1!
            let prep_old_policy = c
                .prepare_verified_delivery(&pre_dp_wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            assert!(matches!(
                c.expected_round_context()
                    .validate_sync_submission(prep_old_policy),
                Err(RoundError::ContextPolicyDigestMismatch { .. })
            ));

            let s1 = p1.establish_session(&mut c, 2, 0x42, 100);
            let s2 = p2.establish_session(&mut c, 2, 0x43, 100);
            let w1_seq1 = p1.build_dense_delivery(
                &c,
                s1,
                2,
                1,
                100,
                1,
                c.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.1, 0.2, 0.3],
                0,
            );

            // Before `begin_dp_poisson_round_os_rng_v1`:
            // - Sync Stage B rejects with DpCohortNotSampled without consuming seq 1
            // - FedAsync Stage B rejects with UnsupportedCertifiedDifferentialPrivacy
            // - Sparse Stage B (commitment & opening) rejects with UnsupportedCertifiedDifferentialPrivacy
            let prep_for_sync = c
                .prepare_verified_delivery(&w1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            assert!(matches!(
                c.expected_round_context()
                    .validate_sync_submission(prep_for_sync),
                Err(RoundError::DpCohortNotSampled { round_id: 1 })
            ));
            let prep_for_fa = c
                .prepare_verified_delivery(&w1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            assert!(matches!(
                c.expected_round_context()
                    .validate_fedasync_submission(prep_for_fa),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
            let prep_for_sp_comm = c
                .prepare_verified_delivery(&w1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            assert!(matches!(
                c.expected_round_context()
                    .validate_sparse_commitment_submission(prep_for_sp_comm),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
            let prep_for_sp_open = c
                .prepare_verified_delivery(&w1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            assert!(matches!(
                c.expected_round_context()
                    .validate_sparse_opening_submission(prep_for_sp_open),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
            assert!(matches!(
                c.finalize_sparse_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                    &[],
                    None,
                    None,
                    &mut sess,
                    1_500,
                ),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));

            let lora_pair = LoraAdapterPairV1::try_new(
                LoRaAdapterDescriptorV1 {
                    target_module: "q_proj".to_string(),
                    tensor_a_name: "q_proj.lora_A".to_string(),
                    tensor_b_name: "q_proj.lora_B".to_string(),
                    rank: 1,
                    alpha: 1.0,
                },
                2,
                2,
                vec![1.0, 0.0],
                vec![2.0, 0.0],
            )
            .unwrap();
            assert!(matches!(
                c.aggregate_lora_cohort_verified_round(
                    &[],
                    LoraAggregationModeV1::FloraStackingV1 {
                        max_stacked_rank: 4,
                    },
                    &FedAvg,
                    None,
                    0.5,
                    &mut sess,
                    1_500,
                ),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
            let _ = lora_pair;

            // Generation overflow on begin_dp_poisson_round_os_rng_v1 fails closed without sampling:
            let saved_gen = c.coordinator_generation();
            c.coordinator_generation = u64::MAX;
            assert!(matches!(
                c.begin_dp_poisson_round_os_rng_v1(),
                Err(RoundError::CoordinatorGenerationOverflow {
                    generation: u64::MAX
                })
            ));
            assert!(c.dp_active_sampled_cohort().is_none());
            c.coordinator_generation = saved_gen;

            // Sample Poisson cohort for Round 1:
            let sampled_r1 = c
                .begin_dp_poisson_round_os_rng_v1()
                .unwrap()
                .sampled_peers()
                .clone();

            // Non-empty transforms in `finalize_round` fail closed with UnsupportedCertifiedDifferentialPrivacy
            // WITHOUT clearing `dp_active_sampled_cohort` or debiting `dp/ledger.ndjson`!
            let clip_tf = MutatingClipTransform;
            let transforms: [&dyn UpdateTransform; 1] = [&clip_tf];
            assert!(matches!(
                c.finalize_round(
                    &transforms,
                    None::<&mut SgdOptimizer<LinearModel, 16>>,
                    None::<&DummyEvaluator>,
                    &mut sess,
                    1_800,
                ),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
            assert!(c.dp_active_sampled_cohort().is_some());
            assert_eq!(c.dp_accountant().unwrap().committed_rounds(), 0);
            assert!(matches!(
                c.begin_dp_poisson_round_os_rng_v1(),
                Err(RoundError::DpCohortAlreadySampled { round_id: 1 })
            ));

            // Notice w1_seq1 (sequence = 1) was rejected earlier with DpCohortNotSampled.
            // If p1 is sampled, w1_seq1 is admitted now; if p1 is not sampled, w1_seq1 is rejected with
            // DpPeerNotSampled and STILL does not consume sequence 1!
            if sampled_r1.contains(&p1.peer_id) {
                assert!(matches!(
                    c.submit_verified_delivery(&w1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100),
                    Ok(SubmissionDecision::Admitted { .. })
                ));
            } else {
                assert!(matches!(
                    c.submit_verified_delivery(&w1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100),
                    Err(RoundError::DpPeerNotSampled { peer, round_id: 1 }) if peer == p1.peer_id
                ));
                // Prove sequence 1 is STILL unconsumed in ReplayProtection: Stage A prepare_verified_delivery succeeds!
                assert!(c
                    .prepare_verified_delivery(&w1_seq1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                    .is_ok());
            }
            let _ = s2;
        }

        // 4. Full-participation (`q == 1.0`) certified DP & privacy budget exhaustion pre-check:
        {
            let (mut sess, rdir, mut c) = make_coord("q1_and_exhaustion", 0xAB, base_cfg.clone());
            // Set tight max_epsilon so Round 1 succeeds (eps ~ 4.21) and Round 2 exhausts budget (eps ~ 6.30 > 5.0).
            let mut tight_prof = cert_profile;
            tight_prof.noise_multiplier = 1.0;
            tight_prof.max_epsilon = 5.0;
            c.configure_certified_dp_fedavg(&rdir, tight_prof, 1.0)
                .unwrap();

            let s1 = p1.establish_session(&mut c, 1, 0x51, 100);
            let s2 = p2.establish_session(&mut c, 1, 0x52, 100);
            assert!(!c.dp_sampled_round_complete());

            // With q == 1.0, submissions are accepted even without calling begin_dp_poisson_round_os_rng_v1:
            let w1 = p1.build_dense_delivery(
                &c,
                s1,
                1,
                1,
                100,
                1,
                c.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.2, -0.1, 0.05],
                0,
            );
            c.submit_verified_delivery(&w1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            assert!(!c.dp_sampled_round_complete());

            // Calling begin_dp_poisson_round_os_rng_v1 AFTER a submission was admitted must fail closed!
            assert!(matches!(
                c.begin_dp_poisson_round_os_rng_v1(),
                Err(RoundError::InvalidWirePayload(_))
            ));

            let w2 = p2.build_dense_delivery(
                &c,
                s2,
                1,
                1,
                100,
                1,
                c.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[-0.1, 0.2, 0.05],
                0,
            );
            c.submit_verified_delivery(&w2, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            assert!(c.dp_sampled_round_complete());

            let sum1 = c
                .finalize_round(
                    &[],
                    None::<&mut SgdOptimizer<LinearModel, 16>>,
                    None::<&DummyEvaluator>,
                    &mut sess,
                    2_000,
                )
                .unwrap();
            assert_eq!(sum1.round_id, 1);
            assert_eq!(c.dp_accountant().unwrap().committed_rounds(), 1);

            // Round 2: budget exhaustion in finalize_round Step 1 must fail closed BEFORE debiting ledger
            // or clearing the active sampled cohort!
            c.begin_dp_poisson_round_os_rng_v1().unwrap();
            assert!(matches!(
                c.finalize_round(
                    &[],
                    None::<&mut SgdOptimizer<LinearModel, 16>>,
                    None::<&DummyEvaluator>,
                    &mut sess,
                    3_000,
                ),
                Err(RoundError::PrivacyBudget(
                    CryptoError::PrivacyBudgetExhausted
                ))
            ));
            assert_eq!(c.current_round(), 2);
            assert_eq!(c.dp_accountant().unwrap().committed_rounds(), 1);
            assert_eq!(
                crate::artifacts::read_dp_ledger_entries(&rdir)
                    .unwrap()
                    .len(),
                1
            );
            assert!(c.dp_active_sampled_cohort().is_some());
        }

        // 5. Tampered CoordinatorResumeStateV2 dp_profile / dp_certified_subsampling_q combinations fail closed:
        {
            let (sess, rdir, mut cfg_coord) = make_coord("tampered_resume", 0xAC, base_cfg.clone());
            // VerifiedMechanismProtected ReplaceOne:
            // - invalid q (0.0, -0.5, 1.01, NaN, Inf) returns PrivacyBudget(InvalidPrivacyParameter),
            // - valid Poisson subsampling q = 0.5 < 1.0 fails closed with UnsupportedCertifiedDifferentialPrivacy,
            // - full participation q == 1.0 succeeds and resumes cleanly across restart!
            let mut replace_profile = cert_profile;
            replace_profile.adjacency = swarm_torch_core::dp::DpAdjacencyV1::ReplaceOne;
            for bad_q in [0.0, -0.5, 1.01, f64::NAN, f64::INFINITY] {
                assert!(matches!(
                    cfg_coord.configure_certified_dp_fedavg_with_policy(
                        &rdir,
                        replace_profile,
                        bad_q,
                        &TrustPolicy::LegacyPermissive,
                    ),
                    Err(RoundError::PrivacyBudget(
                        CryptoError::InvalidPrivacyParameter
                    ))
                ));
            }
            assert!(matches!(
                cfg_coord.configure_certified_dp_fedavg_with_policy(
                    &rdir,
                    replace_profile,
                    0.5,
                    &TrustPolicy::LegacyPermissive,
                ),
                Err(RoundError::Config(
                    RoundConfigError::UnsupportedCertifiedDifferentialPrivacy
                ))
            ));
            drop(sess);

            // Positive ReplaceOne + q == 1.0 configure + finalize + exact resume proof.
            {
                let mut rep_ok_profile = replace_profile;
                rep_ok_profile.max_epsilon = 20.0;
                let (mut rep_sess, rep_dir, mut rep_coord) =
                    make_coord("replace_one_q1_positive", 0xAD, base_cfg.clone());
                rep_coord
                    .configure_certified_dp_fedavg_with_policy(
                        &rep_dir,
                        rep_ok_profile,
                        1.0,
                        &TrustPolicy::LegacyPermissive,
                    )
                    .unwrap();
                rep_coord.begin_dp_poisson_round_os_rng_v1().unwrap();
                let _ = rep_coord
                    .finalize_round(
                        &[],
                        None::<&mut SgdOptimizer<LinearModel, 16>>,
                        None::<&DummyEvaluator>,
                        &mut rep_sess,
                        1_700_000_020_000_000_000,
                    )
                    .unwrap();
                drop(rep_sess);

                let (resumed_rep_sess, _) = DataOpsSession::resume(
                    &rep_dir,
                    ArtifactWriteProfile::default(),
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let resumed_rep =
                    SwarmRoundCoordinator::<LinearModel>::resume_exact_training_state::<
                        SgdOptimizer<LinearModel, 16>,
                    >(
                        base_cfg.clone(),
                        linear_model_2_1(&[0.0, 0.0, 0.0]),
                        None,
                        &resumed_rep_sess,
                        &TrustPolicy::LegacyPermissive,
                    )
                    .unwrap();
                assert_eq!(resumed_rep.dp_certified_subsampling_q(), Some(1.0));
                assert_eq!(
                    resumed_rep.dp_accountant().unwrap().profile().adjacency,
                    swarm_torch_core::dp::DpAdjacencyV1::ReplaceOne
                );
                assert_eq!(resumed_rep.dp_accountant().unwrap().committed_rounds(), 1);
            }
            let head = crate::artifacts::read_committed_head_v1(&rdir).unwrap();
            let (orig_resume, _) = crate::artifacts::get_verified_coordinator_resume_state_v2(
                &rdir,
                &head.resume_state_cas_uri,
            )
            .unwrap();

            let test_tampered_resume = |mutated: CoordinatorResumeStateV2| {
                let (_d, new_uri, _b) = with_lock(&rdir, |cap| {
                    crate::artifacts::put_coordinator_resume_state_v2(cap, &rdir, &mutated)
                })
                .unwrap();
                let bundle = RunArtifactBundle::open(&rdir).unwrap();
                finalize_unsigned(&bundle).unwrap();
                let manifest_sha = {
                    use sha2::Digest;
                    crate::artifacts::hex_lower(&sha2::Sha256::digest(
                        fs::read(rdir.join("manifest.json")).unwrap(),
                    ))
                };
                let mut new_head = head.clone();
                new_head.manifest_sha256 = manifest_sha;
                new_head.resume_state_cas_uri = new_uri;
                with_lock(&rdir, |cap| {
                    crate::artifacts::write_committed_head_v1(cap, &rdir, &new_head)
                })
                .unwrap();

                let (resumed_sess, _) = DataOpsSession::resume(
                    &rdir,
                    ArtifactWriteProfile::default(),
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let res = SwarmRoundCoordinator::<LinearModel>::resume_exact_training_state::<
                    SgdOptimizer<LinearModel, 16>,
                >(
                    base_cfg.clone(),
                    linear_model_2_1(&[0.0, 0.0, 0.0]),
                    None,
                    &resumed_sess,
                    &TrustPolicy::LegacyPermissive,
                );
                assert!(matches!(res, Err(RoundError::ResumeStateMismatch(_))));
            };

            // 5a: dp_profile == None with dp_certified_subsampling_q == Some(0.5)
            let mut m1 = orig_resume.clone();
            m1.dp_profile = None;
            m1.dp_certified_subsampling_q = Some(0.5);
            test_tampered_resume(m1);

            // 5b: Experimental dp_profile with dp_certified_subsampling_q == Some(0.5)
            let mut m2 = orig_resume.clone();
            m2.dp_profile = Some(exp_profile);
            m2.dp_certified_subsampling_q = Some(0.5);
            test_tampered_resume(m2);

            // 5c: VerifiedMechanismProtected dp_profile with missing dp_certified_subsampling_q == None
            let mut m3 = orig_resume.clone();
            m3.dp_profile = Some(cert_profile);
            m3.dp_certified_subsampling_q = None;
            test_tampered_resume(m3);

            // 5d: VerifiedMechanismProtected dp_profile with q * N < 1.0 (q = 0.25, N = 2 => m = 0.5 < 1.0)
            let mut m4 = orig_resume.clone();
            m4.dp_profile = Some(cert_profile);
            m4.dp_certified_subsampling_q = Some(0.25);
            test_tampered_resume(m4);

            // 5e: VerifiedMechanismProtected ReplaceOne with Poisson subsampling q = 0.5 < 1.0 fails closed
            // in resume_exact_training_state.
            let mut m5 = orig_resume;
            m5.dp_profile = Some(replace_profile);
            m5.dp_certified_subsampling_q = Some(0.5);
            test_tampered_resume(m5);
        }

        let _ = fs::remove_dir_all(&base);
    }

    /// `[C-01]` Adversarial Regression: A `<200`-byte signed `TopK` compressed delivery claiming
    /// `inner.num_elements = u32::MAX` (16 GiB OOM bomb) or `expected_param_count + 1` MUST be
    /// rejected immediately in Stage A (`RoundError::DimensionMismatch`) BEFORE allocation or
    /// decompression AND with `replay_guard` completely unmutated!
    #[test]
    fn t_stage_a_compressed_gradient_u32_max_oom_rejected() {
        let base = temp_dir("c01_stage_a_oom");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let run_id = RunId::from_bytes([0xC1; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let p1 = TestPeer::new(1);
        let cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id].into_iter().collect(),
            min_quorum: 1,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            cfg,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap();
        let sid = p1.establish_session(&mut coord, 1, 0xC1, 100);

        for claimed_elems in [u32::MAX, 4u32] {
            let bomb_json = format!(
                r#"{{"method":{{"TopK":{{"k_ratio":0.1}}}},"shape":[{claimed_elems}],"num_elements":{claimed_elems},"data":[]}}"#
            );
            assert!(bomb_json.len() < 200);
            let inner = InnerUpdateV2 {
                originator_public_key: *p1.auth.key_pair().public_key(),
                swarm_instance_id: coord.swarm_instance_id(),
                run_id: *coord.run_id().as_bytes(),
                round_id: 1,
                contribution_id: 1,
                base_checkpoint_digest: *coord.parent_digest().as_bytes(),
                context_policy_digest: coord.context_policy_digest(),
                payload_kind: PayloadKindV1::ModelDeltaV1,
                compression_schema_version: COMPRESSION_SCHEMA_COMPRESSED_GRADIENT_V1,
                num_elements: claimed_elems,
                reported_examples: 0,
                encoded_payload: bomb_json.into_bytes(),
                originator_signature: Vec::new(),
            };
            let wire = BundledGossipDeliveryV2::new_signed(
                &p1.auth,
                inner,
                coord.coordinator_peer_id(),
                sid,
                1,
                1,
                100,
            )
            .to_bytes()
            .unwrap();
            let err = coord
                .prepare_verified_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap_err();
            assert!(matches!(
                err,
                RoundError::DimensionMismatch {
                    expected: 3,
                    got
                } if got == claimed_elems as usize
            ));
        }

        // Replay sequence `1` MUST remain unconsumed after Stage-A rejection so an honest frame passes!
        let honest = p1.build_dense_delivery(
            &coord,
            sid,
            1,
            1,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.2, 0.3],
            0,
        );
        assert!(matches!(
            coord
                .submit_verified_delivery(&honest, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap(),
            SubmissionDecision::Admitted {
                admitted_count: 1,
                min_quorum: 1
            }
        ));
        let _ = fs::remove_dir_all(&base);
    }

    /// `[H-04]` Adversarial Regression: With `max_staleness >= active_round_id`, a delivery signed
    /// over `round_id = 0` and genesis digest MUST fail closed with `StaleRoundRejected`!
    #[test]
    fn t_sync_submission_round_zero_rejected_when_staleness_ge_active() {
        let base = temp_dir("h04_round_zero");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let run_id = RunId::from_bytes([0xC2; 16]);
        let mut session = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let p1 = TestPeer::new(1);
        let cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id].into_iter().collect(),
            min_quorum: 1,
            max_staleness: 2,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            cfg,
            linear_model_2_1(&[1.0, 2.0, 0.5]),
            &mut session,
            1_000,
        )
        .unwrap();
        let sid = p1.establish_session(&mut coord, 1, 0xC2, 100);
        let wire = p1.build_dense_delivery(
            &coord,
            sid,
            1,
            1,
            100,
            0, // bogus round_id = 0 genesis alias!
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.2, 0.3],
            0,
        );
        let err = coord
            .submit_verified_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap_err();
        assert!(matches!(
            err,
            RoundError::StaleRoundRejected {
                submission_round: 0,
                current_round: 1,
                max_staleness: 2,
            }
        ));
        assert_eq!(coord.admitted_count(), 0);

        // `[L-2]` LoRA and Sparse `round_id == 0` siblings report `max_staleness: 0` consistently
        // (matching their exact-round `prepared.round_id < self.active_round_id` branches).
        let lora_pair = swarm_torch_models::lora::LoraAdapterPairV1::try_new(
            swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1 {
                target_module: "fc1".to_string(),
                rank: 1,
                alpha: 1.0,
                tensor_a_name: "fc1.lora_A".to_string(),
                tensor_b_name: "fc1.lora_B".to_string(),
            },
            2,
            1,
            vec![0.1, 0.2],
            vec![0.3],
        )
        .unwrap();
        let lora_wire =
            p1.build_lora_delivery(&coord, sid, 1, 2, 100, 0, coord.parent_digest(), &lora_pair);
        let prepared_lora = coord
            .prepare_verified_delivery(&lora_wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let lora_err = coord
            .expected_round_context()
            .validate_lora_submission(prepared_lora)
            .unwrap_err();
        assert!(matches!(
            lora_err,
            RoundError::StaleRoundRejected {
                submission_round: 0,
                current_round: 1,
                max_staleness: 0,
            }
        ));

        let beacon_digest = SparseBeaconPolicyV1::precommit_digest(
            &coord.swarm_instance_id(),
            run_id,
            1,
            &[0xAAu8; 32],
        );
        let sparse_ctx = coord
            .begin_sparse_round_v1(
                2,
                SharedSeedScalingProfile::UnscaledProjectionV1,
                SparseBeaconPolicyV1::PrecommittedHashLock {
                    commitment_digest: beacon_digest,
                },
            )
            .unwrap();
        let comp = swarm_torch_core::compression::SharedSeedResidualCompressor::new(3, 2).unwrap();
        let (_u, commitment) = comp.prepare_pre_seed_vector(&[0.1, 0.2, 0.3]).unwrap();
        let sparse_msg = SharedSeedCommitmentMessageV1 {
            context_digest: sparse_ctx.context_digest().unwrap(),
            commitment,
        };
        let sparse_encoded = encode_shared_seed_commitment_payload_v2(&sparse_msg).unwrap();
        let sparse_wire = BundledGossipDeliveryV2::new_signed(
            &p1.auth,
            InnerUpdateV2 {
                originator_public_key: *p1.auth.key_pair().public_key(),
                swarm_instance_id: coord.swarm_instance_id(),
                run_id: *coord.run_id().as_bytes(),
                round_id: 0, // bogus round_id = 0 genesis alias!
                contribution_id: 3,
                base_checkpoint_digest: *coord.parent_digest().as_bytes(),
                context_policy_digest: coord.context_policy_digest(),
                payload_kind: PayloadKindV1::SharedSeedCommitmentV1,
                compression_schema_version: COMPRESSION_SCHEMA_SHARED_SEED_COMMITMENT_V1,
                num_elements: sparse_msg.commitment.original_len,
                reported_examples: 0,
                encoded_payload: sparse_encoded,
                originator_signature: Vec::new(),
            },
            coord.coordinator_peer_id(),
            sid,
            1,
            3,
            100,
        )
        .to_bytes()
        .unwrap();
        let sparse_err = coord
            .submit_sparse_commitment_delivery(&sparse_wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap_err();
        assert!(matches!(
            sparse_err,
            RoundError::StaleRoundRejected {
                submission_round: 0,
                current_round: 1,
                max_staleness: 0,
            }
        ));
        let _ = fs::remove_dir_all(&base);
    }

    /// `[H-05]` + `[M-04]` + `[F2-A]` Adversarial Regression:
    /// - `RoundCoordinatorConfig::validate` enforces `MAX_COHORT_SIZE`, aggregation hyperparameters,
    ///   and `max_clock_skew_secs >= 1`.
    /// - `aggregate_lora_cohort_verified_round` fails closed with `DimensionMismatch` when
    ///   `base_weights_to_merge.len() != model.num_parameters()`, deduplicates idempotent LoRA
    ///   resends cleanly, and rejects mixing dense/LoRA in the same round.
    /// - `stage_model_and_fitness_step` rejects length mismatch instead of truncating via `.zip()`.
    /// - `commit_round_plan_v1` emits `AttrValue::U64` for `swarmtorch.round_id`.
    #[test]
    fn t_17b3b_config_validation_lora_dimension_idempotency_and_mode_mutex() {
        use swarm_torch_core::aggregation::{FedAvg, MAX_COHORT_SIZE};
        use swarm_torch_models::lora::{LoraAdapterPairV1, LoraAggregationModeV1};
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let p1 = TestPeer::new(1);
        let p2 = TestPeer::new(2);

        // 1. Config validation checks (`M-04`, `F2-A`)
        let mut oversized_cohort = BTreeSet::new();
        for i in 0..=(MAX_COHORT_SIZE as u32) {
            let mut b = [0u8; 32];
            b[..4].copy_from_slice(&i.to_le_bytes());
            b[31] = 1;
            oversized_cohort.insert(PeerId::new(b));
        }
        let oversized_cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: oversized_cohort,
            min_quorum: 1,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        assert!(matches!(
            oversized_cfg.validate(),
            Err(RoundConfigError::CohortTooLarge { .. })
        ));

        for bad_agg in [
            RobustAggregation::TrimmedMean {
                trim_ratio: f32::NAN,
            },
            RobustAggregation::TrimmedMean { trim_ratio: 0.5 },
            RobustAggregation::CenteredClipping {
                tau: -1.0,
                max_iterations: 2,
            },
            RobustAggregation::CenteredClipping {
                tau: 1.0,
                max_iterations: 0,
            },
        ] {
            let bad_cfg = RoundCoordinatorConfig {
                update_kind: UpdateKindV1::default(),
                aggregation: bad_agg,
                weighting_policy: WeightingPolicyV1::EqualPeerVote,
                authorized_cohort: [p1.peer_id].into_iter().collect(),
                min_quorum: 1,
                max_staleness: 0,
                max_clock_skew_secs: 60,
            };
            assert!(matches!(
                bad_cfg.validate(),
                Err(RoundConfigError::InvalidAggregation(_))
            ));
        }

        let zero_skew_cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id].into_iter().collect(),
            min_quorum: 1,
            max_staleness: 0,
            max_clock_skew_secs: 0,
        };
        assert_eq!(
            zero_skew_cfg.validate(),
            Err(RoundConfigError::InvalidClockSkew(0))
        );

        // 2. stage_model_and_fitness_step length mismatch fails closed (`M-04`)
        let model_3 = linear_model_2_1(&[1.0, 2.0, 0.5]);
        assert!(matches!(
            stage_model_and_fitness_step::<
                LinearModel,
                SgdOptimizer<LinearModel, 16>,
                DummyEvaluator,
            >(
                &model_3,
                UpdateKindV1::ModelDeltaV1 {
                    server_learning_rate: 1.0
                },
                &[0.1, 0.2],
                None,
                None,
            ),
            Err(RoundError::DimensionMismatch {
                expected: 3,
                got: 2
            })
        ));

        // 3. LoRA sub-matrix dimension fail-closed (`H-05`), idempotent resend dedup, & mode mutex (`M-04`)
        let base = temp_dir("17b3b_lora_mutex");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let run_id = RunId::from_bytes([0xC3; 16]);
        let mut sess = DataOpsSession::create(
            &base,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: [p1.peer_id, p2.peer_id].into_iter().collect(),
            min_quorum: 2,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let mut coord = SwarmRoundCoordinator::initialize(
            run_id,
            cfg,
            linear_model_3_1(&[1.0, 2.0, 0.5, 0.25]),
            &mut sess,
            1_000,
        )
        .unwrap();
        let s1 = p1.establish_session(&mut coord, 1, 0xC3, 100);
        let s2 = p2.establish_session(&mut coord, 1, 0xC4, 100);
        let pair1 = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![1.0, 0.0],
            vec![2.0, 0.0],
        )
        .unwrap();
        let pair2 = LoraAdapterPairV1::try_new(
            LoRaAdapterDescriptorV1 {
                target_module: "q_proj".to_string(),
                tensor_a_name: "q_proj.lora_A".to_string(),
                tensor_b_name: "q_proj.lora_B".to_string(),
                rank: 1,
                alpha: 1.0,
            },
            2,
            2,
            vec![0.0, 1.0],
            vec![0.0, 2.0],
        )
        .unwrap();
        let v1 = verify_lora_delivery(&mut coord, &p1, s1, 1, 1, 100, &pair1).unwrap();
        let v1_dup = verify_lora_delivery(&mut coord, &p1, s1, 1, 2, 100, &pair1).unwrap();
        let v2 = verify_lora_delivery(&mut coord, &p2, s2, 1, 1, 100, &pair2).unwrap();

        // Mixing dense submission while LoRA submissions are active MUST fail closed!
        let dense_wire = p1.build_dense_delivery(
            &coord,
            s1,
            1,
            3,
            100,
            1,
            coord.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.1, 0.1, 0.1],
            0,
        );
        assert!(matches!(
            coord.submit_verified_delivery(&dense_wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100),
            Err(RoundError::InvalidWirePayload(_))
        ));

        // Mismatched `base_weights_to_merge` length (2 != 4) MUST fail closed with DimensionMismatch!
        let mut wrong_base = vec![0.0f32; 2];
        assert!(matches!(
            coord.aggregate_lora_cohort_verified_round(
                &[v1, v1_dup, v2],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 8
                },
                &FedAvg,
                Some(&mut wrong_base),
                1.0,
                &mut sess,
                2_000,
            ),
            Err(RoundError::DimensionMismatch {
                expected: 4,
                got: 2
            })
        ));
        assert_eq!(coord.current_round(), 1);

        // Idempotent duplicate LoRA token `v1_dup` deduplicates cleanly on exact 4-param merge!
        let v1_b = verify_lora_delivery(&mut coord, &p1, s1, 1, 4, 100, &pair1).unwrap();
        let v1_b_dup = verify_lora_delivery(&mut coord, &p1, s1, 1, 5, 100, &pair1).unwrap();
        let v2_b = verify_lora_delivery(&mut coord, &p2, s2, 1, 2, 100, &pair2).unwrap();
        let mut base_w = vec![1.0f32; 4];
        let _ = coord
            .aggregate_lora_cohort_verified_round(
                &[v1_b, v1_b_dup, v2_b],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 8,
                },
                &FedAvg,
                Some(&mut base_w),
                1.0,
                &mut sess,
                2_100,
            )
            .unwrap();
        assert_eq!(coord.current_round(), 2);
        assert_eq!(coord.model().parameters(), base_w.as_slice());
        let _ = fs::remove_dir_all(&base);
    }

    /// `H-03` (state `17B-4a-2` T-Agent Findings 1, 2, 4): coordinator preflight must fail closed
    /// BEFORE irreversible DP debits, cohort consumption, or CAS writes across:
    /// - `initialize_with_signer` (unsigned on signed bundle, and signed on signed bundle under
    ///   `ManifestRefreshPolicy::Always`),
    /// - `finalize_round` (certified DP: unsigned over signed bundle, and signed coordinator under
    ///   `Always` / `IntervalN(5)` after signed genesis),
    /// - `finalize_dp_round_with_authority` (unsigned when only `gen_<next_generation>.manifest.json`
    ///   is signed, and signed coordinator under `Always`),
    /// - `finalize_sparse_round`, `step_fedasync_verified_submission`, and
    ///   `aggregate_lora_cohort_verified_round` (unsigned over signed bundle).
    #[test]
    fn t_coordinator_preflight_blocks_signature_strip_and_policy_refresh_before_dp_debit_or_cas_writes(
    ) {
        use crate::artifacts::test_support::snapshot_dir;
        use crate::artifacts::{ManifestRefreshPolicy, SnapshotProfile, DP_LEDGER_REL_PATH};
        use crate::dp_authority::{
            CoordinatorOwnershipGenerationV1, DpAttemptControllerV1, DpAttemptStateV1,
            DpAuthorityCredentialsV1, DpCollectionClockReadingV1, DpCollectionCutoffV1,
            DpRecoveryProfileV1, FileDpAuthorityStoreV1, FileDpSpendAnchorStoreV1,
        };
        use swarm_torch_core::aggregation::FedAsyncStalenessDescriptorV1;
        use swarm_torch_core::compression::{
            SharedSeedCommitmentMessageV1, SharedSeedOpeningMessageV1,
            SharedSeedResidualCompressor, SharedSeedScalingProfile,
        };
        use swarm_torch_core::dp::{
            DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
            PrivacyAccountingClassificationV1,
        };
        use swarm_torch_models::lora::{LoraAdapterPairV1, LoraAggregationModeV1};
        use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;

        let base = temp_dir("h03_coord_preflight");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let signer = KeyPair::from_seed([0x61; 32]).unwrap();
        let p1 = TestPeer::new(11);
        let p2 = TestPeer::new(12);
        let mut cohort = BTreeSet::new();
        cohort.insert(p1.peer_id);
        cohort.insert(p2.peer_id);

        let base_cfg = RoundCoordinatorConfig {
            update_kind: UpdateKindV1::default(),
            aggregation: RobustAggregation::FedAvg,
            weighting_policy: WeightingPolicyV1::EqualPeerVote,
            authorized_cohort: cohort.clone(),
            min_quorum: 1,
            max_staleness: 0,
            max_clock_skew_secs: 60,
        };
        let cert_profile = DpMechanismProfileV1 {
            classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            clipping_radius_tau: 1.0,
            noise_multiplier: 1.2,
            target_delta: 1e-5,
            max_epsilon: 100.0,
        };

        // 1. initialize_with_signer:
        //    (a) unsigned on an already-signed bundle -> PermissionDenied, zero files/CAS written.
        //    (b) signed on an already-signed bundle under Always -> PermissionDenied, zero CAS written.
        {
            for (label, with_signer, manifest_policy) in [
                (
                    "init_unsigned_on_signed",
                    false,
                    ManifestRefreshPolicy::FinalOnly,
                ),
                (
                    "init_signed_always_on_signed",
                    true,
                    ManifestRefreshPolicy::Always,
                ),
            ] {
                let run_id = RunId::from_bytes([if with_signer { 0xF2 } else { 0xF1 }; 16]);
                let bundle = create_bundle(base.join(label), run_id).unwrap();
                finalize_signed(&bundle, &signer).unwrap();
                let run_dir = bundle.run_dir().to_path_buf();
                let mut sess = DataOpsSession::open(
                    &run_dir,
                    ArtifactWriteProfile {
                        snapshot_profile: SnapshotProfile::Strict,
                        manifest_policy,
                    },
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let before = snapshot_dir(&run_dir);
                let init_signer = with_signer.then(|| signer.clone());
                let err = SwarmRoundCoordinator::initialize_with_signer(
                    run_id,
                    base_cfg.clone(),
                    LinearModel::new(2, 1).unwrap(),
                    &mut sess,
                    1_000,
                    init_signer,
                )
                .err()
                .expect("initialize_with_signer must fail closed");
                assert!(
                    matches!(err, RoundError::Io(ref e) if e.kind() == io::ErrorKind::PermissionDenied),
                    "{label} expected PermissionDenied, got {err:?}"
                );
                assert_eq!(snapshot_dir(&run_dir), before, "{label} mutated files");
            }
        }

        // 2. finalize_round (certified DP):
        //    (a) Unsigned coordinator over signed bundle -> PermissionDenied, zero DP debit, zero CAS.
        //    (b) Signed coordinator under ManifestRefreshPolicy::Always (and IntervalN(5)) after
        //        signed genesis -> PermissionDenied, zero DP debit, cohort & admitted intact, zero CAS.
        {
            // (2a) Unsigned coordinator over signed bundle
            let run_id = RunId::from_bytes([0xF3; 16]);
            let mut sess = DataOpsSession::create(
                base.join("finalize_dp_unsigned"),
                run_id,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let run_dir = sess.sink().bundle().run_dir().to_path_buf();
            let mut coord = SwarmRoundCoordinator::initialize_with_signer(
                run_id,
                base_cfg.clone(),
                LinearModel::new(2, 1).unwrap(),
                &mut sess,
                1_000,
                None,
            )
            .unwrap();
            coord
                .configure_certified_dp_fedavg(&run_dir, cert_profile, 1.0)
                .unwrap();
            let s1 = p1.establish_session(&mut coord, 1, 0x31, 100);
            let wire = p1.build_dense_delivery(
                &coord,
                s1,
                1,
                1,
                100,
                1,
                coord.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.1, 0.2, 0.3],
                0,
            );
            coord
                .submit_verified_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
            // Bundle becomes signed out-of-band before unsigned finalize_round.
            sess.sink()
                .with_write_cap(|b, cap| b.finalize_manifest_unlocked(cap, Some(&signer)))
                .unwrap();
            let before = snapshot_dir(&run_dir);
            let res = coord.finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut sess,
                2_000,
            );
            assert!(
                matches!(res, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                "expected PermissionDenied, got {res:?}"
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 0);
            assert!(!run_dir.join(DP_LEDGER_REL_PATH).exists());
            assert_eq!(coord.admitted_count(), 1);

            // (2b) Signed coordinator under Always and IntervalN(5) (Finding 2 exact trace!)
            for (idx, (label, profile)) in [
                (
                    "finalize_dp_signed_always",
                    ArtifactWriteProfile {
                        snapshot_profile: SnapshotProfile::Strict,
                        manifest_policy: ManifestRefreshPolicy::Always,
                    },
                ),
                (
                    "finalize_dp_signed_interval5",
                    ArtifactWriteProfile {
                        snapshot_profile: SnapshotProfile::streaming(100),
                        manifest_policy: ManifestRefreshPolicy::IntervalN(5),
                    },
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let run_id = RunId::from_bytes([0xF4 + (idx as u8); 16]);
                let mut sess = DataOpsSession::create(
                    base.join(label),
                    run_id,
                    profile,
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let run_dir = sess.sink().bundle().run_dir().to_path_buf();
                let mut coord = SwarmRoundCoordinator::initialize_with_signer(
                    run_id,
                    base_cfg.clone(),
                    LinearModel::new(2, 1).unwrap(),
                    &mut sess,
                    1_000,
                    Some(signer.clone()),
                )
                .unwrap();
                let trust = TrustPolicy::strict_with_key(*signer.public_key());
                coord
                    .configure_certified_dp_fedavg_with_policy(&run_dir, cert_profile, 1.0, &trust)
                    .unwrap();
                let s1 = p1.establish_session(&mut coord, 1, 0x32, 100);
                let wire = p1.build_dense_delivery(
                    &coord,
                    s1,
                    1,
                    1,
                    100,
                    1,
                    coord.parent_digest(),
                    PayloadKindV1::ModelDeltaV1,
                    &[0.1, 0.2, 0.3],
                    0,
                );
                coord
                    .submit_verified_delivery(&wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                    .unwrap();
                let before = snapshot_dir(&run_dir);
                // Note: for IntervalN(5) with Streaming(100), genesis register_source took write 1,
                // and Step 2c would take 3 DataOps writes + 2 telemetry writes = writes 2..=6,
                // crossing multiple 5 -> must fail closed BEFORE Step 2a DP debit or Step 2b CAS!
                let res = coord.finalize_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                    &[],
                    None,
                    None,
                    &mut sess,
                    2_000,
                );
                assert!(
                    matches!(res, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                    "{label} expected PermissionDenied, got {res:?}"
                );
                assert_eq!(snapshot_dir(&run_dir), before, "{label} wrote files");
                assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 0);
                assert!(!run_dir.join(DP_LEDGER_REL_PATH).exists());
                assert_eq!(coord.admitted_count(), 1);
            }
        }

        // 3. `begin_dp_attempt_with_authority` & `finalize_dp_round_with_authority`:
        //    (3a) Finding 1 exact trace: unsigned manifest.json + unsigned committed_head.json
        //         (gen 0), while `gen_<next_generation>.manifest.json` (`gen_3`, since
        //         `configure_certified_dp_fedavg_with_policy` bumped 0 -> 1 and
        //         `begin_dp_attempt_with_authority` bumped 1 -> 2) on disk is SIGNED ->
        //         `finalize_dp_round_with_authority` MUST fail BEFORE
        //         `controller.claim_evaluation_debit`!
        //    (3b) Finding 2 exact trace: signed coordinator under `ManifestRefreshPolicy::Always`:
        //         - `begin_dp_attempt_with_authority` under `ChargeAtSamplingLowRetention` fails
        //           BEFORE sampling-time spend debit;
        //         - `finalize_dp_round_with_authority` (session reopened under `Always` after
        //           `FinalOnly` attempt sampling) fails BEFORE `controller.claim_evaluation_debit`!
        {
            // (3a) Signed target archive `gen_3.manifest.json` blocks unsigned finalize before debit.
            {
                let label = "dp_auth_signed_gen3_archive";
                let case_dir = base.join(label);
                let bundle_base = case_dir.join("bundle");
                let auth_dir = case_dir.join("private_auth");
                let anchor_dir = case_dir.join("spend_anchor");
                let run_id = RunId::from_bytes([0xF6; 16]);
                let mut sess = DataOpsSession::create(
                    &bundle_base,
                    run_id,
                    ArtifactWriteProfile::strict_final_only(),
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let run_dir = sess.sink().bundle().run_dir().to_path_buf();
                let mut coord = SwarmRoundCoordinator::initialize_with_signer(
                    run_id,
                    base_cfg.clone(),
                    LinearModel::new(2, 1).unwrap(),
                    &mut sess,
                    1_000,
                    None,
                )
                .unwrap();
                coord
                    .configure_certified_dp_fedavg_with_policy(
                        &run_dir,
                        cert_profile,
                        1.0,
                        &TrustPolicy::LegacyPermissive,
                    )
                    .unwrap();

                let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &run_dir).unwrap();
                let anchor =
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &run_dir, &auth_dir)
                        .unwrap();
                let creds = DpAuthorityCredentialsV1::from_master_seed([0x77; 32]).unwrap();
                let mut ctrl = DpAttemptControllerV1::new(
                    store,
                    anchor,
                    creds,
                    CoordinatorOwnershipGenerationV1::new(1, [0x11; 32]).unwrap(),
                );
                let domain_id = sha256_slices(&[b"h03-preflight-domain", label.as_bytes()]);
                ctrl.configure_genesis(
                    domain_id,
                    run_id,
                    cert_profile,
                    1.0,
                    DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                    &coord.parent_digest().to_hex(),
                    None,
                    1_500,
                )
                .unwrap();
                let cutoff = DpCollectionCutoffV1 {
                    clock_epoch_id: 1,
                    deadline_unix_secs: 500,
                };
                let attempt_id = coord
                    .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_600)
                    .unwrap();
                // `configure_certified_dp_fedavg_with_policy` bumped `coordinator_generation`
                // 0 -> 1 and `begin_dp_attempt_with_authority` bumped 1 -> 2, so
                // `finalize_dp_round_with_authority` will write archive generation `3`.
                let target_gen = coord.coordinator_generation + 1;
                assert_eq!(target_gen, 3);
                sess.sink()
                    .finalize_checkpoint_manifest(target_gen, Some(&signer))
                    .unwrap();
                sess.sink()
                    .with_write_cap(|b, cap| b.finalize_manifest_unlocked(cap, None))
                    .unwrap();

                let before = snapshot_dir(&run_dir);
                let anchor_before = snapshot_dir(&anchor_dir);
                let res = coord
                    .finalize_dp_round_with_authority::<SgdOptimizer<LinearModel, 16>, DummyEvaluator, _, _>(
                        &mut ctrl,
                        &attempt_id,
                        DpCollectionClockReadingV1 {
                            clock_epoch_id: 1,
                            now_unix_secs: 500,
                        },
                        None,
                        None,
                        &mut sess,
                        2_000,
                    );
                assert!(
                    matches!(res, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                    "{label} expected PermissionDenied, got {res:?}"
                );
                assert_eq!(snapshot_dir(&run_dir), before, "{label} wrote bundle files");
                assert_eq!(
                    snapshot_dir(&anchor_dir),
                    anchor_before,
                    "{label} mutated spend anchor before failing"
                );
                assert_eq!(
                    ctrl.tip().unwrap().state,
                    DpAttemptStateV1::AttemptSampled,
                    "{label} advanced DP authority past AttemptSampled before failing"
                );
                assert_eq!(
                    ctrl.tip().unwrap().spend_sequence,
                    0,
                    "{label} burned irreversible DP spend sequence before failing"
                );
                assert!(!run_dir.join(DP_LEDGER_REL_PATH).exists());
            }

            // (3b) Signed coordinator under `ManifestRefreshPolicy::Always` blocks both
            //      `begin_dp_attempt_with_authority` (ChargeAtSamplingLowRetention) and
            //      `finalize_dp_round_with_authority` (Deferred) before irreversible DP debit.
            {
                let label = "dp_auth_signed_always";
                let case_dir = base.join(label);
                let bundle_base = case_dir.join("bundle");
                let auth_dir = case_dir.join("private_auth");
                let anchor_dir = case_dir.join("spend_anchor");
                let run_id = RunId::from_bytes([0xF7; 16]);
                let mut sess = DataOpsSession::create(
                    &bundle_base,
                    run_id,
                    ArtifactWriteProfile::strict_final_only(),
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let run_dir = sess.sink().bundle().run_dir().to_path_buf();
                let mut coord = SwarmRoundCoordinator::initialize_with_signer(
                    run_id,
                    base_cfg.clone(),
                    LinearModel::new(2, 1).unwrap(),
                    &mut sess,
                    1_000,
                    Some(signer.clone()),
                )
                .unwrap();
                let trust = TrustPolicy::strict_with_key(*signer.public_key());
                coord
                    .configure_certified_dp_fedavg_with_policy(&run_dir, cert_profile, 1.0, &trust)
                    .unwrap();

                let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &run_dir).unwrap();
                let anchor =
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &run_dir, &auth_dir)
                        .unwrap();
                let creds = DpAuthorityCredentialsV1::from_master_seed([0x77; 32]).unwrap();
                let mut ctrl = DpAttemptControllerV1::new(
                    store,
                    anchor,
                    creds,
                    CoordinatorOwnershipGenerationV1::new(1, [0x11; 32]).unwrap(),
                );
                let domain_id = sha256_slices(&[b"h03-preflight-domain", label.as_bytes()]);
                ctrl.configure_genesis(
                    domain_id,
                    run_id,
                    cert_profile,
                    1.0,
                    DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                    &coord.parent_digest().to_hex(),
                    None,
                    1_500,
                )
                .unwrap();
                let cutoff = DpCollectionCutoffV1 {
                    clock_epoch_id: 1,
                    deadline_unix_secs: 500,
                };
                // First prove `begin_dp_attempt_with_authority` rejects an `Always` session on a
                // signed bundle under `ChargeAtSamplingLowRetention` BEFORE burning sampling-time
                // spend or advancing authority state.
                {
                    let charge_dir = case_dir.join("charge_at_sampling");
                    let charge_auth = charge_dir.join("private_auth");
                    let charge_anchor = charge_dir.join("spend_anchor");
                    let store_c =
                        FileDpAuthorityStoreV1::open_exclusive(&charge_auth, &run_dir).unwrap();
                    let anchor_c = FileDpSpendAnchorStoreV1::open_disjoint(
                        &charge_anchor,
                        &run_dir,
                        &charge_auth,
                    )
                    .unwrap();
                    let mut ctrl_c = DpAttemptControllerV1::new(
                        store_c,
                        anchor_c,
                        DpAuthorityCredentialsV1::from_master_seed([0x78; 32]).unwrap(),
                        CoordinatorOwnershipGenerationV1::new(1, [0x12; 32]).unwrap(),
                    );
                    let charge_domain =
                        sha256_slices(&[b"h03-preflight-domain-charge", label.as_bytes()]);
                    ctrl_c
                        .configure_genesis(
                            charge_domain,
                            run_id,
                            cert_profile,
                            1.0,
                            DpRecoveryProfileV1::ChargeAtSamplingLowRetention,
                            &coord.parent_digest().to_hex(),
                            None,
                            1_500,
                        )
                        .unwrap();
                    drop(sess);
                    let always_sess = DataOpsSession::open(
                        &run_dir,
                        ArtifactWriteProfile {
                            snapshot_profile: SnapshotProfile::Strict,
                            manifest_policy: ManifestRefreshPolicy::Always,
                        },
                        LockAcquisitionPolicy::FailFast,
                    )
                    .unwrap();
                    let before_begin = snapshot_dir(&run_dir);
                    let anchor_before_begin = snapshot_dir(&charge_anchor);
                    let begin_res = coord.begin_dp_attempt_with_authority(
                        &mut ctrl_c,
                        cutoff,
                        None,
                        &always_sess,
                        1_600,
                    );
                    assert!(
                        matches!(begin_res, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                        "{label} ChargeAtSamplingLowRetention begin_dp_attempt expected PermissionDenied, got {begin_res:?}"
                    );
                    assert_eq!(snapshot_dir(&run_dir), before_begin);
                    assert_eq!(snapshot_dir(&charge_anchor), anchor_before_begin);
                    assert_eq!(ctrl_c.tip().unwrap().state, DpAttemptStateV1::Configured);
                    assert_eq!(ctrl_c.tip().unwrap().spend_sequence, 0);

                    // Streaming(100) + IntervalN(6) on a freshly reopened signed bundle
                    // (`sink.write_count == 0`) hits the worst-case 6-write commit boundary
                    // (3 DataOps + 3 telemetry with fitness) and MUST reject before debit!
                    drop(always_sess);
                    let interval6_sess = DataOpsSession::open(
                        &run_dir,
                        ArtifactWriteProfile {
                            snapshot_profile: SnapshotProfile::Streaming {
                                snapshot_every_n_writes: 100,
                            },
                            manifest_policy: ManifestRefreshPolicy::IntervalN(6),
                        },
                        LockAcquisitionPolicy::FailFast,
                    )
                    .unwrap();
                    let before_i6 = snapshot_dir(&run_dir);
                    let anchor_before_i6 = snapshot_dir(&charge_anchor);
                    let res_i6 = coord.begin_dp_attempt_with_authority(
                        &mut ctrl_c,
                        cutoff,
                        None,
                        &interval6_sess,
                        1_600,
                    );
                    assert!(
                        matches!(res_i6, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                        "{label} Streaming+IntervalN(6) begin_dp_attempt expected PermissionDenied, got {res_i6:?}"
                    );
                    assert_eq!(snapshot_dir(&run_dir), before_i6);
                    assert_eq!(snapshot_dir(&charge_anchor), anchor_before_i6);
                    assert_eq!(ctrl_c.tip().unwrap().state, DpAttemptStateV1::Configured);
                    assert_eq!(ctrl_c.tip().unwrap().spend_sequence, 0);

                    // `coordinator_generation == u64::MAX - 1` and `current_round == u64::MAX`
                    // would make the subsequent commit fail unconditionally, so
                    // `begin_dp_attempt_with_authority` MUST fail before burning spend.
                    drop(interval6_sess);
                    let overflow_sess = DataOpsSession::open(
                        &run_dir,
                        ArtifactWriteProfile::strict_final_only(),
                        LockAcquisitionPolicy::FailFast,
                    )
                    .unwrap();
                    let saved_gen = coord.coordinator_generation;
                    coord.coordinator_generation = u64::MAX - 1;
                    let before_ov = snapshot_dir(&run_dir);
                    let anchor_before_ov = snapshot_dir(&charge_anchor);
                    let res_gen_ov = coord.begin_dp_attempt_with_authority(
                        &mut ctrl_c,
                        cutoff,
                        None,
                        &overflow_sess,
                        1_600,
                    );
                    coord.coordinator_generation = saved_gen;
                    assert!(
                        matches!(
                            res_gen_ov,
                            Err(RoundError::CoordinatorGenerationOverflow {
                                generation: u64::MAX
                            })
                        ),
                        "{label} gen u64::MAX - 1 expected CoordinatorGenerationOverflow, got {res_gen_ov:?}"
                    );
                    assert_eq!(snapshot_dir(&run_dir), before_ov);
                    assert_eq!(snapshot_dir(&charge_anchor), anchor_before_ov);
                    assert_eq!(ctrl_c.tip().unwrap().state, DpAttemptStateV1::Configured);
                    assert_eq!(ctrl_c.tip().unwrap().spend_sequence, 0);

                    let saved_round = coord.current_round;
                    coord.current_round = u64::MAX;
                    let res_round_ov = coord.begin_dp_attempt_with_authority(
                        &mut ctrl_c,
                        cutoff,
                        None,
                        &overflow_sess,
                        1_600,
                    );
                    coord.current_round = saved_round;
                    assert!(
                        matches!(
                            res_round_ov,
                            Err(RoundError::RoundIdOverflow { round_id: u64::MAX })
                        ),
                        "{label} round u64::MAX expected RoundIdOverflow, got {res_round_ov:?}"
                    );
                    assert_eq!(snapshot_dir(&run_dir), before_ov);
                    assert_eq!(snapshot_dir(&charge_anchor), anchor_before_ov);
                    assert_eq!(ctrl_c.tip().unwrap().state, DpAttemptStateV1::Configured);
                    assert_eq!(ctrl_c.tip().unwrap().spend_sequence, 0);
                }

                // Now sample cleanly under `FinalOnly`, then reopen under `Always` and prove
                // `finalize_dp_round_with_authority` itself also refuses before debit.
                let final_only_sess = DataOpsSession::open(
                    &run_dir,
                    ArtifactWriteProfile::strict_final_only(),
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let attempt_id = coord
                    .begin_dp_attempt_with_authority(
                        &mut ctrl,
                        cutoff,
                        None,
                        &final_only_sess,
                        1_600,
                    )
                    .unwrap();
                drop(final_only_sess);
                let mut always_sess = DataOpsSession::open(
                    &run_dir,
                    ArtifactWriteProfile {
                        snapshot_profile: SnapshotProfile::Strict,
                        manifest_policy: ManifestRefreshPolicy::Always,
                    },
                    LockAcquisitionPolicy::FailFast,
                )
                .unwrap();
                let before = snapshot_dir(&run_dir);
                let anchor_before = snapshot_dir(&anchor_dir);
                let res = coord
                    .finalize_dp_round_with_authority::<SgdOptimizer<LinearModel, 16>, DummyEvaluator, _, _>(
                        &mut ctrl,
                        &attempt_id,
                        DpCollectionClockReadingV1 {
                            clock_epoch_id: 1,
                            now_unix_secs: 500,
                        },
                        None,
                        None,
                        &mut always_sess,
                        2_000,
                    );
                assert!(
                    matches!(res, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                    "{label} finalize expected PermissionDenied, got {res:?}"
                );
                assert_eq!(snapshot_dir(&run_dir), before, "{label} wrote bundle files");
                assert_eq!(
                    snapshot_dir(&anchor_dir),
                    anchor_before,
                    "{label} mutated spend anchor before failing"
                );
                assert_eq!(
                    ctrl.tip().unwrap().state,
                    DpAttemptStateV1::AttemptSampled,
                    "{label} advanced DP authority past AttemptSampled before failing"
                );
                assert_eq!(
                    ctrl.tip().unwrap().spend_sequence,
                    0,
                    "{label} burned irreversible DP spend sequence before failing"
                );
                assert!(!run_dir.join(DP_LEDGER_REL_PATH).exists());
            }
        }

        // 4. Sibling commit paths (finalize_sparse_round, step_fedasync_verified_delivery,
        //    aggregate_lora_cohort_verified_round): unsigned coordinator over signed bundle ->
        //    PermissionDenied with zero CAS writes and unchanged round state.
        {
            // (4a) Sparse round
            let run_id = RunId::from_bytes([0xF8; 16]);
            let mut sess = DataOpsSession::create(
                base.join("sparse_unsigned"),
                run_id,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let run_dir = sess.sink().bundle().run_dir().to_path_buf();
            let mut coord = SwarmRoundCoordinator::initialize_with_signer(
                run_id,
                base_cfg.clone(),
                LinearModel::new(2, 1).unwrap(),
                &mut sess,
                1_000,
                None,
            )
            .unwrap();
            let beacon_secret = [0xAA; 32];
            let beacon_commit = SparseBeaconPolicyV1::precommit_digest(
                &coord.swarm_instance_id(),
                run_id,
                1,
                &beacon_secret,
            );
            let sparse_ctx = coord
                .begin_sparse_round_v1(
                    1,
                    SharedSeedScalingProfile::UnscaledProjectionV1,
                    SparseBeaconPolicyV1::PrecommittedHashLock {
                        commitment_digest: beacon_commit,
                    },
                )
                .unwrap();
            let ctx_digest = sparse_ctx.context_digest().unwrap();
            let mut comp1 = SharedSeedResidualCompressor::new(3, 1).unwrap();
            let (u1, comm1) = comp1.prepare_pre_seed_vector(&[0.1, 0.2, 0.3]).unwrap();
            let s1 = p1.establish_session(&mut coord, 1, 0x41, 100);
            let commit_wire = build_sparse_commitment_delivery(
                &p1,
                &coord,
                s1,
                1,
                1,
                100,
                &SharedSeedCommitmentMessageV1 {
                    context_digest: ctx_digest,
                    commitment: comm1,
                },
            );
            coord
                .submit_sparse_commitment_delivery(
                    &commit_wire,
                    DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                    100,
                )
                .unwrap();
            let (commitments_root, shared_round_seed) = coord
                .finalize_sparse_commitments_with_beacon(&SparseBeaconRevealV1 {
                    beacon_r: beacon_secret,
                    signature: None,
                })
                .unwrap();
            let (pl1, op1) = comp1
                .finalize_with_seed(&u1, &comm1, shared_round_seed)
                .unwrap();
            let open_wire = build_sparse_opening_delivery(
                &p1,
                &coord,
                s1,
                1,
                2,
                101,
                &SharedSeedOpeningMessageV1 {
                    context_digest: ctx_digest,
                    commitments_root,
                    shared_round_seed,
                    payload: pl1,
                    openings: op1,
                },
            );
            coord
                .submit_sparse_opening_delivery(&open_wire, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 101)
                .unwrap();
            sess.sink()
                .with_write_cap(|b, cap| b.finalize_manifest_unlocked(cap, Some(&signer)))
                .unwrap();
            let before = snapshot_dir(&run_dir);
            let res = coord.finalize_sparse_round::<SgdOptimizer<LinearModel, 16>, DummyEvaluator>(
                &[],
                None,
                None,
                &mut sess,
                2_000,
            );
            assert!(
                matches!(res, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                "sparse expected PermissionDenied, got {res:?}"
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(coord.current_round(), 1);

            // (4b) FedAsync round
            let run_id = RunId::from_bytes([0xF9; 16]);
            let mut sess = DataOpsSession::create(
                base.join("fedasync_unsigned"),
                run_id,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let run_dir = sess.sink().bundle().run_dir().to_path_buf();
            let mut coord = SwarmRoundCoordinator::initialize_with_signer(
                run_id,
                base_cfg.clone(),
                LinearModel::new(2, 1).unwrap(),
                &mut sess,
                1_000,
                None,
            )
            .unwrap();
            coord
                .enable_fedasync(
                    FedAsyncStalenessDescriptorV1 {
                        base_alpha: 0.5,
                        max_staleness_rounds: 2,
                        polynomial_decay_exponent: 0.5,
                    },
                    2,
                    None,
                )
                .unwrap();
            let s1 = p1.establish_session(&mut coord, 1, 0x42, 100);
            let fa_wire = p1.build_dense_delivery(
                &coord,
                s1,
                1,
                1,
                100,
                0,
                coord.parent_digest(),
                PayloadKindV1::ModelDeltaV1,
                &[0.1, 0.2, 0.3],
                0,
            );
            sess.sink()
                .with_write_cap(|b, cap| b.finalize_manifest_unlocked(cap, Some(&signer)))
                .unwrap();
            let before = snapshot_dir(&run_dir);
            let res = coord.step_fedasync_verified_delivery(
                &fa_wire,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1.0,
                &mut sess,
                2_000,
            );
            assert!(
                matches!(res, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                "fedasync expected PermissionDenied, got {res:?}"
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(coord.current_round(), 1);

            // (4c) LoRA cohort round
            let run_id = RunId::from_bytes([0xFA; 16]);
            let mut sess = DataOpsSession::create(
                base.join("lora_unsigned"),
                run_id,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let run_dir = sess.sink().bundle().run_dir().to_path_buf();
            let mut coord = SwarmRoundCoordinator::initialize_with_signer(
                run_id,
                base_cfg,
                linear_model_3_1(&[1.0, 2.0, 0.5, 0.25]),
                &mut sess,
                1_000,
                None,
            )
            .unwrap();
            let s1 = p1.establish_session(&mut coord, 1, 0x43, 100);
            let pair = LoraAdapterPairV1::try_new(
                LoRaAdapterDescriptorV1 {
                    target_module: "q_proj".to_string(),
                    tensor_a_name: "q_proj.lora_A".to_string(),
                    tensor_b_name: "q_proj.lora_B".to_string(),
                    rank: 1,
                    alpha: 1.0,
                },
                2,
                2,
                vec![0.1, 0.2],
                vec![0.3, 0.4],
            )
            .unwrap();
            let verified_lora =
                verify_lora_delivery(&mut coord, &p1, s1, 1, 1, 100, &pair).unwrap();
            sess.sink()
                .with_write_cap(|b, cap| b.finalize_manifest_unlocked(cap, Some(&signer)))
                .unwrap();
            let before = snapshot_dir(&run_dir);
            let mut base_w = vec![0.0f32; 4];
            let res = coord.aggregate_lora_cohort_verified_round(
                &[verified_lora],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: 8,
                },
                &FedAvg,
                Some(&mut base_w),
                1.0,
                &mut sess,
                2_000,
            );
            assert!(
                matches!(res, Err(RoundError::Io(ref e)) if e.kind() == io::ErrorKind::PermissionDenied),
                "lora expected PermissionDenied, got {res:?}"
            );
            assert_eq!(snapshot_dir(&run_dir), before);
            assert_eq!(coord.current_round(), 1);
        }

        let _ = fs::remove_dir_all(&base);
    }
}
