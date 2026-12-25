//! End-to-End Conformance Matrix for Amendment D & Plan Addendum #1, #2, #3, #5.1 (`Wave 17B-3`).
//!
//! Exercises:
//! - All 14 Amendment D injected-fault & recovery scenarios,
//! - The complete 4-profile × 4-crash-position recovery matrix (`Plan Addendum #2`),
//! - Independent private spend anchor rollback detection & 2-lineage concurrent domain-wide
//!   reservation atomicity (`Plan Addendum #1`),
//! - Live-process post-head legacy-resume mirror I/O error coherence for DP and non-DP callers
//!   (`Plan Addendum #3`),
//! - Originating coordinator context binding across Sync, FedAsync, LoRA, and Sparse Stage B/C
//!   submission proof tokens (`Plan Addendum #5.1`),
//! - Narrow authenticated recovery rehydration forgery rejection (`swarm-torch-core::dp`), and
//! - Real child-process OS termination (`TerminateProcess` / `SIGKILL`) across live crash seams.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Write as IoWrite};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use swarm_torch::artifacts::{
    read_committed_head_v1, read_validated_dp_ledger_v2, ArtifactWriteProfile,
    CheckpointContentDigestV1, CommittedHeadV1, CoordinatorResumeStateV2, DataOpsSession,
    DpAuthorityBindingModeV1, LockAcquisitionPolicy, ManifestEntryV1, ManifestV1,
    RunArtifactBundle, RunArtifactSink, TrustPolicy, DP_LEDGER_REL_PATH,
};
use swarm_torch::coordinator::{
    compute_optimizer_snapshot_digest_hex, encode_dense_update_payload_v2,
    encode_lora_update_payload_v2, encode_shared_seed_commitment_payload_v2,
    encode_shared_seed_opening_payload_v2, RoundCoordinatorConfig, RoundError,
    SparseBeaconPolicyV1, SparseBeaconRevealV1, SubmissionDecision, SwarmRoundCoordinator,
    UpdateKindV1, WeightingPolicyV1, COMPRESSION_SCHEMA_DENSE_F32_LE_V1,
    COMPRESSION_SCHEMA_LORA_PAIR_V1, COMPRESSION_SCHEMA_SHARED_SEED_COMMITMENT_V1,
    COMPRESSION_SCHEMA_SHARED_SEED_OPENING_V1,
};
use swarm_torch::dp_authority::{
    CoordinatorOwnershipGenerationV1, DpAttemptControllerV1, DpAttemptStateV1,
    DpAuthorityCredentialsV1, DpAuthorityError, DpAuthorityFaultHookV1, DpAuthorityHaltReasonV1,
    DpAuthorizedCutoffPolicyV1, DpCollectionClockReadingV1, DpCollectionCutoffV1,
    DpRecoveryOutcomeV1, DpRecoveryProfileV1, DpSpendAnchorStoreV1, FileDpAuthorityStoreV1,
    FileDpSpendAnchorStoreV1, PRIVATE_BLOB_MAGIC_V2,
};

fn clock_at_cutoff(cutoff: DpCollectionCutoffV1) -> DpCollectionClockReadingV1 {
    DpCollectionClockReadingV1 {
        clock_epoch_id: cutoff.clock_epoch_id,
        now_unix_secs: cutoff.deadline_unix_secs,
    }
}
use swarm_torch::mcp_inspector::McpInspectorServerV1;
use swarm_torch::report::load_report;
use swarm_torch_core::aggregation::{FedAsyncStalenessDescriptorV1, RobustAggregation};
use swarm_torch_core::compression::{
    SharedSeedCommitmentMessageV1, SharedSeedOpeningMessageV1, SharedSeedResidualCompressor,
    SharedSeedScalingProfile,
};
use swarm_torch_core::crypto::{sha256_bytes, KeyPair, MessageAuth, SessionHandshakeChallengeV2};
use swarm_torch_core::dp::{
    DpAdjacencyV1, DpConversionFormulaV1, DpFedAvgMechanismV1, DpFedAvgRoundInputV1,
    DpMechanismProfileV1, DpNoiseEntropyV1, DpUnitV1, PrivacyAccountingClassificationV1,
    SampledDpCohortV1, VerifiedDpMechanismRoundV1,
};
use swarm_torch_core::observe::RunId;
use swarm_torch_core::traits::{
    FitnessFunction, OptimizerStateSnapshotV1, PeerId, SwarmModel, SwarmOptimizer,
};
use swarm_torch_models::lora::{
    LoraAdapterPairV1, LoraAggregationModeV1, DEFAULT_MAX_FLORA_STACKED_RANK,
};
use swarm_torch_models::optim::SgdOptimizer;
use swarm_torch_models::safetensors_v1::LoRaAdapterDescriptorV1;
use swarm_torch_models::simple::LinearModel;
use swarm_torch_net::gossip::{
    BundledGossipDeliveryV2, InnerUpdateV2, PayloadKindV1, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_test_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("swarmtorch_17b3_{label}_{pid}_{seq}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct NoopFitness;
impl FitnessFunction for NoopFitness {
    type Model = LinearModel;
    type Error = swarm_torch_core::Error;

    fn evaluate(&self, _model: &Self::Model) -> swarm_torch_core::Result<f32> {
        Ok(0.75)
    }
}

struct CountingOptimizer {
    inner: SgdOptimizer<LinearModel, 16>,
    step_count: usize,
}

impl CountingOptimizer {
    fn new(lr: f32) -> Self {
        Self {
            inner: SgdOptimizer::<LinearModel, 16>::new(lr).expect("valid lr"),
            step_count: 0,
        }
    }
}

impl Clone for CountingOptimizer {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            step_count: self.step_count,
        }
    }
}

impl SwarmOptimizer for CountingOptimizer {
    type Model = LinearModel;
    type Error = swarm_torch_models::optim::OptimError;

    fn step(&mut self, model: &mut Self::Model, gradients: &[f32]) -> Result<(), Self::Error> {
        self.step_count += 1;
        self.inner.step(model, gradients)
    }

    fn learning_rate(&self) -> f32 {
        self.inner.learning_rate()
    }

    fn set_learning_rate(&mut self, lr: f32) {
        self.inner.set_learning_rate(lr);
    }

    fn snapshot_state(&self) -> swarm_torch_core::Result<Option<OptimizerStateSnapshotV1>> {
        self.inner.snapshot_state()
    }

    fn restore_state(
        &mut self,
        snapshot: &OptimizerStateSnapshotV1,
    ) -> swarm_torch_core::Result<()> {
        self.inner.restore_state(snapshot)
    }
}

struct PeerFixture {
    keypair: KeyPair,
    auth: MessageAuth,
    peer_id: PeerId,
}

impl PeerFixture {
    fn from_byte(b: u8) -> Self {
        let keypair = KeyPair::from_seed([b; 32]).expect("valid seed");
        let peer_id = keypair.peer_id();
        let auth = MessageAuth::new(keypair.clone());
        Self {
            keypair,
            auth,
            peer_id,
        }
    }
}

fn certified_dp_profile(max_epsilon: f64) -> DpMechanismProfileV1 {
    DpMechanismProfileV1 {
        unit: DpUnitV1::ClientLevel,
        adjacency: DpAdjacencyV1::AddRemoveOne,
        clipping_radius_tau: 1.0,
        noise_multiplier: 1.5,
        target_delta: 1e-5,
        max_epsilon,
        conversion_formula: DpConversionFormulaV1::Balle2020Tight,
        classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
    }
}

fn make_cohort(n: usize) -> Vec<PeerFixture> {
    (0..n)
        .map(|i| PeerFixture::from_byte((i as u8) + 11))
        .collect()
}

fn make_dp_config(peers: &[PeerFixture], update_kind: UpdateKindV1) -> RoundCoordinatorConfig {
    let mut allow = BTreeSet::new();
    for p in peers {
        allow.insert(p.peer_id);
    }
    RoundCoordinatorConfig {
        update_kind,
        aggregation: RobustAggregation::FedAvg,
        weighting_policy: WeightingPolicyV1::EqualPeerVote,
        authorized_cohort: allow,
        min_quorum: 3, // Deliberately higher than 0/1 to prove certified DP never gates on min_quorum
        max_staleness: 0,
        max_clock_skew_secs: 120,
    }
}

fn onboard_peer_v2(
    coord: &mut SwarmRoundCoordinator<LinearModel>,
    peer: &PeerFixture,
    epoch: u64,
    nonce_byte: u8,
    now_secs: u32,
) -> [u8; 32] {
    let challenge = SessionHandshakeChallengeV2 {
        swarm_instance_id: coord.swarm_instance_id(),
        run_id: *coord.run_id().as_bytes(),
        policy_digest: coord.context_policy_digest(),
        receiver_peer: coord.coordinator_peer_id(),
        sender_peer: peer.peer_id,
        requested_epoch: epoch,
        initial_sequence: 0,
        receiver_nonce: [nonce_byte; 32],
        issued_at_secs: now_secs,
    };
    let session_id = challenge.derive_session_id().expect("derive session id");
    coord
        .register_session_challenge_v2(challenge)
        .expect("register challenge");
    let sig = peer
        .auth
        .sign_session_handshake_v2(&challenge)
        .expect("sign handshake");
    coord
        .complete_session_handshake_v2(peer.keypair.public_key(), &sig, now_secs)
        .expect("complete handshake");
    session_id
}

#[allow(clippy::too_many_arguments)]
fn build_signed_delivery_with_payload(
    coord: &SwarmRoundCoordinator<LinearModel>,
    peer: &PeerFixture,
    session_id: [u8; 32],
    epoch: u64,
    seq: u64,
    round_id: u64,
    base_digest: CheckpointContentDigestV1,
    payload_kind: PayloadKindV1,
    compression_schema_version: u16,
    num_elements: u32,
    encoded_payload: Vec<u8>,
    now_secs: u32,
) -> Vec<u8> {
    let inner = InnerUpdateV2 {
        originator_public_key: *peer.keypair.public_key(),
        swarm_instance_id: coord.swarm_instance_id(),
        run_id: *coord.run_id().as_bytes(),
        round_id,
        contribution_id: seq,
        base_checkpoint_digest: *base_digest.as_bytes(),
        context_policy_digest: coord.context_policy_digest(),
        payload_kind,
        compression_schema_version,
        num_elements,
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
        now_secs,
    )
    .to_bytes()
    .expect("encode delivery")
}

#[allow(clippy::too_many_arguments)]
fn build_signed_dense_delivery(
    coord: &SwarmRoundCoordinator<LinearModel>,
    peer: &PeerFixture,
    session_id: [u8; 32],
    epoch: u64,
    seq: u64,
    round_id: u64,
    base_digest: CheckpointContentDigestV1,
    kind: PayloadKindV1,
    values: &[f32],
    now_secs: u32,
) -> Vec<u8> {
    let payload = encode_dense_update_payload_v2(values).expect("encode dense");
    build_signed_delivery_with_payload(
        coord,
        peer,
        session_id,
        epoch,
        seq,
        round_id,
        base_digest,
        kind,
        COMPRESSION_SCHEMA_DENSE_F32_LE_V1,
        values.len() as u32,
        payload,
        now_secs,
    )
}

fn init_certified_bundle_and_coord(
    bundle_root: &Path,
    run_id: RunId,
    peers: &[PeerFixture],
    profile: DpMechanismProfileV1,
    q: f64,
    update_kind: UpdateKindV1,
    manifest_signer: Option<KeyPair>,
) -> (DataOpsSession, SwarmRoundCoordinator<LinearModel>, PathBuf) {
    let mut session = DataOpsSession::create(
        bundle_root,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .expect("create session");
    let run_dir = session.sink().bundle().run_dir().to_path_buf();
    let cfg = make_dp_config(peers, update_kind);
    let mut model = LinearModel::new(2, 1).expect("linear model");
    model
        .load_parameters(&[1.0, -0.5, 0.25])
        .expect("load params");
    let trust = match &manifest_signer {
        Some(signer) => TrustPolicy::strict_with_key(*signer.public_key()),
        None => TrustPolicy::LegacyPermissive,
    };
    let mut coord = SwarmRoundCoordinator::initialize_with_signer(
        run_id,
        cfg,
        model,
        &mut session,
        1_000,
        manifest_signer,
    )
    .expect("init coord");
    coord
        .configure_certified_dp_fedavg_with_policy(&run_dir, profile, q, &trust)
        .expect("configure certified dp");
    (session, coord, run_dir)
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir dst");
    for entry in fs::read_dir(src).expect("read_dir") {
        let entry = entry.expect("entry");
        let name = entry.file_name();
        if name == "authority.lock" || name.to_string_lossy().ends_with(".lock") {
            continue;
        }
        let s = entry.path();
        let d = dst.join(&name);
        if entry.file_type().expect("ft").is_dir() {
            copy_dir_recursive(&s, &d);
        } else {
            fs::copy(&s, &d).expect("copy file");
        }
    }
}

fn hex_encode_32(bytes: [u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Narrow authenticated recovery rehydration rejects forged/unsigned/tampered records (`17B-3`).
#[test]
fn dp_narrow_authenticated_rehydration_rejects_forgery_and_tampering() {
    let peers: Vec<PeerId> = make_cohort(4).into_iter().map(|p| p.peer_id).collect();
    let run_id = RunId::from_bytes([7u8; 16]);
    let authority_kp = KeyPair::from_seed([41u8; 32]).unwrap();
    let rogue_kp = KeyPair::from_seed([99u8; 32]).unwrap();
    let auth = MessageAuth::new(authority_kp.clone());
    let rogue_auth = MessageAuth::new(rogue_kp);

    let cohort = SampledDpCohortV1::sample_poisson_os_rng_v1(&peers, 0.5, *run_id.as_bytes(), 1)
        .expect("sample cohort");
    let rec = cohort.to_recovery_record().expect("to_recovery_record");
    let digest = rec.canonical_recovery_signing_bytes().expect("digest");
    let valid_sig =
        auth.sign_prehashed_domain(swarm_torch_core::dp::DP_COHORT_RECOVERY_DOMAIN_V1, &digest);
    let rogue_sig = rogue_auth
        .sign_prehashed_domain(swarm_torch_core::dp::DP_COHORT_RECOVERY_DOMAIN_V1, &digest);

    // Valid authenticated rehydration succeeds and matches bit-for-bit.
    let rehydrated = SampledDpCohortV1::rehydrate_authenticated_v1(
        &rec,
        authority_kp.public_key(),
        valid_sig.as_bytes(),
        &peers,
    )
    .expect("valid rehydration");
    assert_eq!(rehydrated, cohort);

    // Wrong key / forged signature rejected.
    assert!(SampledDpCohortV1::rehydrate_authenticated_v1(
        &rec,
        authority_kp.public_key(),
        rogue_sig.as_bytes(),
        &peers,
    )
    .is_err());

    // Tampered cohort metadata rejected even with original signature.
    let mut tampered_rec = rec;
    tampered_rec.round_id = 2;
    assert!(SampledDpCohortV1::rehydrate_authenticated_v1(
        &tampered_rec,
        authority_kp.public_key(),
        valid_sig.as_bytes(),
        &peers,
    )
    .is_err());

    // Proof rehydration: valid passes, 1-ULP output tamper rejected.
    let profile = certified_dp_profile(10.0);
    let outcome = DpFedAvgMechanismV1::execute_round_v1(
        profile,
        DpFedAvgRoundInputV1 {
            run_id_bytes: *run_id.as_bytes(),
            round_id: 1,
            parent_digest_bytes: [3u8; 32],
            parameter_dim: 3,
            sampled_cohort: &cohort,
            noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
            client_updates: &[],
        },
    )
    .expect("dp execute");
    let proof_rec = outcome.proof.to_recovery_record().expect("proof rec");
    let proof_digest = proof_rec
        .canonical_recovery_signing_bytes()
        .expect("digest");
    let proof_sig = auth.sign_prehashed_domain(
        swarm_torch_core::dp::DP_PROOF_RECOVERY_DOMAIN_V1,
        &proof_digest,
    );
    let rehydrated_proof = VerifiedDpMechanismRoundV1::rehydrate_authenticated_v1(
        &proof_rec,
        &outcome.noisy_mean_update,
        authority_kp.public_key(),
        proof_sig.as_bytes(),
    )
    .expect("rehydrate proof");
    assert_eq!(rehydrated_proof, outcome.proof);

    let mut tampered_vec = outcome.noisy_mean_update;
    tampered_vec[0] = f32::from_bits(tampered_vec[0].to_bits() ^ 1);
    assert!(VerifiedDpMechanismRoundV1::rehydrate_authenticated_v1(
        &proof_rec,
        &tampered_vec,
        authority_kp.public_key(),
        proof_sig.as_bytes(),
    )
    .is_err());
}

/// Plan Addendum #1:
/// 1) Independent spend anchor detects private-journal backup rollback even when public model
///    generation stays constant (`generation == 0`).
/// 2) Two concurrent training lineages sharing one `privacy_domain_id` racing for the final
///    affordable budget slot serialize atomically: **exactly one succeeds**.
#[test]
fn plan_addendum_1_spend_anchor_rollback_and_domain_concurrency() {
    let base = unique_test_dir("addendum1");
    let bundle_a = base.join("bundle_a");
    let bundle_b = base.join("bundle_b");
    let auth_a = base.join("private_auth_a");
    let auth_a_backup = base.join("private_auth_a_backup");
    let anchor_dir = base.join("independent_spend_anchor");

    let domain_id = sha256_bytes(b"domain-addendum-1");
    let creds = DpAuthorityCredentialsV1::from_master_seed([21u8; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let profile = certified_dp_profile(10.0);
    let run_a = RunId::from_bytes([1u8; 16]);
    let (mut sess_a, mut coord_a, bundle_a) = init_certified_bundle_and_coord(
        &bundle_a,
        run_a,
        &peers,
        profile,
        1.0,
        UpdateKindV1::ModelDeltaV1 {
            server_learning_rate: 1.0,
        },
        None,
    );

    // Part 1: Backup journal at Configured (gen 0, spend_seq 0), then debit & crash before
    // SanitizedDurable (public model generation STILL 0!), then restore old journal -> MUST HALT!
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_a, &bundle_a).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_a, &auth_a).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            domain_id,
            run_a,
            profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord_a.parent_digest().to_hex(),
            None,
            2_000,
        )
        .unwrap();
        copy_dir_recursive(&auth_a, &auth_a_backup);

        let attempt_id = coord_a
            .begin_dp_attempt_with_authority(
                &mut ctrl,
                DpCollectionCutoffV1 {
                    clock_epoch_id: 1,
                    deadline_unix_secs: 500,
                },
                None,
                &sess_a,
                2_100,
            )
            .unwrap();
        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized));
        let err = coord_a.finalize_dp_round_with_authority::<CountingOptimizer, NoopFitness, _, _>(
            &mut ctrl,
            &attempt_id,
            DpCollectionClockReadingV1 {
                clock_epoch_id: 1,
                now_unix_secs: 500,
            },
            None,
            None,
            &mut sess_a,
            2_200,
        );
        assert!(err.is_err());
        assert_eq!(read_committed_head_v1(&bundle_a).unwrap().generation, 0);
    }

    fs::remove_dir_all(&auth_a).unwrap();
    copy_dir_recursive(&auth_a_backup, &auth_a);

    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_a, &bundle_a).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_a, &auth_a).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let outcome = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess_a.sink()),
                &TrustPolicy::LegacyPermissive,
                2_300,
            )
            .unwrap();
        match outcome {
            DpRecoveryOutcomeV1::Halted(DpAuthorityHaltReasonV1::SpendAnchorRollbackDetected {
                anchor_spend_sequence,
                journal_spend_sequence,
            }) => {
                assert_eq!(anchor_spend_sequence, 1);
                assert_eq!(journal_spend_sequence, 0);
            }
            other => panic!("expected SpendAnchorRollbackDetected halt, got {other:?}"),
        }
        assert!(matches!(
            ctrl.begin_attempt(
                1,
                &peer_ids,
                &coord_a.parent_digest().to_hex(),
                None,
                DpCollectionCutoffV1 {
                    clock_epoch_id: 1,
                    deadline_unix_secs: 600,
                },
                Some(&bundle_a),
                2_400,
            ),
            Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorRollbackDetected { .. }
            ))
        ));
    }

    // Part 2: Two concurrent training lineages sharing one privacy_domain_id compete for the FINAL
    // affordable budget reservation -> EXACTLY ONE succeeds!
    let tight_domain = sha256_bytes(b"domain-tight-concurrency");
    let tight_anchor_dir = base.join("tight_anchor");
    let single_step =
        swarm_torch_core::dp::compute_round_rdp_schedule_enclosure_v2(1.0, 1.5).unwrap();
    let conv1 = swarm_torch_core::dp::convert_rdp_to_approx_dp_enclosure_v2(
        &single_step.orders,
        1e-5,
        DpConversionFormulaV1::Balle2020Tight,
    )
    .unwrap();
    let double_orders = swarm_torch_core::dp::compose_rdp_schedules_upper_v2(
        &single_step.orders,
        &single_step.orders,
    )
    .unwrap();
    let conv2 = swarm_torch_core::dp::convert_rdp_to_approx_dp_enclosure_v2(
        &double_orders,
        1e-5,
        DpConversionFormulaV1::Balle2020Tight,
    )
    .unwrap();
    let tight_max_eps = (conv1.epsilon_upper + conv2.epsilon_upper) * 0.5;
    let tight_profile = certified_dp_profile(tight_max_eps);

    let auth_c1 = base.join("concurrent_auth_1");
    let auth_c2 = base.join("concurrent_auth_2");
    fs::create_dir_all(&bundle_b).unwrap();
    let run_1 = RunId::from_bytes([10u8; 16]);
    let run_2 = RunId::from_bytes([20u8; 16]);
    let genesis_digest = hex_encode_32([5u8; 32]);

    {
        let s1 = FileDpAuthorityStoreV1::open_exclusive(&auth_c1, &bundle_a).unwrap();
        let a1 = FileDpSpendAnchorStoreV1::open_disjoint(&tight_anchor_dir, &bundle_a, &auth_c1)
            .unwrap();
        let mut c1 = DpAttemptControllerV1::new(
            s1,
            a1,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [11u8; 32]).unwrap(),
        );
        c1.configure_genesis(
            tight_domain,
            run_1,
            tight_profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &genesis_digest,
            None,
            3_000,
        )
        .unwrap();

        let s2 = FileDpAuthorityStoreV1::open_exclusive(&auth_c2, &bundle_b).unwrap();
        let a2 = FileDpSpendAnchorStoreV1::open_disjoint(&tight_anchor_dir, &bundle_b, &auth_c2)
            .unwrap();
        let mut c2 = DpAttemptControllerV1::new(
            s2,
            a2,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [22u8; 32]).unwrap(),
        );
        c2.configure_genesis(
            tight_domain,
            run_2,
            tight_profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &genesis_digest,
            None,
            3_001,
        )
        .unwrap();
    }

    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for (idx, (auth_dir, bundle_dir, run_id)) in [
        (auth_c1, bundle_a.clone(), run_1),
        (auth_c2, bundle_b.clone(), run_2),
    ]
    .into_iter()
    .enumerate()
    {
        let bar = Arc::clone(&barrier);
        let anchor_p = tight_anchor_dir.clone();
        let creds_c = creds.clone();
        let peer_ids_c = peer_ids.clone();
        let genesis_c = genesis_digest.clone();
        handles.push(thread::spawn(move || {
            let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
            let anchor =
                FileDpSpendAnchorStoreV1::open_disjoint(&anchor_p, &bundle_dir, &auth_dir).unwrap();
            let mut ctrl = DpAttemptControllerV1::new(
                store,
                anchor,
                creds_c,
                CoordinatorOwnershipGenerationV1::new(2, [(idx as u8) + 31; 32]).unwrap(),
            );
            let _ = ctrl
                .recover_and_reconcile(&peer_ids_c, None, &TrustPolicy::LegacyPermissive, 3_100)
                .unwrap();
            bar.wait();
            let res = ctrl.begin_attempt(
                1,
                &peer_ids_c,
                &genesis_c,
                None,
                DpCollectionCutoffV1 {
                    clock_epoch_id: 1,
                    deadline_unix_secs: 900,
                },
                None,
                3_200 + (idx as u64),
            );
            (
                run_id,
                res.is_ok(),
                matches!(res, Err(DpAuthorityError::PrivacyBudgetExhausted)),
            )
        }));
    }

    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let successes = results.iter().filter(|r| r.1).count();
    let exhausted = results.iter().filter(|r| r.2).count();
    assert_eq!(
        successes, 1,
        "exactly one concurrent lineage must win final domain reservation: {results:?}"
    );
    assert_eq!(
        exhausted, 1,
        "losing concurrent lineage must observe PrivacyBudgetExhausted: {results:?}"
    );

    let _ = fs::remove_dir_all(&base);
}

/// Plan Addendum #2: Complete 4-Profile (5 variants incl. both `HaltAfterMidRoundCrash` charge
/// modes) × 4-Crash-Position Recovery Matrix (20 cells!), asserting `attempt_id`, sample identity,
/// mechanism invocation count, cumulative accounting, public ledger projection, reservation cleanup,
/// real authenticated `committed_head.json` reconciliation, result/package digest, and model/optimizer
/// application count on every cell!
#[test]
fn plan_addendum_2_full_4x4_profile_crash_matrix() {
    let profiles = [
        DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
        DpRecoveryProfileV1::ChargeAtSamplingResumable,
        DpRecoveryProfileV1::ChargeAtSamplingLowRetention,
        DpRecoveryProfileV1::HaltAfterMidRoundCrash {
            charge_at_sampling: true,
        },
        DpRecoveryProfileV1::HaltAfterMidRoundCrash {
            charge_at_sampling: false,
        },
    ];

    for (p_idx, &recovery_profile) in profiles.iter().enumerate() {
        for crash_pos in 0..4u8 {
            let base = unique_test_dir(&format!("matrix_p{p_idx}_c{crash_pos}"));
            let bundle_dir = base.join("bundle");
            let auth_dir = base.join("private_auth");
            let anchor_dir = base.join("private_anchor");

            let domain_id = sha256_bytes(&[b'M', p_idx as u8, crash_pos]);
            let creds =
                DpAuthorityCredentialsV1::from_master_seed([50 + (p_idx as u8); 32]).unwrap();
            let manifest_signer = KeyPair::from_seed([60 + (p_idx as u8); 32]).unwrap();
            let strict_policy = TrustPolicy::strict_with_key(*manifest_signer.public_key());
            let peers = make_cohort(4);
            let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
            let dp_profile = certified_dp_profile(20.0);
            let run_id = RunId::from_bytes([100 + (p_idx as u8) * 10 + crash_pos; 16]);
            let cutoff = DpCollectionCutoffV1 {
                clock_epoch_id: 7,
                deadline_unix_secs: 1_000,
            };

            let (mut session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
                &bundle_dir,
                run_id,
                &peers,
                dp_profile,
                0.75,
                UpdateKindV1::GradientV1,
                Some(manifest_signer.clone()),
            );
            let mut opt = CountingOptimizer::new(0.1);
            let mut mechanism_invocations = 0usize;

            let initial_attempt_id;
            let initial_sample_digest;
            let mut expected_sanitized_digest: Option<[u8; 32]> = None;
            let mut expected_checkpoint_digest: Option<String> = None;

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
                    domain_id,
                    run_id,
                    dp_profile,
                    0.75,
                    recovery_profile,
                    &coord.parent_digest().to_hex(),
                    None,
                    10_000,
                )
                .unwrap();

                if crash_pos == 0 {
                    ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterSampledCommit));
                    let res = coord
                        .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &session, 10_100);
                    assert!(res.is_err());
                    let tip = ctrl.tip().unwrap();
                    initial_attempt_id = tip.attempt_id.clone().unwrap();
                    initial_sample_digest = tip
                        .cohort_blob_ref
                        .as_ref()
                        .map(|r| r.plaintext_sha256_hex.clone());
                } else {
                    initial_attempt_id = coord
                        .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &session, 10_100)
                        .unwrap();
                    initial_sample_digest = ctrl
                        .tip()
                        .unwrap()
                        .cohort_blob_ref
                        .as_ref()
                        .map(|r| r.plaintext_sha256_hex.clone());

                    match crash_pos {
                        1 => {
                            ctrl.set_fault_hook(Some(
                                DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized,
                            ));
                            let err = coord
                                .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                                    &mut ctrl,
                                    &initial_attempt_id,
                                    clock_at_cutoff(cutoff),
                                    Some(&mut opt),
                                    None,
                                    &mut session,
                                    10_200,
                                );
                            assert!(err.is_err());
                            assert_eq!(opt.step_count, 0);
                        }
                        2 => {
                            ctrl.set_fault_hook(Some(
                                DpAuthorityFaultHookV1::FailAfterSanitizedBeforePostProcess,
                            ));
                            mechanism_invocations += 1;
                            let err = coord
                                .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                                    &mut ctrl,
                                    &initial_attempt_id,
                                    clock_at_cutoff(cutoff),
                                    Some(&mut opt),
                                    None,
                                    &mut session,
                                    10_200,
                                );
                            assert!(err.is_err());
                            assert_eq!(opt.step_count, 0);
                            let att = ctrl.tip().unwrap().execution_attestation.as_ref().unwrap();
                            expected_sanitized_digest = Some(sha256_bytes(
                                att.sanitized_output_digest_sha256_hex.as_bytes(),
                            ));
                        }
                        3 => {
                            // Real post-publication crash seam (`[H4]`): executes the full real
                            // `commit_round_plan_v1` (CAS + signed manifest + `committed_head.json`
                            // + `dp/ledger.ndjson`) and faults immediately BEFORE `record_committed`
                            // writes `Committed` to the private authority journal!
                            ctrl.set_fault_hook(Some(
                                DpAuthorityFaultHookV1::FailAfterPublicCommitBeforeJournalCommitted,
                            ));
                            mechanism_invocations += 1;
                            let err = coord
                                .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                                    &mut ctrl,
                                    &initial_attempt_id,
                                    clock_at_cutoff(cutoff),
                                    Some(&mut opt),
                                    None,
                                    &mut session,
                                    10_200,
                                );
                            assert!(err.is_err());
                            let tip_pub = ctrl.tip().unwrap().publication_identity.clone().unwrap();
                            assert_eq!(
                                ctrl.tip().unwrap().state,
                                DpAttemptStateV1::PublicationReady
                            );
                            expected_checkpoint_digest =
                                Some(tip_pub.checkpoint_digest_hex.clone());
                        }
                        _ => unreachable!(),
                    }
                }
            }
            drop(session);

            // Restart cleanly & recover!
            let (mut session2, _) = DataOpsSession::resume(
                &bundle_dir,
                ArtifactWriteProfile::default(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let mut opt2 = CountingOptimizer::new(0.1);
            let mut coord2 = SwarmRoundCoordinator::resume_exact_training_state(
                make_dp_config(&peers, UpdateKindV1::GradientV1),
                LinearModel::new(2, 1).unwrap(),
                Some(&mut opt2),
                &session2,
                &strict_policy,
            )
            .expect("exact training resume must succeed cleanly on every real crash cell")
            .with_manifest_signer(manifest_signer);
            if !coord2.supports_certified_differential_privacy() {
                coord2
                    .configure_certified_dp_fedavg_with_policy(
                        &bundle_dir,
                        dp_profile,
                        0.75,
                        &strict_policy,
                    )
                    .unwrap();
            }
            let store2 = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
            let anchor2 =
                FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                    .unwrap();
            let mut ctrl2 = DpAttemptControllerV1::new(
                store2,
                anchor2,
                creds.clone(),
                CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
            );
            let recovery = ctrl2
                .recover_and_reconcile_with_sink(
                    &peer_ids,
                    Some(session2.sink()),
                    &strict_policy,
                    11_000,
                )
                .unwrap();

            match (recovery_profile, crash_pos) {
                (DpRecoveryProfileV1::ResumeWithDeferredExpenditure, 0) => {
                    let DpRecoveryOutcomeV1::ResumeCollection(resumed) = recovery else {
                        panic!("expected ResumeCollection, got {recovery:?}");
                    };
                    assert_eq!(resumed.attempt_id, initial_attempt_id);
                    assert!(!resumed.already_charged);
                    assert_eq!(resumed.collection_cutoff, cutoff);
                    coord2.restore_resumed_dp_attempt(&resumed).unwrap();
                    let summary = coord2
                        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                            &mut ctrl2,
                            &resumed.attempt_id,
                            clock_at_cutoff(resumed.collection_cutoff),
                            Some(&mut opt2),
                            None,
                            &mut session2,
                            11_100,
                        )
                        .unwrap();
                    mechanism_invocations += 1;
                    assert_eq!(mechanism_invocations, 1);
                    assert_eq!(opt2.step_count, 1);
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                    assert_eq!(ctrl2.tip().unwrap().spend_sequence, 1);
                    assert!(!summary.content_digest.to_hex().is_empty());
                }
                (DpRecoveryProfileV1::ChargeAtSamplingResumable, 0) => {
                    let DpRecoveryOutcomeV1::ResumeCollection(resumed) = recovery else {
                        panic!("expected ResumeCollection, got {recovery:?}");
                    };
                    assert_eq!(resumed.attempt_id, initial_attempt_id);
                    assert!(resumed.already_charged);
                    assert_eq!(
                        ctrl2
                            .tip()
                            .unwrap()
                            .cohort_blob_ref
                            .as_ref()
                            .map(|r| r.plaintext_sha256_hex.clone()),
                        initial_sample_digest
                    );
                    coord2.restore_resumed_dp_attempt(&resumed).unwrap();
                    let _ = coord2
                        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                            &mut ctrl2,
                            &resumed.attempt_id,
                            clock_at_cutoff(resumed.collection_cutoff),
                            Some(&mut opt2),
                            None,
                            &mut session2,
                            11_100,
                        )
                        .unwrap();
                    mechanism_invocations += 1;
                    assert_eq!(mechanism_invocations, 1);
                    assert_eq!(opt2.step_count, 1);
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                    assert_eq!(ctrl2.tip().unwrap().spend_sequence, 1);
                }
                (DpRecoveryProfileV1::ChargeAtSamplingLowRetention, 0) => {
                    let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab) = recovery else {
                        panic!("expected AbandonedNeedsFreshAttempt, got {recovery:?}");
                    };
                    assert_eq!(ab.abandoned_attempt_id, initial_attempt_id);
                    assert!(initial_sample_digest.is_none());
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                    assert_eq!(ctrl2.tip().unwrap().spend_sequence, 1);
                    let fresh_id = coord2
                        .begin_dp_attempt_with_authority(
                            &mut ctrl2, cutoff, None, &session2, 11_100,
                        )
                        .unwrap();
                    assert_ne!(fresh_id, initial_attempt_id);
                    let _ = coord2
                        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                            &mut ctrl2,
                            &fresh_id,
                            clock_at_cutoff(cutoff),
                            Some(&mut opt2),
                            None,
                            &mut session2,
                            11_200,
                        )
                        .unwrap();
                    assert_eq!(opt2.step_count, 1);
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 2);
                    assert_eq!(ctrl2.tip().unwrap().spend_sequence, 2);
                }
                (DpRecoveryProfileV1::HaltAfterMidRoundCrash { charge_at_sampling }, 0) => {
                    assert!(matches!(
                        recovery,
                        DpRecoveryOutcomeV1::Halted(
                            DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy { .. }
                        )
                    ));
                    assert_eq!(opt2.step_count, 0);
                    let anchor_rec = ctrl2
                        .spend_anchor()
                        .load_anchor(&hex_encode_32(domain_id), creds.public_key_bytes())
                        .unwrap()
                        .unwrap();
                    assert!(
                        anchor_rec.active_reservations.is_empty(),
                        "HaltAfterMidRoundCrash must release uncommitted domain reservations ([H2])"
                    );
                    if charge_at_sampling {
                        let ledger = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
                        assert_eq!(ledger.entries_v2.len(), 1);
                        assert_eq!(ledger.abandoned_attempt_count, 1);
                    } else {
                        assert!(!bundle_dir.join(DP_LEDGER_REL_PATH).exists());
                    }
                }

                (
                    DpRecoveryProfileV1::ResumeWithDeferredExpenditure
                    | DpRecoveryProfileV1::ChargeAtSamplingResumable
                    | DpRecoveryProfileV1::ChargeAtSamplingLowRetention,
                    1,
                ) => {
                    let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab) = recovery else {
                        panic!("expected AbandonedNeedsFreshAttempt, got {recovery:?}");
                    };
                    assert_eq!(ab.abandoned_attempt_id, initial_attempt_id);
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                    assert_eq!(ctrl2.tip().unwrap().spend_sequence, 1);
                    let fresh_id = coord2
                        .begin_dp_attempt_with_authority(
                            &mut ctrl2, cutoff, None, &session2, 11_100,
                        )
                        .unwrap();
                    assert_ne!(fresh_id, initial_attempt_id);
                    let _ = coord2
                        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                            &mut ctrl2,
                            &fresh_id,
                            clock_at_cutoff(cutoff),
                            Some(&mut opt2),
                            None,
                            &mut session2,
                            11_200,
                        )
                        .unwrap();
                    assert_eq!(opt2.step_count, 1);
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 2);
                    assert_eq!(ctrl2.tip().unwrap().spend_sequence, 2);
                }
                (DpRecoveryProfileV1::HaltAfterMidRoundCrash { .. }, 1) => {
                    assert!(matches!(
                        recovery,
                        DpRecoveryOutcomeV1::Halted(
                            DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy { .. }
                        )
                    ));
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                    assert_eq!(opt2.step_count, 0);
                    let ledger = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
                    assert_eq!(ledger.entries_v2.len(), 1);
                    assert_eq!(ledger.abandoned_attempt_count, 1);
                }

                (
                    DpRecoveryProfileV1::ResumeWithDeferredExpenditure
                    | DpRecoveryProfileV1::ChargeAtSamplingResumable
                    | DpRecoveryProfileV1::ChargeAtSamplingLowRetention,
                    2,
                ) => {
                    let DpRecoveryOutcomeV1::ResumePostProcessing(san) = recovery else {
                        panic!("expected ResumePostProcessing, got {recovery:?}");
                    };
                    assert_eq!(san.attempt_id, initial_attempt_id);
                    assert_eq!(
                        Some(sha256_bytes(
                            san.execution_attestation
                                .sanitized_output_digest_sha256_hex
                                .as_bytes()
                        )),
                        expected_sanitized_digest
                    );
                    let _ = coord2
                        .resume_post_processing_with_authority::<_, NoopFitness, _, _>(
                            &mut ctrl2,
                            &san,
                            Some(&mut opt2),
                            None,
                            &mut session2,
                            11_100,
                        )
                        .unwrap();
                    assert_eq!(mechanism_invocations, 1);
                    assert_eq!(opt2.step_count, 1);
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                    assert_eq!(ctrl2.tip().unwrap().spend_sequence, 1);
                }
                (DpRecoveryProfileV1::HaltAfterMidRoundCrash { .. }, 2) => {
                    match recovery {
                        DpRecoveryOutcomeV1::Halted(
                            DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy { crashed_state },
                        ) => {
                            assert_eq!(
                                crashed_state,
                                "sanitized_durable_post_sanitization_boundary"
                            );
                        }
                        other => panic!("expected post-sanitization halt, got {other:?}"),
                    }
                    assert_eq!(opt2.step_count, 0);
                    assert_eq!(mechanism_invocations, 1);
                    let ledger = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
                    assert_eq!(ledger.entries_v2.len(), 1);
                    assert_eq!(ledger.abandoned_attempt_count, 1);
                }

                (
                    DpRecoveryProfileV1::ResumeWithDeferredExpenditure
                    | DpRecoveryProfileV1::ChargeAtSamplingResumable
                    | DpRecoveryProfileV1::ChargeAtSamplingLowRetention,
                    3,
                ) => {
                    let DpRecoveryOutcomeV1::ReconciledCommitted(comm) = recovery else {
                        panic!("expected ReconciledCommitted, got {recovery:?}");
                    };
                    assert_eq!(comm.attempt_id, initial_attempt_id);
                    assert_eq!(
                        Some(comm.publication_identity.checkpoint_digest_hex),
                        expected_checkpoint_digest
                    );
                    assert_eq!(ctrl2.tip().unwrap().state, DpAttemptStateV1::Committed);
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                    assert_eq!(mechanism_invocations, 1);
                    // Process 1 committed the round (1 optimizer step); Process 2 reconciled
                    // the already-published head without re-applying the optimizer!
                    assert_eq!(opt.step_count, 1);
                    assert_eq!(opt2.step_count, 0);
                    assert_eq!(opt.step_count + opt2.step_count, 1);
                    assert_eq!(coord2.current_round(), 2);
                    assert_eq!(
                        Some(coord2.parent_digest().to_hex()),
                        expected_checkpoint_digest
                    );
                }
                (DpRecoveryProfileV1::HaltAfterMidRoundCrash { .. }, 3) => {
                    match recovery {
                        DpRecoveryOutcomeV1::CommittedThenHalted { committed, reason } => {
                            assert_eq!(committed.attempt_id, initial_attempt_id);
                            assert_eq!(
                                Some(committed.publication_identity.checkpoint_digest_hex),
                                expected_checkpoint_digest
                            );
                            assert!(matches!(
                                reason,
                                DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy {
                                    crashed_state
                                } if crashed_state == "post_publication_next_round_halted"
                            ));
                        }
                        other => panic!("expected CommittedThenHalted, got {other:?}"),
                    }
                    assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                    assert_eq!(opt.step_count, 1);
                    assert_eq!(opt2.step_count, 0);
                    assert_eq!(coord2.current_round(), 2);
                }
                _ => unreachable!(),
            }

            let _ = fs::remove_dir_all(&base);
        }
    }
}

/// Amendment D Cases 1–14 comprehensive coverage.
#[test]
fn amendment_d_cases_1_through_14_conformance() {
    let base = unique_test_dir("amendment_d_14");
    let bundle_dir = base.join("bundle");
    let auth_dir = base.join("private_auth");
    let anchor_dir = base.join("private_anchor");

    let domain_id = sha256_bytes(b"domain-amendment-d-14");
    let creds = DpAuthorityCredentialsV1::from_master_seed([77u8; 32]).unwrap();
    let manifest_signer = KeyPair::from_seed([78u8; 32]).unwrap();
    let manifest_pubkey = *manifest_signer.public_key();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(25.0);
    let run_id = RunId::from_bytes([77u8; 16]);
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 42,
        deadline_unix_secs: 5_000,
    };

    // Case 14 boundary exclusion: private authority/anchor MUST NOT overlap bundle dir.
    assert!(matches!(
        FileDpAuthorityStoreV1::open_exclusive(&bundle_dir, &bundle_dir),
        Err(DpAuthorityError::InvalidBoundaryPath(_))
    ));
    assert!(matches!(
        FileDpAuthorityStoreV1::open_exclusive(bundle_dir.join("private_sub"), &bundle_dir),
        Err(DpAuthorityError::InvalidBoundaryPath(_))
    ));

    let (session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &bundle_dir,
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        Some(manifest_signer.clone()),
    );

    // Case 1: Crash after Round-0 Configured, before first sample -> restores cleanly!
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterConfigure));
        assert!(ctrl
            .configure_genesis(
                domain_id,
                run_id,
                dp_profile,
                1.0,
                DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                &coord.parent_digest().to_hex(),
                None,
                1_000,
            )
            .is_err());
    }
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let rec = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(session.sink()),
                &TrustPolicy::strict_with_key(manifest_pubkey),
                1_050,
            )
            .unwrap();
        assert!(matches!(
            rec,
            DpRecoveryOutcomeV1::ReadyForNextRound {
                committed_rounds: 0,
                spend_sequence: 0,
                model_generation: 0,
                ..
            }
        ));

        // Case 11: Second concurrent coordinator cannot open the same exclusive authority!
        assert!(matches!(
            FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir),
            Err(DpAuthorityError::LockUnavailable(_))
        ));

        let attempt1 = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &session, 1_100)
            .unwrap();

        // Case 10: Certified DP `has_quorum()` never gates on min_quorum=3; `has_quorum_at` obeys deadline
        // and rejects wrong clock_epoch_id.
        assert!(!coord.has_quorum());
        assert!(!coord.has_quorum_at(42, 4_999).unwrap());
        assert!(coord.has_quorum_at(42, 5_000).unwrap());
        assert!(matches!(
            coord.has_quorum_at(99, 5_000),
            Err(RoundError::DpCollectionClockEpochMismatch {
                expected: 42,
                got: 99
            })
        ));

        // Case 3: Admit peer 0 update durably (fault right after durable write) + peer 1 equivocates!
        let sid0 = onboard_peer_v2(&mut coord, &peers[0], 1, 1, 100);
        let d0 = build_signed_dense_delivery(
            &coord,
            &peers[0],
            sid0,
            1,
            1,
            1,
            coord.parent_digest(),
            PayloadKindV1::GradientV1,
            &[0.2, -0.1, 0.3],
            100,
        );
        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterUpdateDurable));
        assert!(coord
            .submit_verified_delivery_with_authority(
                &mut ctrl,
                &attempt1,
                &d0,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1_110,
            )
            .is_err());

        let sid1 = onboard_peer_v2(&mut coord, &peers[1], 1, 2, 100);
        let d1a = build_signed_dense_delivery(
            &coord,
            &peers[1],
            sid1,
            1,
            1,
            1,
            coord.parent_digest(),
            PayloadKindV1::GradientV1,
            &[0.1, 0.1, 0.1],
            100,
        );
        let d1b = build_signed_dense_delivery(
            &coord,
            &peers[1],
            sid1,
            1,
            2,
            1,
            coord.parent_digest(),
            PayloadKindV1::GradientV1,
            &[0.9, 0.9, 0.9],
            100,
        );
        let _ = coord
            .submit_verified_delivery_with_authority(
                &mut ctrl,
                &attempt1,
                &d1a,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1_120,
            )
            .unwrap();
        assert!(matches!(
            coord.submit_verified_delivery_with_authority(
                &mut ctrl,
                &attempt1,
                &d1b,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1_125,
            ),
            Err(RoundError::EquivocationRejected { .. })
        ));
    }

    // Case 4: Five consecutive pre-evaluation restarts -> exact same attempt_id, sample, cutoff,
    // peer 0's durably accepted update, and peer 1's private equivocation survive all 5 restarts!
    let mut recovered_attempt_id = String::new();
    for restart_idx in 0..5u64 {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(3 + restart_idx, [(restart_idx as u8) + 10; 32])
                .unwrap(),
        );
        let DpRecoveryOutcomeV1::ResumeCollection(resumed) = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(session.sink()),
                &TrustPolicy::strict_with_key(manifest_pubkey),
                1_200 + restart_idx,
            )
            .unwrap()
        else {
            panic!("expected ResumeCollection on restart {restart_idx}");
        };
        if restart_idx == 0 {
            recovered_attempt_id = resumed.attempt_id.clone();
        } else {
            assert_eq!(resumed.attempt_id, recovered_attempt_id);
        }
        assert_eq!(resumed.collection_cutoff, cutoff);
        assert!(resumed.admitted_updates.contains_key(&peers[0].peer_id));
        assert_eq!(
            resumed.admitted_updates[&peers[0].peer_id].gradients,
            vec![0.2, -0.1, 0.3]
        );
        assert!(resumed.equivocated_peers.contains(&peers[1].peer_id));
        assert!(!resumed.already_charged);
    }

    // Case 11: Stale ownership generation (< 2) fails closed on recovery!
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut stale_ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [99u8; 32]).unwrap(),
        );
        assert!(matches!(
            stale_ctrl.recover_and_reconcile_with_sink(
                &peer_ids,
                Some(session.sink()),
                &TrustPolicy::strict_with_key(manifest_pubkey),
                1_250
            ),
            Err(DpAuthorityError::StaleOwnershipGeneration {
                expected: 2,
                got: 1
            })
        ));
    }

    // Case 5: Lost acknowledgement of debit transaction (`UncertainDebitAck`).
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(10, [10u8; 32]).unwrap(),
        );
        let _ = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(session.sink()),
                &TrustPolicy::strict_with_key(manifest_pubkey),
                1_300,
            )
            .unwrap();
        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::UncertainDebitAck));
        assert!(ctrl
            .claim_evaluation_debit(
                &recovered_attempt_id,
                clock_at_cutoff(cutoff),
                Some(&bundle_dir),
                1_310,
            )
            .is_err());
    }
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(11, [11u8; 32]).unwrap(),
        );
        let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab) = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(session.sink()),
                &TrustPolicy::strict_with_key(manifest_pubkey),
                1_320,
            )
            .unwrap()
        else {
            panic!("expected uncertain debit ack to resolve as SpentAbandoned");
        };
        assert_eq!(ab.abandoned_attempt_id, recovered_attempt_id);
        assert_eq!(ctrl.tip().unwrap().committed_rounds, 1);
        assert_eq!(ctrl.tip().unwrap().spend_sequence, 1);

        let ledger = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
        assert_eq!(ledger.entries_v2.len(), 1);
        assert_eq!(ledger.abandoned_attempt_count, 1);
        assert!(ledger.entries_v2[0].abandoned_attempt);

        // Case 13a: Disk full (`SimulateDiskFull`) -> zero output authorized!
        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::SimulateDiskFull));
        assert!(ctrl
            .begin_attempt(
                1,
                &peer_ids,
                &coord.parent_digest().to_hex(),
                None,
                cutoff,
                Some(&bundle_dir),
                1_330,
            )
            .is_err());

        // Attempt 2: Case 8 staging fault + Case 9 outbox redelivery!
        // Also proves C-04: unprotected `resume_exact_training_state` FAILS CLOSED because
        // `dp/ledger.ndjson` exists on disk while genesis Round-0 has `dp_profile=None`, and
        // `resume_exact_training_state_with_dp_profile` reconciles DP enforcement safely!
        let mut opt = CountingOptimizer::new(0.1);
        drop(session);
        let (mut sess_r, _) = DataOpsSession::resume(
            &bundle_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let strict_policy = TrustPolicy::strict_with_key(manifest_pubkey);
        assert!(matches!(
            SwarmRoundCoordinator::resume_exact_training_state(
                make_dp_config(&peers, UpdateKindV1::GradientV1),
                LinearModel::new(2, 1).unwrap(),
                Some(&mut opt),
                &sess_r,
                &strict_policy,
            ),
            Err(RoundError::ResumeStateMismatch(_))
        ));
        let mut coord_r = SwarmRoundCoordinator::resume_exact_training_state_with_dp_profile(
            make_dp_config(&peers, UpdateKindV1::GradientV1),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt),
            &sess_r,
            &strict_policy,
            Some((dp_profile, Some(1.0))),
        )
        .unwrap()
        .with_manifest_signer(manifest_signer);
        assert!(coord_r.supports_certified_differential_privacy());
        let attempt2 = coord_r
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess_r, 1_400)
            .unwrap();
        assert_ne!(attempt2, recovered_attempt_id);

        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::FailDuringPostProcessStaging));
        assert!(coord_r
            .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl,
                &attempt2,
                clock_at_cutoff(cutoff),
                Some(&mut opt),
                Some(&NoopFitness),
                &mut sess_r,
                1_410,
            )
            .is_err());
        assert_eq!(opt.step_count, 0);

        let DpRecoveryOutcomeV1::ResumePostProcessing(san2) = ctrl
            .recover_and_reconcile_with_sink(&peer_ids, Some(sess_r.sink()), &strict_policy, 1_420)
            .unwrap()
        else {
            panic!("expected ResumePostProcessing after Case 8 staging crash");
        };
        ctrl.set_fault_hook(Some(
            DpAuthorityFaultHookV1::FailAfterPublicationReadyBeforePublish,
        ));
        assert!(coord_r
            .resume_post_processing_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl,
                &san2,
                Some(&mut opt),
                Some(&NoopFitness),
                &mut sess_r,
                1_430,
            )
            .is_err());
        assert_eq!(opt.step_count, 0);

        let DpRecoveryOutcomeV1::RedeliverPublication(pub_rec) = ctrl
            .recover_and_reconcile_with_sink(&peer_ids, Some(sess_r.sink()), &strict_policy, 1_440)
            .unwrap()
        else {
            panic!("expected RedeliverPublication after Case 9 crash");
        };
        let summary = coord_r
            .redeliver_publication_with_authority(
                &mut ctrl,
                &pub_rec,
                Some(&mut opt),
                &mut sess_r,
                1_450,
            )
            .unwrap();
        assert_eq!(summary.round_id, 1);
        assert_eq!(
            summary.content_digest.to_hex(),
            pub_rec.package.checkpoint_digest_hex
        );
        assert_eq!(ctrl.tip().unwrap().state, DpAttemptStateV1::Committed);
        assert_eq!(ctrl.tip().unwrap().committed_rounds, 2);

        // Case 14: Inspect public bundle telemetry, CoordinatorResumeStateV2, report, and strict MCP
        // -> ZERO `swarmtorch.equivocated_peers`, ZERO `swarmtorch.admitted_peers`, ZERO private data!
        let spans_text = fs::read_to_string(bundle_dir.join("spans.ndjson")).unwrap();
        let events_text = fs::read_to_string(bundle_dir.join("events.ndjson")).unwrap();
        assert!(!spans_text.contains("swarmtorch.equivocated_peers"));
        assert!(!spans_text.contains("swarmtorch.admitted_peers"));
        assert!(!events_text.contains("swarmtorch.equivocated_peers"));
        assert!(!events_text.contains("swarmtorch.admitted_peers"));

        let strict_policy = TrustPolicy::strict_with_key(manifest_pubkey);
        let bundle_ro = RunArtifactBundle::open(&bundle_dir).unwrap();
        let (_h, _m, _st, resume_v2) = bundle_ro.verify_committed_head(&strict_policy).unwrap();
        assert!(resume_v2.equivocated_peers.is_empty());

        let rep = load_report(&bundle_dir).unwrap();
        let dp_rep = rep.dp_assurance.as_ref().expect("dp_assurance present");
        assert!(dp_rep.guarantees_differential_privacy);
        assert_eq!(dp_rep.evidence.abandoned_attempt_count, 1);
        assert_eq!(dp_rep.evidence.committed_rounds, 2);

        let mcp = McpInspectorServerV1::strict_with_key(&bundle_dir, manifest_pubkey).unwrap();
        let resp = mcp
            .handle_jsonrpc_value(&serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "resources/read",
                "params": {
                    "uri": format!("swarmtorch://runs/{run_id}/report")
                }
            }))
            .expect("mcp response");
        let resp_str = serde_json::to_string(&resp).unwrap();
        assert!(!resp_str.contains("sampled_peers"));
        assert!(!resp_str.contains("swarmtorch.equivocated_peers"));
        drop(sess_r);
    }

    // Case 13b: Corrupted encrypted private blob triggers certified halt!
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(12, [12u8; 32]).unwrap(),
        );
        let _ = ctrl
            .recover_and_reconcile(
                &peer_ids,
                Some(&bundle_dir),
                &TrustPolicy::strict_with_key(manifest_pubkey),
                1_500,
            )
            .unwrap();
        let _ = ctrl
            .begin_attempt(
                2,
                &peer_ids,
                &read_committed_head_v1(&bundle_dir).unwrap().manifest_sha256,
                None,
                cutoff,
                None,
                1_510,
            )
            .unwrap();
        let cohort_blob_id = ctrl
            .tip()
            .unwrap()
            .cohort_blob_ref
            .as_ref()
            .unwrap()
            .blob_id_hex
            .clone();
        let target_blob = auth_dir.join("blobs").join(format!("{cohort_blob_id}.enc"));
        let mut raw = fs::read(&target_blob).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&target_blob, &raw).unwrap();
    }
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(13, [13u8; 32]).unwrap(),
        );
        let outcome = ctrl
            .recover_and_reconcile(
                &peer_ids,
                Some(&bundle_dir),
                &TrustPolicy::strict_with_key(manifest_pubkey),
                1_520,
            )
            .unwrap();
        assert!(matches!(
            outcome,
            DpRecoveryOutcomeV1::Halted(DpAuthorityHaltReasonV1::MissingOrCorruptedBlob { .. })
        ));
    }

    // Case 13c: Missing private journal fails closed!
    let missing_auth = base.join("missing_private_auth");
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&missing_auth, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &missing_auth)
                .unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds,
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        assert!(matches!(
            ctrl.recover_and_reconcile(
                &peer_ids,
                Some(&bundle_dir),
                &TrustPolicy::strict_with_key(manifest_pubkey),
                1_600
            ),
            Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation { .. }
            ))
        ));
    }

    let _ = fs::remove_dir_all(&base);
}

/// Plan Addendum #3: Live-process returned I/O error on post-head legacy `round_resume_state.json`
/// write for BOTH non-DP and certified DP callers -> live coordinator, live optimizer, durable
/// `committed_head.json`, and `dp/ledger.ndjson` remain 100% coherent with zero duplicate promotion!
#[test]
fn plan_addendum_3_live_post_head_legacy_resume_io_error_coherence() {
    for is_dp in [false, true] {
        let base = unique_test_dir(if is_dp { "add3_dp" } else { "add3_nondp" });
        let bundle_dir = base.join("bundle");
        let peers = make_cohort(4);
        let run_id = RunId::from_bytes([if is_dp { 81 } else { 82 }; 16]);
        let mut session = DataOpsSession::create(
            &bundle_dir,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let bundle_dir = session.sink().bundle().run_dir().to_path_buf();
        let mut cfg = make_dp_config(&peers, UpdateKindV1::GradientV1);
        cfg.min_quorum = 2;
        let mut model = LinearModel::new(2, 1).unwrap();
        model.load_parameters(&[1.0, 2.0, 3.0]).unwrap();
        let mut coord =
            SwarmRoundCoordinator::initialize(run_id, cfg, model, &mut session, 1_000).unwrap();

        if is_dp {
            coord
                .configure_certified_dp_fedavg_with_policy(
                    &bundle_dir,
                    certified_dp_profile(10.0),
                    1.0,
                    &TrustPolicy::LegacyPermissive,
                )
                .unwrap();
            let _ = coord.begin_dp_poisson_round_os_rng_v1().unwrap();
        }

        for (idx, peer) in peers.iter().take(2).enumerate() {
            let sid = onboard_peer_v2(&mut coord, peer, 1, (idx as u8) + 1, 100);
            let bytes = build_signed_dense_delivery(
                &coord,
                peer,
                sid,
                1,
                1,
                1,
                coord.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.1, -0.2, 0.3],
                100,
            );
            coord
                .submit_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
                .unwrap();
        }

        let mut opt = CountingOptimizer::new(0.25);
        coord.inject_post_head_legacy_resume_io_error_once();
        let err =
            coord.finalize_round::<_, NoopFitness>(&[], Some(&mut opt), None, &mut session, 2_000);
        assert!(matches!(err, Err(RoundError::Io(_))));

        let head = read_committed_head_v1(&bundle_dir).unwrap();
        assert_eq!(head.round_id, 1);
        assert_eq!(coord.current_round(), 2);
        assert_eq!(coord.coordinator_generation(), head.generation);
        assert_eq!(coord.admitted_count(), 0);
        assert_eq!(opt.step_count, 1);

        let bundle_ro = RunArtifactBundle::open(&bundle_dir).unwrap();
        let (_h, _m, _st, resume_v2) = bundle_ro
            .verify_committed_head(&TrustPolicy::LegacyPermissive)
            .unwrap();
        let disk_model = swarm_torch::artifacts::get_verified_checkpoint_model(
            &bundle_dir,
            LinearModel::new(2, 1).unwrap(),
            &resume_v2.model_digest,
            resume_v2.parameter_count,
        )
        .unwrap();
        assert_eq!(coord.model().parameters(), disk_model.parameters());

        if is_dp {
            let ledger = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
            assert_eq!(ledger.entries_v2.len(), 1);
            assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 1);
        }

        if !is_dp {
            assert!(matches!(
                coord.finalize_round::<_, NoopFitness>(
                    &[],
                    Some(&mut opt),
                    None,
                    &mut session,
                    2_100
                ),
                Err(RoundError::InsufficientQuorum { .. })
            ));
        }
        assert_eq!(opt.step_count, 1);

        let _ = fs::remove_dir_all(&base);
    }
}

/// Plan Addendum #5.1: Originating coordinator context (`swarm_instance_id`, `run_id`,
/// `policy_digest`, `coordinator_instance_token`) rejects cross-coordinator Stage B & Stage C
/// proof tokens across Sync, FedAsync, LoRA, and Sparse even when generation and round match!
#[test]
fn plan_addendum_5_1_cross_coordinator_token_rejected_all_protocols() {
    let base = unique_test_dir("add5_1");
    let peers = make_cohort(3);
    let run_id = RunId::from_bytes([91u8; 16]);
    let cfg = RoundCoordinatorConfig {
        update_kind: UpdateKindV1::ModelDeltaV1 {
            server_learning_rate: 1.0,
        },
        aggregation: RobustAggregation::FedAvg,
        weighting_policy: WeightingPolicyV1::EqualPeerVote,
        authorized_cohort: peers.iter().map(|p| p.peer_id).collect(),
        min_quorum: 1,
        max_staleness: 2,
        max_clock_skew_secs: 120,
    };

    let init_coord = |dir: &Path| {
        let mut s = DataOpsSession::create(
            dir,
            run_id,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut m = LinearModel::new(2, 1).unwrap();
        m.load_parameters(&[1.0, 1.0, 1.0]).unwrap();
        let c = SwarmRoundCoordinator::initialize(run_id, cfg.clone(), m, &mut s, 1_000).unwrap();
        (s, c)
    };

    // 1) Sync: ValidatedRoundSubmissionV1 & VerifiedRoundSubmissionV1 minted on A rejected by B!
    {
        let (_sa, mut ca) = init_coord(&base.join("sync_a"));
        let (_sb, mut cb) = init_coord(&base.join("sync_b"));
        assert_eq!(ca.coordinator_generation(), cb.coordinator_generation());
        assert_eq!(ca.current_round(), cb.current_round());
        assert_eq!(ca.run_id(), cb.run_id());
        assert_eq!(ca.swarm_instance_id(), cb.swarm_instance_id());
        assert_ne!(ca.origin_context(), cb.origin_context());

        let sid = onboard_peer_v2(&mut ca, &peers[0], 1, 1, 100);
        let bytes = build_signed_dense_delivery(
            &ca,
            &peers[0],
            sid,
            1,
            1,
            1,
            ca.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.2, 0.3],
            100,
        );
        let prep1 = ca
            .prepare_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let val_a = ca
            .expected_round_context()
            .validate_sync_submission(prep1)
            .unwrap();
        assert!(matches!(
            cb.commit_prepared_submission(val_a),
            Err(RoundError::CoordinatorContextMismatch { .. })
        ));

        let prep2 = ca
            .prepare_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let val_a2 = ca
            .expected_round_context()
            .validate_sync_submission(prep2)
            .unwrap();
        let ver_a = ca.commit_prepared_submission(val_a2).unwrap();
        assert!(matches!(
            cb.submit_verified_update(ver_a),
            Err(RoundError::CoordinatorContextMismatch { .. })
        ));
    }

    // 2) FedAsync: ValidatedFedAsyncSubmissionV1 & VerifiedFedAsyncSubmissionV1 rejected by B!
    {
        let (_sa, mut ca) = init_coord(&base.join("fa_a"));
        let (mut sb, mut cb) = init_coord(&base.join("fa_b"));
        let fa_pol = FedAsyncStalenessDescriptorV1 {
            base_alpha: 0.5,
            max_staleness_rounds: 2,
            polynomial_decay_exponent: 0.5,
        };
        ca.enable_fedasync(fa_pol, 0, None).unwrap();
        cb.enable_fedasync(fa_pol, 0, None).unwrap();
        assert_eq!(ca.coordinator_generation(), cb.coordinator_generation());

        let sid = onboard_peer_v2(&mut ca, &peers[0], 1, 2, 100);
        let bytes = build_signed_dense_delivery(
            &ca,
            &peers[0],
            sid,
            1,
            1,
            0,
            ca.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            &[0.1, 0.2, 0.3],
            100,
        );
        let p1 = ca
            .prepare_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let v1 = ca
            .expected_round_context()
            .validate_fedasync_submission(p1)
            .unwrap();
        assert!(matches!(
            cb.commit_prepared_fedasync_submission(v1),
            Err(RoundError::CoordinatorContextMismatch { .. })
        ));

        let p2 = ca
            .prepare_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let v2 = ca
            .expected_round_context()
            .validate_fedasync_submission(p2)
            .unwrap();
        let ver = ca.commit_prepared_fedasync_submission(v2).unwrap();
        assert!(matches!(
            cb.step_fedasync_verified_submission(ver, 1.0, &mut sb, 2_000),
            Err(RoundError::CoordinatorContextMismatch { .. })
        ));
    }

    // 3) LoRA: ValidatedLoraSubmissionV1 & VerifiedLoraSubmissionV1 rejected by B!
    {
        let (_sa, mut ca) = init_coord(&base.join("lora_a"));
        let (mut sb, mut cb) = init_coord(&base.join("lora_b"));
        let sid = onboard_peer_v2(&mut ca, &peers[0], 1, 3, 100);
        let desc = LoRaAdapterDescriptorV1 {
            target_module: "layer0.proj".to_string(),
            tensor_a_name: "layer0.proj.lora_a".to_string(),
            tensor_b_name: "layer0.proj.lora_b".to_string(),
            rank: 1,
            alpha: 1.0,
        };
        let pair = LoraAdapterPairV1::try_new(desc, 2, 2, vec![0.1, 0.2], vec![0.3, 0.4]).unwrap();
        let payload = encode_lora_update_payload_v2(&pair).unwrap();
        let bytes = build_signed_delivery_with_payload(
            &ca,
            &peers[0],
            sid,
            1,
            1,
            1,
            ca.parent_digest(),
            PayloadKindV1::ModelDeltaV1,
            COMPRESSION_SCHEMA_LORA_PAIR_V1,
            4,
            payload,
            100,
        );

        let p1 = ca
            .prepare_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let v1 = ca
            .expected_round_context()
            .validate_lora_submission(p1)
            .unwrap();
        assert!(matches!(
            cb.commit_prepared_lora_submission(v1),
            Err(RoundError::CoordinatorContextMismatch { .. })
        ));

        let p2 = ca
            .prepare_verified_delivery(&bytes, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let v2 = ca
            .expected_round_context()
            .validate_lora_submission(p2)
            .unwrap();
        let ver = ca.commit_prepared_lora_submission(v2).unwrap();
        let agg = swarm_torch_core::aggregation::FedAvg;
        assert!(matches!(
            cb.aggregate_lora_cohort_verified_round(
                &[ver],
                LoraAggregationModeV1::FloraStackingV1 {
                    max_stacked_rank: DEFAULT_MAX_FLORA_STACKED_RANK,
                },
                &agg,
                None,
                1.0,
                &mut sb,
                2_000,
            ),
            Err(RoundError::CoordinatorContextMismatch { .. })
        ));
    }

    // 4) Sparse Phase 1 & Phase 2: ValidatedSparseCommitmentV1 & ValidatedSparseOpeningV1 rejected by B!
    {
        let (_sa, mut ca) = init_coord(&base.join("sparse_a"));
        let (_sb, mut cb) = init_coord(&base.join("sparse_b"));
        let beacon_auth = MessageAuth::new(KeyPair::from_seed([88u8; 32]).unwrap());
        let beacon_policy = SparseBeaconPolicyV1::Ed25519TranscriptBeacon {
            beacon_public_key: *beacon_auth.key_pair().public_key(),
        };
        let ctx_a = ca
            .begin_sparse_round_v1(2, SharedSeedScalingProfile::ScaledUnbiasedV1, beacon_policy)
            .unwrap();
        let _ctx_b = cb
            .begin_sparse_round_v1(2, SharedSeedScalingProfile::ScaledUnbiasedV1, beacon_policy)
            .unwrap();
        assert_eq!(ca.coordinator_generation(), cb.coordinator_generation());

        let sid = onboard_peer_v2(&mut ca, &peers[0], 1, 4, 100);
        let ctx_digest = ctx_a.context_digest().unwrap();
        let comp = SharedSeedResidualCompressor::new(3, 2).unwrap();
        let (u_pre, commitment) = comp.prepare_pre_seed_vector(&[0.5, -0.25, 0.75]).unwrap();
        let commit_msg = SharedSeedCommitmentMessageV1 {
            context_digest: ctx_digest,
            commitment,
        };
        let commit_payload = encode_shared_seed_commitment_payload_v2(&commit_msg).unwrap();
        let bytes_c = build_signed_delivery_with_payload(
            &ca,
            &peers[0],
            sid,
            1,
            1,
            1,
            ca.parent_digest(),
            PayloadKindV1::SharedSeedCommitmentV1,
            COMPRESSION_SCHEMA_SHARED_SEED_COMMITMENT_V1,
            3,
            commit_payload,
            100,
        );

        let p1 = ca
            .prepare_verified_delivery(&bytes_c, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let v1 = ca
            .expected_round_context()
            .validate_sparse_commitment_submission(p1)
            .unwrap();
        assert!(matches!(
            cb.commit_sparse_commitment_submission(v1),
            Err(RoundError::CoordinatorContextMismatch { .. })
        ));

        // Commit on A, advance A to Phase 2, mint Phase 2 opening token on A, verify B rejects!
        let p1_ok = ca
            .prepare_verified_delivery(&bytes_c, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let v1_ok = ca
            .expected_round_context()
            .validate_sparse_commitment_submission(p1_ok)
            .unwrap();
        ca.commit_sparse_commitment_submission(v1_ok).unwrap();

        let commit_root = swarm_torch_core::compression::compute_commitments_root_v1(
            &ctx_digest,
            &[(peers[0].peer_id, commitment)],
        )
        .unwrap();
        let beacon_r = [66u8; 32];
        let beacon_sig = SparseBeaconPolicyV1::sign_transcript_beacon(
            &beacon_auth,
            &ctx_digest,
            &commit_root,
            &beacon_r,
        );
        let beacon_reveal = SparseBeaconRevealV1 {
            beacon_r,
            signature: Some(*beacon_sig.as_bytes()),
        };
        let (_cr, shared_seed) = ca
            .finalize_sparse_commitments_with_beacon(&beacon_reveal)
            .unwrap();

        let (pl, openings) = commitment
            .open_for_seed(
                &u_pre,
                2,
                shared_seed,
                SharedSeedScalingProfile::ScaledUnbiasedV1,
            )
            .unwrap();
        let opening_msg = SharedSeedOpeningMessageV1 {
            context_digest: ctx_digest,
            commitments_root: commit_root,
            shared_round_seed: shared_seed,
            payload: pl,
            openings,
        };
        let opening_payload = encode_shared_seed_opening_payload_v2(&opening_msg).unwrap();
        let bytes_o = build_signed_delivery_with_payload(
            &ca,
            &peers[0],
            sid,
            1,
            2,
            1,
            ca.parent_digest(),
            PayloadKindV1::SharedSeedOpeningV1,
            COMPRESSION_SCHEMA_SHARED_SEED_OPENING_V1,
            3,
            opening_payload,
            100,
        );
        let po = ca
            .prepare_verified_delivery(&bytes_o, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let vo = ca
            .expected_round_context()
            .validate_sparse_opening_submission(po)
            .unwrap();
        assert!(matches!(
            cb.commit_sparse_opening_submission(vo),
            Err(RoundError::CoordinatorContextMismatch { .. })
        ));
    }

    let _ = fs::remove_dir_all(&base);
}

/// Every file below `dir` with its bytes. Lock files are skipped: Windows refuses to read them
/// while held, and they carry no state.
fn private_files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(private_files(&path));
        } else if !path.to_string_lossy().ends_with(".lock") {
            out.insert(path.clone(), fs::read(&path).unwrap());
        }
    }
    out
}

/// Recovery refuses a bundle that is busy, sealed or of another run before it changes any private
/// record or that other run (`REV-01`).
///
/// A retry with the right bundle must then do everything: record the spend in the public ledger and
/// remove the abandoned attempt's private files.
#[test]
fn t_recovery_refuses_a_busy_sealed_or_foreign_bundle_and_retry_completes() {
    let halt =
        |charge_at_sampling| DpRecoveryProfileV1::HaltAfterMidRoundCrash { charge_at_sampling };
    let after_sampling = DpAuthorityFaultHookV1::FailAfterSampledCommit;
    let after_debit = DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized;
    let deferred = DpRecoveryProfileV1::ResumeWithDeferredExpenditure;
    let mut problems = Vec::new();

    for (n, (label, profile, crash, abandoned_spends)) in [
        ("resumable, nothing to write", deferred, after_sampling, 0),
        ("abandons after a debit", deferred, after_debit, 1),
        ("halts after a debit", halt(false), after_debit, 1),
        ("halts, charged at sampling", halt(true), after_sampling, 1),
    ]
    .into_iter()
    .enumerate()
    {
        for blocker in [
            "path while a session is open",
            "sealed sink",
            "path of another run",
            "sink of another run",
        ] {
            let mut fail = |what: String| problems.push(format!("[{label}; {blocker}] {what}"));
            let base = unique_test_dir("recovery_lock_order");
            let (auth_dir, anchor_dir) = (base.join("auth"), base.join("anchor"));
            let creds = DpAuthorityCredentialsV1::from_master_seed([0x71; 32]).unwrap();
            let peers = make_cohort(4);
            let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
            let dp_profile = certified_dp_profile(20.0);
            let run_id = RunId::from_bytes([0x71 + n as u8; 16]);
            let cutoff = DpCollectionCutoffV1 {
                clock_epoch_id: 1,
                deadline_unix_secs: 1_000,
            };
            let (mut session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
                &base.join("bundle"),
                run_id,
                &peers,
                dp_profile,
                1.0,
                UpdateKindV1::GradientV1,
                None,
            );
            let controller = |generation: u64| {
                DpAttemptControllerV1::new(
                    FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap(),
                    FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir)
                        .unwrap(),
                    creds.clone(),
                    CoordinatorOwnershipGenerationV1::new(generation, [generation as u8; 32])
                        .unwrap(),
                )
            };

            // Crash at the chosen point.
            let mut ctrl = controller(1);
            ctrl.configure_genesis(
                sha256_bytes(&[0x71, n as u8]),
                run_id,
                dp_profile,
                1.0,
                profile,
                &coord.parent_digest().to_hex(),
                None,
                1_000,
            )
            .unwrap();
            ctrl.set_fault_hook(Some(crash));
            if let Ok(attempt) =
                coord.begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &session, 1_100)
            {
                assert!(coord
                    .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                        &mut ctrl,
                        &attempt,
                        clock_at_cutoff(cutoff),
                        Some(&mut CountingOptimizer::new(0.1)),
                        None,
                        &mut session,
                        1_200,
                    )
                    .is_err());
            }
            drop(ctrl);

            // Recover without being able to write to the bundle.
            let mut ctrl = controller(2);
            let before = (private_files(&auth_dir), private_files(&anchor_dir));
            let policy = TrustPolicy::LegacyPermissive;
            let other = DataOpsSession::create(
                base.join("other"),
                RunId::from_bytes([0xF0; 16]),
                ArtifactWriteProfile::default(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let other_dir = other.sink().bundle().run_dir().to_path_buf();
            let other_before = private_files(&other_dir);
            let blocked = match blocker {
                "sealed sink" => {
                    session.sink().seal().unwrap();
                    let sink = Some(session.sink().as_ref());
                    ctrl.recover_and_reconcile_with_sink(&peer_ids, sink, &policy, 2_000)
                }
                "sink of another run" => {
                    let sink = Some(other.sink().as_ref());
                    ctrl.recover_and_reconcile_with_sink(&peer_ids, sink, &policy, 2_000)
                }
                "path of another run" => {
                    drop(other);
                    ctrl.recover_and_reconcile(&peer_ids, Some(&other_dir), &policy, 2_000)
                }
                _ => ctrl.recover_and_reconcile(&peer_ids, Some(&bundle_dir), &policy, 2_000),
            };
            use std::io::ErrorKind::{PermissionDenied, WouldBlock};
            match (blocker, blocked) {
                ("path while a session is open", Err(DpAuthorityError::Io(e)))
                    if e.kind() == WouldBlock => {}
                ("sealed sink", Err(DpAuthorityError::Io(e))) if e.kind() == PermissionDenied => {}
                (
                    "path of another run" | "sink of another run",
                    Err(DpAuthorityError::InvalidStateTransition { .. }),
                ) => {}
                (_, other) => fail(format!("not refused as it should be: {other:?}")),
            }
            if private_files(&other_dir) != other_before {
                fail("another run's bundle changed".to_string());
            }
            if (private_files(&auth_dir), private_files(&anchor_dir)) != before {
                fail("private records changed although recovery failed".to_string());
            }

            // Retry with the bundle available: everything that was missed must now happen.
            drop(session);
            match ctrl.recover_and_reconcile(&peer_ids, Some(&bundle_dir), &policy, 3_000) {
                Ok(
                    DpRecoveryOutcomeV1::ResumeCollection(_)
                    | DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(_)
                    | DpRecoveryOutcomeV1::Halted(
                        DpAuthorityHaltReasonV1::FrozenMidRoundHaltPolicy { .. },
                    ),
                ) => {}
                other => fail(format!("retry: {other:?}")),
            }
            let ledger = bundle_dir.join(DP_LEDGER_REL_PATH);
            let recorded = if ledger.exists() {
                let ledger = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
                ledger.abandoned_attempt_count
            } else {
                0
            };
            if recorded != abandoned_spends {
                fail(format!(
                    "public ledger shows {recorded} abandoned spends, expected {abandoned_spends}"
                ));
            }
            if label == "abandons after a debit" {
                let blobs = private_files(&auth_dir.join("blobs"));
                if !blobs.is_empty() {
                    fail(format!("{} private blobs left on disk", blobs.len()));
                }
            }
            drop(ctrl);
            let _ = fs::remove_dir_all(&base);
        }
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

/// A private authority must not spend on a run whose public ledger it cannot continue: the spend
/// could never be published. The authority that wrote the ledger can go on.
#[test]
fn t_attempt_is_refused_before_any_spend_if_the_public_ledger_is_not_ours() {
    let base = unique_test_dir("foreign_ledger");
    let creds = DpAuthorityCredentialsV1::from_master_seed([0x7A; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(20.0);
    let run_id = RunId::from_bytes([0x7A; 16]);
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 1_000,
    };
    let (session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &base.join("bundle"),
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let parent = coord.parent_digest().to_hex();
    // This profile spends as soon as an attempt starts.
    let authority = |name: &str, domain: u8| {
        let (auth, anchor) = (base.join(name), base.join(format!("{name}_anchor")));
        let mut ctrl = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&auth, &bundle_dir).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor, &bundle_dir, &auth).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            [domain; 32],
            run_id,
            dp_profile,
            1.0,
            DpRecoveryProfileV1::ChargeAtSamplingLowRetention,
            &parent,
            None,
            1_000,
        )
        .unwrap();
        ctrl
    };

    // The first authority abandons an attempt, which puts one spend in the public ledger.
    let mut first = authority("first", 1);
    coord
        .begin_dp_attempt_with_authority(&mut first, cutoff, None, &session, 1_100)
        .unwrap();
    first
        .recover_and_reconcile_with_sink(
            &peer_ids,
            Some(session.sink()),
            &TrustPolicy::LegacyPermissive,
            1_200,
        )
        .unwrap();
    let ledger = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
    assert_eq!(ledger.entries_v2.len(), 1);

    let mut second = authority("second", 2);
    let private = || {
        (
            private_files(&base.join("second")),
            private_files(&base.join("second_anchor")),
        )
    };
    let before = private();
    let begin = |ctrl: &mut DpAttemptControllerV1<_, _>| {
        ctrl.begin_attempt(
            1,
            &peer_ids,
            &parent,
            None,
            cutoff,
            Some(&bundle_dir),
            1_300,
        )
        .map(|_| ())
    };
    assert!(matches!(
        begin(&mut second),
        Err(DpAuthorityError::InvalidStateTransition { .. })
    ));
    assert_eq!(private(), before, "nothing was spent or recorded");
    begin(&mut first).unwrap();
    let _ = fs::remove_dir_all(&base);
}

/// Real Child-Process OS Termination (`TerminateProcess` on Windows / `SIGKILL` on Unix)
/// verifying durable private authority recovery and automatic kernel lock cleanup across live
/// OS-kill crash seams (`Amendment D` §3).
#[test]
fn real_os_process_kill_recovery_across_crash_seams() {
    if let Ok(stage) = std::env::var("SWARMTORCH_DP_KILL_STAGE") {
        let base = PathBuf::from(std::env::var("SWARMTORCH_DP_KILL_DIR").unwrap());
        let bundle_root = base.join("bundle");
        let auth_dir = base.join("private_auth");
        let anchor_dir = base.join("private_anchor");
        let domain_id = sha256_bytes(b"domain-real-os-kill");
        let creds = DpAuthorityCredentialsV1::from_master_seed([61u8; 32]).unwrap();
        let peers = make_cohort(4);
        let dp_profile = certified_dp_profile(20.0);
        let run_id = RunId::from_bytes([61u8; 16]);
        let cutoff = DpCollectionCutoffV1 {
            clock_epoch_id: 1,
            deadline_unix_secs: 2_000,
        };

        let (mut session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
            &bundle_root,
            run_id,
            &peers,
            dp_profile,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds,
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            domain_id,
            run_id,
            dp_profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            5_000,
        )
        .unwrap();
        let attempt_id = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &session, 5_100)
            .unwrap();

        if stage == "after_debit" || stage == "after_sanitized" {
            let _ = ctrl
                .claim_evaluation_debit(
                    &attempt_id,
                    clock_at_cutoff(cutoff),
                    Some(&bundle_dir),
                    5_200,
                )
                .unwrap();
        }
        if stage == "after_sanitized" {
            let outcome = DpFedAvgMechanismV1::execute_round_v1(
                dp_profile,
                DpFedAvgRoundInputV1 {
                    run_id_bytes: *run_id.as_bytes(),
                    round_id: 1,
                    parent_digest_bytes: *coord.parent_digest().as_bytes(),
                    parameter_dim: coord.model().num_parameters(),
                    sampled_cohort: coord.dp_active_sampled_cohort().unwrap(),
                    noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
                    client_updates: &[],
                },
            )
            .unwrap();
            let _ = ctrl
                .record_sanitized_result(
                    &attempt_id,
                    &outcome.noisy_mean_update,
                    &outcome.proof,
                    5_300,
                )
                .unwrap();
        }

        let mut out = std::io::stdout().lock();
        writeln!(out, "READY_FOR_KILL:{attempt_id}").unwrap();
        out.flush().unwrap();
        drop(out);
        let _keep_alive = (&mut session, &mut coord, &mut ctrl);
        loop {
            thread::sleep(std::time::Duration::from_secs(60));
        }
    }

    let exe = std::env::current_exe().expect("current_exe");
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let creds = DpAuthorityCredentialsV1::from_master_seed([61u8; 32]).unwrap();

    for stage in ["after_sampled", "after_debit", "after_sanitized"] {
        let base = unique_test_dir(&format!("oskill_{stage}"));
        let mut child = Command::new(&exe)
            .args([
                "--exact",
                "real_os_process_kill_recovery_across_crash_seams",
                "--nocapture",
            ])
            .env("SWARMTORCH_DP_KILL_STAGE", stage)
            .env("SWARMTORCH_DP_KILL_DIR", &base)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn child process");

        let stdout = child.stdout.take().expect("child stdout");
        let mut reader = BufReader::new(stdout);
        let mut attempt_id = None;
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap() > 0 {
            if let Some(id) = line.trim().strip_prefix("READY_FOR_KILL:") {
                attempt_id = Some(id.to_string());
                break;
            }
            line.clear();
        }
        let child_attempt_id = attempt_id.expect("child must signal READY_FOR_KILL");

        child.kill().expect("OS kill child");
        let status = child.wait().expect("wait killed child");
        assert!(
            !status.success(),
            "killed child must exit abnormally, got {status:?}"
        );

        let run_id = RunId::from_bytes([61u8; 16]);
        let bundle_dir = base.join("bundle").join("runs").join(run_id.to_string());
        let auth_dir = base.join("private_auth");
        let anchor_dir = base.join("private_anchor");
        let (mut sess2, _) = DataOpsSession::resume(
            &bundle_dir,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut opt2 = CountingOptimizer::new(0.1);
        let mut coord2 = SwarmRoundCoordinator::resume_exact_training_state(
            make_dp_config(&peers, UpdateKindV1::GradientV1),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt2),
            &sess2,
            &TrustPolicy::LegacyPermissive,
        )
        .unwrap();
        coord2
            .configure_certified_dp_fedavg_with_policy(
                &bundle_dir,
                certified_dp_profile(20.0),
                1.0,
                &TrustPolicy::LegacyPermissive,
            )
            .unwrap();
        let store2 = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor2 =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl2 = DpAttemptControllerV1::new(
            store2,
            anchor2,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let outcome = ctrl2
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess2.sink()),
                &TrustPolicy::LegacyPermissive,
                6_000,
            )
            .unwrap();

        match stage {
            "after_sampled" => {
                let DpRecoveryOutcomeV1::ResumeCollection(resumed) = outcome else {
                    panic!("OS kill after_sampled expected ResumeCollection, got {outcome:?}");
                };
                assert_eq!(resumed.attempt_id, child_attempt_id);
                coord2.restore_resumed_dp_attempt(&resumed).unwrap();
                let _ = coord2
                    .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                        &mut ctrl2,
                        &resumed.attempt_id,
                        clock_at_cutoff(resumed.collection_cutoff),
                        Some(&mut opt2),
                        None,
                        &mut sess2,
                        6_100,
                    )
                    .unwrap();
                assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
            }
            "after_debit" => {
                let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab) = outcome else {
                    panic!(
                        "OS kill after_debit expected AbandonedNeedsFreshAttempt, got {outcome:?}"
                    );
                };
                assert_eq!(ab.abandoned_attempt_id, child_attempt_id);
                assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                let ledger = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
                assert_eq!(ledger.abandoned_attempt_count, 1);
                assert_eq!(ledger.entries_v2.len(), 1);
            }
            "after_sanitized" => {
                let DpRecoveryOutcomeV1::ResumePostProcessing(san) = outcome else {
                    panic!(
                        "OS kill after_sanitized expected ResumePostProcessing, got {outcome:?}"
                    );
                };
                assert_eq!(san.attempt_id, child_attempt_id);
                let _ = coord2
                    .resume_post_processing_with_authority::<_, NoopFitness, _, _>(
                        &mut ctrl2,
                        &san,
                        Some(&mut opt2),
                        None,
                        &mut sess2,
                        6_100,
                    )
                    .unwrap();
                assert_eq!(ctrl2.tip().unwrap().committed_rounds, 1);
                assert_eq!(opt2.step_count, 1);
                assert_eq!(read_committed_head_v1(&bundle_dir).unwrap().round_id, 1);
            }
            _ => unreachable!(),
        }
        let _ = fs::remove_dir_all(&base);
    }
}

/// `[C1]` Regression: Case 3/4 crash + honest peer retransmission with the same gradient values
/// returns `Ok(SubmissionDecision::DuplicateIdempotentAck)` (never false `EquivocationRejected`),
/// and wrong `attempt_id` rejects BEFORE consuming peer replay sequence!
#[test]
fn t_c1_resumed_attempt_retransmission_is_duplicate_ack_and_wrong_attempt_preserves_replay() {
    let base = unique_test_dir("c1_retransmit");
    let bundle_root = base.join("bundle");
    let auth_dir = base.join("private_auth");
    let anchor_dir = base.join("private_anchor");
    let domain_id = sha256_bytes(b"domain-c1");
    let creds = DpAuthorityCredentialsV1::from_master_seed([101u8; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(20.0);
    let run_id = RunId::from_bytes([101u8; 16]);
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 500,
    };

    let (session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &bundle_root,
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let attempt_id;
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            domain_id,
            run_id,
            dp_profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();
        attempt_id = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &session, 1_100)
            .unwrap();
        let sid0 = onboard_peer_v2(&mut coord, &peers[0], 1, 1, 100);
        let d0 = build_signed_dense_delivery(
            &coord,
            &peers[0],
            sid0,
            1,
            1,
            1,
            coord.parent_digest(),
            PayloadKindV1::GradientV1,
            &[0.25, -0.5, 0.75],
            100,
        );
        // Wrong attempt_id MUST fail BEFORE consuming peer 0's sequence 1!
        assert!(matches!(
            coord.submit_verified_delivery_with_authority(
                &mut ctrl,
                "wrong_attempt_id",
                &d0,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1_105,
            ),
            Err(RoundError::DpAuthority(msg)) if msg.contains("attempt_id mismatch")
        ));
        // Now the exact same sequence-1 delivery succeeds against the real attempt_id!
        assert!(matches!(
            coord
                .submit_verified_delivery_with_authority(
                    &mut ctrl,
                    &attempt_id,
                    &d0,
                    DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                    100,
                    1_110,
                )
                .unwrap(),
            SubmissionDecision::Admitted { .. }
        ));
    }
    drop(session);

    // Restart cleanly, restore resumed attempt, and retransmit identical payload from peer 0!
    let (session2, _) = DataOpsSession::resume(
        &bundle_dir,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let mut opt2 = CountingOptimizer::new(0.1);
    let mut coord2 = SwarmRoundCoordinator::resume_exact_training_state(
        make_dp_config(&peers, UpdateKindV1::GradientV1),
        LinearModel::new(2, 1).unwrap(),
        Some(&mut opt2),
        &session2,
        &TrustPolicy::LegacyPermissive,
    )
    .unwrap();
    coord2
        .configure_certified_dp_fedavg_with_policy(
            &bundle_dir,
            dp_profile,
            1.0,
            &TrustPolicy::LegacyPermissive,
        )
        .unwrap();
    let store2 = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
    let anchor2 =
        FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
    let mut ctrl2 = DpAttemptControllerV1::new(
        store2,
        anchor2,
        creds,
        CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
    );
    let DpRecoveryOutcomeV1::ResumeCollection(resumed) = ctrl2
        .recover_and_reconcile_with_sink(
            &peer_ids,
            Some(session2.sink()),
            &TrustPolicy::LegacyPermissive,
            1_200,
        )
        .unwrap()
    else {
        panic!("expected ResumeCollection");
    };
    coord2.restore_resumed_dp_attempt(&resumed).unwrap();
    let sid0_new = onboard_peer_v2(&mut coord2, &peers[0], 1, 2, 200);
    let d0_retransmit = build_signed_dense_delivery(
        &coord2,
        &peers[0],
        sid0_new,
        1,
        1,
        1,
        coord2.parent_digest(),
        PayloadKindV1::GradientV1,
        &[0.25, -0.5, 0.75],
        200,
    );
    let decision = coord2
        .submit_verified_delivery_with_authority(
            &mut ctrl2,
            &attempt_id,
            &d0_retransmit,
            DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
            200,
            1_210,
        )
        .expect("honest peer retransmission after crash must NOT falsely trigger equivocation");
    assert_eq!(decision, SubmissionDecision::DuplicateIdempotentAck);
    assert_eq!(coord2.admitted_count(), 1);
    let _ = fs::remove_dir_all(&base);
}

/// `[C2]` Regression: Double restart from `SpentAbandoned` must NOT brick with `SpendAnchorDivergence`!
#[test]
fn t_c2_double_restart_from_spent_abandoned_succeeds_without_divergence() {
    let base = unique_test_dir("c2_double_abandoned");
    let bundle_root = base.join("bundle");
    let auth_dir = base.join("private_auth");
    let anchor_dir = base.join("private_anchor");
    let domain_id = sha256_bytes(b"domain-c2");
    let creds = DpAuthorityCredentialsV1::from_master_seed([102u8; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(20.0);
    let run_id = RunId::from_bytes([102u8; 16]);
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 500,
    };

    let (mut session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &bundle_root,
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let attempt_id;
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            domain_id,
            run_id,
            dp_profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();
        attempt_id = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &session, 1_100)
            .unwrap();
        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized));
        assert!(coord
            .finalize_dp_round_with_authority::<CountingOptimizer, NoopFitness, _, _>(
                &mut ctrl,
                &attempt_id,
                clock_at_cutoff(cutoff),
                None,
                None,
                &mut session,
                1_200,
            )
            .is_err());
    }
    // Restart #1 transitions `DebitDurable -> SpentAbandoned` (and marks anchor abandoned).
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab1) = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(session.sink()),
                &TrustPolicy::LegacyPermissive,
                1_300,
            )
            .unwrap()
        else {
            panic!("restart #1 expected AbandonedNeedsFreshAttempt");
        };
        assert_eq!(ab1.abandoned_attempt_id, attempt_id);
        assert!(ab1.debit_authorization.abandoned_attempt);
    }
    // Restart #2 directly from `SpentAbandoned` must ALSO succeed cleanly!
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds,
            CoordinatorOwnershipGenerationV1::new(3, [3u8; 32]).unwrap(),
        );
        let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab2) = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(session.sink()),
                &TrustPolicy::LegacyPermissive,
                1_400,
            )
            .unwrap()
        else {
            panic!("restart #2 from SpentAbandoned must NOT halt with SpendAnchorDivergence");
        };
        assert_eq!(ab2.abandoned_attempt_id, attempt_id);
        assert!(ab2.debit_authorization.abandoned_attempt);
    }
    let _ = fs::remove_dir_all(&base);
}

/// `[C3]` & `[C4c]` Regression: Two lineages sharing one `privacy_domain_id` interleave commits and
/// abandonments without false-positive rollback halts AND project valid contiguous `dp/ledger.ndjson`
/// bundles passing both `read_validated_dp_ledger_v2` and `load_report`!
#[test]
fn t_c3_and_c4c_multi_lineage_interleaved_projection_and_no_false_halt() {
    let base = unique_test_dir("c3_multi_lineage");
    let anchor_dir = base.join("shared_anchor");
    let domain_id = sha256_bytes(b"domain-shared-c3");
    let creds = DpAuthorityCredentialsV1::from_master_seed([103u8; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(30.0);
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 500,
    };

    let run_a = RunId::from_bytes([111u8; 16]);
    let run_b = RunId::from_bytes([112u8; 16]);
    let (mut sess_a, mut coord_a, bundle_a) = init_certified_bundle_and_coord(
        &base.join("bundle_a"),
        run_a,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let (mut sess_b, mut coord_b, bundle_b) = init_certified_bundle_and_coord(
        &base.join("bundle_b"),
        run_b,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let auth_a = base.join("auth_a");
    let auth_b = base.join("auth_b");
    let mut opt_a = CountingOptimizer::new(0.1);
    let mut opt_b = CountingOptimizer::new(0.1);

    // Lineage A configures and commits spend_sequence = 1.
    let store_a = FileDpAuthorityStoreV1::open_exclusive(&auth_a, &bundle_a).unwrap();
    let anchor_a =
        FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_a, &auth_a).unwrap();
    let mut ctrl_a = DpAttemptControllerV1::new(
        store_a,
        anchor_a,
        creds.clone(),
        CoordinatorOwnershipGenerationV1::new(1, [11u8; 32]).unwrap(),
    );
    ctrl_a
        .configure_genesis(
            domain_id,
            run_a,
            dp_profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord_a.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();
    let a1 = coord_a
        .begin_dp_attempt_with_authority(&mut ctrl_a, cutoff, None, &sess_a, 1_010)
        .unwrap();
    let _ = coord_a
        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl_a,
            &a1,
            clock_at_cutoff(cutoff),
            Some(&mut opt_a),
            None,
            &mut sess_a,
            1_020,
        )
        .unwrap();

    // Lineage B configures AFTER Lineage A spent seq 1 (tip_b.spend_sequence == 1).
    {
        let store_b = FileDpAuthorityStoreV1::open_exclusive(&auth_b, &bundle_b).unwrap();
        let anchor_b =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_b, &auth_b).unwrap();
        let mut ctrl_b = DpAttemptControllerV1::new(
            store_b,
            anchor_b,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [21u8; 32]).unwrap(),
        );
        ctrl_b
            .configure_genesis(
                domain_id,
                run_b,
                dp_profile,
                1.0,
                DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                &coord_b.parent_digest().to_hex(),
                None,
                1_030,
            )
            .unwrap();
    }

    // Lineage A now spends seq 2 AND abandons it!
    let a2 = coord_a
        .begin_dp_attempt_with_authority(&mut ctrl_a, cutoff, None, &sess_a, 1_040)
        .unwrap();
    ctrl_a.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized));
    assert!(coord_a
        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl_a,
            &a2,
            clock_at_cutoff(cutoff),
            Some(&mut opt_a),
            None,
            &mut sess_a,
            1_050,
        )
        .is_err());
    drop(ctrl_a);
    let store_a2 = FileDpAuthorityStoreV1::open_exclusive(&auth_a, &bundle_a).unwrap();
    let anchor_a2 =
        FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_a, &auth_a).unwrap();
    let mut ctrl_a2 = DpAttemptControllerV1::new(
        store_a2,
        anchor_a2,
        creds.clone(),
        CoordinatorOwnershipGenerationV1::new(2, [12u8; 32]).unwrap(),
    );
    assert!(matches!(
        ctrl_a2
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess_a.sink()),
                &TrustPolicy::LegacyPermissive,
                1_060
            )
            .unwrap(),
        DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(_)
    ));

    // `[C4c]` Lineage B recovers now: anchor.spend_sequence == 2 > tip_b.spend_sequence == 1,
    // MUST return `ReadyForNextRound` (ZERO false rollback halt)!
    let store_b2 = FileDpAuthorityStoreV1::open_exclusive(&auth_b, &bundle_b).unwrap();
    let anchor_b2 =
        FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_b, &auth_b).unwrap();
    let mut ctrl_b2 = DpAttemptControllerV1::new(
        store_b2,
        anchor_b2,
        creds,
        CoordinatorOwnershipGenerationV1::new(2, [22u8; 32]).unwrap(),
    );
    assert!(matches!(
        ctrl_b2
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess_b.sink()),
                &TrustPolicy::LegacyPermissive,
                1_070
            )
            .unwrap(),
        DpRecoveryOutcomeV1::ReadyForNextRound {
            committed_rounds: 2,
            spend_sequence: 2,
            ..
        }
    ));

    // `[C3]` Lineage B commits spend_sequence = 3 into empty `bundle_b` -> projects contiguous 1..=3!
    let b1 = coord_b
        .begin_dp_attempt_with_authority(&mut ctrl_b2, cutoff, None, &sess_b, 1_080)
        .unwrap();
    let _ = coord_b
        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl_b2,
            &b1,
            clock_at_cutoff(cutoff),
            Some(&mut opt_b),
            None,
            &mut sess_b,
            1_090,
        )
        .unwrap();

    let ledger_b = read_validated_dp_ledger_v2(&bundle_b).unwrap();
    assert_eq!(ledger_b.entries_v2.len(), 3);
    assert_eq!(ledger_b.abandoned_attempt_count, 1);
    let rep_b = load_report(&bundle_b).unwrap();
    let dp_b = rep_b.dp_assurance.as_ref().unwrap();
    assert!(dp_b.guarantees_differential_privacy);
    assert_eq!(dp_b.evidence.committed_rounds, 3);
    assert_eq!(dp_b.evidence.abandoned_attempt_count, 1);
    let _ = fs::remove_dir_all(&base);
}

/// `[C4a]`, `[C4b]`, & `[M3]` Regression:
/// - Spend-anchor rollback behind journal (`anchor < tip`) halts fail-closed,
/// - `ChargeAtSamplingResumable` journal rollback from `SanitizedDurable` to `AttemptSampled`
///   halts with `SpendAnchorRollbackDetected`, and
/// - Same ownership generation with different `holder_id` (split-brain) fails closed!
#[test]
fn t_c4_anchor_rollback_charge_at_sampling_sanitized_rollback_and_split_brain() {
    let base = unique_test_dir("c4_rollbacks");
    let creds = DpAuthorityCredentialsV1::from_master_seed([104u8; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(20.0);
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 500,
    };

    // Part (a) & (b): ChargeAtSamplingResumable backup rollback from SanitizedDurable -> AttemptSampled,
    // plus spend-anchor rollback behind journal!
    let run_id = RunId::from_bytes([104u8; 16]);
    let domain_id = sha256_bytes(b"domain-c4-cas");
    let (mut sess, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &base.join("bundle"),
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let auth_dir = base.join("auth");
    let auth_sampled_backup = base.join("auth_sampled_backup");
    let anchor_dir = base.join("anchor");
    let anchor_genesis_backup = base.join("anchor_genesis_backup");
    let mut opt = CountingOptimizer::new(0.1);

    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            domain_id,
            run_id,
            dp_profile,
            1.0,
            DpRecoveryProfileV1::ChargeAtSamplingResumable,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();
        copy_dir_recursive(&anchor_dir, &anchor_genesis_backup);

        let attempt_id = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
            .unwrap();
        copy_dir_recursive(&auth_dir, &auth_sampled_backup);

        ctrl.set_fault_hook(Some(
            DpAuthorityFaultHookV1::FailAfterSanitizedBeforePostProcess,
        ));
        assert!(coord
            .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl,
                &attempt_id,
                clock_at_cutoff(cutoff),
                Some(&mut opt),
                None,
                &mut sess,
                1_200,
            )
            .is_err());
        assert_eq!(
            ctrl.tip().unwrap().state,
            DpAttemptStateV1::SanitizedDurable
        );
    }

    // (M3) Split-brain same ownership generation (1) with different holder_id ([99; 32]) MUST fail!
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut split_ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [99u8; 32]).unwrap(),
        );
        assert!(matches!(
            split_ctrl.recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess.sink()),
                &TrustPolicy::LegacyPermissive,
                1_250
            ),
            Err(DpAuthorityError::StaleOwnershipGeneration {
                expected: 2,
                got: 1
            })
        ));
    }

    // (C4a) Roll back spend anchor to genesis (behind SanitizedDurable journal!) -> MUST halt!
    let anchor_sanitized_backup = base.join("anchor_sanitized_backup");
    copy_dir_recursive(&anchor_dir, &anchor_sanitized_backup);
    let auth_sanitized_backup = base.join("auth_sanitized_backup");
    copy_dir_recursive(&auth_dir, &auth_sanitized_backup);
    fs::remove_dir_all(&anchor_dir).unwrap();
    copy_dir_recursive(&anchor_genesis_backup, &anchor_dir);
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let res = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess.sink()),
                &TrustPolicy::LegacyPermissive,
                1_300,
            )
            .unwrap();
        assert!(
            matches!(
                res,
                DpRecoveryOutcomeV1::Halted(DpAuthorityHaltReasonV1::SpendAnchorDivergence { .. })
            ),
            "spend anchor rollback behind journal must halt, got {res:?}"
        );
    }

    // (C4b) Restore fresh sanitized spend anchor + older AttemptSampled journal backup -> MUST halt!
    fs::remove_dir_all(&anchor_dir).unwrap();
    copy_dir_recursive(&anchor_sanitized_backup, &anchor_dir);
    fs::remove_dir_all(&auth_dir).unwrap();
    copy_dir_recursive(&auth_sampled_backup, &auth_dir);
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds,
            CoordinatorOwnershipGenerationV1::new(3, [3u8; 32]).unwrap(),
        );
        let res = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess.sink()),
                &TrustPolicy::LegacyPermissive,
                1_400,
            )
            .unwrap();
        assert!(
            matches!(
                res,
                DpRecoveryOutcomeV1::Halted(
                    DpAuthorityHaltReasonV1::SpendAnchorRollbackDetected { .. }
                )
            ),
            "ChargeAtSamplingResumable rollback from SanitizedDurable to AttemptSampled must halt, got {res:?}"
        );
    }
    let _ = fs::remove_dir_all(&base);
}

/// `[H1]` Regression: High-precision float parameters (`target_delta = 1e-23`,
/// `max_epsilon = 20.0 - f64::EPSILON * 16.0`) survive JSON persistence through `SanitizedDurable`
/// and `PublicationReady` bit-for-bit without `serde_json/float_roundtrip` ULP drift!
#[test]
fn t_h1_high_precision_float_recovery_roundtrip_1e23() {
    let base = unique_test_dir("h1_float_bits");
    let creds = DpAuthorityCredentialsV1::from_master_seed([105u8; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = DpMechanismProfileV1 {
        unit: DpUnitV1::ClientLevel,
        adjacency: DpAdjacencyV1::AddRemoveOne,
        clipping_radius_tau: f32::from_bits(0x3f80_0003),
        noise_multiplier: f32::from_bits(0x3fc0_0005),
        target_delta: 1e-23,
        max_epsilon: 40.0 - f64::EPSILON * 32.0,
        conversion_formula: DpConversionFormulaV1::Balle2020Tight,
        classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
    };
    let run_id = RunId::from_bytes([105u8; 16]);
    let domain_id = sha256_bytes(b"domain-h1");
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 500,
    };

    let (mut sess, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &base.join("bundle"),
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let auth_dir = base.join("auth");
    let anchor_dir = base.join("anchor");
    let mut opt = CountingOptimizer::new(0.1);
    let opt_digest = compute_optimizer_snapshot_digest_hex(Some(&opt)).unwrap();

    let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
    let anchor =
        FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
    let mut ctrl = DpAttemptControllerV1::new(
        store,
        anchor,
        creds.clone(),
        CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
    );
    ctrl.configure_genesis(
        domain_id,
        run_id,
        dp_profile,
        1.0,
        DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
        &coord.parent_digest().to_hex(),
        opt_digest.clone(),
        1_000,
    )
    .unwrap();
    let attempt_id = coord
        .begin_dp_attempt_with_authority(&mut ctrl, cutoff, opt_digest, &sess, 1_100)
        .unwrap();
    ctrl.set_fault_hook(Some(
        DpAuthorityFaultHookV1::FailAfterSanitizedBeforePostProcess,
    ));
    assert!(coord
        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl,
            &attempt_id,
            clock_at_cutoff(cutoff),
            Some(&mut opt),
            None,
            &mut sess,
            1_200,
        )
        .is_err());
    drop(ctrl);

    let store2 = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
    let anchor2 =
        FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
    let mut ctrl2 = DpAttemptControllerV1::new(
        store2,
        anchor2,
        creds,
        CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
    );
    let DpRecoveryOutcomeV1::ResumePostProcessing(san) = ctrl2
        .recover_and_reconcile_with_sink(
            &peer_ids,
            Some(sess.sink()),
            &TrustPolicy::LegacyPermissive,
            1_300,
        )
        .unwrap()
    else {
        panic!("high-precision float recovery must succeed bit-exactly");
    };
    assert_eq!(
        san.verified_proof.profile().target_delta.to_bits(),
        (1e-23f64).to_bits()
    );
    assert_eq!(
        san.verified_proof.profile().max_epsilon.to_bits(),
        (40.0 - f64::EPSILON * 32.0).to_bits()
    );

    // `[M3]` Wrong parent optimizer digest fails closed before applying post-processing!
    let mut wrong_opt = CountingOptimizer::new(0.25);
    assert!(matches!(
        coord.resume_post_processing_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl2,
            &san,
            Some(&mut wrong_opt),
            None,
            &mut sess,
            1_350,
        ),
        Err(RoundError::ResumeStateMismatch(_))
    ));

    ctrl2.set_fault_hook(Some(
        DpAuthorityFaultHookV1::FailAfterPublicationReadyBeforePublish,
    ));
    assert!(coord
        .resume_post_processing_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl2,
            &san,
            Some(&mut opt),
            None,
            &mut sess,
            1_400,
        )
        .is_err());
    let DpRecoveryOutcomeV1::RedeliverPublication(pub_rec) = ctrl2
        .recover_and_reconcile_with_sink(
            &peer_ids,
            Some(sess.sink()),
            &TrustPolicy::LegacyPermissive,
            1_500,
        )
        .unwrap()
    else {
        panic!("expected RedeliverPublication");
    };
    let summary = coord
        .redeliver_publication_with_authority(
            &mut ctrl2,
            &pub_rec,
            Some(&mut opt),
            &mut sess,
            1_600,
        )
        .unwrap();
    assert_eq!(
        summary.content_digest.to_hex(),
        pub_rec.package.checkpoint_digest_hex
    );
    let _ = fs::remove_dir_all(&base);
}

/// `[H2]`, `[H4]`, `[H5]`, `[M1]`, `[M2]` Regression Bundle:
/// - `SimulateDiskFull` releases tight-budget reservation so retry succeeds (`H2`),
/// - Tampered `committed_head.json` during `PublicationReady` halts fail-closed (`H4`),
/// - `finalize_dp_round_with_authority` validates cohort before debit AND stays coherent at
///   `Committed` on live post-head legacy resume I/O error (`H5`),
/// - Cross-round certified DP restart preserves private `equivocated_peers` (`M1`),
/// - Under `q < 1.0`, `has_quorum_at` does NOT short-circuit before public deadline (`M2`).
#[test]
fn t_h2_h4_h5_m1_m2_targeted_authority_regressions() {
    let base = unique_test_dir("h2_h4_h5_m1_m2");
    let creds = DpAuthorityCredentialsV1::from_master_seed([106u8; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 9,
        deadline_unix_secs: 5_000,
    };

    // (H2) Tight 1-round budget: SimulateDiskFull during begin_attempt MUST release reservation!
    {
        let step1 =
            swarm_torch_core::dp::compute_round_rdp_schedule_enclosure_v2(1.0, 1.5).unwrap();
        let conv1 = swarm_torch_core::dp::convert_rdp_to_approx_dp_enclosure_v2(
            &step1.orders,
            1e-5,
            DpConversionFormulaV1::Balle2020Tight,
        )
        .unwrap();
        let double =
            swarm_torch_core::dp::compose_rdp_schedules_upper_v2(&step1.orders, &step1.orders)
                .unwrap();
        let conv2 = swarm_torch_core::dp::convert_rdp_to_approx_dp_enclosure_v2(
            &double,
            1e-5,
            DpConversionFormulaV1::Balle2020Tight,
        )
        .unwrap();
        let tight_prof = certified_dp_profile((conv1.epsilon_upper + conv2.epsilon_upper) * 0.5);
        let run_id = RunId::from_bytes([121u8; 16]);
        let (sess, mut coord, bdir) = init_certified_bundle_and_coord(
            &base.join("h2_bundle"),
            run_id,
            &peers,
            tight_prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir = base.join("h2_auth");
        let andir = base.join("h2_anchor");
        let store = FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap();
        let anchor = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            sha256_bytes(b"domain-h2"),
            run_id,
            tight_prof,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();
        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::SimulateDiskFull));
        assert!(coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
            .is_err());
        // Retry immediately MUST succeed because the failed reservation was released!
        let ok_attempt = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_200)
            .expect("reservation must have been released after SimulateDiskFull");
        assert!(!ok_attempt.is_empty());
    }

    // (H4) Tampered committed_head.json during PublicationReady MUST halt fail-closed!
    {
        let prof = certified_dp_profile(20.0);
        let run_id = RunId::from_bytes([122u8; 16]);
        let (mut sess, mut coord, bdir) = init_certified_bundle_and_coord(
            &base.join("h4_bundle"),
            run_id,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir = base.join("h4_auth");
        let andir = base.join("h4_anchor");
        let mut opt = CountingOptimizer::new(0.1);
        let store = FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap();
        let anchor = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            sha256_bytes(b"domain-h4"),
            run_id,
            prof,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();
        let aid = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
            .unwrap();
        ctrl.set_fault_hook(Some(
            DpAuthorityFaultHookV1::FailAfterPublicationReadyBeforePublish,
        ));
        assert!(coord
            .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl,
                &aid,
                clock_at_cutoff(cutoff),
                Some(&mut opt),
                None,
                &mut sess,
                1_200,
            )
            .is_err());
        let pub_gen = ctrl
            .tip()
            .unwrap()
            .publication_identity
            .as_ref()
            .unwrap()
            .model_generation;
        // Forge a bogus committed_head pointing at Round-0 resume state with Round-1 generation!
        let forged = swarm_torch::artifacts::CommittedHeadV1 {
            generation: pub_gen,
            round_id: 1,
            ..read_committed_head_v1(&bdir).unwrap()
        };
        // An attacker writes the file directly; no public API will do it for them.
        fs::write(
            bdir.join(swarm_torch::artifacts::COMMITTED_HEAD_REL_PATH),
            serde_json::to_vec_pretty(&forged).unwrap(),
        )
        .unwrap();
        drop(ctrl);

        let store2 = FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap();
        let anchor2 = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap();
        let mut ctrl2 = DpAttemptControllerV1::new(
            store2,
            anchor2,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let outcome = ctrl2
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess.sink()),
                &TrustPolicy::LegacyPermissive,
                1_300,
            )
            .unwrap();
        assert!(
            matches!(
                outcome,
                DpRecoveryOutcomeV1::Halted(
                    DpAuthorityHaltReasonV1::JournalIntegrityViolation { .. }
                )
            ),
            "tampered committed_head during PublicationReady must halt fail-closed, got {outcome:?}"
        );
    }

    // (H5 + M1 + M2):
    {
        let prof = certified_dp_profile(20.0);
        let run_id = RunId::from_bytes([123u8; 16]);
        let (mut sess, mut coord, bdir) = init_certified_bundle_and_coord(
            &base.join("h5_m1_m2_bundle"),
            run_id,
            &peers,
            prof,
            0.75,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir = base.join("h5_m1_m2_auth");
        let andir = base.join("h5_m1_m2_anchor");
        let mut opt = CountingOptimizer::new(0.1);
        let store = FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap();
        let anchor = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            sha256_bytes(b"domain-h5-m1-m2"),
            run_id,
            prof,
            0.75,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();

        // (H5a) Calling finalize_dp_round_with_authority WITHOUT sampling under q < 1.0 must fail
        // BEFORE claiming spend!
        assert!(matches!(
            coord.finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl,
                "nonexistent",
                clock_at_cutoff(cutoff),
                Some(&mut opt),
                None,
                &mut sess,
                1_050,
            ),
            Err(RoundError::DpCohortNotSampled { .. })
        ));
        assert_eq!(ctrl.tip().unwrap().spend_sequence, 0);

        // Start Round 1 with q = 0.75; admit ALL sampled peers and equivocate one sampled peer!
        let aid = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
            .unwrap();
        let sampled_list: Vec<PeerId> = coord
            .dp_active_sampled_cohort()
            .unwrap()
            .sampled_peers()
            .iter()
            .copied()
            .collect();
        let mut equivocated_peer: Option<PeerId> = None;
        for (idx, p) in peers.iter().enumerate() {
            if !sampled_list.contains(&p.peer_id) {
                continue;
            }
            let sid = onboard_peer_v2(&mut coord, p, 1, (idx as u8) + 1, 100);
            let d1 = build_signed_dense_delivery(
                &coord,
                p,
                sid,
                1,
                1,
                1,
                coord.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.1, 0.2, 0.3],
                100,
            );
            let _ = coord
                .submit_verified_delivery_with_authority(
                    &mut ctrl,
                    &aid,
                    &d1,
                    DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                    100,
                    1_110 + (idx as u64),
                )
                .unwrap();
            if equivocated_peer.is_none() {
                let d_bad = build_signed_dense_delivery(
                    &coord,
                    p,
                    sid,
                    1,
                    2,
                    1,
                    coord.parent_digest(),
                    PayloadKindV1::GradientV1,
                    &[9.0, 9.0, 9.0],
                    100,
                );
                assert!(matches!(
                    coord.submit_verified_delivery_with_authority(
                        &mut ctrl,
                        &aid,
                        &d_bad,
                        DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                        100,
                        1_150,
                    ),
                    Err(RoundError::EquivocationRejected { .. })
                ));
                equivocated_peer = Some(p.peer_id);
            }
        }

        // (M2) Even with every non-equivocated sampled peer submitted, under q < 1.0 `has_quorum_at`
        // MUST return `false` before `deadline_unix_secs` (zero early-completion timing leak)!
        assert!(coord.dp_sampled_round_complete());
        assert!(!coord.has_quorum_at(9, 4_999).unwrap());
        assert!(coord.has_quorum_at(9, 5_000).unwrap());

        // (M1) Deterministic q = 1.0 cross-round private `equivocated_peers` persistence test
        // (zero probability of empty Poisson draw silently skipping equivocation verification!).
        {
            let run_m1 = RunId::from_bytes([124u8; 16]);
            let (mut sess_m1, mut coord_m1, bdir_m1) = init_certified_bundle_and_coord(
                &base.join("m1_bundle"),
                run_m1,
                &peers,
                prof,
                1.0,
                UpdateKindV1::GradientV1,
                None,
            );
            let adir_m1 = base.join("m1_auth");
            let andir_m1 = base.join("m1_anchor");
            let mut opt_m1 = CountingOptimizer::new(0.1);
            let store_m1 = FileDpAuthorityStoreV1::open_exclusive(&adir_m1, &bdir_m1).unwrap();
            let anchor_m1 =
                FileDpSpendAnchorStoreV1::open_disjoint(&andir_m1, &bdir_m1, &adir_m1).unwrap();
            let mut ctrl_m1 = DpAttemptControllerV1::new(
                store_m1,
                anchor_m1,
                creds.clone(),
                CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
            );
            ctrl_m1
                .configure_genesis(
                    sha256_bytes(b"domain-m1-det"),
                    run_m1,
                    prof,
                    1.0,
                    DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                    &coord_m1.parent_digest().to_hex(),
                    None,
                    1_000,
                )
                .unwrap();
            let aid_m1 = coord_m1
                .begin_dp_attempt_with_authority(&mut ctrl_m1, cutoff, None, &sess_m1, 1_100)
                .unwrap();
            let eq_peer_obj = &peers[0];
            let sid = onboard_peer_v2(&mut coord_m1, eq_peer_obj, 1, 1, 100);
            let d1 = build_signed_dense_delivery(
                &coord_m1,
                eq_peer_obj,
                sid,
                1,
                1,
                1,
                coord_m1.parent_digest(),
                PayloadKindV1::GradientV1,
                &[0.1, 0.2, 0.3],
                100,
            );
            let _ = coord_m1
                .submit_verified_delivery_with_authority(
                    &mut ctrl_m1,
                    &aid_m1,
                    &d1,
                    DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                    100,
                    1_110,
                )
                .unwrap();
            let d_bad = build_signed_dense_delivery(
                &coord_m1,
                eq_peer_obj,
                sid,
                1,
                2,
                1,
                coord_m1.parent_digest(),
                PayloadKindV1::GradientV1,
                &[9.0, 9.0, 9.0],
                100,
            );
            assert!(matches!(
                coord_m1.submit_verified_delivery_with_authority(
                    &mut ctrl_m1,
                    &aid_m1,
                    &d_bad,
                    DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                    100,
                    1_150,
                ),
                Err(RoundError::EquivocationRejected { sender, .. }) if sender == eq_peer_obj.peer_id
            ));
            let _ = coord_m1
                .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                    &mut ctrl_m1,
                    &aid_m1,
                    clock_at_cutoff(cutoff),
                    Some(&mut opt_m1),
                    None,
                    &mut sess_m1,
                    1_200,
                )
                .unwrap();
            drop(ctrl_m1);
            drop(sess_m1);

            let (sess_m1_r, _) = DataOpsSession::resume(
                &bdir_m1,
                ArtifactWriteProfile::default(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let mut opt_m1_r = CountingOptimizer::new(0.1);
            let mut coord_m1_r = SwarmRoundCoordinator::resume_exact_training_state(
                make_dp_config(&peers, UpdateKindV1::GradientV1),
                LinearModel::new(2, 1).unwrap(),
                Some(&mut opt_m1_r),
                &sess_m1_r,
                &TrustPolicy::LegacyPermissive,
            )
            .unwrap();
            let store_m1_r = FileDpAuthorityStoreV1::open_exclusive(&adir_m1, &bdir_m1).unwrap();
            let anchor_m1_r =
                FileDpSpendAnchorStoreV1::open_disjoint(&andir_m1, &bdir_m1, &adir_m1).unwrap();
            let mut ctrl_m1_r = DpAttemptControllerV1::new(
                store_m1_r,
                anchor_m1_r,
                creds.clone(),
                CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
            );
            let DpRecoveryOutcomeV1::ReadyForNextRound {
                equivocated_peers, ..
            } = ctrl_m1_r
                .recover_and_reconcile_with_sink(
                    &peer_ids,
                    Some(sess_m1_r.sink()),
                    &TrustPolicy::LegacyPermissive,
                    1_300,
                )
                .unwrap()
            else {
                panic!("expected ReadyForNextRound");
            };
            assert!(equivocated_peers.contains(&eq_peer_obj.peer_id));
            let _ = coord_m1_r
                .begin_dp_attempt_with_authority(&mut ctrl_m1_r, cutoff, None, &sess_m1_r, 1_400)
                .unwrap();
            // Hardened `17B-3b` handshake gate rejects privately persisted equivocated peers
            // immediately at `register_session_challenge_v2` before any Round-2 session opens!
            let eq_challenge = SessionHandshakeChallengeV2 {
                swarm_instance_id: coord_m1_r.swarm_instance_id(),
                run_id: *coord_m1_r.run_id().as_bytes(),
                policy_digest: coord_m1_r.context_policy_digest(),
                receiver_peer: coord_m1_r.coordinator_peer_id(),
                sender_peer: eq_peer_obj.peer_id,
                requested_epoch: 1,
                initial_sequence: 0,
                receiver_nonce: [99u8; 32],
                issued_at_secs: 200,
            };
            assert!(matches!(
                coord_m1_r.register_session_challenge_v2(eq_challenge),
                Err(RoundError::EquivocationRejected { sender, round_id: 2 }) if sender == eq_peer_obj.peer_id
            ));
        }

        // (H5b) Live-process post-head legacy resume I/O error inside finalize_dp_round_with_authority
        // MUST leave `controller.tip().state == Committed` AND coordinator/optimizer coherent!
        coord.inject_post_head_legacy_resume_io_error_once();
        let err = coord.finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl,
            &aid,
            clock_at_cutoff(cutoff),
            Some(&mut opt),
            None,
            &mut sess,
            1_200,
        );
        assert!(err.is_err());
        assert_eq!(ctrl.tip().unwrap().state, DpAttemptStateV1::Committed);
        assert_eq!(coord.current_round(), 2);
        assert_eq!(opt.step_count, 1);
    }
    let _ = fs::remove_dir_all(&base);
}

struct FailingFitness;

impl FitnessFunction for FailingFitness {
    type Model = LinearModel;
    type Error = &'static str;

    fn evaluate(&self, _model: &Self::Model) -> Result<f32, Self::Error> {
        Err("simulated fitness abort")
    }
}

/// `[C-03]` Regression: Legacy `finalize_round` under certified DP MUST debit `dp/ledger.ndjson`
/// and advance `dp_accountant` BEFORE drawing CSPRNG noise or invoking `FitnessFunction::evaluate`
/// so a failing fitness callback can NEVER create a free noise re-roll oracle!
#[test]
fn t_c03_certified_dp_fitness_abort_still_debits_no_free_reroll_oracle() {
    let base = unique_test_dir("c03_fitness_oracle");
    let peers = make_cohort(4);
    let dp_profile = certified_dp_profile(20.0);
    let run_id = RunId::from_bytes([133u8; 16]);
    let (mut session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &base.join("bundle"),
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let mut opt = CountingOptimizer::new(0.1);

    // First call: FitnessFunction::evaluate fails AFTER noise draw -> MUST have debited 1 round!
    let err1 = coord.finalize_round(
        &[],
        Some(&mut opt),
        Some(&FailingFitness),
        &mut session,
        1_100,
    );
    assert!(matches!(err1, Err(RoundError::FitnessEvaluation(_))));
    assert_eq!(opt.step_count, 0);
    assert_eq!(coord.current_round(), 1);
    let ledger1 = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
    assert_eq!(
        ledger1.entries_v2.len(),
        1,
        "certified DP noise draw must permanently debit dp/ledger.ndjson even on FitnessFunction abort"
    );
    assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 1);

    // Second call draws fresh CSPRNG noise -> MUST incur a 2nd debit (zero free re-rolls)!
    let err2 = coord.finalize_round(
        &[],
        Some(&mut opt),
        Some(&FailingFitness),
        &mut session,
        1_200,
    );
    assert!(matches!(err2, Err(RoundError::FitnessEvaluation(_))));
    let ledger2 = read_validated_dp_ledger_v2(&bundle_dir).unwrap();
    assert_eq!(ledger2.entries_v2.len(), 2);
    assert_eq!(coord.dp_accountant().unwrap().committed_rounds(), 2);
    let _ = fs::remove_dir_all(&base);
}

/// `[C-04]` Regression: Round-1 pre-commit DP crash (`dp/ledger.ndjson` on disk while Round-0
/// `committed_head.json` has `dp_profile=None`) MUST fail closed in `resume_exact_training_state`
/// and NEVER silently resume unprotected with `dp_accountant == None`!
#[test]
fn t_c04_round1_pre_commit_dp_crash_never_resumes_unprotected() {
    let base = unique_test_dir("c04_round1_crash");
    let peers = make_cohort(4);
    let dp_profile = certified_dp_profile(20.0);
    let run_id = RunId::from_bytes([134u8; 16]);
    let (mut session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &base.join("bundle"),
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let mut opt = CountingOptimizer::new(0.1);

    // Trigger Round-1 pre-commit abort after `dp/ledger.ndjson` has been durably written.
    let err = coord.finalize_round(
        &[],
        Some(&mut opt),
        Some(&FailingFitness),
        &mut session,
        1_100,
    );
    assert!(err.is_err());
    assert_eq!(read_committed_head_v1(&bundle_dir).unwrap().round_id, 0);
    assert!(bundle_dir.join(DP_LEDGER_REL_PATH).exists());
    drop(session);

    let (session2, _) = DataOpsSession::resume(
        &bundle_dir,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let mut opt2 = CountingOptimizer::new(0.1);
    // Unprotected `resume_exact_training_state` MUST fail closed!
    assert!(matches!(
        SwarmRoundCoordinator::resume_exact_training_state(
            make_dp_config(&peers, UpdateKindV1::GradientV1),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt2),
            &session2,
            &TrustPolicy::LegacyPermissive,
        ),
        Err(RoundError::ResumeStateMismatch(_))
    ));
    // Explicit profile-bound resume succeeds and preserves the Round-1 debit!
    let resumed = SwarmRoundCoordinator::resume_exact_training_state_with_dp_profile(
        make_dp_config(&peers, UpdateKindV1::GradientV1),
        LinearModel::new(2, 1).unwrap(),
        Some(&mut opt2),
        &session2,
        &TrustPolicy::LegacyPermissive,
        Some((dp_profile, Some(1.0))),
    )
    .unwrap();
    assert!(resumed.supports_certified_differential_privacy());
    assert_eq!(resumed.dp_accountant().unwrap().committed_rounds(), 1);
    let _ = fs::remove_dir_all(&base);
}

/// `[F-01]` + `[F-02]` + `[F-03]` + `[F-04]` + `[F-05]` + `[F-06]` Final Signoff Adversarial
/// Regressions:
/// - `[F-01]` Multi-lineage `ResumeWithDeferredExpenditure`: Lineage B crashing at `AttemptSampled`
///   AFTER sibling Lineage A spends MUST recover cleanly (`ResumeCollection`) instead of false
///   `SpendAnchorDivergence`!
/// - `[F-02]` Byzantine equivocation under `ChargeAtSamplingLowRetention` MUST remove the peer's
///   admitted update, persist private `equivocated_peers_hex`, and ban the peer across restart!
/// - `[F-03]` Legacy `finalize_round` under certified DP with `q < 1.0` MUST consume the sampled
///   cohort on pre-debit so a retry after `FailingFitness` abort fails with `DpCohortNotSampled`
///   until a fresh independent Poisson cohort is drawn!
/// - `[F-04]` `resume_exact_training_state_with_dp_profile` MUST NOT silently drop explicit
///   `expected_dp_profile` when `dp/ledger.ndjson` is absent (attaches on genesis, fails closed on
///   committed non-DP rounds), AND enforces full certified-DP config invariants (rejects non-FedAvg
///   or `max_staleness > 0`).
/// - `[F-05]` Forward-only anchor watermark lag reconciliation across all 3 two-store crash seams
///   (`Configured` missing watermark, `SpentAbandoned` pre-watermark lag, `Committed` lag).
/// - `[F-06]` Direct `DpAttemptControllerV1` validation before permanent spend / persistence.
#[test]
fn t_f01_to_f06_dp_authority_and_coordinator_signoff_regressions() {
    let base = unique_test_dir("f01_f06_signoff");
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let prof = certified_dp_profile(20.0);
    let creds = DpAuthorityCredentialsV1::from_master_seed([141u8; 32]).unwrap();
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 5_000,
    };

    // ── [F-01]: Multi-lineage deferred crash after sibling spend ─────────────────────────────
    {
        let domain_id = sha256_bytes(b"domain-f01-multi-deferred");
        let run_a = RunId::from_bytes([142u8; 16]);
        let run_b = RunId::from_bytes([143u8; 16]);
        let (mut sess_a, mut coord_a, bdir_a) = init_certified_bundle_and_coord(
            &base.join("f01_a"),
            run_a,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let (sess_b, mut coord_b, bdir_b) = init_certified_bundle_and_coord(
            &base.join("f01_b"),
            run_b,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir_a = base.join("f01_auth_a");
        let adir_b = base.join("f01_auth_b");
        let anchor_dir = base.join("f01_anchor");
        let mut opt_a = CountingOptimizer::new(0.1);

        let mut ctrl_a = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_a, &bdir_a).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bdir_a, &adir_a).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl_a
            .configure_genesis(
                domain_id,
                run_a,
                prof,
                1.0,
                DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                &coord_a.parent_digest().to_hex(),
                None,
                1_000,
            )
            .unwrap();
        let mut ctrl_b = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_b, &bdir_b).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bdir_b, &adir_b).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [2u8; 32]).unwrap(),
        );
        ctrl_b
            .configure_genesis(
                domain_id,
                run_b,
                prof,
                1.0,
                DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                &coord_b.parent_digest().to_hex(),
                None,
                1_001,
            )
            .unwrap();

        // Lineage A commits Round 1 -> anchor.spend_sequence == 1 while wm[B].spend_sequence == 0.
        let aid_a = coord_a
            .begin_dp_attempt_with_authority(&mut ctrl_a, cutoff, None, &sess_a, 1_100)
            .unwrap();
        let _ = coord_a
            .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl_a,
                &aid_a,
                clock_at_cutoff(cutoff),
                Some(&mut opt_a),
                None,
                &mut sess_a,
                1_200,
            )
            .unwrap();

        // Lineage B starts AttemptSampled and crashes BEFORE evaluation!
        ctrl_b.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterSampledCommit));
        assert!(coord_b
            .begin_dp_attempt_with_authority(&mut ctrl_b, cutoff, None, &sess_b, 1_300)
            .is_err());
        let expected_aid_b = ctrl_b.tip().unwrap().attempt_id.clone().unwrap();
        drop(ctrl_b);

        // Lineage B restarts -> MUST recover cleanly as `ResumeCollection` (NOT `SpendAnchorDivergence`)!
        let mut ctrl_b2 = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_b, &bdir_b).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bdir_b, &adir_b).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [3u8; 32]).unwrap(),
        );
        let rec_b = ctrl_b2
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess_b.sink()),
                &TrustPolicy::LegacyPermissive,
                1_400,
            )
            .unwrap();
        match rec_b {
            DpRecoveryOutcomeV1::ResumeCollection(resumed) => {
                assert_eq!(resumed.attempt_id, expected_aid_b);
                assert!(!resumed.already_charged);
            }
            other => panic!("F-01: expected ResumeCollection for Lineage B, got {other:?}"),
        }
    }

    // ── [F-02]: Equivocation under ChargeAtSamplingLowRetention ──────────────────────────────
    {
        let run_f2 = RunId::from_bytes([144u8; 16]);
        let (mut sess, mut coord, bdir) = init_certified_bundle_and_coord(
            &base.join("f02_bundle"),
            run_f2,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir = base.join("f02_auth");
        let andir = base.join("f02_anchor");
        let mut opt = CountingOptimizer::new(0.1);
        let mut ctrl = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            sha256_bytes(b"domain-f02-lowret"),
            run_f2,
            prof,
            1.0,
            DpRecoveryProfileV1::ChargeAtSamplingLowRetention,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();
        let aid = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
            .unwrap();
        let sid0 = onboard_peer_v2(&mut coord, &peers[0], 1, 1, 100);
        let d0_ok = build_signed_dense_delivery(
            &coord,
            &peers[0],
            sid0,
            1,
            1,
            1,
            coord.parent_digest(),
            PayloadKindV1::GradientV1,
            &[0.1, 0.2, 0.3],
            100,
        );
        let _ = coord
            .submit_verified_delivery_with_authority(
                &mut ctrl,
                &aid,
                &d0_ok,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1_110,
            )
            .unwrap();
        assert_eq!(coord.admitted_count(), 1);
        let d0_eq = build_signed_dense_delivery(
            &coord,
            &peers[0],
            sid0,
            1,
            2,
            1,
            coord.parent_digest(),
            PayloadKindV1::GradientV1,
            &[9.0, 9.0, 9.0],
            100,
        );
        assert!(matches!(
            coord.submit_verified_delivery_with_authority(
                &mut ctrl,
                &aid,
                &d0_eq,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                100,
                1_120,
            ),
            Err(RoundError::EquivocationRejected { sender, .. }) if sender == peers[0].peer_id
        ));
        assert_eq!(
            coord.admitted_count(),
            0,
            "F-02: equivocating peer update must be evicted under ChargeAtSamplingLowRetention"
        );
        let _ = coord
            .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl,
                &aid,
                clock_at_cutoff(cutoff),
                Some(&mut opt),
                None,
                &mut sess,
                1_200,
            )
            .unwrap();
        drop(ctrl);
        drop(sess);

        let mut ctrl2 = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let DpRecoveryOutcomeV1::ReadyForNextRound {
            equivocated_peers, ..
        } = ctrl2
            .recover_and_reconcile(
                &peer_ids,
                Some(&bdir),
                &TrustPolicy::LegacyPermissive,
                1_300,
            )
            .unwrap()
        else {
            panic!("F-02: expected ReadyForNextRound");
        };
        assert!(
            equivocated_peers.contains(&peers[0].peer_id),
            "F-02: equivocated peer must survive restart under ChargeAtSamplingLowRetention"
        );
    }

    // ── [F-03]: Legacy finalize_round q < 1.0 clears sampled cohort on pre-debit ─────────────
    {
        let run_f3 = RunId::from_bytes([145u8; 16]);
        let (mut sess, mut coord, bdir) = init_certified_bundle_and_coord(
            &base.join("f03_bundle"),
            run_f3,
            &peers,
            prof,
            0.5,
            UpdateKindV1::GradientV1,
            None,
        );
        let mut opt = CountingOptimizer::new(0.1);
        let _ = coord.begin_dp_poisson_round_os_rng_v1().unwrap();
        let err1 =
            coord.finalize_round(&[], Some(&mut opt), Some(&FailingFitness), &mut sess, 1_100);
        assert!(matches!(err1, Err(RoundError::FitnessEvaluation(_))));
        assert_eq!(
            read_validated_dp_ledger_v2(&bdir).unwrap().entries_v2.len(),
            1
        );
        // Immediate retry without drawing a fresh Poisson cohort MUST fail with DpCohortNotSampled!
        let err2 = coord.finalize_round(&[], Some(&mut opt), Some(&NoopFitness), &mut sess, 1_200);
        assert!(matches!(
            err2,
            Err(RoundError::DpCohortNotSampled { round_id: 1 })
        ));
        assert_eq!(
            read_validated_dp_ledger_v2(&bdir).unwrap().entries_v2.len(),
            1,
            "F-03: rejected retry without fresh sample must not incur extra debit"
        );
        // Fresh independent Poisson sample succeeds and debits round 2!
        let _ = coord.begin_dp_poisson_round_os_rng_v1().unwrap();
        let summary = coord
            .finalize_round(&[], Some(&mut opt), Some(&NoopFitness), &mut sess, 1_300)
            .unwrap();
        assert_eq!(summary.round_id, 1);
        assert_eq!(
            read_validated_dp_ledger_v2(&bdir).unwrap().entries_v2.len(),
            2
        );
    }

    // ── [F-04]: resume_exact_training_state_with_dp_profile strictness ───────────────────────
    {
        // (a) Round-0 genesis without dp/ledger.ndjson: MUST attach expected_dp_profile (never drop!)
        let run_f4a = RunId::from_bytes([146u8; 16]);
        let (sess_a, _coord_a, bdir_a) = init_certified_bundle_and_coord(
            &base.join("f04a_bundle"),
            run_f4a,
            &peers,
            prof,
            0.75,
            UpdateKindV1::GradientV1,
            None,
        );
        assert!(!bdir_a.join(DP_LEDGER_REL_PATH).exists());
        drop(sess_a);
        let (sess_a2, _) = DataOpsSession::resume(
            &bdir_a,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut opt_a2 = CountingOptimizer::new(0.1);
        // Certified profile missing `q` MUST be rejected directly by `validate_dp_resume_profile_and_config_v1`!
        assert!(matches!(
            SwarmRoundCoordinator::resume_exact_training_state_with_dp_profile(
                make_dp_config(&peers, UpdateKindV1::GradientV1),
                LinearModel::new(2, 1).unwrap(),
                Some(&mut opt_a2),
                &sess_a2,
                &TrustPolicy::LegacyPermissive,
                Some((prof, None)),
            ),
            Err(RoundError::ResumeStateMismatch(_))
        ));
        // Bundle initialized with `max_staleness = 1` (matching `config_policy_digest`) MUST STILL
        // be rejected directly by `validate_dp_resume_profile_and_config_v1` for certified DP (`[R-03]`)!
        {
            let run_stale = RunId::from_bytes([153u8; 16]);
            let mut sess_stale = DataOpsSession::create(
                base.join("f04_stale_genesis"),
                run_stale,
                ArtifactWriteProfile::default(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let bdir_stale = sess_stale.sink().bundle().run_dir().to_path_buf();
            let mut stale_cfg = make_dp_config(&peers, UpdateKindV1::GradientV1);
            stale_cfg.max_staleness = 1;
            let mut m_stale = LinearModel::new(2, 1).unwrap();
            m_stale.load_parameters(&[1.0, 0.5, 0.25]).unwrap();
            let _ = SwarmRoundCoordinator::initialize(
                run_stale,
                stale_cfg.clone(),
                m_stale,
                &mut sess_stale,
                1_000,
            )
            .unwrap();
            drop(sess_stale);
            let (sess_stale2, _) = DataOpsSession::resume(
                &bdir_stale,
                ArtifactWriteProfile::default(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap();
            let mut opt_stale = CountingOptimizer::new(0.1);
            let err_stale = SwarmRoundCoordinator::resume_exact_training_state_with_dp_profile(
                stale_cfg,
                LinearModel::new(2, 1).unwrap(),
                Some(&mut opt_stale),
                &sess_stale2,
                &TrustPolicy::LegacyPermissive,
                Some((prof, Some(0.75))),
            );
            assert!(matches!(
                err_stale,
                Err(RoundError::ResumeStateMismatch(ref msg)) if msg.contains("synchronous FedAvg")
            ));
        }
        let resumed_a = SwarmRoundCoordinator::resume_exact_training_state_with_dp_profile(
            make_dp_config(&peers, UpdateKindV1::GradientV1),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_a2),
            &sess_a2,
            &TrustPolicy::LegacyPermissive,
            Some((prof, Some(0.75))),
        )
        .unwrap();
        assert!(
            resumed_a.supports_certified_differential_privacy(),
            "F-04: explicit expected_dp_profile on genesis must attach certified DP, never drop"
        );

        // (b) Committed non-DP Round-1 bundle + explicit expected_dp_profile MUST fail closed!
        let run_f4b = RunId::from_bytes([147u8; 16]);
        let mut sess_b = DataOpsSession::create(
            base.join("f04b_bundle"),
            run_f4b,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let bdir_b = sess_b.sink().bundle().run_dir().to_path_buf();
        let mut cfg_b = make_dp_config(&peers, UpdateKindV1::GradientV1);
        cfg_b.min_quorum = 1;
        let mut model_b = LinearModel::new(2, 1).unwrap();
        model_b.load_parameters(&[1.0, 0.5, 0.25]).unwrap();
        let mut coord_b =
            SwarmRoundCoordinator::initialize(run_f4b, cfg_b.clone(), model_b, &mut sess_b, 1_000)
                .unwrap();
        let sid0 = onboard_peer_v2(&mut coord_b, &peers[0], 1, 1, 100);
        let d0 = build_signed_dense_delivery(
            &coord_b,
            &peers[0],
            sid0,
            1,
            1,
            1,
            coord_b.parent_digest(),
            PayloadKindV1::GradientV1,
            &[0.1, 0.1, 0.1],
            100,
        );
        let _ = coord_b
            .submit_verified_delivery(&d0, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100)
            .unwrap();
        let mut opt_b = CountingOptimizer::new(0.1);
        let _ = coord_b
            .finalize_round(
                &[],
                Some(&mut opt_b),
                Some(&NoopFitness),
                &mut sess_b,
                1_100,
            )
            .unwrap();
        drop(sess_b);
        let (sess_b2, _) = DataOpsSession::resume(
            &bdir_b,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut opt_b2 = CountingOptimizer::new(0.1);
        assert!(matches!(
            SwarmRoundCoordinator::resume_exact_training_state_with_dp_profile(
                cfg_b,
                LinearModel::new(2, 1).unwrap(),
                Some(&mut opt_b2),
                &sess_b2,
                &TrustPolicy::LegacyPermissive,
                Some((prof, Some(1.0))),
            ),
            Err(RoundError::ResumeStateMismatch(_))
        ));
    }

    // ── [F-05]: Forward-only reconciliation of all 3 two-store crash seams ───────────────────
    {
        // Helper to snapshot/restore anchor directory simulating crash between journal append and
        // anchor watermark write!
        let run_f5 = RunId::from_bytes([148u8; 16]);
        let domain_f5 = sha256_bytes(b"domain-f05-seams");
        let (mut sess, mut coord, bdir) = init_certified_bundle_and_coord(
            &base.join("f05_bundle"),
            run_f5,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir = base.join("f05_auth");
        let andir = base.join("f05_anchor");
        let anchor_pre_commit = base.join("f05_anchor_pre_commit");
        let mut opt = CountingOptimizer::new(0.1);
        let mut ctrl = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            domain_f5,
            run_f5,
            prof,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();

        // Seam 2 (`Committed` watermark lag): capture anchor at `PublicationReady`, let
        // `Committed` write to journal, then restore `PublicationReady` anchor before restart!
        let aid = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
            .unwrap();
        ctrl.set_fault_hook(Some(
            DpAuthorityFaultHookV1::FailAfterPublicationReadyBeforePublish,
        ));
        assert!(coord
            .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl,
                &aid,
                clock_at_cutoff(cutoff),
                Some(&mut opt),
                None,
                &mut sess,
                1_200,
            )
            .is_err());
        copy_dir_recursive(&andir, &anchor_pre_commit);
        drop(ctrl);
        let mut ctrl_p = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let DpRecoveryOutcomeV1::RedeliverPublication(pkg) = ctrl_p
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess.sink()),
                &TrustPolicy::LegacyPermissive,
                1_250,
            )
            .unwrap()
        else {
            panic!("expected RedeliverPublication");
        };
        let _ = coord
            .redeliver_publication_with_authority(
                &mut ctrl_p,
                &pkg,
                Some(&mut opt),
                &mut sess,
                1_260,
            )
            .unwrap();
        assert_eq!(ctrl_p.tip().unwrap().state, DpAttemptStateV1::Committed);
        drop(ctrl_p);
        // Roll ONLY anchor back to `PublicationReady` (simulating crash between journal `Committed`
        // append and anchor `update_lineage_watermark("committed")`)!
        let _ = fs::remove_dir_all(&andir);
        copy_dir_recursive(&anchor_pre_commit, &andir);
        let mut ctrl_r2 = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(3, [3u8; 32]).unwrap(),
        );
        assert!(matches!(
            ctrl_r2
                .recover_and_reconcile_with_sink(
                    &peer_ids,
                    Some(sess.sink()),
                    &TrustPolicy::LegacyPermissive,
                    1_300
                )
                .unwrap(),
            DpRecoveryOutcomeV1::ReadyForNextRound {
                committed_rounds: 1,
                ..
            }
        ));
        // Now crash Round 2 at `AttemptSampled` (deferred) -> MUST recover cleanly (NOT halt)!
        ctrl_r2.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterSampledCommit));
        assert!(coord
            .begin_dp_attempt_with_authority(&mut ctrl_r2, cutoff, None, &sess, 1_400)
            .is_err());
        drop(ctrl_r2);
        let mut ctrl_r3 = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir, &bdir).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir, &bdir, &adir).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(4, [4u8; 32]).unwrap(),
        );
        assert!(matches!(
            ctrl_r3
                .recover_and_reconcile_with_sink(
                    &peer_ids,
                    Some(sess.sink()),
                    &TrustPolicy::LegacyPermissive,
                    1_500
                )
                .unwrap(),
            DpRecoveryOutcomeV1::ResumeCollection(_)
        ));
        drop(ctrl_r3);

        // Seam 1 (`SpentAbandoned` watermark lag): crash after `DebitDurable`, copy anchor,
        // let recovery transition to `SpentAbandoned`, restore pre-abandon anchor -> restart
        // MUST reconcile cleanly instead of halting with `SpendAnchorDivergence`!
        let run_f5s1 = RunId::from_bytes([149u8; 16]);
        let (sess_s1, mut coord_s1, bdir_s1) = init_certified_bundle_and_coord(
            &base.join("f05s1_bundle"),
            run_f5s1,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir_s1 = base.join("f05s1_auth");
        let andir_s1 = base.join("f05s1_anchor");
        let anchor_pre_abandon = base.join("f05s1_anchor_pre_abandon");
        let mut ctrl_s1 = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_s1, &bdir_s1).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_s1, &bdir_s1, &adir_s1).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl_s1
            .configure_genesis(
                sha256_bytes(b"domain-f05-s1"),
                run_f5s1,
                prof,
                1.0,
                DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                &coord_s1.parent_digest().to_hex(),
                None,
                1_000,
            )
            .unwrap();
        let aid_s1 = coord_s1
            .begin_dp_attempt_with_authority(&mut ctrl_s1, cutoff, None, &sess_s1, 1_100)
            .unwrap();
        ctrl_s1.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized));
        assert!(ctrl_s1
            .claim_evaluation_debit(&aid_s1, clock_at_cutoff(cutoff), Some(&bdir_s1), 1_150)
            .is_err());
        copy_dir_recursive(&andir_s1, &anchor_pre_abandon);
        drop(ctrl_s1);
        let mut ctrl_s1_b = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_s1, &bdir_s1).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_s1, &bdir_s1, &adir_s1).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        assert!(matches!(
            ctrl_s1_b
                .recover_and_reconcile_with_sink(
                    &peer_ids,
                    Some(sess_s1.sink()),
                    &TrustPolicy::LegacyPermissive,
                    1_200,
                )
                .unwrap(),
            DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(_)
        ));
        drop(ctrl_s1_b);
        let _ = fs::remove_dir_all(&andir_s1);
        copy_dir_recursive(&anchor_pre_abandon, &andir_s1);
        let mut ctrl_s1_c = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_s1, &bdir_s1).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_s1, &bdir_s1, &adir_s1).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(3, [3u8; 32]).unwrap(),
        );
        assert!(matches!(
            ctrl_s1_c
                .recover_and_reconcile_with_sink(
                    &peer_ids,
                    Some(sess_s1.sink()),
                    &TrustPolicy::LegacyPermissive,
                    1_300,
                )
                .unwrap(),
            DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(_)
        ));
        drop(ctrl_s1_c);

        // Seam 3 (`Configured` missing lineage watermark): snapshot fresh domain anchor initialized
        // by Lineage X (without Lineage Y watermark), configure Lineage Y, restore anchor to
        // pre-watermark snapshot -> recover_and_reconcile registers Lineage Y's watermark so a
        // subsequent deferred `AttemptSampled` crash recovers cleanly (NOT `SpendAnchorDivergence`)!
        let domain_s3 = sha256_bytes(b"domain-f05-s3");
        let run_s3_x = RunId::from_bytes([151u8; 16]);
        let run_s3_y = RunId::from_bytes([152u8; 16]);
        let (_sx, coord_x, bdir_x) = init_certified_bundle_and_coord(
            &base.join("f05s3_x"),
            run_s3_x,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let (sy, mut coord_y, bdir_y) = init_certified_bundle_and_coord(
            &base.join("f05s3_y"),
            run_s3_y,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir_x = base.join("f05s3_auth_x");
        let adir_y = base.join("f05s3_auth_y");
        let andir_s3 = base.join("f05s3_anchor");
        let andir_s3_snap = base.join("f05s3_anchor_pre_y");
        let mut ctrl_x = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_x, &bdir_x).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_s3, &bdir_x, &adir_x).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl_x
            .configure_genesis(
                domain_s3,
                run_s3_x,
                prof,
                1.0,
                DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                &coord_x.parent_digest().to_hex(),
                None,
                1_000,
            )
            .unwrap();
        copy_dir_recursive(&andir_s3, &andir_s3_snap);
        let mut ctrl_y = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_y, &bdir_y).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_s3, &bdir_y, &adir_y).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [2u8; 32]).unwrap(),
        );
        ctrl_y
            .configure_genesis(
                domain_s3,
                run_s3_y,
                prof,
                1.0,
                DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                &coord_y.parent_digest().to_hex(),
                None,
                1_005,
            )
            .unwrap();
        drop(ctrl_y);
        drop(ctrl_x);
        // Simulate crash between Lineage Y genesis append and `register_lineage_watermark`:
        let _ = fs::remove_dir_all(&andir_s3);
        copy_dir_recursive(&andir_s3_snap, &andir_s3);
        let mut ctrl_y2 = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_y, &bdir_y).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_s3, &bdir_y, &adir_y).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [3u8; 32]).unwrap(),
        );
        assert!(matches!(
            ctrl_y2
                .recover_and_reconcile_with_sink(
                    &peer_ids,
                    Some(sy.sink()),
                    &TrustPolicy::LegacyPermissive,
                    1_010,
                )
                .unwrap(),
            DpRecoveryOutcomeV1::ReadyForNextRound { .. }
        ));
        ctrl_y2.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterSampledCommit));
        assert!(coord_y
            .begin_dp_attempt_with_authority(&mut ctrl_y2, cutoff, None, &sy, 1_020)
            .is_err());
        drop(ctrl_y2);
        let mut ctrl_y3 = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_y, &bdir_y).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_s3, &bdir_y, &adir_y).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(3, [4u8; 32]).unwrap(),
        );
        assert!(matches!(
            ctrl_y3
                .recover_and_reconcile_with_sink(
                    &peer_ids,
                    Some(sy.sink()),
                    &TrustPolicy::LegacyPermissive,
                    1_030,
                )
                .unwrap(),
            DpRecoveryOutcomeV1::ResumeCollection(_)
        ));
    }

    // ── [F-06]: Direct DpAttemptControllerV1 pre-validation before permanent spend/commit ────
    {
        let run_f6 = RunId::from_bytes([150u8; 16]);
        let (_sess_f6, coord_f6, bdir_f6) = init_certified_bundle_and_coord(
            &base.join("f06_bundle"),
            run_f6,
            &peers,
            prof,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let adir_f6 = base.join("f06_auth");
        let andir_f6 = base.join("f06_anchor");
        let mut ctrl_f6 = DpAttemptControllerV1::new(
            FileDpAuthorityStoreV1::open_exclusive(&adir_f6, &bdir_f6).unwrap(),
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_f6, &bdir_f6, &adir_f6).unwrap(),
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        // Invalid parent_optimizer_digest_hex rejected in configure_genesis!
        assert!(ctrl_f6
            .configure_genesis(
                sha256_bytes(b"domain-f06"),
                run_f6,
                prof,
                1.0,
                DpRecoveryProfileV1::ChargeAtSamplingResumable,
                &coord_f6.parent_digest().to_hex(),
                Some("not-hex".to_string()),
                1_000,
            )
            .is_err());
        ctrl_f6
            .configure_genesis(
                sha256_bytes(b"domain-f06"),
                run_f6,
                prof,
                1.0,
                DpRecoveryProfileV1::ChargeAtSamplingResumable,
                &coord_f6.parent_digest().to_hex(),
                None,
                1_000,
            )
            .unwrap();
        // Invalid authorized_peers (empty & duplicate) under ChargeAtSampling MUST fail BEFORE
        // debiting the spend anchor!
        assert!(ctrl_f6
            .begin_attempt(
                1,
                &[],
                &coord_f6.parent_digest().to_hex(),
                None,
                cutoff,
                Some(&bdir_f6),
                1_100,
            )
            .is_err());
        assert!(ctrl_f6
            .begin_attempt(
                1,
                &[peer_ids[0], peer_ids[0]],
                &coord_f6.parent_digest().to_hex(),
                None,
                cutoff,
                Some(&bdir_f6),
                1_105,
            )
            .is_err());
        assert_eq!(ctrl_f6.tip().unwrap().spend_sequence, 0);
        // Valid attempt still succeeds cleanly at spend_sequence == 1!
        let (aid_f6, sampled_f6, _) = ctrl_f6
            .begin_attempt(
                1,
                &peer_ids,
                &coord_f6.parent_digest().to_hex(),
                None,
                cutoff,
                Some(&bdir_f6),
                1_110,
            )
            .unwrap();
        assert_eq!(ctrl_f6.tip().unwrap().spend_sequence, 1);
        let _ = ctrl_f6
            .claim_evaluation_debit(&aid_f6, clock_at_cutoff(cutoff), Some(&bdir_f6), 1_120)
            .unwrap();
        // Mismatched noisy_mean_update rejected in record_sanitized_result!
        let out = DpFedAvgMechanismV1::execute_round_v1(
            prof,
            DpFedAvgRoundInputV1 {
                run_id_bytes: *run_f6.as_bytes(),
                round_id: 1,
                parent_digest_bytes: *coord_f6.parent_digest().as_bytes(),
                parameter_dim: 3,
                sampled_cohort: &sampled_f6,
                noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
                client_updates: &[],
            },
        )
        .unwrap();
        let mut tampered_out = out.noisy_mean_update.clone();
        tampered_out[0] += 1.0;
        assert!(ctrl_f6
            .record_sanitized_result(&aid_f6, &tampered_out, &out.proof, 1_130)
            .is_err());
        let _ = ctrl_f6
            .record_sanitized_result(&aid_f6, &out.noisy_mean_update, &out.proof, 1_135)
            .unwrap();
        // Tampered PrivatePublicationPackageV1 (non-monotonic next_model_generation == 0 <= 0) rejected!
        let bad_pkg = swarm_torch::dp_authority::PrivatePublicationPackageV1 {
            attempt_id: aid_f6.clone(),
            round_id: 1,
            next_model_generation: 0,
            parent_model_digest_hex: coord_f6.parent_digest().to_hex(),
            parent_optimizer_digest_hex: None,
            candidate_model_parameter_bits: vec![1.0f32.to_bits(); 3],
            candidate_optimizer_snapshot_json: None,
            fitness_score_bits: None,
            checkpoint_digest_hex: coord_f6.parent_digest().to_hex(),
            package_digest_hex: swarm_torch::dp_authority::compute_publication_package_digest_hex(
                &aid_f6,
                1,
                0,
                &coord_f6.parent_digest().to_hex(),
                None,
                None,
            ),
            ts_unix_ns: 1_140,
        };
        assert!(ctrl_f6.record_publication_ready(&bad_pkg, 1_140).is_err());
        let good_pkg = swarm_torch::dp_authority::PrivatePublicationPackageV1 {
            attempt_id: aid_f6.clone(),
            round_id: 1,
            next_model_generation: 1,
            parent_model_digest_hex: coord_f6.parent_digest().to_hex(),
            parent_optimizer_digest_hex: None,
            candidate_model_parameter_bits: vec![1.0f32.to_bits(); 3],
            candidate_optimizer_snapshot_json: None,
            fitness_score_bits: None,
            checkpoint_digest_hex: coord_f6.parent_digest().to_hex(),
            package_digest_hex: swarm_torch::dp_authority::compute_publication_package_digest_hex(
                &aid_f6,
                1,
                1,
                &coord_f6.parent_digest().to_hex(),
                None,
                None,
            ),
            ts_unix_ns: 1_145,
        };
        let _ = ctrl_f6.record_publication_ready(&good_pkg, 1_145).unwrap();
        // Mismatched model_generation OR invalid manifest_sha256 rejected in record_committed!
        assert!(ctrl_f6
            .record_committed(
                &aid_f6,
                2,
                hex_encode_32([0xaa; 32]),
                coord_f6.parent_digest().to_hex(),
                1_150,
            )
            .is_err());
        assert!(ctrl_f6
            .record_committed(
                &aid_f6,
                1,
                "not-hex".to_string(),
                coord_f6.parent_digest().to_hex(),
                1_151,
            )
            .is_err());
        let _ = ctrl_f6
            .record_committed(
                &aid_f6,
                1,
                hex_encode_32([0xaa; 32]),
                coord_f6.parent_digest().to_hex(),
                1_155,
            )
            .unwrap();
    }

    let _ = fs::remove_dir_all(&base);
}

/// `[T1-C01]` End-to-End Conformance:
/// An authority-bound certified-DP lineage persists `DpAuthorityBindingModeV1::PrivateAuthorityBound`
/// in `CoordinatorResumeStateV2` across restarts and fails closed (`RoundError::DpAuthorityRequired`)
/// on legacy `finalize_round`, `begin_dp_poisson_round_os_rng_v1`, `finalize_sparse_round`, and
/// `restore_weights_only` — with zero spend debit, zero noise execution, and zero public state
/// mutation. Tampered resume bundles claiming `PrivateAuthorityBound` without `dp_profile` also fail.
#[test]
fn t_t1_c01_authority_bound_rejects_legacy_finalize_before_and_after_resume() {
    let base = unique_test_dir("t1_c01_authority_binding");
    let bdir = base.join("bundle");
    let adir = base.join("authority");
    let andir = base.join("anchor");
    let peers = make_cohort(4);
    let dp_profile = certified_dp_profile(20.0);
    let run_id = RunId::from_bytes([141u8; 16]);
    let creds = DpAuthorityCredentialsV1::from_master_seed([142u8; 32]).unwrap();
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 2_000,
    };

    // 1. Initialize coordinator explicitly bound to private DP authority.
    let mut sess = DataOpsSession::create(
        &bdir,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let run_dir = sess.sink().bundle().run_dir().to_path_buf();
    let mut model = LinearModel::new(2, 1).unwrap();
    model.load_parameters(&[1.0, -0.5, 0.25]).unwrap();
    let mut coord = SwarmRoundCoordinator::initialize_with_signer(
        run_id,
        make_dp_config(&peers, UpdateKindV1::GradientV1),
        model,
        &mut sess,
        1_000,
        None,
    )
    .unwrap();
    coord
        .configure_certified_dp_fedavg_bound_to_authority(
            &run_dir,
            dp_profile,
            1.0,
            &TrustPolicy::LegacyPermissive,
        )
        .unwrap();
    assert_eq!(
        coord.dp_authority_binding_mode(),
        DpAuthorityBindingModeV1::PrivateAuthorityBound
    );

    let store = FileDpAuthorityStoreV1::open_exclusive(&adir, &run_dir).unwrap();
    let anchor = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
    let mut ctrl = DpAttemptControllerV1::new(
        store,
        anchor,
        creds.clone(),
        CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
    );
    ctrl.configure_genesis(
        [143u8; 32],
        run_id,
        dp_profile,
        1.0,
        DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
        &coord.parent_digest().to_hex(),
        None,
        1_000,
    )
    .unwrap();

    // 2. BEFORE Round 1: legacy finalize_round, begin_dp_poisson_round_os_rng_v1,
    //    begin_dp_poisson_round_with_cutoff_os_rng_v1, submit_verified_delivery,
    //    finalize_sparse_round, step_fedasync_verified_delivery, and
    //    aggregate_lora_cohort_verified_round MUST all fail closed with `RoundError::DpAuthorityRequired`.
    let mut opt = CountingOptimizer::new(0.1);
    assert!(matches!(
        coord.finalize_round(&[], Some(&mut opt), Some(&NoopFitness), &mut sess, 1_010),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord.begin_dp_poisson_round_os_rng_v1(),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord.begin_dp_poisson_round_with_cutoff_os_rng_v1(cutoff),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord.submit_verified_delivery(&[], DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 100),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord.finalize_sparse_round(&[], Some(&mut opt), Some(&NoopFitness), &mut sess, 1_015),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord.step_fedasync_verified_delivery(
            &[],
            DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
            100,
            1.0,
            &mut sess,
            1_016,
        ),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord.aggregate_lora_cohort_verified_round(
            &[],
            LoraAggregationModeV1::FloraStackingV1 {
                max_stacked_rank: DEFAULT_MAX_FLORA_STACKED_RANK,
            },
            &swarm_torch_core::aggregation::FedAvg,
            None,
            1.0,
            &mut sess,
            1_017,
        ),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert_eq!(opt.step_count, 0);
    assert_eq!(coord.current_round(), 1);
    assert_eq!(ctrl.tip().unwrap().spend_sequence, 0);
    assert_eq!(
        read_validated_dp_ledger_v2(&run_dir)
            .unwrap()
            .entries_v2
            .len(),
        0
    );

    // 3. Execute an authentic authority-backed Round 1.
    let aid = coord
        .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
        .unwrap();
    let s0 = onboard_peer_v2(&mut coord, &peers[0], 1, 10, 100);
    let d0 = build_signed_dense_delivery(
        &coord,
        &peers[0],
        s0,
        1,
        1,
        1,
        coord.parent_digest(),
        PayloadKindV1::GradientV1,
        &[0.1, 0.2, 0.3],
        101,
    );
    let _ = coord
        .submit_verified_delivery_with_authority(
            &mut ctrl,
            &aid,
            &d0,
            DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
            101,
            1_120,
        )
        .unwrap();
    let _ = coord
        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl,
            &aid,
            clock_at_cutoff(cutoff),
            Some(&mut opt),
            Some(&NoopFitness),
            &mut sess,
            1_200,
        )
        .unwrap();
    assert_eq!(coord.current_round(), 2);
    assert_eq!(opt.step_count, 1);
    assert_eq!(ctrl.tip().unwrap().spend_sequence, 1);
    let head_after_r1 = read_committed_head_v1(&run_dir).unwrap();
    assert_eq!(head_after_r1.round_id, 1);

    // Drop live handles to simulate process restart.
    drop(ctrl);
    drop(coord);
    drop(sess);

    // 4. Resume exact training state -> `PrivateAuthorityBound` MUST persist across restart!
    let mut sess_r = DataOpsSession::open(
        &run_dir,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let mut opt_r = CountingOptimizer::new(0.1);
    let mut coord_r = SwarmRoundCoordinator::resume_exact_training_state(
        make_dp_config(&peers, UpdateKindV1::GradientV1),
        LinearModel::new(2, 1).unwrap(),
        Some(&mut opt_r),
        &sess_r,
        &TrustPolicy::LegacyPermissive,
    )
    .unwrap();
    assert_eq!(
        coord_r.dp_authority_binding_mode(),
        DpAuthorityBindingModeV1::PrivateAuthorityBound
    );

    // Post-resume legacy calls MUST fail closed with ZERO ledger, head, or optimizer mutation!
    assert!(matches!(
        coord_r.finalize_round(
            &[],
            Some(&mut opt_r),
            Some(&NoopFitness),
            &mut sess_r,
            1_300
        ),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord_r.begin_dp_poisson_round_os_rng_v1(),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord_r.begin_dp_poisson_round_with_cutoff_os_rng_v1(cutoff),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord_r.submit_verified_delivery(&[], DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 200),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord_r.finalize_sparse_round(
            &[],
            Some(&mut opt_r),
            Some(&NoopFitness),
            &mut sess_r,
            1_305,
        ),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord_r.step_fedasync_verified_delivery(
            &[],
            DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
            200,
            1.0,
            &mut sess_r,
            1_306,
        ),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert!(matches!(
        coord_r.aggregate_lora_cohort_verified_round(
            &[],
            LoraAggregationModeV1::FloraStackingV1 {
                max_stacked_rank: DEFAULT_MAX_FLORA_STACKED_RANK,
            },
            &swarm_torch_core::aggregation::FedAvg,
            None,
            1.0,
            &mut sess_r,
            1_307,
        ),
        Err(RoundError::DpAuthorityRequired)
    ));
    assert_eq!(opt_r.step_count, 0);
    assert_eq!(coord_r.current_round(), 2);
    assert_eq!(
        read_validated_dp_ledger_v2(&run_dir)
            .unwrap()
            .entries_v2
            .len(),
        1
    );
    assert_eq!(
        read_committed_head_v1(&run_dir).unwrap().manifest_sha256,
        head_after_r1.manifest_sha256
    );

    // Weights-only restore (both default & with_signer) MUST reject a `PrivateAuthorityBound` bundle.
    assert!(SwarmRoundCoordinator::restore_weights_only(
        make_dp_config(&peers, UpdateKindV1::GradientV1),
        LinearModel::new(2, 1).unwrap(),
        &sess_r,
        &TrustPolicy::LegacyPermissive,
    )
    .is_err());
    let dummy_signer = KeyPair::from_seed([149u8; 32]).unwrap();
    assert!(SwarmRoundCoordinator::restore_weights_only_with_signer(
        make_dp_config(&peers, UpdateKindV1::GradientV1),
        LinearModel::new(2, 1).unwrap(),
        &sess_r,
        &TrustPolicy::LegacyPermissive,
        Some(dummy_signer),
    )
    .is_err());

    // Verify spend anchor remained at exact spend_sequence == 1 after all rejected legacy attempts.
    let anchor_check = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
    let domain_hex = hex_encode_32([143u8; 32]);
    let snap = anchor_check
        .load_anchor(&domain_hex, creds.public_key_bytes())
        .unwrap()
        .unwrap();
    assert_eq!(snap.spend_sequence, 1);

    // 5. `[B-2]` REAL on-disk tampered bundle tests exercising `resume_exact_training_state` AND
    //    `resume_exact_training_state_with_dp_profile`:
    //    (a) `PrivateAuthorityBound` + `dp_profile = None` + `round_id = 0` + no ledger,
    //    (b) `PrivateAuthorityBound` + `dp_profile = Some(...)` + `round_id = 1` + `dp/ledger.ndjson` stripped!
    drop(coord_r);
    drop(sess_r);

    let tamper_bundle = |dst: &Path, strip_profile_and_zero_round: bool| {
        copy_dir_recursive(&run_dir, dst);
        let head_path = dst.join("checkpoints/committed_head.json");
        let manifest_path = dst.join("manifest.json");
        let mut head: CommittedHeadV1 =
            serde_json::from_str(&fs::read_to_string(&head_path).unwrap()).unwrap();
        let mut manifest: ManifestV1 =
            serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
        let old_hex = head
            .resume_state_cas_uri
            .strip_prefix("cas://sha256/")
            .unwrap()
            .to_string();
        let old_rel = format!("blobs/sha256/{old_hex}");
        let mut resume_v2: CoordinatorResumeStateV2 =
            serde_json::from_slice(&fs::read(dst.join(&old_rel)).unwrap()).unwrap();
        assert_eq!(
            resume_v2.dp_authority_binding_mode,
            DpAuthorityBindingModeV1::PrivateAuthorityBound
        );

        // Strip `dp/ledger.ndjson` from manifest and disk in both tampering scenarios.
        let _ = fs::remove_file(dst.join(DP_LEDGER_REL_PATH));
        manifest.entries.retain(|e| e.path != DP_LEDGER_REL_PATH);

        if strip_profile_and_zero_round {
            resume_v2.dp_profile = None;
            resume_v2.dp_certified_subsampling_q = None;
            resume_v2.round_id = 0;
            resume_v2.next_round_id = 1;
            head.round_id = 0;
        }

        let new_resume_bytes = serde_json::to_vec_pretty(&resume_v2).unwrap();
        let new_hex = hex_encode_32(sha256_bytes(&new_resume_bytes));
        let new_rel = format!("blobs/sha256/{new_hex}");
        fs::write(dst.join(&new_rel), &new_resume_bytes).unwrap();
        manifest.entries.retain(|e| e.path != old_rel);
        manifest.entries.push(ManifestEntryV1 {
            path: new_rel,
            sha256: new_hex.clone(),
            bytes: new_resume_bytes.len() as u64,
            required: true,
        });
        manifest.entries.sort_by(|a, b| a.path.cmp(&b.path));
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).unwrap();
        let manifest_sha = hex_encode_32(sha256_bytes(&manifest_bytes));
        fs::write(&manifest_path, &manifest_bytes).unwrap();
        let archived_manifest = dst.join(format!(
            "checkpoints/manifests/gen_{:020}.manifest.json",
            head.generation
        ));
        fs::write(&archived_manifest, &manifest_bytes).unwrap();
        head.manifest_sha256 = manifest_sha;
        head.resume_state_cas_uri = format!("cas://sha256/{new_hex}");
        fs::write(&head_path, serde_json::to_vec_pretty(&head).unwrap()).unwrap();
    };

    // Tampered Case (a): PrivateAuthorityBound + dp_profile=None + round_id=0 -> MUST fail closed
    // even when caller passes `expected_dp_profile = Some((dp_profile, Some(1.0)))`!
    let tampered_a = base.join("tampered_no_profile");
    tamper_bundle(&tampered_a, true);
    let sess_ta = DataOpsSession::open(
        &tampered_a,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let mut opt_ta = CountingOptimizer::new(0.1);
    assert!(matches!(
        SwarmRoundCoordinator::resume_exact_training_state(
            make_dp_config(&peers, UpdateKindV1::GradientV1),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_ta),
            &sess_ta,
            &TrustPolicy::LegacyPermissive,
        ),
        Err(RoundError::ResumeStateMismatch(_))
    ));
    assert!(matches!(
        SwarmRoundCoordinator::resume_exact_training_state_with_dp_profile(
            make_dp_config(&peers, UpdateKindV1::GradientV1),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_ta),
            &sess_ta,
            &TrustPolicy::LegacyPermissive,
            Some((dp_profile, Some(1.0))),
        ),
        Err(RoundError::ResumeStateMismatch(_))
    ));
    drop(sess_ta);

    // Tampered Case (b): PrivateAuthorityBound + dp_profile=Some + dp/ledger.ndjson stripped ->
    // MUST fail closed instead of silently zeroing DP spend!
    let tampered_b = base.join("tampered_missing_ledger");
    tamper_bundle(&tampered_b, false);
    let sess_tb = DataOpsSession::open(
        &tampered_b,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let mut opt_tb = CountingOptimizer::new(0.1);
    assert!(matches!(
        SwarmRoundCoordinator::resume_exact_training_state(
            make_dp_config(&peers, UpdateKindV1::GradientV1),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_tb),
            &sess_tb,
            &TrustPolicy::LegacyPermissive,
        ),
        Err(RoundError::ResumeStateMismatch(_))
    ));
    drop(sess_tb);

    // 6. `[M-2]` `bind_certified_dp_authority` MUST reject mid-round binding when a standalone
    //    sampled cohort is already active, and succeed cleanly before round sampling begins!
    let (_sess_m2, mut coord_m2, _rdir_m2) = init_certified_bundle_and_coord(
        &base.join("mid_round_bind"),
        RunId::from_bytes([148u8; 16]),
        &peers,
        dp_profile,
        0.5,
        UpdateKindV1::GradientV1,
        None,
    );
    let _ = coord_m2.begin_dp_poisson_round_os_rng_v1().unwrap();
    assert!(matches!(
        coord_m2.bind_certified_dp_authority(),
        Err(RoundError::DpAuthority(_))
    ));
    let _ = fs::remove_dir_all(&base);
}

/// `[T1-C02]` End-to-End Conformance:
/// Enforces authority-authorized minimum round cutoff policy in `begin_attempt` and internal
/// cutoff + clock-epoch validation inside `claim_evaluation_debit` and
/// `finalize_dp_round_with_authority` — both live and after crash/restart before cutoff.
#[test]
fn t_t1_c02_internal_cutoff_and_authorized_min_policy_enforced() {
    let base = unique_test_dir("t1_c02_internal_cutoff");
    let bdir = base.join("bundle");
    let adir = base.join("authority");
    let andir = base.join("anchor");
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(20.0);
    let run_id = RunId::from_bytes([151u8; 16]);
    let creds = DpAuthorityCredentialsV1::from_master_seed([152u8; 32]).unwrap();

    let (mut sess, mut coord, run_dir) = init_certified_bundle_and_coord(
        &bdir,
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let store = FileDpAuthorityStoreV1::open_exclusive(&adir, &run_dir).unwrap();
    let anchor = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
    let mut ctrl = DpAttemptControllerV1::new(
        store,
        anchor,
        creds.clone(),
        CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
    );
    ctrl.configure_genesis(
        [153u8; 32],
        run_id,
        dp_profile,
        1.0,
        DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
        &coord.parent_digest().to_hex(),
        None,
        1_000,
    )
    .unwrap();

    // Freeze authority-owned minimum cutoff policy for Round 1 (`clock_epoch_id = 7, min = 5_000`).
    ctrl.authorize_round_cutoff_policy(
        1,
        DpAuthorizedCutoffPolicyV1 {
            clock_epoch_id: 7,
            min_deadline_unix_secs: 5_000,
        },
    )
    .unwrap();

    // 1. Forged earlier cutoff (4_999 < 5_000) MUST be rejected with zero spend/reservation!
    let forged_early = DpCollectionCutoffV1 {
        clock_epoch_id: 7,
        deadline_unix_secs: 4_999,
    };
    let err_early = coord
        .begin_dp_attempt_with_authority(&mut ctrl, forged_early, None, &sess, 1_050)
        .unwrap_err();
    assert!(matches!(
        err_early,
        RoundError::DpCollectionCutoffBeforeAuthorizedMinimum {
            clock_epoch_id: 7,
            min_deadline_unix_secs: 5_000,
            requested_deadline_unix_secs: 4_999,
        }
    ));
    assert_eq!(ctrl.tip().unwrap().spend_sequence, 0);

    // 2. Wrong clock epoch (8 != 7) MUST be rejected with zero spend/reservation!
    let wrong_epoch = DpCollectionCutoffV1 {
        clock_epoch_id: 8,
        deadline_unix_secs: 5_200,
    };
    let err_epoch = coord
        .begin_dp_attempt_with_authority(&mut ctrl, wrong_epoch, None, &sess, 1_060)
        .unwrap_err();
    assert!(matches!(
        err_epoch,
        RoundError::DpCollectionClockEpochMismatch {
            expected: 7,
            got: 8,
        }
    ));
    assert_eq!(ctrl.tip().unwrap().spend_sequence, 0);

    // 3. Lengthened valid cutoff (5_200 >= 5_000, epoch 7) succeeds!
    let valid_cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 7,
        deadline_unix_secs: 5_200,
    };
    let aid = coord
        .begin_dp_attempt_with_authority(&mut ctrl, valid_cutoff, None, &sess, 1_100)
        .unwrap();

    // 4. Premature finalize (now = 5_199 < 5_200) and mismatched clock epoch (epoch 99) MUST BOTH
    //    fail closed inside `finalize_dp_round_with_authority` AND `claim_evaluation_debit` with
    //    zero spend debit, zero noise execution, and unchanged ledger / committed_head!
    let mut opt = CountingOptimizer::new(0.1);
    let premature_clock = DpCollectionClockReadingV1 {
        clock_epoch_id: 7,
        now_unix_secs: 5_199,
    };
    let wrong_clock = DpCollectionClockReadingV1 {
        clock_epoch_id: 99,
        now_unix_secs: 6_000,
    };
    assert!(matches!(
        coord.finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl,
            &aid,
            premature_clock,
            Some(&mut opt),
            Some(&NoopFitness),
            &mut sess,
            1_150,
        ),
        Err(RoundError::DpCollectionCutoffNotReached {
            clock_epoch_id: 7,
            now_unix_secs: 5_199,
            deadline_unix_secs: 5_200,
        })
    ));
    assert!(matches!(
        coord.finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl,
            &aid,
            wrong_clock,
            Some(&mut opt),
            Some(&NoopFitness),
            &mut sess,
            1_155,
        ),
        Err(RoundError::DpCollectionClockEpochMismatch {
            expected: 7,
            got: 99,
        })
    ));
    assert!(matches!(
        ctrl.claim_evaluation_debit(&aid, premature_clock, Some(&run_dir), 1_160),
        Err(DpAuthorityError::CollectionCutoffNotReached {
            clock_epoch_id: 7,
            now_unix_secs: 5_199,
            deadline_unix_secs: 5_200,
        })
    ));
    assert_eq!(ctrl.tip().unwrap().spend_sequence, 0);
    assert_eq!(ctrl.tip().unwrap().state, DpAttemptStateV1::AttemptSampled);
    assert_eq!(opt.step_count, 0);
    assert_eq!(
        read_validated_dp_ledger_v2(&run_dir)
            .unwrap()
            .entries_v2
            .len(),
        0
    );

    // 5. Simulate restart BEFORE cutoff -> recovery resumes collection; premature finalize MUST
    //    STILL fail closed, and finalize at exact cutoff (`now = 5_200`) MUST succeed with 1 debit!
    drop(ctrl);
    drop(coord);
    drop(sess);

    let mut sess_r = DataOpsSession::open(
        &run_dir,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let mut opt_r = CountingOptimizer::new(0.1);
    let mut coord_r = SwarmRoundCoordinator::resume_exact_training_state(
        make_dp_config(&peers, UpdateKindV1::GradientV1),
        LinearModel::new(2, 1).unwrap(),
        Some(&mut opt_r),
        &sess_r,
        &TrustPolicy::LegacyPermissive,
    )
    .unwrap();
    let store_r = FileDpAuthorityStoreV1::open_exclusive(&adir, &run_dir).unwrap();
    let anchor_r = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
    let mut ctrl_r = DpAttemptControllerV1::new(
        store_r,
        anchor_r,
        creds,
        CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
    );
    let DpRecoveryOutcomeV1::ResumeCollection(resumed) = ctrl_r
        .recover_and_reconcile_with_sink(
            &peer_ids,
            Some(sess_r.sink()),
            &TrustPolicy::LegacyPermissive,
            1_200,
        )
        .unwrap()
    else {
        panic!("expected ResumeCollection before cutoff");
    };
    coord_r
        .configure_certified_dp_fedavg_bound_to_authority(
            &run_dir,
            dp_profile,
            1.0,
            &TrustPolicy::LegacyPermissive,
        )
        .unwrap();
    coord_r.restore_resumed_dp_attempt(&resumed).unwrap();

    // Still premature after restart -> fail closed!
    assert!(matches!(
        coord_r.finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl_r,
            &aid,
            premature_clock,
            Some(&mut opt_r),
            Some(&NoopFitness),
            &mut sess_r,
            1_210,
        ),
        Err(RoundError::DpCollectionCutoffNotReached {
            clock_epoch_id: 7,
            now_unix_secs: 5_199,
            deadline_unix_secs: 5_200,
        })
    ));
    assert_eq!(ctrl_r.tip().unwrap().spend_sequence, 0);

    // Exact cutoff reached (`now = 5_200`) -> succeeds cleanly with exactly 1 debit!
    let _ = coord_r
        .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
            &mut ctrl_r,
            &aid,
            clock_at_cutoff(valid_cutoff),
            Some(&mut opt_r),
            Some(&NoopFitness),
            &mut sess_r,
            1_220,
        )
        .unwrap();
    assert_eq!(ctrl_r.tip().unwrap().spend_sequence, 1);
    assert_eq!(ctrl_r.tip().unwrap().state, DpAttemptStateV1::Committed);
    assert_eq!(opt_r.step_count, 1);
    assert_eq!(read_committed_head_v1(&run_dir).unwrap().round_id, 1);
    assert_eq!(
        read_validated_dp_ledger_v2(&run_dir)
            .unwrap()
            .entries_v2
            .len(),
        1
    );
    drop(ctrl_r);
    drop(coord_r);
    drop(sess_r);

    // 6. `[B-3]` Restart after `DebitDurable` crash (`SpentAbandoned` -> `AbandonedNeedsFreshAttempt`):
    //    `recover_and_reconcile` MUST rehydrate frozen `authorized_round_cutoff_policies` from the
    //    verified signed journal so a restarted controller retrying Round 1 WITHOUT re-calling
    //    `authorize_round_cutoff_policy` STILL rejects a shortened cutoff or mismatched epoch!
    {
        let bdir_b3 = base.join("b3_bundle");
        let adir_b3 = base.join("b3_authority");
        let andir_b3 = base.join("b3_anchor");
        let run_b3 = RunId::from_bytes([154u8; 16]);
        let creds_b3 = DpAuthorityCredentialsV1::from_master_seed([155u8; 32]).unwrap();
        let (mut sess_b3, mut coord_b3, rdir_b3) = init_certified_bundle_and_coord(
            &bdir_b3,
            run_b3,
            &peers,
            dp_profile,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let store_b3 = FileDpAuthorityStoreV1::open_exclusive(&adir_b3, &rdir_b3).unwrap();
        let anchor_b3 =
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_b3, &rdir_b3, &adir_b3).unwrap();
        let mut ctrl_b3 = DpAttemptControllerV1::new(
            store_b3,
            anchor_b3,
            creds_b3.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl_b3
            .configure_genesis(
                [156u8; 32],
                run_b3,
                dp_profile,
                1.0,
                DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
                &coord_b3.parent_digest().to_hex(),
                None,
                1_000,
            )
            .unwrap();
        ctrl_b3
            .authorize_round_cutoff_policy(
                1,
                DpAuthorizedCutoffPolicyV1 {
                    clock_epoch_id: 7,
                    min_deadline_unix_secs: 5_000,
                },
            )
            .unwrap();
        let aid_b3 = coord_b3
            .begin_dp_attempt_with_authority(&mut ctrl_b3, valid_cutoff, None, &sess_b3, 1_100)
            .unwrap();
        ctrl_b3.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized));
        let mut opt_b3 = CountingOptimizer::new(0.1);
        assert!(coord_b3
            .finalize_dp_round_with_authority::<_, NoopFitness, _, _>(
                &mut ctrl_b3,
                &aid_b3,
                clock_at_cutoff(valid_cutoff),
                Some(&mut opt_b3),
                Some(&NoopFitness),
                &mut sess_b3,
                1_150,
            )
            .is_err());
        drop(ctrl_b3);
        drop(coord_b3);
        drop(sess_b3);

        // Restart cleanly WITHOUT calling `authorize_round_cutoff_policy`:
        let sess_b3_r = DataOpsSession::open(
            &rdir_b3,
            ArtifactWriteProfile::default(),
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let mut opt_b3_r = CountingOptimizer::new(0.1);
        let mut coord_b3_r = SwarmRoundCoordinator::resume_exact_training_state(
            make_dp_config(&peers, UpdateKindV1::GradientV1),
            LinearModel::new(2, 1).unwrap(),
            Some(&mut opt_b3_r),
            &sess_b3_r,
            &TrustPolicy::LegacyPermissive,
        )
        .unwrap();
        coord_b3_r
            .configure_certified_dp_fedavg_bound_to_authority(
                &rdir_b3,
                dp_profile,
                1.0,
                &TrustPolicy::LegacyPermissive,
            )
            .unwrap();
        let store_b3_r = FileDpAuthorityStoreV1::open_exclusive(&adir_b3, &rdir_b3).unwrap();
        let anchor_b3_r =
            FileDpSpendAnchorStoreV1::open_disjoint(&andir_b3, &rdir_b3, &adir_b3).unwrap();
        let mut ctrl_b3_r = DpAttemptControllerV1::new(
            store_b3_r,
            anchor_b3_r,
            creds_b3,
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let outcome = ctrl_b3_r
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(sess_b3_r.sink()),
                &TrustPolicy::LegacyPermissive,
                1_200,
            )
            .unwrap();
        assert!(matches!(
            outcome,
            DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(_)
        ));
        // Forged shortened cutoff (100 < 5_000) MUST STILL fail closed on retried Round 1!
        assert!(matches!(
            coord_b3_r.begin_dp_attempt_with_authority(
                &mut ctrl_b3_r,
                DpCollectionCutoffV1 {
                    clock_epoch_id: 7,
                    deadline_unix_secs: 100,
                },
                None,
                &sess_b3_r,
                1_210,
            ),
            Err(RoundError::DpCollectionCutoffBeforeAuthorizedMinimum {
                clock_epoch_id: 7,
                min_deadline_unix_secs: 5_000,
                requested_deadline_unix_secs: 100,
            })
        ));
        // Trying to weaken the frozen policy via `authorize_round_cutoff_policy` MUST also fail!
        assert!(ctrl_b3_r
            .authorize_round_cutoff_policy(
                1,
                DpAuthorizedCutoffPolicyV1 {
                    clock_epoch_id: 7,
                    min_deadline_unix_secs: 100,
                },
            )
            .is_err());
        // Valid cutoff `>= 5_000` succeeds cleanly!
        let _ = coord_b3_r
            .begin_dp_attempt_with_authority(&mut ctrl_b3_r, valid_cutoff, None, &sess_b3_r, 1_220)
            .unwrap();
    }

    // 7. `[H-2]` Standalone `begin_dp_poisson_round_with_cutoff_os_rng_v1` + premature
    //    `finalize_round` MUST enforce cutoff unconditionally under BOTH `q = 1.0` AND `q = 0.5`!
    for (idx, q_val) in [1.0f64, 0.5f64].into_iter().enumerate() {
        let (mut sess_s, mut coord_s, rdir_s) = init_certified_bundle_and_coord(
            &base.join(format!("standalone_cutoff_q_{idx}")),
            RunId::from_bytes([157 + idx as u8; 16]),
            &peers,
            dp_profile,
            q_val,
            UpdateKindV1::GradientV1,
            None,
        );
        let standalone_cutoff = DpCollectionCutoffV1 {
            clock_epoch_id: 1,
            deadline_unix_secs: 5_000,
        };
        let _ = coord_s
            .begin_dp_poisson_round_with_cutoff_os_rng_v1(standalone_cutoff)
            .unwrap();
        let mut opt_s = CountingOptimizer::new(0.1);
        // Premature timestamp (4_999 s < 5_000 s) MUST fail closed with zero DP ledger debit!
        assert!(matches!(
            coord_s.finalize_round(
                &[],
                Some(&mut opt_s),
                Some(&NoopFitness),
                &mut sess_s,
                4_999 * 1_000_000_000,
            ),
            Err(RoundError::DpCollectionCutoffNotReached {
                clock_epoch_id: 1,
                now_unix_secs: 4_999,
                deadline_unix_secs: 5_000,
            })
        ));
        assert_eq!(
            read_validated_dp_ledger_v2(&rdir_s)
                .unwrap()
                .entries_v2
                .len(),
            0
        );
        // At cutoff (`5_000 s`) -> succeeds cleanly!
        let _ = coord_s
            .finalize_round(
                &[],
                Some(&mut opt_s),
                Some(&NoopFitness),
                &mut sess_s,
                5_000 * 1_000_000_000,
            )
            .unwrap();
        assert_eq!(
            read_validated_dp_ledger_v2(&rdir_s)
                .unwrap()
                .entries_v2
                .len(),
            1
        );
    }

    let _ = fs::remove_dir_all(&base);
}

/// `[CT-EQ-01]` & `[AF-1]` Integration Regression:
/// Verifies `SparseBeaconRevealV1::verify` (backed by `subtle::ConstantTimeEq`) accepts exact
/// hash-lock matches and rejects 1-bit mismatches, AND verifies live authority-backed rounds write
/// `STDPENC2` envelopes exclusively to disk (never `STDPENC1`).
#[test]
fn t_ct_eq_01_sparse_beacon_hashlock_and_authority_stdpenc2_on_disk() {
    let swarm_id = [0x12u8; 16];
    let run_id = RunId::from_bytes([0x34u8; 16]);
    let round_id = 3u64;
    let beacon_r = [0x56u8; 32];
    let context_digest = [0x78u8; 32];
    let commitments_root = [0x9au8; 32];

    let commitment_digest =
        SparseBeaconPolicyV1::precommit_digest(&swarm_id, run_id, round_id, &beacon_r);
    let policy = SparseBeaconPolicyV1::PrecommittedHashLock { commitment_digest };
    let valid_reveal = SparseBeaconRevealV1 {
        beacon_r,
        signature: None,
    };
    valid_reveal
        .verify(
            &policy,
            &swarm_id,
            run_id,
            round_id,
            &context_digest,
            &commitments_root,
        )
        .expect("exact precommitted hashlock must verify");

    let mut bad_beacon = beacon_r;
    bad_beacon[31] ^= 0x01;
    let invalid_reveal = SparseBeaconRevealV1 {
        beacon_r: bad_beacon,
        signature: None,
    };
    assert!(invalid_reveal
        .verify(
            &policy,
            &swarm_id,
            run_id,
            round_id,
            &context_digest,
            &commitments_root,
        )
        .is_err());

    // Verify live authority-backed round writes `STDPENC2` on disk.
    let base = unique_test_dir("af1_live_stdpenc2");
    let bdir = base.join("bundle");
    let adir = base.join("authority");
    let andir = base.join("anchor");
    let peers = make_cohort(4);
    let dp_profile = certified_dp_profile(20.0);
    let creds = DpAuthorityCredentialsV1::from_master_seed([161u8; 32]).unwrap();
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 2_000,
    };
    let (sess, mut coord, run_dir) = init_certified_bundle_and_coord(
        &bdir,
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let store = FileDpAuthorityStoreV1::open_exclusive(&adir, &run_dir).unwrap();
    let anchor = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
    let mut ctrl = DpAttemptControllerV1::new(
        store,
        anchor,
        creds,
        CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
    );
    assert_eq!(
        &ctrl.cipher_capabilities().write_format_magic,
        PRIVATE_BLOB_MAGIC_V2
    );
    ctrl.configure_genesis(
        [162u8; 32],
        run_id,
        dp_profile,
        1.0,
        DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
        &coord.parent_digest().to_hex(),
        None,
        1_000,
    )
    .unwrap();
    let aid = coord
        .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
        .unwrap();
    let s0 = onboard_peer_v2(&mut coord, &peers[0], 1, 20, 100);
    let d0 = build_signed_dense_delivery(
        &coord,
        &peers[0],
        s0,
        1,
        1,
        1,
        coord.parent_digest(),
        PayloadKindV1::GradientV1,
        &[0.1, -0.2, 0.3],
        101,
    );
    let _ = coord
        .submit_verified_delivery_with_authority(
            &mut ctrl,
            &aid,
            &d0,
            DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
            101,
            1_110,
        )
        .unwrap();

    // Every on-disk encrypted blob file under `<authority_dir>/blobs` MUST carry `STDPENC2` magic!
    let mut blob_count = 0usize;
    for entry in fs::read_dir(adir.join("blobs")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("enc") {
            let bytes = fs::read(&path).unwrap();
            assert_eq!(
                &bytes[..8],
                PRIVATE_BLOB_MAGIC_V2,
                "live authority blob {} must use STDPENC2",
                path.display()
            );
            blob_count += 1;
        }
    }
    assert!(blob_count >= 2, "expected cohort + update STDPENC2 blobs");
    let _ = fs::remove_dir_all(&base);
}

/// `[M-1]`, `[M-2]`, & `[L-3]` Round 2 Adversarial Regressions:
/// - `[M-1]` Direct 3-stage `commit_prepared_submission` fails closed with `DpAuthorityRequired`
///   BEFORE mutating `self.replay`, so retrying the exact signed wire frame via
///   `submit_verified_delivery_with_authority` succeeds cleanly;
/// - `[M-2]` Mid-round `configure_certified_dp_fedavg_bound_to_authority` fails closed BEFORE
///   mutating `dp_accountant` or binding mode when a non-authority cohort is already active;
/// - `[L-3]` `DpAttemptControllerV1::begin_attempt` fails closed when `round_id == 0`.
#[test]
fn t_17b3b_round2_commit_prepared_mid_round_bind_and_round_zero_begin_attempt() {
    let base = unique_test_dir("r2_m1_m2_l3");
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(20.0);
    let creds = DpAuthorityCredentialsV1::from_master_seed([165u8; 32]).unwrap();
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 2_000,
    };

    // 1. `[M-1]` + `[L-3]` on a `PrivateAuthorityBound` coordinator:
    {
        let run_id = RunId::from_bytes([166u8; 16]);
        let bdir = base.join("m1_bundle");
        let adir = base.join("m1_auth");
        let andir = base.join("m1_anchor");
        let (sess, mut coord, run_dir) = init_certified_bundle_and_coord(
            &bdir,
            run_id,
            &peers,
            dp_profile,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        coord.bind_certified_dp_authority().unwrap();
        let store = FileDpAuthorityStoreV1::open_exclusive(&adir, &run_dir).unwrap();
        let anchor = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds,
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            [167u8; 32],
            run_id,
            dp_profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();

        // `[L-3]` `begin_attempt(0, ...)` MUST fail closed with `InvalidStateTransition`!
        let r0_err = ctrl
            .begin_attempt(
                0,
                &peer_ids,
                &coord.parent_digest().to_hex(),
                None,
                cutoff,
                Some(&run_dir),
                1_050,
            )
            .unwrap_err();
        assert!(
            matches!(
                r0_err,
                DpAuthorityError::InvalidStateTransition { ref actual, .. } if actual == "0"
            ),
            "expected round_id == 0 rejection, got {r0_err:?}"
        );

        let attempt_id = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &sess, 1_100)
            .unwrap();
        let sid0 = onboard_peer_v2(&mut coord, &peers[0], 1, 21, 100);
        let d0 = build_signed_dense_delivery(
            &coord,
            &peers[0],
            sid0,
            1,
            1,
            1,
            coord.parent_digest(),
            PayloadKindV1::GradientV1,
            &[0.1, -0.2, 0.3],
            101,
        );

        // Run Stage A -> Stage B -> Stage C directly on `commit_prepared_submission`:
        let prepared = coord
            .prepare_verified_delivery(&d0, DEFAULT_MAX_GOSSIP_DELIVERY_BYTES, 101)
            .unwrap();
        let validated = coord
            .expected_round_context()
            .validate_sync_submission(prepared)
            .unwrap();
        assert!(matches!(
            coord.commit_prepared_submission(validated),
            Err(RoundError::DpAuthorityRequired)
        ));
        assert_eq!(coord.admitted_count(), 0);

        // Retrying the exact same signed wire frame (same sequence=1) via the authority-backed
        // entrypoint MUST succeed, proving `commit_prepared_submission` did NOT burn `self.replay`!
        let decision = coord
            .submit_verified_delivery_with_authority(
                &mut ctrl,
                &attempt_id,
                &d0,
                DEFAULT_MAX_GOSSIP_DELIVERY_BYTES,
                101,
                1_110,
            )
            .expect("retry after rejected commit_prepared_submission must succeed cleanly");
        assert!(matches!(decision, SubmissionDecision::Admitted { .. }));
        assert_eq!(coord.admitted_count(), 1);
    }

    // 2. `[M-2]` Mid-round `configure_certified_dp_fedavg_bound_to_authority` MUST fail closed
    //    BEFORE mutating `dp_accountant` or binding mode when a standalone cohort is active!
    {
        let run_id = RunId::from_bytes([168u8; 16]);
        let bdir = base.join("m2_bundle");
        let (_sess, mut coord, run_dir) = init_certified_bundle_and_coord(
            &bdir,
            run_id,
            &peers,
            dp_profile,
            1.0,
            UpdateKindV1::GradientV1,
            None,
        );
        let _ = coord.begin_dp_poisson_round_os_rng_v1().unwrap();
        let gen_before = coord.coordinator_generation();
        let alt_profile = certified_dp_profile(50.0);

        for attempt_profile in [dp_profile, alt_profile] {
            let err = coord
                .configure_certified_dp_fedavg_bound_to_authority(
                    &run_dir,
                    attempt_profile,
                    1.0,
                    &TrustPolicy::LegacyPermissive,
                )
                .unwrap_err();
            assert!(
                matches!(err, RoundError::DpAuthority(_)),
                "expected mid-round bind rejection, got {err:?}"
            );
            assert_eq!(
                coord.dp_authority_binding_mode(),
                DpAuthorityBindingModeV1::StandaloneLegacy
            );
            assert_eq!(coord.coordinator_generation(), gen_before);
            assert_eq!(
                coord.dp_accountant().map(|a| a.profile()),
                Some(&dp_profile)
            );
        }
    }

    let _ = fs::remove_dir_all(&base);
}

/// Golden pre-migration artifact & DP authority recovery compatibility test (`ADR-0026`):
/// Verifies under `ed25519-dalek 3.0.0` + `curve25519-dalek 5.1.0` that:
/// 1. A `ManifestSignatureV1` captured from commit `29f4b7ef` (`ed25519-dalek 2.1.1`) passes
///    strict verification and rejects 1-bit tampering; and
/// 2. Persisted signed DP authority artifacts captured from `29f4b7ef` (`journal.ndjson`,
///    independent `*.anchor.json`, and `STDPENC2` encrypted sampling blob) recover cleanly
///    preserving the pre-existing `attempt_id` and charged spend floor, and fail closed if
///    a single byte of a persisted Ed25519 signature is tampered.
#[test]
fn dalek3_verifies_29f4b7ef_manifest_signature_and_persisted_dp_authority_recovery() {
    use swarm_torch::artifacts::{
        compute_manifest_entries_hash_v1, verify_manifest_signature_v1, ManifestSignatureV1,
    };

    // 1. Pre-migration ManifestSignatureV1 captured at 29f4b7ef (ed25519-dalek 2.1.1)
    let kp = KeyPair::from_seed([0xA5u8; 32]).unwrap();
    let run_id = RunId::from_bytes([0x22u8; 16]);
    let manifest_pk_hex = "29e5833a915a6429a4e3a7948475c338ef436eb82be89c92f059704403db9d55";
    let golden_manifest_sig_hex = "273fdfa3e04ffd4634fac565d3e45b7e2993f38ea7b05afe6b05134d1d881e4e25b093b1aad559126371f613716eac30b578e416de8f85ee0855e874ef976d0f";
    let expected_entries_hash_hex =
        "36200c73cc95b6168d57507df7f10913cb51c57ba35410f9032a080e028a0614";
    let payload_sha: String = sha256_bytes(b"{\"run\":\"golden\"}")
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let mut manifest = ManifestV1 {
        schema_version: 1,
        run_id,
        hash_algo: "sha256".to_string(),
        entries: vec![ManifestEntryV1 {
            path: "run.json".to_string(),
            sha256: payload_sha,
            bytes: 16,
            required: true,
        }],
        signature: Some(ManifestSignatureV1 {
            signer_public_key: manifest_pk_hex.to_string(),
            signed_unix_nanos: 1_700_000_123_000_000_000,
            entries_hash: expected_entries_hash_hex.to_string(),
            signature: golden_manifest_sig_hex.to_string(),
        }),
    };
    let entries_hash = compute_manifest_entries_hash_v1(&manifest.entries).unwrap();
    let actual_entries_hash_hex: String = entries_hash.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(actual_entries_hash_hex, expected_entries_hash_hex);
    let (verified_pk, verified_ts) = verify_manifest_signature_v1(&manifest, &entries_hash)
        .expect("ed25519-dalek 3.0.0 must verify 29f4b7ef ManifestSignatureV1");
    assert_eq!(&verified_pk, kp.public_key());
    assert_eq!(verified_ts, 1_700_000_123_000_000_000);

    // 1-bit tamper on signature fails strict verification
    let mut tampered = golden_manifest_sig_hex.to_string();
    tampered.replace_range(0..2, "26");
    manifest.signature.as_mut().unwrap().signature = tampered;
    assert!(
        verify_manifest_signature_v1(&manifest, &entries_hash).is_err(),
        "tampered 29f4b7ef manifest signature must fail closed"
    );

    // 2. Persisted 29f4b7ef DP authority journal + spend anchor + STDPENC2 blob recovery
    const GOLDEN_JOURNAL: &[u8] = include_bytes!("fixtures/pre_dalek3_29f4b7ef/journal.ndjson");
    const GOLDEN_ANCHOR: &[u8] = include_bytes!(
        "fixtures/pre_dalek3_29f4b7ef/domain_b5ededed2f4e3cfc3df3a7684aeddcf316c6bf05a6f725631e2d26371f815bca.anchor.json"
    );
    const GOLDEN_BLOB: &[u8] = include_bytes!(
        "fixtures/pre_dalek3_29f4b7ef/0133e570a6ece6f51355d9bd3d5f3af1f20a96d72a4cef6d45068d7f029a46c6.enc"
    );
    assert!(GOLDEN_BLOB.starts_with(PRIVATE_BLOB_MAGIC_V2));

    let base = unique_test_dir("dalek3_pre_migration_29f4b7ef");
    let bdir = base.join("bundle");
    let adir = base.join("auth");
    let andir = base.join("anchor");
    let sink = RunArtifactSink::create_locked(
        &bdir,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let run_dir = sink.bundle().run_dir().to_path_buf();
    drop(sink);

    fs::create_dir_all(adir.join("blobs")).unwrap();
    fs::create_dir_all(&andir).unwrap();
    fs::write(adir.join("journal.ndjson"), GOLDEN_JOURNAL).unwrap();
    fs::write(
        andir.join(
            "domain_b5ededed2f4e3cfc3df3a7684aeddcf316c6bf05a6f725631e2d26371f815bca.anchor.json",
        ),
        GOLDEN_ANCHOR,
    )
    .unwrap();
    fs::write(
        adir.join("blobs")
            .join("0133e570a6ece6f51355d9bd3d5f3af1f20a96d72a4cef6d45068d7f029a46c6.enc"),
        GOLDEN_BLOB,
    )
    .unwrap();

    let creds = DpAuthorityCredentialsV1::from_master_seed([0xB6u8; 32]).unwrap();
    assert_eq!(
        creds.public_key_hex(),
        "46cf625953bba4290471a8ee2a2d975b14750bf6500e12fbf6715c3c5e9df632"
    );
    let p1 = KeyPair::from_seed([0xC1u8; 32]).unwrap().peer_id();
    let p2 = KeyPair::from_seed([0xC2u8; 32]).unwrap().peer_id();
    let peers = vec![p1, p2];

    let store = FileDpAuthorityStoreV1::open_exclusive(&adir, &run_dir).unwrap();
    let anchor = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
    let mut ctrl = DpAttemptControllerV1::new(
        store,
        anchor,
        creds.clone(),
        CoordinatorOwnershipGenerationV1::new(2, [0x02u8; 32]).unwrap(),
    );
    let rec = ctrl
        .recover_and_reconcile(&peers, Some(&run_dir), &TrustPolicy::LegacyPermissive, 1_200)
        .expect(
            "ed25519-dalek 3.0.0 must recover 29f4b7ef signed DP authority journal + anchor + STDPENC2",
        );
    match rec {
        DpRecoveryOutcomeV1::ResumeCollection(r) => {
            assert_eq!(
                r.attempt_id,
                "3d1c5cdfa2536beebf881d019be5ae9b0f213969b76bf951008334f3b6093ee8"
            );
            assert!(
                r.already_charged,
                "29f4b7ef spend floor charge must be preserved after recovery"
            );
            assert_eq!(r.sampled_cohort.sampled_peers().len(), 2);
        }
        other => panic!("expected ResumeCollection for 29f4b7ef fixture, got {other:?}"),
    }
    drop(ctrl);

    // Negative tamper test: corrupt 1 hex nibble of a persisted Ed25519 signature in journal.ndjson -> MUST fail closed
    let mut bad_journal = String::from_utf8(GOLDEN_JOURNAL.to_vec()).unwrap();
    let needle = "\"signature_hex\":\"";
    let pos = bad_journal.find(needle).unwrap() + needle.len();
    let replacement = if &bad_journal[pos..pos + 1] == "0" {
        "1"
    } else {
        "0"
    };
    bad_journal.replace_range(pos..pos + 1, replacement);
    fs::write(adir.join("journal.ndjson"), bad_journal).unwrap();

    let store_bad = FileDpAuthorityStoreV1::open_exclusive(&adir, &run_dir).unwrap();
    let anchor_bad = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
    let mut ctrl_bad = DpAttemptControllerV1::new(
        store_bad,
        anchor_bad,
        creds.clone(),
        CoordinatorOwnershipGenerationV1::new(3, [0x03u8; 32]).unwrap(),
    );
    let bad_j_res = ctrl_bad.recover_and_reconcile(
        &peers,
        Some(&run_dir),
        &TrustPolicy::LegacyPermissive,
        1_300,
    );
    assert!(
        matches!(
            bad_j_res,
            Ok(DpRecoveryOutcomeV1::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation { .. }
            )) | Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::JournalIntegrityViolation { .. }
            ))
        ),
        "tampered 29f4b7ef DP journal signature must halt with JournalIntegrityViolation, got {bad_j_res:?}"
    );
    drop(ctrl_bad);

    // Restore valid journal and corrupt 1 hex nibble of persisted spend anchor signature -> MUST fail closed
    fs::write(adir.join("journal.ndjson"), GOLDEN_JOURNAL).unwrap();
    let mut bad_anchor_val: serde_json::Value = serde_json::from_slice(GOLDEN_ANCHOR).unwrap();
    let sig_field = bad_anchor_val
        .get_mut("signature_hex")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap();
    let mut tampered_anchor_sig = sig_field;
    let arep = if &tampered_anchor_sig[0..1] == "0" {
        "1"
    } else {
        "0"
    };
    tampered_anchor_sig.replace_range(0..1, arep);
    bad_anchor_val["signature_hex"] = serde_json::Value::String(tampered_anchor_sig);
    fs::write(
        andir.join(
            "domain_b5ededed2f4e3cfc3df3a7684aeddcf316c6bf05a6f725631e2d26371f815bca.anchor.json",
        ),
        serde_json::to_vec_pretty(&bad_anchor_val).unwrap(),
    )
    .unwrap();
    let store_bad_a = FileDpAuthorityStoreV1::open_exclusive(&adir, &run_dir).unwrap();
    let anchor_bad_a = FileDpSpendAnchorStoreV1::open_disjoint(&andir, &run_dir, &adir).unwrap();
    let mut ctrl_bad_a = DpAttemptControllerV1::new(
        store_bad_a,
        anchor_bad_a,
        creds,
        CoordinatorOwnershipGenerationV1::new(4, [0x04u8; 32]).unwrap(),
    );
    let bad_a_res = ctrl_bad_a.recover_and_reconcile(
        &peers,
        Some(&run_dir),
        &TrustPolicy::LegacyPermissive,
        1_400,
    );
    assert!(
        matches!(
            bad_a_res,
            Ok(DpRecoveryOutcomeV1::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence { .. }
            )) | Err(DpAuthorityError::Halted(
                DpAuthorityHaltReasonV1::SpendAnchorDivergence { .. }
            ))
        ),
        "tampered 29f4b7ef DP spend anchor signature must halt with SpendAnchorDivergence, got {bad_a_res:?}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_abandoned_spend_reaches_the_public_ledger_on_a_later_restart() {
    let base = unique_test_dir("abandoned_restart");
    let bundle_root = base.join("bundle");
    let auth_dir = base.join("private_auth");
    let anchor_dir = base.join("private_anchor");
    let domain_id = sha256_bytes(b"domain-c2");
    let creds = DpAuthorityCredentialsV1::from_master_seed([102u8; 32]).unwrap();
    let peers = make_cohort(4);
    let peer_ids: Vec<PeerId> = peers.iter().map(|p| p.peer_id).collect();
    let dp_profile = certified_dp_profile(20.0);
    let run_id = RunId::from_bytes([102u8; 16]);
    let cutoff = DpCollectionCutoffV1 {
        clock_epoch_id: 1,
        deadline_unix_secs: 500,
    };

    let (mut session, mut coord, bundle_dir) = init_certified_bundle_and_coord(
        &bundle_root,
        run_id,
        &peers,
        dp_profile,
        1.0,
        UpdateKindV1::GradientV1,
        None,
    );
    let attempt_id;
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(1, [1u8; 32]).unwrap(),
        );
        ctrl.configure_genesis(
            domain_id,
            run_id,
            dp_profile,
            1.0,
            DpRecoveryProfileV1::ResumeWithDeferredExpenditure,
            &coord.parent_digest().to_hex(),
            None,
            1_000,
        )
        .unwrap();
        attempt_id = coord
            .begin_dp_attempt_with_authority(&mut ctrl, cutoff, None, &session, 1_100)
            .unwrap();
        ctrl.set_fault_hook(Some(DpAuthorityFaultHookV1::FailAfterDebitBeforeSanitized));
        assert!(coord
            .finalize_dp_round_with_authority::<CountingOptimizer, NoopFitness, _, _>(
                &mut ctrl,
                &attempt_id,
                clock_at_cutoff(cutoff),
                None,
                None,
                &mut session,
                1_200,
            )
            .is_err());
    }
    // Restart #1 transitions `DebitDurable -> SpentAbandoned` (and marks anchor abandoned).
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds.clone(),
            CoordinatorOwnershipGenerationV1::new(2, [2u8; 32]).unwrap(),
        );
        let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab1) = ctrl
            .recover_and_reconcile_with_sink(&peer_ids, None, &TrustPolicy::LegacyPermissive, 1_300)
            .unwrap()
        else {
            panic!("restart #1 expected AbandonedNeedsFreshAttempt");
        };
        assert_eq!(ab1.abandoned_attempt_id, attempt_id);
        assert!(ab1.debit_authorization.abandoned_attempt);
    }
    // Restart #2 directly from `SpentAbandoned` must ALSO succeed cleanly!
    {
        let store = FileDpAuthorityStoreV1::open_exclusive(&auth_dir, &bundle_dir).unwrap();
        let anchor =
            FileDpSpendAnchorStoreV1::open_disjoint(&anchor_dir, &bundle_dir, &auth_dir).unwrap();
        let mut ctrl = DpAttemptControllerV1::new(
            store,
            anchor,
            creds,
            CoordinatorOwnershipGenerationV1::new(3, [3u8; 32]).unwrap(),
        );
        let DpRecoveryOutcomeV1::AbandonedNeedsFreshAttempt(ab2) = ctrl
            .recover_and_reconcile_with_sink(
                &peer_ids,
                Some(session.sink()),
                &TrustPolicy::LegacyPermissive,
                1_400,
            )
            .unwrap()
        else {
            panic!("restart #2 from SpentAbandoned must NOT halt with SpendAnchorDivergence");
        };
        assert_eq!(ab2.abandoned_attempt_id, attempt_id);
        assert!(ab2.debit_authorization.abandoned_attempt);
    }
    let ledger = fs::read_to_string(bundle_dir.join("dp/ledger.ndjson")).unwrap_or_default();
    assert_eq!(
        ledger.matches("\"abandoned_attempt\":true").count(),
        1,
        "public ledger: {ledger:?}"
    );
    let _ = fs::remove_dir_all(&base);
}
