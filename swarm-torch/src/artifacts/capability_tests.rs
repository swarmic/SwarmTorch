//! The write capability belongs to one bundle (`REV-01`, `REV-16`), and one run id has one creator
//! (`REV-15`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;
use std::{fs, io, thread};

use swarm_torch_core::crypto::KeyPair;
use swarm_torch_core::dataops::{
    CacheDecisionV0, DatasetEntryV1, DatasetLineageV1, DatasetRegistryV1, LineageEdgeV1,
    MaterializationRecordV1, MaterializationRecordV2, MaterializationStatusV0, TrustClass,
    MATERIALIZATION_SCHEMA_V2,
};
use swarm_torch_core::dp::{
    DpAdjacencyV1, DpConversionFormulaV1, DpFedAvgMechanismV1, DpFedAvgRoundInputV1,
    DpMechanismProfileV1, DpNoiseEntropyV1, DpUnitV1, PrivacyAccountingClassificationV1,
    RdpAccountantV1, SampledDpCohortV1, RDP_GRID_LEN,
};
use swarm_torch_core::observe::{
    AttrMap, EventRecord, MetricRecord, RunId, SpanId, SpanRecord, TraceId,
};
use swarm_torch_core::run_graph::{node_id_from_key, GraphV1, OpKind};
use swarm_torch_core::traits::{OptimizerStateSnapshotV1, PeerId};
use swarm_torch_models::safetensors_v1::{
    ModelFlatTensorLayoutV1, ModelTensorSchemaV1, SafeTensorsLimitsV1,
};
use swarm_torch_models::simple::LinearModel;

use super::cas::*;
use super::dp_ledger::*;
use super::lock::{before_lock_probe, BundleWriteCap};
use super::test_support::{create_bundle, snapshot_dir, with_lock, DirSnapshot};
use super::*;
use crate::dp_authority::{project_ordered_domain_authorizations_v2_with_cap, DpAuthorityError};

struct Tmp(PathBuf);

impl Tmp {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "swarmtorch_cap_{label}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Everything in the bundle except the lock file, which taking a lock rewrites.
fn contents(run_dir: &Path) -> DirSnapshot {
    let mut files = snapshot_dir(run_dir);
    files.remove(BUNDLE_LOCK_FILE_NAME);
    files
}

type Write = Box<dyn Fn(&RunArtifactBundle, &BundleWriteCap<'_>) -> io::Result<()>>;

/// Keep an I/O error as it is, so its kind can be checked; anything else becomes `Other`.
fn crypto_or_io<T>(result: Result<T, CryptoErrorOrIo>) -> io::Result<()> {
    match result {
        Ok(_) => Ok(()),
        Err(CryptoErrorOrIo::Io(e)) => Err(e),
        Err(other) => Err(io::Error::other(format!("{other:?}"))),
    }
}

/// One call of every function that takes a [`BundleWriteCap`]. Add new ones here.
fn every_capability_write() -> Vec<(&'static str, Write)> {
    fn w(
        name: &'static str,
        f: impl Fn(&RunArtifactBundle, &BundleWriteCap<'_>) -> io::Result<()> + 'static,
    ) -> (&'static str, Write) {
        (name, Box::new(f))
    }
    const PARENT: [u8; 32] = [0x1A; 32];
    let parent_hex = || hex_lower(&PARENT);
    let profile = |classification| DpMechanismProfileV1 {
        unit: DpUnitV1::ClientLevel,
        adjacency: DpAdjacencyV1::AddRemoveOne,
        clipping_radius_tau: 1.0,
        noise_multiplier: 1.5,
        target_delta: 1e-5,
        max_epsilon: 10.0,
        conversion_formula: DpConversionFormulaV1::Balle2020Tight,
        classification,
    };
    let certified = profile(PrivacyAccountingClassificationV1::VerifiedMechanismProtected);
    let experimental =
        profile(PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly);
    let debit = move |run_id| {
        let zero = [0.0; RDP_GRID_LEN];
        let (domain, attempt) = ("ab".repeat(32), "cd".repeat(32));
        let parent = parent_hex();
        DpDebitAuthorizationV1::derive(
            domain, run_id, 1, attempt, &parent, certified, 1.0, 1.0, &zero, 0, 1, 1, false,
        )
        .unwrap()
    };
    let trace_id = TraceId::from_bytes([1; 16]);
    let span = SpanRecord {
        schema_version: 1,
        trace_id,
        span_id: SpanId::from_bytes([2; 8]),
        parent_span_id: None,
        name: "s".into(),
        start_unix_nanos: 1,
        end_unix_nanos: Some(2),
        attrs: AttrMap::new(),
    };
    let event = EventRecord {
        schema_version: 1,
        ts_unix_nanos: 1,
        trace_id,
        span_id: None,
        name: "e".into(),
        attrs: AttrMap::new(),
    };
    let metric = MetricRecord {
        schema_version: 1,
        ts_unix_nanos: 1,
        trace_id,
        span_id: None,
        name: "m".into(),
        value: 0.5,
        unit: None,
        attrs: AttrMap::new(),
    };
    let dataset = DatasetEntryV1 {
        asset_key: "dataset://ns/a".into(),
        fingerprint_v0: "a".repeat(64),
        source_fingerprint_v0: "b".repeat(64),
        schema_hash_v0: "c".repeat(64),
        recipe_hash_v0: "d".repeat(64),
        trust: TrustClass::Untrusted,
        source: None,
        schema: None,
        license_flags: vec![],
        pii_tags: vec![],
    };
    let edge = LineageEdgeV1 {
        input_fingerprint_v0: "a".repeat(64),
        output_fingerprint_v0: "b".repeat(64),
        node_id: node_id_from_key("n"),
        op_kind: OpKind::Data,
    };
    let mat_v1 = MaterializationRecordV1 {
        schema_version: 1,
        ts_unix_nanos: 1,
        asset_key: "dataset://ns/a".into(),
        fingerprint_v0: "a".repeat(64),
        node_id: node_id_from_key("n"),
        node_def_hash: "e".repeat(64),
        rows: None,
        bytes: None,
        cache_hit: None,
        duration_ms: None,
        quality_flags: None,
        unsafe_surface: false,
    };
    let mat_v2 = MaterializationRecordV2 {
        schema_version: MATERIALIZATION_SCHEMA_V2,
        record_seq: 1,
        ts_unix_nanos: 1,
        asset_key: "dataset://ns/a".into(),
        fingerprint_v0: "a".repeat(64),
        node_id: node_id_from_key("n"),
        node_def_hash: "e".repeat(64),
        op_type: "t".into(),
        input_asset_keys: vec![],
        input_fingerprints_v0: vec![],
        rows: None,
        bytes: None,
        duration_ms: None,
        cache_decision: CacheDecisionV0::Miss,
        cache_reason: None,
        cache_key_v0: None,
        cache_hit: None,
        unsafe_surface: false,
        unsafe_reasons: vec![],
        applied_transforms: vec![],
        status: MaterializationStatusV0::Ok,
        error_code: None,
        quality: None,
    };
    let cas_uri = || format!("cas://sha256/{}", "c".repeat(64));
    let digest = || CheckpointContentDigestV1::from_bytes_slice(b"x");
    let model = || LinearModel::new(3, 2).unwrap();
    let limits = SafeTensorsLimitsV1::default;
    let always = DurabilityPolicyV1::SyncEachAppend;
    let (span2, event2, metric2) = (span.clone(), event.clone(), metric.clone());
    let (dataset2, dataset3, edge2) = (dataset.clone(), dataset.clone(), edge.clone());

    vec![
        // bundle.rs
        w("write_graph_unlocked", |b, c| {
            b.write_graph_unlocked(c, &GraphV1::default())
        }),
        w("append_span", move |b, c| b.append_span(c, &span)),
        w("append_span_with_durability", move |b, c| {
            b.append_span_with_durability(c, &span2, always)
        }),
        w("append_event", move |b, c| b.append_event(c, &event)),
        w("append_event_with_durability", move |b, c| {
            b.append_event_with_durability(c, &event2, always)
        }),
        w("append_metric", move |b, c| b.append_metric(c, &metric)),
        w("append_metric_with_durability", move |b, c| {
            b.append_metric_with_durability(c, &metric2, always)
        }),
        w("append_materialization", move |b, c| {
            b.append_materialization(c, &mat_v1)
        }),
        w("append_materialization_v2", move |b, c| {
            b.append_materialization_v2(c, &mat_v2)
        }),
        w("append_registry_update", move |b, c| {
            b.append_registry_update(c, &dataset)
        }),
        w("rewrite_registry_updates", move |b, c| {
            b.rewrite_registry_updates(c, std::slice::from_ref(&dataset2))
        }),
        w("append_lineage_edge_update", move |b, c| {
            b.append_lineage_edge_update(c, &edge)
        }),
        w("write_dataset_registry", move |b, c| {
            b.write_dataset_registry(
                c,
                &DatasetRegistryV1 {
                    schema_version: 1,
                    datasets: vec![dataset3.clone()],
                },
            )
        }),
        w("write_dataset_lineage", move |b, c| {
            b.write_dataset_lineage(
                c,
                &DatasetLineageV1 {
                    schema_version: 1,
                    edges: vec![edge2.clone()],
                },
            )
        }),
        w("finalize_manifest_unlocked", |b, c| {
            let signer = KeyPair::from_seed([7; 32]).unwrap();
            b.finalize_manifest_unlocked(c, Some(&signer)).map(|_| ())
        }),
        w("finalize_manifest_with_sha256_unlocked", |b, c| {
            let signer = KeyPair::from_seed([7; 32]).unwrap();
            b.finalize_manifest_with_sha256_unlocked(c, Some(&signer))
                .map(|_| ())
        }),
        // cas.rs
        w("put_checkpoint_model", move |b, c| {
            put_checkpoint_model(c, b.run_dir(), &model()).map(|_| ())
        }),
        w("write_round_resume_state", move |b, c| {
            let state = RoundResumeStateV1 {
                schema_version: ROUND_RESUME_STATE_SCHEMA_V1,
                run_id: b.run_id(),
                round_id: 0,
                checkpoint_asset_key: "checkpoint://round/0".into(),
                recipe_key: CheckpointRecipeKeyV1::genesis(b.run_id()),
                content_digest: digest(),
                blob_uri: cas_uri(),
                blob_bytes: 1,
                parameter_count: 1,
                committed_unix_nanos: 1,
            };
            write_round_resume_state(c, b.run_dir(), &state)
        }),
        w("put_cas_bytes", |b, c| {
            put_cas_bytes(c, b.run_dir(), b"bytes").map(|_| ())
        }),
        w("put_json_cas_blob", |b, c| {
            put_json_cas_blob(c, b.run_dir(), &"value").map(|_| ())
        }),
        w("put_optimizer_state_snapshot_v1", |b, c| {
            let state = OptimizerStateSnapshotV1 {
                schema_version: 1,
                optimizer_kind: "k".into(),
                learning_rate: 0.1,
                momentum: 0.0,
                weight_decay: 0.0,
                velocity: vec![],
                custom_state: vec![],
            };
            put_optimizer_state_snapshot_v1(c, b.run_dir(), &state).map(|_| ())
        }),
        w("put_cclip_center_v1", |b, c| {
            put_cclip_center_v1(c, b.run_dir(), &[0.5]).map(|_| ())
        }),
        w("put_historical_anchors_v1", |b, c| {
            let anchors = BTreeMap::from([(1, vec![0.5])]);
            put_historical_anchors_v1(c, b.run_dir(), &anchors).map(|_| ())
        }),
        w("put_coordinator_resume_state_v2", move |b, c| {
            let state = CoordinatorResumeStateV2 {
                schema_version: COORDINATOR_RESUME_STATE_SCHEMA_V2,
                run_id: b.run_id(),
                swarm_instance_id: [1; 16],
                coordinator_peer_id: PeerId::new([1; 32]),
                generation: 0,
                round_id: 0,
                next_round_id: 1,
                checkpoint_asset_key: "checkpoint://round/0".into(),
                recipe_key: CheckpointRecipeKeyV1::genesis(b.run_id()),
                model_digest: digest(),
                model_blob_uri: cas_uri(),
                model_blob_bytes: 1,
                parameter_count: 1,
                optimizer_state_digest: None,
                optimizer_state_cas_uri: None,
                optimizer_state_bytes: None,
                cclip_center_digest: None,
                cclip_center_cas_uri: None,
                cclip_center_bytes: None,
                historical_anchors_digest: digest(),
                historical_anchors_cas_uri: cas_uri(),
                historical_anchors_bytes: 1,
                historical_digests: BTreeMap::new(),
                replay_timestamp_floor_secs: 0,
                config_policy_digest_hex: "a".repeat(64),
                fedasync_policy: None,
                fedasync_hinge_threshold: 0,
                fedasync_clip_norm: None,
                bucketing: None,
                dp_profile: None,
                dp_certified_subsampling_q: None,
                dp_authority_binding_mode: Default::default(),
                equivocated_peers: vec![],
                committed_unix_nanos: 1,
            };
            put_coordinator_resume_state_v2(c, b.run_dir(), &state).map(|_| ())
        }),
        w("write_committed_head_v1", move |b, c| {
            let head = CommittedHeadV1 {
                schema_version: COMMITTED_HEAD_SCHEMA_V1,
                run_id: b.run_id(),
                generation: 0,
                round_id: 0,
                manifest_sha256: "a".repeat(64),
                resume_state_cas_uri: cas_uri(),
                committed_unix_nanos: 1,
            };
            write_committed_head_v1(c, b.run_dir(), &head)
        }),
        w("write_archived_generation_manifest_bytes", |b, c| {
            write_archived_generation_manifest_bytes(c, b.run_dir(), 1, b"{}")
        }),
        w("put_safetensors_checkpoint_v1", move |b, c| {
            let schema = ModelTensorSchemaV1::for_linear(3, 2).unwrap();
            put_safetensors_checkpoint_v1(c, b.run_dir(), &model(), &schema, &limits()).map(|_| ())
        }),
        w("put_safetensors_checkpoint_with_layout_v1", move |b, c| {
            let layout = ModelFlatTensorLayoutV1::for_linear(3, 2).unwrap();
            put_safetensors_checkpoint_with_layout_v1(c, b.run_dir(), &model(), &layout, &limits())
                .map(|_| ())
        }),
        // dp_ledger.rs
        w("append_dp_release_record_v2_durable", move |b, c| {
            let entry = debit(b.run_id()).to_ledger_entry_v2(None);
            append_dp_release_record_v2_durable(c, b.run_dir(), &entry).map(|_| ())
        }),
        w("pre_release_debit_dp_accountant", move |b, c| {
            let mut accountant = RdpAccountantV1::new(experimental).unwrap();
            let parent = parent_hex();
            let run_id = b.run_id();
            let debited = pre_release_debit_dp_accountant(
                c,
                b.run_dir(),
                run_id,
                1,
                &parent,
                &mut accountant,
                1.0,
                0.5,
                1,
            );
            assert_eq!(accountant.committed_rounds(), u64::from(debited.is_ok()));
            crypto_or_io(debited)
        }),
        w("pre_release_debit_verified_dp_accountant", move |b, c| {
            let run_id = b.run_id();
            let peers: Vec<_> = (1..=4).map(|i| PeerId::new([i; 32])).collect();
            let cohort =
                SampledDpCohortV1::sample_poisson_os_rng_v1(&peers, 0.5, *run_id.as_bytes(), 1)
                    .unwrap();
            let input = DpFedAvgRoundInputV1 {
                run_id_bytes: *run_id.as_bytes(),
                round_id: 1,
                parent_digest_bytes: PARENT,
                parameter_dim: 4,
                sampled_cohort: &cohort,
                noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
                client_updates: &[],
            };
            let proof = DpFedAvgMechanismV1::execute_round_v1(certified, input)
                .unwrap()
                .proof;
            let mut accountant = RdpAccountantV1::new_verified_mechanism(certified).unwrap();
            let parent = parent_hex();
            let debited = pre_release_debit_verified_dp_accountant(
                c,
                b.run_dir(),
                run_id,
                1,
                &parent,
                &mut accountant,
                &proof,
                1,
            );
            assert_eq!(accountant.committed_rounds(), u64::from(debited.is_ok()));
            crypto_or_io(debited)
        }),
        w("project_dp_debit_authorization_v2_durable", move |b, c| {
            project_dp_debit_authorization_v2_durable(c, b.run_dir(), &debit(b.run_id()), None)
                .map(|_| ())
        }),
        // dp_authority.rs
        w(
            "project_ordered_domain_authorizations_v2_with_cap",
            move |b, c| {
                let debits = [debit(b.run_id())];
                project_ordered_domain_authorizations_v2_with_cap(c, b.run_dir(), &debits, None)
                    .map_err(|e| match e {
                        DpAuthorityError::Io(e) => e,
                        other => io::Error::other(format!("{other:?}")),
                    })
            },
        ),
    ]
}

#[test]
fn t_write_capability_works_on_its_own_bundle_and_no_other() {
    let tmp = Tmp::new("bound");
    let other = create_bundle(tmp.0.join("other"), RunId::from_bytes([0xA0; 16])).unwrap();
    let mut problems = Vec::new();

    for (n, (name, write)) in every_capability_write().into_iter().enumerate() {
        let run_id = RunId::from_bytes([n as u8 + 1; 16]);
        let bundle = create_bundle(tmp.0.join(name), run_id).unwrap();
        let before = contents(bundle.run_dir());

        match with_lock(other.run_dir(), |foreign| write(&bundle, foreign)) {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {}
            got => problems.push(format!("{name}: foreign capability gave {got:?}")),
        }
        if contents(bundle.run_dir()) != before {
            problems.push(format!(
                "{name}: changed the bundle with a foreign capability"
            ));
        }

        // The same call with the right capability must succeed, or the refusal proves nothing.
        if let Err(e) = with_lock(bundle.run_dir(), |own| write(&bundle, own)) {
            problems.push(format!("{name}: own capability refused: {e}"));
        }
        if contents(bundle.run_dir()) == before {
            problems.push(format!("{name}: own capability wrote nothing"));
        }
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

#[test]
fn t_lock_guard_is_refused_for_another_bundle() {
    let tmp = Tmp::new("guard");
    let a = create_bundle(&tmp.0, RunId::from_bytes([0xA1; 16])).unwrap();
    let b = create_bundle(&tmp.0, RunId::from_bytes([0xB1; 16])).unwrap();
    let before = contents(b.run_dir());

    let lock_a = a.acquire_lock(LockAcquisitionPolicy::FailFast).unwrap();
    assert!(lock_a.write_cap(a.run_dir()).is_ok());
    let err = lock_a.write_cap(b.run_dir()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    let err =
        RunArtifactSink::with_profile_and_lock(b.clone(), ArtifactWriteProfile::default(), lock_a)
            .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    assert_eq!(contents(b.run_dir()), before);
}

/// The lock file is replaced after it was opened and before it is locked. Locking the old file would
/// allow a second writer, so that attempt must not succeed.
#[test]
fn t_lock_file_replaced_while_being_locked_is_not_accepted() {
    let replace: fn(&Path) = |lock_path| {
        fs::rename(lock_path, lock_path.with_extension("old")).unwrap();
        fs::write(lock_path, b"").unwrap();
    };
    let tmp = Tmp::new("swap");
    let bundle = create_bundle(&tmp.0, RunId::from_bytes([0xD1; 16])).unwrap();

    before_lock_probe::install(replace);
    let err = bundle
        .acquire_lock(LockAcquisitionPolicy::FailFast)
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock, "{err}");

    // A caller who waits gets the new file, and is then the only owner.
    fs::remove_file(bundle.run_dir().join(".bundle.old")).unwrap();
    before_lock_probe::install(replace);
    let lock = bundle
        .acquire_lock(LockAcquisitionPolicy::default())
        .unwrap();
    assert!(lock.write_cap(bundle.run_dir()).is_ok());
    assert!(bundle
        .acquire_lock(LockAcquisitionPolicy::FailFast)
        .is_err());
}

/// A capability that is kept for several writes stops working when the lock is lost in between.
#[test]
fn t_capability_is_checked_again_by_every_write() {
    let tmp = Tmp::new("midway");
    let bundle = create_bundle(&tmp.0, RunId::from_bytes([0xD2; 16])).unwrap();
    let lock = bundle
        .acquire_lock(LockAcquisitionPolicy::FailFast)
        .unwrap();
    let cap = lock.write_cap(bundle.run_dir()).unwrap();
    put_cas_bytes(&cap, bundle.run_dir(), b"first").unwrap();
    let before = contents(bundle.run_dir());

    fs::remove_file(bundle.run_dir().join(BUNDLE_LOCK_FILE_NAME)).unwrap();
    let err = put_cas_bytes(&cap, bundle.run_dir(), b"second").unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    assert_eq!(contents(bundle.run_dir()), before);
}

#[test]
fn t_one_run_id_has_one_creator_and_losers_change_nothing() {
    const CREATORS: usize = 8;
    let tmp = Tmp::new("race");
    let run_id = RunId::from_bytes([0xC1; 16]);
    let run_dir = tmp.0.join("runs").join(run_id.to_string());
    // A patient lock policy must not let a loser wait its way in.
    let patient = LockAcquisitionPolicy::BoundedWait {
        timeout: Duration::from_secs(5),
        poll_interval: Duration::from_millis(1),
    };
    let create = move |base: &Path, through_session: bool| -> io::Result<Arc<RunArtifactSink>> {
        let profile = ArtifactWriteProfile::default();
        if through_session {
            DataOpsSession::create(base, run_id, profile, patient).map(|s| Arc::clone(s.sink()))
        } else {
            RunArtifactSink::create_locked(base, run_id, profile, patient).map(Arc::new)
        }
    };

    let start = Arc::new(Barrier::new(CREATORS));
    let results: Vec<_> = (0..CREATORS)
        .map(|i| {
            let (start, base) = (Arc::clone(&start), tmp.0.clone());
            thread::spawn(move || {
                start.wait();
                create(&base, i % 2 == 0)
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|t| t.join().unwrap())
        .collect();
    let (won, lost): (Vec<_>, Vec<_>) = results.into_iter().partition(Result::is_ok);
    assert_eq!(won.len(), 1, "exactly one creator must win");
    for loser in lost {
        assert_eq!(loser.unwrap_err().kind(), io::ErrorKind::AlreadyExists);
    }
    let winner = won.into_iter().next().unwrap().unwrap();
    winner.validate_manifest().unwrap();
    winner.seal_and_finalize(None).unwrap();

    // Too late, with the lock free again.
    let before = contents(&run_dir);
    for through_session in [true, false] {
        let err = create(&tmp.0, through_session).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    }
    assert_eq!(contents(&run_dir), before);

    // A folder left by a creator that crashed halfway is neither finished nor cleaned up.
    let half = RunId::from_bytes([0xC2; 16]);
    let half_dir = tmp.0.join("runs").join(half.to_string());
    fs::create_dir(&half_dir).unwrap();
    fs::write(half_dir.join("run.json"), b"half").unwrap();
    let before = contents(&half_dir);
    let err = create_bundle(&tmp.0, half).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(contents(&half_dir), before);
}
