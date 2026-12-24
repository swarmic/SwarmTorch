use super::*;
use crate::artifacts::test_support::{
    create_bundle, finalize_signed, finalize_unsigned, with_lock,
};
use crate::artifacts::{
    ArtifactWriteProfile, DataOpsSession, LockAcquisitionPolicy, ManifestRefreshPolicy,
    RunArtifactSink, SnapshotProfile,
};
use crate::report::render::{render_html, render_timeline};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use swarm_torch_core::dataops::{
    DatasetEntryV1, DatasetLineageV1, DatasetRegistryV1, MaterializationRecordV1,
    MaterializationRecordV2, MaterializationStatusV0, SourceDescriptorV0, TransformAuditV0,
    TrustClass, UnsafeReasonV0, MATERIALIZATION_SCHEMA_V2, MAX_SOURCE_URI_LEN,
};
use swarm_torch_core::observe::{RunId, TraceId};
use swarm_torch_core::run_graph::{
    AssetRefV1, CanonParams, ExecutionTrust, GraphV1, NodeV1, OpKind,
};

fn temp_dir(prefix: &str) -> PathBuf {
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut dir = std::env::temp_dir();
    dir.push(format!("swarmtorch_report_{prefix}_{pid}_{nanos}"));
    dir
}

fn make_node(key: &str, trust: ExecutionTrust, inputs: &[&str]) -> NodeV1 {
    NodeV1 {
        node_key: key.to_string(),
        node_id: None,
        op_kind: OpKind::Data,
        op_type: "test".to_string(),
        inputs: inputs
            .iter()
            .map(|k| AssetRefV1 {
                asset_key: k.to_string(),
                fingerprint: None,
            })
            .collect(),
        outputs: vec![],
        params: CanonParams::new(),
        code_ref: Some("test@0.1.0".to_string()),
        unsafe_surface: false,
        execution_trust: trust,
        node_def_hash: None,
        execution_hint: None,
        cache_policy: None,
        materialization_policy: None,
        resources: None,
        op_hash: None,
    }
}

fn make_entry(asset_key: &str, trust: TrustClass) -> DatasetEntryV1 {
    DatasetEntryV1 {
        asset_key: asset_key.to_string(),
        fingerprint_v0: "a".repeat(64),
        source_fingerprint_v0: "b".repeat(64),
        schema_hash_v0: "c".repeat(64),
        recipe_hash_v0: "d".repeat(64),
        trust,
        source: None,
        schema: None,
        license_flags: vec![],
        pii_tags: vec![],
    }
}

fn legacy_is_node_unsafe(node: &NodeV1, registry: &DatasetRegistryV1) -> bool {
    if node.execution_trust != ExecutionTrust::Core {
        return true;
    }
    for input in &node.inputs {
        match registry
            .datasets
            .iter()
            .find(|entry| entry.asset_key == input.asset_key)
        {
            Some(entry) if entry.trust == TrustClass::Untrusted => return true,
            None => return true,
            _ => {}
        }
    }
    false
}

#[test]
fn is_node_unsafe_registry_index_matches_legacy_logic() {
    let node = make_node(
        "transform/index_equivalence",
        ExecutionTrust::Core,
        &["dataset://ns/raw", "dataset://ns/aux"],
    );
    let trusted_registry = DatasetRegistryV1 {
        schema_version: 1,
        datasets: vec![
            make_entry("dataset://ns/raw", TrustClass::Trusted),
            make_entry("dataset://ns/aux", TrustClass::Trusted),
        ],
    };
    let untrusted_registry = DatasetRegistryV1 {
        schema_version: 1,
        datasets: vec![
            make_entry("dataset://ns/raw", TrustClass::Trusted),
            make_entry("dataset://ns/aux", TrustClass::Untrusted),
        ],
    };
    let missing_registry = DatasetRegistryV1 {
        schema_version: 1,
        datasets: vec![make_entry("dataset://ns/raw", TrustClass::Trusted)],
    };

    assert_eq!(
        is_node_unsafe(&node, &trusted_registry),
        legacy_is_node_unsafe(&node, &trusted_registry)
    );
    assert_eq!(
        is_node_unsafe(&node, &untrusted_registry),
        legacy_is_node_unsafe(&node, &untrusted_registry)
    );
    assert_eq!(
        is_node_unsafe(&node, &missing_registry),
        legacy_is_node_unsafe(&node, &missing_registry)
    );
}

#[test]
fn report_marks_node_unsafe_on_untrusted_input() {
    let node = make_node(
        "transform/clean",
        ExecutionTrust::Core,
        &["dataset://ns/raw"],
    );
    let registry = DatasetRegistryV1 {
        schema_version: 1,
        datasets: vec![make_entry("dataset://ns/raw", TrustClass::Untrusted)],
    };

    assert!(
        is_node_unsafe(&node, &registry),
        "node with untrusted input should be marked unsafe"
    );
}

#[test]
fn report_marks_node_unsafe_on_missing_input_registry_entry() {
    // Node references an input that doesn't exist in the registry at all
    let node = make_node(
        "transform/clean",
        ExecutionTrust::Core,
        &["dataset://ns/missing"],
    );
    let registry = DatasetRegistryV1 {
        schema_version: 1,
        datasets: vec![], // empty registry
    };

    assert!(
        is_node_unsafe(&node, &registry),
        "node with missing input in registry should be marked unsafe (fail closed)"
    );
}

#[test]
fn report_node_safe_with_core_trust_and_trusted_inputs() {
    let node = make_node(
        "transform/clean",
        ExecutionTrust::Core,
        &["dataset://ns/raw"],
    );
    let registry = DatasetRegistryV1 {
        schema_version: 1,
        datasets: vec![make_entry("dataset://ns/raw", TrustClass::Trusted)],
    };

    assert!(
        !is_node_unsafe(&node, &registry),
        "Core trust node with all trusted inputs should not be unsafe"
    );
}

#[test]
fn timeline_materialization_includes_node_id_and_node_def_hash() {
    let node_id = TraceId::from_bytes([1u8; 16]);
    let mut node = make_node(
        "transform/clean",
        ExecutionTrust::Core,
        &["dataset://ns/missing"],
    );
    node.node_id = Some(node_id);

    let mat = MaterializationRecordV2 {
        schema_version: MATERIALIZATION_SCHEMA_V2,
        record_seq: 1,
        ts_unix_nanos: 1000,
        asset_key: "dataset://ns/out".to_string(),
        fingerprint_v0: "x".repeat(64),
        node_id,
        node_def_hash: "h".repeat(64),
        op_type: "transform".to_string(),
        input_asset_keys: vec!["dataset://ns/missing".to_string()],
        input_fingerprints_v0: vec!["y".repeat(64)],
        rows: Some(100),
        bytes: Some(1000),
        cache_decision: swarm_torch_core::dataops::CacheDecisionV0::Miss,
        cache_reason: None,
        cache_key_v0: None,
        cache_hit: Some(false),
        duration_ms: Some(50),
        unsafe_surface: false, // intentionally false: timeline should derive from node+registry.
        unsafe_reasons: Vec::new(),
        applied_transforms: Vec::new(),
        status: MaterializationStatusV0::Ok,
        error_code: None,
        quality: None,
    };

    let report = Report {
        run_dir: PathBuf::from("/tmp/test"),
        verification_status: crate::artifacts::VerificationStatus::UnverifiedLegacyPermissive,
        dp_accounting_classification: None,
        dp_assurance: None,
        load_warnings: Vec::new(),
        graph: GraphV1 {
            schema_version: 1,
            graph_id: None,
            nodes: vec![node],
            edges: vec![],
        },
        registry: DatasetRegistryV1 {
            schema_version: 1,
            datasets: vec![], // missing input => derived unsafe=true
        },
        lineage: DatasetLineageV1 {
            schema_version: 1,
            edges: vec![],
        },
        materializations: vec![mat],
        spans: vec![],
        events: vec![],
        metrics: vec![],
    };
    let timeline_html = render_timeline(&report);

    assert!(
        timeline_html.contains("node_id="),
        "timeline detail should include node_id: {timeline_html}"
    );
    assert!(
        timeline_html.contains("node_def_hash="),
        "timeline detail should include node_def_hash: {timeline_html}"
    );
    assert!(
        timeline_html.contains(&"h".repeat(64)),
        "timeline detail should include full node_def_hash value: {timeline_html}"
    );
    assert!(
            timeline_html.contains("unsafe=true"),
            "timeline unsafe should be derived from node+registry, not materialization flag: {timeline_html}"
        );
    assert!(
        timeline_html.contains("unsafe_reasons=none"),
        "timeline detail should include unsafe_reasons for explainability: {timeline_html}"
    );
}

#[test]
fn timeline_materialization_includes_unsafe_reasons_when_present() {
    let node_id = TraceId::from_bytes([9u8; 16]);
    let mat = MaterializationRecordV2 {
        schema_version: MATERIALIZATION_SCHEMA_V2,
        record_seq: 1,
        ts_unix_nanos: 1234,
        asset_key: "dataset://ns/out".to_string(),
        fingerprint_v0: "x".repeat(64),
        node_id,
        node_def_hash: "h".repeat(64),
        op_type: "transform".to_string(),
        input_asset_keys: vec!["dataset://ns/in".to_string()],
        input_fingerprints_v0: vec!["y".repeat(64)],
        rows: Some(1),
        bytes: Some(2),
        cache_decision: swarm_torch_core::dataops::CacheDecisionV0::Miss,
        cache_reason: None,
        cache_key_v0: None,
        cache_hit: Some(false),
        duration_ms: Some(3),
        unsafe_surface: true,
        unsafe_reasons: vec![
            UnsafeReasonV0::UntrustedInput,
            UnsafeReasonV0::UnsafeExtension,
        ],
        applied_transforms: Vec::new(),
        status: MaterializationStatusV0::Ok,
        error_code: None,
        quality: None,
    };

    let report = Report {
        run_dir: PathBuf::from("/tmp/test"),
        verification_status: crate::artifacts::VerificationStatus::UnverifiedLegacyPermissive,
        dp_accounting_classification: None,
        dp_assurance: None,
        load_warnings: Vec::new(),
        graph: GraphV1 {
            schema_version: 1,
            graph_id: None,
            nodes: vec![],
            edges: vec![],
        },
        registry: DatasetRegistryV1 {
            schema_version: 1,
            datasets: vec![],
        },
        lineage: DatasetLineageV1 {
            schema_version: 1,
            edges: vec![],
        },
        materializations: vec![mat],
        spans: vec![],
        events: vec![],
        metrics: vec![],
    };

    let timeline_html = render_timeline(&report);
    assert!(
        timeline_html.contains("unsafe_reasons=untrusted_input,unsafe_extension"),
        "timeline should render serialized unsafe reason labels: {timeline_html}"
    );
}

#[test]
fn report_warning_lists_unsafe_materialization_reasons() {
    let node_id = TraceId::from_bytes([10u8; 16]);
    let mat = MaterializationRecordV2 {
        schema_version: MATERIALIZATION_SCHEMA_V2,
        record_seq: 1,
        ts_unix_nanos: 1234,
        asset_key: "dataset://ns/out".to_string(),
        fingerprint_v0: "x".repeat(64),
        node_id,
        node_def_hash: "h".repeat(64),
        op_type: "transform".to_string(),
        input_asset_keys: vec!["dataset://ns/in".to_string()],
        input_fingerprints_v0: vec!["y".repeat(64)],
        rows: Some(1),
        bytes: Some(2),
        cache_decision: swarm_torch_core::dataops::CacheDecisionV0::Miss,
        cache_reason: None,
        cache_key_v0: None,
        cache_hit: Some(false),
        duration_ms: Some(3),
        unsafe_surface: true,
        unsafe_reasons: vec![UnsafeReasonV0::MissingProvenance],
        applied_transforms: Vec::new(),
        status: MaterializationStatusV0::Ok,
        error_code: None,
        quality: None,
    };

    let report = Report {
        run_dir: PathBuf::from("/tmp/test"),
        verification_status: crate::artifacts::VerificationStatus::UnverifiedLegacyPermissive,
        dp_accounting_classification: None,
        dp_assurance: None,
        load_warnings: Vec::new(),
        graph: GraphV1 {
            schema_version: 1,
            graph_id: None,
            nodes: vec![],
            edges: vec![],
        },
        registry: DatasetRegistryV1 {
            schema_version: 1,
            datasets: vec![],
        },
        lineage: DatasetLineageV1 {
            schema_version: 1,
            edges: vec![],
        },
        materializations: vec![mat],
        spans: vec![],
        events: vec![],
        metrics: vec![],
    };

    let html = render_html(&report);
    assert!(
        html.contains("unsafe materialization"),
        "report warning banner should list unsafe materializations: {html}"
    );
    assert!(
        html.contains("reasons="),
        "report warning banner should show reason labels: {html}"
    );
    assert!(
        html.contains("missing_provenance"),
        "report warning banner should render missing_provenance label: {html}"
    );
}

#[test]
fn report_loads_materialization_v1_and_v2() {
    let base = temp_dir("compat_v1_v2");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([77u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let node_id = TraceId::from_bytes([2u8; 16]);

    let v1 = MaterializationRecordV1 {
        schema_version: 1,
        ts_unix_nanos: 1000,
        asset_key: "dataset://ns/v1".to_string(),
        fingerprint_v0: "a".repeat(64),
        node_id,
        node_def_hash: "b".repeat(64),
        rows: Some(1),
        bytes: Some(2),
        cache_hit: Some(false),
        duration_ms: Some(3),
        quality_flags: None,
        unsafe_surface: false,
    };
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_materialization(cap, &v1)
    })
    .unwrap();

    let v2 = MaterializationRecordV2 {
        schema_version: MATERIALIZATION_SCHEMA_V2,
        record_seq: 10,
        ts_unix_nanos: 2000,
        asset_key: "dataset://ns/v2".to_string(),
        fingerprint_v0: "c".repeat(64),
        node_id,
        node_def_hash: "d".repeat(64),
        op_type: "transform".to_string(),
        input_asset_keys: vec!["dataset://ns/in".to_string()],
        input_fingerprints_v0: vec!["e".repeat(64)],
        rows: Some(4),
        bytes: Some(5),
        duration_ms: Some(6),
        cache_decision: swarm_torch_core::dataops::CacheDecisionV0::Hit,
        cache_reason: Some("test".to_string()),
        cache_key_v0: Some("f".repeat(64)),
        cache_hit: Some(true),
        unsafe_surface: true,
        unsafe_reasons: Vec::new(),
        applied_transforms: Vec::new(),
        status: MaterializationStatusV0::Ok,
        error_code: None,
        quality: None,
    };
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_materialization_v2(cap, &v2)
    })
    .unwrap();
    finalize_unsigned(&bundle).unwrap();

    let report = load_report(bundle.run_dir()).unwrap();
    assert_eq!(report.materializations.len(), 2);
    assert_eq!(
        report.materializations[0].schema_version,
        MATERIALIZATION_SCHEMA_V2
    );
    assert_eq!(
        report.materializations[1].schema_version,
        MATERIALIZATION_SCHEMA_V2
    );
    assert_eq!(report.materializations[0].asset_key, "dataset://ns/v1");
    assert_eq!(report.materializations[1].asset_key, "dataset://ns/v2");
    assert!(
        report.materializations[0].applied_transforms.is_empty(),
        "v1 compatibility rows should default to empty applied_transforms"
    );
    assert!(
        report.materializations[1].applied_transforms.is_empty(),
        "v2 row with no transform audits should remain empty"
    );
}

#[test]
fn report_loads_record_with_and_without_applied_transforms() {
    let base = temp_dir("compat_applied_transforms");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([79u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let node_id = TraceId::from_bytes([3u8; 16]);

    let no_transforms = MaterializationRecordV2 {
        schema_version: MATERIALIZATION_SCHEMA_V2,
        record_seq: 1,
        ts_unix_nanos: 1000,
        asset_key: "dataset://ns/no_transform".to_string(),
        fingerprint_v0: "a".repeat(64),
        node_id,
        node_def_hash: "b".repeat(64),
        op_type: "transform".to_string(),
        input_asset_keys: vec![],
        input_fingerprints_v0: vec![],
        rows: None,
        bytes: None,
        duration_ms: None,
        cache_decision: swarm_torch_core::dataops::CacheDecisionV0::Unknown,
        cache_reason: None,
        cache_key_v0: None,
        cache_hit: None,
        unsafe_surface: false,
        unsafe_reasons: Vec::new(),
        applied_transforms: Vec::new(),
        status: MaterializationStatusV0::Ok,
        error_code: None,
        quality: None,
    };
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_materialization_v2(cap, &no_transforms)
    })
    .unwrap();

    let with_transforms = MaterializationRecordV2 {
        schema_version: MATERIALIZATION_SCHEMA_V2,
        record_seq: 2,
        ts_unix_nanos: 2000,
        asset_key: "dataset://ns/with_transform".to_string(),
        fingerprint_v0: "c".repeat(64),
        node_id,
        node_def_hash: "d".repeat(64),
        op_type: "transform".to_string(),
        input_asset_keys: vec![],
        input_fingerprints_v0: vec![],
        rows: None,
        bytes: None,
        duration_ms: None,
        cache_decision: swarm_torch_core::dataops::CacheDecisionV0::Unknown,
        cache_reason: None,
        cache_key_v0: None,
        cache_hit: None,
        unsafe_surface: true,
        unsafe_reasons: vec![UnsafeReasonV0::UnsafeExtension],
        applied_transforms: vec![TransformAuditV0 {
            transform_name: "dp_clip".to_string(),
            core_trusted: false,
            round_id: 11,
        }],
        status: MaterializationStatusV0::Ok,
        error_code: None,
        quality: None,
    };
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_materialization_v2(cap, &with_transforms)
    })
    .unwrap();
    finalize_unsigned(&bundle).unwrap();

    let report = load_report(bundle.run_dir()).unwrap();
    assert_eq!(report.materializations.len(), 2);
    assert!(report.materializations[0].applied_transforms.is_empty());
    assert_eq!(report.materializations[1].applied_transforms.len(), 1);
    assert_eq!(
        report.materializations[1].applied_transforms[0].transform_name,
        "dp_clip"
    );
}

#[test]
fn mid_run_report_succeeds_with_manifest_always_policy() {
    let base = temp_dir("mid_run_report_manifest_always");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([88u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let profile = ArtifactWriteProfile {
        snapshot_profile: SnapshotProfile::streaming(100),
        manifest_policy: ManifestRefreshPolicy::Always,
    };
    let sink = std::sync::Arc::new(
        RunArtifactSink::with_profile_locked(bundle, profile, LockAcquisitionPolicy::FailFast)
            .unwrap(),
    );
    let mut session = DataOpsSession::with_profile(
        std::sync::Arc::clone(&sink),
        SnapshotProfile::streaming(100),
    );

    let ingest_node = NodeV1 {
        node_key: "ingest/raw".to_string(),
        node_id: None,
        op_kind: OpKind::Data,
        op_type: "ingest".to_string(),
        inputs: vec![],
        outputs: vec![AssetRefV1 {
            asset_key: "dataset://ns/raw".to_string(),
            fingerprint: None,
        }],
        params: CanonParams::new(),
        code_ref: Some("test@0.1.0".to_string()),
        unsafe_surface: false,
        execution_trust: ExecutionTrust::Core,
        node_def_hash: None,
        execution_hint: None,
        cache_policy: None,
        materialization_policy: None,
        resources: None,
        op_hash: None,
    };

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/raw.parquet".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: Some("v1".to_string()),
    };
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest_node,
        )
        .unwrap();

    // No finalize() call here: this is intentionally a mid-run load.
    let report = load_report(sink.bundle().run_dir()).unwrap();
    assert!(
        report
            .registry
            .datasets
            .iter()
            .any(|dataset| dataset.asset_key == "dataset://ns/raw"),
        "report should replay registry updates for mid-run visibility"
    );
}

#[test]
fn load_report_backward_compatible_after_artifacts_module_split() {
    let base = temp_dir("compat_after_module_split");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([89u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let node_id = TraceId::from_bytes([7u8; 16]);
    let v1 = MaterializationRecordV1 {
        schema_version: 1,
        ts_unix_nanos: 1000,
        asset_key: "dataset://ns/v1".to_string(),
        fingerprint_v0: "a".repeat(64),
        node_id,
        node_def_hash: "b".repeat(64),
        rows: Some(10),
        bytes: Some(100),
        cache_hit: Some(false),
        duration_ms: Some(5),
        quality_flags: None,
        unsafe_surface: false,
    };
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_materialization(cap, &v1)
    })
    .unwrap();
    finalize_unsigned(&bundle).unwrap();

    let report = load_report(bundle.run_dir()).unwrap();
    assert_eq!(report.materializations.len(), 1);
    assert_eq!(
        report.materializations[0].schema_version, MATERIALIZATION_SCHEMA_V2,
        "legacy v1 rows should normalize to v2 on load"
    );
    assert!(
        report.materializations[0].applied_transforms.is_empty(),
        "missing transform metadata in legacy rows should default empty"
    );
}

#[test]
fn load_report_with_warnings_emits_descriptor_bounds_violations() {
    let base = temp_dir("load_report_with_warnings_descriptor_violation");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([90u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let oversized_entry = DatasetEntryV1 {
        asset_key: "dataset://ns/oversized".to_string(),
        fingerprint_v0: "a".repeat(64),
        source_fingerprint_v0: "b".repeat(64),
        schema_hash_v0: "c".repeat(64),
        recipe_hash_v0: "d".repeat(64),
        trust: TrustClass::Trusted,
        source: Some(SourceDescriptorV0 {
            uri: "x".repeat(MAX_SOURCE_URI_LEN + 1),
            content_type: "application/parquet".to_string(),
            auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
            etag_or_version: None,
        }),
        schema: None,
        license_flags: vec![],
        pii_tags: vec![],
    };
    with_lock(bundle.run_dir(), |cap| {
        bundle.write_dataset_registry(
            cap,
            &DatasetRegistryV1 {
                schema_version: 1,
                datasets: vec![oversized_entry],
            },
        )
    })
    .unwrap();
    finalize_unsigned(&bundle).unwrap();

    let (_report, warnings) = load_report_with_warnings(bundle.run_dir()).unwrap();
    assert!(
        warnings.iter().any(|warning| matches!(
            warning,
            LoadWarning::SourceDescriptorBoundsExceeded { asset_key, .. }
                if asset_key == "dataset://ns/oversized"
        )),
        "expected descriptor bounds warning, got: {warnings:?}"
    );
}

#[test]
fn load_report_with_warnings_prefers_replay_on_snapshot_pair_mismatch() {
    #[derive(serde::Serialize)]
    struct SnapshotPairCommitV1 {
        schema_version: u32,
        pair_seq: u64,
        registry_sha256: String,
        lineage_sha256: String,
    }

    let base = temp_dir("load_report_snapshot_pair_mismatch");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([91u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    // Snapshot has "old" dataset.
    with_lock(bundle.run_dir(), |cap| {
        bundle.write_dataset_registry(
            cap,
            &DatasetRegistryV1 {
                schema_version: 1,
                datasets: vec![DatasetEntryV1 {
                    asset_key: "dataset://ns/old".to_string(),
                    fingerprint_v0: "1".repeat(64),
                    source_fingerprint_v0: "2".repeat(64),
                    schema_hash_v0: "3".repeat(64),
                    recipe_hash_v0: "4".repeat(64),
                    trust: TrustClass::Trusted,
                    source: None,
                    schema: None,
                    license_flags: vec![],
                    pii_tags: vec![],
                }],
            },
        )
    })
    .unwrap();

    // NDJSON update has "new" dataset.
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_registry_update(
            cap,
            &DatasetEntryV1 {
                asset_key: "dataset://ns/new".to_string(),
                fingerprint_v0: "a".repeat(64),
                source_fingerprint_v0: "b".repeat(64),
                schema_hash_v0: "c".repeat(64),
                recipe_hash_v0: "d".repeat(64),
                trust: TrustClass::Trusted,
                source: None,
                schema: None,
                license_flags: vec![],
                pii_tags: vec![],
            },
        )
    })
    .unwrap();

    // Write mismatched pair commit marker to force replay preference.
    let marker_path = bundle
        .run_dir()
        .join("datasets")
        .join("snapshot_pair_commit.json");
    std::fs::write(
        &marker_path,
        serde_json::to_vec_pretty(&SnapshotPairCommitV1 {
            schema_version: 1,
            pair_seq: 1,
            registry_sha256: "deadbeef".to_string(),
            lineage_sha256: "deadbeef".to_string(),
        })
        .unwrap(),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();

    let (report, warnings) = load_report_with_warnings(bundle.run_dir()).unwrap();
    assert!(
        warnings
            .iter()
            .any(|warning| matches!(warning, LoadWarning::SnapshotPairMismatch { .. })),
        "expected snapshot pair mismatch warning, got: {warnings:?}"
    );
    assert!(
        report
            .registry
            .datasets
            .iter()
            .any(|entry| entry.asset_key == "dataset://ns/new"),
        "replay should retain registry updates when snapshot pair is inconsistent"
    );
    assert!(
        !report
            .registry
            .datasets
            .iter()
            .any(|entry| entry.asset_key == "dataset://ns/old"),
        "inconsistent snapshot should be ignored in replay-preferred mode"
    );
}

#[test]
fn load_report_ignores_unlisted_snapshot_pair_commit_and_prevents_toctou() {
    use crate::artifacts::{TrustPolicy, VerificationStatus};
    use swarm_torch_core::crypto::KeyPair;

    #[derive(serde::Serialize)]
    struct SnapshotPairCommitV1 {
        schema_version: u32,
        pair_seq: u64,
        registry_sha256: String,
        lineage_sha256: String,
    }

    let base = temp_dir("load_report_unlisted_marker_ignored");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([92u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    with_lock(bundle.run_dir(), |cap| {
        bundle.write_dataset_registry(
            cap,
            &DatasetRegistryV1 {
                schema_version: 1,
                datasets: vec![DatasetEntryV1 {
                    asset_key: "dataset://ns/trusted_snap".to_string(),
                    fingerprint_v0: "1".repeat(64),
                    source_fingerprint_v0: "2".repeat(64),
                    schema_hash_v0: "3".repeat(64),
                    recipe_hash_v0: "4".repeat(64),
                    trust: TrustClass::Trusted,
                    source: None,
                    schema: None,
                    license_flags: vec![],
                    pii_tags: vec![],
                }],
            },
        )
    })
    .unwrap();

    let signer = KeyPair::from_seed([0x33; 32]).unwrap();
    finalize_signed(&bundle, &signer).unwrap();

    // Inject an UNLISTED `datasets/snapshot_pair_commit.json` AFTER manifest signing!
    let marker_path = bundle
        .run_dir()
        .join("datasets")
        .join("snapshot_pair_commit.json");
    std::fs::write(
        &marker_path,
        serde_json::to_vec_pretty(&SnapshotPairCommitV1 {
            schema_version: 1,
            pair_seq: 99,
            registry_sha256: "deadbeef".to_string(),
            lineage_sha256: "deadbeef".to_string(),
        })
        .unwrap(),
    )
    .unwrap();

    let policy = TrustPolicy::Strict {
        trusted_public_keys: vec![*signer.public_key()],
        expected_run_id: Some(run_id),
        min_signed_unix_nanos: None,
    };

    let verified = bundle.verify_and_load(&policy).unwrap();
    assert!(matches!(
        verified.status(),
        VerificationStatus::VerifiedStrict { .. }
    ));

    // Delete on-disk graph.json AFTER `verify_and_load` to prove `load_report_from_verified`
    // never reopens paths from the filesystem (zero TOCTOU).
    std::fs::remove_file(bundle.run_dir().join("graph.json")).unwrap();

    let (report, warnings) = load_report_from_verified(&verified).unwrap();
    assert!(
        warnings.is_empty(),
        "unlisted snapshot_pair_commit.json must be ignored: {warnings:?}"
    );
    assert!(
        report
            .registry
            .datasets
            .iter()
            .any(|d| d.asset_key == "dataset://ns/trusted_snap"),
        "trusted snapshot must not be discarded by unlisted marker"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn generate_report_with_policy_enforces_strict_signature_and_surfaces_dp_classification() {
    use crate::artifacts::{
        pre_release_debit_dp_accountant, TrustPolicy, VerificationStatus,
        EXPERIMENTAL_DP_CLASSIFICATION_V1,
    };
    use crate::report::generate_report_with_policy;
    use swarm_torch_core::crypto::KeyPair;
    use swarm_torch_core::dp::{
        DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
        PrivacyAccountingClassificationV1, RdpAccountantV1,
    };

    let base = temp_dir("generate_report_strict_policy");
    let run_id = RunId::from_bytes([0x66; 16]);
    let signer = KeyPair::from_seed([0x77; 32]).unwrap();
    let wrong_signer = KeyPair::from_seed([0x78; 32]).unwrap();
    let bundle = create_bundle(&base, run_id).unwrap();

    let dp_profile = DpMechanismProfileV1 {
        clipping_radius_tau: 1.0,
        noise_multiplier: 1.2,
        target_delta: 1e-5,
        max_epsilon: 5.0,
        unit: DpUnitV1::ClientLevel,
        adjacency: DpAdjacencyV1::AddRemoveOne,
        conversion_formula: DpConversionFormulaV1::Balle2020Tight,
        classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
    };
    let mut acc = RdpAccountantV1::new(dp_profile).unwrap();
    with_lock(bundle.run_dir(), |cap| {
        pre_release_debit_dp_accountant(
            cap,
            bundle.run_dir(),
            run_id,
            1,
            &"a".repeat(64),
            &mut acc,
            1.0,
            0.5,
            2_000,
        )
    })
    .unwrap();

    finalize_signed(&bundle, &signer).unwrap();

    let html_out = base.join("strict_report.html");
    let json_out = base.join("strict_report.json");
    let wrong_policy = TrustPolicy::strict_with_key(*wrong_signer.public_key());
    assert!(
        generate_report_with_policy(bundle.run_dir(), &html_out, Some(&json_out), &wrong_policy)
            .is_err(),
        "wrong public key must fail closed in generate_report_with_policy"
    );

    let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());
    generate_report_with_policy(bundle.run_dir(), &html_out, Some(&json_out), &strict_policy)
        .unwrap();

    let html = fs::read_to_string(&html_out).unwrap();
    assert!(html.contains("VerifiedStrict"));
    assert!(html.contains(EXPERIMENTAL_DP_CLASSIFICATION_V1));

    let (loaded, _) = load_report_with_policy(bundle.run_dir(), &strict_policy).unwrap();
    assert!(matches!(
        loaded.verification_status,
        VerificationStatus::VerifiedStrict { .. }
    ));
    assert_eq!(
        loaded.dp_accounting_classification.as_deref(),
        Some(EXPERIMENTAL_DP_CLASSIFICATION_V1)
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn load_report_rejects_invalid_graph_or_non_finite_metric_and_render_refuses_symlinks() {
    use crate::artifacts::TrustPolicy;
    use crate::report::{generate_report_html_with_policy, generate_report_with_policy};
    use swarm_torch_core::run_graph::{GraphV1, MAX_NODE_KEY_LEN};

    let base = temp_dir("report_validates_graph_and_metrics");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0x67; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    // 1a. Corrupt `graph.json` with an oversized node_key (`validate_node_v1` must reject).
    let oversized_key_graph = GraphV1 {
        schema_version: 1,
        graph_id: Some("bad-node-key".to_string()),
        nodes: vec![make_node(
            &"k".repeat(MAX_NODE_KEY_LEN + 1),
            ExecutionTrust::Core,
            &[],
        )],
        edges: vec![],
    };
    fs::write(
        bundle.run_dir().join("graph.json"),
        serde_json::to_vec_pretty(&oversized_key_graph).unwrap(),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    let err = load_report_with_policy(bundle.run_dir(), &TrustPolicy::LegacyPermissive)
        .expect_err("oversized graph node_key must fail report load");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // 1b. Duplicate node_key in `graph.json` (`validate_graph_v1` must reject).
    let dup_key_graph = GraphV1 {
        schema_version: 1,
        graph_id: Some("dup-node-key".to_string()),
        nodes: vec![
            make_node("dup/node", ExecutionTrust::Core, &[]),
            make_node("dup/node", ExecutionTrust::Core, &[]),
        ],
        edges: vec![],
    };
    fs::write(
        bundle.run_dir().join("graph.json"),
        serde_json::to_vec_pretty(&dup_key_graph).unwrap(),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    let err = load_report_with_policy(bundle.run_dir(), &TrustPolicy::LegacyPermissive)
        .expect_err("duplicate graph node_key must fail report load");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // 2. Restore valid graph, then inject `schema_version: 99` metric -> must fail closed.
    with_lock(bundle.run_dir(), |cap| {
        bundle.write_graph_unlocked(cap, &GraphV1::default())
    })
    .unwrap();
    fs::write(
        bundle.run_dir().join("metrics.ndjson"),
        format!(
            "{{\"schema_version\":99,\"ts_unix_nanos\":1,\"trace_id\":\"{}\",\"span_id\":null,\"name\":\"loss\",\"value\":0.5,\"unit\":null,\"attrs\":{{}}}}\n",
            "11".repeat(16)
        ),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    let err = load_report_with_policy(bundle.run_dir(), &TrustPolicy::LegacyPermissive)
        .expect_err("unsupported metric schema_version must fail report load");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // 3. Valid empty metrics + report render refuses existing output symlink on HTML and JSON targets.
    fs::write(bundle.run_dir().join("metrics.ndjson"), b"").unwrap();
    finalize_unsigned(&bundle).unwrap();

    let outside_target = base.join("outside_sink.txt");
    fs::write(&outside_target, b"keep-me").unwrap();
    let symlink_out = base.join("report_link.html");
    let valid_html_out = base.join("valid_report.html");
    #[cfg(unix)]
    let link_created = std::os::unix::fs::symlink(&outside_target, &symlink_out).is_ok();
    #[cfg(windows)]
    let link_created = std::os::windows::fs::symlink_file(&outside_target, &symlink_out).is_ok();

    if link_created {
        let html_err = generate_report_html_with_policy(
            bundle.run_dir(),
            &symlink_out,
            &TrustPolicy::LegacyPermissive,
        )
        .expect_err("generate_report_html_with_policy must refuse symlink output");
        assert_eq!(html_err.kind(), std::io::ErrorKind::InvalidData);
        let json_err = generate_report_with_policy(
            bundle.run_dir(),
            &valid_html_out,
            Some(&symlink_out),
            &TrustPolicy::LegacyPermissive,
        )
        .expect_err("generate_report_with_policy must refuse symlink JSON output");
        assert_eq!(json_err.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&outside_target).unwrap(), b"keep-me");
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn load_report_rejects_bad_span_event_schema_and_oversized_unit() {
    use crate::artifacts::TrustPolicy;
    use swarm_torch_core::observe::MAX_METRIC_UNIT_LEN;
    use swarm_torch_core::run_graph::GraphV1;

    let base = temp_dir("report_span_event_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0x68; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    with_lock(bundle.run_dir(), |cap| {
        bundle.write_graph_unlocked(cap, &GraphV1::default())
    })
    .unwrap();

    // 1. Bad schema_version in spans.ndjson -> fail closed.
    fs::write(
        bundle.run_dir().join("spans.ndjson"),
        format!(
            "{{\"schema_version\":2,\"trace_id\":\"{}\",\"span_id\":\"{}\",\"parent_span_id\":null,\"name\":\"s\",\"start_unix_nanos\":1,\"end_unix_nanos\":2,\"attrs\":{{}}}}\n",
            "11".repeat(16),
            "22".repeat(8),
        ),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    assert_eq!(
        load_report_with_policy(bundle.run_dir(), &TrustPolicy::LegacyPermissive)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidData
    );

    // 2. Restore empty spans.ndjson, inject bad schema_version in events.ndjson -> fail closed.
    fs::write(bundle.run_dir().join("spans.ndjson"), b"").unwrap();
    fs::write(
        bundle.run_dir().join("events.ndjson"),
        format!(
            "{{\"schema_version\":0,\"ts_unix_nanos\":1,\"trace_id\":\"{}\",\"span_id\":null,\"name\":\"ev\",\"attrs\":{{}}}}\n",
            "11".repeat(16),
        ),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    assert_eq!(
        load_report_with_policy(bundle.run_dir(), &TrustPolicy::LegacyPermissive)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidData
    );

    // 3. Restore empty events.ndjson, inject oversized metric unit -> fail closed.
    fs::write(bundle.run_dir().join("events.ndjson"), b"").unwrap();
    fs::write(
        bundle.run_dir().join("metrics.ndjson"),
        format!(
            "{{\"schema_version\":1,\"ts_unix_nanos\":1,\"trace_id\":\"{}\",\"span_id\":null,\"name\":\"loss\",\"value\":0.1,\"unit\":\"{}\",\"attrs\":{{}}}}\n",
            "11".repeat(16),
            "u".repeat(MAX_METRIC_UNIT_LEN + 1),
        ),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    assert_eq!(
        load_report_with_policy(bundle.run_dir(), &TrustPolicy::LegacyPermissive)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidData
    );

    // 4. Spoofed graph.json schema_version or spoofed node_id MUST fail closed BEFORE normalization.
    let bad_ver_graph = GraphV1 {
        schema_version: 99,
        ..GraphV1::default()
    };
    fs::write(bundle.run_dir().join("metrics.ndjson"), b"").unwrap();
    fs::write(
        bundle.run_dir().join("graph.json"),
        serde_json::to_vec_pretty(&bad_ver_graph).unwrap(),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    assert_eq!(
        load_report_with_policy(bundle.run_dir(), &TrustPolicy::LegacyPermissive)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidData
    );

    let mut bad_node = make_node("spoof/node", ExecutionTrust::Core, &[]);
    bad_node.node_id = Some(TraceId::from_bytes([0xee; 16]));
    let bad_id_graph = GraphV1 {
        schema_version: 1,
        graph_id: Some("spoofed-node-id".to_string()),
        nodes: vec![bad_node],
        edges: vec![],
    };
    fs::write(
        bundle.run_dir().join("graph.json"),
        serde_json::to_vec_pretty(&bad_id_graph).unwrap(),
    )
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    assert_eq!(
        load_report_with_policy(bundle.run_dir(), &TrustPolicy::LegacyPermissive)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidData
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn load_report_with_warnings_surfaces_all_four_descriptor_bounds_violations() {
    use swarm_torch_core::dataops::{
        AuthModeMarker, MAX_AUTH_MODE_CUSTOM_LEN, MAX_ETAG_OR_VERSION_LEN,
        MAX_SOURCE_CONTENT_TYPE_LEN, MAX_SOURCE_URI_LEN,
    };

    let base = temp_dir("load_report_all_four_descriptor_bounds");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([95u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let mk_entry = |asset_key: &str, source: SourceDescriptorV0| DatasetEntryV1 {
        asset_key: asset_key.to_string(),
        fingerprint_v0: "a".repeat(64),
        source_fingerprint_v0: "b".repeat(64),
        schema_hash_v0: "c".repeat(64),
        recipe_hash_v0: "d".repeat(64),
        trust: TrustClass::Trusted,
        source: Some(source),
        schema: None,
        license_flags: vec![],
        pii_tags: vec![],
    };

    with_lock(bundle.run_dir(), |cap| {
        bundle.write_dataset_registry(
            cap,
            &DatasetRegistryV1 {
                schema_version: 1,
                datasets: vec![
                    mk_entry(
                        "dataset://ns/bad_uri",
                        SourceDescriptorV0 {
                            uri: "x".repeat(MAX_SOURCE_URI_LEN + 1),
                            content_type: "text/plain".to_string(),
                            auth_mode: AuthModeMarker::None,
                            etag_or_version: None,
                        },
                    ),
                    mk_entry(
                        "dataset://ns/bad_etag",
                        SourceDescriptorV0 {
                            uri: "s3://b/k".to_string(),
                            content_type: "text/plain".to_string(),
                            auth_mode: AuthModeMarker::None,
                            etag_or_version: Some("e".repeat(MAX_ETAG_OR_VERSION_LEN + 1)),
                        },
                    ),
                    mk_entry(
                        "dataset://ns/bad_ct",
                        SourceDescriptorV0 {
                            uri: "s3://b/k".to_string(),
                            content_type: "c".repeat(MAX_SOURCE_CONTENT_TYPE_LEN + 1),
                            auth_mode: AuthModeMarker::None,
                            etag_or_version: None,
                        },
                    ),
                    mk_entry(
                        "dataset://ns/bad_auth",
                        SourceDescriptorV0 {
                            uri: "s3://b/k".to_string(),
                            content_type: "text/plain".to_string(),
                            auth_mode: AuthModeMarker::Custom(
                                "m".repeat(MAX_AUTH_MODE_CUSTOM_LEN + 1),
                            ),
                            etag_or_version: None,
                        },
                    ),
                    mk_entry(
                        "dataset://ns/empty_uri",
                        SourceDescriptorV0 {
                            uri: String::new(),
                            content_type: "text/plain".to_string(),
                            auth_mode: AuthModeMarker::None,
                            etag_or_version: None,
                        },
                    ),
                    mk_entry(
                        "dataset://ns/empty_ct",
                        SourceDescriptorV0 {
                            uri: "s3://b/k".to_string(),
                            content_type: String::new(),
                            auth_mode: AuthModeMarker::None,
                            etag_or_version: None,
                        },
                    ),
                ],
            },
        )
    })
    .unwrap();
    finalize_unsigned(&bundle).unwrap();

    let (_report, warnings) = load_report_with_warnings(bundle.run_dir()).unwrap();
    for expected in [
        "dataset://ns/bad_uri",
        "dataset://ns/bad_etag",
        "dataset://ns/bad_ct",
        "dataset://ns/bad_auth",
        "dataset://ns/empty_uri",
        "dataset://ns/empty_ct",
    ] {
        assert!(
            warnings.iter().any(|w| matches!(
                w,
                LoadWarning::SourceDescriptorBoundsExceeded { asset_key, .. } if asset_key == expected
            )),
            "missing bounds warning for {expected}: {warnings:?}"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn wave17b2_report_truthfully_surfaces_certified_and_experimental_dp_assurance_warnings_and_mat_errors(
) {
    use super::render::{render_html, render_timeline};
    use crate::artifacts::{
        pre_release_debit_dp_accountant, pre_release_debit_verified_dp_accountant,
        DpLedgerReplayModeV1, TrustPolicy, VerificationStatus, EXPERIMENTAL_DP_CLASSIFICATION_V1,
        VERIFIED_DP_CLASSIFICATION_V1,
    };
    use crate::mcp_inspector::McpInspectorServerV1;
    use crate::report::generate_report_with_policy;
    use swarm_torch_core::crypto::KeyPair;
    use swarm_torch_core::dataops::{
        AuthModeMarker, CacheDecisionV0, DatasetEntryV1, DatasetRegistryV1,
        MaterializationRecordV2, MaterializationStatusV0, SourceDescriptorV0, TrustClass,
        DATAOPS_SCHEMA_V1, MATERIALIZATION_SCHEMA_V2, MAX_SOURCE_URI_LEN,
    };
    use swarm_torch_core::dp::{
        DpAdjacencyV1, DpConversionFormulaV1, DpFedAvgMechanismV1, DpFedAvgRoundInputV1,
        DpMechanismProfileV1, DpNoiseEntropyV1, DpUnitV1, PrivacyAccountingClassificationV1,
        RdpAccountantV1, SampledDpCohortV1,
    };
    use swarm_torch_core::dp_enclosure::DP_NUMERICAL_CONTRACT_VERSION_V2;
    use swarm_torch_core::traits::PeerId;

    // 1. Certified VerifiedMechanismProtected bundle -> guarantees_differential_privacy == true!
    let cert_base = temp_dir("wave17b2_report_certified_dp");
    let _ = fs::remove_dir_all(&cert_base);
    fs::create_dir_all(&cert_base).unwrap();
    let run_id = RunId::from_bytes([0x91; 16]);
    let signer = KeyPair::from_seed([0x92; 32]).unwrap();
    let bundle = create_bundle(&cert_base, run_id).unwrap();

    // Add a bounds-exceeding source descriptor (triggers LoadWarning) + a failed materialization with error_code.
    with_lock(bundle.run_dir(), |cap| {
        bundle.write_dataset_registry(
            cap,
            &DatasetRegistryV1 {
                schema_version: DATAOPS_SCHEMA_V1,
                datasets: vec![DatasetEntryV1 {
                    asset_key: "dataset://ns/oversized_src".to_string(),
                    fingerprint_v0: "1".repeat(64),
                    source_fingerprint_v0: "4".repeat(64),
                    schema_hash_v0: "5".repeat(64),
                    recipe_hash_v0: "6".repeat(64),
                    trust: TrustClass::Trusted,
                    source: Some(SourceDescriptorV0 {
                        uri: format!("https://example.test/{}", "a".repeat(MAX_SOURCE_URI_LEN)),
                        content_type: "text/csv".to_string(),
                        auth_mode: AuthModeMarker::None,
                        etag_or_version: None,
                    }),
                    schema: None,
                    license_flags: vec![],
                    pii_tags: vec![],
                }],
            },
        )
    })
    .unwrap();
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_materialization_v2(
            cap,
            &MaterializationRecordV2 {
                schema_version: MATERIALIZATION_SCHEMA_V2,
                record_seq: 1,
                ts_unix_nanos: 5_000,
                asset_key: "dataset://ns/failed_asset".to_string(),
                fingerprint_v0: "2".repeat(64),
                node_id: TraceId::from_bytes([0x44; 16]),
                node_def_hash: "3".repeat(64),
                op_type: "validate".to_string(),
                input_asset_keys: vec![],
                input_fingerprints_v0: vec![],
                rows: None,
                bytes: None,
                duration_ms: Some(12),
                cache_decision: CacheDecisionV0::Miss,
                cache_reason: None,
                cache_key_v0: None,
                cache_hit: Some(false),
                unsafe_surface: false,
                unsafe_reasons: vec![],
                applied_transforms: vec![],
                status: MaterializationStatusV0::Error,
                error_code: Some("ERR_SCHEMA_<MISMATCH>".to_string()),
                quality: None,
            },
        )
    })
    .unwrap();

    let cert_profile = DpMechanismProfileV1 {
        unit: DpUnitV1::ClientLevel,
        adjacency: DpAdjacencyV1::AddRemoveOne,
        clipping_radius_tau: 1.0,
        noise_multiplier: 1.5,
        target_delta: 1e-5,
        max_epsilon: 10.0,
        conversion_formula: DpConversionFormulaV1::Balle2020Tight,
        classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
    };
    let peers = [PeerId::new([1u8; 32]), PeerId::new([2u8; 32])];
    let parent_bytes = [0xAA; 32];
    let parent_hex = "aa".repeat(32);
    let cohort =
        SampledDpCohortV1::sample_poisson_os_rng_v1(&peers, 0.5, *run_id.as_bytes(), 1).unwrap();
    let outcome = DpFedAvgMechanismV1::execute_round_v1(
        cert_profile,
        DpFedAvgRoundInputV1 {
            run_id_bytes: *run_id.as_bytes(),
            round_id: 1,
            parent_digest_bytes: parent_bytes,
            parameter_dim: 4,
            sampled_cohort: &cohort,
            noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
            client_updates: &[],
        },
    )
    .unwrap();
    let mut cert_acc = RdpAccountantV1::new_verified_mechanism(cert_profile).unwrap();
    with_lock(bundle.run_dir(), |cap| {
        pre_release_debit_verified_dp_accountant(
            cap,
            bundle.run_dir(),
            run_id,
            1,
            &parent_hex,
            &mut cert_acc,
            &outcome.proof,
            6_000,
        )
    })
    .unwrap();
    finalize_signed(&bundle, &signer).unwrap();

    let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());
    let html_out = cert_base.join("cert_report.html");
    let json_out = cert_base.join("cert_report.json");
    generate_report_with_policy(bundle.run_dir(), &html_out, Some(&json_out), &strict_policy)
        .unwrap();

    let (report, warnings) = load_report_with_policy(bundle.run_dir(), &strict_policy).unwrap();
    assert!(!warnings.is_empty());
    assert_eq!(report.load_warnings, warnings);
    let dp = report
        .dp_assurance
        .as_ref()
        .expect("certified report must include typed dp_assurance");
    assert_eq!(dp.accounting_classification, VERIFIED_DP_CLASSIFICATION_V1);
    assert!(
        dp.guarantees_differential_privacy,
        "certified bundle MUST report guarantees_differential_privacy == true"
    );
    assert_eq!(
        dp.evidence.replay_mode,
        DpLedgerReplayModeV1::ExactCanonicalV2
    );
    assert_eq!(
        dp.evidence.numerical_contract_version.as_deref(),
        Some(DP_NUMERICAL_CONTRACT_VERSION_V2)
    );
    assert!(matches!(
        dp.artifact_verification_and_freshness
            .artifact_verification_status,
        VerificationStatus::VerifiedStrict { .. }
    ));
    assert_eq!(
        dp.artifact_verification_and_freshness.freshness_status,
        "external_anchor_not_checked_offline"
    );
    // Outward-rounded displayed epsilon & delta never underbound exact binary64 values.
    let parsed_eps: f64 = dp
        .evidence
        .cumulative_epsilon_upper_display
        .parse()
        .unwrap();
    assert!(parsed_eps >= dp.evidence.cumulative_epsilon_upper);
    let parsed_delta: f64 = dp.evidence.target_delta_display.parse().unwrap();
    assert!(parsed_delta >= dp.evidence.target_delta);

    let html = fs::read_to_string(&html_out).unwrap();
    assert!(html.contains(VERIFIED_DP_CLASSIFICATION_V1));
    assert!(
        html.contains("guarantees_differential_privacy=<code>true</code>"),
        "certified HTML report must not hardcode false: {html}"
    );
    assert!(!html.contains("guarantees_differential_privacy=<code>false</code>"));
    assert!(html.contains("exact_canonical_v2"));
    assert!(html.contains(DP_NUMERICAL_CONTRACT_VERSION_V2));
    assert!(html.contains("external_anchor_not_checked_offline"));
    assert!(html.contains("Load warnings:"));
    assert!(html.contains("dataset://ns/oversized_src"));
    assert!(html.contains("status=error error_code=ERR_SCHEMA_&lt;MISMATCH&gt;"));

    let timeline_html = render_timeline(&report);
    assert!(timeline_html.contains("status=error error_code=ERR_SCHEMA_&lt;MISMATCH&gt;"));

    let json_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(
        json_val["dp_assurance"]["guarantees_differential_privacy"],
        serde_json::json!(true)
    );
    assert_eq!(
        json_val["dp_assurance"]["evidence"]["replay_mode"],
        serde_json::json!("exact_canonical_v2")
    );
    assert!(!json_val["load_warnings"].as_array().unwrap().is_empty());

    // Parity check with McpInspectorServerV1::trace_aggregation_budget!
    let mcp =
        McpInspectorServerV1::strict_with_key(bundle.run_dir(), *signer.public_key()).unwrap();
    let mcp_req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": "trace_aggregation_budget", "arguments": {} }
    })
    .to_string();
    let mcp_resp: serde_json::Value =
        serde_json::from_str(&mcp.handle_jsonrpc_line(&mcp_req).unwrap()).unwrap();
    let mcp_sc = &mcp_resp["result"]["structuredContent"];
    assert_eq!(
        mcp_sc["guarantees_differential_privacy"],
        serde_json::json!(dp.guarantees_differential_privacy)
    );
    assert_eq!(
        mcp_sc["accounting_classification"],
        serde_json::json!(dp.accounting_classification)
    );
    assert_eq!(
        mcp_sc["dp_replay_mode"],
        serde_json::json!("exact_canonical_v2")
    );
    assert_eq!(
        mcp_sc["numerical_contract_version"],
        serde_json::json!(DP_NUMERICAL_CONTRACT_VERSION_V2)
    );
    assert_eq!(
        mcp_sc["latest_converted_epsilon_outward_display"],
        serde_json::json!(dp.evidence.cumulative_epsilon_upper_display)
    );

    // 2. Unverified LegacyPermissive load of certified bundle separates Fact 1 from Fact 3 with warning!
    let (unverified_report, _) = load_report_with_warnings(bundle.run_dir()).unwrap();
    let unverified_dp = unverified_report.dp_assurance.as_ref().unwrap();
    assert!(unverified_dp.guarantees_differential_privacy);
    assert!(matches!(
        unverified_dp
            .artifact_verification_and_freshness
            .artifact_verification_status,
        VerificationStatus::UnverifiedLegacyPermissive
    ));
    let unverified_html = render_html(&unverified_report);
    assert!(unverified_html.contains("signature_verified=<code>false</code>"));
    assert!(unverified_html.contains("bundle signature was NOT verified"));

    // 3. Experimental bundle -> guarantees_differential_privacy == false!
    let exp_base = temp_dir("wave17b2_report_experimental_dp");
    let _ = fs::remove_dir_all(&exp_base);
    fs::create_dir_all(&exp_base).unwrap();
    let exp_bundle = create_bundle(&exp_base, RunId::from_bytes([0x93; 16])).unwrap();
    let exp_profile = DpMechanismProfileV1 {
        classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
        ..cert_profile
    };
    let mut exp_acc = RdpAccountantV1::new(exp_profile).unwrap();
    with_lock(exp_bundle.run_dir(), |cap| {
        pre_release_debit_dp_accountant(
            cap,
            exp_bundle.run_dir(),
            RunId::from_bytes([0x93; 16]),
            1,
            &parent_hex,
            &mut exp_acc,
            1.0,
            0.5,
            7_000,
        )
    })
    .unwrap();
    finalize_signed(&exp_bundle, &signer).unwrap();
    let (exp_report, _) = load_report_with_policy(exp_bundle.run_dir(), &strict_policy).unwrap();
    let exp_dp = exp_report.dp_assurance.as_ref().unwrap();
    assert!(!exp_dp.guarantees_differential_privacy);
    assert_eq!(
        exp_dp.accounting_classification,
        EXPERIMENTAL_DP_CLASSIFICATION_V1
    );
    let exp_html = render_html(&exp_report);
    assert!(exp_html.contains("guarantees_differential_privacy=<code>false</code>"));

    let _ = fs::remove_dir_all(&cert_base);
    let _ = fs::remove_dir_all(&exp_base);
}

#[test]
fn wave17b2_report_outward_format_boundaries_empty_ledger_legacy_v1_warn_and_skipped_mat() {
    use super::model::{format_dp_delta_outward_display, format_dp_epsilon_outward_display};
    use super::render::{render_html, render_timeline};
    use crate::artifacts::{
        DpLedgerEntryV1, DpLedgerReplayModeV1, TrustPolicy, DP_LEDGER_REL_PATH,
        DP_LEDGER_SCHEMA_V1, VERIFIED_DP_CLASSIFICATION_V1,
    };
    use crate::mcp_inspector::McpInspectorServerV1;
    use swarm_torch_core::crypto::KeyPair;
    use swarm_torch_core::dataops::{
        CacheDecisionV0, MaterializationRecordV2, MaterializationStatusV0,
        MATERIALIZATION_SCHEMA_V2,
    };
    use swarm_torch_core::dp::{
        convert_rdp_to_approx_dp_v1, DpAdjacencyV1, DpConversionFormulaV1, DpUnitV1, RDP_GRID_LEN,
    };
    use swarm_torch_core::dp_enclosure::{DP_MAX_TARGET_DELTA_V2, DP_MIN_TARGET_DELTA_V2};

    // 1. Outward display boundary guarantees across full domain (never underbounds; never emits "inf").
    for eps in [0.0, 1e-12, 1e-5, 0.25, 2.0, 12.3456789, 1e20, f64::MAX] {
        let s = format_dp_epsilon_outward_display(eps);
        assert!(!s.contains("inf") && !s.contains("NaN"), "bad eps: {s}");
        if eps < f64::MAX {
            let parsed: f64 = s.parse().unwrap();
            assert!(parsed >= eps, "eps display underbounded {eps}: '{s}'");
        }
    }
    assert_eq!(format_dp_epsilon_outward_display(f64::NAN), "non_finite");
    assert_eq!(format_dp_epsilon_outward_display(-1.0), "non_finite");

    for delta in [
        DP_MIN_TARGET_DELTA_V2,
        1e-12,
        1e-5,
        0.5,
        DP_MAX_TARGET_DELTA_V2,
    ] {
        let s = format_dp_delta_outward_display(delta);
        assert!(!s.contains("inf") && !s.contains("NaN"), "bad delta: {s}");
        let parsed: f64 = s.parse().unwrap();
        assert!(parsed >= delta, "delta display underbounded {delta}: '{s}'");
    }
    assert_eq!(format_dp_delta_outward_display(f64::NAN), "non_finite");
    assert_eq!(format_dp_delta_outward_display(-0.1), "non_finite");

    // 2. Empty 0-byte dp/ledger.ndjson in signed manifest + Skipped materialization + SnapshotPairMismatch escaping.
    let empty_base = temp_dir("wave17b2_empty_ledger_and_skipped");
    let _ = fs::remove_dir_all(&empty_base);
    fs::create_dir_all(&empty_base).unwrap();
    let signer = KeyPair::from_seed([0x94; 32]).unwrap();
    let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());
    let bundle = create_bundle(&empty_base, RunId::from_bytes([0x95; 16])).unwrap();
    fs::create_dir_all(bundle.run_dir().join("dp")).unwrap();
    fs::write(bundle.run_dir().join(DP_LEDGER_REL_PATH), b"").unwrap();
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_materialization_v2(
            cap,
            &MaterializationRecordV2 {
                schema_version: MATERIALIZATION_SCHEMA_V2,
                record_seq: 1,
                ts_unix_nanos: 1_000,
                asset_key: "dataset://ns/skipped_asset".to_string(),
                fingerprint_v0: "7".repeat(64),
                node_id: TraceId::from_bytes([0x55; 16]),
                node_def_hash: "8".repeat(64),
                op_type: "filter".to_string(),
                input_asset_keys: vec![],
                input_fingerprints_v0: vec![],
                rows: None,
                bytes: None,
                duration_ms: None,
                cache_decision: CacheDecisionV0::Bypass,
                cache_reason: None,
                cache_key_v0: None,
                cache_hit: Some(false),
                unsafe_surface: false,
                unsafe_reasons: vec![],
                applied_transforms: vec![],
                status: MaterializationStatusV0::Skipped,
                error_code: None,
                quality: None,
            },
        )
    })
    .unwrap();
    finalize_signed(&bundle, &signer).unwrap();

    let (empty_report, _) = load_report_with_policy(bundle.run_dir(), &strict_policy).unwrap();
    assert!(empty_report.dp_assurance.is_none());
    assert!(render_timeline(&empty_report).contains("status=skipped error_code=none"));

    // MCP inspector must emit null dp_replay_mode & numerical_contract_version when ledger has 0 entries!
    let mcp =
        McpInspectorServerV1::strict_with_key(bundle.run_dir(), *signer.public_key()).unwrap();
    let req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": { "name": "trace_aggregation_budget", "arguments": {} }
    })
    .to_string();
    let resp: serde_json::Value =
        serde_json::from_str(&mcp.handle_jsonrpc_line(&req).unwrap()).unwrap();
    let sc = &resp["result"]["structuredContent"];
    assert_eq!(
        sc["dp_ledger_present_in_signed_manifest"],
        serde_json::json!(true)
    );
    assert_eq!(sc["dp_ledger_entry_count"], serde_json::json!(0));
    assert!(sc["dp_replay_mode"].is_null());
    assert!(sc["numerical_contract_version"].is_null());

    // 3. Unmigrated legacy V1 ledger in signed manifest uses conservative replay, renders warn box + advisory,
    //    and matches MCP inspector conservative epsilon!
    let v1_base = temp_dir("wave17b2_legacy_v1_report");
    let _ = fs::remove_dir_all(&v1_base);
    fs::create_dir_all(&v1_base).unwrap();
    let v1_bundle = create_bundle(&v1_base, RunId::from_bytes([0x96; 16])).unwrap();
    let under_orders = [1e-12; RDP_GRID_LEN];
    let (under_eps, under_alpha) =
        convert_rdp_to_approx_dp_v1(&under_orders, 1e-5, DpConversionFormulaV1::Balle2020Tight)
            .unwrap();
    let legacy_entry = DpLedgerEntryV1 {
        schema_version: DP_LEDGER_SCHEMA_V1.to_string(),
        receipt_id: "11".repeat(32),
        round_id: 1,
        parent_digest_hex: "22".repeat(32),
        cumulative_rdp_orders: under_orders.to_vec(),
        converted_epsilon: under_eps,
        optimal_alpha: under_alpha,
        target_delta: 1e-5,
        subsampling_rate_q: 1.0,
        clipping_radius_tau: 1.0,
        noise_multiplier: 1.0,
        unit: DpUnitV1::ClientLevel,
        adjacency: DpAdjacencyV1::AddRemoveOne,
        conversion_formula: DpConversionFormulaV1::Balle2020Tight,
        committed_rounds: 1,
        ts_unix_ns: 9_000,
        guarantees_differential_privacy: true,
        accounting_classification: VERIFIED_DP_CLASSIFICATION_V1.to_string(),
    };
    fs::create_dir_all(v1_bundle.run_dir().join("dp")).unwrap();
    fs::write(
        v1_bundle.run_dir().join(DP_LEDGER_REL_PATH),
        format!("{}\n", serde_json::to_string(&legacy_entry).unwrap()),
    )
    .unwrap();
    finalize_signed(&v1_bundle, &signer).unwrap();

    let (v1_report, _) = load_report_with_policy(v1_bundle.run_dir(), &strict_policy).unwrap();
    let v1_dp = v1_report.dp_assurance.as_ref().unwrap();
    assert_eq!(
        v1_dp.evidence.replay_mode,
        DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat
    );
    let expected_true_sched =
        swarm_torch_core::dp_enclosure::compute_round_rdp_schedule_enclosure_v2(1.0, 1.0).unwrap();
    let expected_true_conv = swarm_torch_core::dp_enclosure::convert_rdp_to_approx_dp_enclosure_v2(
        &expected_true_sched.orders,
        1e-5,
        DpConversionFormulaV1::Balle2020Tight,
    )
    .unwrap();
    // Conservative replay raises fake under_eps (~1e-12) to the exact conservative sigma=1,q=1 bound!
    assert_eq!(
        v1_dp.evidence.cumulative_epsilon_upper.to_bits(),
        expected_true_conv.epsilon_upper.to_bits(),
        "legacy V1 report must surface exact conservative replayed epsilon"
    );
    let mut v1_report_with_warn = v1_report;
    v1_report_with_warn
        .load_warnings
        .push(LoadWarning::SnapshotPairMismatch {
            message: "pair <mismatch> & drift".to_string(),
        });
    let v1_html = render_html(&v1_report_with_warn);
    assert!(v1_html.contains("Legacy V1 advisory:"));
    assert!(
        v1_html.contains("<div class=\"warn\"><p><strong>DP accounting classification:</strong>")
    );
    assert!(
        v1_html.contains("snapshot_pair_mismatch: <code>pair &lt;mismatch&gt; &amp; drift</code>")
    );

    let v1_mcp =
        McpInspectorServerV1::strict_with_key(v1_bundle.run_dir(), *signer.public_key()).unwrap();
    let v1_mcp_resp: serde_json::Value =
        serde_json::from_str(&v1_mcp.handle_jsonrpc_line(&req).unwrap()).unwrap();
    let v1_mcp_sc = &v1_mcp_resp["result"]["structuredContent"];
    assert_eq!(
        v1_mcp_sc["dp_replay_mode"],
        serde_json::json!("legacy_v1_read_only_compat")
    );
    assert_eq!(
        v1_mcp_sc["latest_converted_epsilon"].as_f64().unwrap(),
        expected_true_conv.epsilon_upper,
        "MCP inspector must match conservative legacy V1 replay"
    );

    let _ = fs::remove_dir_all(&empty_base);
    let _ = fs::remove_dir_all(&v1_base);
}
