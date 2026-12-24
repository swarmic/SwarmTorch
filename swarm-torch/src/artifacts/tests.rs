use super::*;
use crate::artifacts::test_support::{
    create_bundle, finalize_signed, finalize_unsigned, with_lock,
};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use swarm_torch_core::dataops::{
    cache_key_v0, CacheDecisionV0, DatasetEntryV1, DatasetLineageV1, DatasetRegistryV1,
    LineageEdgeV1, MaterializationRecordCompat, MaterializationRecordV1, MaterializationStatusV0,
    OutputSpecCore, SourceDescriptorV0, TransformAuditV0, TrustClass, UnsafeReasonV0,
    MATERIALIZATION_SCHEMA_V2, MAX_ETAG_OR_VERSION_LEN, MAX_SOURCE_URI_LEN,
};
use swarm_torch_core::observe::{
    AttrMap, AttrValue, EventRecord, MetricRecord, RunEventEmitter, RunId, SpanId, SpanRecord,
    TraceId, MAX_METRIC_UNIT_LEN, MAX_RECORD_ATTRS, MAX_RECORD_NAME_LEN,
};
use swarm_torch_core::run_graph::{
    node_def_hash_v1, node_id_from_key, AssetRefV1, CanonParams, CanonValue, DeviceAffinity,
    ExecutionHint, ExecutionTrust, GraphV1, NodeV1, OpKind, PreferredProfile, MAX_NODE_KEY_LEN,
};

fn temp_dir(prefix: &str) -> PathBuf {
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut dir = std::env::temp_dir();
    dir.push(format!("swarmtorch_{prefix}_{pid}_{nanos}"));
    dir
}

#[test]
fn bundle_manifest_roundtrip() {
    let base = temp_dir("bundle_manifest_roundtrip");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([1u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    // Append at least one span record.
    let span = SpanRecord {
        schema_version: 1,
        trace_id: TraceId::from_bytes([2u8; 16]),
        span_id: SpanId::from_bytes([3u8; 8]),
        parent_span_id: None,
        name: "test".to_string(),
        start_unix_nanos: 1,
        end_unix_nanos: Some(2),
        attrs: AttrMap::new(),
    };
    with_lock(bundle.run_dir(), |cap| bundle.append_span(cap, &span)).unwrap();

    // Append at least one materialization record.
    let m = MaterializationRecordV1 {
        schema_version: 1,
        ts_unix_nanos: 1,
        asset_key: "dataset://ns/users_clean".to_string(),
        fingerprint_v0: "deadbeef".to_string(),
        node_id: node_id_from_key("prep/clean_users"),
        node_def_hash: "00".repeat(32),
        rows: None,
        bytes: None,
        cache_hit: None,
        duration_ms: None,
        quality_flags: None,
        unsafe_surface: false,
    };
    with_lock(bundle.run_dir(), |cap| {
        bundle.append_materialization(cap, &m)
    })
    .unwrap();

    finalize_unsigned(&bundle).unwrap();
    bundle.validate_manifest().unwrap();

    // Cleanup.
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn validate_manifest_rejects_missing_required_entries() {
    let base = temp_dir("manifest_missing_required");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([12u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    entries
        .retain(|entry| entry.get("path") != Some(&serde_json::Value::String("run.json".into())));
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("missing required manifest entry should fail");
    assert!(
        err.to_string().contains("required manifest entry missing"),
        "error should mention missing required entry: {err}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn validate_manifest_rejects_duplicate_paths() {
    let base = temp_dir("manifest_duplicate_paths");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([13u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    let duplicate = entries
        .first()
        .cloned()
        .expect("manifest must contain entries");
    entries.push(duplicate);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("duplicate path entries should fail");
    assert!(
        err.to_string().contains("duplicate manifest path entry"),
        "error should mention duplicate manifest path: {err}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn validate_manifest_rejects_parent_traversal_path() {
    let base = temp_dir("manifest_parent_traversal");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([14u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let outside = bundle
        .run_dir()
        .parent()
        .expect("run_dir parent should exist")
        .join("outside");
    fs::write(&outside, b"outside").unwrap();

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    let first = entries.first_mut().expect("manifest must contain entries");
    first["path"] = serde_json::Value::String("../outside".to_string());
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("parent traversal path should fail");
    assert!(
        err.to_string().contains("must not contain '..'"),
        "error should mention traversal rejection: {err}"
    );

    let _ = fs::remove_file(&outside);
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn validate_manifest_rejects_absolute_path() {
    let base = temp_dir("manifest_absolute_path");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([15u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let abs = std::env::temp_dir().join(format!(
        "swarmtorch_absolute_target_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    fs::write(&abs, b"abs").unwrap();

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    let first = entries.first_mut().expect("manifest must contain entries");
    first["path"] = serde_json::Value::String(abs.to_string_lossy().to_string());
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("absolute path should fail");
    assert!(
        err.to_string().contains("must be relative"),
        "error should mention relative path requirement: {err}"
    );

    let _ = fs::remove_file(&abs);
    let _ = fs::remove_dir_all(&base);
}

#[cfg(windows)]
#[test]
fn validate_manifest_rejects_windows_drive_absolute_path() {
    let base = temp_dir("manifest_windows_drive_absolute");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([19u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    let first = entries.first_mut().expect("manifest must contain entries");
    first["path"] = serde_json::Value::String("C:\\Windows\\System32\\drivers\\etc\\hosts".into());
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("windows drive absolute path should fail");
    assert!(
        err.to_string().contains("must be relative"),
        "error should mention relative path requirement: {err}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[cfg(windows)]
#[test]
fn validate_manifest_rejects_windows_verbatim_prefix_path() {
    let base = temp_dir("manifest_windows_verbatim_prefix");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([20u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    let first = entries.first_mut().expect("manifest must contain entries");
    first["path"] =
        serde_json::Value::String("\\\\?\\C:\\Windows\\System32\\drivers\\etc\\hosts".into());
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("windows verbatim-prefix path should fail");
    assert!(
        err.to_string().contains("must be relative"),
        "error should mention relative path requirement: {err}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[cfg(windows)]
#[test]
fn validate_manifest_rejects_symlink_escape_windows() {
    use sha2::{Digest, Sha256};
    use std::os::windows::fs::symlink_file;

    let base = temp_dir("manifest_symlink_escape_windows");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([21u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let outside = base.join("outside_target_windows.bin");
    fs::write(&outside, b"outside-data").unwrap();
    let symlink_path = bundle.run_dir().join("datasets").join("escape_link_win");
    match symlink_file(&outside, &symlink_path) {
        Ok(()) => {}
        Err(err) if err.kind() == io::ErrorKind::PermissionDenied => {
            // Some Windows runners require elevated privileges for symlink creation.
            // In those environments, absolute/prefix traversal tests still exercise
            // path-confinement behavior, and this symlink-specific assertion is skipped.
            let _ = fs::remove_file(&outside);
            let _ = fs::remove_dir_all(&base);
            return;
        }
        Err(err) => panic!("windows symlink creation failed unexpectedly: {err}"),
    }

    let outside_bytes = fs::read(&outside).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(&outside_bytes);
    let outside_sha = format!("{:x}", hasher.finalize());
    let outside_len = outside_bytes.len() as u64;

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    let first = entries.first_mut().expect("manifest must contain entries");
    first["path"] = serde_json::Value::String("datasets/escape_link_win".to_string());
    first["sha256"] = serde_json::Value::String(outside_sha);
    first["bytes"] = serde_json::Value::from(outside_len);
    first["required"] = serde_json::Value::Bool(false);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("symlink escape should fail on windows");
    assert!(
        err.to_string().contains("escapes bundle root"),
        "error should mention bundle root escape: {err}"
    );

    let _ = fs::remove_file(&outside);
    let _ = fs::remove_file(&symlink_path);
    let _ = fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn validate_manifest_rejects_symlink_escape() {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::symlink;

    let base = temp_dir("manifest_symlink_escape");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([16u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let outside = base.join("outside_target.bin");
    fs::write(&outside, b"outside-data").unwrap();
    let symlink_path = bundle.run_dir().join("datasets").join("escape_link");
    symlink(&outside, &symlink_path).expect("symlink creation should succeed");

    let outside_bytes = fs::read(&outside).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(&outside_bytes);
    let outside_sha = format!("{:x}", hasher.finalize());
    let outside_len = outside_bytes.len() as u64;

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    let first = entries.first_mut().expect("manifest must contain entries");
    first["path"] = serde_json::Value::String("datasets/escape_link".to_string());
    first["sha256"] = serde_json::Value::String(outside_sha);
    first["bytes"] = serde_json::Value::from(outside_len);
    first["required"] = serde_json::Value::Bool(false);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("symlink escape should fail");
    assert!(
        err.to_string().contains("escapes bundle root"),
        "error should mention bundle root escape: {err}"
    );

    let _ = fs::remove_file(&outside);
    let _ = fs::remove_file(&symlink_path);
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn validate_manifest_accepts_legitimate_nested_path() {
    let base = temp_dir("manifest_legitimate_nested");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([17u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    bundle
        .validate_manifest()
        .expect("valid nested bundle paths should pass");

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn validate_manifest_requires_registry_updates_ndjson() {
    let base = temp_dir("manifest_requires_registry_updates");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([18u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let entries = manifest
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .expect("manifest entries must exist");
    entries.retain(|entry| {
        entry.get("path")
            != Some(&serde_json::Value::String(
                "datasets/registry_updates.ndjson".into(),
            ))
    });
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .validate_manifest()
        .expect_err("registry_updates.ndjson should be required");
    assert!(
        err.to_string()
            .contains("required manifest entry missing: datasets/registry_updates.ndjson"),
        "error should mention missing required update log: {err}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn emit_span_rejects_oversized_name_at_write_time() {
    let base = temp_dir("emit_span_rejects_oversized_name");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([111u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink = RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();

    let span = SpanRecord {
        schema_version: 1,
        trace_id: TraceId::from_bytes([1u8; 16]),
        span_id: SpanId::from_bytes([1u8; 8]),
        parent_span_id: None,
        name: "x".repeat(MAX_RECORD_NAME_LEN + 1),
        start_unix_nanos: 1,
        end_unix_nanos: Some(2),
        attrs: AttrMap::new(),
    };

    let err = sink
        .emit_span(&span)
        .expect_err("oversized span name should be rejected");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn emit_event_rejects_too_many_attrs_at_write_time() {
    let base = temp_dir("emit_event_rejects_too_many_attrs");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([112u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink = RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();

    let mut attrs = AttrMap::new();
    for i in 0..(MAX_RECORD_ATTRS + 1) {
        attrs.insert(format!("k{i}"), AttrValue::Bool(true));
    }
    let event = EventRecord {
        schema_version: 1,
        ts_unix_nanos: 1,
        trace_id: TraceId::from_bytes([1u8; 16]),
        span_id: None,
        name: "evt".to_string(),
        attrs,
    };

    let err = sink
        .emit_event(&event)
        .expect_err("too many attrs should be rejected");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn emit_metric_accepts_valid_record_at_write_time() {
    let base = temp_dir("emit_metric_accepts_valid");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([113u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink = RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();

    let metric = MetricRecord {
        schema_version: 1,
        ts_unix_nanos: 1,
        trace_id: TraceId::from_bytes([1u8; 16]),
        span_id: None,
        name: "m".to_string(),
        value: 1.0,
        unit: Some("count".to_string()),
        attrs: AttrMap::new(),
    };

    sink.emit_metric(&metric)
        .expect("valid metric should be accepted");

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn emit_metric_rejects_oversized_unit_at_write_time() {
    let base = temp_dir("emit_metric_rejects_oversized_unit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([114u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink = RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap();

    let metric = MetricRecord {
        schema_version: 1,
        ts_unix_nanos: 1,
        trace_id: TraceId::from_bytes([1u8; 16]),
        span_id: None,
        name: "m".to_string(),
        value: 1.0,
        unit: Some("x".repeat(MAX_METRIC_UNIT_LEN + 1)),
        attrs: AttrMap::new(),
    };

    let err = sink
        .emit_metric(&metric)
        .expect_err("oversized metric unit should be rejected");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn graph_write_normalizes_ids_and_hashes() {
    let base = temp_dir("graph_write_normalizes");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([9u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let mut graph = GraphV1::default();
    graph.nodes.push(NodeV1 {
        node_key: "prep/clean_users".to_string(),
        node_id: None,
        op_kind: OpKind::Data,
        op_type: "validate".to_string(),
        inputs: vec![AssetRefV1 {
            asset_key: "dataset://ns/users".to_string(),
            fingerprint: None,
        }],
        outputs: vec![AssetRefV1 {
            asset_key: "dataset://ns/users_clean".to_string(),
            fingerprint: None,
        }],
        params: CanonParams::new(),
        code_ref: None,
        unsafe_surface: false,
        execution_trust: ExecutionTrust::Core,
        node_def_hash: None,
        execution_hint: None,
        cache_policy: None,
        materialization_policy: None,
        resources: None,
        op_hash: None,
    });

    with_lock(bundle.run_dir(), |cap| {
        bundle.write_graph_unlocked(cap, &graph)
    })
    .unwrap();

    let on_disk: GraphV1 = read_json(&bundle.run_dir().join("graph.json")).unwrap();
    assert_eq!(on_disk.schema_version, 1);
    assert_eq!(on_disk.nodes.len(), 1);

    let node = &on_disk.nodes[0];
    assert!(node.node_id.is_some());
    assert!(node.node_def_hash.is_some());
    assert!(node.code_ref.is_some());

    // Verify derived values match the core hashing rules.
    let expected_id = node_id_from_key(&node.node_key).to_string();
    assert_eq!(node.node_id.unwrap().to_string(), expected_id);

    let digest = node_def_hash_v1(node).unwrap();
    let expected_hash = hex_lower(&digest);
    assert_eq!(node.node_def_hash.as_ref().unwrap(), &expected_hash);

    let _ = fs::remove_dir_all(&base);
}

/// M-09: write_graph must reject nodes that violate field-bounds validation.
#[test]
fn write_graph_rejects_oversized_node_key() {
    let base = temp_dir("write_graph_rejects_oversized");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([10u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let mut graph = GraphV1::default();
    graph.nodes.push(NodeV1 {
        node_key: "x".repeat(MAX_NODE_KEY_LEN + 1),
        node_id: None,
        op_kind: OpKind::Data,
        op_type: "validate".to_string(),
        inputs: vec![],
        outputs: vec![],
        params: CanonParams::new(),
        code_ref: None,
        unsafe_surface: false,
        execution_trust: ExecutionTrust::Core,
        node_def_hash: None,
        execution_hint: None,
        cache_policy: None,
        materialization_policy: None,
        resources: None,
        op_hash: None,
    });

    let result = with_lock(bundle.run_dir(), |cap| {
        bundle.write_graph_unlocked(cap, &graph)
    });
    assert!(
        result.is_err(),
        "write_graph must reject oversized node_key"
    );
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("node_key length"),
        "error should mention node_key length: {err_msg}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn write_graph_accepts_node_with_execution_hint() {
    let base = temp_dir("write_graph_accepts_execution_hint");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([55u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let mut graph = GraphV1::default();
    graph.nodes.push(NodeV1 {
        node_key: "prep/hinted".to_string(),
        node_id: None,
        op_kind: OpKind::Data,
        op_type: "validate".to_string(),
        inputs: vec![],
        outputs: vec![],
        params: CanonParams::new(),
        code_ref: None,
        unsafe_surface: false,
        execution_trust: ExecutionTrust::Core,
        node_def_hash: None,
        execution_hint: Some(ExecutionHint {
            preferred_profile: Some(PreferredProfile::EdgeStd),
            device_affinity: Some(DeviceAffinity::Coordinator),
            memory_budget_bytes: Some(65_536),
        }),
        cache_policy: None,
        materialization_policy: None,
        resources: None,
        op_hash: None,
    });

    with_lock(bundle.run_dir(), |cap| {
        bundle.write_graph_unlocked(cap, &graph)
    })
    .expect("execution_hint should be accepted on write path");
    let on_disk: GraphV1 = read_json(&bundle.run_dir().join("graph.json")).unwrap();
    assert_eq!(on_disk.nodes.len(), 1);
    assert!(on_disk.nodes[0].execution_hint.is_some());

    let _ = fs::remove_dir_all(&base);
}

// -------------------------------------------------------------------------
// DataOpsSession invariant tests
// -------------------------------------------------------------------------

fn make_source_node(key: &str) -> NodeV1 {
    NodeV1 {
        node_key: key.to_string(),
        node_id: None,
        op_kind: OpKind::Data,
        op_type: "ingest".to_string(),
        inputs: vec![],
        outputs: vec![],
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
    }
}

fn make_transform_node(
    key: &str,
    input_keys: &[&str],
    output_keys: &[&str],
    trust: ExecutionTrust,
) -> NodeV1 {
    NodeV1 {
        node_key: key.to_string(),
        node_id: None,
        op_kind: OpKind::Data,
        op_type: "transform".to_string(),
        inputs: input_keys
            .iter()
            .map(|k| AssetRefV1 {
                asset_key: k.to_string(),
                fingerprint: None,
            })
            .collect(),
        outputs: output_keys
            .iter()
            .map(|k| AssetRefV1 {
                asset_key: k.to_string(),
                fingerprint: None,
            })
            .collect(),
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

#[test]
fn materialize_multi_output_is_all_or_nothing_on_write_failure() {
    let base = temp_dir("materialize_all_or_nothing_failure");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([14u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/raw".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/raw");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Force write-path failure before any staged commit can complete.
    let registry_updates_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("registry_updates.ndjson");
    fs::remove_file(&registry_updates_path).unwrap();
    fs::create_dir_all(&registry_updates_path).unwrap();

    let node = make_transform_node(
        "transform/fanout",
        &["dataset://ns/raw"],
        &["dataset://ns/out_a", "dataset://ns/out_b"],
        ExecutionTrust::Core,
    );
    let err = session
        .materialize_node_outputs(
            &node,
            &[
                OutputSpec {
                    asset_key: "dataset://ns/out_a".to_string(),
                    schema: None,
                    rows: Some(1),
                    bytes: Some(1),
                },
                OutputSpec {
                    asset_key: "dataset://ns/out_b".to_string(),
                    schema: None,
                    rows: Some(1),
                    bytes: Some(1),
                },
            ],
            1000,
            CacheDecisionV0::Miss,
            1,
        )
        .expect_err("write failure should bubble");
    assert!(
        err.to_string().contains("Is a directory")
            || err.to_string().contains("is a directory")
            || err.kind() == io::ErrorKind::PermissionDenied
            || err.kind() == io::ErrorKind::Other
    );
    assert!(session.fingerprint("dataset://ns/out_a").is_none());
    assert!(session.fingerprint("dataset://ns/out_b").is_none());

    let materializations = fs::read_to_string(
        sink.bundle()
            .run_dir()
            .join("datasets")
            .join("materializations.ndjson"),
    )
    .unwrap();
    assert!(
        materializations.trim().is_empty(),
        "no partial materialization lines should be persisted when first staged write fails"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn materialize_failure_preserves_in_memory_session_state() {
    let base = temp_dir("materialize_failure_preserves_state");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([15u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/raw".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/raw");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();
    let source_fp_before = session.fingerprint("dataset://ns/raw").unwrap().to_string();

    let registry_updates_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("registry_updates.ndjson");
    fs::remove_file(&registry_updates_path).unwrap();
    fs::create_dir_all(&registry_updates_path).unwrap();

    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    let failed = session.materialize_node_outputs(
        &node,
        &[OutputSpec {
            asset_key: "dataset://ns/clean".to_string(),
            schema: None,
            rows: Some(1),
            bytes: Some(1),
        }],
        2000,
        CacheDecisionV0::Miss,
        2,
    );
    assert!(failed.is_err());
    assert_eq!(
        session.fingerprint("dataset://ns/raw"),
        Some(source_fp_before.as_str())
    );
    assert!(session.fingerprint("dataset://ns/clean").is_none());

    // Restore write path and verify the same session can continue safely.
    fs::remove_dir_all(&registry_updates_path).unwrap();
    fs::File::create(&registry_updates_path).unwrap();
    session
        .materialize_node_outputs(
            &node,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(1),
                bytes: Some(1),
            }],
            3000,
            CacheDecisionV0::Miss,
            3,
        )
        .unwrap();
    assert!(session.fingerprint("dataset://ns/clean").is_some());
    assert_eq!(
        session.fingerprint("dataset://ns/raw"),
        Some(source_fp_before.as_str())
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn fingerprint_changes_when_node_def_changes() {
    let base = temp_dir("fp_changes_node_def");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([10u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest1 = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source.clone(),
            None,
            &ingest1,
        )
        .unwrap();
    let fp1 = session.fingerprint("dataset://ns/raw").unwrap().to_string();

    // Register same source with different ingest node (different params)
    let mut ingest2 = make_source_node("ingest/v2");
    ingest2
        .params
        .insert("delimiter".to_string(), CanonValue::Str(",".to_string()));

    // Create new session to simulate different parse options
    let bundle2 = create_bundle(
        temp_dir("fp_changes_node_def2"),
        RunId::from_bytes([11u8; 16]),
    )
    .unwrap();
    let sink2 =
        Arc::new(RunArtifactSink::new_locked(bundle2, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session2 = DataOpsSession::new(Arc::clone(&sink2));
    session2
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest2,
        )
        .unwrap();
    let fp2 = session2
        .fingerprint("dataset://ns/raw")
        .unwrap()
        .to_string();

    assert_ne!(
        fp1, fp2,
        "fingerprint should change when ingest node changes"
    );
    assert_eq!(fp1.len(), 64, "fingerprint should be 64-char hex");
    assert_eq!(fp2.len(), 64, "fingerprint should be 64-char hex");

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn fingerprint_changes_when_upstream_changes() {
    let base = temp_dir("fp_changes_upstream");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([20u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register two different sources
    let source1 = SourceDescriptorV0 {
        uri: "s3://bucket/data1".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let source2 = SourceDescriptorV0 {
        uri: "s3://bucket/data2".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw1",
            TrustClass::Trusted,
            source1,
            None,
            &ingest,
        )
        .unwrap();
    session
        .register_source(
            "dataset://ns/raw2",
            TrustClass::Trusted,
            source2,
            None,
            &ingest,
        )
        .unwrap();

    // Transform with raw1 as input
    let transform = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw1"],
        &["dataset://ns/clean_a"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/clean_a".to_string(),
                schema: None,
                rows: Some(100),
                bytes: Some(1000),
            }],
            1000,
            false,
            50,
        )
        .unwrap();
    let fp_a = session
        .fingerprint("dataset://ns/clean_a")
        .unwrap()
        .to_string();

    // Transform with raw2 as input (same transform node, different upstream)
    let transform2 = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw2"],
        &["dataset://ns/clean_b"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform2,
            &[OutputSpec {
                asset_key: "dataset://ns/clean_b".to_string(),
                schema: None,
                rows: Some(100),
                bytes: Some(1000),
            }],
            1001,
            false,
            50,
        )
        .unwrap();
    let fp_b = session
        .fingerprint("dataset://ns/clean_b")
        .unwrap()
        .to_string();

    assert_ne!(
        fp_a, fp_b,
        "fingerprint should change when upstream changes"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn multi_output_fingerprints_unique() {
    let base = temp_dir("multi_output_fp_unique");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([25u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Single node producing TWO outputs with SAME schema (None)
    let transform = make_transform_node(
        "transform/split",
        &["dataset://ns/raw"],
        &["dataset://ns/left", "dataset://ns/right"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[
                OutputSpec {
                    asset_key: "dataset://ns/left".to_string(),
                    schema: None,
                    rows: Some(50),
                    bytes: Some(500),
                },
                OutputSpec {
                    asset_key: "dataset://ns/right".to_string(),
                    schema: None,
                    rows: Some(50),
                    bytes: Some(500),
                },
            ],
            1000,
            false,
            50,
        )
        .unwrap();

    let fp_left = session
        .fingerprint("dataset://ns/left")
        .unwrap()
        .to_string();
    let fp_right = session
        .fingerprint("dataset://ns/right")
        .unwrap()
        .to_string();

    assert_ne!(
        fp_left, fp_right,
        "multi-output fingerprints should be unique even with same schema"
    );
    assert_eq!(fp_left.len(), 64, "fingerprint should be 64-char hex");
    assert_eq!(fp_right.len(), 64, "fingerprint should be 64-char hex");

    let _ = fs::remove_dir_all(&base);
}
#[test]
fn lineage_dedupes_repeated_edges() {
    let base = temp_dir("lineage_dedupe");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([30u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Materialize same output twice
    let transform = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(100),
                bytes: Some(1000),
            }],
            1000,
            false,
            50,
        )
        .unwrap();
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(100),
                bytes: Some(1000),
            }],
            2000,
            true,
            10,
        )
        .unwrap();

    // Read lineage.json and check edge count
    let lineage_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("lineage.json");
    let lineage: DatasetLineageV1 = read_json(&lineage_path).unwrap();

    // Should have exactly one edge (deduped)
    assert_eq!(
        lineage.edges.len(),
        1,
        "lineage should dedupe repeated edges"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn snapshot_determinism() {
    let base = temp_dir("snapshot_determinism");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([40u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source and transform
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let transform = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(100),
                bytes: Some(1000),
            }],
            1000,
            false,
            50,
        )
        .unwrap();

    // Read registry.json contents
    let registry_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("registry.json");
    let content1 = fs::read_to_string(&registry_path).unwrap();

    // Flush again (no state change)
    session.finalize().unwrap();
    let content2 = fs::read_to_string(&registry_path).unwrap();

    assert_eq!(
        content1, content2,
        "registry.json should be byte-identical on repeated flush"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn trust_propagates_from_untrusted_input() {
    let base = temp_dir("trust_untrusted_input");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([50u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register UNTRUSTED source
    let source = SourceDescriptorV0 {
        uri: "http://external/data".to_string(),
        content_type: "application/json".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/external");
    session
        .register_source(
            "dataset://ns/external",
            TrustClass::Untrusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Core node reading untrusted input -> output should be Untrusted
    let transform = make_transform_node(
        "transform/process",
        &["dataset://ns/external"],
        &["dataset://ns/processed"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/processed".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1000,
            false,
            10,
        )
        .unwrap();

    // Read registry and check output trust
    let registry_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("registry.json");
    let registry: DatasetRegistryV1 = read_json(&registry_path).unwrap();

    let output = registry
        .datasets
        .iter()
        .find(|d| d.asset_key == "dataset://ns/processed")
        .unwrap();
    assert!(
        matches!(output.trust, TrustClass::Untrusted),
        "output should be Untrusted when input is Untrusted"
    );

    // Check materialization unsafe_surface
    let mat_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("materializations.ndjson");
    let content = fs::read_to_string(&mat_path).unwrap();
    assert!(
        content.contains("\"unsafe_surface\":true"),
        "materialization should have unsafe_surface=true"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn unsafe_reasons_include_untrusted_input() {
    let base = temp_dir("unsafe_reasons_untrusted_input");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([51u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "http://external/data".to_string(),
        content_type: "application/json".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/external");
    session
        .register_source(
            "dataset://ns/external",
            TrustClass::Untrusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let transform = make_transform_node(
        "transform/process",
        &["dataset://ns/external"],
        &["dataset://ns/processed"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/processed".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1000,
            false,
            10,
        )
        .unwrap();

    let mat_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("materializations.ndjson");
    let content = fs::read_to_string(&mat_path).unwrap();
    let rows: Vec<MaterializationRecordCompat> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let row = rows[0].clone().into_v2();

    assert!(row.unsafe_surface, "untrusted input should mark unsafe");
    assert!(
        row.unsafe_reasons.contains(&UnsafeReasonV0::UntrustedInput),
        "unsafe reasons should include UntrustedInput"
    );
    assert!(
        !row.unsafe_reasons
            .contains(&UnsafeReasonV0::UnsafeExtension),
        "core execution should not include UnsafeExtension reason"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn trust_propagates_from_unsafe_extension() {
    let base = temp_dir("trust_unsafe_extension");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([60u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register TRUSTED source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/s3");
    session
        .register_source(
            "dataset://ns/trusted",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // UnsafeExtension node -> output should be Untrusted
    let transform = make_transform_node(
        "transform/custom",
        &["dataset://ns/trusted"],
        &["dataset://ns/custom_out"],
        ExecutionTrust::UnsafeExtension,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/custom_out".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1000,
            false,
            10,
        )
        .unwrap();

    // Read registry and check output trust
    let registry_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("registry.json");
    let registry: DatasetRegistryV1 = read_json(&registry_path).unwrap();

    let output = registry
        .datasets
        .iter()
        .find(|d| d.asset_key == "dataset://ns/custom_out")
        .unwrap();
    assert!(
        matches!(output.trust, TrustClass::Untrusted),
        "output should be Untrusted when execution_trust is UnsafeExtension"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn unsafe_reasons_include_unsafe_extension() {
    let base = temp_dir("unsafe_reasons_unsafe_extension");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([61u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/s3");
    session
        .register_source(
            "dataset://ns/trusted",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let transform = make_transform_node(
        "transform/custom",
        &["dataset://ns/trusted"],
        &["dataset://ns/custom_out"],
        ExecutionTrust::UnsafeExtension,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/custom_out".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1000,
            false,
            10,
        )
        .unwrap();

    let mat_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("materializations.ndjson");
    let content = fs::read_to_string(&mat_path).unwrap();
    let rows: Vec<MaterializationRecordCompat> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let row = rows[0].clone().into_v2();

    assert!(row.unsafe_surface, "unsafe extension should mark unsafe");
    assert!(
        row.unsafe_reasons
            .contains(&UnsafeReasonV0::UnsafeExtension),
        "unsafe reasons should include UnsafeExtension"
    );
    assert!(
        !row.unsafe_reasons.contains(&UnsafeReasonV0::UntrustedInput),
        "trusted input should not include UntrustedInput reason"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn untrusted_transform_audit_adds_unsafe_extension_reason() {
    let base = temp_dir("unsafe_reasons_transform_audit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([62u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/s3");
    session
        .register_source(
            "dataset://ns/trusted",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    session.record_transform_applied(&TransformAuditV0 {
        transform_name: "dp_clip".to_string(),
        core_trusted: false,
        round_id: 1,
    });

    let transform = make_transform_node(
        "transform/core_with_transform",
        &["dataset://ns/trusted"],
        &["dataset://ns/out"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/out".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1000,
            false,
            10,
        )
        .unwrap();

    let mat_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("materializations.ndjson");
    let content = fs::read_to_string(&mat_path).unwrap();
    let rows: Vec<MaterializationRecordCompat> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let row = rows[0].clone().into_v2();

    assert!(row.unsafe_surface);
    assert!(row
        .unsafe_reasons
        .contains(&UnsafeReasonV0::UnsafeExtension));
    assert_eq!(row.applied_transforms.len(), 1);
    assert_eq!(row.applied_transforms[0].transform_name, "dp_clip");
    assert!(!row.applied_transforms[0].core_trusted);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn source_descriptor_rejects_oversized_uri() {
    let base = temp_dir("source_descriptor_oversized_uri");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([62u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: format!("s3://bucket/{}", "a".repeat(MAX_SOURCE_URI_LEN + 1)),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/s3");

    let err = session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .expect_err("oversized uri should be rejected");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(
        err.to_string().contains("uri too long"),
        "error should mention uri length violation: {}",
        err
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn source_descriptor_rejects_oversized_etag_or_version() {
    let base = temp_dir("source_descriptor_oversized_etag");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([63u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/path".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: Some("v".repeat(MAX_ETAG_OR_VERSION_LEN + 1)),
    };
    let ingest = make_source_node("ingest/s3");

    let err = session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .expect_err("oversized etag_or_version should be rejected");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(
        err.to_string().contains("etag_or_version too long"),
        "error should mention etag_or_version length violation: {}",
        err
    );

    let _ = fs::remove_dir_all(&base);
}

// ── Phase 3A: Emitter Correctness Gate tests ────────────────────

#[test]
fn materialize_fails_on_missing_input_asset() {
    let base = temp_dir("missing_input");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([70u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Do NOT register "dataset://ns/raw" — it's missing from registry
    let transform = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    let result = session.materialize_node_outputs(
        &transform,
        &[OutputSpec {
            asset_key: "dataset://ns/clean".to_string(),
            schema: None,
            rows: Some(100),
            bytes: Some(1000),
        }],
        1000,
        false,
        50,
    );

    assert!(result.is_err(), "should fail on missing input asset");
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("missing input asset"),
        "error should mention missing input: {err_msg}"
    );
    assert!(
        err_msg.contains("dataset://ns/raw"),
        "error should name the missing asset: {err_msg}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn materialize_fails_on_invalid_input_fingerprint_hex() {
    let base = temp_dir("invalid_input_fingerprint");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([71u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source, then intentionally corrupt fingerprint.
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();
    session
        .test_registry_entry_mut("dataset://ns/raw")
        .expect("test setup must register dataset://ns/raw")
        .fingerprint_v0 = "zzzz".to_string();

    let transform = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    let result = session.materialize_node_outputs(
        &transform,
        &[OutputSpec {
            asset_key: "dataset://ns/clean".to_string(),
            schema: None,
            rows: Some(100),
            bytes: Some(1000),
        }],
        1000,
        false,
        50,
    );

    assert!(result.is_err(), "should fail on invalid input fingerprint");
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("invalid fingerprint"),
        "error should mention invalid fingerprint: {err_msg}"
    );
    assert!(
        err_msg.contains("dataset://ns/raw"),
        "error should name the invalid input asset: {err_msg}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn lineage_uses_pre_mutation_input_fingerprint_for_in_place_transform() {
    // Verify that lineage edges reference the INPUT fingerprint from BEFORE
    // the output was inserted into the registry. This prevents corruption
    // when an output asset_key matches an input asset_key (re-materialization).
    let base = temp_dir("lineage_premutation");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([72u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Capture the source fingerprint BEFORE transform
    let source_fp = session.fingerprint("dataset://ns/raw").unwrap().to_string();

    // In-place transform: raw -> raw
    let transform = make_transform_node(
        "transform/recompute_raw",
        &["dataset://ns/raw"],
        &["dataset://ns/raw"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/raw".to_string(),
                schema: None,
                rows: Some(100),
                bytes: Some(1000),
            }],
            1000,
            false,
            50,
        )
        .unwrap();

    // Read lineage and verify input fingerprint matches the pre-mutation source fp
    let lineage_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("lineage.json");
    let lineage: DatasetLineageV1 = read_json(&lineage_path).unwrap();

    assert_eq!(lineage.edges.len(), 1, "should have exactly one edge");
    assert_eq!(
        lineage.edges[0].input_fingerprint_v0, source_fp,
        "lineage input fingerprint must reference pre-mutation state"
    );
    assert_ne!(
        lineage.edges[0].output_fingerprint_v0, source_fp,
        "in-place transform output fingerprint should reflect new materialization state"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn materialize_rejects_output_not_declared_in_node() {
    let base = temp_dir("undeclared_output");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([73u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Node declares output "dataset://ns/clean" but we try to materialize "dataset://ns/WRONG"
    let transform = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    let result = session.materialize_node_outputs(
        &transform,
        &[OutputSpec {
            asset_key: "dataset://ns/WRONG".to_string(),
            schema: None,
            rows: Some(10),
            bytes: Some(100),
        }],
        1000,
        false,
        50,
    );

    assert!(result.is_err(), "should reject undeclared output");
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("not declared"),
        "error should mention not declared: {err_msg}"
    );
    assert!(
        err_msg.contains("dataset://ns/WRONG"),
        "error should name the undeclared output: {err_msg}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn materialize_rejects_missing_declared_node_output() {
    let base = temp_dir("missing_declared_output");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([74u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Node declares two outputs; materialization provides only one.
    let transform = make_transform_node(
        "transform/split",
        &["dataset://ns/raw"],
        &["dataset://ns/out_a", "dataset://ns/out_b"],
        ExecutionTrust::Core,
    );
    let result = session.materialize_node_outputs(
        &transform,
        &[OutputSpec {
            asset_key: "dataset://ns/out_a".to_string(),
            schema: None,
            rows: Some(10),
            bytes: Some(100),
        }],
        1000,
        false,
        50,
    );

    assert!(
        result.is_err(),
        "should reject missing declared node output"
    );
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("missing declared node output"),
        "error should mention missing declared output: {err_msg}"
    );
    assert!(
        err_msg.contains("dataset://ns/out_b"),
        "error should identify missing output key: {err_msg}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn materialize_rejects_duplicate_output_asset_keys() {
    let base = temp_dir("duplicate_output");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([75u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Node declares output A, but OutputSpec has A twice (duplicate)
    let transform = make_transform_node(
        "transform/dup",
        &["dataset://ns/raw"],
        &["dataset://ns/out"],
        ExecutionTrust::Core,
    );
    let result = session.materialize_node_outputs(
        &transform,
        &[
            OutputSpec {
                asset_key: "dataset://ns/out".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            },
            OutputSpec {
                asset_key: "dataset://ns/out".to_string(),
                schema: None,
                rows: Some(20),
                bytes: Some(200),
            },
        ],
        1000,
        false,
        50,
    );

    assert!(result.is_err(), "should reject duplicate output keys");
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("duplicate"),
        "error should mention duplicate: {err_msg}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn materialize_rejects_duplicate_declared_node_outputs() {
    let base = temp_dir("duplicate_declared_output");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([76u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Node declares duplicate output keys.
    let mut transform = make_transform_node(
        "transform/dup_declared",
        &["dataset://ns/raw"],
        &["dataset://ns/out"],
        ExecutionTrust::Core,
    );
    transform
        .outputs
        .push(swarm_torch_core::run_graph::AssetRefV1 {
            asset_key: "dataset://ns/out".to_string(),
            fingerprint: None,
        });

    let result = session.materialize_node_outputs(
        &transform,
        &[OutputSpec {
            asset_key: "dataset://ns/out".to_string(),
            schema: None,
            rows: Some(10),
            bytes: Some(100),
        }],
        1000,
        false,
        50,
    );

    assert!(
        result.is_err(),
        "should reject duplicate declared output keys in node.outputs"
    );
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("duplicate node output asset_key"),
        "error should mention duplicate declared outputs: {err_msg}"
    );

    let _ = fs::remove_dir_all(&base);
}

// ── Phase 3: Cache-Hit Detection tests ──────────────────────────

#[test]
fn predict_err_on_missing_input() {
    let base = temp_dir("predict_missing");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([80u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let session = DataOpsSession::new(Arc::clone(&sink));

    // Node has an input that isn't registered
    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/missing"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    let result = session.predict(
        &node,
        &[OutputSpecCore {
            asset_key: "dataset://ns/clean".to_string(),
            schema: None,
        }],
    );

    assert!(result.is_err(), "predict should fail on missing input");
    match result.unwrap_err() {
        PredictError::MissingInput(key) => {
            assert_eq!(key, "dataset://ns/missing");
        }
        other => panic!("expected MissingInput, got {:?}", other),
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn predict_err_on_output_contract_violation() {
    let base = temp_dir("predict_output_contract");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([83u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Node declares output out_a, but prediction asks for out_b.
    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/out_a"],
        ExecutionTrust::Core,
    );
    let result = session.predict(
        &node,
        &[OutputSpecCore {
            asset_key: "dataset://ns/out_b".to_string(),
            schema: None,
        }],
    );

    assert!(
        result.is_err(),
        "predict should fail on output contract violation"
    );
    match result.unwrap_err() {
        PredictError::OutputContract(msg) => {
            assert!(
                msg.contains("not declared"),
                "error should mention undeclared output: {msg}"
            );
            assert!(
                msg.contains("dataset://ns/out_b"),
                "error should include output key: {msg}"
            );
        }
        other => panic!("expected OutputContract, got {:?}", other),
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn schema_aware_prediction_matches_materialization() {
    // Predict fingerprints then materialize — they must agree.
    let base = temp_dir("predict_matches_mat");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([81u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );

    // Predict (schema=None)
    let predicted = session
        .predict(
            &node,
            &[OutputSpecCore {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
            }],
        )
        .unwrap();

    assert_eq!(predicted.len(), 1);
    let predicted_fp = &predicted[0].fingerprint_v0;

    // Before materialization: no cache hit
    assert!(
        !session.is_cache_hit("dataset://ns/clean", predicted_fp),
        "should not be a cache hit before materialization"
    );

    // Materialize with the same node + outputs (schema=None)
    session
        .materialize_node_outputs(
            &node,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(100),
                bytes: Some(1000),
            }],
            1000,
            false,
            50,
        )
        .unwrap();

    // After materialization: fingerprints must match
    let actual_fp = session
        .fingerprint("dataset://ns/clean")
        .unwrap()
        .to_string();
    assert_eq!(
        *predicted_fp, actual_fp,
        "predicted fingerprint must match materialized fingerprint"
    );

    // Now it IS a cache hit
    assert!(
        session.is_cache_hit("dataset://ns/clean", predicted_fp),
        "should be a cache hit after materialization"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn cache_hit_is_asset_key_scoped() {
    let base = temp_dir("cache_hit_scoped");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([82u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    // Register source
    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    // Materialize output A
    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/out_a"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &node,
            &[OutputSpec {
                asset_key: "dataset://ns/out_a".to_string(),
                schema: None,
                rows: Some(100),
                bytes: Some(1000),
            }],
            1000,
            false,
            50,
        )
        .unwrap();

    let fp_a = session
        .fingerprint("dataset://ns/out_a")
        .unwrap()
        .to_string();

    // Asset A's fingerprint is NOT a cache hit for asset B
    assert!(
        !session.is_cache_hit("dataset://ns/out_b", &fp_a),
        "cache hit must be scoped by asset_key, not just fingerprint"
    );

    // But it IS for asset A
    assert!(
        session.is_cache_hit("dataset://ns/out_a", &fp_a),
        "same asset_key + same fingerprint should be a cache hit"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn materialization_v2_includes_input_provenance() {
    let base = temp_dir("mat_v2_input_provenance");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([90u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();
    let in_fp = session.fingerprint("dataset://ns/raw").unwrap().to_string();

    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &node,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(12),
                bytes: Some(345),
            }],
            1000,
            false,
            25,
        )
        .unwrap();

    let mat_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("materializations.ndjson");
    let content = fs::read_to_string(&mat_path).unwrap();
    let rows: Vec<MaterializationRecordCompat> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();

    assert_eq!(rows.len(), 1, "expected one materialization row");
    let row_v2 = rows[0].clone().into_v2();
    assert_eq!(row_v2.schema_version, MATERIALIZATION_SCHEMA_V2);
    assert_eq!(
        row_v2.input_asset_keys,
        vec!["dataset://ns/raw".to_string()],
        "v2 row must include input asset keys"
    );
    assert_eq!(
        row_v2.input_fingerprints_v0,
        vec![in_fp],
        "v2 row must include input fingerprints"
    );
    assert_eq!(row_v2.op_type, "transform");
    assert_eq!(row_v2.status, MaterializationStatusV0::Ok);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn cache_hit_is_derived_from_cache_decision() {
    let base = temp_dir("cache_hit_derived_from_decision");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([91u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let node = make_transform_node(
        "transform/cache",
        &["dataset://ns/raw"],
        &["dataset://ns/out_a", "dataset://ns/out_b"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &node,
            &[
                OutputSpec {
                    asset_key: "dataset://ns/out_a".to_string(),
                    schema: None,
                    rows: Some(1),
                    bytes: Some(1),
                },
                OutputSpec {
                    asset_key: "dataset://ns/out_b".to_string(),
                    schema: None,
                    rows: Some(1),
                    bytes: Some(1),
                },
            ],
            1000,
            true,
            5,
        )
        .unwrap();

    let mat_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("materializations.ndjson");
    let content = fs::read_to_string(&mat_path).unwrap();
    let rows: Vec<_> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str::<MaterializationRecordCompat>(line)
                .unwrap()
                .into_v2()
        })
        .collect();

    assert_eq!(rows.len(), 2);
    for row in rows {
        assert_eq!(row.cache_decision, CacheDecisionV0::Hit);
        assert_eq!(row.cache_hit, Some(true));
        assert!(
            row.cache_key_v0.as_ref().is_some_and(|v| v.len() == 64),
            "cache_key_v0 should be a 64-char hex digest"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn cache_key_v0_stable_for_same_inputs() {
    let node = make_transform_node(
        "transform/cache_key",
        &["dataset://ns/raw"],
        &["dataset://ns/out"],
        ExecutionTrust::Core,
    );
    let upstream = vec![[7u8; 32], [11u8; 32]];
    let k1 = cache_key_v0(&node, &upstream, "core");
    let k2 = cache_key_v0(&node, &upstream, "core");
    assert_eq!(k1, k2, "cache_key_v0 must be deterministic");
}

#[test]
fn cache_key_v0_changes_when_input_fingerprint_changes() {
    let node = make_transform_node(
        "transform/cache_key_change",
        &["dataset://ns/raw"],
        &["dataset://ns/out"],
        ExecutionTrust::Core,
    );
    let a = vec![[7u8; 32], [11u8; 32]];
    let b = vec![[8u8; 32], [11u8; 32]];
    let k1 = cache_key_v0(&node, &a, "core");
    let k2 = cache_key_v0(&node, &b, "core");
    assert_ne!(
        k1, k2,
        "cache_key_v0 must change when upstream fingerprints change"
    );
}

#[test]
fn registry_updates_log_replays_to_snapshot_equivalence() {
    let base = temp_dir("registry_updates_replay_equivalence");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([101u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session =
        DataOpsSession::with_profile(Arc::clone(&sink), SnapshotProfile::streaming(2));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: Some("v1".to_string()),
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let clean = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &clean,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1000,
            false,
            10,
        )
        .unwrap();

    // In-place rewrite to ensure replay handles "latest wins" by asset key.
    let rewrite = make_transform_node(
        "transform/rewrite",
        &["dataset://ns/clean"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &rewrite,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(120),
            }],
            2000,
            false,
            12,
        )
        .unwrap();

    session.finalize().unwrap();

    let snapshot: DatasetRegistryV1 = read_json(
        &sink
            .bundle()
            .run_dir()
            .join("datasets")
            .join("registry.json"),
    )
    .unwrap();
    let updates: Vec<DatasetEntryV1> = fs::read_to_string(
        sink.bundle()
            .run_dir()
            .join("datasets")
            .join("registry_updates.ndjson"),
    )
    .unwrap()
    .lines()
    .filter(|line| !line.trim().is_empty())
    .map(|line| serde_json::from_str::<DatasetEntryV1>(line).unwrap())
    .collect();

    let mut replayed = BTreeMap::new();
    for entry in updates {
        replayed.insert(entry.asset_key.clone(), entry);
    }
    let mut snapshot_map = BTreeMap::new();
    for entry in snapshot.datasets {
        snapshot_map.insert(entry.asset_key.clone(), entry);
    }

    assert_eq!(
        replayed, snapshot_map,
        "replayed registry updates must match compacted snapshot"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn lineage_updates_log_replays_to_snapshot_equivalence() {
    let base = temp_dir("lineage_updates_replay_equivalence");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([102u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session =
        DataOpsSession::with_profile(Arc::clone(&sink), SnapshotProfile::streaming(3));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &node,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1000,
            false,
            10,
        )
        .unwrap();
    // Same transform/output again: should dedupe lineage edges.
    session
        .materialize_node_outputs(
            &node,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            2000,
            false,
            10,
        )
        .unwrap();

    session.finalize().unwrap();

    let snapshot: DatasetLineageV1 = read_json(
        &sink
            .bundle()
            .run_dir()
            .join("datasets")
            .join("lineage.json"),
    )
    .unwrap();
    let updates: Vec<LineageEdgeV1> = fs::read_to_string(
        sink.bundle()
            .run_dir()
            .join("datasets")
            .join("lineage_edges.ndjson"),
    )
    .unwrap()
    .lines()
    .filter(|line| !line.trim().is_empty())
    .map(|line| serde_json::from_str::<LineageEdgeV1>(line).unwrap())
    .collect();

    let mut replayed = BTreeMap::new();
    for edge in updates {
        let key = (
            edge.input_fingerprint_v0.clone(),
            edge.output_fingerprint_v0.clone(),
            edge.node_id.to_string(),
        );
        replayed.insert(key, edge);
    }
    let mut snapshot_map = BTreeMap::new();
    for edge in snapshot.edges {
        let key = (
            edge.input_fingerprint_v0.clone(),
            edge.output_fingerprint_v0.clone(),
            edge.node_id.to_string(),
        );
        snapshot_map.insert(key, edge);
    }

    assert_eq!(
        replayed, snapshot_map,
        "replayed lineage updates must match compacted snapshot"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn streaming_profile_defers_snapshot_rewrite_until_interval() {
    let base = temp_dir("streaming_profile_defers_snapshot");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([103u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session =
        DataOpsSession::with_profile(Arc::clone(&sink), SnapshotProfile::streaming(2));

    let registry_path = sink
        .bundle()
        .run_dir()
        .join("datasets")
        .join("registry.json");
    let before = fs::read_to_string(&registry_path).unwrap();

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let after_first = fs::read_to_string(&registry_path).unwrap();
    assert_eq!(
        before, after_first,
        "streaming profile should defer snapshot rewrite before interval"
    );

    let updates = fs::read_to_string(
        sink.bundle()
            .run_dir()
            .join("datasets")
            .join("registry_updates.ndjson"),
    )
    .unwrap();
    assert_eq!(
        updates
            .lines()
            .filter(|line| !line.trim().is_empty())
            .count(),
        1,
        "first mutation should still append one registry update"
    );

    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &node,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(1),
                bytes: Some(1),
            }],
            1000,
            false,
            1,
        )
        .unwrap();

    let after_second: DatasetRegistryV1 = read_json(&registry_path).unwrap();
    assert!(
        after_second.datasets.len() >= 2,
        "second mutation should trigger snapshot compaction at interval=2"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn strict_profile_updates_manifest_on_each_write() {
    let base = temp_dir("strict_profile_manifest_always");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([104u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let profile = ArtifactWriteProfile {
        snapshot_profile: SnapshotProfile::strict(),
        manifest_policy: ManifestRefreshPolicy::Always,
    };
    let sink = Arc::new(
        RunArtifactSink::with_profile_locked(bundle, profile, LockAcquisitionPolicy::FailFast)
            .unwrap(),
    );
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/data".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: None,
    };
    let ingest = make_source_node("ingest/v1");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    assert!(
        sink.validate_manifest().is_ok(),
        "manifest should refresh after each write under Always policy"
    );

    let node = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &node,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(1),
                bytes: Some(1),
            }],
            1000,
            false,
            1,
        )
        .unwrap();

    assert!(
        sink.validate_manifest().is_ok(),
        "manifest should remain valid mid-run under Always policy"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn manifest_interval_policy_refreshes_after_n_writes() {
    let base = temp_dir("manifest_interval_policy");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([105u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let profile = ArtifactWriteProfile {
        snapshot_profile: SnapshotProfile::strict(),
        manifest_policy: ManifestRefreshPolicy::IntervalN(2),
    };
    let sink =
        RunArtifactSink::with_profile_locked(bundle, profile, LockAcquisitionPolicy::FailFast)
            .unwrap();

    let event = EventRecord {
        schema_version: 1,
        trace_id: TraceId::from_bytes([1u8; 16]),
        span_id: None,
        name: "event/a".to_string(),
        ts_unix_nanos: 1000,
        attrs: AttrMap::new(),
    };
    sink.append_event(&event).unwrap();
    assert!(
        sink.validate_manifest().is_err(),
        "manifest should be stale after first write when interval is 2"
    );

    let event_b = EventRecord {
        schema_version: 1,
        trace_id: TraceId::from_bytes([1u8; 16]),
        span_id: None,
        name: "event/b".to_string(),
        ts_unix_nanos: 2000,
        attrs: AttrMap::new(),
    };
    sink.append_event(&event_b).unwrap();
    assert!(
        sink.validate_manifest().is_ok(),
        "manifest should refresh after second write when interval is 2"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn artifact_pipeline_smoke_after_artifacts_module_split() {
    let base = temp_dir("artifact_pipeline_smoke_split");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([106u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/raw.parquet".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: Some("v1".to_string()),
    };
    let ingest = make_source_node("ingest/raw");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let transform = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1_000,
            false,
            5,
        )
        .unwrap();

    session.finalize().unwrap();
    sink.validate_manifest().unwrap();
    assert!(
        sink.bundle()
            .run_dir()
            .join("datasets")
            .join("materializations.ndjson")
            .exists(),
        "materializations.ndjson should exist after smoke pipeline"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn materialization_schema_stable_after_artifacts_module_split() {
    let base = temp_dir("materialization_schema_stable_split");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([107u8; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let sink =
        Arc::new(RunArtifactSink::new_locked(bundle, LockAcquisitionPolicy::FailFast).unwrap());
    let mut session = DataOpsSession::new(Arc::clone(&sink));

    let source = SourceDescriptorV0 {
        uri: "s3://bucket/raw.parquet".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
        etag_or_version: Some("v1".to_string()),
    };
    let ingest = make_source_node("ingest/raw");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            source,
            None,
            &ingest,
        )
        .unwrap();

    let transform = make_transform_node(
        "transform/clean",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::Core,
    );
    session
        .materialize_node_outputs(
            &transform,
            &[OutputSpec {
                asset_key: "dataset://ns/clean".to_string(),
                schema: None,
                rows: Some(10),
                bytes: Some(100),
            }],
            1_000,
            false,
            5,
        )
        .unwrap();
    session.finalize().unwrap();

    let content = fs::read_to_string(
        sink.bundle()
            .run_dir()
            .join("datasets")
            .join("materializations.ndjson"),
    )
    .unwrap();
    let rows: Vec<MaterializationRecordCompat> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 1);
    let row = rows[0].clone().into_v2();
    assert_eq!(row.schema_version, MATERIALIZATION_SCHEMA_V2);
    assert_eq!(row.asset_key, "dataset://ns/clean");
    assert_eq!(row.op_type, "transform");
    assert_eq!(row.input_asset_keys, vec!["dataset://ns/raw".to_string()]);

    let _ = fs::remove_dir_all(&base);
}

// -------------------------------------------------------------------------
// Wave 10 Slice 10A (W10-02): BundleLockGuard, ManifestSignatureV1, TrustPolicy
// -------------------------------------------------------------------------

#[test]
fn bundle_lock_guard_rejects_concurrent_acquisition_with_bundle_busy() {
    let base = temp_dir("bundle_lock_contention");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0x61; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();

    let guard_1 = bundle
        .acquire_lock(LockAcquisitionPolicy::FailFast)
        .expect("first lock acquisition should succeed");
    assert!(guard_1.lock_path().exists());

    let err = BundleLockGuard::acquire(bundle.run_dir(), LockAcquisitionPolicy::FailFast)
        .expect_err("second concurrent lock acquisition must fail closed");
    assert!(
        matches!(err, BundleLockError::BundleBusy { .. }),
        "expected BundleBusy error, got: {err:?}"
    );

    drop(guard_1);
    let guard_2 = bundle
        .acquire_lock(LockAcquisitionPolicy::FailFast)
        .expect("lock acquisition after drop should succeed");
    drop(guard_2);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn validate_manifest_strict_verifies_ed25519_signature_and_rejects_tampering() {
    use swarm_torch_core::crypto::KeyPair;

    let base = temp_dir("manifest_strict_signature");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0x62; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let signer = KeyPair::from_seed([0x77; 32]).unwrap();
    let untrusted = KeyPair::from_seed([0x88; 32]).unwrap();

    let signed_manifest =
        finalize_signed(&bundle, &signer).expect("signing manifest should succeed");
    assert!(signed_manifest.signature.is_some());

    // 1. Strict policy with signer's public key succeeds.
    let strict_ok = TrustPolicy::Strict {
        trusted_public_keys: vec![*signer.public_key()],
        expected_run_id: Some(run_id),
        min_signed_unix_nanos: Some(1),
    };
    let verified = bundle
        .verify_and_load(&strict_ok)
        .expect("strict verification with trusted signer should succeed");
    assert!(matches!(
        verified.status(),
        VerificationStatus::VerifiedStrict { .. }
    ));

    // 2. Strict policy with untrusted public key fails closed.
    let strict_untrusted = TrustPolicy::Strict {
        trusted_public_keys: vec![*untrusted.public_key()],
        expected_run_id: Some(run_id),
        min_signed_unix_nanos: None,
    };
    let err = bundle
        .verify_and_load(&strict_untrusted)
        .expect_err("untrusted signer key must be rejected");
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

    // 3. Tamper with an entry's required flag in manifest.json without re-signing -> fails closed.
    let manifest_path = bundle.run_dir().join("manifest.json");
    let mut raw_manifest: ManifestV1 = read_json(&manifest_path).unwrap();
    raw_manifest.entries[0].required = !raw_manifest.entries[0].required;
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&raw_manifest).unwrap(),
    )
    .unwrap();

    let err = bundle
        .verify_and_load(&strict_ok)
        .expect_err("tampered manifest entry must fail signature verification");
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn validate_manifest_strict_rejects_unsigned_manifest() {
    use swarm_torch_core::crypto::KeyPair;

    let base = temp_dir("manifest_strict_rejects_unsigned");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0x63; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    finalize_unsigned(&bundle).unwrap();

    let signer = KeyPair::from_seed([0x79; 32]).unwrap();
    let strict_policy = TrustPolicy::Strict {
        trusted_public_keys: vec![*signer.public_key()],
        expected_run_id: Some(run_id),
        min_signed_unix_nanos: None,
    };

    let err = bundle
        .verify_and_load(&strict_policy)
        .expect_err("unsigned manifest must be rejected under TrustPolicy::Strict");
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

    // LegacyPermissive still accepts unsigned manifest with Explicit status.
    let permissive = bundle
        .verify_and_load(&TrustPolicy::LegacyPermissive)
        .expect("LegacyPermissive should accept unsigned manifest");
    assert_eq!(
        permissive.status(),
        VerificationStatus::UnverifiedLegacyPermissive
    );

    let _ = fs::remove_dir_all(&base);
}

// -------------------------------------------------------------------------
// Wave 13 Phase 13B-2 (ST-05): Kernel Locks, Checked NDJSON, & CAS Integrity
// -------------------------------------------------------------------------

#[test]
fn st05_persistent_bundle_lock_preserves_inode_and_survives_process_crash_and_contention() {
    use std::io::{BufRead, Write};
    use std::process::{Command, Stdio};
    use std::time::Duration;

    if let Ok(run_dir) = std::env::var("SWARM_TORCH_LOCK_CHILD_RUN_DIR") {
        let _guard = BundleLockGuard::acquire(
            std::path::Path::new(&run_dir),
            LockAcquisitionPolicy::FailFast,
        )
        .expect("child process should acquire persistent .bundle.lock");
        println!("LOCKED");
        io::stdout().flush().unwrap();
        std::thread::sleep(Duration::from_secs(30));
        return;
    }

    let base = temp_dir("st05_kernel_lock_crash");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xB1; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let lock_path = bundle.run_dir().join(BUNDLE_LOCK_FILE_NAME);
    assert!(
        lock_path.exists(),
        "persistent .bundle.lock must remain on disk after RunArtifactBundle::create drops its lock"
    );

    // Pre-existing junk in unlocked .bundle.lock must be replaced only after locking.
    fs::write(&lock_path, b"stale-corrupt-lock-bytes").unwrap();
    let g1 = bundle
        .acquire_lock(LockAcquisitionPolicy::FailFast)
        .expect("locking over persistent inode must succeed");
    let g1_nonce = g1.lease_nonce();
    drop(g1);
    assert!(
        lock_path.exists(),
        "Drop must unlock without unlinking persistent .bundle.lock"
    );
    let lock_json: serde_json::Value = read_json(&lock_path).unwrap();
    assert_eq!(lock_json["schema_version"].as_u64(), Some(1));
    assert_eq!(lock_json["lease_nonce"].as_u64(), Some(g1_nonce));

    // Real cross-process exclusive contention + forced child crash (SIGKILL / TerminateProcess).
    let exe = std::env::current_exe().expect("locate current test executable");
    let mut child = Command::new(exe)
        .arg("--exact")
        .arg("artifacts::tests::st05_persistent_bundle_lock_preserves_inode_and_survives_process_crash_and_contention")
        .arg("--nocapture")
        .env("SWARM_TORCH_LOCK_CHILD_RUN_DIR", bundle.run_dir())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn child process lock holder");

    let stdout = child.stdout.take().expect("child stdout pipe");
    let mut reader = io::BufReader::new(stdout);
    let mut line = String::new();
    let mut locked_seen = false;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .expect("read child LOCKED handshake");
        if n == 0 {
            break;
        }
        if line.trim() == "LOCKED" {
            locked_seen = true;
            break;
        }
    }
    assert!(
        locked_seen,
        "child should report LOCKED before contention test; last line: {line:?}"
    );

    // FailFast must reject while child process holds kernel lock.
    let err = BundleLockGuard::acquire(bundle.run_dir(), LockAcquisitionPolicy::FailFast)
        .expect_err("parent must see BundleBusy while child holds kernel lock");
    assert!(matches!(err, BundleLockError::BundleBusy { .. }));

    // BoundedWait with short timeout must also fail closed while child holds lock.
    let err_wait = BundleLockGuard::acquire(
        bundle.run_dir(),
        LockAcquisitionPolicy::BoundedWait {
            timeout: Duration::from_millis(35),
            poll_interval: Duration::from_millis(5),
        },
    )
    .expect_err("short BoundedWait must fail closed when contender holds lock");
    assert!(matches!(err_wait, BundleLockError::BundleBusy { .. }));

    // Force-kill child process without running Drop -> kernel releases lock automatically.
    child.kill().expect("kill child lock holder");
    let _ = child.wait();
    assert!(
        lock_path.exists(),
        "persistent .bundle.lock remains after crash"
    );

    let recovered = BundleLockGuard::acquire(bundle.run_dir(), LockAcquisitionPolicy::FailFast)
        .expect("kernel must auto-release flock/LockFileEx on child crash");

    // Verify BoundedWait acquires cleanly once holder drops on another thread.
    let run_dir_owned = bundle.run_dir().to_path_buf();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        drop(recovered);
    });
    let reacquired = BundleLockGuard::acquire(
        &run_dir_owned,
        LockAcquisitionPolicy::BoundedWait {
            timeout: Duration::from_millis(2_000),
            poll_interval: Duration::from_millis(5),
        },
    )
    .expect("BoundedWait should succeed once contender drops");
    drop(reacquired);
    releaser.join().unwrap();

    // Manifest finalization must continue to exclude persistent .bundle.lock.
    let manifest = finalize_signed(
        &bundle,
        &swarm_torch_core::crypto::KeyPair::from_seed([0xB2; 32]).unwrap(),
    )
    .unwrap();
    assert!(
        !manifest
            .entries
            .iter()
            .any(|e| e.path.ends_with(BUNDLE_LOCK_FILE_NAME)),
        ".bundle.lock must never be hashed into manifest.json"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn st05_cas_write_once_collision_verifies_sha256_and_rejects_corrupt_target() {
    use sha2::{Digest, Sha256};

    let base = temp_dir("st05_cas_collision");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xB3; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let payload = b"authentic-cas-payload-v1";
    let digest: [u8; 32] = Sha256::digest(payload).into();

    let path = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();
    // Idempotent duplicate write succeeds when on-disk SHA-256 matches.
    let path_again = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();
    assert_eq!(path, path_again);

    // Same-length bit-flip corruption in existing CAS blob must fail closed without overwriting.
    let mut corrupt_same_len = payload.to_vec();
    corrupt_same_len[0] ^= 0xFF;
    fs::write(&path, &corrupt_same_len).unwrap();
    let err_same = write_once_cas_blob(bundle.run_dir(), &digest, payload)
        .expect_err("corrupt existing CAS blob must fail SHA-256 verification");
    assert_eq!(err_same.kind(), io::ErrorKind::InvalidData);
    assert_eq!(
        fs::read(&path).unwrap(),
        corrupt_same_len,
        "write_once_cas_blob must never overwrite an existing corrupt CAS file"
    );

    // Length-mismatch corruption must also fail closed without overwriting.
    let corrupt_diff_len = b"truncated";
    fs::write(&path, corrupt_diff_len).unwrap();
    let err_diff = write_once_cas_blob(bundle.run_dir(), &digest, payload)
        .expect_err("size-mismatched CAS blob must fail closed");
    assert_eq!(err_diff.kind(), io::ErrorKind::InvalidData);
    assert_eq!(fs::read(&path).unwrap(), corrupt_diff_len);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn st05_ndjson_durability_policy_and_sink_write_graph_unlocked() {
    use swarm_torch_core::crypto::KeyPair;

    let base = temp_dir("st05_ndjson_and_sink_graph");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xB4; 16]);
    let session = DataOpsSession::create(
        &base,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let run_dir = session.sink().bundle().run_dir().to_path_buf();

    // Writing graph through session.sink() while holding lock_guard must succeed without self-contention.
    let graph = GraphV1::default();
    session
        .sink()
        .write_graph(&graph)
        .expect("sink.write_graph must reuse held lock_guard without BundleBusy");

    let trace_id = TraceId::from_bytes([0x11; 16]);
    {
        let sink = session.sink();
        sink.append_metric_with_durability(
            &MetricRecord {
                schema_version: 1,
                ts_unix_nanos: 100,
                trace_id,
                span_id: None,
                name: "loss".to_string(),
                value: 0.25,
                unit: None,
                attrs: AttrMap::new(),
            },
            DurabilityPolicyV1::SyncEachAppend,
        )
        .unwrap();
        sink.append_event(&EventRecord {
            schema_version: 1,
            ts_unix_nanos: 101,
            trace_id,
            span_id: None,
            name: "step".to_string(),
            attrs: AttrMap::new(),
        })
        .unwrap();
        sink.bundle().sync_required_v1().unwrap();
    }

    let signer = KeyPair::from_seed([0xB5; 32]).unwrap();
    session.commit_and_close(Some(&signer)).unwrap();

    let loaded = RunArtifactBundle::open(&run_dir)
        .unwrap()
        .verify_and_load(&TrustPolicy::strict_with_key(*signer.public_key()))
        .expect("strict verification after durability sync & seal should pass");
    assert!(loaded.status().is_strict());

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn st15_session_cache_blocks_trust_laundering_invalidates_outputs_and_rejects_uppercase_hex() {
    let base = temp_dir("st15_session_trust_and_hex");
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

    // Register an initial trusted input dataset:
    let ingest = make_source_node("ingest/raw");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            SourceDescriptorV0 {
                uri: "http://trusted/raw".to_string(),
                content_type: "application/octet-stream".to_string(),
                auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
                etag_or_version: None,
            },
            None,
            &ingest,
        )
        .unwrap();

    // Materialize a SandboxedExtension node -> output is Untrusted under sandbox profile:
    let mut node = make_transform_node(
        "transform/norm",
        &["dataset://ns/raw"],
        &["dataset://ns/clean"],
        ExecutionTrust::SandboxedExtension,
    );
    let mat_outputs = vec![OutputSpec {
        asset_key: "dataset://ns/clean".to_string(),
        schema: None,
        rows: Some(10),
        bytes: Some(100),
    }];
    let core_outputs = vec![OutputSpecCore {
        asset_key: "dataset://ns/clean".to_string(),
        schema: None,
    }];
    session
        .materialize_node_outputs(&node, &mat_outputs, 100, CacheDecisionV0::Miss, 1)
        .unwrap();
    assert_eq!(
        session.verify_cache_hit(&node, &core_outputs).unwrap(),
        CacheDecisionV0::Hit
    );

    // Switching execution_trust to Core OR UnsafeExtension MUST NOT return a cache hit!
    node.execution_trust = ExecutionTrust::Core;
    assert_eq!(
        session.verify_cache_hit(&node, &core_outputs).unwrap(),
        CacheDecisionV0::Miss
    );
    node.execution_trust = ExecutionTrust::UnsafeExtension;
    assert_eq!(
        session.verify_cache_hit(&node, &core_outputs).unwrap(),
        CacheDecisionV0::Miss
    );

    // Invalidating node outputs removes them cleanly and yields Miss:
    node.execution_trust = ExecutionTrust::SandboxedExtension;
    session.invalidate_node_outputs(&node).unwrap();
    assert_eq!(
        session.verify_cache_hit(&node, &core_outputs).unwrap(),
        CacheDecisionV0::Miss
    );

    // Uppercase hex must fail strict lowercase fingerprint parsing in CAS:
    assert!(
        super::cas::parse_cas_uri_digest(&format!("cas://sha256/{}", "A".repeat(64))).is_none()
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn st15_verify_committed_head_rejects_tampered_idle_lineage_snapshot() {
    use crate::coordinator::{
        RoundCoordinatorConfig, SwarmRoundCoordinator, UpdateKindV1, WeightingPolicyV1,
    };
    use swarm_torch_core::aggregation::RobustAggregation;
    use swarm_torch_models::simple::LinearModel;

    let base = temp_dir("st15_tampered_idle_lineage");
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

    let model = LinearModel::new(1, 1).unwrap();
    let authorized_peer = swarm_torch_core::crypto::KeyPair::from_seed([0xC4; 32])
        .unwrap()
        .peer_id();
    let config = RoundCoordinatorConfig {
        update_kind: UpdateKindV1::ModelDeltaV1 {
            server_learning_rate: 1.0,
        },
        aggregation: RobustAggregation::FedAvg,
        weighting_policy: WeightingPolicyV1::EqualPeerVote,
        authorized_cohort: [authorized_peer].into_iter().collect(),
        min_quorum: 1,
        max_staleness: 0,
        max_clock_skew_secs: 60,
    };
    let _coord =
        SwarmRoundCoordinator::initialize(run_id, config, model, &mut session, 1_000).unwrap();
    drop(session);

    // Modify `datasets/lineage.json` on an idle committed bundle (no uncommitted NDJSON tail):
    let lineage_path = run_dir.join("datasets").join("lineage.json");
    let mut bytes = fs::read(&lineage_path).unwrap();
    bytes.push(b'\n');
    fs::write(&lineage_path, &bytes).unwrap();

    let bundle = RunArtifactBundle::open(&run_dir).unwrap();
    let err = bundle
        .verify_committed_head(&TrustPolicy::LegacyPermissive)
        .expect_err(
            "tampered datasets/lineage.json on idle bundle must fail verify_committed_head",
        );
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn st15_uppercase_hex_unbound_cas_reopened_cache_laundering_and_dp_head_fail_closed() {
    use super::cas::{
        read_committed_head_v1, CheckpointContentDigestV1, CheckpointRecipeKeyV1, CommittedHeadV1,
        COMMITTED_HEAD_SCHEMA_V1,
    };
    use super::dp_ledger::{
        parse_and_validate_dp_ledger_slice, pre_release_debit_dp_accountant,
        reconstruct_dp_accountant_from_committed_head, DP_LEDGER_REL_PATH,
    };
    use swarm_torch_core::dp::{
        DpAdjacencyV1, DpConversionFormulaV1, DpMechanismProfileV1, DpUnitV1,
        PrivacyAccountingClassificationV1, RdpAccountantV1,
    };

    // 1. Canonical lowercase hex enforcement across CAS / committed_head / dp_ledger.
    let upper = "AA".repeat(32);
    assert!(CheckpointContentDigestV1::from_hex(&upper).is_err());
    assert!(CheckpointRecipeKeyV1::from_hex(&upper).is_err());

    let base = temp_dir("st15_adversarial_edge");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xC5; 16]);
    let mut session = DataOpsSession::create(
        &base,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let run_dir = session.sink().bundle().run_dir().to_path_buf();

    let ingest = make_source_node("ingest/raw");
    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            SourceDescriptorV0 {
                uri: "http://trusted/raw".to_string(),
                content_type: "application/octet-stream".to_string(),
                auth_mode: swarm_torch_core::dataops::AuthModeMarker::None,
                etag_or_version: None,
            },
            None,
            &ingest,
        )
        .unwrap();

    let mut node = make_transform_node(
        "transform/ext",
        &["dataset://ns/raw"],
        &["dataset://ns/ext_out"],
        ExecutionTrust::SandboxedExtension,
    );
    let mat_outputs = vec![OutputSpec {
        asset_key: "dataset://ns/ext_out".to_string(),
        schema: None,
        rows: Some(4),
        bytes: Some(32),
    }];
    let core_outputs = vec![OutputSpecCore {
        asset_key: "dataset://ns/ext_out".to_string(),
        schema: None,
    }];

    // 2. Atomic CAS binding validation rejects missing CAS blob without mutating registry!
    let mut bad_bindings = std::collections::BTreeMap::new();
    bad_bindings.insert(
        "dataset://ns/ext_out".to_string(),
        (
            format!("cas://sha256/{}", "ab".repeat(32)),
            "application/octet-stream".to_string(),
        ),
    );
    assert!(session
        .materialize_node_outputs_with_cas_bindings(
            &node,
            &mat_outputs,
            &bad_bindings,
            100,
            CacheDecisionV0::Miss,
            1,
        )
        .is_err());
    assert!(session.fingerprint("dataset://ns/ext_out").is_none());

    // Empty content_type binding also fails closed before mutation.
    let blob_payload = b"verified-output-bytes";
    let digest: [u8; 32] = {
        use sha2::Digest;
        sha2::Sha256::digest(blob_payload).into()
    };
    super::io::write_once_cas_blob(&run_dir, &digest, blob_payload).unwrap();
    bad_bindings.insert(
        "dataset://ns/ext_out".to_string(),
        (
            format!("cas://sha256/{}", hex_lower(&digest)),
            String::new(),
        ),
    );
    assert!(session
        .materialize_node_outputs_with_cas_bindings(
            &node,
            &mat_outputs,
            &bad_bindings,
            100,
            CacheDecisionV0::Miss,
            1,
        )
        .is_err());
    assert!(session.fingerprint("dataset://ns/ext_out").is_none());

    // Valid atomic CAS binding succeeds, and survives DataOpsSession reopen while still blocking
    // SandboxedExtension <-> UnsafeExtension <-> Core cache laundering!
    let mut good_bindings = std::collections::BTreeMap::new();
    good_bindings.insert(
        "dataset://ns/ext_out".to_string(),
        (
            format!("cas://sha256/{}", hex_lower(&digest)),
            "application/octet-stream".to_string(),
        ),
    );
    session
        .materialize_node_outputs_with_cas_bindings(
            &node,
            &mat_outputs,
            &good_bindings,
            100,
            CacheDecisionV0::Miss,
            1,
        )
        .unwrap();
    drop(session);

    let reopened = DataOpsSession::open(
        &run_dir,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    assert_eq!(
        reopened.verify_cache_hit(&node, &core_outputs).unwrap(),
        CacheDecisionV0::Hit
    );
    node.execution_trust = ExecutionTrust::UnsafeExtension;
    assert_eq!(
        reopened.verify_cache_hit(&node, &core_outputs).unwrap(),
        CacheDecisionV0::Miss
    );
    node.execution_trust = ExecutionTrust::Core;
    assert_eq!(
        reopened.verify_cache_hit(&node, &core_outputs).unwrap(),
        CacheDecisionV0::Miss
    );
    drop(reopened);

    // 3. committed_head.json rejects uppercase manifest_sha256.
    let bad_head = CommittedHeadV1 {
        schema_version: COMMITTED_HEAD_SCHEMA_V1,
        run_id,
        generation: 1,
        round_id: 1,
        manifest_sha256: "AA".repeat(32),
        resume_state_cas_uri: format!("cas://sha256/{}", "bb".repeat(32)),
        committed_unix_nanos: 1,
    };
    with_lock(&run_dir, |cap| {
        super::cas::write_committed_head_v1(cap, &run_dir, &bad_head)
    })
    .unwrap();
    assert_eq!(
        read_committed_head_v1(&run_dir).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );

    // 4. reconstruct_dp_accountant_from_committed_head rejects unexpected tail when
    // after_cas_crash_tail_allowed == false and rejects uppercase hex in dp/ledger.ndjson.
    let dp_profile = DpMechanismProfileV1 {
        unit: DpUnitV1::ClientLevel,
        adjacency: DpAdjacencyV1::AddRemoveOne,
        clipping_radius_tau: 1.0,
        noise_multiplier: 1.5,
        target_delta: 1e-5,
        max_epsilon: 10.0,
        conversion_formula: DpConversionFormulaV1::Balle2020Tight,
        classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
    };
    let mut acc = RdpAccountantV1::new(dp_profile).unwrap();
    with_lock(&run_dir, |cap| {
        pre_release_debit_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &"00".repeat(32),
            &mut acc,
            1.0,
            0.5,
            10,
        )
    })
    .unwrap();
    let bundle = RunArtifactBundle::open(&run_dir).unwrap();
    let manifest_r1 = finalize_signed(
        &bundle,
        &swarm_torch_core::crypto::KeyPair::from_seed([0xC6; 32]).unwrap(),
    )
    .unwrap();
    with_lock(&run_dir, |cap| {
        pre_release_debit_dp_accountant(
            cap,
            &run_dir,
            run_id,
            2,
            &"11".repeat(32),
            &mut acc,
            1.0,
            0.5,
            20,
        )
    })
    .unwrap();
    assert!(
        reconstruct_dp_accountant_from_committed_head(&bundle, &manifest_r1, dp_profile, false)
            .is_err(),
        "uncommitted DP ledger tail must fail when after_cas_crash_tail_allowed == false"
    );
    let ledger_raw = fs::read_to_string(run_dir.join(DP_LEDGER_REL_PATH)).unwrap();
    let upper_ledger = ledger_raw.replace(&"00".repeat(32), &"0A".repeat(32));
    assert!(parse_and_validate_dp_ledger_slice(upper_ledger.as_bytes()).is_err());

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn st15_verify_committed_head_rejects_newline_tail_snapshot_tamper_symlink_manifest_and_dangling_symlink(
) {
    use crate::coordinator::{
        RoundCoordinatorConfig, SwarmRoundCoordinator, UpdateKindV1, WeightingPolicyV1,
    };
    use swarm_torch_core::aggregation::RobustAggregation;
    use swarm_torch_core::crypto::KeyPair;
    use swarm_torch_models::simple::LinearModel;

    let base = temp_dir("st15_head_tamper_and_symlink");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xC7; 16]);
    let signer = KeyPair::from_seed([0xC8; 32]).unwrap();
    let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());

    let mut session = DataOpsSession::create(
        &base,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let run_dir = session.sink().bundle().run_dir().to_path_buf();
    let peer = KeyPair::from_seed([0xC9; 32]).unwrap().peer_id();
    let cfg = RoundCoordinatorConfig {
        update_kind: UpdateKindV1::ModelDeltaV1 {
            server_learning_rate: 1.0,
        },
        aggregation: RobustAggregation::FedAvg,
        weighting_policy: WeightingPolicyV1::EqualPeerVote,
        authorized_cohort: [peer].into_iter().collect(),
        min_quorum: 1,
        max_staleness: 0,
        max_clock_skew_secs: 60,
    };
    let _coord = SwarmRoundCoordinator::initialize(
        run_id,
        cfg,
        LinearModel::new(1, 1).unwrap(),
        &mut session,
        1_000,
    )
    .unwrap();
    drop(session);

    let bundle = RunArtifactBundle::open(&run_dir).unwrap();
    let signed_manifest = finalize_signed(&bundle, &signer).unwrap();
    let manifest_sha = {
        use sha2::Digest;
        hex_lower(&sha2::Sha256::digest(
            serde_json::to_vec_pretty(&signed_manifest).unwrap(),
        ))
    };
    let mut head = super::cas::read_committed_head_v1(&run_dir).unwrap();
    head.manifest_sha256 = manifest_sha;
    with_lock(&run_dir, |cap| {
        super::cas::write_committed_head_v1(cap, &run_dir, &head)
    })
    .unwrap();

    // 1. Appending `\n` to `datasets/materializations.ndjson` + tampering `datasets/lineage.json`
    //    MUST NOT activate crash-recovery snapshot exemption -> fails with InvalidData!
    let mat_path = run_dir.join("datasets").join("materializations.ndjson");
    let orig_mat = fs::read(&mat_path).unwrap();
    let mut nl_mat = orig_mat.clone();
    nl_mat.push(b'\n');
    fs::write(&mat_path, &nl_mat).unwrap();
    let lin_path = run_dir.join("datasets").join("lineage.json");
    let orig_lin = fs::read(&lin_path).unwrap();
    let mut bad_lin = orig_lin.clone();
    bad_lin.push(b'\n');
    fs::write(&lin_path, &bad_lin).unwrap();

    assert_eq!(
        bundle
            .verify_committed_head(&strict_policy)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    fs::write(&mat_path, &orig_mat).unwrap();
    fs::write(&lin_path, &orig_lin).unwrap();

    // 2. Replacing `manifest.json` with a symlink MUST fail closed with InvalidData (not crash-recover!).
    let manifest_path = run_dir.join("manifest.json");
    let orig_manifest_bytes = fs::read(&manifest_path).unwrap();
    let outside_manifest = base.join("outside_manifest.json");
    fs::write(&outside_manifest, &orig_manifest_bytes).unwrap();
    fs::remove_file(&manifest_path).unwrap();
    #[cfg(unix)]
    let sym_ok = std::os::unix::fs::symlink(&outside_manifest, &manifest_path).is_ok();
    #[cfg(windows)]
    let sym_ok = std::os::windows::fs::symlink_file(&outside_manifest, &manifest_path).is_ok();
    if sym_ok {
        assert_eq!(
            bundle
                .verify_committed_head(&strict_policy)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        let _ = fs::remove_file(&manifest_path);
    }
    fs::write(&manifest_path, &orig_manifest_bytes).unwrap();

    // 3. Replacing a manifest-listed file with a dangling symlink returns InvalidData, not NotFound!
    let dangling_target = base.join("does_not_exist_target.bin");
    let link_path = run_dir.join("datasets").join("escape_dangling");
    #[cfg(unix)]
    let d_ok = std::os::unix::fs::symlink(&dangling_target, &link_path).is_ok();
    #[cfg(windows)]
    let d_ok = std::os::windows::fs::symlink_file(&dangling_target, &link_path).is_ok();
    if d_ok {
        let mut m_json: serde_json::Value =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        // Drop the (now stale) signature block entirely: `"signature": null` is schema-invalid
        // under the canonical manifest parser (`M-06`) and would mask the symlink check below.
        m_json.as_object_mut().unwrap().remove("signature");
        let mut entries_arr = m_json["entries"].as_array().cloned().unwrap();
        let mut extra = entries_arr[0].clone();
        extra["path"] = serde_json::Value::String("datasets/escape_dangling".to_string());
        extra["required"] = serde_json::Value::Bool(false);
        entries_arr.push(extra);
        m_json["entries"] = serde_json::Value::Array(entries_arr);
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m_json).unwrap()).unwrap();
        let err = bundle.validate_manifest().unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "dangling symlink should return InvalidData, got {err:?}"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn st15_bundle_create_rejects_dangling_symlink_and_verify_head_rejects_oversized_or_symlinked_archive(
) {
    use crate::coordinator::{
        RoundCoordinatorConfig, SwarmRoundCoordinator, UpdateKindV1, WeightingPolicyV1,
    };
    use swarm_torch_core::aggregation::RobustAggregation;
    use swarm_torch_core::crypto::KeyPair;
    use swarm_torch_models::simple::LinearModel;

    let base = temp_dir("st15_dangling_create_and_oversized_manifest");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(base.join("runs")).unwrap();

    let run_id = RunId::from_bytes([0xC9; 16]);
    let symlink_run_dir = base.join("runs").join(run_id.to_string());
    let missing_target = base.join("missing_bundle_target");

    #[cfg(unix)]
    let link_ok = std::os::unix::fs::symlink(&missing_target, &symlink_run_dir).is_ok();
    #[cfg(windows)]
    let link_ok = std::os::windows::fs::symlink_dir(&missing_target, &symlink_run_dir).is_ok();
    if link_ok {
        let err = create_bundle(&base, run_id).unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "RunArtifactBundle::create must fail closed on dangling symlink, got {err:?}"
        );
        #[cfg(unix)]
        let _ = fs::remove_file(&symlink_run_dir);
        #[cfg(windows)]
        let _ = fs::remove_dir(&symlink_run_dir);
    }

    // Now test oversized manifest.json and symlinked archived manifest in verify_committed_head.
    let head_base = base.join("head_test");
    fs::create_dir_all(&head_base).unwrap();
    let signer = KeyPair::from_seed([0xCA; 32]).unwrap();
    let strict_policy = TrustPolicy::strict_with_key(*signer.public_key());
    let mut session = DataOpsSession::create(
        &head_base,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let run_dir = session.sink().bundle().run_dir().to_path_buf();
    let peer = KeyPair::from_seed([0xCB; 32]).unwrap().peer_id();
    let cfg = RoundCoordinatorConfig {
        update_kind: UpdateKindV1::ModelDeltaV1 {
            server_learning_rate: 1.0,
        },
        aggregation: RobustAggregation::FedAvg,
        weighting_policy: WeightingPolicyV1::EqualPeerVote,
        authorized_cohort: [peer].into_iter().collect(),
        min_quorum: 1,
        max_staleness: 0,
        max_clock_skew_secs: 60,
    };
    let _coord = SwarmRoundCoordinator::initialize(
        run_id,
        cfg,
        LinearModel::new(1, 1).unwrap(),
        &mut session,
        1_000,
    )
    .unwrap();
    drop(session);

    let bundle = RunArtifactBundle::open(&run_dir).unwrap();
    let signed_manifest = finalize_signed(&bundle, &signer).unwrap();
    let signed_bytes = serde_json::to_vec_pretty(&signed_manifest).unwrap();
    let signed_sha = {
        use sha2::Digest;
        hex_lower(&sha2::Sha256::digest(&signed_bytes))
    };
    let mut head = super::cas::read_committed_head_v1(&run_dir).unwrap();
    head.manifest_sha256 = signed_sha;
    with_lock(&run_dir, |cap| {
        super::cas::write_committed_head_v1(cap, &run_dir, &head)
    })
    .unwrap();
    with_lock(&run_dir, |cap| {
        super::cas::write_archived_generation_manifest_bytes(
            cap,
            &run_dir,
            head.generation,
            &signed_bytes,
        )
    })
    .unwrap();

    // 1. Oversized manifest.json (> MAX_MANIFEST_BYTES) MUST fail closed instead of unbounded streaming.
    let manifest_path = run_dir.join("manifest.json");
    let oversized = vec![b' '; (MAX_MANIFEST_BYTES as usize) + 1];
    fs::write(&manifest_path, &oversized).unwrap();
    let oversized_err = bundle.verify_committed_head(&strict_policy).unwrap_err();
    assert_eq!(oversized_err.kind(), io::ErrorKind::InvalidData);

    // 2. Missing manifest.json + symlinked archived generation manifest MUST fail closed with InvalidData.
    fs::remove_file(&manifest_path).unwrap();
    let archive_rel = super::cas::committed_manifest_archive_rel_path(head.generation);
    let archive_path = run_dir.join(&archive_rel);
    let outside_archive = base.join("outside_archive.json");
    fs::write(&outside_archive, &signed_bytes).unwrap();
    fs::remove_file(&archive_path).unwrap();
    #[cfg(unix)]
    let arch_sym_ok = std::os::unix::fs::symlink(&outside_archive, &archive_path).is_ok();
    #[cfg(windows)]
    let arch_sym_ok = std::os::windows::fs::symlink_file(&outside_archive, &archive_path).is_ok();
    if arch_sym_ok {
        let arch_err = bundle.verify_committed_head(&strict_policy).unwrap_err();
        assert_eq!(arch_err.kind(), io::ErrorKind::InvalidData);
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn register_source_and_cas_bindings_reject_oversized_content_type_and_custom_auth_atomically() {
    use swarm_torch_core::dataops::{
        AuthModeMarker, MAX_AUTH_MODE_CUSTOM_LEN, MAX_SOURCE_CONTENT_TYPE_LEN,
    };

    let base = temp_dir("session_source_bounds_parity");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xCE; 16]);
    let mut session = DataOpsSession::create(
        &base,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let run_dir = session.sink().bundle().run_dir().to_path_buf();
    let ingest = make_source_node("ingest/raw");

    let bad_ct_src = SourceDescriptorV0 {
        uri: "s3://bucket/raw.parquet".to_string(),
        content_type: "c".repeat(MAX_SOURCE_CONTENT_TYPE_LEN + 1),
        auth_mode: AuthModeMarker::None,
        etag_or_version: None,
    };
    let ct_err = session
        .register_source(
            "dataset://ns/bad_ct",
            TrustClass::Trusted,
            bad_ct_src,
            None,
            &ingest,
        )
        .expect_err("oversized content_type must fail");
    assert_eq!(ct_err.kind(), io::ErrorKind::InvalidInput);
    assert!(session.fingerprint("dataset://ns/bad_ct").is_none());

    let bad_auth_src = SourceDescriptorV0 {
        uri: "s3://bucket/raw.parquet".to_string(),
        content_type: "application/parquet".to_string(),
        auth_mode: AuthModeMarker::Custom("m".repeat(MAX_AUTH_MODE_CUSTOM_LEN + 1)),
        etag_or_version: None,
    };
    let auth_err = session
        .register_source(
            "dataset://ns/bad_auth",
            TrustClass::Trusted,
            bad_auth_src,
            None,
            &ingest,
        )
        .expect_err("oversized custom auth_mode must fail");
    assert_eq!(auth_err.kind(), io::ErrorKind::InvalidInput);
    assert!(session.fingerprint("dataset://ns/bad_auth").is_none());

    session
        .register_source(
            "dataset://ns/raw",
            TrustClass::Trusted,
            SourceDescriptorV0 {
                uri: " s3://user:secret@bucket/raw.parquet?token=1#frag ".to_string(),
                content_type: " Application/Parquet ".to_string(),
                auth_mode: AuthModeMarker::BearerToken,
                etag_or_version: Some(" v1 ".to_string()),
            },
            None,
            &ingest,
        )
        .unwrap();
    assert_eq!(
        session.asset_content_type("dataset://ns/raw"),
        Some("application/parquet")
    );

    let blob_payload = b"cas-payload";
    let digest: [u8; 32] = {
        use sha2::Digest;
        sha2::Sha256::digest(blob_payload).into()
    };
    super::io::write_once_cas_blob(&run_dir, &digest, blob_payload).unwrap();
    let cas_uri = format!("cas://sha256/{}", hex_lower(&digest));

    let node = make_transform_node(
        "transform/core",
        &["dataset://ns/raw"],
        &["dataset://ns/out"],
        ExecutionTrust::Core,
    );
    let mat_outputs = vec![OutputSpec {
        asset_key: "dataset://ns/out".to_string(),
        schema: None,
        rows: Some(1),
        bytes: Some(11),
    }];

    // Whitespace-only or oversized content_type in cas_bindings must fail with InvalidInput without mutating state.
    for bad_ct in [
        "x".repeat(MAX_SOURCE_CONTENT_TYPE_LEN + 1),
        String::new(),
        "   \t ".to_string(),
    ] {
        let mut bad_bindings = std::collections::BTreeMap::new();
        bad_bindings.insert("dataset://ns/out".to_string(), (cas_uri.clone(), bad_ct));
        let bind_err = session
            .materialize_node_outputs_with_cas_bindings(
                &node,
                &mat_outputs,
                &bad_bindings,
                100,
                CacheDecisionV0::Miss,
                1,
            )
            .expect_err("invalid cas_bindings content_type must fail");
        assert_eq!(bind_err.kind(), io::ErrorKind::InvalidInput);
        assert!(session.fingerprint("dataset://ns/out").is_none());
    }

    // Valid mixed-case/untrimmed content_type in cas_bindings is sanitized consistently.
    let mut good_bindings = std::collections::BTreeMap::new();
    good_bindings.insert(
        "dataset://ns/out".to_string(),
        (cas_uri.clone(), " Application/Octet-Stream ".to_string()),
    );
    session
        .materialize_node_outputs_with_cas_bindings(
            &node,
            &mat_outputs,
            &good_bindings,
            100,
            CacheDecisionV0::Miss,
            1,
        )
        .unwrap();
    assert_eq!(
        session.asset_content_type("dataset://ns/out"),
        Some("application/octet-stream")
    );

    // Sibling `bind_output_cas_uri` enforces identical bounds + sanitization and leaves prior source intact on rejection.
    for bad_ct in [
        "y".repeat(MAX_SOURCE_CONTENT_TYPE_LEN + 1),
        String::new(),
        "   ".to_string(),
    ] {
        let err = session
            .bind_output_cas_uri("dataset://ns/out", &cas_uri, &bad_ct)
            .expect_err("bind_output_cas_uri must reject empty/oversized content_type");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            session.asset_content_type("dataset://ns/out"),
            Some("application/octet-stream")
        );
    }
    session
        .bind_output_cas_uri("dataset://ns/out", &cas_uri, " Text/CSV ")
        .unwrap();
    assert_eq!(
        session.asset_content_type("dataset://ns/out"),
        Some("text/csv")
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn wave16b2_certified_dp_ledger_enforces_sealed_proof_binding_classification_segregation_and_crash_tail(
) {
    use super::dp_ledger::{
        append_dp_release_record_v2_durable, parse_and_validate_dp_ledger_slice,
        pre_release_debit_dp_accountant, pre_release_debit_verified_dp_accountant,
        read_dp_ledger_entries, reconstruct_dp_accountant_from_committed_head,
        reconstruct_dp_accountant_from_verified_bundle, CryptoErrorOrIo, DP_LEDGER_REL_PATH,
        EXPERIMENTAL_DP_CLASSIFICATION_V1, VERIFIED_DP_CLASSIFICATION_V1,
    };
    use swarm_torch_core::crypto::{CryptoError, KeyPair};
    use swarm_torch_core::dp::{
        DpAdjacencyV1, DpConversionFormulaV1, DpFedAvgMechanismV1, DpFedAvgRoundInputV1,
        DpMechanismProfileV1, DpNoiseEntropyV1, DpUnitV1, PrivacyAccountingClassificationV1,
        RdpAccountantV1, SampledDpCohortV1,
    };
    use swarm_torch_core::dp_enclosure::{
        encode_f32_canonical_le_hex, encode_f64_canonical_le_hex,
    };
    use swarm_torch_core::traits::PeerId;

    let base = temp_dir("wave16b2_certified_dp_ledger");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xE4; 16]);
    let other_run_id = RunId::from_bytes([0xE5; 16]);
    let parent_bytes = [0x1Au8; 32];
    let parent_hex = hex_lower(&parent_bytes);
    let other_parent_hex = hex_lower(&[0x3Cu8; 32]);
    let peers: Vec<PeerId> = (1u8..=4).map(|i| PeerId::new([i; 32])).collect();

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
    let exp_profile = DpMechanismProfileV1 {
        classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
        ..cert_profile
    };

    let bundle = create_bundle(&base, run_id).unwrap();
    let run_dir = bundle.run_dir().to_path_buf();
    let signer = KeyPair::from_seed([0x91; 32]).unwrap();

    let mut cert_acc = RdpAccountantV1::new_verified_mechanism(cert_profile).unwrap();

    // 1. Legacy unsealed pre_release_debit_dp_accountant MUST fail closed on a certified accountant.
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex,
            &mut cert_acc,
            1.0,
            0.5,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));
    assert_eq!(cert_acc.committed_rounds(), 0);
    assert!(read_dp_ledger_entries(&run_dir).unwrap().is_empty());

    // 2. Explicit non-production test seed proof (both or either sampling/noise explicit) MUST be rejected
    //    by pre_release_debit_verified_dp_accountant.
    let test_cohort = SampledDpCohortV1::sample_poisson_with_explicit_seed_v1(
        &peers,
        0.5,
        [0x44; 32],
        *run_id.as_bytes(),
        1,
    )
    .unwrap();
    let test_outcome = DpFedAvgMechanismV1::execute_round_v1(
        cert_profile,
        DpFedAvgRoundInputV1 {
            run_id_bytes: *run_id.as_bytes(),
            round_id: 1,
            parent_digest_bytes: parent_bytes,
            parameter_dim: 4,
            sampled_cohort: &test_cohort,
            noise_entropy: DpNoiseEntropyV1::from_explicit_seed_for_testing([0x55; 32]).unwrap(),
            client_updates: &[],
        },
    )
    .unwrap();
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex,
            &mut cert_acc,
            &test_outcome.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));
    let explicit_cohort_os_noise = DpFedAvgMechanismV1::execute_round_v1(
        cert_profile,
        DpFedAvgRoundInputV1 {
            run_id_bytes: *run_id.as_bytes(),
            round_id: 1,
            parent_digest_bytes: parent_bytes,
            parameter_dim: 4,
            sampled_cohort: &test_cohort,
            noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
            client_updates: &[],
        },
    )
    .unwrap();
    assert!(!explicit_cohort_os_noise
        .proof
        .is_production_certified_entropy());
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex,
            &mut cert_acc,
            &explicit_cohort_os_noise.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));
    assert_eq!(cert_acc.committed_rounds(), 0);
    assert!(read_dp_ledger_entries(&run_dir).unwrap().is_empty());

    // 3. Genuine OS CSPRNG proof binds exact (run_id, round_id, parent_digest, profile) and rejects mismatches!
    let os_cohort_r1 =
        SampledDpCohortV1::sample_poisson_os_rng_v1(&peers, 0.5, *run_id.as_bytes(), 1).unwrap();
    let os_cohort_explicit_noise = DpFedAvgMechanismV1::execute_round_v1(
        cert_profile,
        DpFedAvgRoundInputV1 {
            run_id_bytes: *run_id.as_bytes(),
            round_id: 1,
            parent_digest_bytes: parent_bytes,
            parameter_dim: 4,
            sampled_cohort: &os_cohort_r1,
            noise_entropy: DpNoiseEntropyV1::from_explicit_seed_for_testing([0x56; 32]).unwrap(),
            client_updates: &[],
        },
    )
    .unwrap();
    assert!(!os_cohort_explicit_noise
        .proof
        .is_production_certified_entropy());
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex,
            &mut cert_acc,
            &os_cohort_explicit_noise.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));

    let os_outcome_r1 = DpFedAvgMechanismV1::execute_round_v1(
        cert_profile,
        DpFedAvgRoundInputV1 {
            run_id_bytes: *run_id.as_bytes(),
            round_id: 1,
            parent_digest_bytes: parent_bytes,
            parameter_dim: 4,
            sampled_cohort: &os_cohort_r1,
            noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
            client_updates: &[],
        },
    )
    .unwrap();
    assert!(os_outcome_r1.proof.is_production_certified_entropy());

    // Passing an experimental accountant to pre_release_debit_verified_dp_accountant MUST fail closed.
    let mut exp_acc = RdpAccountantV1::new(exp_profile).unwrap();
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex,
            &mut exp_acc,
            &os_outcome_r1.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));
    assert_eq!(exp_acc.committed_rounds(), 0);

    // Budget exhaustion in pre_release_debit_verified_dp_accountant MUST fail closed BEFORE writing disk or mutating accountant.
    let tiny_budget_profile = DpMechanismProfileV1 {
        max_epsilon: 0.01,
        ..cert_profile
    };
    let mut tiny_budget_acc = RdpAccountantV1::new_verified_mechanism(tiny_budget_profile).unwrap();
    let tiny_budget_outcome = DpFedAvgMechanismV1::execute_round_v1(
        tiny_budget_profile,
        DpFedAvgRoundInputV1 {
            run_id_bytes: *run_id.as_bytes(),
            round_id: 1,
            parent_digest_bytes: parent_bytes,
            parameter_dim: 4,
            sampled_cohort: &os_cohort_r1,
            noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
            client_updates: &[],
        },
    )
    .unwrap();
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex,
            &mut tiny_budget_acc,
            &tiny_budget_outcome.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(CryptoError::PrivacyBudgetExhausted))
    ));
    assert_eq!(tiny_budget_acc.committed_rounds(), 0);
    assert!(read_dp_ledger_entries(&run_dir).unwrap().is_empty());

    // Wrong run_id, wrong round_id, wrong parent_digest, uppercase hex, wrong profile all fail closed.
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            other_run_id,
            1,
            &parent_hex,
            &mut cert_acc,
            &os_outcome_r1.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            2,
            &parent_hex,
            &mut cert_acc,
            &os_outcome_r1.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &other_parent_hex,
            &mut cert_acc,
            &os_outcome_r1.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex.to_uppercase(),
            &mut cert_acc,
            &os_outcome_r1.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Io(_))
    ));
    let mut wrong_profile_acc = RdpAccountantV1::new_verified_mechanism(DpMechanismProfileV1 {
        noise_multiplier: 2.0,
        ..cert_profile
    })
    .unwrap();
    assert!(matches!(
        with_lock(&run_dir, |cap| pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex,
            &mut wrong_profile_acc,
            &os_outcome_r1.proof,
            1_000,
        )),
        Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter
        ))
    ));
    assert_eq!(cert_acc.committed_rounds(), 0);

    // 4. Valid certified OS CSPRNG debit succeeds and records guarantees_differential_privacy = true.
    //    Before round-1 debit, finalize an initial empty manifest (`manifest_r0`, without `dp/ledger.ndjson`)
    //    to also verify the `None` branch of `reconstruct_dp_accountant_from_committed_head`.
    let manifest_r0 = finalize_signed(&bundle, &signer).unwrap();
    let empty_restored =
        reconstruct_dp_accountant_from_committed_head(&bundle, &manifest_r0, cert_profile, false)
            .unwrap();
    assert!(empty_restored.guarantees_differential_privacy());
    assert_eq!(empty_restored.committed_rounds(), 0);

    let (newly_appended, entry1) = with_lock(&run_dir, |cap| {
        pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            1,
            &parent_hex,
            &mut cert_acc,
            &os_outcome_r1.proof,
            1_000,
        )
    })
    .unwrap();
    assert!(newly_appended);
    assert!(entry1.profile_identity.guarantees_differential_privacy);
    assert_eq!(
        entry1.profile_identity.accounting_classification,
        VERIFIED_DP_CLASSIFICATION_V1
    );
    assert_eq!(entry1.committed_rounds, 1);
    assert_eq!(cert_acc.committed_rounds(), 1);

    // Against `manifest_r0` (which does not list `dp/ledger.ndjson`), `after_cas_crash_tail_allowed = false`
    // MUST fail closed, while `after_cas_crash_tail_allowed = true` recovers the round-1 crash-tail debit.
    assert!(reconstruct_dp_accountant_from_committed_head(
        &bundle,
        &manifest_r0,
        cert_profile,
        false,
    )
    .is_err());
    let recovered_r1_from_r0 =
        reconstruct_dp_accountant_from_committed_head(&bundle, &manifest_r0, cert_profile, true)
            .unwrap();
    assert!(recovered_r1_from_r0.guarantees_differential_privacy());
    assert_eq!(recovered_r1_from_r0.committed_rounds(), 1);

    // Idempotent retry on duplicate `receipt_id`/`attempt_id` returns `Ok(false)` when all fields agree,
    // and fails closed on any conflicting payload field (Amendment C Case 8).
    assert!(
        !with_lock(&run_dir, |cap| append_dp_release_record_v2_durable(
            cap, &run_dir, &entry1
        ))
        .unwrap()
    );
    let mut conflicting_q = entry1.clone();
    conflicting_q.subsampling_rate_q_hex = encode_f64_canonical_le_hex(0.75).unwrap();
    assert!(
        with_lock(&run_dir, |cap| append_dp_release_record_v2_durable(
            cap,
            &run_dir,
            &conflicting_q
        ))
        .is_err()
    );
    let mut conflicting_parent = entry1.clone();
    conflicting_parent.parent_digest_hex = other_parent_hex.clone();
    assert!(
        with_lock(&run_dir, |cap| append_dp_release_record_v2_durable(
            cap,
            &run_dir,
            &conflicting_parent
        ))
        .is_err()
    );
    let mut conflicting_attempt = entry1.clone();
    conflicting_attempt.receipt_id = hex_lower(&[0xEE; 32]);
    assert!(
        with_lock(&run_dir, |cap| append_dp_release_record_v2_durable(
            cap,
            &run_dir,
            &conflicting_attempt
        ))
        .is_err()
    );

    // Seal signed manifest covering round 1, then verify strict bundle reconstruction & classification segregation.
    let manifest_r1 = finalize_signed(&bundle, &signer).unwrap();
    let verified_r1 = bundle
        .verify_and_load(&TrustPolicy::strict_with_key(*signer.public_key()))
        .unwrap();
    let restored_v =
        reconstruct_dp_accountant_from_verified_bundle(&verified_r1, cert_profile).unwrap();
    assert!(restored_v.guarantees_differential_privacy());
    assert_eq!(restored_v.committed_rounds(), 1);

    // Attempting to reconstruct a certified ledger as experimental MUST fail closed!
    assert!(matches!(
        reconstruct_dp_accountant_from_verified_bundle(&verified_r1, exp_profile),
        Err(CryptoErrorOrIo::Io(_))
    ));

    // 5. Simulate round 2 crash tail (debited to disk after manifest_r1, before new manifest),
    //    using DeterministicFullCohort (q = 1.0) + OS CSPRNG noise to also verify full-cohort certified provenance.
    let full_cohort_r2 = SampledDpCohortV1::full_cohort_v1(&peers, *run_id.as_bytes(), 2).unwrap();
    let os_outcome_r2 = DpFedAvgMechanismV1::execute_round_v1(
        cert_profile,
        DpFedAvgRoundInputV1 {
            run_id_bytes: *run_id.as_bytes(),
            round_id: 2,
            parent_digest_bytes: parent_bytes,
            parameter_dim: 4,
            sampled_cohort: &full_cohort_r2,
            noise_entropy: DpNoiseEntropyV1::generate_os_csprng().unwrap(),
            client_updates: &[],
        },
    )
    .unwrap();
    assert!(os_outcome_r2.proof.is_production_certified_entropy());
    let (newly_appended2, entry2) = with_lock(&run_dir, |cap| {
        pre_release_debit_verified_dp_accountant(
            cap,
            &run_dir,
            run_id,
            2,
            &parent_hex,
            &mut cert_acc,
            &os_outcome_r2.proof,
            2_000,
        )
    })
    .unwrap();
    assert!(newly_appended2);
    assert_eq!(entry2.committed_rounds, 2);

    // Strict committed-head read with crash tail forbidden fails closed; with crash tail allowed preserves round 2 debit!
    assert!(reconstruct_dp_accountant_from_committed_head(
        &bundle,
        &manifest_r1,
        cert_profile,
        false,
    )
    .is_err());
    let recovered_after_crash =
        reconstruct_dp_accountant_from_committed_head(&bundle, &manifest_r1, cert_profile, true)
            .unwrap();
    assert!(recovered_after_crash.guarantees_differential_privacy());
    assert_eq!(recovered_after_crash.committed_rounds(), 2);

    // 6. Direct append of a mixed-classification experimental entry onto a certified ledger MUST fail closed!
    let mut mixed_exp = entry2.clone();
    mixed_exp.receipt_id = hex_lower(&[0xAB; 32]);
    mixed_exp.attempt_id = hex_lower(&[0xAB; 32]);
    mixed_exp.committed_rounds = 3;
    mixed_exp.profile_identity.guarantees_differential_privacy = false;
    mixed_exp.profile_identity.accounting_classification =
        EXPERIMENTAL_DP_CLASSIFICATION_V1.to_string();
    assert!(
        with_lock(&run_dir, |cap| append_dp_release_record_v2_durable(
            cap, &run_dir, &mixed_exp
        ))
        .is_err()
    );

    // 7. Parse validation rejects tampered epsilon/alpha, mismatched bool/string pairs, ExampleLevel verified,
    //    out-of-range sigma_z noise_multiplier, non-monotonic committed_rounds, decreasing RDP orders,
    //    mutated clipping_radius_tau, and mixed-classification NDJSON slices.
    let mut bad_bool_str = entry1.clone();
    bad_bool_str.profile_identity.accounting_classification =
        EXPERIMENTAL_DP_CLASSIFICATION_V1.to_string();
    let bad_bytes = format!("{}\n", serde_json::to_string(&bad_bool_str).unwrap());
    assert!(parse_and_validate_dp_ledger_slice(bad_bytes.as_bytes()).is_err());

    let mut bad_false_verified_str = entry1.clone();
    bad_false_verified_str
        .profile_identity
        .guarantees_differential_privacy = false;
    let bad_false_verified_bytes = format!(
        "{}\n",
        serde_json::to_string(&bad_false_verified_str).unwrap()
    );
    assert!(parse_and_validate_dp_ledger_slice(bad_false_verified_bytes.as_bytes()).is_err());

    let mut bad_example_unit = entry1.clone();
    bad_example_unit.profile_identity.unit = DpUnitV1::ExampleLevel;
    let bad_unit_bytes = format!("{}\n", serde_json::to_string(&bad_example_unit).unwrap());
    assert!(parse_and_validate_dp_ledger_slice(bad_unit_bytes.as_bytes()).is_err());

    let mut bad_huge_sigma = entry1.clone();
    bad_huge_sigma.profile_identity.noise_multiplier_hex =
        encode_f32_canonical_le_hex(300.0).unwrap();
    let bad_sigma_bytes = format!("{}\n", serde_json::to_string(&bad_huge_sigma).unwrap());
    assert!(parse_and_validate_dp_ledger_slice(bad_sigma_bytes.as_bytes()).is_err());

    let mut bad_eps = entry1.clone();
    bad_eps.converted_epsilon_hex = encode_f64_canonical_le_hex(0.0001).unwrap();
    let bad_eps_bytes = format!("{}\n", serde_json::to_string(&bad_eps).unwrap());
    assert!(parse_and_validate_dp_ledger_slice(bad_eps_bytes.as_bytes()).is_err());

    let mut bad_alpha = entry1.clone();
    bad_alpha.optimal_alpha_hex =
        encode_f64_canonical_le_hex(entry1.optimal_alpha_f64().unwrap() + 1.0).unwrap();
    let bad_alpha_bytes = format!("{}\n", serde_json::to_string(&bad_alpha).unwrap());
    assert!(parse_and_validate_dp_ledger_slice(bad_alpha_bytes.as_bytes()).is_err());

    let mut bad_tau_drift = entry2.clone();
    bad_tau_drift.step_clipping_radius_tau_hex = encode_f32_canonical_le_hex(2.0).unwrap();
    let drift_bytes = format!(
        "{}\n{}\n",
        serde_json::to_string(&entry1).unwrap(),
        serde_json::to_string(&bad_tau_drift).unwrap()
    );
    assert!(parse_and_validate_dp_ledger_slice(drift_bytes.as_bytes()).is_err());

    let first_round_not_one = format!("{}\n", serde_json::to_string(&entry2).unwrap());
    assert!(parse_and_validate_dp_ledger_slice(first_round_not_one.as_bytes()).is_err());

    let mut bad_round_gap = entry2.clone();
    bad_round_gap.committed_rounds = 3;
    let gap_bytes = format!(
        "{}\n{}\n",
        serde_json::to_string(&entry1).unwrap(),
        serde_json::to_string(&bad_round_gap).unwrap()
    );
    assert!(parse_and_validate_dp_ledger_slice(gap_bytes.as_bytes()).is_err());

    let mut bad_decreasing_orders = entry1.clone();
    bad_decreasing_orders.receipt_id = hex_lower(&[0xCD; 32]);
    bad_decreasing_orders.attempt_id = hex_lower(&[0xCD; 32]);
    bad_decreasing_orders.committed_rounds = 3;
    let decreasing_bytes = format!(
        "{}\n{}\n{}\n",
        serde_json::to_string(&entry1).unwrap(),
        serde_json::to_string(&entry2).unwrap(),
        serde_json::to_string(&bad_decreasing_orders).unwrap()
    );
    assert!(parse_and_validate_dp_ledger_slice(decreasing_bytes.as_bytes()).is_err());

    let mixed_slice = format!(
        "{}\n{}\n",
        serde_json::to_string(&entry1).unwrap(),
        serde_json::to_string(&mixed_exp).unwrap()
    );
    assert!(parse_and_validate_dp_ledger_slice(mixed_slice.as_bytes()).is_err());

    // Verify ledger file on disk contains no participant_count / clipped_count / sampled_cohort leakage fields.
    let raw_ledger = fs::read_to_string(run_dir.join(DP_LEDGER_REL_PATH)).unwrap();
    assert!(!raw_ledger.contains("participant_count"));
    assert!(!raw_ledger.contains("clipped_count"));
    assert!(!raw_ledger.contains("sampled_cohort"));

    let _ = fs::remove_dir_all(&base);
}

// -------------------------------------------------------------------------
// Wave 17B-4a-1 (M-06): canonical original-byte manifest parser, root-only manifest
// self-exclusion, and Draft 2020-12 `$ref` sibling + depth semantics.
// -------------------------------------------------------------------------

/// Compact single-line re-encoding of the on-disk manifest, used as a base for raw-byte variants.
fn m06_compact_manifest_string(bundle: &RunArtifactBundle) -> String {
    let raw = fs::read(bundle.run_dir().join("manifest.json")).unwrap();
    let manifest = super::bundle::parse_manifest_v1_bytes(&raw).unwrap();
    serde_json::to_string(&manifest).unwrap()
}

/// Replace the first occurrence of `anchor` in `base` (the anchor must exist).
fn m06_inject(base: &str, anchor: &str, replacement: &str) -> String {
    assert!(
        base.contains(anchor),
        "anchor {anchor} must exist in manifest"
    );
    base.replacen(anchor, replacement, 1)
}

/// Schema whose root `$ref` starts a chain of exactly `hops` nested `$ref` resolutions.
fn m06_ref_chain_schema(hops: usize) -> String {
    let mut defs = serde_json::Map::new();
    for i in 1..hops {
        defs.insert(
            format!("d{i}"),
            serde_json::json!({ "$ref": format!("#/$defs/d{}", i + 1) }),
        );
    }
    defs.insert(
        format!("d{hops}"),
        serde_json::json!({ "type": "integer", "minimum": 0 }),
    );
    serde_json::json!({
        "$schema": schema_check::JSON_SCHEMA_DRAFT_2020_12,
        "$id": "https://swarmtorch.dev/schemas/v1/t_ref_chain.schema.json",
        "$ref": "#/$defs/d1",
        "$defs": defs,
    })
    .to_string()
}

#[test]
fn t_schema_check_raw_manifest_and_ref_siblings() {
    use super::bundle::parse_manifest_v1_bytes;
    use schema_check::{
        validate_json_bytes_against_schema, validate_verified_bundle_schemas,
        JSON_SCHEMA_DRAFT_2020_12,
    };
    use swarm_torch_core::crypto::KeyPair;

    // 1. `$ref` is evaluated alongside its sibling keywords (Draft 2020-12 §8.2.3.1).
    let sibling_schema = serde_json::json!({
        "$schema": JSON_SCHEMA_DRAFT_2020_12,
        "$id": "https://swarmtorch.dev/schemas/v1/t_ref_siblings.schema.json",
        "$ref": "#/$defs/Base",
        "required": ["b"],
        "properties": {
            "name": { "$ref": "#/$defs/Short", "minLength": 3, "pattern": "^[a-z]+$" }
        },
        "$defs": {
            "Base": { "type": "object", "required": ["a"] },
            "Short": { "type": "string", "maxLength": 8 }
        }
    })
    .to_string();
    validate_json_bytes_against_schema(br#"{"a":1,"b":2,"name":"abcd"}"#, &sibling_schema)
        .expect("instance satisfying both the $ref target and its siblings must pass");
    let sibling_cases: [(&str, &str); 6] = [
        (r#"{"a":1,"b":2,"name":"ab"}"#, "sibling minLength"),
        (r#"{"a":1,"b":2,"name":"ABCD"}"#, "sibling pattern"),
        (
            r#"{"a":1,"b":2,"name":"abcdefghij"}"#,
            "$ref target maxLength",
        ),
        (r#"{"a":1,"b":2,"name":5}"#, "$ref target type"),
        (r#"{"a":1,"name":"abcd"}"#, "root sibling required"),
        (r#"{"b":2,"name":"abcd"}"#, "root $ref target required"),
    ];
    for (instance, why) in sibling_cases {
        assert!(
            validate_json_bytes_against_schema(instance.as_bytes(), &sibling_schema).is_err(),
            "{why} must be enforced alongside $ref for {instance}"
        );
    }
    let non_string_ref = serde_json::json!({
        "$schema": JSON_SCHEMA_DRAFT_2020_12,
        "$id": "https://swarmtorch.dev/schemas/v1/t_ref_non_string.schema.json",
        "$ref": 7
    })
    .to_string();
    let err = validate_json_bytes_against_schema(b"1", &non_string_ref).unwrap_err();
    assert!(err.message.contains("$ref must be a string"), "{err}");

    // 2. The bundle schema check validates the ORIGINAL verified manifest bytes.
    let base = temp_dir("t_schema_check_raw_manifest");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xD0; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let signer = KeyPair::from_seed([0xD1; 32]).unwrap();
    finalize_signed(&bundle, &signer).unwrap();
    let on_disk = fs::read(bundle.run_dir().join("manifest.json")).unwrap();
    let verified = bundle
        .verify_and_load(&TrustPolicy::strict_with_key(*signer.public_key()))
        .unwrap();
    assert_eq!(verified.manifest_bytes(), on_disk.as_slice());
    assert_ne!(
        verified.manifest_bytes(),
        serde_json::to_vec(verified.manifest()).unwrap().as_slice(),
        "schema check input must be the raw pretty bytes, not a compact re-serialization"
    );
    validate_verified_bundle_schemas(&verified)
        .expect("bundled v1 schemas must still validate a fresh signed bundle");

    // 3. The canonical parser rejects raw shapes that bare `serde` derive would accept.
    let run_hex = run_id.to_string();
    let seq_form = format!(r#"[1,"{run_hex}","sha256",[]]"#);
    assert!(
        serde_json::from_str::<ManifestV1>(&seq_form).is_ok(),
        "serde derive accepts a sequence-encoded struct (parser differential)"
    );
    let err = parse_manifest_v1_bytes(seq_form.as_bytes()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("expected type"), "{err}");

    let null_signature = format!(
        r#"{{"schema_version":1,"run_id":"{run_hex}","hash_algo":"sha256","entries":[],"signature":null}}"#
    );
    assert!(serde_json::from_str::<ManifestV1>(&null_signature).is_ok());
    let err = parse_manifest_v1_bytes(null_signature.as_bytes()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("$.signature"), "{err}");

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn m06_manifest_parser_rejects_duplicate_keys_at_top_entry_and_signature_levels() {
    use super::bundle::parse_manifest_v1_bytes;
    use crate::mcp_inspector::McpInspectorServerV1;
    use swarm_torch_core::crypto::KeyPair;

    let base = temp_dir("m06_duplicate_keys");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xD2; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let signer = KeyPair::from_seed([0xD3; 32]).unwrap();
    finalize_signed(&bundle, &signer).unwrap();
    let strict = TrustPolicy::strict_with_key(*signer.public_key());
    let manifest_path = bundle.run_dir().join("manifest.json");
    let mcp =
        McpInspectorServerV1::strict_with_key(bundle.run_dir(), *signer.public_key()).unwrap();
    let mcp_list = r#"{"jsonrpc":"2.0","id":1,"method":"resources/list"}"#;

    // Positive control: a compact re-encoding of the signed manifest verifies at every consumer.
    let compact = m06_compact_manifest_string(&bundle);
    fs::write(&manifest_path, &compact).unwrap();
    bundle.verify_and_load(&strict).unwrap();
    crate::report::load_report_strict(bundle.run_dir(), &strict).unwrap();
    let ok: serde_json::Value =
        serde_json::from_str(&mcp.handle_jsonrpc_line(mcp_list).unwrap()).unwrap();
    assert!(ok.get("result").is_some(), "positive MCP control: {ok}");

    let zero_hash = "0".repeat(64);
    let cases = [
        (
            "top-level",
            m06_inject(
                &compact,
                r#""hash_algo":"sha256""#,
                r#""hash_algo":"sha256","hash_algo":"sha256""#,
            ),
        ),
        (
            "top-level escaped member name",
            m06_inject(
                &compact,
                r#""hash_algo":"sha256""#,
                r#""hash_algo":"sha256","hash\u005falgo":"sha256""#,
            ),
        ),
        (
            "entry",
            m06_inject(&compact, r#""path":"#, r#""path":"shadow.bin","path":"#),
        ),
        (
            "signature",
            m06_inject(
                &compact,
                r#""entries_hash":"#,
                &format!(r#""entries_hash":"{zero_hash}","entries_hash":"#),
            ),
        ),
    ];
    for (level, variant) in &cases {
        let err = parse_manifest_v1_bytes(variant.as_bytes())
            .expect_err("duplicate keys must be rejected by the canonical parser");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{level}");
        assert!(
            err.to_string().contains("duplicate JSON object key"),
            "{level}: {err}"
        );

        fs::write(&manifest_path, variant).unwrap();
        let err = bundle
            .verify_and_load(&strict)
            .expect_err("duplicate-key manifest must fail strict verification");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{level}: {err}");
        assert!(
            err.to_string().contains("duplicate JSON object key"),
            "{level}: {err}"
        );
        assert!(bundle.validate_manifest().is_err(), "{level}");
        let err = crate::report::load_report_strict(bundle.run_dir(), &strict).unwrap_err();
        assert!(
            err.to_string().contains("duplicate JSON object key"),
            "{level}: {err}"
        );
        let resp: serde_json::Value =
            serde_json::from_str(&mcp.handle_jsonrpc_line(mcp_list).unwrap()).unwrap();
        assert_eq!(resp["error"]["code"], -32001, "{level}: {resp}");
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("duplicate JSON object key"),
            "{level}: {resp}"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn m06_manifest_parser_rejects_unknown_fields_at_top_entry_and_signature_levels() {
    use super::bundle::parse_manifest_v1_bytes;
    use swarm_torch_core::crypto::KeyPair;

    let base = temp_dir("m06_unknown_fields");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xD4; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let signer = KeyPair::from_seed([0xD5; 32]).unwrap();
    finalize_signed(&bundle, &signer).unwrap();
    let strict = TrustPolicy::strict_with_key(*signer.public_key());
    let manifest_path = bundle.run_dir().join("manifest.json");
    let compact = m06_compact_manifest_string(&bundle);

    // The Ed25519 signature covers only `entries_hash`, so before `M-06` these signed manifests
    // with smuggled members verified under `TrustPolicy::Strict`.
    let cases = [
        (
            "top-level",
            m06_inject(
                &compact,
                r#""hash_algo":"sha256""#,
                r#""hash_algo":"sha256","x_extra":1"#,
            ),
            "x_extra",
        ),
        (
            "entry",
            m06_inject(&compact, r#""path":"#, r#""mode":"0644","path":"#),
            "mode",
        ),
        (
            "signature",
            m06_inject(
                &compact,
                r#""entries_hash":"#,
                r#""key_id":"k1","entries_hash":"#,
            ),
            "key_id",
        ),
    ];
    for (level, variant, field) in &cases {
        let needle = format!("unexpected additional property '{field}'");
        let err = parse_manifest_v1_bytes(variant.as_bytes()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{level}");
        assert!(err.to_string().contains(&needle), "{level}: {err}");
        // Defense in depth: the typed contract also denies unknown fields.
        assert!(
            serde_json::from_str::<ManifestV1>(variant).is_err(),
            "{level}"
        );

        fs::write(&manifest_path, variant).unwrap();
        let err = bundle.verify_and_load(&strict).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{level}: {err}");
        assert!(err.to_string().contains(&needle), "{level}: {err}");
        assert!(bundle.validate_manifest().is_err(), "{level}");
    }

    // Restoring the canonical bytes verifies again (no persistent state was mutated).
    fs::write(&manifest_path, &compact).unwrap();
    bundle.verify_and_load(&strict).unwrap();

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn m06_verify_committed_head_routes_active_and_archived_manifests_through_canonical_parser() {
    use super::bundle::parse_manifest_v1_bytes;
    use crate::coordinator::{
        RoundCoordinatorConfig, SwarmRoundCoordinator, UpdateKindV1, WeightingPolicyV1,
    };
    use sha2::{Digest, Sha256};
    use swarm_torch_core::aggregation::RobustAggregation;
    use swarm_torch_core::crypto::KeyPair;
    use swarm_torch_models::simple::LinearModel;

    let base = temp_dir("m06_committed_head_manifest");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xD6; 16]);
    let signer = KeyPair::from_seed([0xD7; 32]).unwrap();
    let strict = TrustPolicy::strict_with_key(*signer.public_key());

    let mut session = DataOpsSession::create(
        &base,
        run_id,
        ArtifactWriteProfile::default(),
        LockAcquisitionPolicy::FailFast,
    )
    .unwrap();
    let run_dir = session.sink().bundle().run_dir().to_path_buf();
    let peer = KeyPair::from_seed([0xD8; 32]).unwrap().peer_id();
    let cfg = RoundCoordinatorConfig {
        update_kind: UpdateKindV1::ModelDeltaV1 {
            server_learning_rate: 1.0,
        },
        aggregation: RobustAggregation::FedAvg,
        weighting_policy: WeightingPolicyV1::EqualPeerVote,
        authorized_cohort: [peer].into_iter().collect(),
        min_quorum: 1,
        max_staleness: 0,
        max_clock_skew_secs: 60,
    };
    let _coord = SwarmRoundCoordinator::initialize(
        run_id,
        cfg,
        LinearModel::new(1, 1).unwrap(),
        &mut session,
        1_000,
    )
    .unwrap();
    drop(session);

    let bundle = RunArtifactBundle::open(&run_dir).unwrap();
    finalize_signed(&bundle, &signer).unwrap();
    let manifest_path = run_dir.join("manifest.json");
    let pretty = fs::read(&manifest_path).unwrap();
    let pin_head = |bytes: &[u8]| -> u64 {
        let mut head = super::cas::read_committed_head_v1(&run_dir).unwrap();
        head.manifest_sha256 = hex_lower(&Sha256::digest(bytes));
        with_lock(&run_dir, |cap| {
            super::cas::write_committed_head_v1(cap, &run_dir, &head)
        })
        .unwrap();
        head.generation
    };

    // Positive control (active branch).
    pin_head(&pretty);
    bundle.verify_committed_head(&strict).unwrap();

    let pretty_str = String::from_utf8(pretty.clone()).unwrap();
    let duplicate = m06_inject(
        &pretty_str,
        r#""hash_algo": "sha256""#,
        r#""hash_algo": "sha256", "hash_algo": "sha256""#,
    );
    let unknown = m06_inject(
        &pretty_str,
        r#""hash_algo": "sha256""#,
        r#""hash_algo": "sha256", "x_extra": 1"#,
    );
    for (label, variant, needle) in [
        ("duplicate", &duplicate, "duplicate JSON object key"),
        ("unknown", &unknown, "unexpected additional property"),
    ] {
        // Active branch: the head pins the tampered bytes, so only the canonical parser rejects.
        fs::write(&manifest_path, variant).unwrap();
        let generation = pin_head(variant.as_bytes());
        let err = bundle.verify_committed_head(&strict).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{label}: {err}");
        assert!(err.to_string().contains(needle), "active {label}: {err}");

        // Archived (crash-recovery) branch: the active manifest no longer matches the pin, the
        // archived generation manifest does.
        fs::write(&manifest_path, &pretty).unwrap();
        with_lock(&run_dir, |cap| {
            super::cas::write_archived_generation_manifest_bytes(
                cap,
                &run_dir,
                generation,
                variant.as_bytes(),
            )
        })
        .unwrap();
        let err = bundle.verify_committed_head(&strict).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{label}: {err}");
        assert!(err.to_string().contains(needle), "archived {label}: {err}");
    }

    // Positive control (archived branch): canonical archived bytes pinned, active bytes differ.
    let generation = pin_head(&pretty);
    with_lock(&run_dir, |cap| {
        super::cas::write_archived_generation_manifest_bytes(cap, &run_dir, generation, &pretty)
    })
    .unwrap();
    let compact = serde_json::to_vec(&parse_manifest_v1_bytes(&pretty).unwrap()).unwrap();
    fs::write(&manifest_path, &compact).unwrap();
    bundle
        .verify_committed_head(&strict)
        .expect("canonical archived manifest must verify in the crash-recovery branch");

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn m06_nested_manifest_json_artifact_is_hashed_and_tamper_detected() {
    use std::collections::BTreeSet;
    use swarm_torch_core::crypto::KeyPair;

    let base = temp_dir("m06_nested_manifest_json");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xD9; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let run_dir = bundle.run_dir().to_path_buf();
    let signer = KeyPair::from_seed([0xDA; 32]).unwrap();
    let strict = TrustPolicy::strict_with_key(*signer.public_key());

    let nested = run_dir.join("sub").join("manifest.json");
    let nested_bytes = br#"{"nested":true}"#;
    fs::create_dir_all(nested.parent().unwrap()).unwrap();
    fs::write(&nested, nested_bytes).unwrap();
    let deep = run_dir.join("artifacts").join("deep").join("manifest.json");
    fs::create_dir_all(deep.parent().unwrap()).unwrap();
    fs::write(&deep, b"[]").unwrap();

    let signed = finalize_signed(&bundle, &signer).unwrap();
    let paths: BTreeSet<&str> = signed.entries.iter().map(|e| e.path.as_str()).collect();
    assert!(paths.contains("sub/manifest.json"), "{paths:?}");
    assert!(paths.contains("artifacts/deep/manifest.json"), "{paths:?}");
    assert!(
        !paths.contains("manifest.json"),
        "only the bundle-root manifest is self-excluded"
    );
    let verified = bundle.verify_and_load(&strict).unwrap();
    assert_eq!(
        verified.get_bytes("sub/manifest.json"),
        Some(&nested_bytes[..])
    );

    // Same-length tamper of a nested `manifest.json` artifact fails closed.
    fs::write(&nested, br#"{"nested":null}"#).unwrap();
    let err = bundle.verify_and_load(&strict).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(
        err.to_string()
            .contains("sha256 mismatch for sub/manifest.json"),
        "{err}"
    );
    assert!(bundle.validate_manifest().is_err());

    // Deleting it also fails closed.
    fs::remove_file(&nested).unwrap();
    let err = bundle.validate_manifest().unwrap_err();
    assert!(
        err.to_string()
            .contains("missing file listed in manifest: sub/manifest.json"),
        "{err}"
    );

    // Verification never accepts the bundle-root manifest itself as an entry.
    fs::write(&nested, nested_bytes).unwrap();
    finalize_unsigned(&bundle).unwrap();
    bundle.validate_manifest().unwrap();
    let manifest_path = run_dir.join("manifest.json");
    let mut m_json: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    m_json["entries"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "path": "manifest.json",
            "sha256": "0".repeat(64),
            "bytes": 0,
            "required": false
        }));
    fs::write(&manifest_path, serde_json::to_vec_pretty(&m_json).unwrap()).unwrap();
    let err = bundle.validate_manifest().unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(
        err.to_string()
            .contains("must not list the bundle-root manifest.json"),
        "{err}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn m06_schema_ref_depth_cap_accepts_32_rejects_33_and_terminates_cycles() {
    use schema_check::{
        validate_json_bytes_against_schema, validate_ndjson_bytes_against_schema,
        JSON_SCHEMA_DRAFT_2020_12, MAX_SCHEMA_REF_DEPTH,
    };

    assert_eq!(MAX_SCHEMA_REF_DEPTH, 32);
    validate_json_bytes_against_schema(b"7", &m06_ref_chain_schema(1)).unwrap();

    let at_cap = m06_ref_chain_schema(MAX_SCHEMA_REF_DEPTH);
    validate_json_bytes_against_schema(b"7", &at_cap).expect("32 nested $ref hops are accepted");
    // The terminal constraint is still enforced, so the whole chain was evaluated.
    let err = validate_json_bytes_against_schema(b"-1", &at_cap).unwrap_err();
    assert!(err.message.contains("minimum"), "{err}");

    let over_cap = m06_ref_chain_schema(MAX_SCHEMA_REF_DEPTH + 1);
    let err = validate_json_bytes_against_schema(b"7", &over_cap).unwrap_err();
    assert!(err.message.contains("MAX_SCHEMA_REF_DEPTH"), "{err}");
    assert!(err.message.contains("depth 33"), "{err}");

    let self_cycle = serde_json::json!({
        "$schema": JSON_SCHEMA_DRAFT_2020_12,
        "$id": "https://swarmtorch.dev/schemas/v1/t_ref_self_cycle.schema.json",
        "$ref": "#/$defs/a",
        "$defs": { "a": { "$ref": "#/$defs/a", "type": "integer" } }
    })
    .to_string();
    let mutual_cycle = serde_json::json!({
        "$schema": JSON_SCHEMA_DRAFT_2020_12,
        "$id": "https://swarmtorch.dev/schemas/v1/t_ref_mutual_cycle.schema.json",
        "$ref": "#/$defs/a",
        "$defs": { "a": { "$ref": "#/$defs/b" }, "b": { "$ref": "#/$defs/a" } }
    })
    .to_string();
    for schema in [&self_cycle, &mutual_cycle] {
        let err = validate_json_bytes_against_schema(b"1", schema).unwrap_err();
        assert!(err.message.contains("MAX_SCHEMA_REF_DEPTH"), "{err}");
        let err = validate_ndjson_bytes_against_schema(b"1\n2\n", schema).unwrap_err();
        assert!(err.message.contains("MAX_SCHEMA_REF_DEPTH"), "{err}");
    }
}

#[test]
fn m06_legacy_manifests_still_verify_and_manifest_size_boundary() {
    use super::bundle::parse_manifest_v1_bytes;
    use swarm_torch_core::crypto::KeyPair;

    let base = temp_dir("m06_legacy_manifest");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xDB; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let manifest_path = bundle.run_dir().join("manifest.json");
    let signer = KeyPair::from_seed([0xDC; 32]).unwrap();
    let strict = TrustPolicy::strict_with_key(*signer.public_key());

    // 1. Current writer output (unsigned, pretty) verifies.
    bundle.validate_manifest().unwrap();
    let manifest = parse_manifest_v1_bytes(&fs::read(&manifest_path).unwrap()).unwrap();
    assert!(manifest.signature.is_none());

    // 2. Pre-signature legacy shape: no `signature` member, permuted member order, irregular
    //    insignificant whitespace.
    let entries_json = serde_json::to_string(&manifest.entries).unwrap();
    let legacy = format!(
        "{{ \"entries\": {entries_json},\n\t\"hash_algo\":\"sha256\",  \"run_id\":\"{run_id}\", \"schema_version\":1 }}\r\n"
    );
    fs::write(&manifest_path, &legacy).unwrap();
    let verified = bundle
        .verify_and_load(&TrustPolicy::LegacyPermissive)
        .unwrap();
    assert_eq!(verified.manifest(), &manifest);
    assert_eq!(verified.manifest_bytes(), legacy.as_bytes());
    assert_eq!(
        verified.status(),
        VerificationStatus::UnverifiedLegacyPermissive
    );
    // The parser accepts it; the trust policy (not the parser) rejects an unsigned manifest.
    let err = bundle.verify_and_load(&strict).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

    // 3. Size boundary: exactly MAX_MANIFEST_BYTES is accepted, one more byte is rejected.
    let cap = usize::try_from(MAX_MANIFEST_BYTES).unwrap();
    let mut at_cap = legacy.clone().into_bytes();
    at_cap.resize(cap, b' ');
    assert_eq!(parse_manifest_v1_bytes(&at_cap).unwrap(), manifest);
    fs::write(&manifest_path, &at_cap).unwrap();
    bundle.validate_manifest().unwrap();
    let mut over_cap = at_cap;
    over_cap.push(b' ');
    let err = parse_manifest_v1_bytes(&over_cap).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("exceeds maximum"), "{err}");
    fs::write(&manifest_path, &over_cap).unwrap();
    let err = bundle.validate_manifest().unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);

    // 4. Trailing non-whitespace after the JSON document is rejected.
    let trailing = format!("{legacy}{{}}");
    assert!(parse_manifest_v1_bytes(trailing.as_bytes()).is_err());

    // 5. Writer/reader parity: a re-finalized signed manifest verifies strictly.
    fs::write(&manifest_path, &legacy).unwrap();
    finalize_signed(&bundle, &signer).unwrap();
    bundle.verify_and_load(&strict).unwrap();

    let _ = fs::remove_dir_all(&base);
}

// -------------------------------------------------------------------------
// Wave 17B-4a-1 (M-06) independent T-Agent regressions.
// -------------------------------------------------------------------------

#[test]
fn m06_tagent_unique_key_parser_rejects_nested_escaped_duplicates_and_framing_variants() {
    use super::bundle::parse_manifest_v1_bytes;
    use super::io::parse_json_value_unique_keys;

    // Duplicates are rejected at every depth, including objects nested inside arrays, and after
    // escape decoding (`"d"` vs `"\u0064"`, `"é"` vs `"\u00e9"`).
    let dup_cases: [&[u8]; 5] = [
        br#"[[{"a":1,"b":{"c":[{"d":1,"\u0064":2}]}}]]"#,
        br#"{"x":[[],[[{"k":{"k":{"k":0,"k":1}}}]]]}"#,
        "{\"\u{e9}\":1,\"\\u00e9\":2}".as_bytes(),
        br#"{"a":1,"b":2,"a":1}"#,
        br#"{"":0,"":0}"#,
    ];
    for case in dup_cases {
        let err = parse_json_value_unique_keys(case).expect_err("duplicate key must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("duplicate JSON object key"),
            "{}: {err}",
            String::from_utf8_lossy(case)
        );
    }
    // Equal member names in sibling (distinct) objects are not duplicates.
    let ok = parse_json_value_unique_keys(br#"{"a":{"x":1},"b":[{"x":1},{"x":2}],"c":{"a":0}}"#)
        .expect("same name in distinct objects is valid");
    assert_eq!(ok["b"][1]["x"], 2);

    // Framing: JSON insignificant whitespace (SP, HT, CR, LF) is accepted around the document;
    // a UTF-8 BOM, form feed, NUL, and any trailing non-whitespace document are rejected.
    assert!(parse_json_value_unique_keys(b" \t\r\n{} \r\n\t ").is_ok());
    let framing_rejects: [&[u8]; 6] = [
        b"\xEF\xBB\xBF{}",
        b"\x0C{}",
        b"{}\x00",
        b"{} {}",
        b"{}x",
        b"",
    ];
    for case in framing_rejects {
        assert!(
            parse_json_value_unique_keys(case).is_err(),
            "{:?} must be rejected",
            case
        );
    }
    // Lone surrogate escapes in member names are rejected (no lossy key normalization).
    assert!(parse_json_value_unique_keys(br#"{"\ud800":1}"#).is_err());
    // Nesting depth is bounded by the serde_json recursion limit (no unbounded stack growth).
    let deep = format!("{}{}", "[".repeat(4096), "]".repeat(4096));
    assert!(parse_json_value_unique_keys(deep.as_bytes()).is_err());

    // Same framing rules on a real manifest through the canonical parser.
    let base = temp_dir("m06_tagent_framing");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let bundle = create_bundle(&base, RunId::from_bytes([0xE0; 16])).unwrap();
    let manifest_path = bundle.run_dir().join("manifest.json");
    let raw = fs::read(&manifest_path).unwrap();
    let mut crlf = Vec::new();
    for &b in &raw {
        if b == b'\n' {
            crlf.push(b'\r');
        }
        crlf.push(b);
    }
    assert_eq!(
        parse_manifest_v1_bytes(&crlf).unwrap(),
        parse_manifest_v1_bytes(&raw).unwrap()
    );
    let mut bom = b"\xEF\xBB\xBF".to_vec();
    bom.extend_from_slice(&raw);
    assert!(parse_manifest_v1_bytes(&bom).is_err());
    fs::write(&manifest_path, &bom).unwrap();
    assert_eq!(
        bundle.validate_manifest().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    // Duplicate key nested inside an entry object (inside the `entries` array) of a real manifest.
    let s = String::from_utf8(raw.clone()).unwrap();
    let nested_dup = s.replacen(
        "\"required\": ",
        "\"required\": true, \"requir\\u0065d\": ",
        1,
    );
    assert_ne!(nested_dup, s);
    let err = parse_manifest_v1_bytes(nested_dup.as_bytes()).unwrap_err();
    assert!(
        err.to_string().contains("duplicate JSON object key"),
        "{err}"
    );
    fs::write(&manifest_path, &raw).unwrap();
    bundle.validate_manifest().unwrap();

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn m06_tagent_writer_self_check_rejects_oversized_manifest_before_any_write() {
    use swarm_torch_core::crypto::KeyPair;

    let base = temp_dir("m06_tagent_writer_self_check");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let bundle = create_bundle(&base, RunId::from_bytes([0xE1; 16])).unwrap();
    let run_dir = bundle.run_dir().to_path_buf();
    let signer = KeyPair::from_seed([0xE2; 32]).unwrap();
    let strict = TrustPolicy::strict_with_key(*signer.public_key());
    finalize_signed(&bundle, &signer).unwrap();
    let manifest_path = run_dir.join("manifest.json");
    let committed = fs::read(&manifest_path).unwrap();

    // ~500 B relative paths (valid: <= 1024 B and total absolute path < macOS PATH_MAX = 1024 B)
    // so ~6,800 empty files push the pretty-printed manifest cleanly past MAX_MANIFEST_BYTES (4 MiB).
    let seg = "s".repeat(160);
    let deep = run_dir.join("artifacts").join(&seg).join(&seg);
    fs::create_dir_all(&deep).unwrap();
    for i in 0..6_800u32 {
        fs::write(deep.join(format!("{i:0>160}")), b"").unwrap();
    }

    for signed in [true, false] {
        let err = if signed {
            finalize_signed(&bundle, &signer)
        } else {
            finalize_unsigned(&bundle)
        }
        .expect_err("writer must refuse a manifest the canonical reader would reject");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
        assert!(err.to_string().contains("exceeds maximum"), "{err}");
        // Validate-before-commit: the previously committed manifest bytes are untouched.
        assert_eq!(
            fs::read(&manifest_path).unwrap(),
            committed,
            "signed={signed}"
        );
    }
    let leftovers: Vec<_> = fs::read_dir(&run_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains("manifest") && n != "manifest.json")
        .collect();
    assert!(leftovers.is_empty(), "no temp manifest left: {leftovers:?}");
    bundle.verify_and_load(&strict).unwrap();

    let _ = fs::remove_dir_all(&base);
}

// -------------------------------------------------------------------------
// Wave 17B-4a-1 (M-06) T-Agent F1/F2 fixes: evaluation limits are non-recoverable inside
// combinators, and evaluation work is bounded by a step budget.
// -------------------------------------------------------------------------

/// Wrap `body` (a schema object) with the `$schema` / `$id` header the validator requires.
fn m06_schema_doc(body: serde_json::Value) -> String {
    let mut doc = body;
    let obj = doc.as_object_mut().expect("schema body must be an object");
    obj.insert(
        "$schema".to_string(),
        serde_json::Value::String(schema_check::JSON_SCHEMA_DRAFT_2020_12.to_string()),
    );
    obj.insert(
        "$id".to_string(),
        serde_json::Value::String(
            "https://swarmtorch.dev/schemas/v1/t_m06_limits.schema.json".into(),
        ),
    );
    doc.to_string()
}

/// `$defs` `d1..d{hops}` where `d1` starts a chain of exactly `hops` `$ref` resolutions (counting
/// the reference to `d1`) ending in an integer schema.
fn m06_chain_defs(hops: usize) -> serde_json::Value {
    let mut defs = serde_json::Map::new();
    for i in 1..hops {
        defs.insert(
            format!("d{i}"),
            serde_json::json!({ "$ref": format!("#/$defs/d{}", i + 1) }),
        );
    }
    defs.insert(format!("d{hops}"), serde_json::json!({ "type": "integer" }));
    serde_json::Value::Object(defs)
}

/// Binary `anyOf`/`oneOf` ladder of `levels` levels whose every branch is a `$ref` to the next
/// level, ending in `leaf` (`levels + 1` `$ref` resolutions on the deepest path).
fn m06_ladder_schema(combinator: &str, levels: usize, leaf: serde_json::Value) -> String {
    let mut defs = serde_json::Map::new();
    for i in 0..levels {
        let next = format!("#/$defs/l{}", i + 1);
        defs.insert(
            format!("l{i}"),
            serde_json::json!({ combinator: [{ "$ref": next }, { "$ref": next }] }),
        );
    }
    defs.insert(format!("l{levels}"), leaf);
    m06_schema_doc(serde_json::json!({ "$ref": "#/$defs/l0", "$defs": defs }))
}

#[test]
fn m06_ref_depth_cap_is_non_recoverable_inside_combinators() {
    use schema_check::{
        validate_json_bytes_against_schema, validate_ndjson_bytes_against_schema,
        MAX_SCHEMA_REF_DEPTH,
    };

    let self_cycle = serde_json::json!({ "a": { "$ref": "#/$defs/a" } });
    let expect_cap = |schema: &str, instance: &[u8], label: &str| {
        let err = validate_json_bytes_against_schema(instance, schema)
            .expect_err("a capped branch must not be absorbed as a non-match");
        assert!(
            err.message.contains("MAX_SCHEMA_REF_DEPTH"),
            "{label}: {err}"
        );
    };

    // T-Agent reproduction 1: `oneOf` with a 33-hop chain beside a matching `integer` branch.
    let one_of_chain_33 = m06_schema_doc(serde_json::json!({
        "oneOf": [{ "$ref": "#/$defs/d1" }, { "type": "integer" }],
        "$defs": m06_chain_defs(MAX_SCHEMA_REF_DEPTH + 1),
    }));
    expect_cap(&one_of_chain_33, b"7", "oneOf[33-hop chain, integer]");
    // Neighboring valid case: the same layout with a 32-hop chain (at the cap) evaluates
    // normally, with exactly one matching branch for each instance.
    let one_of_chain_32 = m06_schema_doc(serde_json::json!({
        "oneOf": [{ "$ref": "#/$defs/d1" }, { "type": "string" }],
        "$defs": m06_chain_defs(MAX_SCHEMA_REF_DEPTH),
    }));
    validate_json_bytes_against_schema(b"7", &one_of_chain_32)
        .expect("32-hop chain branch matches; string branch does not");
    validate_json_bytes_against_schema(b"\"x\"", &one_of_chain_32)
        .expect("only the string branch matches");

    // T-Agent reproduction 2: `oneOf` with a self-cycle beside a matching `integer` branch.
    let one_of_cycle = m06_schema_doc(serde_json::json!({
        "oneOf": [{ "$ref": "#/$defs/a" }, { "type": "integer" }],
        "$defs": self_cycle.clone(),
    }));
    expect_cap(&one_of_cycle, b"7", "oneOf[self-cycle, integer]");

    // `anyOf` with the capped branch first.
    let any_of_cycle = m06_schema_doc(serde_json::json!({
        "anyOf": [{ "$ref": "#/$defs/a" }, { "type": "integer" }],
        "$defs": self_cycle.clone(),
    }));
    expect_cap(&any_of_cycle, b"7", "anyOf[self-cycle, integer]");

    // Nested `oneOf[anyOf[capped, X], Y]`, with both the cycle and the 33-hop chain.
    let nested_cycle = m06_schema_doc(serde_json::json!({
        "oneOf": [
            { "anyOf": [{ "$ref": "#/$defs/a" }, { "type": "integer" }] },
            { "type": "string" }
        ],
        "$defs": self_cycle.clone(),
    }));
    expect_cap(
        &nested_cycle,
        b"7",
        "oneOf[anyOf[self-cycle, integer], string]",
    );
    let nested_chain = m06_schema_doc(serde_json::json!({
        "oneOf": [
            { "anyOf": [{ "$ref": "#/$defs/d1" }, { "type": "integer" }] },
            { "type": "string" }
        ],
        "$defs": m06_chain_defs(MAX_SCHEMA_REF_DEPTH + 1),
    }));
    expect_cap(
        &nested_chain,
        b"7",
        "oneOf[anyOf[33-hop chain, integer], string]",
    );

    // Limits also propagate through `items`, `properties` and `additionalProperties`.
    let under_items = m06_schema_doc(serde_json::json!({
        "type": "array",
        "items": { "anyOf": [{ "$ref": "#/$defs/a" }, { "type": "integer" }] },
        "$defs": self_cycle.clone(),
    }));
    expect_cap(&under_items, b"[1,2]", "items/anyOf");
    let under_props = m06_schema_doc(serde_json::json!({
        "type": "object",
        "properties": { "p": { "oneOf": [{ "$ref": "#/$defs/a" }, { "type": "integer" }] } },
        "additionalProperties": { "anyOf": [{ "$ref": "#/$defs/a" }, { "type": "integer" }] },
        "$defs": self_cycle.clone(),
    }));
    expect_cap(&under_props, br#"{"p":1}"#, "properties/oneOf");
    expect_cap(&under_props, br#"{"q":1}"#, "additionalProperties/anyOf");

    // NDJSON entry point uses the same non-recoverable path.
    let err = validate_ndjson_bytes_against_schema(b"7\n", &one_of_cycle).unwrap_err();
    assert!(err.message.contains("MAX_SCHEMA_REF_DEPTH"), "{err}");

    // Malformed-schema branches are also non-recoverable (previously absorbed as non-matches).
    let unresolved = m06_schema_doc(serde_json::json!({
        "anyOf": [{ "$ref": "#/$defs/missing" }, { "type": "integer" }],
        "$defs": {},
    }));
    let err = validate_json_bytes_against_schema(b"7", &unresolved).unwrap_err();
    assert!(err.message.contains("unresolved $ref"), "{err}");
    let bad_regex = m06_schema_doc(serde_json::json!({
        "anyOf": [{ "type": "string", "pattern": "(" }, { "type": "string" }],
    }));
    let err = validate_json_bytes_against_schema(b"\"x\"", &bad_regex).unwrap_err();
    assert!(
        err.message.contains("invalid schema regex pattern"),
        "{err}"
    );

    // `anyOf` short-circuits at the first matching branch, so a capped branch after a match is
    // never evaluated (no limit is reached).
    let any_of_match_first = m06_schema_doc(serde_json::json!({
        "anyOf": [{ "type": "integer" }, { "$ref": "#/$defs/a" }],
        "$defs": self_cycle,
    }));
    validate_json_bytes_against_schema(b"7", &any_of_match_first).unwrap();
}

#[test]
fn m06_schema_eval_step_budget_bounds_branching_ref_structures() {
    use schema_check::{
        validate_json_bytes_counting_steps, MAX_SCHEMA_REF_DEPTH, MIN_SCHEMA_EVAL_STEP_BUDGET,
        SCHEMA_EVAL_STEPS_PER_INSTANCE_VALUE,
    };

    assert_eq!(MIN_SCHEMA_EVAL_STEP_BUDGET, 65_536);
    assert_eq!(SCHEMA_EVAL_STEPS_PER_INSTANCE_VALUE, 64);

    // T-Agent F2 reproduction: a branching `$ref` cycle (about 2^33 evaluations without limits)
    // ends after a bounded number of steps.
    let branching_cycle = m06_schema_doc(serde_json::json!({
        "$ref": "#/$defs/a",
        "$defs": { "a": { "anyOf": [{ "$ref": "#/$defs/a" }, { "$ref": "#/$defs/a" }] } },
    }));
    let (result, steps) = validate_json_bytes_counting_steps(b"7", &branching_cycle);
    let err = result.unwrap_err();
    assert!(
        err.message.contains("MAX_SCHEMA_REF_DEPTH") || err.message.contains("step budget"),
        "{err}"
    );
    assert!(
        steps <= MIN_SCHEMA_EVAL_STEP_BUDGET,
        "branching cycle used {steps} steps"
    );

    // Acyclic binary ladders below the `$ref` depth cap: only the step budget can stop them.
    // A 31-level ladder (32 `$ref` resolutions deep) would need 4 * 2^31 - 2 steps.
    let levels = MAX_SCHEMA_REF_DEPTH - 1;
    for (combinator, leaf) in [
        ("anyOf", serde_json::json!({ "type": "string" })),
        ("oneOf", serde_json::json!({ "type": "integer" })),
    ] {
        let ladder = m06_ladder_schema(combinator, levels, leaf);
        let (result, steps) = validate_json_bytes_counting_steps(b"7", &ladder);
        let err = result.unwrap_err();
        assert!(err.message.contains("step budget"), "{combinator}: {err}");
        // A one-value instance gets exactly the floor budget, and evaluation stops there.
        assert_eq!(steps, MIN_SCHEMA_EVAL_STEP_BUDGET, "{combinator}");
    }

    // Neighboring valid case: a 10-level failing `anyOf` ladder costs exactly 4 * 2^10 - 2 steps,
    // stays under budget, and reports the ordinary instance mismatch (not a limit).
    let small = m06_ladder_schema("anyOf", 10, serde_json::json!({ "type": "string" }));
    let (result, steps) = validate_json_bytes_counting_steps(b"7", &small);
    let err = result.unwrap_err();
    assert!(
        err.message.contains("does not match expected type"),
        "{err}"
    );
    assert_eq!(steps, 4 * (1u64 << 10) - 2);
    let (result, steps) = validate_json_bytes_counting_steps(b"\"x\"", &small);
    result.unwrap();
    // Root node + (ladder node + first `$ref` branch) per level + leaf.
    assert_eq!(
        steps,
        1 + 2 * 10 + 1,
        "anyOf short-circuits on the first matching branch"
    );

    // The budget scales with instance size: a 2,000-value array validates against a schema
    // costing 2 steps per item plus the root, far above the floor-only budget for 1 value.
    let items = m06_schema_doc(serde_json::json!({
        "type": "array",
        "items": { "$ref": "#/$defs/n" },
        "$defs": { "n": { "type": "integer" } },
    }));
    // Justification check for SCHEMA_EVAL_STEPS_PER_INSTANCE_VALUE: the costliest bundled path
    // (all-null `columnar_table` cells, which try every `anyOf` branch) stays within 6 steps per
    // instance value.
    fn count_values(v: &serde_json::Value) -> u64 {
        1 + match v {
            serde_json::Value::Array(a) => a.iter().map(count_values).sum(),
            serde_json::Value::Object(o) => o.values().map(count_values).sum(),
            _ => 0,
        }
    }
    let table = serde_json::json!({
        "schema_version": 1,
        "table_format": "stcl-json-v1",
        "row_count": 200,
        "columns": [{ "name": "c", "dtype": "utf8", "nullable": true }],
        "rows": vec![vec![serde_json::Value::Null; 5]; 200],
    });
    let (result, steps) = validate_json_bytes_counting_steps(
        &serde_json::to_vec(&table).unwrap(),
        schema_check::COLUMNAR_TABLE_SCHEMA_JSON,
    );
    result.unwrap();
    assert!(
        steps <= 6 * count_values(&table),
        "{steps} steps for {} values",
        count_values(&table)
    );

    let big: Vec<u32> = (0..2_000).collect();
    let (result, steps) =
        validate_json_bytes_counting_steps(&serde_json::to_vec(&big).unwrap(), &items);
    result.unwrap();
    assert_eq!(steps, 1 + 2 * 2_000);
}

/// Every schema node that `validate_value_node` can evaluate against the *same* instance value
/// when entered at `schema` (the node itself, its `$ref` target, and `oneOf` / `anyOf`
/// candidates, recursively), with multiplicity.
fn m06_tagent_same_value_visits<'a>(
    schema: &'a serde_json::Value,
    root: &'a serde_json::Value,
    out: &mut Vec<&'a serde_json::Value>,
) {
    out.push(schema);
    let Some(obj) = schema.as_object() else {
        return;
    };
    if let Some(r) = obj.get("$ref").and_then(serde_json::Value::as_str) {
        let name = r.strip_prefix("#/$defs/").expect("local $defs ref");
        m06_tagent_same_value_visits(&root["$defs"][name], root, out);
    }
    for kw in ["oneOf", "anyOf"] {
        if let Some(arr) = obj.get(kw).and_then(serde_json::Value::as_array) {
            for candidate in arr {
                m06_tagent_same_value_visits(candidate, root, out);
            }
        }
    }
}

/// Upper bound on the evaluation steps charged to any single instance value under `entry`
/// schemas, over every instance shape (no short-circuiting assumed).
fn m06_tagent_max_steps_per_value(
    entry: &[&serde_json::Value],
    root: &serde_json::Value,
    depth: usize,
) -> usize {
    use std::collections::BTreeSet;
    assert!(depth < 64, "shipped v1 schemas must not be recursive");
    let mut here = Vec::new();
    for s in entry {
        m06_tagent_same_value_visits(s, root, &mut here);
    }
    let mut worst = here.len();
    let items: Vec<&serde_json::Value> = here.iter().filter_map(|t| t.get("items")).collect();
    if !items.is_empty() {
        worst = worst.max(m06_tagent_max_steps_per_value(&items, root, depth + 1));
    }
    let mut names: BTreeSet<Option<&str>> = BTreeSet::new();
    names.insert(None); // a member name listed in no `properties`
    for t in &here {
        if let Some(props) = t.get("properties").and_then(serde_json::Value::as_object) {
            names.extend(props.keys().map(|k| Some(k.as_str())));
        }
    }
    for name in names {
        let children: Vec<&serde_json::Value> = here
            .iter()
            .filter_map(|t| {
                let listed = name.and_then(|k| t.get("properties").and_then(|p| p.get(k)));
                match (listed, t.get("additionalProperties")) {
                    (Some(ps), _) => Some(ps),
                    (None, Some(add @ serde_json::Value::Object(_))) => Some(add),
                    _ => None,
                }
            })
            .collect();
        if !children.is_empty() {
            worst = worst.max(m06_tagent_max_steps_per_value(&children, root, depth + 1));
        }
    }
    worst
}

#[test]
fn m06_tagent_shipped_schemas_never_exceed_the_scaled_step_budget() {
    use schema_check::{
        COLUMNAR_TABLE_SCHEMA_JSON, EVENT_SCHEMA_JSON, GRAPH_SCHEMA_JSON, LINEAGE_SCHEMA_JSON,
        MANIFEST_SCHEMA_JSON, MATERIALIZATION_SCHEMA_JSON, METRIC_SCHEMA_JSON,
        REGISTRY_SCHEMA_JSON, RUN_SCHEMA_JSON, SCHEMA_EVAL_STEPS_PER_INSTANCE_VALUE,
        SPAN_SCHEMA_JSON,
    };

    // Steps for a document are at most `sum(visits per value) <= max_visits * values`, so a
    // per-value bound at or below SCHEMA_EVAL_STEPS_PER_INSTANCE_VALUE proves the budget
    // `max(MIN, 64 * values)` can never reject any instance (valid or not, of any size) under
    // the bundled schemas, including the derived NDJSON line schemas (`$defs` entry points).
    let shipped = [
        ("manifest", MANIFEST_SCHEMA_JSON, None),
        ("run", RUN_SCHEMA_JSON, None),
        ("graph", GRAPH_SCHEMA_JSON, None),
        ("registry", REGISTRY_SCHEMA_JSON, None),
        (
            "registry_update line",
            REGISTRY_SCHEMA_JSON,
            Some("DatasetEntryV1"),
        ),
        ("lineage", LINEAGE_SCHEMA_JSON, None),
        (
            "lineage_edge line",
            LINEAGE_SCHEMA_JSON,
            Some("LineageEdgeV1"),
        ),
        ("span", SPAN_SCHEMA_JSON, None),
        ("event", EVENT_SCHEMA_JSON, None),
        ("metric", METRIC_SCHEMA_JSON, None),
        ("materialization", MATERIALIZATION_SCHEMA_JSON, None),
        ("columnar_table", COLUMNAR_TABLE_SCHEMA_JSON, None),
    ];
    let mut report = Vec::new();
    for (label, raw, def) in shipped {
        let root: serde_json::Value = serde_json::from_str(raw).unwrap();
        let entry = match def {
            Some(name) => &root["$defs"][name],
            None => &root,
        };
        assert!(entry.is_object(), "{label}");
        let worst = m06_tagent_max_steps_per_value(&[entry], &root, 0) as u64;
        report.push(format!("{label}={worst}"));
        assert!(
            worst <= SCHEMA_EVAL_STEPS_PER_INSTANCE_VALUE / 4,
            "{label}: worst-case {worst} steps per value leaves under 4x headroom"
        );
    }
    // The documented costliest path (`columnar_table` cells: `items` + `anyOf` + 5 branches).
    assert!(
        report.contains(&"columnar_table=6".to_string()),
        "{report:?}"
    );

    // The validator silently ignores keywords it does not implement (`allOf`, `not`,
    // `if`/`then`/`else`, `prefixItems`, `contains`, ...). Production only evaluates bundled
    // schemas, so pin that every bundled schema uses only implemented assertions/applicators or
    // annotation-only keywords: adding an unimplemented keyword must fail here, not fail open.
    const IMPLEMENTED: &[&str] = &[
        "$ref",
        "oneOf",
        "anyOf",
        "type",
        "const",
        "enum",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "items",
        "maxProperties",
        "required",
        "properties",
        "additionalProperties",
    ];
    const NON_ASSERTING: &[&str] = &[
        "$schema",
        "$id",
        "$defs",
        "$comment",
        "title",
        "description",
        "format",
        "default",
        "examples",
    ];
    fn walk(node: &serde_json::Value, at: &str, bad: &mut Vec<String>) {
        let Some(obj) = node.as_object() else {
            bad.push(format!("{at}: non-object schema node"));
            return;
        };
        for (kw, v) in obj {
            if !IMPLEMENTED.contains(&kw.as_str()) && !NON_ASSERTING.contains(&kw.as_str()) {
                bad.push(format!("{at}: unimplemented keyword {kw}"));
            }
            match (kw.as_str(), v) {
                ("$defs" | "properties", serde_json::Value::Object(m)) => {
                    for (name, sub) in m {
                        walk(sub, &format!("{at}/{kw}/{name}"), bad);
                    }
                }
                ("items", sub) | ("additionalProperties", sub @ serde_json::Value::Object(_)) => {
                    walk(sub, &format!("{at}/{kw}"), bad)
                }
                ("oneOf" | "anyOf", serde_json::Value::Array(arr)) => {
                    for (i, sub) in arr.iter().enumerate() {
                        walk(sub, &format!("{at}/{kw}/{i}"), bad);
                    }
                }
                _ => {}
            }
        }
    }
    // Negative control: the walker flags unimplemented keywords at any nesting level.
    let mut bad = Vec::new();
    walk(
        &serde_json::json!({
            "allOf": [],
            "properties": { "p": { "items": { "not": {} } } },
            "$defs": { "d": { "anyOf": [{ "if": {} }] } }
        }),
        "control",
        &mut bad,
    );
    assert_eq!(bad.len(), 3, "{bad:#?}");
    bad.clear();
    for (label, raw, _) in shipped {
        walk(&serde_json::from_str(raw).unwrap(), label, &mut bad);
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Create a directory symlink (Unix / privileged Windows) or an unprivileged NTFS directory
/// junction (`mklink /J` on Windows), which sets `FILE_ATTRIBUTE_REPARSE_POINT` without requiring
/// Administrator or Developer Mode (`H-01` / `AUD-H07`).
fn create_test_dir_link_or_junction(target: &std::path::Path, link: &std::path::Path) {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link)
            .expect("unix directory symlink creation should succeed");
    }
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_dir(target, link).is_ok() {
            return;
        }
        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                link.to_str().expect("utf-8 link path"),
                target.to_str().expect("utf-8 target path"),
            ])
            .output()
            .expect("spawn cmd mklink /J");
        assert!(
            status.status.success(),
            "NTFS junction creation failed: stdout={} stderr={}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
    }
}

fn remove_test_dir_link(link: &std::path::Path) {
    #[cfg(unix)]
    {
        let _ = fs::remove_file(link);
    }
    #[cfg(windows)]
    {
        let _ = fs::remove_dir(link);
    }
}

#[test]
fn t_bundle_lock_and_ancestor_dir_symlink_clobber_rejected() {
    use super::cas::{
        write_archived_generation_manifest_bytes, CheckpointRecipeKeyV1, CommittedHeadV1,
        RoundResumeStateV1, COMMITTED_HEAD_SCHEMA_V1, ROUND_RESUME_STATE_SCHEMA_V1,
    };
    use super::dp_ledger::{read_validated_dp_ledger_v2, DP_LEDGER_REL_PATH};
    use super::io::{path_is_present_confined, read_bytes_bounded_confined};
    use super::lock::{BundleLockError, BundleLockGuard, BUNDLE_LOCK_FILE_NAME};
    use sha2::{Digest, Sha256};
    use std::path::Path;

    let base = temp_dir("h01_lock_and_ancestor_confinement");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    // 1. `.bundle.lock` symlink / reparse point MUST fail closed before `try_lock` or truncation.
    {
        let run_id = RunId::from_bytes([0xE1; 16]);
        let bundle = create_bundle(&base, run_id).unwrap();
        let lock_path = bundle.run_dir().join(BUNDLE_LOCK_FILE_NAME);
        let outside_victim = base.join("lock_victim.txt");
        let sentinel = b"SENSITIVE_VICTIM_BYTES_DO_NOT_TRUNCATE";
        fs::write(&outside_victim, sentinel).unwrap();

        // 1a. File symlink at `.bundle.lock` (always runs on Unix; runs on Windows when enabled).
        let _ = fs::remove_file(&lock_path);
        #[cfg(unix)]
        let file_sym_ok = {
            std::os::unix::fs::symlink(&outside_victim, &lock_path).unwrap();
            true
        };
        #[cfg(windows)]
        let file_sym_ok = std::os::windows::fs::symlink_file(&outside_victim, &lock_path).is_ok();
        if file_sym_ok {
            let err = BundleLockGuard::acquire(bundle.run_dir(), LockAcquisitionPolicy::FailFast)
                .expect_err("symlinked .bundle.lock must fail closed");
            assert!(
                matches!(err, BundleLockError::Io(ref e) if e.kind() == io::ErrorKind::InvalidData),
                "expected InvalidData on symlinked .bundle.lock, got {err:?}"
            );
            assert_eq!(
                fs::read(&outside_victim).unwrap(),
                sentinel,
                ".bundle.lock symlink clobbered or truncated outside victim"
            );
            let _ = fs::remove_file(&lock_path);
        }

        // 1b. Directory junction / symlink at `.bundle.lock` (runs unconditionally on BOTH Unix
        //     and unprivileged Windows!).
        let outside_lock_dir = base.join("outside_lock_dir");
        fs::create_dir_all(&outside_lock_dir).unwrap();
        create_test_dir_link_or_junction(&outside_lock_dir, &lock_path);
        let err = BundleLockGuard::acquire(bundle.run_dir(), LockAcquisitionPolicy::FailFast)
            .expect_err("dir symlink/junction at .bundle.lock must fail closed");
        assert!(
            matches!(err, BundleLockError::Io(ref e) if e.kind() == io::ErrorKind::InvalidData),
            "expected InvalidData on reparse/dir .bundle.lock, got {err:?}"
        );
        remove_test_dir_link(&lock_path);
        assert_eq!(fs::read(&outside_victim).unwrap(), sentinel);
    }

    // 2. Bundle root symlink/junction (including trailing separator `alias/`) MUST fail closed on
    //    `RunArtifactBundle::open`, `BundleLockGuard::acquire`, and `DataOpsSession::open`.
    {
        let run_id = RunId::from_bytes([0xE2; 16]);
        let bundle = create_bundle(&base, run_id).unwrap();
        let alias_root = base.join("runs").join("symlink_run_root");
        create_test_dir_link_or_junction(bundle.run_dir(), &alias_root);
        let alias_with_trailing_slash = PathBuf::from(format!("{}/", alias_root.display()));
        #[cfg(windows)]
        let alias_with_trailing_backslash = PathBuf::from(format!("{}\\", alias_root.display()));

        #[cfg(windows)]
        let root_probes = [
            &alias_root,
            &alias_with_trailing_slash,
            &alias_with_trailing_backslash,
        ];
        #[cfg(not(windows))]
        let root_probes = [&alias_root, &alias_with_trailing_slash];

        for probe in root_probes {
            let err = RunArtifactBundle::open(probe)
                .expect_err("RunArtifactBundle::open must reject symlink/junction root");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
            let lock_err = BundleLockGuard::acquire(probe, LockAcquisitionPolicy::FailFast)
                .expect_err("BundleLockGuard::acquire must reject symlink/junction root");
            assert!(
                matches!(lock_err, BundleLockError::Io(ref e) if e.kind() == io::ErrorKind::InvalidData),
                "{lock_err:?}"
            );
            let sess_err = DataOpsSession::open(
                probe,
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .expect_err("DataOpsSession::open must reject symlink/junction root");
            assert_eq!(sess_err.kind(), io::ErrorKind::InvalidData, "{sess_err}");
        }
        remove_test_dir_link(&alias_root);
    }

    // 3. `base/runs` symlink/junction during `RunArtifactBundle::create` MUST fail closed with
    //    zero files written inside the outside target.
    {
        let create_base = base.join("create_runs_escape");
        let outside_runs = base.join("outside_runs_target");
        fs::create_dir_all(&create_base).unwrap();
        fs::create_dir_all(&outside_runs).unwrap();
        let runs_link = create_base.join("runs");
        create_test_dir_link_or_junction(&outside_runs, &runs_link);
        let err = create_bundle(&create_base, RunId::from_bytes([0xE3; 16]))
            .expect_err("create must reject symlinked/junctioned base/runs");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
        assert!(
            fs::read_dir(&outside_runs).unwrap().next().is_none(),
            "create wrote files into symlinked/junctioned outside_runs"
        );
        remove_test_dir_link(&runs_link);
    }

    // 4. Multi-level CAS ancestor symlink/junction (`blobs/` AND `blobs/sha256/`) MUST fail closed
    //    on write (`write_once_cas_blob`), read (`verify_cas_uri_exists`,
    //    `read_bytes_bounded_confined`), and `finalize_manifest`.
    {
        let run_id = RunId::from_bytes([0xE4; 16]);
        let bundle = create_bundle(&base, run_id).unwrap();
        let payload = b"cas-ancestor-escape-payload";
        let digest: [u8; 32] = Sha256::digest(payload).into();
        let hex_digest = hex_lower(&digest);
        let uri = format!("cas://sha256/{hex_digest}");
        let rel = Path::new("blobs").join("sha256").join(&hex_digest);

        // 4a. Replace `blobs/` with symlink/junction to outside dir containing real `sha256/<hex>`.
        let outside_blobs = base.join("outside_blobs");
        fs::create_dir_all(outside_blobs.join("sha256")).unwrap();
        fs::write(outside_blobs.join("sha256").join(&hex_digest), payload).unwrap();
        let blobs_dir = bundle.run_dir().join("blobs");
        fs::remove_dir_all(&blobs_dir).unwrap();
        create_test_dir_link_or_junction(&outside_blobs, &blobs_dir);

        let w_err = write_once_cas_blob(bundle.run_dir(), &digest, payload)
            .expect_err("write_once_cas_blob must reject symlinked/junctioned blobs/");
        assert_eq!(w_err.kind(), io::ErrorKind::InvalidData, "{w_err}");
        let r_err = verify_cas_uri_exists(bundle.run_dir(), &uri, Some(payload.len() as u64))
            .expect_err("verify_cas_uri_exists must reject symlinked/junctioned blobs/");
        assert_eq!(r_err.kind(), io::ErrorKind::InvalidData, "{r_err}");
        let b_err = read_bytes_bounded_confined(bundle.run_dir(), &rel, MAX_SINGLE_ARTIFACT_BYTES)
            .expect_err("read_bytes_bounded_confined must reject symlinked/junctioned blobs/");
        assert_eq!(b_err.kind(), io::ErrorKind::InvalidData, "{b_err}");
        let f_err = finalize_unsigned(&bundle)
            .expect_err("finalize_manifest must fail closed on symlinked/junctioned blobs/");
        assert_eq!(f_err.kind(), io::ErrorKind::InvalidData, "{f_err}");
        remove_test_dir_link(&blobs_dir);

        // 4b. Real `blobs/` directory, but `blobs/sha256/` is a symlink/junction to outside dir.
        let outside_sha256 = base.join("outside_sha256");
        fs::create_dir_all(&outside_sha256).unwrap();
        fs::create_dir_all(&blobs_dir).unwrap();
        let sha_dir = blobs_dir.join("sha256");
        create_test_dir_link_or_junction(&outside_sha256, &sha_dir);

        let w2_err = write_once_cas_blob(bundle.run_dir(), &digest, payload)
            .expect_err("write_once_cas_blob must reject symlinked/junctioned blobs/sha256/");
        assert_eq!(w2_err.kind(), io::ErrorKind::InvalidData, "{w2_err}");
        assert!(
            fs::read_dir(&outside_sha256).unwrap().next().is_none(),
            "write_once_cas_blob wrote into outside_sha256"
        );
        fs::write(outside_sha256.join(&hex_digest), payload).unwrap();
        let r2_err = verify_cas_uri_exists(bundle.run_dir(), &uri, Some(payload.len() as u64))
            .expect_err("verify_cas_uri_exists must reject symlinked/junctioned blobs/sha256/");
        assert_eq!(r2_err.kind(), io::ErrorKind::InvalidData, "{r2_err}");
        remove_test_dir_link(&sha_dir);
    }

    // 5. `datasets/`, `checkpoints/`, and `dp/` ancestor symlink/junction escapes fail closed
    //    across DataOps, checkpoints, DP ledger, and manifest verification.
    {
        let run_id = RunId::from_bytes([0xE5; 16]);
        let bundle = create_bundle(&base, run_id).unwrap();

        // 5a. `checkpoints/` replaced by symlink/junction.
        let outside_ckpt = base.join("outside_checkpoints");
        fs::create_dir_all(&outside_ckpt).unwrap();
        let ckpt_dir = bundle.run_dir().join("checkpoints");
        create_test_dir_link_or_junction(&outside_ckpt, &ckpt_dir);

        let head = CommittedHeadV1 {
            schema_version: COMMITTED_HEAD_SCHEMA_V1,
            run_id,
            generation: 1,
            round_id: 0,
            manifest_sha256: "a".repeat(64),
            resume_state_cas_uri: format!("cas://sha256/{}", "b".repeat(64)),
            committed_unix_nanos: 1,
        };
        assert_eq!(
            with_lock(bundle.run_dir(), |cap| write_committed_head_v1(
                cap,
                bundle.run_dir(),
                &head
            ))
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            with_lock(bundle.run_dir(), |cap| {
                write_archived_generation_manifest_bytes(cap, bundle.run_dir(), 1, b"{}")
            })
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );
        let rstate = RoundResumeStateV1 {
            schema_version: ROUND_RESUME_STATE_SCHEMA_V1,
            run_id,
            round_id: 0,
            checkpoint_asset_key: "checkpoint://round/0".to_string(),
            recipe_key: CheckpointRecipeKeyV1::genesis(run_id),
            content_digest: CheckpointContentDigestV1::from_bytes_slice(b"x"),
            blob_uri: format!("cas://sha256/{}", "c".repeat(64)),
            blob_bytes: 1,
            parameter_count: 1,
            committed_unix_nanos: 1,
        };
        assert_eq!(
            with_lock(bundle.run_dir(), |cap| write_round_resume_state(
                cap,
                bundle.run_dir(),
                &rstate
            ))
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            read_committed_head_v1(bundle.run_dir()).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            read_verified_round_resume_state(bundle.run_dir())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert!(fs::read_dir(&outside_ckpt).unwrap().next().is_none());
        remove_test_dir_link(&ckpt_dir);

        // 5a-2. Real `checkpoints/` dir with valid `committed_head.json`, missing active
        //       `manifest.json`, and `checkpoints/manifests/` replaced by a symlink/junction ->
        //       `verify_committed_head` MUST fail closed with `InvalidData`!
        {
            let outside_arch = base.join("outside_ckpt_manifests");
            fs::create_dir_all(&outside_arch).unwrap();
            let valid_manifest_bytes = fs::read(bundle.run_dir().join("manifest.json")).unwrap();
            let valid_manifest_sha = hex_lower(&Sha256::digest(&valid_manifest_bytes));
            fs::write(
                outside_arch.join("gen_00000000000000000001.manifest.json"),
                &valid_manifest_bytes,
            )
            .unwrap();
            let head_arch = CommittedHeadV1 {
                schema_version: COMMITTED_HEAD_SCHEMA_V1,
                run_id,
                generation: 1,
                round_id: 0,
                manifest_sha256: valid_manifest_sha,
                resume_state_cas_uri: format!("cas://sha256/{}", "b".repeat(64)),
                committed_unix_nanos: 1,
            };
            with_lock(bundle.run_dir(), |cap| {
                write_committed_head_v1(cap, bundle.run_dir(), &head_arch)
            })
            .unwrap();
            let arch_dir = bundle.run_dir().join("checkpoints").join("manifests");
            create_test_dir_link_or_junction(&outside_arch, &arch_dir);
            let orig_manifest_backup = valid_manifest_bytes;
            fs::remove_file(bundle.run_dir().join("manifest.json")).unwrap();
            let err = bundle
                .verify_committed_head(&TrustPolicy::LegacyPermissive)
                .expect_err(
                    "verify_committed_head must reject symlinked/junctioned checkpoints/manifests/",
                );
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
            remove_test_dir_link(&arch_dir);
            fs::remove_dir_all(bundle.run_dir().join("checkpoints")).unwrap();
            fs::write(
                bundle.run_dir().join("manifest.json"),
                &orig_manifest_backup,
            )
            .unwrap();
        }

        // 5b. `dp/` replaced by symlink/junction.
        let outside_dp = base.join("outside_dp");
        fs::create_dir_all(&outside_dp).unwrap();
        let dp_dir = bundle.run_dir().join("dp");
        create_test_dir_link_or_junction(&outside_dp, &dp_dir);
        assert_eq!(
            path_is_present_confined(bundle.run_dir(), Path::new(DP_LEDGER_REL_PATH))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            read_validated_dp_ledger_v2(bundle.run_dir())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        remove_test_dir_link(&dp_dir);

        // 5c. `datasets/` replaced by symlink/junction -> `verify_and_load` fails with
        //     `InvalidData` mentioning `"escapes bundle root"`, and `DataOpsSession::open` /
        //     `sync_required_v1` / `write_dataset_registry` all fail closed.
        let outside_ds = base.join("outside_datasets");
        fs::create_dir_all(&outside_ds).unwrap();
        for name in [
            "registry.json",
            "lineage.json",
            "materializations.ndjson",
            "registry_updates.ndjson",
            "lineage_edges.ndjson",
        ] {
            fs::copy(
                bundle.run_dir().join("datasets").join(name),
                outside_ds.join(name),
            )
            .unwrap();
        }
        let ds_dir = bundle.run_dir().join("datasets");
        fs::remove_dir_all(&ds_dir).unwrap();
        create_test_dir_link_or_junction(&outside_ds, &ds_dir);

        let verify_err = bundle
            .verify_and_load(&TrustPolicy::LegacyPermissive)
            .expect_err("verify_and_load must reject symlinked/junctioned datasets/");
        assert_eq!(verify_err.kind(), io::ErrorKind::InvalidData);
        assert!(
            verify_err.to_string().contains("escapes bundle root"),
            "ancestor escape should report bundle root escape: {verify_err}"
        );
        assert_eq!(
            bundle.sync_required_v1().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            with_lock(bundle.run_dir(), |cap| bundle
                .write_dataset_registry(cap, &DatasetRegistryV1::default()))
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            DataOpsSession::open(
                bundle.run_dir(),
                ArtifactWriteProfile::strict_final_only(),
                LockAcquisitionPolicy::FailFast,
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );
        remove_test_dir_link(&ds_dir);
    }

    // 6. Regular-file ancestor (non-symlink) reports non-directory ancestor error, NOT symlink.
    {
        let run_id = RunId::from_bytes([0xE6; 16]);
        let bundle = create_bundle(&base, run_id).unwrap();
        fs::write(
            bundle
                .run_dir()
                .join("artifacts")
                .join("regular_file_not_a_dir"),
            b"not-a-directory",
        )
        .unwrap();
        let manifest_path = bundle.run_dir().join("manifest.json");
        let mut manifest: ManifestV1 = read_json(&manifest_path).unwrap();
        manifest.entries.push(ManifestEntryV1 {
            path: "artifacts/regular_file_not_a_dir/child.txt".to_string(),
            sha256: "0".repeat(64),
            bytes: 1,
            required: false,
        });
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let err = bundle
            .validate_manifest()
            .expect_err("file ancestor must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("expected directory ancestor")
                && !err.to_string().contains("dangling symlink"),
            "unexpected error for regular-file ancestor: {err}"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_portable_manifest_paths_windows_reserved_trailing_root_aliases_and_case_collisions() {
    use super::bundle::validate_manifest_path;

    // 1. Root `manifest.json` aliases and directory-prefix children rejected identically on Unix
    //    and Windows; nested `sub/manifest.json` allowed.
    for bad_root_alias in [
        "manifest.json",
        "MANIFEST.JSON",
        "Manifest.Json",
        "manifest.json.",
        "manifest.json ",
        "MANIFEST.JSON.",
        "Manifest.Json ",
        "manifest.json/child.txt",
        "MANIFEST.JSON/child.txt",
        "Manifest.Json/nested/file.json",
    ] {
        let err = validate_manifest_path(bad_root_alias).unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "expected root alias rejection for {bad_root_alias:?}: {err}"
        );
    }
    validate_manifest_path("sub/manifest.json").expect("nested sub/manifest.json must be allowed");

    // 2. Windows reserved DOS device names (root + nested, with/without extension, spaces before
    //    dot, superscript digits) rejected identically on Unix and Windows.
    for bad_device in [
        "CON",
        "con",
        "CON.txt",
        "con .json",
        "PRN",
        "prn.log",
        "AUX",
        "aux.bin",
        "NUL",
        "nul.ndjson",
        "COM0",
        "COM1",
        "com9.txt",
        "COM\u{00B9}",
        "com\u{00B2}.bin",
        "COM\u{00B3}",
        "LPT0",
        "LPT1",
        "lpt9.json",
        "LPT\u{00B9}",
        "lpt\u{00B2}.txt",
        "LPT\u{00B3}",
        "CONIN$",
        "conout$.txt",
        "datasets/NUL",
        "sub/COM1.bin/x.json",
        "sub/aux/file.json",
    ] {
        let err = validate_manifest_path(bad_device).unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "expected reserved device rejection for {bad_device:?}: {err}"
        );
    }

    // 3. Trailing dots, trailing spaces, spaces, tilde, non-ASCII, and Windows forbidden portable
    //    characters rejected under strict portable ASCII grammar (`REV-08`, Amendment G `A3`).
    for bad_portable in [
        "foo.",
        "foo..",
        "foo ",
        "sub./file.json",
        "sub /file.json",
        "sub/my file.json",
        "a<b.txt",
        "a>b.txt",
        "a\"b.txt",
        "a|b.txt",
        "a?b.txt",
        "a*b.txt",
        "sub/file.txt:ads",
        "MANIFE~1.JSO",
        "manife\u{017F}t.json",
    ] {
        let err = validate_manifest_path(bad_portable).unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "expected portable path rejection for {bad_portable:?}: {err}"
        );
    }

    // 4. Valid neighboring names accepted.
    for good in [
        "console.json",
        "null.json",
        "com10.bin",
        "lpt10.log",
        "common/file.json",
        "sub/.hidden",
        "sub/my_file.json",
        "sub/..hidden",
        "sub/manifest.json",
    ] {
        validate_manifest_path(good)
            .unwrap_or_else(|e| panic!("valid path {good:?} should pass: {e}"));
    }

    // 5. Manifest-level case-folded path duplicates, directory casing conflicts, and file-vs-dir
    //    prefix collisions rejected identically on Unix & Windows by `verify_and_load` AND
    //    `verify_committed_head`.
    let base = temp_dir("h01_portable_manifest_collisions");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xE7; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let manifest_path = bundle.run_dir().join("manifest.json");
    let baseline: ManifestV1 = read_json(&manifest_path).unwrap();

    let collision_pairs: &[(&str, &str, &str)] = &[
        (
            "ascii_file_case",
            "artifacts/Foo.json",
            "artifacts/foo.json",
        ),
        (
            "unicode_file_case",
            "artifacts/Caf\u{00E9}.json",
            "artifacts/caf\u{00E9}.json",
        ),
        (
            "unicode_greek_sigma_case",
            "artifacts/a\u{03A3}.json",
            "artifacts/a\u{03C3}.json",
        ),
        (
            "unicode_long_s_case",
            "artifacts/\u{017F}.json",
            "artifacts/S.json",
        ),
        ("dir_case_conflict", "Sub/a.json", "sub/b.json"),
        (
            "file_dir_exact",
            "artifacts/node",
            "artifacts/node/child.json",
        ),
        (
            "file_dir_folded",
            "artifacts/Node",
            "artifacts/node/child.json",
        ),
        (
            "dir_file_folded_reverse",
            "artifacts/node/child.json",
            "artifacts/Node",
        ),
    ];

    for (label, p1, p2) in collision_pairs {
        let mut m = baseline.clone();
        m.entries.push(ManifestEntryV1 {
            path: (*p1).to_string(),
            sha256: "a".repeat(64),
            bytes: 1,
            required: false,
        });
        m.entries.push(ManifestEntryV1 {
            path: (*p2).to_string(),
            sha256: "b".repeat(64),
            bytes: 1,
            required: false,
        });
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        let err = bundle
            .verify_and_load(&TrustPolicy::LegacyPermissive)
            .unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "{label} must fail verify_and_load: {err}"
        );
    }

    // Also prove root alias `MANIFEST.JSON` and reserved `datasets/NUL` fail `verify_and_load`.
    for bad_entry in [
        "MANIFEST.JSON",
        "manifest.json.",
        "manifest.json/child.txt",
        "MANIFEST.JSON/child.txt",
        "datasets/NUL",
        "artifacts/foo.",
    ] {
        let mut m = baseline.clone();
        m.entries.push(ManifestEntryV1 {
            path: bad_entry.to_string(),
            sha256: "c".repeat(64),
            bytes: 1,
            required: false,
        });
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        let err = bundle
            .verify_and_load(&TrustPolicy::LegacyPermissive)
            .unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "{bad_entry} must fail verify_and_load: {err}"
        );
    }

    // Also prove root alias `MANIFEST.JSON`, reserved `datasets/NUL`, trailing dot, and
    // case-folded collisions fail `verify_committed_head` (same `validate_manifest_entries_well_formed`
    // gate) as well as `verify_and_load` and `read_verified_ndjson_committed_prefix`.
    {
        use super::cas::{CommittedHeadV1, COMMITTED_HEAD_SCHEMA_V1};
        use sha2::{Digest, Sha256};

        for bad_rel in [
            "MANIFEST.JSON",
            "manifest.json/child.txt",
            "MANIFEST.JSON/child.txt",
            "datasets/NUL",
            "artifacts/foo.",
        ] {
            let err = bundle
                .read_verified_ndjson_committed_prefix(&baseline, bad_rel)
                .unwrap_err();
            assert_eq!(
                err.kind(),
                io::ErrorKind::InvalidData,
                "read_verified_ndjson_committed_prefix must reject {bad_rel}: {err}"
            );
        }

        let mut dup_manifest = baseline.clone();
        dup_manifest.entries.push(ManifestEntryV1 {
            path: "artifacts/CaseDup.json".to_string(),
            sha256: "a".repeat(64),
            bytes: 1,
            required: false,
        });
        dup_manifest.entries.push(ManifestEntryV1 {
            path: "artifacts/casedup.json".to_string(),
            sha256: "b".repeat(64),
            bytes: 1,
            required: false,
        });
        let raw = serde_json::to_vec_pretty(&dup_manifest).unwrap();
        let sha = hex_lower(&Sha256::digest(&raw));
        fs::write(&manifest_path, &raw).unwrap();
        let head = CommittedHeadV1 {
            schema_version: COMMITTED_HEAD_SCHEMA_V1,
            run_id,
            generation: 0,
            round_id: 0,
            manifest_sha256: sha,
            resume_state_cas_uri: format!("cas://sha256/{}", "d".repeat(64)),
            committed_unix_nanos: 1,
        };
        with_lock(bundle.run_dir(), |cap| {
            write_committed_head_v1(cap, bundle.run_dir(), &head)
        })
        .unwrap();
        let err = bundle
            .verify_committed_head(&TrustPolicy::LegacyPermissive)
            .expect_err("verify_committed_head must reject case-folded duplicate entries");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
    }

    // 6. On-disk `MANIFEST.JSON` (after removing lowercase `manifest.json`, works on all
    //    case-preserving filesystems: Linux, macOS APFS, AND Windows NTFS) MUST fail
    //    `finalize_manifest` rather than silently skipping or signing an alias.
    {
        let b_id = RunId::from_bytes([0xE8; 16]);
        let case_base = base.join("finalize_uppercase_manifest_alias");
        let b = create_bundle(&case_base, b_id).unwrap();
        fs::remove_file(b.run_dir().join("manifest.json")).unwrap();
        fs::write(b.run_dir().join("MANIFEST.JSON"), b"{}").unwrap();
        let err = finalize_unsigned(&b).unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "finalize_manifest must reject on-disk MANIFEST.JSON: {err}"
        );
    }

    // 7. On Unix filesystems, `finalize_manifest` rejects on-disk reserved device names,
    //    trailing dots, and (when the mount is case-sensitive, e.g. Linux ext4) `MANIFEST.JSON/`
    //    prefix directories and case-folded sibling files before writing `manifest.json`.
    #[cfg(unix)]
    {
        for bad_name in ["CON.txt", "trailing."] {
            let b_id = RunId::from_bytes([0xE9; 16]);
            let case_base = base.join(format!("unix_finalize_{}", bad_name.replace('.', "_")));
            let b = create_bundle(&case_base, b_id).unwrap();
            fs::write(b.run_dir().join(bad_name), b"bad").unwrap();
            let err = finalize_unsigned(&b).unwrap_err();
            assert_eq!(
                err.kind(),
                io::ErrorKind::InvalidData,
                "finalize_manifest must reject {bad_name}: {err}"
            );
        }
        // Probe case sensitivity dynamically so Linux ext4 enforces both cases while case-
        // insensitive macOS APFS does not falsely panic.
        let b_id = RunId::from_bytes([0xEA; 16]);
        let case_base = base.join("unix_finalize_case_dup");
        let b = create_bundle(&case_base, b_id).unwrap();
        let artifacts_dir = b.run_dir().join("artifacts");
        fs::write(artifacts_dir.join("Foo.txt"), b"1").unwrap();
        fs::write(artifacts_dir.join("foo.txt"), b"2").unwrap();
        let distinct_count = fs::read_dir(&artifacts_dir)
            .unwrap()
            .filter_map(Result::ok)
            .count();
        if distinct_count == 2 {
            let err = finalize_unsigned(&b)
                .expect_err("finalize_manifest must reject case-folded duplicate files");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");

            let b2 = create_bundle(
                base.join("unix_finalize_manifest_dir_prefix"),
                RunId::from_bytes([0xEB; 16]),
            )
            .unwrap();
            fs::create_dir_all(b2.run_dir().join("MANIFEST.JSON")).unwrap();
            fs::write(b2.run_dir().join("MANIFEST.JSON").join("evil.txt"), b"x").unwrap();
            let err2 = finalize_unsigned(&b2)
                .expect_err("finalize_manifest must reject MANIFEST.JSON/ prefix dir");
            assert_eq!(err2.kind(), io::ErrorKind::InvalidData, "{err2}");
        }
    }

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `F4-C` Cases 1 & 4: concurrent identical CAS writers via `tempfile = "=3.24.0"`
/// `persist_noclobber` and atomic reader visibility.
///
/// NOTE (honest claim scope): This test verifies non-clobbering publication and atomic reader
/// visibility across threads in a live OS process; it does NOT claim hardware power-loss
/// durability on Windows (where `sync_parent_dir` is a documented no-op and `tempfile 3.24.0`
/// invokes `MoveFileExW(..., 0)` without `MOVEFILE_WRITE_THROUGH`).
#[test]
fn t_f4c_cas_concurrent_identical_writers_and_reader_visibility() {
    use sha2::{Digest, Sha256};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Barrier,
    };
    use std::thread;

    let base = temp_dir("f4c_cas_concurrent_writers_reader");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xF1; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let run_dir = Arc::new(bundle.run_dir().to_path_buf());

    for round in 0..8u8 {
        let mut payload = vec![round.wrapping_mul(37).wrapping_add(11); 65_536];
        payload[0] = round;
        payload[65_535] = !round;
        let payload = Arc::new(payload);
        let digest: [u8; 32] = Sha256::digest(&*payload).into();
        let expected_path = run_dir
            .join("blobs")
            .join("sha256")
            .join(hex_lower(&digest));

        let writers = 8usize;
        let barrier = Arc::new(Barrier::new(writers + 1));
        let done = Arc::new(AtomicBool::new(false));

        let reader_path = expected_path.clone();
        let reader_payload = Arc::clone(&payload);
        let reader_barrier = Arc::clone(&barrier);
        let reader_done = Arc::clone(&done);
        let reader = thread::spawn(move || {
            let mut observed_complete = 0usize;
            reader_barrier.wait();
            while !reader_done.load(Ordering::Acquire) {
                match fs::read(&reader_path) {
                    Ok(bytes) => {
                        assert_eq!(
                            bytes.as_slice(),
                            reader_payload.as_slice(),
                            "concurrent CAS reader observed partial or torn bytes"
                        );
                        observed_complete += 1;
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => panic!("unexpected concurrent CAS read error: {e}"),
                }
            }
            let final_bytes = fs::read(&reader_path).expect("published CAS blob must be readable");
            assert_eq!(final_bytes.as_slice(), reader_payload.as_slice());
            observed_complete
        });

        let mut handles = Vec::with_capacity(writers);
        for _ in 0..writers {
            let rd = Arc::clone(&run_dir);
            let pl = Arc::clone(&payload);
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                b.wait();
                write_once_cas_blob(&rd, &digest, &pl)
            }));
        }

        for h in handles {
            let published = h
                .join()
                .expect("writer thread panicked")
                .expect("concurrent identical CAS writer must succeed");
            assert_eq!(published, expected_path);
        }
        done.store(true, Ordering::Release);
        let _ = reader.join().expect("reader thread panicked");

        let cas_dir = run_dir.join("blobs").join("sha256");
        let leftovers: Vec<_> = fs::read_dir(&cas_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(".staging."))
            })
            .collect();
        assert!(
            leftovers.is_empty(),
            "unexpected leftover staging files after concurrent CAS writes: {leftovers:?}"
        );
    }

    finalize_unsigned(&bundle).unwrap();
    bundle
        .verify_and_load(&TrustPolicy::LegacyPermissive)
        .unwrap();

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `F4-C` Cases 2 & 3: corrupt target untouched and `Unsupported`/`PermissionDenied`
/// publication errors fail closed with ZERO replacing-rename fallback and clean staging removal.
#[test]
fn t_f4c_cas_corrupt_target_untouched_and_fault_no_rename_fallback() {
    use super::io::cas_test_hooks;
    use sha2::{Digest, Sha256};

    let base = temp_dir("f4c_cas_corrupt_and_no_rename");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xF2; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let cas_dir = bundle.run_dir().join("blobs").join("sha256");

    for (idx, fault_kind) in [io::ErrorKind::Unsupported, io::ErrorKind::PermissionDenied]
        .into_iter()
        .enumerate()
    {
        let payload = format!("f4c-no-rename-payload-{idx}").into_bytes();
        let digest: [u8; 32] = Sha256::digest(&payload).into();
        let target = cas_dir.join(hex_lower(&digest));

        let _guard = cas_test_hooks::arm_next_publish_fault(fault_kind);
        let err = write_once_cas_blob(bundle.run_dir(), &digest, &payload)
            .expect_err("injected publish fault must fail closed without rename fallback");
        assert_eq!(err.kind(), fault_kind, "unexpected error kind: {err}");
        assert!(
            !target.exists(),
            "destination CAS blob must not exist after failed persist_noclobber"
        );
        let staging_leftovers: Vec<_> = fs::read_dir(&cas_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(".staging."))
            })
            .collect();
        assert!(
            staging_leftovers.is_empty(),
            "staging file must be cleaned up on publish fault: {staging_leftovers:?}"
        );
    }

    let payload = b"authentic-immutable-cas-object-v2";
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let target = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();

    let mut corrupt = payload.to_vec();
    corrupt[0] ^= 0xAA;
    fs::write(&target, &corrupt).unwrap();
    // Fast-path pre-check:
    let err = write_once_cas_blob(bundle.run_dir(), &digest, payload)
        .expect_err("corrupt existing CAS object must fail SHA-256 verification");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(fs::read(&target).unwrap(), corrupt);

    // Post-staging `persist_noclobber` race path (bypassing pre-check so `tempfile` stages,
    // calls `persist_noclobber`, hits `AlreadyExists`, cleans up staging, and rejects corrupt
    // target without overwriting):
    {
        let _bypass = cas_test_hooks::arm_next_bypass_existence_fast_path();
        let err_race = write_once_cas_blob(bundle.run_dir(), &digest, payload).expect_err(
            "post-staging persist_noclobber collision on corrupt target must fail closed",
        );
        assert_eq!(err_race.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&target).unwrap(), corrupt);
    }
    let race_leftovers: Vec<_> = fs::read_dir(&cas_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with(".staging."))
        })
        .collect();
    assert!(
        race_leftovers.is_empty(),
        "staging file must be cleaned up after post-staging AlreadyExists on corrupt target: {race_leftovers:?}"
    );

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `F4-C` Cases 7, 8, 9 + `REV-05`: newly created ancestor-directory sync in
/// `ensure_dir_confined`, post-publication dir-sync failure retaining published blob (no rollback
/// deletion), and idempotent retry routing through verified-existing file + dir durability sync.
#[test]
fn t_f4c_cas_post_publish_dir_sync_failure_retains_blob_and_retry_succeeds() {
    use super::io::cas_test_hooks;
    use sha2::{Digest, Sha256};

    let base = temp_dir("f4c_cas_dir_sync_and_rev05");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xF3; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    fs::remove_dir_all(bundle.run_dir().join("blobs")).unwrap();

    let payload = b"rev05-durability-and-post-publish-sync-payload";
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let expected_path = bundle
        .run_dir()
        .join("blobs")
        .join("sha256")
        .join(hex_lower(&digest));

    let _ = cas_test_hooks::reset_and_get_ensure_dir_sync_count();
    let _ = cas_test_hooks::reset_and_get_existing_sync_count();
    {
        let _fault = cas_test_hooks::arm_next_dir_sync_fault();
        let err = write_once_cas_blob(bundle.run_dir(), &digest, payload)
            .expect_err("post-publication dir-sync error must propagate");
        assert!(
            err.to_string().contains("injected post-publication"),
            "unexpected error: {err}"
        );
    }
    assert!(
        cas_test_hooks::ensure_dir_sync_count() >= 2,
        "ensure_dir_confined must sync newly created ancestor entries (blobs and blobs/sha256), got {}",
        cas_test_hooks::ensure_dir_sync_count()
    );
    assert!(
        expected_path.is_file(),
        "published CAS blob must be retained on disk when post-publication dir sync fails"
    );
    assert_eq!(fs::read(&expected_path).unwrap(), payload);

    let retried = write_once_cas_blob(bundle.run_dir(), &digest, payload)
        .expect("idempotent retry after dir-sync failure must succeed");
    assert_eq!(retried, expected_path);
    assert_eq!(
        cas_test_hooks::existing_sync_count(),
        1,
        "verified-existing CAS path must execute durability sync completion"
    );

    let retried_again = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();
    assert_eq!(retried_again, expected_path);
    assert_eq!(cas_test_hooks::existing_sync_count(), 2);

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `REV-06`: ownership-safe staging cleanup on BOTH mutable `atomic_write` and CAS
/// `write_once_cas_blob` — pre-existing files at colliding or sibling staging names are NEVER
/// unlinked by a caller that did not create them.
#[test]
fn t_rev06_staging_collision_preserves_unowned_file_on_atomic_write_and_cas() {
    use super::io::atomic_write_at_checked_path_with_staging;
    use sha2::{Digest, Sha256};

    let base = temp_dir("rev06_staging_ownership");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let target = base.join("control.json");
    fs::write(&target, b"original-control").unwrap();
    let colliding_staging = base.join(".staging.control.json.colliding.tmp");
    let unowned_sentinel = b"pre-existing-unowned-staging-sentinel";
    fs::write(&colliding_staging, unowned_sentinel).unwrap();

    let err = atomic_write_at_checked_path_with_staging(&target, &colliding_staging, b"new-data")
        .expect_err("colliding staging path must fail with AlreadyExists");
    assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(
        fs::read(&colliding_staging).expect("unowned colliding staging file must not be deleted"),
        unowned_sentinel
    );
    assert_eq!(
        fs::read(&target).unwrap(),
        b"original-control",
        "target file must remain untouched on staging collision"
    );

    let run_id = RunId::from_bytes([0xF4; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let cas_dir = bundle.run_dir().join("blobs").join("sha256");
    let foreign_staging = cas_dir.join(".staging.foreign_owner.tmp");
    fs::write(&foreign_staging, unowned_sentinel).unwrap();

    let payload = b"rev06-cas-payload";
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let blob_path = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();
    assert_eq!(fs::read(&foreign_staging).unwrap(), unowned_sentinel);

    let _ = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();
    assert_eq!(fs::read(&foreign_staging).unwrap(), unowned_sentinel);

    fs::write(&blob_path, b"corrupted").unwrap();
    let _ = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap_err();
    assert_eq!(fs::read(&foreign_staging).unwrap(), unowned_sentinel);

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `F4-C` Case 5 + `REV-03` + `REV-08`: simulated orphaned F4-C hard-link staging
/// in `blobs/sha256/` remains readable and excluded ONLY in authorized reserved staging
/// directories, while arbitrary `*.tmp` and non-authorized `.staging.*.tmp` files are hashed into
/// the manifest and never silently evade coverage.
#[test]
fn t_f4c_orphaned_hard_link_staging_readable_and_strictly_scoped() {
    use sha2::{Digest, Sha256};

    let base = temp_dir("f4c_orphan_staging_scope");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xF5; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let cas_dir = bundle.run_dir().join("blobs").join("sha256");

    let payload = b"immutable-cas-with-orphaned-f4c-hardlink";
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let blob_path = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();
    let blob_rel = format!("blobs/sha256/{}", hex_lower(&digest));

    let orphan_staging = cas_dir.join(".staging.orphaned99.tmp");
    fs::hard_link(&blob_path, &orphan_staging).unwrap();

    let _ = write_once_cas_blob(bundle.run_dir(), &digest, payload)
        .expect("idempotent write_once_cas_blob must accept nlink==2 CAS blob with valid SHA-256");

    fs::write(bundle.run_dir().join("foo.tmp"), b"root-tmp-must-hash").unwrap();
    fs::write(
        bundle.run_dir().join("artifacts").join("bar.tmp"),
        b"art-tmp",
    )
    .unwrap();
    fs::write(
        bundle
            .run_dir()
            .join("artifacts")
            .join(".staging.outside_auth_dir.tmp"),
        b"unauthorized-staging-dir-must-hash",
    )
    .unwrap();
    fs::write(cas_dir.join("evade.tmp"), b"cas-tmp-must-hash").unwrap();
    fs::write(cas_dir.join(".staging.badext.txt"), b"wrong-ext-must-hash").unwrap();
    fs::create_dir_all(bundle.run_dir().join("sub")).unwrap();
    fs::write(
        bundle.run_dir().join("sub").join(".bundle.lock"),
        b"nested-lock-must-hash",
    )
    .unwrap();

    finalize_unsigned(&bundle).unwrap();
    let verified = bundle
        .verify_and_load(&TrustPolicy::LegacyPermissive)
        .unwrap();
    assert_eq!(
        verified.files().get(&blob_rel).map(Vec::as_slice),
        Some(payload.as_slice())
    );
    assert!(
        !verified
            .files()
            .contains_key("blobs/sha256/.staging.orphaned99.tmp"),
        "authorized orphaned CAS staging file must be excluded from manifest"
    );
    for must_be_hashed in [
        "foo.tmp",
        "artifacts/bar.tmp",
        "artifacts/.staging.outside_auth_dir.tmp",
        "blobs/sha256/evade.tmp",
        "blobs/sha256/.staging.badext.txt",
        "sub/.bundle.lock",
    ] {
        assert!(
            verified.files().contains_key(must_be_hashed),
            "non-reserved file {must_be_hashed:?} must NOT silently evade manifest coverage"
        );
    }

    let manifest_path = bundle.run_dir().join("manifest.json");
    let baseline: ManifestV1 = read_json(&manifest_path).unwrap();
    for bad_reserved in [
        ".bundle.lock",
        ".BUNDLE.LOCK",
        ".bundle.lock/child.txt",
        ".staging.run.tmp",
        ".STAGING.RUN.TMP",
        "blobs/sha256/.staging.orphaned99.tmp",
        "BLOBS/SHA256/.STAGING.ORPHANED99.TMP",
        "datasets/.staging.reg.tmp",
        "datasets/.staging.reg.tmp/child.json",
        "publications/v1/.staging.pub.tmp",
    ] {
        let mut m = baseline.clone();
        m.entries.push(ManifestEntryV1 {
            path: bad_reserved.to_string(),
            sha256: "d".repeat(64),
            bytes: 1,
            required: false,
        });
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        let err = bundle
            .verify_and_load(&TrustPolicy::LegacyPermissive)
            .expect_err("reserved staging/lock path must be rejected in manifest");
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "expected InvalidData for {bad_reserved:?}, got {err}"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `F4-C` Case 10 (Unix): newly published CAS blobs use creation-time mode `0o666`
/// filtered by process umask (matching `OpenOptions::create_new` rather than `tempfile`'s `0o600`
/// default, with zero post-creation `chmod`).
#[cfg(unix)]
#[test]
fn t_f4c_unix_creation_mode_respects_umask() {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::PermissionsExt;

    let base = temp_dir("f4c_unix_mode_umask");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xF6; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let payload = b"unix-umask-mode-check-payload";
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let blob_path = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();

    let ref_path = base.join("ref_create_new.bin");
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&ref_path)
        .unwrap();

    let cas_mode = fs::metadata(&blob_path).unwrap().permissions().mode() & 0o777;
    let ref_mode = fs::metadata(&ref_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        cas_mode, ref_mode,
        "CAS blob mode {cas_mode:#o} must match OpenOptions::create_new mode {ref_mode:#o} (0o666 & !umask)"
    );
    assert_eq!(
        cas_mode & !0o666,
        0,
        "CAS blob must never gain execute or special bits: {cas_mode:#o}"
    );

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `F4-C` Case 11 (Windows): restricted/read-only existing CAS target fails closed
/// without clobbering (corrupt target -> `InvalidData` untouched; read-only valid target where
/// Windows `FlushFileBuffers` cannot open `GENERIC_WRITE` -> `PermissionDenied` fail-closed
/// `REV-05` durability honesty).
#[cfg(windows)]
#[allow(clippy::permissions_set_readonly_false)]
#[test]
fn t_f4c_windows_restricted_acl_and_readonly_no_clobber() {
    use super::io::cas_test_hooks;
    use sha2::{Digest, Sha256};

    let base = temp_dir("f4c_win_readonly_acl");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let run_id = RunId::from_bytes([0xF7; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let cas_dir = bundle.run_dir().join("blobs").join("sha256");

    // 1. Corrupt read-only existing CAS target (both pre-check AND live `MoveFileExW(..., 0)`
    //    `persist_noclobber` collision path) -> fails closed with `InvalidData`, bytes untouched.
    let payload_bad = b"windows-restricted-corrupt-cas-payload";
    let digest_bad: [u8; 32] = Sha256::digest(payload_bad).into();
    let bad_path = cas_dir.join(hex_lower(&digest_bad));
    let corrupt_bytes = b"corrupt-readonly-target";
    fs::write(&bad_path, corrupt_bytes).unwrap();
    let mut perms_ro = fs::metadata(&bad_path).unwrap().permissions();
    perms_ro.set_readonly(true);
    fs::set_permissions(&bad_path, perms_ro).unwrap();

    let err_bad = write_once_cas_blob(bundle.run_dir(), &digest_bad, payload_bad)
        .expect_err("corrupt read-only CAS target must fail SHA-256 verification");
    assert_eq!(err_bad.kind(), io::ErrorKind::InvalidData);
    assert_eq!(fs::read(&bad_path).unwrap(), corrupt_bytes);

    {
        let _bypass = cas_test_hooks::arm_next_bypass_existence_fast_path();
        let err_bad_race = write_once_cas_blob(bundle.run_dir(), &digest_bad, payload_bad)
            .expect_err(
                "persist_noclobber MoveFileExW must never clobber corrupt read-only target",
            );
        assert_eq!(err_bad_race.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&bad_path).unwrap(), corrupt_bytes);
    }

    let mut perms_rw = fs::metadata(&bad_path).unwrap().permissions();
    perms_rw.set_readonly(false);
    fs::set_permissions(&bad_path, perms_rw).unwrap();

    // 2. Valid read-only existing CAS target (both pre-check AND live `persist_noclobber`
    //    collision path) -> Windows `FlushFileBuffers` requires `GENERIC_WRITE`, so
    //    `verify_and_sync_existing_cas_blob` fails closed (`PermissionDenied`) rather than falsely
    //    claiming durability (`REV-05`).
    let payload_ok = b"windows-restricted-valid-cas-payload";
    let digest_ok: [u8; 32] = Sha256::digest(payload_ok).into();
    let ok_path = write_once_cas_blob(bundle.run_dir(), &digest_ok, payload_ok).unwrap();
    let mut ro = fs::metadata(&ok_path).unwrap().permissions();
    ro.set_readonly(true);
    fs::set_permissions(&ok_path, ro).unwrap();

    let err_ro = write_once_cas_blob(bundle.run_dir(), &digest_ok, payload_ok).expect_err(
        "read-only existing CAS blob cannot establish Windows FlushFileBuffers durability",
    );
    assert_eq!(err_ro.kind(), io::ErrorKind::PermissionDenied);
    assert_eq!(fs::read(&ok_path).unwrap(), payload_ok);

    {
        let _bypass = cas_test_hooks::arm_next_bypass_existence_fast_path();
        let err_ro_race = write_once_cas_blob(bundle.run_dir(), &digest_ok, payload_ok).expect_err(
            "persist_noclobber collision on read-only valid CAS blob must fail closed on FlushFileBuffers",
        );
        assert_eq!(err_ro_race.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fs::read(&ok_path).unwrap(), payload_ok);
    }

    let mut rw = fs::metadata(&ok_path).unwrap().permissions();
    rw.set_readonly(false);
    fs::set_permissions(&ok_path, rw).unwrap();

    // 3. Real least-privilege read-only NTFS DACL
    //    (`/inheritance:r /grant:r *<SID>:(R) /deny *S-1-1-0:(WD,AD,WEA,WA)`) without
    //    `FILE_ATTRIBUTE_READONLY`, denying writes even under elevated `Administrators` runners
    //    while preserving read/sync/WRITE_DAC/DELETE, exercising BOTH corrupt (`InvalidData`) and
    //    valid (`PermissionDenied` on `REV-05` `FlushFileBuffers`) targets across live
    //    `persist_noclobber` (`MoveFileExW(..., 0)`). Hard assertions — zero silent skips.
    let whoami_out = std::process::Command::new("whoami")
        .args(["/user", "/fo", "csv", "/nh"])
        .output()
        .expect("whoami.exe must be available on Windows");
    assert!(
        whoami_out.status.success(),
        "whoami /user failed: {}",
        String::from_utf8_lossy(&whoami_out.stderr)
    );
    let line = String::from_utf8_lossy(&whoami_out.stdout);
    let sid = line
        .trim()
        .rsplit(',')
        .next()
        .map(|s| s.trim().trim_matches('"'))
        .filter(|s| s.starts_with("S-1-"))
        .expect("whoami /user output must contain a Windows SID (S-1-...)");

    struct DaclResetGuard {
        path: std::path::PathBuf,
        sid: String,
    }
    impl Drop for DaclResetGuard {
        fn drop(&mut self) {
            let _ = std::process::Command::new("icacls")
                .arg(&self.path)
                .args([
                    "/remove:d",
                    "*S-1-1-0",
                    "/inheritance:e",
                    "/grant:r",
                    &format!("*{}:(F)", self.sid),
                ])
                .output();
            let _ = std::process::Command::new("icacls")
                .arg(&self.path)
                .arg("/reset")
                .output();
        }
    }

    let grant_spec = format!("*{sid}:(R)");
    let apply_readonly_dacl = |target: &std::path::Path| {
        // Strip inherited ACEs, grant read-only `(R)` to the current user SID, AND explicitly deny
        // only the four write bits `(WD,AD,WEA,WA)` for Everyone (`*S-1-1-0`, locale-independent).
        // Explicit DENY ACEs override any remaining explicit group ALLOW ACEs (such as
        // `BUILTIN\Administrators:(F)` under elevated GitHub Actions `runneradmin`), while
        // keeping `GENERIC_READ`, `SYNCHRONIZE`, `WRITE_DAC`, and `DELETE` intact so reads and
        // `DaclResetGuard` cleanup succeed unconditionally.
        let status = std::process::Command::new("icacls")
            .arg(target)
            .args([
                "/inheritance:r",
                "/grant:r",
                &grant_spec,
                "/deny",
                "*S-1-1-0:(WD,AD,WEA,WA)",
            ])
            .output()
            .expect("icacls must be available on Windows");
        assert!(
            status.status.success(),
            "icacls read-only DACL setup failed for {}: stdout={} stderr={}",
            target.display(),
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
    };
    let assert_dacl_denies_write = |target: &std::path::Path| {
        let open_res = fs::OpenOptions::new().write(true).open(target);
        if open_res.is_ok() {
            let dump = std::process::Command::new("icacls")
                .arg(target)
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                .unwrap_or_else(|e| format!("<icacls dump failed: {e}>"));
            panic!(
                "DACL must deny write access on {} (got Ok); icacls:\n{}",
                target.display(),
                dump
            );
        }
        assert_eq!(
            open_res.unwrap_err().kind(),
            io::ErrorKind::PermissionDenied,
            "DACL must deny write access on the CAS file with PermissionDenied"
        );
    };

    // 3a. Corrupt DACL `(R)` target via live `persist_noclobber`:
    let payload_dacl = b"windows-real-ntfs-dacl-corrupt-cas-payload";
    let digest_dacl: [u8; 32] = Sha256::digest(payload_dacl).into();
    let dacl_path = cas_dir.join(hex_lower(&digest_dacl));
    let dacl_corrupt = b"corrupt-dacl-protected-target";
    fs::write(&dacl_path, dacl_corrupt).unwrap();
    {
        // Install restoration ownership BEFORE mutating the ACL so partial icacls failure still
        // restores permissions on unwind.
        let _dacl_guard_bad = DaclResetGuard {
            path: dacl_path.clone(),
            sid: sid.to_string(),
        };
        apply_readonly_dacl(&dacl_path);
        assert!(
            !fs::metadata(&dacl_path).unwrap().permissions().readonly(),
            "3a must test pure NTFS DACL without FILE_ATTRIBUTE_READONLY"
        );
        assert_eq!(
            fs::read(&dacl_path).expect("DACL must still permit reading the CAS file"),
            dacl_corrupt
        );
        assert_dacl_denies_write(&dacl_path);
        // Verify parent CAS dir still permits ordinary staging creation & cleanup.
        let probe_stage = cas_dir.join(".staging.dacl_probe_a.tmp");
        fs::write(&probe_stage, b"probe").expect("parent cas_dir must permit staging creation");
        fs::remove_file(&probe_stage).expect("parent cas_dir must permit staging cleanup");

        let _bypass = cas_test_hooks::arm_next_bypass_existence_fast_path();
        let err_dacl = write_once_cas_blob(bundle.run_dir(), &digest_dacl, payload_dacl)
            .expect_err(
                "DACL-protected corrupt CAS target must fail SHA-256 via persist_noclobber",
            );
        assert_eq!(err_dacl.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&dacl_path).unwrap(), dacl_corrupt);
    }
    // Verify original permissions were restored cleanly by DaclResetGuard.
    fs::OpenOptions::new()
        .write(true)
        .open(&dacl_path)
        .expect("DaclResetGuard must restore write permissions on 3a target");

    // 3b. Valid DACL `(R)` target via live `persist_noclobber` -> fails closed `PermissionDenied`:
    let payload_dacl_ok = b"windows-real-ntfs-dacl-valid-cas-payload";
    let digest_dacl_ok: [u8; 32] = Sha256::digest(payload_dacl_ok).into();
    let dacl_ok_path =
        write_once_cas_blob(bundle.run_dir(), &digest_dacl_ok, payload_dacl_ok).unwrap();
    {
        let _dacl_guard_ok = DaclResetGuard {
            path: dacl_ok_path.clone(),
            sid: sid.to_string(),
        };
        apply_readonly_dacl(&dacl_ok_path);
        assert!(
            !fs::metadata(&dacl_ok_path)
                .unwrap()
                .permissions()
                .readonly(),
            "3b must test pure NTFS DACL without FILE_ATTRIBUTE_READONLY"
        );
        assert_eq!(
            fs::read(&dacl_ok_path).expect("DACL must still permit reading the valid CAS file"),
            payload_dacl_ok
        );
        assert_dacl_denies_write(&dacl_ok_path);
        let probe_stage = cas_dir.join(".staging.dacl_probe_b.tmp");
        fs::write(&probe_stage, b"probe").expect("parent cas_dir must permit staging creation");
        fs::remove_file(&probe_stage).expect("parent cas_dir must permit staging cleanup");

        let _bypass = cas_test_hooks::arm_next_bypass_existence_fast_path();
        let err_dacl_ok = write_once_cas_blob(bundle.run_dir(), &digest_dacl_ok, payload_dacl_ok)
            .expect_err(
                "DACL-protected valid CAS target must fail closed on Windows FlushFileBuffers",
            );
        assert_eq!(err_dacl_ok.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fs::read(&dacl_ok_path).unwrap(), payload_dacl_ok);
    }
    fs::OpenOptions::new()
        .write(true)
        .open(&dacl_ok_path)
        .expect("DaclResetGuard must restore write permissions on 3b target");

    let leftovers: Vec<_> = fs::read_dir(&cas_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with(".staging."))
        })
        .collect();
    assert!(
        leftovers.is_empty(),
        "leftover staging files: {leftovers:?}"
    );

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `REV-03` + Amendment G `A2` RTOS scaffold: targets lacking handle link-count or
/// object-identity capabilities fail closed with `ErrorKind::Unsupported`, while compiled host
/// targets report exact honest capability profiles.
#[test]
fn t_rev03_rtos_unsupported_capability_fails_closed() {
    use super::io::{
        enforce_hard_link_policy_with_caps, platform_fs_capabilities, HardLinkPolicy,
        PlatformFsCapabilities,
    };
    use std::path::Path;

    let rtos_caps = PlatformFsCapabilities {
        supports_handle_link_count: false,
        supports_file_object_identity: false,
        supports_parent_dir_fsync: false,
        supports_write_through_cas_rename: false,
        supports_open_nofollow: false,
        identity_width_bits: 0,
    };

    let err_single = enforce_hard_link_policy_with_caps(
        rtos_caps,
        None,
        HardLinkPolicy::RequireSingleLink,
        Path::new(".bundle.lock"),
    )
    .expect_err("RTOS without handle link-count support must fail closed on RequireSingleLink");
    assert_eq!(err_single.kind(), io::ErrorKind::Unsupported);

    let err_cas = enforce_hard_link_policy_with_caps(
        rtos_caps,
        None,
        HardLinkPolicy::AllowF4cCasLifecycle,
        Path::new("blobs/sha256/00"),
    )
    .expect_err("RTOS without handle link-count support must fail closed on AllowF4cCasLifecycle");
    assert_eq!(err_cas.kind(), io::ErrorKind::Unsupported);

    let host_caps = platform_fs_capabilities();
    assert!(host_caps.supports_handle_link_count);
    assert!(host_caps.supports_file_object_identity);
    assert!(host_caps.supports_open_nofollow);
    assert_eq!(host_caps.identity_width_bits, 64);
    assert_eq!(host_caps.supports_parent_dir_fsync, cfg!(unix));
    assert!(!host_caps.supports_write_through_cas_rename);
}

/// `17B-4a-4` / `REV-03` Cross-OS hard-link & object-identity enforcement (runs natively on Linux,
/// macOS, and Windows NTFS).
#[test]
fn t_rev03_cross_os_hard_link_rejected_on_lock_ndjson_control_and_manifest_alias() {
    use sha2::{Digest, Sha256};

    let base = temp_dir("rev03_cross_os_hard_links");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    // 1. `.bundle.lock` hard-linked to external file -> rejected BEFORE truncation (`set_len(0)`).
    {
        let b_dir = base.join("lock_case");
        let bundle = create_bundle(&b_dir, RunId::from_bytes([0xD1; 16])).unwrap();
        let outside_secret = base.join("outside_secret.txt");
        let secret_bytes = b"external-secret-must-never-be-truncated-by-bundle-lock";
        fs::write(&outside_secret, secret_bytes).unwrap();
        let lock_path = bundle.run_dir().join(BUNDLE_LOCK_FILE_NAME);
        if lock_path.exists() {
            fs::remove_file(&lock_path).unwrap();
        }
        fs::hard_link(&outside_secret, &lock_path).unwrap();

        let err = bundle
            .acquire_lock(LockAcquisitionPolicy::FailFast)
            .expect_err("hard-linked .bundle.lock must be rejected before set_len(0)");
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "expected InvalidData on hard-linked lock, got {err}"
        );
        assert_eq!(
            fs::read(&outside_secret).unwrap(),
            secret_bytes,
            "external hard-linked file must never be truncated or modified by lock acquisition"
        );
    }

    // 2. Mutable NDJSON (`events.ndjson`) hard-linked -> rejected before append.
    {
        let b_dir = base.join("ndjson_case");
        let bundle = create_bundle(&b_dir, RunId::from_bytes([0xD2; 16])).unwrap();
        let outside_ndjson = base.join("outside_events_alias.ndjson");
        let orig = b"{\"sentinel\":true}\n";
        fs::write(&outside_ndjson, orig).unwrap();
        let events_path = bundle.run_dir().join("events.ndjson");
        fs::remove_file(&events_path).unwrap();
        fs::hard_link(&outside_ndjson, &events_path).unwrap();

        let err = with_lock(bundle.run_dir(), |cap| {
            bundle.append_event(
                cap,
                &EventRecord {
                    schema_version: 1,
                    ts_unix_nanos: 1,
                    trace_id: TraceId::from_bytes([0xD2; 16]),
                    span_id: None,
                    name: "hardlink_probe".to_string(),
                    attrs: AttrMap::new(),
                },
            )
        })
        .expect_err("hard-linked events.ndjson must be rejected before append");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&outside_ndjson).unwrap(), orig);
    }

    // 3. Mutable control file (`datasets/registry.json`) hard-linked -> rejected before replace.
    {
        let b_dir = base.join("control_case");
        let bundle = create_bundle(&b_dir, RunId::from_bytes([0xD3; 16])).unwrap();
        let outside_reg = base.join("outside_reg_alias.json");
        let reg_path = bundle.run_dir().join("datasets").join("registry.json");
        fs::hard_link(&reg_path, &outside_reg).unwrap();

        let err = with_lock(bundle.run_dir(), |cap| {
            bundle.write_dataset_registry(cap, &DatasetRegistryV1::default())
        })
        .expect_err("hard-linked datasets/registry.json must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    // 4. Two distinct manifest paths aliasing the same filesystem object (both ordinary artifacts
    //    AND two distinct `blobs/sha256/*` entries!) rejected on finalize AND verify.
    {
        let b_dir = base.join("alias_artifact_case");
        let bundle = create_bundle(&b_dir, RunId::from_bytes([0xD4; 16])).unwrap();
        let a_path = bundle.run_dir().join("artifacts").join("a.json");
        let b_path = bundle.run_dir().join("artifacts").join("b.json");
        fs::write(&a_path, b"{}").unwrap();
        fs::hard_link(&a_path, &b_path).unwrap();

        let err = finalize_unsigned(&bundle)
            .expect_err("hard-linked artifact pair must fail finalize_manifest");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
    {
        let b_dir = base.join("alias_cas_case");
        let bundle = create_bundle(&b_dir, RunId::from_bytes([0xD5; 16])).unwrap();
        let payload = b"cas-alias-payload";
        let digest: [u8; 32] = Sha256::digest(payload).into();
        let hex_a = hex_lower(&digest);
        let hex_b = "b".repeat(64);
        assert_ne!(hex_a, hex_b);

        let blob_a = write_once_cas_blob(bundle.run_dir(), &digest, payload).unwrap();
        let blob_b = bundle.run_dir().join("blobs").join("sha256").join(&hex_b);
        fs::hard_link(&blob_a, &blob_b).unwrap();

        let err_fin = finalize_unsigned(&bundle).expect_err(
            "two distinct CAS paths sharing one file object must fail finalize_manifest",
        );
        assert_eq!(err_fin.kind(), io::ErrorKind::InvalidData);
        assert!(
            err_fin
                .to_string()
                .contains("alias the same filesystem object"),
            "unexpected finalize error: {err_fin}"
        );

        let manifest_path = bundle.run_dir().join("manifest.json");
        let mut m: ManifestV1 = read_json(&manifest_path).unwrap();
        m.entries.push(ManifestEntryV1 {
            path: format!("blobs/sha256/{hex_a}"),
            sha256: hex_a.clone(),
            bytes: payload.len() as u64,
            required: false,
        });
        m.entries.push(ManifestEntryV1 {
            path: format!("blobs/sha256/{hex_b}"),
            sha256: hex_a.clone(),
            bytes: payload.len() as u64,
            required: false,
        });
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        let err_ver = bundle
            .verify_and_load(&TrustPolicy::LegacyPermissive)
            .expect_err(
            "verify_and_load must reject distinct manifest entries aliasing one inode/file_index",
        );
        assert_eq!(err_ver.kind(), io::ErrorKind::InvalidData);
        assert!(
            err_ver
                .to_string()
                .contains("alias the same filesystem object"),
            "unexpected verify_and_load error: {err_ver}"
        );

        // Also assert `verify_committed_head` rejects the same aliased manifest entries!
        let manifest_raw = fs::read(&manifest_path).unwrap();
        let manifest_sha = hex_lower(&Sha256::digest(&manifest_raw));
        let head = CommittedHeadV1 {
            schema_version: COMMITTED_HEAD_SCHEMA_V1,
            run_id: bundle.run_id(),
            generation: 1,
            round_id: 1,
            manifest_sha256: manifest_sha,
            resume_state_cas_uri: format!("cas://sha256/{hex_a}"),
            committed_unix_nanos: 1,
        };
        with_lock(bundle.run_dir(), |cap| {
            write_committed_head_v1(cap, bundle.run_dir(), &head)
        })
        .unwrap();
        let err_head = bundle
            .verify_committed_head(&TrustPolicy::LegacyPermissive)
            .expect_err(
                "verify_committed_head must reject distinct manifest entries aliasing one inode/file_index",
            );
        assert_eq!(err_head.kind(), io::ErrorKind::InvalidData);
        assert!(
            err_head
                .to_string()
                .contains("alias the same filesystem object"),
            "unexpected verify_committed_head error: {err_head}"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

/// `17B-4a-4` / `REV-08` (Amendment G `A3`): strict portable ASCII physical manifest path grammar,
/// segment/total length boundaries, Unicode ambiguity rejection (`manifeſt.json`, NFC/NFD, `Å`/`Å`,
/// Greek sigma, `MANIFE~1.JSO`), while preserving Unicode in logical dataset metadata and
/// administrator-selected bundle roots.
#[test]
fn t_rev08_strict_portable_ascii_paths_and_unicode_logical_metadata() {
    use super::bundle::validate_manifest_path;
    use swarm_torch_core::dataops::{
        AuthModeMarker, DatasetEntryV1, DatasetRegistryV1, SourceDescriptorV0, TrustClass,
    };

    let seg_256 = "a".repeat(256);
    let total_1025 = format!(
        "{}/{}/{}/{}/{}",
        "a".repeat(255),
        "b".repeat(255),
        "c".repeat(255),
        "d".repeat(255),
        "e"
    );
    assert_eq!(total_1025.len(), 1025);

    for bad in [
        "",
        "/leading.json",
        "trailing/",
        "double//slash.json",
        ".",
        "..",
        "sub/./a.json",
        "sub/../a.json",
        "trailing_dot.",
        "sub/my file.json",
        "MANIFE~1.JSO",
        "sub/file~1.txt",
        "manife\u{017F}t.json",
        "artifacts/caf\u{00E9}.json",
        "artifacts/cafe\u{0301}.json",
        "artifacts/\u{212B}.json",
        "artifacts/\u{00C5}.json",
        "artifacts/\u{03A3}.json",
        "artifacts/\u{03C3}.json",
        "artifacts/\u{03C2}.json",
        "CON.txt",
        "nul.ndjson",
        "sub/com1.bin",
        "sub/LPT9.log",
        ".bundle.lock",
        ".BUNDLE.LOCK",
        "blobs/sha256/.staging.abc123.tmp",
        "BLOBS/SHA256/.STAGING.ABC123.TMP",
        "datasets/.staging.reg.tmp",
        seg_256.as_str(),
        total_1025.as_str(),
    ] {
        let err = validate_manifest_path(bad)
            .expect_err("non-portable or reserved manifest path must fail");
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "expected InvalidData for {bad:?}, got {err}"
        );
    }

    let seg_255 = "z".repeat(255);
    let total_1024 = format!(
        "{}/{}/{}/{}/{}",
        "a".repeat(255),
        "b".repeat(255),
        "c".repeat(255),
        "d".repeat(254),
        "e"
    );
    assert_eq!(total_1024.len(), 1024);

    for good in [
        seg_255.as_str(),
        total_1024.as_str(),
        "sub/manifest.json",
        "sub/.bundle.lock",
        "foo.tmp",
        "artifacts/foo.tmp",
        "artifacts/.staging.user_file.tmp",
        "A-z_0.9/sub_1-2.json",
    ] {
        validate_manifest_path(good)
            .unwrap_or_else(|e| panic!("valid portable path {good:?} must pass: {e}"));
    }

    let base = temp_dir("rev08_unicode_root_and_metadata");
    let _ = fs::remove_dir_all(&base);
    let unicode_root = base.join("tenant_caf\u{00E9}_\u{03A3}_root");
    fs::create_dir_all(&unicode_root).unwrap();

    let run_id = RunId::from_bytes([0xD6; 16]);
    let bundle = create_bundle(&unicode_root, run_id).unwrap();
    let mut reg = DatasetRegistryV1::default();
    reg.datasets.push(DatasetEntryV1 {
        asset_key: "dataset/caf\u{00E9}_\u{03A3}_v1".to_string(),
        fingerprint_v0: "a".repeat(64),
        source_fingerprint_v0: "b".repeat(64),
        schema_hash_v0: "c".repeat(64),
        recipe_hash_v0: "d".repeat(64),
        trust: TrustClass::Trusted,
        source: Some(SourceDescriptorV0 {
            uri: "s3://bucket/caf\u{00E9}/data.parquet".to_string(),
            content_type: "application/parquet".to_string(),
            auth_mode: AuthModeMarker::None,
            etag_or_version: Some("v1".to_string()),
        }),
        schema: None,
        license_flags: vec!["Apache-2.0".to_string()],
        pii_tags: vec![],
    });
    with_lock(bundle.run_dir(), |cap| {
        bundle.write_dataset_registry(cap, &reg)
    })
    .unwrap();
    finalize_unsigned(&bundle).unwrap();
    let verified = bundle
        .verify_and_load(&TrustPolicy::LegacyPermissive)
        .unwrap();
    let loaded_reg: DatasetRegistryV1 =
        parse_json_slice(verified.files().get("datasets/registry.json").unwrap()).unwrap();
    assert_eq!(
        loaded_reg.datasets[0].asset_key,
        "dataset/caf\u{00E9}_\u{03A3}_v1"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_rev19_cas_writer_enforces_single_artifact_limit_before_publish() {
    use super::cas::{
        put_cclip_center_v1, put_checkpoint_model, put_json_cas_blob,
        put_safetensors_checkpoint_v1, verify_cas_uri_exists,
    };
    use sha2::{Digest, Sha256};
    use swarm_torch_core::traits::SwarmModel;
    use swarm_torch_models::safetensors_v1::{ModelTensorSchemaV1, SafeTensorsLimitsV1};

    let base = temp_dir("rev19_single_artifact_limit");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xE9; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let cas_dir = bundle.run_dir().join("blobs/sha256");

    // 1. Direct `write_once_cas_blob` rejects `MAX_SINGLE_ARTIFACT_BYTES + 1` BEFORE hashing or
    //    creating staging/target files (even if expected_sha256 is dummy zeros).
    {
        let oversized = vec![0u8; (MAX_SINGLE_ARTIFACT_BYTES as usize) + 1];
        let dummy_digest = [0x11u8; 32];
        let err = write_once_cas_blob(bundle.run_dir(), &dummy_digest, &oversized)
            .expect_err("write_once_cas_blob must reject > MAX_SINGLE_ARTIFACT_BYTES");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(
            err.to_string().contains("exceeds maximum"),
            "unexpected error: {err}"
        );
        assert!(
            !cas_dir.join(hex_lower(&dummy_digest)).exists(),
            "oversized write must not publish any CAS file"
        );
    }

    // 2. Bounded JSON CAS writer (`put_json_cas_blob`) aborts mid-serialization at the ceiling
    //    without requiring an oversized pre-materialized input buffer.
    {
        struct OversizedJsonStream;
        impl serde::Serialize for OversizedJsonStream {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                use serde::ser::SerializeSeq;
                let count = ((MAX_SINGLE_ARTIFACT_BYTES as usize) / 2) + 8;
                let mut seq = serializer.serialize_seq(Some(count))?;
                for _ in 0..count {
                    seq.serialize_element(&0u8)?;
                }
                seq.end()
            }
        }
        let err = with_lock(bundle.run_dir(), |cap| {
            put_json_cas_blob(cap, bundle.run_dir(), &OversizedJsonStream)
        })
        .expect_err("put_json_cas_blob must reject serialized JSON > MAX_SINGLE_ARTIFACT_BYTES");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(
            err.to_string().contains("exceeds maximum"),
            "unexpected error: {err}"
        );
    }

    // 3. `put_cclip_center_v1` rejects oversized vectors before publishing.
    {
        // 8,000,000 floats (~32 MiB input) serialize to >72 MiB JSON -> rejected by BoundedVecWriter.
        let center = vec![1.234_567_9_f32; 8_000_000];
        let err = with_lock(bundle.run_dir(), |cap| {
            put_cclip_center_v1(cap, bundle.run_dir(), &center)
        })
        .expect_err("put_cclip_center_v1 must reject oversized JSON payload");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(
            err.to_string().contains("exceeds maximum"),
            "unexpected error: {err}"
        );
    }

    // 4. `put_checkpoint_model` and `put_safetensors_checkpoint_v1` fail closed BEFORE exporting
    //    when raw `f32` parameter bytes exceed `MAX_SINGLE_ARTIFACT_BYTES` (even when
    //    `SafeTensorsLimitsV1::default().max_total_data_bytes` is 256 MiB).
    {
        struct OversizedModel {
            params: Vec<f32>,
        }
        impl SwarmModel for OversizedModel {
            type Input = [f32; 1];
            type Output = [f32; 1];
            type Error = io::Error;

            fn forward(&self, _input: &Self::Input) -> Result<Self::Output, Self::Error> {
                Ok([0.0])
            }
            fn parameters(&self) -> &[f32] {
                &self.params
            }
            fn parameters_mut(&mut self) -> &mut [f32] {
                &mut self.params
            }
            fn load_parameters(&mut self, _params: &[f32]) -> Result<(), swarm_torch_core::Error> {
                Ok(())
            }
            fn num_parameters(&self) -> usize {
                self.params.len()
            }
        }
        let param_count = (MAX_SINGLE_ARTIFACT_BYTES as usize / 4) + 1;
        let model = OversizedModel {
            params: vec![0.0f32; param_count],
        };
        let err_ckpt = with_lock(bundle.run_dir(), |cap| {
            put_checkpoint_model(cap, bundle.run_dir(), &model)
        })
        .expect_err("put_checkpoint_model must reject > MAX_SINGLE_ARTIFACT_BYTES model");
        assert_eq!(err_ckpt.kind(), io::ErrorKind::InvalidInput);
        assert!(err_ckpt.to_string().contains("exceeds maximum"));

        let schema = ModelTensorSchemaV1::single_f32_tensor("weights", param_count).unwrap();
        let limits = SafeTensorsLimitsV1::default();
        assert!(
            (limits.max_total_data_bytes as u64) > MAX_SINGLE_ARTIFACT_BYTES,
            "default SafeTensors limit exceeds single-artifact ceiling, proving CAS clamp is necessary"
        );
        let err_st = with_lock(bundle.run_dir(), |cap| {
            put_safetensors_checkpoint_v1(cap, bundle.run_dir(), &model, &schema, &limits)
        })
        .expect_err("put_safetensors_checkpoint_v1 must reject > MAX_SINGLE_ARTIFACT_BYTES");
        assert_eq!(err_st.kind(), io::ErrorKind::InvalidInput);
        assert!(err_st.to_string().contains("exceeds maximum"));
    }

    // 5. Existing oversized CAS file on disk (zero-RAM sparse/extended file) is rejected by BOTH
    //    `write_once_cas_blob` existing-object verification AND `verify_cas_uri_exists`, AND
    //    `finalize_manifest` rejects an oversized bundle artifact before committing `manifest.json`.
    {
        let small_payload = b"rev19-small-payload";
        let small_digest: [u8; 32] = Sha256::digest(small_payload).into();
        let hex_digest = hex_lower(&small_digest);
        let blob_path = cas_dir.join(&hex_digest);
        {
            let f = fs::File::create(&blob_path).unwrap();
            f.set_len(MAX_SINGLE_ARTIFACT_BYTES + 1).unwrap();
        }
        let err_existing = write_once_cas_blob(bundle.run_dir(), &small_digest, small_payload)
            .expect_err("write_once_cas_blob must reject pre-existing oversized CAS file");
        assert_eq!(err_existing.kind(), io::ErrorKind::InvalidData);
        assert!(
            err_existing.to_string().contains("exceeds maximum"),
            "unexpected error: {err_existing}"
        );

        let uri = format!("cas://sha256/{hex_digest}");
        let err_verify = verify_cas_uri_exists(bundle.run_dir(), &uri, None)
            .expect_err("verify_cas_uri_exists must reject oversized CAS file");
        assert_eq!(err_verify.kind(), io::ErrorKind::InvalidData);

        let err_manifest = finalize_unsigned(&bundle)
            .expect_err("finalize_manifest must reject oversized artifact before committing");
        assert_eq!(err_manifest.kind(), io::ErrorKind::InvalidData);
        assert!(
            err_manifest.to_string().contains("exceeds maximum"),
            "unexpected error: {err_manifest}"
        );

        fs::remove_file(&blob_path).unwrap();
    }

    // Verify zero staging files left behind and clean bundle still finalizes normally.
    let leftovers: Vec<_> = fs::read_dir(&cas_dir)
        .unwrap()
        .filter_map(Result::ok)
        .collect();
    assert!(
        leftovers.is_empty(),
        "expected empty cas_dir after rejected oversized writes, found {leftovers:?}"
    );
    finalize_unsigned(&bundle).unwrap();
    bundle.validate_manifest().unwrap();

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_rev05_cas_ancestor_dir_sync_failure_retry_establishes_full_chain_durability() {
    use super::io::cas_test_hooks;
    use sha2::{Digest, Sha256};

    let base = temp_dir("rev05_ancestor_retry");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let run_id = RunId::from_bytes([0xEA; 16]);
    let bundle = create_bundle(&base, run_id).unwrap();
    let run_dir = bundle.run_dir().to_path_buf();
    let blobs_dir = run_dir.join("blobs");
    let cas_dir = blobs_dir.join("sha256");

    // 1. Remove `blobs/` so `write_once_cas_blob` must create `blobs/` and `blobs/sha256/`.
    fs::remove_dir_all(&blobs_dir).unwrap();
    let payload = b"rev05-ancestor-retry-durability-payload";
    let digest: [u8; 32] = Sha256::digest(payload).into();

    // Inject parent-sync failure immediately after `blobs/` is created: `blobs/` remains on disk
    // while the call returns `Err`.
    {
        let _fault = cas_test_hooks::arm_next_ensure_dir_sync_fault();
        let err = write_once_cas_blob(&run_dir, &digest, payload)
            .expect_err("injected ancestor dir parent-sync failure must return Err");
        assert!(
            err.to_string().contains("ancestor directory creation"),
            "unexpected error: {err}"
        );
    }
    assert!(
        blobs_dir.is_dir(),
        "blobs/ remained visible on disk after failed parent sync"
    );
    assert!(
        !cas_dir.exists(),
        "blobs/sha256/ was not reached before blobs/ parent-sync failed"
    );

    // Retry: `ensure_dir_confined` accepts existing `blobs/` without re-creating it, creates
    // `blobs/sha256/`, publishes the CAS blob, AND `sync_cas_ancestor_chain_durability` MUST still
    // sync `run_dir` (blobs/'s parent), `blobs/` (sha256/'s parent), and `blobs/sha256/`.
    let _ = cas_test_hooks::take_cas_ancestor_sync_dirs();
    let blob_path = write_once_cas_blob(&run_dir, &digest, payload)
        .expect("retry after ancestor sync failure must succeed");
    assert_eq!(fs::read(&blob_path).unwrap(), payload);
    let synced_after_retry = cas_test_hooks::take_cas_ancestor_sync_dirs();
    assert_eq!(
        synced_after_retry,
        vec![run_dir.clone(), blobs_dir.clone(), cas_dir.clone()],
        "retry must establish durability across the full CAS ancestor chain"
    );

    // 2. Also prove the case where BOTH `blobs/` and `blobs/sha256/` already exist (e.g. second
    //    ancestor sync failed on `blobs/sha256/` creation, leaving both dirs visible, OR retrying
    //    a verified-existing CAS blob): full ancestor chain durability still runs before Ok.
    let _ = cas_test_hooks::take_cas_ancestor_sync_dirs();
    let existing_path = write_once_cas_blob(&run_dir, &digest, payload)
        .expect("verified-existing retry must succeed");
    assert_eq!(existing_path, blob_path);
    let synced_existing = cas_test_hooks::take_cas_ancestor_sync_dirs();
    assert_eq!(
        synced_existing,
        vec![run_dir.clone(), blobs_dir.clone(), cas_dir.clone()],
        "verified-existing completion must also establish full CAS ancestor chain durability"
    );

    let _ = fs::remove_dir_all(&base);
}
