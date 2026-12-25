//! Session writes that must reach the disk: the update log, the registry snapshot and the flush on
//! close. Each test fails if the one write it names is removed.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};
use swarm_torch::artifacts::{
    ArtifactWriteProfile, DataOpsSession, LockAcquisitionPolicy, ManifestRefreshPolicy,
    SnapshotProfile,
};
use swarm_torch_core::dataops::{AuthModeMarker, SourceDescriptorV0, TrustClass};
use swarm_torch_core::observe::RunId;
use swarm_torch_core::run_graph::{AssetRefV1, CanonParams, ExecutionTrust, NodeV1, OpKind};

const RAW: &str = "dataset://a/raw";
const NDJSON: &str = "application/x-ndjson";
const LOG: &str = "datasets/registry_updates.ndjson";
const SNAPSHOT: &str = "datasets/registry.json";

struct Run {
    base: PathBuf,
    dir: PathBuf,
}

impl Run {
    fn start(label: &str, profile: ArtifactWriteProfile) -> (Self, DataOpsSession) {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir().join(format!(
            "swarmtorch_persist_{label}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let session = DataOpsSession::create(
            &base,
            RunId::from_bytes([9; 16]),
            profile,
            LockAcquisitionPolicy::FailFast,
        )
        .unwrap();
        let dir = session.sink().bundle().run_dir().to_path_buf();
        (Self { base, dir }, session)
    }

    fn put_blob(&self, bytes: &[u8]) -> String {
        let digest: String = Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let blobs = self.dir.join("blobs/sha256");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(blobs.join(&digest), bytes).unwrap();
        format!("cas://sha256/{digest}")
    }

    fn has(&self, file: impl AsRef<Path>, text: &str) -> bool {
        fs::read_to_string(self.dir.join(file)).is_ok_and(|body| body.contains(text))
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.base);
    }
}

fn register(session: &mut DataOpsSession, uri: &str) {
    let node = NodeV1 {
        node_key: "ingest".into(),
        node_id: None,
        op_kind: OpKind::Data,
        op_type: "ingest".into(),
        inputs: vec![],
        outputs: vec![AssetRefV1 {
            asset_key: RAW.into(),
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
    };
    let source = SourceDescriptorV0 {
        uri: uri.into(),
        content_type: NDJSON.into(),
        auth_mode: AuthModeMarker::None,
        etag_or_version: None,
    };
    session
        .register_source(RAW, TrustClass::Trusted, source, None, &node)
        .unwrap();
}

#[test]
fn t_rebinding_a_source_reaches_the_log_and_the_snapshot() {
    let (run, mut session) = Run::start("bind", ArtifactWriteProfile::default());
    let (first, second) = (run.put_blob(b"one\n"), run.put_blob(b"two\n"));
    register(&mut session, &first);
    session.bind_output_cas_uri(RAW, &second, NDJSON).unwrap();
    assert!(run.has(LOG, &second), "the log misses the new source");
    assert!(
        run.has(SNAPSHOT, &second),
        "the snapshot misses the new source"
    );
}

#[test]
fn t_a_registered_source_is_in_the_snapshot_at_once() {
    let (run, mut session) = Run::start("register", ArtifactWriteProfile::default());
    let uri = run.put_blob(b"one\n");
    register(&mut session, &uri);
    assert!(run.has(SNAPSHOT, &uri));
}

#[test]
fn t_closing_flushes_a_snapshot_that_was_still_behind() {
    let lazy = ArtifactWriteProfile {
        snapshot_profile: SnapshotProfile::Streaming {
            snapshot_every_n_writes: 1_000,
        },
        manifest_policy: ManifestRefreshPolicy::FinalOnly,
    };
    let (run, mut session) = Run::start("close", lazy);
    let uri = run.put_blob(b"one\n");
    register(&mut session, &uri);
    assert!(!run.has(SNAPSHOT, &uri), "the snapshot must start behind");
    session.commit_and_close(None).unwrap();
    assert!(run.has(SNAPSHOT, &uri), "close did not flush the snapshot");
}
