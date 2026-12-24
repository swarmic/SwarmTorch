//! One live writer per run bundle, checked through the public API only (`REV-01`, `REV-16`).
//!
//! Written by the independent reviewer of `17B-4a-4b` step 0.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use swarm_torch::artifacts::{
    ArtifactWriteProfile, BundleLockGuard, LockAcquisitionPolicy, RunArtifactBundle,
    RunArtifactSink, BUNDLE_LOCK_FILE_NAME,
};
use swarm_torch_core::observe::{AttrMap, MetricRecord, RunId, TraceId};

const FAST: LockAcquisitionPolicy = LockAcquisitionPolicy::FailFast;

struct Tmp(PathBuf);
impl Tmp {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "swarmtorch_confine_{label}_{}_{}",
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

fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(files(&path));
        } else if !path.to_string_lossy().ends_with(".lock") {
            out.insert(path.clone(), fs::read(&path).unwrap());
        }
    }
    out
}

fn metric(name: &str) -> MetricRecord {
    MetricRecord {
        schema_version: 1,
        ts_unix_nanos: 1,
        trace_id: TraceId::from_bytes([1; 16]),
        span_id: None,
        name: name.into(),
        value: 0.5,
        unit: None,
        attrs: AttrMap::new(),
    }
}

fn new_sink(base: &Path, run: u8) -> RunArtifactSink {
    let run_id = RunId::from_bytes([run; 16]);
    RunArtifactSink::create_locked(base, run_id, ArtifactWriteProfile::default(), FAST).unwrap()
}

/// The lock belongs to a file, not to a name: whoever locks the new file is the only writer.
#[test]
fn new_lock_owner_writes_and_the_old_one_is_refused() {
    let tmp = Tmp::new("lockloss");
    let first = new_sink(&tmp.0, 0x51);
    let run_dir = first.bundle().run_dir().to_path_buf();
    fs::remove_file(run_dir.join(BUNDLE_LOCK_FILE_NAME)).unwrap();
    // Lock file gone, nobody else there yet.
    let err = first.append_metric(&metric("a")).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied, "{err}");
    let second =
        RunArtifactSink::new_locked(RunArtifactBundle::open(&run_dir).unwrap(), FAST).unwrap();
    for write in [
        first.append_metric(&metric("b")),
        first.finalize_manifest(),
        first.put_cclip_center_v1(&[0.5]).map(|_| ()),
        first.seal_and_finalize(None).map(|_| ()),
    ] {
        assert_eq!(write.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
    }
    second.append_metric(&metric("c")).unwrap();
    drop(first);
    assert!(BundleLockGuard::acquire(&run_dir, FAST).is_err());
    second.seal_and_finalize(None).unwrap();
}

/// The run folder is deleted and created again while an old sink is alive.
#[test]
fn a_stale_sink_cannot_write_into_a_recreated_bundle() {
    let tmp = Tmp::new("recreate");
    let stale = new_sink(&tmp.0, 0x13);
    let run_dir = stale.bundle().run_dir().to_path_buf();
    if fs::remove_dir_all(&run_dir).is_err() || run_dir.exists() {
        eprintln!("SKIPPED: this platform refuses to delete a folder with a held lock file");
        return;
    }
    let fresh = new_sink(&tmp.0, 0x13);
    let before = files(&run_dir);
    let got = stale.append_metric(&metric("stale"));
    let changed = files(&run_dir) != before;
    drop(fresh);
    assert!(
        got.is_err() && !changed,
        "stale sink wrote into the new bundle: result {got:?}, changed {changed}"
    );
}

/// The same bundle through another spelling of its path shares one lock.
#[test]
fn path_aliases_share_one_lock() {
    let tmp = Tmp::new("alias");
    let base = tmp.0.join("real");
    fs::create_dir_all(&base).unwrap();
    let sink = new_sink(&base, 0x14);
    let run_dir = sink.bundle().run_dir().to_path_buf();
    let name = run_dir.file_name().unwrap();
    let mut aliases = vec![
        base.join("runs").join(".").join(name),
        base.join("runs").join("..").join("runs").join(name),
    ];
    #[cfg(windows)]
    {
        aliases.push(PathBuf::from(run_dir.to_string_lossy().to_uppercase()));
        let link = tmp.0.join("junction");
        let made = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(&link)
            .arg(&base)
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
        aliases.push(link.join("runs").join(name));
    }
    #[cfg(unix)]
    {
        let link = tmp.0.join("link");
        std::os::unix::fs::symlink(&base, &link).unwrap();
        aliases.push(link.join("runs").join(name));
    }
    for alias in aliases {
        let bundle = RunArtifactBundle::open(&alias).unwrap();
        let got = RunArtifactSink::new_locked(bundle, FAST);
        assert!(got.is_err(), "second writer through {}", alias.display());
    }
    sink.append_metric(&metric("owner")).unwrap();
}

/// Nothing written by a shared sink lands after `seal` returned and the lock moved on.
#[test]
fn no_write_lands_after_seal() {
    let tmp = Tmp::new("seal");
    for round in 0..10u8 {
        let sink = Arc::new(new_sink(&tmp.0, 0x20 + round));
        let run_dir = sink.bundle().run_dir().to_path_buf();
        let start = Arc::new(Barrier::new(5));
        let writers: Vec<_> = (0..4)
            .map(|_| {
                let (sink, start) = (Arc::clone(&sink), Arc::clone(&start));
                thread::spawn(move || {
                    start.wait();
                    for _ in 0..2_000 {
                        if sink.append_metric(&metric("w")).is_err() {
                            break;
                        }
                    }
                })
            })
            .collect();
        start.wait();
        sink.seal().unwrap();
        let lock = BundleLockGuard::acquire(&run_dir, FAST).expect("seal released the lock");
        let before = files(&run_dir);
        for w in writers {
            w.join().unwrap();
        }
        assert_eq!(files(&run_dir), before);
        drop(lock);
    }
}

/// A handle opened earlier must not carry its run id into a folder that now holds another run.
#[test]
fn a_remembered_handle_cannot_open_another_run() {
    let tmp = Tmp::new("remembered");
    let (a, b) = (new_sink(&tmp.0, 0x61), new_sink(&tmp.0, 0x62));
    let remembered = a.bundle().clone();
    let (dir_a, dir_b) = (
        remembered.run_dir().to_path_buf(),
        b.bundle().run_dir().to_path_buf(),
    );
    drop((a, b));
    fs::remove_dir_all(&dir_a).unwrap();
    fs::rename(&dir_b, &dir_a).unwrap();
    let before = files(&dir_a);

    let err = RunArtifactSink::new_locked(remembered, FAST).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied, "{err}");
    assert_eq!(files(&dir_a), before);
    let reopened = RunArtifactBundle::open(&dir_a).unwrap();
    RunArtifactSink::new_locked(reopened, FAST).unwrap();
}
