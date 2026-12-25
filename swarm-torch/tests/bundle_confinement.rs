//! One live writer per run bundle, checked through the public API only (`REV-01`, `REV-16`).
//!
//! Written by the independent reviewer of `17B-4a-4b` step 0.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use swarm_torch::artifacts::{
    ArtifactWriteProfile, BundleLockGuard, LockAcquisitionPolicy, RunArtifactBundle,
    RunArtifactSink, TrustPolicy, BUNDLE_LOCK_FILE_NAME,
};
use swarm_torch::report::generate_report_with_policy;
use swarm_torch_core::crypto::KeyPair;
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

/// Handles to one sink used from several threads: the signed file holds exactly the writes that
/// reported success, and nobody else can become a writer while any handle is open.
#[test]
fn concurrent_handles_lose_nothing_and_stop_at_the_seal() {
    const THREADS: usize = 6;
    let tmp = Tmp::new("handles");
    let key = KeyPair::from_seed([0x42; 32]).unwrap();
    let mut stopped_by_seal = 0;
    for round in 0..8u8 {
        let sink = Arc::new(new_sink(&tmp.0, 0x30 + round));
        let run_dir = sink.bundle().run_dir().to_path_buf();
        let ready = Arc::new(Barrier::new(THREADS + 1));
        let writers: Vec<_> = (0..THREADS)
            .map(|thread| {
                let (sink, ready) = (Arc::clone(&sink), Arc::clone(&ready));
                thread::spawn(move || {
                    let mut written = Vec::new();
                    for i in 0..400 {
                        if i == 5 {
                            ready.wait();
                        }
                        let name = format!("m{thread}_{i}");
                        if sink.append_metric(&metric(&name)).is_err() {
                            // A handle that was refused once stays refused.
                            assert!(sink.append_metric(&metric("late")).is_err());
                            return (written, true);
                        }
                        written.push(name);
                    }
                    (written, false)
                })
            })
            .collect();
        ready.wait();
        let second = RunArtifactSink::new_locked(RunArtifactBundle::open(&run_dir).unwrap(), FAST);
        assert_eq!(second.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        thread::sleep(std::time::Duration::from_millis(u64::from(round) * 3));
        sink.seal_and_finalize(Some(&key)).unwrap();

        let mut reported = BTreeSet::new();
        for writer in writers {
            let (written, stopped) = writer.join().unwrap();
            assert!(written.len() >= 5);
            stopped_by_seal += usize::from(stopped);
            reported.extend(written);
        }
        let verified = RunArtifactBundle::open(&run_dir)
            .unwrap()
            .verify_and_load(&TrustPolicy::strict_with_key(*key.public_key()))
            .unwrap();
        let signed: Vec<String> = verified
            .require_bytes("metrics.ndjson")
            .unwrap()
            .split(|b| *b == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice::<MetricRecord>(line).unwrap().name)
            .collect();
        assert_eq!(signed.len(), reported.len());
        assert_eq!(signed.into_iter().collect::<BTreeSet<_>>(), reported);
    }
    assert!(stopped_by_seal > 0, "no writer was still running at a seal");
}

/// Report output may go anywhere except into a run folder, whoever owns that run (`REPORT-OVERWRITE`).
#[test]
fn reports_are_never_written_into_a_run_folder() {
    let tmp = Tmp::new("report");
    let key = KeyPair::from_seed([0x42; 32]).unwrap();
    let policy = TrustPolicy::strict_with_key(*key.public_key());
    let signed = new_sink(&tmp.0, 0x71);
    signed.seal_and_finalize(Some(&key)).unwrap();
    let signed = signed.bundle().run_dir().to_path_buf();
    // Another run, still being written.
    let live = new_sink(&tmp.0, 0x72);
    live.append_metric(&metric("a")).unwrap();
    let live_dir = live.bundle().run_dir().to_path_buf();
    // A copy without the lock file, as made by a backup.
    let copy = tmp.0.join("backup");
    for (path, bytes) in files(&signed) {
        let to = copy.join(path.strip_prefix(&signed).unwrap());
        fs::create_dir_all(to.parent().unwrap()).unwrap();
        fs::write(to, bytes).unwrap();
    }
    assert!(!copy.join(BUNDLE_LOCK_FILE_NAME).exists());

    // A run whose creation stopped after the lock file.
    let partial = tmp.0.join("runs").join("partial");
    fs::create_dir_all(&partial).unwrap();
    fs::write(partial.join(BUNDLE_LOCK_FILE_NAME), b"").unwrap();
    fs::create_dir_all(live_dir.join("datasets").join("deep")).unwrap();

    let runs = tmp.0.join("runs");
    let mut refused = vec![
        partial.join("report.html"),
        signed.join("report.html"),
        signed.join("metrics.ndjson"),
        signed.join("new").join("folder").join("report.html"),
        live_dir.join("run.json"),
        live_dir.join("datasets").join("report.html"),
        live_dir.join(BUNDLE_LOCK_FILE_NAME),
        copy.join("report.html"),
        runs.join("..").join("backup").join("report.html"),
        runs.join(".").join(live_dir.file_name().unwrap()).join("x"),
        runs.join("missing")
            .join("..")
            .join("..")
            .join("backup")
            .join("x"),
    ];
    #[cfg(windows)]
    {
        refused.push(PathBuf::from(live_dir.to_string_lossy().to_uppercase()).join("x"));
        refused.push(live_dir.canonicalize().unwrap().join("x"));
        let link = tmp.0.join("junction");
        let made = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(&link)
            .arg(live_dir.join("datasets"))
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
        refused.extend([link.join("x"), link.join("deep").join("x")]);
    }
    #[cfg(unix)]
    {
        let link = tmp.0.join("link");
        std::os::unix::fs::symlink(live_dir.join("datasets"), &link).unwrap();
        refused.extend([link.join("x"), link.join("deep").join("x")]);
    }
    let good = tmp.0.join("good.html");
    let before = files(&tmp.0);
    for bad in &refused {
        let html = generate_report_with_policy(&signed, bad, None::<&Path>, &policy);
        assert!(html.is_err(), "HTML written to {}", bad.display());
        let json = generate_report_with_policy(&signed, &good, Some(bad), &policy);
        assert!(json.is_err(), "JSON written to {}", bad.display());
        // Refused before the first write: no HTML either, and no new folder.
        assert_eq!(files(&tmp.0), before, "{}", bad.display());
        assert!(!signed.join("new").exists() && !runs.join("missing").exists());
    }
    let err =
        generate_report_with_policy(&signed, live_dir.join("run.json"), None::<&Path>, &policy);
    let err = err.unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{err}");
    assert!(err.to_string().contains("inside the run folder"), "{err}");
    live.append_metric(&metric("b")).unwrap();

    // Next to a run is fine, including folders that do not exist yet.
    for ok in [
        tmp.0.join("report.html"),
        runs.join("report.html"),
        runs.join("reports").join("today").join("report.html"),
        signed.with_extension("html"),
    ] {
        let json = ok.with_extension("json");
        generate_report_with_policy(&signed, &ok, Some(&json), &policy).unwrap();
        generate_report_with_policy(&signed, &ok, Some(&json), &policy).unwrap();
        assert!(ok.is_file() && json.is_file(), "{}", ok.display());
    }
}
