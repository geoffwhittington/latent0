//! Experiment 6: verified model shards and untrusted worker execution.
//!
//! The coordinator registers SmolLM2-135M (signed manifest, size-targeted shards on a
//! file CDN). Workers start with no model files, fetch and verify their shards, return
//! signed receipts; the client verifies every round against the REGISTRY's weights
//! (Freivalds), checkpoints verified rounds, replaces failing workers and retries.
//!
//! Passing these tests is evidence, not a proof of security.

use latent0_engine::full::{RunStats, Session, compare};
use latent0_engine::registry::{self, Store};
use latent0_engine::ss::{self, P};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once, OnceLock};
use std::time::Duration;

static TEMP_DIRS: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
static TEMP_CLEANUP: Once = Once::new();

extern "C" fn cleanup_temp_dirs() {
    if let Some(dirs) = TEMP_DIRS.get() {
        let dirs = dirs.lock().unwrap_or_else(|error| error.into_inner());
        for dir in dirs.iter().rev() {
            if let Err(error) = std::fs::remove_dir_all(dir) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    eprintln!(
                        "failed to clean verified test fixture {}: {error}",
                        dir.display()
                    );
                }
            }
        }
    }
}

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn set(k: &str, v: Option<&str>) {
    unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
}

fn public() -> &'static latent0::model::PublicModel {
    static M: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    M.get_or_init(|| latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap())
}

fn tmp(name: &str) -> PathBuf {
    // on the target disk (tmpfs /tmp is too small for several workers' shard caches)
    TEMP_CLEANUP.call_once(|| unsafe {
        assert_eq!(libc::atexit(cleanup_temp_dirs), 0, "register test fixture cleanup");
    });
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "l0v-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    TEMP_DIRS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap()
        .push(d.clone());
    d
}

/// The coordinator registers the model once (temp registry, temp signing key).
fn registry_dir() -> &'static PathBuf {
    static R: OnceLock<PathBuf> = OnceLock::new();
    R.get_or_init(|| {
        unsafe { std::env::set_var("LATENT0_CKKS_EXE", env!("CARGO_BIN_EXE_latent0-ckks")) };
        let d = tmp("registry");
        let store = Store::open(&d).unwrap();
        let sk = registry::load_or_create_signing_key(&d.join("coordinator-signing.key")).unwrap();
        let r = registry::register(&store, latent0::model::DEFAULT_MODEL_ID, true, false, "max:8388608", &sk).unwrap();
        assert!(r.shards > 40, "{r:?}");
        d
    })
}

const PROMPT: &str = "The capital of Finland is";

struct Run {
    logits: Vec<f64>,
    stats: RunStats,
}

impl Run {
    fn v(&self) -> &latent0_engine::ss::VStats {
        self.stats.secret_sharing.as_ref().unwrap().verified.as_ref().unwrap()
    }
    fn ss(&self) -> &latent0_engine::ss::SsStats {
        self.stats.secret_sharing.as_ref().unwrap()
    }
    fn downloaded(&self) -> u64 {
        self.v().ready.iter().map(|r| r.1.fetch.bytes_downloaded).sum()
    }
}

/// One verified prefill + next-token prediction. `env`: extra env for this run.
fn run(workers: &Path, ledger: &Path, n: usize, t: Option<usize>, mal: &[(usize, &str)], env: &[(&str, &str)]) -> anyhow::Result<Run> {
    let reg = registry_dir();
    set("LATENT0_REGISTRY_DIR", Some(reg.to_str().unwrap()));
    set("LATENT0_VERIFIED", Some("1"));
    set("LATENT0_WORKERS_ROOT", Some(workers.to_str().unwrap()));
    set("LATENT0_LEDGER_DIR", Some(ledger.to_str().unwrap()));
    for (k, v) in env {
        set(k, Some(v));
    }
    let p = public();
    let ids = p.tokenize(PROMPT).unwrap();
    let mal: Vec<(usize, String)> = mal.iter().map(|(i, m)| (*i, m.to_string())).collect();
    let r = (|| {
        let mut s = Session::start_shares_full(p, n, t, false, true, Duration::ZERO, &mal, 0)?;
        let e = s.embed(&ids)?;
        let h = s.forward_fused(e, 0)?;
        let logits = s.lm_head(h.last().unwrap())?;
        Ok(Run { logits, stats: s.finish()? })
    })();
    for (k, _) in env {
        set(k, None);
    }
    for k in ["LATENT0_VERIFIED", "LATENT0_WORKERS_ROOT", "LATENT0_LEDGER_DIR"] {
        set(k, None);
    }
    r
}

fn baseline() -> &'static Vec<f32> {
    static B: OnceLock<Vec<f32>> = OnceLock::new();
    B.get_or_init(|| {
        let p = public();
        let ids = p.tokenize(PROMPT).unwrap();
        p.baseline_logits(&ids).unwrap().get(ids.len() - 1).unwrap().to_vec1::<f32>().unwrap()
    })
}

fn top1_ok(r: &Run) -> bool {
    let n = public().tokenize(PROMPT).unwrap().len();
    compare(public(), baseline(), &r.logits, n - 1).top1_match
}

/// Files under a directory whose name looks like model weights.
fn model_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "safetensors" || x == "json" && p.file_name().unwrap() == "config.json") {
                out.push(p);
            }
        }
    }
    out
}

// ------------------------------------------------------------------ definition of done

#[test]
fn definition_of_done_cold_warm_and_malicious_weights() {
    let _g = serial();
    let (w, l) = (tmp("dod-workers"), tmp("dod-ledger"));
    // 1. cold: three workers start without model files and download only their shards
    let cold = run(&w, &l, 3, Some(1), &[], &[]).unwrap();
    assert!(top1_ok(&cold), "next token must match plaintext");
    let v = cold.v();
    assert_eq!(v.ready.len(), 3);
    let shards = registry_dir().join("cdn/shards").read_dir().unwrap().count();
    for (_, r) in &v.ready {
        assert_eq!(r.fetch.misses, shards, "each (unsharded) worker fetches every shard once");
        assert_eq!(r.fetch.hits, 0);
    }
    assert!(cold.downloaded() > 3 * 400_000_000);
    assert!(model_files(&w).is_empty(), "workers must never hold the original model files: {:?}", model_files(&w));
    assert_eq!(v.load_receipts_verified, 3);
    assert!(v.receipts_verified > 0 && v.receipts_rejected == 0);
    assert_eq!(v.checkpoints as usize, cold.ss().rounds, "every round is a verified checkpoint");
    assert!(v.workers.iter().all(|h| h.gpu == "none" && h.cpus > 0 && h.ram_bytes > 0));
    // 2. warm: same workers, nothing is downloaded again
    let warm = run(&w, &l, 3, Some(1), &[], &[]).unwrap();
    assert!(top1_ok(&warm));
    assert_eq!(warm.downloaded(), 0, "warm caches must not download shards again");
    assert!(warm.v().ready.iter().all(|r| r.1.fetch.hits == shards && r.1.fetch.misses == 0));
    assert_eq!(warm.logits, cold.logits, "exact arithmetic: identical logits");
    // 3. a worker executes with a modified weight while its receipts name the approved digests
    let bad = run(&w, &l, 3, Some(1), &[(1, "weights")], &[]).unwrap();
    assert!(top1_ok(&bad));
    assert_eq!(bad.logits, cold.logits, "the bad result never entered the computation");
    let v = bad.v();
    assert!(v.cheaters.iter().any(|c| c.0 == 1), "{:?}", v.cheaters);
    assert_eq!(v.receipts_rejected, 0, "its receipts were VALID: a signature is not proof of execution");
    assert!(v.replacements.iter().any(|r| r.slot == 1), "the failed work is reassigned");
    assert!(v.checkpoints as usize == bad.ss().rounds && v.failed_attempts == 0);
    // ledger: accepted checkpoints only, chained
    let led = std::fs::read_to_string(&v.checkpoint_ledger).unwrap();
    assert!(led.lines().count() >= v.checkpoints as usize);
    assert!(led.contains("\"status\":\"accepted\"") && led.contains("hmac-sha256:"));
}

// ------------------------------------------------------------------ malicious workers

/// Every attack is rejected, the culprit replaced, and the next token still matches.
#[test]
fn malicious_workers_are_rejected_and_replaced() {
    let _g = serial();
    let (w, l) = (tmp("mal-workers"), tmp("mal-ledger"));
    // warm the honest caches once
    let base = run(&w, &l, 3, Some(1), &[], &[]).unwrap();
    for (mode, receipt_attack) in [
        ("tamper", false),       // modified output share
        ("weights", false),      // correct hash reported, wrong weights executed
        ("scales", false),       // wrong quantisation scales
        ("plan", false),         // modified execution plan (another layer's matrices)
        ("forge-meta", true),    // modified output AND receipt claims the honest output
        ("stale-receipt", true), // replays the previous round's receipt
        ("receipt-jobid", true), // alters the job id of a signed receipt
        ("old-job", true),       // a validly signed receipt for another job
        ("wrong-model", true),   // receipt names another model revision
    ] {
        // fresh ledger per attack: otherwise the previous attacker's identity is (correctly)
        // blocked at admission and never gets to run
        let l = tmp(&format!("mal-ledger-{mode}"));
        let r = run(&w, &l, 3, Some(1), &[(1, mode)], &[]).unwrap_or_else(|e| panic!("{mode}: {e:#}"));
        assert!(top1_ok(&r), "{mode}");
        assert_eq!(r.logits, base.logits, "{mode}: an unverified result entered the computation");
        let v = r.v();
        assert!(v.replacements.iter().any(|x| x.slot == 1), "{mode}: not reassigned");
        if receipt_attack {
            assert!(v.receipts_rejected >= 1, "{mode}: receipt accepted ({:?})", v.receipt_reject_reasons);
        } else {
            assert!(v.cheaters.iter().any(|c| c.0 == 1), "{mode}: Freivalds did not catch it");
        }
        println!("{mode}: rejected; reasons {:?}; replaced in {:.2}s", v.receipt_reject_reasons.first(), v.replacements[0].secs);
    }
}

/// Large-model client mode: the verifier kernel is not resident; every Freivalds set is
/// computed by re-streaming the client's registry copy. Verification must be unchanged:
/// honest runs agree bit for bit, and tampered or wrong-weight outputs are still caught.
#[test]
fn streamed_verifier_kernel_still_catches_cheaters() {
    let _g = serial();
    let (w, l) = (tmp("stream-workers"), tmp("stream-ledger"));
    let base = run(&w, &l, 3, Some(1), &[], &[]).unwrap();
    // the long-lived client's kernel cache (as in `serve-client`), with no kernel resident
    let env = [("LATENT0_CLIENT_KERNEL_CACHE", "1"), ("LATENT0_CLIENT_KERNEL_RESIDENT_MB", "0")];
    let before = latent0_engine::ss::streamed_freivalds_sets();
    let r = run(&w, &l, 3, Some(1), &[], &env).unwrap();
    assert_eq!(r.logits, base.logits);
    assert_eq!(r.v().receipts_rejected, 0);
    assert!(latent0_engine::ss::streamed_freivalds_sets() > before, "the streamed verifier path was not exercised");
    for mode in ["tamper", "weights"] {
        let l = tmp(&format!("stream-ledger-{mode}"));
        let r = run(&w, &l, 3, Some(1), &[(1, mode)], &env).unwrap_or_else(|e| panic!("{mode}: {e:#}"));
        assert_eq!(r.logits, base.logits, "{mode}: an unverified result entered the computation");
        assert!(r.v().cheaters.iter().any(|c| c.0 == 1), "{mode}: Freivalds (streamed kernel) did not catch it");
    }
}

/// Two workers return conflicting results (n=4, t=2, two different bad parties): both are
/// identified, the unverified results rejected, the round answered from verified shares.
#[test]
fn conflicting_results_and_additive_retry() {
    let _g = serial();
    let (w, l) = (tmp("conf-workers"), tmp("conf-ledger"));
    let r = run(&w, &l, 4, Some(2), &[(1, "weights"), (3, "tamper")], &[]).unwrap();
    assert!(top1_ok(&r));
    let mut slots: Vec<usize> = r.v().cheaters.iter().map(|c| c.0).collect();
    slots.sort();
    slots.dedup();
    assert_eq!(slots, vec![1, 3]);
    // additive n-of-n has no redundancy: the bad round fails, the culprit is replaced and the
    // round is retried with the SAME shares on the replacement
    let honest = run(&w, &l, 2, None, &[], &[]).unwrap();
    let a = run(&w, &l, 2, None, &[(0, "weights")], &[]).unwrap();
    assert_eq!(a.logits, honest.logits);
    assert!(a.v().retried_rounds >= 1 && a.v().failed_attempts >= 1, "{:?}", a.v().retried_rounds);
}

// ------------------------------------------------------------------ distribution, cache, CDN

#[test]
fn cdn_and_cache_integrity() {
    let _g = serial();
    let l = tmp("cdn-ledger");
    // in-transit corruption of the first download: detected by digest, retried, accepted
    let w = tmp("cdn-corrupt");
    let r = run(&w, &l, 2, Some(1), &[], &[("LATENT0_TEST_CORRUPT_FETCH", "1")]).unwrap();
    assert!(top1_ok(&r));
    assert!(r.v().ready.iter().all(|x| x.1.fetch.corrupt_detected >= 1 && x.1.fetch.retries >= 1));
    // interrupted download: resumed from the .part file (no byte downloaded twice)
    let w = tmp("cdn-resume");
    let r = run(&w, &l, 2, Some(1), &[], &[("LATENT0_TEST_INTERRUPT_FETCH", "1")]).unwrap();
    assert!(top1_ok(&r));
    assert!(r.v().ready.iter().all(|x| x.1.fetch.bytes_resumed > 0));
    // corrupted / truncated file in a worker's cache: detected on use, re-downloaded
    let cached: Vec<PathBuf> = std::fs::read_dir(w.join("w0-s0/cache/sha256")).unwrap().flatten().map(|e| e.path()).collect();
    // verified cache files are made read-only (0444) after a mapped read; a disk fault or a
    // same-user process can still change them, so the fault injection restores write access
    use std::os::unix::fs::PermissionsExt;
    for c in &cached[..2] {
        std::fs::set_permissions(c, std::fs::Permissions::from_mode(0o644)).unwrap();
    }
    let mut b = std::fs::read(&cached[0]).unwrap();
    b[100] ^= 1;
    std::fs::write(&cached[0], &b).unwrap();
    std::fs::write(&cached[1], &std::fs::read(&cached[1]).unwrap()[..1000]).unwrap();
    let r = run(&w, &l, 2, Some(1), &[], &[]).unwrap();
    assert!(top1_ok(&r));
    let f = &r.v().ready.iter().find(|x| x.0 == 0).unwrap().1.fetch;
    assert_eq!((f.corrupt_detected, f.misses), (2, 2), "{f:?}");
    // CDN serving a corrupted shard (every time): the worker never executes it, the job fails
    let cdn = tmp("cdn-bad");
    std::fs::create_dir_all(cdn.join("shards")).unwrap();
    for e in std::fs::read_dir(registry_dir().join("cdn/shards")).unwrap().flatten() {
        std::fs::copy(e.path(), cdn.join("shards").join(e.file_name())).unwrap();
    }
    let victim = std::fs::read_dir(cdn.join("shards")).unwrap().flatten().next().unwrap().path();
    let mut b = std::fs::read(&victim).unwrap();
    b[7] ^= 0x80;
    std::fs::write(&victim, b).unwrap();
    let e = run(&tmp("cdn-bad-w"), &l, 2, Some(1), &[], &[("LATENT0_CDN_DIR", cdn.to_str().unwrap())]).err().expect("corrupted CDN shard must not be executed");
    assert!(format!("{e:#}").contains("does not match the signed digest"), "{e:#}");
    // missing shard: the job cannot execute
    std::fs::remove_file(&victim).unwrap();
    let e = run(&tmp("cdn-miss-w"), &l, 2, Some(1), &[], &[("LATENT0_CDN_DIR", cdn.to_str().unwrap())]).err().expect("missing shard");
    assert!(format!("{e:#}").contains("not available on the CDN"), "{e:#}");
}

/// RAM budget smaller than the piece: shards are unloaded LRU-first and reloaded on
/// demand from the disk cache; the result is bit-identical.
#[test]
fn memory_budget_lru_is_exact() {
    let _g = serial();
    let (w, l) = (tmp("mem-workers"), tmp("mem-ledger"));
    let full = run(&w, &l, 2, Some(1), &[], &[]).unwrap();
    let small = run(&w, &l, 2, Some(1), &[], &[("LATENT0_WORKER_MEM_BYTES", "60000000")]).unwrap();
    assert_eq!(small.logits, full.logits);
    for (loads, ev, bytes) in &small.v().resident {
        assert!(*ev > 0 && *loads > 50 && *bytes <= 120_000_000, "({loads},{ev},{bytes})");
    }
    assert!(small.ss().worker_rss_bytes.iter().all(|b| *b < full.ss().worker_rss_bytes[0] / 2), "{:?}", small.ss().worker_rss_bytes);
}

// ------------------------------------------------------------------ failures, leases, exposure

#[test]
fn worker_death_and_late_results() {
    let _g = serial();
    let (w, l) = (tmp("fail-workers"), tmp("fail-ledger"));
    let base = run(&w, &l, 3, Some(1), &[], &[]).unwrap();
    // a worker disappears mid-operation: reassigned, session continues from the last checkpoint
    let r = run(&w, &l, 3, Some(1), &[(2, "die-after-15")], &[]).unwrap();
    assert_eq!(r.logits, base.logits);
    assert!(r.v().replacements.iter().any(|x| x.slot == 2 && x.reason.contains("exited")), "{:?}", r.v().replacements);
    // a worker disappears during job setup (before READY): detected within ~1 s and replaced,
    // instead of the session waiting for its setup timeout
    let t = std::time::Instant::now();
    let r = run(&w, &l, 3, Some(1), &[(1, "die-on-job")], &[]).unwrap();
    assert_eq!(r.logits, base.logits);
    assert!(r.v().replacements.iter().any(|x| x.slot == 1 && x.reason.contains("job setup")), "{:?}", r.v().replacements);
    assert!(t.elapsed() < std::time::Duration::from_secs(600), "setup death must not wait for the setup timeout");
    // a reply that arrives after its round was completed without it is stale and can never
    // overwrite the accepted result. `stale-once` holds its first reply until its NEXT request
    // arrives, i.e. until the client has finished that round with the other parties: stale by
    // construction and delivered mid-session, independent of machine load (fixed hold times
    // were either shorter than a loaded round or longer than an idle session).
    let r = run(&w, &l, 3, Some(1), &[(1, "stale-once")], &[("LATENT0_SS_HEDGE_MS", "100")]).unwrap();
    assert_eq!(r.logits, base.logits);
    let v = r.v();
    assert!(v.stale_rejected >= 1, "late replies must be rejected: {:?}", v.replacements);
    assert_eq!(v.checkpoints as usize, r.ss().rounds, "one accepted checkpoint per round, never overwritten");
    // a worker that stops answering is replaced once its lease expires. With 2 parties (t=1)
    // every round needs both shares, so the session cannot finish around the silent worker: it
    // must wait out the 2 s lease and replace it, however fast or loaded the machine is.
    let r = run(&w, &l, 2, Some(1), &[(1, "slow-once")], &[("LATENT0_SLOW_MS", "600000"), ("LATENT0_SS_HEDGE_MS", "100"), ("LATENT0_LEASE_MS", "2000")]).unwrap();
    assert_eq!(r.logits, base.logits);
    let v = r.v();
    assert!(v.replacements.iter().any(|x| x.slot == 1 && x.reason.contains("lease")), "{:?}", v.replacements);
    assert_eq!(v.checkpoints as usize, r.ss().rounds);
}

/// A worker identity that already holds share slot 0 tries to become the replacement for
/// slot 1 (it would then hold two shares): refused, another eligible worker is used.
#[test]
fn share_exposure_policy() {
    let _g = serial();
    let (w, l) = (tmp("exp-workers"), tmp("exp-ledger"));
    let sybil = w.join("w0-s0");
    let r = run(&w, &l, 3, Some(1), &[(1, "weights")], &[("LATENT0_TEST_REPLACEMENT_DIRS", sybil.to_str().unwrap())]).unwrap();
    assert!(top1_ok(&r));
    let v = r.v();
    assert!(v.exposure_refusals.iter().any(|e| e.contains("already holds share slot 0")), "{:?}", v.exposure_refusals);
    let rep = v.replacements.iter().find(|x| x.slot == 1).unwrap();
    assert_eq!(rep.refused_candidates.len(), 1);
    // the cheater is blocked in the persistent ledger: next session it is refused too
    let r2 = run(&w, &l, 3, Some(1), &[], &[]).unwrap();
    assert!(r2.v().exposure_refusals.iter().any(|e| e.contains("blocked")), "{:?}", r2.v().exposure_refusals);
    // unit-level policy
    set("LATENT0_LEDGER_DIR", Some(tmp("exp-unit").to_str().unwrap()));
    let mut led = latent0_engine::verify::ExposureLedger::open().unwrap();
    led.check_and_record("job-a", "w-1", "op-x", 0, (0, 31)).unwrap();
    led.check_and_record("job-a", "w-1", "op-x", 0, (0, 31)).unwrap(); // same slot again: fine
    assert!(led.check_and_record("job-a", "w-1", "op-x", 1, (0, 31)).is_err(), "same identity, second slot");
    assert!(led.check_and_record("job-a", "w-2", "op-x", 1, (0, 31)).is_err(), "same operator, second slot");
    led.check_and_record("job-b", "w-1", "op-x", 1, (0, 31)).unwrap(); // a different job (different secrets)
    set("LATENT0_LEDGER_DIR", None);
}

// ------------------------------------------------------------------ manifests & receipts (unit level)

#[test]
fn manifests_are_canonical_signed_and_tamper_evident() {
    let _g = serial();
    let store = Store::open(registry_dir()).unwrap();
    let d = store.aliases().values().next().unwrap().clone();
    let v = store.load_verified(&d).unwrap();
    let pk = store.public_key().unwrap();
    // canonical: key order and whitespace do not matter, the bytes do
    let a = registry::canonical(&v.m.body).unwrap();
    let pretty = serde_json::to_string_pretty(&v.m.body).unwrap();
    let reparsed: registry::ManifestBody = serde_json::from_str(&pretty).unwrap();
    assert_eq!(registry::canonical(&reparsed).unwrap(), a);
    assert!(registry::canonical(&serde_json::json!({"x": 1.5})).is_err(), "floats are not canonical");
    // every kind of tampering is rejected
    let mut bad = Vec::new();
    let mut m = v.m.clone();
    m.body.model.revision = "0000000".into();
    bad.push(("wrong revision", m));
    let mut m = v.m.clone();
    m.body.tensors[3].frac += 1;
    bad.push(("wrong quantisation scale", m));
    let mut m = v.m.clone();
    m.body.execution_plan.ops[2].tensors.swap(0, 1);
    bad.push(("modified execution plan", m));
    let mut m = v.m.clone();
    m.body.shards[0].payload_digest = registry::digest_str(b"evil");
    bad.push(("swapped shard", m));
    let mut m = v.m.clone();
    m.model_digest = registry::digest_str(b"other");
    bad.push(("wrong model digest", m));
    for (what, m) in bad {
        assert!(registry::verify_manifest(&m, &pk).is_err(), "{what} accepted");
    }
    // signed by another key: rejected
    let other = ed25519_dalek::SigningKey::from_bytes(&[9u8; 32]);
    let mut body = v.m.body.clone();
    body.signing.key_id = registry::key_id(&other.verifying_key());
    let forged = registry::sign_manifest(body, &other).unwrap();
    assert!(registry::verify_manifest(&forged, &pk).is_err());
    assert!(registry::verify_manifest(&v.m, &pk).is_ok());
    // a worker refuses a job naming a different model digest than the manifest it got
    let wd = tmp("unit-worker");
    set("LATENT0_WORKER_DIR", Some(wd.to_str().unwrap()));
    set("LATENT0_COORDINATOR_PUBKEY", Some(&registry::hex(pk.as_bytes())));
    let mut vw = latent0_engine::worker::VWorker::new(None).unwrap();
    let job = |digest: &str| {
        registry::canonical(&latent0_engine::worker::Job { job_id: "j".into(), attempt_id: "a".into(), model_digest: digest.into(), slot: 0, piece: [0, 31], cdn: store.cdn_url(), slice: None }).unwrap()
    };
    let mb = store.manifest_bytes(&d).unwrap();
    let e = vw.job(&job(&registry::digest_str(b"older revision")), &mb).err().unwrap();
    assert!(format!("{e:#}").contains("job rejected"), "{e:#}");
    let e = vw.job(&job(&d), &serde_json::to_vec(&forged).unwrap()).err().unwrap();
    assert!(format!("{e:#}").contains("job rejected"), "{e:#}");
    set("LATENT0_WORKER_DIR", None);
    set("LATENT0_COORDINATOR_PUBKEY", None);
}

#[test]
fn repeated_same_piece_job_reuses_verified_resident_shards() {
    let _g = serial();
    let store = Store::open(registry_dir()).unwrap();
    let digest = store.aliases().values().next().unwrap().clone();
    let manifest = store.manifest_bytes(&digest).unwrap();
    let worker_dir = tmp("resident-reuse-worker");
    set("LATENT0_WORKER_DIR", Some(worker_dir.to_str().unwrap()));
    let public_key = registry::hex(store.public_key().unwrap().as_bytes());
    set("LATENT0_COORDINATOR_PUBKEY", Some(&public_key));
    let mut worker = latent0_engine::worker::VWorker::new(None).unwrap();
    let make_job = |job_id: &str, attempt_id: &str| {
        registry::canonical(&latent0_engine::worker::Job {
            job_id: job_id.into(),
            attempt_id: attempt_id.into(),
            model_digest: digest.clone(),
            slot: 0,
            piece: [0, 1],
            cdn: store.cdn_url(),
            slice: None,
        })
        .unwrap()
    };
    let (_, first) = worker.job(&make_job("first", "attempt-1"), &manifest).unwrap();
    assert!(first.resident.loads > 0);
    assert!(first.resident.resident_bytes > 0);
    let (_, second) = worker.job(&make_job("second", "attempt-2"), &manifest).unwrap();
    assert_eq!(second.model_digest, digest);
    assert_eq!(second.piece, [0, 1]);
    assert_eq!(second.shard_digests, first.shard_digests);
    assert_eq!(second.resident.loads, first.resident.loads);
    assert_eq!(second.resident.resident_reuses, first.resident.resident_reuses + first.piece_shards);
    assert_eq!(second.fetch.bytes_downloaded, first.fetch.bytes_downloaded);
    set("LATENT0_WORKER_DIR", None);
    set("LATENT0_COORDINATOR_PUBKEY", None);
    std::fs::remove_dir_all(worker_dir).unwrap();
}

// ------------------------------------------------------------------ the verifier itself

/// Freivalds over F_p on a real registry tensor: false acceptance over randomized trials.
/// The positive controls show the check is only as good as the secrecy and range of r.
#[test]
fn freivalds_false_acceptance_trials() {
    let _g = serial();
    let store = Store::open(registry_dir()).unwrap();
    let d = store.aliases().values().next().unwrap().clone();
    let v = store.load_verified(&d).unwrap();
    let mut m = registry::assemble(&v, &["layers.0.o".to_string()], |x| registry::read_store_payload(&store, &v, x)).unwrap();
    let q = m.remove("layers.0.o").unwrap();
    let (rows, cols) = (q.rows, q.cols);
    use rand::Rng;
    let mut rng = rand::rng();
    let wf = |w: i64| if w >= 0 { w as u64 } else { P - (-w) as u64 };
    let x: Vec<u64> = (0..cols).map(|_| (rng.next_u64() >> 3) % P).collect();
    let y = q.apply(&x, 1).unwrap();
    // challenge from a set S: rᵀ y' = (rᵀ W) x accepted?
    let accept = |rng: &mut rand::rngs::ThreadRng, ybad: &[u64], small: bool| -> bool {
        let r: Vec<u64> = (0..rows).map(|_| if small { rng.next_u64() & 1 } else { (rng.next_u64() >> 3) % P }).collect();
        let mut rw = vec![0u64; cols];
        for (i, ri) in r.iter().enumerate() {
            if *ri == 0 {
                continue;
            }
            for c in 0..cols {
                rw[c] = ss::add(rw[c], ss::mul(*ri, wf(q.get(i, c))));
            }
        }
        let lhs = r.iter().zip(ybad).fold(0, |a, (r, y)| ss::add(a, ss::mul(*r, *y)));
        let rhs = rw.iter().zip(&x).fold(0, |a, (r, x)| ss::add(a, ss::mul(*r, *x)));
        lhs == rhs
    };
    // honest result is always accepted
    assert!((0..20).all(|_| accept(&mut rng, &y, false)));
    // a wrong output (one coordinate off by a random amount; or the output of a weight
    // modified by +1 in one entry), full-field challenges: never accepted
    let trials = 2000;
    let mut fa_full = 0;
    let mut fa_small = 0;
    for k in 0..trials {
        let mut yb = y.clone();
        let j = k % rows;
        yb[j] = ss::add(yb[j], 1 + (rng.next_u64() >> 4) % (P - 1));
        if accept(&mut rng, &yb, false) {
            fa_full += 1;
        }
        if accept(&mut rng, &yb, true) {
            fa_small += 1;
        }
    }
    println!("false acceptance: full-field r {fa_full}/{trials}; r in {{0,1}} (weak positive control) {fa_small}/{trials}");
    assert_eq!(fa_full, 0, "theory: ≤ 1/p ≈ 4e-19 per trial");
    // weak challenges accept a single-coordinate error with probability 1/2
    assert!((fa_small as f64 / trials as f64 - 0.5).abs() < 0.05, "{fa_small}");
    // an error in the null space of a KNOWN r passes: why r is never sent to workers
    let r: Vec<u64> = (0..rows).map(|_| (rng.next_u64() >> 3) % P).collect();
    let mut yb = y.clone();
    let delta = 12345u64;
    yb[0] = ss::add(yb[0], ss::mul(delta, r[1]));
    yb[1] = ss::sub(yb[1], ss::mul(delta, r[0]));
    let lhs = |yy: &[u64]| r.iter().zip(yy).fold(0, |a, (r, y)| ss::add(a, ss::mul(*r, *y)));
    assert_eq!(lhs(&yb), lhs(&y), "an adversary who knows r forges an accepted wrong output");
    assert_ne!(yb, y);
}

// ------------------------------------------------------------------ plain-op prefill

/// Plain-op prefill on a FUSED verified session (the signed plan lists the plain maps), then
/// one fused decode step: the path `latent0-ckks serve-client` uses for longer prompts.
fn run_plain(workers: &Path, ledger: &Path, n: usize, t: Option<usize>, mal: &[(usize, &str)]) -> anyhow::Result<(Run, Vec<f64>)> {
    let reg = registry_dir();
    set("LATENT0_REGISTRY_DIR", Some(reg.to_str().unwrap()));
    set("LATENT0_VERIFIED", Some("1"));
    set("LATENT0_WORKERS_ROOT", Some(workers.to_str().unwrap()));
    set("LATENT0_LEDGER_DIR", Some(ledger.to_str().unwrap()));
    let p = public();
    let ids = p.tokenize(PROMPT).unwrap();
    let mal: Vec<(usize, String)> = mal.iter().map(|(i, m)| (*i, m.to_string())).collect();
    let r = (|| {
        let mut s = Session::start_shares_full(p, n, t, false, true, Duration::ZERO, &mal, 0)?;
        anyhow::ensure!(s.plain_ops_available(), "plain ops not available in fused plan");
        let e = s.embed(&ids)?;
        let h = s.forward(e, 0)?;
        let logits = s.lm_head(h.last().unwrap())?;
        let next = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
        let __emb = s.embed(&[next])?;
        let h2 = s.forward_fused(__emb, ids.len())?;
        let l2 = s.lm_head(h2.last().unwrap())?;
        Ok((Run { logits, stats: s.finish()? }, l2))
    })();
    for k in ["LATENT0_VERIFIED", "LATENT0_WORKERS_ROOT", "LATENT0_LEDGER_DIR"] {
        set(k, None);
    }
    r
}

#[test]
fn plan_plain_ops_and_pieces() {
    for nl in [1usize, 2, 3, 30] {
        let plan = registry::execution_plan(nl, true);
        let mut keys = std::collections::HashSet::new();
        for o in &plan.ops {
            assert!(keys.insert((o.layer, o.op)), "dup key {:?}", (o.layer, o.op));
        }
        for l in 0..nl {
            for op in 0..4 {
                let t = registry::op_tensors(&plan, l, op);
                assert_eq!(t, vec![registry::tensor_name(l, op, nl)], "nl {nl} l {l} op {op}");
            }
        }
        assert_eq!(registry::op_tensors(&plan, nl, 0), vec!["lm_head".to_string()]);
    }
}

#[test]
fn plain_prefill_in_fused_verified_session() {
    let _g = serial();
    let (w, l) = (tmp("pp-workers"), tmp("pp-ledger"));
    let fused = run(&w, &l, 3, Some(1), &[], &[]).unwrap();
    let (base, base2) = run_plain(&w, &l, 3, Some(1), &[]).unwrap();
    assert!(top1_ok(&base));
    let md = base.logits.iter().zip(&fused.logits).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    println!("plain vs fused prefill max |dlogit| = {md:e}; rounds {}", base.ss().rounds);
    // both paths stay close to the plaintext model (regression: an 18-bit activation cap on
    // fused rounds cost ~0.7 logits while plain rounds stayed at ~6e-3)
    let bl = baseline();
    let err = |l: &[f64]| l.iter().zip(bl).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max);
    println!("vs plaintext: plain {:e} fused {:e}", err(&base.logits), err(&fused.logits));
    assert!(err(&fused.logits) < 2e-2 && err(&base.logits) < 2e-2, "fused {:e} plain {:e} vs plaintext", err(&fused.logits), err(&base.logits));
    assert!(md < 1e-2);
    for mode in ["tamper", "weights", "scales", "plan", "forge-meta"] {
        let l = tmp(&format!("pp-ledger-{mode}"));
        let (r, r2) = run_plain(&w, &l, 3, Some(1), &[(1, mode)]).unwrap_or_else(|e| panic!("{mode}: {e:#}"));
        assert_eq!(r.logits, base.logits, "{mode}: unverified result entered prefill");
        assert_eq!(r2, base2, "{mode}: decode differs");
        let v = r.v();
        assert!(v.replacements.iter().any(|x| x.slot == 1), "{mode}: not reassigned");
        println!("{mode}: cheaters {:?} receipts_rejected {} reasons {:?}", v.cheaters, v.receipts_rejected, v.receipt_reject_reasons.first());
    }
}

/// Streaming a kernel checks every full-tensor digest (on background threads since
/// 2026-11-22): a clean stream succeeds, and a manifest whose tensor digest does not match the
/// assembled bytes makes the whole stream fail even though every shard digest matches.
#[test]
fn streamed_kernels_check_every_tensor_digest() {
    let _g = serial();
    let store = Store::open(registry_dir()).unwrap();
    let d = store.aliases().values().next().unwrap().clone();
    let v = store.load_verified(&d).unwrap();
    let mut layers = 0;
    registry::stream_kernel(&v, None, |x| registry::read_store_payload_unhashed(&store, &v, x), |_, _| {
        layers += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(layers, v.m.body.architecture.num_layers as usize + 1);
    let mut bad = registry::Verified { m: v.m.clone(), tensor_ix: v.tensor_ix.clone(), shard_ix: v.shard_ix.clone() };
    let k = bad.m.body.tensors.len() / 2;
    bad.m.body.tensors[k].tensor_digest = format!("sha256:{}", "00".repeat(32));
    let e = registry::stream_kernel(&bad, None, |x| registry::read_store_payload_unhashed(&store, &bad, x), |_, _| Ok(()));
    let msg = format!("{:#}", e.expect_err("a wrong tensor digest must fail the stream"));
    assert!(msg.contains("does not match its digest"), "{msg}");
}

/// Stage 2 distributed Freivalds preprocessing (`LATENT0_DIST_FV=1`) over real Noise NK encrypted
/// worker links: zero verifier shard streaming, exact inference matching plaintext, explicit
/// threshold-sound labeling, and 100% deterministic cheater identification on tampering.
#[test]
fn distributed_freivalds_over_real_noise_nk_links() {
    let _g = serial();
    let reg_dir = registry_dir().clone();
    let cdn_dir = reg_dir.join("cdn");
    let workers_dir = tmp("dist-fv-workers");
    let ledger_dir = tmp("dist-fv-ledger");
    let public = public();
    let model_id = latent0::model::DEFAULT_MODEL_ID;

    set("LATENT0_DIST_FV", Some("1"));
    set("LATENT0_DIST_FV_BATCH", Some("2"));
    set("LATENT0_CLIENT_KERNEL_CACHE", Some("1"));
    let before_streamed = ss::streamed_freivalds_sets();

    // 1. Honest session: t=1, n=3, shards=2 -> 6 real verified Noise NK worker processes!
    let mut cfg = latent0_client::SessionConfig::new(3);
    cfg.threshold = Some(1);
    cfg.verify_freivalds = true;
    cfg.verified_workers = true;
    cfg.fused_rounds = true;
    cfg.shards = 2;
    cfg.model_id = Some(model_id.into());
    cfg.registry_dir = Some(reg_dir.clone());
    cfg.cdn_dir = Some(cdn_dir.clone());
    cfg.workers_root = Some(workers_dir);
    cfg.ledger_dir = Some(ledger_dir);
    cfg.worker_threads = 2;
    cfg.worker_executable = Some(PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));

    let mut sess = Session::start_shares_configured(public, cfg.clone()).unwrap();
    let prompt = public.tokenize("The capital of Finland is").unwrap();
    let emb = sess.embed(&prompt).unwrap();
    let h = sess.forward_fused(emb, 0).unwrap();
    let logits = sess.lm_head(h.last().unwrap()).unwrap();
    let top_tok = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let top_text = public.decode(&[top_tok]);
    let run_stats = sess.finish().unwrap();
    let stats = run_stats.secret_sharing.as_ref().expect("ss stats");
    let vstats = stats.verified.as_ref().expect("verified stats");
    assert_eq!(vstats.verification_mode, "distributed-shamir-preprocess");
    assert_eq!(vstats.dist_fv_sets_generated, 2);
    assert!(vstats.dist_fv_bytes_up > 0 && vstats.dist_fv_bytes_down > 0);
    assert_eq!(
        ss::streamed_freivalds_sets(),
        before_streamed,
        "distributed preprocessing must perform ZERO verifier shard streaming"
    );
    assert!(vstats.receipts_verified > 0 && vstats.receipts_rejected == 0);
    assert!(
        top_text.to_lowercase().contains("helsinki"),
        "expected Helsinki, got {top_text:?}"
    );

    // 2. Malicious worker session: n=4, t=1, party 2 tampers PREPROCESS_FV over real Noise NK link!
    set("LATENT0_CLIENT_KERNEL_CACHE", Some("0"));
    set("LATENT0_DIST_FV_BATCH", Some("1"));
    let mut bad_cfg = cfg;
    bad_cfg.parties = 4;
    bad_cfg.shards = 1;
    bad_cfg.workers_root = Some(tmp("dist-fv-workers-bad"));
    bad_cfg.ledger_dir = Some(tmp("dist-fv-ledger-bad"));
    bad_cfg.malicious_parties = vec![(2, "corrupt-dist-fv".into())];
    let err = match ss::SsBackend::start_configured(public, bad_cfg) {
        Ok(_) => panic!("malicious dist-fv worker MUST fail closed"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    assert!(
        msg.contains("[2]"),
        "expected exact cheater identification of party 2, got: {msg}"
    );

    set("LATENT0_DIST_FV", None);
    set("LATENT0_DIST_FV_BATCH", None);
    set("LATENT0_CLIENT_KERNEL_CACHE", None);
}

/// Phase 4 end-to-end validation of packed grouped INT4 (`q4_g128`) over real Noise NK workers:
/// - signed manifest with explicit `q4-g128-pow2` format & `q4_g128` tensor metadata (~3.8x smaller),
/// - exact multi-process Shamir + Freivalds verified inference matching trusted quantized reference,
/// - malicious worker detection, attribution, replacement & retry for `weights`, `scales`, `tamper`,
/// - rejection of malformed/tampered q4 shard payloads.
#[test]
fn q4_g32_verified_inference_and_malicious_detection() {
    let _g = serial();
    unsafe { std::env::set_var("LATENT0_CKKS_EXE", env!("CARGO_BIN_EXE_latent0-ckks")) };

    struct Q4EnvGuard;
    impl Drop for Q4EnvGuard {
        fn drop(&mut self) {
            set("LATENT0_SS_Q4", None);
            set("LATENT0_SS_UNFUSED", None);
            set("LATENT0_CLIENT_KERNEL_CACHE", None);
        }
    }
    let _env_guard = Q4EnvGuard;
    set("LATENT0_SS_Q4", Some("1"));
    set("LATENT0_SS_UNFUSED", Some("1"));
    set("LATENT0_CLIENT_KERNEL_CACHE", Some("0"));

    let model_id = latent0::model::DEFAULT_MODEL_ID;
    let reg_dir = tmp("q4-registry");
    let store = Store::open(&reg_dir).unwrap();
    let sk = registry::load_or_create_signing_key(&reg_dir.join("coordinator-signing.key")).unwrap();
    let reg = registry::register(&store, model_id, false, false, "max:8388608", &sk).unwrap();
    assert_eq!(reg.alias, format!("{model_id}#unfused-q4"));

    // Verify signed manifest metadata and substantial compression vs i16 (~270 MB).
    let man = store.load_verified(&reg.model_digest).unwrap();
    assert_eq!(man.m.body.kernel.weight_format, "q4-g32-pow2");
    assert_eq!(man.m.body.kernel.wbits, 15);
    assert!(!man.m.body.kernel.fused_rounds);
    assert!(!man.m.body.kernel.norms_folded);
    assert!(man.m.body.tensors.iter().filter(|t| t.name != "lm_head").all(|t| t.dtype == "q4_g32"));
    assert_eq!(man.m.body.tensors.iter().find(|t| t.name == "lm_head").unwrap().dtype, "i16");
    assert!(
        reg.kernel_bytes < 130_000_000,
        "expected q4_g32 (+ i16 lm_head) SmolLM2-135M kernel < 130 MB, got {} bytes",
        reg.kernel_bytes
    );
    println!(
        "q4_g32 registered {}: {} tensors, {} shards, {:.2} MB kernel",
        reg.alias,
        reg.tensors,
        reg.shards,
        reg.kernel_bytes as f64 / 1e6
    );

    // Malformed shard check: flipping a byte in a shard payload must fail verified assembly.
    let bad_shard_digest = man.m.body.shards[0].shard_digest.clone();
    let e = registry::stream_kernel(
        &man,
        Some((0, 1)),
        |d| {
            let mut b = registry::read_store_payload_unhashed(&store, &man, d)?;
            if d == bad_shard_digest && !b.is_empty() {
                b[0] ^= 0xFF;
            }
            Ok(b)
        },
        |_, _| Ok(()),
    );
    assert!(e.is_err(), "corrupted q4 shard payload must fail verification");

    // Honest multi-process verified Shamir session (n=3, t=1, shards=2 -> 6 independent workers).
    let public = public();
    let prompt = public.tokenize(PROMPT).unwrap();
    let plain = baseline();

    let run_q4 = |tag: &str, mal: Vec<(usize, String)>| -> (Vec<f64>, Vec<f64>, RunStats) {
        let mut cfg = latent0_client::SessionConfig::new(3);
        cfg.threshold = Some(1);
        cfg.verify_freivalds = true;
        cfg.verified_workers = true;
        cfg.fused_rounds = false;
        cfg.shards = 2;
        cfg.model_id = Some(model_id.into());
        cfg.registry_dir = Some(reg_dir.clone());
        cfg.cdn_dir = Some(reg_dir.join("cdn"));
        cfg.workers_root = Some(tmp(&format!("q4-workers-{tag}")));
        cfg.ledger_dir = Some(tmp(&format!("q4-ledger-{tag}")));
        cfg.worker_threads = 2;
        cfg.malicious_parties = mal;
        cfg.worker_executable = Some(PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
        let mut sess = Session::start_shares_configured(public, cfg).unwrap();
        assert!(!sess.norms_folded(), "q4_g32 manifest must set norms_folded=false");
        let emb = sess.embed(&prompt).unwrap();
        let h = sess.forward(emb, 0).unwrap();
        let logits1 = sess.lm_head(h.last().unwrap()).unwrap();
        let next_tok = logits1
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        // Also run a decode step to validate multi-step KV cache + verified q4 decode.
        let emb2 = sess.embed(&[next_tok]).unwrap();
        let h2 = sess.forward(emb2, prompt.len()).unwrap();
        let logits2 = sess.lm_head(h2.last().unwrap()).unwrap();
        let stats = sess.finish().unwrap();
        (logits1, logits2, stats)
    };

    let (base1, base2, base_stats) = run_q4("honest", vec![]);
    let ss_stats = base_stats.secret_sharing.as_ref().expect("ss stats");
    let v_stats = ss_stats.verified.as_ref().expect("verified stats");
    assert!(v_stats.receipts_verified > 0);
    assert_eq!(v_stats.receipts_rejected, 0);
    assert_eq!(ss_stats.mac_failures, 0);
    let top_tok = base1
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let top_text = public.decode(&[top_tok]);
    let cmp = compare(public, plain, &base1, prompt.len() - 1);
    let max_abs = plain.iter().zip(&base1).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
    let dot: f64 = plain.iter().zip(&base1).map(|(&a, &b)| (a as f64) * b).sum();
    let na: f64 = plain.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
    let nb: f64 = base1.iter().map(|&b| b * b).sum::<f64>().sqrt();
    let cos = dot / (na * nb);
    println!(
        "q4_g32 honest vs fp32: top1={top_text:?} top1_match={} top10_overlap={}/10 max_abs={:.4} cos={:.6} receipts={}",
        cmp.top1_match,
        cmp.top10_overlap,
        max_abs,
        cos,
        v_stats.receipts_verified
    );
    assert!(
        top_text.to_lowercase().contains("helsinki"),
        "expected Helsinki from q4_g32 SmolLM2-135M, got {top_text:?}"
    );
    assert!(cos > 0.985, "unexpectedly low cosine sim: {cos}");

    // Malicious worker tests: weights corruption, scales corruption, and output tampering.
    for mode in ["weights", "scales", "tamper"] {
        let (l1, l2, st) = run_q4(&format!("mal-{mode}"), vec![(1, mode.into())]);
        assert_eq!(l1, base1, "q4_g32 {mode}: corrupted output entered prefill");
        assert_eq!(l2, base2, "q4_g32 {mode}: corrupted output entered decode");
        let v = st.secret_sharing.as_ref().unwrap().verified.as_ref().unwrap();
        assert!(
            v.replacements.iter().any(|x| x.slot == 1),
            "q4_g32 {mode}: malicious party 1 was not replaced (replacements={:?})",
            v.replacements
        );
        println!(
            "q4_g32 malicious {mode}: caught & replaced slot 1 cleanly (cheaters={:?}, receipts_verified={})",
            v.cheaters, v.receipts_verified
        );
    }
}

#[test]
#[ignore]
fn diag_q4_smollm2_error_source() {
    let public = public();
    let files = latent0::model::fetch_model_files(latent0::model::DEFAULT_MODEL_ID).unwrap();
    let cfg = latent0::model::load_config(&files).unwrap();
    let st = latent0::model::mmap_weights(&files).unwrap();
    let get = |n: &str| latent0::model::canonical_tensor(&st, &cfg, n).unwrap();

    // Check norm weight outlier ratios in SmolLM2-135M!
    for l in [0usize, 1, 15, 29] {
        let g1: Vec<f32> = get(&format!("model.layers.{l}.input_layernorm.weight")).flatten_all().unwrap().to_vec1().unwrap();
        let g2: Vec<f32> = get(&format!("model.layers.{l}.post_attention_layernorm.weight")).flatten_all().unwrap().to_vec1().unwrap();
        let mn1 = g1.iter().map(|x| x.abs()).fold(f32::INFINITY, f32::min);
        let mx1 = g1.iter().map(|x| x.abs()).fold(0f32, f32::max);
        let mn2 = g2.iter().map(|x| x.abs()).fold(f32::INFINITY, f32::min);
        let mx2 = g2.iter().map(|x| x.abs()).fold(0f32, f32::max);
        println!("L{l:02} g1 min/max={mn1:.4}/{mx1:.4} (ratio={:.1}x) | g2 min/max={mn2:.4}/{mx2:.4} (ratio={:.1}x)", mx1 / mn1.max(1e-6), mx2 / mn2.max(1e-6));
    }
    let fnrm: Vec<f32> = get("model.norm.weight").flatten_all().unwrap().to_vec1().unwrap();
    let mnf = fnrm.iter().map(|x| x.abs()).fold(f32::INFINITY, f32::min);
    let mxf = fnrm.iter().map(|x| x.abs()).fold(0f32, f32::max);
    println!("final_norm min/max={mnf:.4}/{mxf:.4} (ratio={:.1}x)", mxf / mnf.max(1e-6));

    // Measure relative Frobenius error of Q4Matrix::quantize_rows on layer 0 & 15 folded vs unfolded!
    let rel_err = |w: &[f32], r: usize, c: usize| -> f64 {
        let (q, rf) = latent0_kernel::Q4Matrix::quantize_rows(w, r, c).unwrap();
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for row in 0..r {
            let inv = 2f64.powi(-rf[row]);
            for col in 0..c {
                let refv = w[row * c + col] as f64;
                let qv = (q.get(row, col) as f64) * inv;
                sq_err += (refv - qv) * (refv - qv);
                sq_ref += refv * refv;
            }
        }
        (sq_err / sq_ref).sqrt()
    };
    let g1 = get("model.layers.0.input_layernorm.weight").unsqueeze(0).unwrap();
    let q_raw = get("model.layers.0.self_attn.q_proj.weight");
    let q_folded = q_raw.broadcast_mul(&g1).unwrap();
    let (r, c) = q_raw.dims2().unwrap();
    println!(
        "L0 q_proj rel RMSE: unfolded={:.4} | folded_with_g1={:.4}",
        rel_err(&q_raw.flatten_all().unwrap().to_vec1::<f32>().unwrap(), r, c),
        rel_err(&q_folded.flatten_all().unwrap().to_vec1::<f32>().unwrap(), r, c),
    );
    let g2 = get("model.layers.0.post_attention_layernorm.weight").unsqueeze(0).unwrap();
    let gate_raw = get("model.layers.0.mlp.gate_proj.weight");
    let gate_folded = gate_raw.broadcast_mul(&g2).unwrap();
    let (gr, gc) = gate_raw.dims2().unwrap();
    println!(
        "L0 gate_proj rel RMSE: unfolded={:.4} | folded_with_g2={:.4}",
        rel_err(&gate_raw.flatten_all().unwrap().to_vec1::<f32>().unwrap(), gr, gc),
        rel_err(&gate_folded.flatten_all().unwrap().to_vec1::<f32>().unwrap(), gr, gc),
    );

    // Full-model plaintext quantized reference test across variants!
    // Quantize each weight matrix with a given (group_size, mse_opt, sym8, unfold_norms) and run
    // exact FP32 forward pass on SmolLM2-135M for PROMPT = "The capital of Finland is".
    let prompt = public.tokenize(PROMPT).unwrap();
    let plain = baseline();
    let quant_dequant = |w: &[f32], rows: usize, cols: usize, gsize: usize, mse_opt: bool, sym8: bool| -> Vec<f32> {
        let mut out = vec![0f32; rows * cols];
        let max_q = if sym8 { 7.0f64 } else { 7.0f64 };
        let min_q = if sym8 { -8.0f64 } else { -7.0f64 };
        let max_scale = if sym8 { 4095.0f64 } else { 4681.0f64 };
        let alphas: &[f64] = if mse_opt { &[1.0, 0.92, 0.85, 0.78, 0.72, 0.65] } else { &[1.0] };
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let m_abs = row.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-30) as f64;
            let mut f = 15 - m_abs.log2().ceil() as i32;
            while m_abs * 2f64.powi(f + 1) <= 32767.0 { f += 1; }
            while m_abs * 2f64.powi(f) > 32767.0 { f -= 1; }
            let row_scale = 2f64.powi(f);
            let inv_row = 2f64.powi(-f);
            let ng = cols.div_ceil(gsize);
            for g in 0..ng {
                let c0 = g * gsize;
                let c1 = (c0 + gsize).min(cols);
                let mut g_max = 0.0f64;
                for &val in &row[c0..c1] {
                    g_max = g_max.max((val as f64 * row_scale).abs());
                }
                let mut best_mg = 0u16;
                let mut best_err = f64::INFINITY;
                for &alpha in alphas {
                    let mut mg = (alpha * g_max / max_q).round().clamp(0.0, max_scale) as u16;
                    if mg == 0 && g_max >= 0.5 { mg = 1; }
                    let inv_m = if mg > 0 { 1.0 / (mg as f64) } else { 0.0 };
                    let mut err = 0.0f64;
                    for &val in &row[c0..c1] {
                        let sv = val as f64 * row_scale;
                        let q = if mg == 0 { 0.0 } else { (sv * inv_m).round().clamp(min_q, max_q) };
                        let d = sv - (mg as f64) * q;
                        err += d * d;
                    }
                    if err < best_err {
                        best_err = err;
                        best_mg = mg;
                    }
                }
                let inv_m = if best_mg > 0 { 1.0 / (best_mg as f64) } else { 0.0 };
                for c in c0..c1 {
                    let sv = row[c] as f64 * row_scale;
                    let q = if best_mg == 0 { 0.0 } else { (sv * inv_m).round().clamp(min_q, max_q) };
                    out[r * cols + c] = ((best_mg as f64) * q * inv_row) as f32;
                }
            }
        }
        out
    };
    let matvec = |w: &[f32], rows: usize, cols: usize, xs: &[Vec<f64>]| -> Vec<Vec<f64>> {
        xs.iter().map(|x| {
            (0..rows).map(|r| {
                let row = &w[r * cols..(r + 1) * cols];
                row.iter().zip(x).map(|(&a, &b)| (a as f64) * b).sum::<f64>()
            }).collect()
        }).collect()
    };
    let rms_fn = |v: &[f64], eps: f64| -> f64 {
        (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + eps).sqrt()
    };
    let embed_all: Vec<Vec<f64>> = {
        let ids_t = candle_core::Tensor::new(prompt.as_slice(), &candle_core::Device::Cpu).unwrap();
        let e = get("model.embed_tokens.weight").index_select(&ids_t, 0).unwrap();
        (0..prompt.len()).map(|t| e.get(t).unwrap().to_vec1::<f32>().unwrap().into_iter().map(|x| x as f64).collect()).collect()
    };

    for (label, gsize, mse_opt, sym8, unfold_norms, q4_lm_head) in [
        ("g128+absmax+sym8+UNFOLDED+i16head",   128usize, false, true,  true,  false),
        ("g64+absmax+sym8+UNFOLDED+i16head",     64,      false, true,  true,  false),
        ("g32+absmax+sym8+UNFOLDED+i16head",     32,      false, true,  true,  false),
        ("g32+absmax+sym8+UNFOLDED+q4head",      32,      false, true,  true,  true),
        ("g32+absmax+sym7+UNFOLDED+i16head",     32,      false, false, true,  false),
        ("g32+absmax+sym8+folded+i16head",       32,      false, true,  false, false),
    ] {
        let mut h = embed_all.clone();
        let eps = cfg.rms_norm_eps;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim();
        let qd = nh * hd;
        let kvd = nkv * hd;
        let seq = h.len();
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}.");
            let g1_t = get(&format!("{p}input_layernorm.weight"));
            let g1_v: Vec<f64> = g1_t.flatten_all().unwrap().to_vec1::<f32>().unwrap().into_iter().map(|x| x as f64).collect();
            let g2_t = get(&format!("{p}post_attention_layernorm.weight"));
            let g2_v: Vec<f64> = g2_t.flatten_all().unwrap().to_vec1::<f32>().unwrap().into_iter().map(|x| x as f64).collect();

            let qkv_t = candle_core::Tensor::cat(&[&get(&format!("{p}self_attn.q_proj.weight")), &get(&format!("{p}self_attn.k_proj.weight")), &get(&format!("{p}self_attn.v_proj.weight"))], 0).unwrap();
            let qkv_t = if unfold_norms { qkv_t } else { qkv_t.broadcast_mul(&g1_t.unsqueeze(0).unwrap()).unwrap() };
            let (qr, qc) = qkv_t.dims2().unwrap();
            let qkv_w = quant_dequant(&qkv_t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), qr, qc, gsize, mse_opt, sym8);

            let xs: Vec<Vec<f64>> = h.iter().map(|v| {
                let r = rms_fn(v, eps);
                if unfold_norms {
                    v.iter().zip(&g1_v).map(|(x, g)| (x / r) * g).collect()
                } else {
                    v.iter().map(|x| x / r).collect()
                }
            }).collect();
            let qkv = matvec(&qkv_w, qr, qc, &xs);

            // Standard attention with RoPE
            let mut qs = vec![vec![0.0f64; qd]; seq];
            let mut ks = vec![vec![0.0f64; kvd]; seq];
            let mut vs = vec![vec![0.0f64; kvd]; seq];
            for t in 0..seq {
                qs[t].copy_from_slice(&qkv[t][..qd]);
                ks[t].copy_from_slice(&qkv[t][qd..qd + kvd]);
                vs[t].copy_from_slice(&qkv[t][qd + kvd..]);
                for head in 0..nh {
                    for i in 0..hd / 2 {
                        let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / hd as f64);
                        let ang = (t as f64) * freq;
                        let (s, c) = ang.sin_cos();
                        let a = qs[t][head * hd + i];
                        let b = qs[t][head * hd + i + hd / 2];
                        qs[t][head * hd + i] = a * c - b * s;
                        qs[t][head * hd + i + hd / 2] = b * c + a * s;
                    }
                }
                for head in 0..nkv {
                    for i in 0..hd / 2 {
                        let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / hd as f64);
                        let ang = (t as f64) * freq;
                        let (s, c) = ang.sin_cos();
                        let a = ks[t][head * hd + i];
                        let b = ks[t][head * hd + i + hd / 2];
                        ks[t][head * hd + i] = a * c - b * s;
                        ks[t][head * hd + i + hd / 2] = b * c + a * s;
                    }
                }
            }
            let mut attn_out = vec![vec![0.0f64; qd]; seq];
            let scale = 1.0 / (hd as f64).sqrt();
            for t in 0..seq {
                for head in 0..nh {
                    let kvh = head / (nh / nkv);
                    let mut scores = vec![0.0f64; t + 1];
                    let mut mx = f64::NEG_INFINITY;
                    for s_i in 0..=t {
                        let mut dot = 0.0;
                        for i in 0..hd {
                            dot += qs[t][head * hd + i] * ks[s_i][kvh * hd + i];
                        }
                        scores[s_i] = dot * scale;
                        mx = mx.max(scores[s_i]);
                    }
                    let mut denom = 0.0;
                    for s_i in 0..=t { scores[s_i] = (scores[s_i] - mx).exp(); denom += scores[s_i]; }
                    for s_i in 0..=t {
                        let p_w = scores[s_i] / denom;
                        for i in 0..hd {
                            attn_out[t][head * hd + i] += p_w * vs[s_i][kvh * hd + i];
                        }
                    }
                }
            }
            let o_t = get(&format!("{p}self_attn.o_proj.weight"));
            let (or, oc) = o_t.dims2().unwrap();
            let o_w = quant_dequant(&o_t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), or, oc, gsize, mse_opt, sym8);
            let o = matvec(&o_w, or, oc, &attn_out);
            for (hv, ov) in h.iter_mut().zip(&o) { for (a, b) in hv.iter_mut().zip(ov) { *a += b; } }

            let gu_t = candle_core::Tensor::cat(&[&get(&format!("{p}mlp.gate_proj.weight")), &get(&format!("{p}mlp.up_proj.weight"))], 0).unwrap();
            let gu_t = if unfold_norms { gu_t } else { gu_t.broadcast_mul(&g2_t.unsqueeze(0).unwrap()).unwrap() };
            let (gur, guc) = gu_t.dims2().unwrap();
            let gu_w = quant_dequant(&gu_t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), gur, guc, gsize, mse_opt, sym8);
            let xs2: Vec<Vec<f64>> = h.iter().map(|v| {
                let r = rms_fn(v, eps);
                if unfold_norms {
                    v.iter().zip(&g2_v).map(|(x, g)| (x / r) * g).collect()
                } else {
                    v.iter().map(|x| x / r).collect()
                }
            }).collect();
            let gu = matvec(&gu_w, gur, guc, &xs2);
            let inter = cfg.intermediate_size;
            let m: Vec<Vec<f64>> = gu.iter().map(|y| (0..inter).map(|j| { let g = y[j]; g / (1.0 + (-g).exp()) * y[inter + j] }).collect()).collect();
            let dn_t = get(&format!("{p}mlp.down_proj.weight"));
            let (dr, dc) = dn_t.dims2().unwrap();
            let dn_w = quant_dequant(&dn_t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), dr, dc, gsize, mse_opt, sym8);
            let dn = matvec(&dn_w, dr, dc, &m);
            for (hv, dv) in h.iter_mut().zip(&dn) { for (a, b) in hv.iter_mut().zip(dv) { *a += b; } }
        }
        let last = h.last().unwrap();
        let fn_t = get("model.norm.weight");
        let fn_v: Vec<f64> = fn_t.flatten_all().unwrap().to_vec1::<f32>().unwrap().into_iter().map(|x| x as f64).collect();
        let r = rms_fn(last, eps);
        let x_last: Vec<f64> = if unfold_norms || !q4_lm_head {
            last.iter().zip(&fn_v).map(|(x, g)| (x / r) * g).collect()
        } else {
            last.iter().map(|x| x / r).collect()
        };
        let lm_raw = get(latent0::model::lm_head_name(&cfg, &st));
        let (lr, lc) = lm_raw.dims2().unwrap();
        let lm_w = if q4_lm_head {
            let lm_t = if unfold_norms { lm_raw } else { lm_raw.broadcast_mul(&fn_t.unsqueeze(0).unwrap()).unwrap() };
            quant_dequant(&lm_t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), lr, lc, gsize, mse_opt, sym8)
        } else {
            lm_raw.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        };
        let logits = matvec(&lm_w, lr, lc, &[x_last]).pop().unwrap();
        let top_tok = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let cmp = compare(public, plain, &logits, prompt.len() - 1);
        let dot: f64 = plain.iter().zip(&logits).map(|(&a, &b)| (a as f64) * b).sum();
        let na: f64 = plain.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb: f64 = logits.iter().map(|&b| b * b).sum::<f64>().sqrt();
        println!(
            "{label:36} | top1={:?} match={} top10={}/10 cos={:.6}",
            public.decode(&[top_tok]), cmp.top1_match, cmp.top10_overlap, dot / (na * nb)
        );
    }
}

/// Build a deterministic synthetic HF MoE model in a local `HF_HOME` cache (`qwen3_moe` or `glm4_moe`
/// with shared experts, dense leading layers, sigmoid+bias routing, and exact tie-breaking).
fn build_synthetic_hf_moe(
    hf_home: &std::path::Path,
    repo_id: &str,
    model_type: &str,
    num_layers: usize,
    hidden: usize,
    n_heads: usize,
    n_kv_heads: usize,
    n_experts: usize,
    top_k: usize,
    expert_inter: usize,
    n_shared: usize,
    first_k_dense: usize,
    vocab: usize,
    force_tie_on_last_layer: bool,
) -> PathBuf {
    use candle_core::{Device, Tensor};
    use std::collections::HashMap;

    let rev = "0123456789abcdef0123456789abcdef01234567";
    let repo_dir = hf_home
        .join("hub")
        .join(format!("models--{}", repo_id.replace('/', "--")));
    let snap = repo_dir.join("snapshots").join(rev);
    std::fs::create_dir_all(&snap).unwrap();
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs/main"), rev).unwrap();

    // Reuse SmolLM2's real tokenizer.json (any valid HF tokenizer works for synthetic token IDs < vocab).
    let base_files = latent0::model::fetch_model_files(latent0::model::DEFAULT_MODEL_ID).unwrap();
    std::fs::copy(&base_files.tokenizer, snap.join("tokenizer.json")).unwrap();

    let head_dim = hidden / n_heads;
    let dense_inter = (n_experts + n_shared) * expert_inter;
    let cfg_json = if model_type == "qwen3_moe" {
        serde_json::json!({
            "model_type": "qwen3_moe",
            "hidden_size": hidden,
            "intermediate_size": dense_inter,
            "moe_intermediate_size": expert_inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "num_experts": n_experts,
            "num_experts_per_tok": top_k,
            "norm_topk_prob": true,
            "decoder_sparse_step": 1,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false
        })
    } else {
        serde_json::json!({
            "model_type": "glm4_moe",
            "hidden_size": hidden,
            "intermediate_size": dense_inter,
            "moe_intermediate_size": expert_inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "n_routed_experts": n_experts,
            "num_experts_per_tok": top_k,
            "n_shared_experts": n_shared,
            "first_k_dense_replace": first_k_dense,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": true,
            "n_group": 1,
            "topk_group": 1,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false
        })
    };
    std::fs::write(snap.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();

    // Deterministic pseudo-random weight generator (zero external deps, well-conditioned scales).
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (n_experts as u64 * 131) ^ (n_shared as u64 * 17);
    let next_f32 = |st: &mut u64, scale: f32| -> f32 {
        *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*st >> 33) as f32) / ((1u64 << 31) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let make_mat = |st: &mut u64, r: usize, c: usize, scale: f32| -> Tensor {
        let v: Vec<f32> = (0..r * c).map(|_| next_f32(st, scale)).collect();
        Tensor::from_vec(v, (r, c), &Device::Cpu).unwrap()
    };
    let make_ones = |n: usize, base: f32| -> Tensor {
        let v: Vec<f32> = (0..n).map(|i| base + 0.05 * ((i % 7) as f32 - 3.0)).collect();
        Tensor::from_vec(v, n, &Device::Cpu).unwrap()
    };

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    tensors.insert("model.embed_tokens.weight".into(), make_mat(&mut state, vocab, hidden, 0.4));
    tensors.insert("lm_head.weight".into(), make_mat(&mut state, vocab, hidden, 0.25));
    tensors.insert("model.norm.weight".into(), make_ones(hidden, 1.0));

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    for l in 0..num_layers {
        let p = format!("model.layers.{l}.");
        tensors.insert(format!("{p}input_layernorm.weight"), make_ones(hidden, 1.0));
        tensors.insert(format!("{p}post_attention_layernorm.weight"), make_ones(hidden, 1.0));
        tensors.insert(format!("{p}self_attn.q_proj.weight"), make_mat(&mut state, q_dim, hidden, 0.15));
        tensors.insert(format!("{p}self_attn.k_proj.weight"), make_mat(&mut state, kv_dim, hidden, 0.15));
        tensors.insert(format!("{p}self_attn.v_proj.weight"), make_mat(&mut state, kv_dim, hidden, 0.15));
        tensors.insert(format!("{p}self_attn.o_proj.weight"), make_mat(&mut state, hidden, q_dim, 0.15));

        if l < first_k_dense {
            tensors.insert(format!("{p}mlp.gate_proj.weight"), make_mat(&mut state, dense_inter, hidden, 0.15));
            tensors.insert(format!("{p}mlp.up_proj.weight"), make_mat(&mut state, dense_inter, hidden, 0.15));
            tensors.insert(format!("{p}mlp.down_proj.weight"), make_mat(&mut state, hidden, dense_inter, 0.15));
        } else {
            let router = if force_tie_on_last_layer && l + 1 == num_layers {
                // Force an exact tie between expert 0, expert 1, and expert 2 (all identical rows)!
                // Deterministic tie-breaking MUST pick lowest indices first (`0`, `1`).
                let row0: Vec<f32> = (0..hidden).map(|_| next_f32(&mut state, 0.5)).collect();
                let mut all = Vec::with_capacity(n_experts * hidden);
                for e in 0..n_experts {
                    if e < 3 {
                        all.extend_from_slice(&row0);
                    } else {
                        for _ in 0..hidden {
                            all.push(next_f32(&mut state, 0.01));
                        }
                    }
                }
                Tensor::from_vec(all, (n_experts, hidden), &Device::Cpu).unwrap()
            } else {
                make_mat(&mut state, n_experts, hidden, 0.6)
            };
            tensors.insert(format!("{p}mlp.gate.weight"), router);
            if model_type == "glm4_moe" {
                let mut bias = vec![0.0f32; n_experts];
                for e in 0..n_experts {
                    bias[e] = if force_tie_on_last_layer && l + 1 == num_layers && e < 3 {
                        0.5 // preserve exact tie among experts 0, 1, 2
                    } else {
                        (e as f32) * 0.03 - 0.1
                    };
                }
                tensors.insert(
                    format!("{p}mlp.gate.e_score_correction_bias"),
                    Tensor::from_vec(bias, n_experts, &Device::Cpu).unwrap(),
                );
            }
            for e in 0..n_experts {
                let ep = format!("{p}mlp.experts.{e}.");
                tensors.insert(format!("{ep}gate_proj.weight"), make_mat(&mut state, expert_inter, hidden, 0.18));
                tensors.insert(format!("{ep}up_proj.weight"), make_mat(&mut state, expert_inter, hidden, 0.18));
                tensors.insert(format!("{ep}down_proj.weight"), make_mat(&mut state, hidden, expert_inter, 0.18));
            }
            if n_shared > 0 {
                let sp = format!("{p}mlp.shared_experts.");
                let sw = n_shared * expert_inter;
                tensors.insert(format!("{sp}gate_proj.weight"), make_mat(&mut state, sw, hidden, 0.15));
                tensors.insert(format!("{sp}up_proj.weight"), make_mat(&mut state, sw, hidden, 0.15));
                tensors.insert(format!("{sp}down_proj.weight"), make_mat(&mut state, hidden, sw, 0.15));
            }
        }
    }

    candle_core::safetensors::save(&tensors, snap.join("model.safetensors")).unwrap();
    snap
}

#[test]
fn sparse_moe_q4_and_i16_verified_end_to_end_and_adversarial() {
    let _g = serial();
    let root = tmp("sparse-moe-qwen3");
    let hf_home = root.join("hf");
    let repo_id = "latent0-test/synthetic-qwen3-moe-8e-k2";
    let _snap = build_synthetic_hf_moe(
        &hf_home,
        repo_id,
        "qwen3_moe",
        3,  // num_layers
        64, // hidden
        4,  // n_heads
        2,  // n_kv_heads
        8,  // n_experts
        2,  // top_k
        32, // expert_inter (multiple of Q4_GROUP_SIZE=32)
        0,  // shared
        0,  // dense layers
        64, // vocab
        false,
    );

    // Temporarily point HF_HOME to our synthetic offline repo for registration + PublicModel load.
    struct EnvRestore(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl Drop for EnvRestore {
        fn drop(&mut self) {
            for (k, v) in &self.0 {
                unsafe {
                    match v {
                        Some(val) => std::env::set_var(k, val),
                        None => std::env::remove_var(k),
                    }
                }
            }
        }
    }
    let _env_guard = EnvRestore(vec![
        ("HF_HOME", std::env::var_os("HF_HOME")),
        ("HF_HUB_CACHE", std::env::var_os("HF_HUB_CACHE")),
        ("HF_HUB_OFFLINE", std::env::var_os("HF_HUB_OFFLINE")),
        ("LATENT0_SS_Q4", std::env::var_os("LATENT0_SS_Q4")),
    ]);
    unsafe {
        std::env::set_var("HF_HOME", &hf_home);
        std::env::set_var("HF_HUB_CACHE", hf_home.join("hub"));
        std::env::set_var("HF_HUB_OFFLINE", "1");
    }

    let reg_dir = root.join("reg");
    let store = Store::open(reg_dir.clone()).unwrap();
    let sk = registry::load_or_create_signing_key(&reg_dir.join("coordinator-signing.key")).unwrap();
    // Register BOTH q4_g32 (#unfused-q4) AND i16 (#unfused) into the same signed registry
    // with small 40 KB shards so `layers.{l}.gu` splits across multiple shards!
    unsafe { std::env::set_var("LATENT0_SS_Q4", "1") };
    let rep_q4 = registry::register(&store, repo_id, false, false, "max:40960", &sk).unwrap();
    unsafe { std::env::remove_var("LATENT0_SS_Q4") };
    let rep_i16 = registry::register(&store, repo_id, false, false, "max:40960", &sk).unwrap();
    println!(
        "Registered synthetic Qwen3-MoE: q4={} ({} shards, {} B) | i16={} ({} shards, {} B)",
        &rep_q4.model_digest[..18], rep_q4.shards, rep_q4.kernel_bytes,
        &rep_i16.model_digest[..18], rep_i16.shards, rep_i16.kernel_bytes
    );

    let public = latent0::model::load_public_model(repo_id).unwrap();
    let prompt: Vec<u32> = vec![3, 17, 42]; // 3 distinct tokens -> different experts within the same batch!
    let plain_logits = {
        let mut cache = latent0::model::KvCache::new(public.transformer.cfg.num_hidden_layers);
        let h = public.transformer.forward_cached(&public.embed_ids(&prompt).unwrap(), &mut cache).unwrap();
        let last = h.narrow(0, prompt.len() - 1, 1).unwrap();
        public.logits_from_hidden(&last).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
    };

    let run_mode = |tag: &str, use_q4: bool, routing: latent0_client::MoeRoutingMode, mal: Vec<(usize, String)>| -> (Vec<f64>, Vec<f64>, Vec<f64>, RunStats) {
        unsafe {
            if use_q4 {
                std::env::set_var("LATENT0_SS_Q4", "1");
            } else {
                std::env::remove_var("LATENT0_SS_Q4");
            }
        }
        let mut cfg = latent0_client::SessionConfig::new(3);
        cfg.threshold = Some(1);
        cfg.verify_freivalds = true;
        cfg.verified_workers = true;
        cfg.fused_rounds = false;
        cfg.shards = 2; // 6 independent Noise NK worker processes!
        cfg.model_id = Some(repo_id.into());
        cfg.registry_dir = Some(reg_dir.clone());
        cfg.cdn_dir = Some(reg_dir.join("cdn"));
        cfg.workers_root = Some(root.join(format!("workers-{tag}")));
        cfg.ledger_dir = Some(root.join(format!("ledger-{tag}")));
        cfg.worker_threads = 2;
        cfg.malicious_parties = mal;
        cfg.moe_routing = routing;
        cfg.worker_executable = Some(PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
        let mut sess = Session::start_shares_configured(&public, cfg).unwrap();
        let emb = sess.embed(&prompt).unwrap();
        let h = sess.forward(emb, 0).unwrap();
        let l_pre = sess.lm_head(h.last().unwrap()).unwrap();
        // Two consecutive decode steps with different token IDs to verify different expert selections across tokens!
        let emb2 = sess.embed(&[11u32]).unwrap();
        let h2 = sess.forward(emb2, prompt.len()).unwrap();
        let l_dec1 = sess.lm_head(h2.last().unwrap()).unwrap();
        let emb3 = sess.embed(&[29u32]).unwrap();
        let h3 = sess.forward(emb3, prompt.len() + 1).unwrap();
        let l_dec2 = sess.lm_head(h3.last().unwrap()).unwrap();
        let stats = sess.finish().unwrap();
        (l_pre, l_dec1, l_dec2, stats)
    };

    // 1. Compare DenseStrict vs SparseRoutingDisclosed on BOTH q4_g32 AND i16!
    for (label, use_q4) in [("q4_g32", true), ("i16", false)] {
        let (d_pre, d_d1, d_d2, d_st) = run_mode(
            &format!("{label}-dense"),
            use_q4,
            latent0_client::MoeRoutingMode::DenseStrict,
            vec![],
        );
        let (s_pre, s_d1, s_d2, s_st) = run_mode(
            &format!("{label}-sparse"),
            use_q4,
            latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: 0 },
            vec![],
        );
        let max_diff = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        let diff_pre = max_diff(&d_pre, &s_pre);
        let diff_d1 = max_diff(&d_d1, &s_d1);
        let diff_d2 = max_diff(&d_d2, &s_d2);
        let d_ss = d_st.secret_sharing.as_ref().unwrap();
        let s_ss = s_st.secret_sharing.as_ref().unwrap();
        let d_wire = d_ss.bytes_up + d_ss.bytes_down;
        let s_wire = s_ss.bytes_up + s_ss.bytes_down;
        // Compare against FP32 plaintext reference to separate quantization error from distributed error!
        let dot: f64 = plain_logits.iter().zip(&s_pre).map(|(&a, &b)| (a as f64) * b).sum();
        let na: f64 = plain_logits.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb: f64 = s_pre.iter().map(|&b| b * b).sum::<f64>().sqrt();
        let cos_vs_fp32 = dot / (na * nb);
        println!(
            "MoE {label}: sparse-vs-dense max_abs=({diff_pre:.2e}, {diff_d1:.2e}, {diff_d2:.2e}) | \
             cos_vs_fp32={cos_vs_fp32:.6} | active_experts={}/{} ({:.1}%) | wire dense={} B vs sparse={} B ({:.2}x smaller) | \
             receipts={} failures={}",
            s_ss.moe_active_expert_evals,
            s_ss.moe_total_expert_slots,
            100.0 * s_ss.moe_active_expert_evals as f64 / s_ss.moe_total_expert_slots as f64,
            d_wire,
            s_wire,
            d_wire as f64 / s_wire as f64,
            s_ss.verified.as_ref().unwrap().receipts_verified,
            s_ss.mac_failures,
        );
        assert!(diff_pre < 1e-4, "{label} sparse vs dense prefill mismatch: {diff_pre}");
        assert!(diff_d1 < 1e-4, "{label} sparse vs dense decode1 mismatch: {diff_d1}");
        assert!(diff_d2 < 1e-4, "{label} sparse vs dense decode2 mismatch: {diff_d2}");
        let min_cos = if use_q4 { 0.975 } else { 0.999 };
        assert!(cos_vs_fp32 > min_cos, "{label} sparse vs fp32 cosine too low: {cos_vs_fp32} (expected > {min_cos})");
        assert_eq!(d_ss.moe_routing_mode, "dense-strict");
        assert_eq!(s_ss.moe_routing_mode, "sparse-routing-disclosed");
        assert_eq!(d_ss.moe_active_expert_evals, d_ss.moe_total_expert_slots);
        assert!(
            s_ss.moe_active_expert_evals < s_ss.moe_total_expert_slots,
            "{label} sparse must execute strictly fewer experts than dense"
        );
        assert!(
            s_wire < d_wire,
            "{label} sparse must transfer strictly fewer wire bytes than dense ({s_wire} vs {d_wire})"
        );
        assert_eq!(s_ss.mac_failures, 0);
        assert_eq!(s_ss.verified.as_ref().unwrap().receipts_rejected, 0);
    }

    // 2. Layer-0 dense prefix mitigation mode (`dense_prefix_layers = 1`) on q4_g32
    let (p_pre, p_d1, p_d2, p_st) = run_mode(
        "q4-sparse-l0dense",
        true,
        latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: 1 },
        vec![],
    );
    let (s_pre, s_d1, s_d2, _) = run_mode(
        "q4-sparse-ref",
        true,
        latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: 0 },
        vec![],
    );
    assert_eq!(p_st.secret_sharing.as_ref().unwrap().moe_routing_mode, "sparse-l0-dense");
    let max_diff = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
    assert!(max_diff(&p_pre, &s_pre) < 1e-4);
    assert!(max_diff(&p_d1, &s_d1) < 1e-4);
    assert!(max_diff(&p_d2, &s_d2) < 1e-4);

    // 3. Adversarial tests under Sparse MoE q4_g32:
    //    - tamper (corrupted selected expert output)
    //    - weights (corrupted weights on party 1)
    //    - scales (corrupted q4_g32 group scales)
    //    - die-after-2 (disconnected worker mid-inference)
    for mode in ["tamper", "weights", "scales", "die-after-2"] {
        let (m_pre, m_d1, m_d2, m_st) = run_mode(
            &format!("q4-sparse-mal-{mode}"),
            true,
            latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: 0 },
            vec![(1, mode.into())],
        );
        assert!(max_diff(&m_pre, &s_pre) < 1e-4, "sparse MoE {mode} corrupted prefill!");
        assert!(max_diff(&m_d1, &s_d1) < 1e-4, "sparse MoE {mode} corrupted decode1!");
        assert!(max_diff(&m_d2, &s_d2) < 1e-4, "sparse MoE {mode} corrupted decode2!");
        let v = m_st.secret_sharing.as_ref().unwrap().verified.as_ref().unwrap();
        assert!(
            v.replacements.iter().any(|r| r.slot == 1),
            "sparse MoE {mode}: faulty party 1 was not replaced (replacements={:?})",
            v.replacements
        );
        println!("Sparse MoE q4_g32 adversarial `{mode}`: caught & replaced slot 1 cleanly");
    }
}

#[test]
fn sparse_moe_shared_experts_dense_prefix_sigmoid_and_tie_breaking() {
    let _g = serial();
    let root = tmp("sparse-moe-glm4");
    let hf_home = root.join("hf");
    let repo_id = "latent0-test/synthetic-glm4-moe-shared-tie";
    let _snap = build_synthetic_hf_moe(
        &hf_home,
        repo_id,
        "glm4_moe",
        2,  // layer 0 dense MLP, layer 1 MoE with shared expert + forced router tie!
        64, // hidden
        4,  // n_heads
        2,  // n_kv_heads
        6,  // n_routed_experts
        2,  // top_k
        32, // expert_inter
        1,  // n_shared_experts
        1,  // first_k_dense_replace = 1
        64, // vocab
        true, // force exact 3-way tie on experts 0, 1, 2 at layer 1!
    );

    let old_hf_home = std::env::var_os("HF_HOME");
    let old_hf_hub = std::env::var_os("HF_HUB_CACHE");
    let old_offline = std::env::var_os("HF_HUB_OFFLINE");
    let old_q4 = std::env::var_os("LATENT0_SS_Q4");
    let restore = || unsafe {
        match &old_hf_home { Some(v) => std::env::set_var("HF_HOME", v), None => std::env::remove_var("HF_HOME") }
        match &old_hf_hub { Some(v) => std::env::set_var("HF_HUB_CACHE", v), None => std::env::remove_var("HF_HUB_CACHE") }
        match &old_offline { Some(v) => std::env::set_var("HF_HUB_OFFLINE", v), None => std::env::remove_var("HF_HUB_OFFLINE") }
        match &old_q4 { Some(v) => std::env::set_var("LATENT0_SS_Q4", v), None => std::env::remove_var("LATENT0_SS_Q4") }
    };
    unsafe {
        std::env::set_var("HF_HOME", &hf_home);
        std::env::set_var("HF_HUB_CACHE", hf_home.join("hub"));
        std::env::set_var("HF_HUB_OFFLINE", "1");
        std::env::set_var("LATENT0_SS_Q4", "1");
    }

    let reg_dir = root.join("reg");
    let store = Store::open(reg_dir.clone()).unwrap();
    let sk = registry::load_or_create_signing_key(&reg_dir.join("coordinator-signing.key")).unwrap();
    registry::register(&store, repo_id, false, false, "max:40960", &sk).unwrap();

    let public = latent0::model::load_public_model(repo_id).unwrap();
    let cfg = &public.transformer.cfg;
    let moe = cfg.moe.unwrap();
    assert_eq!(moe.shared, 1);
    assert_eq!(moe.dense_layers, 1);
    assert!(moe.sigmoid);
    assert!((moe.scale - 2.5).abs() < 1e-6);

    // Explicitly verify deterministic tie-breaking on layer 1's forced 3-way tie (experts 0, 1, 2):
    // must pick lowest indices [0, 1] with equal normalized weights summing to `scale = 2.5`!
    let x_probe = candle_core::Tensor::ones((1, 64), candle_core::DType::F32, &candle_core::Device::Cpu).unwrap();
    let gates = latent0::model::moe_gates_b(
        &moe,
        public.transformer.layers[1].router.as_ref().unwrap(),
        public.transformer.layers[1].router_bias.as_ref(),
        &x_probe,
    )
    .unwrap();
    assert!(gates[0][0] > 0.0 && gates[0][1] > 0.0, "tie-break must pick experts 0 and 1: {:?}", gates[0]);
    assert_eq!(gates[0][2], 0.0, "3rd tied expert must not be picked");
    let sum_g: f32 = gates[0].iter().sum();
    assert!((sum_g - 2.5).abs() < 1e-4, "sigmoid normalized gates must sum to scale=2.5, got {sum_g}");

    let prompt = vec![5u32, 19u32];
    let run = |tag: &str, routing: latent0_client::MoeRoutingMode| -> (Vec<f64>, RunStats) {
        let mut cfg = latent0_client::SessionConfig::new(3);
        cfg.threshold = Some(1);
        cfg.verify_freivalds = true;
        cfg.verified_workers = true;
        cfg.fused_rounds = false;
        cfg.shards = 1;
        cfg.model_id = Some(repo_id.into());
        cfg.registry_dir = Some(reg_dir.clone());
        cfg.cdn_dir = Some(reg_dir.join("cdn"));
        cfg.workers_root = Some(root.join(format!("w-{tag}")));
        cfg.ledger_dir = Some(root.join(format!("l-{tag}")));
        cfg.worker_threads = 2;
        cfg.moe_routing = routing;
        cfg.worker_executable = Some(PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
        let mut sess = Session::start_shares_configured(&public, cfg).unwrap();
        let __emb = sess.embed(&prompt).unwrap();
        let h = sess.forward(__emb, 0).unwrap();
        let logits = sess.lm_head(h.last().unwrap()).unwrap();
        (logits, sess.finish().unwrap())
    };
    let (d_out, _) = run("dense", latent0_client::MoeRoutingMode::DenseStrict);
    let (s_out, s_st) = run("sparse", latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: 0 });
    let diff = d_out.iter().zip(&s_out).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let s_ss = s_st.secret_sharing.as_ref().unwrap();
    println!(
        "GLM4-MoE (dense L0 + shared expert + sigmoid + bias + tie-break): sparse-vs-dense max_abs={diff:.2e} | active={}/{} | failures={}",
        s_ss.moe_active_expert_evals, s_ss.moe_total_expert_slots, s_ss.mac_failures
    );
    assert!(diff < 1e-4, "GLM4-MoE sparse vs dense mismatch: {diff}");
    assert_eq!(s_ss.mac_failures, 0);
    // 1 MoE layer × 2 tokens × (2 routed + 1 shared) = 6 active slots vs 2 × (6 + 1) = 14 dense slots!
    assert_eq!(s_ss.moe_active_expert_evals, 6);
    assert_eq!(s_ss.moe_total_expert_slots, 14);

    restore();
}

#[test]
fn lazy_moe_home_network_streams_only_backbone_and_active_experts_and_catches_cheaters() {
    let _g = serial();
    let root = tmp("lazy-moe-home");
    let hf_home = root.join("hf");
    let repo_id = "latent0-test/synthetic-glm4-lazy-home";
    let _snap = build_synthetic_hf_moe(
        &hf_home,
        repo_id,
        "glm4_moe",
        2,    // layer 0 dense MLP, layer 1 MoE with shared expert
        64,   // hidden
        4,    // n_heads
        2,    // n_kv_heads
        8,    // n_routed_experts
        2,    // top_k
        32,   // expert_inter
        1,    // n_shared_experts
        1,    // first_k_dense_replace = 1
        64,   // vocab
        true, // deterministic tie-break picks experts 0 & 1 (leaving 2..7 inactive!)
    );
    let keys = [
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_HUB_OFFLINE",
        "LATENT0_SS_Q4",
        "LATENT0_SS_UNFUSED",
        "LATENT0_SPARSE_MOE",
        "LATENT0_CLIENT_KERNEL_RESIDENT_MB",
        "LATENT0_LAZY_FV_MOE",
        "LATENT0_LAZY_MOE",
        "LATENT0_COMPACT_PACKED",
        "LATENT0_FV_POOL",
    ];
    let saved: Vec<(&str, Option<std::ffi::OsString>)> =
        keys.iter().map(|&k| (k, std::env::var_os(k))).collect();
    let restore = || unsafe {
        for (k, v) in &saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    };
    unsafe {
        std::env::set_var("HF_HOME", &hf_home);
        std::env::set_var("HF_HUB_CACHE", hf_home.join("hub"));
        std::env::set_var("HF_HUB_OFFLINE", "1");
        std::env::set_var("LATENT0_SS_Q4", "1");
        std::env::set_var("LATENT0_SS_UNFUSED", "1");
        std::env::set_var("LATENT0_SPARSE_MOE", "1");
        std::env::set_var("LATENT0_CLIENT_KERNEL_RESIDENT_MB", "0");
        std::env::set_var("LATENT0_LAZY_FV_MOE", "1");
        std::env::set_var("LATENT0_LAZY_MOE", "1");
        std::env::set_var("LATENT0_COMPACT_PACKED", "1");
        std::env::set_var("LATENT0_FV_POOL", "2");
    }
    let reg_dir = root.join("reg");
    let store = Store::open(reg_dir.clone()).unwrap();
    let sk = registry::load_or_create_signing_key(&reg_dir.join("coordinator-signing.key")).unwrap();
    // Cut each expert into its own co-located shard (`max:4096`).
    let rep = registry::register(&store, repo_id, false, false, "max:4096", &sk).unwrap();
    let man = store.load_verified(&rep.model_digest).unwrap();
    let total_shards = man.m.body.shards.len();
    let routed_shards: Vec<String> = man
        .m
        .body
        .shards
        .iter()
        .filter(|s| registry::is_routed_expert_shard(s))
        .map(|s| s.shard_digest.clone())
        .collect();
    assert!(routed_shards.len() >= 6, "fixture must cut routed expert shards (got {})", routed_shards.len());

    let public = latent0::model::load_public_model(repo_id).unwrap();
    let prompt = vec![5u32, 19u32];

    // 1. Honest lazy MoE run (both worker lazy fetch + verifier lazy Freivalds + compact .p4x32).
    let w_root = root.join("w-lazy");
    let mut cfg = latent0_client::SessionConfig::new(3);
    cfg.threshold = Some(1);
    cfg.verify_freivalds = true;
    cfg.verified_workers = true;
    cfg.fused_rounds = false;
    cfg.shards = 1;
    cfg.model_id = Some(repo_id.into());
    cfg.registry_dir = Some(reg_dir.clone());
    cfg.cdn_dir = Some(reg_dir.join("cdn"));
    cfg.workers_root = Some(w_root.clone());
    cfg.ledger_dir = Some(root.join("l-lazy"));
    cfg.worker_threads = 2;
    cfg.moe_routing = latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: 0 };
    cfg.worker_executable = Some(PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
    let mut sess = Session::start_shares_configured(&public, cfg.clone()).unwrap();
    let __emb = sess.embed(&prompt).unwrap();
    let h = sess.forward(__emb, 0).unwrap();
    let lazy_logits = sess.lm_head(h.last().unwrap()).unwrap();
    let st = sess.finish().unwrap();
    let ss = st.secret_sharing.as_ref().unwrap();
    assert_eq!(ss.mac_failures, 0);
    assert_eq!(ss.verified.as_ref().unwrap().receipts_rejected, 0);

    // Verify worker 0 skipped downloading inactive routed experts and compacted active q4_g32 shards!
    let mut w0_raw = 0usize;
    let mut w0_p4 = 0usize;
    if let Ok(rd) = std::fs::read_dir(&w_root) {
        if let Some(first_w) = rd.flatten().find(|e| e.path().join("cache").is_dir()) {
            let cdir = first_w.path().join("cache");
            if let Ok(sr) = std::fs::read_dir(cdir.join("sha256")) {
                w0_raw = sr.flatten().count();
            }
            if let Ok(pr) = std::fs::read_dir(cdir.join("packed")) {
                w0_p4 = pr.flatten().count();
            }
        }
    }
    println!(
        "Lazy MoE home test: total_manifest_shards={total_shards} (routed={}) | worker0 on-disk: p4x32={w0_p4}, raw={w0_raw}",
        routed_shards.len()
    );
    assert!(
        w0_p4 + w0_raw < total_shards,
        "lazy worker must skip downloading inactive routed experts (got {}+{} vs total {})",
        w0_p4,
        w0_raw,
        total_shards
    );
    assert!(w0_p4 > 0, "compact .p4x32 files must be persisted");

    // 2. Adversarial check: malicious `"weights"` worker MUST be caught by lazy verifier Freivalds!
    let mut cfg_adv = cfg;
    cfg_adv.workers_root = Some(root.join("w-adv"));
    cfg_adv.ledger_dir = Some(root.join("l-adv"));
    cfg_adv.malicious_parties = vec![(1, "weights".into())];
    let mut sess_adv = Session::start_shares_configured(&public, cfg_adv).unwrap();
    let __emb = sess_adv.embed(&prompt).unwrap();
    let h_adv = sess_adv.forward(__emb, 0).unwrap();
    let adv_logits = sess_adv.lm_head(h_adv.last().unwrap()).unwrap();
    let st_adv = sess_adv.finish().unwrap();
    let ss_adv = st_adv.secret_sharing.as_ref().unwrap();
    assert!(ss_adv.mac_failures >= 1, "lazy verifier Freivalds must catch malicious weights worker");
    assert!(
        !ss_adv.verified.as_ref().unwrap().replacements.is_empty(),
        "malicious worker must be replaced cleanly"
    );
    let diff = lazy_logits
        .iter()
        .zip(&adv_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(diff < 1e-4, "recovered logits after replacement must match honest lazy run ({diff})");

    // 3. Expert-parallel MB slicing (`slices = 2`, `shares = 4, t = 2`): exact match to `slices = 1`
    //    on a 4-token batch (testing ragged per-token expert splits across slices!) + cheater catch.
    let prompt4 = vec![5u32, 19u32, 7u32, 11u32];
    let mut cfg_ref = latent0_client::SessionConfig::new(4);
    cfg_ref.threshold = Some(2);
    cfg_ref.verify_freivalds = true;
    cfg_ref.verified_workers = true;
    cfg_ref.fused_rounds = false;
    cfg_ref.shards = 1;
    cfg_ref.slices = 1;
    cfg_ref.model_id = Some(repo_id.into());
    cfg_ref.registry_dir = Some(reg_dir.clone());
    cfg_ref.cdn_dir = Some(reg_dir.join("cdn"));
    cfg_ref.workers_root = Some(root.join("w-ref4"));
    cfg_ref.ledger_dir = Some(root.join("l-ref4"));
    cfg_ref.worker_threads = 2;
    cfg_ref.moe_routing = latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: 0 };
    cfg_ref.worker_executable = Some(PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
    let mut sess_ref = Session::start_shares_configured(&public, cfg_ref.clone()).unwrap();
    let __emb = sess_ref.embed(&prompt4).unwrap();
    let h_ref = sess_ref.forward(__emb, 0).unwrap();
    let ref4_logits = sess_ref.lm_head(h_ref.last().unwrap()).unwrap();
    let _ = sess_ref.finish().unwrap();

    let mut cfg_s2 = cfg_ref.clone();
    cfg_s2.slices = 2;
    cfg_s2.workers_root = Some(root.join("w-slice2"));
    cfg_s2.ledger_dir = Some(root.join("l-slice2"));
    let mut sess_s2 = Session::start_shares_configured(&public, cfg_s2.clone()).unwrap();
    let __emb = sess_s2.embed(&prompt4).unwrap();
    let h_s2 = sess_s2.forward(__emb, 0).unwrap();
    let s2_logits = sess_s2.lm_head(h_s2.last().unwrap()).unwrap();
    let st_s2 = sess_s2.finish().unwrap();
    let ss_s2 = st_s2.secret_sharing.as_ref().unwrap();
    assert_eq!(ss_s2.mac_failures, 0, "honest slices=2 sparse MoE must have 0 MAC failures");
    assert_eq!(ss_s2.verified.as_ref().unwrap().receipts_rejected, 0, "honest slices=2 must have 0 rejected receipts");
    let diff_s2 = ref4_logits
        .iter()
        .zip(&s2_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(diff_s2 < 1e-4, "slices=2 sparse MoE logits must match slices=1 ({diff_s2})");

    // 4. Adversarial check on `slices = 2`: malicious weights worker MUST be caught & recovered!
    let mut cfg_s2_adv = cfg_s2;
    cfg_s2_adv.workers_root = Some(root.join("w-slice2-adv"));
    cfg_s2_adv.ledger_dir = Some(root.join("l-slice2-adv"));
    cfg_s2_adv.malicious_parties = vec![(1, "weights".into())];
    let mut sess_s2_adv = Session::start_shares_configured(&public, cfg_s2_adv).unwrap();
    let __emb = sess_s2_adv.embed(&prompt4).unwrap();
    let h_s2_adv = sess_s2_adv.forward(__emb, 0).unwrap();
    let s2_adv_logits = sess_s2_adv.lm_head(h_s2_adv.last().unwrap()).unwrap();
    let st_s2_adv = sess_s2_adv.finish().unwrap();
    let ss_s2_adv = st_s2_adv.secret_sharing.as_ref().unwrap();
    assert!(ss_s2_adv.mac_failures >= 1, "slices=2 sparse MoE must catch malicious worker");
    let diff_s2_adv = ref4_logits
        .iter()
        .zip(&s2_adv_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(diff_s2_adv < 1e-4, "recovered slices=2 logits must match honest run ({diff_s2_adv})");

    restore();
}

/// Prefill + `steps` greedy decode passes on a verified Shamir 2-of-3 session (3 parties);
/// returns the logits of every pass, the decode wall time and the stats.
fn decode_run(workers: &Path, ledger: &Path, mal: &[(usize, &str)], env: &[(&str, &str)], steps: usize) -> anyhow::Result<(Vec<Vec<f64>>, f64, RunStats)> {
    let reg = registry_dir();
    set("LATENT0_REGISTRY_DIR", Some(reg.to_str().unwrap()));
    set("LATENT0_VERIFIED", Some("1"));
    set("LATENT0_WORKERS_ROOT", Some(workers.to_str().unwrap()));
    set("LATENT0_LEDGER_DIR", Some(ledger.to_str().unwrap()));
    for (k, v) in env {
        set(k, Some(v));
    }
    let p = public();
    let ids = p.tokenize(PROMPT).unwrap();
    let mal: Vec<(usize, String)> = mal.iter().map(|(i, m)| (*i, m.to_string())).collect();
    let r = (|| {
        let mut s = Session::start_shares_full(p, 3, Some(2), false, true, Duration::ZERO, &mal, 0)?;
        let __emb = s.embed(&ids)?;
        let h = s.forward_fused(__emb, 0)?;
        let mut logits = vec![s.lm_head(h.last().unwrap())?];
        let t = std::time::Instant::now();
        for step in 0..steps {
            let last = logits.last().unwrap();
            let next = last.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let __emb = s.embed(&[next])?;
            let h = s.forward_fused(__emb, ids.len() + step)?;
            logits.push(s.lm_head(h.last().unwrap())?);
        }
        let decode_s = t.elapsed().as_secs_f64();
        Ok((logits, decode_s, s.finish()?))
    })();
    for (k, _) in env {
        set(k, None);
    }
    for k in ["LATENT0_VERIFIED", "LATENT0_WORKERS_ROOT", "LATENT0_LEDGER_DIR"] {
        set(k, None);
    }
    r
}

/// Precomputed seed-party replies: with Shamir 2-of-3 two parties get only PRF seeds, so their
/// replies are input-independent and are requested ahead of their rounds. With the two seed
/// workers far away (300 ms reply lag) and one near, the near one takes the full-share slot and
/// decode rounds wait for it only. Output is exactly the same; every reply is still receipt- and
/// Freivalds-checked, so a seed worker that starts cheating mid-session is caught and replaced.
#[test]
fn precomputed_seed_replies_are_exact_and_leave_one_worker_on_the_critical_path() {
    let _g = serial();
    let steps = 4;
    // the near worker is party 1: the full-share slot must follow the measured latency
    let lag = ("LATENT0_SS_TEST_LAG_MS", "0:300,2:300");
    let (w, l) = (tmp("pre-off-w"), tmp("pre-off-l"));
    let (base, base_s, _) = decode_run(&w, &l, &[], &[lag, ("LATENT0_SS_PRECOMPUTE", "0")], steps).unwrap();
    let (w, l) = (tmp("pre-on-w"), tmp("pre-on-l"));
    let (got, got_s, st) = decode_run(&w, &l, &[], &[lag, ("LATENT0_SS_PRECOMPUTE", "1")], steps).unwrap();
    assert_eq!(got, base, "precomputed seed replies must not change any logit");
    let ss = st.secret_sharing.as_ref().unwrap();
    let v = ss.verified.as_ref().unwrap();
    eprintln!(
        "precompute: decode {got_s:.1}s vs {base_s:.1}s without | precomputed rounds {} of {} | mispredicts {} | receipts {} rejected {}",
        ss.precomputed_rounds, ss.rounds, ss.precompute_mispredicts, v.receipts_verified, v.receipts_rejected
    );
    assert!(ss.precomputed_rounds >= 2 * 62, "most decode rounds precomputed ({})", ss.precomputed_rounds);
    assert_eq!(v.receipts_rejected, 0);
    assert_eq!(ss.mac_failures, 0);
    assert!(got_s < 0.6 * base_s, "seed workers must be off the critical path ({got_s:.1}s vs {base_s:.1}s)");
    // a second request in the same process starts with the learned round sequence: it must
    // still measure the parties first and put the near one on the critical path
    let (w, l) = (tmp("pre-on2-w"), tmp("pre-on2-l"));
    let (again, again_s, _) = decode_run(&w, &l, &[], &[lag, ("LATENT0_SS_PRECOMPUTE", "1")], steps).unwrap();
    assert_eq!(again, base);
    assert!(again_s < 0.6 * base_s, "second request: seed workers off the critical path ({again_s:.1}s vs {base_s:.1}s)");
    // a seed worker that cheats after prefetching started: caught by its own Freivalds check
    let (w, l) = (tmp("pre-bad-w"), tmp("pre-bad-l"));
    let (bad, bad_s, st) = decode_run(&w, &l, &[(0, "tamper-from-120")], &[lag, ("LATENT0_SS_PRECOMPUTE", "1")], steps).unwrap();
    assert_eq!(bad, base, "a cheating seed worker never changes the output");
    let ss = st.secret_sharing.as_ref().unwrap();
    let v = ss.verified.as_ref().unwrap();
    assert!(v.cheaters.iter().any(|c| c.0 == 0), "the cheating seed worker is identified and replaced: {:?}", v.cheaters);
    assert!(v.replacements.iter().any(|x| x.slot == 0), "{:?}", v.replacements);
    // automatic recovery: precompute pauses for the replacement, then resumes (it used to stay
    // off for the rest of the session, leaving every later round on the farthest worker:
    // 75.7 s decode, 59 of 310 rounds precomputed at 480b56c^)
    eprintln!(
        "after replacement: decode {bad_s:.1}s | precomputed rounds {} of {} | pauses {}",
        ss.precomputed_rounds, ss.rounds, ss.precompute_pauses
    );
    assert!(ss.precompute_pauses >= 1, "the replacement paused precompute");
    assert!(ss.precomputed_rounds >= 2 * 62, "precompute resumed after the replacement ({} rounds)", ss.precomputed_rounds);
    assert!(bad_s < 0.75 * base_s, "still off the critical path after recovery ({bad_s:.1}s vs {base_s:.1}s)");
}

/// Local layers: the trusted client runs the first K layers itself (public weights, plaintext it
/// already sees) and outsources the rest. Each local layer removes its 2 fused worker rounds.
/// Output stays within the usual tolerance of the plaintext model for K = 10 and for all 30.
#[test]
fn local_layers_cut_worker_rounds_and_stay_exact() {
    let _g = serial();
    let p = public();
    let files = latent0::model::cached_model_files(&p.model_id).expect("cached checkpoint");
    let cfg = &p.transformer.cfg;
    let nl = cfg.num_hidden_layers;
    let ll = std::sync::Arc::new(
        latent0_engine::full::LocalLayers::new(
            p,
            latent0::model::load_attention_projections_k(&files, cfg, nl).unwrap(),
            latent0::model::load_mlp_projections(&files, cfg, nl).unwrap(),
        )
        .unwrap(),
    );
    let bl = baseline();
    let err = |l: &[f64]| l.iter().zip(bl).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max);
    let ids = p.tokenize(PROMPT).unwrap();
    let mut rounds = Vec::new();
    for k in [0usize, 10, nl] {
        let (w, l) = (tmp(&format!("ll-w-{k}")), tmp(&format!("ll-l-{k}")));
        set("LATENT0_REGISTRY_DIR", Some(registry_dir().to_str().unwrap()));
        set("LATENT0_VERIFIED", Some("1"));
        set("LATENT0_WORKERS_ROOT", Some(w.to_str().unwrap()));
        set("LATENT0_LEDGER_DIR", Some(l.to_str().unwrap()));
        set("LATENT0_LOCAL_LAYERS", Some(&k.to_string()));
        let r = (|| -> anyhow::Result<(Vec<f64>, usize, usize)> {
            let mut s = Session::start_shares_full(p, 3, Some(1), false, true, Duration::ZERO, &[], 0)?;
            s.set_local_layers(ll.clone())?;
            let e = s.embed(&ids)?;
            let h = s.forward_fused(e, 0)?;
            let logits = s.lm_head(h.last().unwrap())?;
            let st = s.finish()?;
            Ok((logits, st.secret_sharing.as_ref().map_or(0, |x| x.rounds), st.local_layers))
        })();
        for k in ["LATENT0_VERIFIED", "LATENT0_WORKERS_ROOT", "LATENT0_LEDGER_DIR", "LATENT0_LOCAL_LAYERS"] {
            set(k, None);
        }
        let (logits, r_n, local) = r.unwrap();
        println!("local layers {k}: {local} local, {r_n} worker rounds, max |dlogit| vs plaintext {:e}", err(&logits));
        assert_eq!(local, k);
        assert!(err(&logits) < 2e-2, "k={k}: {:e}", err(&logits));
        rounds.push(r_n);
    }
    assert!(rounds[1] + 2 * 10 - 2 <= rounds[0], "10 local layers remove ~20 rounds: {rounds:?}");
    assert!(rounds[2] < rounds[1], "{rounds:?}");
}

/// Local-first: when the whole model is held on this device (INT8 self-draft engine), a request
/// runs entirely here: no workers, nothing sent. Its greedy output agrees with the plaintext
/// reference on the leading tokens (INT8 per-row weights may diverge later in long outputs).
#[test]
fn local_first_runs_the_whole_model_on_the_device() {
    let _g = serial();
    set("LATENT0_REGISTRY_DIR", Some(registry_dir().to_str().unwrap()));
    set("LATENT0_LOCAL_FIRST", Some("1"));
    let opts = latent0_engine::spec::DraftOptions { mode: latent0_engine::spec::DraftMode::Auto, k: None };
    let public = latent0_engine::daemon::prepare_client_with(latent0::model::DEFAULT_MODEL_ID, Some(&opts)).unwrap();
    assert!(latent0_engine::daemon::local_first_available(&public.model_id), "the small default model runs locally");
    let mut streamed = String::new();
    let t = std::time::Instant::now();
    let r = latent0_engine::daemon::run_local(&public, PROMPT, 24, &mut |s| {
        streamed.push_str(s);
        Ok(())
    })
    .unwrap();
    let wall = t.elapsed().as_secs_f64();
    let text = r["generated"].as_str().unwrap();
    assert_eq!(streamed, text, "streamed text equals the final text");
    assert!(r["local"].as_bool().unwrap());
    let (reference, _, _) = latent0_engine::daemon::reference_generate(public_ref(), PROMPT, 24, None).unwrap();
    let lead = |s: &str| s.split_whitespace().take(4).collect::<Vec<_>>().join(" ");
    println!("local-first: {:.2}s, {} tok/s decode | local: {text:?} | reference: {reference:?}", wall, r["stats"]["decode_tok_s"]);
    assert_eq!(lead(text), lead(&reference), "leading words match the plaintext reference");
    // default (unset): the network path is used
    set("LATENT0_LOCAL_FIRST", None);
    assert!(!latent0_engine::daemon::local_first_available(&public.model_id));
}

fn public_ref() -> &'static latent0::model::PublicModel {
    public()
}
