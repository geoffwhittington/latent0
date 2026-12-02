//! Phase 6: what does each worker actually receive, and what do malicious workers achieve?
//!
//! Every test spawns real worker processes (the built `latent0-ckks` binary) and
//! records the exact bytes the coordinator sends to each one (its full IPC input).
//! NOTE: byte searches can only show that specific plaintext artefacts are ABSENT;
//! they are not a proof of confidentiality — that rests on CKKS/RLWE security.

use latent0_engine::dist::{self, Coordinator, MatrixId, PartitionedInput};
use latent0_engine::engine::Client;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

fn init() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| unsafe { std::env::set_var("LATENT0_CKKS_EXE", env!("CARGO_BIN_EXE_latent0-ckks")) });
}

fn public() -> &'static latent0::model::PublicModel {
    static M: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    M.get_or_init(|| latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap())
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("l0dist-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn vectors(text: &str) -> (Vec<u32>, Vec<Vec<f64>>) {
    let p = public();
    let ids = p.tokenize(text).unwrap();
    let e = p.embed_ids(&ids).unwrap().to_vec2::<f32>().unwrap();
    let xs = e
        .into_iter()
        .map(|r| {
            let rms = (r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / r.len() as f64 + 1e-5).sqrt();
            r.into_iter().map(|v| v as f64 / rms).collect()
        })
        .collect();
    (ids, xs)
}

struct Fixture {
    client: Client,
    seed: [u8; 32],
    w: Vec<f32>,
    rows: usize,
    cols: usize,
    budget: usize,
    keys: Vec<(i64, Vec<u8>)>,
}

fn fixture(p: usize) -> Fixture {
    init();
    let mut seed = [0u8; 32];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut seed);
    let mut client = Client::new(seed);
    let (w, rows, cols) = dist::matrix(public(), &MatrixId::q_proj0()).unwrap();
    let mut el = std::collections::BTreeSet::new();
    for r in dist::partition_ranges(cols, p) {
        el.extend(dist::galois_for(rows, r));
    }
    let keys = client.rotation_keys(&el.into_iter().collect::<Vec<_>>()).unwrap();
    let budget = dist::log_budget(&w);
    Fixture { client, seed, w, rows, cols, budget, keys }
}

fn coordinator(name: &str, workers: usize, f: &Fixture, malicious: &[(&str, &str)], timeout: Duration, transcript: Option<PathBuf>) -> Coordinator {
    let sock = tmp(name).join("c.sock");
    let c = Coordinator::start(&sock, Duration::ZERO, timeout, transcript).unwrap();
    c.add_keys(&f.keys);
    let m: HashMap<String, String> = malicious.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    c.spawn_local(workers, 2, &m, 3000).unwrap();
    c.wait_for_workers(workers, Duration::from_secs(120)).unwrap();
    c
}

fn plain(f: &Fixture, x: &[f64]) -> Vec<f64> {
    (0..f.rows).map(|r| (0..f.cols).map(|c| f.w[r * f.cols + c] as f64 * x[c]).sum()).collect()
}

fn max_err(a: &[Vec<f64>], f: &Fixture, xs: &[Vec<f64>]) -> f64 {
    a.iter().zip(xs).flat_map(|(y, x)| y.iter().zip(plain(f, x)).map(|(p, q)| (p - q).abs()).collect::<Vec<_>>()).fold(0.0, f64::max)
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    needle.len() > 0 && hay.windows(needle.len()).any(|w| w == needle)
}

/// Minimum success criterion: 3 isolated workers, independently encrypted partitions,
/// homomorphic reduction, correct result, and per-worker transcripts that hold only
/// that worker's own partition.
#[test]
fn three_workers_isolated_and_correct() {
    let mut f = fixture(3);
    let text = "A customer has a balance of 85000 euros.";
    let (ids, xs) = vectors(text);
    let td = tmp("transcripts");
    let c = coordinator("three", 3, &f, &[], Duration::from_secs(600), Some(td.clone()));
    let pin = dist::encrypt_partitioned(&mut f.client, &xs, 3).unwrap();
    let (out, rep) = dist::distributed_matvec(&c, &MatrixId::q_proj0(), f.rows, f.budget, &pin, false).unwrap();
    let ys = dist::decrypt_batch(&mut f.client, &out, f.rows).unwrap();
    let err = max_err(&ys, &f, &xs);
    assert!(err < 1e-4, "error {err}");
    let stats = c.stats();
    let pids = c.worker_pids();
    // workers never got the key path in their environment
    for (w, pid) in &pids {
        if let Ok(env) = std::fs::read(format!("/proc/{pid}/environ")) {
            assert!(!contains(&env, b"LATENT0_CKKS_KEY"), "{w} environment holds a key path");
            assert!(!contains(&env, b"ckks-secret"), "{w} environment mentions the secret");
        }
    }
    c.shutdown().unwrap();
    assert_eq!(rep.partitions, 3);
    for (w, s) in &stats {
        for parts in s.partitions_received.values() {
            assert!(parts.len() < 3, "{w} received all partitions");
        }
    }
    // transcript inspection
    let mut all = Vec::new();
    for i in 1..=3 {
        let t = std::fs::read(td.join(format!("worker-{i}.bin"))).unwrap();
        assert!(!contains(&t, text.as_bytes()), "prompt string");
        assert!(!contains(&t, b"85000"), "sensitive number");
        let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(!contains(&t, &id_bytes), "token ids");
        assert!(!contains(&t, &f.seed), "secret seed");
        for x in &xs {
            for k in (0..576).step_by(37) {
                assert!(!contains(&t, &x[k].to_le_bytes()), "plaintext f64 activation");
                let f4: Vec<u8> = x[k..k + 4].iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
                assert!(!contains(&t, &f4), "plaintext f32 activations");
            }
        }
        // own partition present, others absent
        for (pidx, part) in pin.parts.iter().enumerate() {
            let window = &part[0][0].1[1000..1064];
            let has = contains(&t, window);
            let mine = stats[&format!("worker-{i}")].partitions_received.values().any(|s| s.contains(&pidx));
            assert_eq!(has, mine, "worker-{i} partition {pidx}: present={has} assigned={mine}");
        }
        all.extend(t);
    }
    // all workers colluding: together they hold every partition ciphertext + public keys,
    // but no secret-key material and no plaintext
    assert!(!contains(&all, &f.seed));
    assert!(!contains(&all, text.as_bytes()));
}

#[test]
fn fresh_randomness_and_distinct_prompts() {
    let mut f = fixture(2);
    let (_, xa) = vectors("The capital of Finland is");
    let (_, xb) = vectors("Explain why the sky appears blue.");
    let p1 = dist::encrypt_partitioned(&mut f.client, &xa, 2).unwrap();
    let p2 = dist::encrypt_partitioned(&mut f.client, &xa, 2).unwrap();
    assert_ne!(p1.parts[0][0][0].1, p2.parts[0][0][0].1, "same plaintext encrypted twice must differ");
    assert_ne!(p1.request_id, p2.request_id);
    let c = coordinator("fresh", 2, &f, &[], Duration::from_secs(600), None);
    for xs in [&xa, &xb] {
        let pin = dist::encrypt_partitioned(&mut f.client, xs, 2).unwrap();
        let (out, _) = dist::distributed_matvec(&c, &MatrixId::q_proj0(), f.rows, f.budget, &pin, false).unwrap();
        let ys = dist::decrypt_batch(&mut f.client, &out, f.rows).unwrap();
        assert!(max_err(&ys, &f, xs) < 1e-4);
    }
    c.shutdown().unwrap();
}

/// Malicious workers. Records which attacks the coordinator detects.
#[test]
fn malicious_workers() {
    let mut f = fixture(3);
    let (_, xs) = vectors("The capital of Finland is");
    let x1 = vec![xs.last().unwrap().clone()];
    let x2 = vec![xs[1].clone()];
    let run_on = |f: &mut Fixture, c: &Coordinator, redundant: bool, x: &Vec<Vec<f64>>| -> anyhow::Result<f64> {
        let pin: PartitionedInput = dist::encrypt_partitioned(&mut f.client, x, 3)?;
        let (out, _) = dist::distributed_matvec(c, &MatrixId::q_proj0(), f.rows, f.budget, &pin, redundant)?;
        let ys = dist::decrypt_batch(&mut f.client, &out, f.rows)?;
        Ok(max_err(&ys, f, x))
    };
    let run = |f: &mut Fixture, c: &Coordinator, redundant: bool| run_on(f, c, redundant, &x1);

    // (a) dropped job -> timeout -> reassigned to another worker -> correct
    let c = coordinator("drop", 4, &f, &[("worker-1", "drop")], Duration::from_secs(15), None);
    let e = run(&mut f, &c, false).unwrap();
    assert!(e < 1e-4, "after reassignment: {e}");
    assert!(c.incidents().iter().any(|i| i.kind == "timeout" && i.detected), "{:?}", c.incidents());
    c.shutdown().unwrap();

    // (b) naive replay of an old result -> job id / digest mismatch -> detected, reassigned
    let c = coordinator("replay", 4, &f, &[("worker-1", "replay")], Duration::from_secs(120), None);
    assert!(run(&mut f, &c, false).unwrap() < 1e-4); // first job: nothing to replay yet
    let e = run(&mut f, &c, false).unwrap();
    assert!(e < 1e-4, "replay must be rejected: {e}");
    assert!(c.incidents().iter().any(|i| i.kind == "replay-or-mislabel"));
    c.shutdown().unwrap();

    // (c) wrong result (valid ciphertext of 2x the value): undetected without redundancy ...
    let c = coordinator("wrong", 4, &f, &[("worker-1", "wrong")], Duration::from_secs(120), None);
    let e = run(&mut f, &c, false).unwrap();
    assert!(e > 1e-2, "a wrong partial result goes unnoticed without redundancy (err {e})");
    // ... detected with redundant execution (deterministic evaluation => byte-identical results)
    let r = run(&mut f, &c, true);
    assert!(r.is_err(), "redundancy must detect the mismatch");
    assert!(c.incidents().iter().any(|i| i.kind == "result-mismatch"));
    c.shutdown().unwrap();

    // (d) replay with the CURRENT job id/digest relabelled: undetected without redundancy
    let c = coordinator("relabel", 4, &f, &[("worker-1", "replay-relabel")], Duration::from_secs(120), None);
    let _ = run(&mut f, &c, false).unwrap();
    // a DIFFERENT input: the stale (relabelled) partial is now wrong
    let e = run_on(&mut f, &c, false, &x2).unwrap();
    assert!(e > 1e-2, "relabelled replay undetected without redundancy (err {e})");
    assert!(run(&mut f, &c, true).is_err(), "redundancy detects relabelled replay");
    c.shutdown().unwrap();
}

#[test]
fn missing_partition_rejected() {
    init();
    let d = tmp("missing");
    let bin = env!("CARGO_BIN_EXE_latent0-ckks");
    let key = d.join("seed");
    let st = std::process::Command::new(bin)
        .args(["encrypt", "Hello world", "--workers", "3", "--output"])
        .arg(d.join("in.latent0"))
        .env("LATENT0_CKKS_KEY", &key)
        .current_dir(&d)
        .output()
        .unwrap();
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    let (m, mut parts, keys) = dist::read_payload(&d.join("in.latent0"), dist::MAGIC_PIN).unwrap();
    parts.pop();
    dist::write_payload(&d.join("bad.latent0"), dist::MAGIC_PIN, &m, &parts, &keys).unwrap();
    let out = std::process::Command::new(bin).arg("process").arg(d.join("bad.latent0")).arg(d.join("out.latent0")).current_dir(&d).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing partitions"));
}

#[test]
fn mpc_shares_reconstruct_projection() {
    init();
    for n in [2, 3] {
        let r = latent0_engine::mpc::run_demo("The capital of Finland is", n).unwrap();
        assert!(r.linear_max_abs_err < 1e-3, "{}", r.linear_max_abs_err);
        assert!(r.product_max_abs_err < 1e-2, "{}", r.product_max_abs_err);
        assert!(r.share_input_correlation.abs() < 0.2);
        for m in &r.share_uniformity_mean {
            assert!((m - 0.5).abs() < 0.06, "share mean {m}");
        }
    }
}

#[test]
fn mpc_field_arithmetic() {
    use latent0_engine::mpc::*;
    let mut rng = rand::rng();
    let x: Vec<u64> = (0..100).map(|i| encode(i as f64 - 50.25, FRAC)).collect();
    let s = share(&mut rng, &x, 3);
    assert_eq!(reconstruct(&s), x);
    assert_eq!(decode(encode(-3.5, FRAC), FRAC), -3.5);
    assert_eq!(mul(P - 1, P - 1), 1);
    assert_eq!(add(P - 1, 1), 0);
}
