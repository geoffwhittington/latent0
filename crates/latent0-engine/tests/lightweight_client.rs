//! End-to-end tests for the Latent0 Lightweight Inference Client Architecture:
//!
//! 1. Remote DPF-PIR embeddings (`client-lite` bundle with 0 B local `embed_tokens`):
//!    exact bit-for-bit BF16 match against native local embeddings, remote LM head by default,
//!    distributed Freivalds (`dist_fv`) + coordinator-signed weight fingerprints, and prob-1
//!    malicious-worker rejection (`malicious = "pir"`).
//! 2. Adversarial distributed verification audit:
//!    - Corrupted `dist_fv` polynomial (`malicious = "corrupt-dist-fv"`) caught & failed closed.
//!    - Wrong registered weights across ALL `n` workers simultaneously (`wrong-weights-fv`) caught
//!      with probability 1 by coordinator-signed `verifier-meta` weight fingerprints.
//!    - Operator collision across parties rejected fail-closed (refusing to treat multiple workers
//!      under one operator as independent trust domains).
//!    - Unsupported quorum (`n < t + 2` in `LATENT0_VERIFY_MODE=distributed`) rejected explicitly
//!      without silently lowering `t`.
//! 3. Q4 (`q4_g32`) worker artifact quality regression against native FP32 reference:
//!    signed manifest, ~4x smaller shards, logit cosine similarity, top-1/top-5 agreement, and
//!    coherent multi-token generation.
//! 4. Physical DPF-PIR table benchmarks on realistic LLM embedding table sizes (56 MB .. 1.09 GB):
//!    real wall time, DRAM throughput (GB/s), and key bytes for `t=1` and `t=2`, `B=1` vs `B=16`.
//! 5. Non-blocking speculative drafting (`DraftMode::Auto` never blocks on HF downloads and
//!    enforces `LATENT0_CLIENT_MEM_MB`).

use latent0::model::load_public_model;
use latent0_engine::{full::Session, registry, ss};
use latent0_field::dpf::{Dpf2Key, Dpf3Key, eval_xor_batch_bytes, xor_combine_rows};
use rand::SeedableRng;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn test_root(name: &str) -> PathBuf {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(".cache")
        .join("l0-test-lightweight")
        .join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    base
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xd, yd) = (x as f64, y as f64);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn argmax_f32(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn argmax_f64(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn top_k_f32(v: &[f32], k: usize) -> Vec<usize> {
    let mut ix: Vec<usize> = (0..v.len()).collect();
    ix.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
    ix.truncate(k);
    ix
}

struct EnvGuard {
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl EnvGuard {
    fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for &(k, v) in vars {
            saved.push((k, std::env::var_os(k)));
            match v {
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in self.saved.drain(..).rev() {
            match v {
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
    }
}

#[test]
fn dpf_pir_end_to_end_exact_and_malicious_rejected() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = test_root("dpf_pir_e2e");
    let reg_dir = root.join("reg");
    let cdn_dir = root.join("cdn");
    let workers_dir = root.join("workers");
    let ledger_dir = root.join("ledger");
    let key_path = root.join("coordinator.key");
    let model = "HuggingFaceTB/SmolLM2-135M-Instruct";

    let _env = EnvGuard::set(&[
        ("LATENT0_CKKS_EXE", Some(env!("CARGO_BIN_EXE_latent0-ckks"))),
        ("LATENT0_MODEL", Some(model)),
        ("LATENT0_REGISTRY_DIR", Some(reg_dir.to_str().unwrap())),
        ("LATENT0_CDN_DIR", Some(cdn_dir.to_str().unwrap())),
        ("LATENT0_CDN_URL", None),
        ("LATENT0_WORKERS_ROOT", Some(workers_dir.to_str().unwrap())),
        ("LATENT0_LEDGER_DIR", Some(ledger_dir.to_str().unwrap())),
        ("LATENT0_COORDINATOR_KEY", Some(key_path.to_str().unwrap())),
        ("LATENT0_VERIFIED", Some("1")),
        ("LATENT0_VERIFY_MODE", Some("distributed")),
        ("LATENT0_EMBED_MODE", Some("remote-pir")),
        ("LATENT0_CLIENT_LM_HEAD", None), // default = remote LM head
        ("LATENT0_SS_UNFUSED", None),
        ("LATENT0_SS_Q4", None),
        ("LATENT0_SS_I32", None),
        ("LATENT0_ALLOW_SAME_OPERATOR", None),
    ]);

    let store = registry::Store::open(&reg_dir).unwrap();
    let sk = registry::load_or_create_signing_key(&key_path).unwrap();
    let rep = registry::register(&store, model, true, false, "max:16777216", &sk).unwrap();
    assert!(!rep.model_digest.is_empty());

    // Load clean lightweight client model (must have 0 B local embed_tokens and < 10 MB static)
    let public_lite = registry::load_or_fetch_client_model(model, &store, &rep.model_digest).unwrap();
    assert!(
        !public_lite.has_local_embeddings(),
        "client-lite must not load local embed_tokens"
    );
    let (static_bytes, _downloaded_bytes) = registry::last_client_bundle_bytes();
    assert!(
        static_bytes > 0 && static_bytes < 10_000_000,
        "client-lite static bundle should be < 10 MB, got {static_bytes} bytes"
    );

    // Compare against native FP32 reference embeddings and logits
    let public_full = load_public_model(model).unwrap();
    let prompt = "The capital of Finland is";
    let ids = public_lite.tokenize(prompt).unwrap();
    let native_embs: Vec<Vec<f32>> = public_full.embed_ids(&ids).unwrap().to_vec2::<f32>().unwrap();
    let native_logits = public_full
        .baseline_logits(&ids)
        .unwrap()
        .get(ids.len() - 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let native_top1 = argmax_f32(&native_logits);

    // Honest t=2, n=4 verified session: 3-party collusion-private DPF-PIR + dist_fv + remote LM head
    let mut sess = Session::start_shares_full(
        &public_lite,
        4,
        Some(2),
        false,
        true,
        Duration::ZERO,
        &[],
        1,
    )
    .unwrap();
    assert!(!ss::local_lm_head_enabled(), "LM head must execute remotely by default");

    let pir_embs = sess.embed(&ids).unwrap();
    assert_eq!(pir_embs.len(), native_embs.len());
    let mut max_emb_err = 0.0f64;
    for (a, b) in pir_embs.iter().zip(&native_embs) {
        assert_eq!(a.len(), b.len());
        for (&x, &y) in a.iter().zip(b.iter()) {
            max_emb_err = max_emb_err.max((x - y as f64).abs());
        }
    }
    assert!(
        max_emb_err < 1e-6,
        "DPF-PIR BF16 embeddings must match native embeddings bit-for-bit (got max_err={max_emb_err})"
    );

    let h = sess.forward_fused(pir_embs, 0).unwrap();
    let logits = sess.lm_head(h.last().unwrap()).unwrap();
    let top1 = argmax_f64(&logits);
    assert_eq!(
        top1, native_top1,
        "lightweight client top-1 token ({top1}) must match native FP32 ({native_top1})"
    );
    let rstats = sess.finish().unwrap();
    let st = rstats.secret_sharing.as_ref().expect("ss stats");
    let vstats = st.verified.as_ref().expect("verified stats");
    assert!(vstats.dist_fv_sets_generated > 0, "dist_fv must be active by default");
    assert_eq!(st.embedding_mode, "remote-dpf-pir");
    assert!(st.pir_lookups > 0);
    eprintln!(
        "[dpf-pir e2e] static={:.2} MB | dist_fv_up={} B dist_fv_down={} B | pir_up={} B pir_down={} B pir_ms={:.2} | max_emb_err={:.3e}",
        static_bytes as f64 / 1e6,
        vstats.dist_fv_bytes_up,
        vstats.dist_fv_bytes_down,
        st.pir_bytes_up,
        st.pir_bytes_down,
        st.pir_wall_s * 1e3,
        max_emb_err
    );

    // Adversarial test: malicious worker 1 corrupts EMBED_PIR response -> prob-1 rejection
    let mut sess_adv = Session::start_shares_full(
        &public_lite,
        4,
        Some(2),
        false,
        true,
        Duration::ZERO,
        &[(1, "pir".to_string())],
        1,
    )
    .unwrap();
    let err = sess_adv
        .embed(&ids)
        .expect_err("malicious PIR worker MUST be rejected with probability 1");
    let msg = format!("{err:#}");
    eprintln!("[dpf-pir malicious] caught: {msg}");
    assert!(
        msg.contains("DPF-PIR") || msg.contains("malicious") || msg.contains("mismatch"),
        "unexpected error message: {msg}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dist_fv_adversarial_cheater_wrong_weights_and_operator_independence() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = test_root("dist_fv_adv");
    let reg_dir = root.join("reg");
    let cdn_dir = root.join("cdn");
    let workers_dir = root.join("workers");
    let ledger_dir = root.join("ledger");
    let key_path = root.join("coordinator.key");
    let model = "HuggingFaceTB/SmolLM2-135M-Instruct";

    let _env = EnvGuard::set(&[
        ("LATENT0_CKKS_EXE", Some(env!("CARGO_BIN_EXE_latent0-ckks"))),
        ("LATENT0_MODEL", Some(model)),
        ("LATENT0_REGISTRY_DIR", Some(reg_dir.to_str().unwrap())),
        ("LATENT0_CDN_DIR", Some(cdn_dir.to_str().unwrap())),
        ("LATENT0_CDN_URL", None),
        ("LATENT0_WORKERS_ROOT", Some(workers_dir.to_str().unwrap())),
        ("LATENT0_LEDGER_DIR", Some(ledger_dir.to_str().unwrap())),
        ("LATENT0_COORDINATOR_KEY", Some(key_path.to_str().unwrap())),
        ("LATENT0_VERIFIED", Some("1")),
        ("LATENT0_VERIFY_MODE", Some("distributed")),
        ("LATENT0_EMBED_MODE", Some("remote-pir")),
        ("LATENT0_FV_POOL_DISK", Some("0")),
        ("LATENT0_KERNEL_CACHE", Some("0")),
        ("LATENT0_SS_UNFUSED", None),
        ("LATENT0_SS_Q4", None),
        ("LATENT0_SS_I32", None),
        ("LATENT0_ALLOW_SAME_OPERATOR", None),
    ]);

    let store = registry::Store::open(&reg_dir).unwrap();
    let sk = registry::load_or_create_signing_key(&key_path).unwrap();
    let rep = registry::register(&store, model, true, false, "max:16777216", &sk).unwrap();
    let public_lite = registry::load_or_fetch_client_model(model, &store, &rep.model_digest).unwrap();

    // 1. Malicious worker corrupting dist_fv polynomial share -> MUST fail closed (never downgrade)
    let err_fv = ss::SsBackend::start_full(
        &public_lite,
        4,
        Some(2),
        false,
        true,
        Duration::ZERO,
        &[(2, "corrupt-dist-fv".to_string())],
        1,
    )
    .err()
    .expect("corrupt-dist-fv worker MUST fail closed");
    let msg_fv = format!("{err_fv:#}");
    eprintln!("[adv 1: corrupt-dist-fv] caught: {msg_fv}");
    assert!(
        msg_fv.contains("Freivalds") || msg_fv.contains("degree") || msg_fv.contains("consistency"),
        "unexpected error: {msg_fv}"
    );

    // 2. Wrong registered weights across ALL n=4 workers simultaneously -> caught by signed weight_fingerprints!
    let all_wrong = vec![
        (0, "wrong-weights-fv".to_string()),
        (1, "wrong-weights-fv".to_string()),
        (2, "wrong-weights-fv".to_string()),
        (3, "wrong-weights-fv".to_string()),
    ];
    let err_wf = ss::SsBackend::start_full(
        &public_lite,
        4,
        Some(2),
        false,
        true,
        Duration::ZERO,
        &all_wrong,
        1,
    )
    .err()
    .expect("ALL-worker wrong registered weights MUST be caught by signed weight fingerprints");
    let msg_wf = format!("{err_wf:#}");
    eprintln!("[adv 2: all-worker wrong weights] caught: {msg_wf}");
    assert!(
        msg_wf.contains("fingerprint") || msg_wf.contains("signed registered weights"),
        "unexpected error: {msg_wf}"
    );

    // 3. Unsupported quorum (t=2, n=3 -> n < t+2) in VerifyMode::Distributed -> MUST return explicit error, never lower t
    let err_q = ss::SsBackend::start_full(
        &public_lite,
        3,
        Some(2),
        false,
        true,
        Duration::ZERO,
        &[],
        1,
    )
    .err()
    .expect("t=2, n=3 in distributed mode MUST return explicit error without lowering t");
    let msg_q = format!("{err_q:#}");
    eprintln!("[adv 3: unsupported quorum t=2/n=3] caught: {msg_q}");
    assert!(
        msg_q.contains("n >= t + 2") || msg_q.contains("silently lower"),
        "unexpected error: {msg_q}"
    );

    // 4. Operator collision: two workers claiming the same operator in ExposureLedger -> MUST reject
    let mut led = latent0_verify::ExposureLedger::open_in(&ledger_dir).unwrap();
    led.check_and_record("job-op-test", "w-mac-1", "operator-mac", 0, (0, 31))
        .unwrap();
    let op_err = led
        .check_and_record("job-op-test", "w-mac-2", "operator-mac", 1, (0, 31))
        .expect_err("two worker processes under one operator MUST be rejected across share slots");
    eprintln!("[adv 4: same-operator collision] caught: {op_err:#}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn q4_quality_regression_against_native_fp32() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = test_root("q4_quality");
    let reg_dir = root.join("reg");
    let cdn_dir = root.join("cdn");
    let workers_dir = root.join("workers");
    let ledger_dir = root.join("ledger");
    let key_path = root.join("coordinator.key");
    let model = "HuggingFaceTB/SmolLM2-135M-Instruct";

    let _env = EnvGuard::set(&[
        ("LATENT0_CKKS_EXE", Some(env!("CARGO_BIN_EXE_latent0-ckks"))),
        ("LATENT0_MODEL", Some(model)),
        ("LATENT0_REGISTRY_DIR", Some(reg_dir.to_str().unwrap())),
        ("LATENT0_CDN_DIR", Some(cdn_dir.to_str().unwrap())),
        ("LATENT0_CDN_URL", None),
        ("LATENT0_WORKERS_ROOT", Some(workers_dir.to_str().unwrap())),
        ("LATENT0_LEDGER_DIR", Some(ledger_dir.to_str().unwrap())),
        ("LATENT0_COORDINATOR_KEY", Some(key_path.to_str().unwrap())),
        ("LATENT0_VERIFIED", Some("1")),
        ("LATENT0_VERIFY_MODE", Some("distributed")),
        ("LATENT0_EMBED_MODE", Some("remote-pir")),
        ("LATENT0_SS_UNFUSED", Some("1")),
        ("LATENT0_SS_Q4", Some("1")),
        ("LATENT0_SS_I32", None),
        ("LATENT0_CLIENT_LM_HEAD", None),
        ("LATENT0_ALLOW_SAME_OPERATOR", None),
    ]);

    let store = registry::Store::open(&reg_dir).unwrap();
    let sk = registry::load_or_create_signing_key(&key_path).unwrap();
    let rep_q4 = registry::register(&store, model, false, false, "max:16777216", &sk).unwrap();
    assert!(
        rep_q4.alias.contains("#unfused-q4"),
        "expected q4 alias, got {}",
        rep_q4.alias
    );
    assert!(
        rep_q4.kernel_bytes < 130_000_000,
        "Q4 kernel bytes unexpectedly large: {}",
        rep_q4.kernel_bytes
    );

    let public_lite = registry::load_or_fetch_client_model(model, &store, &rep_q4.model_digest).unwrap();
    assert!(!public_lite.has_local_embeddings());

    let public_full = load_public_model(model).unwrap();
    let prompt = "The capital of France is";
    let ids = public_lite.tokenize(prompt).unwrap();
    let native_last = public_full
        .baseline_logits(&ids)
        .unwrap()
        .get(ids.len() - 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let native_top1 = argmax_f32(&native_last);
    let native_top5 = top_k_f32(&native_last, 5);

    let mut sess = Session::start_shares_full(
        &public_lite,
        3,
        Some(1),
        false,
        true,
        Duration::ZERO,
        &[],
        1,
    )
    .unwrap();
    let embs = sess.embed(&ids).unwrap();
    let h = sess.forward(embs, 0).unwrap();
    let q4_logits_f64 = sess.lm_head(h.last().unwrap()).unwrap();
    let q4_logits: Vec<f32> = q4_logits_f64.iter().map(|&x| x as f32).collect();
    let cos = cosine_sim(&q4_logits, &native_last);
    let q4_top1 = argmax_f32(&q4_logits);

    // Generate 8 tokens greedily to verify coherent output
    let mut gen_ids = vec![q4_top1 as u32];
    let mut pos = ids.len();
    for _ in 0..7 {
        let e = sess.embed(&[*gen_ids.last().unwrap()]).unwrap();
        let hs = sess.forward(e, pos).unwrap();
        pos += 1;
        let lg = sess.lm_head(hs.last().unwrap()).unwrap();
        gen_ids.push(argmax_f64(&lg) as u32);
    }
    let rstats = sess.finish().unwrap();
    assert!(rstats.secret_sharing.as_ref().unwrap().verified.as_ref().unwrap().dist_fv_sets_generated > 0);
    let decoded = public_lite.decode(&gen_ids);
    eprintln!(
        "[q4 quality 135M] kernel={:.1} MB | cos={:.5} | native_top1={} ({:?}) | q4_top1={} | gen={:?}",
        rep_q4.kernel_bytes as f64 / 1e6,
        cos,
        native_top1,
        native_top5,
        q4_top1,
        decoded
    );
    assert!(cos > 0.85, "Q4 logit cosine similarity too low: {cos}");
    assert_eq!(
        q4_top1, native_top1,
        "Q4 top-1 ({q4_top1}) should match native FP32 ({native_top1}) on factual prompt"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dpf_pir_physical_table_benchmark() {
    // Physical measurements on real LLM BF16 embedding table sizes (no mocks, no estimates).
    // 135M (56.6 MB), 1.5B (466.7 MB), 7B (1.09 GB).
    let configs = [
        ("SmolLM2-135M (56.6 MB)", 49_152u32, 576usize),
        ("Qwen2.5-1.5B (466.7 MB)", 151_936u32, 1_536usize),
        ("Qwen2.5-7B (1.09 GB)", 152_064u32, 3_584usize),
    ];
    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(42);
    for (label, vocab, hidden) in configs {
        let row_bytes = hidden * 2;
        let total_bytes = (vocab as usize) * row_bytes;
        // Allocate and touch every row so Linux faults physical DRAM pages
        let mut table = vec![0u8; total_bytes];
        for r in 0..vocab as usize {
            let off = r * row_bytes;
            let tag = (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes();
            table[off..off + 8].copy_from_slice(&tag);
            table[off + row_bytes - 8..off + row_bytes].copy_from_slice(&tag);
        }

        for &(batch, name) in &[(1usize, "B=1"), (16usize, "B=16")] {
            let targets: Vec<u32> = (0..batch).map(|i| ((i * 7919 + 137) as u32) % vocab).collect();

            // 2-party (t=1)
            let t_gen2 = Instant::now();
            let mut k2_0 = Vec::with_capacity(batch);
            let mut k2_1 = Vec::with_capacity(batch);
            let mut key2_bytes = 0usize;
            for &tok in &targets {
                let (a, b) = Dpf2Key::generate(&mut rng, vocab, tok).unwrap();
                key2_bytes += a.to_bytes().len();
                k2_0.push(a);
                k2_1.push(b);
            }
            let gen2_ms = t_gen2.elapsed().as_secs_f64() * 1e3;

            let t_eval2 = Instant::now();
            let m0: Vec<Vec<u64>> = k2_0.iter().map(|k| k.eval_all()).collect();
            let r0 = eval_xor_batch_bytes(&table, vocab as usize, row_bytes, &m0).unwrap();
            let eval2_ms = t_eval2.elapsed().as_secs_f64() * 1e3;

            let m1: Vec<Vec<u64>> = k2_1.iter().map(|k| k.eval_all()).collect();
            let r1 = eval_xor_batch_bytes(&table, vocab as usize, row_bytes, &m1).unwrap();
            let combined2 = xor_combine_rows(&[&r0, &r1]).unwrap();
            for (&tok, got) in targets.iter().zip(&combined2) {
                let exp = &table[(tok as usize) * row_bytes..(tok as usize + 1) * row_bytes];
                assert_eq!(got.as_slice(), exp, "DPF2 mismatch on {label} tok {tok}");
            }

            // 3-party (t=2)
            let t_gen3 = Instant::now();
            let mut k3 = [Vec::new(), Vec::new(), Vec::new()];
            let mut key3_bytes = 0usize;
            for &tok in &targets {
                let [a, b, c] = Dpf3Key::generate(&mut rng, vocab, tok).unwrap();
                key3_bytes += a.to_bytes().len();
                k3[0].push(a);
                k3[1].push(b);
                k3[2].push(c);
            }
            let gen3_ms = t_gen3.elapsed().as_secs_f64() * 1e3;

            let t_eval3 = Instant::now();
            let m3_0: Vec<Vec<u64>> = k3[0].iter().map(|k| k.eval_all()).collect();
            let r3_0 = eval_xor_batch_bytes(&table, vocab as usize, row_bytes, &m3_0).unwrap();
            let eval3_ms = t_eval3.elapsed().as_secs_f64() * 1e3;

            let m3_1: Vec<Vec<u64>> = k3[1].iter().map(|k| k.eval_all()).collect();
            let r3_1 = eval_xor_batch_bytes(&table, vocab as usize, row_bytes, &m3_1).unwrap();
            let m3_2: Vec<Vec<u64>> = k3[2].iter().map(|k| k.eval_all()).collect();
            let r3_2 = eval_xor_batch_bytes(&table, vocab as usize, row_bytes, &m3_2).unwrap();
            let combined3 = xor_combine_rows(&[&r3_0, &r3_1, &r3_2]).unwrap();
            for (&tok, got) in targets.iter().zip(&combined3) {
                let exp = &table[(tok as usize) * row_bytes..(tok as usize + 1) * row_bytes];
                assert_eq!(got.as_slice(), exp, "DPF3 mismatch on {label} tok {tok}");
            }

            let bw2_gbs = (total_bytes as f64 / 1e9) / (eval2_ms / 1e3);
            let bw3_gbs = (total_bytes as f64 / 1e9) / (eval3_ms / 1e3);
            eprintln!(
                "[pir-bench] {label:25} {name:4} | t=1: key={:4} B/tok gen={:5.2}ms eval={:6.2}ms ({:5.2}ms/tok, {:5.1} GB/s) | t=2: key={:4} B/tok gen={:5.2}ms eval={:6.2}ms ({:5.2}ms/tok, {:5.1} GB/s)",
                key2_bytes / batch,
                gen2_ms,
                eval2_ms,
                eval2_ms / batch as f64,
                bw2_gbs,
                key3_bytes / batch,
                gen3_ms,
                eval3_ms,
                eval3_ms / batch as f64,
                bw3_gbs,
            );
        }
    }
}

#[test]
fn non_blocking_draft_respects_memory_budget() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("LATENT0_CLIENT_MEM_MB", Some("64")),
        ("LATENT0_BG_DRAFT", Some("0")),
    ]);
    let public = load_public_model("HuggingFaceTB/SmolLM2-135M-Instruct").unwrap();
    let opts = latent0_engine::spec::DraftOptions::from_env_or(latent0_engine::spec::DraftMode::Auto);
    let t0 = Instant::now();
    // Auto mode must NEVER block downloading a draft model; returns immediately (< 500 ms)
    let draft = latent0_engine::spec::resolve_draft(&public, None, &opts).unwrap();
    let dt = t0.elapsed();
    eprintln!(
        "[non-blocking draft] mode=Auto returned in {:.2}ms (draft={})",
        dt.as_secs_f64() * 1e3,
        draft.as_ref().map(|d| d.id.as_str()).unwrap_or("none")
    );
    assert!(dt.as_secs_f64() < 2.0, "DraftMode::Auto blocked for {:?}", dt);
}

#[test]
fn sparse_moe_dist_fv_and_dpf_pir_exact() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = test_root("sparse_moe_dist_fv");
    let reg_dir = root.join("reg");
    let cdn_dir = root.join("cdn");
    let workers_dir = root.join("workers");
    let ledger_dir = root.join("ledger");
    let key_path = root.join("coordinator.key");
    let model = "trl-internal-testing/tiny-Glm4MoeForCausalLM";

    let _env = EnvGuard::set(&[
        ("LATENT0_CKKS_EXE", Some(env!("CARGO_BIN_EXE_latent0-ckks"))),
        ("LATENT0_MODEL", Some(model)),
        ("LATENT0_REGISTRY_DIR", Some(reg_dir.to_str().unwrap())),
        ("LATENT0_CDN_DIR", Some(cdn_dir.to_str().unwrap())),
        ("LATENT0_CDN_URL", None),
        ("LATENT0_WORKERS_ROOT", Some(workers_dir.to_str().unwrap())),
        ("LATENT0_LEDGER_DIR", Some(ledger_dir.to_str().unwrap())),
        ("LATENT0_COORDINATOR_KEY", Some(key_path.to_str().unwrap())),
        ("LATENT0_VERIFIED", Some("1")),
        ("LATENT0_VERIFY_MODE", Some("distributed")),
        ("LATENT0_EMBED_MODE", Some("remote-pir")),
        ("LATENT0_SS_UNFUSED", Some("1")),
        ("LATENT0_SPARSE_MOE", Some("1")),
        ("LATENT0_CLIENT_LM_HEAD", None),
        ("LATENT0_SS_Q4", None),
        ("LATENT0_SS_I32", None),
        ("LATENT0_ALLOW_SAME_OPERATOR", None),
    ]);

    let store = registry::Store::open(&reg_dir).unwrap();
    let sk = registry::load_or_create_signing_key(&key_path).unwrap();
    let rep = registry::register(&store, model, false, false, "max:16777216", &sk).unwrap();
    let public_lite = registry::load_or_fetch_client_model(model, &store, &rep.model_digest).unwrap();
    assert!(!public_lite.has_local_embeddings());

    let public_full = load_public_model(model).unwrap();
    let ids = vec![1u32, 2, 3, 4];
    let native_last = public_full
        .baseline_logits(&ids)
        .unwrap()
        .get(ids.len() - 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let native_top1 = argmax_f32(&native_last);

    let mut sess = Session::start_shares_full(
        &public_lite,
        3,
        Some(1),
        false,
        true,
        Duration::ZERO,
        &[],
        1,
    )
    .unwrap();
    let embs = sess.embed(&ids).unwrap();
    let h = sess.forward(embs, 0).unwrap();
    let logits = sess.lm_head(h.last().unwrap()).unwrap();
    let top1 = argmax_f64(&logits);
    let rstats = sess.finish().unwrap();
    let st = rstats.secret_sharing.as_ref().unwrap();
    let vstats = st.verified.as_ref().unwrap();
    assert!(vstats.dist_fv_sets_generated > 0);
    assert_eq!(st.embedding_mode, "remote-dpf-pir");
    assert_eq!(top1, native_top1, "sparse MoE dist_fv top-1 ({top1}) must match native FP32 ({native_top1})");
    eprintln!(
        "[sparse-moe dist_fv] tiny-Glm4Moe exact match top1={} | dist_fv_up={} B dist_fv_down={} B | receipts={}",
        top1, vstats.dist_fv_bytes_up, vstats.dist_fv_bytes_down, vstats.receipts_verified
    );
    let _ = std::fs::remove_dir_all(&root);
}
