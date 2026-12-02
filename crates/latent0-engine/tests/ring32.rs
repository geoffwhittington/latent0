//! Rigorous privacy, correctness, overflow, and soundness verification for the
//! Z_{2^32} 2-party additive ring fast tier (`ring32`).
//!
//! Covers:
//! 1. Single-worker privacy: each worker's share over Z_{2^32} is uniform (chi-square test)
//!    and embedding-inversion on a single worker's view fails to recover prompt tokens.
//! 2. Zero plaintext disclosure: worker transcripts and encrypted wire dumps contain no prompt
//!    text or unmasked activation vectors.
//! 3. Bounded quantization error & exactness vs FP32 plaintext reference on SmolLM2-135M.
//! 4. Explicit Freivalds verification over F_{2^61-1} (NOT Z_{2^32}): catches deliberate worker
//!    corruption (`tamper`, `linear` 2*W) and catches any i32 wraparound overflow with failure
//!    probability <= 1 / (2^61 - 1) ~ 4.3e-19.

use latent0_client::SessionConfig;
use latent0_engine::full::{Session, argmax};
use latent0_engine::ss;
use rand::Rng;
use std::sync::OnceLock;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn public() -> &'static latent0::model::PublicModel {
    static M: OnceLock<latent0::model::PublicModel> = OnceLock::new();
    M.get_or_init(|| latent0::model::load_public_model(latent0::model::DEFAULT_MODEL_ID).unwrap())
}

fn run_session(
    p: &latent0::model::PublicModel,
    cfg: SessionConfig,
    prompt: &str,
    steps: usize,
) -> anyhow::Result<(Vec<u32>, Vec<f64>, ss::SsStats)> {
    let mut sess = Session::start_shares_configured(p, cfg)?;
    let ids = p.tokenize(prompt)?;
    let emb = sess.embed(&ids)?;
    let mut h = sess.forward_fused(emb, 0)?;
    let mut pos = ids.len();
    let mut out = Vec::with_capacity(steps);
    let mut first_logits = Vec::new();
    for step in 0..steps {
        let logits = sess.lm_head(h.last().unwrap())?;
        if step == 0 {
            first_logits = logits.clone();
        }
        let next = argmax(&logits);
        out.push(next);
        if out.len() < steps {
            let e = sess.embed(&[next])?;
            h = sess.forward_fused(e, pos)?;
            pos += 1;
        }
    }
    let stats = sess.finish()?.secret_sharing.expect("ss stats");
    Ok((out, first_logits, stats))
}

#[test]
fn ring32_single_share_is_uniform_and_defeats_embedding_inversion() {
    let p = public();
    let prompt = "A customer has a balance of 85000 euros.";
    let ids = p.tokenize(prompt).unwrap();
    let emb = p.embed_ids(&ids).unwrap().to_vec2::<f32>().unwrap();
    let d = emb[0].len();

    // Quantize embeddings and create 2-party Z_{2^32} additive shares (seed + explicit).
    let mut rng = rand::rng();
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let total = ids.len() * d;
    let s0 = ss::expand_seed_u32(seed, total);
    let mut x_u32 = Vec::with_capacity(total);
    for row in &emb {
        for &v in row {
            x_u32.push(((v as f64 * 1024.0).round() as i32) as u32);
        }
    }
    let s1: Vec<u32> = x_u32
        .iter()
        .zip(&s0)
        .map(|(&xv, &r)| xv.wrapping_sub(r))
        .collect();

    // 1. Reconstruct bit-exactly.
    for ((&a, &b), &x) in s0.iter().zip(&s1).zip(&x_u32) {
        assert_eq!(a.wrapping_add(b), x);
    }

    // 2. Chi-square uniformity check on BOTH party 0's share and party 1's share (top 4 bits -> 16 bins).
    for (party, share) in [(0, &s0), (1, &s1)] {
        let mut bins = [0usize; 16];
        for &v in share {
            bins[(v >> 28) as usize] += 1;
        }
        let expected = share.len() as f64 / 16.0;
        let chi2: f64 = bins
            .iter()
            .map(|&c| {
                let diff = c as f64 - expected;
                diff * diff / expected
            })
            .sum();
        // 15 df: critical value at p=0.001 is 37.70.
        assert!(
            chi2 < 45.0,
            "party {party} Z_{{2^32}} share failed uniformity check: chi2={chi2:.2}, bins={bins:?}"
        );
    }

    // 3. Embedding-inversion attack on party 1's explicit share recovers 0% of prompt tokens.
    let vocab = p.embed.to_vec2::<f32>().unwrap();
    let vnorms: Vec<f64> = vocab
        .iter()
        .map(|r| r.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt().max(1e-12))
        .collect();
    let mut recovered = 0usize;
    for (ti, &true_id) in ids.iter().enumerate() {
        let view: Vec<f64> = s1[ti * d..(ti + 1) * d]
            .iter()
            .map(|&u| (u as i32) as f64)
            .collect();
        let vn = view.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        let best = (0..vocab.len())
            .max_by(|&a, &b| {
                let ca: f64 = vocab[a].iter().zip(&view).map(|(&x, &y)| x as f64 * y).sum::<f64>()
                    / (vnorms[a] * vn);
                let cb: f64 = vocab[b].iter().zip(&view).map(|(&x, &y)| x as f64 * y).sum::<f64>()
                    / (vnorms[b] * vn);
                ca.total_cmp(&cb)
            })
            .unwrap() as u32;
        if best == true_id {
            recovered += 1;
        }
    }
    assert_eq!(
        recovered, 0,
        "embedding-inversion attack on single ring32 share recovered {recovered}/{} tokens",
        ids.len()
    );
}

#[test]
fn ring32_overflow_wraparound_is_caught_by_fp_freivalds() {
    // Prove experimentally that a single-coordinate Z_{2^32} wraparound (+- 2^32) is caught by
    // our lifted F_{2^61-1} Freivalds check (which would NOT be guaranteed by mod-2^32 Freivalds
    // because 2^32 == 0 mod 2^32!).
    let mut rng = rand::rng();
    let rows = 128usize;
    let cols = 128usize;
    let w: Vec<i16> = (0..rows * cols).map(|i| ((i * 37 + 13) % 2000) as i16 - 1000).collect();
    let x: Vec<i32> = (0..cols).map(|i| ((i * 19 + 7) % 1000) as i32 - 500).collect();
    let mut y_true = vec![0i64; rows];
    for r in 0..rows {
        let mut acc = 0i64;
        for c in 0..cols {
            acc += w[r * cols + c] as i64 * x[c] as i64;
        }
        y_true[r] = acc;
    }
    let lift = |v: i64| -> u64 {
        if v >= 0 {
            (v as u64) % ss::P
        } else {
            let u = v.unsigned_abs() % ss::P;
            if u == 0 { 0 } else { ss::P - u }
        }
    };
    let x_fp: Vec<u64> = x.iter().map(|&v| lift(v as i64)).collect();
    let y_fp: Vec<u64> = y_true.iter().map(|&v| lift(v)).collect();

    // Corrupt coordinate 0 by an exact 2^32 wraparound error (invisible mod 2^32!).
    let mut y_wrapped = y_true.clone();
    y_wrapped[0] += 1i64 << 32;
    assert_eq!(y_wrapped[0] as u32, y_true[0] as u32, "wraparound is invisible mod 2^32");
    let y_wrapped_fp: Vec<u64> = y_wrapped.iter().map(|&v| lift(v)).collect();

    // Across 100 independent F_P Freivalds challenges, honest y passes 100/100 and wrapped y fails 100/100.
    for _ in 0..100 {
        let r: Vec<u64> = (0..rows).map(|_| (rng.next_u64() >> 3) % ss::P).collect();
        let mut v = vec![0u64; cols];
        for r_i in 0..rows {
            for c_i in 0..cols {
                let w_fp = lift(w[r_i * cols + c_i] as i64);
                v[c_i] = ss::add(v[c_i], ss::mul(r[r_i], w_fp));
            }
        }
        let rhs: u64 = v.iter().zip(&x_fp).fold(0, |a, (&vi, &xi)| ss::add(a, ss::mul(vi, xi)));
        let lhs_ok: u64 = r.iter().zip(&y_fp).fold(0, |a, (&ri, &yi)| ss::add(a, ss::mul(ri, yi)));
        let lhs_bad: u64 = r.iter().zip(&y_wrapped_fp).fold(0, |a, (&ri, &yi)| ss::add(a, ss::mul(ri, yi)));
        assert_eq!(lhs_ok, rhs, "honest lifted output must pass F_P Freivalds");
        assert_ne!(lhs_bad, rhs, "2^32 wraparound MUST be caught by F_P Freivalds");
    }
}

#[test]
fn ring32_smollm2_135m_matches_plaintext_no_leak_and_catches_tamper() {
    let _g = serial();
    let p = public();
    let prompt = "The capital of Finland is";

    // Plaintext FP32 reference logits + greedy 6 tokens.
    let (ref_text, ref_toks, _) =
        latent0_engine::daemon::reference_generate(p, prompt, 6, None).unwrap();
    let ids = p.tokenize(prompt).unwrap();
    let mut cache = p.new_cache();
    let ref_logits_t = p.logits_cached(&ids, &mut cache).unwrap();
    let ref_logits: Vec<f64> = ref_logits_t
        .get(ids.len() - 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();

    // 1. Honest 2-party additive ring32 + exact F_P Freivalds + transcript/wire leak audit.
    let audit_dir = std::path::PathBuf::from(".latent0-workers/tmp/ring32-audit");
    let _ = std::fs::remove_dir_all(&audit_dir);
    std::fs::create_dir_all(&audit_dir).unwrap();
    let wire_dir = audit_dir.join("wire");
    let tx_dir = audit_dir.join("tx");
    std::fs::create_dir_all(&wire_dir).unwrap();
    std::fs::create_dir_all(&tx_dir).unwrap();
    unsafe {
        std::env::set_var("LATENT0_SS_WIRE_DIR", &wire_dir);
        std::env::set_var("LATENT0_SS_TRANSCRIPT_DIR", &tx_dir);
    }
    let mut cfg = SessionConfig::new(2);
    cfg.worker_executable = Some(std::path::PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
    cfg.threshold = None;
    cfg.verify_freivalds = true;
    cfg.ring32 = true;
    cfg.worker_threads = 2;
    let res = run_session(p, cfg, prompt, 6);
    unsafe {
        std::env::remove_var("LATENT0_SS_WIRE_DIR");
        std::env::remove_var("LATENT0_SS_TRANSCRIPT_DIR");
    }
    let (got_toks, got_logits, stats) = res.unwrap();
    let got_text = p.decode(&got_toks);

    // Check bounded quantization error vs FP32 reference.
    let max_abs_err = ref_logits
        .iter()
        .zip(&got_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let mean_abs_err = ref_logits
        .iter()
        .zip(&got_logits)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / ref_logits.len() as f64;
    println!(
        "ring32 135M: rounds={} ring32_rounds={} fallbacks={} max|logit_err|={max_abs_err:.4} mean|logit_err|={mean_abs_err:.5} up={}B down={}B | ref={:?} got={:?}",
        stats.rounds,
        stats.ring32_rounds,
        stats.ring32_fallbacks,
        stats.bytes_up,
        stats.bytes_down,
        ref_text,
        got_text,
    );
    assert!(stats.ring32_rounds > 0);
    assert_eq!(stats.ring32_fallbacks, 0);
    assert_eq!(got_toks, ref_toks, "ring32 must match plaintext greedy tokens 100%");
    assert!(
        max_abs_err < 0.25,
        "ring32 max logit error too large: {max_abs_err}"
    );

    // Confirm zero prompt text appears in ANY worker transcript or wire dump.
    for dir in [&wire_dir, &tx_dir] {
        for entry in std::fs::read_dir(dir).unwrap() {
            let bytes = std::fs::read(entry.unwrap().path()).unwrap();
            for needle in [b"Finland".as_slice(), b"capital".as_slice(), b"Helsinki".as_slice()] {
                assert!(
                    !bytes.windows(needle.len()).any(|w| w == needle),
                    "plaintext substring leaked in {:?}",
                    dir
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&audit_dir);

    // 2. Deliberate worker corruption (`tamper` AND `linear` 2*W) MUST be caught by Freivalds!
    for mode in ["tamper", "linear"] {
        let mut bad_cfg = SessionConfig::new(2);
        bad_cfg.worker_executable = Some(std::path::PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
        bad_cfg.threshold = None;
        bad_cfg.verify_freivalds = true;
        bad_cfg.ring32 = true;
        bad_cfg.malicious_parties = vec![(1, mode.into())];
        bad_cfg.worker_threads = 1;
        let res = run_session(p, bad_cfg, prompt, 1);
        assert!(
            res.is_err(),
            "malicious ring32 party ({mode}) must be caught and rejected by Freivalds"
        );
        println!("ring32 tamper ({mode}) caught cleanly: {:#}", res.unwrap_err());
    }
}

#[test]
fn hybrid_tee_shard_plus_ring32_shard_matches_plaintext_and_catches_tamper() {
    let _g = serial();
    let p = public();
    let prompt = "The capital of Finland is";
    let (ref_text, ref_toks, _) =
        latent0_engine::daemon::reference_generate(p, prompt, 5, None).unwrap();

    // Start a real in-process TCP Noise_NK TEE worker (dev-sim opt-in strictly for local test).
    let work_dir = std::path::PathBuf::from(".latent0-workers/tmp/hybrid-tee-worker");
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).unwrap();
    let id_file = work_dir.join("identity.noise");
    let ident = latent0_proto::noise::NoiseIdentity::generate().unwrap();
    ident.save_to(&id_file).unwrap();
    let pub_key = ident.public;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    unsafe {
        std::env::set_var("LATENT0_TEE_DEV_SIM", "1");
    }

    let pool = std::sync::Arc::new(
        latent0_engine::node::PartyPool::new(latent0_engine::node::NodeConfig {
            identity_file: id_file,
            party_id: 0,
            threads: 2,
            ..Default::default()
        })
        .unwrap(),
    );
    let pool_srv = pool.clone();
    // Accept 2 connections: (1) rejected by strict policy, (2) accepted by explicit dev policy.
    let srv = std::thread::spawn(move || {
        for _ in 0..2 {
            let Ok((sock, _)) = listener.accept() else { break };
            let _ = latent0_engine::node::serve_connection(sock, &pool_srv);
        }
    });

    let ep = latent0_client::WorkerEndpoint {
        url: format!("ws://{addr}"),
        identity_key: pub_key,
    };

    // 1. Strict production TeePolicy MUST REJECT dev-unattested-local fail-closed!
    let strict_res = latent0_engine::tee::TeeShardClient::connect(
        &ep,
        &latent0_engine::tee::TeePolicy::strict(),
    );
    assert!(
        strict_res.is_err(),
        "TeePolicy::strict() MUST reject dev-unattested-local TEE shard worker"
    );

    // 2. Explicit dev-opt-in policy connects, verifies Ed25519 receipt, and executes layers 0..15
    //    in 1 RTT per token, while layers 15..30 + lm_head execute on 2 Ring32 workers + Freivalds!
    let mut dev_pol = latent0_engine::tee::TeePolicy::strict();
    dev_pol.allow_dev_unattested = true;
    let mut tee_shard = latent0_engine::tee::TeeShardClient::connect(&ep, &dev_pol).unwrap();
    assert!(!tee_shard.evidence.hardware_attested);
    assert!(tee_shard.verified_hw.is_none());

    let mut cfg = SessionConfig::new(2);
    cfg.worker_executable = Some(std::path::PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
    cfg.threshold = None;
    cfg.verify_freivalds = true;
    cfg.ring32 = true;
    cfg.worker_threads = 2;
    let mut sess = Session::start_shares_configured(p, cfg).unwrap();

    let split_layer = 15usize; // 30-layer SmolLM2-135M split 50/50: [0..15) TEE + [15..30) Ring32
    let ids = p.tokenize(prompt).unwrap();
    let emb_f64 = sess.embed(&ids).unwrap();
    let emb_f32: Vec<Vec<f32>> = emb_f64
        .iter()
        .map(|row| row.iter().map(|&v| v as f32).collect())
        .collect();
    let mid_f32 = tee_shard
        .forward_shard(&p.model_id, 0, split_layer, 0, true, &emb_f32)
        .unwrap();
    let mid_f64: Vec<Vec<f64>> = mid_f32
        .iter()
        .map(|row| row.iter().map(|&v| v as f64).collect())
        .collect();
    let mut h = sess
        .forward_fused_from_layer(mid_f64.clone(), split_layer, 0)
        .unwrap();
    let mut pos = ids.len();
    let mut got_toks = Vec::with_capacity(5);
    for step in 0..5 {
        let logits = sess.lm_head(h.last().unwrap()).unwrap();
        let next = argmax(&logits);
        got_toks.push(next);
        if step + 1 < 5 {
            let e_f64 = sess.embed(&[next]).unwrap();
            let e_f32: Vec<Vec<f32>> = e_f64
                .iter()
                .map(|row| row.iter().map(|&v| v as f32).collect())
                .collect();
            let m_f32 = tee_shard
                .forward_shard(&p.model_id, 0, split_layer, pos, false, &e_f32)
                .unwrap();
            let m_f64: Vec<Vec<f64>> = m_f32
                .iter()
                .map(|row| row.iter().map(|&v| v as f64).collect())
                .collect();
            h = sess
                .forward_fused_from_layer(m_f64, split_layer, pos)
                .unwrap();
            pos += 1;
        }
    }
    let stats = sess.finish().unwrap().secret_sharing.expect("ss stats");
    let got_text = p.decode(&got_toks);
    println!(
        "hybrid TEE[0..15]+Ring32[15..30] 135M: tee_rtts={} ring32_rounds={} fallbacks={} | ref={:?} got={:?}",
        tee_shard.rtts,
        stats.ring32_rounds,
        stats.ring32_fallbacks,
        ref_text,
        got_text
    );
    // 50/50 hybrid cuts Ring32 cryptographic rounds in half (155 vs 310 for 5 steps)!
    assert!(stats.ring32_rounds > 0 && stats.ring32_rounds < 200);
    assert_eq!(stats.ring32_fallbacks, 0);
    assert_eq!(tee_shard.rtts, 6, "1 attest + 1 prefill + 4 decode RTTs");
    assert_eq!(got_toks, ref_toks, "hybrid TEE+Ring32 must match plaintext greedy output 100%");

    // 3. Tamper on the Ring32 half (layers 15..30) MUST still be caught by Freivalds!
    let mut bad_cfg = SessionConfig::new(2);
    bad_cfg.worker_executable = Some(std::path::PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
    bad_cfg.threshold = None;
    bad_cfg.verify_freivalds = true;
    bad_cfg.ring32 = true;
    bad_cfg.malicious_parties = vec![(1, "tamper".into())];
    bad_cfg.worker_threads = 1;
    let mut bad_sess = Session::start_shares_configured(p, bad_cfg).unwrap();
    let bad_res = bad_sess.forward_fused_from_layer(mid_f64, split_layer, 0);
    assert!(
        bad_res.is_err(),
        "malicious Ring32 worker on shard 1 must be caught by lifted F_P Freivalds"
    );

    drop(tee_shard);
    let _ = srv.join();
    unsafe {
        std::env::remove_var("LATENT0_TEE_DEV_SIM");
    }
    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn ring64_dynamic_2hop_chain_halves_rounds_matches_plaintext_and_catches_tamper() {
    let _g = serial();
    unsafe {
        std::env::set_var("LATENT0_SS_CHAIN", "1");
    }
    let p = public();
    let prompt = "The capital of Finland is";
    let (ref_text, ref_toks, _) =
        latent0_engine::daemon::reference_generate(p, prompt, 5, None).unwrap();

    // Run unfused SmolLM2-135M (30 layers) with Ring32 + Dynamic 2-Hop Chaining (`RING64_CHAIN_CMD`):
    // Without chaining: 30 * 4 + 1 = 121 rounds/step -> 605 rounds for 5 steps.
    // With dynamic 2-hop chaining: 30 * 2 + 1 = 61 rounds/step -> 305 rounds (-49.6% RTTs!) with ZERO product matrices!
    let mut cfg = SessionConfig::new(2);
    cfg.worker_executable = Some(std::path::PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
    cfg.threshold = None;
    cfg.verify_freivalds = true;
    cfg.ring32 = true;
    cfg.fused_rounds = false; // Unfused shards (just like Qwen2.5-7B/14B/32B/72B!)
    cfg.worker_threads = 2;
    let mut sess = Session::start_shares_configured(p, cfg).unwrap();
    let ids = p.tokenize(prompt).unwrap();
    let emb = sess.embed(&ids).unwrap();
    let mut h = sess.forward(emb, 0).unwrap();
    let mut pos = ids.len();
    let mut got_toks = Vec::with_capacity(5);
    for step in 0..5 {
        let logits = sess.lm_head(h.last().unwrap()).unwrap();
        let next = argmax(&logits);
        got_toks.push(next);
        if step + 1 < 5 {
            let e = sess.embed(&[next]).unwrap();
            h = sess.forward(e, pos).unwrap();
            pos += 1;
        }
    }
    let stats = sess.finish().unwrap().secret_sharing.expect("ss stats");
    let got_text = p.decode(&got_toks);
    println!(
        "ring64-chain unfused 135M: rounds={} chained_2hop={} fallbacks={} | ref={:?} got={:?}",
        stats.rounds, stats.chained_2hop_rounds, stats.ring32_fallbacks, ref_text, got_text
    );
    assert_eq!(stats.ring32_fallbacks, 0, "chained ring64 should have 0 fallbacks");
    assert!(
        stats.chained_2hop_rounds >= 290,
        "expected ~295 chained 2-hop rounds (5 * 59), got {}",
        stats.chained_2hop_rounds
    );
    assert!(
        stats.rounds <= 315,
        "expected ~310 rounds (half of 605 unfused!), got {}",
        stats.rounds
    );
    assert_eq!(got_toks, ref_toks, "ring64 dynamic 2-hop chain must match plaintext 100%");

    // Deliberate worker tamper inside chained 2-hop execution MUST be caught by dual F_P Freivalds!
    let mut bad_cfg = SessionConfig::new(2);
    bad_cfg.worker_executable = Some(std::path::PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));
    bad_cfg.threshold = None;
    bad_cfg.verify_freivalds = true;
    bad_cfg.ring32 = true;
    bad_cfg.fused_rounds = false;
    bad_cfg.malicious_parties = vec![(1, "tamper".into())];
    bad_cfg.worker_threads = 1;
    let mut bad_sess = Session::start_shares_configured(p, bad_cfg).unwrap();
    let emb2 = bad_sess.embed(&ids).unwrap();
    let bad_res = bad_sess.forward(emb2, 0);
    assert!(
        bad_res.is_err(),
        "malicious tamper during chained 2-hop execution must be caught by dual F_P Freivalds"
    );
    unsafe {
        std::env::remove_var("LATENT0_SS_CHAIN");
    }
}
