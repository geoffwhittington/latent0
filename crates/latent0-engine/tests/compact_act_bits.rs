//! Step 1 & Step 2 verification and empirical measurement suite:
//! 1. Compact activation bit-width sweep (`act_bits` in {28, 20, 16, 14, 12, 10}) on real
//!    `SmolLM2-135M-Instruct` (`q4_g32` and `i16`): measures exact wire-byte reduction,
//!    average compact bits, zero escalations, zero Freivalds failures, max |logit diff|
//!    vs `act_bits=28` & FP32, top-1/top-10 agreement, and 8-token greedy decode parity.
//! 2. Controlled tight-RAM MoE residency A/B benchmark on real disk-backed expert-aligned
//!    `q4_g32` shards: measures exact `cache_hit_rate`, `reloads`, `evictions`, and actual
//!    `weight_load_s` comparing pure LRU (`LATENT0_EVICT_POLICY=lru`) vs MoE TinyLFU +
//!    backbone pinning.

use latent0_engine::full::Session;
use latent0_engine::registry::{self, Store};
use latent0_worker::worker::{Job, SparseSelection, VWorker, VWorkerOptions, shards_for_sparse};
use rand::{RngExt, SeedableRng};
use std::path::PathBuf;
use std::sync::Mutex;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn tmp(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let p = std::env::temp_dir().join(format!(
        "l0-wire-moe-{tag}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn top_k_ids(v: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
    idx.truncate(k);
    idx
}

#[test]
fn compact_act_bits_accuracy_and_wire_sweep() {
    let _g = serial();
    let root = tmp("act-bits-sweep");
    let model_id = latent0::model::DEFAULT_MODEL_ID;
    let public = latent0::model::load_public_model(model_id).unwrap();
    let prompt_ids = public.tokenize("The capital of Finland is").unwrap();
    let fp32_logits_t = public.baseline_logits(&prompt_ids).unwrap();
    let fp32_last: Vec<f64> = fp32_logits_t
        .get(prompt_ids.len() - 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(|x| x as f64)
        .collect();
    let fp32_top1 = top_k_ids(&fp32_last, 1)[0];

    let old_q4 = std::env::var_os("LATENT0_SS_Q4");
    let restore = || unsafe {
        match &old_q4 {
            Some(v) => std::env::set_var("LATENT0_SS_Q4", v),
            None => std::env::remove_var("LATENT0_SS_Q4"),
        }
    };

    for (fmt_name, use_q4) in [("q4_g32", true), ("i16", false)] {
        unsafe {
            if use_q4 {
                std::env::set_var("LATENT0_SS_Q4", "1");
            } else {
                std::env::remove_var("LATENT0_SS_Q4");
            }
        }
        let reg_dir = root.join(format!("reg-{fmt_name}"));
        let store = Store::open(reg_dir.clone()).unwrap();
        let sk = registry::load_or_create_signing_key(&reg_dir.join("coordinator.key")).unwrap();
        registry::register(&store, model_id, false, false, "max:67108864", &sk).unwrap();

        let mut ref_logits: Vec<f64> = Vec::new();
        let mut ref_gen: Vec<u32> = Vec::new();
        let mut ref_bytes_down: u64 = 0;

        println!("\n=== Compact Activation Bit-Width Sweep ({fmt_name}, SmolLM2-135M, Shamir t=1/n=3 + Freivalds) ===");
        println!(
            "{:<8} {:>9} {:>12} {:>9} {:>5} {:>5} {:>12} {:>6} {:>7} {:>6} {:>9}",
            "act_bits", "avg_bits", "bytes_down", "save_%", "esc", "fvErr", "max|d|_vs28", "top1", "top10", "fp32", "gen8_eq"
        );

        let workers_root = root.join(format!("w-{fmt_name}"));
        let ledger_dir = root.join(format!("l-{fmt_name}"));
        for act_bits in [28i32, 22, 20, 18, 16, 14] {
            let mut cfg = latent0_client::SessionConfig::new(3);
            cfg.threshold = Some(1);
            cfg.verify_freivalds = true;
            cfg.verified_workers = true;
            cfg.fused_rounds = false;
            cfg.shards = 1;
            cfg.activation_bits = act_bits;
            cfg.model_id = Some(model_id.into());
            cfg.registry_dir = Some(reg_dir.clone());
            cfg.cdn_dir = Some(reg_dir.join("cdn"));
            cfg.workers_root = Some(workers_root.clone());
            cfg.ledger_dir = Some(ledger_dir.clone());
            cfg.worker_threads = 2;
            cfg.worker_executable = Some(PathBuf::from(env!("CARGO_BIN_EXE_latent0-ckks")));

            let mut sess = Session::start_shares_configured(&public, cfg).unwrap();
            let __emb = sess.embed(&prompt_ids).unwrap();
            let h = sess.forward(__emb, 0).unwrap();
            let logits = sess.lm_head(h.last().unwrap()).unwrap();
            let mut generated = Vec::new();
            let mut next = top_k_ids(&logits, 1)[0] as u32;
            generated.push(next);
            let mut pos = prompt_ids.len();
            for _ in 0..7 {
                let __emb = sess.embed(&[next]).unwrap();
                let h1 = sess.forward(__emb, pos).unwrap();
                let l1 = sess.lm_head(h1.last().unwrap()).unwrap();
                next = top_k_ids(&l1, 1)[0] as u32;
                generated.push(next);
                pos += 1;
            }
            let st = sess.finish().unwrap();
            let ss = st.secret_sharing.as_ref().unwrap();
            let v = ss.verified.as_ref().unwrap();
            assert_eq!(ss.mac_failures, 0, "Freivalds failure at act_bits={act_bits}");
            assert_eq!(v.receipts_rejected, 0, "receipt rejected at act_bits={act_bits}");
            assert_eq!(ss.escalations, 0, "compact reply escalation at act_bits={act_bits} (round_bits too tight!)");

            let avg_bits = if ss.compact_rounds > 0 {
                ss.compact_bits_sum as f64 / ss.compact_rounds as f64
            } else {
                61.0
            };
            if act_bits == 28 {
                ref_logits = logits.clone();
                ref_gen = generated.clone();
                ref_bytes_down = ss.bytes_down_wire;
            }
            let save_pct = (1.0 - ss.bytes_down_wire as f64 / ref_bytes_down.max(1) as f64) * 100.0;
            let max_diff = logits
                .iter()
                .zip(&ref_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let t1_ref = top_k_ids(&ref_logits, 1)[0];
            let t10_ref = top_k_ids(&ref_logits, 10);
            let t1_cur = top_k_ids(&logits, 1)[0];
            let t10_cur = top_k_ids(&logits, 10);
            let top10_ov = t10_cur.iter().filter(|id| t10_ref.contains(id)).count();
            let gen_eq = generated == ref_gen;

            println!(
                "{:<8} {:>9.2} {:>12} {:>8.1}% {:>5} {:>5} {:>12.3e} {:>6} {:>5}/10 {:>6} {:>9}",
                act_bits,
                avg_bits,
                ss.bytes_down_wire,
                save_pct,
                ss.escalations,
                ss.mac_failures,
                max_diff,
                t1_cur == t1_ref,
                top10_ov,
                t1_cur == fp32_top1,
                gen_eq
            );

            // Hard guarantees at >= 18 bits for both formats (16/14 printed for honest empirical curve)
            if act_bits >= 18 {
                assert_eq!(t1_cur, t1_ref, "{fmt_name} act_bits={act_bits} changed top-1 token");
                assert!(top10_ov >= 9, "{fmt_name} act_bits={act_bits} top10 overlap={top10_ov}/10");
                assert!(gen_eq, "{fmt_name} act_bits={act_bits} diverged in 8-token decode: {generated:?} vs {ref_gen:?}");
            }
        }
    }
    restore();
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn tight_ram_moe_lru_vs_tinylfu_residency_ab() {
    let _g = serial();
    let root = tmp("moe-residency-ab");
    let reg_dir = root.join("reg");
    let store = Store::open(reg_dir.clone()).unwrap();
    let sk = registry::load_or_create_signing_key(&reg_dir.join("coordinator.key")).unwrap();
    let pk_hex = registry::hex(sk.verifying_key().as_bytes());

    // Realistic multi-layer q4_g32 MoE model:
    // 4 MoE layers, hidden=512, 32 routed experts + 1 shared expert, expert_inter=256 (32-aligned).
    // Each routed expert shard ([gate 256x512, up 256x512, down 512x256] in q4_g32):
    //   row_bytes(512) = 4 + 16*2 + 256 = 292 B
    //   gate + up = 512 * 292 = 149.5 KB; down = 512 * (4 + 8*2 + 128) = 75.8 KB -> ~225 KB/expert!
    // Use max:300000 (~300 KB) so every routed expert gets its own 1-expert shard (~225 KB),
    // and each layer's backbone (qkv + o) + shared expert are separate shards.
    let nl = 4usize;
    let hidden = 512usize;
    let experts = 32usize;
    let ei = 256usize;
    let shared = 1usize;
    let inter = (experts + shared) * ei; // 33 * 256 = 8448
    let vocab = 512usize;

    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(42);
    let mut rand_q4 = |rows: usize, cols: usize| -> latent0_kernel::QMatrix {
        let w: Vec<f32> = (0..rows * cols).map(|_| rng.random_range(-0.5f32..0.5f32)).collect();
        latent0_kernel::QMatrix::new_q4_g32(&w, rows, cols).unwrap()
    };

    let arch = registry::Architecture {
        family: "glm4_moe".into(),
        hidden_size: hidden as u64,
        intermediate_size: inter as u64,
        num_layers: nl as u64,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 64,
        vocab_size: vocab as u64,
        rope_theta: "1000000".into(),
        rms_norm_eps: "1e-5".into(),
        mla_stage1: None,
        moe: Some(registry::MoeArch {
            experts: experts as u64,
            expert_inter: ei as u64,
            shared: shared as u64,
            dense_layers: 0,
        }),
    };

    let mut stream = |cb: &mut dyn FnMut(usize, usize, Vec<latent0_kernel::QMatrix>) -> anyhow::Result<()>| {
        for l in 0..nl {
            let qkv = rand_q4(hidden + 2 * (hidden / 2), hidden);
            let o = rand_q4(hidden, hidden);
            let gu = rand_q4(2 * inter, hidden);
            let down = rand_q4(hidden, inter);
            cb(l, 0, vec![qkv, o, gu, down])?;
        }
        let lm = rand_q4(vocab, hidden);
        cb(nl, 0, vec![lm])?;
        Ok(())
    };

    let report = registry::register_stream(
        &store,
        "synthetic/moe-32e-4l-q4",
        "rev0".into(),
        Vec::new(),
        arch,
        false,
        false,
        "max:300000",
        &sk,
        0.0,
        &mut stream,
    )
    .unwrap();
    let man_bytes = store.manifest_bytes(&report.model_digest).unwrap();
    let verified = store.load_verified(&report.model_digest).unwrap();

    // 1. Verify expert-aligned shard cutting & exact reassembly!
    let total_model_bytes = report.kernel_bytes;
    let sel_gu = SparseSelection::Rows(vec![
        [0, ei],
        [3 * ei, 4 * ei],
        [experts * ei, inter],
        [inter, inter + ei],
        [inter + 3 * ei, inter + 4 * ei],
        [inter + experts * ei, 2 * inter],
    ]);
    let sel_dn = SparseSelection::Cols(vec![
        [0, ei],
        [3 * ei, 4 * ei],
        [experts * ei, inter],
    ]);
    let gu_shards = shards_for_sparse(&verified, "layers.0.gu", &sel_gu);
    let dn_shards = shards_for_sparse(&verified, "layers.0.down", &sel_dn);
    assert_eq!(gu_shards.len(), 3, "2 routed experts + 1 shared expert must touch exactly 3 shards");
    assert_eq!(gu_shards, dn_shards, "co-located expert shards must match identically between gu and down!");

    // Verify `assemble` reconstructs column-split `.down` and row-split `.gu` with exact SHA-256 digest!
    let assembled = registry::assemble(
        &verified,
        &["layers.0.gu".into(), "layers.0.down".into()],
        |d| Ok(std::fs::read(store.cdn_shard_path(d)?)?),
    )
    .unwrap();
    assert_eq!(assembled["layers.0.down"].rows, hidden);
    assert_eq!(assembled["layers.0.down"].cols, inter);

    // 2. Build a realistic Zipf-skewed 40-token MoE sequence (top-4 of 32 routed experts + 1 shared expert):
    //    ~60% of selections hit hot experts [0..6], ~40% draw from long-tail experts [6..32].
    let mut seq: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut seq_rng = rand_chacha::ChaCha20Rng::seed_from_u64(1337);
    for _tok in 0..40 {
        let mut per_layer = Vec::new();
        for _l in 0..nl {
            let mut chosen: Vec<usize> = Vec::new();
            while chosen.len() < 4 {
                let e = if seq_rng.random_range(0u32..100) < 65 {
                    seq_rng.random_range(0..6)
                } else {
                    seq_rng.random_range(6..experts)
                };
                if !chosen.contains(&e) {
                    chosen.push(e);
                }
            }
            chosen.sort_unstable();
            per_layer.push(chosen);
        }
        seq.push(per_layer);
    }

    // Tight RAM budget: ~35% of total model bytes (holds all backbone + shared + ~8 hot experts/layer,
    // forcing real eviction & reload pressure on the remaining 24 cold experts/layer!).
    let tight_budget = (total_model_bytes as f64 * 0.35) as u64;
    let x_hidden = vec![12345u64; hidden];
    let x_down = vec![54321u64; 5 * ei];

    let old_policy = std::env::var_os("LATENT0_EVICT_POLICY");
    let run_policy = |policy: &str| -> (usize, usize, usize, usize, f64, f64) {
        unsafe {
            std::env::set_var("LATENT0_EVICT_POLICY", policy);
        }
        let mut w = VWorker::with_options(VWorkerOptions {
            dir: root.join(format!("worker-{policy}")),
            shared_cache_dir: None,
            coordinator_public_key: pk_hex.clone(),
            operator: Some("bench-op".into()),
            memory_budget_bytes: Some(tight_budget),
            cache_limit_bytes: Some(256 << 20),
            malicious: None,
        })
        .unwrap();
        let job = Job {
            job_id: format!("job-{policy}"),
            attempt_id: "a0".into(),
            model_digest: report.model_digest.clone(),
            slot: 0,
            piece: [0, nl + 1],
            cdn: store.cdn_url(),
            slice: None,
        };
        let _ = w.job(&serde_json::to_vec(&job).unwrap(), &man_bytes).unwrap();
        // Reset counters after initial preload? No, measure full steady-state delta across the 40 tokens!
        let pre_loads = w.rstats.loads;
        let pre_reloads = w.rstats.reloads;
        let pre_evictions = w.rstats.evictions;
        let pre_hits = w.rstats.resident_reuses;
        let pre_load_s = w.rstats.load_s;

        for tok_layers in &seq {
            for (l, exps) in tok_layers.iter().enumerate() {
                let _ = w.apply_op(l, 0, &x_hidden, 1).unwrap(); // qkv
                let _ = w.apply_op(l, 1, &x_hidden, 1).unwrap(); // o
                let mut gu_r = Vec::with_capacity(10);
                for &e in exps {
                    gu_r.push([e * ei, (e + 1) * ei]);
                }
                gu_r.push([experts * ei, inter]);
                for &e in exps {
                    gu_r.push([inter + e * ei, inter + (e + 1) * ei]);
                }
                gu_r.push([inter + experts * ei, 2 * inter]);
                let mut dn_c = Vec::with_capacity(5);
                for &e in exps {
                    dn_c.push([e * ei, (e + 1) * ei]);
                }
                dn_c.push([experts * ei, inter]);
                let _ = w.apply_op_sparse(l, 2, &x_hidden, 1, Some(&SparseSelection::Rows(gu_r))).unwrap();
                let _ = w.apply_op_sparse(l, 3, &x_down, 1, Some(&SparseSelection::Cols(dn_c))).unwrap();
            }
            let _ = w.apply_op(nl, 0, &x_hidden, 1).unwrap(); // lm_head
        }

        let loads = w.rstats.loads - pre_loads;
        let reloads = w.rstats.reloads - pre_reloads;
        let evictions = w.rstats.evictions - pre_evictions;
        let hits = w.rstats.resident_reuses - pre_hits;
        let load_s = w.rstats.load_s - pre_load_s;
        let hit_rate = hits as f64 / (hits + loads).max(1) as f64;
        (loads, reloads, evictions, hits, hit_rate, load_s)
    };

    let (lru_loads, lru_reloads, lru_ev, lru_hits, lru_hr, lru_load_s) = run_policy("lru");
    let (lfu_loads, lfu_reloads, lfu_ev, lfu_hits, lfu_hr, lfu_load_s) = run_policy("tinylfu");

    unsafe {
        match &old_policy {
            Some(v) => std::env::set_var("LATENT0_EVICT_POLICY", v),
            None => std::env::remove_var("LATENT0_EVICT_POLICY"),
        }
    }

    println!(
        "\n=== Tight-RAM MoE Residency A/B (4 layers × 32+1 experts, budget={:.1} MB / {:.1} MB = 35%, 40 Zipf tokens) ===",
        tight_budget as f64 / 1e6,
        total_model_bytes as f64 / 1e6
    );
    println!(
        "{:<10} {:>8} {:>8} {:>9} {:>9} {:>10} {:>12}",
        "Policy", "Loads", "Reloads", "Evictions", "RAM_Hits", "Hit_Rate", "Load_Delay"
    );
    println!(
        "{:<10} {:>8} {:>8} {:>9} {:>9} {:>9.2}% {:>10.1} ms",
        "Pure LRU", lru_loads, lru_reloads, lru_ev, lru_hits, lru_hr * 100.0, lru_load_s * 1e3
    );
    println!(
        "{:<10} {:>8} {:>8} {:>9} {:>9} {:>9.2}% {:>10.1} ms",
        "TinyLFU", lfu_loads, lfu_reloads, lfu_ev, lfu_hits, lfu_hr * 100.0, lfu_load_s * 1e3
    );

    assert!(
        lfu_hr > lru_hr,
        "MoE TinyLFU + backbone pinning must beat pure LRU hit rate: {:.2}% vs {:.2}%",
        lfu_hr * 100.0,
        lru_hr * 100.0
    );
    assert!(
        lfu_reloads < lru_reloads,
        "MoE TinyLFU must suffer strictly fewer reloads than pure LRU: {lfu_reloads} vs {lru_reloads}"
    );
    assert!(
        lfu_load_s < lru_load_s,
        "MoE TinyLFU must incur strictly lower weight-loading delay than pure LRU: {:.1}ms vs {:.1}ms",
        lfu_load_s * 1e3,
        lru_load_s * 1e3
    );

    let _ = std::fs::remove_dir_all(&root);
}
