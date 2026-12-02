//! Phase 5 Benchmark & Operator Profiler (`phase5-bench`).
//!
//! Produces real, machine-readable measurements on pre-compiled `L0PKSH02` shards:
//! 1. `results/phase5_runs/operator_cost_db.json`: Per-operator Phase 4 vs Phase 5 breakdown
//!    (compute us, comm us, critical-path rounds, wire bytes, offline preprocessing bytes)
//!    for SmolLM2-135M and Qwen2.5-7B.
//! 2. `results/phase5_runs/phase5_scaling.json`: End-to-end Phase 4 vs Phase 5 comparison across
//!    SmolLM2-135M, SmolLM2-360M, Qwen2.5-1.5B, and Qwen2.5-7B (Batched Prefill TTFT, Online Decode
//!    tok/s, Critical-Path Rounds/tok, Wire MB/tok, Offline Prep ms & MB, 30ms WAN emulation,
//!    FP32/Phase4 Top-1 match & actual generated text!).
//! 3. `results/phase5_runs/track_m_structural.json`: Track M `FactoredZ64Matrix` (`U * (V * x)`)
//!    compression vs quality & exact secret-share homomorphism on real SmolLM2-135M weights.

use anyhow::{Context, Result};
use latent0_pkshard::artifact::CompiledShard;
use latent0_pkshard::crypto_graph::{
    CompiledCryptoGraphPlan, CryptoGraphConfig, OfflinePrepAccounting, PartyPreprocessV5,
    mpc_execute_shard_batch_v5, profile_layer_phase4, profile_layer_phase5,
};
use latent0_pkshard::fss::DpfKey;
use latent0_pkshard::mpc2p::{
    PartyPreprocess, ProtectedKvCache, mpc_execute_shard_step, reconstruct_f64,
};
use latent0_pkshard::p2p::{LinkMetrics, TcpPeerChannel};
use latent0_pkshard::profiler::{ExecutionProfile, OperatorCostDb, ProfilingPeerChannel};
use latent0_pkshard::quant::{FactoredZ64Matrix, QuantMatrix, f64_to_z64};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn load_shards(dir: &Path) -> Result<Vec<Arc<CompiledShard>>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading shard dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("l0pksh02"))
        .collect();
    paths.sort();
    anyhow::ensure!(!paths.is_empty(), "no .l0pksh shards in {}", dir.display());
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        out.push(Arc::new(CompiledShard::load_verified(&p, None)?));
    }
    Ok(out)
}

fn find_tokenizer_path(hf_model_id: &str) -> Result<PathBuf> {
    let home = std::env::var("HOME")?;
    let slug = format!("models--{}", hf_model_id.replace('/', "--"));
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(slug)
        .join("snapshots");
    for entry in std::fs::read_dir(&snaps)? {
        let p = entry?.path().join("tokenizer.json");
        if p.exists() {
            return Ok(p);
        }
    }
    anyhow::bail!("tokenizer.json not found for {hf_model_id} under {}", snaps.display());
}

fn make_tcp_pair(
    rtt_ms: u64,
) -> Result<(TcpPeerChannel, TcpPeerChannel, Arc<LinkMetrics>, Arc<LinkMetrics>)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?.to_string();
    let m0 = Arc::new(LinkMetrics::default());
    let m1 = Arc::new(LinkMetrics::default());
    let c0 = Arc::new(AtomicBool::new(false));
    let c1 = Arc::new(AtomicBool::new(false));
    let m1c = m1.clone();
    let c1c = c1.clone();
    let h = thread::spawn(move || TcpPeerChannel::accept_from(&listener, 1, rtt_ms, m1c, c1c));
    let ch0 = TcpPeerChannel::connect_to(&addr, 0, rtt_ms, m0.clone(), c0)?;
    let ch1 = h.join().unwrap()?;
    Ok((ch0, ch1, m0, m1))
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

/// Profile ONE representative full-model token step (across ALL layers of ALL shards!) at `seq_len`
/// under BOTH Phase 4 and Phase 5 over real TCP loopback sockets.
fn run_operator_profile(
    model_label: &str,
    shards: &[Arc<CompiledShard>],
    seq_len: usize,
) -> Result<(ExecutionProfile, ExecutionProfile)> {
    let arch = shards[0].header.model_arch.clone();
    let d = arch.hidden_size;
    let kv_dim = arch.num_key_value_heads * arch.head_dim;
    let mut rng = ChaCha20Rng::seed_from_u64(4242);

    // Prepare random secret-shared hidden state + pre-populated KV cache of length `seq_len - 1`
    let h_plain: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.13).sin() * 0.8).collect();
    let mut h0 = Vec::with_capacity(d);
    let mut h1 = Vec::with_capacity(d);
    for &v in &h_plain {
        let q = f64_to_z64(v);
        let r = rng.next_u64();
        h0.push(r);
        h1.push(q.wrapping_sub(r));
    }
    let build_kv = |num_layers: usize, seed: u64| -> (ProtectedKvCache, ProtectedKvCache) {
        let mut r = ChaCha20Rng::seed_from_u64(seed);
        let mut kv0 = ProtectedKvCache::new(num_layers, arch.num_key_value_heads, arch.head_dim);
        let mut kv1 = ProtectedKvCache::new(num_layers, arch.num_key_value_heads, arch.head_dim);
        for l in 0..num_layers {
            for p in 0..seq_len.saturating_sub(1) {
                let mut k0 = Vec::with_capacity(kv_dim);
                let mut k1 = Vec::with_capacity(kv_dim);
                let mut v0 = Vec::with_capacity(kv_dim);
                let mut v1 = Vec::with_capacity(kv_dim);
                for j in 0..kv_dim {
                    let kv = f64_to_z64((((l + p + j) as f64) * 0.07).sin() * 0.5);
                    let rk = r.next_u64();
                    k0.push(rk);
                    k1.push(kv.wrapping_sub(rk));
                    let vv = f64_to_z64((((l + p + j) as f64) * 0.09).cos() * 0.5);
                    let rv = r.next_u64();
                    v0.push(rv);
                    v1.push(vv.wrapping_sub(rv));
                }
                kv0.append(l, k0, v0);
                kv1.append(l, k1, v1);
            }
        }
        (kv0, kv1)
    };

    // --- 1. Profile Phase 4 Baseline ---
    let (mut ch0, mut ch1, _, _) = make_tcp_pair(0)?;
    let (mut prep0, mut prep1, _) = PartyPreprocess::pair_from_dealer([0x14u8; 32]);
    let shards0: Vec<Arc<CompiledShard>> = shards.to_vec();
    let shards1: Vec<Arc<CompiledShard>> = shards.to_vec();
    let h0_c = h0.clone();
    let h1_c = h1.clone();
    let mut kvs0 = Vec::new();
    let mut kvs1 = Vec::new();
    for (si, sh) in shards.iter().enumerate() {
        let (a, b) = build_kv(sh.layers.len(), 7000 + si as u64);
        kvs0.push(a);
        kvs1.push(b);
    }
    let arch0 = arch.clone();
    let arch1 = arch.clone();
    let model_label_owned = model_label.to_string();
    let t0 = thread::spawn(move || -> Result<ExecutionProfile> {
        let mut prof = ProfilingPeerChannel::new(&mut ch0);
        let mut cur = h0_c;
        for (si, sh) in shards0.iter().enumerate() {
            for (li, layer) in sh.layers.iter().enumerate() {
                cur = profile_layer_phase4(
                    0,
                    &arch0,
                    layer,
                    li,
                    &cur,
                    seq_len - 1,
                    &mut kvs0[si],
                    &mut prep0,
                    &mut prof,
                )?;
            }
            if sh.header.has_lm_head {
                let lm = sh.lm_head.as_ref().unwrap();
                prof.begin_op("final_rmsnorm_and_lm_head");
                let hf = latent0_pkshard::mpc2p::mpc_rmsnorm(0, &cur, arch0.rms_norm_eps, &mut prep0, &mut prof)?;
                let _ = latent0_pkshard::mpc2p::mpc_linear(0, lm, None, &hf, &mut prep0, &mut prof)?;
                prof.end_op(arch0.vocab_size as u64 * 16, arch0.vocab_size * 16);
            }
        }
        Ok(prof.state.finalize(
            model_label_owned,
            "phase4_baseline",
            seq_len,
            arch0.num_hidden_layers,
            0,
        ))
    });
    let mut prof1 = ProfilingPeerChannel::new(&mut ch1);
    let mut cur1 = h1_c;
    for (si, sh) in shards1.iter().enumerate() {
        for (li, layer) in sh.layers.iter().enumerate() {
            cur1 = profile_layer_phase4(
                1,
                &arch1,
                layer,
                li,
                &cur1,
                seq_len - 1,
                &mut kvs1[si],
                &mut prep1,
                &mut prof1,
            )?;
        }
        if sh.header.has_lm_head {
            let lm = sh.lm_head.as_ref().unwrap();
            prof1.begin_op("final_rmsnorm_and_lm_head");
            let hf = latent0_pkshard::mpc2p::mpc_rmsnorm(1, &cur1, arch1.rms_norm_eps, &mut prep1, &mut prof1)?;
            let _ = latent0_pkshard::mpc2p::mpc_linear(1, lm, None, &hf, &mut prep1, &mut prof1)?;
            prof1.end_op(arch1.vocab_size as u64 * 16, arch1.vocab_size * 16);
        }
    }
    let p4_profile = t0.join().unwrap()?;

    // --- 2. Profile Phase 5 Compiled (with offline preprocessing pre-generated!) ---
    let cfg = CryptoGraphConfig::compile_for_shard(&shards[0]);
    let (mut ch0, mut ch1, _, _) = make_tcp_pair(0)?;
    let (mut prep0, mut prep1, dealer) = PartyPreprocessV5::pair_from_dealer([0x15u8; 32]);
    // Pre-generate offline material so profile measures pure online execution!
    dealer
        .lock()
        .unwrap()
        .pregenerate_for_tokens(&arch, arch.num_hidden_layers, 1, seq_len);

    let shards0: Vec<Arc<CompiledShard>> = shards.to_vec();
    let shards1: Vec<Arc<CompiledShard>> = shards.to_vec();
    let mut kvs0 = Vec::new();
    let mut kvs1 = Vec::new();
    for (si, sh) in shards.iter().enumerate() {
        let (a, b) = build_kv(sh.layers.len(), 7000 + si as u64);
        kvs0.push(a);
        kvs1.push(b);
    }
    let cfg0 = cfg.clone();
    let cfg1 = cfg.clone();
    let arch0 = arch.clone();
    let arch1 = arch.clone();
    let model_label_owned = model_label.to_string();
    let t0 = thread::spawn(move || -> Result<ExecutionProfile> {
        let mut prof = ProfilingPeerChannel::new(&mut ch0);
        let mut cur = h0;
        for (si, sh) in shards0.iter().enumerate() {
            for (li, layer) in sh.layers.iter().enumerate() {
                cur = profile_layer_phase5(
                    0,
                    &arch0,
                    layer,
                    li,
                    &cur,
                    seq_len - 1,
                    &cfg0,
                    &mut kvs0[si],
                    &mut prep0,
                    &mut prof,
                )?;
            }
            if sh.header.has_lm_head {
                let lm = sh.lm_head.as_ref().unwrap();
                let pb = prep0.consumed_bytes;
                prof.begin_op("final_rmsnorm_and_lm_head");
                let hf = latent0_pkshard::crypto_graph::mpc_rmsnorm_raw28_batch_v5(
                    0,
                    &[cur.clone()],
                    arch0.rms_norm_eps,
                    &mut prep0,
                    &mut prof,
                )?;
                let lraw = lm.matvec_z64(&hf[0]);
                let _ = latent0_pkshard::crypto_graph::mpc_trunc_v5(0, &lraw, 32, &mut prep0, &mut prof)?;
                prof.end_op(prep0.consumed_bytes - pb, arch0.vocab_size * 16);
            }
        }
        Ok(prof.state.finalize(
            model_label_owned,
            "phase5_compiled",
            seq_len,
            arch0.num_hidden_layers,
            0,
        ))
    });
    let mut prof1 = ProfilingPeerChannel::new(&mut ch1);
    let mut cur1 = h1;
    for (si, sh) in shards1.iter().enumerate() {
        for (li, layer) in sh.layers.iter().enumerate() {
            cur1 = profile_layer_phase5(
                1,
                &arch1,
                layer,
                li,
                &cur1,
                seq_len - 1,
                &cfg1,
                &mut kvs1[si],
                &mut prep1,
                &mut prof1,
            )?;
        }
        if sh.header.has_lm_head {
            let lm = sh.lm_head.as_ref().unwrap();
            let pb = prep1.consumed_bytes;
            prof1.begin_op("final_rmsnorm_and_lm_head");
            let hf = latent0_pkshard::crypto_graph::mpc_rmsnorm_raw28_batch_v5(
                1,
                &[cur1.clone()],
                arch1.rms_norm_eps,
                &mut prep1,
                &mut prof1,
            )?;
            let lraw = lm.matvec_z64(&hf[0]);
            let _ = latent0_pkshard::crypto_graph::mpc_trunc_v5(1, &lraw, 32, &mut prep1, &mut prof1)?;
            prof1.end_op(prep1.consumed_bytes - pb, arch1.vocab_size * 16);
        }
    }
    let p5_profile = t0.join().unwrap()?;
    Ok((p4_profile, p5_profile))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ModelScalingComparison {
    model_name: String,
    hf_model_id: String,
    quant_format: String,
    num_shards: usize,
    prompt: String,
    prompt_tokens: usize,
    decode_tokens: usize,
    emulated_rtt_ms: u64,
    // Phase 4 baseline
    p4_generated_text: String,
    p4_prefill_ms: f64,
    p4_decode_tok_s: f64,
    p4_rounds_per_decode_tok: f64,
    p4_wire_mb_per_decode_tok: f64,
    // Phase 5 compiled (with Batched Prefill + Pre-generated Offline Pool)
    p5_generated_text: String,
    p5_batched_prefill_ms: f64,
    p5_batched_prefill_rounds: u64,
    p5_online_decode_tok_s: f64,
    p5_rounds_per_decode_tok: f64,
    p5_wire_mb_per_decode_tok: f64,
    // Honest offline preprocessing cost (§7)
    p5_offline_prep_ms_total: f64,
    p5_offline_prep_mb_total: f64,
    p5_offline_accounting: OfflinePrepAccounting,
    // Quality & Speedup ratios
    top1_agreement_ratio: f64,
    first_token_logit_cosine: f64,
    round_reduction_factor: f64,
    wire_reduction_factor: f64,
    decode_speedup_factor: f64,
    prefill_speedup_factor: f64,
    compiled_plan: CompiledCryptoGraphPlan,
}

fn run_end_to_end_comparison(
    model_name: &str,
    shard_dir: &Path,
    prompt: &str,
    decode_tokens: usize,
    emulated_rtt_ms: u64,
) -> Result<ModelScalingComparison> {
    let shards = load_shards(shard_dir)?;
    let hf_id = shards[0].header.model_id.clone();
    let quant_fmt = shards[0].header.quant_format.as_str().to_string();
    let arch = shards[0].header.model_arch.clone();
    let plan = CompiledCryptoGraphPlan::analyze(&shards[0]);
    let cfg = plan.config.clone();

    let tok_path = find_tokenizer_path(&hf_id)?;
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;
    let enc = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!("encode: {e}"))?;
    let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
    let p_len = prompt_ids.len();
    let dpf_bits = (arch.vocab_size as f64).log2().ceil() as u8;

    // --- 1. Run Phase 4 Baseline (sequential prefill + decode over real TCP!) ---
    let (mut ch0, mut ch1, m0, m1) = make_tcp_pair(emulated_rtt_ms)?;
    let (mut prep0, mut prep1, _) = PartyPreprocess::pair_from_dealer([0x40u8; 32]);
    let mut kvs0: Vec<ProtectedKvCache> = shards
        .iter()
        .map(|s| ProtectedKvCache::new(s.layers.len(), arch.num_key_value_heads, arch.head_dim))
        .collect();
    let mut kvs1: Vec<ProtectedKvCache> = shards
        .iter()
        .map(|s| ProtectedKvCache::new(s.layers.len(), arch.num_key_value_heads, arch.head_dim))
        .collect();

    let mut dpf_rng = ChaCha20Rng::seed_from_u64(1111);
    let mut p4_ids = Vec::new();
    let mut p4_first_logits = Vec::new();

    let t_p4_pre = Instant::now();
    let mut next_tok = 0u32;
    for (pos, &tid) in prompt_ids.iter().enumerate() {
        let compute_logits = pos + 1 == p_len;
        let (k0, k1) = DpfKey::generate(&mut dpf_rng, dpf_bits, tid as u64, 1);
        let sh0 = shards.clone();
        let sh1 = shards.clone();
        let (l0, l1) = thread::scope(|s| -> Result<(Vec<u64>, Vec<u64>)> {
            let h = s.spawn(|| -> Result<Vec<u64>> {
                let mut cur = Vec::new();
                for (si, sh) in sh0.iter().enumerate() {
                    cur = mpc_execute_shard_step(
                        0,
                        sh,
                        if si == 0 { Some(&k0) } else { None },
                        if si == 0 { None } else { Some(&cur) },
                        pos,
                        compute_logits,
                        &mut kvs0[si],
                        &mut prep0,
                        &mut ch0,
                    )?;
                }
                Ok(cur)
            });
            let mut cur1 = Vec::new();
            for (si, sh) in sh1.iter().enumerate() {
                cur1 = mpc_execute_shard_step(
                    1,
                    sh,
                    if si == 0 { Some(&k1) } else { None },
                    if si == 0 { None } else { Some(&cur1) },
                    pos,
                    compute_logits,
                    &mut kvs1[si],
                    &mut prep1,
                    &mut ch1,
                )?;
            }
            let cur0 = h.join().unwrap()?;
            Ok((cur0, cur1))
        })?;
        if compute_logits {
            p4_first_logits = reconstruct_f64(&l0, &l1);
            next_tok = argmax(&p4_first_logits) as u32;
            p4_ids.push(next_tok);
        }
    }
    let p4_prefill_ms = t_p4_pre.elapsed().as_secs_f64() * 1000.0;

    let (b0_s_pre, b0_r_pre, r0_pre, _, _) = m0.snapshot();
    let (b1_s_pre, b1_r_pre, _, _, _) = m1.snapshot();
    let t_p4_dec = Instant::now();
    for step in 1..decode_tokens {
        let pos = p_len + step - 1;
        let (k0, k1) = DpfKey::generate(&mut dpf_rng, dpf_bits, next_tok as u64, 1);
        let sh0 = shards.clone();
        let sh1 = shards.clone();
        let (l0, l1) = thread::scope(|s| -> Result<(Vec<u64>, Vec<u64>)> {
            let h = s.spawn(|| -> Result<Vec<u64>> {
                let mut cur = Vec::new();
                for (si, sh) in sh0.iter().enumerate() {
                    cur = mpc_execute_shard_step(
                        0,
                        sh,
                        if si == 0 { Some(&k0) } else { None },
                        if si == 0 { None } else { Some(&cur) },
                        pos,
                        true,
                        &mut kvs0[si],
                        &mut prep0,
                        &mut ch0,
                    )?;
                }
                Ok(cur)
            });
            let mut cur1 = Vec::new();
            for (si, sh) in sh1.iter().enumerate() {
                cur1 = mpc_execute_shard_step(
                    1,
                    sh,
                    if si == 0 { Some(&k1) } else { None },
                    if si == 0 { None } else { Some(&cur1) },
                    pos,
                    true,
                    &mut kvs1[si],
                    &mut prep1,
                    &mut ch1,
                )?;
            }
            let cur0 = h.join().unwrap()?;
            Ok((cur0, cur1))
        })?;
        let logits = reconstruct_f64(&l0, &l1);
        next_tok = argmax(&logits) as u32;
        p4_ids.push(next_tok);
    }
    let p4_dec_s = t_p4_dec.elapsed().as_secs_f64().max(1e-6);
    let (b0_s_end, b0_r_end, r0_end, _, _) = m0.snapshot();
    let (b1_s_end, b1_r_end, _, _, _) = m1.snapshot();
    let dec_steps = (decode_tokens - 1).max(1) as f64;
    let p4_decode_tok_s = dec_steps / p4_dec_s;
    let p4_rounds_per_dec = (r0_end - r0_pre) as f64 / dec_steps;
    let p4_wire_bytes_dec = ((b0_s_end - b0_s_pre) + (b1_s_end - b1_s_pre)) as f64;
    let _ = (b0_r_pre, b0_r_end, b1_r_pre, b1_r_end);
    let p4_wire_mb_per_dec = (p4_wire_bytes_dec / dec_steps) / 1_048_576.0;
    let p4_text = tokenizer.decode(&p4_ids, true).unwrap_or_default();

    // --- 2. Run Phase 5 Compiled (Batched Prefill + Pre-Generated Offline Pool!) ---
    let (mut ch0, mut ch1, m0, m1) = make_tcp_pair(emulated_rtt_ms)?;
    let (mut prep0, mut prep1, dealer) = PartyPreprocessV5::pair_from_dealer([0x50u8; 32]);

    // Rolling 1-token offline buffer (bounded RAM even for Qwen2.5-7B: < 2 GB peak instead of 23 GB!)
    // Pregenerate prefill batch first, then refill 1 token before each decode step outside the online timer!
    dealer.lock().unwrap().pregenerate_for_tokens(
        &arch,
        arch.num_hidden_layers,
        p_len,
        p_len,
    );

    let mut kvs0: Vec<ProtectedKvCache> = shards
        .iter()
        .map(|s| ProtectedKvCache::new(s.layers.len(), arch.num_key_value_heads, arch.head_dim))
        .collect();
    let mut kvs1: Vec<ProtectedKvCache> = shards
        .iter()
        .map(|s| ProtectedKvCache::new(s.layers.len(), arch.num_key_value_heads, arch.head_dim))
        .collect();

    let mut p5_ids = Vec::new();
    let mut dpf_rng = ChaCha20Rng::seed_from_u64(2222);

    // Batched Prefill: ALL `p_len` prompt tokens in ONE SINGLE PASS!
    let mut pre_k0 = Vec::with_capacity(p_len);
    let mut pre_k1 = Vec::with_capacity(p_len);
    for &tid in &prompt_ids {
        let (k0, k1) = DpfKey::generate(&mut dpf_rng, dpf_bits, tid as u64, 1);
        pre_k0.push(k0);
        pre_k1.push(k1);
    }

    let t_p5_pre = Instant::now();
    let sh0 = shards.clone();
    let sh1 = shards.clone();
    let cfg0 = cfg.clone();
    let cfg1 = cfg.clone();
    let (l0_b, l1_b) = thread::scope(|s| -> Result<(Vec<Vec<u64>>, Vec<Vec<u64>>)> {
        let h = s.spawn(|| -> Result<Vec<Vec<u64>>> {
            let mut cur = Vec::new();
            for (si, sh) in sh0.iter().enumerate() {
                cur = mpc_execute_shard_batch_v5(
                    0,
                    sh,
                    if si == 0 { Some(&pre_k0) } else { None },
                    if si == 0 { None } else { Some(&cur) },
                    0,
                    true,
                    &cfg0,
                    &mut kvs0[si],
                    &mut prep0,
                    &mut ch0,
                )?;
            }
            Ok(cur)
        });
        let mut cur1 = Vec::new();
        for (si, sh) in sh1.iter().enumerate() {
            cur1 = mpc_execute_shard_batch_v5(
                1,
                sh,
                if si == 0 { Some(&pre_k1) } else { None },
                if si == 0 { None } else { Some(&cur1) },
                0,
                true,
                &cfg1,
                &mut kvs1[si],
                &mut prep1,
                &mut ch1,
            )?;
        }
        let cur0 = h.join().unwrap()?;
        Ok((cur0, cur1))
    })?;
    let p5_batched_prefill_ms = t_p5_pre.elapsed().as_secs_f64() * 1000.0;
    let (b0_s_pre, _, r0_pre, _, _) = m0.snapshot();
    let (b1_s_pre, _, _, _, _) = m1.snapshot();
    let p5_first_logits = reconstruct_f64(&l0_b[0], &l1_b[0]);
    let mut next_tok = argmax(&p5_first_logits) as u32;
    p5_ids.push(next_tok);

    // Online Decode tokens (refill 1-token offline ring buffer BEFORE each online decode step,
    // separating offline generation time cleanly from online decode latency while keeping RAM bounded!)
    let mut p5_dec_s = 0.0f64;
    for step in 1..decode_tokens {
        let pos = p_len + step - 1;
        dealer
            .lock()
            .unwrap()
            .pregenerate_for_tokens(&arch, arch.num_hidden_layers, 1, pos + 1);
        let t_step = Instant::now();
        let (k0, k1) = DpfKey::generate(&mut dpf_rng, dpf_bits, next_tok as u64, 1);
        let k0s = [k0];
        let k1s = [k1];
        let sh0 = shards.clone();
        let sh1 = shards.clone();
        let cfg0 = cfg.clone();
        let cfg1 = cfg.clone();
        let (l0_b, l1_b) = thread::scope(|s| -> Result<(Vec<Vec<u64>>, Vec<Vec<u64>>)> {
            let h = s.spawn(|| -> Result<Vec<Vec<u64>>> {
                let mut cur = Vec::new();
                for (si, sh) in sh0.iter().enumerate() {
                    cur = mpc_execute_shard_batch_v5(
                        0,
                        sh,
                        if si == 0 { Some(&k0s) } else { None },
                        if si == 0 { None } else { Some(&cur) },
                        pos,
                        true,
                        &cfg0,
                        &mut kvs0[si],
                        &mut prep0,
                        &mut ch0,
                    )?;
                }
                Ok(cur)
            });
            let mut cur1 = Vec::new();
            for (si, sh) in sh1.iter().enumerate() {
                cur1 = mpc_execute_shard_batch_v5(
                    1,
                    sh,
                    if si == 0 { Some(&k1s) } else { None },
                    if si == 0 { None } else { Some(&cur1) },
                    pos,
                    true,
                    &cfg1,
                    &mut kvs1[si],
                    &mut prep1,
                    &mut ch1,
                )?;
            }
            let cur0 = h.join().unwrap()?;
            Ok((cur0, cur1))
        })?;
        let logits = reconstruct_f64(&l0_b[0], &l1_b[0]);
        next_tok = argmax(&logits) as u32;
        p5_ids.push(next_tok);
        p5_dec_s += t_step.elapsed().as_secs_f64();
    }
    let p5_dec_s = p5_dec_s.max(1e-6);
    let (b0_s_end, _, r0_end, _, _) = m0.snapshot();
    let (b1_s_end, _, _, _, _) = m1.snapshot();
    let p5_online_decode_tok_s = dec_steps / p5_dec_s;
    let p5_rounds_per_dec = (r0_end - r0_pre) as f64 / dec_steps;
    let p5_wire_bytes_dec = ((b0_s_end - b0_s_pre) + (b1_s_end - b1_s_pre)) as f64;
    let p5_wire_mb_per_dec = (p5_wire_bytes_dec / dec_steps) / 1_048_576.0;
    let p5_text = tokenizer.decode(&p5_ids, true).unwrap_or_default();

    let acc = dealer.lock().unwrap().accounting.clone();
    let matches = p4_ids.iter().zip(p5_ids.iter()).filter(|(a, b)| a == b).count();
    let top1_agreement = matches as f64 / p4_ids.len().max(1) as f64;
    let cos = cosine_sim(&p4_first_logits, &p5_first_logits);

    Ok(ModelScalingComparison {
        model_name: model_name.to_string(),
        hf_model_id: hf_id,
        quant_format: quant_fmt,
        num_shards: shards.len(),
        prompt: prompt.to_string(),
        prompt_tokens: p_len,
        decode_tokens,
        emulated_rtt_ms,
        p4_generated_text: p4_text,
        p4_prefill_ms,
        p4_decode_tok_s,
        p4_rounds_per_decode_tok: p4_rounds_per_dec,
        p4_wire_mb_per_decode_tok: p4_wire_mb_per_dec,
        p5_generated_text: p5_text,
        p5_batched_prefill_ms,
        p5_batched_prefill_rounds: r0_pre,
        p5_online_decode_tok_s,
        p5_rounds_per_decode_tok: p5_rounds_per_dec,
        p5_wire_mb_per_decode_tok: p5_wire_mb_per_dec,
        p5_offline_prep_ms_total: acc.generation_wall_us as f64 / 1000.0,
        p5_offline_prep_mb_total: acc.total_generated_bytes as f64 / 1_048_576.0,
        p5_offline_accounting: acc,
        top1_agreement_ratio: top1_agreement,
        first_token_logit_cosine: cos,
        round_reduction_factor: p4_rounds_per_dec / p5_rounds_per_dec.max(1.0),
        wire_reduction_factor: p4_wire_mb_per_dec / p5_wire_mb_per_dec.max(1e-6),
        decode_speedup_factor: p5_online_decode_tok_s / p4_decode_tok_s.max(1e-6),
        prefill_speedup_factor: p4_prefill_ms / p5_batched_prefill_ms.max(1e-6),
        compiled_plan: plan,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TrackMStructuralEntry {
    matrix_name: String,
    rows: usize,
    cols: usize,
    rank: usize,
    dense_q8_bytes: usize,
    factored_bytes: usize,
    compression_ratio: f64,
    rel_frobenius_err: f64,
    additive_homomorphism_exact: bool,
    dense_matvec_us: u64,
    factored_matvec_us: u64,
    matvec_speedup: f64,
}

fn run_track_m_structural_eval(shard_dir: &Path) -> Result<Vec<TrackMStructuralEntry>> {
    let shards = load_shards(shard_dir)?;
    let layer0 = &shards[0].layers[0];
    let mut out = Vec::new();
    let mut rng = ChaCha20Rng::seed_from_u64(8888);

    let matrices: [(&str, &QuantMatrix); 4] = [
        ("layer0.o_proj", &layer0.o_proj),
        ("layer0.gate_proj", &layer0.gate_proj),
        ("layer0.up_proj", &layer0.up_proj),
        ("layer0.down_proj", &layer0.down_proj),
    ];

    for (name, mat) in matrices {
        let rows = mat.rows();
        let cols = mat.cols();
        // Dequantize real compiled weights back to FP32 to run Track M SVD compression
        let mut wf = vec![0.0f32; rows * cols];
        let mut row_buf = vec![0i64; cols];
        for r in 0..rows {
            mat.dequant_scaled_row_i64(r, &mut row_buf);
            for j in 0..cols {
                wf[r * cols + j] = (row_buf[j] as f64 / 65536.0) as f32;
            }
        }
        let x: Vec<u64> = (0..cols)
            .map(|j| f64_to_z64(((j as f64) * 0.17).sin() * 1.5))
            .collect();
        let x0: Vec<u64> = (0..cols).map(|_| rng.next_u64()).collect();
        let x1: Vec<u64> = (0..cols).map(|j| x[j].wrapping_sub(x0[j])).collect();

        for frac in [0.25f64, 0.50f64] {
            let rank = ((rows.min(cols) as f64) * frac).round() as usize;
            let fac = FactoredZ64Matrix::compress_svd(&wf, rows, cols, rank);
            let rel_err = fac.relative_frobenius_error(&wf);

            // Verify bit-exact secret-share homomorphism `fac(x0) + fac(x1) == fac(x) (mod 2^64)`!
            let y_plain = fac.matvec_z64(&x);
            let y0 = fac.matvec_z64(&x0);
            let y1 = fac.matvec_z64(&x1);
            let exact = (0..rows).all(|i| y0[i].wrapping_add(y1[i]) == y_plain[i]);

            let t0 = Instant::now();
            for _ in 0..20 {
                std::hint::black_box(mat.matvec_z64(&x0));
            }
            let dense_us = (t0.elapsed().as_micros() as u64 / 20).max(1);

            let t1 = Instant::now();
            for _ in 0..20 {
                std::hint::black_box(fac.matvec_z64(&x0));
            }
            let fac_us = (t1.elapsed().as_micros() as u64 / 20).max(1);

            out.push(TrackMStructuralEntry {
                matrix_name: format!("{name}@r{rank}"),
                rows,
                cols,
                rank,
                dense_q8_bytes: mat.byte_size(),
                factored_bytes: fac.byte_size(),
                compression_ratio: mat.byte_size() as f64 / fac.byte_size() as f64,
                rel_frobenius_err: rel_err,
                additive_homomorphism_exact: exact,
                dense_matvec_us: dense_us,
                factored_matvec_us: fac_us,
                matvec_speedup: dense_us as f64 / fac_us as f64,
            });
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let out_dir = PathBuf::from("results/phase5_runs");
    std::fs::create_dir_all(&out_dir)?;

    if mode == "all" || mode == "profile" {
        println!("=== [1/3] Phase 5 Operator Cost Profiler (Phase 4 vs Phase 5, seq=16) ===");
        let mut db = OperatorCostDb {
            generated_at_unix_s: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
            host_target_abi: latent0_pkshard::quant::host_target_abi().to_string(),
            profiles: Vec::new(),
        };
        for (name, dir) in [
            ("SmolLM2-135M", ".latent0-shards/smollm2-135m-2s"),
            ("Qwen2.5-7B", ".latent0-shards/qwen25-7b-4s"),
        ] {
            let p = Path::new(dir);
            if !p.exists() {
                println!("Skipping {name}: {dir} not found");
                continue;
            }
            let shards = load_shards(p)?;
            let (p4, p5) = run_operator_profile(name, &shards, 16)?;
            println!(
                "  {name}: P4={} rounds, {:.2} MB, {:.1} ms | P5={} rounds ({:.1}x), {:.2} MB ({:.1}x), {:.1} ms ({:.1}x)",
                p4.total_sequential_rounds,
                p4.total_wire_bytes_both_dirs as f64 / 1_048_576.0,
                p4.total_wall_us as f64 / 1000.0,
                p5.total_sequential_rounds,
                p4.total_sequential_rounds as f64 / p5.total_sequential_rounds.max(1) as f64,
                p5.total_wire_bytes_both_dirs as f64 / 1_048_576.0,
                p4.total_wire_bytes_both_dirs as f64 / p5.total_wire_bytes_both_dirs.max(1) as f64,
                p5.total_wall_us as f64 / 1000.0,
                p4.total_wall_us as f64 / p5.total_wall_us.max(1) as f64,
            );
            db.profiles.push(p4);
            db.profiles.push(p5);
        }
        std::fs::write(
            out_dir.join("operator_cost_db.json"),
            serde_json::to_string_pretty(&db)?,
        )?;
        println!("Wrote {}", out_dir.join("operator_cost_db.json").display());
    }

    if mode == "all" || mode == "scaling" {
        println!("\n=== [2/3] Phase 5 End-to-End Scaling & WAN Benchmark (135M -> 7B) ===");
        let mut results = Vec::new();
        let prompt = "The capital of France is";
        let cases = [
            ("SmolLM2-135M-0ms", ".latent0-shards/smollm2-135m-2s", 6usize, 0u64),
            ("SmolLM2-360M-0ms", ".latent0-shards/smollm2-360m-2s", 5usize, 0u64),
            ("Qwen2.5-1.5B-0ms", ".latent0-shards/qwen25-1.5b-2s", 4usize, 0u64),
            ("Qwen2.5-7B-0ms", ".latent0-shards/qwen25-7b-4s", 3usize, 0u64),
            ("SmolLM2-135M-WAN-15ms", ".latent0-shards/smollm2-135m-2s", 2usize, 15u64),
        ];
        for (name, dir, dec_toks, rtt) in cases {
            let p = Path::new(dir);
            if !p.exists() {
                println!("Skipping {name}: {dir} not found");
                continue;
            }
            let r = run_end_to_end_comparison(name, p, prompt, dec_toks, rtt)?;
            println!(
                "  {name}: P4={:.2} t/s ({:.0} rds, {:.1} MB/tok) -> P5={:.2} t/s ({:.0} rds [{:.1}x], {:.1} MB/tok [{:.1}x]) | prefill {:.0}ms->{:.0}ms ({:.1}x) | top1={:.0}% cos={:.5} | P5='{}'",
                r.p4_decode_tok_s,
                r.p4_rounds_per_decode_tok,
                r.p4_wire_mb_per_decode_tok,
                r.p5_online_decode_tok_s,
                r.p5_rounds_per_decode_tok,
                r.round_reduction_factor,
                r.p5_wire_mb_per_decode_tok,
                r.wire_reduction_factor,
                r.p4_prefill_ms,
                r.p5_batched_prefill_ms,
                r.prefill_speedup_factor,
                r.top1_agreement_ratio * 100.0,
                r.first_token_logit_cosine,
                r.p5_generated_text.replace('\n', "\\n"),
            );
            results.push(r);
        }
        std::fs::write(
            out_dir.join("phase5_scaling.json"),
            serde_json::to_string_pretty(&results)?,
        )?;
        println!("Wrote {}", out_dir.join("phase5_scaling.json").display());
    }

    if mode == "all" || mode == "trackm" {
        println!("\n=== [3/3] Track M Factored Structural Compression on Real SmolLM2-135M Weights ===");
        let dir = Path::new(".latent0-shards/smollm2-135m-2s");
        if dir.exists() {
            let entries = run_track_m_structural_eval(dir)?;
            for e in &entries {
                println!(
                    "  {}: {}x{} r={} | {:.2}x smaller | rel_frob={:.4} | exact_hom={} | matvec {:.2}x",
                    e.matrix_name,
                    e.rows,
                    e.cols,
                    e.rank,
                    e.compression_ratio,
                    e.rel_frobenius_err,
                    e.additive_homomorphism_exact,
                    e.matvec_speedup
                );
            }
            std::fs::write(
                out_dir.join("track_m_structural.json"),
                serde_json::to_string_pretty(&entries)?,
            )?;
            println!("Wrote {}", out_dir.join("track_m_structural.json").display());
        }
    }

    Ok(())
}
