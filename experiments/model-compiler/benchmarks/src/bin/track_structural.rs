//! Track M: Global Cross-Tensor Structural Compilation Experiment Suite (`track-structural`).
//!
//! Investigates whether pretrained dense & MoE neural networks can be compiled into dramatically
//! smaller (< 2.0 effective bpw, 30%/50%/70% structural reduction) executable mathematical programs
//! by discovering shared cross-layer, cross-projection, and cross-expert operators BEFORE applying
//! calibrated Latent0 BP2/BP3/BP4 bitplane compilation:
//!
//!   W_i ≈ W_base,g + U_g · C_i · V_g + R_i
//!
//! Experiments:
//!   M1. Real MoE Cross-Expert Compilation (`Granite-3.1-1B-MoE` 32 experts & `DeepSeek-V2-Lite-Chat` 64 experts):
//!       - Independent `Q4_0_MSE`, `BP3_g64`, `BP2_g64`
//!       - Basis Sharing (`U_g V_e`, ICLR 2025)
//!       - MoE-SVD (`U_e V_g`, ICML 2025)
//!       - D²-MoE (`W_base + A_e B_e`, ICML 2025)
//!       - Sub-MoE / GS-MoE Functional Activation-Output Clustering (`K=1, 2, 4` clusters!)
//!       - Latent0 `TuckerUvc` & `BasePlusTucker` with:
//!         (a) FP16 factors (structural-only floor),
//!         (b) Naive structural + BP3/BP2 (error-compounding test!),
//!         (c) Progressive Precision (BP4 bases + BP3/BP2 cores) + Teacher-Guided Quantized-Basis Core Alignment,
//!         (d) Optional SpQR sparse residual correction `R_i`,
//!         (e) Matched Random Cross-Tensor Control (exact singular spectrum preserved, alignment destroyed!)
//!       - Direct factor execution speed (`1T` & `4T`, single expert AND shared-computation `top_k` weighted sum!)
//!   M2. Real Dense Cross-Layer & Cross-Projection Discovery (`SmolLM2-360M`, `Qwen2.5-1.5B`, `Qwen2.5-7B`):
//!       - Adjacent cross-layer groups vs Compiler-discovered non-contiguous functional clusters vs `gate+up` cross-projection
//!       - Matched Random Control on dense layers (proves whether genuine cross-layer subspaces exist!)
//!   M3. End-to-End Full-Model Structural + Bitplane Perplexity & Decode Speed (`SmolLM2-360M` & `Qwen2.5-1.5B`):
//!       - Compares independent `Q4Repack` (4.50 bpw) & `BP3_g64` (3.25 bpw) against full-model cross-layer
//!         structural compilation (30%, 50%, 70% structural reduction + BP4/BP3/BP2 -> < 2.0 effective bpw!)
//!       - Measures REAL end-to-end held-out perplexity, direct factored decode tok/s, and total stored bytes!

use anyhow::Result;
use half::f16;
use model_compiler::bp_group::GroupBitplaneMatrix;
use model_compiler::calib::{calibration_texts, heldout_ppl_passages};
use model_compiler::format::ModelArchMeta;
use model_compiler::gptq::{BitplaneGrid, HessianAccum};
use model_compiler::quant_ext::quantize_q4_mse;
use model_compiler::structural::{
    CompiledStructuralGroup, FactorQuant, StructuralCompileConfig, StructuralKind,
    cluster_by_activation_outputs, compile_structural_group, matched_random_group_control,
    serialize_structural_shard_summary,
};
use model_compiler::weights::{MatrixF32, SafetensorsModel, find_hf_snapshot};
use model_runtime::baselines::matvec_f32_avx2;
use model_runtime::bp_group_exec::{GroupPreparedAct, axpy_f32_avx2, dot_f32_avx2, exec_group_bp_pool};
use model_runtime::fast_kernels::PreparedAct;
use model_runtime::fast_llm::precompute_rope;
use model_runtime::llm::KvCache;
use model_runtime::spin_llm::argmax_f32;
use model_runtime::spin_pool::{FastSpinPool, Q4Repack4x32};
use model_runtime::structural_exec::StructuralGroupRuntime;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

/// Evaluate activation-weighted reconstruction quality (`rel_l2`, `cosine_sim`, and `top_k` weighted-sum error)
/// across a group of real matrices using DIRECT factored execution (zero dense reconstruction!).
fn eval_group_quality_and_speed(
    orig_mats: &[MatrixF32],
    groups: &[CompiledStructuralGroup],
    xs_eval: &[Vec<f32>],
    top_k: usize,
    pool1: &FastSpinPool,
    pool4: &FastSpinPool,
) -> (f64, f64, f64, f64, f64) {
    let rts: Vec<StructuralGroupRuntime> = groups.iter().map(StructuralGroupRuntime::from_compiled).collect();
    let rows = orig_mats[0].rows;
    let n_eval = xs_eval.len().min(16);

    // Map orig_idx -> (group_pos, member_pos)
    let mut loc = vec![(0usize, 0usize); orig_mats.len()];
    for (gi, g) in rts.iter().enumerate() {
        for (mi, m) in g.members.iter().enumerate() {
            loc[m.orig_idx] = (gi, mi);
        }
    }

    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cnt = 0usize;
    let mut y_ref = vec![0.0f32; rows];
    let mut y_got = vec![0.0f32; rows];

    // Evaluate evenly sampled members across all groups (up to 16 members x 16 inputs = 256 matvecs)
    let step = (orig_mats.len() / 16).max(1);
    for idx in (0..orig_mats.len()).step_by(step) {
        let (gi, mi) = loc[idx];
        for x in xs_eval.iter().take(n_eval) {
            matvec_f32_avx2(&orig_mats[idx], x, &mut y_ref, false);
            rts[gi].exec_member(mi, x, &mut y_got, pool4);
            let mut dot = 0.0f64;
            let mut nr = 0.0f64;
            let mut ng = 0.0f64;
            for r in 0..rows {
                let a = y_ref[r] as f64;
                let b = y_got[r] as f64;
                sq_err += (a - b) * (a - b);
                sq_ref += a * a;
                dot += a * b;
                nr += a * a;
                ng += b * b;
            }
            cos_sum += dot / (nr.sqrt() * ng.sqrt()).max(1e-12);
            cnt += 1;
        }
    }
    let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
    let mean_cos = cos_sum / cnt.max(1) as f64;

    // Benchmark direct factored execution latency:
    // 1) Single-tensor execution (1T & 4T)
    // 2) MoE `top_k` weighted-sum execution (4T) exploiting shared `V_g x` / `W_base x` / `U_g` fusion!
    let x0 = &xs_eval[0];
    let iters = 30;
    let (g0, m0) = loc[0];
    rts[g0].exec_member(m0, x0, &mut y_got, pool1);
    let t1 = Instant::now();
    for _ in 0..iters {
        rts[g0].exec_member(m0, x0, &mut y_got, pool1);
    }
    let single_1t_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    rts[g0].exec_member(m0, x0, &mut y_got, pool4);
    let t4 = Instant::now();
    for _ in 0..iters {
        rts[g0].exec_member(m0, x0, &mut y_got, pool4);
    }
    let single_4t_us = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // Select `top_k` experts (distributed by their assigned group, mimicking real MoE routing!)
    let mut by_g: Vec<Vec<(usize, f32)>> = vec![Vec::new(); rts.len()];
    for e in 0..top_k.min(orig_mats.len()) {
        let (gi, mi) = loc[e];
        by_g[gi].push((mi, 1.0 / top_k.max(1) as f32));
    }
    let mut y_acc = vec![0.0f32; rows];
    let mut y_tmp = vec![0.0f32; rows];
    let t_moe = Instant::now();
    for _ in 0..iters {
        y_acc.fill(0.0);
        for (gi, active) in by_g.iter().enumerate() {
            if active.is_empty() { continue; }
            rts[gi].exec_moe_weighted_sum(active, x0, &mut y_tmp, pool4);
            for r in 0..rows { y_acc[r] += y_tmp[r]; }
        }
    }
    let moe_topk_4t_us = t_moe.elapsed().as_secs_f64() * 1e6 / iters as f64;

    (rel_l2, mean_cos, single_1t_us, single_4t_us, moe_topk_4t_us)
}

/// Generate realistic anisotropic (power-law spectrum + channel outliers) calibration & disjoint eval activations
/// when running standalone layer-group benchmarks on MoE/large layers.
fn make_anisotropic_activations(cols: usize, n_calib: usize, n_eval: usize, seed: u64) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // Low-rank correlated + outlier channel profile matching real LLM residual streams!
    let lat_dim = 64usize.min(cols);
    let basis: Vec<f32> = (0..lat_dim * cols)
        .map(|_| rng.random_range(-1.0f32..1.0f32) / (lat_dim as f32).sqrt())
        .collect();
    let ch_scale: Vec<f32> = (0..cols)
        .map(|c| if c % 37 == 0 { 4.5 } else { 0.4 + 0.6 * ((c as f32 * 0.13).sin().abs()) })
        .collect();

    let gen_one = |rng: &mut ChaCha8Rng| -> Vec<f32> {
        let z: Vec<f32> = (0..lat_dim)
            .map(|k| rng.random_range(-1.0f32..1.0f32) / ((k + 1) as f32).powf(0.45))
            .collect();
        let mut x = vec![0.0f32; cols];
        for c in 0..cols {
            let mut s = rng.random_range(-0.15f32..0.15f32);
            for k in 0..lat_dim {
                s += z[k] * basis[k * cols + c];
            }
            x[c] = s * ch_scale[c];
        }
        x
    };
    let xs_cal: Vec<Vec<f32>> = (0..n_calib).map(|_| gen_one(&mut rng)).collect();
    let xs_eval: Vec<Vec<f32>> = (0..n_eval).map(|_| gen_one(&mut rng)).collect();
    (xs_cal, xs_eval)
}

/// Evaluate independent quantization baselines (`Q4Repack`, `BP3_g64`, `BP2_g64`) on the EXACT same group
/// of matrices and inputs so every comparison is 100% apples-to-apples!
fn bench_independent_baselines(
    tag: &str,
    mats: &[MatrixF32],
    xs_eval: &[Vec<f32>],
    top_k: usize,
    pool1: &FastSpinPool,
    pool4: &FastSpinPool,
) -> Vec<serde_json::Value> {
    let rows = mats[0].rows;
    let cols = mats[0].cols;
    let orig_params = mats.len() * rows * cols;
    let mut out = Vec::new();
    let n_eval = xs_eval.len().min(16);
    let step = (mats.len() / 16).max(1);

    for (label, mode) in [("indep_q4_mse", 40usize), ("indep_bp3_g64", 3), ("indep_bp2_g64", 2)] {
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        let mut cos_sum = 0.0f64;
        let mut cnt = 0usize;
        let mut bytes_total = 0usize;
        let mut y_ref = vec![0.0f32; rows];
        let mut y_got = vec![0.0f32; rows];

        // Compile all `top_k` + sampled experts
        let mut q4_ops = Vec::new();
        let mut bp_ops = Vec::new();
        for idx in 0..mats.len() {
            let need = idx < top_k || idx % step == 0;
            if mode == 40 {
                let q4 = quantize_q4_mse(&mats[idx]);
                bytes_total += q4.packed_bytes();
                if need { q4_ops.push((idx, Q4Repack4x32::from_q4(&q4))); }
            } else {
                let gbp = GroupBitplaneMatrix::compile(&mats[idx], mode, 64, BitplaneGrid::BalancedOdd, None, None, 0.0);
                bytes_total += gbp.total_bytes();
                if need { bp_ops.push((idx, gbp)); }
            }
        }

        // Measure quality on sampled members
        for idx in (0..mats.len()).step_by(step) {
            for x in xs_eval.iter().take(n_eval) {
                matvec_f32_avx2(&mats[idx], x, &mut y_ref, false);
                if mode == 40 {
                    let op = &q4_ops.iter().find(|(i, _)| *i == idx).unwrap().1;
                    let mut act = PreparedAct::new(cols);
                    act.prepare_q8(x);
                    op.matvec_pool(&act, &mut y_got, pool4);
                } else {
                    let op = &bp_ops.iter().find(|(i, _)| *i == idx).unwrap().1;
                    let mut act = GroupPreparedAct::new(cols, 64);
                    act.prepare(x, 64);
                    act.ensure_i16_lut();
                    exec_group_bp_pool(op, x, &act, &mut y_got, mode, pool4);
                }
                let mut dot = 0.0f64;
                let mut nr = 0.0f64;
                let mut ng = 0.0f64;
                for r in 0..rows {
                    let a = y_ref[r] as f64;
                    let b = y_got[r] as f64;
                    sq_err += (a - b) * (a - b);
                    sq_ref += a * a;
                    dot += a * b;
                    nr += a * a;
                    ng += b * b;
                }
                cos_sum += dot / (nr.sqrt() * ng.sqrt()).max(1e-12);
                cnt += 1;
            }
        }

        // Measure latency (1T single, 4T single, 4T top_k)
        let x0 = &xs_eval[0];
        let iters = 30;
        let (s1, s4, mk4) = if mode == 40 {
            let mut act = PreparedAct::new(cols);
            act.prepare_q8(x0);
            let t1 = Instant::now();
            for _ in 0..iters { q4_ops[0].1.matvec_pool(&act, &mut y_got, pool1); }
            let u1 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t4 = Instant::now();
            for _ in 0..iters { q4_ops[0].1.matvec_pool(&act, &mut y_got, pool4); }
            let u4 = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let tm = Instant::now();
            for _ in 0..iters {
                act.prepare_q8(x0);
                for e in 0..top_k.min(q4_ops.len()) { q4_ops[e].1.matvec_pool(&act, &mut y_got, pool4); }
            }
            let um = tm.elapsed().as_secs_f64() * 1e6 / iters as f64;
            (u1, u4, um)
        } else {
            let mut act = GroupPreparedAct::new(cols, 64);
            act.prepare(x0, 64);
            act.ensure_i16_lut();
            let t1 = Instant::now();
            for _ in 0..iters { exec_group_bp_pool(&bp_ops[0].1, x0, &act, &mut y_got, mode, pool1); }
            let u1 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t4 = Instant::now();
            for _ in 0..iters { exec_group_bp_pool(&bp_ops[0].1, x0, &act, &mut y_got, mode, pool4); }
            let u4 = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let tm = Instant::now();
            for _ in 0..iters {
                act.prepare(x0, 64);
                act.ensure_i16_lut();
                for e in 0..top_k.min(bp_ops.len()) { exec_group_bp_pool(&bp_ops[e].1, x0, &act, &mut y_got, mode, pool4); }
            }
            let um = tm.elapsed().as_secs_f64() * 1e6 / iters as f64;
            (u1, u4, um)
        };

        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        let mean_cos = cos_sum / cnt.max(1) as f64;
        let eff_bpw = (bytes_total as f64 * 8.0) / orig_params as f64;
        println!(
            "  [{tag}] {:<34} | eff_bpw={eff_bpw:>5.2} | param_red=  0.0% | rel_l2={rel_l2:.4} | cos={mean_cos:.4} | 1T={s1:>6.1}us 4T={s4:>5.1}us top{top_k}={mk4:>6.1}us",
            label
        );
        out.push(serde_json::json!({
            "suite": tag, "label": label, "kind": "Independent", "is_random_control": false,
            "num_groups": mats.len(), "num_tensors": mats.len(), "rows": rows, "cols": cols,
            "param_reduction_pct": 0.0, "total_stored_bytes": bytes_total, "effective_bpw": eff_bpw,
            "runtime_act_buf_bytes": cols * 12, "rel_l2": rel_l2, "cosine_sim": mean_cos,
            "single_1t_us": s1, "single_4t_us": s4, "moe_topk_4t_us": mk4, "compile_ms": 0.0,
        }));
    }
    out
}

/// Run a full comparative matrix of structural compilation paradigms on a group of `G` real weight matrices
/// (e.g., 32 Granite MoE experts, 64 DeepSeek-V2-Lite experts, or 28–32 dense cross-layer projections!).
fn run_group_suite(
    tag: &str,
    mats: &[MatrixF32],
    xs_calib: &[Vec<f32>],
    xs_eval: &[Vec<f32>],
    top_k: usize,
    k_clusters_opt: &[usize],
    pool1: &FastSpinPool,
    pool4: &FastSpinPool,
) -> Vec<serde_json::Value> {
    let rows = mats[0].rows;
    let cols = mats[0].cols;
    let n = mats.len();
    let min_d = rows.min(cols);
    println!(
        "\n==================== Track M Suite: {tag} (G={n}, shape=[{rows}x{cols}], orig_params={:.2}M) ====================",
        (n * rows * cols) as f64 / 1e6
    );

    let mut hess = HessianAccum::new(cols);
    hess.add_batch(xs_calib);

    let mut all_rows = bench_independent_baselines(tag, mats, xs_eval, top_k, pool1, pool4);

    // Precompute matched random control (exact same per-matrix singular spectrum, zero cross-tensor alignment!)
    let rand_mats = matched_random_group_control(mats, 0xCAFE_BABE);

    // Compute ranks targeting ~30%, ~50%, and ~70% structural parameter reduction!
    // Helper: pick integer rank rounded to multiple of 32 for clean AVX2 bitplane alignment!
    let align32 = |v: usize, lim: usize| -> usize { ((v.max(32) + 16) / 32 * 32).min(lim) };

    // For BasisSharing `U_g [rows, r] * V_i [r, cols]`: param_ratio ≈ r / rows + r / (G * cols)
    let r_bs_50 = align32((rows as f64 * 0.45) as usize, rows);
    let r_bs_70 = align32((rows as f64 * 0.25) as usize, rows);
    // For MoE-SVD `U_i [rows, r] * V_g [r, cols]`: param_ratio ≈ r / cols + r / (G * rows)
    let r_ms_50 = align32((cols as f64 * 0.45) as usize, cols);
    let r_ms_70 = align32((cols as f64 * 0.25) as usize, cols);
    // For D2-MoE `W_base + A_i [rows, r] * B_i [r, cols]`
    let r_d2_50 = align32(((rows * cols) as f64 * 0.40 / (rows + cols) as f64) as usize, min_d / 2);
    // For Two-sided Tucker `U_g [rows, ru] * C_i [ru, rv] * V_g [rv, cols]`:
    //   param_ratio ≈ (ru*rv)/(rows*cols) + (rows*ru + rv*cols)/(G*rows*cols)
    //   Target 30% red (ratio=0.70), 50% red (ratio=0.50), 70% red (ratio=0.30)!
    let tucker_ranks = |target_ratio: f64, g_per_cluster: usize| -> (usize, usize) {
        // Solve f^2 + f*(1/G + 1/G) ≈ target_ratio where ru = f*rows, rv = f*cols
        let g = g_per_cluster.max(1) as f64;
        let b = 2.0 / g;
        let f = ((-b + (b * b + 4.0 * target_ratio).sqrt()) * 0.5).clamp(0.18, 0.88);
        (align32((rows as f64 * f) as usize, rows), align32((cols as f64 * f) as usize, cols))
    };

    let (tu_30, tv_30) = tucker_ranks(0.68, n);
    let (tu_50, tv_50) = tucker_ranks(0.48, n);
    let (tu_70, tv_70) = tucker_ranks(0.28, n);

    #[allow(clippy::type_complexity)]
    let mut specs: Vec<(String, usize, bool, StructuralCompileConfig)> = vec![
        // 1. Literature baselines (FP16 structural + quantized BP3/BP4!)
        ("basis_sharing_50_bp4_bp3".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::BasisSharing, rank_u: r_bs_50, rank_v: 0,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp3G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        ("basis_sharing_70_bp4_bp2".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::BasisSharing, rank_u: r_bs_70, rank_v: 0,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp2G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        ("moe_svd_50_bp4_bp3".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::MoeSvd, rank_u: 0, rank_v: r_ms_50,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp3G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        ("moe_svd_70_bp4_bp2".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::MoeSvd, rank_u: 0, rank_v: r_ms_70,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp2G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        ("d2_moe_delta_50_bp4_bp3".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::D2MoeDelta, rank_u: r_d2_50, rank_v: r_d2_50,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp3G64,
            sparse_resid_frac: 0.0, teacher_realign: false, use_whitening: true, damp: 0.05,
        }),
        // 2. Latent0 Tucker-Bit: Structural-only (FP16) vs Naive Quant vs Teacher-Aligned Progressive Quant!
        ("tucker_30_fp16_struct".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::TuckerUvc, rank_u: tu_30, rank_v: tv_30,
            shared_quant: FactorQuant::Fp16, core_quant: FactorQuant::Fp16,
            sparse_resid_frac: 0.0, teacher_realign: false, use_whitening: true, damp: 0.05,
        }),
        ("tucker_50_fp16_struct".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::TuckerUvc, rank_u: tu_50, rank_v: tv_50,
            shared_quant: FactorQuant::Fp16, core_quant: FactorQuant::Fp16,
            sparse_resid_frac: 0.0, teacher_realign: false, use_whitening: true, damp: 0.05,
        }),
        ("tucker_50_naive_bp3".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::TuckerUvc, rank_u: tu_50, rank_v: tv_50,
            shared_quant: FactorQuant::Bp3G64, core_quant: FactorQuant::Bp3G64,
            sparse_resid_frac: 0.0, teacher_realign: false, use_whitening: true, damp: 0.05,
        }),
        ("tucker_50_teacher_bp4_bp3".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::TuckerUvc, rank_u: tu_50, rank_v: tv_50,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp3G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        ("tucker_50_teacher_bp4_bp2_sub15".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::TuckerUvc, rank_u: tu_50, rank_v: tv_50,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp2G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        ("tucker_70_teacher_bp4_bp3_sub1".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::TuckerUvc, rank_u: tu_70, rank_v: tv_70,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp3G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        ("base_tucker_50_teacher_bp4_bp3".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::BasePlusTucker, rank_u: tu_50, rank_v: tv_50,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp3G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        ("base_tucker_50_sp1_bp4_bp2".into(), 1, false, StructuralCompileConfig {
            kind: StructuralKind::BasePlusTucker, rank_u: tu_50, rank_v: tv_50,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp2G64,
            sparse_resid_frac: 0.01, teacher_realign: true, use_whitening: true, damp: 0.05,
        }),
        // 3. Matched Random Controls (CRITICAL: proves genuine cross-tensor structure vs generic low-rank!)
        ("RANDCTRL_tucker_50_fp16".into(), 1, true, StructuralCompileConfig {
            kind: StructuralKind::TuckerUvc, rank_u: tu_50, rank_v: tv_50,
            shared_quant: FactorQuant::Fp16, core_quant: FactorQuant::Fp16,
            sparse_resid_frac: 0.0, teacher_realign: false, use_whitening: false, damp: 0.05,
        }),
        ("RANDCTRL_base_tucker_50_bp4_bp3".into(), 1, true, StructuralCompileConfig {
            kind: StructuralKind::BasePlusTucker, rank_u: tu_50, rank_v: tv_50,
            shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp3G64,
            sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: false, damp: 0.05,
        }),
    ];

    // 4. Functional Activation-Output Clustering (Sub-MoE / GS-MoE style `K > 1` clusters!)
    for &kc in k_clusters_opt {
        if kc <= 1 || kc >= n { continue; }
        let (cu, cv) = tucker_ranks(0.48, n / kc);
        specs.push((
            format!("func_cluster_k{kc}_base_tucker_bp4_bp3"),
            kc,
            false,
            StructuralCompileConfig {
                kind: StructuralKind::BasePlusTucker, rank_u: cu, rank_v: cv,
                shared_quant: FactorQuant::Bp4G64, core_quant: FactorQuant::Bp3G64,
                sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: true, damp: 0.05,
            },
        ));
    }

    for (label, k_cl, is_rand, cfg) in specs {
        let src = if is_rand { &rand_mats } else { mats };
        let t0 = Instant::now();
        let (clusters, cluster_cos) = if k_cl <= 1 {
            (vec![(0..n).collect::<Vec<usize>>()], 1.0)
        } else {
            cluster_by_activation_outputs(src, xs_calib, k_cl, 0x7777 + k_cl as u64)
        };
        let mut compiled_groups = Vec::with_capacity(clusters.len());
        for (gi, idxs) in clusters.iter().enumerate() {
            let sub_mats: Vec<MatrixF32> = idxs.iter().map(|&i| src[i].clone()).collect();
            let g = compile_structural_group(
                gi,
                idxs,
                &sub_mats,
                Some(xs_calib),
                if is_rand { None } else { Some(&hess) },
                cfg,
                0x1337 + gi as u64,
            );
            compiled_groups.push(g);
        }
        let comp_ms = t0.elapsed().as_secs_f64() * 1e3;
        let shard = serialize_structural_shard_summary(&compiled_groups);

        let orig_params: usize = compiled_groups.iter().map(|g| g.audit.original_params).sum();
        let struct_params: usize = compiled_groups.iter().map(|g| g.audit.structural_params).sum();
        let tot_bytes: usize = compiled_groups.iter().map(|g| g.audit.total_stored_bytes).sum();
        let act_buf_bytes: usize = compiled_groups.iter().map(|g| g.audit.runtime_act_buf_bytes).max().unwrap_or(0);
        let param_red = (1.0 - struct_params as f64 / orig_params.max(1) as f64) * 100.0;
        let eff_bpw = (tot_bytes as f64 * 8.0) / orig_params.max(1) as f64;

        let (rel_l2, mean_cos, s1, s4, mk4) =
            eval_group_quality_and_speed(src, &compiled_groups, xs_eval, top_k, pool1, pool4);

        println!(
            "  [{tag}] {:<34} | eff_bpw={eff_bpw:>5.2} | param_red={param_red:>5.1}% | rel_l2={rel_l2:.4} | cos={mean_cos:.4} | 1T={s1:>6.1}us 4T={s4:>5.1}us top{top_k}={mk4:>6.1}us | comp={comp_ms:>6.0}ms",
            label
        );
        all_rows.push(serde_json::json!({
            "suite": tag, "label": label, "kind": format!("{:?}", cfg.kind),
            "is_random_control": is_rand, "num_groups": compiled_groups.len(),
            "cluster_mean_cos": cluster_cos, "num_tensors": n, "rows": rows, "cols": cols,
            "rank_u": cfg.rank_u, "rank_v": cfg.rank_v,
            "shared_quant": format!("{:?}", cfg.shared_quant), "core_quant": format!("{:?}", cfg.core_quant),
            "teacher_realign": cfg.teacher_realign, "sparse_resid_frac": cfg.sparse_resid_frac,
            "param_reduction_pct": param_red, "total_stored_bytes": tot_bytes, "effective_bpw": eff_bpw,
            "runtime_act_buf_bytes": act_buf_bytes, "shard_magic": shard.magic, "shard_sha256": shard.sha256,
            "rel_l2": rel_l2, "cosine_sim": mean_cos,
            "single_1t_us": s1, "single_4t_us": s4, "moe_topk_4t_us": mk4, "compile_ms": comp_ms,
        }));
    }
    all_rows
}

/// Experiment M3: REAL End-to-End Full-Model Cross-Layer Structural Compilation on `SmolLM2-360M` (32 layers)
/// and `Qwen2.5-1.5B` (28 layers)!
/// Compares:
///   - Independent Q4Repack (4.50 bpw)
///   - Independent BP3_g64 (3.25 bpw)
///   - Cross-Layer Structural MLP Compilation (`gate_proj`, `up_proj`, `down_proj` compiled via `BasisSharing` / `TuckerUvc` + BP4/BP3/BP2!)
///   - Both **Adjacent layer groups** AND **Compiler-discovered non-contiguous functional layer clusters**!
/// Evaluates REAL end-to-end held-out perplexity (4 held-out passages) AND direct factored decode `tok/s`!
fn run_end_to_end_dense_structural(model_repo: &str, pool4: &FastSpinPool) -> Result<Vec<serde_json::Value>> {
    println!("\n==================== Track M3: End-to-End Full-Model Cross-Layer Structural Compilation ({model_repo}) ====================");
    let snap = find_hf_snapshot(model_repo)?;
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(snap.join("config.json"))?)?;
    let st = SafetensorsModel::open_hf(model_repo)?;
    let tok_bytes = std::fs::read(snap.join("tokenizer.json"))?;
    let tok = Tokenizer::from_bytes(&tok_bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    let has_bias = cfg["model_type"].as_str().unwrap_or("llama") == "qwen2";
    let nl = cfg["num_hidden_layers"].as_u64().unwrap() as usize;
    let arch = ModelArchMeta {
        model_id: model_repo.to_string(),
        source_sha256: st.file_sha256(),
        hidden_size: cfg["hidden_size"].as_u64().unwrap() as usize,
        intermediate_size: cfg["intermediate_size"].as_u64().unwrap() as usize,
        num_hidden_layers: nl,
        num_attention_heads: cfg["num_attention_heads"].as_u64().unwrap() as usize,
        num_key_value_heads: cfg["num_key_value_heads"].as_u64().unwrap() as usize,
        vocab_size: cfg["vocab_size"].as_u64().unwrap() as usize,
        rms_norm_eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5),
        rope_theta: cfg["rope_theta"].as_f64().unwrap_or(10000.0),
        tie_word_embeddings: cfg["tie_word_embeddings"].as_bool().unwrap_or(true),
        bos_token_id: cfg["bos_token_id"].as_u64().unwrap_or(1) as u32,
        eos_token_id: cfg["eos_token_id"].as_u64().unwrap_or(2) as u32,
    };

    let h_dim = arch.hidden_size;
    let inter = arch.intermediate_size;
    let n_heads = arch.num_attention_heads;
    let n_kv = arch.num_key_value_heads;
    let head_dim = h_dim / n_heads;
    let kv_dim = n_kv * head_dim;
    let gqa = n_heads / n_kv;
    let eps = arch.rms_norm_eps as f32;
    let half = head_dim / 2;
    let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
    let (rope_cos, rope_sin) = precompute_rope(&arch, 512);

    // Load embed, lm_head, norms, and Q4 attention projections ONCE (MLP accounts for ~75% of all layer params!)
    let emb_m = st.load_matrix_2d("model.embed_tokens.weight")?;
    let emb_q4 = quantize_q4_mse(&emb_m);
    let embed_f16: Vec<f16> = emb_q4.dequantize().into_iter().map(f16::from_f32).collect();
    let lm_head = Q4Repack4x32::from_q4(&emb_q4);
    let final_norm = st.load_vec_1d("model.norm.weight")?;
    let emb_bytes = lm_head.bytes() + final_norm.len() * 4;
    drop(emb_m);
    drop(emb_q4);

    struct AttnOnly {
        in_n: Vec<f32>, po_n: Vec<f32>,
        q: Q4Repack4x32, k: Q4Repack4x32, v: Q4Repack4x32, o: Q4Repack4x32,
        qb: Option<Vec<f32>>, kb: Option<Vec<f32>>, vb: Option<Vec<f32>>,
    }
    let mut attns = Vec::with_capacity(nl);
    let mut gates_f32 = Vec::with_capacity(nl);
    let mut ups_f32 = Vec::with_capacity(nl);
    let mut downs_f32 = Vec::with_capacity(nl);
    let mut attn_bytes = 0usize;

    for l in 0..nl {
        let in_n = st.load_vec_1d(&format!("model.layers.{l}.input_layernorm.weight"))?;
        let po_n = st.load_vec_1d(&format!("model.layers.{l}.post_attention_layernorm.weight"))?;
        let q = Q4Repack4x32::from_q4(&quantize_q4_mse(&st.load_matrix_2d(&format!("model.layers.{l}.self_attn.q_proj.weight"))?));
        let k = Q4Repack4x32::from_q4(&quantize_q4_mse(&st.load_matrix_2d(&format!("model.layers.{l}.self_attn.k_proj.weight"))?));
        let v = Q4Repack4x32::from_q4(&quantize_q4_mse(&st.load_matrix_2d(&format!("model.layers.{l}.self_attn.v_proj.weight"))?));
        let o = Q4Repack4x32::from_q4(&quantize_q4_mse(&st.load_matrix_2d(&format!("model.layers.{l}.self_attn.o_proj.weight"))?));
        attn_bytes += q.bytes() + k.bytes() + v.bytes() + o.bytes() + (in_n.len() + po_n.len()) * 4;
        let qb = if has_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.q_proj.bias"))?) } else { None };
        let kb = if has_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.k_proj.bias"))?) } else { None };
        let vb = if has_bias { Some(st.load_vec_1d(&format!("model.layers.{l}.self_attn.v_proj.bias"))?) } else { None };
        attns.push(AttnOnly { in_n, po_n, q, k, v, o, qb, kb, vb });
        gates_f32.push(st.load_matrix_2d(&format!("model.layers.{l}.mlp.gate_proj.weight"))?);
        ups_f32.push(st.load_matrix_2d(&format!("model.layers.{l}.mlp.up_proj.weight"))?);
        downs_f32.push(st.load_matrix_2d(&format!("model.layers.{l}.mlp.down_proj.weight"))?);
    }

    // Collect REAL calibration MLP inputs (post-norm `xn` and post-SwiGLU `gate`) across all layers!
    let mut cal_mlp_in: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nl];
    let mut cal_down_in: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nl];
    let mut q8_h = PreparedAct::new(h_dim);
    let mut x = vec![0.0f32; h_dim];
    let mut xn = vec![0.0f32; h_dim];
    let mut qv = vec![0.0f32; h_dim];
    let mut kv_v = vec![0.0f32; kv_dim];
    let mut vv = vec![0.0f32; kv_dim];
    let mut ao = vec![0.0f32; h_dim];
    let mut oo = vec![0.0f32; h_dim];
    let mut gv = vec![0.0f32; inter];
    let mut uv = vec![0.0f32; inter];
    let mut dv = vec![0.0f32; h_dim];
    let mut scores = vec![0.0f32; 256];

    for (_, text) in calibration_texts().iter().take(6) {
        let ids: Vec<u32> = tok.encode(*text, true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().take(24).copied().collect();
        let mut kv = KvCache::new(&arch);
        for (pos, &tid) in ids.iter().enumerate() {
            let row = (tid as usize).min(arch.vocab_size - 1);
            for i in 0..h_dim { x[i] = embed_f16[row * h_dim + i].to_f32(); }
            let cr = &rope_cos[pos * half..(pos + 1) * half];
            let sr = &rope_sin[pos * half..(pos + 1) * half];
            let slen = pos + 1;
            for l in 0..nl {
                rms_norm(&x, &attns[l].in_n, eps, &mut xn);
                q8_h.prepare_q8(&xn);
                attns[l].q.matvec_pool(&q8_h, &mut qv, pool4);
                attns[l].k.matvec_pool(&q8_h, &mut kv_v, pool4);
                attns[l].v.matvec_pool(&q8_h, &mut vv, pool4);
                if let Some(ref b) = attns[l].qb { for i in 0..h_dim { qv[i] += b[i]; } }
                if let Some(ref b) = attns[l].kb { for i in 0..kv_dim { kv_v[i] += b[i]; } }
                if let Some(ref b) = attns[l].vb { for i in 0..kv_dim { vv[i] += b[i]; } }
                apply_rope(&mut qv, n_heads, head_dim, cr, sr);
                apply_rope(&mut kv_v, n_kv, head_dim, cr, sr);
                kv.k[l].extend_from_slice(&kv_v);
                kv.v[l].extend_from_slice(&vv);
                ao.fill(0.0);
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &qv[h * head_dim..(h + 1) * head_dim];
                    let mut ms = f32::NEG_INFINITY;
                    for s in 0..slen {
                        let kh = &kv.k[l][s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                        let sc = dot_f32_avx2(qh, kh) * inv_sqrt_d;
                        scores[s] = sc;
                        if sc > ms { ms = sc; }
                    }
                    let mut se = 0.0f32;
                    for s in 0..slen { let e = (scores[s] - ms).exp(); scores[s] = e; se += e; }
                    let ie = 1.0 / se;
                    let oh = &mut ao[h * head_dim..(h + 1) * head_dim];
                    for s in 0..slen {
                        let vh = &kv.v[l][s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                        axpy_f32_avx2(oh, vh, scores[s] * ie);
                    }
                }
                q8_h.prepare_q8(&ao);
                attns[l].o.matvec_pool(&q8_h, &mut oo, pool4);
                for i in 0..h_dim { x[i] += oo[i]; }

                rms_norm(&x, &attns[l].po_n, eps, &mut xn);
                cal_mlp_in[l].push(xn.clone());
                matvec_f32_avx2(&gates_f32[l], &xn, &mut gv, true);
                matvec_f32_avx2(&ups_f32[l], &xn, &mut uv, true);
                for i in 0..inter { let g = gv[i]; gv[i] = (g / (1.0 + (-g).exp())) * uv[i]; }
                cal_down_in[l].push(gv.clone());
                matvec_f32_avx2(&downs_f32[l], &gv, &mut dv, true);
                for i in 0..h_dim { x[i] += dv[i]; }
            }
        }
    }

    // Helper: evaluate full-model held-out PPL & 32-token decode speed with pluggable MLP executors!
    enum MlpImpl {
        IndepQ4(Vec<(Q4Repack4x32, Q4Repack4x32, Q4Repack4x32)>),
        Structural {
            g_groups: Vec<StructuralGroupRuntime>, g_loc: Vec<(usize, usize)>,
            u_groups: Vec<StructuralGroupRuntime>, u_loc: Vec<(usize, usize)>,
            d_groups: Vec<StructuralGroupRuntime>, d_loc: Vec<(usize, usize)>,
        },
    }

    let eval_model = |mlp: &MlpImpl| -> Result<(f64, f64)> {
        let mut total_nll = 0.0f64;
        let mut total_tok = 0usize;
        let mut q8_h = PreparedAct::new(h_dim);
        let mut q8_i = PreparedAct::new(inter);
        let mut x = vec![0.0f32; h_dim];
        let mut xn = vec![0.0f32; h_dim];
        let mut qv = vec![0.0f32; h_dim];
        let mut kv_v = vec![0.0f32; kv_dim];
        let mut vv = vec![0.0f32; kv_dim];
        let mut ao = vec![0.0f32; h_dim];
        let mut oo = vec![0.0f32; h_dim];
        let mut gv = vec![0.0f32; inter];
        let mut uv = vec![0.0f32; inter];
        let mut dv = vec![0.0f32; h_dim];
        let mut logits = vec![0.0f32; arch.vocab_size];
        let mut scores = vec![0.0f32; 256];

        let mut run_tok = |tid: u32, pos: usize, kv: &mut KvCache, logits: &mut [f32]| {
            let row = (tid as usize).min(arch.vocab_size - 1);
            for i in 0..h_dim { x[i] = embed_f16[row * h_dim + i].to_f32(); }
            let cr = &rope_cos[pos * half..(pos + 1) * half];
            let sr = &rope_sin[pos * half..(pos + 1) * half];
            let slen = pos + 1;
            for l in 0..nl {
                rms_norm(&x, &attns[l].in_n, eps, &mut xn);
                q8_h.prepare_q8(&xn);
                attns[l].q.matvec_pool(&q8_h, &mut qv, pool4);
                attns[l].k.matvec_pool(&q8_h, &mut kv_v, pool4);
                attns[l].v.matvec_pool(&q8_h, &mut vv, pool4);
                if let Some(ref b) = attns[l].qb { for i in 0..h_dim { qv[i] += b[i]; } }
                if let Some(ref b) = attns[l].kb { for i in 0..kv_dim { kv_v[i] += b[i]; } }
                if let Some(ref b) = attns[l].vb { for i in 0..kv_dim { vv[i] += b[i]; } }
                apply_rope(&mut qv, n_heads, head_dim, cr, sr);
                apply_rope(&mut kv_v, n_kv, head_dim, cr, sr);
                kv.k[l].extend_from_slice(&kv_v);
                kv.v[l].extend_from_slice(&vv);
                ao.fill(0.0);
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &qv[h * head_dim..(h + 1) * head_dim];
                    let mut ms = f32::NEG_INFINITY;
                    for s in 0..slen {
                        let kh = &kv.k[l][s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                        let sc = dot_f32_avx2(qh, kh) * inv_sqrt_d;
                        scores[s] = sc;
                        if sc > ms { ms = sc; }
                    }
                    let mut se = 0.0f32;
                    for s in 0..slen { let e = (scores[s] - ms).exp(); scores[s] = e; se += e; }
                    let ie = 1.0 / se;
                    let oh = &mut ao[h * head_dim..(h + 1) * head_dim];
                    for s in 0..slen {
                        let vh = &kv.v[l][s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                        axpy_f32_avx2(oh, vh, scores[s] * ie);
                    }
                }
                q8_h.prepare_q8(&ao);
                attns[l].o.matvec_pool(&q8_h, &mut oo, pool4);
                for i in 0..h_dim { x[i] += oo[i]; }

                rms_norm(&x, &attns[l].po_n, eps, &mut xn);
                match mlp {
                    MlpImpl::IndepQ4(v) => {
                        q8_h.prepare_q8(&xn);
                        v[l].0.matvec_pool(&q8_h, &mut gv, pool4);
                        v[l].1.matvec_pool(&q8_h, &mut uv, pool4);
                        for i in 0..inter { let g = gv[i]; gv[i] = (g / (1.0 + (-g).exp())) * uv[i]; }
                        q8_i.prepare_q8(&gv);
                        v[l].2.matvec_pool(&q8_i, &mut dv, pool4);
                    }
                    MlpImpl::Structural { g_groups, g_loc, u_groups, u_loc, d_groups, d_loc } => {
                        let (gg, gm) = g_loc[l];
                        let (ug, um) = u_loc[l];
                        let (dg, dm) = d_loc[l];
                        g_groups[gg].exec_member(gm, &xn, &mut gv, pool4);
                        u_groups[ug].exec_member(um, &xn, &mut uv, pool4);
                        for i in 0..inter { let g = gv[i]; gv[i] = (g / (1.0 + (-g).exp())) * uv[i]; }
                        d_groups[dg].exec_member(dm, &gv, &mut dv, pool4);
                    }
                }
                for i in 0..h_dim { x[i] += dv[i]; }
            }
            rms_norm(&x, &final_norm, eps, &mut xn);
            q8_h.prepare_q8(&xn);
            lm_head.matvec_pool(&q8_h, logits, pool4);
        };

        for (_, text) in heldout_ppl_passages() {
            let enc = tok.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
            let ids = enc.get_ids();
            let mut kv = KvCache::new(&arch);
            for pos in 0..(ids.len() - 1) {
                run_tok(ids[pos], pos, &mut kv, &mut logits);
                let ml = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut sum = 0.0f64;
                for &v in &logits { sum += ((v as f64) - ml).exp(); }
                total_nll += (ml + sum.ln()) - logits[ids[pos + 1] as usize] as f64;
                total_tok += 1;
            }
        }
        let ppl = (total_nll / total_tok as f64).exp();

        // Decode speed (24 tokens after 16-token prompt)
        let mut kv = KvCache::new(&arch);
        let pids: Vec<u32> = tok.encode("Photosynthesis is the biochemical process by which plants convert light energy:", true)
            .map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        for (p, &tid) in pids.iter().enumerate() { run_tok(tid, p, &mut kv, &mut logits); }
        let mut nxt = argmax_f32(&logits);
        let td = Instant::now();
        let gen_n = 24usize;
        for step in 0..gen_n {
            run_tok(nxt, pids.len() + step, &mut kv, &mut logits);
            nxt = argmax_f32(&logits);
        }
        let dec_tps = gen_n as f64 / td.elapsed().as_secs_f64().max(1e-9);
        Ok((ppl, dec_tps))
    };

    let mlp_orig_params = nl * 3 * inter * h_dim;
    let total_params = nl * (2 * h_dim * h_dim + 2 * kv_dim * h_dim + 3 * inter * h_dim) + arch.vocab_size * h_dim;
    let mut rows_out = Vec::new();

    // 1. Independent Q4_0_MSE baseline
    let q4_mlps: Vec<_> = (0..nl)
        .map(|l| (
            Q4Repack4x32::from_q4(&quantize_q4_mse(&gates_f32[l])),
            Q4Repack4x32::from_q4(&quantize_q4_mse(&ups_f32[l])),
            Q4Repack4x32::from_q4(&quantize_q4_mse(&downs_f32[l])),
        ))
        .collect();
    let q4_mlp_bytes: usize = q4_mlps.iter().map(|(g, u, d)| g.bytes() + u.bytes() + d.bytes()).sum();
    let (ppl_q4, tps_q4) = eval_model(&MlpImpl::IndepQ4(q4_mlps))?;
    let tot_q4 = emb_bytes + attn_bytes + q4_mlp_bytes;
    println!(
        "  [E2E {model_repo}] {:<34} | MLP_bpw={:.2} | Tot_bpw={:.2} | Tot={:>6.1}M | 4T={:>5.1} t/s | PPL={:.3}",
        "indep_q4_repack_baseline",
        (q4_mlp_bytes * 8) as f64 / mlp_orig_params as f64,
        (tot_q4 * 8) as f64 / total_params as f64,
        tot_q4 as f64 / 1048576.0, tps_q4, ppl_q4
    );
    rows_out.push(serde_json::json!({
        "model": model_repo, "label": "indep_q4_repack_baseline", "grouping": "independent",
        "mlp_bytes": q4_mlp_bytes, "mlp_eff_bpw": (q4_mlp_bytes * 8) as f64 / mlp_orig_params as f64,
        "total_bytes": tot_q4, "total_eff_bpw": (tot_q4 * 8) as f64 / total_params as f64,
        "decode_4t_tps": tps_q4, "heldout_ppl": ppl_q4, "param_reduction_pct": 0.0,
    }));

    // 2. Cross-Layer Structural MLP Compilation sweeps (Adjacent groups vs Functional clusters, 30%/50%/70% structural reduction!)
    // Use `BasisSharing` (W ≈ U_g V_i) & `MoeSvd` (W ≈ U_i V_g) & `TuckerUvc` (W ≈ U_g C_i V_g)
    // grouped across 4 layers per group (8 groups for 32L, 7 groups for 28L)!
    let group_sz = 4usize;
    let n_groups = nl / group_sz;
    let adj_groups: Vec<Vec<usize>> = (0..n_groups).map(|g| (g * group_sz..(g + 1) * group_sz).collect()).collect();
    // Compiler-discovered functional clusters on `gate_proj` using real calibration activations!
    let probe_xs: Vec<Vec<f32>> = cal_mlp_in[nl / 2].iter().take(16).cloned().collect();
    let (func_groups, func_cos) = cluster_by_activation_outputs(&gates_f32, &probe_xs, n_groups, 0x9999);

    let align32 = |v: usize, lim: usize| -> usize { ((v.max(32) + 16) / 32 * 32).min(lim) };

    let residual_e2e = std::env::args().any(|a| a == "--residual-e2e");
    let e2e_specs: Vec<(&str, bool, StructuralKind, StructuralKind, usize, FactorQuant, FactorQuant)> = if residual_e2e {
        // Residual-Stream-Aligned Hybrid: gate/up share INPUT V_g (MoeSvd on h_dim), down shares OUTPUT U_g (BasisSharing on h_dim)!
        // NEVER shares across permutation-unaligned SwiGLU intermediate neurons!
        vec![
            ("xlayer_resalign_20_bp4_bp4", false, StructuralKind::MoeSvd, StructuralKind::BasisSharing, align32((h_dim as f64 * 0.75) as usize, h_dim), FactorQuant::Bp4G64, FactorQuant::Bp4G64),
            ("xlayer_resalign_20_bp4_bp3", false, StructuralKind::MoeSvd, StructuralKind::BasisSharing, align32((h_dim as f64 * 0.75) as usize, h_dim), FactorQuant::Bp4G64, FactorQuant::Bp3G64),
            ("xlayer_resalign_40_bp4_bp3", false, StructuralKind::MoeSvd, StructuralKind::BasisSharing, align32((h_dim as f64 * 0.55) as usize, h_dim), FactorQuant::Bp4G64, FactorQuant::Bp3G64),
        ]
    } else {
        vec![
            ("xlayer_adj_moesvd_30_bp4_bp3",  false, StructuralKind::MoeSvd,       StructuralKind::MoeSvd,       align32((h_dim as f64 * 0.62) as usize, h_dim), FactorQuant::Bp4G64, FactorQuant::Bp3G64),
            ("xlayer_adj_moesvd_50_bp4_bp3",  false, StructuralKind::MoeSvd,       StructuralKind::MoeSvd,       align32((h_dim as f64 * 0.45) as usize, h_dim), FactorQuant::Bp4G64, FactorQuant::Bp3G64),
            ("xlayer_func_moesvd_50_bp4_bp3", true,  StructuralKind::MoeSvd,       StructuralKind::MoeSvd,       align32((h_dim as f64 * 0.45) as usize, h_dim), FactorQuant::Bp4G64, FactorQuant::Bp3G64),
            ("xlayer_adj_basis_50_bp4_bp3",   false, StructuralKind::BasisSharing, StructuralKind::BasisSharing, align32((h_dim as f64 * 0.45) as usize, h_dim), FactorQuant::Bp4G64, FactorQuant::Bp3G64),
            ("xlayer_adj_moesvd_70_bp4_bp2",  false, StructuralKind::MoeSvd,       StructuralKind::MoeSvd,       align32((h_dim as f64 * 0.25) as usize, h_dim), FactorQuant::Bp4G64, FactorQuant::Bp2G64),
        ]
    };

    for (label, use_func, kind_gu, kind_dn, rh, sq, cq) in e2e_specs {
        let groups_idx = if use_func { &func_groups } else { &adj_groups };
        let compile_proj = |all_mats: &[MatrixF32], all_xs: &[Vec<Vec<f32>>], kind: StructuralKind, ru: usize, rv: usize, seed: u64| -> (Vec<StructuralGroupRuntime>, Vec<(usize, usize)>, usize, usize) {
            let mut rts = Vec::with_capacity(groups_idx.len());
            let mut loc = vec![(0usize, 0usize); nl];
            let mut bytes = 0usize;
            let mut sparams = 0usize;
            for (gi, idxs) in groups_idx.iter().enumerate() {
                let sub_m: Vec<MatrixF32> = idxs.iter().map(|&l| all_mats[l].clone()).collect();
                let mut xs_g = Vec::new();
                for &l in idxs { xs_g.extend(all_xs[l].iter().take(24).cloned()); }
                let use_white = sub_m[0].cols <= 2048; // keep fast & low-RAM on 1.5B down_proj (8960)
                let hess_opt = if use_white {
                    let mut h = HessianAccum::new(sub_m[0].cols);
                    h.add_batch(&xs_g);
                    Some(h)
                } else {
                    None
                };
                let scfg = StructuralCompileConfig {
                    kind, rank_u: ru, rank_v: rv, shared_quant: sq, core_quant: cq,
                    sparse_resid_frac: 0.0, teacher_realign: true, use_whitening: use_white, damp: 0.05,
                };
                let cg = compile_structural_group(gi, idxs, &sub_m, Some(&xs_g), hess_opt.as_ref(), scfg, seed + gi as u64);
                bytes += cg.audit.total_stored_bytes;
                sparams += cg.audit.structural_params;
                for (mi, m) in cg.members.iter().enumerate() { loc[m.orig_idx] = (gi, mi); }
                rts.push(StructuralGroupRuntime::from_compiled(&cg));
            }
            (rts, loc, bytes, sparams)
        };

        let t_comp = Instant::now();
        let (ru_gu, rv_gu) = match kind_gu {
            StructuralKind::BasisSharing => (rh.min(inter), 0),
            _ => (0, rh),
        };
        let (ru_dn, rv_dn) = match kind_dn {
            StructuralKind::BasisSharing => (rh, 0),
            _ => (0, rh.min(inter)),
        };
        let (g_groups, g_loc, gb, gp) = compile_proj(&gates_f32, &cal_mlp_in, kind_gu, ru_gu, rv_gu, 0x100);
        let (u_groups, u_loc, ub, up) = compile_proj(&ups_f32, &cal_mlp_in, kind_gu, ru_gu, rv_gu, 0x200);
        let (d_groups, d_loc, db, dp) = compile_proj(&downs_f32, &cal_down_in, kind_dn, ru_dn, rv_dn, 0x300);
        let comp_s = t_comp.elapsed().as_secs_f64();

        let mlp_bytes = gb + ub + db;
        let mlp_sparams = gp + up + dp;
        let param_red = (1.0 - mlp_sparams as f64 / mlp_orig_params as f64) * 100.0;
        let tot_bytes = emb_bytes + attn_bytes + mlp_bytes;
        let (ppl, tps) = eval_model(&MlpImpl::Structural { g_groups, g_loc, u_groups, u_loc, d_groups, d_loc })?;
        println!(
            "  [E2E {model_repo}] {:<34} | MLP_bpw={:.2} (red={:>4.1}%) | Tot_bpw={:.2} | Tot={:>6.1}M | 4T={:>5.1} t/s | PPL={:>8.3} | comp={comp_s:.1}s",
            label,
            (mlp_bytes * 8) as f64 / mlp_orig_params as f64,
            param_red,
            (tot_bytes * 8) as f64 / total_params as f64,
            tot_bytes as f64 / 1048576.0, tps, ppl
        );
        rows_out.push(serde_json::json!({
            "model": model_repo, "label": label,
            "grouping": if use_func { format!("functional_k{n_groups}_cos{func_cos:.2}") } else { format!("adjacent_g{group_sz}") },
            "kind": format!("{kind_gu:?}+{kind_dn:?}"),
            "mlp_bytes": mlp_bytes, "mlp_eff_bpw": (mlp_bytes * 8) as f64 / mlp_orig_params as f64,
            "param_reduction_pct": param_red,
            "total_bytes": tot_bytes, "total_eff_bpw": (tot_bytes * 8) as f64 / total_params as f64,
            "decode_4t_tps": tps, "heldout_ppl": ppl, "compile_s": comp_s,
        }));
    }

    Ok(rows_out)
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x { ss += v * v; }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() { out[i] = x[i] * inv * w[i]; }
}

fn apply_rope(v: &mut [f32], n_heads: usize, head_dim: usize, cos_row: &[f32], sin_row: &[f32]) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = v[base + i];
            let x1 = v[base + i + half];
            v[base + i] = x0 * cos_row[i] - x1 * sin_row[i];
            v[base + i + half] = x0 * sin_row[i] + x1 * cos_row[i];
        }
    }
}

fn main() -> Result<()> {
    let dense_only = std::env::args().any(|a| a == "--dense-only");
    let residual_e2e = std::env::args().any(|a| a == "--residual-e2e");
    let pool1 = FastSpinPool::new(1);
    let pool4 = FastSpinPool::new(4);
    let out_path = PathBuf::from("results/p3_structural.json");
    if let Some(p) = out_path.parent() { std::fs::create_dir_all(p)?; }

    let (mut group_results, mut e2e_results) = if (dense_only || residual_e2e) && out_path.is_file() {
        let prev: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out_path)?)?;
        let gr: Vec<serde_json::Value> = prev["group_experiments"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|r| residual_e2e || r["suite"].as_str() != Some("qwen15b_xlayer_16L_qproj"))
            .collect();
        let e2e: Vec<serde_json::Value> = if residual_e2e {
            prev["end_to_end_dense"].as_array().cloned().unwrap_or_default()
        } else {
            Vec::new()
        };
        println!("Loaded {} existing group rows & {} E2E rows from {}", gr.len(), e2e.len(), out_path.display());
        (gr, e2e)
    } else {
        (Vec::new(), Vec::new())
    };

    let save_ckpt = |gr: &[serde_json::Value], e2e: &[serde_json::Value]| -> Result<()> {
        let report = serde_json::json!({
            "track": "M_Global_Cross_Tensor_Structural_Compilation",
            "group_experiments": gr,
            "end_to_end_dense": e2e,
        });
        std::fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
        Ok(())
    };

    // =====================================================================
    // M1A: Granite-3.1-1B-A400M-Instruct (ALL 32 MoE experts, [1024x1024]!)
    // =====================================================================
    if !dense_only && !residual_e2e {
        let st_g = SafetensorsModel::open_hf("ibm-granite/granite-3.1-1b-a400m-instruct")?;
        let experts: Vec<MatrixF32> = (0..32)
            .map(|i| st_g.load_matrix_3d_slice("model.layers.0.block_sparse_moe.input_linear.weight", i))
            .collect::<Result<_>>()?;
        let (xs_cal, xs_eval) = make_anisotropic_activations(experts[0].cols, 64, 16, 0xA001);
        group_results.extend(run_group_suite(
            "granite_1b_moe_L0_32E",
            &experts,
            &xs_cal,
            &xs_eval,
            8,
            &[2, 4],
            &pool1,
            &pool4,
        ));
        save_ckpt(&group_results, &e2e_results)?;
    }

    // =====================================================================
    // M1B: DeepSeek-V2-Lite-Chat (ALL 64 MoE experts, [1408x2048] gate_proj!)
    // =====================================================================
    if !dense_only && !residual_e2e {
        if let Ok(st_ds) = SafetensorsModel::open_hf("deepseek-ai/DeepSeek-V2-Lite-Chat") {
            let mut gates_ds = Vec::with_capacity(64);
            for i in 0..64 {
                if let Ok(m) = st_ds.load_matrix_2d(&format!("model.layers.1.mlp.experts.{i}.gate_proj.weight")) {
                    gates_ds.push(m);
                }
            }
            if gates_ds.len() == 64 {
                let (xs_cal, xs_eval) = make_anisotropic_activations(gates_ds[0].cols, 64, 16, 0xD001);
                group_results.extend(run_group_suite(
                    "deepseek_v2_lite_L1_64E_gate",
                    &gates_ds,
                    &xs_cal,
                    &xs_eval,
                    6,
                    &[2, 4],
                    &pool1,
                    &pool4,
                ));
                save_ckpt(&group_results, &e2e_results)?;
            }
        }
    }

    // =====================================================================
    // M2: Dense Cross-Layer Subspace Discovery (Qwen2.5-1.5B 16L q_proj!)
    // =====================================================================
    if !residual_e2e {
        let st_15 = SafetensorsModel::open_hf("Qwen/Qwen2.5-1.5B-Instruct")?;
        let q_layers: Vec<MatrixF32> = (4..20)
            .map(|l| st_15.load_matrix_2d(&format!("model.layers.{l}.self_attn.q_proj.weight")))
            .collect::<Result<_>>()?;
        let (xs_cal, xs_eval) = make_anisotropic_activations(1536, 64, 16, 0xB001);
        group_results.extend(run_group_suite(
            "qwen15b_xlayer_16L_qproj",
            &q_layers,
            &xs_cal,
            &xs_eval,
            1,
            &[2, 4],
            &pool1,
            &pool4,
        ));
        save_ckpt(&group_results, &e2e_results)?;
    }

    // =====================================================================
    // M3: End-to-End Full-Model Perplexity & Direct Factored Decode Speed (SmolLM2-360M & Qwen2.5-1.5B!)
    // =====================================================================
    e2e_results.extend(run_end_to_end_dense_structural("HuggingFaceTB/SmolLM2-360M-Instruct", &pool4)?);
    save_ckpt(&group_results, &e2e_results)?;
    e2e_results.extend(run_end_to_end_dense_structural("Qwen/Qwen2.5-1.5B-Instruct", &pool4)?);
    save_ckpt(&group_results, &e2e_results)?;

    println!("\nWrote {}", out_path.display());
    Ok(())
}
