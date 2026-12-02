use anyhow::Result;
use clap::{Parser, Subcommand};
use model_compiler::analyzer::{analyze_matrix, compare_matrices};
use model_compiler::exp_a_arith::{compile_arith_program, validate_exact_integer};
use model_compiler::exp_b_dict::{
    AqlmDict2x8D8, ExactDictD2, VqDict1x8D4, VqDict2x4Simd, audit_exact_dict_d4,
};
use model_compiler::exp_c_bitplane::{BitplaneFpMatrix, BitplaneMatrix};
use model_compiler::exp_d_factor::{LowRankQ4, MoeBaseDelta, SparsePlusLowRank};
use model_compiler::exp_e_superopt::{
    BackendKind, CandidateCost, EntropyQ4Huffman, EntropyQ4Zstd, OptObjective, select_winner,
};
use model_compiler::format::{LatentPackage, bundle_standalone_executable};
use model_compiler::weights::{
    MatrixF32, MatrixQ4, SafetensorsModel, compute_error, load_spec, representative_matrix_specs,
};
use model_runtime::baselines::{
    Q4Interleaved, dequantize_fp_to_f32, matmul_q4_q8_avx2, matvec_f32_avx2, matvec_f32_scalar,
    matvec_latent0_q4, matvec_q4_f32_avx2, matvec_q4_q8_avx2, matvec_q4_scalar, quantize_act_to_fp,
};
use model_runtime::exec_a::{NativeArithLib, exec_arith_ir_interp};
use model_runtime::exec_b::{
    exec_aqlm_2x8_d8, exec_exact_dict_d2, exec_vq_1x8_d4, exec_vq_2x4_simd_avx2,
};
use model_runtime::exec_c::{
    exec_bitplane_avx2_i8_fast, exec_bitplane_avx2_i16_exact, exec_bitplane_fp_exact,
    exec_bitplane_scalar_f32,
};
use model_runtime::exec_d::{LowRankRuntime, SparseLowRankRuntime};
use model_runtime::exec_e::{CompiledMatrix, exec_entropy_q4_huffman, exec_entropy_q4_zstd};
use model_runtime::llm::{
    CapturedActivations, CompileProfile, KvCache, compile_smollm2_to_latent, load_fp32_smollm2,
    load_latent_model, process_rss_bytes,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "latent-bench", about = "Latent0 Weight-Aware Model Compiler Benchmark Suite")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run §4 weight structure analysis on representative matrices + random controls + MoE/cross-layer
    Analyze {
        #[arg(long, default_value = "results/weight_analysis.json")]
        out: PathBuf,
    },
    /// Run §3 fair baselines across representative matrices (batch 1/4/16, 1T/MT, warm/cold)
    BenchBaselines {
        #[arg(long, default_value = "results/baselines.json")]
        out: PathBuf,
    },
    /// Run §5 Experiment A (native arithmetic synthesis, CSE, IR interp vs compiled C .so, I-cache cliff)
    BenchExpA {
        #[arg(long, default_value = "results/exp_a.json")]
        out: PathBuf,
    },
    /// Run §6 Experiment B (exact d=2/d=4 dictionaries, Huffman, VQ 1x8, SIMD VQ 2x4, AQLM 2x8)
    BenchExpB {
        #[arg(long, default_value = "results/exp_b.json")]
        out: PathBuf,
    },
    /// Run §7 Experiment C (bitplane LUT: scalar f32, exact i16 AVX2, fast i8 AVX2 Q4/Q3/Q2, exact F_P)
    BenchExpC {
        #[arg(long, default_value = "results/exp_c.json")]
        out: PathBuf,
    },
    /// Run §8 Experiment D (quantized low-rank SVD, sparse+low-rank, MoE base+delta)
    BenchExpD {
        #[arg(long, default_value = "results/exp_d.json")]
        out: PathBuf,
    },
    /// Run §9 Experiment E (exact entropy-coded Q4 + real-activation error + empirical superoptimizer)
    BenchExpE {
        #[arg(long, default_value = "results/exp_e.json")]
        out: PathBuf,
    },
    /// Run §§10-13 full SmolLM2-135M end-to-end compilation, decode/prefill, held-out perplexity, and standalone binary demo
    BenchFullModel {
        #[arg(long, default_value = "results/full_model.json")]
        out: PathBuf,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BenchRow {
    backend: String,
    matrix: String,
    rows: usize,
    cols: usize,
    batch: usize,
    threads: usize,
    cache_mode: String,
    bytes: usize,
    bits_per_weight: f64,
    median_us: f64,
    p95_us: f64,
    cv_pct: f64,
    eff_bw_gbs: f64,
    eff_gops: f64,
    rel_l2_vs_fp32: f64,
    rel_l2_vs_q4: f64,
    max_abs_vs_q4: f64,
    classification: String,
}

fn flush_caches(thrash: &mut [u8]) {
    let mut acc = 0u8;
    for i in (0..thrash.len()).step_by(64) {
        thrash[i] = thrash[i].wrapping_add(1);
        acc = acc.wrapping_add(thrash[i]);
    }
    black_box(acc);
}

fn time_fn<F: FnMut()>(
    mut f: F,
    reps: usize,
    warmup: usize,
    cold: bool,
    thrash: &mut [u8],
) -> (f64, f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut times_us = Vec::with_capacity(reps);
    for _ in 0..reps {
        if cold {
            flush_caches(thrash);
        }
        let t0 = Instant::now();
        f();
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    let med = times_us[times_us.len() / 2];
    let p95 = times_us[((times_us.len() as f64 * 0.95) as usize).min(times_us.len() - 1)];
    let mean = times_us.iter().sum::<f64>() / times_us.len() as f64;
    let var = times_us.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / times_us.len() as f64;
    let cv = if mean > 0.0 { 100.0 * var.sqrt() / mean } else { 0.0 };
    (med, p95, cv)
}

fn make_input(cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..cols).map(|_| rng.random_range(-1.5f32..1.5f32)).collect()
}

fn slice_matrix(m: &MatrixF32, rows: usize, cols: usize, tag: &str) -> MatrixF32 {
    let r = rows.min(m.rows);
    let c = cols.min(m.cols);
    let mut data = Vec::with_capacity(r * c);
    for i in 0..r {
        data.extend_from_slice(&m.data[i * m.cols..i * m.cols + c]);
    }
    MatrixF32 {
        name: tag.to_string(),
        model_id: m.model_id.clone(),
        rows: r,
        cols: c,
        data,
        sha256: String::new(),
    }
}

fn run_analyze(out: PathBuf) -> Result<()> {
    let specs = representative_matrix_specs();
    let mut analyses = Vec::new();

    println!(
        "{:<24} {:>11} {:>6} {:>6} {:>7} {:>7} {:>8} {:>8} {:>9}",
        "Matrix", "Shape", "H(Q4)", "Zero%", "ZstdQ4", "ZstdCtrl", "U4/Ctrl", "BF16Rat", "SVD@25%"
    );
    println!("{}", "-".repeat(100));

    for spec in &specs {
        let m = load_spec(spec)?;
        let q4 = MatrixQ4::quantize_f32(&m);
        let a = analyze_matrix(&m, &q4);
        let r4 = a.repetitions.iter().find(|r| r.block_len == 4).unwrap();
        println!(
            "{:<24} {:>5}x{:<5} {:>6.3} {:>5.1}% {:>6.3}x {:>7.3}x {:>+7.2}% {:>7.3}x {:>8.1}%",
            a.name,
            a.rows,
            a.cols,
            a.q4_shannon_entropy_bits,
            a.q4_zero_freq * 100.0,
            a.codecs.zstd_split_ratio,
            a.codecs.ctrl_zstd_split_ratio,
            r4.excess_duplication_vs_random * 100.0,
            a.codecs.zstd_bf16_split_ratio,
            a.svd.energy_at_25pct_rank * 100.0,
        );
        analyses.push(a);
    }

    let mut cross = Vec::new();
    let smol = SafetensorsModel::open_hf("HuggingFaceTB/SmolLM2-135M-Instruct")?;
    let l0_q = smol.load_matrix_2d("model.layers.0.self_attn.q_proj.weight")?;
    let l1_q = smol.load_matrix_2d("model.layers.1.self_attn.q_proj.weight")?;
    let l15_q = smol.load_matrix_2d("model.layers.15.self_attn.q_proj.weight")?;
    let l15_gate = smol.load_matrix_2d("model.layers.15.mlp.gate_proj.weight")?;
    let l15_up = smol.load_matrix_2d("model.layers.15.mlp.up_proj.weight")?;
    cross.push(compare_matrices("smol135m_L0_vs_L1_q_proj", &l0_q, &l1_q));
    cross.push(compare_matrices("smol135m_L0_vs_L15_q_proj", &l0_q, &l15_q));
    cross.push(compare_matrices("smol135m_L15_gate_vs_up", &l15_gate, &l15_up));

    let granite = SafetensorsModel::open_hf("ibm-granite/granite-3.1-1b-a400m-instruct")?;
    let e0 = granite.load_matrix_3d_slice("model.layers.0.block_sparse_moe.input_linear.weight", 0)?;
    let e1 = granite.load_matrix_3d_slice("model.layers.0.block_sparse_moe.input_linear.weight", 1)?;
    let e7 = granite.load_matrix_3d_slice("model.layers.0.block_sparse_moe.input_linear.weight", 7)?;
    let e12_0 = granite.load_matrix_3d_slice("model.layers.12.block_sparse_moe.input_linear.weight", 0)?;
    let e12_1 = granite.load_matrix_3d_slice("model.layers.12.block_sparse_moe.input_linear.weight", 1)?;
    cross.push(compare_matrices("granite1b_L0_moe_in_e0_vs_e1", &e0, &e1));
    cross.push(compare_matrices("granite1b_L0_moe_in_e0_vs_e7", &e0, &e7));
    cross.push(compare_matrices("granite1b_L12_moe_in_e0_vs_e1", &e12_0, &e12_1));

    let mut experts: Vec<MatrixF32> = Vec::with_capacity(32);
    for ei in 0..32 {
        experts.push(granite.load_matrix_3d_slice("model.layers.0.block_sparse_moe.input_linear.weight", ei)?);
    }
    let n_elem = experts[0].data.len();
    let mut mean_e = vec![0.0f64; n_elem];
    for e in &experts {
        for (i, &v) in e.data.iter().enumerate() {
            mean_e[i] += v as f64 / 32.0;
        }
    }
    let mut res_e = 0.0f64;
    let mut tot_e = 0.0f64;
    for e in &experts {
        for (i, &v) in e.data.iter().enumerate() {
            let d = v as f64 - mean_e[i];
            res_e += d * d;
            tot_e += (v as f64) * (v as f64);
        }
    }
    let moe32_res_ratio = (res_e / tot_e).sqrt();

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    let report = serde_json::json!({
        "matrices": analyses,
        "cross_similarity": cross,
        "granite_L0_32expert_mean_residual_l2_ratio": moe32_res_ratio,
        "granite_L0_32expert_variance_explained_pct": (1.0 - res_e / tot_e) * 100.0,
    });
    std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

fn run_bench_baselines(out: PathBuf) -> Result<()> {
    let specs = representative_matrix_specs();
    let chosen_tags = [
        "smol135m_L0_v_proj",
        "smol135m_L15_q_proj",
        "smol135m_L15_gate_proj",
        "smol135m_L15_down_proj",
        "granite1b_L0_moe_in_e0",
        "smol135m_lm_head",
    ];
    let mut thrash = vec![0u8; 32 * 1024 * 1024];
    let mut rows_out = Vec::new();
    let n_threads = rayon::current_num_threads();

    for tag in chosen_tags {
        let spec = specs.iter().find(|s| s.tag == tag).unwrap();
        let m = load_spec(spec)?;
        let q4 = MatrixQ4::quantize_f32(&m);
        let q4i = Q4Interleaved::from_q4(&q4);
        let (l0_q4, l0_rf) = MatrixQ4::to_latent0_q4(&m)?;

        let x = make_input(m.cols, 0xBEEF);
        let x_fp = quantize_act_to_fp(&x, 20);
        let mut y_fp32_ref = vec![0.0f32; m.rows];
        matvec_f32_scalar(&m, &x, &mut y_fp32_ref);
        let mut y_q4_ref = vec![0.0f32; m.rows];
        matvec_q4_scalar(&q4, &x, &mut y_q4_ref);

        let is_huge = m.rows * m.cols > 10_000_000;
        let reps_warm = if is_huge { 15 } else { 80 };
        let reps_cold = if is_huge { 7 } else { 25 };

        let flops_b1 = 2.0 * (m.rows * m.cols) as f64;
        let f32_bytes = m.rows * m.cols * 4;
        let q4_bytes = q4i.bytes();
        let l0_bytes = latent0_kernel::q4::q4_region_payload_bytes(m.rows, m.cols);

        let mut record = |backend: &str,
                          batch: usize,
                          threads: usize,
                          cache_mode: &str,
                          bytes: usize,
                          med: f64,
                          p95: f64,
                          cv: f64,
                          y_cand: &[f32],
                          cls: &str| {
            let e_fp = compute_error(&y_fp32_ref, y_cand);
            let e_q4 = compute_error(&y_q4_ref, y_cand);
            let bw = (bytes as f64) / (med * 1e-6) / 1e9;
            let gops = (flops_b1 * batch as f64) / (med * 1e-6) / 1e9;
            rows_out.push(BenchRow {
                backend: backend.into(),
                matrix: m.name.clone(),
                rows: m.rows,
                cols: m.cols,
                batch,
                threads,
                cache_mode: cache_mode.into(),
                bytes,
                bits_per_weight: (bytes * 8) as f64 / (m.rows * m.cols) as f64,
                median_us: med,
                p95_us: p95,
                cv_pct: cv,
                eff_bw_gbs: bw,
                eff_gops: gops,
                rel_l2_vs_fp32: e_fp.rel_l2,
                rel_l2_vs_q4: e_q4.rel_l2,
                max_abs_vs_q4: e_q4.max_abs_err,
                classification: cls.into(),
            });
        };

        let mut y = vec![0.0f32; m.rows];
        let (med, p95, cv) = time_fn(|| matvec_f32_scalar(&m, black_box(&x), black_box(&mut y)), if is_huge { 5 } else { 30 }, 2, false, &mut thrash);
        record("fp32_scalar", 1, 1, "warm", f32_bytes, med, p95, cv, &y, "EXACT_FP32");
        let (med, p95, cv) = time_fn(|| matvec_f32_avx2(&m, black_box(&x), black_box(&mut y), false), reps_warm, 5, false, &mut thrash);
        record("fp32_avx2", 1, 1, "warm", f32_bytes, med, p95, cv, &y, "NUM_EQUIV_FP32");
        let (med, p95, cv) = time_fn(|| matvec_f32_avx2(&m, black_box(&x), black_box(&mut y), true), reps_warm, 5, false, &mut thrash);
        record("fp32_avx2_mt", 1, n_threads, "warm", f32_bytes, med, p95, cv, &y, "NUM_EQUIV_FP32");
        let (med, p95, cv) = time_fn(|| matvec_q4_scalar(&q4, black_box(&x), black_box(&mut y)), if is_huge { 5 } else { 30 }, 2, false, &mut thrash);
        record("q4_0_scalar", 1, 1, "warm", q4_bytes, med, p95, cv, &y, "EXACT_Q4");
        let (med, p95, cv) = time_fn(|| matvec_q4_f32_avx2(&q4i, black_box(&x), black_box(&mut y), false), reps_warm, 5, false, &mut thrash);
        record("q4_0_f32_avx2", 1, 1, "warm", q4_bytes, med, p95, cv, &y, "NUM_EQUIV_Q4");
        let (med, p95, cv) = time_fn(|| matvec_q4_f32_avx2(&q4i, black_box(&x), black_box(&mut y), false), reps_cold, 2, true, &mut thrash);
        record("q4_0_f32_avx2", 1, 1, "cold", q4_bytes, med, p95, cv, &y, "NUM_EQUIV_Q4");
        let (med, p95, cv) = time_fn(|| matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), false), reps_warm, 5, false, &mut thrash);
        record("q4_0_q8_0_avx2", 1, 1, "warm", q4_bytes, med, p95, cv, &y, "APPROX_ACT_Q8");
        let (med, p95, cv) = time_fn(|| matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), false), reps_cold, 2, true, &mut thrash);
        record("q4_0_q8_0_avx2", 1, 1, "cold", q4_bytes, med, p95, cv, &y, "APPROX_ACT_Q8");
        let (med, p95, cv) = time_fn(|| matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), true), reps_warm, 5, false, &mut thrash);
        record("q4_0_q8_0_avx2_mt", 1, n_threads, "warm", q4_bytes, med, p95, cv, &y, "APPROX_ACT_Q8");
        if !is_huge {
            for &batch in &[4usize, 16] {
                let x_vecs: Vec<Vec<f32>> = (0..batch).map(|i| make_input(m.cols, 0xBEEF + i as u64)).collect();
                let x_refs: Vec<&[f32]> = x_vecs.iter().map(|v| v.as_slice()).collect();
                let mut ys = vec![vec![0.0f32; m.rows]; batch];
                let (med, p95, cv) = time_fn(|| matmul_q4_q8_avx2(&q4i, black_box(&x_refs), black_box(&mut ys), false), 30, 3, false, &mut thrash);
                record("q4_0_q8_0_avx2", batch, 1, "warm", q4_bytes, med, p95, cv, &ys[0], "APPROX_ACT_Q8");
            }
        }
        let mut y_fp_out = Vec::new();
        let (med, p95, cv) = time_fn(|| { y_fp_out = matvec_latent0_q4(&l0_q4, black_box(&x_fp)); black_box(&y_fp_out); }, if is_huge { 10 } else { 40 }, 3, false, &mut thrash);
        let y_l0_f32 = dequantize_fp_to_f32(&y_fp_out, &l0_rf, 20);
        record("latent0_q4_fp_avx2", 1, n_threads, "warm", l0_bytes, med, p95, cv, &y_l0_f32, "EXACT_FP_Q4G32");
    }

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&rows_out)?)?;
    println!("Wrote {}", out.display());
    Ok(())
}

/// §5 Experiment A: Native arithmetic synthesis + CSE + I-cache scaling cliff.
fn run_bench_exp_a(out: PathBuf) -> Result<()> {
    let smol = SafetensorsModel::open_hf("HuggingFaceTB/SmolLM2-135M-Instruct")?;
    let q_proj = smol.load_matrix_2d("model.layers.0.self_attn.q_proj.weight")?;
    let v_proj = smol.load_matrix_2d("model.layers.0.self_attn.v_proj.weight")?;

    // Sweep tile sizes from L1i-resident (32x32) past L1i (64x64, 128x128) to real layer (192x576)!
    let cases = [
        ("L0_q_32x32", slice_matrix(&q_proj, 32, 32, "L0_q_32x32")),
        ("L0_q_64x64", slice_matrix(&q_proj, 64, 64, "L0_q_64x64")),
        ("L0_q_128x128", slice_matrix(&q_proj, 128, 128, "L0_q_128x128")),
        ("L0_v_192x576", v_proj.clone()),
    ];

    let mut thrash = vec![0u8; 32 * 1024 * 1024];
    let mut results = Vec::new();
    let art_dir = PathBuf::from("artifacts/exp_a");

    println!(
        "{:<16} {:>7} {:>8} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "Tile", "RawMAC", "Add+Shf", "CSE_Sav", "Q4_B", ".text_B", "Q4_AVX2", "IR_Intrp", "Nat_B1", "Nat_B8/8"
    );
    println!("{}", "-".repeat(108));

    for (tag, m) in &cases {
        let q4 = MatrixQ4::quantize_f32(m);
        let q4i = Q4Interleaved::from_q4(&q4);
        let x = make_input(m.cols, 0xA11A);
        let mut y_q4 = vec![0.0f32; m.rows];
        matvec_q4_q8_avx2(&q4i, &x, &mut y_q4, false);

        // Compile BOTH without CSE and with CSE to isolate CSE's exact op savings
        let prog_nocse = compile_arith_program(&q4, m.rows, m.cols, false, 0);
        let prog_cse = compile_arith_program(&q4, m.rows, m.cols, true, 96);

        // Mathematically prove exact integer identity on ALL basis vectors + adversarial inputs!
        validate_exact_integer(&prog_nocse, &q4)?;
        validate_exact_integer(&prog_cse, &q4)?;

        // Baseline Q4_0 x Q8_0 AVX2 on same tile
        let mut y = vec![0.0f32; m.rows];
        let (q4_med, _, _) = time_fn(
            || matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), false),
            200,
            20,
            false,
            &mut thrash,
        );
        let (q4_cold, _, _) = time_fn(
            || matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), false),
            30,
            3,
            true,
            &mut thrash,
        );

        // IR interpreter
        let mut y_ir = vec![0.0f32; m.rows];
        let (ir_med, _, _) = time_fn(
            || exec_arith_ir_interp(&prog_cse, black_box(&x), black_box(&mut y_ir)),
            60,
            5,
            false,
            &mut thrash,
        );
        let ir_err = compute_error(&y_q4, &y_ir);

        // Native compiled C shared library (.so) via clang -O2 -march=native
        // (For 192x576, compiling 110K weights into straight-line C takes a few seconds and produces huge .text!)
        let lib = NativeArithLib::compile_and_load(&prog_cse, &art_dir, tag)?;
        let mut y_nat = vec![0.0f32; m.rows];
        let (nat_b1_warm, nat_b1_p95, _) = time_fn(
            || lib.run_b1(black_box(&x), black_box(&mut y_nat)),
            150,
            15,
            false,
            &mut thrash,
        );
        let (nat_b1_cold, _, _) = time_fn(
            || lib.run_b1(black_box(&x), black_box(&mut y_nat)),
            30,
            3,
            true,
            &mut thrash,
        );
        let nat_err = compute_error(&y_q4, &y_nat);

        // Batch-8 AVX2 native compiled DAG
        let x8_vecs: Vec<Vec<f32>> = (0..8).map(|i| make_input(m.cols, 0xA11A + i as u64)).collect();
        let x8_refs: [&[f32]; 8] = [
            &x8_vecs[0], &x8_vecs[1], &x8_vecs[2], &x8_vecs[3],
            &x8_vecs[4], &x8_vecs[5], &x8_vecs[6], &x8_vecs[7],
        ];
        let mut y8 = vec![0.0f32; m.rows * 8];
        let (nat_b8_warm, _, _) = time_fn(
            || lib.run_b8(black_box(&x8_refs), black_box(&mut y8)),
            100,
            10,
            false,
            &mut thrash,
        );

        let st = prog_cse.total_stats;
        println!(
            "{:<16} {:>7} {:>8} {:>8} {:>9} {:>9} {:>7.2}us {:>7.1}us {:>7.2}us {:>6.2}us",
            tag,
            st.raw_macs,
            st.total_add_sub + st.total_shifts,
            st.cse_ops_saved,
            q4i.bytes(),
            lib.text_bytes,
            q4_med,
            ir_med,
            nat_b1_warm,
            nat_b8_warm / 8.0,
        );

        results.push(serde_json::json!({
            "tag": tag,
            "rows": m.rows,
            "cols": m.cols,
            "q4_bytes": q4i.bytes(),
            "ir_bytes": prog_cse.ir_bytes(),
            "text_bytes": lib.text_bytes,
            "rodata_bytes": lib.rodata_bytes,
            "so_file_bytes": lib.so_file_bytes,
            "code_expansion_vs_q4": lib.text_bytes as f64 / q4i.bytes() as f64,
            "ir_compile_ms": prog_cse.compile_time_ms,
            "clang_compile_ms": lib.c_compile_ms,
            "nocse_add_sub_shifts": prog_nocse.total_stats.total_add_sub + prog_nocse.total_stats.total_shifts,
            "cse_add_sub_shifts": st.total_add_sub + st.total_shifts,
            "raw_macs": st.raw_macs,
            "zero_eliminated": st.zero_eliminated,
            "cse_nodes_created": st.cse_nodes_created,
            "cse_ops_saved": st.cse_ops_saved,
            "exact_integer_validated": true,
            "q4_avx2_warm_us": q4_med,
            "q4_avx2_cold_us": q4_cold,
            "ir_interp_warm_us": ir_med,
            "native_b1_warm_us": nat_b1_warm,
            "native_b1_p95_us": nat_b1_p95,
            "native_b1_cold_us": nat_b1_cold,
            "native_b8_total_us": nat_b8_warm,
            "native_b8_per_vec_us": nat_b8_warm / 8.0,
            "speedup_native_b1_vs_q4_warm": q4_med / nat_b1_warm,
            "speedup_native_b1_vs_q4_cold": q4_cold / nat_b1_cold,
            "speedup_native_b8_per_vec_vs_q4_warm": q4_med / (nat_b8_warm / 8.0),
            "ir_rel_l2_vs_q4_q8": ir_err.rel_l2,
            "native_rel_l2_vs_q4_q8": nat_err.rel_l2,
        }));
    }

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&results)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

/// §6 Experiment B: Exact & Approximate Dictionary Compilation.
fn run_bench_exp_b(out: PathBuf) -> Result<()> {
    let specs = representative_matrix_specs();
    let chosen = [
        "smol135m_L0_v_proj",
        "smol135m_L15_q_proj",
        "smol135m_L15_gate_proj",
        "smol135m_L15_down_proj",
        "granite1b_L0_moe_in_e0",
    ];
    let mut thrash = vec![0u8; 32 * 1024 * 1024];
    let mut results = Vec::new();
    let mut audits = Vec::new();

    println!(
        "{:<22} {:<20} {:>8} {:>6} {:>8} {:>8} {:>8} {:>8}",
        "Matrix", "Backend", "Bytes", "BPW", "Sz/Q4", "Med(us)", "Err/FP32", "Class"
    );
    println!("{}", "-".repeat(98));

    for tag in chosen {
        let spec = specs.iter().find(|s| s.tag == tag).unwrap();
        let m = load_spec(spec)?;
        let q4 = MatrixQ4::quantize_f32(&m);
        let q4i = Q4Interleaved::from_q4(&q4);
        let x = make_input(m.cols, 0xB123);
        let mut y_fp32 = vec![0.0f32; m.rows];
        matvec_f32_scalar(&m, &x, &mut y_fp32);
        let mut y_q4_ref = vec![0.0f32; m.rows];
        matvec_q4_scalar(&q4, &x, &mut y_q4_ref);
        let q4_bytes = q4i.bytes();
        let mut y = vec![0.0f32; m.rows];

        // Baseline Q4_0 x Q8_0 AVX2 (1T warm)
        let (q4_med, q4_p95, _) = time_fn(
            || matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), false),
            80,
            10,
            false,
            &mut thrash,
        );
        let e_q4 = compute_error(&y_fp32, &y);
        println!(
            "{:<22} {:<20} {:>8} {:>6.2} {:>7.2}x {:>7.1} {:>8.4} {:<10}",
            m.name, "q4_0_q8_0_avx2", q4_bytes, q4.bits_per_weight(), 1.0, q4_med, e_q4.rel_l2, "BASELINE"
        );
        results.push(serde_json::json!({
            "matrix": m.name, "backend": "q4_0_q8_0_avx2", "bytes": q4_bytes,
            "bpw": q4.bits_per_weight(), "size_ratio_vs_q4": 1.0,
            "median_us": q4_med, "p95_us": q4_p95, "rel_l2_vs_fp32": e_q4.rel_l2,
            "rel_l2_vs_q4": compute_error(&y_q4_ref, &y).rel_l2,
            "compile_ms": 0.0, "classification": "BASELINE"
        }));

        // B1: Exact d=2 dictionary (EXACT to Q4_0!)
        let d2 = ExactDictD2::compile(&q4);
        let audit = audit_exact_dict_d4(&q4, &d2);
        let (d2_med, d2_p95, _) = time_fn(
            || exec_exact_dict_d2(&d2, black_box(&x), black_box(&mut y)),
            50,
            5,
            false,
            &mut thrash,
        );
        let e_d2_fp = compute_error(&y_fp32, &y);
        let e_d2_q4 = compute_error(&y_q4_ref, &y);
        println!(
            "{:<22} {:<20} {:>8} {:>6.2} {:>7.2}x {:>7.1} {:>8.4} {:<10}",
            m.name, "dict_exact_d2", d2.total_bytes(), (d2.total_bytes()*8) as f64 / (m.rows*m.cols) as f64,
            d2.total_bytes() as f64 / q4_bytes as f64, d2_med, e_d2_fp.rel_l2, "EXACT_Q4"
        );
        results.push(serde_json::json!({
            "matrix": m.name, "backend": "dict_exact_d2", "bytes": d2.total_bytes(),
            "bpw": (d2.total_bytes()*8) as f64 / (m.rows*m.cols) as f64,
            "size_ratio_vs_q4": d2.total_bytes() as f64 / q4_bytes as f64,
            "median_us": d2_med, "p95_us": d2_p95, "rel_l2_vs_fp32": e_d2_fp.rel_l2,
            "rel_l2_vs_q4": e_d2_q4.rel_l2, "max_abs_vs_q4": e_d2_q4.max_abs_err,
            "huffman_d2_bytes": d2.huffman_total_bytes(),
            "huffman_d2_ratio_vs_q4": d2.huffman_total_bytes() as f64 / q4_bytes as f64,
            "compile_ms": 0.0, "classification": "EXACT_Q4"
        }));
        audits.push(audit);

        // B5: VQ 1x8 d=4 (Ditto/PQ style, 2.0 bpw)
        let vq18 = VqDict1x8D4::compile(&m, 10);
        let (v18_med, v18_p95, _) = time_fn(
            || exec_vq_1x8_d4(&vq18, black_box(&x), black_box(&mut y)),
            50,
            5,
            false,
            &mut thrash,
        );
        let e_v18 = compute_error(&y_fp32, &y);
        println!(
            "{:<22} {:<20} {:>8} {:>6.2} {:>7.2}x {:>7.1} {:>8.4} {:<10}",
            m.name, "dict_vq_1x8_d4", vq18.total_bytes(), (vq18.total_bytes()*8) as f64 / (m.rows*m.cols) as f64,
            vq18.total_bytes() as f64 / q4_bytes as f64, v18_med, e_v18.rel_l2, "APPROX"
        );
        results.push(serde_json::json!({
            "matrix": m.name, "backend": "dict_vq_1x8_d4", "bytes": vq18.total_bytes(),
            "bpw": (vq18.total_bytes()*8) as f64 / (m.rows*m.cols) as f64,
            "size_ratio_vs_q4": vq18.total_bytes() as f64 / q4_bytes as f64,
            "median_us": v18_med, "p95_us": v18_p95, "rel_l2_vs_fp32": e_v18.rel_l2,
            "cosine_vs_fp32": e_v18.cosine_sim,
            "compile_ms": vq18.compile_time_ms, "classification": "APPROXIMATE"
        }));

        // B6: AVX2 vpshufb-native Additive 2x4-bit VQ (2.0 bpw)
        let vq24 = VqDict2x4Simd::compile(&m, 10);
        let (v24_med, v24_p95, _) = time_fn(
            || exec_vq_2x4_simd_avx2(&vq24, black_box(&x), black_box(&mut y)),
            80,
            10,
            false,
            &mut thrash,
        );
        let e_v24 = compute_error(&y_fp32, &y);
        println!(
            "{:<22} {:<20} {:>8} {:>6.2} {:>7.2}x {:>7.1} {:>8.4} {:<10}",
            m.name, "dict_vq_2x4_avx2", vq24.total_bytes(), (vq24.total_bytes()*8) as f64 / (m.rows*m.cols) as f64,
            vq24.total_bytes() as f64 / q4_bytes as f64, v24_med, e_v24.rel_l2, "APPROX"
        );
        results.push(serde_json::json!({
            "matrix": m.name, "backend": "dict_vq_2x4_avx2", "bytes": vq24.total_bytes(),
            "bpw": (vq24.total_bytes()*8) as f64 / (m.rows*m.cols) as f64,
            "size_ratio_vs_q4": vq24.total_bytes() as f64 / q4_bytes as f64,
            "median_us": v24_med, "p95_us": v24_p95, "rel_l2_vs_fp32": e_v24.rel_l2,
            "cosine_vs_fp32": e_v24.cosine_sim,
            "compile_ms": vq24.compile_time_ms, "classification": "APPROXIMATE"
        }));

        // B7: AQLM 2x8 d=8 (2.0 bpw)
        let aqlm = AqlmDict2x8D8::compile(&m, 8);
        let (aq_med, aq_p95, _) = time_fn(
            || exec_aqlm_2x8_d8(&aqlm, black_box(&x), black_box(&mut y)),
            40,
            5,
            false,
            &mut thrash,
        );
        let e_aq = compute_error(&y_fp32, &y);
        println!(
            "{:<22} {:<20} {:>8} {:>6.2} {:>7.2}x {:>7.1} {:>8.4} {:<10}",
            m.name, "dict_aqlm_2x8_d8", aqlm.total_bytes(), (aqlm.total_bytes()*8) as f64 / (m.rows*m.cols) as f64,
            aqlm.total_bytes() as f64 / q4_bytes as f64, aq_med, e_aq.rel_l2, "APPROX"
        );
        results.push(serde_json::json!({
            "matrix": m.name, "backend": "dict_aqlm_2x8_d8", "bytes": aqlm.total_bytes(),
            "bpw": (aqlm.total_bytes()*8) as f64 / (m.rows*m.cols) as f64,
            "size_ratio_vs_q4": aqlm.total_bytes() as f64 / q4_bytes as f64,
            "median_us": aq_med, "p95_us": aq_p95, "rel_l2_vs_fp32": e_aq.rel_l2,
            "cosine_vs_fp32": e_aq.cosine_sim,
            "compile_ms": aqlm.compile_time_ms, "classification": "APPROXIMATE"
        }));
    }

    println!("\n=== Exact d=4 Dictionary Size Audit (Codebook + Indices vs Q4_0) ===");
    for a in &audits {
        println!(
            "  {:<22} global_uniq={:>6} ({}b idx) => {:.2}x Q4 | colblk_uniq={:>6.1} => {:.2}x Q4 | huff_d2 => {:.3}x Q4",
            a.matrix, a.global_unique_d4, a.global_index_bits, a.global_size_ratio_vs_q4,
            a.colblk_mean_unique_d4, a.colblk_size_ratio_vs_q4, a.huffman_d2_ratio_vs_q4
        );
    }

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(
        &out,
        serde_json::to_string_pretty(&serde_json::json!({
            "benchmarks": results,
            "exact_d4_audits": audits,
        }))?,
    )?;
    println!("\nWrote {}", out.display());
    Ok(())
}

/// §7 Experiment C: Bitplane Arithmetic Compiler (T-MAC / Four Russians + Exact F_P).
fn run_bench_exp_c(out: PathBuf) -> Result<()> {
    let specs = representative_matrix_specs();
    let chosen = [
        "smol135m_L0_v_proj",
        "smol135m_L15_q_proj",
        "smol135m_L15_gate_proj",
        "smol135m_L15_down_proj",
        "granite1b_L0_moe_in_e0",
        "smol135m_lm_head",
    ];
    let mut thrash = vec![0u8; 32 * 1024 * 1024];
    let mut results = Vec::new();
    let n_threads = rayon::current_num_threads();

    println!(
        "{:<22} {:<24} {:>3} {:>6} {:>9} {:>9} {:>8} {:>8} {:<12}",
        "Matrix", "Backend", "T", "BPW", "Med(us)", "vs Q4", "Err/FP32", "Err/Q4", "Class"
    );
    println!("{}", "-".repeat(108));

    for tag in chosen {
        let spec = specs.iter().find(|s| s.tag == tag).unwrap();
        let m = load_spec(spec)?;
        let q4 = MatrixQ4::quantize_f32(&m);
        let q4i = Q4Interleaved::from_q4(&q4);
        let is_huge = m.rows * m.cols > 10_000_000;
        let reps = if is_huge { 15 } else { 80 };

        let x = make_input(m.cols, 0xC123);
        let mut y_fp32 = vec![0.0f32; m.rows];
        matvec_f32_scalar(&m, &x, &mut y_fp32);
        let mut y_q4_ref = vec![0.0f32; m.rows];
        matvec_q4_scalar(&q4, &x, &mut y_q4_ref);
        let mut y = vec![0.0f32; m.rows];

        // Reference Q4_0 x Q8_0 AVX2 1T & MT
        let (q4_1t, _, _) = time_fn(|| matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), false), reps, 5, false, &mut thrash);
        let (q4_mt, _, _) = time_fn(|| matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), true), reps, 5, false, &mut thrash);
        let mut y_q4_q8 = y.clone();
        matvec_q4_q8_avx2(&q4i, &x, &mut y_q4_q8, false);

        let bp4 = BitplaneMatrix::compile_exact_q4(&q4);
        let bp3 = BitplaneMatrix::compile_quantized(&m, 3);
        let bp2 = BitplaneMatrix::compile_quantized(&m, 2);

        // C1: Scalar f32 exact bitplane (skip huge lm_head reps=3)
        let (c1_med, c1_p95, _) = time_fn(
            || exec_bitplane_scalar_f32(&bp4, black_box(&x), black_box(&mut y)),
            if is_huge { 3 } else { 30 },
            2,
            false,
            &mut thrash,
        );
        let e1_q4 = compute_error(&y_q4_ref, &y);
        let e1_fp = compute_error(&y_fp32, &y);
        println!(
            "{:<22} {:<24} {:>3} {:>6.2} {:>9.1} {:>8.2}x {:>8.5} {:>8.5} {:<12}",
            m.name, "bp4_scalar_f32", 1, bp4.bits_per_weight(), c1_med, q4_1t / c1_med, e1_fp.rel_l2, e1_q4.rel_l2, "EXACT_Q4"
        );
        results.push(serde_json::json!({
            "matrix": m.name, "backend": "bp4_scalar_f32", "threads": 1, "bits": 4,
            "bytes": bp4.total_bytes(), "bpw": bp4.bits_per_weight(),
            "median_us": c1_med, "p95_us": c1_p95, "speedup_vs_q4_1t": q4_1t / c1_med,
            "rel_l2_vs_fp32": e1_fp.rel_l2, "rel_l2_vs_q4": e1_q4.rel_l2, "classification": "NUM_EQUIV_Q4"
        }));

        // C2: Exact i16 AVX2 vpshufb bitplane (1T and MT)
        for &(mt, tcnt, ref_t, bname) in &[
            (false, 1, q4_1t, "bp4_avx2_i16_exact"),
            (true, n_threads, q4_mt, "bp4_avx2_i16_exact_mt"),
        ] {
            let (med, p95, _) = time_fn(
                || exec_bitplane_avx2_i16_exact(&bp4, black_box(&x), black_box(&mut y), mt),
                reps,
                5,
                false,
                &mut thrash,
            );
            let e_fp = compute_error(&y_fp32, &y);
            let e_q4q8 = compute_error(&y_q4_q8, &y);
            println!(
                "{:<22} {:<24} {:>3} {:>6.2} {:>9.1} {:>8.2}x {:>8.5} {:>8.5} {:<12}",
                m.name, bname, tcnt, bp4.bits_per_weight(), med, ref_t / med, e_fp.rel_l2, e_q4q8.rel_l2, "EXACT_Q4Q8"
            );
            results.push(serde_json::json!({
                "matrix": m.name, "backend": bname, "threads": tcnt, "bits": 4,
                "bytes": bp4.total_bytes(), "bpw": bp4.bits_per_weight(),
                "median_us": med, "p95_us": p95, "speedup_vs_q4": ref_t / med,
                "rel_l2_vs_fp32": e_fp.rel_l2, "rel_l2_vs_q4q8": e_q4q8.rel_l2,
                "max_abs_vs_q4q8": e_q4q8.max_abs_err, "classification": "EXACT_Q4Q8"
            }));
        }

        // C3: Fast i8 AVX2 vpshufb bitplane (T-MAC style) for Q4, Q3, Q2 (1T and MT)
        for (bp_m, b_label, cls) in [
            (&bp4, "bp4_tmac_i8_avx2", "APPROX_LUT_I8"),
            (&bp3, "bp3_tmac_i8_avx2", "APPROX_Q3"),
            (&bp2, "bp2_tmac_i8_avx2", "APPROX_Q2"),
        ] {
            for &(mt, tcnt, ref_t, suf) in &[(false, 1, q4_1t, ""), (true, n_threads, q4_mt, "_mt")] {
                let (med, p95, _) = time_fn(
                    || exec_bitplane_avx2_i8_fast(bp_m, black_box(&x), black_box(&mut y), mt),
                    reps,
                    5,
                    false,
                    &mut thrash,
                );
                let e_fp = compute_error(&y_fp32, &y);
                let e_q4 = compute_error(&y_q4_ref, &y);
                let full_name = format!("{b_label}{suf}");
                println!(
                    "{:<22} {:<24} {:>3} {:>6.2} {:>9.1} {:>8.2}x {:>8.5} {:>8.5} {:<12}",
                    m.name, full_name, tcnt, bp_m.bits_per_weight(), med, ref_t / med, e_fp.rel_l2, e_q4.rel_l2, cls
                );
                results.push(serde_json::json!({
                    "matrix": m.name, "backend": full_name, "threads": tcnt, "bits": bp_m.bits,
                    "bytes": bp_m.total_bytes(), "bpw": bp_m.bits_per_weight(),
                    "median_us": med, "p95_us": p95, "speedup_vs_q4": ref_t / med,
                    "rel_l2_vs_fp32": e_fp.rel_l2, "rel_l2_vs_q4": e_q4.rel_l2,
                    "cosine_vs_fp32": e_fp.cosine_sim, "classification": cls
                }));
            }
        }

        // C4: Exact Finite-Field F_P Bitplane Four-Russians vs Latent0 Q4Matrix::apply!
        if !is_huge {
            let (l0_q4, _) = MatrixQ4::to_latent0_q4(&m)?;
            let bp_fp = BitplaneFpMatrix::from_latent0_q4(&l0_q4);
            let x_fp = quantize_act_to_fp(&x, 20);
            let y_l0_ref = matvec_latent0_q4(&l0_q4, &x_fp);
            let y_bp_fp = exec_bitplane_fp_exact(&bp_fp, &x_fp, true);
            assert_eq!(
                y_l0_ref, y_bp_fp,
                "Exact F_P Bitplane MUST be 100% bit-identical to Latent0 Q4Matrix::apply!"
            );

            let (l0_med, _, _) = time_fn(
                || { black_box(matvec_latent0_q4(&l0_q4, black_box(&x_fp))); },
                40,
                5,
                false,
                &mut thrash,
            );
            let (bp_fp_med, _, _) = time_fn(
                || { black_box(exec_bitplane_fp_exact(&bp_fp, black_box(&x_fp), true)); },
                40,
                5,
                false,
                &mut thrash,
            );
            println!(
                "{:<22} {:<24} {:>3} {:>6.2} {:>9.1} {:>8.2}x {:>8} {:>8} {:<12}",
                m.name, "bp4_exact_fp_vs_l0", n_threads, 4.50, bp_fp_med, l0_med / bp_fp_med, "BIT-EXACT", "0.00000", "EXACT_FP"
            );
            results.push(serde_json::json!({
                "matrix": m.name, "backend": "bp4_exact_fp", "threads": n_threads, "bits": 4,
                "bytes": bp_fp.total_bytes(), "median_us": bp_fp_med,
                "latent0_q4_fp_us": l0_med, "speedup_vs_latent0_q4_fp": l0_med / bp_fp_med,
                "bit_exact_fp": true, "classification": "EXACT_FP"
            }));
        }
    }

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&results)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

/// §8 Experiment D: Structural Matrix Factorization (Quantized Low-Rank, Sparse+LR, MoE Base+Delta).
fn run_bench_exp_d(out: PathBuf) -> Result<()> {
    let specs = representative_matrix_specs();
    // Test across low-rank-friendly (L0_q, L0_k, L15_q) and full-rank (L15_gate, L15_down) matrices!
    let chosen = [
        ("smol135m_L0_k_proj", &[32usize, 48, 64][..]),
        ("smol135m_L0_q_proj", &[64usize, 96, 128, 160][..]),
        ("smol135m_L15_q_proj", &[96usize, 128, 192][..]),
        ("smol135m_L15_gate_proj", &[128usize, 192, 256][..]),
        ("smol135m_L15_down_proj", &[128usize, 192, 256][..]),
    ];

    let mut thrash = vec![0u8; 32 * 1024 * 1024];
    let mut results = Vec::new();

    println!(
        "{:<22} {:<20} {:>8} {:>7} {:>8} {:>8} {:>8} {:>8}",
        "Matrix", "Method", "Bytes", "Sz/Q4", "Med(us)", "vs Q4", "RelL2", "Cosine"
    );
    println!("{}", "-".repeat(98));

    for (tag, ranks) in chosen {
        let spec = specs.iter().find(|s| s.tag == tag).unwrap();
        let m = load_spec(spec)?;
        let q4 = MatrixQ4::quantize_f32(&m);
        let q4i = Q4Interleaved::from_q4(&q4);
        let x = make_input(m.cols, 0xD123);
        let mut y_fp32 = vec![0.0f32; m.rows];
        matvec_f32_scalar(&m, &x, &mut y_fp32);
        let mut y = vec![0.0f32; m.rows];

        let (q4_med, _, _) = time_fn(|| matvec_q4_q8_avx2(&q4i, black_box(&x), black_box(&mut y), false), 80, 10, false, &mut thrash);
        let e_q4 = compute_error(&y_fp32, &y);
        let q4_bytes = q4i.bytes();
        println!(
            "{:<22} {:<20} {:>8} {:>6.2}x {:>7.1} {:>7.2}x {:>8.4} {:>8.5}",
            m.name, "q4_0_q8_0_avx2", q4_bytes, 1.0, q4_med, 1.0, e_q4.rel_l2, e_q4.cosine_sim
        );

        for &r in ranks {
            let lr = LowRankQ4::compile(&m, r);
            let rt = LowRankRuntime::from_compiled(&lr);
            let (med, p95, _) = time_fn(|| rt.exec(black_box(&x), black_box(&mut y), false), 80, 10, false, &mut thrash);
            let err = compute_error(&y_fp32, &y);
            let mname = format!("lowrank_q4_r{r}");
            println!(
                "{:<22} {:<20} {:>8} {:>6.2}x {:>7.1} {:>7.2}x {:>8.4} {:>8.5}",
                m.name, mname, rt.total_bytes(), rt.total_bytes() as f64 / q4_bytes as f64, med, q4_med / med, err.rel_l2, err.cosine_sim
            );
            results.push(serde_json::json!({
                "matrix": m.name, "backend": mname, "rank": r,
                "bytes": rt.total_bytes(), "q4_bytes": q4_bytes,
                "size_ratio_vs_q4": rt.total_bytes() as f64 / q4_bytes as f64,
                "scratch_bytes": rt.scratch_bytes(),
                "median_us": med, "p95_us": p95, "q4_med_us": q4_med,
                "speedup_vs_q4": q4_med / med,
                "rel_l2_vs_fp32": err.rel_l2, "cosine_vs_fp32": err.cosine_sim,
                "q4_rel_l2_vs_fp32": e_q4.rel_l2,
                "compile_ms": lr.compile_time_ms, "classification": "APPROXIMATE"
            }));
        }

        // Also test Sparse (2%) + LowRank at the middle rank
        let r_mid = ranks[ranks.len() / 2];
        let slr = SparsePlusLowRank::compile(&m, r_mid, 0.02);
        let srt = SparseLowRankRuntime::from_compiled(&slr);
        let (med, p95, _) = time_fn(|| srt.exec(black_box(&x), black_box(&mut y), false), 60, 5, false, &mut thrash);
        let err = compute_error(&y_fp32, &y);
        let mname = format!("sparse2p_lr_r{r_mid}");
        println!(
            "{:<22} {:<20} {:>8} {:>6.2}x {:>7.1} {:>7.2}x {:>8.4} {:>8.5}",
            m.name, mname, srt.serialized_bytes, srt.serialized_bytes as f64 / q4_bytes as f64, med, q4_med / med, err.rel_l2, err.cosine_sim
        );
        results.push(serde_json::json!({
            "matrix": m.name, "backend": mname, "rank": r_mid, "sparse_frac": 0.02,
            "bytes": srt.serialized_bytes, "q4_bytes": q4_bytes,
            "size_ratio_vs_q4": srt.serialized_bytes as f64 / q4_bytes as f64,
            "median_us": med, "p95_us": p95, "q4_med_us": q4_med,
            "speedup_vs_q4": q4_med / med,
            "rel_l2_vs_fp32": err.rel_l2, "cosine_vs_fp32": err.cosine_sim,
            "compile_ms": slr.compile_time_ms, "classification": "APPROXIMATE"
        }));
    }

    // D3: MoE Shared Base + Expert Delta on real Granite-3.1-1B-MoE (32 experts in L0!)
    let granite = SafetensorsModel::open_hf("ibm-granite/granite-3.1-1b-a400m-instruct")?;
    let mut experts = Vec::with_capacity(32);
    for ei in 0..32 {
        experts.push(granite.load_matrix_3d_slice("model.layers.0.block_sparse_moe.input_linear.weight", ei)?);
    }
    let moe = MoeBaseDelta::compile(&experts, 256);
    let x_m = make_input(moe.cols, 0xE0E0);
    let mut y_e0_ref = vec![0.0f32; moe.rows];
    matvec_f32_scalar(&experts[0], &x_m, &mut y_e0_ref);

    let e0_q4 = MatrixQ4::quantize_f32(&experts[0]);
    let mut y_e0_q4 = vec![0.0f32; moe.rows];
    matvec_q4_scalar(&e0_q4, &x_m, &mut y_e0_q4);

    let mut y_base = vec![0.0f32; moe.rows];
    let mut y_delta = vec![0.0f32; moe.rows];
    matvec_q4_scalar(&moe.base_q4, &x_m, &mut y_base);
    matvec_q4_scalar(&moe.delta_q4[0], &x_m, &mut y_delta);
    let y_bd_q4: Vec<f32> = y_base.iter().zip(y_delta.iter()).map(|(a, b)| a + b).collect();

    let lr0 = LowRankRuntime::from_compiled(&moe.delta_lr[0]);
    let mut y_dlr = vec![0.0f32; moe.rows];
    lr0.exec(&x_m, &mut y_dlr, false);
    let y_bd_lr: Vec<f32> = y_base.iter().zip(y_dlr.iter()).map(|(a, b)| a + b).collect();

    let err_q4_direct = compute_error(&y_e0_ref, &y_e0_q4);
    let err_bd_q4 = compute_error(&y_e0_ref, &y_bd_q4);
    let err_bd_lr = compute_error(&y_e0_ref, &y_bd_lr);
    let total_direct_32 = e0_q4.packed_bytes() * 32;
    let total_bd_lr_32 = moe.base_q4.packed_bytes() + moe.delta_lr[0].total_bytes() * 32;

    println!("\n=== Granite-3.1-1B-MoE Layer 0 (32 experts x 1024x1024) ===");
    println!("  Direct Q4_0 (32 experts):         {} B | RelL2={:.4}", total_direct_32, err_q4_direct.rel_l2);
    println!("  Shared Base + Q4 Delta (32 exp):  {} B | RelL2={:.4} (adds 1 base matrix)", moe.base_q4.packed_bytes() + total_direct_32, err_bd_q4.rel_l2);
    println!("  Shared Base + LR(r=256) Q4 Delta: {} B ({:.2}x Q4) | RelL2={:.4}", total_bd_lr_32, total_bd_lr_32 as f64 / total_direct_32 as f64, err_bd_lr.rel_l2);

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(
        &out,
        serde_json::to_string_pretty(&serde_json::json!({
            "dense_factorization": results,
            "granite_moe_32experts": {
                "direct_q4_bytes_32": total_direct_32,
                "direct_q4_rel_l2": err_q4_direct.rel_l2,
                "base_plus_q4_delta_rel_l2": err_bd_q4.rel_l2,
                "base_plus_lr256_bytes_32": total_bd_lr_32,
                "base_plus_lr256_size_ratio_vs_q4": total_bd_lr_32 as f64 / total_direct_32 as f64,
                "base_plus_lr256_rel_l2": err_bd_lr.rel_l2,
                "base_plus_lr256_cosine": err_bd_lr.cosine_sim,
            }
        }))?,
    )?;
    println!("\nWrote {}", out.display());
    Ok(())
}

/// §9 Experiment E: Real-activation evaluation + Exact Entropy-Coded Q4 + Empirical Superoptimizer.
fn run_bench_exp_e(out: PathBuf) -> Result<()> {
    // 1. Capture REAL activations from SmolLM2-135M FP32 forward pass on a calibration paragraph
    //    (strictly separate from the held-out evaluation text used in `bench-full-model`!).
    println!("Capturing real SmolLM2-135M activations on calibration prompt...");
    let fp32_model = load_fp32_smollm2(true)?;
    let calib_text = "In computer architecture, cache hierarchy bridges the gap between processor speed and main memory bandwidth. Modern vector units execute fused multiply-add instructions across multiple lanes per clock cycle.";
    let enc = fp32_model.tokenizer.encode(calib_text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut kv = KvCache::new(&fp32_model.arch);
    let mut cap = CapturedActivations::default();
    for (pos, &tid) in enc.get_ids().iter().take(24).enumerate() {
        fp32_model.forward_token(tid, pos, &mut kv, Some(&mut cap));
    }
    drop(fp32_model);

    let specs = representative_matrix_specs();
    let chosen = [
        ("smol135m_L0_k_proj", 64usize),
        ("smol135m_L0_q_proj", 160usize),
        ("smol135m_L0_v_proj", 64usize),
        ("smol135m_L15_q_proj", 160usize),
        ("smol135m_L15_gate_proj", 256usize),
        ("smol135m_L15_down_proj", 256usize),
        ("smol135m_lm_head", 0usize),
    ];

    let mut thrash = vec![0u8; 32 * 1024 * 1024];
    let mut all_reports = Vec::new();

    println!(
        "\n{:<22} {:<20} {:>9} {:>6} {:>8} {:>8} {:>8} {:>8}",
        "Matrix", "Candidate", "Bytes", "Sz/Q4", "Med(us)", "RealL2", "Err/Q4", "Exact?"
    );
    println!("{}", "-".repeat(100));

    for (tag, lr_rank) in chosen {
        let spec = specs.iter().find(|s| s.tag == tag).unwrap();
        let m = load_spec(spec)?;
        let q4 = MatrixQ4::quantize_f32(&m);
        let q4i = Q4Interleaved::from_q4(&q4);
        let q4_bytes = q4i.bytes();
        let is_huge = m.rows * m.cols > 10_000_000;
        let reps = if is_huge { 12 } else { 60 };

        // Use REAL captured activation (token pos 12) for BOTH error eval and benchmarking!
        let x_real = cap
            .by_tag
            .get(tag)
            .and_then(|v| v.get(12).or_else(|| v.last()))
            .cloned()
            .unwrap_or_else(|| make_input(m.cols, 0xE123));

        let mut y_fp32 = vec![0.0f32; m.rows];
        matvec_f32_scalar(&m, &x_real, &mut y_fp32);
        let mut y_q4q8 = vec![0.0f32; m.rows];
        matvec_q4_q8_avx2(&q4i, &x_real, &mut y_q4q8, false);

        let mut candidates: Vec<CandidateCost> = Vec::new();
        let mut y = vec![0.0f32; m.rows];

        // 1. Q4_0 x Q8_0 AVX2
        let (med, _, _) = time_fn(|| matvec_q4_q8_avx2(&q4i, black_box(&x_real), black_box(&mut y), false), reps, 5, false, &mut thrash);
        let e_fp = compute_error(&y_fp32, &y);
        candidates.push(CandidateCost {
            backend: BackendKind::Q4Avx2,
            backend_name: BackendKind::Q4Avx2.name().into(),
            extra_param: 0,
            memory_bytes: q4_bytes,
            arithmetic_operations: 2 * m.rows * m.cols,
            memory_reads_bytes: q4_bytes + m.cols * 4,
            instruction_bytes: 512,
            temporary_memory_bytes: m.cols + q4.n_blocks * 4,
            measured_latency_us: med,
            compilation_cost_ms: 0.5,
            numerical_error_vs_fp32: e_fp.rel_l2,
            numerical_error_vs_q4: 0.0,
            exact_to_q4: true,
            score: 0.0,
        });

        // 2. Bitplane4 Exact i16 AVX2
        let bp4 = BitplaneMatrix::compile_exact_q4(&q4);
        let (med, _, _) = time_fn(|| exec_bitplane_avx2_i16_exact(&bp4, black_box(&x_real), black_box(&mut y), false), reps, 5, false, &mut thrash);
        let e_fp = compute_error(&y_fp32, &y);
        let e_q4 = compute_error(&y_q4q8, &y);
        candidates.push(CandidateCost {
            backend: BackendKind::Bitplane4ExactAvx2,
            backend_name: BackendKind::Bitplane4ExactAvx2.name().into(),
            extra_param: 4,
            memory_bytes: bp4.total_bytes(),
            arithmetic_operations: m.rows * (m.cols / 4) * 4,
            memory_reads_bytes: bp4.total_bytes() + m.cols * 4,
            instruction_bytes: 768,
            temporary_memory_bytes: bp4.n_blocks * (8 * 32 + 4),
            measured_latency_us: med,
            compilation_cost_ms: bp4.compile_time_ms,
            numerical_error_vs_fp32: e_fp.rel_l2,
            numerical_error_vs_q4: e_q4.rel_l2,
            exact_to_q4: e_q4.rel_l2 < 1e-5,
            score: 0.0,
        });

        // 3. Bitplane4 T-MAC fast i8 AVX2
        let (med, _, _) = time_fn(|| exec_bitplane_avx2_i8_fast(&bp4, black_box(&x_real), black_box(&mut y), false), reps, 5, false, &mut thrash);
        let e_fp = compute_error(&y_fp32, &y);
        let e_q4 = compute_error(&y_q4q8, &y);
        candidates.push(CandidateCost {
            backend: BackendKind::Bitplane4TmacI8Avx2,
            backend_name: BackendKind::Bitplane4TmacI8Avx2.name().into(),
            extra_param: 4,
            memory_bytes: bp4.total_bytes(),
            arithmetic_operations: m.rows * (m.cols / 4) * 4,
            memory_reads_bytes: bp4.total_bytes() + m.cols * 4,
            instruction_bytes: 640,
            temporary_memory_bytes: bp4.n_blocks * (8 * 16 + 4),
            measured_latency_us: med,
            compilation_cost_ms: bp4.compile_time_ms,
            numerical_error_vs_fp32: e_fp.rel_l2,
            numerical_error_vs_q4: e_q4.rel_l2,
            exact_to_q4: false,
            score: 0.0,
        });

        // 4. Exact Canonical-Huffman Q4 (skip huge lm_head reps=4)
        let huff = EntropyQ4Huffman::compile(&q4, 32);
        let (med, _, _) = time_fn(|| exec_entropy_q4_huffman(&huff, black_box(&x_real), black_box(&mut y)), if is_huge { 4 } else { 20 }, 2, false, &mut thrash);
        let e_fp = compute_error(&y_fp32, &y);
        let e_q4 = compute_error(&y_q4q8, &y);
        candidates.push(CandidateCost {
            backend: BackendKind::EntropyQ4Huffman,
            backend_name: BackendKind::EntropyQ4Huffman.name().into(),
            extra_param: 32,
            memory_bytes: huff.total_bytes(),
            arithmetic_operations: 2 * m.rows * m.cols,
            memory_reads_bytes: huff.total_bytes() + m.cols * 4,
            instruction_bytes: 1024,
            temporary_memory_bytes: 32 * q4.n_blocks * 18 + 512,
            measured_latency_us: med,
            compilation_cost_ms: huff.compile_time_ms,
            numerical_error_vs_fp32: e_fp.rel_l2,
            numerical_error_vs_q4: e_q4.rel_l2,
            exact_to_q4: e_q4.rel_l2 < 1e-5,
            score: 0.0,
        });

        // 5. Exact Zstd-Chunked Q4
        let ez = EntropyQ4Zstd::compile(&q4, 64, 3);
        let (med, _, _) = time_fn(|| exec_entropy_q4_zstd(&ez, black_box(&x_real), black_box(&mut y)), if is_huge { 4 } else { 20 }, 2, false, &mut thrash);
        let e_fp = compute_error(&y_fp32, &y);
        let e_q4 = compute_error(&y_q4q8, &y);
        candidates.push(CandidateCost {
            backend: BackendKind::EntropyQ4Zstd,
            backend_name: BackendKind::EntropyQ4Zstd.name().into(),
            extra_param: 64,
            memory_bytes: ez.total_bytes(),
            arithmetic_operations: 2 * m.rows * m.cols,
            memory_reads_bytes: ez.total_bytes() + m.cols * 4,
            instruction_bytes: 16384,
            temporary_memory_bytes: 64 * q4.n_blocks * 36,
            measured_latency_us: med,
            compilation_cost_ms: ez.compile_time_ms,
            numerical_error_vs_fp32: e_fp.rel_l2,
            numerical_error_vs_q4: e_q4.rel_l2,
            exact_to_q4: e_q4.rel_l2 < 1e-5,
            score: 0.0,
        });

        // 6. Bitplane3 T-MAC (3.5 bpw, approximate)
        let bp3 = BitplaneMatrix::compile_quantized(&m, 3);
        let (med, _, _) = time_fn(|| exec_bitplane_avx2_i8_fast(&bp3, black_box(&x_real), black_box(&mut y), false), reps, 5, false, &mut thrash);
        let e_fp = compute_error(&y_fp32, &y);
        let e_q4 = compute_error(&y_q4q8, &y);
        candidates.push(CandidateCost {
            backend: BackendKind::Bitplane3TmacI8Avx2,
            backend_name: BackendKind::Bitplane3TmacI8Avx2.name().into(),
            extra_param: 3,
            memory_bytes: bp3.total_bytes(),
            arithmetic_operations: m.rows * (m.cols / 4) * 3,
            memory_reads_bytes: bp3.total_bytes() + m.cols * 4,
            instruction_bytes: 640,
            temporary_memory_bytes: bp3.n_blocks * (8 * 16 + 4),
            measured_latency_us: med,
            compilation_cost_ms: bp3.compile_time_ms,
            numerical_error_vs_fp32: e_fp.rel_l2,
            numerical_error_vs_q4: e_q4.rel_l2,
            exact_to_q4: false,
            score: 0.0,
        });

        // 7. Low-Rank Q4 (if rank > 0)
        if lr_rank > 0 {
            let lr = LowRankQ4::compile(&m, lr_rank);
            let lrt = LowRankRuntime::from_compiled(&lr);
            let (med, _, _) = time_fn(|| lrt.exec(black_box(&x_real), black_box(&mut y), false), reps, 5, false, &mut thrash);
            let e_fp = compute_error(&y_fp32, &y);
            let e_q4 = compute_error(&y_q4q8, &y);
            candidates.push(CandidateCost {
                backend: BackendKind::LowRankQ4,
                backend_name: format!("lowrank_q4_r{lr_rank}"),
                extra_param: lr_rank,
                memory_bytes: lrt.total_bytes(),
                arithmetic_operations: 2 * lr_rank * (m.rows + m.cols),
                memory_reads_bytes: lrt.total_bytes() + m.cols * 4,
                instruction_bytes: 512,
                temporary_memory_bytes: lrt.scratch_bytes() + m.cols,
                measured_latency_us: med,
                compilation_cost_ms: lr.compile_time_ms,
                numerical_error_vs_fp32: e_fp.rel_l2,
                numerical_error_vs_q4: e_q4.rel_l2,
                exact_to_q4: false,
                score: 0.0,
            });
        }

        for c in &candidates {
            println!(
                "{:<22} {:<20} {:>9} {:>5.2}x {:>8.1} {:>8.4} {:>8.5} {:>8}",
                m.name,
                c.backend_name,
                c.memory_bytes,
                c.memory_bytes as f64 / q4_bytes as f64,
                c.measured_latency_us,
                c.numerical_error_vs_fp32,
                c.numerical_error_vs_q4,
                if c.exact_to_q4 { "EXACT" } else { "approx" }
            );
        }

        let w_exact = select_winner(&mut candidates, OptObjective::ExactFast);
        let exact_choice = candidates[w_exact].backend_name.clone();
        let w_fast = select_winner(&mut candidates, OptObjective::FastLut);
        let fast_choice = candidates[w_fast].backend_name.clone();
        let w_comp = select_winner(&mut candidates, OptObjective::ExactCompact);
        let compact_choice = candidates[w_comp].backend_name.clone();
        let w_bal = select_winner(&mut candidates, OptObjective::BalancedHybrid);
        let balanced_choice = candidates[w_bal].backend_name.clone();

        println!(
            "  => Superoptimizer picks: ExactFast={exact_choice} | FastLut={fast_choice} | ExactCompact={compact_choice} | Balanced={balanced_choice}\n"
        );

        all_reports.push(serde_json::json!({
            "matrix": m.name,
            "rows": m.rows,
            "cols": m.cols,
            "q4_bytes": q4_bytes,
            "winners": {
                "ExactFast": exact_choice,
                "FastLut": fast_choice,
                "ExactCompact": compact_choice,
                "BalancedHybrid": balanced_choice,
            },
            "candidates": candidates,
        }));
    }

    let _ = CompiledMatrix::q4_block_size();
    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&all_reports)?)?;
    println!("Wrote {}", out.display());
    Ok(())
}

/// §§10-13 Full SmolLM2-135M End-to-End Compilation, Decode/Prefill, Held-Out Perplexity & Standalone Binary Demo!
fn run_bench_full_model(out: PathBuf) -> Result<()> {
    // Strictly HELD-OUT evaluation passage (never used for calibration or compilation!)
    let heldout_text = "Photosynthesis is the biological process by which plants, algae, and certain bacteria convert light energy into chemical energy stored in glucose. Inside chloroplasts, chlorophyll pigments absorb sunlight to split water molecules, releasing oxygen while generating ATP and NADPH. These energy carriers then drive the Calvin cycle, fixing atmospheric carbon dioxide into organic sugars that sustain nearly all ecosystems on Earth.";
    let prompt = "Explain how photosynthesis works in two clear sentences:";
    let max_gen = 40usize;

    let mut rows = Vec::new();

    println!("=== Evaluating Reference FP32 SmolLM2-135M ===");
    let t0 = Instant::now();
    let fp32_model = load_fp32_smollm2(true)?;
    let fp32_startup_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (fp32_ppl, fp32_preds, n_eval_toks) = fp32_model.eval_perplexity(heldout_text)?;
    let (fp32_text, fp32_gen_ids, fp32_ttft, fp32_prefill, fp32_decode) =
        fp32_model.generate(prompt, max_gen)?;
    let (fp32_hwm, _) = process_rss_bytes();
    println!(
        "  FP32 (MT): startup={:.0}ms ttft={:.1}ms prefill={:.1}tok/s decode={:.1}tok/s ppl={:.3} ({} toks)",
        fp32_startup_ms, fp32_ttft, fp32_prefill, fp32_decode, fp32_ppl, n_eval_toks
    );
    println!("  Sample: {}", fp32_text.replace('\n', " "));

    let fp32_bytes = std::fs::metadata(
        model_compiler::weights::find_hf_snapshot("HuggingFaceTB/SmolLM2-135M-Instruct")?
            .join("model.safetensors"),
    )?
    .len() as usize;

    rows.push(serde_json::json!({
        "profile": "fp32_reference_mt",
        "exact_or_approx": "REFERENCE_FP32",
        "compile_s": 0.0,
        "package_bytes": fp32_bytes * 2, // FP32 resident vs BF16 on disk
        "disk_bytes": fp32_bytes,
        "startup_ms": fp32_startup_ms,
        "ttft_ms": fp32_ttft,
        "prefill_tok_s": fp32_prefill,
        "decode_tok_s": fp32_decode,
        "peak_rss_mib": fp32_hwm as f64 / 1048576.0,
        "heldout_ppl": fp32_ppl,
        "greedy_agreement_pct": 100.0,
        "sample_output": fp32_text,
        "eval_tokens": n_eval_toks,
    }));
    drop(fp32_model);

    // Compile and benchmark all 4 .latent profiles!
    for profile in [
        CompileProfile::UniformQ4,
        CompileProfile::SuperoptExact,
        CompileProfile::SuperoptFast,
        CompileProfile::SuperoptCompact,
    ] {
        let pkg_path = PathBuf::from(format!("artifacts/smollm2_{}.latent", profile.name()));
        println!("\n=== Compiling & Evaluating {} ===", profile.name());
        let (manifest, sha, pkg_bytes, compile_s) = compile_smollm2_to_latent(profile, &pkg_path)?;

        for &(mt, mt_tag) in &[(false, "1t"), (true, "mt")] {
            let t_load = Instant::now();
            let pkg = LatentPackage::load_file(&pkg_path)?;
            let model = load_latent_model(&pkg, mt)?;
            let startup_ms = t_load.elapsed().as_secs_f64() * 1e3;

            let (ppl, preds, _) = if mt {
                model.eval_perplexity(heldout_text)?
            } else {
                // Perplexity is identical 1T vs MT; compute on MT and run generation on both!
                (0.0, Vec::new(), n_eval_toks)
            };
            let agree_pct = if !preds.is_empty() {
                let same = preds
                    .iter()
                    .zip(fp32_preds.iter())
                    .filter(|(a, b)| a == b)
                    .count();
                100.0 * same as f64 / fp32_preds.len() as f64
            } else {
                0.0
            };

            let (gen_text, gen_ids, ttft, prefill, decode) = model.generate(prompt, max_gen)?;
            let gen_agree = 100.0
                * gen_ids
                    .iter()
                    .zip(fp32_gen_ids.iter())
                    .filter(|(a, b)| a == b)
                    .count() as f64
                / fp32_gen_ids.len().max(1) as f64;
            let (hwm, rss) = process_rss_bytes();

            println!(
                "  {} ({}): pkg={:.2}MiB compile={:.2}s startup={:.0}ms ttft={:.1}ms prefill={:.1}tok/s decode={:.1}tok/s ppl={:.3} agree={:.1}%",
                profile.name(),
                mt_tag,
                pkg_bytes as f64 / 1048576.0,
                compile_s,
                startup_ms,
                ttft,
                prefill,
                decode,
                ppl,
                agree_pct
            );
            if mt {
                println!("  Backends: {:?}", manifest.backend_counts);
                println!("  Sample: {}", gen_text.replace('\n', " "));
            }

            rows.push(serde_json::json!({
                "profile": format!("{}_{}", profile.name(), mt_tag),
                "threads": if mt { rayon::current_num_threads() } else { 1 },
                "compile_s": compile_s,
                "package_bytes": pkg_bytes,
                "package_sha256": sha,
                "backend_counts": manifest.backend_counts,
                "startup_ms": startup_ms,
                "ttft_ms": ttft,
                "prefill_tok_s": prefill,
                "decode_tok_s": decode,
                "peak_rss_mib": hwm as f64 / 1048576.0,
                "rss_mib": rss as f64 / 1048576.0,
                "heldout_ppl": ppl,
                "greedy_agreement_pct": agree_pct,
                "gen_token_agreement_pct": gen_agree,
                "sample_output": gen_text,
            }));
        }
    }

    // Build standalone self-contained native executable `./artifacts/compiled-smollm2` from SuperoptFast!
    let exe_dir = std::env::current_exe()?.parent().unwrap().to_path_buf();
    let rt_bin = exe_dir.join("latent-run");
    let fast_pkg = PathBuf::from("artifacts/smollm2_superopt_fast.latent");
    let out_exe = PathBuf::from("artifacts/compiled-smollm2");
    if rt_bin.exists() && fast_pkg.exists() {
        let (code_b, pkg_b, tot_b) = bundle_standalone_executable(&rt_bin, &fast_pkg, &out_exe)?;
        println!(
            "\nBuilt standalone executable: {} (code={:.2}MiB + embedded .latent={:.2}MiB = total {:.2}MiB)",
            out_exe.display(),
            code_b as f64 / 1048576.0,
            pkg_b as f64 / 1048576.0,
            tot_b as f64 / 1048576.0
        );
        rows.push(serde_json::json!({
            "standalone_executable": out_exe.display().to_string(),
            "executable_code_bytes": code_b,
            "embedded_latent_bytes": pkg_b,
            "total_bundle_bytes": tot_b,
        }));
    }

    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&rows)?)?;
    println!("\nWrote {}", out.display());
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Analyze { out } => run_analyze(out),
        Cmd::BenchBaselines { out } => run_bench_baselines(out),
        Cmd::BenchExpA { out } => run_bench_exp_a(out),
        Cmd::BenchExpB { out } => run_bench_exp_b(out),
        Cmd::BenchExpC { out } => run_bench_exp_c(out),
        Cmd::BenchExpD { out } => run_bench_exp_d(out),
        Cmd::BenchExpE { out } => run_bench_exp_e(out),
        Cmd::BenchFullModel { out } => run_bench_full_model(out),
    }
}
