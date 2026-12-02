//! §4 Weight Structure Analyzer.
//!
//! Computes information-theoretic, algebraic, repetition, similarity, SVD-rank,
//! MoE cross-expert, and lossless codec metrics on real pretrained weight matrices
//! AND compares every repetition / compression metric against an i.i.d. matched-marginal
//! synthetic random control matrix to separate genuine learned structure from finite-alphabet
//! birthday-paradox artifacts.

use crate::weights::{MatrixF32, MatrixQ4, Q4_BLOCK};
use flate2::{Compression, write::DeflateEncoder};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RepetitionStats {
    pub block_len: usize,
    pub total_blocks: usize,
    pub unique_blocks: usize,
    pub unique_sign_sym: usize,
    pub reuse_ratio: f64,
    pub sign_sym_reuse_ratio: f64,
    pub top16_coverage: f64,
    pub top256_coverage: f64,
    /// Matched i.i.d. random control stats for exact apples-to-apples comparison
    pub ctrl_unique_blocks: usize,
    pub ctrl_unique_sign_sym: usize,
    pub ctrl_top16_coverage: f64,
    pub ctrl_top256_coverage: f64,
    /// Excess repetition above random control: `(ctrl_unique - unique) / ctrl_unique`
    pub excess_duplication_vs_random: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodecStats {
    pub raw_q4_bytes: usize,
    pub raw_qs_only_bytes: usize,
    pub deflate_q4_bytes: usize,
    pub zstd_q4_bytes: usize,
    pub zstd_bitplane_qs_bytes: usize,
    pub zstd_scales_bytes: usize,
    pub zstd_split_total_bytes: usize,
    pub zstd_q4_ratio: f64,
    pub zstd_split_ratio: f64,
    pub ctrl_zstd_q4_bytes: usize,
    pub ctrl_zstd_split_total_bytes: usize,
    pub ctrl_zstd_split_ratio: f64,
    /// Raw FP16/BF16 lossless compression (DFloat11/NeuZip-style exponent/mantissa split)
    pub raw_bf16_bytes: usize,
    pub zstd_bf16_split_bytes: usize,
    pub zstd_bf16_split_ratio: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SvdStats {
    pub k_sampled: usize,
    pub top_singular_values: Vec<f64>,
    pub energy_at_10pct_rank: f64,
    pub energy_at_25pct_rank: f64,
    pub energy_at_50pct_rank: f64,
    pub effective_rank_entropy: f64,
    pub max_rank: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MatrixAnalysis {
    pub name: String,
    pub model_id: String,
    pub rows: usize,
    pub cols: usize,
    pub f32_sha256: String,
    pub q4_sha256: String,
    pub fp32_mean: f64,
    pub fp32_std: f64,
    pub fp32_kurtosis: f64,
    pub fp32_min: f64,
    pub fp32_max: f64,
    /// Histogram over q in [-8..=7] (indices 0..16)
    pub q4_symbol_freq: [f64; 16],
    pub q4_zero_freq: f64,
    pub q4_shannon_entropy_bits: f64,
    pub q4_mean_block_entropy_bits: f64,
    pub q4_scale_entropy_bits: f64,
    pub repeated_exact_rows: usize,
    pub repeated_exact_cols: usize,
    pub nearby_row_abs_cosine_mean: f64,
    pub distant_row_abs_cosine_mean: f64,
    pub ctrl_distant_row_abs_cosine_mean: f64,
    pub repetitions: Vec<RepetitionStats>,
    pub codecs: CodecStats,
    pub svd: SvdStats,
    pub q4_quant_rel_l2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrossMatrixSimilarity {
    pub pair_name: String,
    pub mean_abs_cosine: f64,
    pub mean_signed_cosine: f64,
    pub shared_base_residual_l2_ratio: f64,
    pub q4_identical_nibble_fraction: f64,
}

pub fn analyze_matrix(m: &MatrixF32, q4: &MatrixQ4) -> MatrixAnalysis {
    let n = m.data.len() as f64;
    let mut sum = 0.0f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in &m.data {
        let vf = v as f64;
        sum += vf;
        if vf < min_v {
            min_v = vf;
        }
        if vf > max_v {
            max_v = vf;
        }
    }
    let mean = sum / n;
    let mut m2 = 0.0f64;
    let mut m4 = 0.0f64;
    for &v in &m.data {
        let d = v as f64 - mean;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    let var = m2 / n;
    let std = var.sqrt();
    let kurtosis = if var > 0.0 { (m4 / n) / (var * var) } else { 0.0 };

    // Symbol frequencies & Shannon entropy
    let mut counts = [0u64; 16];
    let total_q = (m.rows * m.cols) as u64;
    for r in 0..m.rows {
        let row_q = &q4.q_i8[r * q4.n_blocks * Q4_BLOCK..r * q4.n_blocks * Q4_BLOCK + m.cols];
        for &q in row_q {
            counts[(q + 8) as usize] += 1;
        }
    }
    let mut freq = [0.0f64; 16];
    let mut entropy = 0.0f64;
    for i in 0..16 {
        freq[i] = counts[i] as f64 / total_q as f64;
        if freq[i] > 0.0 {
            entropy -= freq[i] * freq[i].log2();
        }
    }
    let zero_freq = freq[8];

    // Per-block entropy
    let mut block_ent_sum = 0.0f64;
    let n_total_blocks = q4.rows * q4.n_blocks;
    for rb in 0..n_total_blocks {
        let blk = &q4.q_i8[rb * 32..(rb + 1) * 32];
        let mut bc = [0u32; 16];
        for &q in blk {
            bc[(q + 8) as usize] += 1;
        }
        let mut h = 0.0f64;
        for &c in &bc {
            if c > 0 {
                let p = c as f64 / 32.0;
                h -= p * p.log2();
            }
        }
        block_ent_sum += h;
    }
    let mean_block_entropy = block_ent_sum / n_total_blocks as f64;

    // Scale entropy (u16 f16 bit patterns)
    let mut scale_counts: HashMap<u16, u64> = HashMap::new();
    for &s in &q4.scales {
        *scale_counts.entry(s.to_bits()).or_insert(0) += 1;
    }
    let mut scale_entropy = 0.0f64;
    let ns = q4.scales.len() as f64;
    for &c in scale_counts.values() {
        let p = c as f64 / ns;
        scale_entropy -= p * p.log2();
    }

    // Repeated exact rows & cols (in Q4)
    let mut row_map: HashMap<&[i8], usize> = HashMap::new();
    let row_stride = q4.n_blocks * Q4_BLOCK;
    for r in 0..q4.rows {
        let row = &q4.q_i8[r * row_stride..r * row_stride + q4.cols];
        *row_map.entry(row).or_insert(0) += 1;
    }
    let repeated_exact_rows = q4.rows - row_map.len();

    let mut col_map: HashMap<Vec<i8>, usize> = HashMap::new();
    if q4.rows <= 4096 {
        for c in 0..q4.cols {
            let mut col = Vec::with_capacity(q4.rows);
            for r in 0..q4.rows {
                col.push(q4.q_i8[r * row_stride + c]);
            }
            *col_map.entry(col).or_insert(0) += 1;
        }
    }
    let repeated_exact_cols = if q4.rows <= 4096 {
        q4.cols - col_map.len()
    } else {
        0
    };

    // Matched random control
    let ctrl = q4.matched_random_control(0x51A7_C0DE_1234_5678);

    // Row cosine similarities (nearby vs distant, real vs control)
    let (nearby_cos, distant_cos) = row_cosine_stats_f32(m);
    let ctrl_distant_cos = row_cosine_stats_q4_ctrl(&ctrl);

    // Short block repetitions (len 2, 4, 8, 16) vs matched random control
    let mut repetitions = Vec::new();
    for &blen in &[2usize, 4, 8, 16] {
        repetitions.push(analyze_block_repetitions(q4, &ctrl, blen));
    }

    // Lossless codecs (real vs matched random control + BF16 exponent split)
    let codecs = analyze_codecs(m, q4, &ctrl);

    // Randomized SVD spectrum
    let svd = randomized_svd_stats(m, 64.min(m.rows.min(m.cols)));

    // Q4 quantization relative L2 error
    let dq = q4.dequantize();
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in m.data.iter().zip(dq.iter()) {
        let d = (a - b) as f64;
        num += d * d;
        den += (a as f64) * (a as f64);
    }
    let q4_quant_rel_l2 = (num / den.max(1e-30)).sqrt();

    MatrixAnalysis {
        name: m.name.clone(),
        model_id: m.model_id.clone(),
        rows: m.rows,
        cols: m.cols,
        f32_sha256: m.sha256.clone(),
        q4_sha256: q4.sha256.clone(),
        fp32_mean: mean,
        fp32_std: std,
        fp32_kurtosis: kurtosis,
        fp32_min: min_v,
        fp32_max: max_v,
        q4_symbol_freq: freq,
        q4_zero_freq: zero_freq,
        q4_shannon_entropy_bits: entropy,
        q4_mean_block_entropy_bits: mean_block_entropy,
        q4_scale_entropy_bits: scale_entropy,
        repeated_exact_rows,
        repeated_exact_cols,
        nearby_row_abs_cosine_mean: nearby_cos,
        distant_row_abs_cosine_mean: distant_cos,
        ctrl_distant_row_abs_cosine_mean: ctrl_distant_cos,
        repetitions,
        codecs,
        svd,
        q4_quant_rel_l2,
    }
}

fn canonicalize_sign(block: &[i8]) -> Vec<i8> {
    let mut flip = false;
    for &v in block {
        if v != 0 {
            flip = v < 0;
            break;
        }
    }
    if flip {
        block.iter().map(|&v| v.saturating_neg()).collect()
    } else {
        block.to_vec()
    }
}

fn block_counts_stats(q4: &MatrixQ4, blen: usize) -> (usize, usize, usize, f64, f64) {
    let row_stride = q4.n_blocks * Q4_BLOCK;
    let blocks_per_row = q4.cols / blen;
    // Cap sampled rows for massive lm_head (49152 rows) so analysis finishes in seconds
    let step = (q4.rows / 4096).max(1);
    let mut exact_map: HashMap<&[i8], u64> = HashMap::new();
    let mut sym_map: HashMap<Vec<i8>, u64> = HashMap::new();
    let mut total = 0usize;

    for r in (0..q4.rows).step_by(step) {
        let row = &q4.q_i8[r * row_stride..r * row_stride + blocks_per_row * blen];
        for b in 0..blocks_per_row {
            let sl = &row[b * blen..(b + 1) * blen];
            *exact_map.entry(sl).or_insert(0) += 1;
            *sym_map.entry(canonicalize_sign(sl)).or_insert(0) += 1;
            total += 1;
        }
    }

    let unique = exact_map.len();
    let unique_sym = sym_map.len();
    let mut freqs: Vec<u64> = exact_map.values().copied().collect();
    freqs.sort_unstable_by(|a, b| b.cmp(a));
    let top16: u64 = freqs.iter().take(16).sum();
    let top256: u64 = freqs.iter().take(256).sum();
    (
        total,
        unique,
        unique_sym,
        top16 as f64 / total as f64,
        top256 as f64 / total as f64,
    )
}

fn analyze_block_repetitions(q4: &MatrixQ4, ctrl: &MatrixQ4, blen: usize) -> RepetitionStats {
    let (total, unique, unique_sym, top16, top256) = block_counts_stats(q4, blen);
    let (_, c_unique, c_unique_sym, c_top16, c_top256) = block_counts_stats(ctrl, blen);
    let excess = if c_unique > 0 {
        (c_unique as f64 - unique as f64) / c_unique as f64
    } else {
        0.0
    };
    RepetitionStats {
        block_len: blen,
        total_blocks: total,
        unique_blocks: unique,
        unique_sign_sym: unique_sym,
        reuse_ratio: total as f64 / unique.max(1) as f64,
        sign_sym_reuse_ratio: total as f64 / unique_sym.max(1) as f64,
        top16_coverage: top16,
        top256_coverage: top256,
        ctrl_unique_blocks: c_unique,
        ctrl_unique_sign_sym: c_unique_sym,
        ctrl_top16_coverage: c_top16,
        ctrl_top256_coverage: c_top256,
        excess_duplication_vs_random: excess,
    }
}

fn zstd_compress_size(data: &[u8]) -> usize {
    zstd::bulk::compress(data, 3).map(|v| v.len()).unwrap_or(data.len())
}

fn deflate_compress_size(data: &[u8]) -> usize {
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
    let _ = enc.write_all(data);
    enc.finish().map(|v| v.len()).unwrap_or(data.len())
}

/// Separate Q4 nibbles into 4 contiguous bitplanes (MSB to LSB) for compression test.
fn bitplane_bytes(q4: &MatrixQ4) -> Vec<u8> {
    let total_elems = q4.rows * q4.n_blocks * Q4_BLOCK;
    let plane_bytes = total_elems.div_ceil(8);
    let mut out = vec![0u8; plane_bytes * 4];
    for (idx, &q) in q4.q_i8.iter().enumerate() {
        // Sign-magnitude encoding (bit 3 = sign, bits 2..0 = |q| in 0..8)
        let u = (q + 8) as u8;
        let byte_idx = idx >> 3;
        let bit_idx = idx & 7;
        for b in 0..4 {
            if ((u >> b) & 1) != 0 {
                out[b * plane_bytes + byte_idx] |= 1u8 << bit_idx;
            }
        }
    }
    out
}

fn analyze_codecs(m: &MatrixF32, q4: &MatrixQ4, ctrl: &MatrixQ4) -> CodecStats {
    let mut raw_q4 = Vec::with_capacity(q4.packed_bytes());
    let mut scale_bytes = Vec::with_capacity(q4.scales.len() * 2);
    for rb in 0..(q4.rows * q4.n_blocks) {
        let sb = q4.scales[rb].to_le_bytes();
        raw_q4.extend_from_slice(&sb);
        raw_q4.extend_from_slice(&q4.qs[rb * 16..(rb + 1) * 16]);
        scale_bytes.extend_from_slice(&sb);
    }

    let mut ctrl_raw_q4 = Vec::with_capacity(ctrl.packed_bytes());
    for rb in 0..(ctrl.rows * ctrl.n_blocks) {
        ctrl_raw_q4.extend_from_slice(&ctrl.scales[rb].to_le_bytes());
        ctrl_raw_q4.extend_from_slice(&ctrl.qs[rb * 16..(rb + 1) * 16]);
    }

    let deflate_q4 = deflate_compress_size(&raw_q4);
    let zstd_q4 = zstd_compress_size(&raw_q4);
    let zstd_bp = zstd_compress_size(&bitplane_bytes(q4));
    let zstd_scales = zstd_compress_size(&scale_bytes);
    let zstd_split = zstd_bp + zstd_scales;

    let ctrl_zstd_q4 = zstd_compress_size(&ctrl_raw_q4);
    let ctrl_zstd_bp = zstd_compress_size(&bitplane_bytes(ctrl));
    let ctrl_zstd_split = ctrl_zstd_bp + zstd_scales;

    // BF16 lossless exponent/mantissa split (DFloat11/NeuZip style)
    let mut bf16_exp = Vec::with_capacity(m.data.len());
    let mut bf16_sign_mant = Vec::with_capacity(m.data.len());
    for &v in &m.data {
        let bits = half::bf16::from_f32(v).to_bits();
        let exp = ((bits >> 7) & 0xFF) as u8;
        let sm = (((bits >> 15) & 1) << 7 | (bits & 0x7F)) as u8;
        bf16_exp.push(exp);
        bf16_sign_mant.push(sm);
    }
    let zstd_bf16_split = zstd_compress_size(&bf16_exp) + zstd_compress_size(&bf16_sign_mant);
    let raw_bf16 = m.data.len() * 2;

    CodecStats {
        raw_q4_bytes: raw_q4.len(),
        raw_qs_only_bytes: q4.qs.len(),
        deflate_q4_bytes: deflate_q4,
        zstd_q4_bytes: zstd_q4,
        zstd_bitplane_qs_bytes: zstd_bp,
        zstd_scales_bytes: zstd_scales,
        zstd_split_total_bytes: zstd_split,
        zstd_q4_ratio: raw_q4.len() as f64 / zstd_q4.max(1) as f64,
        zstd_split_ratio: raw_q4.len() as f64 / zstd_split.max(1) as f64,
        ctrl_zstd_q4_bytes: ctrl_zstd_q4,
        ctrl_zstd_split_total_bytes: ctrl_zstd_split,
        ctrl_zstd_split_ratio: raw_q4.len() as f64 / ctrl_zstd_split.max(1) as f64,
        raw_bf16_bytes: raw_bf16,
        zstd_bf16_split_bytes: zstd_bf16_split,
        zstd_bf16_split_ratio: raw_bf16 as f64 / zstd_bf16_split.max(1) as f64,
    }
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    }
}

fn row_cosine_stats_f32(m: &MatrixF32) -> (f64, f64) {
    let n_sample = 512.min(m.rows.saturating_sub(1));
    let mut nearby_sum = 0.0f64;
    let mut distant_sum = 0.0f64;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for i in 0..n_sample {
        let r = (i * m.rows) / n_sample.max(1);
        let r_next = (r + 1).min(m.rows - 1);
        let r_far = rng.random_range(0..m.rows);
        let a = &m.data[r * m.cols..(r + 1) * m.cols];
        let b = &m.data[r_next * m.cols..(r_next + 1) * m.cols];
        let c = &m.data[r_far * m.cols..(r_far + 1) * m.cols];
        nearby_sum += cosine_f32(a, b).abs();
        distant_sum += cosine_f32(a, c).abs();
    }
    (nearby_sum / n_sample.max(1) as f64, distant_sum / n_sample.max(1) as f64)
}

fn row_cosine_stats_q4_ctrl(ctrl: &MatrixQ4) -> f64 {
    let n_sample = 512.min(ctrl.rows.saturating_sub(1));
    let row_stride = ctrl.n_blocks * Q4_BLOCK;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut sum = 0.0f64;
    for i in 0..n_sample {
        let r = (i * ctrl.rows) / n_sample.max(1);
        let r_far = rng.random_range(0..ctrl.rows);
        let a = &ctrl.q_i8[r * row_stride..r * row_stride + ctrl.cols];
        let b = &ctrl.q_i8[r_far * row_stride..r_far * row_stride + ctrl.cols];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        if na > 0.0 && nb > 0.0 {
            sum += (dot / (na.sqrt() * nb.sqrt())).abs();
        }
    }
    sum / n_sample.max(1) as f64
}

/// Randomized subspace iteration (Halko-Martinsson-Tropp) for top-k singular values
/// plus exact Frobenius norm for energy fractions.
pub fn randomized_svd_stats(m: &MatrixF32, k: usize) -> SvdStats {
    let max_rank = m.rows.min(m.cols);
    let k = k.min(max_rank);
    let oversample = 8;
    let l = (k + oversample).min(max_rank);

    // Total Frobenius energy ||W||_F^2
    let total_energy: f64 = m.data.iter().map(|&v| (v as f64) * (v as f64)).sum();

    // Sample Gaussian Omega [cols, l]
    let mut rng = ChaCha8Rng::seed_from_u64(0x5BD_1234);
    let mut omega = vec![0.0f64; m.cols * l];
    for v in &mut omega {
        // Box-Muller approximate via sum of 12 uniforms - 6
        let mut s = 0.0f64;
        for _ in 0..6 {
            s += rng.random::<f64>();
        }
        *v = (s - 3.0) * 1.41421356;
    }

    // Y = W * Omega  [rows, l]
    let mut y = matmul_f32_f64(&m.data, m.rows, m.cols, &omega, l);
    orthonormalize_cols(&mut y, m.rows, l);

    // 1 power iteration: Z = W^T * Y [cols, l], Y = W * Z [rows, l]
    let mut z = matmul_t_f32_f64(&m.data, m.rows, m.cols, &y, l);
    orthonormalize_cols(&mut z, m.cols, l);
    y = matmul_f32_f64(&m.data, m.rows, m.cols, &z, l);
    orthonormalize_cols(&mut y, m.rows, l);

    // B = Y^T * W [l, cols] => compute G = B * B^T [l, l] symmetric PSD
    let b = matmul_t_f64_f32(&y, m.rows, l, &m.data, m.cols);
    let mut g = vec![0.0f64; l * l];
    for i in 0..l {
        for j in i..l {
            let mut s = 0.0f64;
            for c in 0..m.cols {
                s += b[i * m.cols + c] * b[j * m.cols + c];
            }
            g[i * l + j] = s;
            g[j * l + i] = s;
        }
    }

    let mut evals = jacobi_eigenvalues(&mut g, l);
    evals.sort_by(|a, b| b.total_cmp(a));
    let svs: Vec<f64> = evals.iter().take(k).map(|&e| e.max(0.0).sqrt()).collect();

    // Estimate energy at 10%, 25%, 50% of max_rank using sampled spectrum (exact when <= k, else extrapolated conservatively)
    let energy_at = |frac: f64| -> f64 {
        let r = ((max_rank as f64 * frac).round() as usize).max(1);
        let take = r.min(svs.len());
        let captured: f64 = svs[..take].iter().map(|s| s * s).sum();
        if r <= svs.len() {
            (captured / total_energy.max(1e-30)).min(1.0)
        } else {
            // Linear tail bound using remaining energy distributed across remaining (max_rank - k) singular values
            let rem_e = (total_energy - captured).max(0.0);
            let rem_r = (max_rank - take).max(1) as f64;
            let extra = rem_e * ((r - take) as f64 / rem_r);
            ((captured + extra) / total_energy.max(1e-30)).min(1.0)
        }
    };

    // Roy-Vetterli effective rank exp(H(p)) on top-k singular values
    let sv_sum: f64 = svs.iter().sum();
    let mut h = 0.0f64;
    if sv_sum > 0.0 {
        for &s in &svs {
            let p = s / sv_sum;
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
    }

    SvdStats {
        k_sampled: k,
        top_singular_values: svs.iter().take(16).copied().collect(),
        energy_at_10pct_rank: energy_at(0.10),
        energy_at_25pct_rank: energy_at(0.25),
        energy_at_50pct_rank: energy_at(0.50),
        effective_rank_entropy: h.exp(),
        max_rank,
    }
}

/// Compare two same-shape matrices (cross-layer or cross-expert).
pub fn compare_matrices(pair_name: &str, a: &MatrixF32, b: &MatrixF32) -> CrossMatrixSimilarity {
    assert_eq!(a.rows, b.rows);
    assert_eq!(a.cols, b.cols);
    let mut abs_cos = 0.0f64;
    let mut signed_cos = 0.0f64;
    for r in 0..a.rows {
        let c = cosine_f32(
            &a.data[r * a.cols..(r + 1) * a.cols],
            &b.data[r * b.cols..(r + 1) * b.cols],
        );
        abs_cos += c.abs();
        signed_cos += c;
    }
    let qa = MatrixQ4::quantize_f32(a);
    let qb = MatrixQ4::quantize_f32(b);
    let mut same_q = 0usize;
    let total = a.rows * a.cols;
    let stride = qa.n_blocks * Q4_BLOCK;
    for r in 0..a.rows {
        for c in 0..a.cols {
            if qa.q_i8[r * stride + c] == qb.q_i8[r * stride + c] {
                same_q += 1;
            }
        }
    }
    // Shared base = (a + b) / 2, residual = (a - b) / 2
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.data.iter().zip(b.data.iter()) {
        let mid = 0.5 * (x as f64 + y as f64);
        let d = (x as f64) - mid;
        num += d * d;
        den += (x as f64) * (x as f64);
    }

    CrossMatrixSimilarity {
        pair_name: pair_name.to_string(),
        mean_abs_cosine: abs_cos / a.rows as f64,
        mean_signed_cosine: signed_cos / a.rows as f64,
        shared_base_residual_l2_ratio: (num / den.max(1e-30)).sqrt(),
        q4_identical_nibble_fraction: same_q as f64 / total as f64,
    }
}

fn matmul_f32_f64(a: &[f32], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let crow = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = arow[p] as f64;
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
    c
}

fn matmul_t_f32_f64(a: &[f32], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    // A^T [k, m] * B [m, n] -> [k, n]
    let mut c = vec![0.0f64; k * n];
    for p in 0..m {
        let arow = &a[p * k..(p + 1) * k];
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..k {
            let av = arow[i] as f64;
            let crow = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
    c
}

fn matmul_t_f64_f32(a: &[f64], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f64> {
    // A^T [k, m] * B [m, n] -> [k, n]
    let mut c = vec![0.0f64; k * n];
    for p in 0..m {
        let arow = &a[p * k..(p + 1) * k];
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..k {
            let av = arow[i];
            let crow = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                crow[j] += av * (brow[j] as f64);
            }
        }
    }
    c
}

/// Modified Gram-Schmidt orthonormalization on columns of row-major `[rows, cols]` matrix.
fn orthonormalize_cols(a: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        for prev in 0..j {
            let mut dot = 0.0f64;
            for i in 0..rows {
                dot += a[i * cols + prev] * a[i * cols + j];
            }
            for i in 0..rows {
                a[i * cols + j] -= dot * a[i * cols + prev];
            }
        }
        let mut norm = 0.0f64;
        for i in 0..rows {
            let v = a[i * cols + j];
            norm += v * v;
        }
        let norm = norm.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for i in 0..rows {
                a[i * cols + j] *= inv;
            }
        }
    }
}

/// Classical cyclic Jacobi eigenvalue algorithm for small symmetric `[n, n]` matrices.
fn jacobi_eigenvalues(a: &mut [f64], n: usize) -> Vec<f64> {
    for _sweep in 0..40 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() < 1e-14 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}
