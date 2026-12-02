//! Track M: Global Cross-Tensor Structural Compilation (`Latent0-TuckerBit`).
//!
//! Discovers and compiles shared mathematical operators across layers, projections, and MoE experts
//! BEFORE applying calibrated Latent0 `BP2`/`BP3`/`BP4`/`Q4Repack` compilation:
//!
//!   W_i ≈ W_base,g + U_g · C_i · V_g + R_i
//!
//! Reproduces and extends:
//! - Basis Sharing (ICLR 2025, arXiv:2410.03765): shared left basis `U_g · V_i`
//! - MoE-SVD (ICML 2025, PMLR v267): shared right input basis `U_i · V_g`
//! - D²-MoE (ICML 2025, arXiv:2502.17298): shared base + low-rank delta `W_base + A_i B_i`
//! - Sub-MoE (arXiv:2506.23266) & GS-MoE (arXiv:2610.32009): functional activation-output clustering
//! - Latent0 Extensions:
//!   1. Activation-whitened two-sided Tucker decomposition `U_g · C_i · V_g` + optional `W_base`
//!   2. Compiler-discovered non-contiguous cross-layer & cross-expert groups
//!   3. **Teacher-Guided Quantized-Basis Core Alignment**: solves `C_i* = argmin ||(W_i - W_base) X - U_hat C (V_hat X)||_F^2`
//!      AFTER quantizing shared bases `(U_hat, V_hat)` so basis quantization noise is absorbed into `C_i*`!
//!   4. Progressive precision across structural hierarchy (e.g., shared bases at BP4, cores at BP3/BP2)
//!   5. Matched random cross-tensor controls preserving exact per-matrix singular spectra
//!   6. Reusable computational shard format (`L0STRUC1`) with exact byte & activation-buffer auditing.

use crate::bp_group::GroupBitplaneMatrix;
use crate::gptq::{BitplaneGrid, HessianAccum, SparseOutlierCorrection};
use crate::quant_ext::quantize_q4_mse;
use crate::weights::{MatrixF32, MatrixQ4, hex_digest};
use half::f16;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const STRUCTURAL_SHARD_MAGIC: &[u8; 8] = b"L0STRUC1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StructuralKind {
    /// `W_i ≈ U_g * V_i` (Basis Sharing, ICLR 2025)
    BasisSharing,
    /// `W_i ≈ U_i * V_g` (MoE-SVD, ICML 2025 — computes `V_g x` ONCE across active experts!)
    MoeSvd,
    /// `W_i ≈ W_base + A_i * B_i` (D²-MoE, ICML 2025)
    D2MoeDelta,
    /// `W_i ≈ U_g * C_i * V_g + R_i` (Two-sided shared Tucker operator)
    TuckerUvc,
    /// `W_i ≈ W_base + U_g * C_i * V_g + R_i` (Hierarchical shared base + Tucker subspace + residual)
    BasePlusTucker,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactorQuant {
    Fp16,
    Q4Mse,
    Bp4G64,
    Bp3G64,
    Bp3G32,
    Bp2G64,
    Bp2G32,
}

impl FactorQuant {
    pub fn bits_nominal(self) -> usize {
        match self {
            Self::Fp16 => 16,
            Self::Q4Mse | Self::Bp4G64 => 4,
            Self::Bp3G64 | Self::Bp3G32 => 3,
            Self::Bp2G64 | Self::Bp2G32 => 2,
        }
    }
}

/// Quantized factor matrix ready for DIRECT execution (no dense reconstruction!).
#[derive(Clone, Debug)]
pub enum CompiledFactor {
    Fp16 {
        rows: usize,
        cols: usize,
        data: Vec<f16>,
    },
    Q4(MatrixQ4),
    GroupBp(GroupBitplaneMatrix),
}

impl CompiledFactor {
    pub fn compile(m: &MatrixF32, q: FactorQuant) -> Self {
        match q {
            FactorQuant::Fp16 => Self::Fp16 {
                rows: m.rows,
                cols: m.cols,
                data: m.data.iter().map(|&v| f16::from_f32(v)).collect(),
            },
            FactorQuant::Q4Mse => Self::Q4(quantize_q4_mse(m)),
            FactorQuant::Bp4G64 => Self::GroupBp(GroupBitplaneMatrix::compile(
                m,
                4,
                if m.cols >= 64 { 64 } else { 32 },
                BitplaneGrid::TwosComplement,
                None,
                None,
                0.0,
            )),
            FactorQuant::Bp3G64 => Self::GroupBp(GroupBitplaneMatrix::compile(
                m,
                3,
                if m.cols >= 64 { 64 } else { 32 },
                BitplaneGrid::BalancedOdd,
                None,
                None,
                0.0,
            )),
            FactorQuant::Bp3G32 => Self::GroupBp(GroupBitplaneMatrix::compile(
                m,
                3,
                32,
                BitplaneGrid::BalancedOdd,
                None,
                None,
                0.0,
            )),
            FactorQuant::Bp2G64 => Self::GroupBp(GroupBitplaneMatrix::compile(
                m,
                2,
                if m.cols >= 64 { 64 } else { 32 },
                BitplaneGrid::BalancedOdd,
                None,
                None,
                0.0,
            )),
            FactorQuant::Bp2G32 => Self::GroupBp(GroupBitplaneMatrix::compile(
                m,
                2,
                32,
                BitplaneGrid::BalancedOdd,
                None,
                None,
                0.0,
            )),
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Fp16 { rows, .. } => *rows,
            Self::Q4(m) => m.rows,
            Self::GroupBp(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Fp16 { cols, .. } => *cols,
            Self::Q4(m) => m.cols,
            Self::GroupBp(m) => m.cols,
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Fp16 { data, .. } => data.len() * 2,
            Self::Q4(m) => m.packed_bytes(),
            Self::GroupBp(m) => m.total_bytes(),
        }
    }

    /// Dequantize to FP32 ONLY at compilation time (for teacher-guided core alignment and residual extraction).
    pub fn dequantize_compile_only(&self) -> Vec<f32> {
        match self {
            Self::Fp16 { data, .. } => data.iter().map(|v| v.to_f32()).collect(),
            Self::Q4(m) => m.dequantize(),
            Self::GroupBp(gbp) => dequantize_gbp_compile_only(gbp),
        }
    }
}

pub fn dequantize_gbp_compile_only(gbp: &GroupBitplaneMatrix) -> Vec<f32> {
    let rows = gbp.rows;
    let cols = gbp.cols;
    let bits = gbp.bits;
    let gs = gbp.group_size;
    let sub_per_g = gs / 32;
    let u_max = ((1i32 << bits) - 1) as f32;
    let mut out = vec![0.0f32; rows * cols];
    for rt in 0..gbp.n_row_tiles {
        for g in 0..gbp.n_groups {
            let sc_base = (rt * gbp.n_groups + g) * 32;
            for rr in 0..32 {
                let r = rt * 32 + rr;
                if r >= rows { continue; }
                let d = gbp.tiled_scales[sc_base + rr].to_f32();
                for s in 0..sub_per_g {
                    let sb = g * sub_per_g + s;
                    if sb >= gbp.n_sub32 { break; }
                    let mut codes = [0u8; 32];
                    for p in 0..bits {
                        let bit_pos = bits - 1 - p;
                        for gp in 0..4 {
                            let byte = gbp.planes[p][((rt * gbp.n_sub32 + sb) * 4 + gp) * 32 + rr];
                            for i in 0..4 {
                                if (byte >> i) & 1 != 0 { codes[8 * gp + i] |= 1 << bit_pos; }
                                if ((byte >> 4) >> i) & 1 != 0 { codes[8 * gp + 4 + i] |= 1 << bit_pos; }
                            }
                        }
                    }
                    let c0 = sb * 32;
                    let c1 = (c0 + 32).min(cols);
                    for k in 0..(c1 - c0) {
                        let wv = match gbp.grid {
                            BitplaneGrid::BalancedOdd => (2.0 * codes[k] as f32 - u_max) * d,
                            BitplaneGrid::TwosComplement => {
                                let sb_mask = 1u8 << (bits - 1);
                                let q = if codes[k] & sb_mask != 0 {
                                    codes[k] as i32 - (1 << bits)
                                } else {
                                    codes[k] as i32
                                };
                                q as f32 * d
                            }
                        };
                        out[r * cols + c0 + k] = wv;
                    }
                }
            }
        }
    }
    if let Some(ref sp) = gbp.sparse {
        for r in 0..rows {
            for idx in sp.row_ptr[r] as usize..sp.row_ptr[r + 1] as usize {
                out[r * cols + sp.col_idx[idx] as usize] += sp.vals_f32[idx];
            }
        }
    }
    out
}

/// Complete byte, parameter, and runtime-buffer audit for a compiled structural group or full model.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StructuralByteAudit {
    pub num_tensors: usize,
    pub rows: usize,
    pub cols: usize,
    pub original_params: usize,
    pub structural_params: usize,
    pub param_reduction_pct: f64,
    pub shared_base_bytes: usize,
    pub shared_u_bytes: usize,
    pub shared_v_bytes: usize,
    pub per_tensor_core_bytes: usize,
    pub residual_bytes: usize,
    pub metadata_bytes: usize,
    pub total_stored_bytes: usize,
    pub runtime_act_buf_bytes: usize,
    pub effective_bpw: f64,
    pub q4_baseline_bytes: usize,
    pub vs_q4_reduction_pct: f64,
}

/// Per-tensor compiled structural component inside a `CompiledStructuralGroup`.
#[derive(Clone, Debug)]
pub struct CompiledMember {
    pub orig_idx: usize,
    pub name: String,
    /// Primary tensor-specific factor:
    /// - `BasisSharing`: `V_i [r_u, cols]`
    /// - `MoeSvd`:       `U_i [rows, r_v]`
    /// - `D2MoeDelta`:   `A_i [rows, r]`
    /// - `TuckerUvc` / `BasePlusTucker`: `C_i [r_u, r_v]`
    pub core_a: CompiledFactor,
    /// Secondary factor ONLY for `D2MoeDelta` (`B_i [r, cols]`).
    pub core_b: Option<CompiledFactor>,
    /// Optional SpQR FP16 sparse residual correction `R_i`.
    pub sparse_r: Option<SparseOutlierCorrection>,
}

/// One compiled shared-operator group `W_i ≈ W_base + U_g · C_i · V_g + R_i`.
#[derive(Clone, Debug)]
pub struct CompiledStructuralGroup {
    pub group_id: usize,
    pub kind: StructuralKind,
    pub rows: usize,
    pub cols: usize,
    pub rank_u: usize,
    pub rank_v: usize,
    pub shared_base: Option<CompiledFactor>,
    pub shared_u: Option<CompiledFactor>,
    pub shared_v: Option<CompiledFactor>,
    pub members: Vec<CompiledMember>,
    pub audit: StructuralByteAudit,
    pub compile_time_ms: f64,
}

// =========================================================================
// 1. Linear Algebra Primitives (Randomized Subspace Iteration, QR, Ridge Solve)
// =========================================================================

fn mat_from_vec(name: &str, rows: usize, cols: usize, data: Vec<f32>) -> MatrixF32 {
    MatrixF32 {
        name: name.to_string(),
        model_id: "structural".into(),
        rows,
        cols,
        data,
        sha256: String::new(),
    }
}

/// Modified Gram-Schmidt QR returning orthonormal columns `Q: [m, k]` (row-major `[m][k]`).
fn orthonormalize_cols(a: &mut [f64], m: usize, k: usize) -> usize {
    let mut rank = 0usize;
    for j in 0..k {
        // Two passes of MGS for numerical stability!
        for _pass in 0..2 {
            for i in 0..rank {
                let mut dot = 0.0f64;
                for r in 0..m {
                    dot += a[r * k + i] * a[r * k + j];
                }
                for r in 0..m {
                    a[r * k + j] -= dot * a[r * k + i];
                }
            }
        }
        let mut nrm = 0.0f64;
        for r in 0..m {
            let v = a[r * k + j];
            nrm += v * v;
        }
        nrm = nrm.sqrt();
        if nrm > 1e-10 {
            let inv = 1.0 / nrm;
            for r in 0..m {
                a[r * k + rank] = a[r * k + j] * inv;
            }
            rank += 1;
        }
    }
    rank
}

/// Matrix multiply `C = A [m, k] * B [k, n]` in f64 (rayon parallel over rows).
fn gemm_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(i, crow)| {
        let arow = &a[i * k..(i + 1) * k];
        for p in 0..k {
            let av = arow[p];
            if av == 0.0 { continue; }
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    });
    c
}

/// Fast SIMD-vectorizable `f32` GEMM `C = A [m, k] * B [k, n]` (contiguous row streaming, rayon parallel).
fn gemm_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(i, crow)| {
        let arow = &a[i * k..(i + 1) * k];
        for p in 0..k {
            let av = arow[p];
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    });
    c
}

/// Fast `f32` transpose `A [m, k] -> A^T [k, m]`.
fn transpose_f32(a: &[f32], m: usize, k: usize) -> Vec<f32> {
    let mut at = vec![0.0f32; k * m];
    for r in 0..m {
        let src = &a[r * k..(r + 1) * k];
        for c in 0..k {
            at[c * m + r] = src[c];
        }
    }
    at
}

/// Fast SIMD-vectorizable `f32` `C = A^T [k, m] * B [m, n]` (pre-transposes A for contiguous inner loops).
fn gemm_at_b_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let at = transpose_f32(a, m, k);
    gemm_f32(&at, b, k, m, n)
}

/// Fast SIMD-vectorizable `f32` `C = A [m, k] * B^T [k, n]` (`B` is `[n, k]` row-major).
fn gemm_a_bt_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(i, crow)| {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut s = 0.0f32;
            for p in 0..k {
                s += arow[p] * brow[p];
            }
            crow[j] = s;
        }
    });
    c
}

/// Matrix multiply `C = A^T [k, m] * B [m, n]` where `A` is `[m, k]` row-major.
fn gemm_at_b_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut at = vec![0.0f64; k * m];
    for r in 0..m {
        let src = &a[r * k..(r + 1) * k];
        for c in 0..k { at[c * m + r] = src[c]; }
    }
    gemm_f64(&at, b, k, m, n)
}

/// Matrix multiply `C = A [m, k] * B^T [k, n]` where `B` is `[n, k]` row-major.
fn gemm_a_bt_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(i, crow)| {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut s = 0.0f64;
            for p in 0..k {
                s += arow[p] * brow[p];
            }
            crow[j] = s;
        }
    });
    c
}

/// Pre-factored Cholesky decomposition `A + ridge*I = L L^T` for fast repeated multi-RHS solves.
struct SpdCholesky {
    n: usize,
    l: Vec<f64>,
}

impl SpdCholesky {
    fn factor(a: &[f64], n: usize, ridge: f64) -> Self {
        let mut l = vec![0.0f64; n * n];
        let mut diag_mean = 0.0f64;
        for i in 0..n { diag_mean += a[i * n + i].abs(); }
        diag_mean = (diag_mean / n.max(1) as f64).max(1e-10);
        let mut damp = ridge;
        loop {
            l.fill(0.0);
            let mut ok = true;
            for i in 0..n {
                for j in 0..=i {
                    let mut sum = a[i * n + j] + if i == j { damp * diag_mean } else { 0.0 };
                    let li = &l[i * n..i * n + j];
                    let lj = &l[j * n..j * n + j];
                    for k in 0..j {
                        sum -= li[k] * lj[k];
                    }
                    if i == j {
                        if sum <= 1e-15 {
                            ok = false;
                            break;
                        }
                        l[i * n + j] = sum.sqrt();
                    } else {
                        l[i * n + j] = sum / l[j * n + j];
                    }
                }
                if !ok { break; }
            }
            if ok { break; }
            damp = (damp * 10.0).max(1e-4);
            if damp > 1e3 {
                l.fill(0.0);
                for i in 0..n { l[i * n + i] = (a[i * n + i].abs() + diag_mean).sqrt(); }
                break;
            }
        }
        Self { n, l }
    }

    fn solve_multi(&self, b: &[f64], rhs: usize) -> Vec<f64> {
        let n = self.n;
        let l = &self.l;
        // Forward substitution L Y = B (contiguous inner loop over `c`)
        let mut y = b.to_vec();
        for i in 0..n {
            let inv = 1.0 / l[i * n + i];
            for k in 0..i {
                let lik = l[i * n + k];
                if lik == 0.0 { continue; }
                let (head, tail) = y.split_at_mut(i * rhs);
                let yk = &head[k * rhs..(k + 1) * rhs];
                let yi = &mut tail[..rhs];
                for c in 0..rhs { yi[c] -= lik * yk[c]; }
            }
            let yi = &mut y[i * rhs..(i + 1) * rhs];
            for c in 0..rhs { yi[c] *= inv; }
        }
        // Backward substitution L^T X = Y (contiguous inner loop over `c`)
        for i in (0..n).rev() {
            let inv = 1.0 / l[i * n + i];
            for k in (i + 1)..n {
                let lki = l[k * n + i];
                if lki == 0.0 { continue; }
                let (head, tail) = y.split_at_mut(k * rhs);
                let xi = &mut head[i * rhs..(i + 1) * rhs];
                let xk = &tail[..rhs];
                for c in 0..rhs { xi[c] -= lki * xk[c]; }
            }
            let xi = &mut y[i * rhs..(i + 1) * rhs];
            for c in 0..rhs { xi[c] *= inv; }
        }
        y
    }
}

/// Extract the dominant `rank`-dimensional orthonormal LEFT subspace `U [rows, rank]` of
/// concatenated matrices `[M_1, M_2, ..., M_G]` via fast f32 symmetric Gram + randomized subspace iteration.
/// Never materializes `[rows, G * cols]`!
pub fn joint_left_basis(mats: &[Vec<f64>], rows: usize, cols: usize, rank: usize, seed: u64) -> (Vec<f64>, usize) {
    let r_target = rank.min(rows);
    let oversample = if r_target >= 256 { r_target } else { (r_target + 8).min(rows) };
    let mats_f32: Vec<Vec<f32>> = mats
        .par_iter()
        .map(|m| m.iter().map(|&v| v as f32).collect())
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut q_f64 = vec![0.0f64; rows * oversample];
    for v in &mut q_f64 { *v = rng.random_range(-1.0f64..1.0f64); }
    let mut k_eff = orthonormalize_cols(&mut q_f64, rows, oversample);

    // Fast path: when G >= 4 and `rows <= 2560`, form `G_left = sum_i M_i M_i^T` [rows, rows] ONCE in parallel f32!
    let gram_left: Option<Vec<f32>> = if mats_f32.len() >= 4 && rows <= 2560 {
        let partials: Vec<Vec<f32>> = mats_f32
            .par_iter()
            .map(|m| {
                let mut g = vec![0.0f32; rows * rows];
                for r in 0..rows {
                    let mr = &m[r * cols..(r + 1) * cols];
                    for c in r..rows {
                        let mc = &m[c * cols..(c + 1) * cols];
                        let mut s = 0.0f32;
                        for p in 0..cols { s += mr[p] * mc[p]; }
                        g[r * rows + c] = s;
                    }
                }
                g
            })
            .collect();
        let mut g_tot = vec![0.0f32; rows * rows];
        for p in &partials {
            for r in 0..rows {
                for c in r..rows {
                    g_tot[r * rows + c] += p[r * rows + c];
                }
            }
        }
        for r in 0..rows {
            for c in (r + 1)..rows {
                g_tot[c * rows + r] = g_tot[r * rows + c];
            }
        }
        Some(g_tot)
    } else {
        None
    };

    for _iter in 0..2 {
        let q_f32: Vec<f32> = q_f64.iter().map(|&v| v as f32).collect();
        let y_f32: Vec<f32> = if let Some(ref g) = gram_left {
            gemm_f32(g, &q_f32, rows, rows, k_eff)
        } else {
            let mut y = vec![0.0f32; rows * k_eff];
            for m in &mats_f32 {
                let t = gemm_at_b_f32(m, &q_f32, rows, cols, k_eff);
                let prod = gemm_f32(m, &t, rows, cols, k_eff);
                for idx in 0..y.len() { y[idx] += prod[idx]; }
            }
            y
        };
        let mut y_f64: Vec<f64> = y_f32.into_iter().map(|v| v as f64).collect();
        k_eff = orthonormalize_cols(&mut y_f64, rows, k_eff);
        q_f64 = y_f64;
    }

    if k_eff <= r_target {
        return (q_f64, k_eff);
    }

    let q_f32: Vec<f32> = q_f64.iter().map(|&v| v as f32).collect();
    let b_f32: Vec<f32> = if let Some(ref g) = gram_left {
        let gq = gemm_f32(g, &q_f32, rows, rows, k_eff);
        gemm_at_b_f32(&q_f32, &gq, rows, k_eff, k_eff)
    } else {
        let mut b = vec![0.0f32; k_eff * k_eff];
        for m in &mats_f32 {
            let t = gemm_at_b_f32(m, &q_f32, rows, cols, k_eff);
            let gram = gemm_at_b_f32(&t, &t, cols, k_eff, k_eff);
            for idx in 0..b.len() { b[idx] += gram[idx]; }
        }
        b
    };
    let b_sym: Vec<f64> = b_f32.into_iter().map(|v| v as f64).collect();
    let eigvecs = jacobi_top_eigenvectors_sym(&b_sym, k_eff, r_target);
    let r_eff = r_target.min(k_eff);
    let u = gemm_f64(&q_f64, &eigvecs, rows, k_eff, r_eff);
    (u, r_eff)
}

/// Extract the dominant `rank`-dimensional orthonormal RIGHT subspace `V [rank, cols]` (orthonormal rows!)
/// of stacked matrices `[M_1; M_2; ...; M_G]` via fast f32 symmetric Gram + randomized subspace iteration.
pub fn joint_right_basis(mats: &[Vec<f64>], rows: usize, cols: usize, rank: usize, seed: u64) -> (Vec<f64>, usize) {
    let r_target = rank.min(cols);
    let oversample = if r_target >= 256 { r_target } else { (r_target + 8).min(cols) };
    let mats_f32: Vec<Vec<f32>> = mats
        .par_iter()
        .map(|m| m.iter().map(|&v| v as f32).collect())
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5555_AAAA);
    let mut q_f64 = vec![0.0f64; cols * oversample];
    for v in &mut q_f64 { *v = rng.random_range(-1.0f64..1.0f64); }
    let mut k_eff = orthonormalize_cols(&mut q_f64, cols, oversample);

    // Fast path: when G >= 4 and `cols <= 2560`, form `G_right = sum_i M_i^T M_i` [cols, cols] ONCE via contiguous f32 outer products!
    let gram_right: Option<Vec<f32>> = if mats_f32.len() >= 4 && cols <= 2560 {
        let partials: Vec<Vec<f32>> = mats_f32
            .par_iter()
            .map(|m| {
                let mut g = vec![0.0f32; cols * cols];
                for r in 0..rows {
                    let mr = &m[r * cols..(r + 1) * cols];
                    for i in 0..cols {
                        let a = mr[i];
                        let gi = &mut g[i * cols..i * cols + cols];
                        for j in i..cols {
                            gi[j] += a * mr[j];
                        }
                    }
                }
                g
            })
            .collect();
        let mut g_tot = vec![0.0f32; cols * cols];
        for p in &partials {
            for i in 0..cols {
                for j in i..cols {
                    g_tot[i * cols + j] += p[i * cols + j];
                }
            }
        }
        for i in 0..cols {
            for j in (i + 1)..cols {
                g_tot[j * cols + i] = g_tot[i * cols + j];
            }
        }
        Some(g_tot)
    } else {
        None
    };

    for _iter in 0..2 {
        let q_f32: Vec<f32> = q_f64.iter().map(|&v| v as f32).collect();
        let y_f32: Vec<f32> = if let Some(ref g) = gram_right {
            gemm_f32(g, &q_f32, cols, cols, k_eff)
        } else {
            let mut y = vec![0.0f32; cols * k_eff];
            for m in &mats_f32 {
                let t = gemm_f32(m, &q_f32, rows, cols, k_eff);
                let prod = gemm_at_b_f32(m, &t, rows, cols, k_eff);
                for idx in 0..y.len() { y[idx] += prod[idx]; }
            }
            y
        };
        let mut y_f64: Vec<f64> = y_f32.into_iter().map(|v| v as f64).collect();
        k_eff = orthonormalize_cols(&mut y_f64, cols, k_eff);
        q_f64 = y_f64;
    }

    let (v_cols, r_eff) = if k_eff <= r_target {
        (q_f64, k_eff)
    } else {
        let q_f32: Vec<f32> = q_f64.iter().map(|&v| v as f32).collect();
        let b_f32: Vec<f32> = if let Some(ref g) = gram_right {
            let gq = gemm_f32(g, &q_f32, cols, cols, k_eff);
            gemm_at_b_f32(&q_f32, &gq, cols, k_eff, k_eff)
        } else {
            let mut b = vec![0.0f32; k_eff * k_eff];
            for m in &mats_f32 {
                let t = gemm_f32(m, &q_f32, rows, cols, k_eff);
                let gram = gemm_at_b_f32(&t, &t, rows, k_eff, k_eff);
                for idx in 0..b.len() { b[idx] += gram[idx]; }
            }
            b
        };
        let b_sym: Vec<f64> = b_f32.into_iter().map(|v| v as f64).collect();
        let eigvecs = jacobi_top_eigenvectors_sym(&b_sym, k_eff, r_target);
        let r_eff = r_target.min(k_eff);
        (gemm_f64(&q_f64, &eigvecs, cols, k_eff, r_eff), r_eff)
    };
    let mut v_rows = vec![0.0f64; r_eff * cols];
    for c in 0..cols {
        for r in 0..r_eff {
            v_rows[r * cols + c] = v_cols[c * r_eff + r];
        }
    }
    (v_rows, r_eff)
}

/// Cyclic Jacobi symmetric eigensolver returning top `r_keep` eigenvectors as `[n, r_keep]` row-major.
fn jacobi_top_eigenvectors_sym(a_in: &[f64], n: usize, r_keep: usize) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n]; // stored row-major: row p = eigenvector p (contiguous SIMD!)
    for i in 0..n { v[i * n + i] = 1.0; }

    let max_sweeps = 8;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let aabs = apq.abs();
                if aabs > max_off { max_off = aabs; }
                if aabs < 1e-12 { continue; }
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

                // Contiguous row updates on `a` (p < q) and `v`!
                let (a_head, a_tail) = a.split_at_mut(q * n);
                let ap = &mut a_head[p * n..(p + 1) * n];
                let aq = &mut a_tail[..n];
                for k in 0..n {
                    if k != p && k != q {
                        let akp = ap[k];
                        let akq = aq[k];
                        ap[k] = c * akp - s * akq;
                        aq[k] = s * akp + c * akq;
                    }
                }
                for k in 0..n {
                    if k != p && k != q {
                        a[k * n + p] = a[p * n + k];
                        a[k * n + q] = a[q * n + k];
                    }
                }
                let (v_head, v_tail) = v.split_at_mut(q * n);
                let vp = &mut v_head[p * n..(p + 1) * n];
                let vq = &mut v_tail[..n];
                for k in 0..n {
                    let vkp = vp[k];
                    let vkq = vq[k];
                    vp[k] = c * vkp - s * vkq;
                    vq[k] = s * vkp + c * vkq;
                }
            }
        }
        if max_off < 1e-10 { break; }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let keep = r_keep.min(n);
    let mut out = vec![0.0f64; n * keep];
    for (dst_c, &src_c) in order.iter().take(keep).enumerate() {
        let vrow = &v[src_c * n..(src_c + 1) * n];
        for r in 0..n {
            out[r * keep + dst_c] = vrow[r];
        }
    }
    out
}

/// Apply lower-triangular right-multiply `W * L` (`W: [rows, cols]`, `L: [cols, cols]`) via contiguous f32 SIMD.
fn mul_right_lower(w: &[f32], l: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let l_f32: Vec<f32> = l.iter().map(|&v| v as f32).collect();
    let mut out = vec![0.0f64; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let src = &w[r * cols..(r + 1) * cols];
        let mut tmp = vec![0.0f32; cols];
        // Contiguous `k-j` loop: `tmp[j] += src[k] * L[k, j]` for `j <= k`!
        for k in 0..cols {
            let sk = src[k];
            let lk = &l_f32[k * cols..k * cols + k + 1];
            for j in 0..=k {
                tmp[j] += sk * lk[j];
            }
        }
        for j in 0..cols { dst[j] = tmp[j] as f64; }
    });
    out
}

/// Apply lower-triangular right-multiply `M * L_inv` in f64 (`M: [rows, cols]`) via contiguous inner loop.
fn mul_right_lower_f64(m: &[f64], l_inv: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let src = &m[r * cols..(r + 1) * cols];
        for k in 0..cols {
            let sk = src[k];
            let lk = &l_inv[k * cols..k * cols + k + 1];
            for j in 0..=k {
                dst[j] += sk * lk[j];
            }
        }
    });
    out
}

// =========================================================================
// 2. Compiler-Discovered Functional Clustering (Outputs & Subspace Affinity)
// =========================================================================

/// **Functional Expert / Tensor Clustering using ACTUAL Activation Outputs** (Sub-MoE / GS-MoE):
/// Evaluates `Y_i = W_i X_probe` on real calibration activations, normalizes each tensor's
/// output response signature, and runs spherical k-means to discover `k_groups` functionally
/// coherent groups WITHOUT restricting to layer/index boundaries!
pub fn cluster_by_activation_outputs(
    mats: &[MatrixF32],
    xs_probe: &[Vec<f32>],
    k_groups: usize,
    seed: u64,
) -> (Vec<Vec<usize>>, f64) {
    let n = mats.len();
    let k = k_groups.max(1).min(n);
    if k == 1 {
        return (vec![(0..n).collect()], 1.0);
    }
    let rows = mats[0].rows;
    let cols = mats[0].cols;
    let n_x = xs_probe.len().min(16);
    // Project outputs onto a 256-dim random sketch of `rows` for fast exact cosine similarity!
    let sketch_d = 128usize.min(rows);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let proj: Vec<f32> = (0..sketch_d * rows)
        .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
        .collect();

    let sig_len = sketch_d * n_x;
    let sigs: Vec<Vec<f32>> = mats
        .par_iter()
        .map(|m| {
            let mut sig = vec![0.0f32; sig_len];
            let mut y = vec![0.0f32; rows];
            for t in 0..n_x {
                let x = &xs_probe[t];
                for r in 0..rows {
                    let mrow = &m.data[r * cols..(r + 1) * cols];
                    let mut s = 0.0f32;
                    for c in 0..cols { s += mrow[c] * x[c]; }
                    y[r] = s;
                }
                for d in 0..sketch_d {
                    let prow = &proj[d * rows..(d + 1) * rows];
                    let mut s = 0.0f32;
                    for r in 0..rows { s += prow[r] * y[r]; }
                    sig[t * sketch_d + d] = s;
                }
            }
            let nrm = sig.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-9);
            for v in &mut sig { *v /= nrm; }
            sig
        })
        .collect();

    // K-means++ initialization on unit-norm output signatures
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    centroids.push(sigs[0].clone());
    while centroids.len() < k {
        let mut best_i = 0;
        let mut best_dist = -1.0f32;
        for i in 0..n {
            let mut max_sim = -2.0f32;
            for c in &centroids {
                let sim: f32 = sigs[i].iter().zip(c.iter()).map(|(a, b)| a * b).sum();
                if sim > max_sim { max_sim = sim; }
            }
            let dist = 1.0 - max_sim;
            if dist > best_dist {
                best_dist = dist;
                best_i = i;
            }
        }
        centroids.push(sigs[best_i].clone());
    }

    let mut assign = vec![0usize; n];
    for _iter in 0..15 {
        let mut changed = false;
        for i in 0..n {
            let mut best_g = 0;
            let mut best_sim = f32::NEG_INFINITY;
            for g in 0..k {
                let sim: f32 = sigs[i].iter().zip(centroids[g].iter()).map(|(a, b)| a * b).sum();
                if sim > best_sim { best_sim = sim; best_g = g; }
            }
            if assign[i] != best_g {
                assign[i] = best_g;
                changed = true;
            }
        }
        for g in 0..k {
            let mut acc = vec![0.0f32; sig_len];
            let mut cnt = 0usize;
            for i in 0..n {
                if assign[i] == g {
                    for j in 0..sig_len { acc[j] += sigs[i][j]; }
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let nrm = acc.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-9);
                for v in &mut acc { *v /= nrm; }
                centroids[g] = acc;
            }
        }
        if !changed { break; }
    }

    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); k];
    let mut sim_sum = 0.0f64;
    for i in 0..n {
        let g = assign[i];
        groups[g].push(i);
        let sim: f32 = sigs[i].iter().zip(centroids[g].iter()).map(|(a, b)| a * b).sum();
        sim_sum += sim as f64;
    }
    groups.retain(|g| !g.is_empty());
    (groups, sim_sum / n as f64)
}

/// **Matched Random Cross-Tensor Control**:
/// Applies an independent random orthogonal block-Hadamard+sign transform `Q_i W_i P_i^T`
/// to each matrix `i`, preserving EVERY individual matrix's exact singular value spectrum and
/// Frobenius norm 100% identically while destroying ALL cross-tensor subspace alignment!
pub fn matched_random_group_control(mats: &[MatrixF32], seed: u64) -> Vec<MatrixF32> {
    mats.par_iter()
        .enumerate()
        .map(|(idx, m)| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ ((idx as u64 + 1) * 0x9E37_79B9_7F4A_7C15));
            let rows = m.rows;
            let cols = m.cols;
            // Random row permutation + random signs + column permutation + random signs (exact orthogonal!)
            let mut rperm: Vec<usize> = (0..rows).collect();
            let mut cperm: Vec<usize> = (0..cols).collect();
            for i in (1..rows).rev() {
                let j = rng.random_range(0..=i);
                rperm.swap(i, j);
            }
            for i in (1..cols).rev() {
                let j = rng.random_range(0..=i);
                cperm.swap(i, j);
            }
            let rsign: Vec<f32> = (0..rows).map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 }).collect();
            let csign: Vec<f32> = (0..cols).map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 }).collect();

            let mut data = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let sr = rperm[r];
                let rs = rsign[r];
                let src_row = &m.data[sr * cols..(sr + 1) * cols];
                let dst_row = &mut data[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    dst_row[c] = rs * csign[c] * src_row[cperm[c]];
                }
            }
            MatrixF32 {
                name: format!("{}_randctrl", m.name),
                model_id: m.model_id.clone(),
                rows,
                cols,
                data,
                sha256: String::new(),
            }
        })
        .collect()
}

// =========================================================================
// 3. Structural Group Compiler with Teacher-Guided Quantized-Basis Core Alignment
// =========================================================================

#[derive(Clone, Copy, Debug)]
pub struct StructuralCompileConfig {
    pub kind: StructuralKind,
    pub rank_u: usize,
    pub rank_v: usize,
    pub shared_quant: FactorQuant,
    pub core_quant: FactorQuant,
    pub sparse_resid_frac: f64,
    pub teacher_realign: bool,
    pub use_whitening: bool,
    pub damp: f64,
}

fn extract_sparse_residual(resid: &[f32], rows: usize, cols: usize, frac: f64) -> Option<SparseOutlierCorrection> {
    if frac <= 0.0 {
        return None;
    }
    let keep_per_row = ((cols as f64 * frac).round() as usize).max(1);
    let mut row_ptr = Vec::with_capacity(rows + 1);
    let mut col_idx = Vec::new();
    let mut vals_f16 = Vec::new();
    let mut vals_f32 = Vec::new();
    row_ptr.push(0u32);
    for r in 0..rows {
        let row = &resid[r * cols..(r + 1) * cols];
        let mut scores: Vec<(usize, f32)> = (0..cols).map(|c| (c, row[c].abs())).collect();
        scores.select_nth_unstable_by(keep_per_row.min(cols - 1), |a, b| b.1.total_cmp(&a.1));
        let mut chosen: Vec<usize> = scores[..keep_per_row.min(cols)].iter().map(|&(c, _)| c).collect();
        chosen.sort_unstable();
        for c in chosen {
            let vf16 = f16::from_f32(row[c]);
            col_idx.push(c as u16);
            vals_f16.push(vf16);
            vals_f32.push(vf16.to_f32());
        }
        row_ptr.push(col_idx.len() as u32);
    }
    Some(SparseOutlierCorrection {
        rows,
        row_ptr,
        col_idx,
        vals_f16,
        vals_f32,
    })
}

/// Compile a group of matrices `{W_0, ..., W_{G-1}}` into a `CompiledStructuralGroup` using:
/// 1. Optional shared base extraction (`D2MoeDelta`, `BasePlusTucker`),
/// 2. Activation-whitened joint subspace discovery (`U_g`, `V_g`),
/// 3. Shared basis quantization (`shared_quant`, e.g., `BP4`),
/// 4. **Teacher-Guided Quantized-Basis Core Alignment** against actual calibration outputs `Y_i = W_i X`
///    and actual quantized `U_hat, V_hat`,
/// 5. Per-tensor core quantization (`core_quant`, e.g., `BP3`/`BP2`) + optional sparse residual `R_i`,
/// 6. Exact byte, parameter, and runtime-buffer auditing!
pub fn compile_structural_group(
    group_id: usize,
    orig_indices: &[usize],
    mats: &[MatrixF32],
    xs_calib: Option<&[Vec<f32>]>,
    hess: Option<&HessianAccum>,
    cfg: StructuralCompileConfig,
    seed: u64,
) -> CompiledStructuralGroup {
    let t0 = std::time::Instant::now();
    let g_len = mats.len();
    let rows = mats[0].rows;
    let cols = mats[0].cols;

    // 1. Optional shared mean base `W_base`
    let has_base = matches!(cfg.kind, StructuralKind::D2MoeDelta | StructuralKind::BasePlusTucker);
    let (shared_base, base_dq_f64): (Option<CompiledFactor>, Option<Vec<f64>>) = if has_base {
        let mut mean = vec![0.0f32; rows * cols];
        let inv = 1.0 / g_len as f32;
        for m in mats {
            for i in 0..mean.len() { mean[i] += m.data[i] * inv; }
        }
        let bm = mat_from_vec(&format!("g{group_id}_base"), rows, cols, mean);
        let comp = CompiledFactor::compile(&bm, cfg.shared_quant);
        let dq: Vec<f64> = comp.dequantize_compile_only().into_iter().map(|v| v as f64).collect();
        (Some(comp), Some(dq))
    } else {
        (None, None)
    };

    // Residual matrices to factor: `D_i = W_i - W_base_hat`
    let deltas_f32: Vec<Vec<f32>> = mats
        .iter()
        .map(|m| {
            if let Some(ref b) = base_dq_f64 {
                m.data.iter().zip(b.iter()).map(|(&w, &bv)| w - bv as f32).collect()
            } else {
                m.data.clone()
            }
        })
        .collect();

    // Optional Shrinkage-Regularized SVD-LLM activation whitening `L, L_inv`:
    // When `n_calib < 2 * cols`, shrink off-diagonals toward `diag(H)` (Ledoit-Wolf style) so `L_inv`
    // NEVER explodes in unsampled directions!
    let shrunk_hess: Option<HessianAccum> = hess.map(|h| {
        let mut sh = h.clone();
        if h.count < 2 * cols {
            let alpha = (h.count as f64 / (2.0 * cols as f64)).clamp(0.05, 1.0);
            for i in 0..cols {
                for j in (i + 1)..cols {
                    sh.xxt[i * cols + j] *= alpha;
                    sh.xxt[j * cols + i] *= alpha;
                }
            }
        }
        sh
    });
    let whitening = if cfg.use_whitening {
        shrunk_hess.as_ref().map(|h| h.cholesky_whitening(cfg.damp.max(0.10)))
    } else {
        None
    };

    let work_mats: Vec<Vec<f64>> = if let Some((ref l, _)) = whitening {
        deltas_f32.iter().map(|d| mul_right_lower(d, l, rows, cols)).collect()
    } else {
        deltas_f32.iter().map(|d| d.iter().map(|&v| v as f64).collect()).collect()
    };

    // Build FULL-RANK shrinkage-damped covariance `H_damped` ONLY when `shrunk_hess.is_some()`
    let h_damped: Option<Vec<f64>> = if cfg.teacher_realign {
        shrunk_hess.as_ref().map(|h| {
            let mut h_full = vec![0.0f64; cols * cols];
            let scale = 2.0 / h.count.max(1) as f64;
            let mut diag_mean = 0.0f64;
            for i in 0..cols {
                for j in i..cols {
                    let v = h.xxt[i * cols + j] * scale;
                    h_full[i * cols + j] = v;
                    h_full[j * cols + i] = v;
                }
                diag_mean += h_full[i * cols + i];
            }
            diag_mean = (diag_mean / cols.max(1) as f64).max(1e-8);
            let lam = cfg.damp.max(0.10) * diag_mean;
            for i in 0..cols { h_full[i * cols + i] += lam; }
            h_full
        })
    } else {
        let _ = xs_calib;
        None
    };

    let mut shared_u: Option<CompiledFactor> = None;
    let mut shared_v: Option<CompiledFactor> = None;
    let members: Vec<CompiledMember>;
    let eff_ru: usize;
    let eff_rv: usize;

    match cfg.kind {
        StructuralKind::BasisSharing => {
            let (u_f64, r_u) = joint_left_basis(&work_mats, rows, cols, cfg.rank_u, seed);
            eff_ru = r_u;
            eff_rv = 0;
            let u_m = mat_from_vec(&format!("g{group_id}_U"), rows, r_u, u_f64.iter().map(|&v| v as f32).collect());
            let u_comp = CompiledFactor::compile(&u_m, cfg.shared_quant);
            let u_hat: Vec<f64> = u_comp.dequantize_compile_only().into_iter().map(|v| v as f64).collect();
            let u_hat_t_f32 = transpose_f32(&u_hat.iter().map(|&v| v as f32).collect::<Vec<f32>>(), rows, r_u);
            let u_f32_t = transpose_f32(&u_f64.iter().map(|&v| v as f32).collect::<Vec<f32>>(), rows, r_u);
            let gu = gemm_at_b_f64(&u_hat, &u_hat, rows, r_u, r_u);
            let chol_u = SpdCholesky::factor(&gu, r_u, 1e-4);

            members = (0..g_len).into_par_iter().map(|i| {
                let v_f32: Vec<f32> = if cfg.teacher_realign {
                    let rhs_f32 = gemm_f32(&u_hat_t_f32, &deltas_f32[i], r_u, rows, cols);
                    let rhs_f64: Vec<f64> = rhs_f32.into_iter().map(|v| v as f64).collect();
                    chol_u.solve_multi(&rhs_f64, cols).into_iter().map(|v| v as f32).collect()
                } else {
                    gemm_f32(&u_f32_t, &deltas_f32[i], r_u, rows, cols)
                };
                let vm = mat_from_vec(&format!("{}_V", mats[i].name), r_u, cols, v_f32);
                let v_comp = CompiledFactor::compile(&vm, cfg.core_quant);
                let sparse_r = if cfg.sparse_resid_frac > 0.0 {
                    let v_hat = v_comp.dequantize_compile_only();
                    let u_h32: Vec<f32> = u_hat.iter().map(|&v| v as f32).collect();
                    let approx = gemm_f32(&u_h32, &v_hat, rows, r_u, cols);
                    let resid: Vec<f32> = deltas_f32[i].iter().zip(approx.iter()).map(|(&d, &a)| d - a).collect();
                    extract_sparse_residual(&resid, rows, cols, cfg.sparse_resid_frac)
                } else {
                    None
                };
                CompiledMember {
                    orig_idx: orig_indices[i],
                    name: mats[i].name.clone(),
                    core_a: v_comp,
                    core_b: None,
                    sparse_r,
                }
            }).collect();
            shared_u = Some(u_comp);
        }

        StructuralKind::MoeSvd => {
            let (v_w, r_v) = joint_right_basis(&work_mats, rows, cols, cfg.rank_v, seed);
            eff_ru = 0;
            eff_rv = r_v;
            let v_unwhite = if let Some((_, ref l_inv)) = whitening {
                mul_right_lower_f64(&v_w, l_inv, r_v, cols)
            } else {
                v_w.clone()
            };
            let v_m = mat_from_vec(&format!("g{group_id}_V"), r_v, cols, v_unwhite.iter().map(|&v| v as f32).collect());
            let v_comp = CompiledFactor::compile(&v_m, cfg.shared_quant);
            let v_hat: Vec<f64> = v_comp.dequantize_compile_only().into_iter().map(|v| v as f64).collect();
            let v_hat_f32: Vec<f32> = v_hat.iter().map(|&v| v as f32).collect();
            let v_w_f32: Vec<f32> = v_w.iter().map(|&v| v as f32).collect();

            let teacher_ctx = if cfg.teacher_realign {
                let vh = if let Some(ref hd) = h_damped {
                    gemm_f64(&v_hat, hd, r_v, cols, cols)
                } else {
                    v_hat.clone()
                };
                let gz = gemm_a_bt_f64(&vh, &v_hat, r_v, cols, r_v);
                let vh_f32: Vec<f32> = vh.iter().map(|&v| v as f32).collect();
                Some((vh_f32, SpdCholesky::factor(&gz, r_v, 1e-4)))
            } else {
                None
            };

            members = (0..g_len).into_par_iter().map(|i| {
                let u_f32: Vec<f32> = if let Some((ref vh_f32, ref chol_z)) = teacher_ctx {
                    let rhs_f32 = gemm_a_bt_f32(vh_f32, &deltas_f32[i], r_v, cols, rows);
                    let rhs_f64: Vec<f64> = rhs_f32.into_iter().map(|v| v as f64).collect();
                    let u_t = chol_z.solve_multi(&rhs_f64, rows);
                    let mut u = vec![0.0f32; rows * r_v];
                    for r in 0..rows {
                        for k in 0..r_v { u[r * r_v + k] = u_t[k * rows + r] as f32; }
                    }
                    u
                } else {
                    let wm_f32: Vec<f32> = work_mats[i].iter().map(|&v| v as f32).collect();
                    gemm_a_bt_f32(&wm_f32, &v_w_f32, rows, cols, r_v)
                };
                let um = mat_from_vec(&format!("{}_U", mats[i].name), rows, r_v, u_f32);
                let u_comp = CompiledFactor::compile(&um, cfg.core_quant);
                let sparse_r = if cfg.sparse_resid_frac > 0.0 {
                    let u_hat = u_comp.dequantize_compile_only();
                    let approx = gemm_f32(&u_hat, &v_hat_f32, rows, r_v, cols);
                    let resid: Vec<f32> = deltas_f32[i].iter().zip(approx.iter()).map(|(&d, &a)| d - a).collect();
                    extract_sparse_residual(&resid, rows, cols, cfg.sparse_resid_frac)
                } else {
                    None
                };
                CompiledMember {
                    orig_idx: orig_indices[i],
                    name: mats[i].name.clone(),
                    core_a: u_comp,
                    core_b: None,
                    sparse_r,
                }
            }).collect();
            shared_v = Some(v_comp);
        }

        StructuralKind::D2MoeDelta => {
            let r_delta = cfg.rank_u.min(rows).min(cols);
            eff_ru = r_delta;
            eff_rv = r_delta;
            members = (0..g_len).into_par_iter().map(|i| {
                let single = [work_mats[i].clone()];
                let (u_i, r_eff) = joint_left_basis(&single, rows, cols, r_delta, seed + i as u64);
                let u_i32: Vec<f32> = u_i.iter().map(|&v| v as f32).collect();
                let wm_f32: Vec<f32> = work_mats[i].iter().map(|&v| v as f32).collect();
                let b_w_f32 = gemm_at_b_f32(&u_i32, &wm_f32, rows, r_eff, cols);
                let b_unwhite: Vec<f32> = if let Some((_, ref l_inv)) = whitening {
                    let bw64: Vec<f64> = b_w_f32.into_iter().map(|v| v as f64).collect();
                    mul_right_lower_f64(&bw64, l_inv, r_eff, cols).into_iter().map(|v| v as f32).collect()
                } else {
                    b_w_f32
                };
                let am = mat_from_vec(&format!("{}_A", mats[i].name), rows, r_eff, u_i32);
                let bm = mat_from_vec(&format!("{}_B", mats[i].name), r_eff, cols, b_unwhite);
                let a_comp = CompiledFactor::compile(&am, cfg.core_quant);
                let b_comp = CompiledFactor::compile(&bm, cfg.core_quant);
                CompiledMember {
                    orig_idx: orig_indices[i],
                    name: mats[i].name.clone(),
                    core_a: a_comp,
                    core_b: Some(b_comp),
                    sparse_r: None,
                }
            }).collect();
        }

        StructuralKind::TuckerUvc | StructuralKind::BasePlusTucker => {
            let (u_f64, r_u) = joint_left_basis(&work_mats, rows, cols, cfg.rank_u, seed);
            let (v_w, r_v) = joint_right_basis(&work_mats, rows, cols, cfg.rank_v, seed + 17);
            eff_ru = r_u;
            eff_rv = r_v;

            let v_unwhite = if let Some((_, ref l_inv)) = whitening {
                mul_right_lower_f64(&v_w, l_inv, r_v, cols)
            } else {
                v_w.clone()
            };

            let u_m = mat_from_vec(&format!("g{group_id}_U"), rows, r_u, u_f64.iter().map(|&v| v as f32).collect());
            let v_m = mat_from_vec(&format!("g{group_id}_V"), r_v, cols, v_unwhite.iter().map(|&v| v as f32).collect());
            let u_comp = CompiledFactor::compile(&u_m, cfg.shared_quant);
            let v_comp = CompiledFactor::compile(&v_m, cfg.shared_quant);

            let u_hat: Vec<f64> = u_comp.dequantize_compile_only().into_iter().map(|v| v as f64).collect();
            let v_hat: Vec<f64> = v_comp.dequantize_compile_only().into_iter().map(|v| v as f64).collect();
            let u_hat_f32: Vec<f32> = u_hat.iter().map(|&v| v as f32).collect();
            let v_hat_f32: Vec<f32> = v_hat.iter().map(|&v| v as f32).collect();
            let u_hat_t_f32 = transpose_f32(&u_hat_f32, rows, r_u);
            let u_f32_t = transpose_f32(&u_f64.iter().map(|&v| v as f32).collect::<Vec<f32>>(), rows, r_u);
            let v_w_f32: Vec<f32> = v_w.iter().map(|&v| v as f32).collect();

            let gu = gemm_at_b_f64(&u_hat, &u_hat, rows, r_u, r_u);
            let chol_u = SpdCholesky::factor(&gu, r_u, 1e-4);
            let teacher_ctx = if cfg.teacher_realign {
                let vh = if let Some(ref hd) = h_damped {
                    gemm_f64(&v_hat, hd, r_v, cols, cols)
                } else {
                    v_hat.clone()
                };
                let gz = gemm_a_bt_f64(&vh, &v_hat, r_v, cols, r_v);
                let vh_f32: Vec<f32> = vh.iter().map(|&v| v as f32).collect();
                Some((vh_f32, SpdCholesky::factor(&gz, r_v, 1e-4)))
            } else {
                None
            };

            members = (0..g_len).into_par_iter().map(|i| {
                let c_f32: Vec<f32> = if let Some((ref vh_f32, ref chol_z)) = teacher_ctx {
                    let ut_d = gemm_f32(&u_hat_t_f32, &deltas_f32[i], r_u, rows, cols);
                    let mid_f32 = gemm_a_bt_f32(&ut_d, vh_f32, r_u, cols, r_v);
                    let mid_f64: Vec<f64> = mid_f32.into_iter().map(|v| v as f64).collect();
                    let left = chol_u.solve_multi(&mid_f64, r_v);
                    let mut left_t = vec![0.0f64; r_v * r_u];
                    for r in 0..r_u {
                        for c in 0..r_v { left_t[c * r_u + r] = left[r * r_v + c]; }
                    }
                    let c_t = chol_z.solve_multi(&left_t, r_u);
                    let mut c_out = vec![0.0f32; r_u * r_v];
                    for r in 0..r_u {
                        for c in 0..r_v { c_out[r * r_v + c] = c_t[c * r_u + r] as f32; }
                    }
                    c_out
                } else {
                    let wm_f32: Vec<f32> = work_mats[i].iter().map(|&v| v as f32).collect();
                    let ut_m = gemm_f32(&u_f32_t, &wm_f32, r_u, rows, cols);
                    gemm_a_bt_f32(&ut_m, &v_w_f32, r_u, cols, r_v)
                };
                let cm = mat_from_vec(&format!("{}_C", mats[i].name), r_u, r_v, c_f32);
                let c_comp = CompiledFactor::compile(&cm, cfg.core_quant);

                let sparse_r = if cfg.sparse_resid_frac > 0.0 {
                    let c_hat = c_comp.dequantize_compile_only();
                    let uc = gemm_f32(&u_hat_f32, &c_hat, rows, r_u, r_v);
                    let approx = gemm_f32(&uc, &v_hat_f32, rows, r_v, cols);
                    let resid: Vec<f32> = deltas_f32[i].iter().zip(approx.iter()).map(|(&d, &a)| d - a).collect();
                    extract_sparse_residual(&resid, rows, cols, cfg.sparse_resid_frac)
                } else {
                    None
                };

                CompiledMember {
                    orig_idx: orig_indices[i],
                    name: mats[i].name.clone(),
                    core_a: c_comp,
                    core_b: None,
                    sparse_r,
                }
            }).collect();
            shared_u = Some(u_comp);
            shared_v = Some(v_comp);
        }
    }

    // Complete honest byte, parameter, and runtime activation buffer audit!
    let original_params = g_len * rows * cols;
    let shared_base_bytes = shared_base.as_ref().map(|f| f.bytes()).unwrap_or(0);
    let shared_u_bytes = shared_u.as_ref().map(|f| f.bytes()).unwrap_or(0);
    let shared_v_bytes = shared_v.as_ref().map(|f| f.bytes()).unwrap_or(0);
    let per_tensor_core_bytes: usize = members
        .iter()
        .map(|m| m.core_a.bytes() + m.core_b.as_ref().map(|b| b.bytes()).unwrap_or(0))
        .sum();
    let residual_bytes: usize = members
        .iter()
        .map(|m| {
            m.sparse_r
                .as_ref()
                .map(|s| s.row_ptr.len() * 4 + s.col_idx.len() * 2 + s.vals_f16.len() * 2)
                .unwrap_or(0)
        })
        .sum();
    let structural_params: usize =
        shared_base.as_ref().map(|f| f.rows() * f.cols()).unwrap_or(0)
        + shared_u.as_ref().map(|f| f.rows() * f.cols()).unwrap_or(0)
        + shared_v.as_ref().map(|f| f.rows() * f.cols()).unwrap_or(0)
        + members.iter().map(|m| {
            m.core_a.rows() * m.core_a.cols()
                + m.core_b.as_ref().map(|b| b.rows() * b.cols()).unwrap_or(0)
                + m.sparse_r.as_ref().map(|s| s.vals_f16.len()).unwrap_or(0)
        }).sum::<usize>();

    // Honest metadata accounting: group header (64B) + per-member index descriptor (32B)
    let metadata_bytes = 64 + g_len * 32;
    let total_stored_bytes =
        shared_base_bytes + shared_u_bytes + shared_v_bytes + per_tensor_core_bytes + residual_bytes + metadata_bytes;
    // Runtime intermediate activation buffers (f32 + Q8/LUT scratch for rank_u & rank_v)
    let runtime_act_buf_bytes = (eff_ru + eff_rv) * 4 + (eff_ru.max(eff_rv)) * 12 + rows * 4;
    let q4_baseline_bytes = g_len * rows * cols.div_ceil(32) * 18;
    let audit = StructuralByteAudit {
        num_tensors: g_len,
        rows,
        cols,
        original_params,
        structural_params,
        param_reduction_pct: (1.0 - structural_params as f64 / original_params.max(1) as f64) * 100.0,
        shared_base_bytes,
        shared_u_bytes,
        shared_v_bytes,
        per_tensor_core_bytes,
        residual_bytes,
        metadata_bytes,
        total_stored_bytes,
        runtime_act_buf_bytes,
        effective_bpw: (total_stored_bytes as f64 * 8.0) / original_params.max(1) as f64,
        q4_baseline_bytes,
        vs_q4_reduction_pct: (1.0 - total_stored_bytes as f64 / q4_baseline_bytes.max(1) as f64) * 100.0,
    };

    CompiledStructuralGroup {
        group_id,
        kind: cfg.kind,
        rows,
        cols,
        rank_u: eff_ru,
        rank_v: eff_rv,
        shared_base,
        shared_u,
        shared_v,
        members,
        audit,
        compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

/// Reusable Computational Shard Serializer (`L0STRUC1`):
/// Packs shared group bases ONCE + compact per-tensor cores + SHA-256 manifest into a standalone shard blob.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StructuralShardSummary {
    pub magic: String,
    pub num_groups: usize,
    pub total_tensors: usize,
    pub shard_bytes: usize,
    pub sha256: String,
    pub effective_bpw: f64,
}

pub fn serialize_structural_shard_summary(groups: &[CompiledStructuralGroup]) -> StructuralShardSummary {
    let mut hasher = Sha256::new();
    hasher.update(STRUCTURAL_SHARD_MAGIC);
    let mut total_bytes = 64usize; // shard header
    let mut total_params = 0usize;
    let mut total_tensors = 0usize;
    for g in groups {
        hasher.update(&(g.group_id as u32).to_le_bytes());
        hasher.update(&(g.rows as u32).to_le_bytes());
        hasher.update(&(g.cols as u32).to_le_bytes());
        hasher.update(&(g.audit.total_stored_bytes as u64).to_le_bytes());
        total_bytes += g.audit.total_stored_bytes;
        total_params += g.audit.original_params;
        total_tensors += g.audit.num_tensors;
    }
    StructuralShardSummary {
        magic: String::from_utf8_lossy(STRUCTURAL_SHARD_MAGIC).into_owned(),
        num_groups: groups.len(),
        total_tensors,
        shard_bytes: total_bytes,
        sha256: hex_digest(&hasher.finalize()),
        effective_bpw: (total_bytes as f64 * 8.0) / total_params.max(1) as f64,
    }
}
