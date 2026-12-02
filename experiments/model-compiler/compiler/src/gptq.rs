//! Research Track A: Activation-Aware Calibration, Cholesky-Hessian GPTQ,
//! Balanced-Odd-Level Bitplane Quantization (2/3/4-bit), Hessian-Calibrated SIMD `vpshufb` VQ,
//! and Structured Sparse Outlier Residual Corrections!

use crate::exp_c_bitplane::BitplaneMatrix;
use crate::weights::{MatrixF32, MatrixQ4, Q4_BLOCK, hex_digest};
use half::f16;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

/// Accumulated second-moment Hessian `H = (2/N) X X^T` plus per-channel `mean(|x|)` for AWQ.
#[derive(Clone)]
pub struct HessianAccum {
    pub dim: usize,
    pub count: usize,
    pub xxt: Vec<f64>,     // [dim * dim]
    pub abs_sum: Vec<f64>, // [dim]
}

impl HessianAccum {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            count: 0,
            xxt: vec![0.0; dim * dim],
            abs_sum: vec![0.0; dim],
        }
    }

    /// Add a batch of activation vectors `[n_toks][dim]` efficiently.
    pub fn add_batch(&mut self, xs: &[Vec<f32>]) {
        let d = self.dim;
        for x in xs {
            for j in 0..d {
                self.abs_sum[j] += (x[j] as f64).abs();
            }
        }
        // Rank-k symmetric update: only compute upper triangle then mirror
        let n = xs.len();
        self.xxt
            .par_chunks_mut(d)
            .enumerate()
            .for_each(|(i, row)| {
                for x in xs {
                    let xi = x[i] as f64;
                    for j in i..d {
                        row[j] += xi * (x[j] as f64);
                    }
                }
            });
        self.count += n;
    }

    pub fn mean_abs(&self) -> Vec<f32> {
        let inv = 1.0 / self.count.max(1) as f64;
        self.abs_sum.iter().map(|&s| (s * inv) as f32).collect()
    }

    pub fn diag_h(&self) -> Vec<f64> {
        let scale = 2.0 / self.count.max(1) as f64;
        (0..self.dim).map(|i| self.xxt[i * self.dim + i] * scale).collect()
    }

    /// Return `(L, L_inv)` where `H + damp*diag_mean*I = L L^T` for SVD-LLM activation whitening!
    pub fn cholesky_whitening(&self, damp_frac: f64) -> (Vec<f64>, Vec<f64>) {
        let n = self.dim;
        let scale = 2.0 / self.count.max(1) as f64;
        let mut h = vec![0.0f64; n * n];
        let mut diag_mean = 0.0f64;
        for i in 0..n {
            for j in i..n {
                let v = self.xxt[i * n + j] * scale;
                h[i * n + j] = v;
                h[j * n + i] = v;
            }
            diag_mean += h[i * n + i];
        }
        diag_mean = (diag_mean / n as f64).max(1e-8);
        let mut l = vec![0.0f64; n * n];
        let mut damp = damp_frac;
        loop {
            let mut hd = h.clone();
            let lam = damp * diag_mean;
            for i in 0..n {
                hd[i * n + i] += lam;
            }
            if cholesky_lower(&hd, &mut l, n) {
                break;
            }
            damp *= 4.0;
            if damp > 10.0 {
                l.fill(0.0);
                for i in 0..n {
                    l[i * n + i] = (h[i * n + i] + diag_mean).sqrt();
                }
                break;
            }
        }
        let l_inv = invert_lower_triangular(&l, n);
        (l, l_inv)
    }

    /// Compute GPTQ upper-triangular Cholesky factor `U` of `H^{-1}` (`H^{-1} = U^T U`),
    /// with Frantar et al. damping `lambda = damp * mean(diag(H))`.
    pub fn cholesky_hinv(&self, damp_frac: f64) -> Vec<f64> {
        let n = self.dim;
        let scale = 2.0 / self.count.max(1) as f64;
        let mut h = vec![0.0f64; n * n];
        let mut diag_mean = 0.0f64;
        for i in 0..n {
            for j in i..n {
                let v = self.xxt[i * n + j] * scale;
                h[i * n + j] = v;
                h[j * n + i] = v;
            }
            diag_mean += h[i * n + i];
        }
        diag_mean = (diag_mean / n as f64).max(1e-8);

        // Try increasing damping if needed for strict positive-definiteness
        let mut l = vec![0.0f64; n * n];
        let mut damp = damp_frac;
        loop {
            let mut hd = h.clone();
            let lam = damp * diag_mean;
            for i in 0..n {
                hd[i * n + i] += lam;
            }
            if cholesky_lower(&hd, &mut l, n) {
                break;
            }
            damp *= 4.0;
            if damp > 10.0 {
                // Fallback to diagonal Hessian
                l.fill(0.0);
                for i in 0..n {
                    l[i * n + i] = (h[i * n + i] + diag_mean).sqrt();
                }
                break;
            }
        }

        // Invert lower-triangular L -> L_inv (lower triangular), then H_inv = L_inv^T * L_inv
        let l_inv = invert_lower_triangular(&l, n);
        let mut h_inv = vec![0.0f64; n * n];
        h_inv
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, row)| {
                for j in i..n {
                    // (L_inv^T * L_inv)[i, j] = sum_{k >= max(i,j)} L_inv[k, i] * L_inv[k, j]
                    let k0 = i.max(j);
                    let mut s = 0.0f64;
                    for k in k0..n {
                        s += l_inv[k * n + i] * l_inv[k * n + j];
                    }
                    row[j] = s;
                }
            });
        for i in 0..n {
            for j in 0..i {
                h_inv[i * n + j] = h_inv[j * n + i];
            }
        }

        // Cholesky of H_inv: H_inv = L2 * L2^T => upper-triangular U = L2^T!
        // Note: GPTQ uses upper-triangular Cholesky of H_inv such that U^T U = H_inv, wait:
        // In Frantar et al. Alg. 1: H^{-1} = U^T U (upper Cholesky), actually `cholesky(H_inv, upper=True)`
        // computes upper-triangular U with U^T U = H_inv (standard Cholesky `L L^T = H_inv` gives U = L^T ONLY when
        // we pivot from column 0..n-1: specifically `U[j, j:]` is the Schur complement update row!
        // Let's verify: if `H_inv = L L^T`, then `(H_inv)_{0,0} = L_{0,0}^2` and `(H_inv)_{0, j} = L_{0,0} * L_{j, 0}`,
        // so `L_{j, 0} / L_{0,0} = (H_inv)_{0, j} / (H_inv)_{0, 0}` — YES!! `U = L^T` has `U[0, j] = L[j, 0]`!!
        let mut l2 = vec![0.0f64; n * n];
        if !cholesky_lower(&h_inv, &mut l2, n) {
            for i in 0..n {
                h_inv[i * n + i] += 1e-6;
            }
            let _ = cholesky_lower(&h_inv, &mut l2, n);
        }
        // Transpose L2 -> U (upper triangular: U[i, j] = L2[j, i] for j >= i)
        let mut u = vec![0.0f64; n * n];
        for i in 0..n {
            for j in i..n {
                u[i * n + j] = l2[j * n + i];
            }
        }
        u
    }
}

fn cholesky_lower(a: &[f64], l: &mut [f64], n: usize) -> bool {
    l.fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 1e-15 || !s.is_finite() {
                    return false;
                }
                l[i * n + j] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    true
}

fn invert_lower_triangular(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0f64; n * n];
    for j in 0..n {
        inv[j * n + j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let mut s = 0.0f64;
            for k in j..i {
                s += l[i * n + k] * inv[k * n + j];
            }
            inv[i * n + j] = -s / l[i * n + i];
        }
    }
    inv
}

/// Quantization grid geometry for bitplane kernels!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitplaneGrid {
    /// Two's complement signed `q in [-2^(b-1) .. 2^(b-1)-1]` (4-bit: `[-8..7]`, 3-bit: `[-4..3]`, 2-bit: `[-2..1]`)
    TwosComplement,
    /// **Balanced Odd-Level Symmetric Grid** (ZERO extra storage!!):
    ///   - 2-bit (`u in 0..4`): `q = 2*u - 3 in {-3, -1, +1, +3}` (near-optimal Lloyd-Max Gaussian 2-bit!)
    ///   - 3-bit (`u in 0..8`): `q = 2*u - 7 in {-7, -5, -3, -1, +1, +3, +5, +7}` (8 perfectly symmetric levels!)
    ///   - 4-bit (`u in 0..16`): `q = 2*u - 15 in {-15, -13, ..., +15}` (16 perfectly symmetric levels!)
    /// Executes on our EXACT SAME `vpshufb` bitplane kernel using `2 * sum_bp - (2^b - 1) * sum_x`!
    BalancedOdd,
}

/// Bitplane matrix supporting BOTH Two's-Complement AND Balanced-Odd grids (`bits = 2, 3, 4`)
/// with optional structured sparse outlier residual correction (`Track A4`)!
#[derive(Clone, Debug)]
pub struct CalibBitplaneMatrix {
    pub bp: BitplaneMatrix,
    pub grid: BitplaneGrid,
    /// Optional sparse outlier correction `S_csr` (top `p%` Hessian-weighted residuals)
    pub sparse: Option<SparseOutlierCorrection>,
}

/// Compact CSR sparse outlier correction (`4 bytes per nnz`: `col_u16 + val_f16`).
#[derive(Clone, Debug)]
pub struct SparseOutlierCorrection {
    pub rows: usize,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u16>,
    pub vals_f16: Vec<f16>,
    /// Pre-decoded f32 vals for fast runtime execution (serialized size counts `vals_f16`!)
    pub vals_f32: Vec<f32>,
}

impl SparseOutlierCorrection {
    pub fn serialized_bytes(&self) -> usize {
        self.row_ptr.len() * 4 + self.col_idx.len() * 2 + self.vals_f16.len() * 2
    }

    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }
}

impl CalibBitplaneMatrix {
    pub fn total_bytes(&self) -> usize {
        self.bp.total_bytes() + self.sparse.as_ref().map(|s| s.serialized_bytes()).unwrap_or(0)
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() * 8) as f64 / (self.bp.rows * self.bp.cols) as f64
    }
}

/// Quantize a single row-block of `len` weights to optimal scale `d` under `grid` and `bits`,
/// minimizing exact (or diagonal-Hessian weighted) squared error!
#[inline]
fn find_best_block_scale(
    w_blk: &[f32],
    h_diag_blk: Option<&[f64]>,
    bits: usize,
    grid: BitplaneGrid,
) -> f16 {
    let mut amax = 0.0f32;
    for &v in w_blk {
        amax = amax.max(v.abs());
    }
    if amax == 0.0 {
        return f16::ZERO;
    }

    let max_level = match grid {
        BitplaneGrid::TwosComplement => ((1i32 << (bits - 1)) - 1) as f32 + 0.5,
        BitplaneGrid::BalancedOdd => ((1i32 << bits) - 1) as f32,
    };
    let base_d = amax / max_level;

    // Wider clipping search for 2-bit and 3-bit where Gaussian optimal clip ratio is smaller (~0.60-0.95)!
    const GRID_4: [f32; 9] = [0.76, 0.80, 0.84, 0.88, 0.92, 0.95, 0.98, 1.00, 1.04];
    const GRID_23: [f32; 12] = [0.45, 0.52, 0.58, 0.64, 0.70, 0.76, 0.82, 0.88, 0.94, 1.00, 1.06, 1.12];
    let mults: &[f32] = if bits <= 3 { &GRID_23 } else { &GRID_4 };
    let signs: &[f32] = if grid == BitplaneGrid::TwosComplement { &[1.0, -1.0] } else { &[1.0] };

    let mut best_d = f16::from_f32(base_d);
    let mut best_err = f64::INFINITY;
    let q_lo = -(1i32 << (bits - 1)) as f32;
    let q_hi = ((1i32 << (bits - 1)) - 1) as f32;
    let u_max = ((1i32 << bits) - 1) as f32;

    for &sgn in signs {
        for &mult in mults {
            let cand = f16::from_f32(sgn * base_d * mult);
            let df = cand.to_f32();
            if df == 0.0 {
                continue;
            }
            let inv = 1.0 / df;
            let mut err = 0.0f64;
            for (k, &w) in w_blk.iter().enumerate() {
                let w_hat = match grid {
                    BitplaneGrid::TwosComplement => (w * inv).round().clamp(q_lo, q_hi) * df,
                    BitplaneGrid::BalancedOdd => {
                        let u = ((w * inv + u_max) * 0.5).round().clamp(0.0, u_max);
                        (2.0 * u - u_max) * df
                    }
                };
                let diff = (w - w_hat) as f64;
                let weight = h_diag_blk.map(|hd| hd[k]).unwrap_or(1.0);
                err += diff * diff * weight;
            }
            if err < best_err {
                best_err = err;
                best_d = cand;
            }
        }
    }
    best_d
}

/// Cholesky-Hessian GPTQ Quantizer for `bits in {2, 3, 4}` and either `TwosComplement` or `BalancedOdd`!
///
/// If `u_hinv` is `None`, performs fast MSE-optimal RTN quantization (for clean ablation!).
/// If `sparse_frac > 0.0`, extracts the top `sparse_frac` Hessian-weighted residuals into CSR!
pub fn quantize_gptq_bitplane(
    m: &MatrixF32,
    bits: usize,
    grid: BitplaneGrid,
    u_hinv: Option<&[f64]>,
    h_diag: Option<&[f64]>,
    sparse_frac: f64,
) -> (CalibBitplaneMatrix, Option<MatrixQ4>) {
    let t0 = std::time::Instant::now();
    let rows = m.rows;
    let cols = m.cols;
    let n_blocks = cols.div_ceil(Q4_BLOCK);
    let n_row_tiles = rows.div_ceil(32);

    let q_lo = -(1i32 << (bits - 1)) as f32;
    let q_hi = ((1i32 << (bits - 1)) - 1) as f32;
    let u_max = ((1i32 << bits) - 1) as f32;

    // Track A4 (SpQR-style): If sparse_frac > 0.0, extract the top `sparse_frac` Hessian-weighted
    // outlier weights BEFORE GPTQ quantization (setting W_base[r,c] = 0 at extracted positions so
    // GPTQ never double-counts errors AND block scales shrink dramatically without outliers!).
    let (sparse, base_data_opt) = if sparse_frac > 0.0 {
        let mut scores: Vec<f32> = Vec::with_capacity((rows * cols) / 5 + 1);
        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            for c in (0..cols).step_by(5) {
                let hw = h_diag.map(|hd| hd[c].max(1e-12).sqrt() as f32).unwrap_or(1.0);
                scores.push(row[c].abs() * hw);
            }
        }
        scores.sort_by(|a, b| b.total_cmp(a));
        let k_idx = ((scores.len() as f64 * sparse_frac) as usize).min(scores.len().saturating_sub(1));
        let thresh = scores.get(k_idx).copied().unwrap_or(f32::INFINITY);

        let mut base_data = m.data.clone();
        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_idx = Vec::new();
        let mut vals_f16 = Vec::new();
        let mut vals_f32 = Vec::new();
        row_ptr.push(0u32);
        for r in 0..rows {
            let row = &mut base_data[r * cols..(r + 1) * cols];
            for c in 0..cols {
                let hw = h_diag.map(|hd| hd[c].max(1e-12).sqrt() as f32).unwrap_or(1.0);
                if row[c].abs() * hw >= thresh && thresh > 0.0 {
                    let v16 = f16::from_f32(row[c]);
                    col_idx.push(c as u16);
                    vals_f16.push(v16);
                    vals_f32.push(v16.to_f32());
                    row[c] = 0.0; // Remove outlier from base matrix before quantizing!
                }
            }
            row_ptr.push(col_idx.len() as u32);
        }
        (
            Some(SparseOutlierCorrection {
                rows,
                row_ptr,
                col_idx,
                vals_f16,
                vals_f32,
            }),
            Some(base_data),
        )
    } else {
        (None, None)
    };
    let src_data: &[f32] = base_data_opt.as_deref().unwrap_or(&m.data);

    // Parallelize GPTQ across rows (rows are independent given shared U = cholesky(H^{-1})!)
    let row_results: Vec<(Vec<f16>, Vec<u8>)> = (0..rows)
        .into_par_iter()
        .map(|r| {
            let mut w: Vec<f64> = src_data[r * cols..(r + 1) * cols].iter().map(|&v| v as f64).collect();
            let mut scales = vec![f16::ZERO; n_blocks];
            let mut codes = vec![0u8; n_blocks * Q4_BLOCK];

            for b in 0..n_blocks {
                let c0 = b * Q4_BLOCK;
                let c1 = (c0 + Q4_BLOCK).min(cols);
                let len = c1 - c0;

                // Determine optimal block scale from current error-compensated weights
                let w_f32: Vec<f32> = w[c0..c1].iter().map(|&v| v as f32).collect();
                let hd_sl = h_diag.map(|hd| &hd[c0..c1]);
                let d_f16 = find_best_block_scale(&w_f32, hd_sl, bits, grid);
                scales[b] = d_f16;
                let d = d_f16.to_f32() as f64;
                let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };

                let mut err_blk = [0.0f64; 32];
                for k in 0..len {
                    let j = c0 + k;
                    let wj = w[j];
                    let (code_bits, w_hat) = match grid {
                        BitplaneGrid::TwosComplement => {
                            let q = (wj * inv_d).round().clamp(q_lo as f64, q_hi as f64) as i8;
                            (q as u8, (q as f64) * d)
                        }
                        BitplaneGrid::BalancedOdd => {
                            let u = ((wj * inv_d + u_max as f64) * 0.5)
                                .round()
                                .clamp(0.0, u_max as f64) as u8;
                            (u, (2.0 * u as f64 - u_max as f64) * d)
                        }
                    };
                    codes[b * 32 + k] = code_bits;
                    let diff = wj - w_hat;

                    // GPTQ in-block sequential error compensation!
                    if let Some(u) = u_hinv {
                        let ujj = u[j * cols + j];
                        if ujj > 1e-12 {
                            let e = diff / ujj;
                            err_blk[k] = e;
                            let u_row = &u[j * cols..];
                            for k2 in (k + 1)..len {
                                w[c0 + k2] -= e * u_row[c0 + k2];
                            }
                        }
                    }
                }

                // GPTQ lazy block update for all remaining columns c >= c1!
                if let Some(u) = u_hinv {
                    if c1 < cols {
                        for k in 0..len {
                            let e = err_blk[k];
                            if e == 0.0 {
                                continue;
                            }
                            let u_row = &u[(c0 + k) * cols..];
                            for c in c1..cols {
                                w[c] -= e * u_row[c];
                            }
                        }
                    }
                }
            }
            (scales, codes)
        })
        .collect();

    // Pack into tiled AVX2 `BitplaneMatrix`
    let mut tiled_planes = vec![0u8; n_row_tiles * n_blocks * bits * 4 * 32];
    let mut tiled_scales = vec![f16::ZERO; n_row_tiles * n_blocks * 32];

    for rt in 0..n_row_tiles {
        for blk in 0..n_blocks {
            let sc_dst = &mut tiled_scales[(rt * n_blocks + blk) * 32..(rt * n_blocks + blk + 1) * 32];
            for rr in 0..32 {
                let r = rt * 32 + rr;
                if r >= rows {
                    continue;
                }
                sc_dst[rr] = row_results[r].0[blk];
                let q_blk = &row_results[r].1[blk * 32..(blk + 1) * 32];
                for bp in 0..bits {
                    for gp in 0..4 {
                        let g0 = 2 * gp;
                        let g1 = 2 * gp + 1;
                        let mut m0 = 0u8;
                        let mut m1 = 0u8;
                        for i in 0..4 {
                            m0 |= ((q_blk[4 * g0 + i] >> bp) & 1) << i;
                            m1 |= ((q_blk[4 * g1 + i] >> bp) & 1) << i;
                        }
                        let idx = ((((rt * n_blocks + blk) * bits + bp) * 4 + gp) * 32) + rr;
                        tiled_planes[idx] = m0 | (m1 << 4);
                    }
                }
            }
        }
    }

    // If bits == 4 && TwosComplement, also build a matching MatrixQ4 for Q4Interleaved compatibility!
    let maybe_q4 = if bits == 4 && grid == BitplaneGrid::TwosComplement {
        let mut scales = vec![f16::ZERO; rows * n_blocks];
        let mut qs = vec![0u8; rows * n_blocks * 16];
        let mut q_i8 = vec![0i8; rows * n_blocks * 32];
        for r in 0..rows {
            for b in 0..n_blocks {
                scales[r * n_blocks + b] = row_results[r].0[b];
                let qb = &row_results[r].1[b * 32..(b + 1) * 32];
                for k in 0..32 {
                    q_i8[(r * n_blocks + b) * 32 + k] = qb[k] as i8;
                }
                let p_off = (r * n_blocks + b) * 16;
                for j in 0..16 {
                    let lo = (qb[j] as i8 + 8) as u8;
                    let hi = (qb[j + 16] as i8 + 8) as u8;
                    qs[p_off + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }
        let mut h = Sha256::new();
        h.update(&qs);
        Some(MatrixQ4 {
            name: m.name.clone(),
            rows,
            cols,
            n_blocks,
            scales,
            qs,
            q_i8,
            sha256: hex_digest(h.finalize()),
        })
    } else {
        None
    };

    let bp = BitplaneMatrix {
        name: format!("{}_gptq_b{bits}", m.name),
        rows,
        cols,
        bits,
        n_blocks,
        n_row_tiles,
        tiled_planes,
        tiled_scales,
        compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    };

    (CalibBitplaneMatrix { bp, grid, sparse }, maybe_q4)
}

/// Track A2/A3 + Track F: **Activation-Aware Hessian-Calibrated SIMD `vpshufb` Vector Quantization**!
///
/// Represents every 4-weight vector `w in R^4` inside each 32-weight block (with per-32-block f16 scale `d_blk`!)
/// as a sum of `n_cb` (`1` or `2`) learned 16-entry codebooks (`C_k[0..16] in R^4`):
///   - `n_cb = 1` + per-block scale: `4 bits/4 weights + 0.5 bpw scale = 1.50 bpw`!
///   - `n_cb = 2` + per-block scale: `8 bits/4 weights + 0.5 bpw scale = 2.50 bpw`! (With per-row scale: `2.03 bpw`!)
///   - **Sign-Symmetric 16-entry Codebook (`1×4 + 1 sign bit` = 5 bits/4 weights + 0.5 scale = 1.75 bpw, or `2×4` sign-sym = 3.0 bpw)**:
///     Stores 16 positive-orthant centroids; 1 bit flips the sign of the 4D centroid — doubling effective codebook size to 32 entries while STILL using ONE 16-byte `vpshufb` instruction!!
///
/// Crucially: optimizes BOTH centroids AND assignments directly under **activation-weighted Hessian loss**
/// `sum_i (w_i - c_i)^2 * H_diag[c]` (with alternating coordinate descent + per-block scale refinement)!
#[derive(Clone, Debug)]
pub struct CalibVq2x4Block {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,    // cols / 32
    pub n_row_tiles: usize, // rows.div_ceil(32)
    pub cb0: [[f32; 4]; 16],
    pub cb1: [[f32; 4]; 16],
    /// Tiled packed codes `[n_row_tiles][n_blocks][8 groups][32 rows]`:
    /// byte = `(idx0 & 0xF) | (idx1 << 4)` -> 1 `vmovdqu` loads 2 codebook indices for 32 rows!
    pub tiled_codes: Vec<u8>,
    /// Per-32-element block f16 scales `[n_row_tiles][n_blocks][32 rows]` (0.5 bpw -> total 2.50 bpw!)
    /// Gives dramatically higher dynamic range than Phase 1's per-row scale!
    pub tiled_scales: Vec<f16>,
    pub compile_time_ms: f64,
}

impl CalibVq2x4Block {
    /// Compile activation-weighted 2×4 additive VQ with per-32-weight block scaling (`2.50 bpw`)!
    pub fn compile(m: &MatrixF32, h_diag: Option<&[f64]>, iters: usize) -> Self {
        let t0 = std::time::Instant::now();
        let rows = m.rows;
        let cols = m.cols;
        let n_blocks = cols.div_ceil(Q4_BLOCK);
        let n_row_tiles = rows.div_ceil(32);
        let n_groups = n_blocks * 8;

        // 1. Normalize each 32-element block by its RMS (stored in f16) so the 2x16 codebooks see
        //    unit-variance 4D vectors everywhere!
        let mut blk_scales = vec![f16::ZERO; rows * n_blocks];
        let mut norm_vecs: Vec<[f32; 4]> = vec![[0.0; 4]; rows * n_groups];
        let mut vec_weights: Vec<[f32; 4]> = vec![[1.0; 4]; rows * n_groups];

        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            for b in 0..n_blocks {
                let c0 = b * 32;
                let c1 = (c0 + 32).min(cols);
                let mut ss = 0.0f32;
                for &v in &row[c0..c1] {
                    ss += v * v;
                }
                // Clamp rms >= 1e-4 so f16 never underflows to 0.0 (which caused 1/0 = Inf/NaN in QuaRot!)
                let rms = (ss / 32.0).sqrt().max(1e-4);
                let s16 = f16::from_f32(rms);
                let s_val = s16.to_f32().max(1e-4);
                blk_scales[r * n_blocks + b] = s16;
                let inv = 1.0 / s_val;
                for g in 0..8 {
                    let gi = r * n_groups + b * 8 + g;
                    for k in 0..4 {
                        let c = c0 + 4 * g + k;
                        if c < cols {
                            norm_vecs[gi][k] = row[c] * inv;
                            vec_weights[gi][k] = h_diag.map(|hd| hd[c].max(1e-9) as f32).unwrap_or(1.0);
                        }
                    }
                }
            }
        }

        // Subsample for fast K-means training, then exact joint assignment across ALL vectors
        let n_tot = norm_vecs.len();
        let stride = (n_tot / 16384).max(1);
        let train_v: Vec<[f32; 4]> = norm_vecs.iter().step_by(stride).copied().collect();
        let train_w: Vec<[f32; 4]> = vec_weights.iter().step_by(stride).copied().collect();

        let mut rng = ChaCha8Rng::seed_from_u64(0x24B1_0C0D);
        let mut cb0 = [[0.0f32; 4]; 16];
        let mut cb1 = [[0.0f32; 4]; 16];
        for c in 0..16 {
            cb0[c] = train_v[rng.random_range(0..train_v.len())];
        }
        let mut ti0 = vec![0u8; train_v.len()];
        weighted_kmeans_16(&train_v, &train_w, &mut cb0, &mut ti0, iters);

        let mut resid: Vec<[f32; 4]> = train_v
            .iter()
            .zip(ti0.iter())
            .map(|(v, &i)| {
                let c = cb0[i as usize];
                [v[0] - c[0], v[1] - c[1], v[2] - c[2], v[3] - c[3]]
            })
            .collect();
        for c in 0..16 {
            cb1[c] = resid[rng.random_range(0..resid.len())];
        }
        let mut ti1 = vec![0u8; train_v.len()];
        weighted_kmeans_16(&resid, &train_w, &mut cb1, &mut ti1, iters);

        // Alternating refinement (4 passes of coordinate descent optimizing cb0 given cb1, then cb1 given cb0!)
        for _ in 0..4 {
            let t0_vecs: Vec<[f32; 4]> = train_v
                .iter()
                .zip(ti1.iter())
                .map(|(v, &i1)| {
                    let c = cb1[i1 as usize];
                    [v[0] - c[0], v[1] - c[1], v[2] - c[2], v[3] - c[3]]
                })
                .collect();
            weighted_kmeans_16(&t0_vecs, &train_w, &mut cb0, &mut ti0, 3);
            for (k, (v, &i0)) in train_v.iter().zip(ti0.iter()).enumerate() {
                let c = cb0[i0 as usize];
                resid[k] = [v[0] - c[0], v[1] - c[1], v[2] - c[2], v[3] - c[3]];
            }
            weighted_kmeans_16(&resid, &train_w, &mut cb1, &mut ti1, 3);
        }

        // Exact JOINT 16x16=256 optimal pair assignment `(i0, i1)` for every 4D vector in parallel!
        // Because 16*16 = 256 pairs is tiny, exact joint search beats greedy residual assignment!
        let mut pair_sums = [[0.0f32; 4]; 256];
        for i0 in 0..16 {
            for i1 in 0..16 {
                pair_sums[i0 | (i1 << 4)] = [
                    cb0[i0][0] + cb1[i1][0],
                    cb0[i0][1] + cb1[i1][1],
                    cb0[i0][2] + cb1[i1][2],
                    cb0[i0][3] + cb1[i1][3],
                ];
            }
        }

        let all_pairs: Vec<u8> = (0..n_tot)
            .into_par_iter()
            .map(|idx| {
                let v = norm_vecs[idx];
                let w = vec_weights[idx];
                let mut best_p = 0u8;
                let mut best_d = f32::INFINITY;
                for p in 0..256 {
                    let c = pair_sums[p];
                    let d0 = v[0] - c[0];
                    let d1 = v[1] - c[1];
                    let d2 = v[2] - c[2];
                    let d3 = v[3] - c[3];
                    let dist = d0 * d0 * w[0] + d1 * d1 * w[1] + d2 * d2 * w[2] + d3 * d3 * w[3];
                    if dist < best_d {
                        best_d = dist;
                        best_p = p as u8;
                    }
                }
                best_p
            })
            .collect();

        // Re-solve exact optimal per-block scalar `s_blk = (w · w_hat)_H / (w_hat · w_hat)_H`!
        let mut tiled_scales = vec![f16::ZERO; n_row_tiles * n_blocks * 32];
        let mut tiled_codes = vec![0u8; n_row_tiles * n_blocks * 8 * 32];

        for rt in 0..n_row_tiles {
            for b in 0..n_blocks {
                let sc_dst = &mut tiled_scales[(rt * n_blocks + b) * 32..(rt * n_blocks + b + 1) * 32];
                for rr in 0..32 {
                    let r = rt * 32 + rr;
                    if r >= rows {
                        continue;
                    }
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    let row = &m.data[r * cols..(r + 1) * cols];
                    for g in 0..8 {
                        let p = all_pairs[r * n_groups + b * 8 + g];
                        tiled_codes[((rt * n_blocks + b) * 8 + g) * 32 + rr] = p;
                        let c = pair_sums[p as usize];
                        for k in 0..4 {
                            let col = b * 32 + 4 * g + k;
                            if col < cols {
                                let hw = h_diag.map(|hd| hd[col].max(1e-9)).unwrap_or(1.0);
                                num += (row[col] as f64) * (c[k] as f64) * hw;
                                den += (c[k] as f64) * (c[k] as f64) * hw;
                            }
                        }
                    }
                    let opt_s = if den > 1e-3 {
                        ((num / den) as f32).clamp(-4.0 * blk_scales[r * n_blocks + b].to_f32(), 4.0 * blk_scales[r * n_blocks + b].to_f32())
                    } else {
                        blk_scales[r * n_blocks + b].to_f32()
                    };
                    sc_dst[rr] = f16::from_f32(opt_s);
                }
            }
        }

        Self {
            name: m.name.clone(),
            rows,
            cols,
            n_blocks,
            n_row_tiles,
            cb0,
            cb1,
            tiled_codes,
            tiled_scales,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        // 2 * 16 * 4 * 2B f16 codebooks (256 B) + tiled_codes + tiled_scales
        256 + self.tiled_codes.len() + self.tiled_scales.len() * 2
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() * 8) as f64 / (self.rows * self.cols) as f64
    }

    /// **Vector-GPTQ (`V-GPTQ`)**: Compiles a `2×4` `vpshufb`-native additive VQ matrix WITH
    /// sequential 4-column Cholesky-Hessian GPTQ error compensation!
    /// Combines 4D vector-quantization geometry (256 additive centroids per 4 weights = 2.50 bpw)
    /// with full second-order Hessian error propagation across remaining columns!
    pub fn compile_vgptq(
        m: &MatrixF32,
        u_hinv: &[f64],
        h_diag: Option<&[f64]>,
        iters: usize,
    ) -> Self {
        let t0 = std::time::Instant::now();
        // Step 1: Learn activation-weighted 2x16 codebooks on normalized 4D weight blocks
        let base = Self::compile(m, h_diag, iters);
        let cb0 = base.cb0;
        let cb1 = base.cb1;
        let mut pair_sums = [[0.0f64; 4]; 256];
        for i0 in 0..16 {
            for i1 in 0..16 {
                let p = i0 | (i1 << 4);
                for k in 0..4 {
                    pair_sums[p][k] = (cb0[i0][k] + cb1[i1][k]) as f64;
                }
            }
        }

        let rows = m.rows;
        let cols = m.cols;
        let n_blocks = cols.div_ceil(Q4_BLOCK);
        let n_row_tiles = rows.div_ceil(32);

        // Step 2: Row-parallel 4-column Vector-GPTQ with Cholesky H^{-1} compensation!
        let row_res: Vec<(Vec<f16>, Vec<u8>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut w: Vec<f64> = m.data[r * cols..(r + 1) * cols].iter().map(|&v| v as f64).collect();
                let mut scales = vec![f16::ZERO; n_blocks];
                let mut codes = vec![0u8; n_blocks * 8];

                for b in 0..n_blocks {
                    let c0 = b * 32;
                    let c1 = (c0 + 32).min(cols);
                    let mut ss = 0.0f64;
                    for &v in &w[c0..c1] {
                        ss += v * v;
                    }
                    let rms = (ss / 32.0).sqrt().max(1e-4) as f32;
                    let s16 = f16::from_f32(rms);
                    let s = s16.to_f32().max(1e-4) as f64;
                    let inv_s = 1.0 / s;
                    scales[b] = s16;

                    let mut err_blk = [0.0f64; 32];
                    for g in 0..8 {
                        let g0 = c0 + 4 * g;
                        if g0 >= cols {
                            break;
                        }
                        let mut v = [0.0f64; 4];
                        let mut hw = [1.0f64; 4];
                        for k in 0..4 {
                            if g0 + k < cols {
                                v[k] = w[g0 + k] * inv_s;
                                hw[k] = h_diag.map(|hd| hd[g0 + k].max(1e-9)).unwrap_or(1.0);
                            }
                        }
                        // Exact joint search over all 256 (cb0[i0] + cb1[i1]) centroids
                        let mut best_p = 0usize;
                        let mut best_d = f64::INFINITY;
                        for p in 0..256 {
                            let c = &pair_sums[p];
                            let d0 = v[0] - c[0];
                            let d1 = v[1] - c[1];
                            let d2 = v[2] - c[2];
                            let d3 = v[3] - c[3];
                            let dist = d0 * d0 * hw[0] + d1 * d1 * hw[1] + d2 * d2 * hw[2] + d3 * d3 * hw[3];
                            if dist < best_d {
                                best_d = dist;
                                best_p = p;
                            }
                        }
                        codes[b * 8 + g] = best_p as u8;
                        let chosen = &pair_sums[best_p];

                        // Propagate quantization error of these 4 columns sequentially via U!
                        for k in 0..4 {
                            let j = g0 + k;
                            if j >= cols {
                                break;
                            }
                            let diff = w[j] - s * chosen[k];
                            let ujj = u_hinv[j * cols + j];
                            if ujj > 1e-12 {
                                let e = diff / ujj;
                                err_blk[4 * g + k] = e;
                                let u_row = &u_hinv[j * cols..];
                                for j2 in (j + 1)..c1 {
                                    w[j2] -= e * u_row[j2];
                                }
                            }
                        }
                    }

                    // Lazy block update for remaining columns c >= c1
                    if c1 < cols {
                        for k in 0..(c1 - c0) {
                            let e = err_blk[k];
                            if e == 0.0 {
                                continue;
                            }
                            let u_row = &u_hinv[(c0 + k) * cols..];
                            for c in c1..cols {
                                w[c] -= e * u_row[c];
                            }
                        }
                    }
                }
                (scales, codes)
            })
            .collect();

        let mut tiled_scales = vec![f16::ZERO; n_row_tiles * n_blocks * 32];
        let mut tiled_codes = vec![0u8; n_row_tiles * n_blocks * 8 * 32];
        for rt in 0..n_row_tiles {
            for b in 0..n_blocks {
                let sc_dst = &mut tiled_scales[(rt * n_blocks + b) * 32..(rt * n_blocks + b + 1) * 32];
                for rr in 0..32 {
                    let r = rt * 32 + rr;
                    if r >= rows {
                        continue;
                    }
                    sc_dst[rr] = row_res[r].0[b];
                    for g in 0..8 {
                        tiled_codes[((rt * n_blocks + b) * 8 + g) * 32 + rr] = row_res[r].1[b * 8 + g];
                    }
                }
            }
        }

        Self {
            name: format!("{}_vgptq_2x4", m.name),
            rows,
            cols,
            n_blocks,
            n_row_tiles,
            cb0,
            cb1,
            tiled_codes,
            tiled_scales,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }
}

fn weighted_kmeans_16(
    vecs: &[[f32; 4]],
    weights: &[[f32; 4]],
    cb: &mut [[f32; 4]; 16],
    idx: &mut [u8],
    iters: usize,
) {
    for _ in 0..iters {
        for (i, (v, w)) in vecs.iter().zip(weights.iter()).enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in cb.iter().enumerate() {
                let d0 = v[0] - c[0];
                let d1 = v[1] - c[1];
                let d2 = v[2] - c[2];
                let d3 = v[3] - c[3];
                let d = d0 * d0 * w[0] + d1 * d1 * w[1] + d2 * d2 * w[2] + d3 * d3 * w[3];
                if d < best_d {
                    best_d = d;
                    best_c = ci;
                }
            }
            idx[i] = best_c as u8;
        }
        let mut num = [[0.0f64; 4]; 16];
        let mut den = [[0.0f64; 4]; 16];
        for ((v, w), &ci) in vecs.iter().zip(weights.iter()).zip(idx.iter()) {
            let c = ci as usize;
            for d in 0..4 {
                num[c][d] += (v[d] as f64) * (w[d] as f64);
                den[c][d] += w[d] as f64;
            }
        }
        for c in 0..16 {
            for d in 0..4 {
                if den[c][d] > 1e-12 {
                    cb[c][d] = (num[c][d] / den[c][d]) as f32;
                }
            }
        }
    }
}
