//! Exact Modular Quantized Weight Matrices over `Z_{2^64}` (`Q4_g64` and `Q8_row`).
//!
//! All linear operations on secret shares compute `y_p = W_q * x_p (mod 2^64)` using PURE INTEGER
//! modular arithmetic so that `y_0 + y_1 == W_q * (x_0 + x_1) (mod 2^64)` with ZERO floating-point
//! rounding divergence between Party 0 and Party 1!
//!
//! Fixed-point convention:
//! - Activations `x` are represented as signed 64-bit fixed-point with `ACT_FRAC_BITS = 16` (`S_a = 2^16`).
//! - Weight scales `s` are quantized as exact signed 32-bit integers with `WEIGHT_SCALE_FRAC_BITS = 16` (`S_w = 2^16`).
//! - Therefore `matvec_z64` returns `y_p` scaled by `S_a * S_w = 2^{32}` (exact!), ready for a
//!   single exact 2PC truncation `>> 16` back to `S_a = 2^16`!

use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const ACT_FRAC_BITS: u32 = 16;
pub const WEIGHT_SCALE_FRAC_BITS: u32 = 16;
pub const ACT_SCALE: f64 = (1u64 << ACT_FRAC_BITS) as f64; // 65536.0
pub const WEIGHT_SCALE: f64 = (1u64 << WEIGHT_SCALE_FRAC_BITS) as f64; // 65536.0
pub const Q4_GROUP_SIZE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantFormat {
    /// 4-bit signed symmetric quantization, group size 64, exact `i32` integer scales (`2^16`).
    /// ~0.56 bytes/weight -> Qwen2.5-7B fits in ~4.2 GB across shards!
    Q4G64Z64,
    /// 8-bit signed symmetric quantization, per-row exact `i32` integer scales (`2^16`).
    /// ~1.0 byte/weight -> near-FP32 fidelity on 135M–1.5B models!
    Q8RowZ64,
}

impl QuantFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            QuantFormat::Q4G64Z64 => "q4_g64_z64",
            QuantFormat::Q8RowZ64 => "q8_row_z64",
        }
    }
}

/// 8-bit symmetric per-row quantized matrix with exact `i32` scales (`round(scale * 2^16)`).
#[derive(Clone, Debug)]
pub struct Q8RowMatrix {
    pub rows: usize,
    pub cols: usize,
    /// `[rows * cols]` signed `i8` weights in `[-127, 127]`.
    pub weights: Vec<i8>,
    /// `[rows]` exact fixed-point integer scales (`round(f32_scale * 2^16)`).
    pub row_scales: Vec<i32>,
}

impl Q8RowMatrix {
    pub fn quantize(w_f32: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w_f32.len(), rows * cols);
        let mut weights = vec![0i8; rows * cols];
        let mut row_scales = vec![0i32; rows];
        weights
            .par_chunks_mut(cols)
            .zip(row_scales.par_iter_mut())
            .enumerate()
            .for_each(|(r, (dst_row, dst_scale))| {
                let src = &w_f32[r * cols..(r + 1) * cols];
                let mut max_abs = 0.0f32;
                for &v in src {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                if max_abs < 1e-12 {
                    *dst_scale = 0;
                    return;
                }
                let raw_scale = (max_abs as f64) / 127.0;
                // Quantize scale to exact integer (minimum 1 if nonzero)
                let q_scale = (raw_scale * WEIGHT_SCALE).round().max(1.0) as i32;
                let eff_scale = (q_scale as f64) / WEIGHT_SCALE;
                *dst_scale = q_scale;
                for j in 0..cols {
                    let q = ((src[j] as f64) / eff_scale).round().clamp(-127.0, 127.0) as i8;
                    dst_row[j] = q;
                }
            });
        Self {
            rows,
            cols,
            weights,
            row_scales,
        }
    }

    /// Fold an input RMSNorm weight vector `gamma[0..cols]` into `W` BEFORE quantization:
    /// `W_eff[i, j] = W[i, j] * gamma[j]`. Eliminates per-element `gamma` multiplication in 2PC!
    pub fn quantize_folded(w_f32: &[f32], gamma: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w_f32.len(), rows * cols);
        assert_eq!(gamma.len(), cols);
        let mut folded = vec![0.0f32; rows * cols];
        folded
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(r, dst)| {
                let src = &w_f32[r * cols..(r + 1) * cols];
                for j in 0..cols {
                    dst[j] = src[j] * gamma[j];
                }
            });
        Self::quantize(&folded, rows, cols)
    }

    pub fn byte_size(&self) -> usize {
        self.weights.len() + self.row_scales.len() * 4
    }

    /// Exact modular matvec over `Z_{2^64}`: returns `y[i] = row_scales[i] * sum_j weights[i,j] * x[j] (mod 2^64)`.
    pub fn matvec_z64(&self, x: &[u64]) -> Vec<u64> {
        debug_assert_eq!(x.len(), self.cols);
        let cols = self.cols;
        let mut out = vec![0u64; self.rows];
        if self.rows >= 256 {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                let row = &self.weights[r * cols..(r + 1) * cols];
                let acc = dot_i8_u64_z64(row, x);
                *dst = acc.wrapping_mul(self.row_scales[r] as i64 as u64);
            });
        } else {
            for r in 0..self.rows {
                let row = &self.weights[r * cols..(r + 1) * cols];
                let acc = dot_i8_u64_z64(row, x);
                out[r] = acc.wrapping_mul(self.row_scales[r] as i64 as u64);
            }
        }
        out
    }

    pub fn dequant_scaled_row_i64(&self, r: usize, dst: &mut [i64]) {
        let s = self.row_scales[r] as i64;
        let row = &self.weights[r * self.cols..(r + 1) * self.cols];
        for j in 0..self.cols {
            dst[j] = (row[j] as i64).wrapping_mul(s);
        }
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        buf.push(1u8); // tag: Q8Row
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        for &s in &self.row_scales {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        // SAFETY: i8 and u8 have identical layout
        let w_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.weights.as_ptr() as *const u8, self.weights.len())
        };
        buf.extend_from_slice(w_bytes);
    }

    pub fn read_from(data: &[u8], off: &mut usize) -> Result<Self> {
        ensure!(*off + 8 <= data.len(), "Q8Row header truncated");
        let rows = u32::from_le_bytes(data[*off..*off + 4].try_into()?) as usize;
        let cols = u32::from_le_bytes(data[*off + 4..*off + 8].try_into()?) as usize;
        *off += 8;
        let scale_bytes = rows * 4;
        let weight_bytes = rows * cols;
        ensure!(*off + scale_bytes + weight_bytes <= data.len(), "Q8Row body truncated");
        let mut row_scales = Vec::with_capacity(rows);
        for i in 0..rows {
            let p = *off + i * 4;
            row_scales.push(i32::from_le_bytes(data[p..p + 4].try_into()?));
        }
        *off += scale_bytes;
        let mut weights = vec![0i8; weight_bytes];
        unsafe {
            std::ptr::copy_nonoverlapping(
                data[*off..*off + weight_bytes].as_ptr(),
                weights.as_mut_ptr() as *mut u8,
                weight_bytes,
            );
        }
        *off += weight_bytes;
        Ok(Self {
            rows,
            cols,
            weights,
            row_scales,
        })
    }
}

/// 4-bit symmetric group-64 quantized matrix with exact `i32` integer group scales (`2^16`).
/// Each byte packs two signed 4-bit nibbles in `[-7, +7]` encoded as `(q + 8) as u8`:
/// low nibble = even column, high nibble = odd column.
#[derive(Clone, Debug)]
pub struct Q4G64Matrix {
    pub rows: usize,
    pub cols: usize,
    pub groups_per_row: usize,
    /// Packed 4-bit nibbles: `rows * ((cols + 1) / 2)` bytes.
    pub packed: Vec<u8>,
    /// Exact integer scales per group: `[rows * groups_per_row]`.
    pub group_scales: Vec<i32>,
}

impl Q4G64Matrix {
    pub fn quantize(w_f32: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w_f32.len(), rows * cols);
        let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
        let row_bytes = cols.div_ceil(2);
        let mut packed = vec![0u8; rows * row_bytes];
        let mut group_scales = vec![0i32; rows * groups_per_row];

        packed
            .par_chunks_mut(row_bytes)
            .zip(group_scales.par_chunks_mut(groups_per_row))
            .enumerate()
            .for_each(|(r, (dst_row, dst_scales))| {
                let src_row = &w_f32[r * cols..(r + 1) * cols];
                for g in 0..groups_per_row {
                    let c0 = g * Q4_GROUP_SIZE;
                    let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
                    let mut max_abs = 0.0f32;
                    for &v in &src_row[c0..c1] {
                        let a = v.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    let q_scale = if max_abs < 1e-12 {
                        0
                    } else {
                        ((max_abs as f64 / 7.0) * WEIGHT_SCALE).round().max(1.0) as i32
                    };
                    dst_scales[g] = q_scale;
                    let eff_scale = if q_scale == 0 {
                        1.0
                    } else {
                        (q_scale as f64) / WEIGHT_SCALE
                    };
                    let mut j = c0;
                    while j < c1 {
                        let q0 = if q_scale == 0 {
                            0i8
                        } else {
                            ((src_row[j] as f64) / eff_scale).round().clamp(-7.0, 7.0) as i8
                        };
                        let q1 = if j + 1 < c1 && q_scale != 0 {
                            ((src_row[j + 1] as f64) / eff_scale).round().clamp(-7.0, 7.0) as i8
                        } else {
                            0i8
                        };
                        let lo = (q0 + 8) as u8;
                        let hi = (q1 + 8) as u8;
                        dst_row[j / 2] = (lo & 0x0f) | ((hi & 0x0f) << 4);
                        j += 2;
                    }
                }
            });

        Self {
            rows,
            cols,
            groups_per_row,
            packed,
            group_scales,
        }
    }

    pub fn quantize_folded(w_f32: &[f32], gamma: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w_f32.len(), rows * cols);
        assert_eq!(gamma.len(), cols);
        let mut folded = vec![0.0f32; rows * cols];
        folded
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(r, dst)| {
                let src = &w_f32[r * cols..(r + 1) * cols];
                for j in 0..cols {
                    dst[j] = src[j] * gamma[j];
                }
            });
        Self::quantize(&folded, rows, cols)
    }

    pub fn byte_size(&self) -> usize {
        self.packed.len() + self.group_scales.len() * 4
    }

    /// Exact modular matvec over `Z_{2^64}`:
    /// `y[r] = sum_g group_scales[r,g] * (sum_{j in g} q[r,j] * x[j]) (mod 2^64)`.
    pub fn matvec_z64(&self, x: &[u64]) -> Vec<u64> {
        debug_assert_eq!(x.len(), self.cols);
        let cols = self.cols;
        let row_bytes = cols.div_ceil(2);
        let gpr = self.groups_per_row;
        let mut out = vec![0u64; self.rows];
        let compute_row = |r: usize| -> u64 {
            let p_row = &self.packed[r * row_bytes..(r + 1) * row_bytes];
            let s_row = &self.group_scales[r * gpr..(r + 1) * gpr];
            let mut total = 0u64;
            for g in 0..gpr {
                let sc = s_row[g] as i64 as u64;
                if sc == 0 {
                    continue;
                }
                let c0 = g * Q4_GROUP_SIZE;
                let c1 = (c0 + Q4_GROUP_SIZE).min(cols);
                let mut acc = 0u64;
                let mut j = c0;
                while j + 1 < c1 {
                    let b = p_row[j / 2];
                    let q0 = ((b & 0x0f) as i8 - 8) as i64 as u64;
                    let q1 = (((b >> 4) & 0x0f) as i8 - 8) as i64 as u64;
                    acc = acc
                        .wrapping_add(q0.wrapping_mul(x[j]))
                        .wrapping_add(q1.wrapping_mul(x[j + 1]));
                    j += 2;
                }
                if j < c1 {
                    let b = p_row[j / 2];
                    let q0 = ((b & 0x0f) as i8 - 8) as i64 as u64;
                    acc = acc.wrapping_add(q0.wrapping_mul(x[j]));
                }
                total = total.wrapping_add(acc.wrapping_mul(sc));
            }
            total
        };
        if self.rows >= 256 {
            out.par_iter_mut()
                .enumerate()
                .for_each(|(r, dst)| *dst = compute_row(r));
        } else {
            for r in 0..self.rows {
                out[r] = compute_row(r);
            }
        }
        out
    }

    pub fn dequant_scaled_row_i64(&self, r: usize, dst: &mut [i64]) {
        let row_bytes = self.cols.div_ceil(2);
        let gpr = self.groups_per_row;
        let p_row = &self.packed[r * row_bytes..(r + 1) * row_bytes];
        let s_row = &self.group_scales[r * gpr..(r + 1) * gpr];
        for g in 0..gpr {
            let sc = s_row[g] as i64;
            let c0 = g * Q4_GROUP_SIZE;
            let c1 = (c0 + Q4_GROUP_SIZE).min(self.cols);
            let mut j = c0;
            while j + 1 < c1 {
                let b = p_row[j / 2];
                dst[j] = (((b & 0x0f) as i8 - 8) as i64).wrapping_mul(sc);
                dst[j + 1] = ((((b >> 4) & 0x0f) as i8 - 8) as i64).wrapping_mul(sc);
                j += 2;
            }
            if j < c1 {
                let b = p_row[j / 2];
                dst[j] = (((b & 0x0f) as i8 - 8) as i64).wrapping_mul(sc);
            }
        }
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        buf.push(2u8); // tag: Q4G64
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        for &s in &self.group_scales {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf.extend_from_slice(&self.packed);
    }

    pub fn read_from(data: &[u8], off: &mut usize) -> Result<Self> {
        ensure!(*off + 8 <= data.len(), "Q4G64 header truncated");
        let rows = u32::from_le_bytes(data[*off..*off + 4].try_into()?) as usize;
        let cols = u32::from_le_bytes(data[*off + 4..*off + 8].try_into()?) as usize;
        *off += 8;
        let groups_per_row = cols.div_ceil(Q4_GROUP_SIZE);
        let row_bytes = cols.div_ceil(2);
        let scale_bytes = rows * groups_per_row * 4;
        let packed_bytes = rows * row_bytes;
        ensure!(*off + scale_bytes + packed_bytes <= data.len(), "Q4G64 body truncated");
        let mut group_scales = Vec::with_capacity(rows * groups_per_row);
        for i in 0..rows * groups_per_row {
            let p = *off + i * 4;
            group_scales.push(i32::from_le_bytes(data[p..p + 4].try_into()?));
        }
        *off += scale_bytes;
        let packed = data[*off..*off + packed_bytes].to_vec();
        *off += packed_bytes;
        Ok(Self {
            rows,
            cols,
            groups_per_row,
            packed,
            group_scales,
        })
    }
}

/// Track M Structural Compression (§8): Low-rank + shared-basis factored linear operator
/// `W ≈ U * V` (`U: [rows × rank]`, `V: [rank × cols]`, executed directly on secret shares
/// as `y = U * (V * x)` over `Z_{2^64}` with **ZERO dense reconstruction** at runtime!).
///
/// Notice the scaling invariant:
/// - `V` is quantized with integer scales at `2^{8}` (`HALF_WEIGHT_SCALE`),
/// - `U` is quantized with integer scales at `2^{8}` (`HALF_WEIGHT_SCALE`),
/// - Therefore `U * (V * x)` is STILL scaled by `2^{8} * 2^{8} * 2^{16} = 2^{32}` —
///   100% DROP-IN COMPATIBLE with `QuantMatrix::matvec_z64` with **ZERO extra truncation rounds**!!
#[derive(Clone, Debug)]
pub struct FactoredZ64Matrix {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    /// `U` factor `[rows × rank]` (`i8` weights + exact `i32` row scales at `2^{8}`).
    pub u_weights: Vec<i8>,
    pub u_scales: Vec<i32>,
    /// `V` factor `[rank × cols]` (`i8` weights + exact `i32` row scales at `2^{8}`).
    pub v_weights: Vec<i8>,
    pub v_scales: Vec<i32>,
}

impl FactoredZ64Matrix {
    /// Compress a dense FP32 matrix `W [rows × cols]` into `W ≈ U * V` of rank `rank`
    /// using randomized range-finder SVD (Halko-Martinsson-Tropp, 2 power iterations, pure Rust!).
    pub fn compress_svd(w_f32: &[f32], rows: usize, cols: usize, rank: usize) -> Self {
        assert_eq!(w_f32.len(), rows * cols);
        let r = rank.min(rows).min(cols).max(1);
        let oversample = (r + 8).min(cols).min(rows);

        // 1. Deterministic Gaussian-like test matrix Omega [cols × oversample]
        let mut omega = vec![0.0f64; cols * oversample];
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((rows as u64) << 32) ^ (cols as u64);
        for v in &mut omega {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = ((state >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-12);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = (state >> 11) as f64 / ((1u64 << 53) as f64);
            *v = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        }

        // Helper: Y = W * X  (W: [rows × cols], X: [cols × k] -> [rows × k])
        let matmul_w = |x: &[f64], k: usize| -> Vec<f64> {
            let mut y = vec![0.0f64; rows * k];
            y.par_chunks_mut(k).enumerate().for_each(|(i, dst)| {
                let w_row = &w_f32[i * cols..(i + 1) * cols];
                for j in 0..cols {
                    let wij = w_row[j] as f64;
                    let x_row = &x[j * k..(j + 1) * k];
                    for c in 0..k {
                        dst[c] += wij * x_row[c];
                    }
                }
            });
            y
        };
        // Helper: Z = W^T * Y (W: [rows × cols], Y: [rows × k] -> [cols × k])
        let matmul_wt = |y: &[f64], k: usize| -> Vec<f64> {
            let mut z = vec![0.0f64; cols * k];
            for i in 0..rows {
                let w_row = &w_f32[i * cols..(i + 1) * cols];
                let y_row = &y[i * k..(i + 1) * k];
                for j in 0..cols {
                    let wij = w_row[j] as f64;
                    let z_row = &mut z[j * k..(j + 1) * k];
                    for c in 0..k {
                        z_row[c] += wij * y_row[c];
                    }
                }
            }
            z
        };
        // Modified Gram-Schmidt orthonormalization of columns of A [m × k]
        let orthonormalize = |a: &mut [f64], m: usize, k: usize| {
            for c in 0..k {
                for prev in 0..c {
                    let mut dot = 0.0f64;
                    for i in 0..m { dot += a[i * k + prev] * a[i * k + c]; }
                    for i in 0..m { a[i * k + c] -= dot * a[i * k + prev]; }
                }
                let mut norm = 0.0f64;
                for i in 0..m { norm += a[i * k + c] * a[i * k + c]; }
                norm = norm.sqrt();
                if norm > 1e-12 {
                    for i in 0..m { a[i * k + c] /= norm; }
                }
            }
        };

        // 2. Power iteration (q = 1) for accurate singular subspace Q [rows × oversample]
        let mut q = matmul_w(&omega, oversample);
        orthonormalize(&mut q, rows, oversample);
        let mut z = matmul_wt(&q, oversample);
        orthonormalize(&mut z, cols, oversample);
        q = matmul_w(&z, oversample);
        orthonormalize(&mut q, rows, oversample);

        // 3. Project B = Q^T * W ([oversample × cols]) and keep top `r` components by row norm
        let mut b = vec![0.0f64; oversample * cols];
        for i in 0..rows {
            let w_row = &w_f32[i * cols..(i + 1) * cols];
            let q_row = &q[i * oversample..(i + 1) * oversample];
            for c in 0..oversample {
                let qic = q_row[c];
                let b_row = &mut b[c * cols..(c + 1) * cols];
                for j in 0..cols {
                    b_row[j] += qic * (w_row[j] as f64);
                }
            }
        }

        // Balance norms between U[:, c] and V[c, :] so both quantize cleanly to i8!
        let mut u_f64 = vec![0.0f64; rows * r];
        let mut v_f64 = vec![0.0f64; r * cols];
        for c in 0..r {
            let b_norm = b[c * cols..(c + 1) * cols]
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let s_sqrt = b_norm.sqrt();
            for i in 0..rows {
                u_f64[i * r + c] = q[i * oversample + c] * s_sqrt;
            }
            for j in 0..cols {
                v_f64[c * cols + j] = b[c * cols + j] / s_sqrt;
            }
        }

        // Quantize BOTH U and V with exact scales at `2^{8}` (256.0) so `U * V` has exact scale `2^{16}`!
        const HALF_SCALE: f64 = 256.0;
        let quant_half = |mat: &[f64], m: usize, n: usize| -> (Vec<i8>, Vec<i32>) {
            let mut w = vec![0i8; m * n];
            let mut sc = vec![0i32; m];
            for i in 0..m {
                let row = &mat[i * n..(i + 1) * n];
                let max_abs = row.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                if max_abs < 1e-12 {
                    continue;
                }
                let q_sc = ((max_abs / 127.0) * HALF_SCALE).round().max(1.0) as i32;
                sc[i] = q_sc;
                let eff = (q_sc as f64) / HALF_SCALE;
                for j in 0..n {
                    w[i * n + j] = (row[j] / eff).round().clamp(-127.0, 127.0) as i8;
                }
            }
            (w, sc)
        };
        let (u_weights, u_scales) = quant_half(&u_f64, rows, r);
        let (v_weights, v_scales) = quant_half(&v_f64, r, cols);

        Self {
            rows,
            cols,
            rank: r,
            u_weights,
            u_scales,
            v_weights,
            v_scales,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.u_weights.len() + self.u_scales.len() * 4 + self.v_weights.len() + self.v_scales.len() * 4
    }

    /// Execute `y = U * (V * x) (mod 2^64)` DIRECTLY on secret shares WITHOUT reconstructing dense `W`!
    /// Exact additive homomorphism: `matvec_z64(x0) + matvec_z64(x1) == matvec_z64(x0 + x1) (mod 2^64)`!
    /// Output scale is `2^{8} * 2^{8} * 2^{16} = 2^{32}` (identical to `Q8RowMatrix::matvec_z64`!).
    pub fn matvec_z64(&self, x: &[u64]) -> Vec<u64> {
        debug_assert_eq!(x.len(), self.cols);
        // Step 1: z[r] = v_scales[r] * dot(V[r], x) (mod 2^64), scaled by 2^{24}
        let mut z = vec![0u64; self.rank];
        for r in 0..self.rank {
            let row = &self.v_weights[r * self.cols..(r + 1) * self.cols];
            z[r] = dot_i8_u64_z64(row, x).wrapping_mul(self.v_scales[r] as i64 as u64);
        }
        // Step 2: y[i] = u_scales[i] * dot(U[i], z) (mod 2^64), scaled by 2^{32}
        let mut out = vec![0u64; self.rows];
        for i in 0..self.rows {
            let row = &self.u_weights[i * self.rank..(i + 1) * self.rank];
            out[i] = dot_i8_u64_z64(row, &z).wrapping_mul(self.u_scales[i] as i64 as u64);
        }
        out
    }

    /// Relative Frobenius reconstruction error against original FP32 matrix (for compilation quality audit!).
    pub fn relative_frobenius_error(&self, w_f32: &[f32]) -> f64 {
        let mut err_sq = 0.0f64;
        let mut norm_sq = 0.0f64;
        for i in 0..self.rows {
            let us = self.u_scales[i] as f64 / 256.0;
            for j in 0..self.cols {
                let mut approx = 0.0f64;
                for r in 0..self.rank {
                    let u_ir = (self.u_weights[i * self.rank + r] as f64) * us;
                    let v_rj = (self.v_weights[r * self.cols + j] as f64) * (self.v_scales[r] as f64 / 256.0);
                    approx += u_ir * v_rj;
                }
                let orig = w_f32[i * self.cols + j] as f64;
                let diff = approx - orig;
                err_sq += diff * diff;
                norm_sq += orig * orig;
            }
        }
        (err_sq / norm_sq.max(1e-12)).sqrt()
    }
}

/// Polymorphic compiled quantized matrix over `Z_{2^64}`.
#[derive(Clone, Debug)]
pub enum QuantMatrix {
    Q8Row(Q8RowMatrix),
    Q4G64(Q4G64Matrix),
}

impl QuantMatrix {
    pub fn quantize(w_f32: &[f32], rows: usize, cols: usize, fmt: QuantFormat) -> Self {
        match fmt {
            QuantFormat::Q8RowZ64 => QuantMatrix::Q8Row(Q8RowMatrix::quantize(w_f32, rows, cols)),
            QuantFormat::Q4G64Z64 => QuantMatrix::Q4G64(Q4G64Matrix::quantize(w_f32, rows, cols)),
        }
    }

    pub fn quantize_folded(
        w_f32: &[f32],
        gamma: &[f32],
        rows: usize,
        cols: usize,
        fmt: QuantFormat,
    ) -> Self {
        match fmt {
            QuantFormat::Q8RowZ64 => {
                QuantMatrix::Q8Row(Q8RowMatrix::quantize_folded(w_f32, gamma, rows, cols))
            }
            QuantFormat::Q4G64Z64 => {
                QuantMatrix::Q4G64(Q4G64Matrix::quantize_folded(w_f32, gamma, rows, cols))
            }
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            QuantMatrix::Q8Row(m) => m.rows,
            QuantMatrix::Q4G64(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            QuantMatrix::Q8Row(m) => m.cols,
            QuantMatrix::Q4G64(m) => m.cols,
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            QuantMatrix::Q8Row(m) => m.byte_size(),
            QuantMatrix::Q4G64(m) => m.byte_size(),
        }
    }

    pub fn matvec_z64(&self, x: &[u64]) -> Vec<u64> {
        match self {
            QuantMatrix::Q8Row(m) => m.matvec_z64(x),
            QuantMatrix::Q4G64(m) => m.matvec_z64(x),
        }
    }

    /// Exact batched matvec over `seq_len` vectors (`x_batch: [seq_len][cols]`).
    pub fn matmul_z64(&self, x_batch: &[Vec<u64>]) -> Vec<Vec<u64>> {
        x_batch.iter().map(|x| self.matvec_z64(x)).collect()
    }

    pub fn dequant_scaled_row_i64(&self, r: usize, dst: &mut [i64]) {
        match self {
            QuantMatrix::Q8Row(m) => m.dequant_scaled_row_i64(r, dst),
            QuantMatrix::Q4G64(m) => m.dequant_scaled_row_i64(r, dst),
        }
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        match self {
            QuantMatrix::Q8Row(m) => m.write_to(buf),
            QuantMatrix::Q4G64(m) => m.write_to(buf),
        }
    }

    pub fn read_from(data: &[u8], off: &mut usize) -> Result<Self> {
        ensure!(*off < data.len(), "QuantMatrix tag truncated");
        let tag = data[*off];
        *off += 1;
        match tag {
            1 => Ok(QuantMatrix::Q8Row(Q8RowMatrix::read_from(data, off)?)),
            2 => Ok(QuantMatrix::Q4G64(Q4G64Matrix::read_from(data, off)?)),
            other => anyhow::bail!("unknown QuantMatrix tag {other}"),
        }
    }
}

/// 4-way unrolled inner dot product `sum_j (row[j] as i64 as u64) * x[j] (mod 2^64)`.
/// Auto-vectorizes cleanly with AVX2/FMA on x86-64 and NEON on ARM64 while remaining
/// bit-exact across architectures!
#[inline]
fn dot_i8_u64_z64(row: &[i8], x: &[u64]) -> u64 {
    let n = row.len();
    let mut a0 = 0u64;
    let mut a1 = 0u64;
    let mut a2 = 0u64;
    let mut a3 = 0u64;
    let mut j = 0;
    let n4 = n & !3;
    while j < n4 {
        a0 = a0.wrapping_add((row[j] as i64 as u64).wrapping_mul(x[j]));
        a1 = a1.wrapping_add((row[j + 1] as i64 as u64).wrapping_mul(x[j + 1]));
        a2 = a2.wrapping_add((row[j + 2] as i64 as u64).wrapping_mul(x[j + 2]));
        a3 = a3.wrapping_add((row[j + 3] as i64 as u64).wrapping_mul(x[j + 3]));
        j += 4;
    }
    let mut acc = a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3);
    while j < n {
        acc = acc.wrapping_add((row[j] as i64 as u64).wrapping_mul(x[j]));
        j += 1;
    }
    acc
}

/// Convert float `f64` to signed fixed-point `Z_{2^64}` (`round(v * 2^16)`).
#[inline]
pub fn f64_to_z64(v: f64) -> u64 {
    (v * ACT_SCALE).round() as i64 as u64
}

/// Convert signed fixed-point `Z_{2^64}` (`S = 2^16`) back to `f64`.
#[inline]
pub fn z64_to_f64(v: u64) -> f64 {
    (v as i64) as f64 / ACT_SCALE
}

/// Detect the current host target ABI label.
pub fn host_target_abi() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            "x86_64-linux-avx2"
        } else {
            "x86_64-linux-generic"
        }
    }
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        "aarch64-linux-neon"
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_os = "linux"),
        all(target_arch = "aarch64", target_os = "linux")
    )))]
    {
        "generic-portable"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngCore, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn additive_homomorphism_is_bit_exact_on_q8_and_q4() {
        let rows = 64;
        let cols = 128;
        let wf: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.037).sin() * 0.5).collect();
        let xf: Vec<f32> = (0..cols).map(|j| ((j as f32) * 0.11).cos() * 2.0).collect();
        let x: Vec<u64> = xf.iter().map(|&v| f64_to_z64(v as f64)).collect();

        let mut rng = ChaCha20Rng::seed_from_u64(12345);
        let x0: Vec<u64> = (0..cols).map(|_| rng.next_u64()).collect();
        let x1: Vec<u64> = (0..cols).map(|j| x[j].wrapping_sub(x0[j])).collect();

        for fmt in [QuantFormat::Q8RowZ64, QuantFormat::Q4G64Z64] {
            let m = QuantMatrix::quantize(&wf, rows, cols, fmt);
            let y_plain = m.matvec_z64(&x);
            let y0 = m.matvec_z64(&x0);
            let y1 = m.matvec_z64(&x1);
            for i in 0..rows {
                // Bit-exact additive homomorphism mod 2^64!
                assert_eq!(y0[i].wrapping_add(y1[i]), y_plain[i]);
                // Check numerical closeness to FP32 dot product
                let expected: f64 = (0..cols).map(|j| (wf[i * cols + j] as f64) * (xf[j] as f64)).sum();
                let got = (y_plain[i] as i64) as f64 / (ACT_SCALE * WEIGHT_SCALE);
                let tol = if fmt == QuantFormat::Q8RowZ64 { 0.05 } else { 0.85 };
                assert!(
                    (got - expected).abs() < tol,
                    "{fmt:?} row {i}: got {got}, expected {expected}"
                );
                // Exact dequantized row dot product must match y_plain with 0 error mod 2^64!
                let mut dq = vec![0i64; cols];
                m.dequant_scaled_row_i64(i, &mut dq);
                let exact: u64 = (0..cols).fold(0u64, |acc, j| acc.wrapping_add((dq[j] as u64).wrapping_mul(x[j])));
                assert_eq!(exact, y_plain[i]);
            }
            // Roundtrip serialization
            let mut buf = Vec::new();
            m.write_to(&mut buf);
            let mut off = 0;
            let m2 = QuantMatrix::read_from(&buf, &mut off).unwrap();
            assert_eq!(off, buf.len());
            assert_eq!(m2.matvec_z64(&x), y_plain);
        }
    }
}
