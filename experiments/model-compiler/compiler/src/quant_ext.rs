//! Extended quantization formats for Phase 2 baseline audit & mixed-precision compilation:
//! - `MatrixQ8`: Canonical llama.cpp-style Q8_0 (32 weights -> 2B f16 scale + 32B i8 = 8.50 bpw)
//! - `quantize_q4_mse`: MSE-optimal scale search for Q4_0 (ZERO extra bytes, exact 4.50 bpw!)
//! - `quantize_q4_llamacpp`: Exact llama.cpp Q4_0 scale `d = signed_max_abs / -8.0` (uses full [-8..7]!)
//! - `MatrixQ4Asym`: Asymmetric Q4_1 (`min + d * u`, `u in [0..15]`, 20B / 32 weights = 5.00 bpw)

use crate::weights::{MatrixF32, MatrixQ4, Q4_BLOCK, hex_digest};
use half::f16;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

/// Canonical Q8_0 quantized matrix (34 bytes per 32 weights = 8.50 bpw).
#[derive(Clone, Debug)]
pub struct MatrixQ8 {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    /// Interleaved blocks: each block is 34 bytes = 2B f16 scale + 32B signed i8.
    pub data: Vec<u8>,
}

impl MatrixQ8 {
    pub fn quantize_f32(m: &MatrixF32) -> Self {
        let rows = m.rows;
        let cols = m.cols;
        let n_blocks = cols.div_ceil(Q4_BLOCK);
        let mut data = vec![0u8; rows * n_blocks * 34];

        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            for b in 0..n_blocks {
                let c0 = b * Q4_BLOCK;
                let c1 = (c0 + Q4_BLOCK).min(cols);
                let mut amax = 0.0f32;
                for &v in &row[c0..c1] {
                    amax = amax.max(v.abs());
                }
                let d_f16 = f16::from_f32(amax / 127.0);
                let d = d_f16.to_f32();
                let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
                let off = (r * n_blocks + b) * 34;
                let sb = d_f16.to_le_bytes();
                data[off] = sb[0];
                data[off + 1] = sb[1];
                for k in 0..(c1 - c0) {
                    let q = (row[c0 + k] * inv_d).round().clamp(-127.0, 127.0) as i8;
                    data[off + 2 + k] = q as u8;
                }
            }
        }
        Self {
            name: m.name.clone(),
            rows,
            cols,
            n_blocks,
            data,
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    pub fn dequantize_to_f16(&self) -> Vec<f16> {
        let mut out = vec![f16::ZERO; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..self.n_blocks {
                let off = (r * self.n_blocks + b) * 34;
                let d = f16::from_le_bytes([self.data[off], self.data[off + 1]]).to_f32();
                let c0 = b * Q4_BLOCK;
                let c1 = (c0 + Q4_BLOCK).min(self.cols);
                for k in 0..(c1 - c0) {
                    let q = self.data[off + 2 + k] as i8;
                    out[r * self.cols + c0 + k] = f16::from_f32(q as f32 * d);
                }
            }
        }
        out
    }
}

/// Exact llama.cpp Q4_0 quantization (`d = signed_max / -8.0`, utilizing the full [-8..+7] range!).
pub fn quantize_q4_llamacpp(m: &MatrixF32) -> MatrixQ4 {
    quantize_q4_with_mode(m, false)
}

/// MSE-optimal symmetric Q4_0 quantization (1D scale grid search per 32-element block,
/// ZERO extra bytes = exact 4.50 bpw, compatible with every Q4_0 and Bitplane kernel!).
pub fn quantize_q4_mse(m: &MatrixF32) -> MatrixQ4 {
    quantize_q4_with_mode(m, true)
}

fn quantize_q4_with_mode(m: &MatrixF32, mse_opt: bool) -> MatrixQ4 {
    let rows = m.rows;
    let cols = m.cols;
    let n_blocks = cols.div_ceil(Q4_BLOCK);
    let mut scales = vec![f16::ZERO; rows * n_blocks];
    let mut qs = vec![0u8; rows * n_blocks * 16];
    let mut q_i8 = vec![0i8; rows * n_blocks * Q4_BLOCK];

    // Grid multipliers relative to amax / 7.5 for MSE-optimal clipping (handles outlier weights!)
    const MSE_GRID: [f32; 9] = [0.76, 0.80, 0.84, 0.88, 0.92, 0.95, 0.98, 1.00, 1.04];

    scales
        .par_chunks_mut(n_blocks)
        .zip(qs.par_chunks_mut(n_blocks * 16))
        .zip(q_i8.par_chunks_mut(n_blocks * Q4_BLOCK))
        .zip(m.data.par_chunks(cols))
        .for_each(|(((sc_row, qs_row), qi_row), row)| {
            for b in 0..n_blocks {
                let c0 = b * Q4_BLOCK;
                let c1 = (c0 + Q4_BLOCK).min(cols);
                let len = c1 - c0;
                let mut amax = 0.0f32;
                let mut max_signed = 0.0f32;
                for &v in &row[c0..c1] {
                    if v.abs() > amax {
                        amax = v.abs();
                        max_signed = v;
                    }
                }

                let d_f16 = if amax == 0.0 {
                    f16::ZERO
                } else if !mse_opt {
                    f16::from_f32(max_signed / -8.0)
                } else {
                    let base_d = amax / 7.5;
                    let mut best_d = f16::from_f32(base_d);
                    let mut best_err = f32::INFINITY;
                    for &sign in &[1.0f32, -1.0f32] {
                        for &mult in &MSE_GRID {
                            let cand = f16::from_f32(sign * base_d * mult);
                            let df = cand.to_f32();
                            if df == 0.0 {
                                continue;
                            }
                            let inv = 1.0 / df;
                            let mut err = 0.0f32;
                            for k in 0..len {
                                let w = row[c0 + k];
                                let q = (w * inv).round().clamp(-8.0, 7.0);
                                let diff = w - q * df;
                                err += diff * diff;
                            }
                            if err < best_err {
                                best_err = err;
                                best_d = cand;
                            }
                        }
                    }
                    best_d
                };

                let d = d_f16.to_f32();
                let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
                sc_row[b] = d_f16;

                let mut tmp = [0i8; 32];
                for k in 0..len {
                    tmp[k] = (row[c0 + k] * inv_d).round().clamp(-8.0, 7.0) as i8;
                }
                qi_row[b * 32..(b + 1) * 32].copy_from_slice(&tmp);

                let p_off = b * 16;
                for j in 0..16 {
                    let lo = (tmp[j] + 8) as u8;
                    let hi = (tmp[j + 16] + 8) as u8;
                    qs_row[p_off + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        });

    let mut hasher = Sha256::new();
    for s in &scales {
        hasher.update(s.to_le_bytes());
    }
    hasher.update(&qs);

    MatrixQ4 {
        name: m.name.clone(),
        rows,
        cols,
        n_blocks,
        scales,
        qs,
        q_i8,
        sha256: hex_digest(hasher.finalize()),
    }
}

/// Asymmetric Q4_1 quantized matrix: `w_hat = min + d * u`, `u in [0..=15]`.
/// Storage: 20 bytes per 32 weights (2B f16 `d` + 2B f16 `min` + 16B packed nibbles = 5.00 bpw).
#[derive(Clone, Debug)]
pub struct MatrixQ4Asym {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    /// Interleaved 20-byte blocks: `[2B f16 d, 2B f16 min, 16B qs]`
    pub data: Vec<u8>,
}

impl MatrixQ4Asym {
    pub fn quantize_f32(m: &MatrixF32) -> Self {
        let rows = m.rows;
        let cols = m.cols;
        let n_blocks = cols.div_ceil(Q4_BLOCK);
        let mut data = vec![0u8; rows * n_blocks * 20];

        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            for b in 0..n_blocks {
                let c0 = b * Q4_BLOCK;
                let c1 = (c0 + Q4_BLOCK).min(cols);
                let mut vmin = f32::INFINITY;
                let mut vmax = f32::NEG_INFINITY;
                for &v in &row[c0..c1] {
                    if v < vmin { vmin = v; }
                    if v > vmax { vmax = v; }
                }
                let d_f16 = f16::from_f32((vmax - vmin) / 15.0);
                let m_f16 = f16::from_f32(vmin);
                let d = d_f16.to_f32();
                let mv = m_f16.to_f32();
                let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };

                let mut u = [0u8; 32];
                for k in 0..(c1 - c0) {
                    u[k] = ((row[c0 + k] - mv) * inv_d).round().clamp(0.0, 15.0) as u8;
                }
                let off = (r * n_blocks + b) * 20;
                let db = d_f16.to_le_bytes();
                let mb = m_f16.to_le_bytes();
                data[off] = db[0];
                data[off + 1] = db[1];
                data[off + 2] = mb[0];
                data[off + 3] = mb[1];
                for j in 0..16 {
                    data[off + 4 + j] = (u[j] & 0x0F) | ((u[j + 16] & 0x0F) << 4);
                }
            }
        }
        Self {
            name: m.name.clone(),
            rows,
            cols,
            n_blocks,
            data,
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }
}
