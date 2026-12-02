//! Phase 3 Tracks E, F, G2 & J:
//! 1. **Flexible Group-Size (`B=32, 64, 128`) Balanced-Odd & TwosComplement Bitplane Matrices**:
//!    - `3-bit BalancedOdd @ B=64`  = **3.25 bpw** (-27.8% vs Q4_0, 2x fewer scale loads!)
//!    - `3-bit BalancedOdd @ B=128` = **3.125 bpw** (-30.6% vs Q4_0, 4x fewer scale loads!)
//!    - `2-bit BalancedOdd @ B=64`  = **2.25 bpw** (-50.0% vs Q4_0!)
//!    - `2-bit BalancedOdd @ B=128` = **2.125 bpw** (-52.8% vs Q4_0!)
//!    - Overflow-proof in exact `i16` (`128 * 127 = 16,256 < 32,767`!)
//! 2. **MSB-First Progressive Bitplane Storage (`ProgressiveBitplane`)**:
//!    - Stores `planes[0] = MSB`, `planes[1]`, `planes[2]`, `planes[3] = LSB` as **separate
//!      contiguous plane streams** so a SINGLE stored matrix executes cleanly at:
//!      - `active_bits = 2` (fast 50%-DRAM draft model!)
//!      - `active_bits = 3` (75%-DRAM compact model!)
//!      - `active_bits = 4` (100% exact verification model!)
//!      with ZERO duplicate weight storage and ZERO cache-line waste from unused lower planes!
//! 3. **Exact `i16`-LUT Block-Scaled `2x4` Vector Quantization (`Vq2x4I16`)**:
//!    - Fixes Phase 2's `i8`-LUT quantization noise with exact `i16` split lo/hi LUTs + `B=64` scales (`2.25 bpw`)!

use crate::gptq::{BitplaneGrid, HessianAccum, SparseOutlierCorrection};
use crate::weights::MatrixF32;
use half::f16;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Memory-efficient **Block-Diagonal Hadamard-Aligned Hessian Accumulator**:
/// - When `dim <= 2048` (`hidden_size` of 135M/360M/1.5B, `inter` of 135M/360M): `block_size = dim`
///   (100% exact full dense Hessian `dim × dim`!).
/// - When `dim > 2048` (`inter = 8960` on 1.5B, `hidden = 3584 / inter = 18944` on 7B): `block_size = 256`
///   (aligned with QuaRot's `R4` 256-wide Hadamard blocks -> 77x less RAM and 5,000x faster Cholesky!).
#[derive(Clone)]
pub struct BlockHessianAccum {
    pub dim: usize,
    pub block_size: usize,
    pub blocks: Vec<HessianAccum>,
}

/// Upper-triangular Cholesky factors `U` of `H^{-1}` per diagonal block (`block_size == dim` for full dense!).
#[derive(Clone)]
pub struct BlockHinv {
    pub dim: usize,
    pub block_size: usize,
    pub blocks: Vec<Vec<f64>>,
}

impl BlockHessianAccum {
    pub fn new(dim: usize) -> Self {
        let block_size = if dim <= 2048 { dim } else { 256 };
        let mut blocks = Vec::new();
        let mut c0 = 0usize;
        while c0 < dim {
            let len = (dim - c0).min(block_size);
            blocks.push(HessianAccum::new(len));
            c0 += len;
        }
        Self { dim, block_size, blocks }
    }

    pub fn add_batch(&mut self, xs: &[Vec<f32>]) {
        if self.blocks.len() == 1 {
            self.blocks[0].add_batch(xs);
            return;
        }
        let bsz = self.block_size;
        let dim = self.dim;
        self.blocks.par_iter_mut().enumerate().for_each(|(bi, blk)| {
            let c0 = bi * bsz;
            let c1 = (c0 + bsz).min(dim);
            let sub: Vec<Vec<f32>> = xs.iter().map(|x| x[c0..c1].to_vec()).collect();
            blk.add_batch(&sub);
        });
    }

    pub fn diag_h(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.dim);
        for b in &self.blocks {
            out.extend_from_slice(&b.diag_h());
        }
        out
    }

    pub fn mean_abs(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.dim);
        for b in &self.blocks {
            out.extend_from_slice(&b.mean_abs());
        }
        out
    }

    pub fn cholesky_hinv(&self, damp_frac: f64) -> BlockHinv {
        let blocks: Vec<Vec<f64>> = self
            .blocks
            .par_iter()
            .map(|b| b.cholesky_hinv(damp_frac))
            .collect();
        BlockHinv {
            dim: self.dim,
            block_size: self.block_size,
            blocks,
        }
    }
}

/// Flexible group-size (`group_size` in `{32, 64, 128}`) bitplane matrix with **separate contiguous
/// MSB-first bitplanes** (supports both compact `B=64/128` execution AND progressive precision
/// `active_bits <= bits` from ONE stored matrix!).
#[derive(Clone, Debug)]
pub struct GroupBitplaneMatrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub bits: usize,       // 2, 3, or 4
    pub group_size: usize, // 32, 64, or 128 (must be multiple of 32)
    pub grid: BitplaneGrid,
    pub n_groups: usize,    // cols.div_ceil(group_size)
    pub n_sub32: usize,     // cols.div_ceil(32)
    pub n_row_tiles: usize, // rows.div_ceil(32)
    /// **MSB-first separate contiguous planes**:
    /// `planes[p]` holds plane `p` (`p = 0` is MSB = bit `bits-1`, `p = bits-1` is LSB = bit `0`).
    /// Layout inside `planes[p]`: `[n_row_tiles][n_sub32][4 group_pairs][32 rows]`!
    /// Reading only `planes[0..active_bits]` skips unused lower bitplanes completely in DRAM!
    pub planes: Vec<Vec<u8>>,
    /// Optional **single-stream interleaved plane layout** (`[n_row_tiles][n_sub32][4 group_pairs][bits][32 rows]`)
    /// for fixed-precision full-bit execution: trades progressive skipping for 1 sequential DRAM stream!
    pub interleaved_planes: Option<Vec<u8>>,
    /// One `f16` scale per `(row_tile, group, 32 rows)` -> `[n_row_tiles][n_groups][32]`!
    pub tiled_scales: Vec<f16>,
    /// Optional pre-extracted SpQR sparse FP16 outlier residual.
    pub sparse: Option<SparseOutlierCorrection>,
    pub compile_time_ms: f64,
}

impl GroupBitplaneMatrix {
    pub fn total_bytes(&self) -> usize {
        let p_bytes: usize = if let Some(ref ip) = self.interleaved_planes {
            ip.len()
        } else {
            self.planes.iter().map(|v| v.len()).sum()
        };
        let sc_bytes = self.tiled_scales.len() * 2;
        let sp_bytes = self.sparse.as_ref().map(|s| s.row_ptr.len() * 4 + s.col_idx.len() * 2 + s.vals_f16.len() * 2).unwrap_or(0);
        p_bytes + sc_bytes + sp_bytes
    }

    /// Repack `planes[0..bits]` into ONE contiguous single-stream interleaved buffer
    /// `[n_row_tiles][n_sub32][4 group_pairs][bits][32 rows]` (0 extra bytes after dropping separate planes!).
    pub fn into_interleaved(mut self) -> Self {
        let nrt = self.n_row_tiles;
        let ns = self.n_sub32;
        let bits = self.bits;
        let mut ip = vec![0u8; nrt * ns * 4 * bits * 32];
        for rt in 0..nrt {
            for sb in 0..ns {
                for gp in 0..4 {
                    let src_off = ((rt * ns + sb) * 4 + gp) * 32;
                    let dst_base = ((rt * ns + sb) * 4 + gp) * bits * 32;
                    for p in 0..bits {
                        ip[dst_base + p * 32..dst_base + (p + 1) * 32]
                            .copy_from_slice(&self.planes[p][src_off..src_off + 32]);
                    }
                }
            }
        }
        self.interleaved_planes = Some(ip);
        // Free separate planes so resident memory is strictly identical!
        self.planes.clear();
        self
    }

    pub fn active_bytes(&self, active_bits: usize) -> usize {
        let ab = active_bits.min(self.bits);
        let p_bytes: usize = self.planes[..ab].iter().map(|v| v.len()).sum();
        let sc_bytes = self.tiled_scales.len() * 2;
        let sp_bytes = if ab == self.bits {
            self.sparse.as_ref().map(|s| s.row_ptr.len() * 4 + s.col_idx.len() * 2 + s.vals_f16.len() * 2).unwrap_or(0)
        } else {
            0
        };
        p_bytes + sc_bytes + sp_bytes
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() * 8) as f64 / (self.rows * self.cols) as f64
    }

    /// Quantize `m` into a `GroupBitplaneMatrix` with group size `B in {32, 64, 128}`,
    /// optional Cholesky-Hessian GPTQ `u_hinv`, optional diagonal Hessian `h_diag`,
    /// optional SpQR pre-extracted sparse fraction `sparse_frac`, and optional coordinate-descent
    /// scale refinement!
    pub fn compile(
        m: &MatrixF32,
        bits: usize,
        group_size: usize,
        grid: BitplaneGrid,
        u_hinv: Option<&[f64]>,
        h_diag: Option<&[f64]>,
        sparse_frac: f64,
    ) -> Self {
        assert!(group_size == 32 || group_size == 64 || group_size == 128);
        assert!(bits >= 2 && bits <= 4);
        let t0 = std::time::Instant::now();
        let rows = m.rows;
        let cols = m.cols;
        let n_groups = cols.div_ceil(group_size);
        let n_sub32 = cols.div_ceil(32);
        let n_row_tiles = rows.div_ceil(32);

        let (q_lo, q_hi, u_max) = match grid {
            BitplaneGrid::TwosComplement => (-(1i32 << (bits - 1)), (1i32 << (bits - 1)) - 1, 0i32),
            BitplaneGrid::BalancedOdd => (0i32, 0i32, (1i32 << bits) - 1),
        };

        // Optional SpQR pre-extraction BEFORE GPTQ
        let (sparse, base_opt) = if sparse_frac > 0.0 {
            let mut base = m.data.clone();
            let mut row_ptr = Vec::with_capacity(rows + 1);
            let mut col_idx = Vec::new();
            let mut vals_f16 = Vec::new();
            let mut vals_f32 = Vec::new();
            let keep_per_row = ((cols as f64 * sparse_frac).round() as usize).max(1);
            row_ptr.push(0u32);
            for r in 0..rows {
                let row = &mut base[r * cols..(r + 1) * cols];
                let mut scores: Vec<(usize, f64)> = (0..cols)
                    .map(|c| {
                        let hw = h_diag.map(|hd| hd[c].max(1e-9).sqrt()).unwrap_or(1.0);
                        (c, (row[c] as f64).abs() * hw)
                    })
                    .collect();
                scores.select_nth_unstable_by(keep_per_row.min(cols - 1), |a, b| b.1.total_cmp(&a.1));
                let mut chosen: Vec<usize> = scores[..keep_per_row.min(cols)].iter().map(|&(c, _)| c).collect();
                chosen.sort_unstable();
                for c in chosen {
                    let vf16 = f16::from_f32(row[c]);
                    let vf32 = vf16.to_f32();
                    col_idx.push(c as u16);
                    vals_f16.push(vf16);
                    vals_f32.push(vf32);
                    row[c] -= vf32;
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
                Some(base),
            )
        } else {
            (None, None)
        };
        let src_data: &[f32] = base_opt.as_deref().unwrap_or(&m.data);

        let find_scale = |slice: &[f64], hd: Option<&[f64]>| -> f16 {
            let mut amax = 0.0f64;
            for &v in slice {
                if v.abs() > amax { amax = v.abs(); }
            }
            if amax == 0.0 {
                return f16::ZERO;
            }
            let max_q = match grid {
                BitplaneGrid::TwosComplement => q_hi as f64,
                BitplaneGrid::BalancedOdd => u_max as f64,
            };
            let base_d = amax / max_q;
            let mut best_d = f16::from_f32(base_d as f32);
            let mut best_err = f64::INFINITY;
            for step in 0..19 {
                let frac = 0.45 + (step as f64) * 0.04;
                let cand = f16::from_f32((base_d * frac) as f32);
                let d = cand.to_f32() as f64;
                if d <= 0.0 { continue; }
                let inv_d = 1.0 / d;
                let mut err = 0.0f64;
                for (i, &w) in slice.iter().enumerate() {
                    let wh = match grid {
                        BitplaneGrid::TwosComplement => (w * inv_d).round().clamp(q_lo as f64, q_hi as f64) * d,
                        BitplaneGrid::BalancedOdd => {
                            let u = ((w * inv_d + u_max as f64) * 0.5).round().clamp(0.0, u_max as f64);
                            (2.0 * u - u_max as f64) * d
                        }
                    };
                    let diff = w - wh;
                    let hw = hd.map(|h| h[i]).unwrap_or(1.0);
                    err += diff * diff * hw;
                }
                if err < best_err {
                    best_err = err;
                    best_d = cand;
                }
            }
            best_d
        };

        // Row-parallel GPTQ / MSE quantization over groups of size `group_size`
        let row_res: Vec<(Vec<f16>, Vec<u8>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut w: Vec<f64> = src_data[r * cols..(r + 1) * cols].iter().map(|&v| v as f64).collect();
                let mut scales = vec![f16::ZERO; n_groups];
                let mut codes = vec![0u8; n_sub32 * 32];

                for g in 0..n_groups {
                    let c0 = g * group_size;
                    let c1 = (c0 + group_size).min(cols);
                    let len = c1 - c0;
                    let hd_sl = h_diag.map(|hd| &hd[c0..c1]);
                    let d_f16 = find_scale(&w[c0..c1], hd_sl);
                    scales[g] = d_f16;
                    let d = d_f16.to_f32() as f64;
                    let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };

                    let mut err_blk = [0.0f64; 128];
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
                        codes[j] = code_bits;
                        let diff = wj - w_hat;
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
                    if let Some(u) = u_hinv {
                        if c1 < cols {
                            for k in 0..len {
                                let e = err_blk[k];
                                if e == 0.0 { continue; }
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

        // Pack into MSB-first separate plane streams: planes[p] = bit `(bits - 1 - p)`!
        let plane_len = n_row_tiles * n_sub32 * 4 * 32;
        let mut planes = vec![vec![0u8; plane_len]; bits];
        let mut tiled_scales = vec![f16::ZERO; n_row_tiles * n_groups * 32];

        for rt in 0..n_row_tiles {
            for g in 0..n_groups {
                let sc_dst = &mut tiled_scales[(rt * n_groups + g) * 32..(rt * n_groups + g + 1) * 32];
                for rr in 0..32 {
                    let r = rt * 32 + rr;
                    if r < rows {
                        sc_dst[rr] = row_res[r].0[g];
                    }
                }
            }
            for sb in 0..n_sub32 {
                for p in 0..bits {
                    let bit_pos = bits - 1 - p; // p=0 is MSB!
                    for gp in 0..4 {
                        let base_idx = ((rt * n_sub32 + sb) * 4 + gp) * 32;
                        let g0 = 2 * gp;
                        let g1 = 2 * gp + 1;
                        for rr in 0..32 {
                            let r = rt * 32 + rr;
                            if r >= rows { continue; }
                            let q_blk = &row_res[r].1[sb * 32..(sb + 1) * 32];
                            let mut m0 = 0u8;
                            let mut m1 = 0u8;
                            for i in 0..4 {
                                m0 |= ((q_blk[4 * g0 + i] >> bit_pos) & 1) << i;
                                m1 |= ((q_blk[4 * g1 + i] >> bit_pos) & 1) << i;
                            }
                            planes[p][base_idx + rr] = m0 | (m1 << 4);
                        }
                    }
                }
            }
        }

        Self {
            name: format!("{}_gbp_b{bits}_g{group_size}", m.name),
            rows,
            cols,
            bits,
            group_size,
            grid,
            n_groups,
            n_sub32,
            n_row_tiles,
            planes,
            interleaved_planes: None,
            tiled_scales,
            sparse,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    /// Block-diagonal / full-dense GPTQ compile using `BlockHinv` (supports huge 8960/18944 `down_proj`
    /// with 256-wide Hadamard-aligned exact Cholesky blocks in `< 40 MiB` RAM!).
    pub fn compile_block_gptq(
        m: &MatrixF32,
        bits: usize,
        group_size: usize,
        grid: BitplaneGrid,
        u_hinv: Option<&BlockHinv>,
        h_diag: Option<&[f64]>,
        sparse_frac: f64,
    ) -> Self {
        if let Some(bh) = u_hinv {
            if bh.blocks.len() == 1 {
                return Self::compile(m, bits, group_size, grid, Some(&bh.blocks[0]), h_diag, sparse_frac);
            }
        } else {
            return Self::compile(m, bits, group_size, grid, None, h_diag, sparse_frac);
        }

        let bh = u_hinv.unwrap();
        let t0 = std::time::Instant::now();
        assert!((2..=4).contains(&bits));
        assert!(group_size == 32 || group_size == 64 || group_size == 128);
        let rows = m.rows;
        let cols = m.cols;
        let n_groups = cols.div_ceil(group_size);
        let n_sub32 = cols.div_ceil(32);
        let n_row_tiles = rows.div_ceil(32);

        let (src_data, sparse) = if sparse_frac > 0.0 {
            let mut base = m.data.clone();
            let mut row_ptr = Vec::with_capacity(rows + 1);
            let mut col_idx = Vec::new();
            let mut vals_f16 = Vec::new();
            let mut vals_f32 = Vec::new();
            let keep_per_row = ((cols as f64 * sparse_frac).round() as usize).max(1);
            row_ptr.push(0u32);
            for r in 0..rows {
                let row = &mut base[r * cols..(r + 1) * cols];
                let mut scores: Vec<(usize, f64)> = (0..cols)
                    .map(|c| {
                        let hw = h_diag.map(|hd| hd[c].max(1e-9).sqrt()).unwrap_or(1.0);
                        (c, (row[c] as f64).abs() * hw)
                    })
                    .collect();
                scores.select_nth_unstable_by(keep_per_row.min(cols - 1), |a, b| b.1.total_cmp(&a.1));
                let mut chosen: Vec<usize> = scores[..keep_per_row.min(cols)].iter().map(|&(c, _)| c).collect();
                chosen.sort_unstable();
                for c in chosen {
                    let vf16 = f16::from_f32(row[c]);
                    let vf32 = vf16.to_f32();
                    col_idx.push(c as u16);
                    vals_f16.push(vf16);
                    vals_f32.push(vf32);
                    row[c] -= vf32;
                }
                row_ptr.push(col_idx.len() as u32);
            }
            (
                base,
                Some(SparseOutlierCorrection {
                    rows,
                    row_ptr,
                    col_idx,
                    vals_f16,
                    vals_f32,
                }),
            )
        } else {
            (m.data.clone(), None)
        };

        let u_max = ((1i32 << bits) - 1) as i32;
        let q_lo = -(1i32 << (bits - 1));
        let q_hi = (1i32 << (bits - 1)) - 1;
        let max_q = match grid {
            BitplaneGrid::TwosComplement => (1i32 << (bits - 1)) as f64 - 0.5,
            BitplaneGrid::BalancedOdd => u_max as f64,
        };

        let find_scale = |slice: &[f64], hd: Option<&[f64]>| -> f16 {
            let mut amax = 0.0f64;
            for &v in slice { let a = v.abs(); if a > amax { amax = a; } }
            if amax == 0.0 { return f16::ZERO; }
            let base_d = amax / max_q;
            let mut best_d = f16::from_f32(base_d as f32);
            let mut best_err = f64::INFINITY;
            for step in 0..19 {
                let frac = 0.45 + (step as f64) * 0.04;
                let cand = f16::from_f32((base_d * frac) as f32);
                let d = cand.to_f32() as f64;
                if d <= 0.0 { continue; }
                let inv_d = 1.0 / d;
                let mut err = 0.0f64;
                for (i, &w) in slice.iter().enumerate() {
                    let wh = match grid {
                        BitplaneGrid::TwosComplement => (w * inv_d).round().clamp(q_lo as f64, q_hi as f64) * d,
                        BitplaneGrid::BalancedOdd => {
                            let u = ((w * inv_d + u_max as f64) * 0.5).round().clamp(0.0, u_max as f64);
                            (2.0 * u - u_max as f64) * d
                        }
                    };
                    let diff = w - wh;
                    let hw = hd.map(|h| h[i]).unwrap_or(1.0);
                    err += diff * diff * hw;
                }
                if err < best_err { best_err = err; best_d = cand; }
            }
            best_d
        };

        let bsz = bh.block_size;
        let row_res: Vec<(Vec<f16>, Vec<u8>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut w: Vec<f64> = src_data[r * cols..(r + 1) * cols].iter().map(|&v| v as f64).collect();
                let mut scales = vec![f16::ZERO; n_groups];
                let mut codes = vec![0u8; n_sub32 * 32];

                for g in 0..n_groups {
                    let c0 = g * group_size;
                    let c1 = (c0 + group_size).min(cols);
                    let len = c1 - c0;
                    let hd_sl = h_diag.map(|hd| &hd[c0..c1]);
                    let d_f16 = find_scale(&w[c0..c1], hd_sl);
                    scales[g] = d_f16;
                    let d = d_f16.to_f32() as f64;
                    let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };

                    // Identify owning Hessian diagonal block for exact within-block GPTQ update!
                    let bi = c0 / bsz;
                    let b_start = bi * bsz;
                    let b_end = (b_start + bsz).min(cols);
                    let b_len = b_end - b_start;
                    let u_blk = &bh.blocks[bi];

                    let mut err_blk = [0.0f64; 128];
                    for k in 0..len {
                        let j = c0 + k;
                        let wj = w[j];
                        let (code_bits, w_hat) = match grid {
                            BitplaneGrid::TwosComplement => {
                                let q = (wj * inv_d).round().clamp(q_lo as f64, q_hi as f64) as i8;
                                (q as u8, (q as f64) * d)
                            }
                            BitplaneGrid::BalancedOdd => {
                                let u = ((wj * inv_d + u_max as f64) * 0.5).round().clamp(0.0, u_max as f64) as u8;
                                (u, (2.0 * u as f64 - u_max as f64) * d)
                            }
                        };
                        codes[j] = code_bits;
                        let diff = wj - w_hat;
                        let lj = j - b_start;
                        if lj < b_len {
                            let ujj = u_blk[lj * b_len + lj];
                            if ujj > 1e-12 {
                                let e = diff / ujj;
                                err_blk[k] = e;
                                let u_row = &u_blk[lj * b_len..];
                                for k2 in (k + 1)..len {
                                    let lj2 = (c0 + k2) - b_start;
                                    if lj2 < b_len {
                                        w[c0 + k2] -= e * u_row[lj2];
                                    }
                                }
                            }
                        }
                    }
                    // Propagate to remaining columns inside the SAME Hadamard block [c1..b_end]
                    if c1 < b_end {
                        for k in 0..len {
                            let e = err_blk[k];
                            if e == 0.0 { continue; }
                            let lj = (c0 + k) - b_start;
                            if lj < b_len {
                                let u_row = &u_blk[lj * b_len..];
                                for c in c1..b_end {
                                    w[c] -= e * u_row[c - b_start];
                                }
                            }
                        }
                    }
                }
                (scales, codes)
            })
            .collect();

        let plane_len = n_row_tiles * n_sub32 * 4 * 32;
        let mut planes = vec![vec![0u8; plane_len]; bits];
        let mut tiled_scales = vec![f16::ZERO; n_row_tiles * n_groups * 32];
        for rt in 0..n_row_tiles {
            for g in 0..n_groups {
                let sc_dst = &mut tiled_scales[(rt * n_groups + g) * 32..(rt * n_groups + g + 1) * 32];
                for rr in 0..32 {
                    let r = rt * 32 + rr;
                    if r < rows { sc_dst[rr] = row_res[r].0[g]; }
                }
            }
            for sb in 0..n_sub32 {
                for p in 0..bits {
                    let bit_pos = bits - 1 - p;
                    for gp in 0..4 {
                        let base_idx = ((rt * n_sub32 + sb) * 4 + gp) * 32;
                        let g0 = 2 * gp;
                        let g1 = 2 * gp + 1;
                        for rr in 0..32 {
                            let r = rt * 32 + rr;
                            if r >= rows { continue; }
                            let q_blk = &row_res[r].1[sb * 32..(sb + 1) * 32];
                            let mut m0 = 0u8;
                            let mut m1 = 0u8;
                            for i in 0..4 {
                                m0 |= ((q_blk[4 * g0 + i] >> bit_pos) & 1) << i;
                                m1 |= ((q_blk[4 * g1 + i] >> bit_pos) & 1) << i;
                            }
                            planes[p][base_idx + rr] = m0 | (m1 << 4);
                        }
                    }
                }
            }
        }
        Self {
            name: format!("{}_gbp_b{bits}_g{group_size}", m.name),
            rows, cols, bits, group_size, grid, n_groups, n_sub32, n_row_tiles,
            planes, interleaved_planes: None, tiled_scales, sparse,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }
}

/// **Track E1: Exact `i16`-LUT Block-Scaled `2×4` Vector Quantization (`B=64` -> `2.25 bpw`!)**
///
/// Fixes Phase 2's `i8`-LUT quantization noise AND scale-explosion under QuaRot by:
/// 1. Using positive RMS block scales (`B=64`, `0.25 bpw`) with coordinate-descent refinement bounded
///    strictly inside `[0.5 * rms, 2.0 * rms]`,
/// 2. Computing exact `i16` split lo/hi `vpshufb` LUTs at runtime (`0` LUT quantization drift!),
/// 3. Supporting optional Hessian-weighted codebook learning (`iters` Lloyd + alternating refinement).
#[derive(Clone, Debug)]
pub struct Vq2x4I16 {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize, // 64 (2.25 bpw) or 32 (2.50 bpw)
    pub n_groups: usize,
    pub n_sub32: usize,
    pub n_row_tiles: usize,
    pub cb0: [[f32; 4]; 16],
    pub cb1: [[f32; 4]; 16],
    /// `[n_row_tiles][n_sub32][8 groups_of_4][32 rows]`, byte = `(i0 & 0xF) | (i1 << 4)`
    pub tiled_codes: Vec<u8>,
    /// `[n_row_tiles][n_groups][32 rows]` positive `f16` block scales
    pub tiled_scales: Vec<f16>,
    pub compile_time_ms: f64,
}

impl Vq2x4I16 {
    pub fn total_bytes(&self) -> usize {
        256 + self.tiled_codes.len() + self.tiled_scales.len() * 2
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() * 8) as f64 / (self.rows * self.cols) as f64
    }

    pub fn compile(m: &MatrixF32, group_size: usize, h_diag: Option<&[f64]>, iters: usize) -> Self {
        assert!(group_size == 32 || group_size == 64);
        let t0 = std::time::Instant::now();
        let rows = m.rows;
        let cols = m.cols;
        let n_groups = cols.div_ceil(group_size);
        let n_sub32 = cols.div_ceil(32);
        let n_row_tiles = rows.div_ceil(32);
        let n_v4 = n_sub32 * 8;

        let mut scales = vec![f16::ZERO; rows * n_groups];
        let mut norm_v = vec![[0.0f32; 4]; rows * n_v4];
        let mut h_w = vec![[1.0f32; 4]; rows * n_v4];

        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            for g in 0..n_groups {
                let c0 = g * group_size;
                let c1 = (c0 + group_size).min(cols);
                let mut ss = 0.0f32;
                for &v in &row[c0..c1] { ss += v * v; }
                let rms = (ss / (c1 - c0).max(1) as f32).sqrt().max(1e-4);
                let s16 = f16::from_f32(rms);
                let sv = s16.to_f32().max(1e-4);
                scales[r * n_groups + g] = s16;
                let inv = 1.0 / sv;
                let v4_per_g = group_size / 4;
                for k4 in 0..v4_per_g {
                    let gi = r * n_v4 + g * v4_per_g + k4;
                    if g * v4_per_g + k4 >= n_v4 { break; }
                    for k in 0..4 {
                        let c = c0 + 4 * k4 + k;
                        if c < cols {
                            norm_v[gi][k] = row[c] * inv;
                            h_w[gi][k] = h_diag.map(|hd| hd[c].max(1e-9) as f32).unwrap_or(1.0);
                        }
                    }
                }
            }
        }

        // Sample up to 65,536 4D vectors to train cb0 + residual cb1 rapidly
        let total_v = norm_v.len();
        let stride = (total_v / 65_536).max(1);
        let sample_idx: Vec<usize> = (0..total_v).step_by(stride).collect();

        let mut rng = ChaCha8Rng::seed_from_u64(0xE116_0001);
        let mut cb0 = [[0.0f32; 4]; 16];
        for c in 0..16 {
            cb0[c] = norm_v[sample_idx[rng.random_range(0..sample_idx.len())]];
        }
        // Train cb0 with weighted Lloyd
        for _ in 0..iters {
            let mut sum = [[0.0f64; 4]; 16];
            let mut wsum = [[0.0f64; 4]; 16];
            for &vi in &sample_idx {
                let v = norm_v[vi];
                let w = h_w[vi];
                let mut best_c = 0;
                let mut best_d = f32::INFINITY;
                for ci in 0..16 {
                    let mut d = 0.0f32;
                    for k in 0..4 {
                        let df = v[k] - cb0[ci][k];
                        d += df * df * w[k];
                    }
                    if d < best_d { best_d = d; best_c = ci; }
                }
                for k in 0..4 {
                    sum[best_c][k] += (v[k] as f64) * (w[k] as f64);
                    wsum[best_c][k] += w[k] as f64;
                }
            }
            for ci in 0..16 {
                for k in 0..4 {
                    if wsum[ci][k] > 1e-12 {
                        cb0[ci][k] = (sum[ci][k] / wsum[ci][k]) as f32;
                    }
                }
            }
        }

        // Initialize & train residual codebook cb1 on v - cb0[best0]
        let mut cb1 = [[0.0f32; 4]; 16];
        for c in 0..16 {
            let vi = sample_idx[rng.random_range(0..sample_idx.len())];
            let v = norm_v[vi];
            let mut best0 = 0;
            let mut bd = f32::INFINITY;
            for ci in 0..16 {
                let d: f32 = (0..4).map(|k| (v[k] - cb0[ci][k]).powi(2)).sum();
                if d < bd { bd = d; best0 = ci; }
            }
            for k in 0..4 { cb1[c][k] = v[k] - cb0[best0][k]; }
        }
        // Alternating joint codebook refinement (cb0 + cb1 = 256 additive centroids!)
        for _ in 0..iters {
            let mut pair = [[0.0f32; 4]; 256];
            for i0 in 0..16 {
                for i1 in 0..16 {
                    let p = i0 | (i1 << 4);
                    for k in 0..4 { pair[p][k] = cb0[i0][k] + cb1[i1][k]; }
                }
            }
            let mut s0 = [[0.0f64; 4]; 16];
            let mut w0 = [[0.0f64; 4]; 16];
            let mut s1 = [[0.0f64; 4]; 16];
            let mut w1 = [[0.0f64; 4]; 16];
            for &vi in &sample_idx {
                let v = norm_v[vi];
                let w = h_w[vi];
                let mut bp = 0usize;
                let mut bd = f32::INFINITY;
                for p in 0..256 {
                    let d = (v[0] - pair[p][0]).powi(2) * w[0]
                        + (v[1] - pair[p][1]).powi(2) * w[1]
                        + (v[2] - pair[p][2]).powi(2) * w[2]
                        + (v[3] - pair[p][3]).powi(2) * w[3];
                    if d < bd { bd = d; bp = p; }
                }
                let i0 = bp & 15;
                let i1 = bp >> 4;
                for k in 0..4 {
                    let wk = w[k] as f64;
                    s0[i0][k] += (v[k] - cb1[i1][k]) as f64 * wk;
                    w0[i0][k] += wk;
                    s1[i1][k] += (v[k] - cb0[i0][k]) as f64 * wk;
                    w1[i1][k] += wk;
                }
            }
            for i in 0..16 {
                for k in 0..4 {
                    if w0[i][k] > 1e-12 { cb0[i][k] = (s0[i][k] / w0[i][k]) as f32; }
                    if w1[i][k] > 1e-12 { cb1[i][k] = (s1[i][k] / w1[i][k]) as f32; }
                }
            }
        }

        let mut pair = [[0.0f32; 4]; 256];
        for i0 in 0..16 {
            for i1 in 0..16 {
                let p = i0 | (i1 << 4);
                for k in 0..4 { pair[p][k] = cb0[i0][k] + cb1[i1][k]; }
            }
        }

        // Parallel exact best-pair assignment + safe positive scale refinement [0.5*rms, 2.0*rms]!
        let row_out: Vec<(Vec<u8>, Vec<f16>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut r_codes = vec![0u8; n_v4];
                let mut r_scales = vec![f16::ZERO; n_groups];
                let v4_per_g = group_size / 4;
                for g in 0..n_groups {
                    let base_s = scales[r * n_groups + g].to_f32().max(1e-4);
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for k4 in 0..v4_per_g {
                        let lv = g * v4_per_g + k4;
                        if lv >= n_v4 { break; }
                        let gi = r * n_v4 + lv;
                        let v = norm_v[gi];
                        let w = h_w[gi];
                        let mut bp = 0usize;
                        let mut bd = f32::INFINITY;
                        for p in 0..256 {
                            let d = (v[0] - pair[p][0]).powi(2) * w[0]
                                + (v[1] - pair[p][1]).powi(2) * w[1]
                                + (v[2] - pair[p][2]).powi(2) * w[2]
                                + (v[3] - pair[p][3]).powi(2) * w[3];
                            if d < bd { bd = d; bp = p; }
                        }
                        r_codes[lv] = bp as u8;
                        let c = pair[bp];
                        for k in 0..4 {
                            let orig = v[k] * base_s;
                            let wk = w[k] as f64;
                            num += (orig as f64) * (c[k] as f64) * wk;
                            den += (c[k] as f64) * (c[k] as f64) * wk;
                        }
                    }
                    // Strictly positive safe refinement! (Eliminates Phase 2 QuaRot scale explosion!)
                    let refined = if den > 1e-4 && num > 0.0 {
                        ((num / den) as f32).clamp(0.5 * base_s, 2.0 * base_s)
                    } else {
                        base_s
                    };
                    r_scales[g] = f16::from_f32(refined);
                }
                (r_codes, r_scales)
            })
            .collect();

        let mut tiled_codes = vec![0u8; n_row_tiles * n_sub32 * 8 * 32];
        let mut tiled_scales = vec![f16::ZERO; n_row_tiles * n_groups * 32];
        for rt in 0..n_row_tiles {
            for g in 0..n_groups {
                for rr in 0..32 {
                    let r = rt * 32 + rr;
                    if r < rows {
                        tiled_scales[(rt * n_groups + g) * 32 + rr] = row_out[r].1[g];
                    }
                }
            }
            for sb in 0..n_sub32 {
                for k4 in 0..8 {
                    let dst = ((rt * n_sub32 + sb) * 8 + k4) * 32;
                    for rr in 0..32 {
                        let r = rt * 32 + rr;
                        if r < rows {
                            tiled_codes[dst + rr] = row_out[r].0[sb * 8 + k4];
                        }
                    }
                }
            }
        }

        Self {
            name: format!("{}_vq2x4_i16_g{group_size}", m.name),
            rows,
            cols,
            group_size,
            n_groups,
            n_sub32,
            n_row_tiles,
            cb0,
            cb1,
            tiled_codes,
            tiled_scales,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }
}
