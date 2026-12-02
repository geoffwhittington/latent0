//! §7 Experiment C: Bitplane Arithmetic Compiler (T-MAC / Four Russians).
//!
//! Decomposes signed b-bit two's-complement quantized weights `q in [-2^(b-1) .. 2^(b-1)-1]` into
//! `b` exact binary bitplanes `u_0, ..., u_{b-1} in {0, 1}` satisfying:
//!   `q = sum_{p=0}^{b-2} 2^p * u_p - 2^(b-1) * u_{b-1}`   (zero offset/bias correction!)
//!
//! Packs every `g = 4` consecutive columns into a 4-bit lookup index (`0..16`) per bitplane,
//! laid out in 32-row AVX2 tiles (`[row_tile][block_32][bitplane][4 group-pairs][32 rows]`) so
//! a single 32-byte `vmovdqu` loads TWO 4-col groups for 32 output rows (256 weight bits!), and
//! `_mm256_shuffle_epi8` (`vpshufb`) evaluates 32 rows' subset-sum lookups in one instruction.
//!
//! Supports:
//! - Exact 4-bit (`b=4`, Q4_0 exact mathematical match!)
//! - 3-bit (`b=3`, `q in [-4..=3]`, 3.5 bpw) and 2-bit (`b=2`, `q in [-2..=1]`, 2.5 bpw)
//! - Exact finite-field (`F_P`, `P = 2^61 - 1`) bitplane representation for Latent0 `Q4Matrix`!

use crate::weights::{MatrixF32, MatrixQ4, Q4_BLOCK};
use half::f16;

/// Compiled bitplane representation (exact for b=4 from Q4_0, or quantized b=2/3 from FP32).
#[derive(Clone, Debug)]
pub struct BitplaneMatrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub bits: usize, // 2, 3, or 4
    pub n_blocks: usize, // cols.div_ceil(32)
    pub n_row_tiles: usize, // rows.div_ceil(32)
    /// Tiled bitplane masks for AVX2 `vpshufb`:
    /// Indexed as `((((rt * n_blocks + blk) * bits + bp) * 4 + gp) * 32 + rr)`
    /// where `gp in 0..4` packs group `2*gp` in low nibble and `2*gp + 1` in high nibble!
    /// Total size: `n_row_tiles * n_blocks * bits * 128` bytes (= exact `bits` bits/weight when rows%32==0!).
    pub tiled_planes: Vec<u8>,
    /// Block scales `[n_row_tiles * n_blocks * 32]` stored per-tile so 32 rows' scales are contiguous!
    pub tiled_scales: Vec<f16>,
    /// Also keep row-major per-group masks for scalar comparison (`[rows * n_blocks * bits * 4]`, optional/separate).
    pub compile_time_ms: f64,
}

impl BitplaneMatrix {
    /// Compile an EXACT 4-bit bitplane matrix directly from `MatrixQ4` (100% lossless w.r.t. Q4_0!).
    pub fn compile_exact_q4(q4: &MatrixQ4) -> Self {
        let t0 = std::time::Instant::now();
        let rows = q4.rows;
        let cols = q4.cols;
        let bits = 4;
        let n_blocks = q4.n_blocks;
        let n_row_tiles = rows.div_ceil(32);
        let row_stride = n_blocks * Q4_BLOCK;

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
                    sc_dst[rr] = q4.scales[r * n_blocks + blk];
                    let q_blk = &q4.q_i8[r * row_stride + blk * 32..r * row_stride + (blk + 1) * 32];
                    for bp in 0..bits {
                        for gp in 0..4 {
                            let g0 = 2 * gp;
                            let g1 = 2 * gp + 1;
                            let mut m0 = 0u8;
                            let mut m1 = 0u8;
                            for i in 0..4 {
                                let b0 = ((q_blk[4 * g0 + i] as u8) >> bp) & 1;
                                let b1 = ((q_blk[4 * g1 + i] as u8) >> bp) & 1;
                                m0 |= b0 << i;
                                m1 |= b1 << i;
                            }
                            let idx = ((((rt * n_blocks + blk) * bits + bp) * 4 + gp) * 32) + rr;
                            tiled_planes[idx] = m0 | (m1 << 4);
                        }
                    }
                }
            }
        }

        Self {
            name: q4.name.clone(),
            rows,
            cols,
            bits,
            n_blocks,
            n_row_tiles,
            tiled_planes,
            tiled_scales,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    /// Compile an arbitrary b-bit (`b in {2, 3, 4}`) symmetric quantized bitplane matrix from FP32.
    pub fn compile_quantized(m: &MatrixF32, bits: usize) -> Self {
        assert!((2..=4).contains(&bits));
        let t0 = std::time::Instant::now();
        let rows = m.rows;
        let cols = m.cols;
        let n_blocks = cols.div_ceil(Q4_BLOCK);
        let n_row_tiles = rows.div_ceil(32);
        let qmax = ((1i32 << (bits - 1)) - 1) as f32;
        let qmin = -(1i32 << (bits - 1)) as f32;

        let mut tiled_planes = vec![0u8; n_row_tiles * n_blocks * bits * 4 * 32];
        let mut tiled_scales = vec![f16::ZERO; n_row_tiles * n_blocks * 32];

        for rt in 0..n_row_tiles {
            for blk in 0..n_blocks {
                let c0 = blk * Q4_BLOCK;
                let c1 = (c0 + Q4_BLOCK).min(cols);
                let sc_dst = &mut tiled_scales[(rt * n_blocks + blk) * 32..(rt * n_blocks + blk + 1) * 32];

                for rr in 0..32 {
                    let r = rt * 32 + rr;
                    if r >= rows {
                        continue;
                    }
                    let row = &m.data[r * cols..(r + 1) * cols];
                    let mut amax = 0.0f32;
                    for &v in &row[c0..c1] {
                        amax = amax.max(v.abs());
                    }
                    let d = f16::from_f32(if amax == 0.0 { 0.0 } else { amax / qmax });
                    sc_dst[rr] = d;
                    let df = d.to_f32();
                    let inv = if df == 0.0 { 0.0 } else { 1.0 / df };

                    let mut q_blk = [0i8; 32];
                    for k in 0..(c1 - c0) {
                        q_blk[k] = (row[c0 + k] * inv).round().clamp(qmin, qmax) as i8;
                    }

                    for bp in 0..bits {
                        for gp in 0..4 {
                            let g0 = 2 * gp;
                            let g1 = 2 * gp + 1;
                            let mut m0 = 0u8;
                            let mut m1 = 0u8;
                            for i in 0..4 {
                                let b0 = ((q_blk[4 * g0 + i] as u8) >> bp) & 1;
                                let b1 = ((q_blk[4 * g1 + i] as u8) >> bp) & 1;
                                m0 |= b0 << i;
                                m1 |= b1 << i;
                            }
                            let idx = ((((rt * n_blocks + blk) * bits + bp) * 4 + gp) * 32) + rr;
                            tiled_planes[idx] = m0 | (m1 << 4);
                        }
                    }
                }
            }
        }

        Self {
            name: format!("{}_q{bits}", m.name),
            rows,
            cols,
            bits,
            n_blocks,
            n_row_tiles,
            tiled_planes,
            tiled_scales,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.tiled_planes.len() + self.tiled_scales.len() * 2
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() * 8) as f64 / (self.rows * self.cols) as f64
    }
}

/// Exact Finite-Field (`F_P`, `P = 2^61 - 1`) Bitplane / Four-Russians Matrix compatible with
/// Latent0's `Q4Matrix` (`q4_g32`)!
///
/// Effective exact integer weight: `W_eff[r, 32*g + k] = m_{r,g} * q_{r,g,k}` where `q in [-8..=7]`.
/// By compiling `q` into 4 two's-complement bitplanes grouped in `g = 4` columns, we eliminate ALL
/// weight multiplications over `F_P`, replacing 32 field multiplies per group with 8×4 = 32 LUT
/// additions + 3 bit-shifts + 1 multiply by `m_{r,g}`!
#[derive(Clone, Debug)]
pub struct BitplaneFpMatrix {
    pub rows: usize,
    pub cols: usize,
    pub n_groups: usize, // cols.div_ceil(32)
    /// Per row, per 32-col group, 4 bitplanes, 8 nibbles (packed into 4 bytes):
    /// `[rows * n_groups * 4 * 4]` = 16 bytes per 32 weights (identical to Q4!).
    pub planes: Vec<u8>,
    /// Exact integer group scales `m_{r,g} in [0..=4095]`: `[rows * n_groups]`.
    pub scales: Vec<u16>,
}

impl BitplaneFpMatrix {
    pub fn from_latent0_q4(q4: &latent0_kernel::Q4Matrix) -> Self {
        let rows = q4.rows;
        let cols = q4.cols;
        let n_groups = cols.div_ceil(32);
        let mut planes = vec![0u8; rows * n_groups * 16];
        let mut scales = vec![0u16; rows * n_groups];

        for r in 0..rows {
            for g in 0..n_groups {
                scales[r * n_groups + g] = q4.group_scale(r, g);
                let mut q_blk = [0i8; 32];
                for k in 0..32 {
                    let c = g * 32 + k;
                    if c < cols {
                        q_blk[k] = q4.get_q(r, c);
                    }
                }
                let dst = &mut planes[(r * n_groups + g) * 16..(r * n_groups + g + 1) * 16];
                for bp in 0..4 {
                    for gp in 0..4 {
                        let g0 = 2 * gp;
                        let g1 = 2 * gp + 1;
                        let mut m0 = 0u8;
                        let mut m1 = 0u8;
                        for i in 0..4 {
                            m0 |= (((q_blk[4 * g0 + i] as u8) >> bp) & 1) << i;
                            m1 |= (((q_blk[4 * g1 + i] as u8) >> bp) & 1) << i;
                        }
                        dst[bp * 4 + gp] = m0 | (m1 << 4);
                    }
                }
            }
        }
        Self {
            rows,
            cols,
            n_groups,
            planes,
            scales,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.planes.len() + self.scales.len() * 2
    }
}
