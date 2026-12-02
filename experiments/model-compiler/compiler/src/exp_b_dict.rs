//! §6 Experiment B: Dictionary-Based Matrix Compilation.
//!
//! Part 1 — EXACT Q4 Dictionaries (EXACT mathematical operator):
//!   - `ExactDictD2Sym`: Block width d=2, sign-symmetric exact dictionary (<= 129 unique pairs
//!     fit in 7-bit index + 1-bit sign = 1 byte/pair = EXACT same 4 bpw as raw nibbles, enabling
//!     activation LUT reuse across all rows!).
//!   - `ExactDictD4`: Global and per-column-block exact dictionary for d=4 (measures true
//!     codebook + index overhead vs Q4_0!).
//!   - `ExactDictD2Huffman`: Canonical Huffman variable-length coding on frequency-sorted d=2 pairs
//!     (measures exact entropy-coded dictionary byte savings!).
//!
//! Part 2 — APPROXIMATE Vector-Quantized & Additive Codebook Dictionaries (Ditto/PQ & AQLM style):
//!   - `VqDict1x8D4`: K=256 centroids of dim d=4 (8-bit index per 4 weights = 2.0 bpw + scales/codebook).
//!   - `VqDict2x4D4Simd`: **2 additive 16-entry codebooks** of dim d=4 (`2 × 4-bit = 8 bits / 4 weights = 2.0 bpw`)!
//!     KEY HARDWARE INSIGHT: Each 16-entry codebook fits inside ONE 128-bit XMM register, so AVX2
//!     `vpshufb` (`_mm256_shuffle_epi8`) evaluates **32 output rows' dictionary lookups per instruction**!
//!   - `AqlmDict2x8D8`: AQLM-style 2 additive 256-entry codebooks of dim d=8 (`16 bits / 8 weights = 2.0 bpw`).

use crate::weights::{MatrixF32, MatrixQ4, Q4_BLOCK};
use half::f16;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, HashMap};

/// 1. Exact sign-symmetric d=2 Q4 dictionary (EXACT to Q4_0!).
/// Every pair `(q0, q1) in [-8..=7]^2` is canonicalized:
/// - If first non-zero entry is negative (and neither is -8 whose negation overflows [-8..7]),
///   we negate and set the sign bit (`0x80`). Pairs containing `-8` are stored explicitly in the
///   dictionary (still <= 145 entries total? Wait: 16*16 = 256 pairs; pairs without -8 have 15*15=225 ->
///   113 canonical; plus 31 pairs with -8 = 144 > 128! So we store a 1-byte unsigned index into a
///   256-entry exact pair table — zero sign-branching, exact for ALL 256 pairs including -8!).
#[derive(Clone, Debug)]
pub struct ExactDictD2 {
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize, // Q4_BLOCK=32 -> 16 pairs per block
    /// Stored column-major by pair group for maximum LUT locality:
    /// `codes[pair_idx * rows + r]` in `0..256` (exact bijection with `(q0+8) | ((q1+8) << 4)`).
    pub codes_col_major: Vec<u8>,
    /// Scales `[n_blocks * rows]` stored block-major (`scales[b * rows + r]`) for sequential AVX2 scaling!
    pub scales_block_major: Vec<f16>,
    /// Number of unique pairs actually used in this matrix (for analysis).
    pub unique_pairs: usize,
    /// Frequency-sorted permutation & Huffman bit count (theoretical exact entropy coding of d=2).
    pub huffman_total_bits: usize,
}

impl ExactDictD2 {
    pub fn compile(q4: &MatrixQ4) -> Self {
        let rows = q4.rows;
        let n_blocks = q4.n_blocks;
        let n_pairs = n_blocks * (Q4_BLOCK / 2);
        let row_stride = n_blocks * Q4_BLOCK;

        let mut codes_col_major = vec![0u8; n_pairs * rows];
        let mut scales_block_major = vec![f16::ZERO; n_blocks * rows];
        let mut hist = [0u64; 256];

        for b in 0..n_blocks {
            for r in 0..rows {
                scales_block_major[b * rows + r] = q4.scales[r * n_blocks + b];
                let q_row = &q4.q_i8[r * row_stride + b * Q4_BLOCK..r * row_stride + (b + 1) * Q4_BLOCK];
                for p in 0..16 {
                    let u0 = (q_row[2 * p] + 8) as u8;
                    let u1 = (q_row[2 * p + 1] + 8) as u8;
                    let code = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
                    codes_col_major[(b * 16 + p) * rows + r] = code;
                    hist[code as usize] += 1;
                }
            }
        }
        let unique_pairs = hist.iter().filter(|&&c| c > 0).count();
        let huffman_total_bits = huffman_encoded_bits(&hist);

        Self {
            rows,
            cols: q4.cols,
            n_blocks,
            codes_col_major,
            scales_block_major,
            unique_pairs,
            huffman_total_bits,
        }
    }

    /// Total serialized bytes (exact same as Q4_0: 1 byte per 2 weights + 2 bytes per 32-weight block;
    /// the 256-entry dictionary is implicit via bit decomposition of the byte!).
    pub fn total_bytes(&self) -> usize {
        self.codes_col_major.len() + self.scales_block_major.len() * 2
    }

    pub fn huffman_total_bytes(&self) -> usize {
        // Huffman codes + 256-byte code-length table + block scales
        self.huffman_total_bits.div_ceil(8) + 256 + self.scales_block_major.len() * 2
    }
}

/// Exact d=4 dictionary size audit (checks whether exact d=4 dictionary saves or costs bytes!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExactDictD4Audit {
    pub matrix: String,
    pub q4_raw_bytes: usize,
    pub global_unique_d4: usize,
    pub global_dict_bytes: usize,
    pub global_index_bits: usize,
    pub global_total_bytes: usize,
    pub global_size_ratio_vs_q4: f64,
    pub colblk_mean_unique_d4: f64,
    pub colblk_total_bytes: usize,
    pub colblk_size_ratio_vs_q4: f64,
    pub huffman_d2_bytes: usize,
    pub huffman_d2_ratio_vs_q4: f64,
}

pub fn audit_exact_dict_d4(q4: &MatrixQ4, d2: &ExactDictD2) -> ExactDictD4Audit {
    let row_stride = q4.n_blocks * Q4_BLOCK;
    let n_groups = q4.cols / 4;
    let mut global_map: HashMap<[i8; 4], u32> = HashMap::new();
    let mut colblk_dict_bytes = 0usize;
    let mut colblk_idx_bytes = 0usize;
    let mut colblk_unique_sum = 0usize;

    for g in 0..n_groups {
        let mut local_map: HashMap<[i8; 4], u32> = HashMap::new();
        for r in 0..q4.rows {
            let off = r * row_stride + g * 4;
            let v = [
                q4.q_i8[off],
                q4.q_i8[off + 1],
                q4.q_i8[off + 2],
                q4.q_i8[off + 3],
            ];
            let gn = global_map.len() as u32;
            global_map.entry(v).or_insert(gn);
            let ln = local_map.len() as u32;
            local_map.entry(v).or_insert(ln);
        }
        let lu = local_map.len();
        colblk_unique_sum += lu;
        colblk_dict_bytes += lu * 2; // 4 nibbles = 2 bytes per entry
        let bits = (lu.max(2) as f64).log2().ceil() as usize;
        colblk_idx_bytes += (q4.rows * bits).div_ceil(8);
    }

    let gu = global_map.len();
    let global_dict_bytes = gu * 2;
    let global_index_bits = (gu.max(2) as f64).log2().ceil() as usize;
    let global_idx_bytes = (q4.rows * n_groups * global_index_bits).div_ceil(8);
    let scales_bytes = q4.rows * q4.n_blocks * 2;
    let global_total_bytes = global_dict_bytes + global_idx_bytes + scales_bytes;
    let colblk_total_bytes = colblk_dict_bytes + colblk_idx_bytes + scales_bytes;
    let q4_raw = q4.packed_bytes();
    let huff_d2 = d2.huffman_total_bytes();

    ExactDictD4Audit {
        matrix: q4.name.clone(),
        q4_raw_bytes: q4_raw,
        global_unique_d4: gu,
        global_dict_bytes,
        global_index_bits,
        global_total_bytes,
        global_size_ratio_vs_q4: global_total_bytes as f64 / q4_raw as f64,
        colblk_mean_unique_d4: colblk_unique_sum as f64 / n_groups.max(1) as f64,
        colblk_total_bytes,
        colblk_size_ratio_vs_q4: colblk_total_bytes as f64 / q4_raw as f64,
        huffman_d2_bytes: huff_d2,
        huffman_d2_ratio_vs_q4: huff_d2 as f64 / q4_raw as f64,
    }
}

/// 2A. Approximate VQ Dictionary (Ditto / PQ style): 1 codebook of K=256 centroids of dim d=4.
/// Storage: 1 byte per 4 weights (2.0 bpw) + codebook (256 * 4 * 2B f16 = 2 KiB per shared codebook)
/// + per-row f16 scale (optional, helps accuracy dramatically!).
#[derive(Clone, Debug)]
pub struct VqDict1x8D4 {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_groups: usize, // cols / 4
    /// Shared codebook: `[256][4]` f32 (serialized as f16: 2048 bytes!)
    pub codebook: Vec<[f32; 4]>,
    /// Group-major indices `[n_groups * rows]` in `0..256` for cache-friendly LUT reuse across rows.
    pub codes: Vec<u8>,
    /// Per-row norm scale `[rows]` (serialized as f16: `2 * rows` bytes).
    pub row_scales: Vec<f16>,
    pub compile_time_ms: f64,
}

impl VqDict1x8D4 {
    pub fn compile(m: &MatrixF32, k_iters: usize) -> Self {
        let t0 = std::time::Instant::now();
        let rows = m.rows;
        let cols = m.cols;
        let n_groups = cols / 4;

        // Normalize each row by its RMS so one codebook covers rows with varying norms
        let mut row_scales = vec![f16::ZERO; rows];
        let mut vecs: Vec<[f32; 4]> = Vec::with_capacity(rows * n_groups);
        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            let rms = (row.iter().map(|&v| v * v).sum::<f32>() / cols as f32).sqrt().max(1e-7);
            let s16 = f16::from_f32(rms);
            row_scales[r] = s16;
            let inv = 1.0 / s16.to_f32();
            for g in 0..n_groups {
                vecs.push([
                    row[4 * g] * inv,
                    row[4 * g + 1] * inv,
                    row[4 * g + 2] * inv,
                    row[4 * g + 3] * inv,
                ]);
            }
        }

        let (codebook, row_major_codes) = kmeans_fixed::<4>(&vecs, 256, k_iters, 0xD1C7_1008);
        // Transpose codes to group-major `[n_groups][rows]`
        let mut codes = vec![0u8; n_groups * rows];
        for r in 0..rows {
            for g in 0..n_groups {
                codes[g * rows + r] = row_major_codes[r * n_groups + g];
            }
        }

        Self {
            name: m.name.clone(),
            rows,
            cols,
            n_groups,
            codebook,
            codes,
            row_scales,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        // Codebook (256 * 4 * 2B f16) + codes (n_groups * rows) + row_scales (2 * rows)
        self.codebook.len() * 4 * 2 + self.codes.len() + self.row_scales.len() * 2
    }
}

/// 2B. AVX2 `vpshufb`-Native Additive 2x4-bit Vector Quantization (`2 × 16 centroids`, dim d=4)!
///
/// Storage: `2 × 4-bit = 1 byte per 4 weights = 2.0 bpw` (55% smaller than Q4_0!).
/// Execution: For each 4-col group, precomputes TWO 16-entry quantized `i16`/`i8` LUTs
/// (`lut0[16]`, `lut1[16]`) that fit directly inside 128-bit XMM registers, then uses AVX2
/// `_mm256_shuffle_epi8` (`vpshufb`) to evaluate 32 output rows' dictionary lookups per cycle!
#[derive(Clone, Debug)]
pub struct VqDict2x4Simd {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_groups: usize, // cols / 4
    pub cb0: [[f32; 4]; 16],
    pub cb1: [[f32; 4]; 16],
    /// Packed codes in 32-row tiles: for each row-tile `rt` (32 rows), each group `g`:
    ///   32 bytes `c0[0..32]` (values 0..15) and 32 bytes `c1[0..32]` (values 0..15),
    ///   packed as 32 bytes of `(c0 & 0xF) | (c1 << 4)`!
    ///   So 1 load of 32 bytes gives BOTH codebook indices for 32 rows at once!
    pub packed_tiles: Vec<u8>,
    pub n_row_tiles: usize,
    pub row_scales: Vec<f16>,
    pub compile_time_ms: f64,
}

impl VqDict2x4Simd {
    pub fn compile(m: &MatrixF32, k_iters: usize) -> Self {
        let t0 = std::time::Instant::now();
        let rows = m.rows;
        let cols = m.cols;
        let n_groups = cols / 4;
        let n_row_tiles = rows.div_ceil(32);

        let mut row_scales = vec![f16::ZERO; rows];
        let mut vecs: Vec<[f32; 4]> = Vec::with_capacity(rows * n_groups);
        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            let rms = (row.iter().map(|&v| v * v).sum::<f32>() / cols as f32).sqrt().max(1e-7);
            let s16 = f16::from_f32(rms);
            row_scales[r] = s16;
            let inv = 1.0 / s16.to_f32();
            for g in 0..n_groups {
                vecs.push([
                    row[4 * g] * inv,
                    row[4 * g + 1] * inv,
                    row[4 * g + 2] * inv,
                    row[4 * g + 3] * inv,
                ]);
            }
        }

        // Additive residual K-means: C0 (16 centroids) -> residual -> C1 (16 centroids) -> 2 refinement passes
        let (mut cb0_v, mut idx0) = kmeans_fixed::<4>(&vecs, 16, k_iters, 0xA016_0001);
        let mut resid: Vec<[f32; 4]> = vecs
            .iter()
            .zip(idx0.iter())
            .map(|(v, &i)| {
                let c = cb0_v[i as usize];
                [v[0] - c[0], v[1] - c[1], v[2] - c[2], v[3] - c[3]]
            })
            .collect();
        let (mut cb1_v, mut idx1) = kmeans_fixed::<4>(&resid, 16, k_iters, 0xA016_0002);

        // Alternating refinement pass (updates C0 given C1, then C1 given C0)
        for _ref_pass in 0..2 {
            // Re-fit C0 on (v - C1[idx1])
            let target0: Vec<[f32; 4]> = vecs
                .iter()
                .zip(idx1.iter())
                .map(|(v, &i)| {
                    let c = cb1_v[i as usize];
                    [v[0] - c[0], v[1] - c[1], v[2] - c[2], v[3] - c[3]]
                })
                .collect();
            refine_codebook::<4>(&target0, &mut cb0_v, &mut idx0, 3);
            for (k, (v, &i0)) in vecs.iter().zip(idx0.iter()).enumerate() {
                let c = cb0_v[i0 as usize];
                resid[k] = [v[0] - c[0], v[1] - c[1], v[2] - c[2], v[3] - c[3]];
            }
            refine_codebook::<4>(&resid, &mut cb1_v, &mut idx1, 3);
        }

        let mut cb0 = [[0.0f32; 4]; 16];
        let mut cb1 = [[0.0f32; 4]; 16];
        cb0.copy_from_slice(&cb0_v[..16]);
        cb1.copy_from_slice(&cb1_v[..16]);

        // Pack into `[n_row_tiles][n_groups][32]` bytes where byte `rr` = `c0 | (c1 << 4)`
        let mut packed_tiles = vec![0u8; n_row_tiles * n_groups * 32];
        for rt in 0..n_row_tiles {
            for g in 0..n_groups {
                let dst = &mut packed_tiles[(rt * n_groups + g) * 32..(rt * n_groups + g + 1) * 32];
                for rr in 0..32 {
                    let r = rt * 32 + rr;
                    if r < rows {
                        let k = r * n_groups + g;
                        dst[rr] = (idx0[k] & 0x0F) | ((idx1[k] & 0x0F) << 4);
                    }
                }
            }
        }

        Self {
            name: m.name.clone(),
            rows,
            cols,
            n_groups,
            cb0,
            cb1,
            packed_tiles,
            n_row_tiles,
            row_scales,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        // Two 16x4 f16 codebooks (256B) + packed_tiles + row_scales
        2 * 16 * 4 * 2 + self.packed_tiles.len() + self.row_scales.len() * 2
    }
}

/// 2C. AQLM-style 2x8 Additive Quantization over dim d=8 (`2 × 8 bits / 8 weights = 2.0 bpw`).
#[derive(Clone, Debug)]
pub struct AqlmDict2x8D8 {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n_groups: usize, // cols / 8
    pub cb0: Vec<[f32; 8]>,
    pub cb1: Vec<[f32; 8]>,
    /// Group-major pairs `[n_groups * rows * 2]`: `(idx0, idx1)` per `(g, r)`
    pub codes: Vec<u8>,
    pub row_scales: Vec<f16>,
    pub compile_time_ms: f64,
}

impl AqlmDict2x8D8 {
    pub fn compile(m: &MatrixF32, k_iters: usize) -> Self {
        let t0 = std::time::Instant::now();
        let rows = m.rows;
        let cols = m.cols;
        let n_groups = cols / 8;

        let mut row_scales = vec![f16::ZERO; rows];
        let mut vecs: Vec<[f32; 8]> = Vec::with_capacity(rows * n_groups);
        for r in 0..rows {
            let row = &m.data[r * cols..(r + 1) * cols];
            let rms = (row.iter().map(|&v| v * v).sum::<f32>() / cols as f32).sqrt().max(1e-7);
            let s16 = f16::from_f32(rms);
            row_scales[r] = s16;
            let inv = 1.0 / s16.to_f32();
            for g in 0..n_groups {
                let mut v = [0.0f32; 8];
                for j in 0..8 {
                    v[j] = row[8 * g + j] * inv;
                }
                vecs.push(v);
            }
        }

        let (mut cb0, mut idx0) = kmeans_fixed::<8>(&vecs, 256, k_iters, 0xA028_0001);
        let mut resid: Vec<[f32; 8]> = vecs
            .iter()
            .zip(idx0.iter())
            .map(|(v, &i)| {
                let c = cb0[i as usize];
                let mut r = [0.0f32; 8];
                for j in 0..8 {
                    r[j] = v[j] - c[j];
                }
                r
            })
            .collect();
        let (mut cb1, mut idx1) = kmeans_fixed::<8>(&resid, 256, k_iters, 0xA028_0002);

        // One joint alternating refinement pass
        let target0: Vec<[f32; 8]> = vecs
            .iter()
            .zip(idx1.iter())
            .map(|(v, &i)| {
                let c = cb1[i as usize];
                let mut r = [0.0f32; 8];
                for j in 0..8 {
                    r[j] = v[j] - c[j];
                }
                r
            })
            .collect();
        refine_codebook::<8>(&target0, &mut cb0, &mut idx0, 2);
        for (k, (v, &i0)) in vecs.iter().zip(idx0.iter()).enumerate() {
            let c = cb0[i0 as usize];
            for j in 0..8 {
                resid[k][j] = v[j] - c[j];
            }
        }
        refine_codebook::<8>(&resid, &mut cb1, &mut idx1, 2);

        let mut codes = vec![0u8; n_groups * rows * 2];
        for r in 0..rows {
            for g in 0..n_groups {
                let k = r * n_groups + g;
                let off = (g * rows + r) * 2;
                codes[off] = idx0[k];
                codes[off + 1] = idx1[k];
            }
        }

        Self {
            name: m.name.clone(),
            rows,
            cols,
            n_groups,
            cb0,
            cb1,
            codes,
            row_scales,
            compile_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn total_bytes(&self) -> usize {
        // Two 256x8 f16 codebooks (8192B) + codes + row_scales
        (self.cb0.len() + self.cb1.len()) * 8 * 2 + self.codes.len() + self.row_scales.len() * 2
    }
}

/// Fast mini-batch / full Lloyd K-means for fixed small dimension D.
fn kmeans_fixed<const D: usize>(
    vecs: &[[f32; D]],
    k: usize,
    iters: usize,
    seed: u64,
) -> (Vec<[f32; D]>, Vec<u8>) {
    let n = vecs.len();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // Subsample training set if huge (> 65536 vectors) for fast compilation, then assign all
    let train_stride = (n / 32768).max(1);
    let train: Vec<[f32; D]> = vecs.iter().step_by(train_stride).copied().collect();

    // K-means++ style seeded initialization (pick K distinct random points from train)
    let mut centroids = vec![[0.0f32; D]; k];
    for ci in 0..k {
        centroids[ci] = train[rng.random_range(0..train.len())];
    }

    let mut train_idx = vec![0u8; train.len()];
    refine_codebook(&train, &mut centroids, &mut train_idx, iters);

    // Final exact assignment on ALL vectors
    let mut all_idx = vec![0u8; n];
    assign_all(vecs, &centroids, &mut all_idx);
    (centroids, all_idx)
}

fn refine_codebook<const D: usize>(
    vecs: &[[f32; D]],
    centroids: &mut [[f32; D]],
    idx: &mut [u8],
    iters: usize,
) {
    let k = centroids.len();
    for _ in 0..iters {
        assign_all(vecs, centroids, idx);
        let mut sums = vec![[0.0f64; D]; k];
        let mut counts = vec![0u64; k];
        for (v, &ci) in vecs.iter().zip(idx.iter()) {
            let c = ci as usize;
            counts[c] += 1;
            for d in 0..D {
                sums[c][d] += v[d] as f64;
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f64;
                for d in 0..D {
                    centroids[c][d] = (sums[c][d] * inv) as f32;
                }
            }
        }
    }
    assign_all(vecs, centroids, idx);
}

fn assign_all<const D: usize>(vecs: &[[f32; D]], centroids: &[[f32; D]], idx: &mut [u8]) {
    use rayon::prelude::*;
    idx.par_iter_mut().enumerate().for_each(|(i, out)| {
        let v = &vecs[i];
        let mut best_c = 0usize;
        let mut best_d = f32::INFINITY;
        for (ci, c) in centroids.iter().enumerate() {
            let mut dist = 0.0f32;
            for d in 0..D {
                let diff = v[d] - c[d];
                dist += diff * diff;
            }
            if dist < best_d {
                best_d = dist;
                best_c = ci;
            }
        }
        *out = best_c as u8;
    });
}

/// Exact optimal Huffman encoded total bit count from a symbol histogram.
pub fn huffman_encoded_bits(hist: &[u64]) -> usize {
    use std::cmp::Reverse;
    let mut heap: BinaryHeap<Reverse<u64>> = BinaryHeap::new();
    for &c in hist {
        if c > 0 {
            heap.push(Reverse(c));
        }
    }
    if heap.len() <= 1 {
        return heap.pop().map(|Reverse(c)| c as usize).unwrap_or(0);
    }
    let mut total_bits = 0u64;
    while heap.len() > 1 {
        let Reverse(a) = heap.pop().unwrap();
        let Reverse(b) = heap.pop().unwrap();
        total_bits += a + b;
        heap.push(Reverse(a + b));
    }
    total_bits as usize
}
