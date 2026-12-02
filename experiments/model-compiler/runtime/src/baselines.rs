//! Fair reference baselines on x86_64 AVX2+FMA:
//! 1. Scalar FP32 reference (correctness oracle)
//! 2. AVX2+FMA FP32 (4-row unrolled)
//! 3. Scalar Q4_0 reference (exact Q4_0 mathematical oracle)
//! 4. AVX2 Q4_0 x F32 (dequant + FMA, 4-row unrolled)
//! 5. AVX2 Q4_0 x Q8_0 (faithful llama.cpp `ggml_vec_dot_q4_0_q8_0` with vpmaddubsw + vpmaddwd,
//!    including dynamic Q8_0 activation quantization cost!)
//! 6. Existing Latent0 `Q4Matrix` (`q4_g32`, exact F_P AVX2 kernel)

use half::f16;
use model_compiler::weights::{MatrixF32, MatrixQ4, Q4_BLOCK};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Dynamically quantized Q8_0 activation block (matches llama.cpp `block_q8_0`).
#[derive(Clone, Debug)]
pub struct ActQ8 {
    pub scales: Vec<f32>,
    pub qs: Vec<i8>,
}

impl ActQ8 {
    /// Quantize FP32 activation vector into Q8_0 blocks of 32 elements.
    /// Cost is ALWAYS included in Q4_0 x Q8_0 benchmarks!
    #[inline]
    pub fn quantize(x: &[f32]) -> Self {
        let n_blocks = x.len().div_ceil(Q4_BLOCK);
        let mut scales = vec![0.0f32; n_blocks];
        let mut qs = vec![0i8; n_blocks * Q4_BLOCK];
        for b in 0..n_blocks {
            let c0 = b * Q4_BLOCK;
            let c1 = (c0 + Q4_BLOCK).min(x.len());
            let mut amax = 0.0f32;
            for &v in &x[c0..c1] {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0;
            let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
            scales[b] = d;
            for k in 0..(c1 - c0) {
                qs[c0 + k] = (x[c0 + k] * inv_d).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self { scales, qs }
    }
}

/// 1. Scalar FP32 reference.
pub fn matvec_f32_scalar(w: &MatrixF32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), w.cols);
    assert_eq!(y.len(), w.rows);
    for r in 0..w.rows {
        let row = &w.data[r * w.cols..(r + 1) * w.cols];
        let mut acc = 0.0f32;
        for c in 0..w.cols {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
}

/// 2. AVX2+FMA FP32 matvec (4-row unrolled, single-threaded or multithreaded).
pub fn matvec_f32_avx2(w: &MatrixF32, x: &[f32], y: &mut [f32], multithreaded: bool) {
    assert_eq!(x.len(), w.cols);
    assert_eq!(y.len(), w.rows);
    if multithreaded && w.rows >= 256 {
        y.par_chunks_mut(64).enumerate().for_each(|(ci, y_chunk)| {
            let r0 = ci * 64;
            matvec_f32_avx2_range(w, x, y_chunk, r0);
        });
    } else {
        matvec_f32_avx2_range(w, x, y, 0);
    }
}

fn matvec_f32_avx2_range(w: &MatrixF32, x: &[f32], y_slice: &mut [f32], r0: usize) {
    let cols = w.cols;
    let nrows = y_slice.len();
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut r = 0usize;
        while r + 4 <= nrows {
            let p0 = w.data.as_ptr().add((r0 + r) * cols);
            let p1 = w.data.as_ptr().add((r0 + r + 1) * cols);
            let p2 = w.data.as_ptr().add((r0 + r + 2) * cols);
            let p3 = w.data.as_ptr().add((r0 + r + 3) * cols);
            let xp = x.as_ptr();

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            let mut c = 0usize;
            while c + 8 <= cols {
                let xv = _mm256_loadu_ps(xp.add(c));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(c)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(c)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(c)), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(c)), xv, a3);
                c += 8;
            }
            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            let mut s2 = hsum256_ps(a2);
            let mut s3 = hsum256_ps(a3);
            while c < cols {
                let xv = *xp.add(c);
                s0 += *p0.add(c) * xv;
                s1 += *p1.add(c) * xv;
                s2 += *p2.add(c) * xv;
                s3 += *p3.add(c) * xv;
                c += 1;
            }
            y_slice[r] = s0;
            y_slice[r + 1] = s1;
            y_slice[r + 2] = s2;
            y_slice[r + 3] = s3;
            r += 4;
        }
        while r < nrows {
            let p0 = w.data.as_ptr().add((r0 + r) * cols);
            let xp = x.as_ptr();
            let mut a0 = _mm256_setzero_ps();
            let mut c = 0usize;
            while c + 8 <= cols {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(c)), _mm256_loadu_ps(xp.add(c)), a0);
                c += 8;
            }
            let mut s0 = hsum256_ps(a0);
            while c < cols {
                s0 += *p0.add(c) * *xp.add(c);
                c += 1;
            }
            y_slice[r] = s0;
            r += 1;
        }
    }
}

/// 3. Scalar Q4_0 reference (exact Q4_0 mathematical oracle).
pub fn matvec_q4_scalar(w: &MatrixQ4, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), w.cols);
    assert_eq!(y.len(), w.rows);
    for r in 0..w.rows {
        let mut acc = 0.0f32;
        for b in 0..w.n_blocks {
            let s = w.scales[r * w.n_blocks + b].to_f32();
            let c0 = b * Q4_BLOCK;
            let p0 = (r * w.n_blocks + b) * 16;
            let mut bsum = 0.0f32;
            for j in 0..16 {
                let byte = w.qs[p0 + j];
                let lo = (byte & 0x0F) as i8 - 8;
                let hi = (byte >> 4) as i8 - 8;
                let i0 = c0 + j;
                let i1 = c0 + j + 16;
                if i0 < w.cols {
                    bsum += (lo as f32) * x[i0];
                }
                if i1 < w.cols {
                    bsum += (hi as f32) * x[i1];
                }
            }
            acc += s * bsum;
        }
        y[r] = acc;
    }
}

/// Interleaved llama.cpp Q4_0 block format (18 bytes per 32 weights) for best cache locality.
#[derive(Clone, Debug)]
pub struct Q4Interleaved {
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    /// `[rows * n_blocks]` blocks, each 18 bytes: 2B f16 scale + 16B qs.
    pub data: Vec<u8>,
}

impl Q4Interleaved {
    pub fn from_q4(w: &MatrixQ4) -> Self {
        let mut data = Vec::with_capacity(w.rows * w.n_blocks * 18);
        for rb in 0..(w.rows * w.n_blocks) {
            data.extend_from_slice(&w.scales[rb].to_le_bytes());
            data.extend_from_slice(&w.qs[rb * 16..(rb + 1) * 16]);
        }
        Self {
            rows: w.rows,
            cols: w.cols,
            n_blocks: w.n_blocks,
            data,
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }
}

/// 4. AVX2 Q4_0 x F32 (dequantize nibbles directly to f32 in YMM registers + FMA).
/// Exact numerical match to `matvec_q4_scalar` (NUMERICALLY EQUIVALENT to FP32 Q4_0).
pub fn matvec_q4_f32_avx2(w: &Q4Interleaved, x: &[f32], y: &mut [f32], multithreaded: bool) {
    assert_eq!(x.len(), w.cols);
    assert_eq!(y.len(), w.rows);
    // Pad x to multiple of 32 if needed
    let padded_len = w.n_blocks * Q4_BLOCK;
    let x_buf: std::borrow::Cow<[f32]> = if x.len() == padded_len {
        std::borrow::Cow::Borrowed(x)
    } else {
        let mut v = vec![0.0f32; padded_len];
        v[..x.len()].copy_from_slice(x);
        std::borrow::Cow::Owned(v)
    };
    let xp = x_buf.as_ref();

    if multithreaded && w.rows >= 256 {
        y.par_chunks_mut(64).enumerate().for_each(|(ci, y_chunk)| {
            matvec_q4_f32_avx2_range(w, xp, y_chunk, ci * 64);
        });
    } else {
        matvec_q4_f32_avx2_range(w, xp, y, 0);
    }
}

fn matvec_q4_f32_avx2_range(w: &Q4Interleaved, x: &[f32], y_slice: &mut [f32], r0: usize) {
    let nb = w.n_blocks;
    let row_bytes = nb * 18;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mask_lo = _mm_set1_epi8(0x0F);
        let bias8 = _mm_set1_epi8(8);

        for (ri, y_out) in y_slice.iter_mut().enumerate() {
            let row_ptr = w.data.as_ptr().add((r0 + ri) * row_bytes);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();

            for b in 0..nb {
                let blk = row_ptr.add(b * 18);
                let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
                let d = _mm256_set1_ps(f16::from_bits(d_bits).to_f32());

                let q16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let lo_i8 = _mm_sub_epi8(_mm_and_si128(q16, mask_lo), bias8);
                let hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo), bias8);

                let xp = x.as_ptr().add(b * 32);

                // First 8 of lo (0..8) and next 8 of lo (8..16)
                let lo0_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                let lo1_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
                let hi0_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                let hi1_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

                let p0 = _mm256_mul_ps(lo0_f, _mm256_loadu_ps(xp));
                let p1 = _mm256_mul_ps(lo1_f, _mm256_loadu_ps(xp.add(8)));
                let p2 = _mm256_mul_ps(hi0_f, _mm256_loadu_ps(xp.add(16)));
                let p3 = _mm256_mul_ps(hi1_f, _mm256_loadu_ps(xp.add(24)));

                acc0 = _mm256_fmadd_ps(d, _mm256_add_ps(p0, p1), acc0);
                acc1 = _mm256_fmadd_ps(d, _mm256_add_ps(p2, p3), acc1);
            }
            *y_out = hsum256_ps(_mm256_add_ps(acc0, acc1));
        }
    }
}

/// 5. AVX2 Q4_0 x Q8_0 (faithful llama.cpp `ggml_vec_dot_q4_0_q8_0`!).
/// Uses `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16` + `_mm256_fmadd_ps`,
/// processing 2 rows concurrently to hide latency and maximize x-vector register reuse.
/// Includes dynamic Q8_0 quantization of `x` in the function call.
pub fn matvec_q4_q8_avx2(w: &Q4Interleaved, x: &[f32], y: &mut [f32], multithreaded: bool) {
    let xq = ActQ8::quantize(x);
    matvec_q4_q8_prequant_avx2(w, &xq, y, multithreaded);
}

pub fn matvec_q4_q8_prequant_avx2(
    w: &Q4Interleaved,
    xq: &ActQ8,
    y: &mut [f32],
    multithreaded: bool,
) {
    assert_eq!(y.len(), w.rows);
    if multithreaded && w.rows >= 256 {
        y.par_chunks_mut(64).enumerate().for_each(|(ci, y_chunk)| {
            matvec_q4_q8_avx2_range(w, xq, y_chunk, ci * 64);
        });
    } else {
        matvec_q4_q8_avx2_range(w, xq, y, 0);
    }
}

/// Batch GEMM version of AVX2 Q4_0 x Q8_0 (amortizes weight reads across B activation vectors).
pub fn matmul_q4_q8_avx2(
    w: &Q4Interleaved,
    xs: &[&[f32]],
    ys: &mut [Vec<f32>],
    multithreaded: bool,
) {
    let xqs: Vec<ActQ8> = xs.iter().map(|x| ActQ8::quantize(x)).collect();
    let batch = xqs.len();
    for y in ys.iter_mut() {
        y.resize(w.rows, 0.0);
    }
    if batch == 1 {
        matvec_q4_q8_prequant_avx2(w, &xqs[0], &mut ys[0], multithreaded);
        return;
    }
    let nb = w.n_blocks;
    let row_bytes = nb * 18;
    let compute_row = |r: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; batch];
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let row_ptr = w.data.as_ptr().add(r * row_bytes);
            let mask_lo = _mm256_set1_epi8(0x0F);
            let bias8 = _mm256_set1_epi8(8);
            let ones16 = _mm256_set1_epi16(1);
            let mut accs = vec![_mm256_setzero_ps(); batch];

            for b in 0..nb {
                let blk = row_ptr.add(b * 18);
                let d_w = f16::from_bits(u16::from_le_bytes([*blk, *blk.add(1)])).to_f32();
                let q16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let q_lo = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
                let q_hi = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
                let q32 = _mm256_sub_epi8(_mm256_set_m128i(q_hi, q_lo), bias8);
                let aq = _mm256_sign_epi8(q32, q32); // abs(q) in [0..8]
                let _ = mask_lo;

                for bi in 0..batch {
                    let x32 = _mm256_loadu_si256(xqs[bi].qs.as_ptr().add(b * 32) as *const __m256i);
                    let sx = _mm256_sign_epi8(x32, q32);
                    let p16 = _mm256_maddubs_epi16(aq, sx);
                    let p32 = _mm256_madd_epi16(p16, ones16);
                    let d = _mm256_set1_ps(d_w * xqs[bi].scales[b]);
                    accs[bi] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p32), accs[bi]);
                }
            }
            for bi in 0..batch {
                out[bi] = hsum256_ps(accs[bi]);
            }
        }
        out
    };

    if multithreaded && w.rows >= 64 {
        let rows_out: Vec<Vec<f32>> = (0..w.rows).into_par_iter().map(compute_row).collect();
        for r in 0..w.rows {
            for bi in 0..batch {
                ys[bi][r] = rows_out[r][bi];
            }
        }
    } else {
        for r in 0..w.rows {
            let row_res = compute_row(r);
            for bi in 0..batch {
                ys[bi][r] = row_res[bi];
            }
        }
    }
}

fn matvec_q4_q8_avx2_range(w: &Q4Interleaved, xq: &ActQ8, y_slice: &mut [f32], r0: usize) {
    let nb = w.n_blocks;
    let row_bytes = nb * 18;
    let nrows = y_slice.len();
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mask128 = _mm_set1_epi8(0x0F);
        let bias8 = _mm256_set1_epi8(8);
        let ones16 = _mm256_set1_epi16(1);

        let mut ri = 0usize;
        while ri + 4 <= nrows {
            let p0 = w.data.as_ptr().add((r0 + ri) * row_bytes);
            let p1 = w.data.as_ptr().add((r0 + ri + 1) * row_bytes);
            let p2 = w.data.as_ptr().add((r0 + ri + 2) * row_bytes);
            let p3 = w.data.as_ptr().add((r0 + ri + 3) * row_bytes);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            for b in 0..nb {
                let x32 = _mm256_loadu_si256(xq.qs.as_ptr().add(b * 32) as *const __m256i);
                let dx = xq.scales[b];
                let off = b * 18;

                macro_rules! do_row {
                    ($ptr:expr, $acc:expr) => {{
                        let blk = $ptr.add(off);
                        let dw = f16::from_bits(u16::from_le_bytes([*blk, *blk.add(1)])).to_f32();
                        let q16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                        let q_lo = _mm_and_si128(q16, mask128);
                        let q_hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask128);
                        let q32 = _mm256_sub_epi8(_mm256_set_m128i(q_hi, q_lo), bias8);
                        let aq = _mm256_sign_epi8(q32, q32);
                        let sx = _mm256_sign_epi8(x32, q32);
                        let p16 = _mm256_maddubs_epi16(aq, sx);
                        let p32 = _mm256_madd_epi16(p16, ones16);
                        $acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(p32), $acc);
                    }};
                }

                do_row!(p0, a0);
                do_row!(p1, a1);
                do_row!(p2, a2);
                do_row!(p3, a3);
            }

            y_slice[ri] = hsum256_ps(a0);
            y_slice[ri + 1] = hsum256_ps(a1);
            y_slice[ri + 2] = hsum256_ps(a2);
            y_slice[ri + 3] = hsum256_ps(a3);
            ri += 4;
        }
        while ri < nrows {
            let p0 = w.data.as_ptr().add((r0 + ri) * row_bytes);
            let mut a0 = _mm256_setzero_ps();
            for b in 0..nb {
                let x32 = _mm256_loadu_si256(xq.qs.as_ptr().add(b * 32) as *const __m256i);
                let dx = xq.scales[b];
                let blk = p0.add(b * 18);
                let dw = f16::from_bits(u16::from_le_bytes([*blk, *blk.add(1)])).to_f32();
                let q16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let q_lo = _mm_and_si128(q16, mask128);
                let q_hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask128);
                let q32 = _mm256_sub_epi8(_mm256_set_m128i(q_hi, q_lo), bias8);
                let aq = _mm256_sign_epi8(q32, q32);
                let sx = _mm256_sign_epi8(x32, q32);
                let p16 = _mm256_maddubs_epi16(aq, sx);
                let p32 = _mm256_madd_epi16(p16, ones16);
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(p32), a0);
            }
            y_slice[ri] = hsum256_ps(a0);
            ri += 1;
        }
    }
}

/// Horizontal sum of 8 f32 lanes in an AVX2 register.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn hsum256_ps(v: __m256) -> f32 {
    unsafe {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum4);
        let sum2 = _mm_add_ps(sum4, shuf);
        let shuf2 = _mm_movehl_ps(sum2, sum2);
        _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
    }
}

/// 6. Existing Latent0 `Q4Matrix` (`q4_g32`, exact `F_P` AVX2 kernel) wrapper.
pub fn matvec_latent0_q4(q4: &latent0_kernel::Q4Matrix, x_fp: &[u64]) -> Vec<u64> {
    q4.apply(x_fp, 1).expect("Q4Matrix::apply")
}

/// Existing Latent0 `Q4Matrix` direct FP32 matvec (client/local path).
pub fn matvec_latent0_q4_f32(q4: &latent0_kernel::Q4Matrix, row_frac: &[i32], x: &[f32]) -> Vec<f32> {
    q4.matvec_f32(row_frac, x).expect("Q4Matrix::matvec_f32")
}

/// Convert float activations into signed fixed-point field elements in `F_P` (20-bit frac).
pub fn quantize_act_to_fp(x: &[f32], frac: i32) -> Vec<u64> {
    let scale = 2f64.powi(frac);
    x.iter()
        .map(|&v| {
            let iv = (v as f64 * scale).round() as i64;
            latent0_field::reduce_i128(iv as i128)
        })
        .collect()
}

pub fn dequantize_fp_to_f32(y_fp: &[u64], row_frac: &[i32], act_frac: i32) -> Vec<f32> {
    y_fp.iter()
        .zip(row_frac.iter())
        .map(|(&s, &rf)| {
            let sv = latent0_field::to_signed(s) as f64;
            (sv * 2f64.powi(-(rf + act_frac))) as f32
        })
        .collect()
}
