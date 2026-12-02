//! Exact Z_{2^32} 2-party additive ring matrix-multiplication kernel.
//!
//! Uses a bit-exact 2-half `i16` decomposition of every `u32` share element:
//!   `lo = (s & 0xFFFF) as u16 as i16`
//!   `hi = (s.wrapping_sub(lo as i32 as u32) >> 16) as u16 as i16`
//! so `(lo as i32 as u32).wrapping_add((hi as i32 as u32) << 16) == s` for all `s: u32`.
//!
//! On x86_64 AVX2, `_mm256_madd_epi16` (`vpmaddwd`) evaluates 16 `i16 × i16 → i32` MACs per
//! instruction directly on existing `W16` (row-major or `Packed4x8`) shard weights with zero
//! `f64` conversion, zero chunk flushes, and zero modulo reductions (`acc_lo + (acc_hi << 16)`).

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::QMatrix;

/// Exact decomposition `s == (lo as i32 as u32).wrapping_add((hi as i32 as u32) << 16)`.
#[inline(always)]
pub fn split_u32_i16(v: u32) -> (i16, i16) {
    let lo = (v & 0xFFFF) as u16 as i16;
    let hi = (v.wrapping_sub(lo as i32 as u32) >> 16) as u16 as i16;
    (lo, hi)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn hsum_i32_256(v: std::arch::x86_64::__m256i) -> u32 {
    use std::arch::x86_64::*;
    unsafe {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s128 = _mm_add_epi32(lo, hi);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
        _mm_cvtsi128_si32(s32) as u32
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn hsum_i32_2x128(v: std::arch::x86_64::__m256i) -> (u32, u32) {
    use std::arch::x86_64::*;
    unsafe {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s0 = _mm_add_epi32(lo, _mm_srli_si128::<8>(lo));
        let r0 = _mm_cvtsi128_si32(_mm_add_epi32(s0, _mm_srli_si128::<4>(s0))) as u32;
        let s1 = _mm_add_epi32(hi, _mm_srli_si128::<8>(hi));
        let r1 = _mm_cvtsi128_si32(_mm_add_epi32(s1, _mm_srli_si128::<4>(s1))) as u32;
        (r0, r1)
    }
}

/// Dot product of one `i16` weight row with split `(lo, hi)` `i16` share vectors mod `2^32`.
#[inline(always)]
fn row_dot_ring32_1(w: &[i16], lo: &[i16], hi: &[i16]) -> u32 {
    let n = w.len();
    debug_assert_eq!(lo.len(), n);
    debug_assert_eq!(hi.len(), n);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let full = (n / 16) * 16;
        let wp = w.as_ptr();
        let lp = lo.as_ptr();
        let hp = hi.as_ptr();
        let mut acc_lo = _mm256_setzero_si256();
        let mut acc_hi = _mm256_setzero_si256();
        let mut c = 0usize;
        while c < full {
            let wv = _mm256_loadu_si256(wp.add(c) as *const __m256i);
            let lv = _mm256_loadu_si256(lp.add(c) as *const __m256i);
            let hv = _mm256_loadu_si256(hp.add(c) as *const __m256i);
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(wv, lv));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(wv, hv));
            c += 16;
        }
        let mut slo = hsum_i32_256(acc_lo);
        let mut shi = hsum_i32_256(acc_hi);
        while c < n {
            let ww = w[c] as i32;
            slo = slo.wrapping_add((ww * lo[c] as i32) as u32);
            shi = shi.wrapping_add((ww * hi[c] as i32) as u32);
            c += 1;
        }
        return slo.wrapping_add(shi << 16);
    }
    #[allow(unreachable_code)]
    {
        let mut slo = 0u32;
        let mut shi = 0u32;
        for c in 0..n {
            let ww = w[c] as i32;
            slo = slo.wrapping_add((ww * lo[c] as i32) as u32);
            shi = shi.wrapping_add((ww * hi[c] as i32) as u32);
        }
        slo.wrapping_add(shi << 16)
    }
}

/// 2 weight rows × 1 token (reuses `lo`/`hi` loads across both rows).
#[inline(always)]
fn row_dot_ring32_2x1(w0: &[i16], w1: &[i16], lo: &[i16], hi: &[i16]) -> [u32; 2] {
    let n = w0.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let full = (n / 16) * 16;
        let wp0 = w0.as_ptr();
        let wp1 = w1.as_ptr();
        let lp = lo.as_ptr();
        let hp = hi.as_ptr();
        let mut a0_lo = _mm256_setzero_si256();
        let mut a0_hi = _mm256_setzero_si256();
        let mut a1_lo = _mm256_setzero_si256();
        let mut a1_hi = _mm256_setzero_si256();
        let mut c = 0usize;
        while c < full {
            let lv = _mm256_loadu_si256(lp.add(c) as *const __m256i);
            let hv = _mm256_loadu_si256(hp.add(c) as *const __m256i);
            let wv0 = _mm256_loadu_si256(wp0.add(c) as *const __m256i);
            let wv1 = _mm256_loadu_si256(wp1.add(c) as *const __m256i);
            a0_lo = _mm256_add_epi32(a0_lo, _mm256_madd_epi16(wv0, lv));
            a0_hi = _mm256_add_epi32(a0_hi, _mm256_madd_epi16(wv0, hv));
            a1_lo = _mm256_add_epi32(a1_lo, _mm256_madd_epi16(wv1, lv));
            a1_hi = _mm256_add_epi32(a1_hi, _mm256_madd_epi16(wv1, hv));
            c += 16;
        }
        let mut s0_lo = hsum_i32_256(a0_lo);
        let mut s0_hi = hsum_i32_256(a0_hi);
        let mut s1_lo = hsum_i32_256(a1_lo);
        let mut s1_hi = hsum_i32_256(a1_hi);
        while c < n {
            let lv = lo[c] as i32;
            let hv = hi[c] as i32;
            let ww0 = w0[c] as i32;
            let ww1 = w1[c] as i32;
            s0_lo = s0_lo.wrapping_add((ww0 * lv) as u32);
            s0_hi = s0_hi.wrapping_add((ww0 * hv) as u32);
            s1_lo = s1_lo.wrapping_add((ww1 * lv) as u32);
            s1_hi = s1_hi.wrapping_add((ww1 * hv) as u32);
            c += 1;
        }
        return [s0_lo.wrapping_add(s0_hi << 16), s1_lo.wrapping_add(s1_hi << 16)];
    }
    #[allow(unreachable_code)]
    {
        [row_dot_ring32_1(w0, lo, hi), row_dot_ring32_1(w1, lo, hi)]
    }
}

/// 2 weight rows × 2 tokens (amortizes both weight loads and input loads; 8 accumulator YMMs).
#[inline(always)]
fn row_dot_ring32_2x2(
    w0: &[i16],
    w1: &[i16],
    lo0: &[i16],
    hi0: &[i16],
    lo1: &[i16],
    hi1: &[i16],
) -> [[u32; 2]; 2] {
    let n = w0.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let full = (n / 16) * 16;
        let wp0 = w0.as_ptr();
        let wp1 = w1.as_ptr();
        let lp0 = lo0.as_ptr();
        let hp0 = hi0.as_ptr();
        let lp1 = lo1.as_ptr();
        let hp1 = hi1.as_ptr();
        let mut r0t0_lo = _mm256_setzero_si256();
        let mut r0t0_hi = _mm256_setzero_si256();
        let mut r0t1_lo = _mm256_setzero_si256();
        let mut r0t1_hi = _mm256_setzero_si256();
        let mut r1t0_lo = _mm256_setzero_si256();
        let mut r1t0_hi = _mm256_setzero_si256();
        let mut r1t1_lo = _mm256_setzero_si256();
        let mut r1t1_hi = _mm256_setzero_si256();
        let mut c = 0usize;
        while c < full {
            let wv0 = _mm256_loadu_si256(wp0.add(c) as *const __m256i);
            let wv1 = _mm256_loadu_si256(wp1.add(c) as *const __m256i);
            let lv0 = _mm256_loadu_si256(lp0.add(c) as *const __m256i);
            let hv0 = _mm256_loadu_si256(hp0.add(c) as *const __m256i);
            r0t0_lo = _mm256_add_epi32(r0t0_lo, _mm256_madd_epi16(wv0, lv0));
            r0t0_hi = _mm256_add_epi32(r0t0_hi, _mm256_madd_epi16(wv0, hv0));
            r1t0_lo = _mm256_add_epi32(r1t0_lo, _mm256_madd_epi16(wv1, lv0));
            r1t0_hi = _mm256_add_epi32(r1t0_hi, _mm256_madd_epi16(wv1, hv0));
            let lv1 = _mm256_loadu_si256(lp1.add(c) as *const __m256i);
            let hv1 = _mm256_loadu_si256(hp1.add(c) as *const __m256i);
            r0t1_lo = _mm256_add_epi32(r0t1_lo, _mm256_madd_epi16(wv0, lv1));
            r0t1_hi = _mm256_add_epi32(r0t1_hi, _mm256_madd_epi16(wv0, hv1));
            r1t1_lo = _mm256_add_epi32(r1t1_lo, _mm256_madd_epi16(wv1, lv1));
            r1t1_hi = _mm256_add_epi32(r1t1_hi, _mm256_madd_epi16(wv1, hv1));
            c += 16;
        }
        let mut s = [
            [
                hsum_i32_256(r0t0_lo).wrapping_add(hsum_i32_256(r0t0_hi) << 16),
                hsum_i32_256(r0t1_lo).wrapping_add(hsum_i32_256(r0t1_hi) << 16),
            ],
            [
                hsum_i32_256(r1t0_lo).wrapping_add(hsum_i32_256(r1t0_hi) << 16),
                hsum_i32_256(r1t1_lo).wrapping_add(hsum_i32_256(r1t1_hi) << 16),
            ],
        ];
        while c < n {
            let ww0 = w0[c] as i32;
            let ww1 = w1[c] as i32;
            let v0 = (lo0[c] as i32 as u32).wrapping_add((hi0[c] as i32 as u32) << 16);
            let v1 = (lo1[c] as i32 as u32).wrapping_add((hi1[c] as i32 as u32) << 16);
            s[0][0] = s[0][0].wrapping_add((ww0 as u32).wrapping_mul(v0));
            s[0][1] = s[0][1].wrapping_add((ww0 as u32).wrapping_mul(v1));
            s[1][0] = s[1][0].wrapping_add((ww1 as u32).wrapping_mul(v0));
            s[1][1] = s[1][1].wrapping_add((ww1 as u32).wrapping_mul(v1));
            c += 1;
        }
        return s;
    }
    #[allow(unreachable_code)]
    {
        [
            [row_dot_ring32_1(w0, lo0, hi0), row_dot_ring32_1(w0, lo1, hi1)],
            [row_dot_ring32_1(w1, lo0, hi0), row_dot_ring32_1(w1, lo1, hi1)],
        ]
    }
}

/// 4-row `Packed4x8` panel band × 1 token: streams 1 sequential 64-byte cache line per 8 cols.
#[inline(always)]
fn packed4x8_band_ring32_1(panels: &[i16], lo: &[i16], hi: &[i16]) -> [u32; 4] {
    let cols = lo.len();
    let cb_total = cols / 8;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut a01_lo = _mm256_setzero_si256();
        let mut a01_hi = _mm256_setzero_si256();
        let mut a23_lo = _mm256_setzero_si256();
        let mut a23_hi = _mm256_setzero_si256();
        let pp = panels.as_ptr();
        let lp = lo.as_ptr();
        let hp = hi.as_ptr();
        for cb in 0..cb_total {
            let c0 = cb * 8;
            let p = pp.add(cb * 32);
            let l128 = _mm_loadu_si128(lp.add(c0) as *const __m128i);
            let h128 = _mm_loadu_si128(hp.add(c0) as *const __m128i);
            let ldup = _mm256_broadcastsi128_si256(l128);
            let hdup = _mm256_broadcastsi128_si256(h128);
            let w01 = _mm256_loadu_si256(p as *const __m256i);
            let w23 = _mm256_loadu_si256(p.add(16) as *const __m256i);
            a01_lo = _mm256_add_epi32(a01_lo, _mm256_madd_epi16(w01, ldup));
            a01_hi = _mm256_add_epi32(a01_hi, _mm256_madd_epi16(w01, hdup));
            a23_lo = _mm256_add_epi32(a23_lo, _mm256_madd_epi16(w23, ldup));
            a23_hi = _mm256_add_epi32(a23_hi, _mm256_madd_epi16(w23, hdup));
        }
        let (r0_lo, r1_lo) = hsum_i32_2x128(a01_lo);
        let (r0_hi, r1_hi) = hsum_i32_2x128(a01_hi);
        let (r2_lo, r3_lo) = hsum_i32_2x128(a23_lo);
        let (r2_hi, r3_hi) = hsum_i32_2x128(a23_hi);
        return [
            r0_lo.wrapping_add(r0_hi << 16),
            r1_lo.wrapping_add(r1_hi << 16),
            r2_lo.wrapping_add(r2_hi << 16),
            r3_lo.wrapping_add(r3_hi << 16),
        ];
    }
    #[allow(unreachable_code)]
    {
        let mut slo = [0u32; 4];
        let mut shi = [0u32; 4];
        for cb in 0..cb_total {
            let panel = &panels[cb * 32..(cb + 1) * 32];
            let c0 = cb * 8;
            for rr in 0..4 {
                for ci in 0..8 {
                    let w = panel[rr * 8 + ci] as i32;
                    slo[rr] = slo[rr].wrapping_add((w * lo[c0 + ci] as i32) as u32);
                    shi[rr] = shi[rr].wrapping_add((w * hi[c0 + ci] as i32) as u32);
                }
            }
        }
        std::array::from_fn(|rr| slo[rr].wrapping_add(shi[rr] << 16))
    }
}

/// 4-row `Packed4x8` panel band × 2 tokens (shares 64-byte weight load across both tokens).
#[inline(always)]
fn packed4x8_band_ring32_2(
    panels: &[i16],
    lo0: &[i16],
    hi0: &[i16],
    lo1: &[i16],
    hi1: &[i16],
) -> [[u32; 2]; 4] {
    let cols = lo0.len();
    let cb_total = cols / 8;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut a01_t0_lo = _mm256_setzero_si256();
        let mut a01_t0_hi = _mm256_setzero_si256();
        let mut a23_t0_lo = _mm256_setzero_si256();
        let mut a23_t0_hi = _mm256_setzero_si256();
        let mut a01_t1_lo = _mm256_setzero_si256();
        let mut a01_t1_hi = _mm256_setzero_si256();
        let mut a23_t1_lo = _mm256_setzero_si256();
        let mut a23_t1_hi = _mm256_setzero_si256();
        let pp = panels.as_ptr();
        let lp0 = lo0.as_ptr();
        let hp0 = hi0.as_ptr();
        let lp1 = lo1.as_ptr();
        let hp1 = hi1.as_ptr();
        for cb in 0..cb_total {
            let c0 = cb * 8;
            let p = pp.add(cb * 32);
            let w01 = _mm256_loadu_si256(p as *const __m256i);
            let w23 = _mm256_loadu_si256(p.add(16) as *const __m256i);
            let ldup0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp0.add(c0) as *const __m128i));
            let hdup0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(hp0.add(c0) as *const __m128i));
            a01_t0_lo = _mm256_add_epi32(a01_t0_lo, _mm256_madd_epi16(w01, ldup0));
            a01_t0_hi = _mm256_add_epi32(a01_t0_hi, _mm256_madd_epi16(w01, hdup0));
            a23_t0_lo = _mm256_add_epi32(a23_t0_lo, _mm256_madd_epi16(w23, ldup0));
            a23_t0_hi = _mm256_add_epi32(a23_t0_hi, _mm256_madd_epi16(w23, hdup0));
            let ldup1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp1.add(c0) as *const __m128i));
            let hdup1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(hp1.add(c0) as *const __m128i));
            a01_t1_lo = _mm256_add_epi32(a01_t1_lo, _mm256_madd_epi16(w01, ldup1));
            a01_t1_hi = _mm256_add_epi32(a01_t1_hi, _mm256_madd_epi16(w01, hdup1));
            a23_t1_lo = _mm256_add_epi32(a23_t1_lo, _mm256_madd_epi16(w23, ldup1));
            a23_t1_hi = _mm256_add_epi32(a23_t1_hi, _mm256_madd_epi16(w23, hdup1));
        }
        let (r0t0_lo, r1t0_lo) = hsum_i32_2x128(a01_t0_lo);
        let (r0t0_hi, r1t0_hi) = hsum_i32_2x128(a01_t0_hi);
        let (r2t0_lo, r3t0_lo) = hsum_i32_2x128(a23_t0_lo);
        let (r2t0_hi, r3t0_hi) = hsum_i32_2x128(a23_t0_hi);
        let (r0t1_lo, r1t1_lo) = hsum_i32_2x128(a01_t1_lo);
        let (r0t1_hi, r1t1_hi) = hsum_i32_2x128(a01_t1_hi);
        let (r2t1_lo, r3t1_lo) = hsum_i32_2x128(a23_t1_lo);
        let (r2t1_hi, r3t1_hi) = hsum_i32_2x128(a23_t1_hi);
        return [
            [r0t0_lo.wrapping_add(r0t0_hi << 16), r0t1_lo.wrapping_add(r0t1_hi << 16)],
            [r1t0_lo.wrapping_add(r1t0_hi << 16), r1t1_lo.wrapping_add(r1t1_hi << 16)],
            [r2t0_lo.wrapping_add(r2t0_hi << 16), r2t1_lo.wrapping_add(r2t1_hi << 16)],
            [r3t0_lo.wrapping_add(r3t0_hi << 16), r3t1_lo.wrapping_add(r3t1_hi << 16)],
        ];
    }
    #[allow(unreachable_code)]
    {
        let a = packed4x8_band_ring32_1(panels, lo0, hi0);
        let b = packed4x8_band_ring32_1(panels, lo1, hi1);
        std::array::from_fn(|rr| [a[rr], b[rr]])
    }
}

/// Accumulate `q[r0..r0+chunk.len(), :] · x (mod 2^32)` into `chunk` for `n = 1`.
fn apply_ring32_row_block_n1(q: &QMatrix, r0: usize, chunk: &mut [u32], lo: &[i16], hi: &[i16]) {
    let nr = chunk.len();
    let cols = q.cols;
    if let Some(p) = q.w16.packed4x8_slice() {
        let full_rows = (q.rows / 4) * 4;
        let band_stride = 4 * cols;
        let mut r = 0usize;
        while r < nr {
            let gr = r0 + r;
            if gr % 4 == 0 && r + 4 <= nr && gr + 4 <= full_rows {
                let rb = gr / 4;
                let band = &p[rb * band_stride..(rb + 1) * band_stride];
                let sums = packed4x8_band_ring32_1(band, lo, hi);
                for rr in 0..4 {
                    chunk[r + rr] = chunk[r + rr].wrapping_add(sums[rr]);
                }
                r += 4;
            } else if gr < full_rows {
                // Unaligned sub-band row inside Packed4x8 (only possible when shard split isn't a multiple of 4)
                let rb = gr / 4;
                let rr = gr % 4;
                let cb_total = cols / 8;
                let mut slo = 0u32;
                let mut shi = 0u32;
                for cb in 0..cb_total {
                    let row8 = &p[(rb * cb_total + cb) * 32 + rr * 8..];
                    let c0 = cb * 8;
                    for ci in 0..8 {
                        let w = row8[ci] as i32;
                        slo = slo.wrapping_add((w * lo[c0 + ci] as i32) as u32);
                        shi = shi.wrapping_add((w * hi[c0 + ci] as i32) as u32);
                    }
                }
                chunk[r] = chunk[r].wrapping_add(slo.wrapping_add(shi << 16));
                r += 1;
            } else {
                let row = &p[gr * cols..(gr + 1) * cols];
                chunk[r] = chunk[r].wrapping_add(row_dot_ring32_1(row, lo, hi));
                r += 1;
            }
        }
        return;
    }
    let w16 = &*q.w16;
    let mut r = 0usize;
    while r + 2 <= nr {
        let gr = r0 + r;
        let w0 = &w16[gr * cols..(gr + 1) * cols];
        let w1 = &w16[(gr + 1) * cols..(gr + 2) * cols];
        let sums = row_dot_ring32_2x1(w0, w1, lo, hi);
        chunk[r] = chunk[r].wrapping_add(sums[0]);
        chunk[r + 1] = chunk[r + 1].wrapping_add(sums[1]);
        r += 2;
    }
    while r < nr {
        let gr = r0 + r;
        let row = &w16[gr * cols..(gr + 1) * cols];
        chunk[r] = chunk[r].wrapping_add(row_dot_ring32_1(row, lo, hi));
        r += 1;
    }
}

/// Accumulate `q[r0..r0+nr, :] · x_t (mod 2^32)` into row-major `chunk` (`[nr × n]`).
fn apply_ring32_row_block_multi(
    q: &QMatrix,
    r0: usize,
    nr: usize,
    chunk: &mut [u32],
    lo_t: &[&[i16]],
    hi_t: &[&[i16]],
) {
    let n = lo_t.len();
    let cols = q.cols;
    if let Some(p) = q.w16.packed4x8_slice() {
        let full_rows = (q.rows / 4) * 4;
        let band_stride = 4 * cols;
        let mut r = 0usize;
        while r < nr {
            let gr = r0 + r;
            if gr % 4 == 0 && r + 4 <= nr && gr + 4 <= full_rows {
                let rb = gr / 4;
                let band = &p[rb * band_stride..(rb + 1) * band_stride];
                let mut t = 0usize;
                while t + 2 <= n {
                    let sums = packed4x8_band_ring32_2(band, lo_t[t], hi_t[t], lo_t[t + 1], hi_t[t + 1]);
                    for rr in 0..4 {
                        let base = (r + rr) * n + t;
                        chunk[base] = chunk[base].wrapping_add(sums[rr][0]);
                        chunk[base + 1] = chunk[base + 1].wrapping_add(sums[rr][1]);
                    }
                    t += 2;
                }
                if t < n {
                    let sums = packed4x8_band_ring32_1(band, lo_t[t], hi_t[t]);
                    for rr in 0..4 {
                        let idx = (r + rr) * n + t;
                        chunk[idx] = chunk[idx].wrapping_add(sums[rr]);
                    }
                }
                r += 4;
            } else if gr < full_rows {
                let rb = gr / 4;
                let rr = gr % 4;
                let cb_total = cols / 8;
                for t in 0..n {
                    let mut slo = 0u32;
                    let mut shi = 0u32;
                    for cb in 0..cb_total {
                        let row8 = &p[(rb * cb_total + cb) * 32 + rr * 8..];
                        let c0 = cb * 8;
                        for ci in 0..8 {
                            let w = row8[ci] as i32;
                            slo = slo.wrapping_add((w * lo_t[t][c0 + ci] as i32) as u32);
                            shi = shi.wrapping_add((w * hi_t[t][c0 + ci] as i32) as u32);
                        }
                    }
                    let idx = r * n + t;
                    chunk[idx] = chunk[idx].wrapping_add(slo.wrapping_add(shi << 16));
                }
                r += 1;
            } else {
                let row = &p[gr * cols..(gr + 1) * cols];
                for t in 0..n {
                    let idx = r * n + t;
                    chunk[idx] = chunk[idx].wrapping_add(row_dot_ring32_1(row, lo_t[t], hi_t[t]));
                }
                r += 1;
            }
        }
        return;
    }
    let w16 = &*q.w16;
    let mut r = 0usize;
    while r + 2 <= nr {
        let gr = r0 + r;
        let w0 = &w16[gr * cols..(gr + 1) * cols];
        let w1 = &w16[(gr + 1) * cols..(gr + 2) * cols];
        let mut t = 0usize;
        while t + 2 <= n {
            let sums = row_dot_ring32_2x2(w0, w1, lo_t[t], hi_t[t], lo_t[t + 1], hi_t[t + 1]);
            chunk[r * n + t] = chunk[r * n + t].wrapping_add(sums[0][0]);
            chunk[r * n + t + 1] = chunk[r * n + t + 1].wrapping_add(sums[0][1]);
            chunk[(r + 1) * n + t] = chunk[(r + 1) * n + t].wrapping_add(sums[1][0]);
            chunk[(r + 1) * n + t + 1] = chunk[(r + 1) * n + t + 1].wrapping_add(sums[1][1]);
            t += 2;
        }
        if t < n {
            let sums = row_dot_ring32_2x1(w0, w1, lo_t[t], hi_t[t]);
            chunk[r * n + t] = chunk[r * n + t].wrapping_add(sums[0]);
            chunk[(r + 1) * n + t] = chunk[(r + 1) * n + t].wrapping_add(sums[1]);
        }
        r += 2;
    }
    while r < nr {
        let gr = r0 + r;
        let row = &w16[gr * cols..(gr + 1) * cols];
        for t in 0..n {
            chunk[r * n + t] = chunk[r * n + t].wrapping_add(row_dot_ring32_1(row, lo_t[t], hi_t[t]));
        }
        r += 1;
    }
}

/// Evaluate `y = W · s (mod 2^32)` for a single `QMatrix` (`i16`, `q4`, or `i32`).
pub fn apply_matrix_ring32(q: &QMatrix, s: &[u32], n: usize) -> Result<Vec<u32>> {
    ensure!(s.len() == n * q.cols, "apply_matrix_ring32: share size mismatch");
    apply_regions16_ring32(&[(q, [0, q.rows], [0, q.cols])], q.rows, q.cols, s, n)
}

/// Single-pass multi-region evaluation of `y = W · s (mod 2^32)` across resident shard regions.
pub fn apply_regions16_ring32(
    regions: &[(&QMatrix, [usize; 2], [usize; 2])],
    rows: usize,
    cols: usize,
    s: &[u32],
    n: usize,
) -> Result<Vec<u32>> {
    ensure!(s.len() == n * cols, "apply_regions16_ring32: share size mismatch");
    if regions.is_empty() || n == 0 {
        return Ok(vec![0u32; n * rows]);
    }
    let all_i16 = regions.iter().all(|(q, _, _)| q.row_frac.is_some() && q.q4.is_none());
    if all_i16 {
        // Client-aided GPU acceleration path: if an exact Z_{2^32} GPU accelerator is installed,
        // dispatch full-column regions directly to the GPU shader (bit-exact wrapping u32).
        if let Some(accel) = crate::installed_accel() {
            if regions.len() == 1 && regions[0].1 == [0, rows] && regions[0].2 == [0, cols] {
                if let Some(res) = accel.apply_ring32(regions[0].0, s, n) {
                    return res;
                }
            } else if regions.iter().all(|(_, _, cw)| *cw == [0, cols]) {
                let mut sorted: Vec<(&QMatrix, usize, usize)> =
                    regions.iter().map(|&(q, [r0, r1], _)| (q, r0, r1)).collect();
                sorted.sort_by_key(|x| x.1);
                let disjoint = sorted.windows(2).all(|w| w[0].2 <= w[1].1)
                    && sorted.last().is_none_or(|x| x.2 <= rows);
                if disjoint {
                    let mut gpu_parts: Vec<(usize, usize, Vec<u32>)> = Vec::with_capacity(sorted.len());
                    let mut all_gpu = true;
                    for &(q, r0, r1) in &sorted {
                        match accel.apply_ring32(q, s, n) {
                            Some(Ok(part)) => gpu_parts.push((r0, r1, part)),
                            Some(Err(_)) | None => {
                                all_gpu = false;
                                break;
                            }
                        }
                    }
                    if all_gpu {
                        let mut out = vec![0u32; n * rows];
                        for (r0, r1, part) in gpu_parts {
                            let rr = r1 - r0;
                            for t in 0..n {
                                out[t * rows + r0..t * rows + r1]
                                    .copy_from_slice(&part[t * rr..(t + 1) * rr]);
                            }
                        }
                        return Ok(out);
                    }
                }
            }
        }
        let mut lo = Vec::with_capacity(s.len());
        let mut hi = Vec::with_capacity(s.len());
        for &v in s {
            let (l, h) = split_u32_i16(v);
            lo.push(l);
            hi.push(h);
        }

        // Fast path A: pure column-split shards (all regions span [0, rows]).
        if regions.iter().all(|(_, rw, _)| *rw == [0, rows]) {
            if n == 1 {
                let mut out = vec![0u32; rows];
                out.par_chunks_mut(64).enumerate().for_each(|(bi, chunk)| {
                    let r0 = bi * 64;
                    for &(q, _, [c0, c1]) in regions {
                        apply_ring32_row_block_n1(q, r0, chunk, &lo[c0..c1], &hi[c0..c1]);
                    }
                });
                return Ok(out);
            }
            let mut row_major = vec![0u32; rows * n];
            row_major
                .par_chunks_mut(64 * n)
                .enumerate()
                .for_each(|(bi, chunk)| {
                    let r0 = bi * 64;
                    let nr = chunk.len() / n;
                    let mut lo_t: Vec<&[i16]> = Vec::with_capacity(n);
                    let mut hi_t: Vec<&[i16]> = Vec::with_capacity(n);
                    for &(q, _, [c0, c1]) in regions {
                        lo_t.clear();
                        hi_t.clear();
                        for t in 0..n {
                            lo_t.push(&lo[t * cols + c0..t * cols + c1]);
                            hi_t.push(&hi[t * cols + c0..t * cols + c1]);
                        }
                        apply_ring32_row_block_multi(q, r0, nr, chunk, &lo_t, &hi_t);
                    }
                });
            let mut out = vec![0u32; n * rows];
            for r in 0..rows {
                let row = &row_major[r * n..(r + 1) * n];
                for t in 0..n {
                    out[t * rows + r] = row[t];
                }
            }
            return Ok(out);
        }

        // Fast path B: pure row-split disjoint shards (all regions span [0, cols]).
        if regions.iter().all(|(_, _, cw)| *cw == [0, cols]) {
            let mut sorted: Vec<(&QMatrix, usize, usize)> =
                regions.iter().map(|&(q, [r0, r1], _)| (q, r0, r1)).collect();
            sorted.sort_by_key(|x| x.1);
            let disjoint = sorted.windows(2).all(|w| w[0].2 <= w[1].1)
                && sorted.last().is_none_or(|x| x.2 <= rows);
            if disjoint {
                if n == 1 {
                    let mut out = vec![0u32; rows];
                    let mut tasks: Vec<(&QMatrix, usize, &mut [u32])> = Vec::new();
                    let mut rest: &mut [u32] = &mut out[..];
                    let mut cursor = 0usize;
                    for (q, r0, r1) in sorted {
                        if r0 > cursor {
                            let (_, after) = rest.split_at_mut(r0 - cursor);
                            rest = after;
                        }
                        let (mut reg_slice, after) = rest.split_at_mut(r1 - r0);
                        rest = after;
                        cursor = r1;
                        let mut local_r = 0usize;
                        while !reg_slice.is_empty() {
                            let take = 64.min(reg_slice.len());
                            let (chunk, tail) = reg_slice.split_at_mut(take);
                            tasks.push((q, local_r, chunk));
                            local_r += take;
                            reg_slice = tail;
                        }
                    }
                    tasks.into_par_iter().for_each(|(q, local_r, chunk)| {
                        apply_ring32_row_block_n1(q, local_r, chunk, &lo, &hi);
                    });
                    return Ok(out);
                }
                let lo_t: Vec<&[i16]> = (0..n).map(|t| &lo[t * cols..(t + 1) * cols]).collect();
                let hi_t: Vec<&[i16]> = (0..n).map(|t| &hi[t * cols..(t + 1) * cols]).collect();
                let mut row_major = vec![0u32; rows * n];
                let mut tasks: Vec<(&QMatrix, usize, usize, &mut [u32])> = Vec::new();
                let mut rest: &mut [u32] = &mut row_major[..];
                let mut cursor = 0usize;
                for (q, r0, r1) in sorted {
                    if r0 > cursor {
                        let (_, after) = rest.split_at_mut((r0 - cursor) * n);
                        rest = after;
                    }
                    let (mut reg_slice, after) = rest.split_at_mut((r1 - r0) * n);
                    rest = after;
                    cursor = r1;
                    let mut local_r = 0usize;
                    while !reg_slice.is_empty() {
                        let take_rows = 64.min(reg_slice.len() / n);
                        let (chunk, tail) = reg_slice.split_at_mut(take_rows * n);
                        tasks.push((q, local_r, take_rows, chunk));
                        local_r += take_rows;
                        reg_slice = tail;
                    }
                }
                tasks.into_par_iter().for_each(|(q, local_r, nr, chunk)| {
                    apply_ring32_row_block_multi(q, local_r, nr, chunk, &lo_t, &hi_t);
                });
                let mut out = vec![0u32; n * rows];
                for r in 0..rows {
                    let row = &row_major[r * n..(r + 1) * n];
                    for t in 0..n {
                        out[t * rows + r] = row[t];
                    }
                }
                return Ok(out);
            }
        }
    }

    // General fallback (2D tiled shards, Q4, or i32 weights): exact wrapping Z_{2^32} product.
    let mut out = vec![0u32; n * rows];
    for &(q, [r0, r1], [c0, c1]) in regions {
        let rr = r1 - r0;
        let cc = c1 - c0;
        let part: Vec<u32> = (0..rr)
            .into_par_iter()
            .flat_map(|lr| {
                let mut row_out = vec![0u32; n];
                for t in 0..n {
                    let x = &s[t * cols + c0..t * cols + c1];
                    let mut acc = 0u32;
                    for lc in 0..cc {
                        let w = q.weight_at(lr, lc) as i32 as u32;
                        acc = acc.wrapping_add(w.wrapping_mul(x[lc]));
                    }
                    row_out[t] = acc;
                }
                row_out
            })
            .collect();
        for lr in 0..rr {
            for t in 0..n {
                let o = &mut out[t * rows + r0 + lr];
                *o = o.wrapping_add(part[lr * n + t]);
            }
        }
    }
    Ok(out)
}

/// Exact `Z_{2^64}` wrapping matrix-vector / matrix-matrix evaluation across resident shard regions.
/// Used by dynamic 2-hop chained execution (`RING64_CHAIN_CMD`, cutting sequential WAN round trips
/// in half on unfused models like Qwen2.5-7B/14B/32B/72B with zero extra RAM or product matrices).
pub fn apply_regions16_ring64(
    regions: &[(&QMatrix, [usize; 2], [usize; 2])],
    rows: usize,
    cols: usize,
    s: &[u64],
    n: usize,
) -> Result<Vec<u64>> {
    ensure!(s.len() == n * cols, "apply_regions16_ring64: share size mismatch");
    if regions.is_empty() || n == 0 {
        return Ok(vec![0u64; n * rows]);
    }
    let mut out = vec![0u64; n * rows];
    for &(q, [r0, r1], [c0, c1]) in regions {
        let rr = r1 - r0;
        let cc = c1 - c0;
        let row_major_i16 = q.row_frac.is_some() && q.q4.is_none() && !q.w16.is_packed4x8();
        if n == 1 {
            let x = &s[c0..c1];
            let part: Vec<u64> = (0..rr)
                .into_par_iter()
                .map(|lr| {
                    if row_major_i16 {
                        let wrow = &q.w16[lr * cc..(lr + 1) * cc];
                        let mut a0 = 0u64;
                        let mut a1 = 0u64;
                        let mut a2 = 0u64;
                        let mut a3 = 0u64;
                        let mut c = 0usize;
                        let full = (cc / 4) * 4;
                        while c < full {
                            a0 = a0.wrapping_add((wrow[c] as i64 as u64).wrapping_mul(x[c]));
                            a1 = a1.wrapping_add((wrow[c + 1] as i64 as u64).wrapping_mul(x[c + 1]));
                            a2 = a2.wrapping_add((wrow[c + 2] as i64 as u64).wrapping_mul(x[c + 2]));
                            a3 = a3.wrapping_add((wrow[c + 3] as i64 as u64).wrapping_mul(x[c + 3]));
                            c += 4;
                        }
                        let mut acc = a0.wrapping_add(a1).wrapping_add(a2.wrapping_add(a3));
                        while c < cc {
                            acc = acc.wrapping_add((wrow[c] as i64 as u64).wrapping_mul(x[c]));
                            c += 1;
                        }
                        acc
                    } else {
                        let mut acc = 0u64;
                        for lc in 0..cc {
                            acc = acc.wrapping_add((q.weight_at(lr, lc) as u64).wrapping_mul(x[lc]));
                        }
                        acc
                    }
                })
                .collect();
            for lr in 0..rr {
                out[r0 + lr] = out[r0 + lr].wrapping_add(part[lr]);
            }
            continue;
        }
        let part: Vec<u64> = (0..rr)
            .into_par_iter()
            .flat_map(|lr| {
                let mut row_out = vec![0u64; n];
                if row_major_i16 {
                    let wrow = &q.w16[lr * cc..(lr + 1) * cc];
                    for t in 0..n {
                        let x = &s[t * cols + c0..t * cols + c1];
                        let mut a0 = 0u64;
                        let mut a1 = 0u64;
                        let mut a2 = 0u64;
                        let mut a3 = 0u64;
                        let mut c = 0usize;
                        let full = (cc / 4) * 4;
                        while c < full {
                            a0 = a0.wrapping_add((wrow[c] as i64 as u64).wrapping_mul(x[c]));
                            a1 = a1.wrapping_add((wrow[c + 1] as i64 as u64).wrapping_mul(x[c + 1]));
                            a2 = a2.wrapping_add((wrow[c + 2] as i64 as u64).wrapping_mul(x[c + 2]));
                            a3 = a3.wrapping_add((wrow[c + 3] as i64 as u64).wrapping_mul(x[c + 3]));
                            c += 4;
                        }
                        let mut acc = a0.wrapping_add(a1).wrapping_add(a2.wrapping_add(a3));
                        while c < cc {
                            acc = acc.wrapping_add((wrow[c] as i64 as u64).wrapping_mul(x[c]));
                            c += 1;
                        }
                        row_out[t] = acc;
                    }
                } else {
                    for t in 0..n {
                        let x = &s[t * cols + c0..t * cols + c1];
                        let mut acc = 0u64;
                        for lc in 0..cc {
                            let w = q.weight_at(lr, lc) as u64;
                            acc = acc.wrapping_add(w.wrapping_mul(x[lc]));
                        }
                        row_out[t] = acc;
                    }
                }
                row_out
            })
            .collect();
        for lr in 0..rr {
            for t in 0..n {
                let o = &mut out[t * rows + r0 + lr];
                *o = o.wrapping_add(part[lr * n + t]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::W16;

    #[test]
    fn split_u32_i16_is_exact_on_boundaries_and_random() {
        let edges = [
            0u32,
            1,
            0x7FFF,
            0x8000,
            0x8001,
            0xFFFF,
            0x0001_0000,
            0x7FFF_7FFF,
            0x7FFF_8000,
            0x8000_0000,
            0x8000_7FFF,
            0x8000_8000,
            0xFFFF_7FFF,
            0xFFFF_8000,
            0xFFFF_FFFF,
        ];
        for v in edges {
            let (lo, hi) = split_u32_i16(v);
            let rec = (lo as i32 as u32).wrapping_add((hi as i32 as u32) << 16);
            assert_eq!(rec, v, "failed for {v:#010x} (lo={lo}, hi={hi})");
        }
        let mut st = 0xDEAD_BEEF_CAFE_BABEu64;
        for _ in 0..100_000 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            let v = st as u32;
            let (lo, hi) = split_u32_i16(v);
            let rec = (lo as i32 as u32).wrapping_add((hi as i32 as u32) << 16);
            assert_eq!(rec, v);
        }
    }

    #[test]
    fn ring32_matches_exact_wrapping_matmul_for_owned_packed_and_regions() {
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for &(rows, cols) in &[(13usize, 24usize), (64, 128), (70, 96), (17, 37)] {
            let mut w16: Vec<i16> = (0..rows * cols).map(|_| next() as i16).collect();
            // Inject extreme i16::MIN / i16::MAX rows to test wraparound edge cases.
            for c in 0..cols {
                w16[c] = i16::MIN;
                if rows > 1 {
                    w16[cols + c] = i16::MAX;
                }
            }
            let q_owned = QMatrix {
                rows,
                cols,
                frac: 0,
                w: Vec::new(),
                w16: W16::Owned(w16.clone()),
                q4: None,
                row_frac: Some(vec![0; rows]),
                align_delta: None,
                accel: Default::default(),
            };
            let mut q_packed = QMatrix {
                rows,
                cols,
                frac: 0,
                w: Vec::new(),
                w16: W16::Owned(w16.clone()),
                q4: None,
                row_frac: Some(vec![0; rows]),
                align_delta: None,
                accel: Default::default(),
            };
            q_packed.pack4x8();

            for &n in &[1usize, 2, 3, 5] {
                let mut s: Vec<u32> = (0..n * cols).map(|_| next() as u32).collect();
                s[0] = 0x8000_8000;
                s[cols - 1] = 0xFFFF_FFFF;
                let y_owned = apply_matrix_ring32(&q_owned, &s, n).unwrap();
                let y_packed = apply_matrix_ring32(&q_packed, &s, n).unwrap();
                assert_eq!(y_owned, y_packed, "owned vs packed mismatch rows={rows} cols={cols} n={n}");

                for t in 0..n {
                    for r in 0..rows {
                        let mut expected = 0u32;
                        for c in 0..cols {
                            let w = w16[r * cols + c] as i32 as u32;
                            expected = expected.wrapping_add(w.wrapping_mul(s[t * cols + c]));
                        }
                        assert_eq!(
                            y_owned[t * rows + r],
                            expected,
                            "rows={rows} cols={cols} n={n} t={t} r={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ring32_2party_additive_reconstructs_exact_signed_product() {
        let mut st = 0xA1B2_C3D4_E5F6_0718u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let (rows, cols, n) = (128usize, 256usize, 4usize);
        let w16: Vec<i16> = (0..rows * cols).map(|_| ((next() % 4001) as i16) - 2000).collect();
        let mut q = QMatrix {
            rows,
            cols,
            frac: 0,
            w: Vec::new(),
            w16: W16::Owned(w16.clone()),
            q4: None,
            row_frac: Some(vec![0; rows]),
            align_delta: None,
            accel: Default::default(),
        };
        q.pack4x8();
        let x: Vec<i32> = (0..n * cols).map(|_| ((next() % 2049) as i32) - 1024).collect();
        let s0: Vec<u32> = (0..n * cols).map(|_| next() as u32).collect();
        let s1: Vec<u32> = x.iter().zip(&s0).map(|(&xv, &r)| (xv as u32).wrapping_sub(r)).collect();
        let y0 = apply_matrix_ring32(&q, &s0, n).unwrap();
        let y1 = apply_matrix_ring32(&q, &s1, n).unwrap();
        for t in 0..n {
            for r in 0..rows {
                let got = y0[t * rows + r].wrapping_add(y1[t * rows + r]) as i32;
                let expected: i32 = (0..cols)
                    .map(|c| w16[r * cols + c] as i32 * x[t * cols + c])
                    .sum();
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_ring32_vs_fp_1_5b_shapes() {
        use latent0_field::P;
        let mut st = 0x243F_6A88_85A3_08D3u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for &(name, rows, cols) in &[
            ("1.5B-gu  (17920x1536)", 17920usize, 1536usize),
            ("1.5B-dn  (1536x8960) ", 1536usize, 8960usize),
            ("1.5B-qkv (2048x1536) ", 2048usize, 1536usize),
        ] {
            let w16: Vec<i16> = (0..rows * cols).map(|_| next() as i16).collect();
            let mut q = QMatrix {
                rows,
                cols,
                frac: 0,
                w: Vec::new(),
                w16: W16::Owned(w16),
                q4: None,
                row_frac: Some(vec![0; rows]),
                align_delta: None,
                accel: Default::default(),
            };
            q.pack4x8();
            for &n in &[1usize, 4, 32] {
                let s64: Vec<u64> = (0..n * cols).map(|_| (next() >> 3) % P).collect();
                let s32: Vec<u32> = (0..n * cols).map(|_| next() as u32).collect();
                let _ = q.apply16_cpu(&s64, n).unwrap();
                let _ = apply_matrix_ring32(&q, &s32, n).unwrap();
                let iters = if n == 1 { 10 } else { 5 };
                let t0 = std::time::Instant::now();
                let mut c64 = 0u64;
                for _ in 0..iters {
                    c64 ^= q.apply16_cpu(&s64, n).unwrap()[0];
                }
                let dt_fp = t0.elapsed().as_secs_f64() / iters as f64;
                let t1 = std::time::Instant::now();
                let mut c32 = 0u32;
                for _ in 0..iters {
                    c32 ^= apply_matrix_ring32(&q, &s32, n).unwrap()[0];
                }
                let dt_r32 = t1.elapsed().as_secs_f64() / iters as f64;
                println!(
                    "{name} n={n:2}: F_P={:6.2} ms | Ring32={:6.2} ms | speedup={:.2}x (chk={c64:x}/{c32:x})",
                    dt_fp * 1e3,
                    dt_r32 * 1e3,
                    dt_fp / dt_r32,
                );
            }
        }
    }
}
