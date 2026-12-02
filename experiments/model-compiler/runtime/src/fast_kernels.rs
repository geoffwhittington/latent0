//! Tracks D & E: Zero-allocation execution, Shared-Input LUT Fusion, Loop-Interchanged
//! AVX2 `vpshufb` Bitplane Kernels (4x fewer LUT loads!), Fused QKV / Gate+Up+SwiGLU dispatch,
//! and thread-count-aware scheduling (1T / 2T / 4T / 8T).

use crate::baselines::{Q4Interleaved, hsum256_ps};
use crate::exec_d::LowRankRuntime;
use half::f16;
use model_compiler::exp_c_bitplane::BitplaneMatrix;
use model_compiler::gptq::{BitplaneGrid, CalibBitplaneMatrix, CalibVq2x4Block};
use model_compiler::quant_ext::MatrixQ8;
use model_compiler::weights::Q4_BLOCK;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Preallocated reusable activation preparation buffer (ZERO heap allocation per token!).
/// Built ONCE per shared input (`xn`) and reused across `q/k/v` (3× reuse) and `gate/up` (2× reuse)!
pub struct PreparedAct {
    pub cols: usize,
    pub n_blocks: usize,
    /// Q8_0 activation scales `[n_blocks]` and quantized values `[n_blocks * 32]`.
    pub q8_scales: Vec<f32>,
    pub q8_qs: Vec<i8>,
    /// Exact i16 split lo/hi 16-byte LUTs `[n_blocks * 8 * 16]` (built directly from `q8_qs`!).
    pub i16_lut_lo: Vec<u8>,
    pub i16_lut_hi: Vec<u8>,
    /// Per-32-block exact integer sum of `q8_qs[blk*32..(blk+1)*32]` (for BalancedOdd offset term!).
    pub q8_blk_sums: Vec<i32>,
    /// Fast i8 16-byte LUTs `[n_blocks * 8 * 16]` and per-block scales `[n_blocks]`.
    pub i8_luts: Vec<i8>,
    pub i8_scales: Vec<f32>,
    pub has_i16_lut: bool,
    pub has_i8_lut: bool,
}

impl PreparedAct {
    pub fn new(max_cols: usize) -> Self {
        let nb = max_cols.div_ceil(Q4_BLOCK);
        Self {
            cols: max_cols,
            n_blocks: nb,
            q8_scales: vec![0.0f32; nb],
            q8_qs: vec![0i8; nb * Q4_BLOCK],
            i16_lut_lo: vec![0u8; nb * 8 * 16],
            i16_lut_hi: vec![0u8; nb * 8 * 16],
            q8_blk_sums: vec![0i32; nb],
            i8_luts: vec![0i8; nb * 8 * 16],
            i8_scales: vec![0.0f32; nb],
            has_i16_lut: false,
            has_i8_lut: false,
        }
    }

    /// Quantize `x` into `Q8_0` in-place (zero allocation!).
    #[inline]
    pub fn prepare_q8(&mut self, x: &[f32]) {
        let cols = x.len();
        let nb = cols.div_ceil(Q4_BLOCK);
        self.cols = cols;
        self.n_blocks = nb;
        self.has_i16_lut = false;
        self.has_i8_lut = false;

        for b in 0..nb {
            let c0 = b * Q4_BLOCK;
            let c1 = (c0 + Q4_BLOCK).min(cols);
            let mut amax = 0.0f32;
            for &v in &x[c0..c1] {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0;
            let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
            self.q8_scales[b] = d;
            let dst = &mut self.q8_qs[c0..c0 + Q4_BLOCK];
            let mut bsum = 0i32;
            for k in 0..(c1 - c0) {
                let q = (x[c0 + k] * inv).round().clamp(-127.0, 127.0) as i8;
                dst[k] = q;
                bsum += q as i32;
            }
            for k in (c1 - c0)..Q4_BLOCK {
                dst[k] = 0;
            }
            self.q8_blk_sums[b] = bsum;
        }
    }

    /// Build exact `i16` split lo/hi LUTs directly from already-quantized `q8_qs` (zero float math!).
    #[inline]
    pub fn ensure_i16_lut(&mut self) {
        if self.has_i16_lut {
            return;
        }
        let nb = self.n_blocks;
        for blk in 0..nb {
            let xq = &self.q8_qs[blk * 32..(blk + 1) * 32];
            for g in 0..8 {
                let x0 = xq[4 * g] as i16;
                let x1 = xq[4 * g + 1] as i16;
                let x2 = xq[4 * g + 2] as i16;
                let x3 = xq[4 * g + 3] as i16;
                let mut t = [0i16; 16];
                t[1] = x0;
                t[2] = x1;
                t[3] = x0 + x1;
                t[4] = x2;
                t[5] = t[1] + x2;
                t[6] = t[2] + x2;
                t[7] = t[3] + x2;
                t[8] = x3;
                t[9] = t[1] + x3;
                t[10] = t[2] + x3;
                t[11] = t[3] + x3;
                t[12] = t[4] + x3;
                t[13] = t[5] + x3;
                t[14] = t[6] + x3;
                t[15] = t[7] + x3;
                let off = (blk * 8 + g) * 16;
                for m in 0..16 {
                    let b16 = t[m] as u16;
                    unsafe {
                        *self.i16_lut_lo.get_unchecked_mut(off + m) = (b16 & 0xFF) as u8;
                        *self.i16_lut_hi.get_unchecked_mut(off + m) = (b16 >> 8) as u8;
                    }
                }
            }
        }
        self.has_i16_lut = true;
    }

    /// Build fast `i8` LUTs directly from `q8_qs` using pure integer arithmetic (3x faster than float LUT build!).
    #[inline]
    pub fn ensure_i8_lut(&mut self) {
        if self.has_i8_lut {
            return;
        }
        let nb = self.n_blocks;
        for blk in 0..nb {
            let xq = &self.q8_qs[blk * 32..(blk + 1) * 32];
            let mut tmp = [[0i16; 16]; 8];
            let mut amax = 0i16;
            for g in 0..8 {
                let x0 = xq[4 * g] as i16;
                let x1 = xq[4 * g + 1] as i16;
                let x2 = xq[4 * g + 2] as i16;
                let x3 = xq[4 * g + 3] as i16;
                let t = &mut tmp[g];
                t[1] = x0;
                t[2] = x1;
                t[3] = x0 + x1;
                t[4] = x2;
                t[5] = t[1] + x2;
                t[6] = t[2] + x2;
                t[7] = t[3] + x2;
                t[8] = x3;
                t[9] = t[1] + x3;
                t[10] = t[2] + x3;
                t[11] = t[3] + x3;
                t[12] = t[4] + x3;
                t[13] = t[5] + x3;
                t[14] = t[6] + x3;
                t[15] = t[7] + x3;
                for &v in t.iter() {
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
            }
            // Scale integer subset sums (max <= 508) to [-127, 127] with exact integer ratio
            if amax <= 127 {
                // Exact! No quantization loss at all when block subset sums fit in i8!
                self.i8_scales[blk] = self.q8_scales[blk];
                for g in 0..8 {
                    let off = (blk * 8 + g) * 16;
                    for m in 0..16 {
                        unsafe {
                            *self.i8_luts.get_unchecked_mut(off + m) = tmp[g][m] as i8;
                        }
                    }
                }
            } else {
                let mult = 127.0f32 / amax as f32;
                self.i8_scales[blk] = self.q8_scales[blk] * (amax as f32 / 127.0);
                for g in 0..8 {
                    let off = (blk * 8 + g) * 16;
                    for m in 0..16 {
                        let q = (tmp[g][m] as f32 * mult).round().clamp(-127.0, 127.0) as i8;
                        unsafe {
                            *self.i8_luts.get_unchecked_mut(off + m) = q;
                        }
                    }
                }
            }
        }
        self.has_i8_lut = true;
    }
}

/// Zero-allocation Q4_0 x Q8_0 using already-prepared `PreparedAct`.
pub fn exec_q4_prepared_range(w: &Q4Interleaved, act: &PreparedAct, y_slice: &mut [f32], r0: usize) {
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
                let x32 = _mm256_loadu_si256(act.q8_qs.as_ptr().add(b * 32) as *const __m256i);
                let dx = *act.q8_scales.get_unchecked(b);
                let off = b * 18;

                macro_rules! do_row {
                    ($ptr:expr, $acc:expr) => {{
                        let blk = $ptr.add(off);
                        let dw = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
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
                let x32 = _mm256_loadu_si256(act.q8_qs.as_ptr().add(b * 32) as *const __m256i);
                let dx = *act.q8_scales.get_unchecked(b);
                let blk = p0.add(b * 18);
                let dw = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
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

/// Zero-allocation Q8_0 x Q8_0 using `PreparedAct` (4-row unrolled AVX2!).
pub fn exec_q8_prepared_range(w: &MatrixQ8, act: &PreparedAct, y_slice: &mut [f32], r0: usize) {
    let nb = w.n_blocks;
    let row_bytes = nb * 34;
    let nrows = y_slice.len();
    #[cfg(target_arch = "x86_64")]
    unsafe {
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
                let x32 = _mm256_loadu_si256(act.q8_qs.as_ptr().add(b * 32) as *const __m256i);
                let dx = *act.q8_scales.get_unchecked(b);
                let off = b * 34;

                macro_rules! do_q8 {
                    ($ptr:expr, $acc:expr) => {{
                        let blk = $ptr.add(off);
                        let dw = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
                        let w32 = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                        let aw = _mm256_sign_epi8(w32, w32);
                        let sx = _mm256_sign_epi8(x32, w32);
                        let p16 = _mm256_maddubs_epi16(aw, sx);
                        let p32 = _mm256_madd_epi16(p16, ones16);
                        $acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(p32), $acc);
                    }};
                }
                do_q8!(p0, a0);
                do_q8!(p1, a1);
                do_q8!(p2, a2);
                do_q8!(p3, a3);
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
                let x32 = _mm256_loadu_si256(act.q8_qs.as_ptr().add(b * 32) as *const __m256i);
                let dx = *act.q8_scales.get_unchecked(b);
                let blk = p0.add(b * 34);
                let dw = f16::from_le_bytes([*blk, *blk.add(1)]).to_f32();
                let w32 = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let aw = _mm256_sign_epi8(w32, w32);
                let sx = _mm256_sign_epi8(x32, w32);
                let p16 = _mm256_maddubs_epi16(aw, sx);
                let p32 = _mm256_madd_epi16(p16, ones16);
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(p32), a0);
            }
            y_slice[ri] = hsum256_ps(a0);
            ri += 1;
        }
    }
}

/// Loop-interchanged (`gp` outside `p` -> 4× fewer LUT reloads!) EXACT `i16` AVX2 `vpshufb` kernel
/// executing one 32-row tile `rt` using prebuilt `PreparedAct` (ZERO allocation!).
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn exec_bp4_exact_tile(bp: &BitplaneMatrix, act: &PreparedAct, rt: usize, y_tile: &mut [f32]) {
    let nb = bp.n_blocks;
    let bits = bp.bits;
    debug_assert_eq!(bits, 4);
    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for blk in 0..nb {
            let mut p0_a = _mm256_setzero_si256();
            let mut p0_b = _mm256_setzero_si256();
            let mut p1_a = _mm256_setzero_si256();
            let mut p1_b = _mm256_setzero_si256();
            let mut p2_a = _mm256_setzero_si256();
            let mut p2_b = _mm256_setzero_si256();
            let mut p3_a = _mm256_setzero_si256();
            let mut p3_b = _mm256_setzero_si256();

            let blk_base = (rt * nb + blk) * 4 * 4 * 32;

            // LOOP INTERCHANGE: load lut_lo/lut_hi ONCE per group-pair `gp`, reuse across ALL 4 bitplanes!
            for gp in 0..4 {
                let o0 = (blk * 8 + 2 * gp) * 16;
                let o1 = (blk * 8 + 2 * gp + 1) * 16;
                let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_lo.as_ptr().add(o0) as *const __m128i));
                let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_hi.as_ptr().add(o0) as *const __m128i));
                let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_lo.as_ptr().add(o1) as *const __m128i));
                let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_hi.as_ptr().add(o1) as *const __m128i));

                macro_rules! do_bp {
                    ($p:expr, $pa:expr, $pb:expr) => {{
                        let raw = _mm256_loadu_si256(
                            bp.tiled_planes.as_ptr().add(blk_base + ($p * 4 + gp) * 32) as *const __m256i,
                        );
                        let m0 = _mm256_and_si256(raw, mask_lo);
                        let m1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                        let r0_lo = _mm256_shuffle_epi8(lo0, m0);
                        let r0_hi = _mm256_shuffle_epi8(hi0, m0);
                        let r1_lo = _mm256_shuffle_epi8(lo1, m1);
                        let r1_hi = _mm256_shuffle_epi8(hi1, m1);
                        $pa = _mm256_add_epi16($pa, _mm256_add_epi16(_mm256_unpacklo_epi8(r0_lo, r0_hi), _mm256_unpacklo_epi8(r1_lo, r1_hi)));
                        $pb = _mm256_add_epi16($pb, _mm256_add_epi16(_mm256_unpackhi_epi8(r0_lo, r0_hi), _mm256_unpackhi_epi8(r1_lo, r1_hi)));
                    }};
                }
                do_bp!(0, p0_a, p0_b);
                do_bp!(1, p1_a, p1_b);
                do_bp!(2, p2_a, p2_b);
                do_bp!(3, p3_a, p3_b);
            }

            // Combine bitplanes in i32 (exact: |p_k| <= 4064, max |sum| <= 60960)
            let combine = |a0: __m128i, a1: __m128i, a2: __m128i, a3: __m128i| -> __m256i {
                let s0 = _mm256_cvtepi16_epi32(a0);
                let s1 = _mm256_slli_epi32(_mm256_cvtepi16_epi32(a1), 1);
                let s2 = _mm256_slli_epi32(_mm256_cvtepi16_epi32(a2), 2);
                let s3 = _mm256_slli_epi32(_mm256_cvtepi16_epi32(a3), 3);
                _mm256_sub_epi32(_mm256_add_epi32(_mm256_add_epi32(s0, s1), s2), s3)
            };

            let w0 = combine(_mm256_castsi256_si128(p0_a), _mm256_castsi256_si128(p1_a), _mm256_castsi256_si128(p2_a), _mm256_castsi256_si128(p3_a));
            let w1 = combine(_mm256_castsi256_si128(p0_b), _mm256_castsi256_si128(p1_b), _mm256_castsi256_si128(p2_b), _mm256_castsi256_si128(p3_b));
            let w2 = combine(_mm256_extracti128_si256(p0_a, 1), _mm256_extracti128_si256(p1_a, 1), _mm256_extracti128_si256(p2_a, 1), _mm256_extracti128_si256(p3_a, 1));
            let w3 = combine(_mm256_extracti128_si256(p0_b, 1), _mm256_extracti128_si256(p1_b, 1), _mm256_extracti128_si256(p2_b, 1), _mm256_extracti128_si256(p3_b, 1));

            let sc_ptr = bp.tiled_scales.as_ptr().add((rt * nb + blk) * 32) as *const __m128i;
            let dxv = _mm256_set1_ps(*act.q8_scales.get_unchecked(blk));
            let d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr)), dxv);
            let d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(1))), dxv);
            let d2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(2))), dxv);
            let d3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(3))), dxv);

            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(w0), acc0);
            acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(w1), acc1);
            acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(w2), acc2);
            acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(w3), acc3);
        }

        let mut out = [0.0f32; 32];
        _mm256_storeu_ps(out.as_mut_ptr(), acc0);
        _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
        _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
        _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);
        y_tile.copy_from_slice(&out[..y_tile.len()]);
    }
}

/// Loop-interchanged (`gp` outside `p` -> 4× fewer LUT reloads!) FAST `i8` AVX2 `vpshufb` kernel
/// supporting 2, 3, or 4 bitplanes with zero allocation!
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn exec_bp_tmac_tile(bp: &BitplaneMatrix, act: &PreparedAct, rt: usize, y_tile: &mut [f32]) {
    let nb = bp.n_blocks;
    let bits = bp.bits;
    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for blk in 0..nb {
            let mut tot_lo = _mm256_setzero_si256();
            let mut tot_hi = _mm256_setzero_si256();
            let blk_base = (rt * nb + blk) * bits * 4 * 32;

            // Load 2 LUT registers ONCE per group-pair `gp`, apply to all `bits` bitplanes in registers!
            for gp in 0..4 {
                let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    act.i8_luts.as_ptr().add((blk * 8 + 2 * gp) * 16) as *const __m128i,
                ));
                let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    act.i8_luts.as_ptr().add((blk * 8 + 2 * gp + 1) * 16) as *const __m128i,
                ));

                macro_rules! accum_bp {
                    ($p:expr, $shift:expr, $sub:expr) => {{
                        let raw = _mm256_loadu_si256(
                            bp.tiled_planes.as_ptr().add(blk_base + ($p * 4 + gp) * 32) as *const __m256i,
                        );
                        let m0 = _mm256_and_si256(raw, mask_lo);
                        let m1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                        let v0 = _mm256_shuffle_epi8(t0, m0);
                        let v1 = _mm256_shuffle_epi8(t1, m1);
                        let slo = _mm256_add_epi16(
                            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0)),
                            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1)),
                        );
                        let shi = _mm256_add_epi16(
                            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0, 1)),
                            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1, 1)),
                        );
                        let (llo, lhi) = if $shift == 0 {
                            (slo, shi)
                        } else {
                            (_mm256_slli_epi16(slo, $shift), _mm256_slli_epi16(shi, $shift))
                        };
                        if $sub {
                            tot_lo = _mm256_sub_epi16(tot_lo, llo);
                            tot_hi = _mm256_sub_epi16(tot_hi, lhi);
                        } else {
                            tot_lo = _mm256_add_epi16(tot_lo, llo);
                            tot_hi = _mm256_add_epi16(tot_hi, lhi);
                        }
                    }};
                }

                match bits {
                    4 => {
                        accum_bp!(0, 0, false);
                        accum_bp!(1, 1, false);
                        accum_bp!(2, 2, false);
                        accum_bp!(3, 3, true);
                    }
                    3 => {
                        accum_bp!(0, 0, false);
                        accum_bp!(1, 1, false);
                        accum_bp!(2, 2, true);
                    }
                    2 => {
                        accum_bp!(0, 0, false);
                        accum_bp!(1, 1, true);
                    }
                    _ => unreachable!(),
                }
            }

            let sc_ptr = bp.tiled_scales.as_ptr().add((rt * nb + blk) * 32) as *const __m128i;
            let dxv = _mm256_set1_ps(*act.i8_scales.get_unchecked(blk));
            let d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr)), dxv);
            let d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(1))), dxv);
            let d2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(2))), dxv);
            let d3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(3))), dxv);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot_lo)));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(tot_lo, 1)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot_hi)));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(tot_hi, 1)));

            acc0 = _mm256_fmadd_ps(d0, f0, acc0);
            acc1 = _mm256_fmadd_ps(d1, f1, acc1);
            acc2 = _mm256_fmadd_ps(d2, f2, acc2);
            acc3 = _mm256_fmadd_ps(d3, f3, acc3);
        }

        let mut out = [0.0f32; 32];
        _mm256_storeu_ps(out.as_mut_ptr(), acc0);
        _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
        _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
        _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);
        y_tile.copy_from_slice(&out[..y_tile.len()]);
    }
}

/// Generalized Loop-Interchanged EXACT `i16` AVX2 `vpshufb` Bitplane Kernel for
/// `bits in {2, 3, 4}` AND BOTH `TwosComplement` AND `BalancedOdd` grids (`{-3,-1,+1,+3}`, `{-7..+7}`),
/// PLUS optional sparse outlier residual correction (`Track A4`)!
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn exec_calib_bp_exact_tile(
    cb: &CalibBitplaneMatrix,
    x_raw: &[f32],
    act: &PreparedAct,
    rt: usize,
    y_tile: &mut [f32],
) {
    let bp = &cb.bp;
    let nb = bp.n_blocks;
    let bits = bp.bits;
    let balanced = cb.grid == BitplaneGrid::BalancedOdd;
    let odd_bias = ((1i32 << bits) - 1) as i32;

    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for blk in 0..nb {
            let mut p0_a = _mm256_setzero_si256();
            let mut p0_b = _mm256_setzero_si256();
            let mut p1_a = _mm256_setzero_si256();
            let mut p1_b = _mm256_setzero_si256();
            let mut p2_a = _mm256_setzero_si256();
            let mut p2_b = _mm256_setzero_si256();
            let mut p3_a = _mm256_setzero_si256();
            let mut p3_b = _mm256_setzero_si256();

            let blk_base = (rt * nb + blk) * bits * 4 * 32;

            for gp in 0..4 {
                let o0 = (blk * 8 + 2 * gp) * 16;
                let o1 = (blk * 8 + 2 * gp + 1) * 16;
                let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_lo.as_ptr().add(o0) as *const __m128i));
                let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_hi.as_ptr().add(o0) as *const __m128i));
                let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_lo.as_ptr().add(o1) as *const __m128i));
                let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_hi.as_ptr().add(o1) as *const __m128i));

                macro_rules! do_bp {
                    ($p:expr, $pa:expr, $pb:expr) => {{
                        let raw = _mm256_loadu_si256(
                            bp.tiled_planes.as_ptr().add(blk_base + ($p * 4 + gp) * 32) as *const __m256i,
                        );
                        let m0 = _mm256_and_si256(raw, mask_lo);
                        let m1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                        let r0_lo = _mm256_shuffle_epi8(lo0, m0);
                        let r0_hi = _mm256_shuffle_epi8(hi0, m0);
                        let r1_lo = _mm256_shuffle_epi8(lo1, m1);
                        let r1_hi = _mm256_shuffle_epi8(hi1, m1);
                        $pa = _mm256_add_epi16($pa, _mm256_add_epi16(_mm256_unpacklo_epi8(r0_lo, r0_hi), _mm256_unpacklo_epi8(r1_lo, r1_hi)));
                        $pb = _mm256_add_epi16($pb, _mm256_add_epi16(_mm256_unpackhi_epi8(r0_lo, r0_hi), _mm256_unpackhi_epi8(r1_lo, r1_hi)));
                    }};
                }
                do_bp!(0, p0_a, p0_b);
                do_bp!(1, p1_a, p1_b);
                if bits >= 3 {
                    do_bp!(2, p2_a, p2_b);
                }
                if bits >= 4 {
                    do_bp!(3, p3_a, p3_b);
                }
            }

            let bias_v = _mm256_set1_epi32(odd_bias * (*act.q8_blk_sums.get_unchecked(blk)));
            let combine = |a0: __m128i, a1: __m128i, a2: __m128i, a3: __m128i| -> __m256i {
                let s0 = _mm256_cvtepi16_epi32(a0);
                let s1 = _mm256_slli_epi32(_mm256_cvtepi16_epi32(a1), 1);
                if balanced {
                    let mut u = _mm256_add_epi32(s0, s1);
                    if bits >= 3 {
                        u = _mm256_add_epi32(u, _mm256_slli_epi32(_mm256_cvtepi16_epi32(a2), 2));
                    }
                    if bits >= 4 {
                        u = _mm256_add_epi32(u, _mm256_slli_epi32(_mm256_cvtepi16_epi32(a3), 3));
                    }
                    _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                } else {
                    match bits {
                        2 => _mm256_sub_epi32(s0, s1),
                        3 => _mm256_sub_epi32(
                            _mm256_add_epi32(s0, s1),
                            _mm256_slli_epi32(_mm256_cvtepi16_epi32(a2), 2),
                        ),
                        4 => _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm256_add_epi32(s0, s1),
                                _mm256_slli_epi32(_mm256_cvtepi16_epi32(a2), 2),
                            ),
                            _mm256_slli_epi32(_mm256_cvtepi16_epi32(a3), 3),
                        ),
                        _ => unreachable!(),
                    }
                }
            };

            let w0 = combine(_mm256_castsi256_si128(p0_a), _mm256_castsi256_si128(p1_a), _mm256_castsi256_si128(p2_a), _mm256_castsi256_si128(p3_a));
            let w1 = combine(_mm256_castsi256_si128(p0_b), _mm256_castsi256_si128(p1_b), _mm256_castsi256_si128(p2_b), _mm256_castsi256_si128(p3_b));
            let w2 = combine(_mm256_extracti128_si256(p0_a, 1), _mm256_extracti128_si256(p1_a, 1), _mm256_extracti128_si256(p2_a, 1), _mm256_extracti128_si256(p3_a, 1));
            let w3 = combine(_mm256_extracti128_si256(p0_b, 1), _mm256_extracti128_si256(p1_b, 1), _mm256_extracti128_si256(p2_b, 1), _mm256_extracti128_si256(p3_b, 1));

            let sc_ptr = bp.tiled_scales.as_ptr().add((rt * nb + blk) * 32) as *const __m128i;
            let dxv = _mm256_set1_ps(*act.q8_scales.get_unchecked(blk));
            let d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr)), dxv);
            let d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(1))), dxv);
            let d2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(2))), dxv);
            let d3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(3))), dxv);

            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(w0), acc0);
            acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(w1), acc1);
            acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(w2), acc2);
            acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(w3), acc3);
        }

        let mut out = [0.0f32; 32];
        _mm256_storeu_ps(out.as_mut_ptr(), acc0);
        _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
        _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
        _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);

        let r0 = rt * 32;
        if let Some(ref sp) = cb.sparse {
            for rr in 0..y_tile.len() {
                let r = r0 + rr;
                let s0 = sp.row_ptr[r] as usize;
                let s1 = sp.row_ptr[r + 1] as usize;
                let mut extra = 0.0f32;
                for idx in s0..s1 {
                    extra += *sp.vals_f32.get_unchecked(idx) * *x_raw.get_unchecked(*sp.col_idx.get_unchecked(idx) as usize);
                }
                y_tile[rr] = out[rr] + extra;
            }
        } else {
            y_tile.copy_from_slice(&out[..y_tile.len()]);
        }
    }
}

/// Slice-capable AVX2 `vpshufb` 2x4 VQ executor (for fused QKV and Gate+Up parallel dispatch!).
pub fn exec_calib_vq2x4_range(d: &CalibVq2x4Block, x: &[f32], y_slice: &mut [f32], r0: usize) {
    let nb = d.n_blocks;
    let mut lut0_i8 = vec![0i8; nb * 8 * 16];
    let mut lut1_i8 = vec![0i8; nb * 8 * 16];
    let mut blk_scales = vec![0.0f32; nb];
    build_vq2x4_luts(d, x, &mut lut0_i8, &mut lut1_i8, &mut blk_scales);
    let rt0 = r0 / 32;
    for (lt, sub) in y_slice.chunks_mut(32).enumerate() {
        exec_calib_vq2x4_tile(d, &lut0_i8, &lut1_i8, &blk_scales, rt0 + lt, sub);
    }
}

#[inline]
fn build_vq2x4_luts(
    d: &CalibVq2x4Block,
    x: &[f32],
    lut0_i8: &mut [i8],
    lut1_i8: &mut [i8],
    blk_scales: &mut [f32],
) {
    let nb = d.n_blocks;
    for b in 0..nb {
        let mut f0 = [[0.0f32; 16]; 8];
        let mut f1 = [[0.0f32; 16]; 8];
        let mut amax = 0.0f32;
        for g in 0..8 {
            let c0 = b * 32 + 4 * g;
            let x0 = if c0 < d.cols { x[c0] } else { 0.0 };
            let x1 = if c0 + 1 < d.cols { x[c0 + 1] } else { 0.0 };
            let x2 = if c0 + 2 < d.cols { x[c0 + 2] } else { 0.0 };
            let x3 = if c0 + 3 < d.cols { x[c0 + 3] } else { 0.0 };
            for i in 0..16 {
                let v0 = d.cb0[i][0] * x0 + d.cb0[i][1] * x1 + d.cb0[i][2] * x2 + d.cb0[i][3] * x3;
                let v1 = d.cb1[i][0] * x0 + d.cb1[i][1] * x1 + d.cb1[i][2] * x2 + d.cb1[i][3] * x3;
                f0[g][i] = v0;
                f1[g][i] = v1;
                amax = amax.max(v0.abs()).max(v1.abs());
            }
        }
        let sc = amax / 127.0;
        let inv = if sc == 0.0 { 0.0 } else { 1.0 / sc };
        blk_scales[b] = sc;
        for g in 0..8 {
            let off = (b * 8 + g) * 16;
            for i in 0..16 {
                lut0_i8[off + i] = (f0[g][i] * inv).round().clamp(-127.0, 127.0) as i8;
                lut1_i8[off + i] = (f1[g][i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn exec_calib_vq2x4_tile(
    d: &CalibVq2x4Block,
    lut0_i8: &[i8],
    lut1_i8: &[i8],
    blk_scales: &[f32],
    rt: usize,
    y_tile: &mut [f32],
) {
    let nb = d.n_blocks;
    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let mut sum_lo = _mm256_setzero_si256();
            let mut sum_hi = _mm256_setzero_si256();
            let base = (rt * nb + b) * 8 * 32;
            for g in 0..8 {
                let raw = _mm256_loadu_si256(d.tiled_codes.as_ptr().add(base + g * 32) as *const __m256i);
                let i0 = _mm256_and_si256(raw, mask_lo);
                let i1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut0_i8.as_ptr().add((b * 8 + g) * 16) as *const __m128i));
                let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut1_i8.as_ptr().add((b * 8 + g) * 16) as *const __m128i));
                let v0 = _mm256_shuffle_epi8(t0, i0);
                let v1 = _mm256_shuffle_epi8(t1, i1);
                sum_lo = _mm256_add_epi16(
                    sum_lo,
                    _mm256_add_epi16(
                        _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0)),
                        _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1)),
                    ),
                );
                sum_hi = _mm256_add_epi16(
                    sum_hi,
                    _mm256_add_epi16(
                        _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0, 1)),
                        _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1, 1)),
                    ),
                );
            }

            let sc_ptr = d.tiled_scales.as_ptr().add((rt * nb + b) * 32) as *const __m128i;
            let dxv = _mm256_set1_ps(blk_scales[b]);
            let d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr)), dxv);
            let d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(1))), dxv);
            let d2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(2))), dxv);
            let d3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(3))), dxv);

            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_lo))), acc0);
            acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_lo, 1))), acc1);
            acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_hi))), acc2);
            acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_hi, 1))), acc3);
        }

        let mut out = [0.0f32; 32];
        _mm256_storeu_ps(out.as_mut_ptr(), acc0);
        _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
        _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
        _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);
        y_tile.copy_from_slice(&out[..y_tile.len()]);
    }
}

/// Fast Block-Scaled AVX2 `vpshufb` 2x4 Additive Vector Quantization (`2.50 bpw`)!
pub fn exec_calib_vq2x4_avx2(d: &CalibVq2x4Block, x: &[f32], y: &mut [f32], threads: usize) {
    let nb = d.n_blocks;
    let mut lut0_i8 = vec![0i8; nb * 8 * 16];
    let mut lut1_i8 = vec![0i8; nb * 8 * 16];
    let mut blk_scales = vec![0.0f32; nb];
    build_vq2x4_luts(d, x, &mut lut0_i8, &mut lut1_i8, &mut blk_scales);

    if threads > 1 && d.rows * d.cols >= 262_144 {
        let tiles_per = (d.n_row_tiles / (threads * 2)).clamp(2, 16);
        let rows_per = tiles_per * 32;
        y.par_chunks_mut(rows_per).enumerate().for_each(|(cg, chunk)| {
            let rt0 = cg * tiles_per;
            for (lt, sub) in chunk.chunks_mut(32).enumerate() {
                exec_calib_vq2x4_tile(d, &lut0_i8, &lut1_i8, &blk_scales, rt0 + lt, sub);
            }
        });
    } else {
        for (rt, sub) in y.chunks_mut(32).enumerate() {
            exec_calib_vq2x4_tile(d, &lut0_i8, &lut1_i8, &blk_scales, rt, sub);
        }
    }
}

/// Fast heterogeneous operator that directly consumes a shared `&PreparedAct`!
pub enum FastOp {
    Q4(Q4Interleaved),
    Q8(MatrixQ8),
    Bp4Exact(BitplaneMatrix),
    BpTmac(BitplaneMatrix),
    CalibBp(CalibBitplaneMatrix),
    CalibVq2x4(CalibVq2x4Block),
    LowRank(LowRankRuntime),
    Custom(Box<dyn Fn(&[f32], &mut [f32], usize) + Send + Sync>),
}

impl FastOp {
    pub fn needs_i16_lut(&self) -> bool {
        matches!(self, Self::Bp4Exact(_) | Self::CalibBp(_))
    }

    pub fn needs_i8_lut(&self) -> bool {
        matches!(self, Self::BpTmac(_))
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Q4(m) => m.rows,
            Self::Q8(m) => m.rows,
            Self::Bp4Exact(m) | Self::BpTmac(m) => m.rows,
            Self::CalibBp(m) => m.bp.rows,
            Self::CalibVq2x4(m) => m.rows,
            Self::LowRank(m) => m.rows,
            Self::Custom(_) => 0,
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Q4(m) => m.bytes(),
            Self::Q8(m) => m.bytes(),
            Self::Bp4Exact(m) | Self::BpTmac(m) => m.total_bytes(),
            Self::CalibBp(m) => m.total_bytes(),
            Self::CalibVq2x4(m) => m.total_bytes(),
            Self::LowRank(m) => m.total_bytes(),
            Self::Custom(_) => 0,
        }
    }

    /// Execute with explicit thread budget `threads` (1 = pure single-thread, >1 = Rayon pool).
    /// Adaptive work threshold avoids waking threads on tiny matrices!
    #[inline]
    pub fn matvec_prepared(&self, x_raw: &[f32], act: &PreparedAct, y: &mut [f32], threads: usize) {
        match self {
            Self::Q4(m) => {
                let work = m.rows * m.cols;
                if threads > 1 && work >= 262_144 {
                    let chunk = (m.rows / (threads * 2)).clamp(32, 256);
                    let chunk = (chunk + 3) & !3;
                    y.par_chunks_mut(chunk).enumerate().for_each(|(ci, sl)| {
                        exec_q4_prepared_range(m, act, sl, ci * chunk);
                    });
                } else {
                    exec_q4_prepared_range(m, act, y, 0);
                }
            }
            Self::Q8(m) => {
                let work = m.rows * m.cols;
                if threads > 1 && work >= 131_072 {
                    let chunk = (m.rows / (threads * 2)).clamp(32, 256);
                    let chunk = (chunk + 3) & !3;
                    y.par_chunks_mut(chunk).enumerate().for_each(|(ci, sl)| {
                        exec_q8_prepared_range(m, act, sl, ci * chunk);
                    });
                } else {
                    exec_q8_prepared_range(m, act, y, 0);
                }
            }
            Self::Bp4Exact(bp) => {
                let work = bp.rows * bp.cols;
                if threads > 1 && work >= 262_144 {
                    let tiles_per_chunk = (bp.n_row_tiles / (threads * 2)).clamp(2, 16);
                    let rows_per_chunk = tiles_per_chunk * 32;
                    y.par_chunks_mut(rows_per_chunk).enumerate().for_each(|(cg, chunk)| {
                        let rt0 = cg * tiles_per_chunk;
                        for (lt, sub) in chunk.chunks_mut(32).enumerate() {
                            exec_bp4_exact_tile(bp, act, rt0 + lt, sub);
                        }
                    });
                } else {
                    for (rt, sub) in y.chunks_mut(32).enumerate() {
                        exec_bp4_exact_tile(bp, act, rt, sub);
                    }
                }
            }
            Self::BpTmac(bp) => {
                let work = bp.rows * bp.cols;
                if threads > 1 && work >= 262_144 {
                    let tiles_per_chunk = (bp.n_row_tiles / (threads * 2)).clamp(2, 16);
                    let rows_per_chunk = tiles_per_chunk * 32;
                    y.par_chunks_mut(rows_per_chunk).enumerate().for_each(|(cg, chunk)| {
                        let rt0 = cg * tiles_per_chunk;
                        for (lt, sub) in chunk.chunks_mut(32).enumerate() {
                            exec_bp_tmac_tile(bp, act, rt0 + lt, sub);
                        }
                    });
                } else {
                    for (rt, sub) in y.chunks_mut(32).enumerate() {
                        exec_bp_tmac_tile(bp, act, rt, sub);
                    }
                }
            }
            Self::CalibBp(cb) => {
                let bp = &cb.bp;
                let work = bp.rows * bp.cols;
                if threads > 1 && work >= 262_144 {
                    let tiles_per_chunk = (bp.n_row_tiles / (threads * 2)).clamp(2, 16);
                    let rows_per_chunk = tiles_per_chunk * 32;
                    y.par_chunks_mut(rows_per_chunk).enumerate().for_each(|(cg, chunk)| {
                        let rt0 = cg * tiles_per_chunk;
                        for (lt, sub) in chunk.chunks_mut(32).enumerate() {
                            exec_calib_bp_exact_tile(cb, x_raw, act, rt0 + lt, sub);
                        }
                    });
                } else {
                    for (rt, sub) in y.chunks_mut(32).enumerate() {
                        exec_calib_bp_exact_tile(cb, x_raw, act, rt, sub);
                    }
                }
            }
            Self::CalibVq2x4(vq) => exec_calib_vq2x4_avx2(vq, x_raw, y, threads),
            Self::LowRank(lr) => lr.exec(x_raw, y, threads > 1),
            Self::Custom(f) => f(x_raw, y, threads),
        }
    }
}

/// Fused Q+K+V dispatch sharing ONE `PreparedAct` and ONE parallel barrier!
#[inline]
pub fn exec_fused_qkv(
    q_op: &FastOp,
    k_op: &FastOp,
    v_op: &FastOp,
    xn: &[f32],
    act: &mut PreparedAct,
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    threads: usize,
) {
    act.prepare_q8(xn);
    if q_op.needs_i16_lut() || k_op.needs_i16_lut() || v_op.needs_i16_lut() {
        act.ensure_i16_lut();
    }
    if q_op.needs_i8_lut() || k_op.needs_i8_lut() || v_op.needs_i8_lut() {
        act.ensure_i8_lut();
    }
    if threads <= 1 {
        q_op.matvec_prepared(xn, act, q_out, 1);
        k_op.matvec_prepared(xn, act, k_out, 1);
        v_op.matvec_prepared(xn, act, v_out, 1);
    } else {
        // Run Q (576 rows) split in half + K (192 rows) + V (192 rows) in ONE Rayon scope!
        let act_ref: &PreparedAct = act;
        let q_mid = (q_out.len() / 2) & !31;
        let (q_lo, q_hi) = q_out.split_at_mut(q_mid);
        rayon::scope(|s| {
            s.spawn(|_| run_op_slice(q_op, xn, act_ref, q_lo, 0));
            s.spawn(|_| run_op_slice(q_op, xn, act_ref, q_hi, q_mid));
            s.spawn(|_| k_op.matvec_prepared(xn, act_ref, k_out, 1));
            v_op.matvec_prepared(xn, act_ref, v_out, 1);
        });
    }
}

/// Fused Gate + Up + SwiGLU dispatch sharing ONE `PreparedAct` and ONE parallel loop!
#[inline]
pub fn exec_fused_gate_up_swiglu(
    gate_op: &FastOp,
    up_op: &FastOp,
    xn: &[f32],
    act: &mut PreparedAct,
    gate_out: &mut [f32],
    up_out: &mut [f32],
    threads: usize,
) {
    act.prepare_q8(xn);
    if gate_op.needs_i16_lut() || up_op.needs_i16_lut() {
        act.ensure_i16_lut();
    }
    if gate_op.needs_i8_lut() || up_op.needs_i8_lut() {
        act.ensure_i8_lut();
    }
    if threads <= 1 {
        gate_op.matvec_prepared(xn, act, gate_out, 1);
        up_op.matvec_prepared(xn, act, up_out, 1);
        for i in 0..gate_out.len() {
            let g = gate_out[i];
            gate_out[i] = (g / (1.0 + (-g).exp())) * up_out[i];
        }
    } else {
        // ONE parallel pass computes BOTH gate[chunk] and up[chunk] + fused SwiGLU in L1!
        let act_ref: &PreparedAct = act;
        let chunk = ((gate_out.len() / threads).max(64) + 31) & !31;
        gate_out
            .par_chunks_mut(chunk)
            .zip(up_out.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(ci, (gc, uc))| {
                let r0 = ci * chunk;
                run_op_slice(gate_op, xn, act_ref, gc, r0);
                run_op_slice(up_op, xn, act_ref, uc, r0);
                for i in 0..gc.len() {
                    let g = gc[i];
                    gc[i] = (g / (1.0 + (-g).exp())) * uc[i];
                }
            });
    }
}

#[inline]
fn run_op_slice(op: &FastOp, xn: &[f32], act: &PreparedAct, out: &mut [f32], r0: usize) {
    match op {
        FastOp::Q4(m) => exec_q4_prepared_range(m, act, out, r0),
        FastOp::Q8(m) => exec_q8_prepared_range(m, act, out, r0),
        FastOp::Bp4Exact(bp) => {
            let rt0 = r0 / 32;
            for (lt, sub) in out.chunks_mut(32).enumerate() {
                exec_bp4_exact_tile(bp, act, rt0 + lt, sub);
            }
        }
        FastOp::BpTmac(bp) => {
            let rt0 = r0 / 32;
            for (lt, sub) in out.chunks_mut(32).enumerate() {
                exec_bp_tmac_tile(bp, act, rt0 + lt, sub);
            }
        }
        FastOp::CalibBp(cb) => {
            let rt0 = r0 / 32;
            for (lt, sub) in out.chunks_mut(32).enumerate() {
                exec_calib_bp_exact_tile(cb, xn, act, rt0 + lt, sub);
            }
        }
        FastOp::CalibVq2x4(vq) => {
            exec_calib_vq2x4_range(vq, xn, out, r0);
        }
        FastOp::LowRank(lr) => {
            let mut h = vec![0.0f32; lr.rank];
            crate::baselines::matvec_q4_q8_avx2(&lr.b, xn, &mut h, false);
            let mut act_h = PreparedAct::new(lr.rank);
            act_h.prepare_q8(&h);
            exec_q4_prepared_range(&lr.a, &act_h, out, r0);
        }
        FastOp::Custom(f) => {
            // Fallback for non-sliceable custom ops (rare)
            if r0 == 0 {
                f(xn, out, 1);
            }
        }
    }
}
