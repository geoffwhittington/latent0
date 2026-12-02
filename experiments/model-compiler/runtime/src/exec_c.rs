//! §7 Experiment C Runtime: Bitplane LUT Execution Kernels.
//!
//! ALL kernels include 100% of activation LUT construction cost on every call!
//!
//! Variants:
//! - C1 (`exec_bitplane_scalar_f32`): Exact FP32 16-entry subset-sum LUT, scalar lookup.
//! - C2 (`exec_bitplane_avx2_i16_exact`): **EXACT** `Q4_0 × Q8_0` using split lo/hi `i16`
//!   `vpshufb` (`_mm256_shuffle_epi8`) — zero extra LUT quantization noise!
//! - C3 (`exec_bitplane_avx2_i8_fast`): T-MAC style fast `i8` `vpshufb` LUT — ALL 8 groups × ALL
//!   bitplanes accumulate in pure 16-lane `i16` AVX2 registers (proven overflow-free: max `15,240 < 32,767`!),
//!   supporting 4-bit, 3-bit, and 2-bit weights, 1T and Rayon MT, plus batch=4/16!
//! - C4 (`exec_bitplane_fp_exact`): Exact `F_P` (`P = 2^61 - 1`) Four-Russians bitplane kernel
//!   for Latent0 secret shares — zero per-weight field multiplications!

use latent0_field::{reduce_i128, to_signed};
use model_compiler::exp_c_bitplane::{BitplaneFpMatrix, BitplaneMatrix};
use model_compiler::weights::Q4_BLOCK;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Build 16 exact subset sums for 4 values using Gray/binary incremental additions (15 adds).
#[inline(always)]
fn build_lut16_f32(x0: f32, x1: f32, x2: f32, x3: f32) -> [f32; 16] {
    let mut t = [0.0f32; 16];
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
    t
}

#[inline(always)]
fn build_lut16_i16(x0: i16, x1: i16, x2: i16, x3: i16) -> [i16; 16] {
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
    t
}

/// C1: Exact FP32 scalar bitplane LUT (NUMERICALLY EQUIVALENT to exact Q4_0!).
pub fn exec_bitplane_scalar_f32(bp: &BitplaneMatrix, x: &[f32], y: &mut [f32]) {
    let nb = bp.n_blocks;
    let bits = bp.bits;
    y.fill(0.0);

    // Precompute all 8 * nb LUTs once (8 * 16 floats = 512 bytes per 32-col block)
    let mut luts = vec![[0.0f32; 16]; nb * 8];
    for blk in 0..nb {
        let c0 = blk * Q4_BLOCK;
        for g in 0..8 {
            let get = |k: usize| -> f32 {
                let c = c0 + 4 * g + k;
                if c < bp.cols { x[c] } else { 0.0 }
            };
            luts[blk * 8 + g] = build_lut16_f32(get(0), get(1), get(2), get(3));
        }
    }

    let sign_bp = bits - 1;
    for rt in 0..bp.n_row_tiles {
        let r0 = rt * 32;
        let r_cnt = (bp.rows - r0).min(32);
        for blk in 0..nb {
            let sc = &bp.tiled_scales[(rt * nb + blk) * 32..];
            let mut bsum = [0.0f32; 32];
            for p in 0..bits {
                let w_p = if p == sign_bp {
                    -((1 << p) as f32)
                } else {
                    (1 << p) as f32
                };
                for gp in 0..4 {
                    let lut0 = &luts[blk * 8 + 2 * gp];
                    let lut1 = &luts[blk * 8 + 2 * gp + 1];
                    let off = (((rt * nb + blk) * bits + p) * 4 + gp) * 32;
                    let bytes = &bp.tiled_planes[off..off + 32];
                    for rr in 0..r_cnt {
                        let b = bytes[rr];
                        let s = lut0[(b & 0x0F) as usize] + lut1[(b >> 4) as usize];
                        bsum[rr] += w_p * s;
                    }
                }
            }
            for rr in 0..r_cnt {
                y[r0 + rr] += bsum[rr] * sc[rr].to_f32();
            }
        }
    }
}

/// C2: EXACT integer `Q4_0 × Q8_0` AVX2 Bitplane LUT via split lo/hi-byte `i16` `vpshufb`.
/// Bit-identical to exact integer `Q4_0 × Q8_0` (zero extra LUT quantization loss)!
pub fn exec_bitplane_avx2_i16_exact(
    bp: &BitplaneMatrix,
    x: &[f32],
    y: &mut [f32],
    multithreaded: bool,
) {
    let nb = bp.n_blocks;
    let bits = bp.bits;

    // 1. Build Q8_0 activation + exact i16 split lo/hi 16-byte LUTs for every (blk, group)
    let mut lut_lo = vec![0u8; nb * 8 * 16];
    let mut lut_hi = vec![0u8; nb * 8 * 16];
    let mut x_scales = vec![0.0f32; nb];

    for blk in 0..nb {
        let c0 = blk * Q4_BLOCK;
        let c1 = (c0 + Q4_BLOCK).min(bp.cols);
        let mut amax = 0.0f32;
        for &v in &x[c0..c1] {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        x_scales[blk] = d;

        let mut xq = [0i16; 32];
        for k in 0..(c1 - c0) {
            xq[k] = (x[c0 + k] * inv).round().clamp(-127.0, 127.0) as i16;
        }
        for g in 0..8 {
            let t = build_lut16_i16(xq[4 * g], xq[4 * g + 1], xq[4 * g + 2], xq[4 * g + 3]);
            let off = (blk * 8 + g) * 16;
            for m in 0..16 {
                let bits16 = t[m] as u16;
                lut_lo[off + m] = (bits16 & 0xFF) as u8;
                lut_hi[off + m] = (bits16 >> 8) as u8;
            }
        }
    }

    let run_tile = |rt: usize, y_tile: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let mask_lo = _mm256_set1_epi8(0x0F);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();

            let sign_bp = bits - 1;
            for blk in 0..nb {
                let mut sum32_0 = _mm256_setzero_si256(); // rows 0..8
                let mut sum32_1 = _mm256_setzero_si256(); // rows 8..16
                let mut sum32_2 = _mm256_setzero_si256(); // rows 16..24
                let mut sum32_3 = _mm256_setzero_si256(); // rows 24..32

                for p in 0..bits {
                    let mut p_lo16 = _mm256_setzero_si256(); // 16 x i16 (rows 0..16)
                    let mut p_hi16 = _mm256_setzero_si256(); // 16 x i16 (rows 16..32)

                    let bp_base = ((rt * nb + blk) * bits + p) * 4 * 32;
                    for gp in 0..4 {
                        let raw = _mm256_loadu_si256(
                            bp.tiled_planes.as_ptr().add(bp_base + gp * 32) as *const __m256i,
                        );
                        let m0 = _mm256_and_si256(raw, mask_lo);
                        let m1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

                        let o0 = (blk * 8 + 2 * gp) * 16;
                        let o1 = (blk * 8 + 2 * gp + 1) * 16;

                        let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            lut_lo.as_ptr().add(o0) as *const __m128i,
                        ));
                        let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            lut_hi.as_ptr().add(o0) as *const __m128i,
                        ));
                        let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            lut_lo.as_ptr().add(o1) as *const __m128i,
                        ));
                        let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            lut_hi.as_ptr().add(o1) as *const __m128i,
                        ));

                        let r0_lo = _mm256_shuffle_epi8(lo0, m0);
                        let r0_hi = _mm256_shuffle_epi8(hi0, m0);
                        let r1_lo = _mm256_shuffle_epi8(lo1, m1);
                        let r1_hi = _mm256_shuffle_epi8(hi1, m1);

                        // Reconstruct exact i16: lanes 0..15 in 128-bit lane 0, lanes 16..31 in lane 1
                        // Careful: unpacklo_epi8 interleaves bytes 0..7 in lane0 & 16..23 in lane1!
                        let v0_a = _mm256_unpacklo_epi8(r0_lo, r0_hi); // [r0..r7 | r16..r23]
                        let v0_b = _mm256_unpackhi_epi8(r0_lo, r0_hi); // [r8..r15 | r24..r31]
                        let v1_a = _mm256_unpacklo_epi8(r1_lo, r1_hi);
                        let v1_b = _mm256_unpackhi_epi8(r1_lo, r1_hi);

                        p_lo16 = _mm256_add_epi16(p_lo16, _mm256_add_epi16(v0_a, v1_a));
                        p_hi16 = _mm256_add_epi16(p_hi16, _mm256_add_epi16(v0_b, v1_b));
                    }

                    // Convert [r0..r7 | r16..r23] and [r8..r15 | r24..r31] to 4 x i32 vectors
                    let w0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(p_lo16)); // r0..r7
                    let w1 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(p_hi16)); // r8..r15
                    let w2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(p_lo16, 1)); // r16..r23
                    let w3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(p_hi16, 1)); // r24..r31

                    if p == sign_bp {
                        let s = p as i32;
                        sum32_0 = _mm256_sub_epi32(sum32_0, _mm256_sllv_epi32(w0, _mm256_set1_epi32(s)));
                        sum32_1 = _mm256_sub_epi32(sum32_1, _mm256_sllv_epi32(w1, _mm256_set1_epi32(s)));
                        sum32_2 = _mm256_sub_epi32(sum32_2, _mm256_sllv_epi32(w2, _mm256_set1_epi32(s)));
                        sum32_3 = _mm256_sub_epi32(sum32_3, _mm256_sllv_epi32(w3, _mm256_set1_epi32(s)));
                    } else if p == 0 {
                        sum32_0 = _mm256_add_epi32(sum32_0, w0);
                        sum32_1 = _mm256_add_epi32(sum32_1, w1);
                        sum32_2 = _mm256_add_epi32(sum32_2, w2);
                        sum32_3 = _mm256_add_epi32(sum32_3, w3);
                    } else {
                        let s = _mm256_set1_epi32(p as i32);
                        sum32_0 = _mm256_add_epi32(sum32_0, _mm256_sllv_epi32(w0, s));
                        sum32_1 = _mm256_add_epi32(sum32_1, _mm256_sllv_epi32(w1, s));
                        sum32_2 = _mm256_add_epi32(sum32_2, _mm256_sllv_epi32(w2, s));
                        sum32_3 = _mm256_add_epi32(sum32_3, _mm256_sllv_epi32(w3, s));
                    }
                }

                // Scale by dw * dx (F16C hardware `_mm256_cvtph_ps` converts 8 f16 -> 8 f32 in 1 inst!)
                let sc_ptr = bp.tiled_scales.as_ptr().add((rt * nb + blk) * 32) as *const __m128i;
                let dxv = _mm256_set1_ps(x_scales[blk]);
                let d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr)), dxv);
                let d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(1))), dxv);
                let d2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(2))), dxv);
                let d3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(3))), dxv);

                acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(sum32_0), acc0);
                acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(sum32_1), acc1);
                acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(sum32_2), acc2);
                acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(sum32_3), acc3);
            }

            let mut out = [0.0f32; 32];
            _mm256_storeu_ps(out.as_mut_ptr(), acc0);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
            _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
            _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);
            let n = y_tile.len();
            y_tile.copy_from_slice(&out[..n]);
        }
    };

    if multithreaded && bp.n_row_tiles >= 16 {
        // Group 4 row-tiles (128 rows) per Rayon task for balanced 4-core / 8-thread scaling
        y.par_chunks_mut(128).enumerate().for_each(|(cg, chunk)| {
            let rt0 = cg * 4;
            for (local_rt, sub) in chunk.chunks_mut(32).enumerate() {
                run_tile(rt0 + local_rt, sub);
            }
        });
    } else {
        for (rt, chunk) in y.chunks_mut(32).enumerate() {
            run_tile(rt, chunk);
        }
    }
}

/// C3: T-MAC Fast `i8` AVX2 `vpshufb` Bitplane LUT kernel (supports b = 2, 3, 4 bits!).
///
/// Key optimization:
/// - Precomputes `i8` 16-byte LUTs per 4-col group with one shared block scale `s_blk = max(|S|) / 127.0`.
/// - ALL 8 groups × ALL `b` bitplanes stay inside 16-lane `i16` AVX2 registers (`max |sum| = 15 * 8 * 127 = 15,240 < 32,767` — mathematically guaranteed zero overflow!).
/// - Uses hardware F16C `_mm256_cvtph_ps` to load 8 block scales in ONE instruction!
pub fn exec_bitplane_avx2_i8_fast(
    bp: &BitplaneMatrix,
    x: &[f32],
    y: &mut [f32],
    multithreaded: bool,
) {
    let nb = bp.n_blocks;
    let bits = bp.bits;

    let mut luts_i8 = vec![0i8; nb * 8 * 16];
    let mut blk_scales = vec![0.0f32; nb];

    for blk in 0..nb {
        let c0 = blk * Q4_BLOCK;
        let mut f_luts = [[0.0f32; 16]; 8];
        let mut amax = 0.0f32;
        for g in 0..8 {
            let get = |k: usize| -> f32 {
                let c = c0 + 4 * g + k;
                if c < bp.cols { x[c] } else { 0.0 }
            };
            let t = build_lut16_f32(get(0), get(1), get(2), get(3));
            for &v in &t {
                amax = amax.max(v.abs());
            }
            f_luts[g] = t;
        }
        let sc = amax / 127.0;
        let inv = if sc == 0.0 { 0.0 } else { 1.0 / sc };
        blk_scales[blk] = sc;
        for g in 0..8 {
            let off = (blk * 8 + g) * 16;
            for m in 0..16 {
                luts_i8[off + m] = (f_luts[g][m] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    let run_tile = |rt: usize, y_tile: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let mask_lo = _mm256_set1_epi8(0x0F);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();

            let sign_bp = bits - 1;
            for blk in 0..nb {
                // Accumulate ALL bitplanes in pure i16 (zero overflow: |val| <= 15240 < 32767)!
                let mut tot_lo16 = _mm256_setzero_si256(); // rows 0..16
                let mut tot_hi16 = _mm256_setzero_si256(); // rows 16..32

                for p in 0..bits {
                    let mut p_lo16 = _mm256_setzero_si256();
                    let mut p_hi16 = _mm256_setzero_si256();
                    let bp_base = ((rt * nb + blk) * bits + p) * 4 * 32;

                    for gp in 0..4 {
                        let raw = _mm256_loadu_si256(
                            bp.tiled_planes.as_ptr().add(bp_base + gp * 32) as *const __m256i,
                        );
                        let m0 = _mm256_and_si256(raw, mask_lo);
                        let m1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

                        let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            luts_i8.as_ptr().add((blk * 8 + 2 * gp) * 16) as *const __m128i,
                        ));
                        let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            luts_i8.as_ptr().add((blk * 8 + 2 * gp + 1) * 16) as *const __m128i,
                        ));

                        let v0 = _mm256_shuffle_epi8(t0, m0);
                        let v1 = _mm256_shuffle_epi8(t1, m1);

                        let a0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0));
                        let a1 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1));
                        let b0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0, 1));
                        let b1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1, 1));

                        p_lo16 = _mm256_add_epi16(p_lo16, _mm256_add_epi16(a0, a1));
                        p_hi16 = _mm256_add_epi16(p_hi16, _mm256_add_epi16(b0, b1));
                    }

                    // Bitplane shift-and-add in i16!
                    if p == sign_bp {
                        match p {
                            1 => {
                                tot_lo16 = _mm256_sub_epi16(tot_lo16, _mm256_slli_epi16(p_lo16, 1));
                                tot_hi16 = _mm256_sub_epi16(tot_hi16, _mm256_slli_epi16(p_hi16, 1));
                            }
                            2 => {
                                tot_lo16 = _mm256_sub_epi16(tot_lo16, _mm256_slli_epi16(p_lo16, 2));
                                tot_hi16 = _mm256_sub_epi16(tot_hi16, _mm256_slli_epi16(p_hi16, 2));
                            }
                            3 => {
                                tot_lo16 = _mm256_sub_epi16(tot_lo16, _mm256_slli_epi16(p_lo16, 3));
                                tot_hi16 = _mm256_sub_epi16(tot_hi16, _mm256_slli_epi16(p_hi16, 3));
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        match p {
                            0 => {
                                tot_lo16 = _mm256_add_epi16(tot_lo16, p_lo16);
                                tot_hi16 = _mm256_add_epi16(tot_hi16, p_hi16);
                            }
                            1 => {
                                tot_lo16 = _mm256_add_epi16(tot_lo16, _mm256_slli_epi16(p_lo16, 1));
                                tot_hi16 = _mm256_add_epi16(tot_hi16, _mm256_slli_epi16(p_hi16, 1));
                            }
                            2 => {
                                tot_lo16 = _mm256_add_epi16(tot_lo16, _mm256_slli_epi16(p_lo16, 2));
                                tot_hi16 = _mm256_add_epi16(tot_hi16, _mm256_slli_epi16(p_hi16, 2));
                            }
                            _ => unreachable!(),
                        }
                    }
                }

                let sc_ptr = bp.tiled_scales.as_ptr().add((rt * nb + blk) * 32) as *const __m128i;
                let dxv = _mm256_set1_ps(blk_scales[blk]);
                let d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr)), dxv);
                let d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(1))), dxv);
                let d2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(2))), dxv);
                let d3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(3))), dxv);

                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot_lo16)));
                let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(tot_lo16, 1)));
                let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot_hi16)));
                let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(tot_hi16, 1)));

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
            let n = y_tile.len();
            y_tile.copy_from_slice(&out[..n]);
        }
    };

    if multithreaded && bp.n_row_tiles >= 16 {
        // Group 4 row-tiles (128 rows) per Rayon task for balanced 4-core / 8-thread scaling
        y.par_chunks_mut(128).enumerate().for_each(|(cg, chunk)| {
            let rt0 = cg * 4;
            for (local_rt, sub) in chunk.chunks_mut(32).enumerate() {
                run_tile(rt0 + local_rt, sub);
            }
        });
    } else {
        for (rt, chunk) in y.chunks_mut(32).enumerate() {
            run_tile(rt, chunk);
        }
    }
}

/// C4: Exact Finite-Field (`F_P`, `P = 2^61 - 1`) Bitplane Four-Russians matvec for Latent0!
///
/// Precomputes exact signed `i128` 16-entry subset sums for every 4-column group of the secret share
/// vector `s_fp` (15 additions per 4 columns, zero multiplications!), then evaluates all rows via
/// pure table lookups + shifts (`<< 1`, `<< 2`, `- << 3`) + ONE multiplication by `m_{r,g}` per 32 cols!
/// Output is **100% BIT-IDENTICAL mod P** to `latent0_kernel::Q4Matrix::apply(s_fp, 1)`!
pub fn exec_bitplane_fp_exact(bp: &BitplaneFpMatrix, s_fp: &[u64], multithreaded: bool) -> Vec<u64> {
    assert_eq!(s_fp.len(), bp.cols);
    let ng = bp.n_groups;

    // Build exact i128 16-entry subset-sum LUTs for every 4-col group (8 per 32-col group)
    let mut luts = vec![[0i128; 16]; ng * 8];
    for g in 0..ng {
        for sg in 0..8 {
            let get = |k: usize| -> i128 {
                let c = g * 32 + sg * 4 + k;
                if c < bp.cols { to_signed(s_fp[c]) as i128 } else { 0 }
            };
            let x0 = get(0);
            let x1 = get(1);
            let x2 = get(2);
            let x3 = get(3);
            let t = &mut luts[g * 8 + sg];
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
        }
    }

    let eval_row = |r: usize| -> u64 {
        let mut row_acc = 0i128;
        let p_base = r * ng * 16;
        let s_base = r * ng;
        for g in 0..ng {
            let m = bp.scales[s_base + g] as i128;
            if m == 0 {
                continue;
            }
            let ptr = &bp.planes[p_base + g * 16..p_base + (g + 1) * 16];
            let lbase = g * 8;
            let mut gsum = 0i128;
            for bp_idx in 0..4 {
                let mut psum = 0i128;
                for gp in 0..4 {
                    let b = ptr[bp_idx * 4 + gp];
                    unsafe {
                        psum += *luts.get_unchecked(lbase + 2 * gp).get_unchecked((b & 0x0F) as usize);
                        psum += *luts.get_unchecked(lbase + 2 * gp + 1).get_unchecked((b >> 4) as usize);
                    }
                }
                if bp_idx == 3 {
                    gsum -= psum << 3;
                } else {
                    gsum += psum << bp_idx;
                }
            }
            row_acc += m * gsum;
        }
        reduce_i128(row_acc)
    };

    if multithreaded && bp.rows >= 64 {
        (0..bp.rows).into_par_iter().map(eval_row).collect()
    } else {
        (0..bp.rows).map(eval_row).collect()
    }
}
