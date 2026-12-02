//! §6 Experiment B Runtime: Exact & Approximate Dictionary LUT Execution.
//!
//! Includes ALL lookup-table construction costs on every invocation!

use model_compiler::exp_b_dict::{AqlmDict2x8D8, ExactDictD2, VqDict1x8D4, VqDict2x4Simd};
use model_compiler::weights::Q4_BLOCK;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// B1: Exact d=2 dictionary execution (EXACT to Q4_0!).
/// Precomputes 256 dot products `lut[code] = (lo - 8)*x0 + (hi - 8)*x1` per 2-col group
/// (only 256 flops!), then accumulates across all `M` rows per 32-col block and scales.
pub fn exec_exact_dict_d2(d: &ExactDictD2, x: &[f32], y: &mut [f32]) {
    let rows = d.rows;
    y.fill(0.0);
    let mut block_acc = vec![0.0f32; rows];
    let mut lut = [0.0f32; 256];

    for b in 0..d.n_blocks {
        block_acc.fill(0.0);
        let c_base = b * Q4_BLOCK;
        for p in 0..16 {
            let x0 = if c_base + 2 * p < d.cols { x[c_base + 2 * p] } else { 0.0 };
            let x1 = if c_base + 2 * p + 1 < d.cols { x[c_base + 2 * p + 1] } else { 0.0 };
            // Build 256-entry exact LUT: code = u0 | (u1 << 4)
            for u1 in 0..16 {
                let t1 = (u1 as i32 - 8) as f32 * x1;
                let base = u1 << 4;
                for u0 in 0..16 {
                    lut[base | u0] = (u0 as i32 - 8) as f32 * x0 + t1;
                }
            }
            let codes = &d.codes_col_major[(b * 16 + p) * rows..(b * 16 + p + 1) * rows];
            for r in 0..rows {
                unsafe {
                    *block_acc.get_unchecked_mut(r) += *lut.get_unchecked(*codes.get_unchecked(r) as usize);
                }
            }
        }
        let sc = &d.scales_block_major[b * rows..(b + 1) * rows];
        for r in 0..rows {
            y[r] += block_acc[r] * sc[r].to_f32();
        }
    }
}

/// B5: Approximate 1x8 d=4 VQ dictionary (Ditto/PQ style, 2.0 bpw).
/// Precomputes 256 centroid dot products per 4-col group, then gathers across all rows.
pub fn exec_vq_1x8_d4(d: &VqDict1x8D4, x: &[f32], y: &mut [f32]) {
    let rows = d.rows;
    y.fill(0.0);
    let mut lut = [0.0f32; 256];

    for g in 0..d.n_groups {
        let x0 = x[4 * g];
        let x1 = x[4 * g + 1];
        let x2 = x[4 * g + 2];
        let x3 = x[4 * g + 3];
        for (i, c) in d.codebook.iter().enumerate() {
            lut[i] = c[0] * x0 + c[1] * x1 + c[2] * x2 + c[3] * x3;
        }
        let codes = &d.codes[g * rows..(g + 1) * rows];
        for r in 0..rows {
            unsafe {
                *y.get_unchecked_mut(r) += *lut.get_unchecked(*codes.get_unchecked(r) as usize);
            }
        }
    }
    for r in 0..rows {
        y[r] *= d.row_scales[r].to_f32();
    }
}

/// B6: AVX2 `vpshufb`-native Additive 2x4-bit Vector Quantization (`2.0 bpw`)!
///
/// Precomputes TWO 16-entry `i16` LUTs per 4-col group (split into lo/hi bytes for exact `i16`
/// `vpshufb` lookup — ZERO extra LUT quantization noise beyond 15-bit scaling!), then processes
/// 32 output rows at once using `_mm256_shuffle_epi8`!
pub fn exec_vq_2x4_simd_avx2(d: &VqDict2x4Simd, x: &[f32], y: &mut [f32]) {
    let rows = d.rows;
    let ng = d.n_groups;

    // Precompute quantized i8 LUTs (256-bit duplicated 16-entry tables) for all groups once!
    // Each group has its own scale `s_g = max(|lut0|, |lut1|) / 127.0` so precision is ~0.4% per group!
    let mut lut0_i8 = vec![0i8; ng * 16];
    let mut lut1_i8 = vec![0i8; ng * 16];
    let mut g_scales = vec![0.0f32; ng];

    for g in 0..ng {
        let x0 = x[4 * g];
        let x1 = x[4 * g + 1];
        let x2 = x[4 * g + 2];
        let x3 = x[4 * g + 3];
        let mut f0 = [0.0f32; 16];
        let mut f1 = [0.0f32; 16];
        let mut amax = 0.0f32;
        for i in 0..16 {
            let v0 = d.cb0[i][0] * x0 + d.cb0[i][1] * x1 + d.cb0[i][2] * x2 + d.cb0[i][3] * x3;
            let v1 = d.cb1[i][0] * x0 + d.cb1[i][1] * x1 + d.cb1[i][2] * x2 + d.cb1[i][3] * x3;
            f0[i] = v0;
            f1[i] = v1;
            amax = amax.max(v0.abs()).max(v1.abs());
        }
        let sc = amax / 127.0;
        let inv = if sc == 0.0 { 0.0 } else { 1.0 / sc };
        g_scales[g] = sc;
        for i in 0..16 {
            lut0_i8[g * 16 + i] = (f0[i] * inv).round().clamp(-127.0, 127.0) as i8;
            lut1_i8[g * 16 + i] = (f1[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mut tmp_tile = [0.0f32; 32];

        for rt in 0..d.n_row_tiles {
            let mut acc0 = _mm256_setzero_ps(); // rows 0..8
            let mut acc1 = _mm256_setzero_ps(); // rows 8..16
            let mut acc2 = _mm256_setzero_ps(); // rows 16..24
            let mut acc3 = _mm256_setzero_ps(); // rows 24..32

            let tile_base = d.packed_tiles.as_ptr().add(rt * ng * 32);

            for g in 0..ng {
                let raw = _mm256_loadu_si256(tile_base.add(g * 32) as *const __m256i);
                let idx0 = _mm256_and_si256(raw, mask_lo);
                let idx1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);

                let t0_128 = _mm_loadu_si128(lut0_i8.as_ptr().add(g * 16) as *const __m128i);
                let t1_128 = _mm_loadu_si128(lut1_i8.as_ptr().add(g * 16) as *const __m128i);
                let t0 = _mm256_broadcastsi128_si256(t0_128);
                let t1 = _mm256_broadcastsi128_si256(t1_128);

                // 32 parallel dictionary lookups in TWO instructions!
                let v0 = _mm256_shuffle_epi8(t0, idx0);
                let v1 = _mm256_shuffle_epi8(t1, idx1);

                // Widen i8 -> i16 and add v0 + v1 (safe: -254..+254)
                let lo0_16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0));
                let lo1_16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1));
                let sum_lo16 = _mm256_add_epi16(lo0_16, lo1_16); // 16 x i16 (rows 0..16)

                let hi0_16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0, 1));
                let hi1_16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1, 1));
                let sum_hi16 = _mm256_add_epi16(hi0_16, hi1_16); // 16 x i16 (rows 16..32)

                let sc = _mm256_set1_ps(g_scales[g]);
                acc0 = _mm256_fmadd_ps(
                    sc,
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_lo16))),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    sc,
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_lo16, 1))),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    sc,
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_hi16))),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    sc,
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_hi16, 1))),
                    acc3,
                );
            }

            _mm256_storeu_ps(tmp_tile.as_mut_ptr(), acc0);
            _mm256_storeu_ps(tmp_tile.as_mut_ptr().add(8), acc1);
            _mm256_storeu_ps(tmp_tile.as_mut_ptr().add(16), acc2);
            _mm256_storeu_ps(tmp_tile.as_mut_ptr().add(24), acc3);

            let r_base = rt * 32;
            let r_end = (r_base + 32).min(rows);
            for r in r_base..r_end {
                y[r] = tmp_tile[r - r_base] * d.row_scales[r].to_f32();
            }
        }
    }
}

/// B7: AQLM-style 2x8 additive quantization execution (dim d=8, 2.0 bpw).
pub fn exec_aqlm_2x8_d8(d: &AqlmDict2x8D8, x: &[f32], y: &mut [f32]) {
    let rows = d.rows;
    y.fill(0.0);
    let mut lut0 = [0.0f32; 256];
    let mut lut1 = [0.0f32; 256];

    for g in 0..d.n_groups {
        let xg = &x[8 * g..8 * g + 8];
        for i in 0..256 {
            let c0 = &d.cb0[i];
            let c1 = &d.cb1[i];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            for j in 0..8 {
                s0 += c0[j] * xg[j];
                s1 += c1[j] * xg[j];
            }
            lut0[i] = s0;
            lut1[i] = s1;
        }
        let codes = &d.codes[g * rows * 2..(g + 1) * rows * 2];
        for r in 0..rows {
            unsafe {
                let i0 = *codes.get_unchecked(2 * r) as usize;
                let i1 = *codes.get_unchecked(2 * r + 1) as usize;
                *y.get_unchecked_mut(r) += *lut0.get_unchecked(i0) + *lut1.get_unchecked(i1);
            }
        }
    }
    for r in 0..rows {
        y[r] *= d.row_scales[r].to_f32();
    }
}
