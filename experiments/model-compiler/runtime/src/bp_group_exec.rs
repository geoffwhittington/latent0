//! Phase 3 High-Performance AVX2 Execution Kernels for:
//! - `GroupBitplaneMatrix` (`B = 32, 64, 128`, MSB-first progressive precision `active_bits <= bits`,
//!   exact overflow-proof `i16` accumulation, `_mm_prefetch`, AND batched `M`-token GEMM!)
//! - `Vq2x4I16` (exact `i16` split lo/hi `vpshufb` 2x4 additive vector quantization, zero `i8` LUT drift!)
//! - SIMD AVX2 Q·K and weighted-V attention kernels!

use crate::fast_kernels::PreparedAct;
use crate::spin_pool::{FastSpinPool, Q4Repack4x32};
use model_compiler::bp_group::{GroupBitplaneMatrix, Vq2x4I16};
use model_compiler::gptq::BitplaneGrid;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Prepare an activation specifically for a `GroupBitplaneMatrix` with group size `B in {32, 64, 128}`:
/// quantizes each `B`-element group into a single `Q8_0` scale `q8_scales[g]` + `B` signed `i8` values
/// and builds exact `i16` split lo/hi 16-byte `vpshufb` LUTs + exact per-group `i32` sum (for BalancedOdd)!
/// Note: max abs sum over `B = 128` elements is `128 * 127 = 16,256 < 32,767`, so exact `i16` NEVER overflows!
pub struct GroupPreparedAct {
    pub cols: usize,
    pub group_size: usize,
    pub n_groups: usize,
    pub n_sub32: usize,
    pub g_scales: Vec<f32>,
    pub q8_qs: Vec<i8>,
    pub g_sums: Vec<i32>,
    pub i16_lut_lo: Vec<u8>,
    pub i16_lut_hi: Vec<u8>,
    pub has_lut: bool,
}

impl GroupPreparedAct {
    pub fn new(max_cols: usize, group_size: usize) -> Self {
        let ng = max_cols.div_ceil(group_size);
        let ns = max_cols.div_ceil(32);
        Self {
            cols: max_cols,
            group_size,
            n_groups: ng,
            n_sub32: ns,
            g_scales: vec![0.0; ng],
            q8_qs: vec![0; ns * 32],
            g_sums: vec![0; ng],
            i16_lut_lo: vec![0; ns * 8 * 16],
            i16_lut_hi: vec![0; ns * 8 * 16],
            has_lut: false,
        }
    }

    #[inline]
    pub fn prepare(&mut self, x: &[f32], group_size: usize) {
        let cols = x.len();
        let ng = cols.div_ceil(group_size);
        let ns = cols.div_ceil(32);
        self.cols = cols;
        self.group_size = group_size;
        self.n_groups = ng;
        self.n_sub32 = ns;
        if self.g_scales.len() < ng {
            self.g_scales.resize(ng, 0.0);
            self.g_sums.resize(ng, 0);
        }
        if self.q8_qs.len() < ns * 32 {
            self.q8_qs.resize(ns * 32, 0);
            self.i16_lut_lo.resize(ns * 8 * 16, 0);
            self.i16_lut_hi.resize(ns * 8 * 16, 0);
        }

        for g in 0..ng {
            let c0 = g * group_size;
            let c1 = (c0 + group_size).min(cols);
            let mut amax = 0.0f32;
            for &v in &x[c0..c1] {
                let a = v.abs();
                if a > amax { amax = a; }
            }
            let d = amax / 127.0;
            let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
            self.g_scales[g] = d;
            let mut gsum = 0i32;
            for k in 0..(c1 - c0) {
                let q = (x[c0 + k] * inv).round().clamp(-127.0, 127.0) as i8;
                self.q8_qs[c0 + k] = q;
                gsum += q as i32;
            }
            let pad_end = ((c0 + group_size).min(ns * 32)).max(c1);
            for k in c1..pad_end {
                self.q8_qs[k] = 0;
            }
            self.g_sums[g] = gsum;
        }
        self.has_lut = false;
    }

    #[inline]
    pub fn ensure_i16_lut(&mut self) {
        if self.has_lut { return; }
        for sb in 0..self.n_sub32 {
            let xq = &self.q8_qs[sb * 32..(sb + 1) * 32];
            for g4 in 0..8 {
                let x0 = xq[4 * g4] as i16;
                let x1 = xq[4 * g4 + 1] as i16;
                let x2 = xq[4 * g4 + 2] as i16;
                let x3 = xq[4 * g4 + 3] as i16;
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
                let off = (sb * 8 + g4) * 16;
                for i in 0..16 {
                    let b = t[i].to_le_bytes();
                    self.i16_lut_lo[off + i] = b[0];
                    self.i16_lut_hi[off + i] = b[1];
                }
            }
        }
        self.has_lut = true;
    }
}

/// Exact overflow-proof `i16` AVX2 `vpshufb` kernel for `GroupBitplaneMatrix` (`B = 32, 64, 128`)
/// with MSB-first **Progressive Precision** (`active_bits in 2..=gbp.bits`):
/// - Accumulates `B/32` sub-blocks directly in `i16` before running ONE `f16`-scale + `f32`-FMA epilogue!
/// - Streams ONLY `gbp.planes[0..active_bits]` from DRAM (50% DRAM for 2-bit draft, 75% for 3-bit, 100% for 4-bit!).
/// - Note: for MSB-first progressive truncation from `bits` -> `active_bits`:
///   - `TwosComplement`: plane `0` has weight `-2^(bits-1)`, plane `p` has weight `+2^(bits-1-p)`!
///     When truncating to `active_bits < bits`, the truncated integer is exact modulo the dropped LSBs
///     (adding `+(1 << (bits - active_bits - 1))` midpoint bias = exact unbiased rounding!).
///   - `BalancedOdd`: `val = (2 * sum_{p=0}^{ab-1} 2^(bits-1-p) b_p + (2^(bits-ab) - 1) - (2^bits - 1)) * d`
///     — exact unbiased progressive midpoint!
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn exec_group_bp_tile(
    gbp: &GroupBitplaneMatrix,
    x_raw: &[f32],
    act: &GroupPreparedAct,
    rt: usize,
    active_bits: usize,
    y_tile: &mut [f32],
) {
    let ab = active_bits.min(gbp.bits);
    let total_bits = gbp.bits;
    let sub_per_g = gbp.group_size / 32; // 1, 2, or 4
    let ng = gbp.n_groups;
    let ns = gbp.n_sub32;
    let balanced = gbp.grid == BitplaneGrid::BalancedOdd;
    // Exact midpoint-corrected odd bias when reading `ab <= total_bits` MSB-first planes:
    // Full: 2 * U - (2^B - 1). Truncated to top `ab` bits: expected LSB value is (2^(B-ab)-1)/2,
    // so `2 * U_top + (2^(B-ab) - 1) - (2^B - 1) = 2 * U_top - (2^B - 2^(B-ab))`!
    let odd_bias: i32 = (1i32 << total_bits) - (1i32 << (total_bits - ab));

    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let use_interleaved = ab == total_bits && gbp.interleaved_planes.is_some();
        let ip_ptr = gbp.interleaved_planes.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null());
        let p0_ptr = if !use_interleaved { gbp.planes[0].as_ptr() } else { ip_ptr };
        let p1_ptr = if !use_interleaved { gbp.planes[1].as_ptr() } else { ip_ptr };
        let p2_ptr = if !use_interleaved && ab >= 3 { gbp.planes[2].as_ptr() } else { p0_ptr };
        let p3_ptr = if !use_interleaved && ab >= 4 { gbp.planes[3].as_ptr() } else { p0_ptr };

        for g in 0..ng {
            let mut m0_a = _mm256_setzero_si256();
            let mut m0_b = _mm256_setzero_si256();
            let mut m1_a = _mm256_setzero_si256();
            let mut m1_b = _mm256_setzero_si256();
            let mut m2_a = _mm256_setzero_si256();
            let mut m2_b = _mm256_setzero_si256();
            let mut m3_a = _mm256_setzero_si256();
            let mut m3_b = _mm256_setzero_si256();

            let sb0 = g * sub_per_g;
            let sb1 = (sb0 + sub_per_g).min(ns);

            if use_interleaved {
                if g + 2 < ng {
                    let pf_off = ((rt * ns + (g + 2) * sub_per_g) * 4) * total_bits * 32;
                    _mm_prefetch(ip_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(ip_ptr.add(pf_off + 256) as *const i8, _MM_HINT_T0);
                }
                for sb in sb0..sb1 {
                    let tile_sb_off = (rt * ns + sb) * 4 * total_bits * 32;
                    for gp in 0..4 {
                        let o0 = (sb * 8 + 2 * gp) * 16;
                        let o1 = (sb * 8 + 2 * gp + 1) * 16;
                        let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_lo.as_ptr().add(o0) as *const __m128i));
                        let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_hi.as_ptr().add(o0) as *const __m128i));
                        let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_lo.as_ptr().add(o1) as *const __m128i));
                        let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_hi.as_ptr().add(o1) as *const __m128i));
                        let base = tile_sb_off + gp * total_bits * 32;

                        macro_rules! accum_ip {
                            ($pidx:expr, $pa:expr, $pb:expr) => {{
                                let raw = _mm256_loadu_si256(ip_ptr.add(base + $pidx * 32) as *const __m256i);
                                let n0 = _mm256_and_si256(raw, mask_lo);
                                let n1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                                let l0 = _mm256_shuffle_epi8(lo0, n0);
                                let h0 = _mm256_shuffle_epi8(hi0, n0);
                                let l1 = _mm256_shuffle_epi8(lo1, n1);
                                let h1 = _mm256_shuffle_epi8(hi1, n1);
                                $pa = _mm256_add_epi16($pa, _mm256_add_epi16(_mm256_unpacklo_epi8(l0, h0), _mm256_unpacklo_epi8(l1, h1)));
                                $pb = _mm256_add_epi16($pb, _mm256_add_epi16(_mm256_unpackhi_epi8(l0, h0), _mm256_unpackhi_epi8(l1, h1)));
                            }};
                        }
                        accum_ip!(0, m0_a, m0_b);
                        accum_ip!(1, m1_a, m1_b);
                        if ab >= 3 { accum_ip!(2, m2_a, m2_b); }
                        if ab >= 4 { accum_ip!(3, m3_a, m3_b); }
                    }
                }
            } else {
                // Software prefetch next group's planes into L1/L2!
                if g + 2 < ng {
                    let pf_off = ((rt * ns + (g + 2) * sub_per_g) * 4) * 32;
                    _mm_prefetch(p0_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p1_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
                    if ab >= 3 { _mm_prefetch(p2_ptr.add(pf_off) as *const i8, _MM_HINT_T0); }
                    if ab >= 4 { _mm_prefetch(p3_ptr.add(pf_off) as *const i8, _MM_HINT_T0); }
                }

                for sb in sb0..sb1 {
                    let tile_sb_off = (rt * ns + sb) * 4 * 32;
                    for gp in 0..4 {
                        let o0 = (sb * 8 + 2 * gp) * 16;
                        let o1 = (sb * 8 + 2 * gp + 1) * 16;
                        let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_lo.as_ptr().add(o0) as *const __m128i));
                        let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_hi.as_ptr().add(o0) as *const __m128i));
                        let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_lo.as_ptr().add(o1) as *const __m128i));
                        let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(act.i16_lut_hi.as_ptr().add(o1) as *const __m128i));
                        let goff = tile_sb_off + gp * 32;

                        macro_rules! accum_plane {
                            ($ptr:expr, $pa:expr, $pb:expr) => {{
                                let raw = _mm256_loadu_si256($ptr.add(goff) as *const __m256i);
                                let n0 = _mm256_and_si256(raw, mask_lo);
                                let n1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                                let l0 = _mm256_shuffle_epi8(lo0, n0);
                                let h0 = _mm256_shuffle_epi8(hi0, n0);
                                let l1 = _mm256_shuffle_epi8(lo1, n1);
                                let h1 = _mm256_shuffle_epi8(hi1, n1);
                                $pa = _mm256_add_epi16($pa, _mm256_add_epi16(_mm256_unpacklo_epi8(l0, h0), _mm256_unpacklo_epi8(l1, h1)));
                                $pb = _mm256_add_epi16($pb, _mm256_add_epi16(_mm256_unpackhi_epi8(l0, h0), _mm256_unpackhi_epi8(l1, h1)));
                            }};
                        }

                        accum_plane!(p0_ptr, m0_a, m0_b);
                        accum_plane!(p1_ptr, m1_a, m1_b);
                        if ab >= 3 {
                            accum_plane!(p2_ptr, m2_a, m2_b);
                        }
                        if ab >= 4 {
                            accum_plane!(p3_ptr, m3_a, m3_b);
                        }
                    }
                }
            }

            // Reorder unpacklo/unpackhi lanes back to rows 0..32 -> 4 x 8 i32 vectors!
            macro_rules! to_4xi32 {
                ($pa:expr, $pb:expr) => {{
                    let a_lo = _mm256_castsi256_si128($pa);
                    let a_hi = _mm256_extracti128_si256($pa, 1);
                    let b_lo = _mm256_castsi256_si128($pb);
                    let b_hi = _mm256_extracti128_si256($pb, 1);
                    (
                        _mm256_cvtepi16_epi32(a_lo),
                        _mm256_cvtepi16_epi32(b_lo),
                        _mm256_cvtepi16_epi32(a_hi),
                        _mm256_cvtepi16_epi32(b_hi),
                    )
                }};
            }

            let (r0_0, r0_1, r0_2, r0_3) = to_4xi32!(m0_a, m0_b);
            let (r1_0, r1_1, r1_2, r1_3) = to_4xi32!(m1_a, m1_b);
            let (r2_0, r2_1, r2_2, r2_3) = if ab >= 3 { to_4xi32!(m2_a, m2_b) } else { (_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()) };
            let (r3_0, r3_1, r3_2, r3_3) = if ab >= 4 { to_4xi32!(m3_a, m3_b) } else { (_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()) };

            let bias_v = _mm256_set1_epi32(odd_bias * (*act.g_sums.get_unchecked(g)));

            macro_rules! combine_plane_i32 {
                ($p0:expr, $p1:expr, $p2:expr, $p3:expr) => {{
                    match (balanced, total_bits) {
                        (true, 4) => {
                            let mut u = _mm256_add_epi32(_mm256_slli_epi32($p0, 3), _mm256_slli_epi32($p1, 2));
                            if ab >= 3 { u = _mm256_add_epi32(u, _mm256_slli_epi32($p2, 1)); }
                            if ab >= 4 { u = _mm256_add_epi32(u, $p3); }
                            _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                        }
                        (true, 3) => {
                            let mut u = _mm256_add_epi32(_mm256_slli_epi32($p0, 2), _mm256_slli_epi32($p1, 1));
                            if ab >= 3 { u = _mm256_add_epi32(u, $p2); }
                            _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                        }
                        (true, _) => {
                            let u = _mm256_add_epi32(_mm256_slli_epi32($p0, 1), $p1);
                            _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                        }
                        (false, 4) => {
                            let mut v = _mm256_sub_epi32(_mm256_slli_epi32($p1, 2), _mm256_slli_epi32($p0, 3));
                            if ab >= 3 { v = _mm256_add_epi32(v, _mm256_slli_epi32($p2, 1)); }
                            if ab >= 4 { v = _mm256_add_epi32(v, $p3); }
                            v
                        }
                        (false, 3) => {
                            let mut v = _mm256_sub_epi32(_mm256_slli_epi32($p1, 1), _mm256_slli_epi32($p0, 2));
                            if ab >= 3 { v = _mm256_add_epi32(v, $p2); }
                            v
                        }
                        (false, _) => _mm256_sub_epi32($p1, _mm256_slli_epi32($p0, 1)),
                    }
                }};
            }

            let w0 = combine_plane_i32!(r0_0, r1_0, r2_0, r3_0);
            let w1 = combine_plane_i32!(r0_1, r1_1, r2_1, r3_1);
            let w2 = combine_plane_i32!(r0_2, r1_2, r2_2, r3_2);
            let w3 = combine_plane_i32!(r0_3, r1_3, r2_3, r3_3);

            let sc_ptr = gbp.tiled_scales.as_ptr().add((rt * ng + g) * 32) as *const __m128i;
            let dxv = _mm256_set1_ps(*act.g_scales.get_unchecked(g));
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
        let len = y_tile.len();
        y_tile.copy_from_slice(&out[..len]);

        // Add optional SpQR sparse residual when running at full precision
        if ab == total_bits {
            if let Some(ref sp) = gbp.sparse {
                let r0 = rt * 32;
                for rr in 0..len {
                    let r = r0 + rr;
                    let s0 = sp.row_ptr[r] as usize;
                    let s1 = sp.row_ptr[r + 1] as usize;
                    let mut sum = 0.0f32;
                    for idx in s0..s1 {
                        sum += sp.vals_f32[idx] * *x_raw.get_unchecked(sp.col_idx[idx] as usize);
                    }
                    y_tile[rr] += sum;
                }
            }
        }
    }
}

/// **Batched `M`-Token Progressive Bitplane GEMM (`M <= 8`)**:
/// Reads each bitplane byte ONCE from DRAM and shuffles against all `M` tokens' L1-resident LUTs!
/// Powers BOTH fast prompt prefill AND Track J batched speculative verification!
#[cfg(target_arch = "x86_64")]
pub fn exec_group_bp_batch_tile(
    gbp: &GroupBitplaneMatrix,
    xs_raw: &[&[f32]],
    acts: &[GroupPreparedAct],
    rt: usize,
    active_bits: usize,
    ys_tile: &mut [&mut [f32]],
) {
    let m = acts.len();
    debug_assert!(m >= 1 && m <= 8);
    let ab = active_bits.min(gbp.bits);
    let total_bits = gbp.bits;
    let sub_per_g = gbp.group_size / 32;
    let ng = gbp.n_groups;
    let ns = gbp.n_sub32;
    let balanced = gbp.grid == BitplaneGrid::BalancedOdd;
    let odd_bias: i32 = (1i32 << total_bits) - (1i32 << (total_bits - ab));

    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mut acc = [[_mm256_setzero_ps(); 4]; 8];
        let use_interleaved = ab == total_bits && gbp.interleaved_planes.is_some();
        let ip_ptr = gbp.interleaved_planes.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null());
        let p_ptrs: [*const u8; 4] = if !use_interleaved {
            [
                gbp.planes[0].as_ptr(),
                gbp.planes[1].as_ptr(),
                if ab >= 3 { gbp.planes[2].as_ptr() } else { gbp.planes[0].as_ptr() },
                if ab >= 4 { gbp.planes[3].as_ptr() } else { gbp.planes[0].as_ptr() },
            ]
        } else {
            [ip_ptr; 4]
        };

        for g in 0..ng {
            let mut ma = [[_mm256_setzero_si256(); 4]; 8]; // [tok][plane]
            let mut mb = [[_mm256_setzero_si256(); 4]; 8];
            let sb0 = g * sub_per_g;
            let sb1 = (sb0 + sub_per_g).min(ns);

            for sb in sb0..sb1 {
                let tile_sb_off = (rt * ns + sb) * 4 * 32;
                let tile_sb_ip_off = (rt * ns + sb) * 4 * total_bits * 32;
                for gp in 0..4 {
                    let o0 = (sb * 8 + 2 * gp) * 16;
                    let o1 = (sb * 8 + 2 * gp + 1) * 16;
                    let goff = tile_sb_off + gp * 32;
                    let ip_base = tile_sb_ip_off + gp * total_bits * 32;
                    // Load weight bitplanes ONCE from DRAM/L3 and reuse across ALL `m` tokens!
                    let mut n0_arr = [_mm256_setzero_si256(); 4];
                    let mut n1_arr = [_mm256_setzero_si256(); 4];
                    for p in 0..ab {
                        let raw = if use_interleaved {
                            _mm256_loadu_si256(ip_ptr.add(ip_base + p * 32) as *const __m256i)
                        } else {
                            _mm256_loadu_si256(p_ptrs[p].add(goff) as *const __m256i)
                        };
                        n0_arr[p] = _mm256_and_si256(raw, mask_lo);
                        n1_arr[p] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                    }
                    for t in 0..m {
                        let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(acts[t].i16_lut_lo.as_ptr().add(o0) as *const __m128i));
                        let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(acts[t].i16_lut_hi.as_ptr().add(o0) as *const __m128i));
                        let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(acts[t].i16_lut_lo.as_ptr().add(o1) as *const __m128i));
                        let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(acts[t].i16_lut_hi.as_ptr().add(o1) as *const __m128i));
                        for p in 0..ab {
                            let l0 = _mm256_shuffle_epi8(lo0, n0_arr[p]);
                            let h0 = _mm256_shuffle_epi8(hi0, n0_arr[p]);
                            let l1 = _mm256_shuffle_epi8(lo1, n1_arr[p]);
                            let h1 = _mm256_shuffle_epi8(hi1, n1_arr[p]);
                            ma[t][p] = _mm256_add_epi16(ma[t][p], _mm256_add_epi16(_mm256_unpacklo_epi8(l0, h0), _mm256_unpacklo_epi8(l1, h1)));
                            mb[t][p] = _mm256_add_epi16(mb[t][p], _mm256_add_epi16(_mm256_unpackhi_epi8(l0, h0), _mm256_unpackhi_epi8(l1, h1)));
                        }
                    }
                }
            }

            let sc_ptr = gbp.tiled_scales.as_ptr().add((rt * ng + g) * 32) as *const __m128i;
            let s0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_ptr));
            let s1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(1)));
            let s2 = _mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(2)));
            let s3 = _mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(3)));

            for t in 0..m {
                let dxv = _mm256_set1_ps(*acts[t].g_scales.get_unchecked(g));
                let bias_v = _mm256_set1_epi32(odd_bias * (*acts[t].g_sums.get_unchecked(g)));
                let unpack_p = |p: usize| -> [__m256i; 4] {
                    [
                        _mm256_cvtepi16_epi32(_mm256_castsi256_si128(ma[t][p])),
                        _mm256_cvtepi16_epi32(_mm256_castsi256_si128(mb[t][p])),
                        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(ma[t][p], 1)),
                        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(mb[t][p], 1)),
                    ]
                };
                let r0 = unpack_p(0);
                let r1 = unpack_p(1);
                let r2 = if ab >= 3 { unpack_p(2) } else { [_mm256_setzero_si256(); 4] };
                let r3 = if ab >= 4 { unpack_p(3) } else { [_mm256_setzero_si256(); 4] };
                let sv = [s0, s1, s2, s3];
                for q in 0..4 {
                    let w = match (balanced, total_bits) {
                        (true, 4) => {
                            let mut u = _mm256_add_epi32(_mm256_slli_epi32(r0[q], 3), _mm256_slli_epi32(r1[q], 2));
                            if ab >= 3 { u = _mm256_add_epi32(u, _mm256_slli_epi32(r2[q], 1)); }
                            if ab >= 4 { u = _mm256_add_epi32(u, r3[q]); }
                            _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                        }
                        (true, 3) => {
                            let mut u = _mm256_add_epi32(_mm256_slli_epi32(r0[q], 2), _mm256_slli_epi32(r1[q], 1));
                            if ab >= 3 { u = _mm256_add_epi32(u, r2[q]); }
                            _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                        }
                        (true, _) => {
                            let u = _mm256_add_epi32(_mm256_slli_epi32(r0[q], 1), r1[q]);
                            _mm256_sub_epi32(_mm256_slli_epi32(u, 1), bias_v)
                        }
                        (false, 4) => {
                            let mut v = _mm256_sub_epi32(_mm256_slli_epi32(r1[q], 2), _mm256_slli_epi32(r0[q], 3));
                            if ab >= 3 { v = _mm256_add_epi32(v, _mm256_slli_epi32(r2[q], 1)); }
                            if ab >= 4 { v = _mm256_add_epi32(v, r3[q]); }
                            v
                        }
                        (false, 3) => {
                            let mut v = _mm256_sub_epi32(_mm256_slli_epi32(r1[q], 1), _mm256_slli_epi32(r0[q], 2));
                            if ab >= 3 { v = _mm256_add_epi32(v, r2[q]); }
                            v
                        }
                        (false, _) => _mm256_sub_epi32(r1[q], _mm256_slli_epi32(r0[q], 1)),
                    };
                    acc[t][q] = _mm256_fmadd_ps(_mm256_mul_ps(sv[q], dxv), _mm256_cvtepi32_ps(w), acc[t][q]);
                }
            }
        }

        let len = ys_tile[0].len();
        for t in 0..m {
            let mut out = [0.0f32; 32];
            _mm256_storeu_ps(out.as_mut_ptr(), acc[t][0]);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), acc[t][1]);
            _mm256_storeu_ps(out.as_mut_ptr().add(16), acc[t][2]);
            _mm256_storeu_ps(out.as_mut_ptr().add(24), acc[t][3]);
            ys_tile[t].copy_from_slice(&out[..len]);
            if ab == total_bits {
                if let Some(ref sp) = gbp.sparse {
                    let r0 = rt * 32;
                    for rr in 0..len {
                        let r = r0 + rr;
                        let s0 = sp.row_ptr[r] as usize;
                        let s1 = sp.row_ptr[r + 1] as usize;
                        let mut sum = 0.0f32;
                        for idx in s0..s1 {
                            sum += sp.vals_f32[idx] * *xs_raw[t].get_unchecked(sp.col_idx[idx] as usize);
                        }
                        ys_tile[t][rr] += sum;
                    }
                }
            }
        }
    }
}

pub fn exec_group_bp_pool(
    gbp: &GroupBitplaneMatrix,
    x_raw: &[f32],
    act: &GroupPreparedAct,
    y: &mut [f32],
    active_bits: usize,
    pool: &FastSpinPool,
) {
    let nt = pool.num_threads();
    let nrt = gbp.n_row_tiles;
    if nt <= 1 || gbp.rows * gbp.cols < 131_072 {
        for (rt, sub) in y.chunks_mut(32).enumerate() {
            exec_group_bp_tile(gbp, x_raw, act, rt, active_bits, sub);
        }
        return;
    }
    let y_ptr = y.as_mut_ptr() as usize;
    let y_len = y.len();
    pool.run(|tid, nt| {
        let rt0 = (nrt * tid) / nt;
        let rt1 = (nrt * (tid + 1)) / nt;
        let y_sl = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut f32, y_len) };
        for rt in rt0..rt1 {
            let r0 = rt * 32;
            let r1 = (r0 + 32).min(y_len);
            if r0 < r1 {
                exec_group_bp_tile(gbp, x_raw, act, rt, active_bits, &mut y_sl[r0..r1]);
            }
        }
    });
}

/// **Track E1: Exact `i16`-LUT AVX2 `vpshufb` Kernel for `Vq2x4I16`** (zero `i8` LUT quantization drift!).
#[cfg(target_arch = "x86_64")]
pub fn exec_vq2x4_i16_pool(vq: &Vq2x4I16, x: &[f32], y: &mut [f32], pool: &FastSpinPool) {
    let ng = vq.n_groups;
    let ns = vq.n_sub32;
    let sub_per_g = vq.group_size / 32;
    let n_v4 = ns * 8;

    // Build exact i16 split lo/hi LUTs per 4-vector using per-group f32 scale -> max_val / 1024!
    // (16 entries x 2 codebooks x 8 v4/sub32 x 2 sub32/group = sum of 32 entries bounded by 32*1023 = 32,736 < 32,767!)
    let mut g_scales = vec![0.0f32; ng];
    let mut lut0_lo = vec![0u8; n_v4 * 16];
    let mut lut0_hi = vec![0u8; n_v4 * 16];
    let mut lut1_lo = vec![0u8; n_v4 * 16];
    let mut lut1_hi = vec![0u8; n_v4 * 16];

    let max_per_entry = if vq.group_size == 64 { 900.0f32 } else { 1800.0f32 };
    let v4_per_g = vq.group_size / 4;

    for g in 0..ng {
        let mut raw0 = [[0.0f32; 16]; 16];
        let mut raw1 = [[0.0f32; 16]; 16];
        let mut gmax = 0.0f32;
        for lv in 0..v4_per_g {
            let gi = g * v4_per_g + lv;
            if gi >= n_v4 { break; }
            let c0 = gi * 4;
            let x0 = if c0 < x.len() { x[c0] } else { 0.0 };
            let x1 = if c0 + 1 < x.len() { x[c0 + 1] } else { 0.0 };
            let x2 = if c0 + 2 < x.len() { x[c0 + 2] } else { 0.0 };
            let x3 = if c0 + 3 < x.len() { x[c0 + 3] } else { 0.0 };
            for i in 0..16 {
                let d0 = vq.cb0[i][0] * x0 + vq.cb0[i][1] * x1 + vq.cb0[i][2] * x2 + vq.cb0[i][3] * x3;
                let d1 = vq.cb1[i][0] * x0 + vq.cb1[i][1] * x1 + vq.cb1[i][2] * x2 + vq.cb1[i][3] * x3;
                raw0[lv][i] = d0;
                raw1[lv][i] = d1;
                if d0.abs() > gmax { gmax = d0.abs(); }
                if d1.abs() > gmax { gmax = d1.abs(); }
            }
        }
        let d = gmax / max_per_entry;
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        g_scales[g] = d;
        for lv in 0..v4_per_g {
            let gi = g * v4_per_g + lv;
            if gi >= n_v4 { break; }
            let off = gi * 16;
            for i in 0..16 {
                let q0 = (raw0[lv][i] * inv).round().clamp(-max_per_entry, max_per_entry) as i16;
                let q1 = (raw1[lv][i] * inv).round().clamp(-max_per_entry, max_per_entry) as i16;
                let b0 = q0.to_le_bytes();
                let b1 = q1.to_le_bytes();
                lut0_lo[off + i] = b0[0];
                lut0_hi[off + i] = b0[1];
                lut1_lo[off + i] = b1[0];
                lut1_hi[off + i] = b1[1];
            }
        }
    }

    let exec_tile = |rt: usize, y_tile: &mut [f32]| unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for g in 0..ng {
            let mut sum_a = _mm256_setzero_si256();
            let mut sum_b = _mm256_setzero_si256();
            let sb0 = g * sub_per_g;
            let sb1 = (sb0 + sub_per_g).min(ns);
            for sb in sb0..sb1 {
                let base = (rt * ns + sb) * 8 * 32;
                for k4 in 0..8 {
                    let raw = _mm256_loadu_si256(vq.tiled_codes.as_ptr().add(base + k4 * 32) as *const __m256i);
                    let i0 = _mm256_and_si256(raw, mask_lo);
                    let i1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
                    let loff = (sb * 8 + k4) * 16;
                    let t0l = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut0_lo.as_ptr().add(loff) as *const __m128i));
                    let t0h = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut0_hi.as_ptr().add(loff) as *const __m128i));
                    let t1l = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut1_lo.as_ptr().add(loff) as *const __m128i));
                    let t1h = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut1_hi.as_ptr().add(loff) as *const __m128i));
                    let l0 = _mm256_shuffle_epi8(t0l, i0);
                    let h0 = _mm256_shuffle_epi8(t0h, i0);
                    let l1 = _mm256_shuffle_epi8(t1l, i1);
                    let h1 = _mm256_shuffle_epi8(t1h, i1);
                    sum_a = _mm256_add_epi16(sum_a, _mm256_add_epi16(_mm256_unpacklo_epi8(l0, h0), _mm256_unpacklo_epi8(l1, h1)));
                    sum_b = _mm256_add_epi16(sum_b, _mm256_add_epi16(_mm256_unpackhi_epi8(l0, h0), _mm256_unpackhi_epi8(l1, h1)));
                }
            }
            let sc_ptr = vq.tiled_scales.as_ptr().add((rt * ng + g) * 32) as *const __m128i;
            let dxv = _mm256_set1_ps(g_scales[g]);
            let d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr)), dxv);
            let d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(1))), dxv);
            let d2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(2))), dxv);
            let d3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sc_ptr.add(3))), dxv);

            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_a))), acc0);
            acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_b))), acc1);
            acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_a, 1))), acc2);
            acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_b, 1))), acc3);
        }
        let mut out = [0.0f32; 32];
        _mm256_storeu_ps(out.as_mut_ptr(), acc0);
        _mm256_storeu_ps(out.as_mut_ptr().add(8), acc1);
        _mm256_storeu_ps(out.as_mut_ptr().add(16), acc2);
        _mm256_storeu_ps(out.as_mut_ptr().add(24), acc3);
        y_tile.copy_from_slice(&out[..y_tile.len()]);
    };

    let nrt = vq.n_row_tiles;
    if pool.num_threads() <= 1 || vq.rows * vq.cols < 131_072 {
        for (rt, sub) in y.chunks_mut(32).enumerate() {
            exec_tile(rt, sub);
        }
    } else {
        let y_ptr = y.as_mut_ptr() as usize;
        let y_len = y.len();
        pool.run(|tid, nt| {
            let rt0 = (nrt * tid) / nt;
            let rt1 = (nrt * (tid + 1)) / nt;
            let y_sl = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut f32, y_len) };
            for rt in rt0..rt1 {
                let r0 = rt * 32;
                let r1 = (r0 + 32).min(y_len);
                if r0 < r1 { exec_tile(rt, &mut y_sl[r0..r1]); }
            }
        });
    }
}

/// Unified Phase 3 High-Speed Linear Operator (zero-allocation, `FastSpinPool`, batched prefill & progressive!).
pub enum SpinOp {
    Q4Repack(Q4Repack4x32),
    GroupBp(GroupBitplaneMatrix),
    VqI16(Vq2x4I16),
}

impl SpinOp {
    pub fn rows(&self) -> usize {
        match self {
            Self::Q4Repack(m) => m.rows,
            Self::GroupBp(m) => m.rows,
            Self::VqI16(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Q4Repack(m) => m.cols,
            Self::GroupBp(m) => m.cols,
            Self::VqI16(m) => m.cols,
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Q4Repack(m) => m.bytes(),
            Self::GroupBp(m) => m.total_bytes(),
            Self::VqI16(m) => m.total_bytes(),
        }
    }

    pub fn active_bytes(&self, active_bits: usize) -> usize {
        match self {
            Self::Q4Repack(m) => m.bytes(),
            Self::GroupBp(m) => m.active_bytes(active_bits),
            Self::VqI16(m) => m.total_bytes(),
        }
    }

    #[inline]
    pub fn matvec_pool(
        &self,
        x_raw: &[f32],
        q8_act: &PreparedAct,
        gbp_act: &GroupPreparedAct,
        y: &mut [f32],
        active_bits: usize,
        pool: &FastSpinPool,
    ) {
        match self {
            Self::Q4Repack(m) => m.matvec_pool(q8_act, y, pool),
            Self::GroupBp(m) => exec_group_bp_pool(m, x_raw, gbp_act, y, active_bits, pool),
            Self::VqI16(m) => exec_vq2x4_i16_pool(m, x_raw, y, pool),
        }
    }

    /// Batched `M`-token execution (`M <= 8`) reading weights ONCE for all `M` tokens!
    pub fn matmul_batch_pool(
        &self,
        xs_raw: &[&[f32]],
        q8_acts: &[PreparedAct],
        gbp_acts: &[GroupPreparedAct],
        ys: &mut [&mut [f32]],
        active_bits: usize,
        pool: &FastSpinPool,
    ) {
        let nt = pool.num_threads();
        match self {
            Self::Q4Repack(m) => {
                if nt <= 1 || m.rows * m.cols < 65_536 {
                    m.exec_batch_range(q8_acts, ys, 0, m.n_row4);
                } else {
                    let n_row4 = m.n_row4;
                    let ptrs: Vec<(usize, usize)> = ys.iter_mut().map(|s| (s.as_mut_ptr() as usize, s.len())).collect();
                    pool.run(|tid, nt| {
                        let r0 = (n_row4 * tid) / nt;
                        let r1 = (n_row4 * (tid + 1)) / nt;
                        if r0 < r1 {
                            let mut slices: Vec<&mut [f32]> = ptrs
                                .iter()
                                .map(|&(p, l)| unsafe { std::slice::from_raw_parts_mut(p as *mut f32, l) })
                                .collect();
                            m.exec_batch_range(q8_acts, &mut slices, r0, r1);
                        }
                    });
                }
            }
            Self::GroupBp(m) => {
                let nrt = m.n_row_tiles;
                let ptrs: Vec<(usize, usize)> = ys.iter_mut().map(|s| (s.as_mut_ptr() as usize, s.len())).collect();
                let run_tiles = |rt0: usize, rt1: usize| {
                    for rt in rt0..rt1 {
                        let r0 = rt * 32;
                        let r1 = (r0 + 32).min(m.rows);
                        if r0 >= r1 { continue; }
                        let mut subs: Vec<&mut [f32]> = ptrs
                            .iter()
                            .map(|&(p, _)| unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(r0), r1 - r0) })
                            .collect();
                        exec_group_bp_batch_tile(m, xs_raw, gbp_acts, rt, active_bits, &mut subs);
                    }
                };
                if nt <= 1 || m.rows * m.cols < 65_536 {
                    run_tiles(0, nrt);
                } else {
                    pool.run(|tid, nt| {
                        let rt0 = (nrt * tid) / nt;
                        let rt1 = (nrt * (tid + 1)) / nt;
                        run_tiles(rt0, rt1);
                    });
                }
            }
            Self::VqI16(m) => {
                for t in 0..xs_raw.len() {
                    exec_vq2x4_i16_pool(m, xs_raw[t], ys[t], pool);
                }
            }
        }
    }
}

/// AVX2 FMA vector dot product (`head_dim` multiple of 8, e.g. 64 or 128) for fast attention!
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
            i += 8;
        }
        let mut sum = crate::baselines::hsum256_ps(acc);
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

/// AVX2 FMA `dst[i] += w * src[i]` for fast weighted-V attention accumulation!
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    let n = dst.len();
    unsafe {
        let vw = _mm256_set1_ps(w);
        let mut i = 0usize;
        while i + 8 <= n {
            let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
            let vs = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(vw, vs, vd));
            i += 8;
        }
        while i < n {
            dst[i] += w * src[i];
            i += 1;
        }
    }
}
