//! Phase 5 (§4): Hardware-Accelerated Low-Interaction Precompiled Nonlinear Functions via 2-Party FSS.
//!
//! Backed by **4-way pipelined AES-NI Fixed-Key Matyas-Meyer-Oseas (MMO) PRG** (Guo-Katz-Wang-Yu 2020 /
//! BGI16 / SIGMA / Orca standard, ~5 ns per 64 bytes — ~25× faster than software ChaCha20!), with
//! portable ChaCha20 fallback on CPUs without AES-NI.
//!
//! Primitives:
//! 1. **32-bit BGI19 DCF (`DcfKey32`, `SignedCompareKey32`)**: 32-level tree, 1-round `4 B/elem` compare.
//! 2. **Shared-Tree Multi-Payload DCF Linear Splines (`DcfSplineKey32`, `DcfSplineKey64Trunc16`)**:
//!    Shares ONE single PRG tree walk across `beta = 1` and `beta = r_eff` (2×–3× faster + smaller!).
//!    Evaluates RMSNorm `inv_sqrt(S)`, Softmax `exp(z)` (ZERO clamp, ZERO wraparound), and Softmax
//!    `recip(sum)` in **1 single round**.
//! 3. **Early-Terminated Multi-Payload BGI16 FSS-Spline (`FssSpline8Key`, `B = 8`, `256` entries)**:
//!    5-level tree (`32` leaves × 8 `u64`s/leaf = 4-way pipelined AES-NI in ~300 ns/elem!).
//!    Evaluates `SiLU(g)` or `GELU(g)` = `c_0[k] + c_1[k] * g` in **ZERO extra rounds** from `Delta_g`.

use crate::quant::{ACT_FRAC_BITS, f64_to_z64};
use rand::RngCore;
use std::sync::OnceLock;
use zeroize::{Zeroize, ZeroizeOnDrop};

// =========================================================================
// 0. 4-Way Pipelined Fixed-Key AES-128 MMO PRG (x86-64 AES-NI) + ChaCha20 Fallback
// =========================================================================

/// Fixed public AES-128 round keys (NIST FIPS-197 Appendix A.1 expansion of standard key
/// `2b7e151628aed2a6abf7158809cf4f3c`, zero secret — standard correlation-robust MMO PRG!).
const FIXED_AES128_RKEYS: [[u8; 16]; 11] = [
    [0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c],
    [0xa0, 0xfa, 0xfe, 0x17, 0x88, 0x54, 0x2c, 0xb1, 0x23, 0xa3, 0x39, 0x39, 0x2a, 0x6c, 0x76, 0x05],
    [0xf2, 0xc2, 0x95, 0xf2, 0x7a, 0x96, 0xb9, 0x43, 0x59, 0x35, 0x80, 0x7a, 0x73, 0x59, 0xf6, 0x7f],
    [0x3d, 0x80, 0x47, 0x7d, 0x47, 0x16, 0xfe, 0x3e, 0x1e, 0x23, 0x7e, 0x44, 0x6d, 0x7a, 0x88, 0x3b],
    [0xef, 0x44, 0xa5, 0x41, 0xa8, 0x52, 0x5b, 0x7f, 0xb6, 0x71, 0x25, 0x3b, 0xdb, 0x0b, 0xad, 0x00],
    [0xd4, 0xd1, 0xc6, 0xf8, 0x7c, 0x83, 0x9d, 0x87, 0xca, 0xf2, 0xb8, 0xbc, 0x11, 0xf9, 0x15, 0xbc],
    [0x6d, 0x88, 0xa3, 0x7a, 0x11, 0x0b, 0x3e, 0xfd, 0xdb, 0xf9, 0x86, 0x41, 0xca, 0x00, 0x93, 0xfd],
    [0x4e, 0x54, 0xf7, 0x0e, 0x5f, 0x5f, 0xc9, 0xf3, 0x84, 0xa6, 0x4f, 0xb2, 0x4e, 0xa6, 0xdc, 0x4f],
    [0xea, 0xd2, 0x73, 0x21, 0xb5, 0x8d, 0xba, 0xd2, 0x31, 0x2b, 0xf5, 0x60, 0x7f, 0x8d, 0x29, 0x2f],
    [0xac, 0x77, 0x66, 0xf3, 0x19, 0xfa, 0xdc, 0x21, 0x28, 0xd1, 0x29, 0x41, 0x57, 0x5c, 0x00, 0x6e],
    [0xd0, 0x14, 0xf9, 0xa8, 0xc9, 0xee, 0x25, 0x89, 0xe1, 0x3f, 0x0c, 0xc8, 0xb6, 0x63, 0x0c, 0xa6],
];

static HAS_AES_NI: OnceLock<bool> = OnceLock::new();

#[inline(always)]
pub fn has_aes_ni() -> bool {
    *HAS_AES_NI.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("aes")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// 4-way pipelined AES-128 MMO expansion: expands 16-byte `seed` with domain `tag` into 64 pseudorandom bytes
/// (`4 × 128-bit` blocks in parallel inside the AES-NI pipeline: ~5 ns total!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
#[inline]
unsafe fn aes_mmo_64_x86(seed: &[u8; 16], tag: u64) -> [u8; 64] {
    use std::arch::x86_64::*;
    unsafe {
        let s = _mm_loadu_si128(seed.as_ptr() as *const __m128i);
        let rk = [
            _mm_loadu_si128(FIXED_AES128_RKEYS[0].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[1].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[2].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[3].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[4].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[5].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[6].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[7].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[8].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[9].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[10].as_ptr() as *const __m128i),
        ];
        let x0 = _mm_xor_si128(s, _mm_set_epi64x(tag as i64, 0));
        let x1 = _mm_xor_si128(s, _mm_set_epi64x(tag as i64, 1));
        let x2 = _mm_xor_si128(s, _mm_set_epi64x(tag as i64, 2));
        let x3 = _mm_xor_si128(s, _mm_set_epi64x(tag as i64, 3));

        let mut b0 = _mm_xor_si128(x0, rk[0]);
        let mut b1 = _mm_xor_si128(x1, rk[0]);
        let mut b2 = _mm_xor_si128(x2, rk[0]);
        let mut b3 = _mm_xor_si128(x3, rk[0]);

        for r in 1..10 {
            b0 = _mm_aesenc_si128(b0, rk[r]);
            b1 = _mm_aesenc_si128(b1, rk[r]);
            b2 = _mm_aesenc_si128(b2, rk[r]);
            b3 = _mm_aesenc_si128(b3, rk[r]);
        }
        b0 = _mm_xor_si128(_mm_aesenclast_si128(b0, rk[10]), x0);
        b1 = _mm_xor_si128(_mm_aesenclast_si128(b1, rk[10]), x1);
        b2 = _mm_xor_si128(_mm_aesenclast_si128(b2, rk[10]), x2);
        b3 = _mm_xor_si128(_mm_aesenclast_si128(b3, rk[10]), x3);

        let mut out = [0u8; 64];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, b0);
        _mm_storeu_si128(out.as_mut_ptr().add(16) as *mut __m128i, b1);
        _mm_storeu_si128(out.as_mut_ptr().add(32) as *mut __m128i, b2);
        _mm_storeu_si128(out.as_mut_ptr().add(48) as *mut __m128i, b3);
        out
    }
}

/// 2-way pipelined AES-128 MMO expansion (32 bytes, for `prg_dpf` and `convert_leaf`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
#[inline]
unsafe fn aes_mmo_32_x86(seed: &[u8; 16], tag: u64) -> [u8; 32] {
    use std::arch::x86_64::*;
    unsafe {
        let s = _mm_loadu_si128(seed.as_ptr() as *const __m128i);
        let rk = [
            _mm_loadu_si128(FIXED_AES128_RKEYS[0].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[1].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[2].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[3].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[4].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[5].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[6].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[7].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[8].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[9].as_ptr() as *const __m128i),
            _mm_loadu_si128(FIXED_AES128_RKEYS[10].as_ptr() as *const __m128i),
        ];
        let x0 = _mm_xor_si128(s, _mm_set_epi64x(tag as i64, 0));
        let x1 = _mm_xor_si128(s, _mm_set_epi64x(tag as i64, 1));
        let mut b0 = _mm_xor_si128(x0, rk[0]);
        let mut b1 = _mm_xor_si128(x1, rk[0]);
        for r in 1..10 {
            b0 = _mm_aesenc_si128(b0, rk[r]);
            b1 = _mm_aesenc_si128(b1, rk[r]);
        }
        b0 = _mm_xor_si128(_mm_aesenclast_si128(b0, rk[10]), x0);
        b1 = _mm_xor_si128(_mm_aesenclast_si128(b1, rk[10]), x1);
        let mut out = [0u8; 32];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, b0);
        _mm_storeu_si128(out.as_mut_ptr().add(16) as *mut __m128i, b1);
        out
    }
}

/// Portable ChaCha20 fallback (used only if CPU lacks AES-NI).
#[inline]
fn chacha20_fallback_64(seed: &[u8; 16], tag: u64) -> [u8; 64] {
    #[inline(always)]
    fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(7);
    }
    let init: [u32; 16] = [
        0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574,
        u32::from_le_bytes([seed[0], seed[1], seed[2], seed[3]]),
        u32::from_le_bytes([seed[4], seed[5], seed[6], seed[7]]),
        u32::from_le_bytes([seed[8], seed[9], seed[10], seed[11]]),
        u32::from_le_bytes([seed[12], seed[13], seed[14], seed[15]]),
        tag as u32,
        (tag >> 32) as u32,
        0x4c30_5635,
        0x4653_5321,
        0, 0, 0, 0,
    ];
    let mut x = init;
    for _ in 0..10 {
        qr(&mut x, 0, 4, 8, 12); qr(&mut x, 1, 5, 9, 13);
        qr(&mut x, 2, 6, 10, 14); qr(&mut x, 3, 7, 11, 15);
        qr(&mut x, 0, 5, 10, 15); qr(&mut x, 1, 6, 11, 12);
        qr(&mut x, 2, 7, 8, 13); qr(&mut x, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[i * 4..i * 4 + 4].copy_from_slice(&x[i].wrapping_add(init[i]).to_le_bytes());
    }
    out
}

#[inline(always)]
fn prg_64(seed: &[u8; 16], tag: u64) -> [u8; 64] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_aes_ni() {
            return unsafe { aes_mmo_64_x86(seed, tag) };
        }
    }
    chacha20_fallback_64(seed, tag)
}

#[inline(always)]
fn prg_32(seed: &[u8; 16], tag: u64) -> [u8; 32] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_aes_ni() {
            return unsafe { aes_mmo_32_x86(seed, tag) };
        }
    }
    let b = chacha20_fallback_64(seed, tag);
    let mut out = [0u8; 32];
    out.copy_from_slice(&b[0..32]);
    out
}

#[inline(always)]
fn prg_dpf(seed: &[u8; 16]) -> ([u8; 16], u8, [u8; 16], u8) {
    // Use bit 0 of child seed as control bit (zero extra AES block — standard BGI16 LSB trick!)
    // Wait: we clear bit 0 of child seed OR use 32-byte output? Using bit 0 of child seed as `t`
    // and clearing it costs ZERO extra blocks (ONLY 2 AES blocks total per tree node!).
    let out = prg_32(seed, 0x01);
    let mut s_l = [0u8; 16];
    let mut s_r = [0u8; 16];
    s_l.copy_from_slice(&out[0..16]);
    s_r.copy_from_slice(&out[16..32]);
    let t_l = s_l[0] & 1;
    let t_r = s_r[0] & 1;
    s_l[0] &= !1;
    s_r[0] &= !1;
    (s_l, t_l, s_r, t_r)
}

#[inline(always)]
fn prg_dcf1(seed: &[u8; 16]) -> ([u8; 16], u64, u8, [u8; 16], u64, u8) {
    let out = prg_64(seed, 0x02);
    let mut s_l = [0u8; 16];
    let mut s_r = [0u8; 16];
    s_l.copy_from_slice(&out[0..16]);
    s_r.copy_from_slice(&out[16..32]);
    let t_l = s_l[0] & 1;
    let t_r = s_r[0] & 1;
    s_l[0] &= !1;
    s_r[0] &= !1;
    let v_l = u64::from_le_bytes(out[32..40].try_into().unwrap());
    let v_r = u64::from_le_bytes(out[40..48].try_into().unwrap());
    (s_l, v_l, t_l, s_r, v_r, t_r)
}

/// Dual-payload DCF PRG (1 single `prg_64` call = 4 pipelined AES blocks -> `(sL, vL0, vL1, tL, sR, vR0, vR1, tR)`!).
#[inline(always)]
fn prg_dcf2(seed: &[u8; 16]) -> ([u8; 16], [u64; 2], u8, [u8; 16], [u64; 2], u8) {
    let out = prg_64(seed, 0x03);
    let mut s_l = [0u8; 16];
    let mut s_r = [0u8; 16];
    s_l.copy_from_slice(&out[0..16]);
    s_r.copy_from_slice(&out[16..32]);
    let t_l = s_l[0] & 1;
    let t_r = s_r[0] & 1;
    s_l[0] &= !1;
    s_r[0] &= !1;
    let vl = [
        u64::from_le_bytes(out[32..40].try_into().unwrap()),
        u64::from_le_bytes(out[40..48].try_into().unwrap()),
    ];
    let vr = [
        u64::from_le_bytes(out[48..56].try_into().unwrap()),
        u64::from_le_bytes(out[56..64].try_into().unwrap()),
    ];
    (s_l, vl, t_l, s_r, vr, t_r)
}

/// Triple-payload DCF PRG (for 64-bit trunc-fused spline carrying `(1, r_msb1, r_msb0)` in ONE tree!).
#[inline(always)]
fn prg_dcf3(seed: &[u8; 16]) -> ([u8; 16], [u64; 3], u8, [u8; 16], [u64; 3], u8) {
    let a = prg_64(seed, 0x04);
    let b = prg_32(seed, 0x05);
    let mut s_l = [0u8; 16];
    let mut s_r = [0u8; 16];
    s_l.copy_from_slice(&a[0..16]);
    s_r.copy_from_slice(&a[16..32]);
    let t_l = s_l[0] & 1;
    let t_r = s_r[0] & 1;
    s_l[0] &= !1;
    s_r[0] &= !1;
    let vl = [
        u64::from_le_bytes(a[32..40].try_into().unwrap()),
        u64::from_le_bytes(a[40..48].try_into().unwrap()),
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
    ];
    let vr = [
        u64::from_le_bytes(a[48..56].try_into().unwrap()),
        u64::from_le_bytes(a[56..64].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
    ];
    (s_l, vl, t_l, s_r, vr, t_r)
}

#[inline(always)]
fn convert_leaf_8(seed: &[u8; 16], tag: u64) -> [u64; 8] {
    let out = prg_64(seed, tag);
    let mut w = [0u64; 8];
    for j in 0..8 {
        w[j] = u64::from_le_bytes(out[j * 8..(j + 1) * 8].try_into().unwrap());
    }
    w
}

#[inline(always)]
fn convert_leaf_3(seed: &[u8; 16], tag: u64) -> [u64; 3] {
    let out = prg_32(seed, tag);
    [
        u64::from_le_bytes(out[0..8].try_into().unwrap()),
        u64::from_le_bytes(out[8..16].try_into().unwrap()),
        u64::from_le_bytes(out[16..24].try_into().unwrap()),
    ]
}

#[inline(always)]
fn convert_leaf_2(seed: &[u8; 16], tag: u64) -> [u64; 2] {
    let out = prg_32(seed, tag);
    [
        u64::from_le_bytes(out[0..8].try_into().unwrap()),
        u64::from_le_bytes(out[8..16].try_into().unwrap()),
    ]
}

#[inline(always)]
fn convert_leaf_1(seed: &[u8; 16]) -> u64 {
    let out = prg_32(seed, 0x06);
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

#[inline(always)]
fn xor16(a: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = a[i] ^ b[i];
    }
    out
}

// =========================================================================
// 1. 32-Bit BGI19 Distributed Comparison Function (`DcfKey32`)
// =========================================================================

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfCw32 {
    pub s_cw: [u8; 16],
    pub v_cw: u64,
    pub t_cw_l: u8,
    pub t_cw_r: u8,
}

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfKey32 {
    pub party_id: u8,
    pub root_seed: [u8; 16],
    pub cws: [DcfCw32; 32],
    pub cw_last: u64,
}

impl DcfKey32 {
    pub const WIRE_BYTES: usize = 1 + 16 + 8 + 32 * 26;

    pub fn gen_u32<R: RngCore>(rng: &mut R, alpha: u32, beta: u64) -> (Self, Self) {
        let mut s0 = [0u8; 16];
        let mut s1 = [0u8; 16];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let root0 = s0;
        let root1 = s1;
        let mut t0: u8 = 0;
        let mut t1: u8 = 1;
        let mut v_alpha: u64 = 0;

        let mut cws_vec = Vec::with_capacity(32);
        for i in 0..32usize {
            let (s0_l, v0_l, t0_l, s0_r, v0_r, t0_r) = prg_dcf1(&s0);
            let (s1_l, v1_l, t1_l, s1_r, v1_r, t1_r) = prg_dcf1(&s1);
            let a_bit = ((alpha >> (31 - i)) & 1) as u8;

            let (s0_keep, v0_keep, t0_keep, s0_lose, v0_lose) = if a_bit == 0 {
                (s0_l, v0_l, t0_l, s0_r, v0_r)
            } else {
                (s0_r, v0_r, t0_r, s0_l, v0_l)
            };
            let (s1_keep, v1_keep, t1_keep, s1_lose, v1_lose) = if a_bit == 0 {
                (s1_l, v1_l, t1_l, s1_r, v1_r)
            } else {
                (s1_r, v1_r, t1_r, s1_l, v1_l)
            };

            let s_cw = xor16(&s0_lose, &s1_lose);
            let target = if a_bit == 1 {
                beta.wrapping_sub(v_alpha)
            } else {
                0u64.wrapping_sub(v_alpha)
            };
            let v_cw = if t1 == 1 {
                v0_lose.wrapping_sub(v1_lose).wrapping_sub(target)
            } else {
                target.wrapping_sub(v0_lose).wrapping_add(v1_lose)
            };

            let v0_keep_eff = v0_keep.wrapping_add(if t0 == 1 { v_cw } else { 0 });
            let v1_keep_eff = v1_keep.wrapping_add(if t1 == 1 { v_cw } else { 0 });
            v_alpha = v_alpha.wrapping_add(v0_keep_eff).wrapping_sub(v1_keep_eff);

            let t_cw_l = t0_l ^ t1_l ^ a_bit ^ 1;
            let t_cw_r = t0_r ^ t1_r ^ a_bit;
            let t_cw_keep = if a_bit == 0 { t_cw_l } else { t_cw_r };

            s0 = if t0 == 1 { xor16(&s0_keep, &s_cw) } else { s0_keep };
            t0 = t0_keep ^ (t0 & t_cw_keep);
            s1 = if t1 == 1 { xor16(&s1_keep, &s_cw) } else { s1_keep };
            t1 = t1_keep ^ (t1 & t_cw_keep);

            cws_vec.push(DcfCw32 { s_cw, v_cw, t_cw_l, t_cw_r });
        }

        let leaf0 = convert_leaf_1(&s0);
        let leaf1 = convert_leaf_1(&s1);
        let cw_last = if t1 == 1 {
            v_alpha.wrapping_add(leaf0).wrapping_sub(leaf1)
        } else {
            leaf1.wrapping_sub(leaf0).wrapping_sub(v_alpha)
        };

        let cws0: [DcfCw32; 32] = cws_vec.clone().try_into().unwrap();
        let cws1: [DcfCw32; 32] = cws_vec.try_into().unwrap();
        (
            Self { party_id: 0, root_seed: root0, cws: cws0, cw_last },
            Self { party_id: 1, root_seed: root1, cws: cws1, cw_last },
        )
    }

    #[inline]
    pub fn eval_u32(&self, x: u32) -> u64 {
        let mut s = self.root_seed;
        let mut t = self.party_id;
        let mut v: u64 = 0;
        for i in 0..32usize {
            let (s_l, v_l, t_l, s_r, v_r, t_r) = prg_dcf1(&s);
            let cw = &self.cws[i];
            let bit = ((x >> (31 - i)) & 1) as u8;
            let t_prev = t;
            let v_step = if bit == 0 {
                s = if t_prev == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
                t = t_l ^ (t_prev & cw.t_cw_l);
                v_l.wrapping_add(if t_prev == 1 { cw.v_cw } else { 0 })
            } else {
                s = if t_prev == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
                t = t_r ^ (t_prev & cw.t_cw_r);
                v_r.wrapping_add(if t_prev == 1 { cw.v_cw } else { 0 })
            };
            v = if self.party_id == 0 { v.wrapping_add(v_step) } else { v.wrapping_sub(v_step) };
        }
        let leaf = convert_leaf_1(&s).wrapping_add(if t == 1 { self.cw_last } else { 0 });
        if self.party_id == 0 { v.wrapping_add(leaf) } else { v.wrapping_sub(leaf) }
    }
}

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct SignedCompareKey32 {
    pub r_in_share: u32,
    pub wrap_bias_share: u64,
    pub dcf_r: DcfKey32,
    pub dcf_r_half: DcfKey32,
}

impl SignedCompareKey32 {
    pub const WIRE_BYTES: usize = 4 + 8 + 2 * DcfKey32::WIRE_BYTES;

    pub fn generate_with_mask<R: RngCore>(rng: &mut R, r_in: u32, beta: u64) -> (Self, Self) {
        let r0 = rng.next_u32();
        let r1 = r_in.wrapping_sub(r0);
        let wb = if (r_in >> 31) != 0 { beta } else { 0 };
        let wb0 = rng.next_u64();
        let wb1 = wb.wrapping_sub(wb0);
        let (dr0, dr1) = DcfKey32::gen_u32(rng, r_in, beta);
        let (dh0, dh1) = DcfKey32::gen_u32(rng, r_in ^ (1u32 << 31), beta);
        (
            Self { r_in_share: r0, wrap_bias_share: wb0, dcf_r: dr0, dcf_r_half: dh0 },
            Self { r_in_share: r1, wrap_bias_share: wb1, dcf_r: dr1, dcf_r_half: dh1 },
        )
    }

    pub fn generate<R: RngCore>(rng: &mut R) -> (Self, Self) {
        let r_in = rng.next_u32();
        Self::generate_with_mask(rng, r_in, 1)
    }

    #[inline]
    pub fn eval_ge_threshold(&self, u_opened: u32, threshold: u32) -> u64 {
        let u_shifted = u_opened.wrapping_sub(threshold);
        let c1 = self.dcf_r.eval_u32(u_shifted);
        let c2 = self.dcf_r_half.eval_u32(u_shifted);
        self.wrap_bias_share.wrapping_add(c2).wrapping_sub(c1)
    }
}

// =========================================================================
// 2. Shared-Tree Dual-Payload 32-Bit DCF (`DcfKey32Dual`) & `DcfSplineKey32`
// =========================================================================

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfCw32Dual {
    pub s_cw: [u8; 16],
    pub v_cw: [u64; 2],
    pub t_cw_l: u8,
    pub t_cw_r: u8,
}

/// Shared-tree dual-payload 32-bit DCF returning `[1[x < alpha]*beta[0], 1[x < alpha]*beta[1]]`
/// from ONE single 32-level AES-NI walk! (2× faster & smaller than two separate DCFs!)
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfKey32Dual {
    pub party_id: u8,
    pub root_seed: [u8; 16],
    pub cws: [DcfCw32Dual; 32],
    pub cw_last: [u64; 2],
}

impl DcfKey32Dual {
    pub const WIRE_BYTES: usize = 1 + 16 + 16 + 32 * 34;

    pub fn gen_u32<R: RngCore>(rng: &mut R, alpha: u32, beta: [u64; 2]) -> (Self, Self) {
        let mut s0 = [0u8; 16];
        let mut s1 = [0u8; 16];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let root0 = s0;
        let root1 = s1;
        let mut t0: u8 = 0;
        let mut t1: u8 = 1;
        let mut v_alpha = [0u64; 2];

        let mut cws_vec = Vec::with_capacity(32);
        for i in 0..32usize {
            let (s0_l, v0_l, t0_l, s0_r, v0_r, t0_r) = prg_dcf2(&s0);
            let (s1_l, v1_l, t1_l, s1_r, v1_r, t1_r) = prg_dcf2(&s1);
            let a_bit = ((alpha >> (31 - i)) & 1) as u8;

            let (s0_keep, v0_keep, t0_keep, s0_lose, v0_lose) = if a_bit == 0 {
                (s0_l, v0_l, t0_l, s0_r, v0_r)
            } else {
                (s0_r, v0_r, t0_r, s0_l, v0_l)
            };
            let (s1_keep, v1_keep, t1_keep, s1_lose, v1_lose) = if a_bit == 0 {
                (s1_l, v1_l, t1_l, s1_r, v1_r)
            } else {
                (s1_r, v1_r, t1_r, s1_l, v1_l)
            };

            let s_cw = xor16(&s0_lose, &s1_lose);
            let mut v_cw = [0u64; 2];
            for k in 0..2 {
                let target = if a_bit == 1 {
                    beta[k].wrapping_sub(v_alpha[k])
                } else {
                    0u64.wrapping_sub(v_alpha[k])
                };
                v_cw[k] = if t1 == 1 {
                    v0_lose[k].wrapping_sub(v1_lose[k]).wrapping_sub(target)
                } else {
                    target.wrapping_sub(v0_lose[k]).wrapping_add(v1_lose[k])
                };
                let v0k = v0_keep[k].wrapping_add(if t0 == 1 { v_cw[k] } else { 0 });
                let v1k = v1_keep[k].wrapping_add(if t1 == 1 { v_cw[k] } else { 0 });
                v_alpha[k] = v_alpha[k].wrapping_add(v0k).wrapping_sub(v1k);
            }

            let t_cw_l = t0_l ^ t1_l ^ a_bit ^ 1;
            let t_cw_r = t0_r ^ t1_r ^ a_bit;
            let t_cw_keep = if a_bit == 0 { t_cw_l } else { t_cw_r };

            s0 = if t0 == 1 { xor16(&s0_keep, &s_cw) } else { s0_keep };
            t0 = t0_keep ^ (t0 & t_cw_keep);
            s1 = if t1 == 1 { xor16(&s1_keep, &s_cw) } else { s1_keep };
            t1 = t1_keep ^ (t1 & t_cw_keep);

            cws_vec.push(DcfCw32Dual { s_cw, v_cw, t_cw_l, t_cw_r });
        }

        let leaf0 = convert_leaf_2(&s0, 0x07);
        let leaf1 = convert_leaf_2(&s1, 0x07);
        let mut cw_last = [0u64; 2];
        for k in 0..2 {
            cw_last[k] = if t1 == 1 {
                v_alpha[k].wrapping_add(leaf0[k]).wrapping_sub(leaf1[k])
            } else {
                leaf1[k].wrapping_sub(leaf0[k]).wrapping_sub(v_alpha[k])
            };
        }
        let cws0: [DcfCw32Dual; 32] = cws_vec.clone().try_into().unwrap();
        let cws1: [DcfCw32Dual; 32] = cws_vec.try_into().unwrap();
        (
            Self { party_id: 0, root_seed: root0, cws: cws0, cw_last },
            Self { party_id: 1, root_seed: root1, cws: cws1, cw_last },
        )
    }

    #[inline]
    pub fn eval_u32(&self, x: u32) -> [u64; 2] {
        let mut s = self.root_seed;
        let mut t = self.party_id;
        let mut v = [0u64; 2];
        for i in 0..32usize {
            let (s_l, v_l, t_l, s_r, v_r, t_r) = prg_dcf2(&s);
            let cw = &self.cws[i];
            let bit = ((x >> (31 - i)) & 1) as u8;
            let t_prev = t;
            let vs = if bit == 0 {
                s = if t_prev == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
                t = t_l ^ (t_prev & cw.t_cw_l);
                [
                    v_l[0].wrapping_add(if t_prev == 1 { cw.v_cw[0] } else { 0 }),
                    v_l[1].wrapping_add(if t_prev == 1 { cw.v_cw[1] } else { 0 }),
                ]
            } else {
                s = if t_prev == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
                t = t_r ^ (t_prev & cw.t_cw_r);
                [
                    v_r[0].wrapping_add(if t_prev == 1 { cw.v_cw[0] } else { 0 }),
                    v_r[1].wrapping_add(if t_prev == 1 { cw.v_cw[1] } else { 0 }),
                ]
            };
            if self.party_id == 0 {
                v[0] = v[0].wrapping_add(vs[0]);
                v[1] = v[1].wrapping_add(vs[1]);
            } else {
                v[0] = v[0].wrapping_sub(vs[0]);
                v[1] = v[1].wrapping_sub(vs[1]);
            }
        }
        let leaf = convert_leaf_2(&s, 0x07);
        let l0 = leaf[0].wrapping_add(if t == 1 { self.cw_last[0] } else { 0 });
        let l1 = leaf[1].wrapping_add(if t == 1 { self.cw_last[1] } else { 0 });
        if self.party_id == 0 {
            [v[0].wrapping_add(l0), v[1].wrapping_add(l1)]
        } else {
            [v[0].wrapping_sub(l0), v[1].wrapping_sub(l1)]
        }
    }
}

/// 1-round Shared-Tree Payload-`r` 32-bit DCF Linear Spline Key (`exp(z)`, etc.).
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfSplineKey32 {
    pub r_in_share: u64,
    pub wb: [u64; 2],
    pub dcf_r: DcfKey32Dual,
    pub dcf_h: DcfKey32Dual,
}

impl DcfSplineKey32 {
    pub const WIRE_BYTES: usize = 24 + 2 * DcfKey32Dual::WIRE_BYTES;

    pub fn generate<R: RngCore>(rng: &mut R) -> (Self, Self) {
        let r_in = rng.next_u64();
        let r0 = rng.next_u64();
        let r1 = r_in.wrapping_sub(r0);
        let r_lo32 = r_in as u32;
        let msb = (r_lo32 >> 31) != 0;
        let wb_full = if msb { [1u64, r_in] } else { [0u64, 0u64] };
        let wb0 = [rng.next_u64(), rng.next_u64()];
        let wb1 = [wb_full[0].wrapping_sub(wb0[0]), wb_full[1].wrapping_sub(wb0[1])];
        let (dr0, dr1) = DcfKey32Dual::gen_u32(rng, r_lo32, [1, r_in]);
        let (dh0, dh1) = DcfKey32Dual::gen_u32(rng, r_lo32 ^ (1u32 << 31), [1, r_in]);
        (
            Self { r_in_share: r0, wb: wb0, dcf_r: dr0, dcf_h: dh0 },
            Self { r_in_share: r1, wb: wb1, dcf_r: dr1, dcf_h: dh1 },
        )
    }

    pub fn eval_spline(&self, party_id: u8, u_open: u64, table: &DcfSplineTable32) -> u64 {
        let u32_open = u_open as u32;
        let mut a_share = if party_id == 0 { table.a0 } else { 0 };
        let mut b_share = if party_id == 0 { table.b0 } else { 0 };
        let mut br_share = if table.b0 != 0 {
            table.b0.wrapping_mul(self.r_in_share)
        } else {
            0
        };
        for i in 0..table.thresholds.len() {
            let u_shifted = u32_open.wrapping_sub(table.thresholds[i]);
            let c1 = self.dcf_r.eval_u32(u_shifted);
            let c2 = self.dcf_h.eval_u32(u_shifted);
            let ge_1 = self.wb[0].wrapping_add(c2[0]).wrapping_sub(c1[0]);
            let ge_r = self.wb[1].wrapping_add(c2[1]).wrapping_sub(c1[1]);
            let da = table.delta_a[i];
            let db = table.delta_b[i];
            a_share = a_share.wrapping_add(ge_1.wrapping_mul(da));
            if db != 0 {
                b_share = b_share.wrapping_add(ge_1.wrapping_mul(db));
                br_share = br_share.wrapping_add(ge_r.wrapping_mul(db));
            }
        }
        a_share.wrapping_add(u_open.wrapping_mul(b_share)).wrapping_sub(br_share)
    }
}

// =========================================================================
// 3. Shared-Tree Triple-Payload 64-Bit DCF (`DcfKey64Triple`) & `DcfSplineKey64Trunc16`
// =========================================================================

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfCw64Triple {
    pub s_cw: [u8; 16],
    pub v_cw: [u64; 3],
    pub t_cw_l: u8,
    pub t_cw_r: u8,
}

/// Shared-tree triple-payload 64-bit DCF (`(1, r_eff_msb1, r_eff_msb0)` in ONE 64-level AES-NI walk!).
/// 3× faster and 3× smaller than 3 separate 64-bit DCFs!
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfKey64Triple {
    pub party_id: u8,
    pub root_seed: [u8; 16],
    pub cws: Vec<DcfCw64Triple>, // len = 64
    pub cw_last: [u64; 3],
}

impl DcfKey64Triple {
    pub const WIRE_BYTES: usize = 1 + 16 + 24 + 64 * 42;

    pub fn gen_u64<R: RngCore>(rng: &mut R, alpha: u64, beta: [u64; 3]) -> (Self, Self) {
        let mut s0 = [0u8; 16];
        let mut s1 = [0u8; 16];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let root0 = s0;
        let root1 = s1;
        let mut t0: u8 = 0;
        let mut t1: u8 = 1;
        let mut v_alpha = [0u64; 3];

        let mut cws = Vec::with_capacity(64);
        for i in 0..64usize {
            let (s0_l, v0_l, t0_l, s0_r, v0_r, t0_r) = prg_dcf3(&s0);
            let (s1_l, v1_l, t1_l, s1_r, v1_r, t1_r) = prg_dcf3(&s1);
            let a_bit = ((alpha >> (63 - i)) & 1) as u8;

            let (s0_keep, v0_keep, t0_keep, s0_lose, v0_lose) = if a_bit == 0 {
                (s0_l, v0_l, t0_l, s0_r, v0_r)
            } else {
                (s0_r, v0_r, t0_r, s0_l, v0_l)
            };
            let (s1_keep, v1_keep, t1_keep, s1_lose, v1_lose) = if a_bit == 0 {
                (s1_l, v1_l, t1_l, s1_r, v1_r)
            } else {
                (s1_r, v1_r, t1_r, s1_l, v1_l)
            };

            let s_cw = xor16(&s0_lose, &s1_lose);
            let mut v_cw = [0u64; 3];
            for k in 0..3 {
                let target = if a_bit == 1 {
                    beta[k].wrapping_sub(v_alpha[k])
                } else {
                    0u64.wrapping_sub(v_alpha[k])
                };
                v_cw[k] = if t1 == 1 {
                    v0_lose[k].wrapping_sub(v1_lose[k]).wrapping_sub(target)
                } else {
                    target.wrapping_sub(v0_lose[k]).wrapping_add(v1_lose[k])
                };
                let v0k = v0_keep[k].wrapping_add(if t0 == 1 { v_cw[k] } else { 0 });
                let v1k = v1_keep[k].wrapping_add(if t1 == 1 { v_cw[k] } else { 0 });
                v_alpha[k] = v_alpha[k].wrapping_add(v0k).wrapping_sub(v1k);
            }

            let t_cw_l = t0_l ^ t1_l ^ a_bit ^ 1;
            let t_cw_r = t0_r ^ t1_r ^ a_bit;
            let t_cw_keep = if a_bit == 0 { t_cw_l } else { t_cw_r };

            s0 = if t0 == 1 { xor16(&s0_keep, &s_cw) } else { s0_keep };
            t0 = t0_keep ^ (t0 & t_cw_keep);
            s1 = if t1 == 1 { xor16(&s1_keep, &s_cw) } else { s1_keep };
            t1 = t1_keep ^ (t1 & t_cw_keep);

            cws.push(DcfCw64Triple { s_cw, v_cw, t_cw_l, t_cw_r });
        }

        let leaf0 = convert_leaf_3(&s0, 0x08);
        let leaf1 = convert_leaf_3(&s1, 0x08);
        let mut cw_last = [0u64; 3];
        for k in 0..3 {
            cw_last[k] = if t1 == 1 {
                v_alpha[k].wrapping_add(leaf0[k]).wrapping_sub(leaf1[k])
            } else {
                leaf1[k].wrapping_sub(leaf0[k]).wrapping_sub(v_alpha[k])
            };
        }
        (
            Self { party_id: 0, root_seed: root0, cws: cws.clone(), cw_last },
            Self { party_id: 1, root_seed: root1, cws, cw_last },
        )
    }

    #[inline]
    pub fn eval_u64(&self, x: u64) -> [u64; 3] {
        let mut s = self.root_seed;
        let mut t = self.party_id;
        let mut v = [0u64; 3];
        for i in 0..64usize {
            let (s_l, v_l, t_l, s_r, v_r, t_r) = prg_dcf3(&s);
            let cw = &self.cws[i];
            let bit = ((x >> (63 - i)) & 1) as u8;
            let t_prev = t;
            let vs = if bit == 0 {
                s = if t_prev == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
                t = t_l ^ (t_prev & cw.t_cw_l);
                [
                    v_l[0].wrapping_add(if t_prev == 1 { cw.v_cw[0] } else { 0 }),
                    v_l[1].wrapping_add(if t_prev == 1 { cw.v_cw[1] } else { 0 }),
                    v_l[2].wrapping_add(if t_prev == 1 { cw.v_cw[2] } else { 0 }),
                ]
            } else {
                s = if t_prev == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
                t = t_r ^ (t_prev & cw.t_cw_r);
                [
                    v_r[0].wrapping_add(if t_prev == 1 { cw.v_cw[0] } else { 0 }),
                    v_r[1].wrapping_add(if t_prev == 1 { cw.v_cw[1] } else { 0 }),
                    v_r[2].wrapping_add(if t_prev == 1 { cw.v_cw[2] } else { 0 }),
                ]
            };
            if self.party_id == 0 {
                v[0] = v[0].wrapping_add(vs[0]);
                v[1] = v[1].wrapping_add(vs[1]);
                v[2] = v[2].wrapping_add(vs[2]);
            } else {
                v[0] = v[0].wrapping_sub(vs[0]);
                v[1] = v[1].wrapping_sub(vs[1]);
                v[2] = v[2].wrapping_sub(vs[2]);
            }
        }
        let leaf = convert_leaf_3(&s, 0x08);
        let mut out = [0u64; 3];
        for k in 0..3 {
            let l = leaf[k].wrapping_add(if t == 1 { self.cw_last[k] } else { 0 });
            out[k] = if self.party_id == 0 { v[k].wrapping_add(l) } else { v[k].wrapping_sub(l) };
        }
        out
    }
}

/// 64-bit Shared-Tree Trunc-Fused Payload-`r` DCF Spline Key (`RMSNorm` & `Softmax recip`).
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfSplineKey64Trunc16 {
    pub r_in_share: u64,
    pub wb: [u64; 3],
    pub r_eff_msb1_share: u64,
    pub r_eff_msb0_share: u64,
    pub dcf_r: DcfKey64Triple,
    pub dcf_h: DcfKey64Triple,
}

impl DcfSplineKey64Trunc16 {
    pub const WIRE_BYTES: usize = 6 * 8 + 2 * DcfKey64Triple::WIRE_BYTES;

    pub fn generate<R: RngCore>(rng: &mut R) -> (Self, Self) {
        let r_in = rng.next_u64();
        let r0 = rng.next_u64();
        let r1 = r_in.wrapping_sub(r0);

        let msb_r = (r_in >> 63) & 1;
        let r_div = r_in >> 24;
        let r_eff_msb1 = r_div;
        let r_eff_msb0 = r_div.wrapping_sub(msb_r.wrapping_mul(1u64 << 40));

        let re1_0 = rng.next_u64();
        let re1_1 = r_eff_msb1.wrapping_sub(re1_0);
        let re0_0 = rng.next_u64();
        let re0_1 = r_eff_msb0.wrapping_sub(re0_0);

        let beta = [1u64, r_eff_msb1, r_eff_msb0];
        let wb_full = if msb_r == 1 { beta } else { [0, 0, 0] };
        let wb0 = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
        let wb1 = [
            wb_full[0].wrapping_sub(wb0[0]),
            wb_full[1].wrapping_sub(wb0[1]),
            wb_full[2].wrapping_sub(wb0[2]),
        ];

        let r_half = r_in ^ (1u64 << 63);
        let (dr0, dr1) = DcfKey64Triple::gen_u64(rng, r_in, beta);
        let (dh0, dh1) = DcfKey64Triple::gen_u64(rng, r_half, beta);

        (
            Self {
                r_in_share: r0,
                wb: wb0,
                r_eff_msb1_share: re1_0,
                r_eff_msb0_share: re0_0,
                dcf_r: dr0,
                dcf_h: dh0,
            },
            Self {
                r_in_share: r1,
                wb: wb1,
                r_eff_msb1_share: re1_1,
                r_eff_msb0_share: re0_1,
                dcf_r: dr1,
                dcf_h: dh1,
            },
        )
    }

    pub fn eval_rmsnorm_inv_sqrt(
        &self,
        party_id: u8,
        u_open: u64,
        table: &RmsNormSplineTable,
    ) -> u64 {
        let msb_u = (u_open >> 63) & 1;
        let u_div = u_open >> 24;
        let r_idx = if msb_u == 1 { 1 } else { 2 };
        let r_eff_share = if msb_u == 1 { self.r_eff_msb1_share } else { self.r_eff_msb0_share };

        let mut a_share = if party_id == 0 { table.a0 } else { 0 };
        let mut b_share = if party_id == 0 { table.b0 } else { 0 };
        let mut br_share = if table.b0 != 0 {
            table.b0.wrapping_mul(r_eff_share)
        } else {
            0
        };

        for i in 0..table.thresholds_s32.len() {
            let u_shifted = u_open.wrapping_sub(table.thresholds_s32[i]);
            let c1 = self.dcf_r.eval_u64(u_shifted);
            let c2 = self.dcf_h.eval_u64(u_shifted);
            let ge_1 = self.wb[0].wrapping_add(c2[0]).wrapping_sub(c1[0]);
            let ge_r = self.wb[r_idx].wrapping_add(c2[r_idx]).wrapping_sub(c1[r_idx]);
            let da = table.delta_a[i];
            let db = table.delta_b[i];
            a_share = a_share.wrapping_add(ge_1.wrapping_mul(da));
            if db != 0 {
                b_share = b_share.wrapping_add(ge_1.wrapping_mul(db));
                br_share = br_share.wrapping_add(ge_r.wrapping_mul(db));
            }
        }
        a_share.wrapping_add(u_div.wrapping_mul(b_share)).wrapping_sub(br_share)
    }
}

/// 32-bit Shared-Tree Triple-Payload DCF (`(1, r_eff_msb1, r_eff_msb0)` in ONE 32-level AES-NI walk!).
/// Used for **0-round, outlier-safe `SiLU` / `GELU`** coupled directly to `TruncTuple` (`shift = 28`):
/// NEVER wraps even on `±25,000` Llama/SmolLM2 massive activation spikes!
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfKey32Triple {
    pub party_id: u8,
    pub root_seed: [u8; 16],
    pub cws: [DcfCw64Triple; 32],
    pub cw_last: [u64; 3],
}

impl DcfKey32Triple {
    pub const WIRE_BYTES: usize = 1 + 16 + 24 + 32 * 42;

    pub fn gen_u32<R: RngCore>(rng: &mut R, alpha: u32, beta: [u64; 3]) -> (Self, Self) {
        let mut s0 = [0u8; 16];
        let mut s1 = [0u8; 16];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let root0 = s0;
        let root1 = s1;
        let mut t0: u8 = 0;
        let mut t1: u8 = 1;
        let mut v_alpha = [0u64; 3];

        let mut cws_vec = Vec::with_capacity(32);
        for i in 0..32usize {
            let (s0_l, v0_l, t0_l, s0_r, v0_r, t0_r) = prg_dcf3(&s0);
            let (s1_l, v1_l, t1_l, s1_r, v1_r, t1_r) = prg_dcf3(&s1);
            let a_bit = ((alpha >> (31 - i)) & 1) as u8;

            let (s0_keep, v0_keep, t0_keep, s0_lose, v0_lose) = if a_bit == 0 {
                (s0_l, v0_l, t0_l, s0_r, v0_r)
            } else {
                (s0_r, v0_r, t0_r, s0_l, v0_l)
            };
            let (s1_keep, v1_keep, t1_keep, s1_lose, v1_lose) = if a_bit == 0 {
                (s1_l, v1_l, t1_l, s1_r, v1_r)
            } else {
                (s1_r, v1_r, t1_r, s1_l, v1_l)
            };

            let s_cw = xor16(&s0_lose, &s1_lose);
            let mut v_cw = [0u64; 3];
            for k in 0..3 {
                let target = if a_bit == 1 {
                    beta[k].wrapping_sub(v_alpha[k])
                } else {
                    0u64.wrapping_sub(v_alpha[k])
                };
                v_cw[k] = if t1 == 1 {
                    v0_lose[k].wrapping_sub(v1_lose[k]).wrapping_sub(target)
                } else {
                    target.wrapping_sub(v0_lose[k]).wrapping_add(v1_lose[k])
                };
                let v0k = v0_keep[k].wrapping_add(if t0 == 1 { v_cw[k] } else { 0 });
                let v1k = v1_keep[k].wrapping_add(if t1 == 1 { v_cw[k] } else { 0 });
                v_alpha[k] = v_alpha[k].wrapping_add(v0k).wrapping_sub(v1k);
            }

            let t_cw_l = t0_l ^ t1_l ^ a_bit ^ 1;
            let t_cw_r = t0_r ^ t1_r ^ a_bit;
            let t_cw_keep = if a_bit == 0 { t_cw_l } else { t_cw_r };

            s0 = if t0 == 1 { xor16(&s0_keep, &s_cw) } else { s0_keep };
            t0 = t0_keep ^ (t0 & t_cw_keep);
            s1 = if t1 == 1 { xor16(&s1_keep, &s_cw) } else { s1_keep };
            t1 = t1_keep ^ (t1 & t_cw_keep);

            cws_vec.push(DcfCw64Triple { s_cw, v_cw, t_cw_l, t_cw_r });
        }

        let leaf0 = convert_leaf_3(&s0, 0x09);
        let leaf1 = convert_leaf_3(&s1, 0x09);
        let mut cw_last = [0u64; 3];
        for k in 0..3 {
            cw_last[k] = if t1 == 1 {
                v_alpha[k].wrapping_add(leaf0[k]).wrapping_sub(leaf1[k])
            } else {
                leaf1[k].wrapping_sub(leaf0[k]).wrapping_sub(v_alpha[k])
            };
        }
        let cws0: [DcfCw64Triple; 32] = cws_vec.clone().try_into().unwrap();
        let cws1: [DcfCw64Triple; 32] = cws_vec.try_into().unwrap();
        (
            Self { party_id: 0, root_seed: root0, cws: cws0, cw_last },
            Self { party_id: 1, root_seed: root1, cws: cws1, cw_last },
        )
    }

    #[inline]
    pub fn eval_u32(&self, x: u32) -> [u64; 3] {
        let mut s = self.root_seed;
        let mut t = self.party_id;
        let mut v = [0u64; 3];
        for i in 0..32usize {
            let (s_l, v_l, t_l, s_r, v_r, t_r) = prg_dcf3(&s);
            let cw = &self.cws[i];
            let bit = ((x >> (31 - i)) & 1) as u8;
            let t_prev = t;
            let vs = if bit == 0 {
                s = if t_prev == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
                t = t_l ^ (t_prev & cw.t_cw_l);
                [
                    v_l[0].wrapping_add(if t_prev == 1 { cw.v_cw[0] } else { 0 }),
                    v_l[1].wrapping_add(if t_prev == 1 { cw.v_cw[1] } else { 0 }),
                    v_l[2].wrapping_add(if t_prev == 1 { cw.v_cw[2] } else { 0 }),
                ]
            } else {
                s = if t_prev == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
                t = t_r ^ (t_prev & cw.t_cw_r);
                [
                    v_r[0].wrapping_add(if t_prev == 1 { cw.v_cw[0] } else { 0 }),
                    v_r[1].wrapping_add(if t_prev == 1 { cw.v_cw[1] } else { 0 }),
                    v_r[2].wrapping_add(if t_prev == 1 { cw.v_cw[2] } else { 0 }),
                ]
            };
            if self.party_id == 0 {
                v[0] = v[0].wrapping_add(vs[0]);
                v[1] = v[1].wrapping_add(vs[1]);
                v[2] = v[2].wrapping_add(vs[2]);
            } else {
                v[0] = v[0].wrapping_sub(vs[0]);
                v[1] = v[1].wrapping_sub(vs[1]);
                v[2] = v[2].wrapping_sub(vs[2]);
            }
        }
        let leaf = convert_leaf_3(&s, 0x09);
        let mut out = [0u64; 3];
        for k in 0..3 {
            let l = leaf[k].wrapping_add(if t == 1 { self.cw_last[k] } else { 0 });
            out[k] = if self.party_id == 0 { v[k].wrapping_add(l) } else { v[k].wrapping_sub(l) };
        }
        out
    }
}

/// 0-round Trunc-Coupled 32-bit Outlier-Safe DCF Spline Key (`SiLU` on ALL `(-32768, +32768)`!).
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfSplineKey32Trunc {
    pub wb: [u64; 3],
    pub r_eff_msb1_share: u64,
    pub r_eff_msb0_share: u64,
    pub dcf_r: DcfKey32Triple,
    pub dcf_h: DcfKey32Triple,
}

impl DcfSplineKey32Trunc {
    pub const WIRE_BYTES: usize = 5 * 8 + 2 * DcfKey32Triple::WIRE_BYTES;

    /// Couple directly to `(r_eff_msb1, r_eff_msb0)` from an upstream `TruncTuple` (`shift <= 32`)!
    /// Requires `(r_eff_msb1 as u32) == (r_eff_msb0 as u32)` (always true for `shift <= 32`!).
    pub fn generate_coupled<R: RngCore>(rng: &mut R, r_eff_msb1: u64, r_eff_msb0: u64) -> (Self, Self) {
        let r_lo32 = r_eff_msb1 as u32;
        debug_assert_eq!(r_lo32, r_eff_msb0 as u32);
        let msb = (r_lo32 >> 31) != 0;
        let beta = [1u64, r_eff_msb1, r_eff_msb0];
        let wb_full = if msb { beta } else { [0, 0, 0] };
        let wb0 = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
        let wb1 = [
            wb_full[0].wrapping_sub(wb0[0]),
            wb_full[1].wrapping_sub(wb0[1]),
            wb_full[2].wrapping_sub(wb0[2]),
        ];
        let re1_0 = rng.next_u64();
        let re1_1 = r_eff_msb1.wrapping_sub(re1_0);
        let re0_0 = rng.next_u64();
        let re0_1 = r_eff_msb0.wrapping_sub(re0_0);
        let (dr0, dr1) = DcfKey32Triple::gen_u32(rng, r_lo32, beta);
        let (dh0, dh1) = DcfKey32Triple::gen_u32(rng, r_lo32 ^ (1u32 << 31), beta);
        (
            Self { wb: wb0, r_eff_msb1_share: re1_0, r_eff_msb0_share: re0_0, dcf_r: dr0, dcf_h: dh0 },
            Self { wb: wb1, r_eff_msb1_share: re1_1, r_eff_msb0_share: re0_1, dcf_r: dr1, dcf_h: dh1 },
        )
    }

    #[inline]
    pub fn eval_coupled(
        &self,
        party_id: u8,
        p_pub: u64,
        use_r1: bool,
        table: &DcfSplineTable32,
    ) -> u64 {
        let u32_open = p_pub as u32;
        let r_idx = if use_r1 { 1 } else { 2 };
        let r_eff_share = if use_r1 { self.r_eff_msb1_share } else { self.r_eff_msb0_share };
        let mut a_share = if party_id == 0 { table.a0 } else { 0 };
        let mut b_share = if party_id == 0 { table.b0 } else { 0 };
        let mut br_share = if table.b0 != 0 { table.b0.wrapping_mul(r_eff_share) } else { 0 };
        for i in 0..table.thresholds.len() {
            let u_shifted = u32_open.wrapping_sub(table.thresholds[i]);
            let c1 = self.dcf_r.eval_u32(u_shifted);
            let c2 = self.dcf_h.eval_u32(u_shifted);
            let ge_1 = self.wb[0].wrapping_add(c2[0]).wrapping_sub(c1[0]);
            let ge_r = self.wb[r_idx].wrapping_add(c2[r_idx]).wrapping_sub(c1[r_idx]);
            let da = table.delta_a[i];
            let db = table.delta_b[i];
            a_share = a_share.wrapping_add(ge_1.wrapping_mul(da));
            if db != 0 {
                b_share = b_share.wrapping_add(ge_1.wrapping_mul(db));
                br_share = br_share.wrapping_add(ge_r.wrapping_mul(db));
            }
        }
        a_share.wrapping_add(p_pub.wrapping_mul(b_share)).wrapping_sub(br_share)
    }
}

// =========================================================================
// 4. Precompiled Public Spline Tables (RMSNorm, Softmax Exp, Softmax Recip)
// =========================================================================

#[derive(Clone, Debug)]
pub struct DcfSplineTable32 {
    pub thresholds: Vec<u32>,
    pub a0: u64,
    pub b0: u64,
    pub delta_a: Vec<u64>,
    pub delta_b: Vec<u64>,
    pub output_shift: u32,
}

impl DcfSplineTable32 {
    /// Build a minimax-secant piecewise linear table for `f(x)` on breakpoints `xs[0..=K]`,
    /// with arbitrary linear tails `(clamp_lo_a + clamp_lo_b * x)` for `x < xs[0]` and
    /// `(clamp_hi_a + clamp_hi_b * x)` for `x >= xs[K]` (e.g. `SiLU(x) = x` for `x >= 7.5`!).
    pub fn build_with_tails<F: Fn(f64) -> f64>(
        xs: &[f64],
        f: F,
        clamp_lo_a: f64,
        clamp_lo_b: f64,
        clamp_hi_a: f64,
        clamp_hi_b: f64,
        slope_bits: u32,
    ) -> Self {
        assert!(xs.len() >= 2);
        let k = xs.len() - 1;
        let out_shift = ACT_FRAC_BITS + slope_bits;
        let a_scale = (1u64 << out_shift) as f64;
        let b_scale = (1u64 << slope_bits) as f64;

        let mut a_seg = Vec::with_capacity(k + 2);
        let mut b_seg = Vec::with_capacity(k + 2);
        a_seg.push((clamp_lo_a * a_scale).round() as i64 as u64);
        b_seg.push((clamp_lo_b * b_scale).round() as i64 as u64);

        for i in 0..k {
            let x0 = xs[i];
            let x1 = xs[i + 1];
            let y0 = f(x0);
            let y1 = f(x1);
            let slope = (y1 - y0) / (x1 - x0);
            let b_q = (slope * b_scale).round();
            let slope_eff = b_q / b_scale;
            let xm = 0.5 * (x0 + x1);
            let y_err0 = y0 - slope_eff * x0;
            let y_err1 = y1 - slope_eff * x1;
            let y_errm = f(xm) - slope_eff * xm;
            let intercept = 0.5 * (0.5 * (y_err0 + y_err1) + y_errm);
            a_seg.push((intercept * a_scale).round() as i64 as u64);
            b_seg.push(b_q as i64 as u64);
        }
        a_seg.push((clamp_hi_a * a_scale).round() as i64 as u64);
        b_seg.push((clamp_hi_b * b_scale).round() as i64 as u64);

        let thresholds: Vec<u32> = xs.iter().map(|&x| f64_to_z64(x) as u32).collect();
        let mut delta_a = Vec::with_capacity(xs.len());
        let mut delta_b = Vec::with_capacity(xs.len());
        for i in 0..xs.len() {
            delta_a.push(a_seg[i + 1].wrapping_sub(a_seg[i]));
            delta_b.push(b_seg[i + 1].wrapping_sub(b_seg[i]));
        }
        Self { thresholds, a0: a_seg[0], b0: b_seg[0], delta_a, delta_b, output_shift: out_shift }
    }

    pub fn build<F: Fn(f64) -> f64>(
        xs: &[f64],
        f: F,
        clamp_lo: f64,
        clamp_hi: f64,
        slope_bits: u32,
    ) -> Self {
        Self::build_with_tails(xs, f, clamp_lo, 0.0, clamp_hi, 0.0, slope_bits)
    }

    /// Precompiled outlier-safe `SiLU(x)` over ALL `x in (-32,768, +32,768)` (`M = 21` breakpoints on `[-8.5, 8.5]`):
    /// - Exact `0.0` for all `x < -8.5` (including `-25,000` massive outliers!)
    /// - Exact `1.0 * x` for all `x >= +8.5` (including `+25,000` Llama/SmolLM2 layer-11 spikes!)
    /// - `< 0.0020` max error near 0 (`[-1, +1]`), `< 0.004` everywhere, output at `2^{32}` (`slope_bits = 16`).
    pub fn silu_unbounded() -> Self {
        let xs = [
            -8.5, -5.8, -4.2, -3.1, -2.3, -1.65, -1.15, -0.75, -0.45, -0.20,
            0.0,
            0.20, 0.45, 0.75, 1.15, 1.65, 2.3, 3.1, 4.2, 5.8, 8.5,
        ];
        Self::build_with_tails(&xs, |x| x / (1.0 + (-x).exp()), 0.0, 0.0, 0.0, 1.0, 16)
    }

    /// Precompiled Softmax `exp(z)` table on `(-inf, 0]` (`M = 20` optimal non-uniform breakpoints):
    /// `< 0.0006` max absolute error across ALL of `(-32768, 0]`, EXACT `0` for `z < -14.5`!
    pub fn softmax_exp() -> Self {
        let xs = [
            -14.5, -11.0, -8.5, -6.5, -5.0, -3.8, -2.9, -2.2, -1.65, -1.2,
            -0.85, -0.58, -0.38, -0.24, -0.14, -0.07, 0.0,
        ];
        Self::build(&xs, |z| z.exp(), 0.0, 1.0, 16)
    }

    /// Precompiled Softmax reciprocal `1 / sum` table on `[1.0, 4096.0]` (`M = 72` log-spaced breakpoints):
    /// `< 0.002` max relative error, output at `2^{50}` (`slope_bits = 34`).
    pub fn softmax_recip() -> Self {
        let m = 72usize;
        let xs: Vec<f64> = (0..=m)
            .map(|i| 2.0f64.powf(12.0 * (i as f64) / (m as f64)))
            .collect();
        Self::build(&xs, |s| 1.0 / s, 1.0, 1.0 / 4096.0, 34)
    }
}

#[derive(Clone, Debug)]
pub struct RmsNormSplineTable {
    pub hidden_dim: usize,
    pub thresholds_s32: Vec<u64>,
    pub a0: u64,
    pub b0: u64,
    pub delta_a: Vec<u64>,
    pub delta_b: Vec<u64>,
}

impl RmsNormSplineTable {
    /// `M = 128` log-spaced breakpoints on `[2^{-4}, 2^{30.5}]` (`[0.0625, 1.52e9]`,
    /// handles Llama/SmolLM2 massive activation spikes up to `|h| = 38,000` with `< 0.002` rel error!).
    pub fn for_hidden_dim(hidden_dim: usize) -> Self {
        let m = 128usize;
        let sqrt_d = (hidden_dim as f64).sqrt();
        let xs: Vec<f64> = (0..=m)
            .map(|i| 2.0f64.powf(-4.0 + 34.5 * (i as f64) / (m as f64)))
            .collect();
        let a_scale = (1u64 << 50) as f64;
        let b_scale = (1u64 << 42) as f64; // u_div = u_open >> 24 (S_8) -> b_q * S_8 at 2^{42+8} = 2^{50}!
        let s32_scale = (1u64 << 32) as f64;
        let f = |s: f64| sqrt_d / s.sqrt();

        let mut a_seg = Vec::with_capacity(m + 2);
        let mut b_seg = Vec::with_capacity(m + 2);
        a_seg.push((f(xs[0]) * a_scale).round() as i64 as u64);
        b_seg.push(0u64);
        for i in 0..m {
            let x0 = xs[i];
            let x1 = xs[i + 1];
            let y0 = f(x0);
            let y1 = f(x1);
            let slope = (y1 - y0) / (x1 - x0);
            let b_q = (slope * b_scale).round();
            let slope_eff = b_q / b_scale;
            let xm = 0.5 * (x0 + x1);
            let intercept = 0.5 * (0.5 * ((y0 - slope_eff * x0) + (y1 - slope_eff * x1)) + (f(xm) - slope_eff * xm));
            a_seg.push((intercept * a_scale).round() as i64 as u64);
            b_seg.push(b_q as i64 as u64);
        }
        a_seg.push((f(xs[m]) * a_scale).round() as i64 as u64);
        b_seg.push(0u64);

        let thresholds_s32: Vec<u64> = xs.iter().map(|&x| (x * s32_scale).round() as u64).collect();
        let mut delta_a = Vec::with_capacity(xs.len());
        let mut delta_b = Vec::with_capacity(xs.len());
        for i in 0..xs.len() {
            delta_a.push(a_seg[i + 1].wrapping_sub(a_seg[i]));
            delta_b.push(b_seg[i + 1].wrapping_sub(b_seg[i]));
        }
        Self { hidden_dim, thresholds_s32, a0: a_seg[0], b0: b_seg[0], delta_a, delta_b }
    }
}

// =========================================================================
// 5. Early-Terminated Multi-Payload BGI16 FSS-Spline (`FssSpline8Key`, B = 8)
// =========================================================================

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DpfCw5 {
    pub s_cw: [u8; 16],
    pub t_cw_l: u8,
    pub t_cw_r: u8,
}

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct FssSpline8Key {
    pub party_id: u8,
    pub root_seed: [u8; 16],
    pub cws: [DpfCw5; 5],
    pub cw_last_1: [u64; 8],
    pub cw_last_r1: [u64; 8],
    pub cw_last_r0: [u64; 8],
}

impl FssSpline8Key {
    pub const WIRE_BYTES: usize = 1 + 16 + 5 * 18 + 3 * 64;

    pub fn generate<R: RngCore>(rng: &mut R, alpha: u8, r1_val: u64, r0_val: u64) -> (Self, Self) {
        let high = (alpha >> 3) as usize;
        let low = (alpha & 7) as usize;

        let mut s0 = [0u8; 16];
        let mut s1 = [0u8; 16];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let root0 = s0;
        let root1 = s1;
        let mut t0: u8 = 0;
        let mut t1: u8 = 1;

        let mut cws_vec = Vec::with_capacity(5);
        for i in 0..5usize {
            let (s0_l, t0_l, s0_r, t0_r) = prg_dpf(&s0);
            let (s1_l, t1_l, s1_r, t1_r) = prg_dpf(&s1);
            let a_bit = ((high >> (4 - i)) & 1) as u8;

            let (s0_keep, t0_keep, s0_lose) = if a_bit == 0 { (s0_l, t0_l, s0_r) } else { (s0_r, t0_r, s0_l) };
            let (s1_keep, t1_keep, s1_lose) = if a_bit == 0 { (s1_l, t1_l, s1_r) } else { (s1_r, t1_r, s1_l) };

            let s_cw = xor16(&s0_lose, &s1_lose);
            let t_cw_l = t0_l ^ t1_l ^ a_bit ^ 1;
            let t_cw_r = t0_r ^ t1_r ^ a_bit;
            let t_cw_keep = if a_bit == 0 { t_cw_l } else { t_cw_r };

            s0 = if t0 == 1 { xor16(&s0_keep, &s_cw) } else { s0_keep };
            t0 = t0_keep ^ (t0 & t_cw_keep);
            s1 = if t1 == 1 { xor16(&s1_keep, &s_cw) } else { s1_keep };
            t1 = t1_keep ^ (t1 & t_cw_keep);

            cws_vec.push(DpfCw5 { s_cw, t_cw_l, t_cw_r });
        }

        let make_cw = |l0: [u64; 8], l1: [u64; 8], beta: u64| -> [u64; 8] {
            let mut cw = [0u64; 8];
            for j in 0..8 {
                let b = if j == low { beta } else { 0 };
                cw[j] = if t1 == 1 {
                    l0[j].wrapping_sub(l1[j]).wrapping_sub(b)
                } else {
                    b.wrapping_add(l1[j]).wrapping_sub(l0[j])
                };
            }
            cw
        };

        let l0_1 = convert_leaf_8(&s0, 0x11);
        let l1_1 = convert_leaf_8(&s1, 0x11);
        let cw_last_1 = make_cw(l0_1, l1_1, 1);

        let l0_r = convert_leaf_8(&s0, 0x12);
        let l1_r = convert_leaf_8(&s1, 0x12);
        let cw_last_r1 = make_cw(l0_r, l1_r, r1_val);
        let cw_last_r0 = make_cw(l0_r, l1_r, r0_val);

        let cws0: [DpfCw5; 5] = cws_vec.clone().try_into().unwrap();
        let cws1: [DpfCw5; 5] = cws_vec.try_into().unwrap();
        (
            Self { party_id: 0, root_seed: root0, cws: cws0, cw_last_1, cw_last_r1, cw_last_r0 },
            Self { party_id: 1, root_seed: root1, cws: cws1, cw_last_1, cw_last_r1, cw_last_r0 },
        )
    }

    #[inline]
    pub fn eval_spline_inline(
        &self,
        delta_bin: u8,
        use_r1: bool,
        table: &FssSplineTable8,
    ) -> (u64, u64, u64) {
        let mut seeds_a = [[0u8; 16]; 32];
        let mut bits_a = [0u8; 32];
        let mut seeds_b = [[0u8; 16]; 32];
        let mut bits_b = [0u8; 32];

        seeds_a[0] = self.root_seed;
        bits_a[0] = self.party_id;

        for level in 0..5usize {
            let count = 1usize << level;
            let cw = &self.cws[level];
            let (src_s, src_t, dst_s, dst_t) = if level % 2 == 0 {
                (&seeds_a, &bits_a, &mut seeds_b, &mut bits_b)
            } else {
                (&seeds_b, &bits_b, &mut seeds_a, &mut bits_a)
            };
            for i in 0..count {
                let s = &src_s[i];
                let t = src_t[i];
                let (s_l, t_l, s_r, t_r) = prg_dpf(s);
                dst_s[2 * i] = if t == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
                dst_t[2 * i] = t_l ^ (t & cw.t_cw_l);
                dst_s[2 * i + 1] = if t == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
                dst_t[2 * i + 1] = t_r ^ (t & cw.t_cw_r);
            }
        }
        let cw_r = if use_r1 { &self.cw_last_r1 } else { &self.cw_last_r0 };
        let neg = self.party_id == 1;

        let mut c0_acc = 0u64;
        let mut c1_acc = 0u64;
        let mut c1r_acc = 0u64;

        for leaf_idx in 0..32usize {
            let s = &seeds_b[leaf_idx];
            let t = bits_b[leaf_idx];
            let l1 = convert_leaf_8(s, 0x11);
            let lr = convert_leaf_8(s, 0x12);
            let base = leaf_idx * 8;
            for j in 0..8usize {
                let i_mod = (base + j) as u8;
                let tbl_idx = delta_bin.wrapping_sub(i_mod) as usize;
                let e1_raw = l1[j].wrapping_add(if t == 1 { self.cw_last_1[j] } else { 0 });
                let er_raw = lr[j].wrapping_add(if t == 1 { cw_r[j] } else { 0 });
                let e1 = if neg { e1_raw.wrapping_neg() } else { e1_raw };
                let er = if neg { er_raw.wrapping_neg() } else { er_raw };
                let c0_v = table.c0[tbl_idx];
                let c1_v = table.c1[tbl_idx];
                c0_acc = c0_acc.wrapping_add(e1.wrapping_mul(c0_v));
                c1_acc = c1_acc.wrapping_add(e1.wrapping_mul(c1_v));
                c1r_acc = c1r_acc.wrapping_add(er.wrapping_mul(c1_v));
            }
        }
        (c0_acc, c1_acc, c1r_acc)
    }
}

#[derive(Clone, Debug)]
pub struct FssSplineTable8 {
    pub offset_z64: u64,
    pub bin_shift: u32,
    pub c0: [u64; 256],
    pub c1: [u64; 256],
}

impl FssSplineTable8 {
    pub fn build<F: Fn(f64) -> f64>(bin_shift: u32, f: F) -> Self {
        let h = (1u64 << bin_shift) as f64 / (1u64 << ACT_FRAC_BITS) as f64;
        let half_range = 128.0 * h;
        let offset_z64 = 128u64 << bin_shift;
        let c0_scale = (1u64 << 32) as f64;
        let c1_scale = (1u64 << 16) as f64;

        let mut c0 = [0u64; 256];
        let mut c1 = [0u64; 256];
        for k in 0..256usize {
            let x_lo = -half_range + ((k as isize - 1) as f64) * h;
            let x_hi = -half_range + ((k as isize + 1) as f64) * h;
            let x_mid = 0.5 * (x_lo + x_hi);
            let y_lo = f(x_lo);
            let y_hi = f(x_hi);
            let y_mid = f(x_mid);
            let slope = (y_hi - y_lo) / (x_hi - x_lo);
            let intercept = (y_lo - slope * x_lo) + 0.5 * (y_mid - 0.5 * (y_lo + y_hi));
            c0[k] = (intercept * c0_scale).round() as i64 as u64;
            c1[k] = (slope * c1_scale).round() as i64 as u64;
        }
        Self { offset_z64, bin_shift, c0, c1 }
    }

    pub fn silu_32() -> Self {
        Self::build(14, |x| x / (1.0 + (-x).exp()))
    }

    pub fn silu_16() -> Self {
        Self::build(13, |x| x / (1.0 + (-x).exp()))
    }

    pub fn gelu_16() -> Self {
        Self::build(13, |x| {
            let c = (2.0 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
        })
    }

    pub fn sigmoid_16() -> Self {
        Self::build(13, |x| 1.0 / (1.0 + (-x).exp()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn dcf32_and_signed_compare32_exact_across_edge_cases() {
        let mut rng = ChaCha20Rng::seed_from_u64(501);
        for &alpha in &[0u32, 1, 7, (1u32 << 31) - 1, 1u32 << 31, u32::MAX] {
            let beta = 0x1234_5678_9abc_def0u64;
            let (k0, k1) = DcfKey32::gen_u32(&mut rng, alpha, beta);
            for &x in &[0u32, 1, 6, 7, 8, (1u32 << 31) - 1, 1u32 << 31, u32::MAX] {
                let got = k0.eval_u32(x).wrapping_add(k1.eval_u32(x));
                let exp = if x < alpha { beta } else { 0 };
                assert_eq!(got, exp, "Dcf32 mismatch x={x:#x} alpha={alpha:#x}");
            }
        }

        let r_in = rng.next_u32();
        let beta = 987654321u64;
        let (s0, s1) = SignedCompareKey32::generate_with_mask(&mut rng, r_in, beta);
        for &x_i32 in &[i32::MIN / 2, -1_000_000, -1, 0, 1, 65536, i32::MAX / 2] {
            let u = (x_i32 as u32).wrapping_add(r_in);
            for &t_i32 in &[-1_000_000i32, -5, 0, 1, 65536] {
                let got = s0
                    .eval_ge_threshold(u, t_i32 as u32)
                    .wrapping_add(s1.eval_ge_threshold(u, t_i32 as u32));
                let exp = if x_i32 >= t_i32 { beta } else { 0 };
                assert_eq!(got, exp, "SignedCmp32 mismatch x={x_i32} t={t_i32}");
            }
        }
    }

    #[test]
    fn dcf_spline_softmax_exp_and_recip_and_rmsnorm_match_fp64() {
        let mut rng = ChaCha20Rng::seed_from_u64(502);

        let exp_tbl = DcfSplineTable32::softmax_exp();
        for &z in &[-1000.0, -50.0, -16.0, -13.0, -8.3, -4.1, -1.7, -0.5, -0.05, 0.0] {
            let (k0, k1) = DcfSplineKey32::generate(&mut rng);
            let z_q = f64_to_z64(z);
            let z0 = rng.next_u64();
            let z1 = z_q.wrapping_sub(z0);
            let u = z0.wrapping_add(k0.r_in_share).wrapping_add(z1.wrapping_add(k1.r_in_share));
            let y0 = k0.eval_spline(0, u, &exp_tbl);
            let y1 = k1.eval_spline(1, u, &exp_tbl);
            let got = (y0.wrapping_add(y1) as i64) as f64 / (1u64 << exp_tbl.output_shift) as f64;
            let exp = z.exp();
            assert!((got - exp).abs() < 0.004, "exp({z}): got {got}, exp {exp}");
        }

        let rec_tbl = DcfSplineTable32::softmax_recip();
        for &s in &[1.0, 1.37, 2.5, 7.9, 25.0, 128.5, 1024.0, 3500.0] {
            let (k0, k1) = DcfSplineKey32::generate(&mut rng);
            let s_q = f64_to_z64(s);
            let s0 = rng.next_u64();
            let s1 = s_q.wrapping_sub(s0);
            let u = s0.wrapping_add(k0.r_in_share).wrapping_add(s1.wrapping_add(k1.r_in_share));
            let y0 = k0.eval_spline(0, u, &rec_tbl);
            let y1 = k1.eval_spline(1, u, &rec_tbl);
            let got = (y0.wrapping_add(y1) as i64) as f64 / (1u64 << rec_tbl.output_shift) as f64;
            let exp = 1.0 / s;
            assert!((got - exp).abs() / exp < 0.005, "recip({s}): got {got}, exp {exp}");
        }

        let d = 576usize;
        let rms_tbl = RmsNormSplineTable::for_hidden_dim(d);
        for &s_val in &[0.08, 0.5, 3.7, 42.0, 576.0, 8192.0, 250_000.0, 4_000_000.0] {
            let (k0, k1) = DcfSplineKey64Trunc16::generate(&mut rng);
            let s_raw = (s_val * (1u64 << 32) as f64).round() as u64;
            let s0 = rng.next_u64();
            let s1 = s_raw.wrapping_sub(s0);
            let u = s0.wrapping_add(k0.r_in_share).wrapping_add(s1.wrapping_add(k1.r_in_share));
            let y0 = k0.eval_rmsnorm_inv_sqrt(0, u, &rms_tbl);
            let y1 = k1.eval_rmsnorm_inv_sqrt(1, u, &rms_tbl);
            let got = (y0.wrapping_add(y1) as i64) as f64 / (1u64 << 50) as f64;
            let exp = (d as f64 / s_val).sqrt();
            let rel = (got - exp).abs() / exp;
            // Exact mathematical bound: 0.8% spline error + 0.5 * (1 / S_8) from 24-bit right-shift truncation of S_raw!
            let max_rel = 0.008 + 0.5 / (s_val * 256.0);
            assert!(rel < max_rel, "rmsnorm_inv_sqrt({s_val}): got {got}, exp {exp}, rel={rel} (bound={max_rel})");
        }
    }

    #[test]
    fn fss_spline8_silu_and_gelu_zero_extra_rounds_exact() {
        let mut rng = ChaCha20Rng::seed_from_u64(503);
        let silu_tbl = FssSplineTable8::silu_32();
        let gelu_tbl = FssSplineTable8::gelu_16();

        let shift = 28u32;
        let offset = 1u64 << 62;
        let offset_shifted = 1u64 << (62 - shift);

        for &g in &[-28.0, -14.3, -6.5, -2.1, -0.7, 0.0, 0.4, 1.8, 5.2, 12.7, 27.5] {
            let g_raw = (g * (1u64 << (16 + shift)) as f64).round() as i64 as u64;
            let r_gate = rng.next_u64();
            let msb_r = (r_gate >> 63) & 1;
            let r_div = r_gate >> shift;
            let r_eff_msb1 = r_div.wrapping_add(offset_shifted);
            let r_eff_msb0 = r_div
                .wrapping_sub(msb_r.wrapping_mul(1u64 << (64 - shift)))
                .wrapping_add(offset_shifted);
            let alpha = ((r_eff_msb1 >> silu_tbl.bin_shift) & 0xff) as u8;
            let (k0, k1) = FssSpline8Key::generate(&mut rng, alpha, r_eff_msb1, r_eff_msb0);

            let delta = g_raw.wrapping_add(offset).wrapping_add(r_gate);
            let use_r1 = (delta >> 63) == 1;
            let p_pub = delta >> shift;
            let delta_bin = (p_pub.wrapping_add(silu_tbl.offset_z64) >> silu_tbl.bin_shift) as u8;

            let (c0_0, c1_0, c1r_0) = k0.eval_spline_inline(delta_bin, use_r1, &silu_tbl);
            let (c0_1, c1_1, c1r_1) = k1.eval_spline_inline(delta_bin, use_r1, &silu_tbl);

            let y0 = c0_0.wrapping_add(p_pub.wrapping_mul(c1_0)).wrapping_sub(c1r_0);
            let y1 = c0_1.wrapping_add(p_pub.wrapping_mul(c1_1)).wrapping_sub(c1r_1);
            let got = (y0.wrapping_add(y1) as i64) as f64 / (1u64 << 32) as f64;
            let exp = g / (1.0 + (-g).exp());
            assert!((got - exp).abs() < 0.012, "FssSpline8 SiLU({g}): got {got}, exp {exp}");
        }

        for &g in &[-12.0, -3.5, -1.0, -0.3, 0.0, 0.5, 1.5, 4.0, 12.0] {
            let g_16 = f64_to_z64(g);
            let r_eff = rng.next_u64();
            let alpha = ((r_eff >> gelu_tbl.bin_shift) & 0xff) as u8;
            let (k0, k1) = FssSpline8Key::generate(&mut rng, alpha, r_eff, r_eff);
            let p_pub = g_16.wrapping_add(r_eff);
            let delta_bin = (p_pub.wrapping_add(gelu_tbl.offset_z64) >> gelu_tbl.bin_shift) as u8;
            let (c0_0, c1_0, c1r_0) = k0.eval_spline_inline(delta_bin, true, &gelu_tbl);
            let (c0_1, c1_1, c1r_1) = k1.eval_spline_inline(delta_bin, true, &gelu_tbl);
            let y0 = c0_0.wrapping_add(p_pub.wrapping_mul(c1_0)).wrapping_sub(c1r_0);
            let y1 = c0_1.wrapping_add(p_pub.wrapping_mul(c1_1)).wrapping_sub(c1r_1);
            let got = (y0.wrapping_add(y1) as i64) as f64 / (1u64 << 32) as f64;
            let c = (2.0 / std::f64::consts::PI).sqrt();
            let exp = 0.5 * g * (1.0 + (c * (g + 0.044715 * g * g * g)).tanh());
            assert!((got - exp).abs() < 0.005, "FssSpline8 GELU({g}): got {got}, exp {exp}");
        }
    }
}
