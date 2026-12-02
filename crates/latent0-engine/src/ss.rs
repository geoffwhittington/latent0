//! Experiment 5: client-aided ADDITIVE SECRET SHARING backend ("fast tier").
//!
//! The client splits every activation vector x into n shares
//! `x = s_1 + ... + s_n (mod p)`, p = 2^61 - 1, fixed-point encoded. Party i gets
//! only s_i (uniformly random on its own) and computes `W s_i (mod p)` with the PUBLIC
//! weight matrix W. The client reconstructs `W x`, does the non-linear parts itself
//! (exactly as in the client-aided CKKS protocol) and re-shares the next input.
//!
//! * Privacy: information-theoretic against any coalition of at most n-1 parties.
//!   All n parties together recover x — non-collusion is the trust assumption.
//! * Integrity (optional, `mac`): the client also shares `α·x` for a fresh secret
//!   α ∈ F_p per round and checks `W(αx) = α·W(x)`. A party that tampers with its
//!   output share passes only with probability 1/p ≈ 2^-61 (linear MAC; W is public).
//! * Speed: a party's product is exact integer arithmetic done as f64 GEMMs: the
//!   share is split into four 16-bit limbs, `|W_q| < 2^20`, cols <= 2^11 ⇒ every partial
//!   sum < 2^47 < 2^53 is exact in f64. 4 GEMMs + a modular recombination.

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor};
pub use latent0_field::{
    P, add, compact_decode, compact_decode_packed, compact_decode_packed_into, compact_encode,
    compact_high_bits, expand_seed, inv, lagrange_at, lagrange_at_zero, make_seeded_shamir,
    make_seeded_shares, make_shamir_shares, make_shares, mul, pack_fixed, reduce_i128, sub,
    to_signed, unpack_fixed,
};
#[allow(unused_imports)]
use std::sync::Arc;
use rand::{Rng, SeedableRng};
use std::io::{BufReader, BufWriter, Read, Write};
use std::process::{Command, Stdio};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub use latent0_kernel::{WBITS, set_wbits_for_cols, weight_frac, wbits};

/// Activation scale exponent so that |W_q x_q| < 2^59 for any W_q with |W_q| <= 2^WBITS.
pub fn act_frac(xs: &[Vec<f64>], cols: usize) -> i32 {
    act_frac_wb(xs, cols, wbits())
}

/// Activation scale for a matrix whose weights are bounded by 2^wb.
pub fn act_frac_wb(xs: &[Vec<f64>], cols: usize, wb: i32) -> i32 {
    let m = xs.iter().flatten().fold(0f64, |a, b| a.max(b.abs())).max(1e-9);
    59 - wb - (cols as f64).log2().ceil() as i32 - m.log2().ceil() as i32 - 1
}

#[inline]
fn act_frac_slice_wb(xs: &[f64], cols: usize, wb: i32) -> i32 {
    let m = xs.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-9);
    59 - wb - (cols as f64).log2().ceil() as i32 - m.log2().ceil() as i32 - 1
}

/// Activation precision cap: the client encodes activations with at most
/// `$LATENT0_SS_ACT_BITS` (default 20) bits relative to each token's largest |x| (per-token
/// power-of-two scaling eliminates BOS outlier scale pollution across batched tokens), on
/// single-input rounds. Fused rounds also use per-token scaling (`f1_t = f2_t - delta`),
/// keeping `LATENT0_SS_FUSED_ACT_BITS` (default 28, `wan` 16, `ultra` 14) accurate without
/// BOS outlier scale pollution. No impact on Shamir privacy or exact F_P Freivalds soundness.
/// 0 = no cap (fill 2^59 headroom).
pub fn act_bits() -> i32 {
    if let Ok(v) = std::env::var("LATENT0_SS_ACT_BITS") {
        if let Ok(n) = v.trim().parse::<i32>() {
            return n;
        }
    }
    match std::env::var("LATENT0_SS_COMPACT_PROFILE").ok().as_deref() {
        Some("wan") => 14,
        Some("ultra") => 11,
        _ => 20,
    }
}

pub fn fused_act_bits(activation_bits: i32) -> i32 {
    if activation_bits <= 0 {
        return 0;
    }
    if let Ok(v) = std::env::var("LATENT0_SS_FUSED_ACT_BITS") {
        if let Ok(n) = v.trim().parse::<i32>() {
            return n.max(activation_bits);
        }
    }
    let default_fused = match std::env::var("LATENT0_SS_COMPACT_PROFILE").ok().as_deref() {
        Some("wan") => 16,
        Some("ultra") => 14,
        _ => 28,
    };
    default_fused.max(activation_bits)
}

pub fn act_cap(xs: &[Vec<f64>]) -> i32 {
    act_cap_bits(xs, act_bits())
}

fn act_cap_bits(xs: &[Vec<f64>], b: i32) -> i32 {
    if b <= 0 {
        return i32::MAX / 4;
    }
    let m = xs.iter().flatten().fold(0f64, |a, b| a.max(b.abs())).max(1e-9);
    b - m.log2().ceil() as i32
}

#[inline]
fn act_cap_slice_bits(xs: &[f64], b: i32) -> i32 {
    if b <= 0 {
        return i32::MAX / 4;
    }
    let m = xs.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-9);
    b - m.log2().ceil() as i32
}

#[inline(always)]
fn pow2_f64(e: i32) -> f64 {
    if (-1022..=1023).contains(&e) {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        2f64.powi(e)
    }
}

/// Fast branchless fixed-point encode using a precomputed `scale = 2^frac` (zero `powi`, zero `i128` div).
/// Uses `round_ties_even()` which compiles to a single hardware `vroundsd`/`vroundpd` instruction
/// instead of a C `libm::round()` call (max diff vs half-away-from-zero is <= 1 ULP at scale 2^27 ≈ 7e-9).
#[inline(always)]
pub fn encode_scaled(x: f64, scale: f64) -> u64 {
    let v = (x * scale).round_ties_even() as i64;
    let u = v.unsigned_abs();
    let r = (u & P) + (u >> 61);
    let r = if r >= P { r - P } else { r };
    if v >= 0 {
        r
    } else if r == 0 {
        0
    } else {
        P - r
    }
}

pub fn encode(x: f64, frac: i32) -> u64 {
    encode_scaled(x, pow2_f64(frac))
}

pub use latent0_kernel::{LIMB_BITS, LIMBS, QMatrix};

/// Column-split a token-major batch [n][c1 + c2] into two batches.
pub(crate) fn split_cols(s: &[u64], n: usize, c1: usize, c2: usize) -> (Vec<u64>, Vec<u64>) {
    let (mut a, mut b) = (Vec::with_capacity(n * c1), Vec::with_capacity(n * c2));
    for t in 0..n {
        let row = &s[t * (c1 + c2)..(t + 1) * (c1 + c2)];
        a.extend_from_slice(&row[..c1]);
        b.extend_from_slice(&row[c1..]);
    }
    (a, b)
}

/// Token-major concatenation of per-token outputs [n][r1] ++ [n][r2].
pub(crate) fn cat_rows(a: &[u64], r1: usize, b: &[u64], r2: usize, n: usize) -> Vec<u64> {
    let mut o = Vec::with_capacity(n * (r1 + r2));
    for t in 0..n {
        o.extend_from_slice(&a[t * r1..(t + 1) * r1]);
        o.extend_from_slice(&b[t * r2..(t + 1) * r2]);
    }
    o
}

/// The linear map a party evaluates on its share for (layer, op). All maps are
/// linear in the share, so `Σ_i op(s_i) = op(x)` (mod p).
///  op 0..3: single matrices; layer == nl: LM head
///  op 4 (round A): [a | h]  -> [W_o a | (W_gu W_o) a + W_gu h]
///  op 5 (round B): [m | h'] -> [W_d m | (W_qkv' W_d) m + W_qkv' h']   (W_qkv' = next layer)
/// For fused ops the client encodes the two input blocks at scales that make both
/// cross products land on the same fixed-point scale, so the party simply adds them.
/// Bit 31 of `nvec` on the wire signals an inline `SparseSelection` descriptor immediately
/// after the share vectors (still inside `inrec`, so `input_checkpoint_digest` and the worker's
/// Ed25519 receipt cryptographically commit to the exact active expert row/column ranges).
const SPARSE_NVEC_FLAG: u32 = 1 << 31;

/// Reserved `FvSet` op-key base for per-expert Freivalds vectors `(layer, FV_EXPERT_OP_BASE + e)`.
/// Each entry stores `(Vec::new(), v_e)` where `v_e = r_{gate,e}^T W_{gate,e} + r_{up,e}^T W_{up,e} mod P`,
/// while `(layer, 2)` holds the full `(r_gu, v_dense)` with `v_dense = sum_e v_e (+ v_shared)`.
pub const FV_EXPERT_OP_BASE: usize = 1024;
/// Reserved `FvSet` op-key base for lazy per-expert `down_proj` Freivalds vectors
/// `(layer, FV_DOWN_EXPERT_OP_BASE + e)` (each of length `expert_inter`, or `shared_inter` for
/// `e == moe.experts`). Used when `LATENT0_LAZY_FV_MOE` skips upfront routed-expert streaming.
pub const FV_DOWN_EXPERT_OP_BASE: usize = 2048;

/// Sparse execution descriptor for one MoE round (`Op::Gu` row-filtered or `Op::Down` col-filtered).
#[derive(Clone, Debug)]
pub struct SparseRound {
    pub selection: crate::worker::SparseSelection,
    pub active_experts: Vec<usize>,
    /// Per-token active expert IDs when `selection` is `TokenRows` / `TokenCols` (empty for `Rows`/`Cols`).
    pub per_token_experts: Vec<Vec<usize>>,
    pub has_shared: bool,
}

/// Read opt-in sparse MoE configuration from the environment.
/// Strict privacy dense MoE (`DenseStrict`) is ALWAYS the default unless explicitly enabled.
pub fn moe_routing_from_env() -> latent0_client::MoeRoutingMode {
    let on = std::env::var("LATENT0_SPARSE_MOE")
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false);
    if !on {
        return latent0_client::MoeRoutingMode::DenseStrict;
    }
    let dense_prefix_layers = std::env::var("LATENT0_SPARSE_MOE_DENSE_PREFIX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers }
}

fn moe_gu_expert_groups(moe: latent0::model::Moe, gu_rows: usize) -> Vec<Vec<[usize; 2]>> {
    let w = gu_rows / 2;
    let ei = moe.expert_inter;
    let routed_end = moe.experts * ei;
    let has_shared = moe.shared > 0 && routed_end < w;
    let shared_end = (routed_end + moe.shared * ei).min(w);
    let mut groups = Vec::with_capacity(moe.experts + usize::from(has_shared));
    for e in 0..moe.experts {
        let g0 = e * ei;
        let g1 = (e + 1) * ei;
        groups.push(vec![[g0, g1], [w + g0, w + g1]]);
    }
    if has_shared {
        groups.push(vec![[routed_end, shared_end], [w + routed_end, w + shared_end]]);
    }
    groups
}

/// Expand a 32-byte ChaCha20 seed into `len` uniform `Z_{2^32}` ring elements (no rejection loop).
pub fn expand_seed_u32(seed: [u8; 32], len: usize) -> Vec<u32> {
    use rand_chacha::ChaCha20Rng;
    let mut g = ChaCha20Rng::from_seed(seed);
    let mut bytes = vec![0u8; len * 4];
    g.fill_bytes(&mut bytes);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn expand_seed_u64(seed: [u8; 32], len: usize) -> Vec<u64> {
    use rand_chacha::ChaCha20Rng;
    let mut g = ChaCha20Rng::from_seed(seed);
    let mut bytes = vec![0u8; len * 8];
    g.fill_bytes(&mut bytes);
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn split_cols_u32(s: &[u32], n: usize, c1: usize, c2: usize) -> (Vec<u32>, Vec<u32>) {
    let (mut a, mut b) = (Vec::with_capacity(n * c1), Vec::with_capacity(n * c2));
    for t in 0..n {
        let row = &s[t * (c1 + c2)..(t + 1) * (c1 + c2)];
        a.extend_from_slice(&row[..c1]);
        b.extend_from_slice(&row[c1..]);
    }
    (a, b)
}

fn cat_rows_u32(a: &[u32], r1: usize, b: &[u32], r2: usize, n: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n * (r1 + r2));
    for t in 0..n {
        out.extend_from_slice(&a[t * r1..(t + 1) * r1]);
        out.extend_from_slice(&b[t * r2..(t + 1) * r2]);
    }
    out
}

/// Classic (in-memory `mats`) Z_{2^32} ring linear map for (layer, op).
pub fn apply_op_ring32_mats(mats: &[Vec<QMatrix>], nl: usize, layer: usize, op: usize, s: &[u32], n: usize) -> Result<Vec<u32>> {
    if layer == nl {
        let q = mats.get(nl).and_then(|m| m.first()).context("LM head not held by this worker's piece")?;
        ensure!(s.len() == n * q.cols, "ring32 share size");
        return latent0_kernel::apply_matrix_ring32(q, s, n);
    }
    let m = mats.get(layer).filter(|m| m.len() >= 4).context("layer not held by this worker's piece")?;
    match op {
        0..=3 => {
            let q = &m[op];
            ensure!(s.len() == n * q.cols, "ring32 share size");
            latent0_kernel::apply_matrix_ring32(q, s, n)
        }
        4 => {
            let (wo, wgu, pgo) = (&m[1], &m[2], &m[4]);
            ensure!(s.len() == n * (wo.cols + wgu.cols), "ring32 fused share size");
            let (a, h) = split_cols_u32(s, n, wo.cols, wgu.cols);
            let o = latent0_kernel::apply_matrix_ring32(wo, &a, n)?;
            let x = latent0_kernel::apply_matrix_ring32(pgo, &a, n)?;
            let y = latent0_kernel::apply_matrix_ring32(wgu, &h, n)?;
            let gu: Vec<u32> = x.iter().zip(&y).map(|(a, b)| a.wrapping_add(*b)).collect();
            Ok(cat_rows_u32(&o, wo.rows, &gu, wgu.rows, n))
        }
        5 => {
            let (wd, pqd) = (&m[3], &m[5]);
            let wq = &mats.get(layer + 1).filter(|m| !m.is_empty()).context("next layer not held")?[0];
            ensure!(s.len() == n * (wd.cols + wq.cols), "ring32 fused share size");
            let (x1, x2) = split_cols_u32(s, n, wd.cols, wq.cols);
            let d = latent0_kernel::apply_matrix_ring32(wd, &x1, n)?;
            let p = latent0_kernel::apply_matrix_ring32(pqd, &x1, n)?;
            let q = latent0_kernel::apply_matrix_ring32(wq, &x2, n)?;
            let qkv: Vec<u32> = p.iter().zip(&q).map(|(a, b)| a.wrapping_add(*b)).collect();
            Ok(cat_rows_u32(&d, wd.rows, &qkv, wq.rows, n))
        }
        _ => bail!("bad op {op}"),
    }
}

pub fn apply_op(mats: &[Vec<QMatrix>], nl: usize, layer: usize, op: usize, s: &[u64], n: usize) -> Result<Vec<u64>> {
    apply_op_sparse(mats, nl, layer, op, s, n, None)
}

pub fn apply_op_sparse(
    mats: &[Vec<QMatrix>],
    nl: usize,
    layer: usize,
    op: usize,
    s: &[u64],
    n: usize,
    sparse: Option<&crate::worker::SparseSelection>,
) -> Result<Vec<u64>> {
    if layer == nl {
        ensure!(sparse.is_none(), "sparse selection not valid for lm_head");
        let q = mats.get(nl).and_then(|m| m.first()).context("LM head not held by this worker's piece")?;
        ensure!(s.len() == n * q.cols, "share size");
        return q.apply(s, n);
    }
    let m = mats.get(layer).filter(|m| m.len() >= 4).context("layer not held by this worker's piece")?;
    match op {
        0..=3 => {
            let q = &m[op];
            if let Some(sel) = sparse {
                let active_dim = sel.validate(if sel.is_rows() { q.rows } else { q.cols })?;
                let expected_in_cols = if sel.is_rows() { q.cols } else { active_dim };
                ensure!(s.len() == n * expected_in_cols, "sparse share size");
                let regs = [(q, [0, q.rows], [0, q.cols])];
                return match sel {
                    crate::worker::SparseSelection::Rows(ranges) => {
                        latent0_kernel::apply_regions_rows(&regs, q.rows, q.cols, ranges, s, n)
                    }
                    crate::worker::SparseSelection::Cols(ranges) => {
                        latent0_kernel::apply_regions_cols(&regs, q.rows, q.cols, ranges, s, n)
                    }
                    crate::worker::SparseSelection::TokenRows(token_ranges) => {
                        latent0_kernel::apply_regions_token_rows(&regs, q.rows, q.cols, token_ranges, s, n)
                    }
                    crate::worker::SparseSelection::TokenCols(token_ranges) => {
                        latent0_kernel::apply_regions_token_cols(&regs, q.rows, q.cols, token_ranges, s, n)
                    }
                };
            }
            ensure!(s.len() == n * q.cols, "share size");
            q.apply(s, n)
        }
        4 => {
            let (wo, wgu, pgo) = (&m[1], &m[2], &m[4]);
            ensure!(s.len() == n * (wo.cols + wgu.cols), "share size");
            let (a, h) = split_cols(s, n, wo.cols, wgu.cols);
            let mut r = latent0_kernel::apply_many(&[(wo, &a), (pgo, &a), (wgu, &h)], n)?.into_iter();
            let (o, x, y) = (r.next().unwrap(), r.next().unwrap(), r.next().unwrap());
            let gu: Vec<u64> = x.iter().zip(&y).map(|(a, b)| add(*a, *b)).collect();
            Ok(cat_rows(&o, wo.rows, &gu, wgu.rows, n))
        }
        5 => {
            ensure!(layer + 1 < nl, "round B is not defined for the last layer");
            let (wd, pqd) = (&m[3], &m[5]);
            ensure!(m.len() > 5, "fused round B needs the product matrix");
            let wq = mats.get(layer + 1).and_then(|m| m.first()).context("next layer's qkv not held")?;
            ensure!(s.len() == n * (wd.cols + wq.cols), "share size");
            let (mm, h) = split_cols(s, n, wd.cols, wq.cols);
            let mut r = latent0_kernel::apply_many(&[(wd, &mm), (pqd, &mm), (wq, &h)], n)?.into_iter();
            let (d, x, y) = (r.next().unwrap(), r.next().unwrap(), r.next().unwrap());
            let q: Vec<u64> = x.iter().zip(&y).map(|(a, b)| add(*a, *b)).collect();
            Ok(cat_rows(&d, wd.rows, &q, wq.rows, n))
        }
        _ => bail!("bad op {op}"),
    }
}

/// Field element of a (signed) quantised weight.
#[cfg(test)]
#[inline]
fn wf(w: i64) -> u64 {
    if w >= 0 { w as u64 } else { P - (-w) as u64 }
}

/// rᵀ Q for a quantised matrix (mod p): length `cols`.
///
/// Row-major with delayed reduction: |w| < 2^31 and r < 2^61, so each product is below
/// 2^92 in magnitude and an i128 accumulator absorbs 2^35 rows before it could overflow.
/// Exactly equal to the per-element modular sum.
fn rt_q(q: &QMatrix, r: &[u64]) -> Vec<u64> {
    rt_q_batch(q, std::slice::from_ref(&r.to_vec()))
        .pop()
        .unwrap_or_default()
}

/// Multi-set `r_kᵀ · W mod P`: reads each column block of `q` from DRAM ONCE and accumulates
/// all `N` independent Freivalds sets simultaneously in a flat L1-cache-resident buffer,
/// parallelized across CPU cores with `rayon`. Adaptive column block sizing (`2048 / N`,
/// clamped to `32..=256`) keeps the accumulator working set `<= 32 KiB` per core even at
/// `N = 16..=32` sets. Bit-for-bit identical to calling `rt_q` per set while cutting DRAM
/// reads by `N×`.
fn rt_q_batch(q: &QMatrix, rs: &[Vec<u64>]) -> Vec<Vec<u64>> {
    use rayon::prelude::*;
    let nsets = rs.len();
    if nsets == 0 {
        return Vec::new();
    }
    for r in rs {
        assert_eq!(r.len(), q.rows);
    }
    if q.is_q4() {
        let refs: Vec<&[u64]> = rs.iter().map(|r| r.as_slice()).collect();
        return q.rt_mul_batch(&refs);
    }
    // Keep `nsets * block * 16B <= 32 KiB` (fits L1d cache per core for N=1..=32+)
    let block: usize = (2048 / nsets).clamp(32, 256);
    let starts: Vec<usize> = (0..q.cols).step_by(block).collect();
    let blocks: Vec<Vec<Vec<u64>>> = starts
        .into_par_iter()
        .map(|c0| {
            let c1 = (c0 + block).min(q.cols);
            let len = c1 - c0;
            let mut accs = vec![0i128; nsets * len];
            if q.row_frac.is_some() {
                for i in 0..q.rows {
                    let row = &q.w16[i * q.cols + c0..i * q.cols + c1];
                    for s in 0..nsets {
                        let ri = rs[s][i] as i64 as i128;
                        let dst = &mut accs[s * len..(s + 1) * len];
                        for (a, &w) in dst.iter_mut().zip(row) {
                            *a += ri * (w as i128);
                        }
                    }
                }
            } else {
                for i in 0..q.rows {
                    let row = &q.w[i * q.cols + c0..i * q.cols + c1];
                    for s in 0..nsets {
                        let ri = rs[s][i] as i64 as i128;
                        let dst = &mut accs[s * len..(s + 1) * len];
                        for (a, &w) in dst.iter_mut().zip(row) {
                            *a += ri * (w as i128);
                        }
                    }
                }
            }
            (0..nsets)
                .map(|s| {
                    accs[s * len..(s + 1) * len]
                        .iter()
                        .map(|&a| crate::ss::reduce_i128(a))
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut out = vec![Vec::with_capacity(q.cols); nsets];
    for blk in blocks {
        for (dst, src) in out.iter_mut().zip(blk) {
            dst.extend_from_slice(&src);
        }
    }
    out
}

#[cfg(test)]
fn rt_q_reference(q: &QMatrix, r: &[u64]) -> Vec<u64> {
    (0..q.cols)
        .map(|c| r.iter().enumerate().fold(0u64, |acc, (i, ri)| add(acc, mul(*ri, wf(q.get(i, c))))))
        .collect()
}

fn rand_vec<R: Rng>(rng: &mut R, n: usize) -> Vec<u64> {
    (0..n).map(|_| (rng.next_u64() >> 3) % P).collect()
}

/// Freivalds verification vectors for one public map: secret random r (output side)
/// and v = rᵀ·M (input side), so that for y = M x: rᵀ y = v·x (mod p).
pub fn freivalds_for<R: Rng>(rng: &mut R, mats: &[Vec<QMatrix>], nl: usize, layer: usize, op: usize) -> (Vec<u64>, Vec<u64>) {
    let mut rand = |n: usize| -> Vec<u64> { (0..n).map(|_| (rng.next_u64() >> 3) % P).collect() };
    if layer == nl {
        let q = &mats[nl][0];
        let r = rand(q.rows);
        let v = rt_q(q, &r);
        return (r, v);
    }
    let m = &mats[layer];
    match op {
        0..=3 => {
            let r = rand(m[op].rows);
            let v = rt_q(&m[op], &r);
            (r, v)
        }
        4 => {
            // [a | h] -> [W_o a | P a + W_gu h]
            let (wo, wgu, pgo) = (&m[1], &m[2], &m[4]);
            let (r1, r2) = (rand(wo.rows), rand(wgu.rows));
            let va: Vec<u64> = rt_q(wo, &r1).iter().zip(rt_q(pgo, &r2)).map(|(a, b)| add(*a, b)).collect();
            let vh = rt_q(wgu, &r2);
            (r1.into_iter().chain(r2).collect(), va.into_iter().chain(vh).collect())
        }
        5 => {
            let (wd, pqd) = (&m[3], &m[5]);
            let wq = &mats[layer + 1][0];
            let (r1, r2) = (rand(wd.rows), rand(wq.rows));
            let vm: Vec<u64> = rt_q(wd, &r1).iter().zip(rt_q(pqd, &r2)).map(|(a, b)| add(*a, b)).collect();
            let vh = rt_q(wq, &r2);
            (r1.into_iter().chain(r2).collect(), vm.into_iter().chain(vh).collect())
        }
        _ => unreachable!(),
    }
}

/// v = rᵀ·M for a GIVEN r (same layouts as [`freivalds_for`]); used to check one row slice
/// of a reply with r masked to that slice.
pub fn fv_given_r(mats: &[Vec<QMatrix>], nl: usize, layer: usize, op: usize, r: &[u64]) -> Vec<u64> {
    if layer == nl {
        return rt_q(&mats[nl][0], r);
    }
    let m = &mats[layer];
    match op {
        0..=3 => rt_q(&m[op], r),
        4 => {
            let (wo, wgu, pgo) = (&m[1], &m[2], &m[4]);
            let (r1, r2) = r.split_at(wo.rows);
            let va: Vec<u64> = rt_q(wo, r1).iter().zip(rt_q(pgo, r2)).map(|(a, b)| add(*a, b)).collect();
            va.into_iter().chain(rt_q(wgu, r2)).collect()
        }
        5 => {
            let (wd, pqd) = (&m[3], &m[5]);
            let wq = &mats[layer + 1][0];
            let (r1, r2) = r.split_at(wd.rows);
            let vm: Vec<u64> = rt_q(wd, r1).iter().zip(rt_q(pqd, r2)).map(|(a, b)| add(*a, b)).collect();
            vm.into_iter().chain(rt_q(wq, r2)).collect()
        }
        _ => unreachable!(),
    }
}

#[inline(always)]
fn reduce_u128_p(v: u128) -> u64 {
    let lo = (v as u64) & P;
    let mid = ((v >> 61) as u64) & P;
    let hi = (v >> 122) as u64;
    let mut s = lo + mid + hi;
    s = (s & P) + (s >> 61);
    if s >= P {
        s -= P;
    }
    s
}

/// Exact inner product `Σ a[i]·b[i] mod P` (P = 2^61 - 1): 4-way unrolled `u128` accumulation
/// reduces modulo P once every 64 elements (max 16 products per lane < 2^126 < u128::MAX).
fn dot(a: &[u64], b: &[u64]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    let mut acc = 0u64;
    let mut i = 0usize;
    while i + 64 <= n {
        let (mut s0, mut s1, mut s2, mut s3) = (0u128, 0u128, 0u128, 0u128);
        let end = i + 64;
        while i < end {
            s0 += (a[i] as u128) * (b[i] as u128);
            s1 += (a[i + 1] as u128) * (b[i + 1] as u128);
            s2 += (a[i + 2] as u128) * (b[i + 2] as u128);
            s3 += (a[i + 3] as u128) * (b[i + 3] as u128);
            i += 4;
        }
        let sum = add(add(reduce_u128_p(s0), reduce_u128_p(s1)), add(reduce_u128_p(s2), reduce_u128_p(s3)));
        acc = add(acc, sum);
    }
    let mut tail = 0u128;
    while i < n {
        tail += (a[i] as u128) * (b[i] as u128);
        i += 1;
    }
    add(acc, reduce_u128_p(tail))
}

/// For fused ops: (first-block weight frac, cross-term frac, second-block frac).
pub fn fused_fracs(fr: &[Vec<i32>], layer: usize, op: usize) -> (i32, i32, i32) {
    match op {
        4 => (fr[layer][1], fr[layer][4], fr[layer][2]),
        5 => (fr[layer][3], fr[layer][5], fr[layer + 1][0]),
        _ => unreachable!(),
    }
}

// ------------------------------------------------------------------ party process

pub(crate) fn w_u32<W: Write>(w: &mut W, v: u32) -> Result<()> {
    Ok(w.write_all(&v.to_le_bytes())?)
}
fn r_u32<R: Read + ?Sized>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn w_vec<W: Write>(w: &mut W, v: &[u64]) -> Result<()> {
    w_u32(w, v.len() as u32)?;
    let mut b = Vec::with_capacity(v.len() * 8);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    Ok(w.write_all(&b)?)
}
fn r_vec<R: Read>(r: &mut R, max: usize) -> Result<Vec<u64>> {
    let n = r_u32(r)? as usize;
    ensure!(n <= max, "vector too large");
    let mut b = vec![0u8; n * 8];
    r.read_exact(&mut b)?;
    Ok(b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
}

// ------------------------------------------------------------------ compact wire encodings

/// Field elements (< 2^61) packed to 61 bits each: lossless, 4.7% smaller than u64.
fn w_vec61<W: Write>(w: &mut W, v: &[u64]) -> Result<()> {
    w_u32(w, v.len() as u32)?;
    Ok(w.write_all(&pack_fixed(v, 61))?)
}
fn r_vec61<R: Read + ?Sized>(r: &mut R, max: usize) -> Result<Vec<u64>> {
    let n = r_u32(r)? as usize;
    ensure!(n <= max, "vector too large");
    let mut b = vec![0u8; (n * 61).div_ceil(8)];
    r.read_exact(&mut b)?;
    let v = unpack_fixed(&b, 61, n)?;
    ensure!(v.iter().all(|x| *x < P), "malformed field element");
    Ok(v)
}

/// Reply modes a request can ask for (client -> party).
pub const REPLY_FULL64: u8 = 0;
/// λ-weighted compact reply: the party sends the low `k` and high `c` bits of λ·y_i.
pub const REPLY_COMPACT: u8 = 1;
/// compute and keep the result, reply only if FETCHed (hot spare)
pub const REPLY_HOLD: u8 = 2;
pub const REPLY_FULL61: u8 = 4;
/// Control word: "send me your last result in full" (escalation / cheater identification).
pub const FETCH_CMD: u32 = u32::MAX - 2;

/// One worker -> client message: `u8 tag | u32 len | body`.
pub const TAG_COMPUTE: u8 = 0;
pub const TAG_LOADED: u8 = 1;
pub fn send_frame<W: Write>(w: &mut W, tag: u8, body: &[u8]) -> Result<()> {
    w.write_all(&[tag])?;
    w_u32(w, body.len() as u32)?;
    w.write_all(body)?;
    Ok(w.flush()?)
}

pub(crate) fn read_frame<R: Read>(r: &mut R) -> Result<(u8, Vec<u8>)> {
    let mut tb = [0u8; 1];
    r.read_exact(&mut tb)?;
    let len = r_u32(r)? as usize;
    ensure!(len <= (1 << 28), "frame too large ({len} bytes)");
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok((tb[0], body))
}

fn r_vec61_buf<R: Read>(r: &mut R, max: usize, scratch: &mut Vec<u8>) -> Result<Vec<u64>> {
    let n = r_u32(r)? as usize;
    ensure!(n <= max, "vector too large");
    let nb = (n * 61).div_ceil(8);
    scratch.resize(nb, 0);
    r.read_exact(&mut scratch[..nb])?;
    let v = unpack_fixed(&scratch[..nb], 61, n)?;
    ensure!(v.iter().all(|x| *x < P), "malformed field element");
    Ok(v)
}

/// A reply vector as received.
#[derive(Clone, Debug)]
pub enum OutVec {
    Full(Vec<u64>),
    /// raw (k + c)-bit values
    Compact { k: u32, c: u32, vals: Vec<u64> },
    /// Zero-copy packed compact reply: `buf[off..off + nbytes]` holds `len` packed `(k + c)`-bit values.
    CompactPacked {
        k: u32,
        c: u32,
        len: usize,
        buf: Vec<u8>,
        off: usize,
        nbytes: usize,
    },
    /// Exact Z_{2^32} ring reply (4 B/elem raw little-endian u32).
    Ring32(Vec<u32>),
}

pub struct Reply {
    pub secs: f64,
    pub outs: Vec<OutVec>,
    pub receipt: Vec<u8>,
    /// BLAKE3 digest of the output section as received (what a receipt must name)
    pub out_digest: String,
    /// unsigned worker telemetry: [sign_ns, resident loads, evictions, resident bytes]
    pub tail: Vec<u64>,
}

/// Parse a TAG_COMPUTE body: secs | nout | outputs | receipt | telemetry.
/// Zero-copy slice parsing when borrowing `&[u8]`.
pub fn parse_compute(body: &[u8]) -> Result<Reply> {
    parse_compute_inner(body, None)
}

/// Zero-copy owned parser: for single compact replies (`k == 1`, encoding 3), moves `body` directly
/// into `OutVec::CompactPacked` with zero intermediate `Vec<u64>` allocations or copies.
pub fn parse_compute_owned(body: Vec<u8>) -> Result<Reply> {
    if body.len() >= 13 {
        let k = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
        if k == 1 && body[12] == 3 {
            // Fast path: 1 compact output, keep `body` directly!
            let secs = f64::from_bits(u64::from_le_bytes(body[0..8].try_into().unwrap()));
            let out_start = 12usize;
            ensure!(body.len() >= 19, "truncated compact reply header");
            let len = u32::from_le_bytes(body[13..17].try_into().unwrap()) as usize;
            ensure!(len <= 1 << 26, "vector too large");
            let (kk, c) = (body[17] as u32, body[18] as u32);
            ensure!(kk >= 2 && c >= 2 && kk + c <= 64, "bad compact header");
            let data_off = 19usize;
            let nbytes = (len * (kk + c) as usize).div_ceil(8);
            let out_end = data_off.checked_add(nbytes).context("compact length overflow")?;
            ensure!(out_end + 4 <= body.len(), "truncated compact reply body");
            let rl = u32::from_le_bytes(body[out_end..out_end + 4].try_into().unwrap()) as usize;
            ensure!(rl <= 1 << 20 && out_end + 4 + rl <= body.len(), "bad receipt length");
            let receipt = body[out_end + 4..out_end + 4 + rl].to_vec();
            let out_digest = if rl > 0 {
                crate::registry::round_digest_str(&body[out_start..out_end])
            } else {
                String::new()
            };
            let mut pos = out_end + 4 + rl;
            let mut tail = Vec::new();
            while pos + 8 <= body.len() {
                tail.push(u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap()));
                pos += 8;
            }
            return Ok(Reply {
                secs,
                outs: vec![OutVec::CompactPacked {
                    k: kk,
                    c,
                    len,
                    buf: body,
                    off: data_off,
                    nbytes,
                }],
                receipt,
                out_digest,
                tail,
            });
        }
    }
    parse_compute_inner(&body, None)
}

/// Fast bit-packing for exact `Z_{2^B}` ring shares (`B in 16..=32`).
/// Byte-aligned `B = 24` (3 B/elem, -25% bytes) and `B = 32` (4 B/elem) use direct slice copies;
/// arbitrary `B` uses tight little-endian bit packing.
pub fn pack_ring_bits(vals: &[u32], bits: u8) -> Vec<u8> {
    let b = bits.clamp(16, 32) as usize;
    if b == 32 {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return out;
    }
    if b == 24 {
        let mut out = Vec::with_capacity(vals.len() * 3);
        for &v in vals {
            let le = v.to_le_bytes();
            out.extend_from_slice(&le[..3]);
        }
        return out;
    }
    let mask = (1u32 << b) - 1;
    let total_bytes = (vals.len() * b).div_ceil(8);
    let mut out = Vec::with_capacity(total_bytes + 8);
    let mut acc: u64 = 0;
    let mut nbits: usize = 0;
    for &v in vals {
        acc |= ((v & mask) as u64) << nbits;
        nbits += b;
        while nbits >= 8 {
            out.push((acc & 0xFF) as u8);
            acc >>= 8;
            nbits -= 8;
        }
    }
    if nbits > 0 {
        out.push((acc & 0xFF) as u8);
    }
    out
}

pub fn unpack_ring_bits(bytes: &[u8], bits: u8, len: usize) -> Result<Vec<u32>> {
    let b = bits.clamp(16, 32) as usize;
    let expected = (len * b).div_ceil(8);
    ensure!(
        bytes.len() == expected,
        "ring bit-packed length mismatch: got {}, expected {expected}",
        bytes.len()
    );
    if b == 32 {
        return Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect());
    }
    if b == 24 {
        let mut out = Vec::with_capacity(len);
        for c in bytes.chunks_exact(3) {
            out.push(u32::from_le_bytes([c[0], c[1], c[2], 0]));
        }
        return Ok(out);
    }
    let mask = (1u64 << b) - 1;
    let mut out = Vec::with_capacity(len);
    let mut acc: u64 = 0;
    let mut nbits: usize = 0;
    let mut idx = 0usize;
    for _ in 0..len {
        while nbits < b {
            acc |= (bytes[idx] as u64) << nbits;
            idx += 1;
            nbits += 8;
        }
        out.push((acc & mask) as u32);
        acc >>= b;
        nbits -= b;
    }
    Ok(out)
}

#[inline(always)]
pub fn sign_extend_ring(v: u32, bits: u8) -> i32 {
    if bits >= 32 {
        v as i32
    } else {
        let shift = 32 - bits;
        ((v << shift) as i32) >> shift
    }
}

/// Configured wire bit-width for `ring32` (`LATENT0_RING_BITS`, default 32 bits for exact
/// `W_16` precision; experimentally verified on SmolLM2-135M that `< 32` bits on 16-bit weights
/// degrades logits because `W_16` + `sqrt(cols)` + fused delta consumes ~25.5 bits).
pub fn ring_wire_bits_from_env() -> u8 {
    std::env::var("LATENT0_RING_BITS")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(32)
        .clamp(16, 32)
}

fn parse_compute_inner(body: &[u8], _unused: Option<()>) -> Result<Reply> {
    let mut r = std::io::Cursor::new(body);
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let secs = f64::from_bits(u64::from_le_bytes(b8));
    let k = r_u32(&mut r)? as usize;
    ensure!(k <= 2, "bad response");
    let out_start = r.position() as usize;
    let mut outs = Vec::with_capacity(k);
    for _ in 0..k {
        let mut e = [0u8; 1];
        r.read_exact(&mut e)?;
        outs.push(match e[0] {
            0 => {
                let len = r_u32(&mut r)? as usize;
                ensure!(len <= 1 << 26, "vector too large");
                let pos = r.position() as usize;
                let nb = len * 8;
                ensure!(pos + nb <= body.len(), "truncated full64 reply");
                let slice = &body[pos..pos + nb];
                r.set_position((pos + nb) as u64);
                OutVec::Full(slice.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
            }
            2 => {
                let len = r_u32(&mut r)? as usize;
                ensure!(len <= 1 << 26, "vector too large");
                let pos = r.position() as usize;
                let nb = (len * 61).div_ceil(8);
                ensure!(pos + nb <= body.len(), "truncated full61 reply");
                let v = unpack_fixed(&body[pos..pos + nb], 61, len)?;
                ensure!(v.iter().all(|x| *x < P), "malformed field element");
                r.set_position((pos + nb) as u64);
                OutVec::Full(v)
            }
            3 => {
                let len = r_u32(&mut r)? as usize;
                ensure!(len <= 1 << 26, "vector too large");
                let mut kc = [0u8; 2];
                r.read_exact(&mut kc)?;
                let (kk, c) = (kc[0] as u32, kc[1] as u32);
                ensure!(kk >= 2 && c >= 2 && kk + c <= 64, "bad compact header");
                let pos = r.position() as usize;
                let nb = (len * (kk + c) as usize).div_ceil(8);
                ensure!(pos + nb <= body.len(), "truncated compact reply");
                let vals = unpack_fixed(&body[pos..pos + nb], kk + c, len)?;
                r.set_position((pos + nb) as u64);
                OutVec::Compact { k: kk, c, vals }
            }
            4 => {
                let len = r_u32(&mut r)? as usize;
                ensure!(len <= 1 << 26, "vector too large");
                let pos = r.position() as usize;
                let nb = len * 4;
                ensure!(pos + nb <= body.len(), "truncated ring32 reply");
                let vals: Vec<u32> = body[pos..pos + nb]
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                r.set_position((pos + nb) as u64);
                OutVec::Ring32(vals)
            }
            5 => {
                let mut bb = [0u8; 1];
                r.read_exact(&mut bb)?;
                let bits = bb[0];
                ensure!((16..=32).contains(&bits), "bad ring bit-width {bits}");
                let len = r_u32(&mut r)? as usize;
                ensure!(len <= 1 << 26, "vector too large");
                let pos = r.position() as usize;
                let nb = (len * bits as usize).div_ceil(8);
                ensure!(pos + nb <= body.len(), "truncated ring-packed reply");
                let vals = unpack_ring_bits(&body[pos..pos + nb], bits, len)?;
                r.set_position((pos + nb) as u64);
                OutVec::Ring32(vals)
            }
            _ => bail!("bad output encoding"),
        });
    }
    let out_end = r.position() as usize;
    let rl = r_u32(&mut r)? as usize;
    ensure!(rl <= 1 << 20, "receipt too large");
    let pos = r.position() as usize;
    ensure!(pos + rl <= body.len(), "truncated receipt");
    let receipt = body[pos..pos + rl].to_vec();
    r.set_position((pos + rl) as u64);
    let out_digest = if rl > 0 { crate::registry::round_digest_str(&body[out_start..out_end]) } else { String::new() };
    let mut tail = Vec::new();
    while (r.position() as usize) + 8 <= body.len() {
        r.read_exact(&mut b8)?;
        tail.push(u64::from_le_bytes(b8));
    }
    Ok(Reply { secs, outs, receipt, out_digest, tail })
}

pub const TAG_HELLO: u8 = 2;
pub const TAG_READY: u8 = 3;
pub const TAG_ERROR: u8 = 4;
pub const TAG_FV_PREPROCESS: u8 = 5;
pub const TAG_FV_PREPROCESS_MOE: u8 = 7;
pub const TAG_EMBED_PIR: u8 = 8;
pub const TAG_TEE_ATTEST: u8 = 10;
pub const TAG_TEE_TOKEN: u8 = 11;
pub const TAG_TEE_DONE: u8 = 12;
pub const TAG_TEE_SHARD_OUT: u8 = 13;
/// Control words (verified mode): HELLO (identity + capabilities), JOB (signed manifest + piece),
/// PREPROCESS_FV / PREPROCESS_FV_MOE (signed distributed Shamir Freivalds preprocessing over
/// resident worker shards), EMBED_PIR (cryptographically private batched DPF-PIR embedding lookup),
/// RING32_CMD (Z_{2^32} 2-party additive ring matmul), TEE_ATTEST_CMD / TEE_INFER_CMD / TEE_SHARD_CMD.
pub const HELLO_CMD: u32 = u32::MAX - 3;
pub const JOB_CMD: u32 = u32::MAX - 4;
pub const PREPROCESS_FV_CMD: u32 = u32::MAX - 5;
pub const PREPROCESS_FV_MOE_CMD: u32 = u32::MAX - 7;
pub const EMBED_PIR_CMD: u32 = u32::MAX - 8;
pub const RING32_CMD: u32 = u32::MAX - 9;
pub const TEE_ATTEST_CMD: u32 = u32::MAX - 10;
pub const TEE_INFER_CMD: u32 = u32::MAX - 11;
pub const TEE_SHARD_CMD: u32 = u32::MAX - 12;
pub const RING64_CHAIN_CMD: u32 = u32::MAX - 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    /// Product default: use signed distributed Freivalds (`n >= t + 2` independent operators,
    /// `0 B` client weight download) whenever security preconditions hold; fail explicitly if
    /// lightweight client artifacts are used on an incompatible quorum (never silently downgrade).
    Auto,
    /// Strictly require signed distributed Freivalds (`0 B` client weight download); fail closed
    /// with an explicit error if `n < t + 2`, operators collide, `slices > 1`, or `verifier-meta` is absent.
    Distributed,
    /// Centralized unconditional Freivalds (client streams signed shards from registry/CDN).
    Centralized,
}

pub fn verify_mode_from_env() -> VerifyMode {
    if let Ok(v) = std::env::var("LATENT0_VERIFY_MODE") {
        match v.trim().to_ascii_lowercase().as_str() {
            "centralized" | "strict" | "stream" | "unconditional" => return VerifyMode::Centralized,
            "distributed" | "dist" | "dist_fv" | "lightweight" => return VerifyMode::Distributed,
            "auto" | "" => return VerifyMode::Auto,
            _ => {}
        }
    }
    match std::env::var("LATENT0_DIST_FV").ok().as_deref() {
        Some("0" | "false" | "off" | "no") => VerifyMode::Centralized,
        Some("1" | "true" | "on" | "yes") => VerifyMode::Distributed,
        _ => VerifyMode::Auto,
    }
}

/// Whether distributed Shamir Freivalds preprocessing is enabled (true in `Auto` and `Distributed`).
pub fn dist_fv_enabled() -> bool {
    !matches!(verify_mode_from_env(), VerifyMode::Centralized)
}

/// Remote LM head is the product default (`false`). Local client-side LM head is an explicit
/// opt-in (`LATENT0_CLIENT_LM_HEAD=1` or `--local-lm-head`).
pub fn local_lm_head_enabled() -> bool {
    matches!(
        std::env::var("LATENT0_CLIENT_LM_HEAD").ok().as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

/// Streaming BLAKE3 hasher over every byte read through it (the party's view of a request,
/// for receipts) with zero heap buffer allocation or copying.
struct HashRecorder<'a, R: Read> {
    inner: &'a mut R,
    hasher: &'a mut blake3::Hasher,
}
impl<R: Read> Read for HashRecorder<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let k = self.inner.read(buf)?;
        self.hasher.update(&buf[..k]);
        Ok(k)
    }
}

fn matmul_f32(a: &[f32], ar: usize, ac: usize, b: &[f32], bc: usize) -> Result<Vec<f32>> {
    let ta = Tensor::from_slice(a, (ar, ac), &Device::Cpu)?.to_dtype(DType::F64)?;
    let tb = Tensor::from_slice(b, (ac, bc), &Device::Cpu)?.to_dtype(DType::F64)?;
    Ok(ta.matmul(&tb)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
}

/// Public matrices a party holds, per layer:
/// 0 qkv, 1 o, 2 gu, 3 down, 4 gu·o (fused round A), 5 qkv_{l+1}·down (fused round B).
pub fn party_matrices(public: &latent0::model::PublicModel) -> Result<Vec<Vec<QMatrix>>> {
    use crate::matrices::{MatrixId, matrix};
    let nl = public.transformer.cfg.num_hidden_layers;
    let mut raw = Vec::new();
    for layer in 0..nl {
        let mut v = Vec::new();
        for op in ["qkv", "o", "gu", "down"] {
            v.push(matrix(public, &MatrixId { layer, op: op.into() })?);
        }
        raw.push(v);
    }
    let mut out = Vec::new();
    for layer in 0..nl {
        let mut v = Vec::new();
        for (w, r, c) in &raw[layer] {
            v.push(QMatrix::new(w, *r, *c)?);
        }
        let (o, or, oc) = &raw[layer][1];
        let (gu, gr, gc) = &raw[layer][2];
        ensure!(*gc == *or, "shape");
        v.push(QMatrix::new(&matmul_f32(gu, *gr, *gc, o, *oc)?, *gr, *oc)?);
        let (d, dr, dc) = &raw[layer][3];
        if layer + 1 < nl {
            let (q, qr, qc) = &raw[layer + 1][0];
            ensure!(*qc == *dr, "shape");
            v.push(QMatrix::new(&matmul_f32(q, *qr, *qc, d, *dc)?, *qr, *dc)?);
        }
        out.push(v);
    }
    let (w, r, c) = matrix(public, &MatrixId { layer: 0, op: "lm_head".into() })?;
    out.push(vec![QMatrix::new(&w, r, c)?]);
    Ok(out)
}

/// Stream the quantised public matrices layer by layer straight from the mmapped
/// safetensors (bf16 -> f32 -> i32 per tensor), never materialising the whole f32 model.
/// Calls `f(layer, mats)` for layers 0..nl (4 matrices, or 6 when `fused`) and finally
/// `f(nl, [lm_head])`.
pub fn stream_quantized(model_id: &str, fused: bool, f: impl FnMut(usize, Vec<QMatrix>) -> Result<()>) -> Result<latent0::model::Config> {
    stream_quantized_opts(model_id, fused, std::env::var_os("LATENT0_SS_I32").is_some(), None, f)
}

/// As [`stream_quantized`], restricted to one piece `[start, end)` of the model
/// (`end == nl + 1` includes the LM head). Layers outside the piece are never read from
/// disk. With `fused`, the last layer of the piece also needs the NEXT layer's qkv
/// (round B multiplies by it), which is delivered as `f(end, vec![qkv])`.
pub fn stream_quantized_opts(
    model_id: &str,
    fused: bool,
    i32w: bool,
    range: Option<(usize, usize)>,
    mut f: impl FnMut(usize, Vec<QMatrix>) -> Result<()>,
) -> Result<latent0::model::Config> {
    // whole layers: buffer the parts of one layer and deliver them together
    let mut buf: Option<(usize, Vec<QMatrix>)> = None;
    let cfg = stream_quantized_parts(model_id, fused, i32w, range, |layer, first, mats| {
        match &mut buf {
            Some((l, v)) if *l == layer => {
                ensure!(v.len() == first, "parts out of order");
                v.extend(mats);
            }
            _ => {
                if let Some((l, v)) = buf.take() {
                    f(l, v)?;
                }
                ensure!(first == 0, "a layer must start at matrix 0");
                buf = Some((layer, mats));
            }
        }
        Ok(())
    })?;
    if let Some((l, v)) = buf.take() {
        f(l, v)?;
    }
    Ok(cfg)
}

/// As [`stream_quantized_opts`], but delivering a layer's matrices in parts, `f(layer,
/// first_index, mats)`, as soon as each is quantised, so the caller can write and drop it (one
/// GLM-5 dense-view gate|up is 13 GB even quantised). Order and content are the same.
pub fn stream_quantized_parts(
    model_id: &str,
    fused: bool,
    i32w: bool,
    range: Option<(usize, usize)>,
    mut f: impl FnMut(usize, usize, Vec<QMatrix>) -> Result<()>,
) -> Result<latent0::model::Config> {
    let files = latent0::model::fetch_model_files(model_id)?;
    let cfg = latent0::model::load_config(&files)?;
    let st = latent0::model::mmap_weights(&files)?;
    // the dense view (MoE: every expert stacked; multipliers folded), as the verifier sees it
    let get = |n: &str| -> Result<Tensor> { latent0::model::canonical_tensor(&st, &cfg, n) };
    set_wbits_for_cols(cfg.hidden_size.max(cfg.intermediate_size).max(cfg.q_dim()));
    let flat = |t: &Tensor| -> Result<(Vec<f32>, usize, usize)> {
        let (r, c) = t.dims2()?;
        Ok((t.flatten_all()?.to_vec1::<f32>()?, r, c))
    };
    let q4 = crate::registry::q4_enabled();
    ensure!(!(q4 && fused), "q4_g128 weights require unfused mode (pass --unfused or set LATENT0_SS_UNFUSED=1)");
    ensure!(!(q4 && i32w), "q4_g128 weights cannot be combined with i32 weights");
    let lean = !fused && !i32w && cfg.moe.is_some() && std::env::var_os("LATENT0_REGISTER_WHOLE_LAYERS").is_none();
    let raw_layer = |i: usize| -> Result<Vec<(Vec<f32>, usize, usize)>> {
        let p = format!("model.layers.{i}.");
        let qkv_raw = match cfg.mla {
            // MLA stage 1 (outsourced): [q_a_proj or q_proj ; kv_a_proj_with_mqa]
            Some(m) => Tensor::cat(
                &[&get(&format!("{p}self_attn.{}.weight", if m.q_lora.is_some() { "q_a_proj" } else { "q_proj" }))?, &get(&format!("{p}self_attn.kv_a_proj_with_mqa.weight"))?],
                0,
            )?,
            None => Tensor::cat(
                &[&get(&format!("{p}self_attn.q_proj.weight"))?, &get(&format!("{p}self_attn.k_proj.weight"))?, &get(&format!("{p}self_attn.v_proj.weight"))?],
                0,
            )?,
        };
        let qkv = if q4 {
            // In q4_g32 mode, RMSNorm gains are NOT folded into 4-bit weights (client applies public g1)
            qkv_raw
        } else {
            let g1 = get(&format!("{p}input_layernorm.weight"))?.unsqueeze(0)?;
            qkv_raw.broadcast_mul(&g1)?
        };
        if lean {
            // the MLP is quantised in row chunks by `lean_mlp` (never whole in f32)
            return Ok(vec![flat(&qkv)?, flat(&get(&format!("{p}self_attn.o_proj.weight"))?)?]);
        }
        let gu_raw = Tensor::cat(&[&get(&format!("{p}mlp.gate_proj.weight"))?, &get(&format!("{p}mlp.up_proj.weight"))?], 0)?;
        let gu = if q4 {
            gu_raw
        } else {
            let g2 = get(&format!("{p}post_attention_layernorm.weight"))?.unsqueeze(0)?;
            gu_raw.broadcast_mul(&g2)?
        };
        Ok(vec![flat(&qkv)?, flat(&get(&format!("{p}self_attn.o_proj.weight"))?)?, flat(&gu)?, flat(&get(&format!("{p}mlp.down_proj.weight"))?)?])
    };
    // Unfused 16-bit / q4_g32 MoE kernels: gate|up and down are quantised row chunk by row chunk from the
    // per-expert tensors (each row is quantised on its own, so the bytes equal whole-matrix quantisation).
    let lean_mlp = |i: usize, f: &mut dyn FnMut(usize, usize, Vec<QMatrix>) -> Result<()>| -> Result<()> {
        let p = format!("model.layers.{i}.");
        let g2 = if q4 { None } else { Some(get(&format!("{p}post_attention_layernorm.weight"))?.unsqueeze(0)?) };
        let (w, d) = (cfg.intermediate_size, cfg.hidden_size);
        let rows = |name: &str, a: usize, n: usize| latent0::model::canonical_rows(&st, &cfg, &format!("{p}{name}"), a, n);
        let ei = cfg.moe.map_or(w, |m| m.expert_inter).max(1);
        let gu = if q4 {
            QMatrix::new_q4_g32_chunked(2 * w, d, ei, |a, n| {
                let t = if a >= w {
                    rows("mlp.up_proj.weight", a - w, n)?
                } else if a + n <= w {
                    rows("mlp.gate_proj.weight", a, n)?
                } else {
                    Tensor::cat(&[rows("mlp.gate_proj.weight", a, w - a)?, rows("mlp.up_proj.weight", 0, a + n - w)?], 0)?
                };
                Ok(t.flatten_all()?.to_vec1::<f32>()?)
            })?
        } else {
            let g2_ref = g2.as_ref().unwrap();
            QMatrix::new_rows16_chunked(2 * w, d, ei, |a, n| {
                let t = if a >= w {
                    rows("mlp.up_proj.weight", a - w, n)?
                } else if a + n <= w {
                    rows("mlp.gate_proj.weight", a, n)?
                } else {
                    Tensor::cat(&[rows("mlp.gate_proj.weight", a, w - a)?, rows("mlp.up_proj.weight", 0, a + n - w)?], 0)?
                };
                Ok(t.broadcast_mul(g2_ref)?.flatten_all()?.to_vec1::<f32>()?)
            })?
        };
        f(i, 2, vec![gu])?; // written and dropped before down is built
        let chunk = ((3usize << 29) / (w * 4)).max(1);
        let down = if q4 {
            QMatrix::new_q4_g32_chunked(d, w, chunk, |a, n| Ok(rows("mlp.down_proj.weight", a, n)?.flatten_all()?.to_vec1::<f32>()?))?
        } else {
            QMatrix::new_rows16_chunked(d, w, chunk, |a, n| Ok(rows("mlp.down_proj.weight", a, n)?.flatten_all()?.to_vec1::<f32>()?))?
        };
        f(i, 3, vec![down])
    };
    let nl = cfg.num_hidden_layers;
    let (ra, rb) = range.unwrap_or((0, nl + 1));
    ensure!(ra < rb && rb <= nl + 1, "bad piece {ra}..{rb} for a {nl}-layer model");
    let lend = rb.min(nl);
    let mut cur = if ra < lend { raw_layer(ra)? } else { Vec::new() };
    for layer in ra..lend {
        let next = if layer + 1 < nl && fused { Some(raw_layer(layer + 1)?) } else { None };
        let mut v = Vec::with_capacity(6);
        for (w, r, c) in &cur {
            // default: 16-bit weights with per-row scales (half the memory traffic of i32), or q4_g32 when enabled
            v.push(if i32w {
                QMatrix::new(w, *r, *c)?
            } else if q4 {
                QMatrix::new_q4_g32(w, *r, *c)?
            } else {
                QMatrix::new_rows16(w, *r, *c)?
            });
        }
        if lean {
            f(layer, 0, std::mem::take(&mut v))?;
            lean_mlp(layer, &mut f)?;
        }
        if fused {
            let (o, or, oc) = &cur[1];
            let (gu, gr, gc) = &cur[2];
            ensure!(*gc == *or, "shape");
            let pgo = matmul_f32(gu, *gr, *gc, o, *oc)?;
            v.push(if i32w { QMatrix::new(&pgo, *gr, *oc)? } else { QMatrix::new_rows16_aligned(&pgo, *gr, *oc, v[2].row_frac.as_ref().unwrap())? });
            if let Some(nx) = &next {
                let (d, dr, dc) = &cur[3];
                let (q, qr, qc) = &nx[0];
                ensure!(*qc == *dr, "shape");
                let pqd = matmul_f32(q, *qr, *qc, d, *dc)?;
                v.push(if i32w {
                    QMatrix::new(&pqd, *qr, *dc)?
                } else {
                    // aligned to the NEXT layer's qkv rows (exactly as that matrix will be quantised)
                    let nq = QMatrix::new_rows16(q, *qr, *qc)?;
                    QMatrix::new_rows16_aligned(&pqd, *qr, *dc, nq.row_frac.as_ref().unwrap())?
                });
            }
        }
        if !v.is_empty() {
            f(layer, 0, v)?;
        }
        if layer + 1 == lend && lend < nl && fused {
            // boundary: the next layer's qkv, quantised exactly as its owner quantises it
            let (q, qr, qc) = &next.as_ref().expect("fused next layer")[0];
            f(lend, 0, vec![if i32w { QMatrix::new(q, *qr, *qc)? } else { QMatrix::new_rows16(q, *qr, *qc)? }])?;
            break;
        }
        cur = match next {
            Some(nx) => nx,
            None if layer + 1 < lend => raw_layer(layer + 1)?,
            None => Vec::new(),
        };
    }
    if rb == nl + 1 {
        let norm = if q4 { None } else { Some(get("model.norm.weight")?.unsqueeze(0)?) };
        // Keep lm_head at i16 even in q4_g32 mode (only ~4-7% of 7B/30B weights, runs once per
        // token, and preserves exact top-1 logit accuracy — matching llama.cpp Q4_K_M practice).
        let q = if i32w || cfg.vlm.is_some() {
            let lm_raw = get(latent0::model::lm_head_name(&cfg, &st))?;
            let lm = match &norm {
                Some(n) => lm_raw.broadcast_mul(n)?,
                None => lm_raw,
            };
            let (w, r, c) = flat(&lm)?;
            if i32w {
                QMatrix::new(&w, r, c)?
            } else {
                QMatrix::new_rows16(&w, r, c)?
            }
        } else {
            let raw = st.load(latent0::model::lm_head_name(&cfg, &st), &candle_core::Device::Cpu)?;
            let (r, c) = raw.dims2()?;
            QMatrix::new_rows16_chunked(r, c, 8192, |a, n| {
                let chunk = raw.narrow(0, a, n)?.to_dtype(candle_core::DType::F32)?;
                let out = match &norm {
                    Some(nv) => chunk.broadcast_mul(nv)?,
                    None => chunk,
                };
                Ok(out.flatten_all()?.to_vec1::<f32>()?)
            })?
        };
        f(nl, 0, vec![q])?;
    }
    Ok(cfg)
}

pub fn fused_enabled() -> bool {
    std::env::var_os("LATENT0_SS_UNFUSED").is_none()
}

/// Choose fused vs unfused kernel mode automatically for a registered `model` by inspecting
/// `registry_dir/aliases.json`, so callers never need to set `LATENT0_SS_UNFUSED` manually.
/// If `LATENT0_SS_UNFUSED` is explicitly set it still forces unfused (useful when both modes
/// exist in the same registry for experiments).
pub fn fused_for_model(model: &str, i32_weights: bool, registry_dir: &std::path::Path) -> bool {
    if crate::registry::q4_enabled() {
        return false;
    }
    if std::env::var_os("LATENT0_SS_UNFUSED").is_some() {
        return false;
    }
    if let Ok(store) = crate::registry::Store::open(registry_dir.to_path_buf()) {
        if store.resolve(&crate::registry::alias(model, true, i32_weights)).is_ok() {
            return true;
        }
        if store.resolve(&crate::registry::alias(model, false, i32_weights)).is_ok() {
            return false;
        }
    }
    true
}

/// Control word: "load this piece of this model" (replaces whatever the worker held).
pub const LOAD_CMD: u32 = u32::MAX - 1;
/// LOAD flags
pub const LOAD_FUSED: u32 = 1;
pub const LOAD_I32: u32 = 2;

fn valid_model_id(m: &str) -> bool {
    !m.is_empty() && m.len() <= 200 && !m.contains("..") && m.chars().all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c))
}

/// `latent0-ckks ss-party --id i`: one untrusted party. Sees only uniformly random shares.
///
/// It starts EMPTY: no model is loaded until the client (scheduler) sends a LOAD message
/// naming a model and a piece `[start, end)` of its layers. A later LOAD replaces the
/// piece (rebalancing, failover, switching models) without restarting the worker.
/// Per-endpoint coordinator relay tickets (minted by the account API for one session's
/// workers): a public client authenticates each relay link with its own short-lived ticket
/// instead of the coordinator's master token. Keyed by the worker's session URL.
static RELAY_TICKETS: std::sync::RwLock<Vec<(String, String)>> = std::sync::RwLock::new(Vec::new());

/// Install relay tickets (`(session_url, ticket)`), replacing those for the same URLs.
pub fn set_relay_tickets(tickets: impl IntoIterator<Item = (String, String)>) {
    let mut t = RELAY_TICKETS.write().unwrap_or_else(|e| e.into_inner());
    for (url, ticket) in tickets {
        t.retain(|(u, _)| *u != url);
        t.push((url, ticket));
    }
    if t.len() > 4096 {
        let excess = t.len() - 4096;
        t.drain(..excess);
    }
}

/// Direct worker addresses (`(relay session URL, ws://host:port)`): a worker that is reachable
/// advertises one; the client tries it first (no relay detour: the round trip is the physical
/// distance) and falls back to the relay. The Noise NK handshake is pinned to the same worker
/// key on either path, so a direct link changes latency, not security.
static DIRECT_ENDPOINTS: std::sync::RwLock<Vec<(String, String)>> = std::sync::RwLock::new(Vec::new());

pub fn set_direct_endpoints(map: impl IntoIterator<Item = (String, String)>) {
    let mut t = DIRECT_ENDPOINTS.write().unwrap_or_else(|e| e.into_inner());
    for (url, direct) in map {
        if !(direct.starts_with("ws://") || direct.starts_with("wss://")) {
            continue;
        }
        t.retain(|(u, _)| *u != url);
        t.push((url, direct));
    }
    if t.len() > 4096 {
        let excess = t.len() - 4096;
        t.drain(..excess);
    }
}

fn direct_endpoint_for(url: &str) -> Option<String> {
    if matches!(std::env::var("LATENT0_DIRECT_LINKS").ok().as_deref(), Some("0" | "off" | "false" | "no")) {
        return None;
    }
    DIRECT_ENDPOINTS.read().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(u, _)| u == url).map(|(_, d)| d.clone())
}

static DIRECT_LINKS_USED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static UDP_DIRECT_LINKS_USED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Worker links this process opened directly (TCP or UDP, not through the relay); for tests and reports.
pub fn direct_links_used() -> usize {
    DIRECT_LINKS_USED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Direct worker links established via automatic UDP NAT hole punching.
pub fn udp_direct_links_used() -> usize {
    UDP_DIRECT_LINKS_USED.load(std::sync::atomic::Ordering::Relaxed)
}

fn relay_ticket_for(url: &str) -> Option<String> {
    RELAY_TICKETS.read().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(u, _)| u == url).map(|(_, t)| t.clone())
}

pub fn party_main(id: usize, malicious: Option<String>) -> Result<()> {
    ensure!(std::env::var_os("LATENT0_CKKS_KEY").is_none(), "party must not hold key material");
    // optional exact GPU kernel, only for verified workers: there the client Freivalds-checks
    // every party output, so a faulty device or driver is caught rather than trusted (the
    // unverified research paths keep the CPU kernel). A missing device falls back to the CPU.
    if std::env::var_os("LATENT0_GPU").is_some() {
        if std::env::var_os("LATENT0_WORKER_DIR").is_none() {
            eprintln!("[party {id}] LATENT0_GPU ignored: the GPU kernel is only used by verified workers");
        } else {
            match latent0_gpu::install_from_env() {
                Ok(Some(name)) => eprintln!("[party {id}] share kernel on GPU: {name}"),
                Ok(None) => {}
                Err(e) => eprintln!("[party {id}] GPU unavailable, using the CPU kernel: {e:#}"),
            }
        }
    }
    let tag = std::env::var("LATENT0_SS_PROC_TAG").unwrap_or_default();
    // the worker's link identity (Noise static key); announced in the clear, pinned by the client
    let ident = match std::env::var_os("LATENT0_WORKER_NOISE_IDENTITY") {
        Some(path) => crate::channel::load_identity(std::path::Path::new(&path))?,
        None => crate::channel::generate_identity()?,
    };
    // verified mode (Experiment 6): persistent identity, CDN shard cache, signed receipts.
    // Lives for the whole process: with framed sessions, verified resident shards are
    // reused by later sessions (same signed model, plan and piece) instead of re-hashed.
    let mut vw: Option<crate::worker::VWorker> = if std::env::var_os("LATENT0_WORKER_DIR").is_some() { Some(crate::worker::VWorker::new(malicious.clone())?) } else { None };
    let mut raw_out = std::io::stdout();
    w_u32(&mut raw_out, 0x4c305353)?; // ready (no model yet)
    raw_out.write_all(&ident.public)?;
    raw_out.flush()?;
    if std::env::var("LATENT0_WORKER_SESSIONS").as_deref() != Ok("framed") {
        // one session per process: the link is the raw stdin/stdout pipe
        let raw_in: Box<dyn Read + Send> = Box::new(std::io::stdin());
        return party_session(id, &tag, &malicious, &ident, &mut vw, raw_in, Box::new(raw_out));
    }
    // Framed sessions (long-lived worker host): the host multiplexes consecutive client
    // sessions over the pipes as `[u32 len][bytes]` records, len 0 = end of session.
    // Every session runs its own Noise handshake and starts with empty per-session state.
    if let Some(w) = vw.as_mut() {
        let t = Instant::now();
        match w.preload_last() {
            Ok(true) => eprintln!("[party {id}{tag}] preloaded the last signed piece in {:.1}s", t.elapsed().as_secs_f64()),
            Ok(false) => {}
            Err(e) => {
                w.job = None;
                eprintln!("[party {id}{tag}] warm preload skipped: {e:#}");
            }
        }
    }
    let mut session_no = 0u64;
    loop {
        let state = Arc::new(std::sync::Mutex::new(FramedIn { remaining: 0, ended: false, closed: false }));
        // wait for the first record of the next session (or pipe close = host shutdown)
        if !FramedIn::begin(&state)? {
            return Ok(());
        }
        session_no += 1;
        let raw_in: Box<dyn Read + Send> = Box::new(SessionReader(state.clone()));
        let raw_out: Box<dyn Write + Send> = Box::new(SessionWriter);
        if let Err(e) = party_session(id, &tag, &malicious, &ident, &mut vw, raw_in, raw_out) {
            eprintln!("[party {id}{tag}] session {session_no} ended with error: {e:#}");
        }
        // tell the host this session is over, then discard input up to its end marker
        {
            let mut out = std::io::stdout().lock();
            w_u32(&mut out, 0)?;
            out.flush()?;
        }
        if !FramedIn::drain(&state)? {
            return Ok(());
        }
    }
}

/// Input framing state of one framed session.
struct FramedIn {
    remaining: usize,
    ended: bool,
    closed: bool,
}

impl FramedIn {
    /// Read the first record header of a session. false = the host closed the pipe.
    fn begin(state: &Arc<std::sync::Mutex<FramedIn>>) -> Result<bool> {
        let mut st = state.lock().unwrap();
        let mut b = [0u8; 4];
        loop {
            match std::io::stdin().lock().read_exact(&mut b) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    st.closed = true;
                    return Ok(false);
                }
                Err(e) => return Err(e.into()),
            }
            let len = u32::from_le_bytes(b) as usize;
            if len > 0 {
                st.remaining = len;
                return Ok(true);
            }
            // A session that ended before sending a byte (client connected and closed):
            // it is over, so acknowledge it with our own end marker — the host waits for
            // that marker before it serves the next session.
            let mut out = std::io::stdout().lock();
            w_u32(&mut out, 0)?;
            out.flush()?;
        }
    }

    /// Skip the rest of the current session's input. false = the host closed the pipe.
    fn drain(state: &Arc<std::sync::Mutex<FramedIn>>) -> Result<bool> {
        let mut st = state.lock().unwrap();
        if st.closed {
            return Ok(false);
        }
        let stdin = std::io::stdin();
        let mut lock = stdin.lock();
        let mut sink = vec![0u8; 1 << 16];
        while !st.ended {
            if st.remaining > 0 {
                let k = st.remaining.min(sink.len());
                if lock.read_exact(&mut sink[..k]).is_err() {
                    return Ok(false);
                }
                st.remaining -= k;
                continue;
            }
            let mut b = [0u8; 4];
            if lock.read_exact(&mut b).is_err() {
                return Ok(false);
            }
            let len = u32::from_le_bytes(b) as usize;
            if len == 0 {
                st.ended = true;
            } else {
                st.remaining = len;
            }
        }
        Ok(true)
    }
}

/// Session view of the host's stdin: record payloads until the end-of-session marker.
struct SessionReader(Arc<std::sync::Mutex<FramedIn>>);

impl Read for SessionReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut st = self.0.lock().unwrap();
        let stdin = std::io::stdin();
        let mut lock = stdin.lock();
        while st.remaining == 0 {
            if st.ended || st.closed {
                return Ok(0);
            }
            let mut b = [0u8; 4];
            match lock.read_exact(&mut b) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    st.closed = true;
                    return Ok(0);
                }
                Err(e) => return Err(e),
            }
            let len = u32::from_le_bytes(b) as usize;
            if len == 0 {
                st.ended = true;
            } else {
                st.remaining = len;
            }
        }
        let k = st.remaining.min(buf.len());
        let n = lock.read(&mut buf[..k])?;
        if n == 0 {
            st.closed = true;
            return Ok(0);
        }
        st.remaining -= n;
        Ok(n)
    }
}

/// Session view of the host's stdout: every write becomes one non-empty record.
struct SessionWriter;

impl Write for SessionWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = buf.len().min(1 << 24);
        let mut out = std::io::stdout().lock();
        out.write_all(&(n as u32).to_le_bytes())?;
        out.write_all(&buf[..n])?;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        std::io::stdout().lock().flush()
    }
}

/// One client session of a party: Noise handshake, then LOAD/JOB/compute requests until
/// the client ends the stream. Per-session state (piece, replay/FETCH state, relay links)
/// is created here and dropped at the end; only `vw` (identity, caches) outlives it.
pub(crate) fn party_session(
    id: usize,
    tag: &str,
    malicious: &Option<String>,
    ident: &crate::channel::Identity,
    vw: &mut Option<crate::worker::VWorker>,
    raw_in: Box<dyn Read + Send>,
    raw_out: Box<dyn Write + Send>,
) -> Result<()> {
    party_session_on(id, tag, malicious, ident, vw, raw_in, raw_out, None)
}

fn on_compute_pool<T: Send>(pool: Option<&rayon::ThreadPool>, compute: impl FnOnce() -> T + Send) -> T {
    match pool {
        Some(pool) => pool.install(compute),
        None => compute(),
    }
}

#[test]
fn replaced_compute_pool_uses_the_new_thread_count() {
    for threads in [2, 1] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        assert_eq!(on_compute_pool(Some(&pool), rayon::current_num_threads), threads);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn party_session_on(
    id: usize,
    tag: &str,
    malicious: &Option<String>,
    ident: &crate::channel::Identity,
    vw: &mut Option<crate::worker::VWorker>,
    raw_in: Box<dyn Read + Send>,
    raw_out: Box<dyn Write + Send>,
    compute_pool: Option<&rayon::ThreadPool>,
) -> Result<()> {
    let malicious = malicious.clone();
    // test hook: raw bytes arriving on the link = what a network eavesdropper sees
    let wire = std::env::var_os("LATENT0_SS_WIRE_DIR").map(|d| std::path::PathBuf::from(d).join(format!("party-{id}{tag}.wire")));
    let mut raw_in: Box<dyn Read + Send> = match &wire {
        Some(p) => Box::new(Tee { inner: raw_in, out: std::fs::File::create(p)? }),
        None => raw_in,
    };
    let mut raw_out = raw_out;
    let st = if crate::channel::links_encrypted() { Some(crate::channel::accept(&mut raw_in, &mut raw_out, ident)?) } else { None };
    let (dec_in, enc_out) = crate::channel::wrap(raw_in, raw_out, st);
    // optional transcript of EVERYTHING this party receives after link decryption (security tests)
    let transcript = std::env::var_os("LATENT0_SS_TRANSCRIPT_DIR").map(|d| std::path::PathBuf::from(d).join(format!("party-{id}{tag}.bin")));
    let mut rd: Box<dyn Read> = match &transcript {
        Some(p) => Box::new(Tee { inner: dec_in, out: std::fs::File::create(p)? }),
        None => dec_in,
    };
    let mut wr = enc_out;
    let mut vec61_scratch: Vec<u8> = Vec::new();
    let mut mats: Vec<Vec<QMatrix>> = Vec::new();
    let mut nl = 0usize;
    let mut loaded = false;
    let mut tee_shard_kv: Option<(String, crate::q8_draft::Q8KvCache)> = None;
    let mut last_meta: Option<crate::verify::Receipt> = None;
    #[cfg(not(unix))]
    ensure!(std::env::var_os("LATENT0_RELAY_DIR").is_none(), "local masked relay requires Unix sockets");
    // masked-relay aggregation: parties form a chain 0 -> 1 -> ... -> n-1 -> client
    #[cfg(unix)]
    let relay = std::env::var_os("LATENT0_RELAY_DIR").map(std::path::PathBuf::from);
    #[cfg(unix)]
    let relay_n: usize = std::env::var("LATENT0_RELAY_N").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    #[cfg(unix)]
    let listener = match &relay {
        Some(d) if id > 0 => {
            let p = d.join(format!("relay-{id}.sock"));
            let _ = std::fs::remove_file(&p);
            Some(std::os::unix::net::UnixListener::bind(&p)?)
        }
        _ => None,
    };
    #[cfg(unix)]
    let mut prev: Option<BufReader<std::os::unix::net::UnixStream>> = None;
    #[cfg(unix)]
    let mut next: Option<BufWriter<std::os::unix::net::UnixStream>> = None;
    let mut last: std::collections::HashMap<(usize, usize), Vec<u64>> = std::collections::HashMap::new();
    // test mode `stale-once`: the first reply, held back until the next request arrives
    let mut deferred: Option<Vec<u8>> = None;
    // compute requests processed, and the full result of the latest one (for FETCH)
    let mut req_idx: u64 = 0;
    let mut last_full: Option<(u64, Vec<Vec<u64>>)> = None;
    loop {
        let layer = match r_u32(&mut rd) {
            Ok(v) => v,
            Err(_) => break,
        };
        if layer == u32::MAX {
            break;
        }
        if layer == LOAD_CMD {
            ensure!(compute_pool.is_none() || vw.is_none(), "this worker requires a signed shard assignment");
            let len = r_u32(&mut rd)? as usize;
            ensure!(len <= 200, "model id too long");
            let mut b = vec![0u8; len];
            rd.read_exact(&mut b)?;
            let model = String::from_utf8(b)?;
            ensure!(valid_model_id(&model), "bad model id");
            let (a, e, flags) = (r_u32(&mut rd)? as usize, r_u32(&mut rd)? as usize, r_u32(&mut rd)?);
            let t0 = Instant::now();
            drop(std::mem::take(&mut mats)); // release the old piece before loading the new one
            last.clear();
            let mut m: Vec<Vec<QMatrix>> = Vec::new();
            let cfg = on_compute_pool(compute_pool, || stream_quantized_opts(&model, flags & LOAD_FUSED != 0, flags & LOAD_I32 != 0, Some((a, e)), |l, v| {
                if m.len() <= l {
                    m.resize_with(l + 1, Vec::new);
                }
                m[l] = v;
                Ok(())
            }))?;
            nl = cfg.num_hidden_layers;
            m.resize_with(nl + 1, Vec::new);
            mats = m;
            loaded = true;
            eprintln!(
                "[party {id}{tag}] loaded {model} layers {a}..{}{} in {:.1}s, RSS {:.2} GB",
                e.min(nl),
                if e == nl + 1 { " + LM head" } else { "" },
                t0.elapsed().as_secs_f64(),
                crate::matrices::rss_bytes() as f64 / 1e9
            );
            send_frame(&mut wr, TAG_LOADED, &t0.elapsed().as_secs_f64().to_bits().to_le_bytes())?;
            continue;
        }
        if layer == HELLO_CMD {
            let mut ch = [0u8; 16];
            rd.read_exact(&mut ch)?;
            let w = vw.as_ref().context("HELLO needs a verified worker (LATENT0_WORKER_DIR)")?;
            send_frame(&mut wr, TAG_HELLO, &w.hello(&crate::registry::hex(&ch))?)?;
            continue;
        }
        if layer == JOB_CMD {
            if malicious.as_deref() == Some("die-on-job") {
                // the machine went away during job setup (tests): drop the link
                bail!("injected departure (die-on-job)");
            }
            let jl = r_u32(&mut rd)? as usize;
            ensure!(jl <= 1 << 16, "job too large");
            let mut job = vec![0u8; jl];
            rd.read_exact(&mut job)?;
            let ml = r_u32(&mut rd)? as usize;
            ensure!(ml <= 1 << 28, "manifest too large");
            let mut man = vec![0u8; ml];
            rd.read_exact(&mut man)?;
            let w = vw.as_mut().context("JOB needs a verified worker (LATENT0_WORKER_DIR)")?;
            match on_compute_pool(compute_pool, || w.job(&job, &man)) {
                Ok((receipt, info)) => {
                    loaded = true;
                    last.clear();
                    eprintln!(
                        "[party {id}{tag}] {} job {:?}: {} shards ({:.1} MB), cache hits {} misses {}, downloaded {:.1} MB, resident {:.1} MB / budget {:.1} GB",
                        info.worker_id,
                        w.job.as_ref().map(|j| j.piece),
                        info.piece_shards,
                        info.piece_bytes as f64 / 1e6,
                        info.fetch.hits,
                        info.fetch.misses,
                        info.fetch.bytes_downloaded as f64 / 1e6,
                        info.resident.resident_bytes as f64 / 1e6,
                        info.resident.budget_bytes as f64 / 1e9
                    );
                    let mut body = Vec::new();
                    w_u32(&mut body, receipt.len() as u32)?;
                    body.extend_from_slice(&receipt);
                    body.extend_from_slice(&serde_json::to_vec(&info)?);
                    send_frame(&mut wr, TAG_READY, &body)?;
                }
                Err(e) => {
                    loaded = false;
                    w.job = None;
                    eprintln!("[party {id}{tag}] job refused / cannot execute: {e:#}");
                    send_frame(&mut wr, TAG_ERROR, format!("{e:#}").as_bytes())?;
                }
            }
            continue;
        }
        if layer == FETCH_CMD {
            // escalation: the client wants the full (un-weighted) result of request `idx`
            let mut b8 = [0u8; 8];
            rd.read_exact(&mut b8)?;
            let idx = u64::from_le_bytes(b8);
            let mut body = Vec::new();
            body.extend_from_slice(&0f64.to_bits().to_le_bytes());
            let mut sec = Vec::new();
            let nout = match &last_full {
                Some((li, outs)) if *li == idx => {
                    for o in outs {
                        sec.push(2);
                        w_vec61(&mut sec, o)?;
                    }
                    outs.len()
                }
                _ => 0,
            };
            w_u32(&mut body, nout as u32)?;
            body.extend_from_slice(&sec);
            match (vw.as_mut(), &last_meta) {
                (Some(w), Some(meta)) if nout > 0 => {
                    let mut r = meta.clone();
                    r.status = "fetched".into();
                    r.output_checkpoint_digest = crate::registry::round_digest_str(&sec);
                    let rb = w.receipt(r)?;
                    w_u32(&mut body, rb.len() as u32)?;
                    body.extend_from_slice(&rb);
                }
                _ => w_u32(&mut body, 0)?,
            }
            send_frame(&mut wr, TAG_COMPUTE, &body)?;
            continue;
        }
        if layer == PREPROCESS_FV_CMD {
            ensure!(loaded, "no model piece loaded");
            let w = vw.as_mut().context("PREPROCESS_FV needs a verified worker (LATENT0_WORKER_DIR)")?;
            let party_idx = r_u32(&mut rd)? as usize;
            let mut nonce = [0u8; 16];
            rd.read_exact(&mut nonce)?;
            let n_items = r_u32(&mut rd)? as usize;
            ensure!(n_items <= 4096, "too many tensors in PREPROCESS_FV request");
            let mut payload = Vec::new();
            w_u32(&mut payload, n_items as u32)?;
            let mut failed: Option<anyhow::Error> = None;
            for item_idx in 0..n_items {
                let nlen = r_u32(&mut rd)? as usize;
                ensure!(nlen <= 256, "tensor name too long");
                let mut nb = vec![0u8; nlen];
                rd.read_exact(&mut nb)?;
                let tname = String::from_utf8(nb)?;
                let n_sets = r_u32(&mut rd)? as usize;
                ensure!(n_sets <= 64, "too many challenge sets per tensor");
                let mut r_vecs = Vec::with_capacity(n_sets);
                for _ in 0..n_sets {
                    let mut kind = [0u8; 1];
                    rd.read_exact(&mut kind)?;
                    let r = match kind[0] {
                        0 => {
                            let mut seed = [0u8; 32];
                            rd.read_exact(&mut seed)?;
                            let rows = r_u32(&mut rd)? as usize;
                            crate::dist_fv::ChallengeShare::Seed { seed, rows }.expand()
                        }
                        1 => r_vec61(&mut rd, 1 << 26)?,
                        other => bail!("unknown PREPROCESS_FV challenge share encoding {other}"),
                    };
                    r_vecs.push(r);
                }
                let mut want_fp_b = [0u8; 1];
                rd.read_exact(&mut want_fp_b)?;
                let want_fp = want_fp_b[0] != 0;
                if failed.is_some() {
                    continue;
                }
                if want_fp {
                    let (rows, _) = match w.tensor_dims(&tname) {
                        Ok(d) => d,
                        Err(e) => {
                            failed = Some(e);
                            continue;
                        }
                    };
                    let model_digest = w
                        .job
                        .as_ref()
                        .map(|j| j.model_digest.clone())
                        .unwrap_or_default();
                    let fp_seed = crate::verify::weight_fingerprint_seed(&model_digest, &tname, rows);
                    r_vecs.push(latent0_field::expand_seed(fp_seed, rows));
                }
                match on_compute_pool(compute_pool, || w.preprocess_fv_tensor(&tname, &r_vecs)) {
                    Ok(mut vs) => {
                        let fp_digest = if want_fp {
                            let mut fp_vec = vs.pop().unwrap_or_default();
                            if item_idx == 0 && malicious.as_deref() == Some("wrong-weights-fv") {
                                if let Some(x) = fp_vec.first_mut() {
                                    *x = add(*x, 1);
                                }
                            }
                            Some(crate::verify::hash_field_vec(&fp_vec))
                        } else {
                            None
                        };
                        if item_idx == 0 && malicious.as_deref() == Some("corrupt-dist-fv") {
                            if let Some(first) = vs.first_mut() {
                                if let Some(v0) = first.first_mut() {
                                    *v0 = add(*v0, 1);
                                }
                            }
                        }
                        w_u32(&mut payload, vs.len() as u32)?;
                        for v in &vs {
                            w_vec61(&mut payload, v)?;
                        }
                        if let Some(fp) = fp_digest {
                            payload.push(1);
                            payload.extend_from_slice(&fp);
                        } else {
                            payload.push(0);
                        }
                    }
                    Err(e) => {
                        failed = Some(e);
                    }
                }
            }
            if let Some(e) = failed {
                send_frame(&mut wr, TAG_ERROR, format!("{e:#}").as_bytes())?;
            } else {
                let sig = w.sign_fv_preprocess_reply(party_idx, &nonce, &payload)?;
                let mut body = Vec::with_capacity(4 + sig.len() + payload.len());
                w_u32(&mut body, sig.len() as u32)?;
                body.extend_from_slice(sig.as_bytes());
                body.extend_from_slice(&payload);
                send_frame(&mut wr, TAG_FV_PREPROCESS, &body)?;
            }
            continue;
        }
        if layer == PREPROCESS_FV_MOE_CMD {
            ensure!(loaded, "no model piece loaded");
            let w = vw.as_mut().context("PREPROCESS_FV_MOE needs a verified worker")?;
            let party_idx = r_u32(&mut rd)? as usize;
            let mut nonce = [0u8; 16];
            rd.read_exact(&mut nonce)?;
            let target_layer = r_u32(&mut rd)? as usize;
            let n_experts_hint = r_u32(&mut rd)? as usize;
            let expert_inter_hint = r_u32(&mut rd)? as usize;
            let n_exp = r_u32(&mut rd)? as usize;
            ensure!(n_exp <= 256, "too many experts in PREPROCESS_FV_MOE");
            let mut experts = Vec::with_capacity(n_exp);
            for _ in 0..n_exp {
                experts.push(r_u32(&mut rd)? as usize);
            }
            let read_share = |rd: &mut dyn Read| -> Result<Vec<u64>> {
                let mut kind = [0u8; 1];
                rd.read_exact(&mut kind)?;
                match kind[0] {
                    0 => {
                        let mut seed = [0u8; 32];
                        rd.read_exact(&mut seed)?;
                        let rows = r_u32(rd)? as usize;
                        Ok(crate::dist_fv::ChallengeShare::Seed { seed, rows }.expand())
                    }
                    1 => r_vec61(rd, 1 << 26),
                    other => bail!("unknown PREPROCESS_FV_MOE share encoding {other}"),
                }
            };
            let r_gu = read_share(&mut rd)?;
            let r_dn = read_share(&mut rd)?;
            match on_compute_pool(compute_pool, || {
                w.preprocess_fv_moe_experts(target_layer, &experts, n_experts_hint, expert_inter_hint, &r_gu, &r_dn)
            }) {
                Ok(mut res) => {
                    if malicious.as_deref() == Some("corrupt-dist-fv") {
                        if let Some((_, vg, _)) = res.first_mut() {
                            if let Some(v0) = vg.first_mut() {
                                *v0 = add(*v0, 1);
                            }
                        }
                    }
                    let mut payload = Vec::new();
                    w_u32(&mut payload, res.len() as u32)?;
                    for (e, vg, vd) in &res {
                        w_u32(&mut payload, *e as u32)?;
                        w_vec61(&mut payload, vg)?;
                        w_vec61(&mut payload, vd)?;
                    }
                    let sig = w.sign_fv_preprocess_reply(party_idx, &nonce, &payload)?;
                    let mut body = Vec::with_capacity(4 + sig.len() + payload.len());
                    w_u32(&mut body, sig.len() as u32)?;
                    body.extend_from_slice(sig.as_bytes());
                    body.extend_from_slice(&payload);
                    send_frame(&mut wr, TAG_FV_PREPROCESS_MOE, &body)?;
                }
                Err(e) => {
                    send_frame(&mut wr, TAG_ERROR, format!("{e:#}").as_bytes())?;
                }
            }
            continue;
        }
        if layer == EMBED_PIR_CMD {
            ensure!(loaded, "no model piece loaded");
            let w = vw.as_mut().context("EMBED_PIR needs a verified worker")?;
            let party_idx = r_u32(&mut rd)? as usize;
            let mut pir_nonce = [0u8; 16];
            rd.read_exact(&mut pir_nonce)?;
            let sha_len = r_u32(&mut rd)? as usize;
            ensure!(sha_len <= 128, "embed sha256 too long");
            let mut sha_bytes = vec![0u8; sha_len];
            rd.read_exact(&mut sha_bytes)?;
            let embed_sha = String::from_utf8(sha_bytes)?;
            let mut b8 = [0u8; 8];
            rd.read_exact(&mut b8)?;
            let embed_bytes = u64::from_le_bytes(b8);
            let vocab_size = r_u32(&mut rd)? as usize;
            let hidden_size = r_u32(&mut rd)? as usize;
            let n_keys = r_u32(&mut rd)? as usize;
            ensure!(n_keys <= 4096, "too many PIR queries in batch");
            let mut keys = Vec::with_capacity(n_keys);
            for _ in 0..n_keys {
                let klen = r_u32(&mut rd)? as usize;
                ensure!(klen <= (1 << 20), "DPF key too large");
                let mut kb = vec![0u8; klen];
                rd.read_exact(&mut kb)?;
                keys.push(latent0_field::dpf::DpfKey::from_bytes(&kb)?);
            }
            match on_compute_pool(compute_pool, || {
                w.eval_embed_pir(&embed_sha, embed_bytes, vocab_size, hidden_size, party_idx, &pir_nonce, &keys)
            }) {
                Ok((rows, sig)) => {
                    let row_bytes = hidden_size * 2;
                    let mut body = Vec::with_capacity(4 + sig.len() + 4 + rows.len() * row_bytes);
                    w_u32(&mut body, sig.len() as u32)?;
                    body.extend_from_slice(sig.as_bytes());
                    w_u32(&mut body, rows.len() as u32)?;
                    for r in &rows {
                        body.extend_from_slice(r);
                    }
                    send_frame(&mut wr, TAG_EMBED_PIR, &body)?;
                }
                Err(e) => {
                    send_frame(&mut wr, TAG_ERROR, format!("{e:#}").as_bytes())?;
                }
            }
            continue;
        }
        if layer == RING32_CMD {
            ensure!(loaded, "no model piece loaded");
            let r_layer = r_u32(&mut rd)? as usize;
            let r_op = r_u32(&mut rd)? as usize;
            let r_n = r_u32(&mut rd)? as usize;
            let t0 = Instant::now();
            let mut in_hasher = blake3::Hasher::new();
            for v in [RING32_CMD, r_layer as u32, r_op as u32, r_n as u32] {
                in_hasher.update(&v.to_le_bytes());
            }
            let (s32, ring_bits) = {
                let mut rr = HashRecorder { inner: &mut rd, hasher: &mut in_hasher };
                let mut kind = [0u8; 1];
                rr.read_exact(&mut kind)?;
                match kind[0] {
                    0 => {
                        let len = r_u32(&mut rr)? as usize;
                        ensure!(len <= 1 << 26, "ring32 share too long");
                        let mut bytes = vec![0u8; len * 4];
                        rr.read_exact(&mut bytes)?;
                        let v = bytes
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                            .collect::<Vec<u32>>();
                        (v, 32u8)
                    }
                    1 => {
                        let mut seed = [0u8; 32];
                        rr.read_exact(&mut seed)?;
                        let len = r_u32(&mut rr)? as usize;
                        ensure!(len <= 1 << 26, "ring32 share too long");
                        (expand_seed_u32(seed, len), 32u8)
                    }
                    2 => {
                        let mut bb = [0u8; 1];
                        rr.read_exact(&mut bb)?;
                        let bits = bb[0];
                        ensure!((16..=32).contains(&bits), "bad ring bit-width {bits}");
                        let len = r_u32(&mut rr)? as usize;
                        ensure!(len <= 1 << 26, "ring32 share too long");
                        let nb = (len * bits as usize).div_ceil(8);
                        let mut bytes = vec![0u8; nb];
                        rr.read_exact(&mut bytes)?;
                        (unpack_ring_bits(&bytes, bits, len)?, bits)
                    }
                    3 => {
                        let mut bb = [0u8; 1];
                        rr.read_exact(&mut bb)?;
                        let bits = bb[0];
                        ensure!((16..=32).contains(&bits), "bad ring bit-width {bits}");
                        let mut seed = [0u8; 32];
                        rr.read_exact(&mut seed)?;
                        let len = r_u32(&mut rr)? as usize;
                        ensure!(len <= 1 << 26, "ring32 share too long");
                        let mut v = expand_seed_u32(seed, len);
                        if bits < 32 {
                            let mask = (1u32 << bits) - 1;
                            for x in &mut v {
                                *x &= mask;
                            }
                        }
                        (v, bits)
                    }
                    _ => bail!("bad ring32 share encoding"),
                }
            };
            let mut eb = [0u8; 1];
            rd.read_exact(&mut eb)?;
            let ext = if eb[0] == 1 {
                let mut b = [0u8; 24];
                rd.read_exact(&mut b)?;
                Some((u64::from_le_bytes(b[..8].try_into().unwrap()), crate::registry::hex(&b[8..24])))
            } else {
                None
            };
            let (mut y32, vmeta) = on_compute_pool(compute_pool, || {
                match vw.as_mut().filter(|w| w.job.is_some()) {
                    Some(w) => w
                        .apply_op_ring32(r_layer, r_op, &s32, r_n)
                        .map(|(y, shards, opname)| (y, Some((shards, opname)))),
                    None => apply_op_ring32_mats(&mats, nl, r_layer, r_op, &s32, r_n).map(|y| (y, None)),
                }
            })?;
            let secs = t0.elapsed().as_secs_f64();
            let honest_y32 = if malicious.as_deref() == Some("forge-meta") { y32.clone() } else { Vec::new() };
            match malicious.as_deref() {
                Some(m) if m.strip_prefix("tamper-from-").and_then(|k| k.parse::<usize>().ok()).is_some_and(|k| TAMPER_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= k) => {
                    if !y32.is_empty() {
                        y32[0] = y32[0].wrapping_add(12345);
                    }
                }
                Some("tamper") | Some("forge-meta") => {
                    if !y32.is_empty() {
                        y32[0] = y32[0].wrapping_add(12345);
                    }
                }
                Some("linear") => {
                    for v in y32.iter_mut() {
                        *v = v.wrapping_add(*v);
                    }
                }
                _ => {}
            }
            if malicious.as_deref() == Some("slow") {
                let ms = std::env::var("LATENT0_SLOW_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
                std::thread::sleep(Duration::from_millis(ms));
            }
            req_idx += 1;
            let encode_ring32 = |ys: &[u32]| -> Result<Vec<u8>> {
                if ring_bits >= 32 {
                    let mut sec = Vec::with_capacity(5 + ys.len() * 4);
                    sec.push(4);
                    w_u32(&mut sec, ys.len() as u32)?;
                    for &v in ys {
                        sec.extend_from_slice(&v.to_le_bytes());
                    }
                    Ok(sec)
                } else {
                    let packed = pack_ring_bits(ys, ring_bits);
                    let mut sec = Vec::with_capacity(6 + packed.len());
                    sec.push(5);
                    sec.push(ring_bits);
                    w_u32(&mut sec, ys.len() as u32)?;
                    sec.extend_from_slice(&packed);
                    Ok(sec)
                }
            };
            let sec = encode_ring32(&y32)?;
            let mut receipt = Vec::new();
            let mut sign_ns = 0u64;
            if let (Some(w), Some((attempt, nonce)), Some((shards, opname))) = (vw.as_mut(), ext, vmeta) {
                let job = w.job.clone().unwrap();
                let claimed = if honest_y32.is_empty() {
                    crate::registry::round_digest_str(&sec)
                } else {
                    crate::registry::round_digest_str(&encode_ring32(&honest_y32)?)
                };
                let r = crate::verify::Receipt {
                    schema: "latent0.receipt.v1".into(),
                    protocol: crate::registry::PROTOCOL.into(),
                    job_id: job.job_id.clone(),
                    attempt_id: attempt.to_string(),
                    worker_id: w.id.id.clone(),
                    model_digest: job.model_digest.clone(),
                    execution_plan_digest: w.plan_digest(),
                    weight_shard_digests: shards,
                    input_checkpoint_digest: format!("blake3:{}", in_hasher.finalize().to_hex()),
                    output_checkpoint_digest: claimed,
                    operation: opname,
                    partition: format!("slot {} piece {}..{}", job.slot, job.piece[0], job.piece[1]),
                    request_index: req_idx - 1,
                    nonce,
                    status: "completed".into(),
                };
                let ts = Instant::now();
                receipt = w.receipt_compact(r)?;
                sign_ns = ts.elapsed().as_nanos() as u64;
            }
            let mut body = Vec::with_capacity(16 + sec.len() + receipt.len() + 72);
            body.extend_from_slice(&secs.to_bits().to_le_bytes());
            w_u32(&mut body, 1)?;
            body.extend_from_slice(&sec);
            w_u32(&mut body, receipt.len() as u32)?;
            body.extend_from_slice(&receipt);
            if let Some(w) = vw.as_ref() {
                let load_ns = (w.rstats.load_s * 1e9).round().max(0.0) as u64;
                for v in [
                    sign_ns,
                    w.rstats.loads as u64,
                    w.rstats.evictions as u64,
                    w.rstats.resident_bytes,
                    w.rstats.reloads as u64,
                    w.rstats.resident_reuses as u64,
                    load_ns,
                    w.rstats.packed_hits as u64,
                    w.rstats.packed_writes as u64,
                ] {
                    body.extend_from_slice(&v.to_le_bytes());
                }
            }
            send_frame(&mut wr, TAG_COMPUTE, &body)?;
            continue;
        }
        if layer == RING64_CHAIN_CMD {
            ensure!(loaded, "no model piece loaded");
            let l1 = r_u32(&mut rd)? as usize;
            let op1 = r_u32(&mut rd)? as usize;
            let l2 = r_u32(&mut rd)? as usize;
            let op2 = r_u32(&mut rd)? as usize;
            let r_n = r_u32(&mut rd)? as usize;
            let rows1 = r_u32(&mut rd)? as usize;
            ensure!(rows1 <= (1 << 20), "chained ring64 rows1 too large");
            let t0 = Instant::now();
            let mut in_hasher = blake3::Hasher::new();
            for v in [RING64_CHAIN_CMD, l1 as u32, op1 as u32, l2 as u32, op2 as u32, r_n as u32, rows1 as u32] {
                in_hasher.update(&v.to_le_bytes());
            }
            let (row_shifts, s1, s_h) = {
                let mut rr = HashRecorder { inner: &mut rd, hasher: &mut in_hasher };
                let mut shifts = vec![0u8; rows1];
                rr.read_exact(&mut shifts)?;
                let mut kind = [0u8; 1];
                rr.read_exact(&mut kind)?;
                let c1 = r_u32(&mut rr)? as usize;
                let total_len = r_n.checked_mul(c1 + rows1).context("chain len overflow")?;
                ensure!(total_len <= (1 << 25), "chained ring64 share too long");
                let flat: Vec<u64> = match kind[0] {
                    0 => {
                        let mut bytes = vec![0u8; total_len * 8];
                        rr.read_exact(&mut bytes)?;
                        bytes
                            .chunks_exact(8)
                            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    }
                    1 => {
                        let mut seed = [0u8; 32];
                        rr.read_exact(&mut seed)?;
                        expand_seed_u64(seed, total_len)
                    }
                    _ => bail!("bad chained ring64 share encoding"),
                };
                let split_at = r_n * c1;
                (shifts, flat[..split_at].to_vec(), flat[split_at..].to_vec())
            };
            let mut eb = [0u8; 1];
            rd.read_exact(&mut eb)?;
            let ext = if eb[0] == 1 {
                let mut b = [0u8; 24];
                rd.read_exact(&mut b)?;
                Some((u64::from_le_bytes(b[..8].try_into().unwrap()), crate::registry::hex(&b[8..24])))
            } else {
                None
            };
            let (mut y1, mut y2, vmeta) = on_compute_pool(compute_pool, || {
                match vw.as_mut().filter(|w| w.job.is_some()) {
                    Some(w) => w
                        .apply_chain_ring64(l1, op1, l2, op2, &s1, &s_h, &row_shifts, r_n)
                        .map(|(a, b, shards, opname)| (a, b, Some((shards, opname)))),
                    None => {
                        let m1 = mats.get(l1).and_then(|v| v.get(op1)).context("bad chain op1")?;
                        let m2 = mats.get(l2).and_then(|v| v.get(op2)).context("bad chain op2")?;
                        let a = latent0_kernel::apply_regions16_ring64(&[(m1, [0, m1.rows], [0, m1.cols])], m1.rows, m1.cols, &s1, r_n)?;
                        let mut z = Vec::with_capacity(r_n * rows1);
                        for t in 0..r_n {
                            for r in 0..rows1 {
                                let idx = t * rows1 + r;
                                z.push(s_h[idx].wrapping_add(a[idx].wrapping_shl(row_shifts[r] as u32)));
                            }
                        }
                        let b = latent0_kernel::apply_regions16_ring64(&[(m2, [0, m2.rows], [0, m2.cols])], m2.rows, m2.cols, &z, r_n)?;
                        Ok((a, b, None))
                    }
                }
            })?;
            let secs = t0.elapsed().as_secs_f64();
            match malicious.as_deref() {
                Some("tamper") => {
                    if !y2.is_empty() {
                        y2[0] = y2[0].wrapping_add(12345);
                    }
                }
                Some("linear") => {
                    for v in y1.iter_mut() { *v = v.wrapping_add(*v); }
                    for v in y2.iter_mut() { *v = v.wrapping_add(*v); }
                }
                _ => {}
            }
            req_idx += 1;
            let total_out = y1.len() + y2.len();
            let mut sec = Vec::with_capacity(5 + total_out * 8);
            sec.push(0); // OutVec::Full(Vec<u64>)
            w_u32(&mut sec, total_out as u32)?;
            for &v in &y1 {
                sec.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &y2 {
                sec.extend_from_slice(&v.to_le_bytes());
            }
            let mut receipt = Vec::new();
            let mut sign_ns = 0u64;
            if let (Some(w), Some((attempt, nonce)), Some((shards, opname))) = (vw.as_mut(), ext, vmeta) {
                let job = w.job.clone().unwrap();
                let claimed = crate::registry::round_digest_str(&sec);
                let r = crate::verify::Receipt {
                    schema: "latent0.receipt.v1".into(),
                    protocol: crate::registry::PROTOCOL.into(),
                    job_id: job.job_id.clone(),
                    attempt_id: attempt.to_string(),
                    worker_id: w.id.id.clone(),
                    model_digest: job.model_digest.clone(),
                    execution_plan_digest: w.plan_digest(),
                    weight_shard_digests: shards,
                    input_checkpoint_digest: format!("blake3:{}", in_hasher.finalize().to_hex()),
                    output_checkpoint_digest: claimed,
                    operation: opname,
                    partition: format!("slot {} piece {}..{}", job.slot, job.piece[0], job.piece[1]),
                    request_index: req_idx - 1,
                    nonce,
                    status: "completed".into(),
                };
                let ts = Instant::now();
                receipt = w.receipt_compact(r)?;
                sign_ns = ts.elapsed().as_nanos() as u64;
            }
            let mut body = Vec::with_capacity(16 + sec.len() + receipt.len() + 72);
            body.extend_from_slice(&secs.to_bits().to_le_bytes());
            w_u32(&mut body, 1)?;
            body.extend_from_slice(&sec);
            w_u32(&mut body, receipt.len() as u32)?;
            body.extend_from_slice(&receipt);
            if let Some(w) = vw.as_ref() {
                let load_ns = (w.rstats.load_s * 1e9).round().max(0.0) as u64;
                for v in [
                    sign_ns,
                    w.rstats.loads as u64,
                    w.rstats.evictions as u64,
                    w.rstats.resident_bytes,
                    w.rstats.reloads as u64,
                    w.rstats.resident_reuses as u64,
                    load_ns,
                    w.rstats.packed_hits as u64,
                    w.rstats.packed_writes as u64,
                ] {
                    body.extend_from_slice(&v.to_le_bytes());
                }
            }
            send_frame(&mut wr, TAG_COMPUTE, &body)?;
            continue;
        }
        if layer == TEE_ATTEST_CMD {
            let mut challenge_nonce = [0u8; 16];
            rd.read_exact(&mut challenge_nonce)?;
            let wid = vw.as_ref().map(|w| &w.id);
            match crate::tee::build_attestation_response(&challenge_nonce, &ident.public, wid) {
                Ok(body) => send_frame(&mut wr, TAG_TEE_ATTEST, &body)?,
                Err(e) => send_frame(&mut wr, TAG_ERROR, format!("{e:#}").as_bytes())?,
            }
            continue;
        }
        if layer == TEE_INFER_CMD {
            let req_len = r_u32(&mut rd)? as usize;
            ensure!(req_len <= (1 << 22), "TEE_INFER_CMD payload too large");
            let mut req_json = vec![0u8; req_len];
            rd.read_exact(&mut req_json)?;
            let wid = vw.as_ref().map(|w| &w.id);
            let mut stream_err: Option<anyhow::Error> = None;
            let res = crate::tee::handle_tee_infer(&req_json, wid, compute_pool, &mut |chunk| {
                if let Err(e) = send_frame(&mut wr, TAG_TEE_TOKEN, chunk.as_bytes()) {
                    stream_err = Some(e);
                    anyhow::bail!("TEE token stream closed");
                }
                Ok(())
            });
            if let Some(e) = stream_err {
                return Err(e);
            }
            match res {
                Ok(done_body) => send_frame(&mut wr, TAG_TEE_DONE, &done_body)?,
                Err(e) => send_frame(&mut wr, TAG_ERROR, format!("{e:#}").as_bytes())?,
            }
            continue;
        }
        if layer == TEE_SHARD_CMD {
            let req_len = r_u32(&mut rd)? as usize;
            ensure!(req_len <= (64 << 20), "TEE_SHARD_CMD payload too large");
            let mut req_json = vec![0u8; req_len];
            rd.read_exact(&mut req_json)?;
            let wid = vw.as_ref().map(|w| &w.id);
            match crate::tee::handle_tee_shard(&req_json, wid, compute_pool, &mut tee_shard_kv) {
                Ok(out_body) => send_frame(&mut wr, TAG_TEE_SHARD_OUT, &out_body)?,
                Err(e) => send_frame(&mut wr, TAG_ERROR, format!("{e:#}").as_bytes())?,
            }
            continue;
        }
        ensure!(loaded, "no model piece loaded");
        let layer = layer as usize;
        let op = r_u32(&mut rd)? as usize;
        let n = r_u32(&mut rd)? as usize;
        let raw_nvec = r_u32(&mut rd)?;
        let has_sparse = (raw_nvec & SPARSE_NVEC_FLAG) != 0;
        let nvec = (raw_nvec & !SPARSE_NVEC_FLAG) as usize; // 1 = values only, 2 = values + MAC'd values
        let t0 = Instant::now();
        ensure!((1..=2).contains(&nvec), "bad vector count");
        // value shares and MAC'd shares are processed as one batch: each weight is read once
        let mut all = Vec::new();
        // Streaming BLAKE3 digest of the request exactly as received (header + share section +
        // optional sparse descriptor): its digest goes in the receipt so receipts cryptographically
        // bind selected expert ranges with zero intermediate buffer allocation.
        let mut in_hasher = blake3::Hasher::new();
        for v in [layer as u32, op as u32, n as u32, raw_nvec] {
            in_hasher.update(&v.to_le_bytes());
        }
        let mut sparse: Option<crate::worker::SparseSelection> = None;
        {
            let mut rr = HashRecorder { inner: &mut rd, hasher: &mut in_hasher };
            for _ in 0..nvec {
                let mut kind = [0u8; 1];
                rr.read_exact(&mut kind)?;
                let s = match kind[0] {
                    0 => r_vec(&mut rr, 1 << 26)?,
                    2 => r_vec61_buf(&mut rr, 1 << 26, &mut vec61_scratch)?,
                    1 => {
                        let mut seed = [0u8; 32];
                        rr.read_exact(&mut seed)?;
                        let len = r_u32(&mut rr)? as usize;
                        ensure!(len <= 1 << 26, "share too long");
                        expand_seed(seed, len)
                    }
                    _ => bail!("bad share encoding"),
                };
                ensure!(s.iter().all(|v| *v < P), "malformed share");
                all.extend(s);
            }
            if has_sparse {
                let mut axis = [0u8; 1];
                rr.read_exact(&mut axis)?;
                sparse = Some(match axis[0] {
                    1 | 2 => {
                        let nranges = r_u32(&mut rr)? as usize;
                        ensure!(nranges <= 4096, "bad sparse range count {nranges}");
                        let mut ranges = Vec::with_capacity(nranges);
                        for _ in 0..nranges {
                            let a = r_u32(&mut rr)? as usize;
                            let b = r_u32(&mut rr)? as usize;
                            ranges.push([a, b]);
                        }
                        if axis[0] == 1 {
                            crate::worker::SparseSelection::Rows(ranges)
                        } else {
                            crate::worker::SparseSelection::Cols(ranges)
                        }
                    }
                    3 | 4 => {
                        let ntok = r_u32(&mut rr)? as usize;
                        ensure!(ntok == n && (1..=4096).contains(&ntok), "bad sparse token count {ntok}");
                        let mut tok_ranges = Vec::with_capacity(ntok);
                        for _ in 0..ntok {
                            let nranges = r_u32(&mut rr)? as usize;
                            ensure!(nranges <= 4096, "bad sparse range count {nranges}");
                            let mut ranges = Vec::with_capacity(nranges);
                            for _ in 0..nranges {
                                let a = r_u32(&mut rr)? as usize;
                                let b = r_u32(&mut rr)? as usize;
                                ranges.push([a, b]);
                            }
                            tok_ranges.push(ranges);
                        }
                        if axis[0] == 3 {
                            crate::worker::SparseSelection::TokenRows(tok_ranges)
                        } else {
                            crate::worker::SparseSelection::TokenCols(tok_ranges)
                        }
                    }
                    other => bail!("bad sparse axis {other}"),
                });
            }
        }
        #[cfg(unix)]
        let mask_seed = if relay.is_some() {
            let mut f = [0u8; 1];
            rd.read_exact(&mut f)?;
            if f[0] == 1 {
                let mut sd = [0u8; 32];
                rd.read_exact(&mut sd)?;
                Some(sd)
            } else {
                None
            }
        } else {
            None
        };
        // reply mode (full / compact λ-weighted / hold as a hot spare)
        let mut mb = [0u8; 1];
        rd.read_exact(&mut mb)?;
        let mode = mb[0];
        if let Some(b) = deferred.take() {
            // a later request has arrived, so the held reply's round completed without it: it is
            // stale by construction, and it reaches the client while the session still runs
            send_frame(&mut wr, TAG_COMPUTE, &b)?;
        }
        let (lam, ck, cc) = if mode == REPLY_COMPACT {
            let mut b = [0u8; 10];
            rd.read_exact(&mut b)?;
            let lam = u64::from_le_bytes(b[..8].try_into().unwrap());
            let (k, c) = (b[8] as u32, b[9] as u32);
            ensure!(lam < P && k >= 2 && k <= 59 && c >= 2 && k + c <= 64, "bad compact request");
            (lam, k, c)
        } else {
            ensure!([REPLY_FULL64, REPLY_HOLD, REPLY_FULL61].contains(&mode), "bad reply mode");
            (0, 0, 0)
        };
        // verified-mode extension: attempt id + fresh nonce from the coordinator
        let mut eb = [0u8; 1];
        rd.read_exact(&mut eb)?;
        let ext = if eb[0] == 1 {
            let mut b = [0u8; 24];
            rd.read_exact(&mut b)?;
            Some((u64::from_le_bytes(b[..8].try_into().unwrap()), crate::registry::hex(&b[8..24])))
        } else {
            None
        };
        let (y, vmeta) = on_compute_pool(compute_pool, || {
            match vw.as_mut().filter(|w| w.job.is_some()) {
                Some(w) => w.apply_op_sparse(layer, op, &all, n * nvec, sparse.as_ref())
                    .map(|(y, shards, opname)| (y, Some((shards, opname)))),
                None => apply_op_sparse(&mats, nl, layer, op, &all, n * nvec, sparse.as_ref()).map(|y| (y, None)),
            }
        })?;
        let per = y.len() / nvec;
        let mut outs: Vec<Vec<u64>> = if per == 0 {
            vec![Vec::new(); nvec]
        } else {
            y.chunks(per).map(|c| c.to_vec()).collect()
        };
        let secs = t0.elapsed().as_secs_f64();
        let honest_outs = if malicious.as_deref() == Some("forge-meta") { outs.clone() } else { Vec::new() };
        match malicious.as_deref() {
            // tamper-from-N: honest for the first N replies, then a wrong output share (tests)
            Some(m) if m.strip_prefix("tamper-from-").and_then(|k| k.parse::<usize>().ok()).is_some_and(|k| TAMPER_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= k) => {
                if !outs[0].is_empty() {
                    outs[0][0] = add(outs[0][0], 12345);
                }
            }
            // tamper: wrong output share; forge-meta: same, but the receipt claims the honest output
            Some("tamper") | Some("forge-meta") => {
                if !outs[0].is_empty() {
                    outs[0][0] = add(outs[0][0], 12345);
                }
            }
            Some("linear") => {
                // consistently apply a WRONG linear map (2·W) to value and MAC shares alike
                for o in outs.iter_mut() {
                    for v in o.iter_mut() {
                        *v = add(*v, *v);
                    }
                }
            }
            Some("tamper-both") => {
                // consistent tamper on value and MAC shares without knowing α: still caught
                if !outs[0].is_empty() {
                    outs[0][0] = add(outs[0][0], 1 << 30);
                }
                if outs.len() > 1 && !outs[1].is_empty() {
                    outs[1][0] = add(outs[1][0], 1 << 30);
                }
            }
            Some("replay") => {
                // return a stale output of the same op type (e.g. the previous layer's)
                if let Some(l) = last.get(&(op, n)) {
                    if l.len() == outs[0].len() {
                        outs[0] = l.clone();
                    }
                }
            }
            _ => {}
        }
        if malicious.as_deref() == Some("replay") {
            last.insert((op, n), outs[0].clone());
        }
        let _ = id;
        if let Some(k) = malicious.as_deref().and_then(|m| m.strip_prefix("die-after-")).and_then(|k| k.parse::<usize>().ok()) {
            if DIE_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1 >= k {
                // the machine went away mid-session (tests): drop the link without a reply
                bail!("injected departure (die-after-{k})");
            }
        }
        if malicious.as_deref() == Some("slow") {
            // straggler: a consumer machine that is busy / throttled / on a bad link
            let ms = std::env::var("LATENT0_SLOW_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
            std::thread::sleep(Duration::from_millis(ms));
        }
        if malicious.as_deref() == Some("slow-once") && !SLOW_ONCE_DONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
            // one reply held far past its lease: the worker is replaced first, and this reply
            // then arrives late on the abandoned link however loaded the machine is (tests)
            let ms = std::env::var("LATENT0_SLOW_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
            std::thread::sleep(Duration::from_millis(ms));
        }
        #[cfg(unix)]
        if let Some(dir) = &relay {
            // add the masked running sum from the previous party
            if id > 0 {
                if prev.is_none() {
                    let (c, _) = listener.as_ref().unwrap().accept()?;
                    prev = Some(BufReader::with_capacity(1 << 20, c));
                }
                let pr = prev.as_mut().unwrap();
                for o in outs.iter_mut() {
                    let v = r_vec(pr, 1 << 26)?;
                    ensure!(v.len() == o.len(), "relay length mismatch");
                    for (a, b) in o.iter_mut().zip(v) {
                        *a = add(*a, b);
                    }
                }
            }
            if id + 1 < relay_n {
                // mask with r_i (seed known only to the client and this party) and pass on
                let sd = mask_seed.context("relay party needs a mask seed")?;
                let total: usize = outs.iter().map(|o| o.len()).sum();
                let m = expand_seed(sd, total);
                let mut k = 0;
                for o in outs.iter_mut() {
                    for a in o.iter_mut() {
                        *a = add(*a, m[k]);
                        k += 1;
                    }
                }
                if next.is_none() {
                    let p = dir.join(format!("relay-{}.sock", id + 1));
                    let t0 = Instant::now();
                    let c = loop {
                        match std::os::unix::net::UnixStream::connect(&p) {
                            Ok(c) => break c,
                            Err(_) if t0.elapsed() < Duration::from_secs(60) => std::thread::sleep(Duration::from_millis(20)),
                            Err(e) => return Err(e.into()),
                        }
                    };
                    next = Some(BufWriter::with_capacity(1 << 20, c));
                }
                let nx = next.as_mut().unwrap();
                for o in &outs {
                    w_vec(nx, o)?;
                }
                nx.flush()?;
                outs.clear(); // only an acknowledgement goes to the client
            }
        }
        req_idx += 1;
        let encode_outs = |outs: &[Vec<u64>]| -> Result<Vec<u8>> {
            let mut sec = Vec::with_capacity(outs.iter().map(|o| o.len() * 6 + 8).sum::<usize>());
            for o in outs {
                match mode {
                    REPLY_COMPACT => {
                        sec.push(3);
                        w_u32(&mut sec, o.len() as u32)?;
                        sec.push(ck as u8);
                        sec.push(cc as u8);
                        // 4096 is a multiple of 8, so every full chunk packs into an exact whole
                        // number of bytes (`512 * (ck + cc)`), making parallel chunk encoding bit-exact.
                        if o.len() >= 8192 {
                            use rayon::prelude::*;
                            let parts: Vec<Vec<u8>> = o
                                .par_chunks(4096)
                                .map(|chunk| compact_encode(chunk, lam, ck, cc))
                                .collect();
                            for p in parts {
                                sec.extend_from_slice(&p);
                            }
                        } else {
                            sec.extend_from_slice(&compact_encode(o, lam, ck, cc));
                        }
                    }
                    REPLY_FULL61 | REPLY_HOLD => {
                        sec.push(2);
                        w_vec61(&mut sec, o)?;
                    }
                    _ => {
                        sec.push(0);
                        w_vec(&mut sec, o)?;
                    }
                }
            }
            Ok(sec)
        };
        let sec = if mode == REPLY_HOLD { Vec::new() } else { encode_outs(&outs)? };
        let n_outs = outs.len() as u32;
        last_full = Some((req_idx - 1, outs));
        // signed execution receipt (attribution only: the client verifies the arithmetic itself)
        let mut receipt = Vec::new();
        let mut sign_ns = 0u64;
        if let (Some(w), Some((attempt, nonce)), Some((shards, opname))) = (vw.as_mut(), ext, vmeta) {
            let job = w.job.clone().unwrap();
            let claimed = if honest_outs.is_empty() { crate::registry::round_digest_str(&sec) } else { crate::registry::round_digest_str(&encode_outs(&honest_outs)?) };
            let r = crate::verify::Receipt {
                schema: "latent0.receipt.v1".into(),
                protocol: crate::registry::PROTOCOL.into(),
                job_id: job.job_id.clone(),
                attempt_id: attempt.to_string(),
                worker_id: w.id.id.clone(),
                model_digest: job.model_digest.clone(),
                execution_plan_digest: w.plan_digest(),
                weight_shard_digests: shards,
                input_checkpoint_digest: format!("blake3:{}", in_hasher.finalize().to_hex()),
                output_checkpoint_digest: claimed,
                operation: opname,
                partition: format!("slot {} piece {}..{}", job.slot, job.piece[0], job.piece[1]),
                request_index: req_idx - 1,
                nonce,
                status: "completed".into(),
            };
            last_meta = Some(r.clone());
            if mode != REPLY_HOLD {
                let ts = Instant::now();
                receipt = w.receipt(r)?;
                sign_ns = ts.elapsed().as_nanos() as u64;
            }
        }
        if mode == REPLY_HOLD {
            continue;
        }
        let mut body = Vec::with_capacity(16 + sec.len() + receipt.len() + 40);
        body.extend_from_slice(&secs.to_bits().to_le_bytes());
        w_u32(&mut body, n_outs)?;
        body.extend_from_slice(&sec);
        w_u32(&mut body, receipt.len() as u32)?;
        body.extend_from_slice(&receipt);
        if let Some(w) = vw.as_ref() {
            let load_ns = (w.rstats.load_s * 1e9).round().max(0.0) as u64;
            for v in [
                sign_ns,
                w.rstats.loads as u64,
                w.rstats.evictions as u64,
                w.rstats.resident_bytes,
                w.rstats.reloads as u64,
                w.rstats.resident_reuses as u64,
                load_ns,
                w.rstats.packed_hits as u64,
                w.rstats.packed_writes as u64,
            ] {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        if malicious.as_deref() == Some("stale-once") && !STALE_ONCE_DONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
            deferred = Some(body);
            continue;
        }
        send_frame(&mut wr, TAG_COMPUTE, &body)?;
    }
    Ok(())
}

#[cfg(test)]
mod departure_tests {
    #[test]
    fn departure_kinds_come_from_fixed_reason_prefixes() {
        assert_eq!(super::departure_kind("failed verification (Freivalds / receipt)"), "verification");
        assert_eq!(super::departure_kind("worker process exited"), "exited");
        assert_eq!(super::departure_kind("worker process exited during job setup"), "exited");
        assert_eq!(super::departure_kind("unresponsive: missed the lease deadline 1x"), "unresponsive");
        // worker-influenced text (ledger messages with labels) never decides the class
        assert_eq!(super::departure_kind("not admissible: exposure policy: freivalds-op (operator failed verification)"), "policy");
    }
}

#[cfg(test)]
mod freivalds_vector_tests {
    use super::*;

    /// Every session gets its own secret vectors: sets handed out by the cached-kernel path
    /// (spare or freshly computed) are never repeated.
    #[test]
    fn fresh_freivalds_sets_are_never_reused() {
        use rand::RngExt;
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(11);
        let mut mat = |rows: usize, cols: usize| {
            let w: Vec<f32> = (0..rows * cols).map(|_| rng.random_range(-1.0f32..1.0)).collect();
            QMatrix::new_rows16(&w, rows, cols).unwrap()
        };
        let layer: Vec<QMatrix> = vec![mat(12, 8), mat(8, 8), mat(16, 8), mat(8, 8)];
        let mats = vec![layer, vec![mat(20, 8)]];
        let k = Arc::new(CachedKernel {
            key: "test-kernel-fresh-fv".into(),
            nl: 1,
            moe: None,
            wfrac: Vec::new(),
            row_fracs: Vec::new(),
            wbs: Vec::new(),
            deltas: Vec::new(),
            norms: Vec::new(),
            mats: Some(mats),
            source: None,
            pool: None,
        });
        let mut seen: Vec<Vec<u64>> = Vec::new();
        for _ in 0..6 {
            let set = take_fresh_freivalds(&k).unwrap();
            assert_eq!(set.len(), 5, "4 layer ops + LM head");
            let (r, v) = &set[&(0, 0)];
            assert_eq!(*v, rt_q(&k.mats.as_ref().unwrap()[0][0], r), "v = r^T W");
            assert!(!seen.contains(r), "a Freivalds vector set was handed out twice");
            seen.push(r.clone());
            std::thread::sleep(std::time::Duration::from_millis(20)); // let a spare land
        }
    }

    #[test]
    fn row_major_rt_q_matches_reference_for_both_weight_layouts() {
        use rand::RngExt;
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(7);
        for (rows, cols) in [(3, 5), (37, 300), (600, 513)] {
            let w: Vec<f32> = (0..rows * cols).map(|_| rng.random_range(-2.0f32..2.0)).collect();
            for q in [QMatrix::new(&w, rows, cols).unwrap(), QMatrix::new_rows16(&w, rows, cols).unwrap()] {
                let mut r = rand_vec(&mut rng, rows);
                r[0] = P - 1; // extreme field element
                assert_eq!(rt_q(&q, &r), rt_q_reference(&q, &r));
                // Multi-set single-DRAM-read batch (incl. 16-set & 32-set L1-blocked paths)
                // must match single-set reference bit-for-bit.
                for nsets in [4usize, 16, 32] {
                    let rs: Vec<Vec<u64>> = (0..nsets)
                        .map(|k| {
                            let mut rk = rand_vec(&mut rng, rows);
                            rk[k % rows] = P - 1;
                            rk
                        })
                        .collect();
                    let batched = rt_q_batch(&q, &rs);
                    assert_eq!(batched.len(), rs.len());
                    for (rk, vk) in rs.iter().zip(&batched) {
                        assert_eq!(vk, &rt_q_reference(&q, rk));
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_rt_q_batch_scaling_1_to_32_sets() {
        // Real 7B MLP-sized i16 matrix: 18944 x 3584 (135.8 MB weights)
        let (rows, cols) = (18_944usize, 3_584usize);
        let w16: Vec<i16> = (0..rows * cols).map(|i| ((i.wrapping_mul(37) % 2000) as i16) - 1000).collect();
        let q = QMatrix {
            rows,
            cols,
            frac: 12,
            w: Vec::new(),
            w16: latent0_kernel::W16::from(w16),
            q4: None,
            row_frac: Some(vec![12; rows]),
            align_delta: None,
            accel: Default::default(),
        };
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(42);
        let all_rs: Vec<Vec<u64>> = (0..32).map(|_| rand_vec(&mut rng, rows)).collect();
        // Baseline: sequential rt_q x 8
        let t_seq = Instant::now();
        for r in &all_rs[..8] {
            let _ = rt_q(&q, r);
        }
        let seq8_ms = t_seq.elapsed().as_secs_f64() * 1e3;
        println!("matrix={}x{} ({:.1} MB i16) | sequential 8x rt_q: {:.1} ms ({:.1} ms/set)", rows, cols, (rows * cols * 2) as f64 / 1e6, seq8_ms, seq8_ms / 8.0);
        for n in [1usize, 2, 8, 16, 32] {
            let t = Instant::now();
            let out = rt_q_batch(&q, &all_rs[..n]);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(out.len(), n);
            println!("  rt_q_batch(N={:>2}): {:>7.1} ms total | {:>5.1} ms/set | {:.2}x vs seq", n, ms, ms / n as f64, (seq8_ms / 8.0) / (ms / n as f64));
        }
    }
}

#[cfg(test)]
mod remote_worker_link_tests {
    use super::*;

    #[test]
    fn remote_websocket_worker_uses_pinned_legacy_noise_stream() {
        let identity = crate::channel::generate_identity().unwrap();
        let public_key = identity.public;
        let identity_file = std::env::temp_dir().join(format!(
            "latent0-worker-noise-{}-{}.bin",
            std::process::id(),
            rand::random::<u64>()
        ));
        crate::channel::save_identity(&identity_file, &identity).unwrap();
        drop(identity);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server_identity_file = identity_file.clone();
        let server = std::thread::spawn(move || {
            let identity = crate::channel::load_identity(&server_identity_file).unwrap();
            let (mut reader, mut writer) =
                latent0_proto::byte_stream::accept_noise_websocket_blocking(
                    listener,
                    &latent0_proto::noise::NoiseIdentity::load_from(&server_identity_file).unwrap(),
                )
                .unwrap();
            writer
                .send_control(latent0_proto::Control::Hello {
                    identity: crate::registry::hex(&public_key),
                    capabilities: vec!["secret-sharing".into()],
                    max_memory_bytes: 0,
                })
                .unwrap();
            let state = crate::channel::accept(&mut reader, &mut writer, &identity).unwrap();
            let (mut reader, mut writer) = crate::channel::wrap(reader, writer, Some(state));
            let mut request = [0; 4];
            reader.read_exact(&mut request).unwrap();
            writer.write_all(b"PONG").unwrap();
            writer.flush().unwrap();
            request
        });

        let endpoint = latent0_client::WorkerEndpoint {
            url: format!("ws://{address}/worker/0"),
            identity_key: public_key,
        };
        let (mut reader, mut writer) = connect_remote_worker(&endpoint).unwrap();
        writer.write_all(b"PING").unwrap();
        writer.flush().unwrap();
        let mut response = [0; 4];
        reader.read_exact(&mut response).unwrap();
        assert_eq!(&response, b"PONG");
        assert_eq!(&server.join().unwrap(), b"PING");
        let _ = std::fs::remove_file(identity_file);
    }

    #[test]
    fn remote_websocket_rejects_an_unpinned_worker_identity() {
        let identity = crate::channel::generate_identity().unwrap();
        let identity_file = std::env::temp_dir().join(format!(
            "latent0-worker-noise-wrong-pin-{}-{}.bin",
            std::process::id(),
            rand::random::<u64>()
        ));
        crate::channel::save_identity(&identity_file, &identity).unwrap();
        let server_identity_file = identity_file.clone();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let identity = latent0_proto::noise::NoiseIdentity::load_from(&server_identity_file).unwrap();
            assert!(latent0_proto::byte_stream::accept_noise_websocket_blocking(listener, &identity).is_err());
        });
        let endpoint = latent0_client::WorkerEndpoint {
            url: format!("ws://{address}/worker/0"),
            identity_key: crate::channel::generate_identity().unwrap().public,
        };
        let error = match connect_remote_worker(&endpoint) {
            Ok(_) => panic!("unexpected identity was accepted"),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains(&endpoint.url), "{error:#}");
        server.join().unwrap();
        let _ = std::fs::remove_file(identity_file);
    }
}

static SLOW_ONCE_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static STALE_ONCE_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DIE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct Tee<R: Read> {
    inner: R,
    out: std::fs::File,
}
impl<R: Read> Read for Tee<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.out.write_all(&buf[..n])?;
        Ok(n)
    }
}

// ------------------------------------------------------------------ client side

/// Expected receipt fields published by the main thread right before `link.send`, allowing the
/// per-party reader thread to verify Ed25519 signatures in parallel across parties without
/// waking rayon threads on the client VM.
#[derive(Clone)]
struct ReaderVerifyTask {
    seq: u64,
    worker_key: ed25519_dalek::VerifyingKey,
    job_id: String,
    attempt_id: String,
    model_digest: String,
    plan_digest: String,
    shard_digests: Vec<String>,
    input_digest: String,
    operation: String,
    nonce: String,
}

type ReaderVerifySlot = std::sync::Arc<std::sync::Mutex<Option<ReaderVerifyTask>>>;

/// A frame from worker process `k`; `seq` numbers its TAG_COMPUTE frames (u64::MAX otherwise).
pub struct Frame {
    /// unique id of the worker process that sent it (replacements get new ids)
    pub uid: u64,
    pub k: usize,
    pub seq: u64,
    pub tag: u8,
    pub body: Vec<u8>,
    pub body_len: usize,
    /// Pre-parsed TAG_COMPUTE reply (unpack + output SHA-256) computed on the per-party reader thread
    /// so all parties deserialize in parallel and overlapped with network arrival.
    pub parsed: Option<(Result<Reply, String>, f64)>,
    /// Pre-verified Ed25519 receipt result computed on the per-party reader thread (3× parallel,
    /// overlapped with network arrival, zero rayon spin-wait on client).
    pub rcpt_verified: Option<(Result<(), String>, f64)>,
    /// Wall-clock time when the reader thread finished reading & parsing this frame off the wire.
    pub recv_at: Instant,
}

#[derive(Clone)]
enum WireShare {
    Full(Vec<u64>),
    Seed([u8; 32], usize),
}

struct Party {
    /// unique process id (frames of a replaced process are recognised as stale)
    uid: u64,
    /// verified identity (HELLO), verified mode only
    worker: Option<WorkerInfo>,
    link: Box<dyn WorkerLink>,
    /// replies (TAG_COMPUTE frames) expected so far = next reply's sequence number
    sent: u64,
    /// compute requests sent (the party's own request index, used by FETCH)
    reqs: u64,
    /// pinned Noise identity key (hex) of a remote worker: the identity the scheduler assigned,
    /// authenticated by the link handshake (not a self-declared label)
    endpoint_key: Option<String>,
    /// next expected receipt for parallel reader-thread Ed25519 verification
    reader_verify: ReaderVerifySlot,
}

/// Native lifecycle boundary for a worker connection. The session scheduler depends on
/// framed sends and lifecycle operations, while the experimental adapter owns stdio and
/// the child process. A future remote link can implement the same contract without giving
/// scheduling code direct access to process handles.
trait WorkerLink: Send {
    fn send(&self, message: Option<Vec<u8>>);
    fn process_id(&self) -> Option<u32>;
    fn is_closed(&mut self) -> Result<bool>;
    fn close(&mut self) -> Result<()>;
    fn wait_closed(&mut self) -> Result<()>;
}

struct StdioWorkerLink {
    child: Option<std::process::Child>,
    tx: std::sync::mpsc::Sender<Option<Vec<u8>>>,
    closed: std::sync::mpsc::Receiver<()>,
    closed_seen: bool,
}

impl WorkerLink for StdioWorkerLink {
    fn send(&self, message: Option<Vec<u8>>) {
        let _ = self.tx.send(message);
    }

    fn process_id(&self) -> Option<u32> {
        self.child.as_ref().map(std::process::Child::id)
    }

    fn is_closed(&mut self) -> Result<bool> {
        match &mut self.child {
            Some(child) => Ok(child.try_wait()?.is_some()),
            None => {
                self.closed_seen |= self.closed.try_recv().is_ok();
                Ok(self.closed_seen)
            }
        }
    }

    fn close(&mut self) -> Result<()> {
        if let Some(child) = &mut self.child {
            if child.try_wait()?.is_none() {
                child.kill()?;
            }
        } else {
            let _ = self.tx.send(None);
        }
        Ok(())
    }

    fn wait_closed(&mut self) -> Result<()> {
        if let Some(child) = &mut self.child {
            let _ = child.wait()?;
        } else {
            let _ = self.closed.recv();
            self.closed_seen = true;
        }
        Ok(())
    }
}

/// Concatenate per-slice reply vectors (token-major, `n` tokens) into full `rows`-long
/// vectors. Every slice must use the same encoding (compact `k`/`c`, or full).
fn merge_slices(parts: Vec<Vec<OutVec>>, ranges: &[(usize, usize)], rows: usize, n: usize) -> Option<Vec<OutVec>> {
    let nv = parts.first()?.len();
    if parts.iter().any(|p| p.len() != nv) {
        return None;
    }
    let mut out = Vec::with_capacity(nv);
    for vi in 0..nv {
        let mut full = vec![0u64; n * rows];
        let mut kind: Option<(Option<(u32, u32)>, ())> = None;
        for (j, p) in parts.iter().enumerate() {
            let (a, b) = ranges[j];
            let unpacked_tmp: Vec<u64>;
            let (enc, vals): (Option<(u32, u32)>, &[u64]) = match &p[vi] {
                OutVec::Full(v) => (None, v.as_slice()),
                OutVec::Compact { k, c, vals } => (Some((*k, *c)), vals.as_slice()),
                OutVec::CompactPacked { k, c, len, buf, off, nbytes } => {
                    unpacked_tmp = unpack_fixed(&buf[*off..*off + *nbytes], *k + *c, *len).ok()?;
                    (Some((*k, *c)), unpacked_tmp.as_slice())
                }
                OutVec::Ring32(_) => return None,
            };
            match &kind {
                None => kind = Some((enc, ())),
                Some((e, _)) if *e != enc => return None,
                _ => {}
            }
            if vals.len() != n * (b - a) {
                return None;
            }
            for t in 0..n {
                full[t * rows + a..t * rows + b].copy_from_slice(&vals[t * (b - a)..(t + 1) * (b - a)]);
            }
        }
        out.push(match kind?.0 {
            None => OutVec::Full(full),
            Some((k, c)) => OutVec::Compact { k, c, vals: full },
        });
    }
    Some(out)
}

fn encode_sparse_selection(sel: &crate::worker::SparseSelection) -> Result<Vec<u8>> {
    let mut sb = Vec::with_capacity(256);
    match sel {
        crate::worker::SparseSelection::Rows(ranges) => {
            sb.push(1);
            w_u32(&mut sb, ranges.len() as u32)?;
            for &[a, b] in ranges {
                w_u32(&mut sb, a as u32)?;
                w_u32(&mut sb, b as u32)?;
            }
        }
        crate::worker::SparseSelection::Cols(ranges) => {
            sb.push(2);
            w_u32(&mut sb, ranges.len() as u32)?;
            for &[a, b] in ranges {
                w_u32(&mut sb, a as u32)?;
                w_u32(&mut sb, b as u32)?;
            }
        }
        crate::worker::SparseSelection::TokenRows(tok_ranges) => {
            sb.push(3);
            w_u32(&mut sb, tok_ranges.len() as u32)?;
            for ranges in tok_ranges {
                w_u32(&mut sb, ranges.len() as u32)?;
                for &[a, b] in ranges {
                    w_u32(&mut sb, a as u32)?;
                    w_u32(&mut sb, b as u32)?;
                }
            }
        }
        crate::worker::SparseSelection::TokenCols(tok_ranges) => {
            sb.push(4);
            w_u32(&mut sb, tok_ranges.len() as u32)?;
            for ranges in tok_ranges {
                w_u32(&mut sb, ranges.len() as u32)?;
                for &[a, b] in ranges {
                    w_u32(&mut sb, a as u32)?;
                    w_u32(&mut sb, b as u32)?;
                }
            }
        }
    }
    Ok(sb)
}

/// Expert-parallel slicing plan for one Sparse-MoE round (`r_sl > 1`).
/// - For `gu` (`is_rows == true`): experts are partitioned by `moe_expert_slice(layer, e, ne, r_sl)`
///   across slices; each slice computes its owned experts' output rows and `gu_scatter` maps them
///   back into `[n * out_rows]` (works for both `Compact` and `Full` replies).
/// - For `down` (`is_rows == false`): each slice receives ONLY its owned experts' input columns
///   (`down_gather` maps each slice's compact input back into `[n * cols]`) and returns a `Full`
///   partial sum of length `n * rows` which `recv_round` sums mod `P`.
struct SparseSlicePlan {
    is_rows: bool,
    selections: Vec<crate::worker::SparseSelection>,
    sparse_bytes: Vec<Vec<u8>>,
    expected_out_lens: Vec<usize>,
    /// For `gu`: per slice `j`, list of `(src_off, dst_off, len)` segments into `[n * out_rows]`.
    gu_scatter: Vec<Vec<(usize, usize, usize)>>,
    /// For `down`: per slice `j`, list of `(slice_off, full_off, len)` segments mapping `flat_j` <-> `flat`.
    down_gather: Vec<Vec<(usize, usize, usize)>>,
    /// For `down`: per slice `j`, total compact input elements `flat_j.len()`.
    down_in_lens: Vec<usize>,
}

fn build_sparse_slice_plan(
    sr: &SparseRound,
    layer: usize,
    moe: latent0::model::Moe,
    r_sl: usize,
    gu_half: usize,
    n: usize,
    out_rows: usize,
    cols: usize,
) -> Result<SparseSlicePlan> {
    let ei = moe.expert_inter;
    let ne = moe.experts;
    let routed_end = ne * ei;
    let owner_of_gu_row = |r: usize| -> usize {
        let local = if r >= gu_half { r - gu_half } else { r };
        let e = if local < routed_end { local / ei } else { ne };
        crate::registry::slices::moe_expert_slice(layer, e, ne, r_sl)
    };
    let owner_of_down_col = |c: usize| -> usize {
        let e = if c < routed_end { c / ei } else { ne };
        crate::registry::slices::moe_expert_slice(layer, e, ne, r_sl)
    };
    let split_ranges = |ranges: &[[usize; 2]], is_gu: bool| -> Vec<Vec<([usize; 2], usize)>> {
        // Returns per slice `j`: Vec<(sub_range, dst_offset_within_token)>
        let mut per_slice: Vec<Vec<([usize; 2], usize)>> = vec![Vec::new(); r_sl];
        let mut tok_off = 0usize;
        for &[a, b] in ranges {
            let mut cur = a;
            while cur < b {
                let (owner, seg_end) = if is_gu {
                    let half_off = if cur >= gu_half { gu_half } else { 0 };
                    let local = cur - half_off;
                    if local < routed_end {
                        let e = local / ei;
                        let end = b.min(half_off + (e + 1) * ei);
                        (crate::registry::slices::moe_expert_slice(layer, e, ne, r_sl), end)
                    } else {
                        let end = b.min(half_off + gu_half);
                        (crate::registry::slices::moe_expert_slice(layer, ne, ne, r_sl), end)
                    }
                } else if cur < routed_end {
                    let e = cur / ei;
                    let end = b.min((e + 1) * ei);
                    (crate::registry::slices::moe_expert_slice(layer, e, ne, r_sl), end)
                } else {
                    (crate::registry::slices::moe_expert_slice(layer, ne, ne, r_sl), b)
                };
                let _ = (owner_of_gu_row, owner_of_down_col);
                let len = seg_end - cur;
                per_slice[owner].push(([cur, seg_end], tok_off));
                tok_off += len;
                cur = seg_end;
            }
        }
        per_slice
    };

    let mut selections = Vec::with_capacity(r_sl);
    let mut sparse_bytes = Vec::with_capacity(r_sl);
    let mut expected_out_lens = vec![0usize; r_sl];
    let mut gu_scatter = vec![Vec::new(); r_sl];
    let mut down_gather = vec![Vec::new(); r_sl];
    let mut down_in_lens = vec![0usize; r_sl];
    let is_rows = sr.selection.is_rows();

    match &sr.selection {
        crate::worker::SparseSelection::Rows(ranges) => {
            let per = split_ranges(ranges, true);
            for j in 0..r_sl {
                let rs: Vec<[usize; 2]> = per[j].iter().map(|&(r, _)| r).collect();
                let tok_len: usize = rs.iter().map(|[a, b]| b - a).sum();
                expected_out_lens[j] = n * tok_len;
                for t in 0..n {
                    let mut src_off = t * tok_len;
                    for &([a, b], tok_dst) in &per[j] {
                        let len = b - a;
                        gu_scatter[j].push((src_off, t * out_rows + tok_dst, len));
                        src_off += len;
                    }
                }
                let sel = crate::worker::SparseSelection::Rows(rs);
                sparse_bytes.push(encode_sparse_selection(&sel)?);
                selections.push(sel);
            }
        }
        crate::worker::SparseSelection::TokenRows(tok_ranges) => {
            let mut slice_toks: Vec<Vec<Vec<[usize; 2]>>> = vec![vec![Vec::new(); n]; r_sl];
            let mut src_cursors = vec![0usize; r_sl];
            for (t, ranges) in tok_ranges.iter().enumerate() {
                let per = split_ranges(ranges, true);
                for j in 0..r_sl {
                    for &([a, b], tok_dst) in &per[j] {
                        let len = b - a;
                        slice_toks[j][t].push([a, b]);
                        gu_scatter[j].push((src_cursors[j], t * out_rows + tok_dst, len));
                        src_cursors[j] += len;
                    }
                }
            }
            for j in 0..r_sl {
                expected_out_lens[j] = src_cursors[j];
                let sel = crate::worker::SparseSelection::TokenRows(std::mem::take(&mut slice_toks[j]));
                sparse_bytes.push(encode_sparse_selection(&sel)?);
                selections.push(sel);
            }
        }
        crate::worker::SparseSelection::Cols(ranges) => {
            let per = split_ranges(ranges, false);
            for j in 0..r_sl {
                let cs: Vec<[usize; 2]> = per[j].iter().map(|&(r, _)| r).collect();
                let tok_len: usize = cs.iter().map(|[a, b]| b - a).sum();
                down_in_lens[j] = n * tok_len;
                expected_out_lens[j] = n * out_rows;
                for t in 0..n {
                    let mut sl_off = t * tok_len;
                    for &([a, b], tok_src) in &per[j] {
                        let len = b - a;
                        down_gather[j].push((sl_off, t * cols + tok_src, len));
                        sl_off += len;
                    }
                }
                let sel = crate::worker::SparseSelection::Cols(cs);
                sparse_bytes.push(encode_sparse_selection(&sel)?);
                selections.push(sel);
            }
        }
        crate::worker::SparseSelection::TokenCols(tok_ranges) => {
            let mut slice_toks: Vec<Vec<Vec<[usize; 2]>>> = vec![vec![Vec::new(); n]; r_sl];
            let mut sl_cursors = vec![0usize; r_sl];
            for (t, ranges) in tok_ranges.iter().enumerate() {
                let per = split_ranges(ranges, false);
                for j in 0..r_sl {
                    for &([a, b], tok_src) in &per[j] {
                        let len = b - a;
                        slice_toks[j][t].push([a, b]);
                        down_gather[j].push((sl_cursors[j], t * cols + tok_src, len));
                        sl_cursors[j] += len;
                    }
                }
            }
            for j in 0..r_sl {
                down_in_lens[j] = sl_cursors[j];
                expected_out_lens[j] = n * out_rows;
                let sel = crate::worker::SparseSelection::TokenCols(std::mem::take(&mut slice_toks[j]));
                sparse_bytes.push(encode_sparse_selection(&sel)?);
                selections.push(sel);
            }
        }
    }

    Ok(SparseSlicePlan {
        is_rows,
        selections,
        sparse_bytes,
        expected_out_lens,
        gu_scatter,
        down_gather,
        down_in_lens,
    })
}

fn merge_sparse_gu_slices(
    parts: Vec<Vec<OutVec>>,
    scatter: &[Vec<(usize, usize, usize)>],
    expected_lens: &[usize],
    total_len: usize,
) -> Option<Vec<OutVec>> {
    let nv = parts.first()?.len();
    if parts.iter().any(|p| p.len() != nv) {
        return None;
    }
    let mut out = Vec::with_capacity(nv);
    for vi in 0..nv {
        let mut full = vec![0u64; total_len];
        let mut kind: Option<Option<(u32, u32)>> = None;
        for (j, p) in parts.iter().enumerate() {
            let unpacked_tmp: Vec<u64>;
            let (enc, vals): (Option<(u32, u32)>, &[u64]) = match &p[vi] {
                OutVec::Full(v) => (None, v.as_slice()),
                OutVec::Compact { k, c, vals } => (Some((*k, *c)), vals.as_slice()),
                OutVec::CompactPacked { k, c, len, buf, off, nbytes } => {
                    unpacked_tmp = if *len == 0 {
                        Vec::new()
                    } else {
                        unpack_fixed(&buf[*off..*off + *nbytes], *k + *c, *len).ok()?
                    };
                    (Some((*k, *c)), unpacked_tmp.as_slice())
                }
                OutVec::Ring32(_) => return None,
            };
            if vals.len() != expected_lens[j] {
                return None;
            }
            if !vals.is_empty() {
                match kind {
                    None => kind = Some(enc),
                    Some(e) if e != enc => return None,
                    _ => {}
                }
                for &(src_off, dst_off, len) in &scatter[j] {
                    full[dst_off..dst_off + len].copy_from_slice(&vals[src_off..src_off + len]);
                }
            }
        }
        out.push(match kind.unwrap_or(None) {
            None => OutVec::Full(full),
            Some((k, c)) => OutVec::Compact { k, c, vals: full },
        });
    }
    Some(out)
}

fn merge_sparse_down_slices(parts: Vec<Vec<OutVec>>, total_len: usize) -> Option<Vec<OutVec>> {
    let nv = parts.first()?.len();
    if nv == 0 || parts.iter().any(|p| p.len() != nv) {
        return None;
    }
    // Compact mode for sliced sparse `down`: each slice `j` of active party `i` returned
    // `compact_encode(λ_i · y_{i,j}, k, c)` with `c = compact_high_bits(active.len() * r_sl)`.
    // Pass all `r_sl` partial-sum compact streams directly to `compact_decode_packed` so
    // `Σ_{i,j} λ_i · y_{i,j} ≡ y (mod P)` reconstructs in one zero-copy pass!
    let is_compact = matches!(
        parts[0][0],
        OutVec::Compact { .. } | OutVec::CompactPacked { .. }
    );
    if is_compact {
        if nv != 1 {
            return None;
        }
        let mut kc: Option<(u32, u32)> = None;
        let mut out = Vec::with_capacity(parts.len());
        for mut p in parts {
            let item = p.remove(0);
            let (k, c, len) = match &item {
                OutVec::Compact { k, c, vals } => (*k, *c, vals.len()),
                OutVec::CompactPacked { k, c, len, .. } => (*k, *c, *len),
                OutVec::Full(_) | OutVec::Ring32(_) => return None,
            };
            if len != total_len {
                return None;
            }
            match kc {
                None => kc = Some((k, c)),
                Some(prev) if prev != (k, c) => return None,
                _ => {}
            }
            out.push(item);
        }
        return Some(out);
    }
    let mut out = Vec::with_capacity(nv);
    for vi in 0..nv {
        let mut acc = vec![0u64; total_len];
        for p in &parts {
            let OutVec::Full(v) = &p[vi] else {
                return None;
            };
            if v.len() != total_len {
                return None;
            }
            for (dst, &val) in acc.iter_mut().zip(v.iter()) {
                *dst = add(*dst, val);
            }
        }
        out.push(OutVec::Full(acc));
    }
    Some(out)
}

enum Rx {
    Timeout,
    Ignored,
    Got(usize, f64, Vec<OutVec>),
}

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct OpBreakdown {
    pub rounds: usize,
    pub wall_s: f64,
    pub worker_compute_critical_s: f64,
    pub net_rtt_transfer_s: f64,
    pub bytes_up: u64,
    pub bytes_down: u64,
}

/// Non-overlapping critical-path timing breakdown across distributed inference rounds.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct CriticalPathBreakdown {
    pub rounds: usize,
    pub total_round_wall_s: f64,
    /// 1. Worker computation on critical path (`Σ max_i worker_compute_s`) + min across quorum
    pub worker_compute_critical_s: f64,
    pub worker_compute_min_s: f64,
    pub worker_sign_critical_s: f64,
    /// 2. Network RTT + wire transfer on critical path (excludes worker compute, deserialization, receipt verify, and straggler tail)
    pub wait_wall_s: f64,
    pub first_reply_wait_s: f64,
    pub net_rtt_transfer_s: f64,
    /// 3. Serialization: request wire packing, reply unpacking, fixed-point encode/decode
    pub serialize_up_s: f64,
    pub serialize_down_s: f64,
    pub encode_decode_s: f64,
    /// 4. Cryptographic operations: Shamir sharing, reconstruction, SHA-256 round digests, Noise NK AEAD
    pub crypto_share_s: f64,
    pub crypto_reconstruct_s: f64,
    pub crypto_hash_s: f64,
    pub noise_encrypt_s: f64,
    pub noise_decrypt_s: f64,
    /// 5. Verification: Freivalds check, Ed25519 receipt verify, HMAC checkpoint ledger append
    pub verify_freivalds_s: f64,
    pub verify_receipt_s: f64,
    pub verify_checkpoint_s: f64,
    /// 6. Scheduling & synchronization: straggler wait tail (`quorum_wait - first_reply_wait`) + dispatch/bookkeeping
    pub sched_straggler_sync_s: f64,
    pub sched_dispatch_s: f64,
    /// 7. Wire bytes
    pub bytes_up: u64,
    pub bytes_down: u64,
    /// 8. Per-operation breakdown (`qkv`, `o`, `gu`, `down`, `lm_head`, `round_a`, `round_b`)
    pub by_op: std::collections::BTreeMap<String, OpBreakdown>,
}

impl CriticalPathBreakdown {
    #[allow(clippy::too_many_arguments)]
    fn add_round(
        &mut self,
        op_label: &str,
        wall_s: f64,
        worker_max_s: f64,
        worker_min_s: f64,
        worker_sign_max_s: f64,
        wait_wall_s: f64,
        first_reply_wait_s: f64,
        serialize_up_s: f64,
        serialize_down_s: f64,
        encode_decode_s: f64,
        crypto_share_s: f64,
        crypto_reconstruct_s: f64,
        crypto_hash_s: f64,
        verify_freivalds_s: f64,
        verify_receipt_s: f64,
        verify_checkpoint_s: f64,
        sched_dispatch_s: f64,
        bytes_up: u64,
        bytes_down: u64,
        receipt_inline: bool,
    ) {
        let straggler_s = (wait_wall_s - first_reply_wait_s).max(0.0);
        // Critical-path network RTT + transfer = wait wall minus worker compute, worker sign,
        // deserialization/hashing (and inline receipt verify when verified inside the wait loop),
        // and straggler tail.
        let inline_rcpt = if receipt_inline { verify_receipt_s } else { 0.0 };
        let net_s = (wait_wall_s - worker_max_s - worker_sign_max_s - serialize_down_s - inline_rcpt - straggler_s).max(0.0);
        self.rounds += 1;
        self.total_round_wall_s += wall_s;
        self.worker_compute_critical_s += worker_max_s;
        self.worker_compute_min_s += worker_min_s;
        self.worker_sign_critical_s += worker_sign_max_s;
        self.wait_wall_s += wait_wall_s;
        self.first_reply_wait_s += first_reply_wait_s;
        self.net_rtt_transfer_s += net_s;
        self.serialize_up_s += serialize_up_s;
        self.serialize_down_s += serialize_down_s;
        self.encode_decode_s += encode_decode_s;
        self.crypto_share_s += crypto_share_s;
        self.crypto_reconstruct_s += crypto_reconstruct_s;
        self.crypto_hash_s += crypto_hash_s;
        self.verify_freivalds_s += verify_freivalds_s;
        self.verify_receipt_s += verify_receipt_s;
        self.verify_checkpoint_s += verify_checkpoint_s;
        self.sched_straggler_sync_s += straggler_s;
        self.sched_dispatch_s += sched_dispatch_s;
        self.bytes_up += bytes_up;
        self.bytes_down += bytes_down;
        let e = self.by_op.entry(op_label.to_string()).or_default();
        e.rounds += 1;
        e.wall_s += wall_s;
        e.worker_compute_critical_s += worker_max_s;
        e.net_rtt_transfer_s += net_s;
        e.bytes_up += bytes_up;
        e.bytes_down += bytes_down;
    }
}

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct SsStats {
    /// rounds whose seed-party replies were precomputed (`LATENT0_SS_PRECOMPUTE`)
    pub precomputed_rounds: usize,
    /// times precompute paused after a failure / replacement (it resumes after clean rounds)
    pub precompute_pauses: u64,
    /// prefetch queues dropped because the round sequence differed from the prediction
    pub precompute_mispredicts: usize,
    pub parties: usize,
    pub mac: bool,
    pub rounds: usize,
    pub bytes_up: u64,
    pub bytes_down: u64,
    pub party_compute_max_s: f64,
    pub party_compute_sum_s: f64,
    pub client_share_s: f64,
    pub mac_failures: usize,
    pub simulated_latency_s: f64,
    /// Shamir threshold (None = additive n-of-n).
    pub threshold: Option<usize>,
    /// responses that arrived too late and were not needed (straggler tolerance)
    pub late_responses_ignored: usize,
    /// parties identified as cheaters (Shamir + Freivalds) and excluded for the rest of the session
    pub cheaters_identified: Vec<usize>,
    /// rounds recovered without re-running by switching to a consistent subset of answers
    pub rounds_recovered: usize,
    /// worker processes per party (model pieces) and the current piece layout
    pub shards: usize,
    pub shard_ranges: Vec<(usize, usize)>,
    /// LOAD rounds (initial + reassignments) and their total wall time
    pub loads: usize,
    pub load_wall_s: f64,
    /// resident memory of every worker process after the last LOAD
    pub worker_rss_bytes: Vec<u64>,
    /// client <-> worker links encrypted (Noise NK)
    pub links_encrypted: bool,
    /// every byte that arrived from workers, including replies that were not needed
    pub bytes_down_wire: u64,
    /// rounds answered by compact λ-weighted replies of the active set only
    pub compact_rounds: usize,
    /// rounds that needed a FETCH of full results (straggler, failed check, ...)
    pub escalations: usize,
    /// malformed or duplicate replies (counted, ignored)
    pub bad_frames: usize,
    /// Σ bits per element of compact replies (k + c), for the average
    pub compact_bits_sum: u64,
    /// Experiment 6 (verified mode) statistics
    pub verified: Option<VStats>,
    /// client: computing the secret Freivalds vectors rᵀW (once per session) and checking rounds
    pub freivalds_setup_s: f64,
    pub freivalds_check_s: f64,
    /// Detailed critical-path breakdown across all rounds (prefill + decode)
    pub breakdown: CriticalPathBreakdown,
    /// Detailed critical-path breakdown across strictly post-prefill decode rounds
    pub decode_breakdown: CriticalPathBreakdown,
    /// MoE routing mode (`"dense-strict"`, `"sparse-routing-disclosed"`, or `"sparse-l0-dense"`)
    pub moe_routing_mode: String,
    /// Total dense-equivalent expert evaluations across all MoE layers × tokens
    pub moe_total_expert_slots: u64,
    /// Actual expert evaluations executed on workers across all MoE layers × tokens
    pub moe_active_expert_evals: u64,
    /// Dense-equivalent expert matrix operations (gate + up + down = 3 per expert)
    pub moe_expert_matmuls_dense_equiv: u64,
    /// Actual expert matrix operations executed on workers
    pub moe_expert_matmuls_executed: u64,
    /// Embedding lookup mode (`"remote-dpf-pir"` or `"local"`)
    pub embedding_mode: String,
    /// Remote DPF-PIR batched token lookups performed
    pub pir_lookups: u64,
    /// Total bytes uploaded to workers for DPF-PIR keys
    pub pir_bytes_up: u64,
    /// Total bytes downloaded from workers for DPF-PIR replies
    pub pir_bytes_down: u64,
    /// Total wall time spent in DPF-PIR remote embedding lookups (seconds)
    pub pir_wall_s: f64,
    /// Static client bundle total bytes and downloaded bytes
    pub static_client_bytes: u64,
    pub static_client_downloaded_bytes: u64,
    /// Rounds completed on the Z_{2^32} 2-party additive ring fast tier
    pub ring32_rounds: usize,
    /// Ring32 rounds that fell back to F_P (outlier wraparound or tamper attribution)
    pub ring32_fallbacks: usize,
    /// Wire bit-width used for Ring32 shares (`24` = 3 B/elem, `32` = 4 B/elem)
    pub ring_wire_bits: u8,
    /// Total wire bytes spent on signed Ed25519 receipts across the session
    pub receipt_bytes_total: u64,
    /// Rounds completed via dynamic 2-hop chained execution on unfused models (`O+Gu`, `Down+Qkv`)
    pub chained_2hop_rounds: usize,
}

/// Resident set size of a process (Linux), 0 if unavailable.
pub fn proc_rss(pid: u32) -> u64 {
    std::fs::read_to_string(format!("/proc/{pid}/status"))
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()))
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

/// Test hook `LATENT0_SS_TEST_LAG_MS="k:ms,..."`: replies of worker process `k` are delivered
/// to the client `ms` later. Never set in normal use.
/// Test hook: per-WORKER reply lag. `LATENT0_SS_TEST_LAG_FILE` names a file of `<substring> <ms>`
/// lines; a worker whose endpoint URL contains the substring gets that lag (a distant machine,
/// whichever party slot the scheduler gives it). Read at connect time, so a test can write it
/// after the workers have registered.
pub(crate) fn test_worker_lag(url: &str) -> Option<Duration> {
    let path = std::env::var_os("LATENT0_SS_TEST_LAG_FILE")?;
    let text = std::fs::read_to_string(path).ok()?;
    text.lines().find_map(|l| {
        let (sub, ms) = l.trim().rsplit_once(char::is_whitespace)?;
        (!sub.trim().is_empty() && url.contains(sub.trim())).then(|| ms.trim().parse::<u64>().ok()).flatten().map(Duration::from_millis)
    })
}

fn test_reply_lag(k: usize) -> Option<Duration> {
    let v = std::env::var("LATENT0_SS_TEST_LAG_MS").ok()?;
    v.split(',').find_map(|e| {
        let (a, b) = e.split_once(':')?;
        (a.trim().parse::<usize>().ok()? == k).then(|| b.trim().parse::<u64>().ok()).flatten().map(Duration::from_millis)
    })
}

static TAMPER_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PROC_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[derive(Clone)]
struct SpawnCfg {
    n: usize,
    shards: usize,
    threads: usize,
    executable: Option<PathBuf>,
    home: Option<PathBuf>,
    hf_home: Option<PathBuf>,
    hf_hub_cache: Option<PathBuf>,
    transport: latent0_client::WorkerTransportMode,
    endpoints: Vec<latent0_client::WorkerEndpoint>,
    replacement_endpoints: Vec<latent0_client::WorkerEndpoint>,
    spare_provider: Option<latent0_client::SpareProvider>,
    relay_dir: Option<std::path::PathBuf>,
    encrypted: bool,
    /// extra worker environment (verified mode: pinned coordinator key, empty HF cache, ...)
    env: Vec<(String, String)>,
}

fn worker_transport_pair(
    mode: latent0_client::WorkerTransportMode,
) -> (latent0_proto::BoxTransport, latent0_proto::BoxTransport) {
    match mode {
        latent0_client::WorkerTransportMode::InProcess => {
            let (client, worker) = latent0_proto::in_process_pair(8);
            (
                latent0_proto::boxed_transport(client),
                latent0_proto::boxed_transport(worker),
            )
        }
        latent0_client::WorkerTransportMode::WebSocket => {
            latent0_proto::byte_stream::in_memory_websocket_pair_blocking(1 << 20)
        }
    }
}

pub struct WorkerInfo {
    pub hello: crate::verify::Hello,
    pub key: ed25519_dalek::VerifyingKey,
    pub dir: std::path::PathBuf,
}

/// Attempt automatic NAT traversal (STUN discovery + coordinator control-plane rendezvous +
/// simultaneous UDP hole punching + pinned Noise_NK over UDP). Returns `None` cleanly on strict
/// symmetric NATs or UDP-blocked networks so the caller seamlessly falls back to the WS relay.
fn try_udp_hole_punch(
    endpoint: &latent0_client::WorkerEndpoint,
    coordinator_http: &str,
    ticket: &str,
) -> Option<(
    latent0_proto::byte_stream::BlockingReader<latent0_proto::BoxTransport>,
    latent0_proto::byte_stream::BlockingWriter<latent0_proto::BoxTransport>,
)> {
    let explicit_udp = std::env::var("LATENT0_P2P_UDP").ok();
    if matches!(explicit_udp.as_deref(), Some("0" | "false" | "no" | "off")) {
        return None;
    }
    // When the client is co-located with the coordinator on loopback (e.g. hosted API
    // gateway talking to `http://127.0.0.1:8787`), the loopback WebSocket relay is already
    // <0.1ms and UDP hole-punching through server firewalls just wastes 1-3s per request.
    if !matches!(explicit_udp.as_deref(), Some("1" | "true" | "yes" | "on"))
        && is_private_lan_url(coordinator_http)
    {
        return None;
    }
    // Extract worker_id from `<origin>/v1/workers/<worker_id>/session`
    let worker_id = endpoint
        .url
        .split_once("/v1/workers/")?
        .1
        .strip_suffix("/session")?;
    if worker_id.is_empty() {
        return None;
    }
    let (sock, my_cands) = latent0_proto::byte_stream::bind_and_gather_udp_candidates_blocking(
        Some(coordinator_http),
        Some(ticket),
        true,
        Duration::from_millis(600),
    )
    .ok()?;
    if my_cands.is_empty() {
        return None;
    }
    let mut punch_token = [0u8; 16];
    let mut rng = rand::rng();
    rng.fill_bytes(&mut punch_token);
    let conn_id: u64 = rng.next_u64() | 1;
    let token_hex: String = punch_token.iter().map(|b| format!("{b:02x}")).collect();
    let session_id = format!("udp-{}-{:016x}", std::process::id(), conn_id);
    let cand_strs: Vec<String> = my_cands.iter().map(ToString::to_string).collect();

    let agent = ureq::AgentBuilder::new().timeout(Duration::from_millis(3800)).build();
    let base = coordinator_http.trim_end_matches('/');
    let offer_resp = agent
        .post(&format!("{base}/v1/p2p/punch/offer"))
        .set("Authorization", &format!("Bearer {ticket}"))
        .send_json(serde_json::json!({
            "session_id": session_id,
            "worker_id": worker_id,
            "client_candidates": cand_strs,
            "punch_token_hex": token_hex,
            "conn_id": conn_id,
        }))
        .ok()?;
    if offer_resp.status() >= 300 {
        return None;
    }
    let ans_resp = agent
        .get(&format!("{base}/v1/p2p/punch/answer/{session_id}"))
        .set("Authorization", &format!("Bearer {ticket}"))
        .call()
        .ok()?;
    if ans_resp.status() != 200 {
        return None;
    }
    let ans: serde_json::Value = ans_resp.into_json().ok()?;
    let peer_cands: Vec<std::net::SocketAddr> = ans["worker_candidates"]
        .as_array()?
        .iter()
        .filter_map(|v| v.as_str()?.parse().ok())
        .collect();
    if peer_cands.is_empty() {
        return None;
    }
    let (r, w, _peer) = latent0_proto::byte_stream::connect_noise_udp_blocking(
        sock,
        &peer_cands,
        punch_token,
        conn_id,
        &endpoint.identity_key,
        Duration::from_millis(2500),
    )
    .ok()?;
    DIRECT_LINKS_USED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    UDP_DIRECT_LINKS_USED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some((r, w))
}

fn is_private_lan_url(url: &str) -> bool {
    let after = url.split_once("://").map(|(_, r)| r).unwrap_or("");
    let host = after.split('/').next().unwrap_or("");
    let host = host.rsplit_once(':').map_or(host, |(h, _)| h);
    host.parse::<std::net::Ipv4Addr>()
        .is_ok_and(|ip| ip.is_private() || ip.is_loopback())
        || host == "localhost"
        || host == "[::1]"
}

pub(crate) fn connect_remote_worker(
    endpoint: &latent0_client::WorkerEndpoint,
) -> Result<(Box<dyn Read + Send>, Box<dyn Write + Send>)> {
    let relay_endpoint = endpoint.url.contains("/v1/workers/") && endpoint.url.ends_with("/session");
    // 1. Direct local LAN / loopback / public TCP/WebSocket first (skips STUN & relay completely!).
    // Private RFC1918 LAN addresses get a fast 300ms probe so same-network peers drop directly to
    // sub-millisecond local LAN while off-LAN peers immediately proceed to STUN/relay with no stall.
    let mut direct = if relay_endpoint {
        direct_endpoint_for(&endpoint.url).and_then(|d| {
            let is_local = is_private_lan_url(&d);
            let timeout = Duration::from_millis(if is_local { 300 } else { 1500 });
            match latent0_proto::byte_stream::connect_noise_websocket_timeout(&d, &endpoint.identity_key, timeout) {
                Ok(link) => {
                    DIRECT_LINKS_USED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Some(Ok(link))
                }
                Err(e) => {
                    if !is_local {
                        eprintln!("[client] direct link to {d} failed ({e}); trying NAT traversal / relay");
                    }
                    None
                }
            }
        })
    } else {
        None
    };
    // 2. Automatic NAT traversal via UDP hole punching (direct encrypted Noise-over-UDP P2P)
    if direct.is_none() && relay_endpoint {
        if let (Ok(coord_http), Some(ticket)) = (
            std::env::var("LATENT0_COORDINATOR_URL"),
            relay_ticket_for(&endpoint.url)
                .or_else(|| std::env::var("LATENT0_COORDINATOR_TOKEN").ok().filter(|t| !t.is_empty())),
        ) {
            if let Some(link) = try_udp_hole_punch(endpoint, &coord_http, &ticket) {
                direct = Some(Ok(link));
            }
        }
    }
    let used_direct = direct.is_some();
    let link = if let Some(link) = direct {
        link
    } else if relay_endpoint {
        let api_url = std::env::var("LATENT0_COORDINATOR_URL")
            .context("set LATENT0_COORDINATOR_URL to pin the coordinator before using relay endpoints")?;
        let expected_origin = if let Some(rest) = api_url.strip_prefix("https://") {
            format!("wss://{}", rest.trim_end_matches('/'))
        } else if let Some(rest) = api_url.strip_prefix("http://") {
            let authority = rest.split('/').next().unwrap_or_default();
            let host = if authority.starts_with('[') {
                authority.split(']').next().unwrap_or_default()
            } else {
                authority.split(':').next().unwrap_or_default()
            };
            ensure!(
                matches!(host, "127.0.0.1" | "localhost" | "[::1]"),
                "plain HTTP relay authentication is allowed only for loopback; use HTTPS remotely"
            );
            format!("ws://{}", rest.trim_end_matches('/'))
        } else {
            anyhow::bail!("LATENT0_COORDINATOR_URL must use http:// or https://");
        };
        let endpoint_origin = endpoint
            .url
            .split_once("://")
            .map(|(scheme, rest)| format!("{scheme}://{}", rest.split('/').next().unwrap_or_default()))
            .context("invalid coordinator relay URL")?;
        ensure!(
            endpoint_origin == expected_origin,
            "worker relay origin does not match LATENT0_COORDINATOR_URL"
        );
        let token = match relay_ticket_for(&endpoint.url) {
            Some(ticket) => ticket,
            None => std::env::var("LATENT0_COORDINATOR_TOKEN")
                .context("coordinator relay endpoints require a relay ticket or LATENT0_COORDINATOR_TOKEN")?,
        };
        // A worker reconnects its relay right after each session; 503 ("worker is not
        // connected") during that short gap is retried briefly before it counts as a failure.
        let started = Instant::now();
        let mut pause = Duration::from_millis(25);
        loop {
            match latent0_proto::byte_stream::connect_relay_client_blocking(
                &endpoint.url,
                &token,
                &endpoint.identity_key,
            ) {
                Err(e) if e.to_string().contains("HTTP error: 503") && started.elapsed() < Duration::from_secs(5) => {
                    std::thread::sleep(pause);
                    pause = (pause * 2).min(Duration::from_millis(400));
                }
                other => break other,
            }
        }
    } else {
        latent0_proto::byte_stream::connect_noise_websocket_blocking(
            &endpoint.url,
            &endpoint.identity_key,
        )
    };
    let (mut reader, mut writer) =
        link.map_err(|e| anyhow::anyhow!("connect worker endpoint {}: {e}", endpoint.url))?;
    let hello = reader.recv_control()?;
    let wants_ticket = match hello {
        latent0_proto::Control::Hello { identity, capabilities, .. } => {
            ensure!(
                identity == crate::registry::hex(&endpoint.identity_key),
                "worker at {} announced an unexpected Noise identity",
                endpoint.url
            );
            capabilities.iter().any(|c| c == "direct-ticket")
        }
        other => anyhow::bail!("worker at {} sent {other:?}, expected HELLO", endpoint.url),
    };
    if used_direct && wants_ticket {
        // a direct listener is reachable by anyone: present this session's API-minted ticket
        // (inside the Noise channel); the worker has its coordinator confirm it
        let ticket = relay_ticket_for(&endpoint.url)
            .or_else(|| std::env::var("LATENT0_COORDINATOR_TOKEN").ok().filter(|t| !t.is_empty()))
            .context("a direct link needs a session ticket")?;
        writer.send_control(latent0_proto::Control::Ticket { ticket })?;
    }
    let state = crate::channel::connect(&mut reader, &mut writer, &endpoint.identity_key)?;
    Ok(crate::channel::wrap(reader, writer, Some(state)))
}

/// Start one worker process (party `i`, piece `sh`, process index `k`), open the Noise
/// link, and in verified mode run the HELLO exchange (identity + capabilities) before the
/// reader/writer threads take over the link.
#[allow(clippy::too_many_arguments)]
fn spawn_party(
    cfg: &SpawnCfg,
    rtx: &std::sync::mpsc::Sender<Result<Frame>>,
    i: usize,
    sh: usize,
    k: usize,
    malicious: Option<&str>,
    worker_dir: Option<&std::path::Path>,
    operator: &str,
    replacement_endpoint: Option<&latent0_client::WorkerEndpoint>,
) -> Result<Party> {
    let remote = replacement_endpoint.or_else(|| cfg.endpoints.get(k));
    let (child, local_stream) = if remote.is_some() {
        ensure!(cfg.transport == latent0_client::WorkerTransportMode::WebSocket, "remote endpoints require WebSocket transport");
        (None, None)
    } else {
        let executable = match &cfg.executable {
            Some(path) => path.clone(),
            None => std::env::current_exe()?,
        };
        let mut cmd = Command::new(executable);
        cmd.args(["ss-party", "--id", &i.to_string()]).env_clear();
        if let Some(m) = malicious {
            cmd.args(["--malicious", m]);
        }
        let verified = worker_dir.is_some();
        if let Some(home) = &cfg.home {
            cmd.env("HOME", home);
        }
        if !verified {
            if let Some(path) = &cfg.hf_home {
                cmd.env("HF_HOME", path);
            }
            if let Some(path) = &cfg.hf_hub_cache {
                cmd.env("HF_HUB_CACHE", path);
            }
        }
        // These variables only control diagnostics and fault injection in tests.
        for key in ["LATENT0_SS_TRANSCRIPT_DIR", "LATENT0_SS_WIRE_DIR", "LATENT0_SLOW_MS", "LATENT0_SS_3LIMB"] {
            if let Some(value) = std::env::var_os(key) {
                cmd.env(key, value);
            }
        }
        // Worker-side execution settings (no secrets): GPU kernel and shared weight pages.
        for key in ["LATENT0_GPU", "LATENT0_GPU_MIN_WORK", "LATENT0_SHARED_CACHE_DIR", "LATENT0_MMAP_WEIGHTS"] {
            if let Some(value) = std::env::var_os(key) {
                cmd.env(key, value);
            }
        }
        for (key, value) in &cfg.env {
            cmd.env(key, value);
        }
        if !cfg.encrypted {
            cmd.env("LATENT0_SS_PLAIN_LINKS", "1");
        }
        if let Some(d) = worker_dir {
            cmd.env("LATENT0_WORKER_DIR", d).env("LATENT0_OPERATOR", operator);
        }
        if cfg.shards > 1 {
            cmd.env("LATENT0_SS_PROC_TAG", format!("-s{sh}"));
        }
        if cfg.threads > 0 {
            cmd.env("RAYON_NUM_THREADS", cfg.threads.to_string());
        }
        if let Some(d) = &cfg.relay_dir {
            cmd.env("LATENT0_RELAY_DIR", d.join(format!("s{sh}"))).env("LATENT0_RELAY_N", cfg.n.to_string());
        }
        let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn()?;
        let mut child_in = child.stdin.take().unwrap();
        let mut child_out = child.stdout.take().unwrap();
        // Keep the legacy party protocol intact across bounded typed transport frames.
        let (client_transport, worker_transport) = worker_transport_pair(cfg.transport);
        let (reader, writer) = latent0_proto::byte_stream::BlockingByteStream::new(client_transport).split();
        let (mut worker_rd, mut worker_wr) = latent0_proto::byte_stream::BlockingByteStream::new(worker_transport).split();
        std::thread::spawn(move || { let _ = std::io::copy(&mut child_out, &mut worker_wr); });
        std::thread::spawn(move || { let _ = std::io::copy(&mut worker_rd, &mut child_in); });
        (Some(child), Some((reader, writer)))
    };
    let (lr, lw) = if let Some(endpoint) = remote {
        connect_remote_worker(endpoint)?
    } else {
        let (mut cout, mut cin) = local_stream.expect("local worker stream initialized");
        ensure!(r_u32(&mut cout)? == 0x4c305353, "party failed to start");
        let mut key = [0u8; 32];
        cout.read_exact(&mut key)?;
        // Local child startup is trusted through the OS-created stdio channel.
        let state = if cfg.encrypted {
            Some(crate::channel::connect(&mut cout, &mut cin, &key)?)
        } else {
            None
        };
        crate::channel::wrap(cout, cin, state)
    };
    let mut wr = lw;
    let mut rd = lr;
    let read_frame = |rd: &mut Box<dyn Read + Send>| -> Result<(u8, Vec<u8>)> {
        let mut t = [0u8; 1];
        rd.read_exact(&mut t)?;
        let len = r_u32(rd)? as usize;
        ensure!(len <= 1 << 30, "oversized frame");
        let mut body = vec![0u8; len];
        rd.read_exact(&mut body)?;
        Ok((t[0], body))
    };
    let worker = if let Some(d) = worker_dir {
        let mut ch = [0u8; 16];
        rand::rng().fill_bytes(&mut ch);
        w_u32(&mut wr, HELLO_CMD)?;
        wr.write_all(&ch)?;
        wr.flush()?;
        let (tag, body) = read_frame(&mut rd)?;
        ensure!(tag == TAG_HELLO, "worker did not say HELLO");
        let (hello, pk) = crate::verify::verify_hello(&body, &crate::registry::hex(&ch))?;
        Some(WorkerInfo { hello, key: pk, dir: d.to_path_buf() })
    } else {
        None
    };
    // writer thread: a slow party can never block the client
    let (tx, wrx) = std::sync::mpsc::channel::<Option<Vec<u8>>>();
    std::thread::spawn(move || {
        while let Ok(Some(m)) = wrx.recv() {
            if wr.write_all(&m).and_then(|_| wr.flush()).is_err() {
                break;
            }
        }
        let _ = wr.write_all(&u32::MAX.to_le_bytes());
        let _ = wr.flush();
    });
    // reader thread: tags frames with the process index, its uid and a sequence number
    let uid = PROC_UID.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let rtx = match remote.and_then(|e| test_worker_lag(&e.url)).or_else(|| test_reply_lag(k)) {
        // test hook: this worker's replies reach the client `lag` later (a distant machine:
        // latency without blocking the worker, unlike the `slow` malicious mode)
        Some(lag) => {
            let (ltx, lrx) = std::sync::mpsc::channel::<Result<Frame>>();
            let out = rtx.clone();
            std::thread::spawn(move || {
                while let Ok(mut fr) = lrx.recv() {
                    if let Ok(f) = &mut fr {
                        let due = f.recv_at + lag;
                        let now = Instant::now();
                        if due > now {
                            std::thread::sleep(due - now);
                        }
                        // as if it had crossed a slower network: the client sees it now
                        f.recv_at = Instant::now();
                    }
                    if out.send(fr).is_err() {
                        break;
                    }
                }
            });
            ltx
        }
        None => rtx.clone(),
    };
    let reader_verify: ReaderVerifySlot = std::sync::Arc::new(std::sync::Mutex::new(None));
    let rv_reader = reader_verify.clone();
    let (closed_tx, closed) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut seq = 0u64;
        while let Ok((tag, body)) = read_frame(&mut rd) {
            // arrival time before parsing and receipt verification (the RTT estimate must not
            // include client-side checking)
            let recv_at = Instant::now();
            let body_len = body.len();
            let (s, body, parsed, rcpt_verified) = if tag == TAG_COMPUTE {
                let s = seq;
                seq += 1;
                let t_p = Instant::now();
                let p = parse_compute_owned(body).map_err(|e| format!("{e:#}"));
                let parse_s = t_p.elapsed().as_secs_f64();
                let rv = if let Ok(ref rep) = p {
                    let task = rv_reader
                        .lock()
                        .ok()
                        .and_then(|mut g| if g.as_ref().is_some_and(|t| t.seq == s) { g.take() } else { None });
                    task.map(|t| {
                        let t_r = Instant::now();
                        let res = crate::verify::verify_receipt(
                            &rep.receipt,
                            &crate::verify::Expect {
                                worker_key: &t.worker_key,
                                job_id: &t.job_id,
                                attempt_id: &t.attempt_id,
                                model_digest: &t.model_digest,
                                plan_digest: &t.plan_digest,
                                shard_digests: &t.shard_digests,
                                input_digest: &t.input_digest,
                                output_digest: &rep.out_digest,
                                operation: &t.operation,
                                nonce: &t.nonce,
                                statuses: &["completed", "fetched"],
                            },
                        )
                        .map(|_| ())
                        .map_err(|e| format!("{e:#}"));
                        (res, t_r.elapsed().as_secs_f64())
                    })
                } else {
                    None
                };
                (s, Vec::new(), Some((p, parse_s)), rv)
            } else {
                (u64::MAX, body, None, None)
            };
            if rtx.send(Ok(Frame { uid, k, seq: s, tag, body, body_len, parsed, rcpt_verified, recv_at })).is_err() {
                break;
            }
        }
        let _ = closed_tx.send(());
    });
    Ok(Party {
        uid,
        worker,
        link: Box::new(StdioWorkerLink { child, tx, closed, closed_seen: false }),
        sent: 0,
        reqs: 0,
        endpoint_key: remote.map(|e| e.identity_key.iter().map(|b| format!("{b:02x}")).collect()),
        reader_verify,
    })
}

/// A worker removed from a session. `kind` is derived from the client's own fixed reason
/// prefixes (never from worker-controlled text): verification | exited | unresponsive | policy.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Departure {
    pub endpoint_key: Option<String>,
    pub slot: usize,
    pub piece: usize,
    pub kind: String,
}

fn departure_kind(reason: &str) -> &'static str {
    if reason.starts_with("failed verification") {
        "verification"
    } else if reason.starts_with("worker process exited") {
        "exited"
    } else if reason.starts_with("unresponsive") {
        "unresponsive"
    } else {
        "policy" // e.g. "not admissible: ..." (exposure ledger): says nothing about quality
    }
}

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Replacement {
    /// pinned link identity (hex) of the replaced remote worker
    pub old_endpoint_key: Option<String>,
    pub slot: usize,
    pub piece: usize,
    pub reason: String,
    pub old_worker: String,
    pub new_worker: String,
    pub refused_candidates: Vec<String>,
    pub secs: f64,
    pub ready: Option<crate::worker::ReadyInfo>,
}

/// One worker's contribution to a verified session, as observed by the trusted client.
/// `reply_s` is measured by the client (send to accepted reply, so it includes the network);
/// `compute_s` is the worker's own report and is only informative.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct WorkerPerf {
    pub worker_id: String,
    /// pinned link identity (hex) for remote workers: attribution for the scheduler
    pub endpoint_key: Option<String>,
    pub slot: usize,
    pub piece: usize,
    pub replies: u64,
    /// replies whose latency was timed (`reply_s` covers only these): precomputed seed replies
    /// are claimed from the stash when their round starts, so they are not latency samples.
    /// Latency per reply = `reply_s / timed_replies`, never `/ replies` (that made far seed
    /// workers look nearly instant and pushed the near worker out of quorums).
    pub timed_replies: u64,
    pub reply_s: f64,
    pub compute_s: f64,
    /// worker-reported compute over the timed replies only (for compute vs network splits)
    pub timed_compute_s: f64,
    pub lease_misses: u64,
}

/// Per-worker shard cache & weight-loading telemetry reported on compute replies.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct WorkerCacheStats {
    pub loads: u64,
    pub reloads: u64,
    pub evictions: u64,
    pub resident_bytes: u64,
    pub ram_hits: u64,
    pub load_s: f64,
    pub cache_hit_rate: f64,
    pub packed_hits: u64,
    pub packed_writes: u64,
}

/// Experiment 6 statistics.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct VStats {
    /// MB slicing: failed party replies narrowed down to their faulty cells
    pub slice_attributions: usize,
    pub job_id: String,
    pub model_digest: String,
    pub execution_plan_digest: String,
    pub manifest_bytes: u64,
    pub cdn: String,
    pub workers: Vec<crate::verify::Hello>,
    /// one entry per JOB acknowledgement (initial loads, reassignments, replacements)
    pub ready: Vec<(usize, crate::worker::ReadyInfo)>,
    pub load_receipts_verified: usize,
    pub receipts_verified: usize,
    pub receipts_rejected: usize,
    pub receipt_reject_reasons: Vec<String>,
    pub receipt_verify_s: f64,
    pub worker_sign_s: f64,
    pub per_party_checks: usize,
    pub cheaters: Vec<(usize, String)>,
    /// pinned link identities (hex) of remote workers that failed verification
    pub cheater_endpoint_keys: Vec<String>,
    /// every worker removed from the session (replaced or not), with a structured cause
    pub departures: Vec<Departure>,
    pub checkpoints: u64,
    pub failed_attempts: u64,
    pub checkpoint_bytes: u64,
    pub checkpoint_ledger: String,
    pub stale_rejected: usize,
    pub retried_rounds: usize,
    pub exposure_refusals: Vec<String>,
    pub replacements: Vec<Replacement>,
    /// replacements obtained from the scheduler at failure time (S5), not configured up front
    pub fresh_spares_requested: usize,
    /// slots whose assigned worker was unreachable at session start and was substituted
    pub startup_substitutions: Vec<String>,
    /// per-worker execution measurements observed by the client (scheduler telemetry)
    pub per_worker: Vec<WorkerPerf>,
    /// worker telemetry from the last reply of each process: (resident loads, evictions, resident bytes)
    pub resident: Vec<(u64, u64, u64)>,
    /// Detailed per-worker cache residency & weight-loading telemetry (loads, reloads, evictions,
    /// RAM hits, cache hit rate, cumulative shard load time in seconds).
    #[serde(default)]
    pub worker_cache: Vec<WorkerCacheStats>,
    /// Sum of on-demand + preload shard load times across all workers (seconds).
    #[serde(default)]
    pub total_weight_load_s: f64,
    /// Total post-eviction shard reloads across all workers.
    #[serde(default)]
    pub total_reloads: u64,
    /// Total RAM shard hits (`resident_reuses`) across all workers.
    #[serde(default)]
    pub total_ram_hits: u64,
    /// Aggregate shard cache hit rate across all workers (`ram_hits / (ram_hits + loads)`).
    #[serde(default)]
    pub avg_cache_hit_rate: f64,
    /// Explicit Freivalds soundness label: `"centralized-unconditional"` (default, verifier streams
    /// signed shards itself; unconditionally sound even against n-of-n collusion) vs
    /// `"distributed-shamir-preprocess"` (opt-in `LATENT0_DIST_FV=1`; zero verifier shard download,
    /// threshold sound against <= t colluding workers).
    pub verification_mode: String,
    pub dist_fv_sets_generated: usize,
    pub dist_fv_bytes_up: u64,
    pub dist_fv_bytes_down: u64,
}

/// Coordinator/verifier state of a verified session.
pub struct VCtx {
    pub store: crate::registry::Store,
    pub man: crate::registry::Verified,
    pub manifest_bytes: Vec<u8>,
    pub job_id: String,
    pub root: std::path::PathBuf,
    worker_env: Vec<(String, String)>,
    pub exposure: crate::verify::ExposureLedger,
    pub ckpt: crate::verify::CheckpointLedger,
    attempt: u64,
    replacements_made: usize,
    test_candidates: Vec<std::path::PathBuf>,
    pub op_shards: std::collections::HashMap<(usize, usize), Vec<String>>,
    pub op_names: std::collections::HashMap<(usize, usize), String>,
    pub stats: VStats,
}

impl VCtx {
    fn open(
        fused: bool,
        model: &str,
        i32_weights: bool,
        registry_dir: Option<&std::path::Path>,
        cdn_dir: Option<&std::path::Path>,
        workers_root: Option<&std::path::Path>,
        ledger_dir: Option<&std::path::Path>,
        worker_memory_limit_bytes: Option<u64>,
        worker_cache_limit_bytes: Option<u64>,
    ) -> Result<Self> {
        let registry_dir = registry_dir
            .map(PathBuf::from)
            .unwrap_or_else(latent0_registry::default_dir);
        let cdn_dir = cdn_dir
            .map(PathBuf::from)
            .unwrap_or_else(|| registry_dir.join("cdn"));
        let store = crate::registry::Store::open_with_cdn(registry_dir, cdn_dir)?;
        let digest = store.resolve(&crate::registry::alias(model, fused, i32_weights))?;
        let man = store.load_verified(&digest)?;
        let manifest_bytes = store.manifest_bytes(&digest)?;
        // explicit config, else the environment, else the working directory (tests, research)
        let root = workers_root
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("LATENT0_WORKERS_ROOT").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(".latent0-workers"));
        std::fs::create_dir_all(root.join("empty-hf-home"))?;
        let root = std::fs::canonicalize(&root)?;
        let mut worker_env = vec![
            ("LATENT0_COORDINATOR_PUBKEY".to_string(), crate::registry::hex(store.public_key()?.as_bytes())),
            // workers start without model files and cannot fetch any
            ("HF_HOME".to_string(), root.join("empty-hf-home").display().to_string()),
            ("HF_HUB_OFFLINE".to_string(), "1".to_string()),
        ];
        if let Some(bytes) = worker_memory_limit_bytes {
            worker_env.push(("LATENT0_WORKER_MEM_BYTES".to_string(), bytes.to_string()));
        }
        if let Some(bytes) = worker_cache_limit_bytes {
            worker_env.push(("LATENT0_CACHE_MAX_BYTES".to_string(), bytes.to_string()));
        }
        for k in ["LATENT0_TEST_CORRUPT_FETCH", "LATENT0_TEST_INTERRUPT_FETCH", "LATENT0_SIM_CDN_MBPS"] {
            if let Ok(v) = std::env::var(k) {
                worker_env.push((k.to_string(), v));
            }
        }
        let mut idb = [0u8; 8];
        rand::rng().fill_bytes(&mut idb);
        let job_id = format!("job-{}", crate::registry::hex(&idb));
        let plan = &man.m.body.execution_plan;
        let nl = man.m.body.architecture.num_layers as usize;
        let mut op_shards = std::collections::HashMap::new();
        let mut op_names = std::collections::HashMap::new();
        for o in &plan.ops {
            let (l, op) = (o.layer as usize, o.op as usize);
            let mut sh = crate::registry::shards_for_tensors(&man, &o.tensors);
            sh.sort();
            op_shards.insert((l, op), sh);
            op_names.insert((l, op), o.name.clone());
        }
        let _ = nl;
        let test_candidates = std::env::var("LATENT0_TEST_REPLACEMENT_DIRS").map(|v| v.split(',').filter(|x| !x.is_empty()).map(std::path::PathBuf::from).collect()).unwrap_or_default();
        let ledger_dir = ledger_dir
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("LATENT0_LEDGER_DIR").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(".latent0-ledger"));
        let ckpt = crate::verify::CheckpointLedger::open_in(&job_id, &ledger_dir)?;
        let stats = VStats {
            job_id: job_id.clone(),
            model_digest: digest.clone(),
            execution_plan_digest: man.m.body.execution_plan_digest.clone(),
            manifest_bytes: manifest_bytes.len() as u64,
            cdn: store.cdn_url(),
            checkpoint_ledger: ckpt.path.display().to_string(),
            verification_mode: "centralized-unconditional".into(),
            ..Default::default()
        };
        Ok(Self {
            store,
            man,
            manifest_bytes,
            job_id,
            root,
            worker_env,
            exposure: crate::verify::ExposureLedger::open_in(&ledger_dir)?,
            ckpt,
            attempt: 0,
            replacements_made: 0,
            test_candidates,
            op_shards,
            op_names,
            stats,
        })
    }
}

/// Verified kernel matrices held by a long-lived client process
/// (`LATENT0_CLIENT_KERNEL_CACHE=1`, set by `latent0-ckks serve-client`).
///
/// The matrices are assembled once from the coordinator's signed registry, with every
/// shard re-hashed against the signed manifest, exactly as the per-process path does. They
/// are the verifier's reference for Freivalds; workers never supply them.
pub struct CachedKernel {
    key: String,
    nl: usize,
    moe: Option<latent0::model::Moe>,
    /// the verifier's reference matrices, resident when the kernel is small; `None` for large
    /// kernels, whose Freivalds sets are computed by re-streaming (and re-verifying) the
    /// client's own registry copy layer by layer (`source`)
    mats: Option<Vec<Vec<QMatrix>>>,
    source: Option<(crate::registry::Store, crate::registry::Verified)>,
    /// large kernels: cached metadata and the persistent consume-once set pool
    pool: Option<crate::fvpool::Pool>,
    wfrac: Vec<Vec<i32>>,
    row_fracs: Vec<Vec<Option<Vec<i32>>>>,
    wbs: Vec<Vec<i32>>,
    deltas: Vec<Vec<Option<i32>>>,
    norms: Vec<Vec<f64>>,
}

type FvSet = std::collections::HashMap<(usize, usize), (Vec<u64>, Vec<u64>)>;

static KERNELS: std::sync::Mutex<Vec<Arc<CachedKernel>>> = std::sync::Mutex::new(Vec::new());
/// Fresh, never-used Freivalds vector sets computed ahead of the next session.
static FV_SPARE: std::sync::Mutex<Vec<(String, FvSet)>> = std::sync::Mutex::new(Vec::new());
/// Kernel keys with a background Freivalds refill in flight.
static FV_REFILLING: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

pub fn kernel_cache_enabled() -> bool {
    std::env::var("LATENT0_CLIENT_KERNEL_CACHE").as_deref() == Ok("1")
}

fn cached_kernel(v: &VCtx, moe: Option<latent0::model::Moe>) -> Result<Arc<CachedKernel>> {
    kernel_from_registry(&v.store, &v.man, &v.stats.model_digest, 0, moe)
}

/// Load (once per process) the verified kernel of `model` from the signed registry and
/// precompute a spare Freivalds set, so the first session does not pay for either.
pub fn warm_client_kernel(
    model: &str,
    fused: bool,
    i32_weights: bool,
    registry_dir: &std::path::Path,
    cdn_dir: &std::path::Path,
    moe: Option<latent0::model::Moe>,
) -> Result<()> {
    let store = crate::registry::Store::open_with_cdn(registry_dir.to_path_buf(), cdn_dir.to_path_buf())?;
    let digest = store.resolve(&crate::registry::alias(model, fused, i32_weights))?;
    crate::registry::ensure_manifest_cached(&store, &digest)?;
    let man = store.load_verified(&digest)?;
    if dist_fv_enabled() {
        // Lightweight default: pre-fetch ONLY the tiny Ed25519-signed public verifier-meta
        // artifact (<2 MB) and skip streaming 14-212 GB of model shards.
        match crate::registry::fetch_signed_verifier_meta(&store, &man, &digest) {
            Ok(Some(_)) => {
                eprintln!("verifier warm (distributed Freivalds): signed public verifier-meta cached (0 shard bytes streamed)");
                return Ok(());
            }
            Ok(None) if matches!(verify_mode_from_env(), VerifyMode::Distributed) => {
                bail!("distributed Freivalds required, but signed verifier-meta is missing for {model} ({digest})");
            }
            Ok(None) => {
                eprintln!("note: signed verifier-meta absent for {model}; falling back to centralized warm");
            }
            Err(e) if matches!(verify_mode_from_env(), VerifyMode::Distributed) => {
                return Err(e).context("distributed Freivalds verifier-meta verification failed");
            }
            Err(e) => {
                eprintln!("warning: verifier-meta check failed ({e:#}); falling back to centralized warm");
            }
        }
    }
    let k = kernel_from_registry(&store, &man, &digest, FV_SPARES, moe)?;
    if crate::full::get_verified_q4_lm_head(model).is_none()
        && local_lm_head_enabled()
        && man
            .m
            .body
            .tensors
            .iter()
            .any(|t| t.name == "lm_head" && matches!(t.dtype.as_str(), "q4_g32" | "i16"))
    {
        if let Ok(Some(head)) = crate::registry::load_verified_lm_head_for_client(&store, &man) {
            let (rows, cols) = head.dims();
            eprintln!(
                "local {} LM head (explicit opt-in): verified & ready {}x{}",
                head.dtype_name(),
                rows,
                cols
            );
            crate::full::register_verified_q4_lm_head(model, Arc::new(head));
        }
    }
    match &k.pool {
        // large kernel: ready as soon as one unused set exists on disk (normally left by the
        // previous run, else made in the same pass as the metadata); the rest in the background
        Some(pool) => {
            if pool.count() == 0 {
                for s in freivalds_sets(&k, FV_SPARES)? {
                    pool.put(&s)?;
                }
            }
            eprintln!("verifier set pool: {} unused set(s) on disk", pool.count());
            spawn_pool_refill(&k);
        }
        // small kernel: two in-memory spares, so back-to-back sessions never wait
        None => {
            for set in freivalds_sets(&k, FV_SPARES)? {
                FV_SPARE.lock().unwrap_or_else(|e| e.into_inner()).push((k.key.clone(), set));
            }
        }
    }
    Ok(())
}

/// The client's verifier kernel. Small kernels are kept resident. Large ones are not: their
/// metadata comes from the client's cache when present (no pass over the model at all), else
/// from ONE pass that also produces `want_sets` initial Freivalds sets if the pool is empty.
fn kernel_from_registry(
    store: &crate::registry::Store,
    man: &crate::registry::Verified,
    model_digest: &str,
    want_sets: usize,
    moe: Option<latent0::model::Moe>,
) -> Result<Arc<CachedKernel>> {
    let key = match moe {
        Some(m) => format!("{}|{}|moe-e{}-i{}", model_digest, man.m.body.execution_plan_digest, m.experts, m.expert_inter),
        None => format!("{}|{}", model_digest, man.m.body.execution_plan_digest),
    };
    let mut all = KERNELS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(k) = all.iter().find(|k| k.key == key) {
        return Ok(k.clone());
    }
    let nl = man.m.body.architecture.num_layers as usize;
    let kernel_bytes: u64 = man.m.body.shards.iter().map(|s| s.payload_bytes).sum();
    // Remote thin clients (streaming from HTTP CDN with no local shard copy on disk) always use
    // the tiny persistent fvpool (~2-50 MB) even for <=4 GB models so repeated `latent0 run`
    // commands start immediately with 0 bytes re-downloaded instead of re-streaming the whole model.
    let has_local_shards = man
        .m
        .body
        .shards
        .first()
        .and_then(|s| crate::registry::parse_digest(&s.shard_digest).ok())
        .is_some_and(|d| store.origin.join("shards").join(crate::registry::hex(&d)).is_file());
    let resident = has_local_shards && kernel_bytes <= client_kernel_resident_max();
    let source = (!resident).then(|| {
        (crate::registry::Store { dir: store.dir.clone(), cdn: store.cdn.clone(), origin: store.origin.clone() }, man.clone())
    });
    let pool = if resident { None } else { Some(crate::fvpool::Pool::open(&store.dir, &key)?) };
    if let Some(m) = pool.as_ref().and_then(|p| p.load_meta()) {
        eprintln!("verifier kernel metadata: from the client cache (no pass over the model)");
        let k = Arc::new(CachedKernel { key, nl, moe, wfrac: m.wfrac, row_fracs: m.row_fracs, wbs: m.wbs, deltas: m.deltas, norms: m.norms, mats: None, source, pool });
        all.retain(|old| Arc::strong_count(old) > 1);
        all.push(k.clone());
        return Ok(k);
    }
    // Phase 4 (Approach C): if registration published a signed public verifier-meta artifact
    // (100% public model scales & norms, ZERO secret randomness), load & verify it in <0.1s
    // instead of scanning 14-143 GB of shards to compute metadata.
    let signed_meta = if !resident {
        match crate::registry::fetch_signed_verifier_meta(store, man, model_digest) {
            Ok(Some(mut m)) => {
                m.key = key.clone();
                if let Some(p) = &pool {
                    let _ = p.save_meta(&m);
                }
                eprintln!("verifier kernel metadata: loaded signed public artifact (0 shard scan for metadata)");
                Some(m)
            }
            Ok(None) => None,
            Err(e) => {
                eprintln!("warning: signed verifier-meta rejected ({e:#}); recomputing from shards");
                None
            }
        }
    } else {
        None
    };
    if let Some(ref m) = signed_meta {
        if pool.as_ref().is_none_or(|p| p.count() > 0) || want_sets == 0 {
            let k = Arc::new(CachedKernel { key, nl, moe, wfrac: m.wfrac.clone(), row_fracs: m.row_fracs.clone(), wbs: m.wbs.clone(), deltas: m.deltas.clone(), norms: m.norms.clone(), mats: None, source, pool });
            all.retain(|old| Arc::strong_count(old) > 1);
            all.push(k.clone());
            return Ok(k);
        }
    }
    let want = match &pool {
        // Compute the full target pool in this single pass when streaming remotely so we never
        // immediately trigger a redundant second full-model HTTP download in the background.
        Some(p) if p.count() == 0 => {
            if !has_local_shards && want_sets > 0 {
                want_sets.max(fv_pool_target())
            } else {
                want_sets
            }
        }
        _ => 0,
    };
    let mut gens = fresh_gens(want);
    let mut rngs: Vec<&mut rand_chacha::ChaCha20Rng> = gens.iter_mut().collect();
    let mut sets: Vec<FvSet> = (0..want).map(|_| FvSet::new()).collect();
    let mut prev: Option<Vec<QMatrix>> = None;
    let mut mats: Vec<Vec<QMatrix>> = Vec::new();
    let have_signed_meta = signed_meta.is_some();
    let (mut wfrac, mut row_fracs, mut wbs, mut deltas, mut norms) = match signed_meta {
        Some(m) => (m.wfrac, m.row_fracs, m.wbs, m.deltas, m.norms),
        None => (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
    };
    let mut layers = 0usize;
    let t_all = Instant::now();
    let mut meta_s = 0f64;
    let mut fv_s = 0f64;
    let use_lazy_fv_moe = lazy_fv_moe_enabled(moe, resident, have_signed_meta, man.m.body.kernel.fused_rounds);
    let model_id_for_head = man.m.body.model.id.clone();
    let head_norms_folded = man.m.body.kernel.norms_folded;
    let capture_q4_head = local_lm_head_enabled();
    if use_lazy_fv_moe {
        let m = moe.unwrap();
        crate::registry::stream_backbone_for_client(store, man, m, |layer, mut bl| {
            ensure!(layer == layers, "kernel layers out of order");
            layers += 1;
            if !sets.is_empty() {
                let t = Instant::now();
                fv_visit_backbone(&mut sets, &mut rngs, nl, layer, &bl, m);
                fv_s += t.elapsed().as_secs_f64();
            }
            if layer == nl && capture_q4_head {
                if let crate::registry::BackboneLayer::Dense(ref mut ms) = bl {
                    if let Some(mut qm) = ms.pop() {
                        if let Some(head) = crate::full::Q4LocalHead::from_qmatrix(&mut qm, head_norms_folded) {
                            let (rows, cols) = head.dims();
                            eprintln!(
                                "local {} LM head: cached verified {}x{} from backbone stream (0 extra download)",
                                head.dtype_name(),
                                rows,
                                cols
                            );
                            crate::full::register_verified_q4_lm_head(&model_id_for_head, Arc::new(head));
                        }
                    }
                }
            }
            Ok(())
        })?;
    } else {
        crate::registry::stream_kernel_for_client(store, man, None, |layer, mut m| {
            ensure!(layer == layers, "kernel layers out of order");
            layers += 1;
            if !have_signed_meta {
                let t = Instant::now();
                wfrac.push(m.iter().map(|q| q.frac).collect());
                row_fracs.push(m.iter().map(|q| q.row_frac.clone()).collect());
                wbs.push(m.iter().map(|q| q.wbits_of()).collect());
                deltas.push(m.iter().map(|q| q.align_delta).collect());
                norms.push(m.iter().map(|q| q.max_row_norm()).collect());
                meta_s += t.elapsed().as_secs_f64();
            }
            if resident {
                mats.push(m);
            } else {
                if !sets.is_empty() {
                    let t = Instant::now();
                    fv_visit(&mut sets, &mut rngs, nl, layer, &m, prev.as_ref(), moe);
                    fv_s += t.elapsed().as_secs_f64();
                }
                if layer == nl && capture_q4_head {
                    if let Some(mut qm) = m.pop() {
                        if let Some(head) = crate::full::Q4LocalHead::from_qmatrix(&mut qm, head_norms_folded) {
                            crate::full::register_verified_q4_lm_head(&model_id_for_head, Arc::new(head));
                        }
                    }
                }
                prev = (layer < nl).then_some(m);
            }
            Ok(())
        })?;
    }
    let wall = t_all.elapsed().as_secs_f64();
    eprintln!(
        "verifier cold prep: {wall:.1}s (stream+verify+assemble {:.1}s, r^T W ({} set(s)) {fv_s:.1}s, norms/scales {meta_s:.1}s), resident {resident}",
        (wall - meta_s - fv_s).max(0.0),
        sets.len()
    );
    ensure!(layers == nl + 1, "verified kernel is incomplete");
    if let Some(p) = &pool {
        STREAMED_SETS.fetch_add(sets.len(), std::sync::atomic::Ordering::SeqCst);
        p.save_meta(&crate::fvpool::Meta { key: key.clone(), wfrac: wfrac.clone(), row_fracs: row_fracs.clone(), wbs: wbs.clone(), deltas: deltas.clone(), norms: norms.clone(), weight_fingerprints: Default::default() })?;
        for s in &sets {
            p.put(s)?;
        }
    }
    let k = Arc::new(CachedKernel {
        key,
        nl,
        moe,
        wfrac,
        row_fracs,
        wbs,
        deltas,
        norms,
        mats: resident.then_some(mats),
        source,
        pool,
    });
    all.retain(|old| Arc::strong_count(old) > 1); // drop kernels no session uses
    all.push(k.clone());
    Ok(k)
}

/// One complete set of secret Freivalds vectors for every public map of the kernel, drawn
/// from a fresh OS-seeded generator. Same maps and order as the streaming setup.
/// Largest verifier kernel kept resident in the client (`LATENT0_CLIENT_KERNEL_RESIDENT_MB`,
/// default 4096). Larger kernels are re-streamed from the client's registry copy for each
/// Freivalds set: the client then holds two layers instead of the whole model.
fn client_kernel_resident_max() -> u64 {
    std::env::var("LATENT0_CLIENT_KERNEL_RESIDENT_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4096) << 20
}

fn freivalds_set(k: &CachedKernel) -> Result<FvSet> {
    let mut seed = [0u8; 32];
    rand::rng().fill_bytes(&mut seed);
    let mut rng = rand_chacha::ChaCha20Rng::from_seed(seed);
    let Some(mats) = &k.mats else {
        return freivalds_set_streamed(k, &mut rng).context("re-stream the client's verified kernel for a Freivalds set");
    };
    let mut sets = vec![FvSet::new()];
    let mut prev: Option<&Vec<QMatrix>> = None;
    for layer in 0..=k.nl {
        let mut rngs = [&mut rng];
        fv_visit(&mut sets, &mut rngs, k.nl, layer, &mats[layer], prev, k.moe);
        prev = (layer < k.nl).then_some(&mats[layer]);
    }
    Ok(sets.pop().unwrap())
}

/// The same set as [`freivalds_set`] (same order of random draws), computed while streaming
/// the client's own registry copy: every shard is digest-checked again on this read.
fn freivalds_set_streamed<R: Rng>(k: &CachedKernel, rng: &mut R) -> Result<FvSet> {
    Ok(freivalds_sets_streamed(k, &mut [rng])?.pop().unwrap())
}

/// Several independent sets (one rng each) in ONE pass over the streamed kernel: reading,
/// re-verifying and assembling 14 GB dominates, each extra set only adds its r^T W products.
fn freivalds_sets_streamed<R: Rng>(k: &CachedKernel, rngs: &mut [&mut R]) -> Result<Vec<FvSet>> {
    let (store, man) = k.source.as_ref().context("streamed kernel without a source")?;
    STREAMED_SETS.fetch_add(rngs.len(), std::sync::atomic::Ordering::SeqCst);
    let mut sets: Vec<FvSet> = rngs.iter().map(|_| FvSet::new()).collect();
    let mut prev: Option<Vec<QMatrix>> = None;
    let t_all = Instant::now();
    let mut fv_s = 0f64;
    let use_lazy_fv_moe = lazy_fv_moe_enabled(k.moe, false, true, man.m.body.kernel.fused_rounds);
    if use_lazy_fv_moe {
        let m = k.moe.unwrap();
        crate::registry::stream_backbone_for_client(store, man, m, |layer, bl| {
            while ACTIVE_SESSIONS.load(std::sync::atomic::Ordering::SeqCst) > 0
                && k.pool.as_ref().is_some_and(|p| p.count() > 0)
            {
                std::thread::sleep(Duration::from_millis(200));
            }
            let t = Instant::now();
            fv_visit_backbone(&mut sets, rngs, k.nl, layer, &bl, m);
            fv_s += t.elapsed().as_secs_f64();
            Ok(())
        })?;
    } else {
        crate::registry::stream_kernel_for_client(store, man, None, |layer, v| {
            // Yield between layers when a live inference session is running and the disk pool still
            // has at least one unused Freivalds set, so background refills never starve live tok/s.
            while ACTIVE_SESSIONS.load(std::sync::atomic::Ordering::SeqCst) > 0
                && k.pool.as_ref().is_some_and(|p| p.count() > 0)
            {
                std::thread::sleep(Duration::from_millis(200));
            }
            let t = Instant::now();
            fv_visit(&mut sets, rngs, k.nl, layer, &v, prev.as_ref(), k.moe);
            prev = (layer < k.nl).then_some(v);
            fv_s += t.elapsed().as_secs_f64();
            Ok(())
        })?;
    }
    let all = t_all.elapsed().as_secs_f64();
    eprintln!(
        "freivalds: {} set(s) streamed in {all:.1}s (stream+verify+assemble {:.1}s, r^T W {fv_s:.1}s)",
        sets.len(),
        all - fv_s
    );
    Ok(sets)
}

fn lazy_fv_moe_enabled(
    moe: Option<latent0::model::Moe>,
    resident: bool,
    have_signed_meta: bool,
    fused: bool,
) -> bool {
    if moe.is_none()
        || resident
        || !have_signed_meta
        || fused
        || !matches!(
            moe_routing_from_env(),
            latent0_client::MoeRoutingMode::SparseRoutingDisclosed { .. }
        )
    {
        return false;
    }
    match std::env::var("LATENT0_LAZY_FV_MOE").ok().as_deref() {
        Some("0") | Some("false") | Some("no") => false,
        _ => true,
    }
}

/// Populate `sets` for one layer from [`crate::registry::BackboneLayer`] (lazy MoE verifier mode):
/// computes exact Freivalds vectors for `qkv`, `o`, dense layers, `lm_head`, and `.expert.shared`,
/// while drawing fresh secret challenges `r_gu` / `r_down` for routed MoE experts and leaving their
/// `v_e` vectors to be computed on demand when first routed (unconditional `<= 1/P` soundness).
fn fv_visit_backbone<R: Rng>(
    sets: &mut [FvSet],
    rngs: &mut [&mut R],
    nl: usize,
    layer: usize,
    bl: &crate::registry::BackboneLayer,
    moe: latent0::model::Moe,
) {
    if sets.is_empty() {
        return;
    }
    match bl {
        crate::registry::BackboneLayer::Dense(m) => {
            fv_visit(sets, rngs, nl, layer, m, None, None);
        }
        crate::registry::BackboneLayer::Moe {
            qkv,
            o,
            gu_rows,
            gu_cols,
            down_rows,
            down_cols,
            shared_regions,
        } => {
            // op 0 (qkv) and op 1 (o)
            for (op, q) in [(0usize, qkv), (1usize, o)] {
                let rs: Vec<Vec<u64>> = rngs.iter_mut().map(|rng| rand_vec(*rng, q.rows)).collect();
                let vs = rt_q_batch(q, &rs);
                for ((fvm, r), v_vec) in sets.iter_mut().zip(rs).zip(vs) {
                    fvm.insert((layer, op), (r, v_vec));
                }
            }
            // op 2 (gu) and op 3 (down): draw fresh secret challenge vectors now; leave `v` empty
            // so `ensure_lazy_moe_fv` streams & computes only activated experts on demand.
            let r_gus: Vec<Vec<u64>> = rngs.iter_mut().map(|rng| rand_vec(*rng, *gu_rows)).collect();
            let r_dns: Vec<Vec<u64>> = rngs.iter_mut().map(|rng| rand_vec(*rng, *down_rows)).collect();

            // Precompute always-active `.expert.shared` Freivalds vectors if present.
            let shared_inter = down_cols.saturating_sub(moe.experts * moe.expert_inter);
            if !shared_regions.is_empty() && shared_inter > 0 {
                let gu_name = format!("layers.{layer}.gu");
                let dn_name = format!("layers.{layer}.down");
                let mut v_sh_gu: Vec<Vec<u64>> = vec![vec![0u64; *gu_cols]; sets.len()];
                let mut v_sh_dn: Vec<Vec<u64>> = vec![vec![0u64; shared_inter]; sets.len()];
                let shared_col0 = moe.experts * moe.expert_inter;
                for (tname, rows, cols, q) in shared_regions {
                    if *tname == gu_name {
                        let sub_rs: Vec<&[u64]> =
                            r_gus.iter().map(|r| &r[rows[0]..rows[1]]).collect();
                        let sub_vs = q.rt_mul_batch(&sub_rs);
                        for (s, sv) in sub_vs.iter().enumerate() {
                            for (j, &val) in sv.iter().enumerate() {
                                v_sh_gu[s][cols[0] + j] = add(v_sh_gu[s][cols[0] + j], val);
                            }
                        }
                    } else if *tname == dn_name {
                        let sub_rs: Vec<&[u64]> =
                            r_dns.iter().map(|r| &r[rows[0]..rows[1]]).collect();
                        let sub_vs = q.rt_mul_batch(&sub_rs);
                        for (s, sv) in sub_vs.iter().enumerate() {
                            for (j, &val) in sv.iter().enumerate() {
                                let dst = (cols[0] + j).saturating_sub(shared_col0);
                                if dst < shared_inter {
                                    v_sh_dn[s][dst] = add(v_sh_dn[s][dst], val);
                                }
                            }
                        }
                    }
                }
                for (s, fvm) in sets.iter_mut().enumerate() {
                    fvm.insert(
                        (layer, FV_EXPERT_OP_BASE + moe.experts),
                        (Vec::new(), std::mem::take(&mut v_sh_gu[s])),
                    );
                    fvm.insert(
                        (layer, FV_DOWN_EXPERT_OP_BASE + moe.experts),
                        (Vec::new(), std::mem::take(&mut v_sh_dn[s])),
                    );
                }
            }
            for ((fvm, r_gu), r_dn) in sets.iter_mut().zip(r_gus).zip(r_dns) {
                fvm.insert((layer, 2), (r_gu, Vec::new()));
                fvm.insert((layer, 3), (r_dn, Vec::new()));
            }
        }
    }
}

/// Lazily populate per-expert Freivalds vectors (`v_gu` AND `v_down`) for any routed experts in
/// `sr` not yet computed in `fv`. Invoked immediately after dispatching the round to workers so
/// parallel HTTP streaming of the `<= 8` cold expert shards overlaps with worker computation!
fn ensure_lazy_moe_fv(
    fv: &mut FvSet,
    vctx: &VCtx,
    moe: latent0::model::Moe,
    layer: usize,
    sr: &SparseRound,
) -> Result<()> {
    let mut active: Vec<usize> = Vec::new();
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for &e in &sr.active_experts {
        if e < moe.experts && seen.insert(e) {
            active.push(e);
        }
    }
    for tok_es in &sr.per_token_experts {
        for &e in tok_es {
            if e < moe.experts && seen.insert(e) {
                active.push(e);
            }
        }
    }
    let down_is_lazy = fv.get(&(layer, 3)).is_some_and(|(_, vf)| vf.is_empty());
    let missing: Vec<usize> = active
        .into_iter()
        .filter(|&e| {
            !fv.contains_key(&(layer, FV_EXPERT_OP_BASE + e))
                || (down_is_lazy && !fv.contains_key(&(layer, FV_DOWN_EXPERT_OP_BASE + e)))
        })
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let r_gu = fv
        .get(&(layer, 2))
        .context("missing lazy r_gu challenge")?
        .0
        .clone();
    let r_dn = fv
        .get(&(layer, 3))
        .context("missing lazy r_down challenge")?
        .0
        .clone();
    let gu_name = format!("layers.{layer}.gu");
    let dn_name = format!("layers.{layer}.down");
    let hidden = vctx.man.m.body.tensors[vctx.man.tensor_ix[&gu_name]].cols as usize;
    let half_gu = r_gu.len() / 2;
    let ei = moe.expert_inter;

    let regs = crate::registry::stream_moe_expert_regions(
        &vctx.store,
        &vctx.man,
        layer,
        &missing,
        moe,
    )?;

    // Multi-set lazy fan-out: while the verified expert shard bytes are already in RAM/L3 cache,
    // also compute `(v_gu, v_down)` for any staged unused spare `FvSet`s of the same kernel (each
    // under its own completely independent single-use OS-seeded `r_gu`/`r_down`), eliminating
    // redundant HTTP re-downloads of hot experts on subsequent sessions with ZERO security loss!
    let kernel_key = format!(
        "{}|{}|moe-e{}-i{}",
        vctx.stats.model_digest, vctx.man.m.body.execution_plan_digest, moe.experts, moe.expert_inter
    );
    let mut spare_sets: Vec<FvSet> = {
        let mut g = FV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let mut taken = Vec::new();
        let mut i = 0;
        while i < g.len() {
            if g[i].0 == kernel_key {
                taken.push(g.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
        taken
    };

    let n_total_sets = 1 + spare_sets.len();
    let mut all_r_gu: Vec<Vec<u64>> = Vec::with_capacity(n_total_sets);
    let mut all_r_dn: Vec<Vec<u64>> = Vec::with_capacity(n_total_sets);
    all_r_gu.push(r_gu);
    all_r_dn.push(r_dn);
    let mut valid_spares: Vec<usize> = Vec::new();
    for (si, sp) in spare_sets.iter().enumerate() {
        if let (Some((rg, _)), Some((rd, _))) = (sp.get(&(layer, 2)), sp.get(&(layer, 3))) {
            if rg.len() == all_r_gu[0].len() && rd.len() == all_r_dn[0].len() {
                all_r_gu.push(rg.clone());
                all_r_dn.push(rd.clone());
                valid_spares.push(si);
            }
        }
    }
    let n_sets = all_r_gu.len();

    let mut v_gus: Vec<std::collections::HashMap<usize, Vec<u64>>> = (0..n_sets)
        .map(|_| missing.iter().map(|&e| (e, vec![0u64; hidden])).collect())
        .collect();
    let mut v_dns: Vec<std::collections::HashMap<usize, Vec<u64>>> = (0..n_sets)
        .map(|_| missing.iter().map(|&e| (e, vec![0u64; ei])).collect())
        .collect();

    for (tname, rows, cols, q) in &regs {
        if *tname == gu_name {
            for &e in &missing {
                for &(lo, hi) in &[
                    (e * ei, (e + 1) * ei),
                    (half_gu + e * ei, half_gu + (e + 1) * ei),
                ] {
                    let ov0 = lo.max(rows[0]);
                    let ov1 = hi.min(rows[1]);
                    if ov0 < ov1 {
                        let sub_rs: Vec<Vec<u64>> = all_r_gu
                            .iter()
                            .map(|rg| {
                                if ov0 == rows[0] && ov1 == rows[1] {
                                    rg[rows[0]..rows[1]].to_vec()
                                } else {
                                    let mut masked = vec![0u64; rows[1] - rows[0]];
                                    masked[(ov0 - rows[0])..(ov1 - rows[0])]
                                        .copy_from_slice(&rg[ov0..ov1]);
                                    masked
                                }
                            })
                            .collect();
                        let refs: Vec<&[u64]> = sub_rs.iter().map(|v| v.as_slice()).collect();
                        let sv = q.rt_mul_batch(&refs);
                        for si in 0..n_sets {
                            let dst = v_gus[si].get_mut(&e).unwrap();
                            for (j, &val) in sv[si].iter().enumerate() {
                                dst[cols[0] + j] = add(dst[cols[0] + j], val);
                            }
                        }
                    }
                }
            }
        } else if *tname == dn_name {
            let refs: Vec<&[u64]> = all_r_dn.iter().map(|rd| &rd[rows[0]..rows[1]]).collect();
            let sv = q.rt_mul_batch(&refs);
            for &e in &missing {
                let (lo, hi) = (e * ei, (e + 1) * ei);
                let ov0 = lo.max(cols[0]);
                let ov1 = hi.min(cols[1]);
                if ov0 < ov1 {
                    for si in 0..n_sets {
                        let dst = v_dns[si].get_mut(&e).unwrap();
                        for c in ov0..ov1 {
                            dst[c - lo] = add(dst[c - lo], sv[si][c - cols[0]]);
                        }
                    }
                }
            }
        }
    }

    for &e in &missing {
        if let Some(vg) = v_gus[0].remove(&e) {
            fv.insert((layer, FV_EXPERT_OP_BASE + e), (Vec::new(), vg));
        }
        if let Some(vd) = v_dns[0].remove(&e) {
            fv.insert((layer, FV_DOWN_EXPERT_OP_BASE + e), (Vec::new(), vd));
        }
    }
    for (k_idx, &sp_idx) in valid_spares.iter().enumerate() {
        let sp = &mut spare_sets[sp_idx];
        for &e in &missing {
            if let Some(vg) = v_gus[1 + k_idx].remove(&e) {
                sp.entry((layer, FV_EXPERT_OP_BASE + e))
                    .or_insert_with(|| (Vec::new(), vg));
            }
            if let Some(vd) = v_dns[1 + k_idx].remove(&e) {
                sp.entry((layer, FV_DOWN_EXPERT_OP_BASE + e))
                    .or_insert_with(|| (Vec::new(), vd));
            }
        }
    }
    if !spare_sets.is_empty() {
        let mut g = FV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for sp in spare_sets {
            g.push((kernel_key.clone(), sp));
        }
    }
    Ok(())
}

/// Add one streamed layer's Freivalds pairs to every set using `rt_q_batch` so each matrix is
/// streamed from DRAM ONCE across all sets (same maps and per-set RNG draw order as the resident path).
/// For MoE layers (`op == 2`, `gu`), computes per-expert `v_e = r_e^T W_e` in ONE pass and stores
/// `(layer, FV_EXPERT_OP_BASE + e) -> ([], v_e)` alongside dense `(layer, 2) -> (r, sum_e v_e)`.
fn fv_visit<R: Rng>(
    sets: &mut [FvSet],
    rngs: &mut [&mut R],
    nl: usize,
    layer: usize,
    v: &[QMatrix],
    prev: Option<&Vec<QMatrix>>,
    moe: Option<latent0::model::Moe>,
) {
    if sets.is_empty() {
        return;
    }
    let insert_single = |sets: &mut [FvSet], rngs: &mut [&mut R], key: (usize, usize), q: &QMatrix| {
        let rs: Vec<Vec<u64>> = rngs.iter_mut().map(|rng| rand_vec(*rng, q.rows)).collect();
        let vs = rt_q_batch(q, &rs);
        for ((fvm, r), v_vec) in sets.iter_mut().zip(rs).zip(vs) {
            fvm.insert(key, (r, v_vec));
        }
    };
    let insert_gu_moe = |sets: &mut [FvSet], rngs: &mut [&mut R], layer: usize, q: &QMatrix, m: latent0::model::Moe| {
        let rs: Vec<Vec<u64>> = rngs.iter_mut().map(|rng| rand_vec(*rng, q.rows)).collect();
        let r_refs: Vec<&[u64]> = rs.iter().map(|r| r.as_slice()).collect();
        let groups = moe_gu_expert_groups(m, q.rows);
        let v_groups = q.rt_mul_batch_row_groups(&r_refs, &groups);
        for (s, (fvm, r)) in sets.iter_mut().zip(rs).enumerate() {
            let mut v_dense = vec![0u64; q.cols];
            for (g, vg) in v_groups.iter().enumerate() {
                for (d, &val) in v_dense.iter_mut().zip(&vg[s]) {
                    *d = add(*d, val);
                }
                fvm.insert((layer, FV_EXPERT_OP_BASE + g), (Vec::new(), vg[s].clone()));
            }
            fvm.insert((layer, 2), (r, v_dense));
        }
    };
    let insert_fused = |sets: &mut [FvSet], rngs: &mut [&mut R], key: (usize, usize), a: &QMatrix, b: &QMatrix, c: &QMatrix| {
        let mut r1s = Vec::with_capacity(rngs.len());
        let mut r2s = Vec::with_capacity(rngs.len());
        for rng in rngs.iter_mut() {
            r1s.push(rand_vec(*rng, a.rows));
            r2s.push(rand_vec(*rng, c.rows));
        }
        let vas = rt_q_batch(a, &r1s);
        let vbs = rt_q_batch(b, &r2s);
        let v2s = rt_q_batch(c, &r2s);
        for (idx, fvm) in sets.iter_mut().enumerate() {
            let v1: Vec<u64> = vas[idx].iter().zip(&vbs[idx]).map(|(x, y)| add(*x, *y)).collect();
            let mut r = std::mem::take(&mut r1s[idx]);
            r.extend_from_slice(&r2s[idx]);
            let mut v_all = v1;
            v_all.extend_from_slice(&v2s[idx]);
            fvm.insert(key, (r, v_all));
        }
    };
    if layer < nl {
        for op in 0..4 {
            if op == 2 {
                if let Some(m) = moe {
                    if layer >= m.dense_layers && v[op].rows >= 2 * m.experts * m.expert_inter {
                        insert_gu_moe(sets, rngs, layer, &v[op], m);
                        continue;
                    }
                }
            }
            insert_single(sets, rngs, (layer, op), &v[op]);
        }
        if v.len() > 4 {
            insert_fused(sets, rngs, (layer, 4), &v[1], &v[4], &v[2]);
        }
        if let Some(pv) = prev {
            if pv.len() > 5 {
                insert_fused(sets, rngs, (layer - 1, 5), &pv[3], &pv[5], &v[0]);
            }
        }
    } else {
        insert_single(sets, rngs, (nl, 0), &v[0]);
    }
}

fn fresh_gens(count: usize) -> Vec<rand_chacha::ChaCha20Rng> {
    (0..count)
        .map(|_| {
            let mut seed = [0u8; 32];
            rand::rng().fill_bytes(&mut seed);
            rand_chacha::ChaCha20Rng::from_seed(seed)
        })
        .collect()
}

/// Target size of a large kernel's persistent set pool (`LATENT0_FV_POOL`, default 16). One refill
/// pass reads and SHA-256-verifies the model shards once, while `rt_q_batch` computes 16–32
/// independent single-use sets in one L1-blocked pass (7B set: ~19 MB, 30B set: ~72 MB encrypted).
fn fv_pool_target() -> usize {
    std::env::var("LATENT0_FV_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(16).max(1)
}

fn fv_pool_low_water(target: usize) -> usize {
    std::env::var("LATENT0_FV_POOL_LOW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| (target / 2).max(1))
        .min(target.saturating_sub(1))
}

fn fv_refill_threads() -> usize {
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    std::env::var("LATENT0_FV_REFILL_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| (cpus / 2).clamp(2, 8))
        .clamp(1, cpus)
}

/// Number of live inference sessions currently active in this process. Background Freivalds
/// pool refills politely yield while any session is actively decoding (as long as the pool still
/// has at least one unused set) so background shard streaming & r^T W never starve live tokens.
static ACTIVE_SESSIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct ActiveSessionGuard;

impl ActiveSessionGuard {
    fn acquire() -> Self {
        ACTIVE_SESSIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        ACTIVE_SESSIONS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Top a large kernel's disk pool up to its target in ONE background pass (at most one
/// refill per kernel at a time, using a bounded rayon pool so live sessions keep headroom).
fn spawn_pool_refill(k: &Arc<CachedKernel>) {
    let Some(pool) = &k.pool else { return };
    let target = fv_pool_target();
    let ram_spares = FV_SPARE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|(key, _)| *key == k.key)
        .count();
    let have = pool.count() + ram_spares;
    // Low-water mark: wait until the pool drops to/below low_water (default half capacity) so
    // background refills stay ahead of demand without re-scanning the whole model after every request.
    let low_water = fv_pool_low_water(target);
    if have > low_water {
        return;
    }
    let want = target.saturating_sub(have);
    if want == 0 {
        return;
    }
    {
        let mut busy = FV_REFILLING.lock().unwrap_or_else(|e| e.into_inner());
        if busy.contains(&k.key) {
            return;
        }
        busy.push(k.key.clone());
    }
    let k = k.clone();
    let threads = fv_refill_threads();
    std::thread::spawn(move || {
        // Wait for 1.5s of consecutive idle (zero active sessions) while >= 1 set remains in the
        // disk pool so back-to-back requests never get hit by a background 17 GB shard refill.
        let mut idle_ticks = 0usize;
        while k.pool.as_ref().is_some_and(|p| p.count() > 0) {
            if ACTIVE_SESSIONS.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                idle_ticks = 0;
            } else {
                idle_ticks += 1;
                if idle_ticks >= 6 {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let made = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(anyhow::Error::from).and_then(|tp| tp.install(|| freivalds_sets(&k, want)));
        match made {
            Ok(sets) => {
                for s in &sets {
                    if let Err(e) = k.pool.as_ref().unwrap().put(s) {
                        eprintln!("could not store a Freivalds set: {e:#}");
                    }
                }
            }
            Err(e) => eprintln!("background Freivalds refill failed: {e:#}"),
        }
        FV_REFILLING.lock().unwrap_or_else(|e| e.into_inner()).retain(|x| *x != k.key);
    });
}

/// `count` fresh sets, each from its own OS-seeded generator (one stream for a large kernel).
fn freivalds_sets(k: &CachedKernel, count: usize) -> Result<Vec<FvSet>> {
    if k.mats.is_some() {
        return (0..count).map(|_| freivalds_set(k)).collect();
    }
    let mut gens: Vec<rand_chacha::ChaCha20Rng> = (0..count)
        .map(|_| {
            let mut seed = [0u8; 32];
            rand::rng().fill_bytes(&mut seed);
            rand_chacha::ChaCha20Rng::from_seed(seed)
        })
        .collect();
    let mut refs: Vec<&mut rand_chacha::ChaCha20Rng> = gens.iter_mut().collect();
    freivalds_sets_streamed(k, &mut refs).context("re-stream the client's verified kernel for Freivalds sets")
}

static STREAMED_SETS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Freivalds sets computed by re-streaming a non-resident verifier kernel (tests).
pub fn streamed_freivalds_sets() -> usize {
    STREAMED_SETS.load(std::sync::atomic::Ordering::SeqCst)
}

/// Spare sets kept per kernel (sessions never wait for a refill unless they arrive faster
/// than one refill pass).
const FV_SPARES: usize = 2;

/// Hand a session a never-used vector set and start computing the next one in the
/// background, so session setup does not wait for it. Sets are consumed exactly once.
fn take_fresh_freivalds(k: &Arc<CachedKernel>) -> Result<FvSet> {
    if let Some(pool) = &k.pool {
        // First check RAM-staged spares (populated with hot lazy MoE experts under their own
        // independent single-use secret challenges). Every set is popped & consumed strictly once.
        let staged = {
            let mut spare = FV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            spare
                .iter()
                .position(|(key, _)| *key == k.key)
                .map(|i| spare.swap_remove(i).1)
        };
        let set = match staged {
            Some(s) => s,
            None => match pool.take()? {
                Some(s) => s,
                None => freivalds_set(k)?, // pool exhausted: one pass now, for this session only
            },
        };
        // For lazy MoE models, stage up to 5 unused fresh sets from the disk pool into RAM so
        // this session's lazy expert fetches populate all 5 independent sets in one L3-cached pass.
        if k.moe.is_some() {
            let have_ram = FV_SPARE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|(key, _)| *key == k.key)
                .count();
            let target_ram = 5usize;
            for _ in have_ram..target_ram {
                let Ok(Some(sp)) = pool.take() else { break };
                FV_SPARE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((k.key.clone(), sp));
            }
        }
        spawn_pool_refill(k);
        return Ok(set);
    }
    let spare = {
        let mut spare = FV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.iter().position(|(key, _)| *key == k.key).map(|i| spare.swap_remove(i).1)
    };
    let set = match spare {
        Some(s) => s,
        None => freivalds_set(k)?,
    };
    // at most one background refill per kernel at a time: a refill of a streamed (large)
    // kernel re-reads and re-hashes the whole model, so concurrent sessions must not each
    // start one
    {
        let mut busy = FV_REFILLING.lock().unwrap_or_else(|e| e.into_inner());
        if busy.contains(&k.key) {
            return Ok(set);
        }
        busy.push(k.key.clone());
    }
    let k = k.clone();
    std::thread::spawn(move || {
        // own one-thread pool: never competes with live sessions for the global rayon pool
        let have = FV_SPARE.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(key, _)| *key == k.key).count();
        let want = FV_SPARES.saturating_sub(have).max(1);
        let next = rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(anyhow::Error::from).and_then(|pool| pool.install(|| freivalds_sets(&k, want)));
        match next {
            Ok(sets) => {
                let mut spare = FV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
                for set in sets {
                    if spare.iter().filter(|(key, _)| *key == k.key).count() < FV_SPARES {
                        spare.push((k.key.clone(), set));
                    }
                }
            }
            // a session without a spare computes its own set inline and reports this error
            Err(e) => eprintln!("background Freivalds refill failed: {e:#}"),
        }
        FV_REFILLING.lock().unwrap_or_else(|e| e.into_inner()).retain(|x| *x != k.key);
    });
    Ok(set)
}

/// Expected receipt fields for the parties of the current round.
struct RoundExp {
    /// per cell (party · slices + j)
    attempts: Vec<u64>,
    nonces: Vec<String>,
    in_dig: Vec<String>,
    /// per slice j: the shards and receipt operation name of that slice
    shards: Vec<Vec<String>>,
    opname: Vec<String>,
}

thread_local! {
    /// Per-worker verification facts of the last verified session on this thread that ended
    /// WITHOUT a normal shutdown (an error): who failed verification, who departed, who
    /// answered. The serving daemon reports them with the error so the scheduler can still
    /// quarantine a cheater whose cheating made the job fail.
    static FAILED_SESSION_FACTS: std::cell::RefCell<Option<serde_json::Value>> = const { std::cell::RefCell::new(None) };
}

/// Take the facts of the last failed verified session on this thread (see above).
pub fn take_failed_session_facts() -> Option<serde_json::Value> {
    FAILED_SESSION_FACTS.with(|f| f.borrow_mut().take())
}

fn worker_facts(v: &VStats) -> serde_json::Value {
    serde_json::json!({
        "per_worker": v.per_worker,
        "cheater_endpoint_keys": v.cheater_endpoint_keys,
        "departures": v.departures,
    })
}

impl Drop for SsBackend {
    fn drop(&mut self) {
        // `shutdown` takes `vctx`; still present here means the session ended in an error
        if let Some(v) = self.vctx.as_ref() {
            let facts = worker_facts(&v.stats);
            FAILED_SESSION_FACTS.with(|f| *f.borrow_mut() = Some(facts));
        }
    }
}

pub struct SsBackend {
    /// worker processes, index = party * shards + shard
    parties: Vec<Party>,
    /// logical parties (share holders)
    n: usize,
    /// model pieces: shard sh holds layers ranges[sh] (nl = LM head)
    pub ranges: Vec<(usize, usize)>,
    model: String,
    rx: std::sync::mpsc::Receiver<Result<Frame>>,
    threshold: Option<usize>,
    /// seed-compressed additive shares (upload / n)
    pub seeded: bool,
    fused: bool,
    i32_weights: bool,
    lease_timeout: Duration,
    hedge_deadline: Duration,
    max_lease_strikes: u32,
    max_replacements: usize,
    max_parallel_loads: usize,
    compact_replies: bool,
    /// Tighter empirical Cauchy-Schwarz divisor for compact reply bit-width (`LATENT0_SS_COMPACT_TIGHT`,
    /// default on). Protected by exact F_P Freivalds verification; automatically falls back to
    /// worst-case Cauchy-Schwarz for the remainder of the session if any compact overflow occurs.
    compact_tight: bool,
    legacy_wire: bool,
    activation_bits: i32,
    /// activation precision of fused rounds ([a | h], [m | h']): they carry the raw residual
    /// stream, whose outliers make an 18-bit cap cost ~0.7 logits (`LATENT0_SS_FUSED_ACT_BITS`,
    /// default 28; 0 = no cap). Single-input rounds keep `activation_bits`.
    fused_activation_bits: i32,
    /// masked-relay aggregation (client download / n)
    relay: bool,
    _relay_dir: Option<std::path::PathBuf>,
    rng: rand_chacha::ChaCha20Rng,
    pub mac: bool,
    pub latency: Duration,
    pub stats: SsStats,
    /// weight scale per (layer, op) — public, recomputed client-side
    wfrac: Vec<Vec<i32>>,
    /// per-row weight scales (16-bit matrices) and weight bit-width per (layer, op)
    row_fracs: Vec<Vec<Option<Vec<i32>>>>,
    wbs: Vec<Vec<i32>>,
    deltas: Vec<Vec<Option<i32>>>,
    nl: usize,
    hidden: usize,
    moe: Option<latent0::model::Moe>,
    moe_routing: latent0_client::MoeRoutingMode,
    /// Freivalds check vectors per (layer, op), if enabled.
    freivalds: Option<std::collections::HashMap<(usize, usize), (Vec<u64>, Vec<u64>)>>,
    pub freivalds_setup_s: f64,
    /// max row L2 norm of every public integer matrix (layer, matrix index)
    norms: Vec<Vec<f64>>,
    /// rounds in which a party missed the hedge deadline (active-set selection)
    strikes: Vec<u32>,
    /// Exponentially smoothed round-trip latency (seconds) per party for straggler-aware
    /// active-set selection when `n > t + 1` (periodically rotates spares so all parties stay verified).
    party_rtt_ema: Vec<f64>,
    /// Smoothed pure network RTT per party (`(reply_wall - worker_compute_s).max(0.0)`),
    /// separating real WAN latency from local CPU compute on large models (7B+).
    party_net_rtt_ema: Vec<f64>,
    rtx: std::sync::mpsc::Sender<Result<Frame>>,
    spawn: SpawnCfg,
    /// Experiment 6 verified-mode state (None = classic mode)
    pub vctx: Option<VCtx>,
    /// shares to reuse when a round is retried on a replacement worker
    retry_vecs: Option<Vec<Vec<WireShare>>>,
    last_vecs: Option<Vec<Vec<WireShare>>>,
    /// per-slice shares to reuse on retry for expert-sliced `down` rounds (`slices > 1`)
    retry_slice_vecs: Option<Vec<Vec<Vec<WireShare>>>>,
    last_slice_vecs: Option<Vec<Vec<Vec<WireShare>>>>,
    /// abandoned worker processes (replaced); reaped at shutdown
    retired: Vec<Party>,
    /// expected replies not yet received: (process uid, seq) -> (slot, sent at)
    pending: std::collections::HashMap<(u64, u64), (usize, Instant)>,
    /// MB slicing: cells per piece per party (1 = unsliced). Process index
    /// k = party · cells + piece · slices + j, cell j computing output-row slice j of `slices`.
    slices: usize,
    /// this round's received slices per party (merged into one party reply when complete)
    slice_buf: std::collections::HashMap<usize, Vec<Option<(f64, Vec<OutVec>)>>>,
    /// cells pinned as faulty in the current round (receipt or per-slice Freivalds failure)
    bad_cells: Vec<usize>,
    /// (layer, op) of the round in flight (the LM head is (nl, 0))
    round_op: (usize, usize),
    /// replies later than the lease (or never) per slot: the replacement trigger
    lease_misses: Vec<u32>,
    /// Per-round critical-path timing scratch (accumulated inside `recv_round`, flushed per round)
    in_decode_phase: bool,
    noise_start_ns: (u64, u64),
    decode_noise_start_ns: (u64, u64),
    round_ser_down_s: f64,
    round_verify_rcpt_s: f64,
    round_worker_sign_max_s: f64,
    round_bytes_down: u64,
    /// RAII guard tracking live sessions so background Freivalds refills yield during decode
    _active_session: ActiveSessionGuard,
    /// precomputed seed-party replies (`LATENT0_SS_PRECOMPUTE`), see [`Prefetch`]
    pre: Prefetch,
    /// True when this session uses distributed Shamir Freivalds preprocessing (dense + lazy MoE).
    dist_fv_active: bool,
    /// Tiny per-session LRU cache (<= 256 tokens, < 2 MB) of remote DPF-PIR decoded embeddings.
    embed_pir_cache: std::collections::HashMap<u32, Vec<f64>>,
    embed_pir_order: std::collections::VecDeque<u32>,
    /// Optional cooperative cancellation flag (e.g. from API task timeout / client disconnect).
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Z_{2^32} 2-party additive ring fast tier enabled (n == 2, threshold == None, slices == 1).
    ring32: bool,
    /// Tighter 7-sigma Cauchy-Schwarz divisor for ring32 dynamic activation scaling; automatically
    /// disables itself if any wraparound fallback ever occurs in the session.
    ring32_tight: bool,
    /// Active ring wire bit-width (`16..=32`, default `24` = 3 B/elem = -25% bytes).
    /// Auto-escalates to `32` if any wraparound fallback occurs.
    ring_bits: u8,
}

/// (layer, op, tokens, input width) of a dense round: all a seed party's request depends on.
type RoundKey = (usize, usize, usize, usize);
/// A round without its token count: the op sequence of a pass does not depend on it.
type OpKey = (usize, usize, usize);

fn op_key(k: RoundKey) -> OpKey {
    (k.0, k.1, k.3)
}

/// Learned round sequence per model, shared by every session of this process (the hosted
/// verifier is long-lived), so prefill and the first decode pass of later requests are
/// precomputed too: `(layer, op, width) -> next (layer, op, width)`.
static ROUND_SEQUENCE: std::sync::Mutex<Vec<(String, std::collections::HashMap<OpKey, OpKey>)>> = std::sync::Mutex::new(Vec::new());

/// On-disk copy of the learned round sequence (`$XDG_CACHE_HOME/latent0/round-seq/<model>.json`),
/// so the first request of a fresh process (and the first long-prompt pass) is precomputed too:
/// before, every API restart paid one fully serial pass per path (16 s at 150 ms in
/// `results/latency-aware.md`). It holds only the protocol's public op structure
/// (layer, op, width), never data. `LATENT0_ROUND_SEQ_CACHE=0` disables it.
fn round_seq_path(model: &str) -> Option<std::path::PathBuf> {
    if matches!(std::env::var("LATENT0_ROUND_SEQ_CACHE").ok().as_deref(), Some("0" | "false" | "no" | "off")) {
        return None;
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))?;
    let name: String = model.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' }).collect();
    Some(base.join("latent0").join("round-seq").join(format!("{name}.json")))
}

fn load_round_seq(model: &str) -> std::collections::HashMap<OpKey, OpKey> {
    round_seq_path(model)
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice::<Vec<(OpKey, OpKey)>>(&b).ok())
        .map(|v| v.into_iter().collect())
        .unwrap_or_default()
}

fn save_round_seq(model: &str, seq: &std::collections::HashMap<OpKey, OpKey>) {
    let Some(path) = round_seq_path(model) else { return };
    let v: Vec<(&OpKey, &OpKey)> = seq.iter().collect();
    let (Some(dir), Ok(bytes)) = (path.parent(), serde_json::to_vec(&v)) else { return };
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::create_dir_all(dir).is_ok() && std::fs::write(&tmp, bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// The learned sequence of `model` in `g`, loaded from disk the first time.
fn round_seq_slot(g: &mut Vec<(String, std::collections::HashMap<OpKey, OpKey>)>, model: &str) -> usize {
    match g.iter().position(|(m, _)| m == model) {
        Some(p) => p,
        None => {
            g.push((model.to_owned(), load_round_seq(model)));
            g.len() - 1
        }
    }
}

/// Predictions cross a pass boundary (last layer -> layer 0, where the token count can change)
/// only for decode-sized passes: a long prompt never queues prompt-sized work on seed workers.
const PRE_CROSS_PASS_MAX_TOKENS: usize = 32;
/// Upper bound on prefetched rounds in flight (about one decode pass of a 30-layer model).
const PRE_MAX_DEPTH: usize = 64;
/// Clean rounds after a failure / replacement before precomputed seed replies resume.
const PRE_RESUME_CLEAN: usize = 8;
/// Upper bound on the (estimated) bytes of prefetched replies held at once.
const PRE_MAX_STASH_BYTES: usize = 256 << 20;

/// Precomputed seed-party replies (`LATENT0_SS_PRECOMPUTE=1`, Shamir t=2/n=3, dense rounds).
///
/// Two of the three Shamir shares are pure PRF output (32-byte seeds): those parties' replies
/// `W·PRF(seed)` do not depend on the client's input. The round sequence of a decode pass is
/// fixed, so the client learns it (`next`) and sends the two seed parties their ordinary,
/// fully receipted requests for the next `depth` rounds ahead of time with seeds it picks now.
/// At round time only the full-share party gets a request: the round waits for ONE reply (the
/// seed replies arrived earlier and wait in `stash`). Each worker still sees one share slot;
/// every reply is still Freivalds-checked on its own (full-reply path) and receipt-verified.
/// A mispredicted round discards the queue and runs normally; any failure turns this off.
#[derive(Default)]
struct Prefetch {
    on: bool,
    /// clean rounds still to wait after a failure / replacement / retry before prefetching
    /// resumes (0 = active). A hiccup no longer turns precompute off for the whole session,
    /// which used to leave every later round waiting on the farthest worker.
    cooldown: usize,

    depth: usize,
    seed_slots: Vec<usize>,
    full_slot: usize,
    queue: std::collections::VecDeque<PreReq>,
    last_key: Option<RoundKey>,
    /// replies to prefetched requests that arrived before their round
    stash: std::collections::HashMap<(u64, u64), Frame>,
    /// prefetched (uid, seq) not yet claimed by a round
    outstanding: std::collections::HashSet<(u64, u64)>,
    /// prefetched (uid, seq) of dropped predictions: their replies are discarded
    discard: std::collections::HashSet<(u64, u64)>,
    /// claimed prefetched (uid, seq): their reply time counts from the early send, so it is
    /// not a latency sample (it would make seed parties look slow)
    no_ema: std::collections::HashSet<(u64, u64)>,
}

struct PreReq {
    key: RoundKey,
    /// the slot assignment this request was made under (seeds at `seed_slots`, full share at `full_slot`)
    seed_slots: Vec<usize>,
    full_slot: usize,
    seeds: Vec<[u8; 32]>,
    cells: Vec<PreCell>,
    ring32: bool,
    ring_bits: u8,
}

struct PreCell {
    slot: usize,
    uid: u64,
    seq: u64,
    attempt: u64,
    nonce: String,
    in_dig: String,
}

/// Hard per-reply deadline (`LATENT0_LEASE_MS`, default 30 s). Missing the soft hedge
/// deadline only escalates the round to the spares; missing the lease gets a worker replaced.
/// Upper bound for a worker's job setup (cold shard downloads included):
/// `LATENT0_SETUP_TIMEOUT_S`, default 1800 s. Dead workers are detected within ~1 s regardless.
fn setup_timeout() -> Duration {
    Duration::from_secs(std::env::var("LATENT0_SETUP_TIMEOUT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(1800))
}

pub fn lease_dur() -> Duration {
    Duration::from_millis(std::env::var("LATENT0_LEASE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(30_000))
}

impl SsBackend {
    pub fn start(public: &latent0::model::PublicModel, n: usize, mac: bool, latency: Duration, malicious: &[(usize, String)], threads: usize) -> Result<Self> {
        Self::start_with(public, n, mac, false, latency, malicious, threads)
    }

    /// `freivalds`: verify every round with a secret random projection (worker cost 1x)
    /// instead of (or in addition to) the α-MAC (worker cost 2x).
    pub fn start_with(public: &latent0::model::PublicModel, n: usize, mac: bool, freivalds: bool, latency: Duration, malicious: &[(usize, String)], threads: usize) -> Result<Self> {
        Self::start_full(public, n, None, mac, freivalds, latency, malicious, threads)
    }

    /// `threshold = Some(t)`: Shamir t-of-n sharing (privacy against t colluders, the
    /// client proceeds with the first t+1 responses => tolerates n-t-1 stragglers/dropouts).
    #[allow(clippy::too_many_arguments)]
    pub fn start_full(public: &latent0::model::PublicModel, n: usize, threshold: Option<usize>, mac: bool, freivalds: bool, latency: Duration, malicious: &[(usize, String)], threads: usize) -> Result<Self> {
        let mut config = latent0_client::SessionConfig::new(n);
        config.threshold = threshold;
        config.verify_mac = mac;
        config.verify_freivalds = freivalds;
        config.expected_round_latency = latency;
        config.malicious_parties = malicious.to_vec();
        config.worker_threads = threads;
        // Binary-only compatibility adapter for the existing environment configuration.
        config.model_id = Some(crate::model_id());
        config.shards = crate::shard::shards_env();
        config.shard_plan = std::env::var("LATENT0_SHARD_PLAN")
            .ok()
            .map(|plan| crate::shard::parse_plan(&plan))
            .transpose()?;
        config.fused_rounds = fused_enabled();
        config.i32_weights = std::env::var_os("LATENT0_SS_I32").is_some();
        config.verified_workers = std::env::var_os("LATENT0_VERIFIED").is_some();
        config.masked_relay = std::env::var_os("LATENT0_SS_RELAY").is_some();
        config.encrypt_worker_links = crate::channel::links_encrypted();
        config.slices = std::env::var("LATENT0_SLICES").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize).max(1);
        config.full_vector_shares = std::env::var_os("LATENT0_SS_FULL_SHARES").is_some();
        config.lease_timeout = Duration::from_millis(
            std::env::var("LATENT0_LEASE_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(30_000),
        );
        config.hedge_deadline = Duration::from_millis(
            std::env::var("LATENT0_SS_HEDGE_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(250),
        );
        config.max_lease_strikes = std::env::var("LATENT0_LEASE_STRIKES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        config.max_replacements = std::env::var("LATENT0_MAX_REPLACEMENTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        config.max_parallel_loads = std::env::var("LATENT0_LOAD_PARALLEL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX)
            .max(1);
        config.compact_replies = std::env::var("LATENT0_SS_COMPACT")
            .map(|v| v != "0")
            .unwrap_or(true);
        config.legacy_wire = std::env::var_os("LATENT0_SS_LEGACY_WIRE").is_some();
        config.activation_bits = act_bits();
        config.registry_dir = std::env::var_os("LATENT0_REGISTRY_DIR").map(PathBuf::from);
        if config.verified_workers {
            let reg_dir = config.registry_dir.clone().unwrap_or_else(latent0_registry::default_dir);
            if let Some(ref model_id) = config.model_id {
                config.fused_rounds = fused_for_model(model_id, config.i32_weights, &reg_dir);
            }
        }
        config.cdn_dir = std::env::var_os("LATENT0_CDN_DIR").map(PathBuf::from);
        config.workers_root = std::env::var_os("LATENT0_WORKERS_ROOT").map(PathBuf::from);
        config.ledger_dir = std::env::var_os("LATENT0_LEDGER_DIR").map(PathBuf::from);
        config.worker_memory_limit_bytes = std::env::var("LATENT0_WORKER_MEM_BYTES")
            .ok()
            .and_then(|v| v.parse().ok());
        config.worker_cache_limit_bytes = std::env::var("LATENT0_CACHE_MAX_BYTES")
            .ok()
            .and_then(|v| v.parse().ok());
        config.worker_executable = std::env::var_os("LATENT0_CKKS_EXE").map(PathBuf::from);
        config.worker_home = std::env::var_os("HOME").map(PathBuf::from);
        config.worker_hf_home = std::env::var_os("HF_HOME").map(PathBuf::from);
        config.worker_hf_hub_cache = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from);
        config.moe_routing = moe_routing_from_env();
        config.worker_transport = match std::env::var("LATENT0_SS_TRANSPORT").as_deref() {
            Ok("in-process") | Err(std::env::VarError::NotPresent) => {
                latent0_client::WorkerTransportMode::InProcess
            }
            Ok("websocket") => latent0_client::WorkerTransportMode::WebSocket,
            Ok(other) => anyhow::bail!("unknown LATENT0_SS_TRANSPORT `{other}`; expected `in-process` or `websocket`"),
            Err(std::env::VarError::NotUnicode(_)) => anyhow::bail!("LATENT0_SS_TRANSPORT must be UTF-8"),
        };
        Self::start_configured(public, config)
    }

    /// Start with explicit typed startup configuration. Runtime controls such as leases and
    /// relay paths remain in the experimental process adapter for now.
    pub fn start_configured(public: &latent0::model::PublicModel, config: latent0_client::SessionConfig) -> Result<Self> {
        let _active_session = ActiveSessionGuard::acquire();
        config.validate()?;
        let n = config.parties;
        let threshold = config.threshold;
        let mac = config.verify_mac;
        let freivalds = config.verify_freivalds;
        let latency = config.expected_round_latency;
        let malicious = config.malicious_parties;
        let threads = config.worker_threads;
        let model = config
            .model_id
            .unwrap_or_else(|| latent0::model::DEFAULT_MODEL_ID.to_string());
        let fused = config.fused_rounds;
        let i32_weights = config.i32_weights;
        let encrypted = config.encrypt_worker_links;
        let full_vector_shares = config.full_vector_shares;
        let lease_timeout = config.lease_timeout;
        let hedge_deadline = config.hedge_deadline;
        let max_lease_strikes = config.max_lease_strikes;
        let max_replacements = config.max_replacements;
        let max_parallel_loads = config.max_parallel_loads.max(1);
        let compact_replies = config.compact_replies;
        let legacy_wire = config.legacy_wire;
        let activation_bits = config.activation_bits;
        let cancel = config.cancel.clone();
        let (rtx, rx) = std::sync::mpsc::channel::<Result<Frame>>();
        let relay = threshold.is_none() && config.masked_relay;
        let relay_dir = if relay {
            let d = std::env::temp_dir().join(format!("l0relay-{}-{}", std::process::id(), rand::random::<u32>()));
            std::fs::create_dir_all(&d)?;
            Some(d)
        } else {
            None
        };
        // Model sharding: every logical party i is `shards` worker processes, process
        // (i, sh) holding piece `ranges[sh]` of the model. Workers start empty and are
        // told what to load (see `load_pieces`).
        let ranges = crate::shard::plan_ranges_with(
            &public.transformer.cfg,
            config.shards,
            config.shard_plan.as_deref(),
        )?;
        let shards = ranges.len();
        let slices = config.slices.max(1);
        ensure!(
            slices == 1 || (config.verified_workers && relay_dir.is_none()),
            "MB slicing (slices > 1) needs verified workers and no masked relay"
        );
        ensure!(slices <= 64, "at most 64 slices per piece");
        let cells = shards * slices;
        if let Some(d) = &relay_dir {
            for sh in 0..shards {
                std::fs::create_dir_all(d.join(format!("s{sh}")))?;
            }
        }
        // Experiment 6: verified mode (registry-signed shards from the CDN, receipts, checkpoints)
        let mut vctx = if config.verified_workers {
            Some(VCtx::open(
                fused,
                &model,
                i32_weights,
                config.registry_dir.as_deref(),
                config.cdn_dir.as_deref(),
                config.workers_root.as_deref(),
                config.ledger_dir.as_deref(),
                config.worker_memory_limit_bytes,
                config.worker_cache_limit_bytes,
            )?)
        } else {
            None
        };
        let freivalds = freivalds || vctx.is_some();
        let spawn = SpawnCfg {
            n,
            shards: cells,
            threads,
            executable: config.worker_executable.clone(),
            home: config.worker_home.clone(),
            hf_home: config.worker_hf_home.clone(),
            hf_hub_cache: config.worker_hf_hub_cache.clone(),
            transport: config.worker_transport,
            endpoints: config.worker_endpoints.clone(),
            replacement_endpoints: config.replacement_endpoints.clone(),
            spare_provider: config.spare_provider.clone(),
            relay_dir: relay_dir.clone(),
            encrypted,
            env: vctx.as_ref().map(|v| v.worker_env.clone()).unwrap_or_default(),
        };
        // first connection attempts to every cell in parallel (TCP/WS, Noise, HELLO are a few
        // round trips each: over a WAN, serial setup cost seconds per request); failures are
        // then substituted one by one below exactly as before
        let mut firsts = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..n)
                .flat_map(|i| (0..cells).map(move |sh| (i, sh)))
                .map(|(i, sh)| {
                    let mal = malicious.iter().find(|(k, _)| *k == i).map(|(_, m)| m.clone());
                    let dir = vctx.as_ref().map(|v| v.root.join(format!("w{i}-s{sh}")));
                    let (spawn, rtx) = (&spawn, &rtx);
                    sc.spawn(move || spawn_party(spawn, rtx, i, sh, i * cells + sh, mal.as_deref(), dir.as_deref(), &format!("op-{i}"), None))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("worker connect panicked")))).collect::<Vec<Result<Party>>>()
        })
        .into_iter();
        let mut parties = Vec::new();
        for i in 0..n {
            // cell sh of party i (a piece, or one row slice of a piece when slicing)
            for sh in 0..cells {
                let mal = malicious.iter().find(|(k, _)| *k == i).map(|(_, m)| m.clone());
                let dir = vctx.as_ref().map(|v| v.root.join(format!("w{i}-s{sh}")));
                let k = i * cells + sh;
                let p = match firsts.next().context("one connection attempt per cell")? {
                    Ok(p) => p,
                    // a remote worker that is gone before the session starts (S5): substitute a
                    // configured spare or one requested from the scheduler now. It is pinned and
                    // admitted through the exposure ledger at job setup like any party.
                    Err(e) if spawn.endpoints.get(k).is_some() && vctx.is_some() => {
                        let mut refused = vec![format!("connect: {e:#}")];
                        let mut got = None;
                        for _ in 0..6 {
                            let v = vctx.as_mut().unwrap();
                            v.replacements_made += 1;
                            let c = v.replacements_made;
                            let cand = match spawn.replacement_endpoints.get(c - 1) {
                                Some(e) => Some(e.clone()),
                                None => match &spawn.spare_provider {
                                    Some(p) => match (p.0)(i, sh) {
                                        Ok(Some(e)) => {
                                            v.stats.fresh_spares_requested += 1;
                                            Some(e)
                                        }
                                        Ok(None) => None,
                                        Err(e) => {
                                            refused.push(format!("spare request: {e}"));
                                            None
                                        }
                                    },
                                    None => None,
                                },
                            };
                            let Some(cand) = cand else { break };
                            match spawn_party(&spawn, &rtx, i, sh, k, mal.as_deref(), dir.as_deref(), &format!("op-{i}"), Some(&cand)) {
                                Ok(p) => {
                                    got = Some(p);
                                    break;
                                }
                                Err(e) => refused.push(format!("connect: {e:#}")),
                            }
                        }
                        let v = vctx.as_mut().unwrap();
                        v.stats.startup_substitutions.push(format!("slot {i}: {}", refused.join("; ")));
                        got.with_context(|| format!("worker for slot {i} is unreachable at session start and no replacement is available: {refused:?}"))?
                    }
                    Err(e) => return Err(e),
                };
                parties.push(p);
            }
        }
        if let Some(v) = vctx.as_mut() {
            v.stats.workers = parties.iter().filter_map(|p| p.worker.as_ref().map(|w| w.hello.clone())).collect();
        }
        let nl = public.transformer.cfg.num_hidden_layers;
        let moe = public.transformer.cfg.moe;
        let moe_routing = config.moe_routing;
        let moe_routing_label = match (moe, moe_routing) {
            (Some(_), latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: 0 }) => {
                eprintln!(
                    "[privacy] opt-in sparse MoE routing ENABLED (mode=sparse-routing-disclosed): \
                     active expert IDs per MoE layer are disclosed to the workers executing those layers; \
                     activation shares remain Shamir-protected and Freivalds verification remains exact (<= 1/P)."
                );
                "sparse-routing-disclosed"
            }
            (Some(_), latent0_client::MoeRoutingMode::SparseRoutingDisclosed { dense_prefix_layers: k }) => {
                eprintln!(
                    "[privacy] opt-in sparse MoE routing ENABLED (mode=sparse-prefix-{k}-dense): \
                     layers 0..{k} execute densely; active expert IDs for layers >= {k} are disclosed to workers."
                );
                "sparse-l0-dense"
            }
            _ => "dense-strict",
        };
        if moe.is_some() && !matches!(moe_routing, latent0_client::MoeRoutingMode::DenseStrict) {
            ensure!(
                !fused,
                "sparse MoE execution requires unfused mode (set LATENT0_SS_UNFUSED=1 or register #unfused / #unfused-q4)"
            );
        }
        // public metadata (fixed-point scale of every public matrix) and, optionally, the
        // secret Freivalds vectors — computed while STREAMING the quantised weights, so the
        // client never holds a full quantised copy
        let mut seed = [0u8; 32];
        rand::rng().fill_bytes(&mut seed);
        let mut rng = rand_chacha::ChaCha20Rng::from_seed(seed);
        let t = Instant::now();
        let mut wfrac: Vec<Vec<i32>> = Vec::new();
        let mut row_fracs: Vec<Vec<Option<Vec<i32>>>> = Vec::new();
        let mut wbs: Vec<Vec<i32>> = Vec::new();
        let mut deltas: Vec<Vec<Option<i32>>> = Vec::new();
        let mut norms: Vec<Vec<f64>> = Vec::new();
        let mut fvm = std::collections::HashMap::new();
        let mut prev: Option<(usize, Vec<QMatrix>)> = None;
        let ring32 = (config.ring32
            || matches!(std::env::var("LATENT0_SS_RING32").ok().as_deref(), Some("1" | "true" | "yes" | "on")))
            && n == 2
            && threshold.is_none()
            && slices == 1
            && !mac
            && !relay
            && !legacy_wire;
        let vmode = verify_mode_from_env();
        let dist_preconditions_ok = freivalds
            && vctx.is_some()
            && slices == 1
            && (threshold.is_some_and(|t| n >= t + 2) || (ring32 && threshold.is_none() && n == 2));
        if matches!(vmode, VerifyMode::Distributed) && freivalds && !dist_preconditions_ok {
            let reason = if vctx.is_none() {
                "verified mode with pinned coordinator key is required"
            } else if slices != 1 {
                "distributed Freivalds requires slices == 1"
            } else {
                "distributed Freivalds requires n >= t + 2 distinct operators (e.g. t=1/n=3 or t=2/n=4) or 2-party ring32; refusing to silently lower threshold t"
            };
            bail!("LATENT0_VERIFY_MODE=distributed cannot run on this quorum (n={n}, t={threshold:?}, slices={slices}): {reason}");
        }
        let use_dist_fv = !matches!(vmode, VerifyMode::Centralized) && dist_preconditions_ok;
        let mut dist_pool: Option<crate::fvpool::Pool> = None;
        let mut need_dist_fv = false;
        let mut dist_fv_active = false;
        let mut dist_weight_fingerprints: std::collections::BTreeMap<String, String> =
            std::collections::BTreeMap::new();
        let dist_skip_lm_head = matches!(
            std::env::var("LATENT0_CLIENT_LM_HEAD").ok().as_deref(),
            Some("1" | "true" | "on" | "yes")
        ) && crate::full::local_lm_head_possible(public);
        let dist_fused_only = fused
            && std::env::var("LATENT0_PREFILL_PLAIN_MIN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                == Some(0);
        if use_dist_fv {
            let v = vctx.as_mut().unwrap();
            let dist_tag = match threshold {
                Some(t_deg) => format!("dist-fv-t{t_deg}"),
                None => "dist-fv-add2".to_string(),
            };
            let dist_key = format!(
                "{}|{}|{}{}{}",
                v.stats.model_digest,
                v.man.m.body.execution_plan_digest,
                dist_tag,
                if dist_fused_only { "|fused-only" } else { "" },
                if dist_skip_lm_head { "|no-head" } else { "" },
            );
            let pool = crate::fvpool::Pool::open(&v.store.dir, &dist_key)?;
            let cached = pool.load_meta();
            let meta = if let Some(m) = cached.filter(|m| !m.weight_fingerprints.is_empty()) {
                Some(m)
            } else if let Ok(Some(m)) = crate::registry::fetch_signed_verifier_meta(&v.store, &v.man, &v.stats.model_digest) {
                let mut m_dist = m.clone();
                m_dist.key = dist_key.clone();
                let _ = pool.save_meta(&m_dist);
                Some(m)
            } else {
                pool.load_meta()
            };
            if let Some(m) = meta {
                wfrac = m.wfrac;
                row_fracs = m.row_fracs;
                wbs = m.wbs;
                deltas = m.deltas;
                norms = m.norms;
                dist_weight_fingerprints = m.weight_fingerprints;
                dist_fv_active = true;
                // Sparse MoE uses on-demand per-expert distributed preprocessing (each session draws fresh r_gu/r_down)
                let reuse_pool = kernel_cache_enabled() && moe.is_none();
                if reuse_pool {
                    if let Some(s) = pool.take()? {
                        fvm = s;
                        v.stats.verification_mode = "distributed-shamir-preprocess".into();
                    } else {
                        need_dist_fv = true;
                    }
                    dist_pool = Some(pool);
                } else {
                    need_dist_fv = true;
                }
            } else if matches!(vmode, VerifyMode::Distributed) {
                bail!("LATENT0_VERIFY_MODE=distributed requested, but signed verifier-meta is missing for {model}");
            } else {
                eprintln!("note: signed verifier-meta is absent for {model}; falling back to centralized shard streaming");
            }
        } else if matches!(vmode, VerifyMode::Auto) && freivalds && vctx.is_some() && !dist_preconditions_ok {
            eprintln!(
                "note: distributed Freivalds requires n >= t + 2 (got n={n}, t={threshold:?}, slices={slices}); using centralized verification without lowering threshold"
            );
        }
        let cached = if !need_dist_fv && wfrac.is_empty() {
            match &vctx {
                Some(v) if kernel_cache_enabled() => Some(cached_kernel(v, moe)?),
                _ => None,
            }
        } else {
            None
        };
        if !need_dist_fv && !wfrac.is_empty() {
            // already populated from isolated dist-fv pool
        } else if need_dist_fv {
            // metadata loaded in <0.1s from signed verifier-meta; Freivalds vectors will be
            // preprocessed over the real Noise NK worker links right after `load_pieces`.
        } else if let Some(k) = &cached {
            // long-lived client: the signed kernel was verified once; every session still
            // gets its own fresh secret Freivalds vectors (precomputed or computed now)
            wfrac = k.wfrac.clone();
            row_fracs = k.row_fracs.clone();
            wbs = k.wbs.clone();
            deltas = k.deltas.clone();
            norms = k.norms.clone();
            if freivalds {
                fvm = take_fresh_freivalds(k)?;
            }
        } else {
            let mut sets_one = vec![FvSet::new()];
            let mut on_layer = |layer: usize, v: Vec<QMatrix>| -> Result<()> {
                wfrac.push(v.iter().map(|q| q.frac).collect());
                row_fracs.push(v.iter().map(|q| q.row_frac.clone()).collect());
                wbs.push(v.iter().map(|q| q.wbits_of()).collect());
                deltas.push(v.iter().map(|q| q.align_delta).collect());
                norms.push(v.iter().map(|q| q.max_row_norm()).collect());
                if !freivalds {
                    return Ok(());
                }
                let prev_ref = prev.as_ref().map(|(_, pv)| pv);
                let mut rngs = [&mut rng];
                fv_visit(&mut sets_one, &mut rngs, nl, layer, &v, prev_ref, moe);
                if layer < nl {
                    prev = Some((layer, v));
                }
                Ok(())
            };
            match &vctx {
                // the verifier's reference matrices come from the coordinator's signed registry
                // (every shard re-hashed against the manifest), never from the workers
                Some(v) => crate::registry::stream_kernel_for_client(&v.store, &v.man, None, &mut on_layer)?,
                None => {
                    stream_quantized_opts(&model, fused, i32_weights, None, &mut on_layer)?;
                }
            }
            fvm = sets_one.pop().unwrap();
        }
        let fv = if freivalds && !need_dist_fv { Some(fvm) } else { None };
        let freivalds_setup_s = t.elapsed().as_secs_f64();
        let mut me = Self {
            parties,
            n,
            ranges: ranges.clone(),
            model,
            rx,
            threshold,
            seeded: !full_vector_shares,
            fused,
            i32_weights,
            lease_timeout,
            hedge_deadline,
            max_lease_strikes,
            max_replacements,
            max_parallel_loads,
            compact_replies,
            compact_tight: !matches!(
                std::env::var("LATENT0_SS_COMPACT_TIGHT").ok().as_deref(),
                Some("0" | "false" | "no" | "off")
            ),
            legacy_wire,
            activation_bits,
            fused_activation_bits: fused_act_bits(activation_bits),
            relay,
            _relay_dir: relay_dir,
            rng,
            mac,
            latency,
            stats: SsStats {
                parties: n,
                mac,
                threshold,
                moe_routing_mode: moe_routing_label.into(),
                embedding_mode: if public.has_local_embeddings() { "local".into() } else { "remote-dpf-pir".into() },
                static_client_bytes: crate::registry::last_client_bundle_bytes().0,
                static_client_downloaded_bytes: crate::registry::last_client_bundle_bytes().1,
                ..Default::default()
            },
            wfrac,
            row_fracs,
            wbs,
            deltas,
            nl,
            hidden: public.transformer.cfg.hidden_size,
            moe,
            moe_routing,
            freivalds: fv,
            freivalds_setup_s,
            norms,
            strikes: vec![0; n],
            party_rtt_ema: vec![0.0; n],
            party_net_rtt_ema: vec![0.0; n],
            rtx,
            spawn,
            vctx,
            retry_vecs: None,
            last_vecs: None,
            retry_slice_vecs: None,
            last_slice_vecs: None,
            retired: Vec::new(),
            pending: std::collections::HashMap::new(),
            lease_misses: vec![0; n * shards * slices],
            slices,
            slice_buf: std::collections::HashMap::new(),
            bad_cells: Vec::new(),
            round_op: (0, 0),
            in_decode_phase: false,
            noise_start_ns: crate::channel::noise_timings_ns(),
            decode_noise_start_ns: (0, 0),
            round_ser_down_s: 0.0,
            round_verify_rcpt_s: 0.0,
            round_worker_sign_max_s: 0.0,
            round_bytes_down: 0,
            _active_session,
            pre: Prefetch {
                // default on where it applies (any Shamir threshold t >= 1 with n >= t + 1,
                // or 2-party additive ring32); LATENT0_SS_PRECOMPUTE=0 turns it off
                on: !matches!(std::env::var("LATENT0_SS_PRECOMPUTE").as_deref(), Ok("0" | "false" | "no" | "off"))
                    && (threshold.is_some_and(|t| t >= 1 && n >= t + 1) || ring32)
                    && slices == 1
                    && !mac
                    && !relay
                    && !full_vector_shares
                    && !legacy_wire,
                // minimum depth; it grows with the far/near latency ratio up to PRE_MAX_DEPTH
                depth: std::env::var("LATENT0_SS_PRECOMPUTE_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize).clamp(1, PRE_MAX_DEPTH),
                seed_slots: (0..threshold.unwrap_or(1).min(n.saturating_sub(1))).collect(),
                full_slot: threshold.unwrap_or(1).min(n.saturating_sub(1)),
                ..Default::default()
            },
            dist_fv_active,
            embed_pir_cache: std::collections::HashMap::new(),
            embed_pir_order: std::collections::VecDeque::new(),
            cancel,
            ring32,
            ring32_tight: !matches!(
                std::env::var("LATENT0_SS_RING32_TIGHT").ok().as_deref(),
                Some("0" | "false" | "no" | "off")
            ),
            ring_bits: if ring32 { ring_wire_bits_from_env() } else { 32 },
        };
        me.stats.ring_wire_bits = me.ring_bits;
        me.stats.shards = shards;
        me.stats.freivalds_setup_s = me.freivalds_setup_s;
        me.stats.links_encrypted = encrypted;
        // Deterministically seed ROUND_SEQUENCE for dense transformer passes so even the very
        // first prefill of a fresh process pipelines seed rounds on far workers immediately!
        if public.transformer.cfg.moe.is_none() {
            let c = &public.transformer.cfg;
            let (d, qd, inter) = (c.hidden_size, c.q_dim(), c.intermediate_size);
            let mut g = ROUND_SEQUENCE.lock().unwrap_or_else(|e| e.into_inner());
            let pos = round_seq_slot(&mut g, &me.model);
            let seq = &mut g[pos].1;
            if fused {
                if nl > 0 {
                    seq.entry((0, 0, d)).or_insert((0, 4, qd + d));
                    for l in 0..nl {
                        if l + 1 < nl {
                            seq.entry((l, 4, qd + d)).or_insert((l, 5, inter + d));
                            seq.entry((l, 5, inter + d)).or_insert((l + 1, 4, qd + d));
                        } else {
                            seq.entry((l, 4, qd + d)).or_insert((l, 3, inter));
                        }
                    }
                }
            } else {
                for l in 0..nl {
                    seq.entry((l, 0, d)).or_insert((l, 1, qd));
                    seq.entry((l, 1, qd)).or_insert((l, 2, d));
                    seq.entry((l, 2, d)).or_insert((l, 3, inter));
                    if l + 1 < nl {
                        seq.entry((l, 3, inter)).or_insert((l + 1, 0, d));
                    }
                }
            }
        }
        me.load_pieces(&ranges)?;
        if need_dist_fv {
            let t_deg = threshold;
            // Default to 1 fresh Freivalds set on the foreground cold path so startup latency and
            // network bytes stay minimal (~16x faster than eagerly precomputing 16 sets over WAN).
            // Operators can still opt into multi-set batching via LATENT0_DIST_FV_BATCH=N.
            let default_batch = if ring32 { 12usize } else { 1usize };
            let batch_sets = std::env::var("LATENT0_DIST_FV_BATCH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_batch)
                .clamp(1, 32);
            let t_fv = Instant::now();
            let mut sets = me.preprocess_freivalds_distributed(
                t_deg,
                batch_sets,
                &dist_weight_fingerprints,
                dist_skip_lm_head,
                dist_fused_only,
            )?;
            let fv_s = t_fv.elapsed().as_secs_f64();
            let first = sets.remove(0);
            if let Some(pool) = dist_pool {
                for extra in &sets {
                    let _ = pool.put(extra);
                }
            }
            me.freivalds = Some(first);
            me.freivalds_setup_s += fv_s;
            me.stats.freivalds_setup_s = me.freivalds_setup_s;
        }
        Ok(me)
    }

    /// Returns an error immediately if cooperative cancellation was requested.
    fn check_cancelled(&self) -> Result<()> {
        if self
            .cancel
            .as_ref()
            .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
        {
            bail!("verified inference cancelled");
        }
        Ok(())
    }

    /// Receive the next frame from `self.rx` up to `timeout`, polling `self.cancel` every
    /// 250 ms when cancellation is enabled so aborted tasks drop worker links promptly.
    fn recv_frame_cancellable(&self, timeout: Duration) -> Result<Option<Result<Frame>>> {
        self.check_cancelled()?;
        if self.cancel.is_none() {
            return match self.rx.recv_timeout(timeout) {
                Ok(f) => Ok(Some(f)),
                Err(_) => Ok(None),
            };
        }
        let deadline = Instant::now() + timeout;
        loop {
            self.check_cancelled()?;
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let slice = (deadline - now).min(Duration::from_millis(250));
            match self.rx.recv_timeout(slice) {
                Ok(f) => return Ok(Some(f)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    self.check_cancelled()?;
                    return Ok(None);
                }
            }
        }
    }

    /// Snapshot of verified worker readiness records right after `load_pieces` succeeds,
    /// allowing the control plane to persist shard warmth before prefill/decode begins.
    pub fn verified_ready_snapshot(&self) -> Option<serde_json::Value> {
        let v = self.vctx.as_ref()?;
        Some(serde_json::json!({
            "ready": v.stats.ready,
            "workers": v.stats.workers,
            "model_digest": v.stats.model_digest,
            "plan_digest": v.man.m.body.execution_plan_digest,
        }))
    }

    /// Enforce strict operator and cryptographic worker-key independence across all `n` parties
    /// holding piece `sh` before running threshold-sound distributed verification or DPF-PIR.
    /// Never silently relaxes security; fails closed unless `LATENT0_ALLOW_SAME_OPERATOR=1` is
    /// explicitly set for single-host development testing.
    fn assert_piece_operator_independence(&self, sh: usize, context: &str) -> Result<()> {
        let allow_same_op = matches!(
            std::env::var("LATENT0_ALLOW_SAME_OPERATOR").ok().as_deref(),
            Some("1" | "true" | "yes")
        );
        let mut keys = std::collections::HashSet::new();
        let mut ops = std::collections::HashSet::new();
        for i in 0..self.n {
            let k = self.cell_k(i, sh, 0);
            let w = self.parties[k]
                .worker
                .as_ref()
                .with_context(|| format!("{context}: party {i} (piece {sh}) missing verified HELLO identity"))?;
            ensure!(
                keys.insert(w.hello.worker_key.clone()),
                "{context}: duplicate worker key {} across parties on piece {sh}; failing closed",
                w.hello.worker_key
            );
            if !allow_same_op {
                ensure!(
                    ops.insert(w.hello.operator.clone()),
                    "{context}: operator collision ({}) across parties on piece {sh}; distributed verification requires {} independent operators (set LATENT0_ALLOW_SAME_OPERATOR=1 only for local single-host testing)",
                    w.hello.operator,
                    self.n
                );
            }
        }
        Ok(())
    }

    fn verify_aux_worker_receipt(
        &self,
        k: usize,
        party_idx: usize,
        domain: &[u8],
        extra_id: &str,
        nonce: &[u8; 16],
        payload: &[u8],
        sig_hex: &str,
    ) -> Result<()> {
        let vctx = self.vctx.as_ref().context("verified mode required")?;
        let w = self.parties[k]
            .worker
            .as_ref()
            .with_context(|| format!("missing verified worker identity for process {k}"))?;
        let mut binding = Vec::with_capacity(256);
        binding.extend_from_slice(vctx.job_id.as_bytes());
        binding.push(0);
        binding.extend_from_slice(vctx.man.m.model_digest.as_bytes());
        binding.push(0);
        binding.extend_from_slice(extra_id.as_bytes());
        binding.push(0);
        binding.extend_from_slice(&(party_idx as u32).to_le_bytes());
        binding.extend_from_slice(nonce);
        crate::verify::verify_aux_reply(&w.key, domain, &binding, payload, sig_hex)
            .with_context(|| format!("invalid Ed25519 receipt from worker {} (process {k})", w.hello.worker_id))
    }

    /// Stage 2 distributed Freivalds preprocessing over real Noise NK worker links:
    /// generates `batch_sets` fresh `FvSet`s by secret-sharing fresh challenge vectors `r` across
    /// all `n >= t + 2` operator-independent workers holding each piece, verifying every worker's
    /// Ed25519 receipt + fresh 16-byte nonce + degree-`<= t` polynomial consistency, identifying
    /// cheaters when `n >= t + 3`, and failing closed on any discrepancy. Supports both dense
    /// models and sparse MoE models (backbone preprocessed here; routed experts lazily on demand).
    fn preprocess_freivalds_distributed(
        &mut self,
        t_deg: Option<usize>,
        batch_sets: usize,
        weight_fingerprints: &std::collections::BTreeMap<String, String>,
        skip_lm_head: bool,
        fused_only: bool,
    ) -> Result<Vec<FvSet>> {
        ensure!(self.slices == 1, "distributed Freivalds preprocessing requires slices == 1");
        if let Some(t) = t_deg {
            ensure!(self.n >= t + 2, "distributed Freivalds preprocessing requires n >= t + 2");
        } else {
            ensure!(self.n == 2, "2-party additive distributed Freivalds requires n == 2");
        }
        let nl = self.nl;
        let fused = self.fused;
        let n_parties = self.n;
        let n_pieces = self.ranges.len();
        for sh in 0..n_pieces {
            self.assert_piece_operator_independence(sh, "distributed Freivalds")?;
        }
        let sparse_moe_active = self.moe.is_some()
            && !matches!(self.moe_routing, latent0_client::MoeRoutingMode::DenseStrict);
        let dense_layers = self.moe.map_or(nl, |m| m.dense_layers);

        // Look up tensor row counts from the signed manifest.
        let tensor_rows = {
            let v = self.vctx.as_ref().context("distributed Freivalds requires verified mode")?;
            let mut map = std::collections::HashMap::<String, usize>::new();
            for t in &v.man.m.body.tensors {
                map.insert(t.name.clone(), t.rows as usize);
            }
            map
        };

        // Plan all tensor queries grouped per piece `sh`, plus assembly instructions for each
        // `(set_idx, layer, op)` entry.
        enum OpPlan {
            Single {
                sh: usize,
                t_idx: usize,
                q_idx: usize,
                r: Vec<u64>,
            },
            LazyMoeChallenge {
                r: Vec<u64>,
            },
            Fused {
                sh: usize,
                a_t: usize,
                a_q: usize,
                b_t: usize,
                b_q: usize,
                c_t: usize,
                c_q: usize,
                r1: Vec<u64>,
                r2: Vec<u64>,
            },
        }
        struct PieceTensorQueries {
            name: String,
            /// `per_party_shares[party][query_idx]`
            per_party_shares: Vec<Vec<crate::dist_fv::ChallengeShare>>,
            n_queries: usize,
        }

        let mut piece_tensors: Vec<Vec<PieceTensorQueries>> = (0..n_pieces).map(|_| Vec::new()).collect();
        let mut piece_tindex: Vec<std::collections::HashMap<String, usize>> =
            (0..n_pieces).map(|_| std::collections::HashMap::new()).collect();
        let mut op_plans: Vec<((usize, usize, usize), OpPlan)> = Vec::new();

        let add_query_shares = |sh: usize,
                                tname: String,
                                shares: Vec<crate::dist_fv::ChallengeShare>,
                                piece_tensors: &mut [Vec<PieceTensorQueries>],
                                piece_tindex: &mut [std::collections::HashMap<String, usize>]|
         -> (usize, usize) {
            let t_idx = if let Some(&idx) = piece_tindex[sh].get(&tname) {
                idx
            } else {
                let idx = piece_tensors[sh].len();
                piece_tindex[sh].insert(tname.clone(), idx);
                piece_tensors[sh].push(PieceTensorQueries {
                    name: tname,
                    per_party_shares: (0..n_parties).map(|_| Vec::new()).collect(),
                    n_queries: 0,
                });
                idx
            };
            let entry = &mut piece_tensors[sh][t_idx];
            let q_idx = entry.n_queries;
            entry.n_queries += 1;
            for (p, s) in shares.into_iter().enumerate() {
                entry.per_party_shares[p].push(s);
            }
            (t_idx, q_idx)
        };

        let split_challenge = |rng: &mut rand_chacha::ChaCha20Rng, rows: usize| -> (Vec<u64>, Vec<crate::dist_fv::ChallengeShare>) {
            match t_deg {
                Some(t) => crate::dist_fv::split_challenge_compressed(rng, rows, n_parties, t),
                None => crate::dist_fv::split_challenge_additive_compressed(rng, rows),
            }
        };
        for set_idx in 0..batch_sets {
            self.check_cancelled()?;
            for (sh, &(a, e)) in self.ranges.iter().enumerate() {
                for layer in a..e {
                    if layer == nl {
                        if skip_lm_head {
                            continue;
                        }
                        let tname = crate::registry::tensor_name(nl, 0, nl);
                        let rows = *tensor_rows.get(&tname).context("missing lm_head in manifest")?;
                        let (r, shares) = split_challenge(&mut self.rng, rows);
                        let (t_idx, q_idx) = add_query_shares(sh, tname, shares, &mut piece_tensors, &mut piece_tindex);
                        op_plans.push(((set_idx, nl, 0), OpPlan::Single { sh, t_idx, q_idx, r }));
                        continue;
                    }
                    let is_sparse_layer = sparse_moe_active && layer >= dense_layers;
                    for op in 0..4 {
                        if fused && fused_only {
                            // In fused-only mode (`forward_fused`), only `(0, 0)` (layer-0 qkv)
                            // and `(nl - 1, 3)` (final-layer down) are invoked as plain ops;
                            // every other layer runs exclusively via fused `op 4` and `op 5`.
                            let needed_plain = (layer == 0 && op == 0) || (layer + 1 == nl && op == 3);
                            if !needed_plain {
                                continue;
                            }
                        }
                        let tname = crate::registry::tensor_name(layer, op, nl);
                        let rows = *tensor_rows.get(&tname).with_context(|| format!("missing {tname} in manifest"))?;
                        if is_sparse_layer && (op == 2 || op == 3) {
                            // Routed MoE experts are preprocessed lazily on first activation via
                            // signed PREPROCESS_FV_MOE_CMD (0 B weight download on the client).
                            let r = rand_vec(&mut self.rng, rows);
                            op_plans.push(((set_idx, layer, op), OpPlan::LazyMoeChallenge { r }));
                            continue;
                        }
                        let (r, shares) = split_challenge(&mut self.rng, rows);
                        let (t_idx, q_idx) = add_query_shares(sh, tname, shares, &mut piece_tensors, &mut piece_tindex);
                        op_plans.push(((set_idx, layer, op), OpPlan::Single { sh, t_idx, q_idx, r }));
                    }
                    if fused {
                        // op 4: round_a = (t(layer, 1), t(layer, 4), t(layer, 2))
                        let (ta, tb, tc) = (
                            crate::registry::tensor_name(layer, 1, nl),
                            crate::registry::tensor_name(layer, 4, nl),
                            crate::registry::tensor_name(layer, 2, nl),
                        );
                        let rows_a = *tensor_rows.get(&ta).context("missing fused A")?;
                        let rows_c = *tensor_rows.get(&tc).context("missing fused C")?;
                        let (r1, shares1) = split_challenge(&mut self.rng, rows_a);
                        let (r2, shares2) = split_challenge(&mut self.rng, rows_c);
                        let (a_t, a_q) = add_query_shares(sh, ta, shares1, &mut piece_tensors, &mut piece_tindex);
                        let (b_t, b_q) = add_query_shares(sh, tb, shares2.clone(), &mut piece_tensors, &mut piece_tindex);
                        let (c_t, c_q) = add_query_shares(sh, tc, shares2, &mut piece_tensors, &mut piece_tindex);
                        op_plans.push(((set_idx, layer, 4), OpPlan::Fused { sh, a_t, a_q, b_t, b_q, c_t, c_q, r1, r2 }));
                        if layer + 1 < nl {
                            // op 5: round_b = (t(layer, 3), t(layer, 5), t(layer + 1, 0))
                            let (ta, tb, tc) = (
                                crate::registry::tensor_name(layer, 3, nl),
                                crate::registry::tensor_name(layer, 5, nl),
                                crate::registry::tensor_name(layer + 1, 0, nl),
                            );
                            let rows_a = *tensor_rows.get(&ta).context("missing round_b A")?;
                            let rows_c = *tensor_rows.get(&tc).context("missing round_b C")?;
                            let (r1, shares1) = split_challenge(&mut self.rng, rows_a);
                            let (r2, shares2) = split_challenge(&mut self.rng, rows_c);
                            let (a_t, a_q) = add_query_shares(sh, ta, shares1, &mut piece_tensors, &mut piece_tindex);
                            let (b_t, b_q) = add_query_shares(sh, tb, shares2.clone(), &mut piece_tensors, &mut piece_tindex);
                            let (c_t, c_q) = add_query_shares(sh, tc, shares2, &mut piece_tensors, &mut piece_tindex);
                            op_plans.push(((set_idx, layer, 5), OpPlan::Fused { sh, a_t, a_q, b_t, b_q, c_t, c_q, r1, r2 }));
                        }
                    }
                }
            }
        }

        // Send one batched, nonce-bound PREPROCESS_FV_CMD to every (party, piece) worker in parallel.
        let mut expect: std::collections::HashMap<usize, [u8; 16]> = std::collections::HashMap::new();
        let mut bytes_up = 0u64;
        for sh in 0..n_pieces {
            let items = &piece_tensors[sh];
            if items.is_empty() {
                continue;
            }
            for i in 0..n_parties {
                let k = self.cell_k(i, sh, 0);
                let mut nonce = [0u8; 16];
                self.rng.fill_bytes(&mut nonce);
                let mut m = Vec::new();
                w_u32(&mut m, PREPROCESS_FV_CMD)?;
                w_u32(&mut m, i as u32)?;
                m.extend_from_slice(&nonce);
                w_u32(&mut m, items.len() as u32)?;
                for item in items {
                    let nb = item.name.as_bytes();
                    w_u32(&mut m, nb.len() as u32)?;
                    m.extend_from_slice(nb);
                    let shares = &item.per_party_shares[i];
                    w_u32(&mut m, shares.len() as u32)?;
                    for s in shares {
                        match s {
                            crate::dist_fv::ChallengeShare::Seed { seed, rows } => {
                                m.push(0);
                                m.extend_from_slice(seed);
                                w_u32(&mut m, *rows as u32)?;
                            }
                            crate::dist_fv::ChallengeShare::Explicit(v) => {
                                m.push(1);
                                w_vec61(&mut m, v)?;
                            }
                        }
                    }
                    let want_fp = weight_fingerprints.contains_key(&item.name);
                    m.push(u8::from(want_fp));
                }
                bytes_up += m.len() as u64;
                self.stats.bytes_up += m.len() as u64;
                self.parties[k].link.send(Some(m));
                expect.insert(k, nonce);
            }
        }

        // Receive all TAG_FV_PREPROCESS replies and verify Ed25519 signatures + nonce binding.
        let plan_digest = self
            .vctx
            .as_ref()
            .map(|v| v.man.m.body.execution_plan_digest.clone())
            .unwrap_or_default();
        let mut replies: Vec<Vec<Vec<Vec<Vec<u64>>>>> = (0..n_pieces)
            .map(|_| (0..n_parties).map(|_| Vec::new()).collect())
            .collect();
        let mut bytes_down = 0u64;
        let deadline = Instant::now() + setup_timeout();
        while !expect.is_empty() {
            self.check_cancelled()?;
            let f = match self.rx.recv_timeout(Duration::from_millis(250)) {
                Ok(f) => f?,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    self.check_cancelled()?;
                    ensure!(Instant::now() < deadline, "distributed Freivalds preprocessing timed out");
                    for &k in expect.keys() {
                        ensure!(
                            !matches!(self.parties[k].link.is_closed(), Ok(true)),
                            "worker process {k} exited during distributed Freivalds preprocessing"
                        );
                    }
                    continue;
                }
                Err(e) => return Err(e).context("worker link channel closed during distributed Freivalds preprocessing"),
            };
            if f.uid != self.parties[f.k].uid || !expect.contains_key(&f.k) {
                self.stats.late_responses_ignored += 1;
                continue;
            }
            if f.tag == TAG_ERROR {
                bail!("worker process {} failed PREPROCESS_FV: {}", f.k, String::from_utf8_lossy(&f.body));
            }
            if f.tag != TAG_FV_PREPROCESS {
                self.stats.late_responses_ignored += 1;
                continue;
            }
            let nonce = expect.remove(&f.k).unwrap();
            bytes_down += f.body.len() as u64;
            self.stats.bytes_down += f.body.len() as u64;
            let (party_i, sh, _) = self.k_parts(f.k);
            let mut cur = std::io::Cursor::new(f.body.as_slice());
            let sig_len = r_u32(&mut cur)? as usize;
            ensure!(sig_len == 128, "PREPROCESS_FV receipt signature length invalid from worker {}", f.k);
            let mut sig_b = vec![0u8; sig_len];
            cur.read_exact(&mut sig_b)?;
            let sig_hex = String::from_utf8(sig_b)?;
            let payload_off = cur.position() as usize;
            let payload_slice = &f.body[payload_off..];
            self.verify_aux_worker_receipt(
                f.k,
                party_i,
                crate::verify::FV_PREPROCESS_SIG_DOMAIN,
                &plan_digest,
                &nonce,
                payload_slice,
                &sig_hex,
            )?;
            if let Some(vctx) = self.vctx.as_mut() {
                vctx.stats.receipts_verified += 1;
            }
            let n_items = r_u32(&mut cur)? as usize;
            ensure!(n_items == piece_tensors[sh].len(), "PREPROCESS_FV item count mismatch from worker {}", f.k);
            let mut items_out = Vec::with_capacity(n_items);
            for t_idx in 0..n_items {
                let n_sets = r_u32(&mut cur)? as usize;
                ensure!(n_sets == piece_tensors[sh][t_idx].n_queries, "PREPROCESS_FV set count mismatch from worker {}", f.k);
                let mut vs = Vec::with_capacity(n_sets);
                for _ in 0..n_sets {
                    vs.push(r_vec61(&mut cur, 1 << 26)?);
                }
                let mut has_fp = [0u8; 1];
                cur.read_exact(&mut has_fp)?;
                let tname = &piece_tensors[sh][t_idx].name;
                if let Some(expected_fp) = weight_fingerprints.get(tname) {
                    ensure!(
                        has_fp[0] == 1,
                        "worker {} omitted signed weight fingerprint for tensor {tname}; failing closed",
                        f.k
                    );
                    let mut got_fp = [0u8; 32];
                    cur.read_exact(&mut got_fp)?;
                    let got_hex = crate::registry::hex(&got_fp);
                    if got_hex != *expected_fp {
                        if let Some(vctx) = self.vctx.as_mut() {
                            vctx.stats.cheaters.push((
                                party_i,
                                format!("weight fingerprint mismatch on {tname} (worker {})", f.k),
                            ));
                            if let Some(ek) = &self.parties[f.k].endpoint_key {
                                if !vctx.stats.cheater_endpoint_keys.contains(ek) {
                                    vctx.stats.cheater_endpoint_keys.push(ek.clone());
                                }
                            }
                        }
                        bail!(
                            "authenticated weight fingerprint mismatch on worker {} (party {party_i}) tensor {tname}: worker is not running the signed registered weights (expected {}, got {got_hex})",
                            f.k,
                            &expected_fp[..16.min(expected_fp.len())]
                        );
                    }
                } else if has_fp[0] == 1 {
                    let mut skip = [0u8; 32];
                    cur.read_exact(&mut skip)?;
                }
                items_out.push(vs);
            }
            replies[sh][party_i] = items_out;
        }

        // Verify degree-<=t consistency across all n parties and reconstruct v = r^T W mod P.
        let mut reconstructed: Vec<Vec<Vec<Vec<u64>>>> = (0..n_pieces)
            .map(|sh| piece_tensors[sh].iter().map(|it| Vec::with_capacity(it.n_queries)).collect())
            .collect();
        for sh in 0..n_pieces {
            for (t_idx, item) in piece_tensors[sh].iter().enumerate() {
                for q_idx in 0..item.n_queries {
                    let shares_for_q: Vec<Vec<u64>> = (0..n_parties)
                        .map(|i| replies[sh][i][t_idx][q_idx].clone())
                        .collect();
                    let recon = match t_deg {
                        Some(t) => crate::dist_fv::verify_and_reconstruct(&shares_for_q, t),
                        None => crate::dist_fv::reconstruct_additive(&shares_for_q),
                    };
                    match recon {
                        Ok(v) => reconstructed[sh][t_idx].push(v),
                        Err(crate::dist_fv::DistFvError::CheaterIdentified { cheaters }) => {
                            let cells = self.cells();
                            let slices = self.slices;
                            if let Some(vctx) = self.vctx.as_mut() {
                                for &ci in &cheaters {
                                    let k = ci * cells + sh * slices;
                                    let wid = self.parties[k]
                                        .worker
                                        .as_ref()
                                        .map(|w| w.hello.worker_id.clone())
                                        .unwrap_or_else(|| format!("party-{ci}"));
                                    vctx.stats.cheaters.push((ci, format!("dist-fv tampering on {} ({wid})", item.name)));
                                    if let Some(ek) = &self.parties[k].endpoint_key {
                                        if !vctx.stats.cheater_endpoint_keys.contains(ek) {
                                            vctx.stats.cheater_endpoint_keys.push(ek.clone());
                                        }
                                    }
                                }
                            }
                            bail!(
                                "distributed Freivalds preprocessing caught malicious worker(s) {cheaters:?} on tensor {} (piece {sh}); failing closed",
                                item.name
                            );
                        }
                        Err(e) => {
                            bail!(
                                "distributed Freivalds preprocessing rejected tensor {} (piece {sh}): {e}; failing closed",
                                item.name
                            );
                        }
                    }
                }
            }
        }

        // Assemble the `batch_sets` FvSets.
        let mut sets: Vec<FvSet> = (0..batch_sets).map(|_| FvSet::new()).collect();
        for ((set_idx, layer, op), plan) in op_plans {
            match plan {
                OpPlan::Single { sh, t_idx, q_idx, r } => {
                    let v = std::mem::take(&mut reconstructed[sh][t_idx][q_idx]);
                    sets[set_idx].insert((layer, op), (r, v));
                }
                OpPlan::LazyMoeChallenge { r } => {
                    sets[set_idx].insert((layer, op), (r, Vec::new()));
                }
                OpPlan::Fused { sh, a_t, a_q, b_t, b_q, c_t, c_q, mut r1, r2 } => {
                    let va = &reconstructed[sh][a_t][a_q];
                    let vb = &reconstructed[sh][b_t][b_q];
                    let vc = &reconstructed[sh][c_t][c_q];
                    let mut v_all: Vec<u64> = va.iter().zip(vb).map(|(x, y)| add(*x, *y)).collect();
                    v_all.extend_from_slice(vc);
                    r1.extend_from_slice(&r2);
                    sets[set_idx].insert((layer, op), (r1, v_all));
                }
            }
        }

        if let Some(vctx) = self.vctx.as_mut() {
            vctx.stats.verification_mode = if t_deg.is_some() {
                "distributed-shamir-preprocess".into()
            } else {
                "distributed-additive-2party".into()
            };
            vctx.stats.dist_fv_sets_generated += batch_sets;
            vctx.stats.dist_fv_bytes_up += bytes_up;
            vctx.stats.dist_fv_bytes_down += bytes_down;
        }
        let t_label = match t_deg {
            Some(t) => format!("<= {t} colluders"),
            None => "2-party additive (1-of-2 honest)".into(),
        };
        eprintln!(
            "distributed Freivalds preprocessing (signed, threshold-sound {t_label}): {batch_sets} set(s) across {n_parties}x{n_pieces} workers (up {:.2} MB, down {:.2} MB, 0 B verifier shard download)",
            bytes_up as f64 / 1e6,
            bytes_down as f64 / 1e6,
        );
        Ok(sets)
    }

    /// Lazy sparse-MoE distributed Freivalds preprocessing (`PREPROCESS_FV_MOE_CMD`):
    /// preprocesses ONLY the newly activated routed experts on `layer` over Noise NK worker links,
    /// verifying Ed25519 signatures + degree-`t` polynomial consistency (`0 B` client shard download).
    fn ensure_lazy_moe_fv_distributed(&mut self, layer: usize, sr: &SparseRound) -> Result<()> {
        let Some(moe) = self.moe else { return Ok(()) };
        let t_deg = self.threshold.context("distributed MoE Freivalds requires threshold")?;
        let mut active: Vec<usize> = Vec::new();
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for &e in &sr.active_experts {
            if e < moe.experts && seen.insert(e) {
                active.push(e);
            }
        }
        for tok_es in &sr.per_token_experts {
            for &e in tok_es {
                if e < moe.experts && seen.insert(e) {
                    active.push(e);
                }
            }
        }
        if sr.has_shared && seen.insert(moe.experts) {
            active.push(moe.experts);
        }
        let missing: Vec<usize> = {
            let fv = self.freivalds.as_ref().context("missing freivalds set")?;
            active
                .into_iter()
                .filter(|&e| {
                    !fv.contains_key(&(layer, FV_EXPERT_OP_BASE + e))
                        || !fv.contains_key(&(layer, FV_DOWN_EXPERT_OP_BASE + e))
                })
                .collect()
        };
        if missing.is_empty() {
            return Ok(());
        }
        let sh = self
            .ranges
            .iter()
            .position(|&(s, e)| layer >= s && layer < e)
            .with_context(|| format!("no piece holds layer {layer}"))?;
        self.assert_piece_operator_independence(sh, "distributed MoE Freivalds")?;
        let (r_gu, r_dn) = {
            let fv = self.freivalds.as_ref().unwrap();
            (
                fv.get(&(layer, 2)).context("missing lazy r_gu")?.0.clone(),
                fv.get(&(layer, 3)).context("missing lazy r_dn")?.0.clone(),
            )
        };
        let n_parties = self.n;
        let gu_shares = crate::dist_fv::split_given_challenge_compressed(&mut self.rng, &r_gu, n_parties, t_deg);
        let dn_shares = crate::dist_fv::split_given_challenge_compressed(&mut self.rng, &r_dn, n_parties, t_deg);
        let plan_digest = self
            .vctx
            .as_ref()
            .map(|v| v.man.m.body.execution_plan_digest.clone())
            .unwrap_or_default();

        let mut expect: std::collections::HashMap<usize, [u8; 16]> = std::collections::HashMap::new();
        let mut bytes_up = 0u64;
        for i in 0..n_parties {
            let k = self.cell_k(i, sh, 0);
            let mut nonce = [0u8; 16];
            self.rng.fill_bytes(&mut nonce);
            let mut m = Vec::new();
            w_u32(&mut m, PREPROCESS_FV_MOE_CMD)?;
            w_u32(&mut m, i as u32)?;
            m.extend_from_slice(&nonce);
            w_u32(&mut m, layer as u32)?;
            let moe_cfg = self.moe.context("ensure_lazy_moe_fv_distributed on non-MoE model")?;
            w_u32(&mut m, moe_cfg.experts as u32)?;
            w_u32(&mut m, moe_cfg.expert_inter as u32)?;
            w_u32(&mut m, missing.len() as u32)?;
            for &e in &missing {
                w_u32(&mut m, e as u32)?;
            }
            for s in [&gu_shares[i], &dn_shares[i]] {
                match s {
                    crate::dist_fv::ChallengeShare::Seed { seed, rows } => {
                        m.push(0);
                        m.extend_from_slice(seed);
                        w_u32(&mut m, *rows as u32)?;
                    }
                    crate::dist_fv::ChallengeShare::Explicit(v) => {
                        m.push(1);
                        w_vec61(&mut m, v)?;
                    }
                }
            }
            bytes_up += m.len() as u64;
            self.stats.bytes_up += m.len() as u64;
            self.parties[k].link.send(Some(m));
            expect.insert(k, nonce);
        }

        let mut gu_replies: Vec<Vec<Vec<u64>>> = vec![vec![Vec::new(); missing.len()]; n_parties];
        let mut dn_replies: Vec<Vec<Vec<u64>>> = vec![vec![Vec::new(); missing.len()]; n_parties];
        let mut bytes_down = 0u64;
        let deadline = Instant::now() + setup_timeout();
        while !expect.is_empty() {
            self.check_cancelled()?;
            let f = match self.rx.recv_timeout(Duration::from_millis(250)) {
                Ok(f) => f?,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    self.check_cancelled()?;
                    ensure!(Instant::now() < deadline, "distributed MoE Freivalds timed out");
                    continue;
                }
                Err(e) => return Err(e).context("worker channel closed during distributed MoE Freivalds"),
            };
            if f.uid != self.parties[f.k].uid || !expect.contains_key(&f.k) {
                self.stats.late_responses_ignored += 1;
                continue;
            }
            if f.tag == TAG_ERROR {
                bail!("worker {} failed PREPROCESS_FV_MOE: {}", f.k, String::from_utf8_lossy(&f.body));
            }
            if f.tag != TAG_FV_PREPROCESS_MOE {
                self.stats.late_responses_ignored += 1;
                continue;
            }
            let nonce = expect.remove(&f.k).unwrap();
            bytes_down += f.body.len() as u64;
            self.stats.bytes_down += f.body.len() as u64;
            let (party_i, _, _) = self.k_parts(f.k);
            let mut cur = std::io::Cursor::new(f.body.as_slice());
            let sig_len = r_u32(&mut cur)? as usize;
            ensure!(sig_len == 128, "PREPROCESS_FV_MOE signature invalid from worker {}", f.k);
            let mut sig_b = vec![0u8; sig_len];
            cur.read_exact(&mut sig_b)?;
            let sig_hex = String::from_utf8(sig_b)?;
            let payload_slice = &f.body[cur.position() as usize..];
            self.verify_aux_worker_receipt(
                f.k,
                party_i,
                crate::verify::FV_PREPROCESS_SIG_DOMAIN,
                &plan_digest,
                &nonce,
                payload_slice,
                &sig_hex,
            )?;
            let cnt = r_u32(&mut cur)? as usize;
            ensure!(cnt == missing.len(), "PREPROCESS_FV_MOE expert count mismatch");
            for idx in 0..cnt {
                let got_e = r_u32(&mut cur)? as usize;
                ensure!(got_e == missing[idx], "PREPROCESS_FV_MOE expert order mismatch");
                gu_replies[party_i][idx] = r_vec61(&mut cur, 1 << 24)?;
                dn_replies[party_i][idx] = r_vec61(&mut cur, 1 << 24)?;
            }
        }
        if let Some(vctx) = self.vctx.as_mut() {
            vctx.stats.dist_fv_bytes_up += bytes_up;
            vctx.stats.dist_fv_bytes_down += bytes_down;
            vctx.stats.receipts_verified += n_parties;
        }
        let fv = self.freivalds.as_mut().unwrap();
        for (idx, &e) in missing.iter().enumerate() {
            let gs: Vec<Vec<u64>> = (0..n_parties).map(|p| std::mem::take(&mut gu_replies[p][idx])).collect();
            let ds: Vec<Vec<u64>> = (0..n_parties).map(|p| std::mem::take(&mut dn_replies[p][idx])).collect();
            let vg = crate::dist_fv::verify_and_reconstruct(&gs, t_deg)
                .map_err(|err| anyhow::anyhow!("distributed MoE Freivalds failed on layer {layer} expert {e} gu: {err}"))?;
            let vd = crate::dist_fv::verify_and_reconstruct(&ds, t_deg)
                .map_err(|err| anyhow::anyhow!("distributed MoE Freivalds failed on layer {layer} expert {e} down: {err}"))?;
            fv.insert((layer, FV_EXPERT_OP_BASE + e), (Vec::new(), vg));
            fv.insert((layer, FV_DOWN_EXPERT_OP_BASE + e), (Vec::new(), vd));
        }
        Ok(())
    }

    /// True when this session meets all cryptographic preconditions for verified remote DPF-PIR
    /// (`vctx`, `t <= 2`, `n >= t + 2`, signed `embed_table` metadata).
    pub fn can_run_verified_pir(&self) -> bool {
        let Some(vctx) = self.vctx.as_ref() else {
            return false;
        };
        let t_deg = self.threshold.unwrap_or(1).max(1);
        t_deg <= 2
            && self.n >= t_deg + 2
            && crate::registry::get_embed_table_meta(&vctx.man.m.model_digest, &self.model).is_some()
    }

    /// Cryptographically private batched DPF-PIR remote embedding lookup (`EMBED_PIR_CMD`).
    ///
    /// - Zero `embed_tokens` bytes stored or downloaded by the client.
    /// - Selects 2-party BGI-16 DPF (`t = 1`, `~246 B/tok`) or 3-party BGI-15 DPF (`t = 2`,
    ///   `~2.3 KB/tok`, private against ANY 2 colluding workers).
    /// - Cross-checks `2` independent subsets of operator-distinct piece-0 workers (`n >= t + 2`)
    ///   with Ed25519 signed receipts + fresh 16-byte nonce binding for probability-1 malicious
    ///   detection. Fails closed on any mismatch or signature error.
    pub fn embed_pir_batch(&mut self, ids: &[u32]) -> Result<Vec<Vec<f64>>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        // Identify unique uncached token IDs (keep a tiny <=256 token LRU cache in < 2 MB RAM).
        let mut missing_ids: Vec<u32> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for &id in ids {
            if !self.embed_pir_cache.contains_key(&id) && seen.insert(id) {
                missing_ids.push(id);
            }
        }
        if !missing_ids.is_empty() {
            let model_digest = self
                .vctx
                .as_ref()
                .map(|v| v.man.m.model_digest.clone())
                .context("remote DPF-PIR embedding lookup requires verified mode")?;
            let meta = crate::registry::get_embed_table_meta(&model_digest, &self.model)
                .with_context(|| format!("missing signed embed_table metadata for {} ({})", self.model, model_digest))?;
            let t_deg = self.threshold.unwrap_or(1).max(1);
            ensure!(
                t_deg <= 2,
                "remote DPF-PIR currently supports threshold t <= 2 (got t={t_deg}); refusing to silently lower privacy"
            );
            ensure!(
                self.n >= t_deg + 2,
                "verified remote DPF-PIR requires n >= t + 2 independent operators (got n={}, t={t_deg}); refusing to run unverified PIR",
                self.n
            );
            self.assert_piece_operator_independence(0, "remote DPF-PIR embeddings")?;

            // Build 2 independent subsets for deterministic prob-1 malicious verification
            // (and 3 subsets when n >= t + 3 for unique cheater pinpointing!).
            let subsets: Vec<Vec<usize>> = if t_deg == 1 {
                if self.n >= 4 {
                    vec![vec![0, 1], vec![0, 2], vec![1, 3]]
                } else {
                    vec![vec![0, 1], vec![1, 2]]
                }
            } else {
                // t == 2, n >= 4
                if self.n >= 5 {
                    vec![vec![0, 1, 2], vec![0, 1, 3], vec![1, 2, 4]]
                } else {
                    vec![vec![0, 1, 2], vec![1, 2, 3]]
                }
            };

            // Generate independent DPF keys per (subset, missing_token) and group them per worker party
            // so every worker receives ONE single batched EMBED_PIR_CMD per prompt!
            let mut per_worker_keys: Vec<Vec<latent0_field::dpf::DpfKey>> = vec![Vec::new(); self.n];
            // map[subset_idx][party_pos_in_subset][token_idx] -> query_idx inside that worker's batch
            let mut key_map: Vec<Vec<Vec<usize>>> = subsets
                .iter()
                .map(|sub| vec![Vec::with_capacity(missing_ids.len()); sub.len()])
                .collect();

            for (si, sub) in subsets.iter().enumerate() {
                for &tok in &missing_ids {
                    ensure!(tok < meta.vocab_size, "token id {tok} >= vocab_size {}", meta.vocab_size);
                    if t_deg == 1 {
                        let (k0, k1) = latent0_field::dpf::Dpf2Key::generate(&mut self.rng, meta.vocab_size, tok)?;
                        for (pos, (p, k)) in [(sub[0], k0), (sub[1], k1)].into_iter().enumerate() {
                            let qi = per_worker_keys[p].len();
                            per_worker_keys[p].push(latent0_field::dpf::DpfKey::TwoParty(k));
                            key_map[si][pos].push(qi);
                        }
                    } else {
                        let [k0, k1, k2] = latent0_field::dpf::Dpf3Key::generate(&mut self.rng, meta.vocab_size, tok)?;
                        for (pos, (p, k)) in [(sub[0], k0), (sub[1], k1), (sub[2], k2)].into_iter().enumerate() {
                            let qi = per_worker_keys[p].len();
                            per_worker_keys[p].push(latent0_field::dpf::DpfKey::ThreeParty(k));
                            key_map[si][pos].push(qi);
                        }
                    }
                }
            }

            let mut expect: std::collections::HashMap<usize, ([u8; 16], usize)> = std::collections::HashMap::new();
            let mut bytes_up = 0u64;
            for (p, keys) in per_worker_keys.iter().enumerate() {
                if keys.is_empty() {
                    continue;
                }
                let k = self.cell_k(p, 0, 0);
                let mut nonce = [0u8; 16];
                self.rng.fill_bytes(&mut nonce);
                let mut m = Vec::new();
                w_u32(&mut m, EMBED_PIR_CMD)?;
                w_u32(&mut m, p as u32)?;
                m.extend_from_slice(&nonce);
                let sb = meta.sha256.as_bytes();
                w_u32(&mut m, sb.len() as u32)?;
                m.extend_from_slice(sb);
                m.extend_from_slice(&meta.bytes.to_le_bytes());
                w_u32(&mut m, meta.vocab_size)?;
                w_u32(&mut m, meta.hidden_size)?;
                w_u32(&mut m, keys.len() as u32)?;
                for key in keys {
                    let kb = key.to_bytes();
                    w_u32(&mut m, kb.len() as u32)?;
                    m.extend_from_slice(&kb);
                }
                bytes_up += m.len() as u64;
                self.stats.bytes_up += m.len() as u64;
                self.parties[k].link.send(Some(m));
                expect.insert(k, (nonce, keys.len()));
            }

            let row_bytes = (meta.hidden_size as usize) * 2;
            let mut worker_rows: Vec<Vec<Vec<u8>>> = vec![Vec::new(); self.n];
            let mut bytes_down = 0u64;
            let deadline = Instant::now() + setup_timeout();
            while !expect.is_empty() {
                self.check_cancelled()?;
                let f = match self.rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(f) => f?,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        self.check_cancelled()?;
                        ensure!(Instant::now() < deadline, "remote DPF-PIR embedding lookup timed out");
                        continue;
                    }
                    Err(e) => return Err(e).context("worker link closed during remote DPF-PIR"),
                };
                if f.uid != self.parties[f.k].uid || !expect.contains_key(&f.k) {
                    self.stats.late_responses_ignored += 1;
                    continue;
                }
                if f.tag == TAG_ERROR {
                    bail!("worker {} failed EMBED_PIR: {}", f.k, String::from_utf8_lossy(&f.body));
                }
                if f.tag != TAG_EMBED_PIR {
                    self.stats.late_responses_ignored += 1;
                    continue;
                }
                let (nonce, want_rows) = expect.remove(&f.k).unwrap();
                bytes_down += f.body.len() as u64;
                self.stats.bytes_down += f.body.len() as u64;
                let (party_i, _, _) = self.k_parts(f.k);
                let mut cur = std::io::Cursor::new(f.body.as_slice());
                let sig_len = r_u32(&mut cur)? as usize;
                ensure!(sig_len == 128, "EMBED_PIR signature length invalid from worker {}", f.k);
                let mut sig_b = vec![0u8; sig_len];
                cur.read_exact(&mut sig_b)?;
                let sig_hex = String::from_utf8(sig_b)?;
                let got_rows = r_u32(&mut cur)? as usize;
                ensure!(got_rows == want_rows, "EMBED_PIR row count mismatch from worker {}", f.k);
                let flat_start = cur.position() as usize;
                let flat = &f.body[flat_start..];
                ensure!(flat.len() == want_rows * row_bytes, "EMBED_PIR payload length mismatch");
                self.verify_aux_worker_receipt(
                    f.k,
                    party_i,
                    crate::verify::EMBED_PIR_SIG_DOMAIN,
                    &meta.sha256,
                    &nonce,
                    flat,
                    &sig_hex,
                )?;
                if let Some(vctx) = self.vctx.as_mut() {
                    vctx.stats.receipts_verified += 1;
                }
                let mut rows = Vec::with_capacity(want_rows);
                for qi in 0..want_rows {
                    rows.push(flat[qi * row_bytes..(qi + 1) * row_bytes].to_vec());
                }
                worker_rows[party_i] = rows;
            }

            // Reconstruct each independent subset and verify bit-for-bit equality!
            let mut subset_recons: Vec<(Vec<usize>, Vec<Vec<u8>>)> = Vec::with_capacity(subsets.len());
            for (si, sub) in subsets.iter().enumerate() {
                let mut per_party_sub: Vec<Vec<Vec<u8>>> = Vec::with_capacity(sub.len());
                for (pos, &p) in sub.iter().enumerate() {
                    let picked: Vec<Vec<u8>> = key_map[si][pos]
                        .iter()
                        .map(|&qi| worker_rows[p][qi].clone())
                        .collect();
                    per_party_sub.push(picked);
                }
                let refs: Vec<&[Vec<u8>]> = per_party_sub.iter().map(Vec::as_slice).collect();
                let combined = latent0_field::dpf::xor_combine_rows(&refs)?;
                subset_recons.push((sub.clone(), combined));
            }
            let verified_rows = match latent0_field::dpf::verify_pir_reconstructions(&subset_recons) {
                Ok(rows) => rows,
                Err(latent0_field::dpf::PirVerifyError::CheaterIdentified { cheaters }) => {
                    let cheater_info: Vec<(usize, String, Option<String>)> = cheaters
                        .iter()
                        .map(|&ci| {
                            let k = self.cell_k(ci, 0, 0);
                            let wid = self.parties[k]
                                .worker
                                .as_ref()
                                .map(|w| w.hello.worker_id.clone())
                                .unwrap_or_else(|| format!("party-{ci}"));
                            (ci, wid, self.parties[k].endpoint_key.clone())
                        })
                        .collect();
                    if let Some(vctx) = self.vctx.as_mut() {
                        for (ci, wid, ek) in cheater_info {
                            vctx.stats.cheaters.push((ci, format!("embed-pir tampering ({wid})")));
                            if let Some(ek) = ek {
                                if !vctx.stats.cheater_endpoint_keys.contains(&ek) {
                                    vctx.stats.cheater_endpoint_keys.push(ek);
                                }
                            }
                        }
                    }
                    bail!("remote DPF-PIR caught malicious worker(s) {cheaters:?}; failing closed");
                }
                Err(e) => bail!("{e}"),
            };

            // Convert exact BF16 rows -> f64 and populate bounded <=256 token LRU cache
            for (&tok, raw_row) in missing_ids.iter().zip(&verified_rows) {
                let mut vec = Vec::with_capacity(meta.hidden_size as usize);
                for chunk in raw_row.chunks_exact(2) {
                    let bits = (u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16;
                    vec.push(f32::from_bits(bits) as f64);
                }
                if self.embed_pir_cache.len() >= 256 {
                    if let Some(evicted) = self.embed_pir_order.pop_front() {
                        self.embed_pir_cache.remove(&evicted);
                    }
                }
                self.embed_pir_cache.insert(tok, vec);
                self.embed_pir_order.push_back(tok);
            }
            self.stats.embedding_mode = "remote-dpf-pir".into();
            self.stats.pir_lookups += missing_ids.len() as u64;
            self.stats.pir_bytes_up += bytes_up;
            self.stats.pir_bytes_down += bytes_down;
            self.stats.pir_wall_s += t0.elapsed().as_secs_f64();
        }
        Ok(ids
            .iter()
            .map(|id| self.embed_pir_cache[id].clone())
            .collect())
    }

    /// JOB message for process `k` holding piece `piece`.
    /// Worker processes (cells) per party: pieces × slices.
    fn cells(&self) -> usize {
        self.ranges.len() * self.slices
    }

    /// Process index of party `i`, piece `sh`, slice `j`.
    fn cell_k(&self, i: usize, sh: usize, j: usize) -> usize {
        i * self.cells() + sh * self.slices + j
    }

    /// (party, piece, slice) of process `k`.
    fn k_parts(&self, k: usize) -> (usize, usize, usize) {
        let c = self.cells();
        (k / c, (k % c) / self.slices, (k % c) % self.slices)
    }

    /// Output rows of slice `j` of the current round's op (weight-balanced bounds from the
    /// signed manifest, exactly as the worker computes them).
    fn slice_range(&self, rows: usize, j: usize) -> (usize, usize) {
        let (l, o) = self.round_op;
        self.vctx
            .as_ref()
            .and_then(|v| {
                let tensors = crate::registry::op_tensors(&v.man.m.body.execution_plan, l, o);
                crate::registry::slices::op_slice(&v.man, &tensors, j, self.slices)
            })
            .unwrap_or_else(|| crate::registry::slices::slice_rows(rows, j, self.slices))
    }

    fn job_message(&mut self, k: usize, piece: (usize, usize)) -> Result<(Vec<u8>, crate::worker::Job)> {
        let (slot, _, j) = self.k_parts(k);
        let r = self.slices;
        let v = self.vctx.as_mut().unwrap();
        v.attempt += 1;
        let job = crate::worker::Job {
            job_id: v.job_id.clone(),
            attempt_id: format!("load-{}", v.attempt),
            model_digest: v.man.m.model_digest.clone(),
            slot,
            piece: [piece.0, piece.1],
            cdn: v.store.cdn_url(),
            slice: if r > 1 { Some([j, r]) } else { None },
        };
        let jb = crate::registry::canonical(&job)?;
        let mut m = Vec::new();
        w_u32(&mut m, JOB_CMD)?;
        w_u32(&mut m, jb.len() as u32)?;
        m.extend_from_slice(&jb);
        w_u32(&mut m, v.manifest_bytes.len() as u32)?;
        m.extend_from_slice(&v.manifest_bytes);
        Ok((m, job))
    }

    /// Check a READY frame: signed load receipt naming exactly the approved shards.
    fn check_ready(&mut self, k: usize, job: &crate::worker::Job, body: &[u8]) -> Result<crate::worker::ReadyInfo> {
        let rl = u32::from_le_bytes(body[..4].try_into()?) as usize;
        let (receipt, info) = (&body[4..4 + rl], &body[4 + rl..]);
        let info: crate::worker::ReadyInfo = serde_json::from_slice(info)?;
        let v = self.vctx.as_ref().unwrap();
        let (sj, sr) = job.slice_jr();
        let mut sh = if sr > 1 {
            crate::registry::slices::piece_slice_shards(&v.man, (job.piece[0], job.piece[1]), sj, sr)
        } else {
            crate::registry::shards_for_tensors(&v.man, &crate::registry::piece_tensors(&v.man, (job.piece[0], job.piece[1])))
        };
        sh.sort();
        let mut reported_shards = info.shard_digests.clone();
        reported_shards.sort();
        ensure!(info.model_digest == job.model_digest && info.piece == job.piece && reported_shards == sh,
            "worker readiness inventory does not match the signed model piece");
        let w = self.parties[k].worker.as_ref().context("unverified worker")?;
        crate::verify::verify_receipt(
            receipt,
            &crate::verify::Expect {
                worker_key: &w.key,
                job_id: &job.job_id,
                attempt_id: &job.attempt_id,
                model_digest: &job.model_digest,
                plan_digest: &v.man.m.body.execution_plan_digest,
                shard_digests: &sh,
                input_digest: &crate::registry::digest_str(&crate::registry::canonical(job)?),
                output_digest: &crate::registry::digest_str(&crate::registry::canonical(&sh)?),
                operation: &job.load_operation(),
                nonce: &job.attempt_id,
                statuses: &["loaded"],
            },
        )
        .context("load receipt rejected")?;
        let v = self.vctx.as_mut().unwrap();
        v.stats.load_receipts_verified += 1;
        v.stats.ready.push((k, info.clone()));
        Ok(info)
    }

    /// Exposure-ledger admission of process `k`'s worker for its slot.
    fn note_perf(&mut self, k: usize, reply: Option<(f64, bool)>, compute_s: f64) {
        let cells = self.cells();
        let Some(id) = self.parties[k].worker.as_ref().map(|w| w.hello.worker_id.clone()) else { return };
        let Some(v) = self.vctx.as_mut() else { return };
        // `piece` = cell index (piece · slices + slice)
        let (slot, piece) = (k / cells, k % cells);
        let pos = match v.stats.per_worker.iter().position(|p| p.worker_id == id && p.slot == slot && p.piece == piece) {
            Some(p) => p,
            None => {
                let endpoint_key = self.parties[k].endpoint_key.clone();
                v.stats.per_worker.push(WorkerPerf { worker_id: id, endpoint_key, slot, piece, ..Default::default() });
                v.stats.per_worker.len() - 1
            }
        };
        let p = &mut v.stats.per_worker[pos];
        p.replies += 1;
        p.compute_s += compute_s;
        if let Some((s, late)) = reply {
            p.timed_replies += 1;
            p.timed_compute_s += compute_s;
            p.reply_s += s;
            p.lease_misses += late as u64;
            if slot < self.party_rtt_ema.len() && s.is_finite() && s > 0.0 {
                // Only update RTT EMA on fast backbone ops (`qkv`/`o`) or sub-500ms replies so a
                // one-time cold MoE expert download doesn't permanently poison a fast machine's EMA.
                let is_backbone = self.round_op.1 <= 1;
                if is_backbone || s < 0.5 {
                    let prev = self.party_rtt_ema[slot];
                    self.party_rtt_ema[slot] = if prev <= 0.0 { s } else { 0.8 * prev + 0.2 * s };
                    let net_s = (s - compute_s).max(0.0);
                    let prev_n = self.party_net_rtt_ema[slot];
                    self.party_net_rtt_ema[slot] = if prev_n <= 0.0 { net_s } else { 0.8 * prev_n + 0.2 * net_s };
                }
            }
        }
    }

    fn admit(&mut self, k: usize, piece: (usize, usize)) -> Result<()> {
        let slot = k / self.cells();
        let w = self.parties[k].worker.as_ref().context("unverified worker")?;
        let (id, op) = (w.hello.worker_id.clone(), w.hello.operator.clone());
        let v = self.vctx.as_mut().unwrap();
        let job = v.job_id.clone();
        v.exposure.check_and_record(&job, &id, &op, slot, piece)
    }

    /// Verified-mode LOAD: admit every worker (exposure policy), send each a JOB with the
    /// signed manifest; workers fetch their shards from the CDN, verify and preload them.
    fn load_verified(&mut self, ranges: &[(usize, usize)]) -> Result<()> {
        let t = Instant::now();
        self.ranges = ranges.to_vec();
        let (cells, r) = (self.cells(), self.slices);
        let piece_of = |k: usize| ranges[(k % cells) / r];
        let total = self.parties.len();
        for k in 0..total {
            if let Err(e) = self.admit(k, piece_of(k)) {
                self.vctx.as_mut().unwrap().stats.exposure_refusals.push(format!("{e:#}"));
                self.replace_process(k, &format!("not admissible: {e:#}"))?; // admits a fresh worker
            }
        }
        let wave = self.max_parallel_loads;
        for w0 in (0..total).step_by(wave.min(total)) {
            let mut expect: std::collections::HashMap<usize, crate::worker::Job> = std::collections::HashMap::new();
            for k in (w0..total).take(wave) {
                let (m, job) = self.job_message(k, piece_of(k))?;
                self.stats.bytes_up += m.len() as u64;
                self.parties[k].link.send(Some(m));
                expect.insert(k, job);
            }
            let deadline = Instant::now() + setup_timeout();
            let mut died: Vec<usize> = Vec::new();
            while !expect.is_empty() {
                self.check_cancelled()?;
                // poll, so a worker that dies during setup is replaced instead of being awaited
                let f = match self.rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(f) => f?,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        self.check_cancelled()?;
                        ensure!(Instant::now() < deadline, "a worker did not finish its job setup within {:?}", setup_timeout());
                        let dead: Vec<usize> = expect.keys().copied().filter(|&k| matches!(self.parties[k].link.is_closed(), Ok(true))).collect();
                        for k in dead {
                            expect.remove(&k);
                            died.push(k);
                        }
                        continue;
                    }
                    Err(e) => return Err(e).context("worker link channel closed during job setup"),
                };
                if f.uid != self.parties[f.k].uid || !expect.contains_key(&f.k) || (f.tag != TAG_READY && f.tag != TAG_ERROR) {
                    self.stats.late_responses_ignored += 1;
                    if f.tag == TAG_COMPUTE {
                        self.vctx.as_mut().unwrap().stats.stale_rejected += 1;
                    }
                    continue;
                }
                let job = expect.remove(&f.k).unwrap();
                if f.tag == TAG_ERROR {
                    bail!("worker process {} cannot execute job: {}", f.k, String::from_utf8_lossy(&f.body));
                }
                self.check_ready(f.k, &job, &f.body)?;
            }
            // replace the dead only now: replace_process consumes the frame channel while it
            // waits for its replacement, which would swallow other workers' READY frames
            for k in died {
                self.replace_process(k, "worker process exited during job setup")?;
            }
        }
        self.stats.shard_ranges = self.ranges.clone();
        self.stats.loads += 1;
        self.stats.load_wall_s += t.elapsed().as_secs_f64();
        self.stats.worker_rss_bytes = self.parties.iter().map(|p| proc_rss(p.link.process_id().unwrap_or_default())).collect();
        Ok(())
    }

    /// Replace worker process `k` (cheater, dead, unresponsive or not admissible) by a new
    /// eligible worker: fresh identity unless a test supplies candidates, exposure-ledger
    /// admission, JOB (warm or cold cache), READY. The slot keeps its share index, so the
    /// replacement can be given exactly the shares the old worker had (never new ones).
    pub fn replace_process(&mut self, k: usize, reason: &str) -> Result<()> {
        let t = Instant::now();
        // `sh` here is the cell index (piece · slices + slice); `piece` its layer range
        let cells = self.cells();
        let (i, sh) = (k / cells, k % cells);
        let piece = self.ranges[sh / self.slices];
        let cap = self.max_replacements;
        ensure!(
            self.vctx.as_ref().unwrap().stats.replacements.len() < cap,
            "replacement limit ({cap}) reached: workers keep failing (overloaded host? RAM budget below the piece size?) — stopping instead of churning"
        );
        let old = self.parties[k].worker.as_ref().map(|w| w.hello.worker_id.clone()).unwrap_or_default();
        let old_endpoint_key = self.parties[k].endpoint_key.clone();
        // every departure is recorded, whether or not a replacement is found below
        self.vctx.as_mut().unwrap().stats.departures.push(Departure { endpoint_key: old_endpoint_key.clone(), slot: i, piece: sh, kind: departure_kind(reason).into() });
        // A remote machine cannot be killed: the old worker is only *abandoned* (link closed
        // after its backlog). Whatever it still sends arrives with its old process id and
        // is rejected as stale — it can never overwrite an accepted result.
        self.parties[k].link.send(None);
        let mut refused = Vec::new();
        for _ in 0..6 {
            let v = self.vctx.as_mut().unwrap();
            v.replacements_made += 1;
            let c = v.replacements_made;
            let dir = if v.test_candidates.is_empty() { v.root.join(format!("r{c}-w{i}-s{sh}")) } else { v.test_candidates.remove(0) };
            let fresh;
            let replacement_endpoint = if self.spawn.endpoints.get(k).is_some() {
                match self.spawn.replacement_endpoints.get(c - 1) {
                    Some(e) => Some(e),
                    // configured spares used up: ask the scheduler for a worker now (S5); it is
                    // pinned and ledger-admitted below exactly like a configured spare
                    None => match &self.spawn.spare_provider {
                        Some(p) => match (p.0)(i, sh) {
                            Ok(Some(e)) => {
                                fresh = e;
                                self.vctx.as_mut().unwrap().stats.fresh_spares_requested += 1;
                                Some(&fresh)
                            }
                            Ok(None) => bail!("no replacement worker available (refused or unreachable: {refused:?})"),
                            Err(e) => bail!("fresh spare request failed: {e} (refused or unreachable: {refused:?})"),
                        },
                        None => bail!("no remote replacement endpoint configured (refused or unreachable: {refused:?})"),
                    },
                }
            } else {
                None
            };
            // an unreachable or busy candidate (e.g. 503: no idle relay) is skipped, not fatal
            let p = match spawn_party(&self.spawn, &self.rtx, i, sh, k, None, Some(&dir), &format!("op-r{c}"), replacement_endpoint) {
                Ok(p) => p,
                Err(e) if replacement_endpoint.is_some() => {
                    refused.push(format!("connect: {e:#}"));
                    continue;
                }
                Err(e) => return Err(e),
            };
            let prev = std::mem::replace(&mut self.parties[k], p);
            self.retired.push(prev);
            if let Err(e) = self.admit(k, piece) {
                refused.push(format!("{e:#}"));
                self.vctx.as_mut().unwrap().stats.exposure_refusals.push(format!("{e:#}"));
                let _ = self.parties[k].link.close();
                let _ = self.parties[k].link.wait_closed();
                continue;
            }
            let (m, job) = self.job_message(k, piece)?;
            self.stats.bytes_up += m.len() as u64;
            self.parties[k].link.send(Some(m));
            let uid = self.parties[k].uid;
            let deadline = Instant::now() + setup_timeout();
            let info = loop {
                let f = match self.rx.recv_timeout(Duration::from_secs(1)) {
                    Ok(f) => f?,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        ensure!(Instant::now() < deadline, "replacement worker did not get ready within {:?}", setup_timeout());
                        if matches!(self.parties[k].link.is_closed(), Ok(true)) {
                            break None; // the replacement died too: try the next candidate
                        }
                        continue;
                    }
                    Err(e) => return Err(e).context("worker link channel closed while awaiting a replacement"),
                };
                if f.uid != uid || (f.tag != TAG_READY && f.tag != TAG_ERROR) {
                    self.stats.late_responses_ignored += 1;
                    if f.tag == TAG_COMPUTE {
                        self.vctx.as_mut().unwrap().stats.stale_rejected += 1;
                    }
                    continue;
                }
                if f.tag == TAG_ERROR {
                    bail!("replacement worker cannot execute job: {}", String::from_utf8_lossy(&f.body));
                }
                break Some(self.check_ready(k, &job, &f.body)?);
            };
            let Some(info) = info else {
                refused.push("replacement exited before it was ready".into());
                continue;
            };
            self.stats.cheaters_identified.retain(|x| *x != i);
            self.strikes[i] = 0;
            self.lease_misses[k] = 0;
            let new = self.parties[k].worker.as_ref().map(|w| w.hello.worker_id.clone()).unwrap_or_default();
            let v = self.vctx.as_mut().unwrap();
            v.stats.workers.push(self.parties[k].worker.as_ref().unwrap().hello.clone());
            v.stats.replacements.push(Replacement { old_endpoint_key: old_endpoint_key.clone(), slot: i, piece: sh, reason: reason.into(), old_worker: old, new_worker: new, refused_candidates: refused, secs: t.elapsed().as_secs_f64(), ready: Some(info) });
            eprintln!("[coordinator] replaced slot {i} piece {sh} ({reason}) in {:.2}s", t.elapsed().as_secs_f64());
            return Ok(());
        }
        bail!("no eligible replacement worker for slot {i}")
    }

    /// Tell every worker process which piece of the model to hold (LOAD). Can be called
    /// again at any time to move pieces between workers; the workers drop their old
    /// piece and load the new one without restarting or re-handshaking.
    pub fn load_pieces(&mut self, ranges: &[(usize, usize)]) -> Result<()> {
        crate::shard::validate(ranges, self.nl)?;
        let s = self.ranges.len();
        ensure!(ranges.len() == s, "this session has {s} worker processes per party");
        if self.vctx.is_some() {
            return self.load_verified(ranges);
        }
        let t = Instant::now();
        let flags = if self.fused { LOAD_FUSED } else { 0 }
            | if self.i32_weights { LOAD_I32 } else { 0 };
        // at most `wave` workers load at once (a co-located test box; separate machines
        // would use the default: everyone in parallel)
        let wave = self.max_parallel_loads;
        let total = self.parties.len();
        let mut slowest: f64 = 0.0;
        for w0 in (0..total).step_by(wave.min(total)) {
        let mut expect = std::collections::HashMap::new();
        for (k, p) in self.parties.iter_mut().enumerate().skip(w0).take(wave) {
            let (a, e) = ranges[k % s];
            let mut m = Vec::new();
            w_u32(&mut m, LOAD_CMD)?;
            w_u32(&mut m, self.model.len() as u32)?;
            m.extend_from_slice(self.model.as_bytes());
            w_u32(&mut m, a as u32)?;
            w_u32(&mut m, e as u32)?;
            w_u32(&mut m, flags)?;
            p.link.send(Some(m));
            expect.insert(k, ());
        }
        while !expect.is_empty() {
            let f = self.rx.recv_timeout(Duration::from_secs(3600)).context("a worker did not finish loading")??;
            if f.tag == TAG_LOADED && expect.remove(&f.k).is_some() {
                slowest = slowest.max(f64::from_bits(u64::from_le_bytes(f.body[..8].try_into()?)));
            } else {
                self.stats.late_responses_ignored += 1;
            }
        }
        }
        self.ranges = ranges.to_vec();
        self.stats.shard_ranges = self.ranges.clone();
        self.stats.loads += 1;
        self.stats.load_wall_s += t.elapsed().as_secs_f64();
        self.stats.worker_rss_bytes = self.parties.iter().map(|p| proc_rss(p.link.process_id().unwrap_or_default())).collect();
        let _ = slowest;
        Ok(())
    }

    /// Receive one frame for the current round (sequence numbers in `seqs`, piece `sh`).
    /// `seqs` is indexed by cell slot `party · slices + j`. With slicing, a party's reply is
    /// returned (merged) once all of its slices for this round have arrived and verified.
    /// The prefetched request for the round `key`, if the prediction was right (learns the
    /// round sequence either way). A wrong prediction drops the whole prefetch queue.
    fn pre_take(&mut self, key: RoundKey) -> Option<PreReq> {
        if let Some(prev) = self.pre.last_key.replace(key) {
            let mut g = ROUND_SEQUENCE.lock().unwrap_or_else(|e| e.into_inner());
            let pos = round_seq_slot(&mut g, &self.model);
            let (from, to) = (op_key(prev), op_key(key));
            if g[pos].1.insert(from, to) != Some(to) {
                // new or corrected transition: keep the on-disk copy current (rare after warm-up)
                save_round_seq(&self.model, &g[pos].1);
            }
        }
        match self.pre.queue.front() {
            Some(front) if front.key == key => self.pre.queue.pop_front(),
            Some(_) => {
                self.stats.precompute_mispredicts += 1;
                self.pre_drop_queue();
                None
            }
            None => None,
        }
    }

    /// Forget every prefetched request not yet claimed (their replies will be discarded).
    fn pre_drop_queue(&mut self) {
        for pr in std::mem::take(&mut self.pre.queue) {
            for c in pr.cells {
                let id = (c.uid, c.seq);
                self.pre.outstanding.remove(&id);
                self.pending.remove(&id);
                if self.pre.stash.remove(&id).is_none() {
                    self.pre.discard.insert(id);
                }
            }
        }
    }

    /// Pause prefetching after a failure, replacement or retry: drop every predicted request,
    /// forget the latency samples (a replacement worker's latency is unknown) and resume after
    /// `PRE_RESUME_CLEAN` clean rounds, once every party has been measured again.
    fn pre_disable(&mut self) {
        if self.pre.on {
            if self.pre.cooldown == 0 {
                self.stats.precompute_pauses += 1;
            }
            self.pre.cooldown = PRE_RESUME_CLEAN;
            // the round sequence resumes later: never learn a transition across the pause
            self.pre.last_key = None;
            self.pre_drop_queue();
            self.pre.stash.clear();
            for v in self.party_rtt_ema.iter_mut() {
                *v = 0.0;
            }
            for v in self.party_net_rtt_ema.iter_mut() {
                *v = 0.0;
            }
        }
    }

    /// Keep `depth` predicted rounds in flight at the seed parties after round `key`.
    fn pre_top_up(&mut self, key: RoundKey) -> Result<()> {
        // the full-share (critical-path) slot goes to the party with the lowest measured reply
        // latency, the seed slots to the others; nothing is prefetched before every party has
        // been measured. Shamir points stay bound to their slots (only who gets a seed vs the
        // full vector changes), and every prefetched request carries its own assignment, so a
        // later switch never mixes assignments within a round.
        let ema = &self.party_rtt_ema;
        if ema.len() != self.n || ema.iter().any(|v| *v <= 0.0) {
            return Ok(());
        }
        let t_deg = if self.ring32 { 1 } else { self.threshold.unwrap_or(2) };
        let mut by_rtt: Vec<usize> = (0..self.n).collect();
        by_rtt.sort_by(|&a, &b| ema[a].total_cmp(&ema[b]).then_with(|| a.cmp(&b)));
        let near = by_rtt[0];
        // Pick the `t` fastest remaining parties as active seed parties (leaving the slowest
        // straggler(s) on HOLD when n > t + 1, e.g. t=1/n=3 or t=2/n=4).
        let mut want_seeds: Vec<usize> = by_rtt[1..1 + t_deg].to_vec();
        want_seeds.sort();
        if (near != self.pre.full_slot && ema[near] < 0.8 * ema[self.pre.full_slot])
            || self.pre.seed_slots.len() != t_deg
            || self.pre.seed_slots.contains(&self.pre.full_slot)
        {
            self.pre.full_slot = near;
            self.pre.seed_slots = want_seeds;
        }
        // depth: the seed replies must arrive before their round. A round costs about the near
        // party's latency, a seed reply the far party's, so keep far/near rounds (+2) in flight.
        let near_s = ema[self.pre.full_slot].max(1e-3);
        let far_s = self.pre.seed_slots.iter().map(|&i| ema[i]).fold(0.0f64, f64::max);
        // Seed precomputation trades compact replies for uncompressed 61-bit replies (+66% bytes)
        // in order to hide latency heterogeneity between near and far parties. When all active
        // workers have similar RTT (e.g. same region or co-located), precomputation saves ~0ms of
        // RTT while bloating wire traffic; stay on compact replies unless explicitly forced.
        // In ring32 mode, replies are always 4 B/elem (no bloat), so always prefetch!
        let forced_pre = self.ring32
            || matches!(
                std::env::var("LATENT0_SS_PRECOMPUTE").ok().as_deref(),
                Some("1" | "true" | "yes" | "on")
            );
        if !forced_pre && self.compact_replies && (far_s < near_s * 1.35 || (far_s - near_s) < 0.015) {
            return Ok(());
        }
        let mut depth = ((far_s / near_s).ceil() as usize + 2).clamp(self.pre.depth, PRE_MAX_DEPTH);
        // Memory + WAN bufferbloat cap: keep total in-flight seed replies bounded (default 8 MiB,
        // enough to pipeline 8-16 rounds of Qwen 1.5B/7B speculative decode over asymmetric WAN
        // links while staying well below PRE_MAX_STASH_BYTES).
        let elem_bytes = if self.ring32 { (self.ring_bits as usize).div_ceil(8) } else { 8 };
        let per_round = (key.2 * key.3 * elem_bytes * self.pre.seed_slots.len()).max(1);
        let default_cap = if self.ring32 && key.2 > 12 {
            32 * 1024 * 1024
        } else {
            8 * 1024 * 1024
        };
        let inflight_cap = std::env::var("LATENT0_PRE_MAX_INFLIGHT_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_cap)
            .min(PRE_MAX_STASH_BYTES);
        depth = depth.min((inflight_cap / per_round).max(1));
        if self.ring32 && key.2 > 12 {
            depth = depth.min(6);
        }
        let mut cur = self.pre.queue.back().map(|p| p.key).unwrap_or(key);
        let seq: std::collections::HashMap<OpKey, OpKey> = {
            let mut g = ROUND_SEQUENCE.lock().unwrap_or_else(|e| e.into_inner());
            let pos = round_seq_slot(&mut g, &self.model);
            if g[pos].1.is_empty() {
                return Ok(());
            }
            g[pos].1.clone()
        };
        while self.pre.queue.len() < depth {
            let Some(&(l, o, c)) = seq.get(&op_key(cur)) else { break };
            // Never prefetch the huge vocab-sized LM head (layer == nl): compact replies cut its
            // bandwidth in half and prevent multi-MB uncompressed head stalls over WAN.
            if l >= self.nl {
                break;
            }
            // the token count is constant within a pass; a new pass starts at a lower layer
            if l < cur.0 && cur.2 > PRE_CROSS_PASS_MAX_TOKENS {
                break;
            }
            let next = (l, o, cur.2, c);
            self.pre_send(next)?;
            cur = next;
        }
        Ok(())
    }

    /// Send both seed parties their ordinary request for the predicted round `key`.
    fn pre_send(&mut self, key: RoundKey) -> Result<()> {
        let (layer, op, n, cols) = key;
        let sh = crate::shard::shard_of(&self.ranges, if layer == self.nl { self.nl } else { layer });
        let len = n * cols;
        let mut seeds = Vec::with_capacity(self.pre.seed_slots.len());
        let mut cells = Vec::with_capacity(self.pre.seed_slots.len());
        for slot in self.pre.seed_slots.clone() {
            let mut sd = [0u8; 32];
            self.rng.fill_bytes(&mut sd);
            seeds.push(sd);
            let mut m = Vec::with_capacity(96);
            let share_end = if self.ring32 {
                w_u32(&mut m, RING32_CMD)?;
                w_u32(&mut m, layer as u32)?;
                w_u32(&mut m, op as u32)?;
                w_u32(&mut m, n as u32)?;
                if self.ring_bits < 32 {
                    m.push(3);
                    m.push(self.ring_bits);
                } else {
                    m.push(1);
                }
                m.extend_from_slice(&sd);
                w_u32(&mut m, len as u32)?;
                m.len()
            } else {
                w_u32(&mut m, layer as u32)?;
                w_u32(&mut m, op as u32)?;
                w_u32(&mut m, n as u32)?;
                w_u32(&mut m, 1)?;
                m.push(1);
                m.extend_from_slice(&sd);
                w_u32(&mut m, len as u32)?;
                let se = m.len();
                m.push(REPLY_FULL61);
                se
            };
            let (mut attempt, mut nonce_hex, mut in_dig) = (0u64, String::new(), String::new());
            if let Some(v) = self.vctx.as_mut() {
                in_dig = crate::registry::round_digest_str(&m[..share_end]);
                v.attempt += 1;
                attempt = v.attempt;
                let mut nonce = [0u8; 16];
                self.rng.fill_bytes(&mut nonce);
                nonce_hex = crate::registry::hex(&nonce);
                m.push(1);
                m.extend_from_slice(&attempt.to_le_bytes());
                m.extend_from_slice(&nonce);
            } else {
                m.push(0);
            }
            let kk = slot * self.cells() + sh * self.slices;
            let p = &mut self.parties[kk];
            self.stats.bytes_up += m.len() as u64;
            p.link.send(Some(m));
            p.reqs += 1;
            let seq = p.sent;
            p.sent += 1;
            self.pending.insert((p.uid, seq), (kk, Instant::now()));
            self.pre.outstanding.insert((p.uid, seq));
            cells.push(PreCell { slot, uid: p.uid, seq, attempt, nonce: nonce_hex, in_dig });
        }
        let (seed_slots, full_slot) = (self.pre.seed_slots.clone(), self.pre.full_slot);
        let ring32 = self.ring32;
        let ring_bits = self.ring_bits;
        self.pre.queue.push_back(PreReq { key, seed_slots, full_slot, seeds, cells, ring32, ring_bits });
        Ok(())
    }

    fn recv_round(&mut self, seqs: &[Option<u64>], sh: usize, banned: &[usize], timeout: Duration, exp: Option<&RoundExp>, rows: usize, n: usize, sparse_plan: Option<&SparseSlicePlan>) -> Result<Rx> {
        // a prefetched seed reply of this round that arrived earlier
        let early = if self.pre.stash.is_empty() {
            None
        } else {
            let cells = self.cells();
            let r_sl = self.slices;
            seqs.iter().enumerate().find_map(|(cs, s)| {
                let s = (*s)?;
                let kk = (cs / r_sl) * cells + sh * r_sl + cs % r_sl;
                let uid = self.parties.get(kk)?.uid;
                self.pre.stash.remove(&(uid, s))
            })
        };
        let from_stash = early.is_some();
        if let Some(f) = &early {
            self.pre.no_ema.remove(&(f.uid, f.seq));
        }
        let f = match early {
            Some(f) => f,
            None => match self.recv_frame_cancellable(timeout)? {
                Some(r) => r?,
                None => return Ok(Rx::Timeout),
            },
        };
        if !from_stash && f.tag == TAG_COMPUTE {
            let id = (f.uid, f.seq);
            if self.pre.discard.remove(&id) {
                return Ok(Rx::Ignored); // reply to a dropped prediction
            }
            if self.pre.outstanding.contains(&id) {
                // a later round's prefetched reply: keep it for that round
                self.stats.bytes_down_wire += 5 + f.body_len as u64;
                self.pending.remove(&id);
                self.pre.stash.insert(id, f);
                return Ok(Rx::Ignored);
            }
        }
        let down_b = 5 + f.body_len as u64;
        if !from_stash {
            self.stats.bytes_down_wire += down_b;
        }
        let (i, fsh, j) = self.k_parts(f.k);
        let r_sl = self.slices;
        let cs = i * r_sl + j;
        let mut reply_s = None;
        if f.tag == TAG_COMPUTE {
            if let Some((cell_k, t0)) = self.pending.remove(&(f.uid, f.seq)) {
                if f.uid == self.parties[f.k].uid {
                    let elapsed = f.recv_at.saturating_duration_since(t0);
                    let late = elapsed > self.lease_timeout;
                    if late {
                        self.lease_misses[cell_k] += 1; // answered, but after its lease expired
                    }
                    if !self.pre.no_ema.remove(&(f.uid, f.seq)) {
                        reply_s = Some((elapsed.as_secs_f64(), late));
                    }
                }
            }
        }
        if f.uid != self.parties[f.k].uid || f.tag != TAG_COMPUTE || fsh != sh || seqs.get(cs).copied().flatten() != Some(f.seq) || banned.contains(&i) {
            // late / abandoned attempts can never overwrite an accepted result
            self.stats.late_responses_ignored += 1;
            if let Some(v) = self.vctx.as_mut() {
                v.stats.stale_rejected += 1;
            }
            return Ok(Rx::Ignored);
        }
        let rep = match f.parsed {
            Some((Ok(rep), parse_s)) => {
                // Reader threads parse replies in parallel across parties; track critical-path max.
                self.round_ser_down_s = self.round_ser_down_s.max(parse_s);
                rep
            }
            Some((Err(_), _)) => {
                self.stats.bad_frames += 1;
                return Ok(Rx::Ignored);
            }
            None => {
                let t_parse = Instant::now();
                let Ok(rep) = parse_compute(&f.body) else {
                    self.stats.bad_frames += 1;
                    return Ok(Rx::Ignored);
                };
                self.round_ser_down_s += t_parse.elapsed().as_secs_f64();
                rep
            }
        };
        if let (Some(e), Some(_)) = (exp, self.vctx.as_ref()) {
            let w = self.parties[f.k].worker.as_ref().context("unverified worker")?;
            let wid = w.hello.worker_id.clone();
            let (r, r_el, from_reader) = if let Some((res, el)) = f.rcpt_verified {
                (res, el, true)
            } else {
                let t = Instant::now();
                let v = self.vctx.as_ref().unwrap();
                let res = crate::verify::verify_receipt(
                    &rep.receipt,
                    &crate::verify::Expect {
                        worker_key: &w.key,
                        job_id: &v.job_id,
                        attempt_id: &e.attempts[cs].to_string(),
                        model_digest: &v.man.m.model_digest,
                        plan_digest: &v.man.m.body.execution_plan_digest,
                        shard_digests: &e.shards[j],
                        input_digest: &e.in_dig[cs],
                        output_digest: &rep.out_digest,
                        operation: &e.opname[j],
                        nonce: &e.nonces[cs],
                        statuses: &["completed", "fetched"],
                    },
                )
                .map(|_| ())
                .map_err(|err| format!("{err:#}"));
                (res, t.elapsed().as_secs_f64(), false)
            };
            let v = self.vctx.as_mut().unwrap();
            v.stats.receipt_verify_s += r_el;
            self.stats.receipt_bytes_total += rep.receipt.len() as u64;
            if from_reader {
                // Verified in parallel on the party's reader thread; track critical-path max.
                self.round_verify_rcpt_s = self.round_verify_rcpt_s.max(r_el);
            } else {
                self.round_verify_rcpt_s += r_el;
            }
            if let Some(&ns) = rep.tail.first() {
                let s_sign = ns as f64 * 1e-9;
                v.stats.worker_sign_s += s_sign;
                self.round_worker_sign_max_s = self.round_worker_sign_max_s.max(s_sign);
            }
            if rep.tail.len() >= 4 {
                if v.stats.resident.len() < self.parties.len() {
                    v.stats.resident.resize(self.parties.len(), (0, 0, 0));
                }
                v.stats.resident[f.k] = (rep.tail[1], rep.tail[2], rep.tail[3]);
                if rep.tail.len() >= 7 {
                    if v.stats.worker_cache.len() < self.parties.len() {
                        v.stats.worker_cache.resize(self.parties.len(), WorkerCacheStats::default());
                    }
                    let loads = rep.tail[1];
                    let evictions = rep.tail[2];
                    let resident_bytes = rep.tail[3];
                    let reloads = rep.tail[4];
                    let ram_hits = rep.tail[5];
                    let load_s = rep.tail[6] as f64 * 1e-9;
                    let packed_hits = rep.tail.get(7).copied().unwrap_or(0);
                    let packed_writes = rep.tail.get(8).copied().unwrap_or(0);
                    let denom = ram_hits + loads;
                    let cache_hit_rate = if denom > 0 { ram_hits as f64 / denom as f64 } else { 0.0 };
                    v.stats.worker_cache[f.k] = WorkerCacheStats {
                        loads,
                        reloads,
                        evictions,
                        resident_bytes,
                        ram_hits,
                        load_s,
                        cache_hit_rate,
                        packed_hits,
                        packed_writes,
                    };
                    let mut tot_load_s = 0.0;
                    let mut tot_reloads = 0u64;
                    let mut tot_hits = 0u64;
                    let mut tot_loads = 0u64;
                    for wc in &v.stats.worker_cache {
                        tot_load_s += wc.load_s;
                        tot_reloads += wc.reloads;
                        tot_hits += wc.ram_hits;
                        tot_loads += wc.loads;
                    }
                    v.stats.total_weight_load_s = tot_load_s;
                    v.stats.total_reloads = tot_reloads;
                    v.stats.total_ram_hits = tot_hits;
                    v.stats.avg_cache_hit_rate = if tot_hits + tot_loads > 0 {
                        tot_hits as f64 / (tot_hits + tot_loads) as f64
                    } else {
                        0.0
                    };
                }
            }
            match r {
                Ok(_) => v.stats.receipts_verified += 1,
                Err(err) => {
                    // a reply whose receipt does not match is discarded and its sender treated as faulty
                    v.stats.receipts_rejected += 1;
                    if v.stats.receipt_reject_reasons.len() < 50 {
                        v.stats.receipt_reject_reasons.push(format!("{wid}: {err}"));
                    }
                    v.ckpt.fail(serde_json::json!({"kind": "receipt-rejected", "job_id": v.job_id, "worker": wid, "slot": i, "operation": e.opname[j], "attempt": e.attempts[cs], "reason": err}))?;
                    if !self.stats.cheaters_identified.contains(&i) {
                        self.stats.cheaters_identified.push(i);
                    }
                    if !self.bad_cells.contains(&f.k) {
                        self.bad_cells.push(f.k);
                    }
                    return Ok(Rx::Ignored);
                }
            }
        }
        self.stats.party_compute_sum_s += rep.secs;
        self.stats.bytes_down += down_b;
        self.round_bytes_down += down_b;
        self.note_perf(f.k, reply_s, rep.secs);
        if r_sl == 1 {
            return Ok(Rx::Got(i, rep.secs, rep.outs));
        }
        // a slice of party i's reply: keep it until every slice of the party is in
        // a receipt-verified slice of the wrong length or encoding is signed evidence of a faulty
        // cell: pin it (replaced alone) instead of letting the party's round stall
        let expected_len = if let Some(sp) = sparse_plan {
            sp.expected_out_lens[j]
        } else {
            let (a, b) = self.slice_range(rows, j);
            n * (b - a)
        };
        let well_formed = !rep.outs.is_empty()
            && rep.outs.iter().all(|o| match o {
                OutVec::Full(v) => v.len() == expected_len,
                OutVec::Compact { vals, .. } => vals.len() == expected_len,
                OutVec::CompactPacked { len, .. } => *len == expected_len,
                OutVec::Ring32(v) => v.len() == expected_len,
            });
        if !well_formed {
            self.stats.bad_frames += 1;
            if !self.bad_cells.contains(&f.k) {
                self.bad_cells.push(f.k);
            }
            if !self.stats.cheaters_identified.contains(&i) {
                self.stats.cheaters_identified.push(i);
            }
            return Ok(Rx::Ignored);
        }
        let buf = self.slice_buf.entry(i).or_insert_with(|| vec![None; r_sl]);
        if buf[j].is_some() {
            self.stats.bad_frames += 1;
            return Ok(Rx::Ignored);
        }
        buf[j] = Some((rep.secs, rep.outs));
        if buf.iter().any(Option::is_none) {
            return Ok(Rx::Ignored);
        }
        let parts: Vec<(f64, Vec<OutVec>)> = self.slice_buf.remove(&i).unwrap().into_iter().map(Option::unwrap).collect();
        let secs = parts.iter().map(|p| p.0).fold(0f64, f64::max);
        let merged = if let Some(sp) = sparse_plan {
            if sp.is_rows {
                merge_sparse_gu_slices(
                    parts.into_iter().map(|p| p.1).collect(),
                    &sp.gu_scatter,
                    &sp.expected_out_lens,
                    n * rows,
                )
            } else {
                merge_sparse_down_slices(parts.into_iter().map(|p| p.1).collect(), n * rows)
            }
        } else {
            let ranges: Vec<(usize, usize)> = (0..r_sl).map(|j| self.slice_range(rows, j)).collect();
            merge_slices(parts.into_iter().map(|p| p.1).collect(), &ranges, rows, n)
        };
        match merged {
            Some(outs) => Ok(Rx::Got(i, secs, outs)),
            None => {
                // slices well-formed alone but with mixed encodings: the cells whose encoding
                // differs from the request's are faulty; without a reference, suspect all cells
                self.stats.bad_frames += 1;
                for j in 0..r_sl {
                    let k = self.cell_k(i, fsh, j);
                    if !self.bad_cells.contains(&k) {
                        self.bad_cells.push(k);
                    }
                }
                if !self.stats.cheaters_identified.contains(&i) {
                    self.stats.cheaters_identified.push(i);
                }
                Ok(Rx::Ignored)
            }
        }
    }

    /// Bits k such that every output of this round satisfies |y| < 2^(k-1), from
    /// Cauchy–Schwarz: |W_q x_q| ≤ max_r‖W_q[r]‖·‖x_q‖ (fused: sum of both blocks).
    /// None if the bound is too wide for a compact reply.
    fn round_bits(&self, layer: usize, op: usize, flat: &[u64], n: usize, cols: usize, c1: usize) -> Option<u32> {
        let nn = |a: &[u64]| a.iter().map(|v| { let x = to_signed(*v) as f64; x * x }).sum::<f64>().sqrt();
        let g = |l: usize, i: usize| self.norms.get(l).and_then(|v| v.get(i)).copied();
        let mut b = 0f64;
        for t in 0..n {
            let x = &flat[t * cols..(t + 1) * cols];
            let bt = if layer == self.nl {
                g(self.nl, 0)? * nn(x)
            } else if op < 4 {
                g(layer, op)? * nn(x)
            } else {
                let (n1, n2) = (nn(&x[..c1]), nn(&x[c1..]));
                let (first, cross, second) = if op == 4 { (g(layer, 1)?, g(layer, 4)?, g(layer, 2)?) } else { (g(layer, 3)?, g(layer, 5)?, g(layer + 1, 0)?) };
                (first * n1).max(cross * n1 + second * n2)
            };
            b = b.max(bt);
        }
        // Worst-case Cauchy-Schwarz overestimates dot products in high dimension `cols` by
        // ~sqrt(cols). Tightening by a conservative 7-sigma margin (`sqrt(cols) / 7`, >= 1)
        // saves 2-4 wire bits per element; exact F_P Freivalds verifies every round and
        // automatically disables tightening if any rare outlier ever triggers escalation.
        let eff_b = if self.compact_tight && cols >= 256 {
            let div = ((cols as f64).sqrt() / 7.0).max(1.0);
            b / div
        } else {
            b
        };
        // Since 2^ceil(log2(eff_b*(1+1e-9)+2)) > |y| + 1, k = m + 1 guarantees |y| < 2^(k-1) strictly.
        let k = ((eff_b * (1.0 + 1e-9) + 2.0).log2().ceil() as u32 + 1).max(2);
        if k <= 59 { Some(k) } else { None }
    }

    #[allow(dead_code)]
    fn share(&mut self, v: &[u64]) -> Vec<Vec<u64>> {
        match self.threshold {
            None => make_shares(&mut self.rng, v, self.n),
            Some(t) => make_shamir_shares(&mut self.rng, v, self.n, t),
        }
    }

    /// Secret-shared `W x` for every token vector in `xs`. `layer == nl` is the LM head.
    /// For fused ops, `rows` is the total output length and the second block (from
    /// `split`) uses its own scale.
    pub fn apply(&mut self, layer: usize, op: usize, rows: usize, xs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        self.apply_split(layer, op, rows, xs, rows)
    }

    /// Secret-shared sparse MoE op (`Op::Gu` row-filtered or `Op::Down` col-filtered).
    pub fn apply_sparse(
        &mut self,
        layer: usize,
        op: usize,
        rows: usize,
        xs: &[Vec<f64>],
        sparse: &SparseRound,
    ) -> Result<Vec<Vec<f64>>> {
        self.apply_split_ex(layer, op, rows, xs, rows, Some(sparse))
    }

    pub fn moe_routing(&self) -> latent0_client::MoeRoutingMode {
        self.moe_routing
    }

    pub fn record_moe_eval(&mut self, total_experts: usize, active_experts: usize, n_tokens: usize, has_shared: bool) {
        let shared = usize::from(has_shared);
        let dense_slots = (total_experts + shared) as u64 * n_tokens as u64;
        let act_slots = (active_experts + shared) as u64 * n_tokens as u64;
        self.stats.moe_total_expert_slots += dense_slots;
        self.stats.moe_active_expert_evals += act_slots;
        // 3 matrix ops per expert (gate_proj, up_proj, down_proj)
        self.stats.moe_expert_matmuls_dense_equiv += dense_slots * 3;
        self.stats.moe_expert_matmuls_executed += act_slots * 3;
    }

    pub fn record_moe_eval_exact(&mut self, total_experts: usize, active_slots_total: usize, n_tokens: usize, has_shared: bool) {
        let shared = usize::from(has_shared);
        let dense_slots = (total_experts + shared) as u64 * n_tokens as u64;
        let act_slots = active_slots_total as u64 + shared as u64 * n_tokens as u64;
        self.stats.moe_total_expert_slots += dense_slots;
        self.stats.moe_active_expert_evals += act_slots;
        self.stats.moe_expert_matmuls_dense_equiv += dense_slots * 3;
        self.stats.moe_expert_matmuls_executed += act_slots * 3;
    }

    /// One verified round. In verified mode a failed round (cheater, dead or late worker,
    /// rejected receipt) gets its culprits replaced by eligible workers and is retried ONCE
    /// with exactly the same shares (the replacement takes over the slot's share index;
    /// nobody ever receives a second share of the same secret).
    pub fn apply_split(&mut self, layer: usize, op: usize, rows: usize, xs: &[Vec<f64>], split: usize) -> Result<Vec<Vec<f64>>> {
        self.apply_split_ex(layer, op, rows, xs, split, None)
    }

    fn apply_split_ex(
        &mut self,
        layer: usize,
        op: usize,
        rows: usize,
        xs: &[Vec<f64>],
        split: usize,
        sparse: Option<&SparseRound>,
    ) -> Result<Vec<Vec<f64>>> {
        if self.vctx.is_none() {
            return self.apply_split_once_ex(layer, op, rows, xs, split, sparse);
        }
        self.bad_cells.clear();
        let r = self.apply_split_once_ex(layer, op, rows, xs, split, sparse);
        let sh = crate::shard::shard_of(&self.ranges, if layer == self.nl { self.nl } else { layer });
        let r_sl = self.slices;
        let max_strikes = self.max_lease_strikes;
        // replies still outstanding past their lease count as lease misses (a hung worker);
        // a merely slow reply (missed hedge deadline) only demotes the worker to hot spare
        let now_uids: std::collections::HashSet<u64> = self.parties.iter().map(|p| p.uid).collect();
        let lease = self.lease_timeout;
        let expired: Vec<(u64, u64)> = self.pending.iter().filter(|(_, (_, t0))| t0.elapsed() > lease).map(|(k, _)| *k).collect();
        for key in expired {
            let (cell_k, _) = self.pending.remove(&key).unwrap();
            if now_uids.contains(&key.0) {
                self.lease_misses[cell_k] += 1;
            }
        }
        // (party, reason, cells to replace): with slicing only the faulty cells of a party
        let mut culprits: Vec<(usize, String, Vec<usize>)> = Vec::new();
        for &i in &self.stats.cheaters_identified.clone() {
            let all: Vec<usize> = (0..r_sl).map(|j| self.cell_k(i, sh, j)).collect();
            let mine: Vec<usize> = self.bad_cells.iter().copied().filter(|k| all.contains(k)).collect();
            culprits.push((i, "failed verification (Freivalds / receipt)".to_string(), if mine.is_empty() { all } else { mine }));
        }
        for i in 0..self.n {
            if culprits.iter().any(|c| c.0 == i) {
                continue;
            }
            let cells: Vec<usize> = (0..r_sl).map(|j| self.cell_k(i, sh, j)).collect();
            let dead: Vec<usize> = cells.iter().copied().filter(|&k| matches!(self.parties[k].link.is_closed(), Ok(true))).collect();
            let timed_out: Vec<usize> = cells.iter().copied().filter(|&k| self.lease_misses[k] >= max_strikes).collect();
            if !dead.is_empty() {
                culprits.push((i, "worker process exited".into(), dead));
            } else if !timed_out.is_empty() {
                culprits.push((i, format!("unresponsive: missed the lease deadline {max_strikes}x"), timed_out));
            }
        }
        if r.is_err() || !culprits.is_empty() {
            self.pre_disable();
        }
        if r.is_err() {
            if let Some(v) = self.vctx.as_mut() {
                let msg = format!("{:#}", r.as_ref().err().unwrap());
                v.stats.failed_attempts += 1;
                v.ckpt.fail(serde_json::json!({"kind": "round-failed", "job_id": v.job_id, "layer": layer, "op": op, "reason": msg}))?;
            }
        }
        if let Err(e) = &r {
            if !culprits.is_empty() {
                eprintln!("[client] round layer {layer} op {op} failed ({e:#}); replacing {:?}", culprits.iter().map(|c| (c.0, &c.1, &c.2)).collect::<Vec<_>>());
            }
        }
        for (i, why, cells) in &culprits {
            for &k in cells {
                if let Some(w) = self.parties[k].worker.as_ref() {
                    let (id, jid) = (w.hello.worker_id.clone(), self.vctx.as_ref().unwrap().job_id.clone());
                    let v = self.vctx.as_mut().unwrap();
                    if why.starts_with("failed") {
                        v.stats.cheaters.push((*i, id.clone()));
                        if let Some(key) = self.parties[k].endpoint_key.clone() {
                            v.stats.cheater_endpoint_keys.push(key);
                        }
                        v.exposure.block(&jid, &id, "", why)?;
                    }
                }
                self.replace_process(k, why)?;
            }
        }
        match r {
            Ok(v) => Ok(v),
            Err(e) => {
                if culprits.is_empty() {
                    return Err(e);
                }
                self.vctx.as_mut().unwrap().stats.retried_rounds += 1;
                self.retry_vecs = self.last_vecs.take();
                self.retry_slice_vecs = self.last_slice_vecs.take();
                self.apply_split_once_ex(layer, op, rows, xs, split, sparse).context("retry on replacement workers failed")
            }
        }
    }

    /// Fast Z_{2^32} 2-party additive ring round (`RING32_CMD`):
    /// - Dynamically scales activations per token so `|W_q · x_q| < 2^{30}` (signed `i32`, ~10-12 bits precision).
    /// - Splits `x_q` into `s_0 = expand_seed_u32(seed)` (sent as 32B seed to far party, precomputed off critical path)
    ///   and `s_1 = x_q.wrapping_sub(s_0)` (sent as raw 4 B/elem `u32` to near party).
    /// - Reconstructs `y_i32 = y_0.wrapping_add(y_1) as i32` and verifies with EXACT `F_P` Freivalds (`2^{-61}` soundness).
    /// - Returns `Ok(None)` on any outlier wraparound or verification mismatch so the caller seamlessly
    ///   executes the `F_P` fallback (which also pinpoints & replaces a malicious worker).
    fn apply_split_ring32(
        &mut self,
        layer: usize,
        op: usize,
        rows: usize,
        xs: &[Vec<f64>],
        split: usize,
    ) -> Result<Option<Vec<Vec<f64>>>> {
        self.check_cancelled()?;
        let cols = xs[0].len();
        let n = xs.len();
        let t_round_start = Instant::now();
        let t_enc = Instant::now();
        self.round_ser_down_s = 0.0;
        self.round_verify_rcpt_s = 0.0;
        self.round_worker_sign_max_s = 0.0;
        self.round_bytes_down = 0;

        let rbits = self.ring_bits;
        let target_bits = (rbits as f64) - 2.5;
        let q_clamp = 1i64 << (rbits as u32 - 2);
        let rmask: u32 = if rbits >= 32 { u32::MAX } else { (1u32 << rbits) - 1 };

        let g = |l: usize, i: usize| self.norms.get(l).and_then(|v| v.get(i)).copied();
        let div = if self.ring32_tight && cols >= 256 {
            ((cols as f64).sqrt() / 7.0).max(1.0)
        } else {
            1.0
        };
        let norm2 = |s: &[f64]| s.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
        let fused16 = layer < self.nl && (op == 4 || op == 5) && self.deltas[layer][op].is_some();
        let mut fused_rows: Option<Vec<i32>> = None;
        let mut tok_fx: Option<Vec<i32>> = None;
        let mut tok_fused: Option<Vec<(i32, i32)>> = None;
        let (c1, enc_scales, out_s1, out_s2) = if fused16 {
            let c1 = cols - self.hidden;
            let delta = self.deltas[layer][op].unwrap();
            let (Some(first), Some(cross), Some(second)) = (if op == 4 {
                (g(layer, 1), g(layer, 4), g(layer, 2))
            } else {
                (g(layer, 3), g(layer, 5), g(layer + 1, 0))
            }) else {
                return Ok(None);
            };
            let scale_d = pow2_f64(-delta);
            let f12s: Vec<(i32, i32)> = xs
                .iter()
                .map(|v| {
                    let b1 = &v[..c1];
                    let b2 = &v[c1..];
                    let b_raw = (first * norm2(b1) * scale_d).max(cross * norm2(b1) * scale_d + second * norm2(b2));
                    let b_eff = (b_raw / div).max(1e-12);
                    let f2_ring = (target_bits - b_eff.log2()).floor() as i32;
                    let f2 = f2_ring
                        .min(act_frac_slice_wb(b2, cols - c1, 15))
                        .min(act_frac_slice_wb(b1, c1, 15) + delta)
                        .min(act_cap_slice_bits(b2, 20))
                        .min(act_cap_slice_bits(b1, 20) + delta)
                        - 1;
                    (f2 - delta, f2)
                })
                .collect();
            let (f1, f2) = f12s[0];
            let (rf1, rf2) = if op == 4 {
                (self.row_fracs[layer][1].as_ref().unwrap(), self.row_fracs[layer][2].as_ref().unwrap())
            } else {
                (self.row_fracs[layer][3].as_ref().unwrap(), self.row_fracs[layer + 1][0].as_ref().unwrap())
            };
            fused_rows = Some(rf1.iter().map(|r| f1 + r).chain(rf2.iter().map(|r| f2 + r)).collect());
            tok_fused = Some(f12s);
            (c1, (f1, f2), 0, 0)
        } else if layer < self.nl && (op == 4 || op == 5) {
            let c1 = cols - self.hidden;
            let (ffirst, fcross, fsecond) = fused_fracs(&self.wfrac, layer, op);
            let delta = fcross - fsecond;
            let (Some(first), Some(cross), Some(second)) = (if op == 4 {
                (g(layer, 1), g(layer, 4), g(layer, 2))
            } else {
                (g(layer, 3), g(layer, 5), g(layer + 1, 0))
            }) else {
                return Ok(None);
            };
            let scale_d = pow2_f64(-delta);
            let wb = wbits();
            let f12s: Vec<(i32, i32)> = xs
                .iter()
                .map(|v| {
                    let b1 = &v[..c1];
                    let b2 = &v[c1..];
                    let b_raw = (first * norm2(b1) * scale_d).max(cross * norm2(b1) * scale_d + second * norm2(b2));
                    let b_eff = (b_raw / div).max(1e-12);
                    let f2_ring = (target_bits - b_eff.log2()).floor() as i32;
                    let t = ((f2_ring + fsecond)
                        .min(act_frac_slice_wb(b1, c1, wb) + fcross)
                        .min(act_frac_slice_wb(b2, cols - c1, wb) + fsecond)
                        .min(act_cap_slice_bits(b1, 20) + fcross)
                        .min(act_cap_slice_bits(b2, 20) + fsecond))
                        - 1;
                    (t - fcross, t - fsecond)
                })
                .collect();
            let (f1, f2) = f12s[0];
            tok_fused = Some(f12s);
            (c1, (f1, f2), f1 + ffirst, f2 + fsecond)
        } else {
            let (l, o) = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
            let Some(w_norm) = g(l, o) else {
                return Ok(None);
            };
            let wb = self.wbs[l][o];
            let fxs: Vec<i32> = xs
                .iter()
                .map(|v| {
                    let b_eff = ((w_norm * norm2(v)) / div).max(1e-12);
                    let fx_ring = (target_bits - b_eff.log2()).floor() as i32;
                    fx_ring
                        .min(act_frac_slice_wb(v, cols, wb))
                        .min(act_cap_slice_bits(v, self.activation_bits.min(20)))
                })
                .collect();
            let fx0 = fxs[0];
            let fw = self.wfrac[l][o];
            tok_fx = Some(fxs);
            (cols, (fx0, fx0), fx0 + fw, fx0 + fw)
        };
        let use_row_fracs = fused_rows.is_none() && (layer == self.nl || op < 4);

        let mut x_u32: Vec<u32> = Vec::with_capacity(n * cols);
        let mut flat_fp: Vec<u64> = Vec::with_capacity(n * cols);
        let push_q = |x: f64, sc: f64, xu: &mut Vec<u32>, fp: &mut Vec<u64>| -> bool {
            let q = (x * sc).round_ties_even() as i64;
            if q.abs() >= q_clamp {
                return false;
            }
            xu.push((q as i32 as u32) & rmask);
            fp.push(if q >= 0 { q as u64 } else { P - q.unsigned_abs() });
            true
        };
        if let Some(ref fxs) = tok_fx {
            for (ti, v) in xs.iter().enumerate() {
                let sc = pow2_f64(fxs[ti]);
                for &x in v {
                    if !push_q(x, sc, &mut x_u32, &mut flat_fp) {
                        return Ok(None);
                    }
                }
            }
        } else if let Some(ref f12s) = tok_fused {
            for (ti, v) in xs.iter().enumerate() {
                let (f1, f2) = f12s[ti];
                let (sc0, sc1) = (pow2_f64(f1), pow2_f64(f2));
                for &x in &v[..c1] {
                    if !push_q(x, sc0, &mut x_u32, &mut flat_fp) {
                        return Ok(None);
                    }
                }
                for &x in &v[c1..] {
                    if !push_q(x, sc1, &mut x_u32, &mut flat_fp) {
                        return Ok(None);
                    }
                }
            }
        }
        let mut round_encode_decode_s = t_enc.elapsed().as_secs_f64();

        if self.pre.cooldown > 0 {
            self.pre.cooldown -= 1;
        }
        // Enable seed precomputation during BOTH prefill (n <= 256) and decode on Ring32:
        // far worker pipelines W·r ahead of the near worker even on the first prompt!
        let pre_eligible = self.pre.on
            && self.pre.cooldown == 0
            && layer < self.nl
            && n <= 256
            && n * rows <= 4_194_304;
        let pre_key: RoundKey = (layer, op, n, cols);
        let pre_round = if pre_eligible {
            match self.pre_take(pre_key) {
                Some(pr) if pr.ring32 && pr.ring_bits == rbits => Some(pr),
                Some(_) => {
                    self.pre_drop_queue();
                    None
                }
                None => None,
            }
        } else {
            None
        };

        let t_share = Instant::now();
        let (seed_slot, full_slot, seed) = if let Some(ref pr) = pre_round {
            (pr.seed_slots[0], pr.full_slot, pr.seeds[0])
        } else {
            // Put the 32-byte seed on the slower party and the explicit vector on the faster party.
            let seed_slot = if self.party_rtt_ema[0] > 0.0
                && self.party_rtt_ema[1] > 0.0
                && self.party_rtt_ema[0] < self.party_rtt_ema[1]
            {
                1
            } else {
                0
            };
            let mut sd = [0u8; 32];
            self.rng.fill_bytes(&mut sd);
            (seed_slot, 1 - seed_slot, sd)
        };
        let mut s0 = expand_seed_u32(seed, x_u32.len());
        if rbits < 32 {
            for x in &mut s0 {
                *x &= rmask;
            }
        }
        let s1: Vec<u32> = x_u32
            .iter()
            .zip(&s0)
            .map(|(&xv, &r)| xv.wrapping_sub(r) & rmask)
            .collect();
        let round_crypto_share_s = t_share.elapsed().as_secs_f64();
        self.stats.client_share_s += round_encode_decode_s + round_crypto_share_s;

        let sh = crate::shard::shard_of(&self.ranges, layer);
        self.round_op = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
        let mut exp: Option<RoundExp> = self.vctx.as_ref().map(|v| {
            let key = self.round_op;
            let base = v.op_names.get(&key).cloned().unwrap_or_default();
            RoundExp {
                attempts: vec![0; 2],
                nonces: vec![String::new(); 2],
                in_dig: vec![String::new(); 2],
                shards: vec![v.op_shards.get(&key).cloned().unwrap_or_default()],
                opname: vec![base],
            }
        });
        std::thread::sleep(self.latency);
        self.stats.simulated_latency_s += 2.0 * self.latency.as_secs_f64();
        let mut seqs: Vec<Option<u64>> = vec![None; 2];
        let mut round_bytes_up = 0u64;
        let mut round_ser_up_s = 0.0f64;
        let mut round_crypto_hash_s = 0.0f64;

        // Dispatch seed_slot FIRST (32B seed if not already prefetched), then full_slot (4 B/elem).
        for slot in [seed_slot, full_slot] {
            if let Some(c) = pre_round.as_ref().and_then(|pr| pr.cells.iter().find(|c| c.slot == slot)) {
                if let Some(e) = exp.as_mut() {
                    e.attempts[slot] = c.attempt;
                    e.nonces[slot] = c.nonce.clone();
                    e.in_dig[slot] = c.in_dig.clone();
                }
                seqs[slot] = Some(c.seq);
                self.pre.outstanding.remove(&(c.uid, c.seq));
                self.pre.no_ema.insert((c.uid, c.seq));
                continue;
            }
            let t_ser = Instant::now();
            let is_seed = slot == seed_slot;
            let est = if is_seed { 96 } else { 64 + s1.len() * 4 };
            let mut m = Vec::with_capacity(est);
            w_u32(&mut m, RING32_CMD)?;
            w_u32(&mut m, layer as u32)?;
            w_u32(&mut m, op as u32)?;
            w_u32(&mut m, n as u32)?;
            if is_seed {
                if rbits < 32 {
                    m.push(3);
                    m.push(rbits);
                } else {
                    m.push(1);
                }
                m.extend_from_slice(&seed);
                w_u32(&mut m, x_u32.len() as u32)?;
            } else if rbits < 32 {
                let packed = pack_ring_bits(&s1, rbits);
                m.push(2);
                m.push(rbits);
                w_u32(&mut m, s1.len() as u32)?;
                m.extend_from_slice(&packed);
            } else {
                m.push(0);
                w_u32(&mut m, s1.len() as u32)?;
                for &v in &s1 {
                    m.extend_from_slice(&v.to_le_bytes());
                }
            }
            let share_end = m.len();
            let in_dig = if exp.is_some() && self.vctx.is_some() {
                let th = Instant::now();
                let d = crate::registry::round_digest_str(&m[..share_end]);
                round_crypto_hash_s += th.elapsed().as_secs_f64();
                d
            } else {
                String::new()
            };
            match (exp.as_mut(), self.vctx.as_mut()) {
                (Some(e), Some(v)) => {
                    v.attempt += 1;
                    let mut nonce = [0u8; 16];
                    self.rng.fill_bytes(&mut nonce);
                    e.attempts[slot] = v.attempt;
                    e.nonces[slot] = crate::registry::hex(&nonce);
                    e.in_dig[slot] = in_dig;
                    m.push(1);
                    m.extend_from_slice(&v.attempt.to_le_bytes());
                    m.extend_from_slice(&nonce);
                }
                _ => m.push(0),
            }
            let kk = slot * self.cells() + sh;
            if let (Some(e), Some(v), Some(w)) = (exp.as_ref(), self.vctx.as_ref(), self.parties[kk].worker.as_ref()) {
                let seq_next = self.parties[kk].sent;
                if let Ok(mut g) = self.parties[kk].reader_verify.lock() {
                    *g = Some(ReaderVerifyTask {
                        seq: seq_next,
                        worker_key: w.key,
                        job_id: v.job_id.clone(),
                        attempt_id: e.attempts[slot].to_string(),
                        model_digest: v.man.m.model_digest.clone(),
                        plan_digest: v.man.m.body.execution_plan_digest.clone(),
                        shard_digests: e.shards[0].clone(),
                        input_digest: e.in_dig[slot].clone(),
                        operation: e.opname[0].clone(),
                        nonce: e.nonces[slot].clone(),
                    });
                }
            }
            let p = &mut self.parties[kk];
            let mlen = m.len() as u64;
            self.stats.bytes_up += mlen;
            round_bytes_up += mlen;
            p.link.send(Some(m));
            p.reqs += 1;
            seqs[slot] = Some(p.sent);
            self.pending.insert((p.uid, p.sent), (kk, Instant::now()));
            p.sent += 1;
            round_ser_up_s += t_ser.elapsed().as_secs_f64();
        }
        round_ser_up_s = (round_ser_up_s - round_crypto_hash_s).max(0.0);
        if pre_eligible {
            if pre_round.is_some() {
                self.stats.precomputed_rounds += 1;
            }
            self.pre_top_up(pre_key)?;
        }

        let t_sent = Instant::now();
        let lease = self.lease_timeout;
        let banned: Vec<usize> = self.stats.cheaters_identified.clone();
        let mut got: [Option<Vec<u32>>; 2] = [None, None];
        let mut got_n = 0usize;
        let mut maxc = 0.0f64;
        let mut minc = f64::INFINITY;
        let mut first_reply_wait_s = 0.0f64;
        let mut wait_wall_s = 0.0f64;
        while got_n < 2 {
            let el = t_sent.elapsed();
            if el >= lease {
                break;
            }
            match self.recv_round(&seqs, sh, &banned, lease - el, exp.as_ref(), rows, n, None)? {
                Rx::Timeout => break,
                Rx::Ignored => {}
                Rx::Got(i, secs, mut outs) => {
                    maxc = maxc.max(secs);
                    minc = minc.min(secs);
                    let el_got = t_sent.elapsed();
                    if first_reply_wait_s == 0.0 {
                        first_reply_wait_s = el_got.as_secs_f64();
                    }
                    wait_wall_s = el_got.as_secs_f64();
                    if i < 2 && got[i].is_none() && outs.len() == 1 {
                        if let OutVec::Ring32(v) = outs.remove(0) {
                            if v.len() == n * rows {
                                got[i] = Some(v);
                                got_n += 1;
                                continue;
                            }
                        }
                    }
                    self.stats.bad_frames += 1;
                }
            }
        }
        if got_n < 2 {
            self.stats.ring32_fallbacks += 1;
            self.pre_disable();
            return Ok(None);
        }

        let t_rec = Instant::now();
        let y0 = got[0].take().unwrap();
        let y1 = got[1].take().unwrap();
        let mut y_i32 = Vec::with_capacity(y0.len());
        let mut y_fp = Vec::with_capacity(y0.len());
        for (&a, &b) in y0.iter().zip(&y1) {
            let s = sign_extend_ring(a.wrapping_add(b) & rmask, rbits);
            y_i32.push(s);
            y_fp.push(if s >= 0 { s as u64 } else { P - s.unsigned_abs() as u64 });
        }
        let round_crypto_recon_s = t_rec.elapsed().as_secs_f64();

        // Exact F_P Freivalds check (2^{-61} soundness) on the reconstructed signed integer product.
        let mut fv_s = 0.0f64;
        if let Some(ref fv) = self.freivalds {
            let tfv = Instant::now();
            let (rf, vf) = fv.get(&(layer, op)).context("no Freivalds vectors for op")?;
            let ok = (0..n).all(|t| {
                dot(rf, &y_fp[t * rows..(t + 1) * rows]) == dot(vf, &flat_fp[t * cols..(t + 1) * cols])
            });
            fv_s = tfv.elapsed().as_secs_f64();
            self.stats.freivalds_check_s += fv_s;
            if !ok {
                // Either a >7-sigma activation outlier wrapped mod 2^{rbits}, or a worker tampered.
                // Escalate to full 32-bit + non-tight margin and fall back to exact F_P (which pinpoints any malicious worker).
                self.ring32_tight = false;
                if self.ring_bits < 32 {
                    self.ring_bits = 32;
                    self.stats.ring_wire_bits = 32;
                }
                self.stats.ring32_fallbacks += 1;
                self.pre_disable();
                return Ok(None);
            }
        }

        std::thread::sleep(self.latency);
        self.stats.party_compute_max_s += maxc;
        self.stats.rounds += 1;
        self.stats.ring32_rounds += 1;

        let t_dec = Instant::now();
        let (s1_sc, s2_sc) = (pow2_f64(-out_s1), pow2_f64(-out_s2));
        let tok_enc = |t: usize| -> i32 { tok_fx.as_ref().map(|v| v[t]).unwrap_or(enc_scales.0) };
        let row_frac_ref: Option<&[i32]> = if use_row_fracs {
            let (l, o) = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
            self.row_fracs[l][o].as_deref()
        } else {
            None
        };
        let out: Vec<Vec<f64>> = if let Some(rf) = row_frac_ref {
            (0..n)
                .map(|t| {
                    let enc_t = tok_enc(t);
                    let slice = &y_i32[t * rows..(t + 1) * rows];
                    (0..rows)
                        .map(|r| slice[r] as f64 * pow2_f64(-(enc_t + rf[r])))
                        .collect()
                })
                .collect()
        } else if let Some(ref fr) = fused_rows {
            let f2_0 = enc_scales.1;
            (0..n)
                .map(|t| {
                    let shift = tok_fused.as_ref().map(|v| v[t].1 - f2_0).unwrap_or(0);
                    let slice = &y_i32[t * rows..(t + 1) * rows];
                    (0..rows)
                        .map(|r| slice[r] as f64 * pow2_f64(-(fr[r] + shift)))
                        .collect()
                })
                .collect()
        } else if let Some(ref fxs) = tok_fx {
            let (l, o) = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
            let fw = self.wfrac[l][o];
            (0..n)
                .map(|t| {
                    let sc = pow2_f64(-(fxs[t] + fw));
                    let slice = &y_i32[t * rows..(t + 1) * rows];
                    slice.iter().map(|&x| x as f64 * sc).collect()
                })
                .collect()
        } else {
            let f2_0 = enc_scales.1;
            (0..n)
                .map(|t| {
                    let shift = tok_fused.as_ref().map(|v| v[t].1 - f2_0).unwrap_or(0);
                    let (s1_t, s2_t) = if shift == 0 {
                        (s1_sc, s2_sc)
                    } else {
                        (pow2_f64(-(out_s1 + shift)), pow2_f64(-(out_s2 + shift)))
                    };
                    let slice = &y_i32[t * rows..(t + 1) * rows];
                    (0..rows)
                        .map(|r| slice[r] as f64 * if r < split { s1_t } else { s2_t })
                        .collect()
                })
                .collect()
        };
        let dec_s = t_dec.elapsed().as_secs_f64();
        round_encode_decode_s += dec_s;
        self.stats.client_share_s += dec_s;

        let mut round_verify_ckpt_s = 0.0f64;
        if let Some(v) = self.vctx.as_mut() {
            let t_ck = Instant::now();
            let key = self.round_op;
            let cells = self.ranges.len();
            let workers: Vec<String> = (0..2)
                .map(|i| {
                    self.parties[i * cells + sh]
                        .worker
                        .as_ref()
                        .map(|w| w.hello.worker_id.clone())
                        .unwrap_or_default()
                })
                .collect();
            let rec = serde_json::json!({
                "seq": self.stats.rounds,
                "job_id": v.job_id,
                "operation": exp.as_ref().and_then(|e| e.opname.first()).or_else(|| v.op_names.get(&key)),
                "layer": layer,
                "op": op,
                "model_digest": v.man.m.model_digest,
                "execution_plan_digest": v.man.m.body.execution_plan_digest,
                "weight_shard_digests": exp.as_ref().and_then(|e| e.shards.first()).or_else(|| v.op_shards.get(&key)),
                "workers": workers,
                "attempts": exp.as_ref().map(|e| e.attempts.clone()),
                "status": "accepted",
                "verification": "ring32: 2-party Z_{2^32} + freivalds r^T y = (r^T W) x over F_p",
            });
            v.ckpt.accept_async(rec, y_fp)?;
            if layer == self.nl {
                v.ckpt.flush_pending()?;
            }
            v.stats.checkpoints = v.ckpt.accepted;
            v.stats.failed_attempts = v.stats.failed_attempts.max(v.ckpt.failed);
            v.stats.checkpoint_bytes = v.ckpt.bytes;
            round_verify_ckpt_s += t_ck.elapsed().as_secs_f64();
        }

        let op_label = if layer == self.nl {
            "lm_head"
        } else {
            match op {
                0 => "qkv",
                1 => "o",
                2 => "gu",
                3 => "down",
                4 => "round_a",
                5 => "round_b",
                _ => "other",
            }
        };
        let wall_s = t_round_start.elapsed().as_secs_f64();
        let minc_val = if minc.is_finite() { minc } else { maxc };
        self.stats.breakdown.add_round(
            op_label,
            wall_s,
            maxc,
            minc_val,
            self.round_worker_sign_max_s,
            wait_wall_s,
            first_reply_wait_s,
            round_ser_up_s,
            self.round_ser_down_s,
            round_encode_decode_s,
            round_crypto_share_s,
            round_crypto_recon_s,
            round_crypto_hash_s,
            fv_s,
            self.round_verify_rcpt_s,
            round_verify_ckpt_s,
            0.0,
            round_bytes_up,
            self.round_bytes_down,
            true,
        );
        if self.in_decode_phase {
            self.stats.decode_breakdown.add_round(
                op_label,
                wall_s,
                maxc,
                minc_val,
                self.round_worker_sign_max_s,
                wait_wall_s,
                first_reply_wait_s,
                round_ser_up_s,
                self.round_ser_down_s,
                round_encode_decode_s,
                round_crypto_share_s,
                round_crypto_recon_s,
                round_crypto_hash_s,
                fv_s,
                self.round_verify_rcpt_s,
                round_verify_ckpt_s,
                0.0,
                round_bytes_up,
                self.round_bytes_down,
                true,
            );
        }
        Ok(Some(out))
    }

    /// Structural eligibility for dynamic 2-hop chaining (independent of live RTT EMA).
    pub fn can_chain_ring64_structural(&self, l1: usize, op1: usize, l2: usize, op2: usize) -> bool {
        if !self.ring32
            || self.n != 2
            || self.threshold.is_some()
            || self.slices != 1
            || self.mac
            || self.relay
            || matches!(
                std::env::var("LATENT0_SS_CHAIN").ok().as_deref(),
                Some("0" | "false" | "no" | "off")
            )
        {
            return false;
        }
        if l1 >= self.nl || l2 >= self.nl {
            return false;
        }
        if crate::shard::shard_of(&self.ranges, l1) != crate::shard::shard_of(&self.ranges, l2) {
            return false;
        }
        let Some(rf1) = self.row_fracs.get(l1).and_then(|v| v.get(op1)).and_then(|o| o.as_ref()) else {
            return false;
        };
        let Some(_rf2) = self.row_fracs.get(l2).and_then(|v| v.get(op2)).and_then(|o| o.as_ref()) else {
            return false;
        };
        if rf1.is_empty() {
            return false;
        }
        let (Some(&fmin), Some(&fmax)) = (rf1.iter().min(), rf1.iter().max()) else {
            return false;
        };
        (fmax - fmin) <= 10
    }

    /// True if `(l1, op1) -> (l2, op2)` should run as a single-RTT dynamic 2-hop chain (`RING64_CHAIN_CMD`)
    /// with zero extra weight RAM and exact `F_{2^61-1}` Freivalds checks on both hops.
    /// Auto-enabled when all active workers are WAN-remote (`min_rtt >= 15 ms`, where cutting
    /// sequential RTTs in half dominates compute), or explicitly via `LATENT0_SS_CHAIN=1`.
    pub fn can_chain_ring64(&self, l1: usize, op1: usize, l2: usize, op2: usize, n_tokens: usize) -> bool {
        if !self.can_chain_ring64_structural(l1, op1, l2, op2) {
            return false;
        }
        let env_mode = std::env::var("LATENT0_SS_CHAIN").ok();
        match env_mode.as_deref() {
            Some("1" | "true" | "yes" | "on") => true,
            _ => {
                // Auto: engage 2-hop WAN chaining ONLY on small decode batches (n <= 8) when EVERY
                // active party has pure network RTT >= 40ms (all-WAN topology, where saving 56 RTTs
                // = ~3.6s/tok crushes 64-bit compute; never during large prefill or local/1-near).
                if n_tokens > 8 || self.party_net_rtt_ema.iter().any(|&v| v <= 0.0) {
                    return false;
                }
                let min_net_rtt = self
                    .party_net_rtt_ema
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                min_net_rtt.is_finite() && min_net_rtt >= 0.040
            }
        }
    }

    /// Execute two consecutive linear ops across a residual + RMSNorm boundary (`O -> Gu` or
    /// `Down -> Qkv_{l+1}`) in **ONE** network round trip (`RING64_CHAIN_CMD`), verifying BOTH hops
    /// with exact lifted `F_{2^61-1}` Freivalds (`<= 2^{-61}` soundness).
    /// Returns `Ok(None)` if any outlier/tamper occurs so the caller falls back cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_chain_ring64(
        &mut self,
        l1: usize,
        op1: usize,
        l2: usize,
        op2: usize,
        rows1: usize,
        rows2: usize,
        x1: &[Vec<f64>],
        h: &[Vec<f64>],
    ) -> Result<Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)>> {
        self.check_cancelled()?;
        let n = x1.len();
        if !self.can_chain_ring64(l1, op1, l2, op2, n) {
            return Ok(None);
        }
        ensure!(n > 0 && h.len() == n, "chain batch mismatch");
        let c1 = x1[0].len();
        ensure!(h[0].len() == rows1, "chain h dim mismatch");

        let t_round_start = Instant::now();
        let t_enc = Instant::now();
        self.round_ser_down_s = 0.0;
        self.round_verify_rcpt_s = 0.0;
        self.round_worker_sign_max_s = 0.0;
        self.round_bytes_down = 0;

        let rf1 = self.row_fracs[l1][op1].as_ref().unwrap().clone();
        let rf2 = self.row_fracs[l2][op2].as_ref().unwrap().clone();
        let f_max = *rf1.iter().max().unwrap();
        let f_min = *rf1.iter().min().unwrap();
        let max_sh = f_max - f_min;
        let row_shifts: Vec<u8> = rf1.iter().map(|&f| (f_max - f) as u8).collect();
        let norm1 = self.norms.get(l1).and_then(|v| v.get(op1)).copied().unwrap_or(1e6);
        let norm2_w = self.norms.get(l2).and_then(|v| v.get(op2)).copied().unwrap_or(1e6);
        let norm2_vec = |s: &[f64]| s.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);

        let mut tok_f1: Vec<i32> = Vec::with_capacity(n);
        let mut x1_q: Vec<i64> = Vec::with_capacity(n * c1);
        let mut h_q: Vec<i64> = Vec::with_capacity(n * rows1);
        for t in 0..n {
            let max_x = x1[t].iter().fold(0.0f64, |a, &b| a.abs().max(b.abs())).max(1e-9);
            let mut f1 = (9.5 - max_x.log2()).floor() as i32;
            let h_n2 = norm2_vec(&h[t]);
            let x_n2 = norm2_vec(&x1[t]);
            // Bound |W2_q · (h_q + (W1_q · x1_q) << sh)| < 2^{56.5} (well inside F_{2^61-1} and i64).
            let z_est = (h_n2 * pow2_f64(f_max + f1)) + (norm1 * x_n2 * pow2_f64(f1 + max_sh));
            let y2_est = (norm2_w * z_est / ((rows1 as f64).sqrt() / 4.0).max(1.0)).max(1.0);
            if y2_est.log2() > 56.5 {
                f1 -= (y2_est.log2() - 56.5).ceil() as i32;
            }
            tok_f1.push(f1);
            let sc1 = pow2_f64(f1);
            let sch = pow2_f64(f_max + f1);
            for &v in &x1[t] {
                let q = (v * sc1).round_ties_even() as i64;
                if q.abs() >= (1i64 << 30) {
                    return Ok(None);
                }
                x1_q.push(q);
            }
            for &v in &h[t] {
                let q = (v * sch).round_ties_even() as i64;
                if q.abs() >= (1i64 << 42) {
                    return Ok(None);
                }
                h_q.push(q);
            }
        }
        let mut round_encode_decode_s = t_enc.elapsed().as_secs_f64();

        let t_share = Instant::now();
        let seed_slot = if self.party_rtt_ema[0] > 0.0
            && self.party_rtt_ema[1] > 0.0
            && self.party_rtt_ema[0] < self.party_rtt_ema[1]
        {
            1
        } else {
            0
        };
        let full_slot = 1 - seed_slot;
        let mut seed = [0u8; 32];
        self.rng.fill_bytes(&mut seed);
        let total_in = x1_q.len() + h_q.len();
        let s0 = expand_seed_u64(seed, total_in);
        let mut s1 = Vec::with_capacity(total_in);
        for (i, &v) in x1_q.iter().chain(h_q.iter()).enumerate() {
            s1.push((v as u64).wrapping_sub(s0[i]));
        }
        let round_crypto_share_s = t_share.elapsed().as_secs_f64();
        self.stats.client_share_s += round_encode_decode_s + round_crypto_share_s;

        let sh = crate::shard::shard_of(&self.ranges, l1);
        let mut exp: Option<RoundExp> = self.vctx.as_ref().map(|v| {
            let n1 = v.op_names.get(&(l1, op1)).cloned().unwrap_or_default();
            let n2 = v.op_names.get(&(l2, op2)).cloned().unwrap_or_default();
            let mut shards = v.op_shards.get(&(l1, op1)).cloned().unwrap_or_default();
            if let Some(s2) = v.op_shards.get(&(l2, op2)) {
                shards.extend(s2.iter().cloned());
            }
            shards.sort();
            shards.dedup();
            RoundExp {
                attempts: vec![0; 2],
                nonces: vec![String::new(); 2],
                in_dig: vec![String::new(); 2],
                shards: vec![shards],
                opname: vec![format!("{n1}+{n2}")],
            }
        });
        std::thread::sleep(self.latency);
        self.stats.simulated_latency_s += 2.0 * self.latency.as_secs_f64();

        let mut seqs: Vec<Option<u64>> = vec![None; 2];
        let mut round_bytes_up = 0u64;
        let mut round_ser_up_s = 0.0f64;
        let mut round_crypto_hash_s = 0.0f64;

        for slot in [seed_slot, full_slot] {
            let t_ser = Instant::now();
            let is_seed = slot == seed_slot;
            let est = 64 + row_shifts.len() + if is_seed { 40 } else { s1.len() * 8 };
            let mut m = Vec::with_capacity(est);
            w_u32(&mut m, RING64_CHAIN_CMD)?;
            w_u32(&mut m, l1 as u32)?;
            w_u32(&mut m, op1 as u32)?;
            w_u32(&mut m, l2 as u32)?;
            w_u32(&mut m, op2 as u32)?;
            w_u32(&mut m, n as u32)?;
            w_u32(&mut m, rows1 as u32)?;
            m.extend_from_slice(&row_shifts);
            if is_seed {
                m.push(1);
                w_u32(&mut m, c1 as u32)?;
                m.extend_from_slice(&seed);
            } else {
                m.push(0);
                w_u32(&mut m, c1 as u32)?;
                for &v in &s1 {
                    m.extend_from_slice(&v.to_le_bytes());
                }
            }
            let share_end = m.len();
            let in_dig = if exp.is_some() && self.vctx.is_some() {
                let th = Instant::now();
                let d = crate::registry::round_digest_str(&m[..share_end]);
                round_crypto_hash_s += th.elapsed().as_secs_f64();
                d
            } else {
                String::new()
            };
            match (exp.as_mut(), self.vctx.as_mut()) {
                (Some(e), Some(v)) => {
                    v.attempt += 1;
                    let mut nonce = [0u8; 16];
                    self.rng.fill_bytes(&mut nonce);
                    e.attempts[slot] = v.attempt;
                    e.nonces[slot] = crate::registry::hex(&nonce);
                    e.in_dig[slot] = in_dig;
                    m.push(1);
                    m.extend_from_slice(&v.attempt.to_le_bytes());
                    m.extend_from_slice(&nonce);
                }
                _ => m.push(0),
            }
            let kk = slot * self.cells() + sh;
            if let (Some(e), Some(v), Some(w)) = (exp.as_ref(), self.vctx.as_ref(), self.parties[kk].worker.as_ref()) {
                let seq_next = self.parties[kk].sent;
                if let Ok(mut g) = self.parties[kk].reader_verify.lock() {
                    *g = Some(ReaderVerifyTask {
                        seq: seq_next,
                        worker_key: w.key,
                        job_id: v.job_id.clone(),
                        attempt_id: e.attempts[slot].to_string(),
                        model_digest: v.man.m.model_digest.clone(),
                        plan_digest: v.man.m.body.execution_plan_digest.clone(),
                        shard_digests: e.shards[0].clone(),
                        input_digest: e.in_dig[slot].clone(),
                        operation: e.opname[0].clone(),
                        nonce: e.nonces[slot].clone(),
                    });
                }
            }
            let p = &mut self.parties[kk];
            let mlen = m.len() as u64;
            self.stats.bytes_up += mlen;
            round_bytes_up += mlen;
            p.link.send(Some(m));
            p.reqs += 1;
            seqs[slot] = Some(p.sent);
            self.pending.insert((p.uid, p.sent), (kk, Instant::now()));
            p.sent += 1;
            round_ser_up_s += t_ser.elapsed().as_secs_f64();
        }
        round_ser_up_s = (round_ser_up_s - round_crypto_hash_s).max(0.0);

        let t_sent = Instant::now();
        let lease = self.lease_timeout;
        let banned: Vec<usize> = self.stats.cheaters_identified.clone();
        let expected_rows = rows1 + rows2;
        let mut got: [Option<Vec<u64>>; 2] = [None, None];
        let mut got_n = 0usize;
        let mut maxc = 0.0f64;
        let mut minc = f64::INFINITY;
        let mut first_reply_wait_s = 0.0f64;
        let mut wait_wall_s = 0.0f64;
        while got_n < 2 {
            let el = t_sent.elapsed();
            if el >= lease {
                break;
            }
            match self.recv_round(&seqs, sh, &banned, lease - el, exp.as_ref(), expected_rows, n, None)? {
                Rx::Timeout => break,
                Rx::Ignored => {}
                Rx::Got(i, secs, mut outs) => {
                    maxc = maxc.max(secs);
                    minc = minc.min(secs);
                    let el_got = t_sent.elapsed();
                    if first_reply_wait_s == 0.0 {
                        first_reply_wait_s = el_got.as_secs_f64();
                    }
                    wait_wall_s = el_got.as_secs_f64();
                    if i < 2 && got[i].is_none() && outs.len() == 1 {
                        if let OutVec::Full(v) = outs.remove(0) {
                            if v.len() == n * expected_rows {
                                got[i] = Some(v);
                                got_n += 1;
                                continue;
                            }
                        }
                    }
                    self.stats.bad_frames += 1;
                }
            }
        }
        if got_n < 2 {
            self.stats.ring32_fallbacks += 1;
            return Ok(None);
        }

        let t_rec = Instant::now();
        let a0 = got[0].take().unwrap();
        let a1 = got[1].take().unwrap();
        let split_out = n * rows1;
        let mut y1_i64 = Vec::with_capacity(split_out);
        let mut y2_i64 = Vec::with_capacity(n * rows2);
        for i in 0..split_out {
            y1_i64.push(a0[i].wrapping_add(a1[i]) as i64);
        }
        for i in split_out..a0.len() {
            y2_i64.push(a0[i].wrapping_add(a1[i]) as i64);
        }
        let round_crypto_recon_s = t_rec.elapsed().as_secs_f64();

        // Exact lifted F_{2^61-1} Freivalds verification on BOTH hops (<= 2^{-61} soundness)!
        let mut fv_s = 0.0f64;
        let mut y2_fp_all = Vec::with_capacity(y2_i64.len());
        if let Some(ref fv) = self.freivalds {
            let tfv = Instant::now();
            let (r1, v1) = fv.get(&(l1, op1)).context("no Freivalds vectors for chain op1")?;
            let (r2, v2) = fv.get(&(l2, op2)).context("no Freivalds vectors for chain op2")?;
            let lift = |x: i64| -> u64 { latent0_field::reduce_i128(x as i128) };
            for t in 0..n {
                let x1_fp: Vec<u64> = x1_q[t * c1..(t + 1) * c1].iter().map(|&v| lift(v)).collect();
                let y1_fp: Vec<u64> = y1_i64[t * rows1..(t + 1) * rows1].iter().map(|&v| lift(v)).collect();
                if dot(r1, &y1_fp) != dot(v1, &x1_fp) {
                    self.stats.freivalds_check_s += tfv.elapsed().as_secs_f64();
                    self.stats.ring32_fallbacks += 1;
                    return Ok(None);
                }
                let mut z_fp = Vec::with_capacity(rows1);
                for r in 0..rows1 {
                    let idx = t * rows1 + r;
                    let z_val = h_q[idx].wrapping_add(y1_i64[idx].wrapping_shl(row_shifts[r] as u32));
                    z_fp.push(lift(z_val));
                }
                let y2_fp: Vec<u64> = y2_i64[t * rows2..(t + 1) * rows2].iter().map(|&v| lift(v)).collect();
                if dot(r2, &y2_fp) != dot(v2, &z_fp) {
                    self.stats.freivalds_check_s += tfv.elapsed().as_secs_f64();
                    self.stats.ring32_fallbacks += 1;
                    return Ok(None);
                }
                y2_fp_all.extend_from_slice(&y2_fp);
            }
            fv_s = tfv.elapsed().as_secs_f64();
            self.stats.freivalds_check_s += fv_s;
        }

        std::thread::sleep(self.latency);
        self.stats.party_compute_max_s += maxc;
        self.stats.rounds += 1;
        self.stats.ring32_rounds += 1;
        self.stats.chained_2hop_rounds += 1;

        let t_dec = Instant::now();
        let mut out1 = Vec::with_capacity(n);
        let mut out2 = Vec::with_capacity(n);
        for t in 0..n {
            let f1 = tok_f1[t];
            let s1_slice = &y1_i64[t * rows1..(t + 1) * rows1];
            out1.push((0..rows1).map(|r| s1_slice[r] as f64 * pow2_f64(-(f1 + rf1[r]))).collect());
            let s2_slice = &y2_i64[t * rows2..(t + 1) * rows2];
            out2.push((0..rows2).map(|r| s2_slice[r] as f64 * pow2_f64(-(f_max + f1 + rf2[r]))).collect());
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        round_encode_decode_s += dec_s;
        self.stats.client_share_s += dec_s;

        let mut round_verify_ckpt_s = 0.0f64;
        if let Some(v) = self.vctx.as_mut() {
            let t_ck = Instant::now();
            let rec = serde_json::json!({
                "seq": self.stats.rounds,
                "job_id": v.job_id,
                "operation": exp.as_ref().and_then(|e| e.opname.first()),
                "layer": l1,
                "op": op1,
                "model_digest": v.man.m.model_digest,
                "execution_plan_digest": v.man.m.body.execution_plan_digest,
                "status": "accepted",
                "verification": "ring64-chain: 2-hop Z_{2^64} + dual F_P Freivalds",
            });
            v.ckpt.accept_async(rec, y2_fp_all)?;
            v.stats.checkpoints = v.ckpt.accepted;
            v.stats.checkpoint_bytes = v.ckpt.bytes;
            round_verify_ckpt_s += t_ck.elapsed().as_secs_f64();
        }

        let op_label = if op1 == 1 { "chain_o_gu" } else { "chain_down_qkv" };
        let wall_s = t_round_start.elapsed().as_secs_f64();
        let minc_val = if minc.is_finite() { minc } else { maxc };
        self.stats.breakdown.add_round(
            op_label,
            wall_s,
            maxc,
            minc_val,
            self.round_worker_sign_max_s,
            wait_wall_s,
            first_reply_wait_s,
            round_ser_up_s,
            self.round_ser_down_s,
            round_encode_decode_s,
            round_crypto_share_s,
            round_crypto_recon_s,
            round_crypto_hash_s,
            fv_s,
            self.round_verify_rcpt_s,
            round_verify_ckpt_s,
            0.0,
            round_bytes_up,
            self.round_bytes_down,
            true,
        );
        if self.in_decode_phase {
            self.stats.decode_breakdown.add_round(
                op_label,
                wall_s,
                maxc,
                minc_val,
                self.round_worker_sign_max_s,
                wait_wall_s,
                first_reply_wait_s,
                round_ser_up_s,
                self.round_ser_down_s,
                round_encode_decode_s,
                round_crypto_share_s,
                round_crypto_recon_s,
                round_crypto_hash_s,
                fv_s,
                self.round_verify_rcpt_s,
                round_verify_ckpt_s,
                0.0,
                round_bytes_up,
                self.round_bytes_down,
                true,
            );
        }
        Ok(Some((out1, out2)))
    }

    fn apply_split_once_ex(
        &mut self,
        layer: usize,
        op: usize,
        rows: usize,
        xs: &[Vec<f64>],
        split: usize,
        sparse: Option<&SparseRound>,
    ) -> Result<Vec<Vec<f64>>> {
        self.check_cancelled()?;
        if self.ring32
            && sparse.is_none()
            && self.slices == 1
            && !self.mac
            && !self.relay
            && self.retry_vecs.is_none()
            && self.stats.cheaters_identified.is_empty()
        {
            if let Some(out) = self.apply_split_ring32(layer, op, rows, xs, split)? {
                return Ok(out);
            }
        }
        let cols = xs[0].len();
        let n = xs.len();
        let out_rows: usize = match sparse {
            Some(sr) => match &sr.selection {
                crate::worker::SparseSelection::Rows(ranges) => ranges.iter().map(|[a, b]| b - a).sum(),
                crate::worker::SparseSelection::Cols(_) => rows,
                crate::worker::SparseSelection::TokenRows(tr) => {
                    tr.first().map(|r| r.iter().map(|[a, b]| b - a).sum()).unwrap_or(0)
                }
                crate::worker::SparseSelection::TokenCols(_) => rows,
            },
            None => rows,
        };
        let t_round_start = Instant::now();
        let t = Instant::now();
        self.round_ser_down_s = 0.0;
        self.round_verify_rcpt_s = 0.0;
        self.round_worker_sign_max_s = 0.0;
        self.round_bytes_down = 0;
        let mut round_bytes_up = 0u64;
        let mut round_encode_decode_s = 0.0f64;
        let mut round_crypto_share_s = 0.0f64;
        let mut round_crypto_recon_s = 0.0f64;
        let mut round_crypto_hash_s = 0.0f64;
        let mut round_ser_up_s = 0.0f64;
        let mut round_sched_dispatch_s = 0.0f64;
        let mut round_verify_ckpt_s = 0.0f64;
        // fused maps add two products: leave one extra bit of headroom
        // Per-block fixed-point scales. Single ops: one scale. Fused ops [x1 | x2]:
        // x1 at f1, x2 at f2 chosen so both cross products land on the same scale T
        // (f1 + frac(P) = f2 + frac(W2) = T) and neither block can overflow.
        let fused16 = layer < self.nl && (op == 4 || op == 5) && self.deltas[layer][op].is_some();
        let mut fused_rows: Option<Vec<i32>> = None;
        let mut tok_fx: Option<Vec<i32>> = None;
        let mut tok_fused: Option<Vec<(i32, i32)>> = None;
        let (c1, enc_scales, out_s1, out_s2) = if fused16 {
            // per-row 16-bit fused round with per-token power-of-two scaling:
            // for every token t, f1_t = f2_t - delta so P·x1 and W·x2 land on the exact
            // same power-of-two scale per token while preventing BOS outlier pollution.
            let c1 = cols - self.hidden;
            let delta = self.deltas[layer][op].unwrap();
            let f12s: Vec<(i32, i32)> = xs
                .iter()
                .map(|v| {
                    let b1 = &v[..c1];
                    let b2 = &v[c1..];
                    let f2 = act_frac_slice_wb(b2, cols - c1, 15)
                        .min(act_frac_slice_wb(b1, c1, 15) + delta)
                        .min(act_cap_slice_bits(b2, self.fused_activation_bits))
                        .min(act_cap_slice_bits(b1, self.fused_activation_bits) + delta)
                        - 1;
                    (f2 - delta, f2)
                })
                .collect();
            let (f1, f2) = f12s[0];
            let (first, second) = if op == 4 {
                (self.row_fracs[layer][1].as_ref().unwrap(), self.row_fracs[layer][2].as_ref().unwrap())
            } else {
                (self.row_fracs[layer][3].as_ref().unwrap(), self.row_fracs[layer + 1][0].as_ref().unwrap())
            };
            fused_rows = Some(first.iter().map(|r| f1 + r).chain(second.iter().map(|r| f2 + r)).collect());
            tok_fused = Some(f12s);
            (c1, (f1, f2), 0, 0)
        } else if layer < self.nl && (op == 4 || op == 5) {
            // second block is always the residual stream h (hidden size)
            let c1 = cols - self.hidden;
            let (ffirst, fcross, fsecond) = fused_fracs(&self.wfrac, layer, op);
            let wb = wbits();
            let f12s: Vec<(i32, i32)> = xs
                .iter()
                .map(|v| {
                    let b1 = &v[..c1];
                    let b2 = &v[c1..];
                    let t = (act_frac_slice_wb(b1, c1, wb) + fcross)
                        .min(act_frac_slice_wb(b2, cols - c1, wb) + fsecond)
                        .min(act_cap_slice_bits(b1, self.fused_activation_bits) + fcross)
                        .min(act_cap_slice_bits(b2, self.fused_activation_bits) + fsecond)
                        - 1;
                    (t - fcross, t - fsecond)
                })
                .collect();
            let (f1, f2) = f12s[0];
            tok_fused = Some(f12s);
            (c1, (f1, f2), f1 + ffirst, f2 + fsecond)
        } else {
            let (l, o) = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
            let wb = self.wbs[l][o];
            // Per-token power-of-two activation scaling: prevents a single outlier token (e.g.
            // BOS during prefill) from robbing 5–7 bits of fixed-point precision from all other
            // tokens in the batch. Zero wire overhead; exact F_P linearity & Freivalds unchanged.
            let fxs: Vec<i32> = xs
                .iter()
                .map(|v| {
                    act_frac_slice_wb(v, cols, wb)
                        .min(act_cap_slice_bits(v, self.activation_bits))
                })
                .collect();
            let fx0 = fxs[0];
            let fw = self.wfrac[l][o];
            tok_fx = Some(fxs);
            (cols, (fx0, fx0), fx0 + fw, fx0 + fw)
        };
        let use_row_fracs = fused_rows.is_none() && (layer == self.nl || op < 4);
        let scale0 = pow2_f64(enc_scales.0);
        let scale1 = pow2_f64(enc_scales.1);
        let mut flat: Vec<u64> = Vec::with_capacity(n * cols);
        if let Some(ref fxs) = tok_fx {
            for (ti, v) in xs.iter().enumerate() {
                let sc = pow2_f64(fxs[ti]);
                for &x in v {
                    flat.push(encode_scaled(x, sc));
                }
            }
        } else if let Some(ref f12s) = tok_fused {
            for (ti, v) in xs.iter().enumerate() {
                let (f1, f2) = f12s[ti];
                let sc0 = pow2_f64(f1);
                let sc1 = pow2_f64(f2);
                for &x in &v[..c1] {
                    flat.push(encode_scaled(x, sc0));
                }
                for &x in &v[c1..] {
                    flat.push(encode_scaled(x, sc1));
                }
            }
        } else if c1 >= cols {
            for v in xs {
                for &x in v {
                    flat.push(encode_scaled(x, scale0));
                }
            }
        } else {
            for v in xs {
                for &x in &v[..c1] {
                    flat.push(encode_scaled(x, scale0));
                }
                for &x in &v[c1..] {
                    flat.push(encode_scaled(x, scale1));
                }
            }
        }
        round_encode_decode_s += t.elapsed().as_secs_f64();
        let t_plan = Instant::now();
        if self.stats.rounds == 0 {
            // test hook: the exact plaintext field encoding of the first round (positive control
            // for transcript-search tests; never enabled in normal operation)
            if let Some(path) = std::env::var_os("LATENT0_SS_DEBUG_FIRST_ROUND") {
                let b: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(path, b);
            }
        }
        let alpha = (self.rng.next_u64() >> 3) % P;
        let mac_vec: Option<Vec<u64>> = if self.mac {
            Some(flat.iter().map(|v| mul(*v, alpha)).collect())
        } else {
            None
        };
        let np = self.n;
        let sh = crate::shard::shard_of(&self.ranges, layer);
        let legacy = self.legacy_wire;
        let banned: Vec<usize> = self.stats.cheaters_identified.clone();
        let need = self.threshold.map(|t| t + 1).unwrap_or(np);
        ensure!(np - banned.len() >= need, "not enough honest parties left");
        let r_sl = self.slices;
        // precomputed seed replies: only dense, unsliced rounds of a healthy quorum (not a retry)
        if self.pre.cooldown > 0 && self.retry_vecs.is_none() && banned.is_empty() {
            // one more clean round toward resuming
            self.pre.cooldown -= 1;
        }
        let compact_on = !legacy && self.compact_replies && !self.mac && !self.relay;
        // On large multi-token prefills, wide draft passes, or the vocab-sized LM head
        // (`layer == self.nl`), prefer compact replies over full-width seed precomputation so
        // WAN relays never stream uncompressed 61-bit multi-MB outputs.
        let pre_eligible = self.pre.on
            && self.pre.cooldown == 0
            && layer < self.nl
            && sparse.is_none()
            && r_sl == 1
            && banned.is_empty()
            && self.retry_vecs.is_none()
            && mac_vec.is_none()
            && !legacy
            && (!compact_on || (n <= 12 && n * out_rows <= 262_144));
        let pre_key: RoundKey = (layer, op, n, cols);
        let pre_round: Option<PreReq> = if pre_eligible && !self.ring32 {
            match self.pre_take(pre_key) {
                Some(pr) if !pr.ring32 => Some(pr),
                Some(_) => {
                    self.pre_drop_queue();
                    None
                }
                None => None,
            }
        } else {
            None
        };
        // ---- reply plan. Compact: only an active set of `need` parties answers, each with
        // the low k / high c bits of λ_i·y_i, where k comes from a rigorous Cauchy–Schwarz
        // bound on |W x| (public row norms × the client's own ‖x‖). The Freivalds check
        // then verifies the reconstructed y exactly; any failure escalates to full replies.
        // For expert-sliced `down` (r_sl > 1 && !is_rows), each slice of each active party
        // returns `compact_encode(λ_i · y_{i,j}, k, c)` with `c = compact_high_bits(active.len() * r_sl)`,
        // so `Σ_{i,j} λ_i · y_{i,j} ≡ y (mod P)` reconstructs directly in one zero-copy pass
        // while keeping the spare party on `REPLY_HOLD`!
        let sliced_sparse_down = r_sl > 1 && sparse.is_some_and(|sr| !sr.selection.is_rows());
        let active: Vec<usize> = if let Some(pr) = pre_round.as_ref() {
            let mut a = pr.seed_slots.clone();
            a.push(pr.full_slot);
            a.sort();
            a
        } else if compact_on && self.threshold.is_some() {
            let mut c: Vec<usize> = (0..np).filter(|i| !banned.contains(i)).collect();
            let r0 = self.stats.rounds;
            // Every 32nd round rotates the spare role round-robin so every party is regularly
            // verified and its RTT EMA stays fresh; on all other rounds pick the lowest measured
            // RTT EMA (decaying stale strikes on clean replies) so regional stragglers stay on HOLD.
            if r0 % 32 == 0 || c.iter().any(|&i| self.party_rtt_ema.get(i).copied().unwrap_or(0.0) <= 0.0) {
                c.sort_by_key(|&i| (self.strikes[i], (i + r0) % np));
            } else {
                c.sort_by_key(|&i| {
                    let ema_us = (self.party_rtt_ema[i] * 1e6).round() as u64;
                    (ema_us, self.strikes[i], (i + r0) % np)
                });
            }
            c.truncate(need);
            c.sort();
            c
        } else {
            (0..np).collect()
        };
        let cbits = compact_high_bits(if sliced_sparse_down { active.len() * r_sl } else { active.len() });
        let compact: Option<u32> = if compact_on && pre_round.is_none() { self.round_bits(layer, op, &flat, n, cols, c1).filter(|k| k + cbits <= 60) } else { None };
        let sparse_plan: Option<SparseSlicePlan> = if r_sl > 1 {
            if let Some(sr) = sparse {
                let moe = self.moe.context("sparse MoE slicing requires MoE config")?;
                let gu_half = if let Some(v) = self.vctx.as_ref() {
                    let gname = format!("layers.{layer}.gu");
                    v.man
                        .tensor_ix
                        .get(&gname)
                        .map(|&ix| (v.man.m.body.tensors[ix].rows as usize) / 2)
                        .unwrap_or(rows / 2)
                } else {
                    rows / 2
                };
                Some(build_sparse_slice_plan(sr, layer, moe, r_sl, gu_half, n, out_rows, cols)?)
            } else {
                None
            }
        } else {
            None
        };
        round_sched_dispatch_s += t_plan.elapsed().as_secs_f64();
        let t_share_only = Instant::now();
        let lam: Vec<u64> = if self.threshold.is_some() { lagrange_at_zero(&active) } else { vec![1; active.len()] };
        // Smart Shamir seed placement: assign the `t` 32-byte PRF seeds to the `t` SLOWEST active
        // parties (highest measured RTT EMA) so inside the active `t+1` set ONLY ONE fastest party
        // receives a full vector while `t` parties receive 32-byte seeds.
        // 100% information-theoretically identical to fixed `0..t` seed slots!
        let smart_seed_slots: Vec<usize> = if let Some(t) = self.threshold {
            let pool_slots: Vec<usize> = if active.len() >= t + 1 && active.len() < np {
                active.clone()
            } else {
                (0..np).collect()
            };
            let have_ema = pool_slots.iter().all(|&i| self.party_rtt_ema.get(i).copied().unwrap_or(0.0) > 0.0);
            if have_ema && pool_slots.len() > t {
                let mut by_rtt = pool_slots;
                by_rtt.sort_by(|&a, &b| {
                    self.party_rtt_ema[b]
                        .partial_cmp(&self.party_rtt_ema[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.cmp(&a))
                });
                by_rtt.truncate(t);
                by_rtt.sort();
                by_rtt
            } else if pool_slots.len() > t {
                let mut s = pool_slots[..t].to_vec();
                s.sort();
                s
            } else {
                (0..t).collect()
            }
        } else {
            Vec::new()
        };
        let share_one_vec = |rng: &mut rand_chacha::ChaCha20Rng, v: &[u64]| -> Vec<WireShare> {
            if self.threshold.is_none() && self.seeded {
                let (seeds, last) = make_seeded_shares(rng, v, np);
                let mut w: Vec<WireShare> = seeds.into_iter().map(|s| WireShare::Seed(s, v.len())).collect();
                w.push(WireShare::Full(last));
                w
            } else if let (Some(t), true, false) = (self.threshold, self.seeded, legacy) {
                let default_slots = smart_seed_slots.len() == t && smart_seed_slots.iter().enumerate().all(|(idx, &s)| idx == s);
                if default_slots && t == 2 && np == 3 && v.len() >= 8192 {
                    use rayon::prelude::*;
                    let mut s1 = [0u8; 32];
                    let mut s2 = [0u8; 32];
                    rng.fill_bytes(&mut s1);
                    rng.fill_bytes(&mut s2);
                    let mut out3 = vec![0u64; v.len()];
                    out3.par_chunks_mut(4096).enumerate().for_each(|(ci, dst)| {
                        let off = ci * 4096;
                        latent0_field::fill_seeded_shamir_t2_n3_chunk(s1, s2, &v[off..off + dst.len()], off, dst);
                    });
                    vec![WireShare::Seed(s1, v.len()), WireShare::Seed(s2, v.len()), WireShare::Full(out3)]
                } else if default_slots && v.len() < 8192 {
                    let (seeds, full) = make_seeded_shamir(rng, v, np, t);
                    seeds.into_iter().map(|s| WireShare::Seed(s, v.len())).chain(full.into_iter().map(WireShare::Full)).collect()
                } else {
                    use rayon::prelude::*;
                    let seeds: Vec<[u8; 32]> = (0..t)
                        .map(|_| {
                            let mut s = [0u8; 32];
                            rng.fill_bytes(&mut s);
                            s
                        })
                        .collect();
                    let full_slots: Vec<usize> = (0..np).filter(|s| !smart_seed_slots.contains(s)).collect();
                    let full_vecs: Vec<Vec<u64>> = full_slots
                        .iter()
                        .map(|&fslot| {
                            let mut out = vec![0u64; v.len()];
                            if v.len() >= 4096 {
                                out.par_chunks_mut(4096).enumerate().for_each(|(ci, dst)| {
                                    let off = ci * 4096;
                                    latent0_field::fill_seeded_shamir_at_slot_chunk(
                                        &seeds,
                                        &smart_seed_slots,
                                        fslot,
                                        &v[off..off + dst.len()],
                                        off,
                                        dst,
                                    );
                                });
                            } else {
                                latent0_field::fill_seeded_shamir_at_slot_chunk(
                                    &seeds,
                                    &smart_seed_slots,
                                    fslot,
                                    v,
                                    0,
                                    &mut out,
                                );
                            }
                            out
                        })
                        .collect();
                    let mut out: Vec<Option<WireShare>> = vec![None; np];
                    for (&slot, sd) in smart_seed_slots.iter().zip(seeds) {
                        out[slot] = Some(WireShare::Seed(sd, v.len()));
                    }
                    for (slot, fv) in full_slots.into_iter().zip(full_vecs) {
                        out[slot] = Some(WireShare::Full(fv));
                    }
                    out.into_iter().map(Option::unwrap).collect()
                }
            } else {
                match self.threshold {
                    None => make_shares(rng, v, np),
                    Some(t) => make_shamir_shares(rng, v, np, t),
                }
                .into_iter()
                .map(WireShare::Full)
                .collect()
            }
        };
        let reuse = self.retry_vecs.take();
        let reuse_slice = self.retry_slice_vecs.take();
        let down_slice_vecs: Option<Vec<Vec<Vec<WireShare>>>> = if let Some(ref sp) = sparse_plan {
            if !sp.is_rows {
                if let Some(rv) = reuse_slice {
                    Some(rv)
                } else {
                    let mut per_slice = Vec::with_capacity(r_sl);
                    for j in 0..r_sl {
                        let mut flat_j = vec![0u64; sp.down_in_lens[j]];
                        for &(sl_off, full_off, len) in &sp.down_gather[j] {
                            flat_j[sl_off..sl_off + len].copy_from_slice(&flat[full_off..full_off + len]);
                        }
                        let mut pvecs = Vec::with_capacity(if mac_vec.is_some() { 2 } else { 1 });
                        pvecs.push(share_one_vec(&mut self.rng, &flat_j));
                        if let Some(ref mv) = mac_vec {
                            let mut mv_j = vec![0u64; sp.down_in_lens[j]];
                            for &(sl_off, full_off, len) in &sp.down_gather[j] {
                                mv_j[sl_off..sl_off + len].copy_from_slice(&mv[full_off..full_off + len]);
                            }
                            pvecs.push(share_one_vec(&mut self.rng, &mv_j));
                        }
                        per_slice.push(pvecs);
                    }
                    Some(per_slice)
                }
            } else {
                None
            }
        } else {
            None
        };
        let vecs: Vec<Vec<WireShare>> = if down_slice_vecs.is_some() {
            Vec::new()
        } else if let Some(v) = reuse {
            v
        } else if let Some(pr) = pre_round.as_ref() {
            // the `t` seed slots' shares were fixed when their requests were prefetched; every
            // remaining slot (`full_slot` + any `n - t - 1` hot spares) is evaluated on the unique
            // degree-`t` Shamir polynomial determined by `f(0) = flat` and the `t` seed points.
            let slots = &pr.seed_slots;
            let mut w: Vec<Option<WireShare>> = vec![None; np];
            for (&slot, sd) in slots.iter().zip(&pr.seeds) {
                w[slot] = Some(WireShare::Seed(*sd, flat.len()));
            }
            for fslot in 0..np {
                if w[fslot].is_some() {
                    continue;
                }
                let mut full = vec![0u64; flat.len()];
                {
                    use rayon::prelude::*;
                    full.par_chunks_mut(4096).enumerate().for_each(|(ci, dst)| {
                        let off = ci * 4096;
                        latent0_field::fill_seeded_shamir_at_slot_chunk(&pr.seeds, slots, fslot, &flat[off..off + dst.len()], off, dst);
                    });
                }
                w[fslot] = Some(WireShare::Full(full));
            }
            vec![w.into_iter().map(|x| x.expect("every slot has a share")).collect()]
        } else {
            let mut plain_refs: Vec<&[u64]> = Vec::with_capacity(2);
            plain_refs.push(&flat);
            if let Some(ref mv) = mac_vec {
                plain_refs.push(mv);
            }
            plain_refs
                .into_iter()
                .map(|v| share_one_vec(&mut self.rng, v))
                .collect()
        };
        let nv = down_slice_vecs
            .as_ref()
            .and_then(|s| s.first().map(Vec::len))
            .unwrap_or_else(|| vecs.len());
        round_crypto_share_s += t_share_only.elapsed().as_secs_f64();
        self.stats.client_share_s += t.elapsed().as_secs_f64();
        if self.dist_fv_active {
            if let Some(sr) = sparse {
                self.ensure_lazy_moe_fv_distributed(layer, sr)?;
            }
        }
        let t_disp = Instant::now();
        let lease = self.lease_timeout;
        self.slice_buf.clear();
        self.round_op = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
        let mut exp: Option<RoundExp> = self.vctx.as_ref().map(|v| {
            let key = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
            let base = v.op_names.get(&key).cloned().unwrap_or_default();
            let (shards, opname) = if let Some(ref sp) = sparse_plan {
                let tname = crate::registry::op_tensors(&v.man.m.body.execution_plan, key.0, key.1)
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                (0..r_sl)
                    .map(|j| {
                        let sh = crate::worker::shards_for_sparse(&v.man, &tname, &sp.selections[j]);
                        let op_n = format!("{}#slice{j}/{r_sl}", crate::worker::sparse_op_name(&base, Some(&sp.selections[j])));
                        (sh, op_n)
                    })
                    .unzip()
            } else if let Some(sr) = sparse {
                let tname = crate::registry::op_tensors(&v.man.m.body.execution_plan, key.0, key.1)
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                let sh = crate::worker::shards_for_sparse(&v.man, &tname, &sr.selection);
                (vec![sh], vec![crate::worker::sparse_op_name(&base, Some(&sr.selection))])
            } else if r_sl > 1 {
                (0..r_sl)
                    .map(|j| {
                        let mut sh = crate::registry::slices::op_slice_shards(&v.man, &v.man.m.body.execution_plan, key.0, key.1, j, r_sl);
                        sh.sort();
                        (sh, crate::registry::slices::slice_op_name(&base, j, r_sl))
                    })
                    .unzip()
            } else {
                (vec![v.op_shards.get(&key).cloned().unwrap_or_default()], vec![base])
            };
            RoundExp {
                attempts: vec![0; np * r_sl],
                nonces: vec![String::new(); np * r_sl],
                in_dig: vec![String::new(); np * r_sl],
                shards,
                opname,
            }
        });
        std::thread::sleep(self.latency);
        self.stats.simulated_latency_s += 2.0 * self.latency.as_secs_f64();
        // expected reply sequence number per cell slot (party · slices + j)
        let mut seqs: Vec<Option<u64>> = vec![None; np * r_sl];
        let mask_seeds: Vec<[u8; 32]> = if self.relay {
            (0..np - 1)
                .map(|_| {
                    let mut sd = [0u8; 32];
                    self.rng.fill_bytes(&mut sd);
                    sd
                })
                .collect()
        } else {
            Vec::new()
        };
        round_sched_dispatch_s += t_disp.elapsed().as_secs_f64();
        let raw_nvec = (nv as u32) | if sparse.is_some() { SPARSE_NVEC_FLAG } else { 0 };
        // Pre-encode optional sparse descriptor once for all `np` parties (unsliced case).
        let sparse_bytes: Vec<u8> = if sparse_plan.is_none() {
            if let Some(sr) = sparse {
                encode_sparse_selection(&sr.selection)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        // Dispatch tiny 32-byte Seed parties (remote WAN workers!) FIRST so they hit the wire
        // within microseconds while Full-vector parties (nearby LAN/regional) serialize right after.
        let sample_vecs = down_slice_vecs
            .as_ref()
            .and_then(|s| s.first())
            .unwrap_or(&vecs);
        let mut party_order: Vec<usize> = Vec::with_capacity(np);
        for i in 0..np {
            if !sample_vecs.first().is_some_and(|v| matches!(v[i], WireShare::Full(_))) {
                party_order.push(i);
            }
        }
        for i in 0..np {
            if sample_vecs.first().is_some_and(|v| matches!(v[i], WireShare::Full(_))) {
                party_order.push(i);
            }
        }
        // Lazy spare dispatch for `t+1 < n` (e.g. t=2, n=4): on the happy path, only the `t+1`
        // active parties receive shares and compute the GEMM (cutting WAN upload by 2x and worker
        // CPU by 25%). Any non-active spare is dispatched on demand only on escalation / timeout /
        // cheater recovery, preserving full threshold security and per-party Freivalds attribution.
        let lazy_spare = (compact.is_some() || pre_round.is_some())
            && self.threshold.is_some()
            && active.len() < np
            && !self.relay
            && !legacy
            && r_sl == 1
            && sparse_plan.is_none();
        let mut spare_deferred = vec![false; np];
        for i in party_order {
            if let Some(c) = pre_round.as_ref().and_then(|pr| pr.cells.iter().find(|c| c.slot == i)) {
                // prefetched: the request (and maybe its reply) is already on the way
                let cs = i * r_sl;
                if let Some(e) = exp.as_mut() {
                    e.attempts[cs] = c.attempt;
                    e.nonces[cs] = c.nonce.clone();
                    e.in_dig[cs] = c.in_dig.clone();
                }
                seqs[cs] = Some(c.seq);
                self.pre.outstanding.remove(&(c.uid, c.seq));
                self.pre.no_ema.insert((c.uid, c.seq));
                continue;
            }
            let pos = active.iter().position(|&a| a == i);
            if lazy_spare && pos.is_none() {
                spare_deferred[i] = true;
                continue;
            }
            let t_ser = Instant::now();
            let per_slice_payload = sparse_plan.is_some();
            let build_msg = |pvecs: &[Vec<WireShare>], sb: &[u8]| -> Result<(Vec<u8>, usize)> {
                let est_cap: usize = 64
                    + sb.len()
                    + pvecs
                        .iter()
                        .map(|v| match &v[i] {
                            WireShare::Full(x) if legacy => 5 + x.len() * 8,
                            WireShare::Full(x) => 5 + (x.len() * 61).div_ceil(8),
                            WireShare::Seed(_, _) => 37,
                        })
                        .sum::<usize>();
                let mut m = Vec::with_capacity(est_cap);
                w_u32(&mut m, layer as u32)?;
                w_u32(&mut m, op as u32)?;
                w_u32(&mut m, n as u32)?;
                w_u32(&mut m, raw_nvec)?;
                for v in pvecs {
                    match &v[i] {
                        WireShare::Full(x) if legacy => {
                            m.push(0);
                            w_vec(&mut m, x)?;
                        }
                        WireShare::Full(x) => {
                            m.push(2);
                            w_vec61(&mut m, x)?;
                        }
                        WireShare::Seed(sd, len) => {
                            m.push(1);
                            m.extend_from_slice(sd);
                            w_u32(&mut m, *len as u32)?;
                        }
                    }
                }
                if !sb.is_empty() {
                    m.extend_from_slice(sb);
                }
                let share_end = m.len();
                if self.relay {
                    if i + 1 < np {
                        m.push(1);
                        m.extend_from_slice(&mask_seeds[i]);
                    } else {
                        m.push(0);
                    }
                }
                match (compact, pos) {
                    (Some(k), Some(pi)) => {
                        m.push(REPLY_COMPACT);
                        m.extend_from_slice(&lam[pi].to_le_bytes());
                        m.push(k as u8);
                        m.push(cbits as u8);
                    }
                    (Some(_), None) => m.push(REPLY_HOLD),
                    (None, None) if pre_round.is_some() => m.push(REPLY_HOLD),
                    (None, _) => m.push(if legacy { REPLY_FULL64 } else { REPLY_FULL61 }),
                }
                Ok((m, share_end))
            };

            let (mut base_m, shared_in_dig) = if !per_slice_payload {
                let (m, share_end) = build_msg(&vecs, &sparse_bytes)?;
                let dig = if exp.is_some() && self.vctx.is_some() {
                    let th = Instant::now();
                    let d = crate::registry::round_digest_str(&m[..share_end]);
                    round_crypto_hash_s += th.elapsed().as_secs_f64();
                    Some(d)
                } else {
                    None
                };
                (Some(m), dig)
            } else {
                (None, None)
            };

            for j in 0..r_sl {
                let (mut m, in_dig) = if let Some(ref sp) = sparse_plan {
                    let pvecs = down_slice_vecs
                        .as_ref()
                        .map(|ds| ds[j].as_slice())
                        .unwrap_or(vecs.as_slice());
                    let (m, share_end) = build_msg(pvecs, &sp.sparse_bytes[j])?;
                    let dig = if exp.is_some() && self.vctx.is_some() {
                        let th = Instant::now();
                        let d = crate::registry::round_digest_str(&m[..share_end]);
                        round_crypto_hash_s += th.elapsed().as_secs_f64();
                        d
                    } else {
                        String::new()
                    };
                    (m, dig)
                } else {
                    let m = if j + 1 == r_sl {
                        base_m.take().unwrap()
                    } else {
                        base_m.as_ref().unwrap().clone()
                    };
                    (m, shared_in_dig.clone().unwrap_or_default())
                };
                let cs = i * r_sl + j;
                match (exp.as_mut(), self.vctx.as_mut()) {
                    (Some(e), Some(v)) => {
                        // fresh attempt id + unpredictable nonce: receipts cannot be replayed across rounds
                        v.attempt += 1;
                        let mut nonce = [0u8; 16];
                        self.rng.fill_bytes(&mut nonce);
                        e.attempts[cs] = v.attempt;
                        e.nonces[cs] = crate::registry::hex(&nonce);
                        e.in_dig[cs] = in_dig;
                        m.push(1);
                        m.extend_from_slice(&v.attempt.to_le_bytes());
                        m.extend_from_slice(&nonce);
                    }
                    _ => m.push(0),
                }
                let kk = i * self.cells() + sh * r_sl + j;
                let expect_reply = !(pos.is_none() && (compact.is_some() || pre_round.is_some()));
                if expect_reply {
                    if let (Some(e), Some(v), Some(w)) = (exp.as_ref(), self.vctx.as_ref(), self.parties[kk].worker.as_ref()) {
                        let seq_next = self.parties[kk].sent;
                        if let Ok(mut g) = self.parties[kk].reader_verify.lock() {
                            *g = Some(ReaderVerifyTask {
                                seq: seq_next,
                                worker_key: w.key,
                                job_id: v.job_id.clone(),
                                attempt_id: e.attempts[cs].to_string(),
                                model_digest: v.man.m.model_digest.clone(),
                                plan_digest: v.man.m.body.execution_plan_digest.clone(),
                                shard_digests: e.shards[j].clone(),
                                input_digest: e.in_dig[cs].clone(),
                                operation: e.opname[j].clone(),
                                nonce: e.nonces[cs].clone(),
                            });
                        }
                    }
                }
                let p = &mut self.parties[kk];
                let mlen = m.len() as u64;
                self.stats.bytes_up += mlen;
                round_bytes_up += mlen;
                p.link.send(Some(m)); // a dead party simply never answers
                p.reqs += 1;
                if expect_reply {
                    seqs[cs] = Some(p.sent);
                    self.pending.insert((p.uid, p.sent), (kk, Instant::now()));
                    p.sent += 1;
                }
            }
            round_ser_up_s += t_ser.elapsed().as_secs_f64();
        }
        round_ser_up_s = (round_ser_up_s - round_crypto_hash_s).max(0.0);
        if pre_eligible {
            if pre_round.is_some() {
                self.stats.precomputed_rounds += 1;
            }
            self.pre_top_up(pre_key)?;
        }
        if self.vctx.is_some() {
            if let Some(ds) = down_slice_vecs {
                self.last_slice_vecs = Some(ds);
                self.last_vecs = None;
            } else {
                self.last_vecs = Some(vecs);
                self.last_slice_vecs = None;
            }
        }
        let mut t_sent = Instant::now();
        let fc_time = std::cell::Cell::new(0f64);
        // Lazy MoE verifier Freivalds: immediately after sending the round to workers, stream &
        // compute per-expert `v_gu`/`v_down` for any newly routed cold experts IN PARALLEL with
        // worker execution (zero bytes persisted to client disk, exact unconditional <= 1/P soundness).
        if !self.dist_fv_active {
            if let (Some(fv), Some(sr), Some(vctx), Some(moe)) =
                (self.freivalds.as_mut(), sparse, self.vctx.as_ref(), self.moe)
            {
                let t_lazy = Instant::now();
                ensure_lazy_moe_fv(fv, vctx, moe, layer, sr)?;
                let lazy_dur = t_lazy.elapsed();
                fc_time.set(fc_time.get() + lazy_dur.as_secs_f64());
                for (_, t0) in self.pending.values_mut() {
                    *t0 += lazy_dur;
                }
                t_sent = Instant::now();
            }
        }
        enum SparseFv {
            Shared(Vec<u64>, Vec<u64>),
            PerTokenRows(Vec<Vec<u64>>, Vec<Vec<u64>>),
            PerTokenCols(Vec<u64>, Vec<Vec<u64>>),
        }
        // Pre-resolve sparse Freivalds vectors once per round (exact soundness <= 1/P per token):
        let sparse_fv: Option<SparseFv> = match (&self.freivalds, sparse) {
            (Some(fv), Some(sr)) => {
                let t0 = Instant::now();
                let assemble_down_ranges = |v_full: &[u64], ranges: &[[usize; 2]]| -> Result<Vec<u64>> {
                    let mut v_eff = Vec::with_capacity(cols);
                    if !v_full.is_empty() {
                        for &[a, b] in ranges {
                            v_eff.extend_from_slice(&v_full[a..b]);
                        }
                        return Ok(v_eff);
                    }
                    let m = self.moe.context("missing MoE config for lazy down Freivalds")?;
                    let ei = m.expert_inter;
                    let routed_end = m.experts * ei;
                    for &[a, b] in ranges {
                        let mut cur = a;
                        while cur < b {
                            if cur < routed_end {
                                let e = cur / ei;
                                let e_start = e * ei;
                                let seg_end = b.min(e_start + ei);
                                let (_, ve) = fv
                                    .get(&(layer, FV_DOWN_EXPERT_OP_BASE + e))
                                    .with_context(|| format!("missing lazy down Freivalds vector for layer {layer} expert {e}"))?;
                                v_eff.extend_from_slice(&ve[(cur - e_start)..(seg_end - e_start)]);
                                cur = seg_end;
                            } else {
                                let (_, vs) = fv
                                    .get(&(layer, FV_DOWN_EXPERT_OP_BASE + m.experts))
                                    .with_context(|| format!("missing lazy shared-expert down Freivalds vector for layer {layer}"))?;
                                v_eff.extend_from_slice(&vs[(cur - routed_end)..(b - routed_end)]);
                                cur = b;
                            }
                        }
                    }
                    Ok(v_eff)
                };
                let sum_experts_v = |experts: &[usize]| -> Result<Vec<u64>> {
                    let mut v_eff = vec![0u64; cols];
                    for &e in experts {
                        let (_, ve) = fv
                            .get(&(layer, FV_EXPERT_OP_BASE + e))
                            .with_context(|| format!("missing per-expert Freivalds vector for layer {layer} expert {e}"))?;
                        ensure!(ve.len() == cols, "per-expert Freivalds vector width mismatch");
                        for (dst, &val) in v_eff.iter_mut().zip(ve) {
                            *dst = add(*dst, val);
                        }
                    }
                    if sr.has_shared {
                        let shared_idx = self.moe.context("missing MoE config for shared expert Freivalds")?.experts;
                        let (_, vs) = fv
                            .get(&(layer, FV_EXPERT_OP_BASE + shared_idx))
                            .with_context(|| format!("missing shared-expert Freivalds vector for layer {layer}"))?;
                        ensure!(vs.len() == cols, "shared-expert Freivalds vector width mismatch");
                        for (dst, &val) in v_eff.iter_mut().zip(vs) {
                            *dst = add(*dst, val);
                        }
                    }
                    Ok(v_eff)
                };
                let resolved = match &sr.selection {
                    crate::worker::SparseSelection::Rows(ranges) => {
                        let (r_full, _) = fv.get(&(layer, op)).context("no Freivalds vectors for sparse Gu op")?;
                        let mut r_eff = Vec::with_capacity(out_rows);
                        for &[a, b] in ranges {
                            r_eff.extend_from_slice(&r_full[a..b]);
                        }
                        SparseFv::Shared(r_eff, sum_experts_v(&sr.active_experts)?)
                    }
                    crate::worker::SparseSelection::Cols(ranges) => {
                        let (r_full, v_full) = fv.get(&(layer, op)).context("no Freivalds vectors for sparse Down op")?;
                        SparseFv::Shared(r_full.clone(), assemble_down_ranges(v_full, ranges)?)
                    }
                    crate::worker::SparseSelection::TokenRows(tok_ranges) => {
                        let (r_full, _) = fv.get(&(layer, op)).context("no Freivalds vectors for sparse Gu op")?;
                        ensure!(sr.per_token_experts.len() == n, "per_token_experts count mismatch");
                        let mut r_toks = Vec::with_capacity(n);
                        let mut v_toks = Vec::with_capacity(n);
                        for t in 0..n {
                            let mut rt = Vec::with_capacity(out_rows);
                            for &[a, b] in &tok_ranges[t] {
                                rt.extend_from_slice(&r_full[a..b]);
                            }
                            r_toks.push(rt);
                            v_toks.push(sum_experts_v(&sr.per_token_experts[t])?);
                        }
                        SparseFv::PerTokenRows(r_toks, v_toks)
                    }
                    crate::worker::SparseSelection::TokenCols(tok_ranges) => {
                        let (r_full, v_full) = fv.get(&(layer, op)).context("no Freivalds vectors for sparse Down op")?;
                        let mut v_toks = Vec::with_capacity(n);
                        for t in 0..n {
                            v_toks.push(assemble_down_ranges(v_full, &tok_ranges[t])?);
                        }
                        SparseFv::PerTokenCols(r_full.clone(), v_toks)
                    }
                };
                fc_time.set(fc_time.get() + t0.elapsed().as_secs_f64());
                Some(resolved)
            }
            _ => None,
        };
        let fcheck = |fv: &Option<std::collections::HashMap<(usize, usize), (Vec<u64>, Vec<u64>)>>, acc: &[Vec<u64>]| -> Result<bool> {
            let Some(fv) = fv else { return Ok(true) };
            let t0 = Instant::now();
            let ok = match &sparse_fv {
                Some(SparseFv::Shared(rs, vs)) => {
                    (0..n).all(|t| dot(rs, &acc[0][t * out_rows..(t + 1) * out_rows]) == dot(vs, &flat[t * cols..(t + 1) * cols]))
                }
                Some(SparseFv::PerTokenRows(rt, vt)) => {
                    (0..n).all(|t| dot(&rt[t], &acc[0][t * out_rows..(t + 1) * out_rows]) == dot(&vt[t], &flat[t * cols..(t + 1) * cols]))
                }
                Some(SparseFv::PerTokenCols(rf, vt)) => {
                    (0..n).all(|t| dot(rf, &acc[0][t * out_rows..(t + 1) * out_rows]) == dot(&vt[t], &flat[t * cols..(t + 1) * cols]))
                }
                None => {
                    let (rf, vf) = fv.get(&(layer, op)).context("no Freivalds vectors for op")?;
                    (0..n).all(|t| dot(rf, &acc[0][t * out_rows..(t + 1) * out_rows]) == dot(vf, &flat[t * cols..(t + 1) * cols]))
                }
            };
            fc_time.set(fc_time.get() + t0.elapsed().as_secs_f64());
            Ok(ok)
        };
        let mut maxc: f64 = 0.0;
        let mut minc: f64 = f64::INFINITY;
        let mut first_reply_wait_s: f64 = 0.0;
        let mut wait_wall_s: f64 = 0.0;
        let receipt_inline = true;
        let mut acc_ok: Option<Vec<Vec<u64>>> = None;
        let mut compact_fv_failed = false;
        let mut contributors: Vec<usize> = active.clone();
        if let Some(k) = compact {
            // hedged wait: once the first active reply is in, wait at most 4x as long (>= hedge floor)
            let hedge_min = self.hedge_deadline;
            enum CompactGot {
                Unpacked(Vec<u64>),
                Packed { buf: Vec<u8>, off: usize, nbytes: usize },
            }
            let expect_streams_per_party = if sliced_sparse_down { r_sl } else { 1 };
            let mut cg_parties: Vec<usize> = Vec::with_capacity(active.len());
            let mut cg: Vec<CompactGot> = Vec::with_capacity(active.len() * expect_streams_per_party);
            let mut first: Option<Duration> = None;
            // hedging needs a spare: when every live party is in the active set (n = t+1, the
            // hosted default), escalating only re-asks the same straggler one round trip later
            let has_spare = np - banned.len() > active.len();
            while cg_parties.len() < active.len() {
                let el = t_sent.elapsed();
                let timeout = match first {
                    None => lease,
                    Some(_) if !has_spare => {
                        if el >= lease {
                            break;
                        }
                        lease - el
                    }
                    Some(f) => {
                        let dl = (f * 4).max(hedge_min);
                        if el >= dl {
                            break;
                        }
                        dl - el
                    }
                };
                match self.recv_round(&seqs, sh, &banned, timeout, exp.as_ref(), out_rows, n, sparse_plan.as_ref())? {
                    Rx::Timeout => break,
                    Rx::Ignored => {}
                    Rx::Got(i, secs, outs) => {
                        maxc = maxc.max(secs);
                        minc = minc.min(secs);
                        let el_got = t_sent.elapsed();
                        if first.is_none() {
                            first = Some(el_got);
                            first_reply_wait_s = el_got.as_secs_f64();
                        }
                        wait_wall_s = el_got.as_secs_f64();
                        let valid = !cg_parties.contains(&i)
                            && outs.len() == expect_streams_per_party
                            && outs.iter().all(|o| match o {
                                OutVec::CompactPacked { k: kk, c, len, .. } => {
                                    *kk == k && *c == cbits && *len == n * out_rows
                                }
                                OutVec::Compact { k: kk, c, vals } => {
                                    *kk == k && *c == cbits && vals.len() == n * out_rows
                                }
                                OutVec::Full(_) | OutVec::Ring32(_) => false,
                            });
                        if valid {
                            cg_parties.push(i);
                            for o in outs {
                                match o {
                                    OutVec::CompactPacked { buf, off, nbytes, .. } => {
                                        cg.push(CompactGot::Packed { buf, off, nbytes });
                                    }
                                    OutVec::Compact { vals, .. } => {
                                        cg.push(CompactGot::Unpacked(vals));
                                    }
                                    OutVec::Full(_) | OutVec::Ring32(_) => unreachable!(),
                                }
                            }
                        } else {
                            self.stats.bad_frames += 1;
                        }
                    }
                }
            }
            if cg_parties.len() == active.len() {
                let t_rec = Instant::now();
                let all_packed = cg.iter().all(|g| matches!(g, CompactGot::Packed { .. }));
                let decoded = if all_packed {
                    let slices: Vec<&[u8]> = cg
                        .iter()
                        .map(|g| match g {
                            CompactGot::Packed { buf, off, nbytes } => &buf[*off..*off + *nbytes],
                            CompactGot::Unpacked(_) => unreachable!(),
                        })
                        .collect();
                    let total_len = n * out_rows;
                    if total_len >= 16384 {
                        // 4096 is a multiple of 8, so every 4096-element chunk starts on an exact
                        // whole-byte offset `512 * (k + c)` in every party's packed stream.
                        use rayon::prelude::*;
                        let w = (k + cbits) as usize;
                        let chunk_bytes = 512 * w;
                        let mut out = vec![0u64; total_len];
                        out.par_chunks_mut(4096)
                            .enumerate()
                            .try_for_each(|(ci, dst)| {
                                let boff = ci * chunk_bytes;
                                let bn = (dst.len() * w).div_ceil(8);
                                let subs: Vec<&[u8]> = slices.iter().map(|s| &s[boff..boff + bn]).collect();
                                compact_decode_packed_into(&subs, k, cbits, dst)
                            })?;
                        out
                    } else {
                        compact_decode_packed(&slices, k, cbits, total_len)?
                    }
                } else {
                    let replies: Vec<Vec<u64>> = cg
                        .into_iter()
                        .map(|g| match g {
                            CompactGot::Unpacked(v) => Ok(v),
                            CompactGot::Packed { buf, off, nbytes } => {
                                unpack_fixed(&buf[off..off + nbytes], k + cbits, n * out_rows)
                            }
                        })
                        .collect::<Result<_>>()?;
                    compact_decode(&replies, k, cbits)?
                };
                let a = vec![decoded];
                round_crypto_recon_s += t_rec.elapsed().as_secs_f64();
                if fcheck(&self.freivalds, &a)? {
                    acc_ok = Some(a);
                    self.stats.compact_rounds += 1;
                    self.stats.compact_bits_sum += (k + cbits) as u64;
                } else {
                    self.stats.mac_failures += 1;
                    compact_fv_failed = true;
                }
            } else {
                for &i in &active {
                    if !cg_parties.contains(&i) {
                        self.strikes[i] += 1;
                    }
                }
            }
            if acc_ok.is_none() {
                // escalate: every live party sends its full result (one extra round trip);
                // any spare deferred on the happy path is dispatched its full share now.
                self.stats.escalations += 1;
                // partial compact slices of this round are superseded by the full replies
                self.slice_buf.clear();
                for i in 0..np {
                    for j in 0..r_sl {
                        let cs = i * r_sl + j;
                        if banned.contains(&i) {
                            seqs[cs] = None;
                            continue;
                        }
                        let kk = i * self.cells() + sh * r_sl + j;
                        if spare_deferred[i] && j == 0 {
                            spare_deferred[i] = false;
                            let mut m = Vec::with_capacity(64 + sparse_bytes.len());
                            w_u32(&mut m, layer as u32)?;
                            w_u32(&mut m, op as u32)?;
                            w_u32(&mut m, n as u32)?;
                            w_u32(&mut m, raw_nvec)?;
                            if let Some(ref lv) = self.last_vecs {
                                for v in lv {
                                    match &v[i] {
                                        WireShare::Full(x) => {
                                            m.push(2);
                                            w_vec61(&mut m, x)?;
                                        }
                                        WireShare::Seed(sd, len) => {
                                            m.push(1);
                                            m.extend_from_slice(sd);
                                            w_u32(&mut m, *len as u32)?;
                                        }
                                    }
                                }
                            }
                            if !sparse_bytes.is_empty() {
                                m.extend_from_slice(&sparse_bytes);
                            }
                            let share_end = m.len();
                            m.push(REPLY_FULL61);
                            match (exp.as_mut(), self.vctx.as_mut()) {
                                (Some(e), Some(v)) => {
                                    let dig = crate::registry::round_digest_str(&m[..share_end]);
                                    v.attempt += 1;
                                    let mut nonce = [0u8; 16];
                                    self.rng.fill_bytes(&mut nonce);
                                    e.attempts[cs] = v.attempt;
                                    e.nonces[cs] = crate::registry::hex(&nonce);
                                    e.in_dig[cs] = dig;
                                    m.push(1);
                                    m.extend_from_slice(&v.attempt.to_le_bytes());
                                    m.extend_from_slice(&nonce);
                                }
                                _ => m.push(0),
                            }
                            let p = &mut self.parties[kk];
                            self.stats.bytes_up += m.len() as u64;
                            p.link.send(Some(m));
                            p.reqs += 1;
                            seqs[cs] = Some(p.sent);
                            self.pending.insert((p.uid, p.sent), (kk, Instant::now()));
                            p.sent += 1;
                            continue;
                        }
                        let p = &mut self.parties[kk];
                        let mut m = Vec::new();
                        w_u32(&mut m, FETCH_CMD)?;
                        m.extend_from_slice(&(p.reqs - 1).to_le_bytes());
                        self.stats.bytes_up += m.len() as u64;
                        p.link.send(Some(m));
                        if let Some(old_seq) = seqs[cs] {
                            self.pending.remove(&(p.uid, old_seq));
                        }
                        seqs[cs] = Some(p.sent);
                        self.pending.insert((p.uid, p.sent), (kk, Instant::now()));
                        p.sent += 1;
                    }
                }
                std::thread::sleep(self.latency);
                self.stats.simulated_latency_s += 2.0 * self.latency.as_secs_f64();
            }
        }
        let acc_ok_was_compact = acc_ok.is_some();
        let mut acc = match acc_ok {
            Some(a) => a,
            None => {
                // ---- full replies: additive needs all n; Shamir any t+1 (first to arrive)
                let mut got: Vec<(usize, Vec<Vec<u64>>)> = Vec::new();
                let relay = self.relay;
                let take = |s: &mut Self, seqs: &[Option<u64>], exp: Option<&RoundExp>, got: &mut Vec<(usize, Vec<Vec<u64>>)>, maxc: &mut f64, timeout: Duration| -> Result<bool> {
                    match s.recv_round(seqs, sh, &banned, timeout, exp, out_rows, n, sparse_plan.as_ref())? {
                        Rx::Timeout => Ok(false),
                        Rx::Ignored => Ok(true),
                        Rx::Got(i, secs, outs) => {
                            let outs: Vec<Vec<u64>> = outs.into_iter().filter_map(|o| if let OutVec::Full(v) = o { Some(v) } else { None }).collect();
                            let relay_ack = relay && outs.is_empty() && i + 1 < np;
                            if !(relay_ack || (outs.len() == nv && outs.iter().all(|y| y.len() == n * out_rows))) || got.iter().any(|g| g.0 == i) {
                                s.stats.bad_frames += 1;
                                return Ok(true);
                            }
                            *maxc = maxc.max(secs);
                            got.push((i, outs));
                            Ok(true)
                        }
                    }
                };
                let dispatch_held_spares = |s: &mut Self, seqs: &mut [Option<u64>], exp: &mut Option<RoundExp>, spare_deferred: &mut [bool]| -> Result<bool> {
                    let mut sent_any = false;
                    for i in 0..np {
                        if banned.contains(&i) || s.stats.cheaters_identified.contains(&i) {
                            continue;
                        }
                        let cs = i * r_sl;
                        if seqs[cs].is_some() {
                            continue;
                        }
                        let kk = i * s.cells() + sh * r_sl;
                        if spare_deferred[i] {
                            spare_deferred[i] = false;
                            let mut m = Vec::with_capacity(64 + sparse_bytes.len());
                            w_u32(&mut m, layer as u32)?;
                            w_u32(&mut m, op as u32)?;
                            w_u32(&mut m, n as u32)?;
                            w_u32(&mut m, raw_nvec)?;
                            if let Some(ref lv) = s.last_vecs {
                                for v in lv {
                                    match &v[i] {
                                        WireShare::Full(x) => {
                                            m.push(2);
                                            w_vec61(&mut m, x)?;
                                        }
                                        WireShare::Seed(sd, len) => {
                                            m.push(1);
                                            m.extend_from_slice(sd);
                                            w_u32(&mut m, *len as u32)?;
                                        }
                                    }
                                }
                            }
                            if !sparse_bytes.is_empty() {
                                m.extend_from_slice(&sparse_bytes);
                            }
                            let share_end = m.len();
                            m.push(REPLY_FULL61);
                            match (exp.as_mut(), s.vctx.as_mut()) {
                                (Some(e), Some(v)) => {
                                    let dig = crate::registry::round_digest_str(&m[..share_end]);
                                    v.attempt += 1;
                                    let mut nonce = [0u8; 16];
                                    s.rng.fill_bytes(&mut nonce);
                                    e.attempts[cs] = v.attempt;
                                    e.nonces[cs] = crate::registry::hex(&nonce);
                                    e.in_dig[cs] = dig;
                                    m.push(1);
                                    m.extend_from_slice(&v.attempt.to_le_bytes());
                                    m.extend_from_slice(&nonce);
                                }
                                _ => m.push(0),
                            }
                            let p = &mut s.parties[kk];
                            s.stats.bytes_up += m.len() as u64;
                            p.link.send(Some(m));
                            p.reqs += 1;
                            seqs[cs] = Some(p.sent);
                            s.pending.insert((p.uid, p.sent), (kk, Instant::now()));
                            p.sent += 1;
                            sent_any = true;
                        } else if pre_round.is_some() {
                            let p = &mut s.parties[kk];
                            let mut m = Vec::new();
                            w_u32(&mut m, FETCH_CMD)?;
                            m.extend_from_slice(&(p.reqs - 1).to_le_bytes());
                            s.stats.bytes_up += m.len() as u64;
                            p.link.send(Some(m));
                            seqs[cs] = Some(p.sent);
                            s.pending.insert((p.uid, p.sent), (kk, Instant::now()));
                            p.sent += 1;
                            sent_any = true;
                        }
                    }
                    Ok(sent_any)
                };
                while got.len() < need {
                    if !take(self, &seqs, exp.as_ref(), &mut got, &mut maxc, lease)? {
                        if dispatch_held_spares(self, &mut seqs, &mut exp, &mut spare_deferred)? {
                            // A prefetched seed party missed its lease: flush remaining speculative
                            // prefetch rounds so stale replies do not bufferbloat the next round.
                            if pre_round.is_some() {
                                self.pre_drop_queue();
                            }
                            continue;
                        }
                        for i in 0..np {
                            if seqs[i * r_sl].is_some() && !got.iter().any(|g| g.0 == i) {
                                self.strikes[i] += 1; // missed the lease: this attempt is abandoned
                            }
                        }
                        bail!("not enough parties answered within the lease (need {need})");
                    }
                }
                // When compact Freivalds failed, one of the `active` parties sent a corrupted share.
                // Collect remaining live `active` parties' full replies (bounded by a short grace
                // deadline) so per-party Freivalds deterministically identifies, bans, and replaces
                // the cheater instead of letting it escape whenever an honest spare replies faster.
                if compact_fv_failed && self.vctx.is_some() && !self.relay {
                    let attr_deadline = Instant::now() + lease.min(Duration::from_secs(2));
                    while active
                        .iter()
                        .any(|&i| seqs[i * r_sl].is_some() && !got.iter().any(|g| g.0 == i))
                    {
                        let rem = attr_deadline.saturating_duration_since(Instant::now());
                        if rem.is_zero() || !take(self, &seqs, exp.as_ref(), &mut got, &mut maxc, rem)? {
                            break;
                        }
                    }
                }
                let reconstruct = |th: Option<usize>, subset: &[(usize, Vec<Vec<u64>>)]| -> Vec<Vec<u64>> {
                    let idx: Vec<usize> = subset.iter().map(|g| g.0).collect();
                    let coef: Vec<u64> = match th {
                        None => vec![1; idx.len()],
                        Some(_) => lagrange_at_zero(&idx),
                    };
                    let mut acc = vec![vec![0u64; n * out_rows]; nv];
                    for ((_, outs), c) in subset.iter().zip(&coef) {
                        for (a, y) in acc.iter_mut().zip(outs) {
                            for (x, v) in a.iter_mut().zip(y) {
                                *x = add(*x, mul(*c, *v));
                            }
                        }
                    }
                    acc
                };
                if self.vctx.is_some() && !self.relay {
                    // verified mode: check EVERY reply on its own — rᵀ y_i = vᵀ s_i, the client
                    // knows each party's share s_i — so a wrong reply is pinned to its sender
                    // (additive and Shamir alike) and never enters the reconstruction.
                    let dense_rv = if sparse_fv.is_none() {
                        Some(self.freivalds.as_ref().context("verified mode needs Freivalds")?.get(&(layer, op)).context("no Freivalds vectors")?.clone())
                    } else {
                        None
                    };
                    let share_of = |w: &WireShare| -> Vec<u64> {
                        match w {
                            WireShare::Full(x) => x.clone(),
                            WireShare::Seed(sd, len) => expand_seed(*sd, *len),
                        }
                    };
                    let v0_opt = self.last_vecs.as_ref().map(|v| v[0].clone());
                    let sv0_opt = self.last_slice_vecs.as_ref().map(|sv| {
                        sv.iter().map(|s| s[0].clone()).collect::<Vec<_>>()
                    });
                    let party_share_of = |i: usize| -> Vec<u64> {
                        if let Some(ref v0) = v0_opt {
                            share_of(&v0[i])
                        } else if let (Some(sv0), Some(sp)) = (&sv0_opt, &sparse_plan) {
                            let mut full = vec![0u64; n * cols];
                            for j in 0..r_sl {
                                let sj_vec = share_of(&sv0[j][i]);
                                for &(sl_off, full_off, len) in &sp.down_gather[j] {
                                    full[full_off..full_off + len].copy_from_slice(&sj_vec[sl_off..sl_off + len]);
                                }
                            }
                            full
                        } else {
                            Vec::new()
                        }
                    };
                    let pcheck = |i: usize, y: &[u64]| -> bool {
                        let si = party_share_of(i);
                        match &sparse_fv {
                            Some(SparseFv::Shared(r, v)) => {
                                (0..n).all(|t| dot(r, &y[t * out_rows..(t + 1) * out_rows]) == dot(v, &si[t * cols..(t + 1) * cols]))
                            }
                            Some(SparseFv::PerTokenRows(rt, vt)) => {
                                (0..n).all(|t| dot(&rt[t], &y[t * out_rows..(t + 1) * out_rows]) == dot(&vt[t], &si[t * cols..(t + 1) * cols]))
                            }
                            Some(SparseFv::PerTokenCols(rf, vt)) => {
                                (0..n).all(|t| dot(rf, &y[t * out_rows..(t + 1) * out_rows]) == dot(&vt[t], &si[t * cols..(t + 1) * cols]))
                            }
                            None => {
                                let (r, v) = dense_rv.as_ref().unwrap();
                                (0..n).all(|t| dot(r, &y[t * out_rows..(t + 1) * out_rows]) == dot(v, &si[t * cols..(t + 1) * cols]))
                            }
                        }
                    };
                    let mut good: Vec<(usize, Vec<Vec<u64>>)> = Vec::new();
                    let mut checked = 0usize;
                    let mut failed: Vec<(usize, Vec<u64>, Vec<u64>)> = Vec::new();
                    loop {
                        for g in got.drain(..) {
                            checked += 1;
                            if pcheck(g.0, &g.1[0]) {
                                good.push(g);
                            } else {
                                self.stats.mac_failures += 1;
                                if r_sl > 1 {
                                    failed.push((g.0, g.1[0].clone(), party_share_of(g.0)));
                                }
                                if !self.stats.cheaters_identified.contains(&g.0) {
                                    self.stats.cheaters_identified.push(g.0);
                                }
                            }
                        }
                        if good.len() >= need {
                            break;
                        }
                        let _ = dispatch_held_spares(self, &mut seqs, &mut exp, &mut spare_deferred)?;
                        let live = np - self.stats.cheaters_identified.len();
                        if good.len() + got.len() >= live || !take(self, &seqs, exp.as_ref(), &mut got, &mut maxc, lease)? {
                            break;
                        }
                    }
                    self.vctx.as_mut().unwrap().stats.per_party_checks += checked;
                    // MB slicing: a party's reply is several untrusted cells; pin the failure on
                    // the cell(s) whose own rows fail their per-slice check (v_S = W_Sᵀ r_S)
                    if let Some((ref r, _)) = dense_rv {
                        for (i, y, si) in failed {
                            self.attribute_slices(layer, op, i, sh, r, &y, &si, n, out_rows, cols);
                        }
                    }
                    if good.len() < need {
                        for i in 0..np {
                            if seqs[i * r_sl].is_some() && !good.iter().any(|g| g.0 == i) && !self.stats.cheaters_identified.contains(&i) {
                                self.strikes[i] += 1;
                            }
                        }
                        bail!("only {} verified answers at layer {layer} op {op} (need {need})", good.len());
                    }
                    good.truncate(need);
                    contributors = good.iter().map(|g| g.0).collect();
                    let a = reconstruct(self.threshold, &good);
                    ensure!(fcheck(&self.freivalds, &a)?, "reconstruction of verified shares failed its check");
                    if compact_fv_failed
                        && self.compact_tight
                        && self.stats.cheaters_identified.len() == banned.len()
                    {
                        // All full shares were honest -> tight compact bound overflowed once;
                        // permanently fall back to worst-case Cauchy-Schwarz for this session.
                        self.compact_tight = false;
                        self.stats.mac_failures = self.stats.mac_failures.saturating_sub(1);
                    }
                    a
                } else {
                let mut acc = if self.relay {
                    // the last party returns Σ y_i + Σ masks: remove the masks
                    let (_, fin) = got.iter().find(|g| !g.1.is_empty()).context("relay produced no final vector")?;
                    let mut a = fin.clone();
                    let total: usize = a.iter().map(|o| o.len()).sum();
                    for sd in &mask_seeds {
                        let m = expand_seed(*sd, total);
                        let mut k = 0;
                        for o in a.iter_mut() {
                            for x in o.iter_mut() {
                                *x = sub(*x, m[k]);
                                k += 1;
                            }
                        }
                    }
                    a
                } else {
                    reconstruct(self.threshold, &got)
                };
                if !fcheck(&self.freivalds, &acc)? {
                    self.stats.mac_failures += 1;
                    let Some(t) = self.threshold else {
                        bail!("Freivalds check failed at layer {layer} op {op}: a party returned a tampered share");
                    };
                    // Shamir: gather every remaining answer, then search for a consistent (t+1)-subset
                    while got.len() < np - banned.len() {
                        if !take(self, &seqs, exp.as_ref(), &mut got, &mut maxc, Duration::from_secs(30))? {
                            break;
                        }
                    }
                    let m = got.len();
                    let mut found: Option<Vec<usize>> = None;
                    // enumerate (t+1)-subsets of the answers (n is small)
                    let mut comb: Vec<usize> = (0..=t).collect();
                    'outer: loop {
                        if comb.iter().all(|&c| c < m) {
                            let sub: Vec<(usize, Vec<Vec<u64>>)> = comb.iter().map(|&c| got[c].clone()).collect();
                            let a2 = reconstruct(self.threshold, &sub);
                            if fcheck(&self.freivalds, &a2)? {
                                found = Some(comb.clone());
                                acc = a2;
                                break 'outer;
                            }
                        }
                        // next combination
                        let mut i = t as isize;
                        while i >= 0 && comb[i as usize] == m - (t + 1) + i as usize {
                            i -= 1;
                        }
                        if i < 0 {
                            break;
                        }
                        comb[i as usize] += 1;
                        for j in (i as usize + 1)..=t {
                            comb[j] = comb[j - 1] + 1;
                        }
                    }
                    let Some(good) = found else {
                        bail!("Freivalds check failed at layer {layer} op {op} and no consistent subset of {m} answers exists");
                    };
                    // identify cheaters: swapping party x into a passing subset breaks it
                    for (k, (pi, outs)) in got.iter().enumerate() {
                        if good.contains(&k) {
                            continue;
                        }
                        let mut sub: Vec<(usize, Vec<Vec<u64>>)> = good[..t].iter().map(|&c| got[c].clone()).collect();
                        sub.push((*pi, outs.clone()));
                        if !fcheck(&self.freivalds, &reconstruct(self.threshold, &sub))? && !self.stats.cheaters_identified.contains(pi) {
                            self.stats.cheaters_identified.push(*pi);
                        }
                    }
                    self.stats.rounds_recovered += 1;
                }
                contributors = got.iter().map(|g| g.0).collect();
                acc
                }
            }
        };
        let _ = &mut acc;
        self.stats.freivalds_check_s += fc_time.get();
        std::thread::sleep(self.latency);
        self.stats.party_compute_max_s += maxc;
        self.stats.rounds += 1;
        let t = Instant::now();
        if self.mac {
            let ok = acc[0].iter().zip(&acc[1]).all(|(y, ya)| mul(*y, alpha) == *ya);
            if !ok {
                self.stats.mac_failures += 1;
                bail!("MAC check failed at layer {layer} op {op}: a party returned a tampered share");
            }
        }
        let t_dec_f64 = Instant::now();
        let (s1, s2) = (pow2_f64(-out_s1), pow2_f64(-out_s2));
        let tok_enc = |t: usize| -> i32 {
            tok_fx.as_ref().map(|v| v[t]).unwrap_or(enc_scales.0)
        };
        let row_frac_ref: Option<&[i32]> = if use_row_fracs {
            let (l, o) = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
            self.row_fracs[l][o].as_deref()
        } else {
            None
        };
        let out: Vec<Vec<f64>> = if let Some(rf) = row_frac_ref {
            match sparse.map(|sr| &sr.selection) {
                Some(crate::worker::SparseSelection::Rows(ranges)) => {
                    let mut eff_rf = Vec::with_capacity(out_rows);
                    for &[a, b] in ranges {
                        eff_rf.extend_from_slice(&rf[a..b]);
                    }
                    (0..n)
                        .map(|t| {
                            let enc_t = tok_enc(t);
                            let slice = &acc[0][t * out_rows..(t + 1) * out_rows];
                            let mut v = Vec::with_capacity(out_rows);
                            for r in 0..out_rows {
                                v.push(to_signed(slice[r]) as f64 * pow2_f64(-(enc_t + eff_rf[r])));
                            }
                            v
                        })
                        .collect()
                }
                Some(crate::worker::SparseSelection::TokenRows(tok_ranges)) => {
                    let decode_tok = |t: usize| -> Vec<f64> {
                        let enc_t = tok_enc(t);
                        let slice = &acc[0][t * out_rows..(t + 1) * out_rows];
                        let mut v = Vec::with_capacity(out_rows);
                        let mut idx = 0usize;
                        for &[a, b] in &tok_ranges[t] {
                            for &rfi in &rf[a..b] {
                                v.push(to_signed(slice[idx]) as f64 * pow2_f64(-(enc_t + rfi)));
                                idx += 1;
                            }
                        }
                        v
                    };
                    if n > 1 && out_rows >= 8192 {
                        use rayon::prelude::*;
                        (0..n).into_par_iter().map(decode_tok).collect()
                    } else {
                        (0..n).map(decode_tok).collect()
                    }
                }
                _ => {
                    let decode_tok = |t: usize| -> Vec<f64> {
                        let enc_t = tok_enc(t);
                        let slice = &acc[0][t * out_rows..(t + 1) * out_rows];
                        let mut v = Vec::with_capacity(out_rows);
                        for r in 0..out_rows {
                            v.push(to_signed(slice[r]) as f64 * pow2_f64(-(enc_t + rf[r])));
                        }
                        v
                    };
                    if n > 1 && out_rows >= 8192 {
                        use rayon::prelude::*;
                        (0..n).into_par_iter().map(decode_tok).collect()
                    } else {
                        (0..n).map(decode_tok).collect()
                    }
                }
            }
        } else if let Some(ref fr) = fused_rows {
            let f2_0 = enc_scales.1;
            (0..n)
                .map(|t| {
                    let shift = tok_fused.as_ref().map(|v| v[t].1 - f2_0).unwrap_or(0);
                    let slice = &acc[0][t * out_rows..(t + 1) * out_rows];
                    let mut v = Vec::with_capacity(out_rows);
                    for r in 0..out_rows {
                        v.push(to_signed(slice[r]) as f64 * pow2_f64(-(fr[r] + shift)));
                    }
                    v
                })
                .collect()
        } else if let Some(ref fxs) = tok_fx {
            let (l, o) = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
            let fw = self.wfrac[l][o];
            (0..n)
                .map(|t| {
                    let sc = pow2_f64(-(fxs[t] + fw));
                    let slice = &acc[0][t * out_rows..(t + 1) * out_rows];
                    slice.iter().map(|&x| to_signed(x) as f64 * sc).collect()
                })
                .collect()
        } else {
            let f2_0 = enc_scales.1;
            (0..n)
                .map(|t| {
                    let shift = tok_fused.as_ref().map(|v| v[t].1 - f2_0).unwrap_or(0);
                    let (s1_t, s2_t) = if shift == 0 {
                        (s1, s2)
                    } else {
                        (pow2_f64(-(out_s1 + shift)), pow2_f64(-(out_s2 + shift)))
                    };
                    let slice = &acc[0][t * out_rows..(t + 1) * out_rows];
                    let mut v = Vec::with_capacity(out_rows);
                    for r in 0..out_rows {
                        let sc = if r < split { s1_t } else { s2_t };
                        v.push(to_signed(slice[r]) as f64 * sc);
                    }
                    v
                })
                .collect()
        };
        round_encode_decode_s += t_dec_f64.elapsed().as_secs_f64();
        if let Some(v) = self.vctx.as_mut() {
            let t_ck = Instant::now();
            // only a verified result becomes a checkpoint; move `acc[0]` (zero clone) onto the
            // sequential background HMAC-chain thread and flush strictly at `lm_head` (end of pass).
            let key = if layer == self.nl { (self.nl, 0) } else { (layer, op) };
            let cells = self.ranges.len() * r_sl;
            let parties = &self.parties;
            let workers: Vec<String> = contributors
                .iter()
                .flat_map(|&i| (0..r_sl).map(move |j| i * cells + sh * r_sl + j))
                .map(|k| parties[k].worker.as_ref().map(|w| w.hello.worker_id.clone()).unwrap_or_default())
                .collect();
            let rec = serde_json::json!({
                "seq": self.stats.rounds,
                "job_id": v.job_id,
                "operation": exp.as_ref().and_then(|e| e.opname.first()).or_else(|| v.op_names.get(&key)),
                "layer": layer, "op": op,
                "model_digest": v.man.m.model_digest,
                "execution_plan_digest": v.man.m.body.execution_plan_digest,
                "weight_shard_digests": exp.as_ref().and_then(|e| e.shards.first()).or_else(|| v.op_shards.get(&key)),
                "workers": workers,
                "attempts": exp.as_ref().map(|e| contributors.iter().flat_map(|&i| (0..r_sl).map(move |j| e.attempts[i * r_sl + j])).collect::<Vec<_>>()),
                "sparse_moe": sparse.is_some(),
                "active_experts": sparse.map(|s| &s.active_experts),
                "status": "accepted",
                "verification": if acc_ok_was_compact { "freivalds: r^T y = (r^T W) x over F_p on the reconstruction" } else { "freivalds per party (r^T y_i = (r^T W) s_i) + on the reconstruction" },
            });
            v.ckpt.accept_async(rec, acc.swap_remove(0))?;
            if layer == self.nl {
                v.ckpt.flush_pending()?;
            }
            v.stats.checkpoints = v.ckpt.accepted;
            v.stats.failed_attempts = v.stats.failed_attempts.max(v.ckpt.failed);
            v.stats.checkpoint_bytes = v.ckpt.bytes;
            round_verify_ckpt_s += t_ck.elapsed().as_secs_f64();
        }
        self.stats.client_share_s += t.elapsed().as_secs_f64();
        let op_label = if layer == self.nl {
            "lm_head"
        } else {
            match op {
                0 => "qkv",
                1 => "o",
                2 => "gu",
                3 => "down",
                4 => "round_a",
                5 => "round_b",
                _ => "other",
            }
        };
        let wall_s = t_round_start.elapsed().as_secs_f64();
        let minc_val = if minc.is_finite() { minc } else { maxc };
        if wait_wall_s == 0.0 {
            wait_wall_s = (wall_s - round_encode_decode_s - round_crypto_share_s - round_ser_up_s - round_sched_dispatch_s - round_verify_ckpt_s - fc_time.get()).max(0.0);
            first_reply_wait_s = wait_wall_s;
        }
        self.stats.breakdown.add_round(
            op_label,
            wall_s,
            maxc,
            minc_val,
            self.round_worker_sign_max_s,
            wait_wall_s,
            first_reply_wait_s,
            round_ser_up_s,
            self.round_ser_down_s,
            round_encode_decode_s,
            round_crypto_share_s,
            round_crypto_recon_s,
            round_crypto_hash_s,
            fc_time.get(),
            self.round_verify_rcpt_s,
            round_verify_ckpt_s,
            round_sched_dispatch_s,
            round_bytes_up,
            self.round_bytes_down,
            receipt_inline,
        );
        if self.in_decode_phase {
            self.stats.decode_breakdown.add_round(
                op_label,
                wall_s,
                maxc,
                minc_val,
                self.round_worker_sign_max_s,
                wait_wall_s,
                first_reply_wait_s,
                round_ser_up_s,
                self.round_ser_down_s,
                round_encode_decode_s,
                round_crypto_share_s,
                round_crypto_recon_s,
                round_crypto_hash_s,
                fc_time.get(),
                self.round_verify_rcpt_s,
                round_verify_ckpt_s,
                round_sched_dispatch_s,
                round_bytes_up,
                self.round_bytes_down,
                receipt_inline,
            );
        }
        Ok(out)
    }

    /// MB slicing: party `i`'s reply failed its check. Every cell j of the party answers
    /// for rows S_j only, so check each slice on its own: r_Sᵀ y_S = (Wᵀ r_S)·s_i, r_S = r
    /// masked to S_j. The cells that fail are pinned (replaced alone); the others keep their
    /// slot. Without the verifier's resident kernel every cell of the party is suspect.
    #[allow(clippy::too_many_arguments)]
    fn attribute_slices(&mut self, layer: usize, op: usize, i: usize, sh: usize, r: &[u64], y: &[u64], si: &[u64], n: usize, rows: usize, cols: usize) {
        let moe = self.moe;
        let kernel = self.vctx.as_ref().and_then(|v| cached_kernel(v, moe).ok());
        let mats = kernel.as_ref().and_then(|k| k.mats.as_ref());
        let mut pinned = Vec::new();
        for j in 0..self.slices {
            let (a, b) = self.slice_range(rows, j);
            let ok = match mats {
                Some(m) => {
                    let mut rs = vec![0u64; rows];
                    rs[a..b].copy_from_slice(&r[a..b]);
                    let vs = fv_given_r(m, self.nl, layer, op, &rs);
                    (0..n).all(|t| dot(&rs, &y[t * rows..(t + 1) * rows]) == dot(&vs, &si[t * cols..(t + 1) * cols]))
                }
                None => false,
            };
            if !ok {
                pinned.push(self.cell_k(i, sh, j));
            }
        }
        if pinned.is_empty() {
            // the slices pass on their own but not together: cannot happen for an honest sum
            // of slices; treat the whole party as suspect
            pinned = (0..self.slices).map(|j| self.cell_k(i, sh, j)).collect();
        }
        for k in pinned {
            if !self.bad_cells.contains(&k) {
                self.bad_cells.push(k);
            }
        }
        if let Some(v) = self.vctx.as_mut() {
            v.stats.slice_attributions += 1;
        }
    }

    /// Whether the plain per-layer maps (ops 0..3 of every layer) can run: always in an
    /// unfused session; in a fused verified session only if the signed plan lists them.
    pub fn plain_ops_available(&self) -> bool {
        if !self.fused {
            return true;
        }
        // sliced cells of a fused session hold only the fused rounds' rows
        if self.slices > 1 {
            return false;
        }
        let nl = self.nl;
        match &self.vctx {
            Some(v) => (0..nl).all(|l| (0..4).all(|op| v.op_names.contains_key(&(l, op)))),
            None => false,
        }
    }

    /// Whether RMSNorm gains are folded into linear weights (`true` for i16/i32, `false` for `q4_g32`).
    pub fn norms_folded(&self) -> bool {
        match &self.vctx {
            Some(v) => v.man.m.body.kernel.norms_folded,
            None => !crate::registry::q4_enabled(),
        }
    }

    /// (job id, model digest, execution plan digest) of a verified session.
    pub fn verified_identity(&self) -> Option<(String, String, String)> {
        self.vctx.as_ref().map(|v| (v.job_id.clone(), v.stats.model_digest.clone(), v.man.m.body.execution_plan_digest.clone()))
    }

    /// Mark the transition from prefill to autoregressive decode so `decode_breakdown` records
    /// strictly post-prefill decode tokens.
    pub fn mark_decode_start(&mut self) {
        self.in_decode_phase = true;
        self.stats.decode_breakdown = CriticalPathBreakdown::default();
        self.decode_noise_start_ns = crate::channel::noise_timings_ns();
    }

    pub fn shutdown(mut self) -> Result<SsStats> {
        let now_noise = crate::channel::noise_timings_ns();
        self.stats.breakdown.noise_encrypt_s = now_noise.0.saturating_sub(self.noise_start_ns.0) as f64 * 1e-9;
        self.stats.breakdown.noise_decrypt_s = now_noise.1.saturating_sub(self.noise_start_ns.1) as f64 * 1e-9;
        if self.in_decode_phase {
            self.stats.decode_breakdown.noise_encrypt_s = now_noise.0.saturating_sub(self.decode_noise_start_ns.0) as f64 * 1e-9;
            self.stats.decode_breakdown.noise_decrypt_s = now_noise.1.saturating_sub(self.decode_noise_start_ns.1) as f64 * 1e-9;
        }
        if let Some(mut v) = self.vctx.take() {
            v.ckpt.flush_pending()?;
            v.stats.checkpoints = v.ckpt.accepted;
            v.stats.checkpoint_bytes = v.ckpt.bytes;
            v.ckpt.sync()?;
            self.stats.verified = Some(v.stats);
        }
        for p in self.parties.iter() {
            p.link.send(None);
        }
        let t0 = Instant::now();
        let mut all = std::mem::take(&mut self.parties);
        all.extend(std::mem::take(&mut self.retired));
        for mut p in all {
            loop {
                if p.link.is_closed()? {
                    break;
                }
                if t0.elapsed() > Duration::from_secs(5) {
                    let _ = p.link.close(); // stragglers still working through a backlog
                    let _ = p.link.wait_closed();
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        Ok(std::mem::take(&mut self.stats))
    }
}
