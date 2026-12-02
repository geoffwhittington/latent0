//! Real 2-Party Function Secret Sharing:
//! 1. **BGI16 Distributed Point Function (`DpfKey`)**: `f_alpha(x) = 1` iff `x == alpha`, else `0` in `Z_{2^64}`.
//!    Used for worker-side private embedding lookup (`~330 B` key, `0` token ID leakage to workers!).
//! 2. **BGI19 Distributed Comparison Function (`DcfKey`)**: `f_alpha(x) = 1` iff `x < alpha`, else `0` in `Z_{2^64}`.
//!    Used for 1-round exact 2PC signed comparison (`x >= t`) in RMSNorm, Softmax, and SiLU!
//!
//! Backed by RFC 8439 ChaCha20 (`rand_chacha::ChaCha20Rng`) as the length-doubling PRG.

use anyhow::{Result, ensure};
use rand::RngCore;
use rayon::prelude::*;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Fast inline RFC 8439 ChaCha20 block (64 pseudorandom bytes from 16-byte seed + 16-byte domain tag).
/// ~5x faster than constructing `ChaCha20Rng::from_seed` per tree node with zero heap/struct overhead.
#[inline(always)]
fn chacha20_block_16(seed: &[u8; 16], domain: &[u8; 16]) -> [u8; 64] {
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
        u32::from_le_bytes([domain[0], domain[1], domain[2], domain[3]]),
        u32::from_le_bytes([domain[4], domain[5], domain[6], domain[7]]),
        u32::from_le_bytes([domain[8], domain[9], domain[10], domain[11]]),
        u32::from_le_bytes([domain[12], domain[13], domain[14], domain[15]]),
        0, 0, 0, 0,
    ];
    let mut x = init;
    for _ in 0..10 {
        qr(&mut x, 0, 4, 8, 12);
        qr(&mut x, 1, 5, 9, 13);
        qr(&mut x, 2, 6, 10, 14);
        qr(&mut x, 3, 7, 11, 15);
        qr(&mut x, 0, 5, 10, 15);
        qr(&mut x, 1, 6, 11, 12);
        qr(&mut x, 2, 7, 8, 13);
        qr(&mut x, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let w = x[i].wrapping_add(init[i]).to_le_bytes();
        out[i * 4..i * 4 + 4].copy_from_slice(&w);
    }
    out
}

/// PRG expansion for DPF: maps a 16-byte seed to `(sL, tL, sR, tR)`.
#[inline(always)]
fn prg_dpf(seed: &[u8; 16]) -> ([u8; 16], u8, [u8; 16], u8) {
    let out = chacha20_block_16(seed, b"L0-DPF-PRG-V1!!!");
    let mut s_l = [0u8; 16];
    let mut s_r = [0u8; 16];
    s_l.copy_from_slice(&out[0..16]);
    s_r.copy_from_slice(&out[16..32]);
    (s_l, out[32] & 1, s_r, out[33] & 1)
}

/// PRG expansion for DCF: maps a 16-byte seed to `(sL, vL, tL, sR, vR, tR)`.
#[inline(always)]
fn prg_dcf(seed: &[u8; 16]) -> ([u8; 16], u64, u8, [u8; 16], u64, u8) {
    let out = chacha20_block_16(seed, b"L0-DCF-PRG-V1!!!");
    let mut s_l = [0u8; 16];
    let mut s_r = [0u8; 16];
    s_l.copy_from_slice(&out[0..16]);
    s_r.copy_from_slice(&out[16..32]);
    let v_l = u64::from_le_bytes(out[32..40].try_into().unwrap());
    let v_r = u64::from_le_bytes(out[40..48].try_into().unwrap());
    (s_l, v_l, out[48] & 1, s_r, v_r, out[49] & 1)
}

/// Convert a 16-byte leaf seed to a pseudorandom `u64` group element in `Z_{2^64}`.
#[inline(always)]
fn convert_leaf(seed: &[u8; 16]) -> u64 {
    let out = chacha20_block_16(seed, b"L0-FSS-LEAF-V1!!");
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

#[inline]
fn xor16(a: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = a[i] ^ b[i];
    }
    out
}

// =========================================================================
// 1. BGI16 2-Party Distributed Point Function (DPF) for Private Embedding Lookup
// =========================================================================

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DpfCw {
    pub s_cw: [u8; 16],
    pub t_cw_l: u8,
    pub t_cw_r: u8,
}

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DpfKey {
    pub party_id: u8, // 0 or 1
    pub domain_bits: u8,
    pub root_seed: [u8; 16],
    pub cws: Vec<DpfCw>,
    pub cw_last: u64,
}

impl DpfKey {
    /// Generate a 2-party DPF key pair `(k0, k1)` over `0..(1 << domain_bits)` such that
    /// `eval(k0, x).wrapping_add(eval(k1, x)) == beta` if `x == alpha`, else `0`.
    pub fn generate<R: RngCore>(rng: &mut R, domain_bits: u8, alpha: u64, beta: u64) -> (Self, Self) {
        assert!(domain_bits >= 1 && domain_bits <= 32);
        let n = domain_bits as usize;
        let mut s0 = [0u8; 16];
        let mut s1 = [0u8; 16];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let root0 = s0;
        let root1 = s1;
        let mut t0: u8 = 0;
        let mut t1: u8 = 1;
        let mut cws = Vec::with_capacity(n);

        for i in 0..n {
            let (s0_l, t0_l, s0_r, t0_r) = prg_dpf(&s0);
            let (s1_l, t1_l, s1_r, t1_r) = prg_dpf(&s1);
            let a_bit = ((alpha >> (n - 1 - i)) & 1) as u8;
            let (s0_keep, t0_keep, s0_lose, t0_lose) = if a_bit == 0 {
                (s0_l, t0_l, s0_r, t0_r)
            } else {
                (s0_r, t0_r, s0_l, t0_l)
            };
            let (s1_keep, t1_keep, s1_lose, t1_lose) = if a_bit == 0 {
                (s1_l, t1_l, s1_r, t1_r)
            } else {
                (s1_r, t1_r, s1_l, t1_l)
            };

            let s_cw = xor16(&s0_lose, &s1_lose);
            let t_cw_l = t0_l ^ t1_l ^ a_bit ^ 1;
            let t_cw_r = t0_r ^ t1_r ^ a_bit;

            let t_cw_keep = if a_bit == 0 { t_cw_l } else { t_cw_r };
            let _ = (t0_lose, t1_lose);
            s0 = if t0 == 1 { xor16(&s0_keep, &s_cw) } else { s0_keep };
            t0 = t0_keep ^ (t0 & t_cw_keep);
            s1 = if t1 == 1 { xor16(&s1_keep, &s_cw) } else { s1_keep };
            t1 = t1_keep ^ (t1 & t_cw_keep);

            cws.push(DpfCw {
                s_cw,
                t_cw_l,
                t_cw_r,
            });
        }

        let leaf0 = convert_leaf(&s0);
        let leaf1 = convert_leaf(&s1);
        // Eval: Party 0 returns +(leaf0 + t0*cw_last), Party 1 returns -(leaf1 + t1*cw_last).
        // Sum at alpha must equal beta!
        let cw_last = if t1 == 1 {
            // leaf0 - (leaf1 + cw_last) = beta => cw_last = leaf0 - leaf1 - beta
            leaf0.wrapping_sub(leaf1).wrapping_sub(beta)
        } else {
            // (leaf0 + cw_last) - leaf1 = beta => cw_last = beta + leaf1 - leaf0
            beta.wrapping_add(leaf1).wrapping_sub(leaf0)
        };

        (
            Self {
                party_id: 0,
                domain_bits,
                root_seed: root0,
                cws: cws.clone(),
                cw_last,
            },
            Self {
                party_id: 1,
                domain_bits,
                root_seed: root1,
                cws,
                cw_last,
            },
        )
    }

    /// Evaluate the DPF at a single point `x`.
    pub fn eval(&self, x: u64) -> u64 {
        let n = self.domain_bits as usize;
        let mut s = self.root_seed;
        let mut t = self.party_id;
        for i in 0..n {
            let (s_l, t_l, s_r, t_r) = prg_dpf(&s);
            let cw = &self.cws[i];
            let bit = ((x >> (n - 1 - i)) & 1) as u8;
            if bit == 0 {
                s = if t == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
                t = t_l ^ (t & cw.t_cw_l);
            } else {
                s = if t == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
                t = t_r ^ (t & cw.t_cw_r);
            }
        }
        let leaf = convert_leaf(&s).wrapping_add(if t == 1 { self.cw_last } else { 0 });
        if self.party_id == 0 {
            leaf
        } else {
            leaf.wrapping_neg()
        }
    }

    /// Fast parallel full-domain DFS evaluation over `0..vocab_size` (`O(vocab_size)` PRG calls!).
    /// Splits the tree at depth `split_depth = 4` (16 subtrees) across rayon threads!
    pub fn eval_full(&self, vocab_size: usize) -> Vec<u64> {
        let mut out = vec![0u64; vocab_size];
        if vocab_size == 0 {
            return out;
        }
        let n = self.domain_bits as usize;
        if n <= 6 || vocab_size < 1024 {
            self.dfs_eval(0, 0, self.root_seed, self.party_id, vocab_size, &mut out);
            return out;
        }
        let split_depth = 4usize.min(n - 1);
        let mut frontier = vec![(0usize, self.root_seed, self.party_id)];
        for level in 0..split_depth {
            let cw = &self.cws[level];
            let mut next = Vec::with_capacity(frontier.len() * 2);
            let shift = n - level;
            for (prefix, s, t) in frontier {
                let (s_l, t_l, s_r, t_r) = prg_dpf(&s);
                let lp = prefix << 1;
                if (lp << (shift - 1)) < vocab_size {
                    let sl = if t == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
                    let tl = t_l ^ (t & cw.t_cw_l);
                    next.push((lp, sl, tl));
                }
                let rp = lp | 1;
                if (rp << (shift - 1)) < vocab_size {
                    let sr = if t == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
                    let tr = t_r ^ (t & cw.t_cw_r);
                    next.push((rp, sr, tr));
                }
            }
            frontier = next;
        }
        let sub_span = 1usize << (n - split_depth);
        let chunks: Vec<(usize, Vec<u64>)> = frontier
            .into_par_iter()
            .map(|(prefix, s, t)| {
                let start = prefix * sub_span;
                let end = (start + sub_span).min(vocab_size);
                let len = end - start;
                let mut local = vec![0u64; len];
                self.dfs_eval_local(split_depth, prefix, s, t, start, end, &mut local);
                (start, local)
            })
            .collect();
        for (start, local) in chunks {
            out[start..start + local.len()].copy_from_slice(&local);
        }
        out
    }

    fn dfs_eval_local(
        &self,
        level: usize,
        prefix: usize,
        s: [u8; 16],
        t: u8,
        base_start: usize,
        limit: usize,
        local_out: &mut [u64],
    ) {
        let n = self.domain_bits as usize;
        let shift = n - level;
        let start = prefix << shift;
        if start >= limit {
            return;
        }
        if level == n {
            let leaf = convert_leaf(&s).wrapping_add(if t == 1 { self.cw_last } else { 0 });
            local_out[prefix - base_start] = if self.party_id == 0 {
                leaf
            } else {
                leaf.wrapping_neg()
            };
            return;
        }
        let (s_l, t_l, s_r, t_r) = prg_dpf(&s);
        let cw = &self.cws[level];
        let sl = if t == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
        let tl = t_l ^ (t & cw.t_cw_l);
        self.dfs_eval_local(level + 1, prefix << 1, sl, tl, base_start, limit, local_out);

        let right_start = ((prefix << 1) | 1) << (shift - 1);
        if right_start < limit {
            let sr = if t == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
            let tr = t_r ^ (t & cw.t_cw_r);
            self.dfs_eval_local(level + 1, (prefix << 1) | 1, sr, tr, base_start, limit, local_out);
        }
    }

    fn dfs_eval(
        &self,
        level: usize,
        prefix: usize,
        s: [u8; 16],
        t: u8,
        limit: usize,
        out: &mut [u64],
    ) {
        let n = self.domain_bits as usize;
        let shift = n - level;
        let start = prefix << shift;
        if start >= limit {
            return;
        }
        if level == n {
            let leaf = convert_leaf(&s).wrapping_add(if t == 1 { self.cw_last } else { 0 });
            out[prefix] = if self.party_id == 0 {
                leaf
            } else {
                leaf.wrapping_neg()
            };
            return;
        }
        let (s_l, t_l, s_r, t_r) = prg_dpf(&s);
        let cw = &self.cws[level];
        let sl = if t == 1 { xor16(&s_l, &cw.s_cw) } else { s_l };
        let tl = t_l ^ (t & cw.t_cw_l);
        self.dfs_eval(level + 1, prefix << 1, sl, tl, limit, out);

        let right_start = ((prefix << 1) | 1) << (shift - 1);
        if right_start < limit {
            let sr = if t == 1 { xor16(&s_r, &cw.s_cw) } else { s_r };
            let tr = t_r ^ (t & cw.t_cw_r);
            self.dfs_eval(level + 1, (prefix << 1) | 1, sr, tr, limit, out);
        }
    }

    /// Compact binary serialization (`26 + 18 * domain_bits` bytes ≈ `350 bytes` for 151k vocab!).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(26 + self.cws.len() * 18);
        out.push(self.party_id);
        out.push(self.domain_bits);
        out.extend_from_slice(&self.root_seed);
        out.extend_from_slice(&self.cw_last.to_le_bytes());
        for cw in &self.cws {
            out.extend_from_slice(&cw.s_cw);
            out.push(cw.t_cw_l);
            out.push(cw.t_cw_r);
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= 26, "DpfKey truncated");
        let party_id = b[0];
        ensure!(party_id <= 1, "bad DpfKey party_id");
        let domain_bits = b[1];
        let n = domain_bits as usize;
        ensure!(b.len() == 26 + n * 18, "DpfKey length mismatch");
        let mut root_seed = [0u8; 16];
        root_seed.copy_from_slice(&b[2..18]);
        let cw_last = u64::from_le_bytes(b[18..26].try_into()?);
        let mut cws = Vec::with_capacity(n);
        for i in 0..n {
            let p = 26 + i * 18;
            let mut s_cw = [0u8; 16];
            s_cw.copy_from_slice(&b[p..p + 16]);
            cws.push(DpfCw {
                s_cw,
                t_cw_l: b[p + 16],
                t_cw_r: b[p + 17],
            });
        }
        Ok(Self {
            party_id,
            domain_bits,
            root_seed,
            cws,
            cw_last,
        })
    }
}

// =========================================================================
// 2. BGI19 2-Party Distributed Comparison Function (DCF) for Exact 1-Round Sign/Threshold
// =========================================================================

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfCw {
    pub s_cw: [u8; 16],
    pub v_cw: u64,
    pub t_cw_l: u8,
    pub t_cw_r: u8,
}

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct DcfKey {
    pub party_id: u8, // 0 or 1
    pub cws: Vec<DcfCw>,
    pub root_seed: [u8; 16],
    pub cw_last: u64,
}

impl DcfKey {
    /// Generate a 64-bit 2-party DCF key pair `(k0, k1)` such that for ANY `x: u64`:
    /// `eval(k0, x).wrapping_add(eval(k1, x)) == beta` if `x < alpha`, else `0` (mod `2^64`).
    pub fn gen_u64<R: RngCore>(rng: &mut R, alpha: u64, beta: u64) -> (Self, Self) {
        let mut s0 = [0u8; 16];
        let mut s1 = [0u8; 16];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let root0 = s0;
        let root1 = s1;
        let mut t0: u8 = 0;
        let mut t1: u8 = 1;
        let mut v_alpha: u64 = 0;
        let mut cws = Vec::with_capacity(64);

        for i in 0..64usize {
            let (s0_l, v0_l, t0_l, s0_r, v0_r, t0_r) = prg_dcf(&s0);
            let (s1_l, v1_l, t1_l, s1_r, v1_r, t1_r) = prg_dcf(&s1);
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

            cws.push(DcfCw {
                s_cw,
                v_cw,
                t_cw_l,
                t_cw_r,
            });
        }

        let leaf0 = convert_leaf(&s0);
        let leaf1 = convert_leaf(&s1);
        // At exact leaf x == alpha we want total output == 0 (strict `<`)
        let cw_last = if t1 == 1 {
            v_alpha.wrapping_add(leaf0).wrapping_sub(leaf1)
        } else {
            leaf1.wrapping_sub(leaf0).wrapping_sub(v_alpha)
        };

        (
            Self {
                party_id: 0,
                cws: cws.clone(),
                root_seed: root0,
                cw_last,
            },
            Self {
                party_id: 1,
                cws,
                root_seed: root1,
                cw_last,
            },
        )
    }

    /// Evaluate `1[x < alpha] * beta` share in `Z_{2^64}` (64 PRG calls ≈ 2 us).
    #[inline]
    pub fn eval_u64(&self, x: u64) -> u64 {
        let mut s = self.root_seed;
        let mut t = self.party_id;
        let mut v: u64 = 0;
        for i in 0..64usize {
            let (s_l, v_l, t_l, s_r, v_r, t_r) = prg_dcf(&s);
            let cw = &self.cws[i];
            let bit = ((x >> (63 - i)) & 1) as u8;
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
            if self.party_id == 0 {
                v = v.wrapping_add(v_step);
            } else {
                v = v.wrapping_sub(v_step);
            }
        }
        let leaf = convert_leaf(&s).wrapping_add(if t == 1 { self.cw_last } else { 0 });
        if self.party_id == 0 {
            v.wrapping_add(leaf)
        } else {
            v.wrapping_sub(leaf)
        }
    }
}

/// Complete 1-round 2PC Signed Comparison preprocessing unit (`ge_zero([x]) -> [1[(x as i64) >= 0]]`).
/// Supports evaluating MANY public thresholds `t_1, ..., t_M` from a SINGLE opened `u = x + r_in`!
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct SignedCompareKey {
    pub r_in_share: u64,
    pub wrap_bias_share: u64, // secret share of `1[r_in >= 2^63]`
    pub dcf_r: DcfKey,        // evaluates `1[u < r_in]`
    pub dcf_r_half: DcfKey,   // evaluates `1[u < (r_in ^ 2^63)]`
}

impl SignedCompareKey {
    pub fn generate<R: RngCore>(rng: &mut R) -> (Self, Self) {
        let r_in = rng.next_u64();
        let r0 = rng.next_u64();
        let r1 = r_in.wrapping_sub(r0);

        let wrap_bias = (r_in >> 63) & 1;
        let wb0 = rng.next_u64();
        let wb1 = wrap_bias.wrapping_sub(wb0);

        let (dcf_r0, dcf_r1) = DcfKey::gen_u64(rng, r_in, 1);
        let (dcf_h0, dcf_h1) = DcfKey::gen_u64(rng, r_in ^ (1u64 << 63), 1);

        (
            Self {
                r_in_share: r0,
                wrap_bias_share: wb0,
                dcf_r: dcf_r0,
                dcf_r_half: dcf_h0,
            },
            Self {
                r_in_share: r1,
                wrap_bias_share: wb1,
                dcf_r: dcf_r1,
                dcf_r_half: dcf_h1,
            },
        )
    }

    /// Evaluate secret share of `1[((x - threshold) as i64) >= 0]` given publicly opened `u = x + r_in mod 2^64`.
    #[inline]
    pub fn eval_ge_threshold(&self, u_opened: u64, threshold: u64) -> u64 {
        let u_shifted = u_opened.wrapping_sub(threshold);
        let c1 = self.dcf_r.eval_u64(u_shifted);
        let c2 = self.dcf_r_half.eval_u64(u_shifted);
        self.wrap_bias_share.wrapping_add(c2).wrapping_sub(c1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn bgi16_dpf_exact_point_function_and_full_eval() {
        let mut rng = ChaCha20Rng::seed_from_u64(101);
        let vocab = 513usize;
        let bits = 10u8; // 1024 >= 513
        for &target in &[0u64, 1, 42, 255, 256, 512] {
            let (k0, k1) = DpfKey::generate(&mut rng, bits, target, 1);
            // Roundtrip serialization
            let b0 = k0.to_bytes();
            let k0_dec = DpfKey::from_bytes(&b0).unwrap();
            let v0 = k0_dec.eval_full(vocab);
            let v1 = k1.eval_full(vocab);
            for i in 0..vocab {
                let sum = v0[i].wrapping_add(v1[i]);
                let exp = if i as u64 == target { 1 } else { 0 };
                assert_eq!(sum, exp, "DPF mismatch at i={i}, target={target}");
            }
        }
    }

    #[test]
    fn bgi19_dcf_and_signed_compare_exact_across_all_edge_cases() {
        let mut rng = ChaCha20Rng::seed_from_u64(202);
        // Test raw DCF across edge alphas
        for &alpha in &[0u64, 1, 17, (1u64 << 63) - 1, 1u64 << 63, u64::MAX] {
            let (k0, k1) = DcfKey::gen_u64(&mut rng, alpha, 1);
            for &x in &[0u64, 1, 16, 17, 18, (1u64 << 63) - 1, 1u64 << 63, u64::MAX] {
                let got = k0.eval_u64(x).wrapping_add(k1.eval_u64(x));
                let exp = if x < alpha { 1 } else { 0 };
                assert_eq!(got, exp, "DCF mismatch for x={x:#x}, alpha={alpha:#x}");
            }
        }

        // Test 1-round multi-threshold SignedCompareKey!
        for _ in 0..10 {
            let (sk0, sk1) = SignedCompareKey::generate(&mut rng);
            for &x_i64 in &[i64::MIN / 2, -1_000_000, -1, 0, 1, 65536, 1_000_000, i64::MAX / 2] {
                let x = x_i64 as u64;
                let x0 = rng.next_u64();
                let x1 = x.wrapping_sub(x0);
                // Open u = x + r_in ONCE!
                let u0 = x0.wrapping_add(sk0.r_in_share);
                let u1 = x1.wrapping_add(sk1.r_in_share);
                let u = u0.wrapping_add(u1);
                // Evaluate MANY thresholds locally with 0 extra rounds!
                for &t_i64 in &[-1_000_000i64, -5, 0, 1, 65536, 1_000_000] {
                    let t = t_i64 as u64;
                    let s0 = sk0.eval_ge_threshold(u, t);
                    let s1 = sk1.eval_ge_threshold(u, t);
                    let got = s0.wrapping_add(s1);
                    let exp = if x_i64 >= t_i64 { 1 } else { 0 };
                    assert_eq!(got, exp, "SignedCompare mismatch for x={x_i64}, t={t_i64}");
                }
            }
        }
    }
}
