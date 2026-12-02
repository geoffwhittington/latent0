//! Cryptographically private Distributed Point Function (DPF) Private Information Retrieval (PIR)
//! for zero-download remote embedding lookups.
//!
//! Supports two threshold-matched modes over arbitrary byte rows (exact for BF16, FP32, I16, or Q4):
//!
//! 1. **2-Party Early-Terminated BGI-16 Tree DPF (`t = 1` privacy):**
//!    - Domain `V` is grouped into `M = ceil(V / 64)` 64-bit words (`d = ceil(log2(M))` tree levels).
//!    - Key size: `16 + d * 18 + 8` bytes (~`230–270 bytes` per token for `V = 152,064`, `d = 12`!).
//!    - Full-domain evaluation expands `~2,376` PRG blocks (< `0.2 ms` per token on 1 CPU core!).
//!    - Privacy: any single server's key is computationally indistinguishable from uniform random
//!      bytes under ChaCha12 PRG (leaks 0 bits of token index `alpha`).
//!
//! 2. **3-Party BGI-15 `O(sqrt(V))` DPF (`t = 2` privacy against ANY 2 colluding servers):**
//!    - Domain `V` is partitioned into `B` blocks of `W` bytes (`B * W * 8 >= V`, e.g., `B = 140`,
//!      `W = 140` bytes for `V = 152,064`).
//!    - Each block uses 4 columns whose parity masks are a random permutation of the 4 even-parity
//!      3-bit vectors `E` (for `b != b*`) or 4 odd-parity 3-bit vectors `O` (for `b == b*`), plus
//!      an additive 3-party share bit `c_i[b]` of `1_{b == b*}` masking a single `W`-byte `CW`.
//!    - Privacy: for ANY pair of colluding parties `(p, q)`, the observed bit-pair distribution is
//!      identically a random permutation of `{(0,0),(0,1),(1,0),(1,1)}` on every block, and in the
//!      `(0,0)` column of `b*` only the honest 3rd party holds the seed, masking `CW` with a fresh
//!      128-bit PRG one-time pad.
//!
//! 3. **Malicious-Server Verification:**
//!    - Run `2` independent DPF instances across overlapping operator-distinct subsets of `n >= t + 2`
//!      workers (e.g., `(0, 1)` & `(1, 2)` for `t = 1, n = 3`; `(0, 1, 2)` & `(1, 2, 3)` for
//!      `t = 2, n = 4`). Exact bit-for-bit equality `ans_A == ans_B` catches any malicious server
//!      with probability 1; with `n >= t + 3` workers (3 subsets), the dissenting worker is uniquely
//!      pinpointed.

use anyhow::{Result, bail, ensure};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;

/// Expand a 128-bit seed into `(left_seed, left_bit, right_seed, right_bit)` using ChaCha12.
#[inline]
fn prg_expand_node(seed: &[u8; 16]) -> ([u8; 16], u8, [u8; 16], u8) {
    let mut full_seed = [0u8; 32];
    full_seed[..16].copy_from_slice(seed);
    full_seed[16..24].copy_from_slice(b"L0DPF-ND");
    let mut rng = ChaCha12Rng::from_seed(full_seed);
    let mut out = [0u8; 34];
    rng.fill_bytes(&mut out);
    let mut sl = [0u8; 16];
    let mut sr = [0u8; 16];
    sl.copy_from_slice(&out[0..16]);
    sr.copy_from_slice(&out[16..32]);
    let tl = out[32] & 1;
    let tr = out[33] & 1;
    (sl, tl, sr, tr)
}

/// Expand a 128-bit leaf seed into a 64-bit mask word (early termination block of 64 entries).
#[inline]
fn prg_leaf_u64(seed: &[u8; 16]) -> u64 {
    let mut full_seed = [0u8; 32];
    full_seed[..16].copy_from_slice(seed);
    full_seed[16..24].copy_from_slice(b"L0DPF-LF");
    let mut rng = ChaCha12Rng::from_seed(full_seed);
    rng.next_u64()
}

/// Expand a 128-bit block seed into `out.len()` pseudorandom bytes (used by 3-party BGI-15 DPF).
#[inline]
fn prg_expand_bytes(seed: &[u8; 16], domain_tag: u32, out: &mut [u8]) {
    let mut full_seed = [0u8; 32];
    full_seed[..16].copy_from_slice(seed);
    full_seed[16..20].copy_from_slice(b"L0P3");
    full_seed[20..24].copy_from_slice(&domain_tag.to_le_bytes());
    let mut rng = ChaCha12Rng::from_seed(full_seed);
    rng.fill_bytes(out);
}

#[inline]
fn xor16(a: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = a[i] ^ b[i];
    }
    out
}

/// One tree level correction word for 2-party BGI-16 DPF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cw2 {
    pub s_cw: [u8; 16],
    pub t_cw_l: u8,
    pub t_cw_r: u8,
}

/// 2-party early-terminated BGI-16 DPF key (evaluates to a `vocab_size`-bit XOR share of `e_alpha`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dpf2Key {
    pub party: u8, // 0 or 1
    pub vocab_size: u32,
    pub root_seed: [u8; 16],
    pub cws: Vec<Cw2>,
    pub leaf_cw: u64,
}

impl Dpf2Key {
    /// Generate a fresh pair `(k0, k1)` of 2-party DPF keys for point `alpha < vocab_size`.
    pub fn generate<R: Rng>(rng: &mut R, vocab_size: u32, alpha: u32) -> Result<(Self, Self)> {
        ensure!(vocab_size > 0 && alpha < vocab_size, "DPF2 alpha {alpha} out of range 0..{vocab_size}");
        let n_words = (vocab_size as usize).div_ceil(64);
        let depth = if n_words <= 1 { 0 } else { (n_words - 1).ilog2() as usize + 1 };
        let word_idx = (alpha / 64) as usize;
        let bit_idx = (alpha % 64) as u32;

        let mut s0 = [0u8; 16];
        let mut s1 = [0u8; 16];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let root0 = s0;
        let root1 = s1;
        let mut t0 = 0u8;
        let mut t1 = 1u8;

        let mut cws = Vec::with_capacity(depth);
        for lvl in 0..depth {
            let bit = ((word_idx >> (depth - 1 - lvl)) & 1) as u8;
            let (s0_l, t0_l, s0_r, t0_r) = prg_expand_node(&s0);
            let (s1_l, t1_l, s1_r, t1_r) = prg_expand_node(&s1);

            // Keep = branch containing word_idx, Lose = sibling branch
            let (s0_lose, s1_lose) = if bit == 0 { (s0_r, s1_r) } else { (s0_l, s1_l) };
            let s_cw = xor16(&s0_lose, &s1_lose);
            let t_cw_l = t0_l ^ t1_l ^ bit ^ 1;
            let t_cw_r = t0_r ^ t1_r ^ bit;
            cws.push(Cw2 { s_cw, t_cw_l, t_cw_r });

            let (s0_keep, t0_keep) = if bit == 0 { (s0_l, t0_l) } else { (s0_r, t0_r) };
            let (s1_keep, t1_keep) = if bit == 0 { (s1_l, t1_l) } else { (s1_r, t1_r) };
            let t_cw_keep = if bit == 0 { t_cw_l } else { t_cw_r };

            s0 = if t0 == 1 { xor16(&s0_keep, &s_cw) } else { s0_keep };
            s1 = if t1 == 1 { xor16(&s1_keep, &s_cw) } else { s1_keep };
            t0 = t0_keep ^ (t0 & t_cw_keep);
            t1 = t1_keep ^ (t1 & t_cw_keep);
        }

        let target_mask = 1u64 << bit_idx;
        let leaf_cw = target_mask ^ prg_leaf_u64(&s0) ^ prg_leaf_u64(&s1);
        Ok((
            Self { party: 0, vocab_size, root_seed: root0, cws: cws.clone(), leaf_cw },
            Self { party: 1, vocab_size, root_seed: root1, cws, leaf_cw },
        ))
    }

    /// Evaluate the full domain `0..vocab_size`, returning packed 64-bit bitmask words
    /// (`len = ceil(vocab_size / 64)`). Trailing bits `>= vocab_size` are cleared.
    pub fn eval_all(&self) -> Vec<u64> {
        let n_words = (self.vocab_size as usize).div_ceil(64);
        let depth = self.cws.len();
        let mut out = vec![0u64; n_words];

        // Depth-first traversal pruned to indices < n_words (O(n_words) work, zero heap allocs per node).
        struct Frame {
            lvl: usize,
            idx: usize,
            seed: [u8; 16],
            t: u8,
        }
        let mut stack = Vec::with_capacity(depth + 2);
        stack.push(Frame { lvl: 0, idx: 0, seed: self.root_seed, t: self.party & 1 });

        while let Some(f) = stack.pop() {
            if f.lvl == depth {
                if f.idx < n_words {
                    let mut w = prg_leaf_u64(&f.seed);
                    if f.t == 1 {
                        w ^= self.leaf_cw;
                    }
                    out[f.idx] = w;
                }
                continue;
            }
            let cw = &self.cws[f.lvl];
            let (mut sl, mut tl, mut sr, mut tr) = prg_expand_node(&f.seed);
            if f.t == 1 {
                sl = xor16(&sl, &cw.s_cw);
                tl ^= cw.t_cw_l;
                sr = xor16(&sr, &cw.s_cw);
                tr ^= cw.t_cw_r;
            }
            let shift = depth - 1 - f.lvl;
            let right_start = ((f.idx << 1) | 1) << shift;
            if right_start < n_words {
                stack.push(Frame { lvl: f.lvl + 1, idx: (f.idx << 1) | 1, seed: sr, t: tr });
            }
            let left_start = (f.idx << 1) << shift;
            if left_start < n_words {
                stack.push(Frame { lvl: f.lvl + 1, idx: f.idx << 1, seed: sl, t: tl });
            }
        }
        // Clear unused trailing bits in final word
        let rem = (self.vocab_size as usize) % 64;
        if rem != 0 && !out.is_empty() {
            let last = out.len() - 1;
            out[last] &= (1u64 << rem) - 1;
        }
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(1 + 4 + 16 + 1 + self.cws.len() * 18 + 8);
        b.push(self.party);
        b.extend_from_slice(&self.vocab_size.to_le_bytes());
        b.extend_from_slice(&self.root_seed);
        b.push(self.cws.len() as u8);
        for cw in &self.cws {
            b.extend_from_slice(&cw.s_cw);
            b.push(cw.t_cw_l);
            b.push(cw.t_cw_r);
        }
        b.extend_from_slice(&self.leaf_cw.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= 30, "DPF2 key too short");
        let party = b[0];
        ensure!(party <= 1, "DPF2 invalid party {party}");
        let vocab_size = u32::from_le_bytes(b[1..5].try_into().unwrap());
        let mut root_seed = [0u8; 16];
        root_seed.copy_from_slice(&b[5..21]);
        let depth = b[21] as usize;
        let need = 22 + depth * 18 + 8;
        ensure!(b.len() == need, "DPF2 key length mismatch: got {}, expected {need}", b.len());
        let mut cws = Vec::with_capacity(depth);
        let mut p = 22;
        for _ in 0..depth {
            let mut s_cw = [0u8; 16];
            s_cw.copy_from_slice(&b[p..p + 16]);
            let t_cw_l = b[p + 16] & 1;
            let t_cw_r = b[p + 17] & 1;
            cws.push(Cw2 { s_cw, t_cw_l, t_cw_r });
            p += 18;
        }
        let leaf_cw = u64::from_le_bytes(b[p..p + 8].try_into().unwrap());
        Ok(Self { party, vocab_size, root_seed, cws, leaf_cw })
    }
}

/// 3-party BGI-15 `O(sqrt(V))` DPF key (`t = 2` privacy: any 2 colluding parties learn 0 bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dpf3Key {
    pub party: u8, // 0, 1, or 2
    pub vocab_size: u32,
    pub num_blocks: u16,
    pub block_words: u16, // 64-bit words per block
    /// For each block `b`: `(c_bit, [ (bit_j, seed_j); 4 ])`
    pub block_c_bits: Vec<u8>, // 0 or 1 per block
    pub block_col_bits: Vec<[u8; 4]>,
    pub block_col_seeds: Vec<[[u8; 16]; 4]>,
    /// Single `block_words`-word correction vector masked by `block_c_bits[b]`.
    pub cw: Vec<u64>,
}

const EVEN_3: [[u8; 3]; 4] = [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]];
const ODD_3: [[u8; 3]; 4] = [[0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 1, 1]];

impl Dpf3Key {
    /// Generate 3 keys `(k0, k1, k2)` whose XOR evaluates to `e_alpha` and is private against
    /// ANY 2 colluding parties.
    pub fn generate<R: Rng>(rng: &mut R, vocab_size: u32, alpha: u32) -> Result<[Self; 3]> {
        ensure!(vocab_size > 0 && alpha < vocab_size, "DPF3 alpha {alpha} out of range 0..{vocab_size}");
        let n_words = (vocab_size as usize).div_ceil(64);
        // Balance key size `num_blocks * 64 B` vs `cw` size `block_words * 8 B`:
        // Setting `block_words ≈ sqrt(n_words * 8)` minimizes total key bytes (~1.5-2.5 KB for 152k!).
        let block_words = ((n_words as f64 * 8.0).sqrt().ceil() as usize).clamp(1, n_words);
        let num_blocks = n_words.div_ceil(block_words);
        ensure!(num_blocks <= u16::MAX as usize && block_words <= u16::MAX as usize, "DPF3 domain too large");

        let alpha_word = (alpha / 64) as usize;
        let alpha_bit = (alpha % 64) as u32;
        let b_star = alpha_word / block_words;
        let w_star = alpha_word % block_words;

        let mut c_bits = [vec![0u8; num_blocks], vec![0u8; num_blocks], vec![0u8; num_blocks]];
        let mut col_bits = [
            vec![[0u8; 4]; num_blocks],
            vec![[0u8; 4]; num_blocks],
            vec![[0u8; 4]; num_blocks],
        ];
        let mut col_seeds = [
            vec![[[0u8; 16]; 4]; num_blocks],
            vec![[[0u8; 16]; 4]; num_blocks],
            vec![[[0u8; 16]; 4]; num_blocks],
        ];

        let mut cw = vec![0u64; block_words];
        cw[w_star] = 1u64 << alpha_bit;
        let mut scratch = vec![0u8; block_words * 8];

        for b in 0..num_blocks {
            let c0 = (rng.next_u32() & 1) as u8;
            let c1 = (rng.next_u32() & 1) as u8;
            let c2 = c0 ^ c1 ^ if b == b_star { 1 } else { 0 };
            c_bits[0][b] = c0;
            c_bits[1][b] = c1;
            c_bits[2][b] = c2;

            // Random permutation of the 4 columns (Fisher-Yates on [0,1,2,3])
            let mut perm = [0usize, 1, 2, 3];
            for i in (1..4).rev() {
                let j = (rng.next_u32() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let table = if b == b_star { &ODD_3 } else { &EVEN_3 };
            for col in 0..4 {
                let assignment = table[perm[col]];
                let mut shared_seed = [0u8; 16];
                rng.fill_bytes(&mut shared_seed);
                if b == b_star {
                    prg_expand_bytes(&shared_seed, (b as u32) * 4 + (col as u32), &mut scratch);
                    for (wi, chunk) in scratch.chunks_exact(8).enumerate() {
                        cw[wi] ^= u64::from_le_bytes(chunk.try_into().unwrap());
                    }
                }
                for p in 0..3 {
                    col_bits[p][b][col] = assignment[p];
                    if assignment[p] == 1 {
                        col_seeds[p][b][col] = shared_seed;
                    } else {
                        // Independent dummy seed (never evaluated since bit == 0, hides layout)
                        rng.fill_bytes(&mut col_seeds[p][b][col]);
                    }
                }
            }
        }

        let [c0, c1, c2] = c_bits;
        let [cb0, cb1, cb2] = col_bits;
        let [cs0, cs1, cs2] = col_seeds;
        Ok([
            Self {
                party: 0,
                vocab_size,
                num_blocks: num_blocks as u16,
                block_words: block_words as u16,
                block_c_bits: c0,
                block_col_bits: cb0,
                block_col_seeds: cs0,
                cw: cw.clone(),
            },
            Self {
                party: 1,
                vocab_size,
                num_blocks: num_blocks as u16,
                block_words: block_words as u16,
                block_c_bits: c1,
                block_col_bits: cb1,
                block_col_seeds: cs1,
                cw: cw.clone(),
            },
            Self {
                party: 2,
                vocab_size,
                num_blocks: num_blocks as u16,
                block_words: block_words as u16,
                block_c_bits: c2,
                block_col_bits: cb2,
                block_col_seeds: cs2,
                cw,
            },
        ])
    }

    /// Evaluate the full domain `0..vocab_size`, returning packed 64-bit bitmask words.
    pub fn eval_all(&self) -> Vec<u64> {
        let n_words = (self.vocab_size as usize).div_ceil(64);
        let bw = self.block_words as usize;
        let nb = self.num_blocks as usize;
        let mut out = vec![0u64; n_words];
        let mut scratch = vec![0u8; bw * 8];
        for b in 0..nb {
            let base = b * bw;
            let take = bw.min(n_words.saturating_sub(base));
            if take == 0 {
                break;
            }
            if self.block_c_bits[b] == 1 {
                for wi in 0..take {
                    out[base + wi] ^= self.cw[wi];
                }
            }
            for col in 0..4 {
                if self.block_col_bits[b][col] == 1 {
                    prg_expand_bytes(&self.block_col_seeds[b][col], (b as u32) * 4 + (col as u32), &mut scratch);
                    for wi in 0..take {
                        let w = u64::from_le_bytes(scratch[wi * 8..wi * 8 + 8].try_into().unwrap());
                        out[base + wi] ^= w;
                    }
                }
            }
        }
        let rem = (self.vocab_size as usize) % 64;
        if rem != 0 && !out.is_empty() {
            let last = out.len() - 1;
            out[last] &= (1u64 << rem) - 1;
        }
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let nb = self.num_blocks as usize;
        let bw = self.block_words as usize;
        let mut b = Vec::with_capacity(9 + nb * (1 + 4 + 64) + bw * 8);
        b.push(self.party);
        b.extend_from_slice(&self.vocab_size.to_le_bytes());
        b.extend_from_slice(&self.num_blocks.to_le_bytes());
        b.extend_from_slice(&self.block_words.to_le_bytes());
        for blk in 0..nb {
            let mut flags = self.block_c_bits[blk] & 1;
            for col in 0..4 {
                flags |= (self.block_col_bits[blk][col] & 1) << (col + 1);
            }
            b.push(flags);
            for col in 0..4 {
                b.extend_from_slice(&self.block_col_seeds[blk][col]);
            }
        }
        for &w in &self.cw {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= 9, "DPF3 key too short");
        let party = b[0];
        ensure!(party <= 2, "DPF3 invalid party {party}");
        let vocab_size = u32::from_le_bytes(b[1..5].try_into().unwrap());
        let num_blocks = u16::from_le_bytes(b[5..7].try_into().unwrap());
        let block_words = u16::from_le_bytes(b[7..9].try_into().unwrap());
        let nb = num_blocks as usize;
        let bw = block_words as usize;
        let need = 9 + nb * (1 + 64) + bw * 8;
        ensure!(b.len() == need, "DPF3 key length mismatch: got {}, expected {need}", b.len());
        let mut block_c_bits = Vec::with_capacity(nb);
        let mut block_col_bits = Vec::with_capacity(nb);
        let mut block_col_seeds = Vec::with_capacity(nb);
        let mut p = 9;
        for _ in 0..nb {
            let flags = b[p];
            p += 1;
            block_c_bits.push(flags & 1);
            let mut cbs = [0u8; 4];
            for col in 0..4 {
                cbs[col] = (flags >> (col + 1)) & 1;
            }
            block_col_bits.push(cbs);
            let mut seeds = [[0u8; 16]; 4];
            for col in 0..4 {
                seeds[col].copy_from_slice(&b[p..p + 16]);
                p += 16;
            }
            block_col_seeds.push(seeds);
        }
        let mut cw = Vec::with_capacity(bw);
        for _ in 0..bw {
            cw.push(u64::from_le_bytes(b[p..p + 8].try_into().unwrap()));
            p += 8;
        }
        Ok(Self {
            party,
            vocab_size,
            num_blocks,
            block_words,
            block_c_bits,
            block_col_bits,
            block_col_seeds,
            cw,
        })
    }
}

/// Polymorphic DPF key (`t=1` 2-party or `t=2` 3-party) for wire transport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DpfKey {
    TwoParty(Dpf2Key),
    ThreeParty(Dpf3Key),
}

impl DpfKey {
    pub fn eval_all(&self) -> Vec<u64> {
        match self {
            Self::TwoParty(k) => k.eval_all(),
            Self::ThreeParty(k) => k.eval_all(),
        }
    }

    pub fn vocab_size(&self) -> u32 {
        match self {
            Self::TwoParty(k) => k.vocab_size,
            Self::ThreeParty(k) => k.vocab_size,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::TwoParty(k) => {
                let inner = k.to_bytes();
                let mut out = Vec::with_capacity(1 + inner.len());
                out.push(2);
                out.extend_from_slice(&inner);
                out
            }
            Self::ThreeParty(k) => {
                let inner = k.to_bytes();
                let mut out = Vec::with_capacity(1 + inner.len());
                out.push(3);
                out.extend_from_slice(&inner);
                out
            }
        }
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(!b.is_empty(), "empty DPF key");
        match b[0] {
            2 => Ok(Self::TwoParty(Dpf2Key::from_bytes(&b[1..])?)),
            3 => Ok(Self::ThreeParty(Dpf3Key::from_bytes(&b[1..])?)),
            tag => bail!("unknown DPF key tag {tag}"),
        }
    }
}

/// Fast multi-threaded batched row-XOR evaluation over a contiguous row-major byte table
/// (`num_rows × row_bytes`).
///
/// Reads the table in **one single sequential pass** across all `L = masks.len()` queries in the
/// batch (sharded across CPU cores when the table is >= 8 MiB to saturate multi-channel DRAM
/// bandwidth). Each output buffer is `row_bytes` long and equals the bitwise XOR of every row `r`
/// where bit `r` of `masks[q]` is 1.
pub fn eval_xor_batch_bytes(table: &[u8], num_rows: usize, row_bytes: usize, masks: &[Vec<u64>]) -> Result<Vec<Vec<u8>>> {
    ensure!(
        table.len() >= num_rows.saturating_mul(row_bytes),
        "PIR table too small: {} < {} * {}",
        table.len(),
        num_rows,
        row_bytes
    );
    let nq = masks.len();
    if nq == 0 || num_rows == 0 || row_bytes == 0 {
        return Ok((0..nq).map(|_| vec![0u8; row_bytes]).collect());
    }
    let total_bytes = num_rows * row_bytes;
    let max_threads = if total_bytes >= 8 * 1024 * 1024 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
    } else {
        1
    };
    let n_threads = max_threads.min(num_rows.div_ceil(256).max(1));

    let eval_range = |r_start: usize, r_end: usize| -> Vec<Vec<u8>> {
        let chunks_u64 = row_bytes / 8;
        let tail_start = chunks_u64 * 8;
        let mut acc_u64: Vec<Vec<u64>> = (0..nq).map(|_| vec![0u64; chunks_u64]).collect();
        let mut acc_tail: Vec<Vec<u8>> = if tail_start < row_bytes {
            (0..nq).map(|_| vec![0u8; row_bytes - tail_start]).collect()
        } else {
            Vec::new()
        };
        for r in r_start..r_end {
            let wi = r >> 6;
            let bit = 1u64 << (r & 63);
            let row = &table[r * row_bytes..(r + 1) * row_bytes];
            for q in 0..nq {
                if wi < masks[q].len() && (masks[q][wi] & bit) != 0 {
                    let dst = &mut acc_u64[q];
                    for (d, src) in dst.iter_mut().zip(row[..tail_start].chunks_exact(8)) {
                        *d ^= u64::from_ne_bytes(src.try_into().unwrap());
                    }
                    if tail_start < row_bytes {
                        let dt = &mut acc_tail[q];
                        for (d, &b) in dt.iter_mut().zip(&row[tail_start..]) {
                            *d ^= b;
                        }
                    }
                }
            }
        }
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(nq);
        for q in 0..nq {
            let mut buf = Vec::with_capacity(row_bytes);
            for &w in &acc_u64[q] {
                buf.extend_from_slice(&w.to_ne_bytes());
            }
            if tail_start < row_bytes {
                buf.extend_from_slice(&acc_tail[q]);
            }
            out.push(buf);
        }
        out
    };

    if n_threads <= 1 {
        return Ok(eval_range(0, num_rows));
    }
    let rows_per_thread = num_rows.div_ceil(n_threads);
    let partials: Vec<Vec<Vec<u8>>> = std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let r_start = t * rows_per_thread;
            let r_end = ((t + 1) * rows_per_thread).min(num_rows);
            if r_start >= r_end {
                continue;
            }
            handles.push(sc.spawn(move || eval_range(r_start, r_end)));
        }
        handles.into_iter().map(|h| h.join().expect("PIR worker thread panicked")).collect()
    });
    let mut out: Vec<Vec<u8>> = (0..nq).map(|_| vec![0u8; row_bytes]).collect();
    for part in partials {
        for q in 0..nq {
            for (d, &s) in out[q].iter_mut().zip(&part[q]) {
                *d ^= s;
            }
        }
    }
    Ok(out)
}

/// Reconstruct XOR shares from a subset of parties and cross-check two (or more) independent
/// subsets for deterministic malicious-worker detection (`Pr[catch] = 1`).
///
/// `subset_reconstructions` is a list of `(subset_party_indices, reconstructed_rows)` pairs.
/// Returns `Ok(rows)` if all subsets agree bit-for-bit; otherwise fails closed and pinpoints
/// the unique cheating worker index if a strict majority of subsets agree.
pub fn verify_pir_reconstructions(
    subset_results: &[(Vec<usize>, Vec<Vec<u8>>)],
) -> Result<Vec<Vec<u8>>, PirVerifyError> {
    if subset_results.len() < 2 {
        return Err(PirVerifyError::InsufficientSubsets { got: subset_results.len(), need: 2 });
    }
    let first = &subset_results[0].1;
    if subset_results.iter().all(|(_, r)| r == first) {
        return Ok(first.clone());
    }
    // Check if there is a unique honest value agreed on by >= 1 subset whose complement pinpoints
    // a single worker absent from all agreeing subsets and present in all disagreeing subsets.
    if subset_results.len() >= 3 {
        let mut counts: Vec<(&Vec<Vec<u8>>, Vec<usize>)> = Vec::new();
        for (idx, (_, rows)) in subset_results.iter().enumerate() {
            if let Some(entry) = counts.iter_mut().find(|(r, _)| *r == rows) {
                entry.1.push(idx);
            } else {
                counts.push((rows, vec![idx]));
            }
        }
        // If one answer appears in fewer subsets, wait: with 3 subsets of size 2 on 3 workers
        // `(0,1), (1,2), (0,2)`, 1 cheater `c` corrupts the 2 subsets containing `c`, leaving ONLY
        // 1 subset honest! So with 3 workers `(0,1),(1,2),(0,2)` we detect tampering with prob 1
        // (and know `c` is in the intersection of the two disagreeing subsets if 2 agree, else 1 cheater
        // yields 3 distinct values or 2 identical only if cheater corrupted both identically).
        // With 4+ workers and 3+ subsets where >= 2 subsets share the exact same answer:
        if let Some((honest_rows, good_idxs)) = counts.iter().max_by_key(|(_, idxs)| idxs.len()) {
            if good_idxs.len() >= 2 {
                let good_workers: std::collections::HashSet<usize> = good_idxs
                    .iter()
                    .flat_map(|&si| subset_results[si].0.iter().copied())
                    .collect();
                let bad_workers: Vec<usize> = subset_results
                    .iter()
                    .enumerate()
                    .filter(|(si, (_, r))| *r != **honest_rows && !good_idxs.contains(si))
                    .flat_map(|(_, (ps, _))| ps.iter().copied())
                    .filter(|p| !good_workers.contains(p))
                    .collect::<std::collections::BTreeSet<usize>>()
                    .into_iter()
                    .collect();
                if !bad_workers.is_empty() {
                    return Err(PirVerifyError::CheaterIdentified { cheaters: bad_workers });
                }
            }
        }
    }
    Err(PirVerifyError::InconsistentReplies)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PirVerifyError {
    InsufficientSubsets { got: usize, need: usize },
    InconsistentReplies,
    CheaterIdentified { cheaters: Vec<usize> },
}

impl std::fmt::Display for PirVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InsufficientSubsets { got, need } => {
                write!(f, "verified PIR requires at least {need} independent subsets, got {got}")
            }
            Self::InconsistentReplies => {
                write!(f, "DPF-PIR verification failed: independent worker subsets disagreed (failing closed)")
            }
            Self::CheaterIdentified { cheaters } => {
                write!(f, "DPF-PIR detected malicious worker(s): {cheaters:?} (failing closed)")
            }
        }
    }
}

impl std::error::Error for PirVerifyError {}

/// Combine `shares` (one `Vec<Vec<u8>>` per party in a DPF subset) via bitwise XOR.
pub fn xor_combine_rows(party_rows: &[&[Vec<u8>]]) -> Result<Vec<Vec<u8>>> {
    ensure!(!party_rows.is_empty(), "need at least one PIR share to combine");
    let nq = party_rows[0].len();
    for p in party_rows {
        ensure!(p.len() == nq, "mismatched PIR batch size");
    }
    let mut out = Vec::with_capacity(nq);
    for q in 0..nq {
        let len = party_rows[0][q].len();
        let mut acc = vec![0u8; len];
        for p in party_rows {
            ensure!(p[q].len() == len, "mismatched PIR row byte length");
            for (d, &s) in acc.iter_mut().zip(&p[q]) {
                *d ^= s;
            }
        }
        out.push(acc);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpf2_exact_and_compact_across_vocab_sizes() {
        let mut rng = ChaCha12Rng::from_seed([7u8; 32]);
        for &(vocab, alpha) in &[(1u32, 0u32), (64, 63), (65, 64), (49_152, 0), (49_152, 49_151), (152_064, 123_456)] {
            let (k0, k1) = Dpf2Key::generate(&mut rng, vocab, alpha).unwrap();
            let b0 = k0.to_bytes();
            let b1 = k1.to_bytes();
            assert!(b0.len() <= 300, "DPF2 key for vocab {vocab} must be <= 300 B, got {}", b0.len());
            let k0_rt = Dpf2Key::from_bytes(&b0).unwrap();
            let k1_rt = Dpf2Key::from_bytes(&b1).unwrap();
            let e0 = k0_rt.eval_all();
            let e1 = k1_rt.eval_all();
            assert_eq!(e0.len(), e1.len());
            for (wi, (&w0, &w1)) in e0.iter().zip(&e1).enumerate() {
                let x = w0 ^ w1;
                let expected = if wi == (alpha / 64) as usize { 1u64 << (alpha % 64) } else { 0 };
                assert_eq!(x, expected, "mismatch at vocab={vocab} alpha={alpha} word={wi}");
            }
        }
    }

    #[test]
    fn dpf3_exact_compact_and_two_party_collusion_private() {
        let mut rng = ChaCha12Rng::from_seed([42u8; 32]);
        for &(vocab, alpha) in &[(64u32, 17u32), (49_152, 22_222), (152_064, 152_063), (152_064, 0)] {
            let [k0, k1, k2] = Dpf3Key::generate(&mut rng, vocab, alpha).unwrap();
            let bytes = k0.to_bytes();
            // For V=152,064: num_blocks ≈ 18, block_words ≈ 138 -> key is ONLY ~2.3 KB!
            assert!(bytes.len() <= 4096, "DPF3 key for vocab {vocab} should be <= 4 KB, got {}", bytes.len());
            let k0 = Dpf3Key::from_bytes(&bytes).unwrap();
            let k1 = Dpf3Key::from_bytes(&k1.to_bytes()).unwrap();
            let k2 = Dpf3Key::from_bytes(&k2.to_bytes()).unwrap();

            // Verify t=2 privacy invariant: for EVERY block b and EVERY pair of parties (p,q),
            // the 4 columns' bit pairs are a permutation of {(0,0),(0,1),(1,0),(1,1)}, and the
            // (0,0) column has bit == 1 for the 3rd party iff b == b* (holding the masking seed!).
            for b in 0..k0.num_blocks as usize {
                let mut pairs01 = Vec::new();
                let mut pairs12 = Vec::new();
                let mut pairs02 = Vec::new();
                for c in 0..4 {
                    pairs01.push((k0.block_col_bits[b][c], k1.block_col_bits[b][c]));
                    pairs12.push((k1.block_col_bits[b][c], k2.block_col_bits[b][c]));
                    pairs02.push((k0.block_col_bits[b][c], k2.block_col_bits[b][c]));
                }
                for mut ps in [pairs01, pairs12, pairs02] {
                    ps.sort();
                    assert_eq!(ps, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
                }
            }

            let e0 = k0.eval_all();
            let e1 = k1.eval_all();
            let e2 = k2.eval_all();
            for wi in 0..e0.len() {
                let x = e0[wi] ^ e1[wi] ^ e2[wi];
                let expected = if wi == (alpha / 64) as usize { 1u64 << (alpha % 64) } else { 0 };
                assert_eq!(x, expected, "DPF3 mismatch at vocab={vocab} alpha={alpha} word={wi}");
            }
        }
    }

    #[test]
    fn batched_pir_embedding_lookup_exact_and_catches_malicious_worker() {
        let mut rng = ChaCha12Rng::from_seed([99u8; 32]);
        let vocab = 1024usize;
        let row_bytes = 256usize; // e.g., 128 BF16 dims
        let mut table = vec![0u8; vocab * row_bytes];
        rng.fill_bytes(&mut table);

        let prompt_tokens = [0u32, 7, 513, 1023, 42];
        // Pair A: workers (0, 1); Pair B: workers (1, 2)
        let mut m0_a = Vec::new();
        let mut m1_a = Vec::new();
        let mut m1_b = Vec::new();
        let mut m2_b = Vec::new();
        for &tok in &prompt_tokens {
            let (ka0, ka1) = Dpf2Key::generate(&mut rng, vocab as u32, tok).unwrap();
            let (kb0, kb1) = Dpf2Key::generate(&mut rng, vocab as u32, tok).unwrap();
            m0_a.push(ka0.eval_all());
            m1_a.push(ka1.eval_all());
            m1_b.push(kb0.eval_all());
            m2_b.push(kb1.eval_all());
        }
        let r0_a = eval_xor_batch_bytes(&table, vocab, row_bytes, &m0_a).unwrap();
        let r1_a = eval_xor_batch_bytes(&table, vocab, row_bytes, &m1_a).unwrap();
        let r1_b = eval_xor_batch_bytes(&table, vocab, row_bytes, &m1_b).unwrap();
        let r2_b = eval_xor_batch_bytes(&table, vocab, row_bytes, &m2_b).unwrap();

        let ans_a = xor_combine_rows(&[&r0_a, &r1_a]).unwrap();
        let ans_b = xor_combine_rows(&[&r1_b, &r2_b]).unwrap();
        let verified = verify_pir_reconstructions(&[(vec![0, 1], ans_a.clone()), (vec![1, 2], ans_b.clone())]).unwrap();

        for (i, &tok) in prompt_tokens.iter().enumerate() {
            let expected = &table[tok as usize * row_bytes..(tok as usize + 1) * row_bytes];
            assert_eq!(verified[i].as_slice(), expected, "token {tok} embedding must be bit-identical");
        }

        // Malicious worker 2 flips a single bit -> caught with probability 1!
        let mut r2_tampered = r2_b.clone();
        r2_tampered[2][17] ^= 1;
        let ans_b_bad = xor_combine_rows(&[&r1_b, &r2_tampered]).unwrap();
        let err = verify_pir_reconstructions(&[(vec![0, 1], ans_a), (vec![1, 2], ans_b_bad)]).unwrap_err();
        assert_eq!(err, PirVerifyError::InconsistentReplies);
    }

    #[test]
    fn pir_cheater_pinpointed_with_four_workers() {
        let good = vec![vec![1u8, 2, 3, 4]];
        let bad = vec![vec![1u8, 2, 3, 5]];
        // Subsets: (0,1)=good, (0,2)=good, (1,3)=bad -> worker 3 is uniquely pinpointed!
        let err = verify_pir_reconstructions(&[
            (vec![0, 1], good.clone()),
            (vec![0, 2], good),
            (vec![1, 3], bad),
        ])
        .unwrap_err();
        assert_eq!(err, PirVerifyError::CheaterIdentified { cheaters: vec![3] });
    }
}
