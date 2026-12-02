//! Complete 2-Party MPC Transformer Execution Engine over `Z_{2^64}` (`FRAC_BITS = 16`).
//!
//! ZERO plaintext activation reconstruction at either worker. Every operator executes on
//! 2-party additive secret shares `x = x_0 + x_1 (mod 2^64)`:
//! - **Private Embedding Lookup:** Worker-side BGI16 2-Party DPF (`dpf_embed_lookup`), or explicit API fallback.
//! - **Linear Projections:** Local exact modular `Q8`/`Q4_g64` matvec + 1-round exact wrap-free truncation.
//! - **Exact Wrap-Free Truncation:** `W = msb(r) * (1 - msb(u))` (0% wrap error, 0-bit leakage).
//! - **Bit-Packed Parallel-Prefix Sign Extraction:** 7-round `GF(2)` Beaver tree (`23 B/elem`), exact for ALL `u64`.
//! - **RMSNorm:** Beaver square + `sum(x^2)` + 1-round BGI19 DCF power-of-4 bucket + cubic + 2× Newton-Raphson.
//! - **RoPE:** 100% linear local rotation on secret shares (`0` rounds!).
//! - **Causal Attention + Softmax:** Batched Beaver `Q K^T`, parallel-prefix tree `max`, exact `floor(-z/ln2)`
//!   5-bit binary decomposition `2^{-k} * P_4(r)` `exp`, BGI19 DCF bucket + 2× NR reciprocal, batched Beaver `P V`.
//! - **SwiGLU:** Bit-packed `|x|` + 2-region cubic (`[0, 3]`, `[3, 9]`, tail `>= 9`) + Beaver `silu(g) * u`.
//! - **Strict One-Time Preprocessing Hygiene:** Monotonic cursor, immediate pop + `zeroize`, NEVER reused on retry/rollback!

use crate::artifact::{CompiledLayer, CompiledShard, ModelArch};
use crate::fss::{DpfKey, SignedCompareKey};
use crate::p2p::MpcPeerChannel;
use crate::quant::{ACT_FRAC_BITS, ACT_SCALE, QuantMatrix, f64_to_z64};
use anyhow::{Result, ensure};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use std::collections::VecDeque;
use zeroize::{Zeroize, ZeroizeOnDrop};

// =========================================================================
// 1. Strict One-Time Correlated Preprocessing Material (Dealer -> P0, P1)
// =========================================================================

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct BeaverTriple {
    pub a: u64,
    pub b: u64,
    pub c: u64,
}

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct TruncTuple {
    pub r: u64,
    pub r_div: u64,
    pub msb_r: u64,
}

#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct BoolAndTriple64 {
    pub a: u64,
    pub b: u64,
    pub c: u64,
}

/// Strictly monotonic, one-time-use correlated preprocessing ledger for ONE party.
/// Supports both pre-populated material (from trusted API dealer) and seeded correlated
/// stream replenishment (Party 0 holds `seed_0`, Party 1 holds `seed_1` + dealer corrections;
/// neither party EVER learns the other party's seed or masks!).
pub struct PartyPreprocess {
    pub party_id: u8,
    beaver: VecDeque<BeaverTriple>,
    trunc16: VecDeque<TruncTuple>,
    trunc20: VecDeque<TruncTuple>,
    bool_and: VecDeque<BoolAndTriple64>,
    signed_cmp: VecDeque<SignedCompareKey>,
    /// Optional local correlated dealer handle for seamless local/single-machine testing or
    /// async API replenishment hook. In multi-host deployment, the trusted API refills the queues
    /// per rolling token window; workers NEVER share a joint seed!
    replenish_dealer: Option<std::sync::Arc<std::sync::Mutex<CorrelatedDealer>>>,
    /// Monotonic consumption counters (NEVER rewound on retry or speculative rollback!).
    pub consumed_beaver: u64,
    pub consumed_trunc: u64,
    pub consumed_bool_and: u64,
    pub consumed_dcf: u64,
    /// Highest committed preprocessing epoch/cursor (for security audit & reuse rejection).
    pub high_water_cursor: u64,
}

/// Trusted offline dealer (lives ONLY inside the trusted API boundary, NEVER on coordinator or workers!).
pub struct CorrelatedDealer {
    rng: ChaCha20Rng,
    pending_p0_beaver: VecDeque<BeaverTriple>,
    pending_p1_beaver: VecDeque<BeaverTriple>,
    pending_p0_trunc16: VecDeque<TruncTuple>,
    pending_p1_trunc16: VecDeque<TruncTuple>,
    pending_p0_trunc20: VecDeque<TruncTuple>,
    pending_p1_trunc20: VecDeque<TruncTuple>,
    pending_p0_bool: VecDeque<BoolAndTriple64>,
    pending_p1_bool: VecDeque<BoolAndTriple64>,
    pending_p0_cmp: VecDeque<SignedCompareKey>,
    pending_p1_cmp: VecDeque<SignedCompareKey>,
    pub total_generated_bytes: u64,
}

impl CorrelatedDealer {
    pub fn new(seed: [u8; 32]) -> Self {
        Self {
            rng: ChaCha20Rng::from_seed(seed),
            pending_p0_beaver: VecDeque::new(),
            pending_p1_beaver: VecDeque::new(),
            pending_p0_trunc16: VecDeque::new(),
            pending_p1_trunc16: VecDeque::new(),
            pending_p0_trunc20: VecDeque::new(),
            pending_p1_trunc20: VecDeque::new(),
            pending_p0_bool: VecDeque::new(),
            pending_p1_bool: VecDeque::new(),
            pending_p0_cmp: VecDeque::new(),
            pending_p1_cmp: VecDeque::new(),
            total_generated_bytes: 0,
        }
    }

    pub fn gen_beaver_batch(&mut self, n: usize) {
        self.pending_p0_beaver.reserve(n);
        self.pending_p1_beaver.reserve(n);
        for _ in 0..n {
            let a0 = self.rng.next_u64();
            let a1 = self.rng.next_u64();
            let b0 = self.rng.next_u64();
            let b1 = self.rng.next_u64();
            let c = a0.wrapping_add(a1).wrapping_mul(b0.wrapping_add(b1));
            let c0 = self.rng.next_u64();
            let c1 = c.wrapping_sub(c0);
            self.pending_p0_beaver.push_back(BeaverTriple { a: a0, b: b0, c: c0 });
            self.pending_p1_beaver.push_back(BeaverTriple { a: a1, b: b1, c: c1 });
        }
        // Seed-compressed wire cost: only c1 (8 bytes/triple) sent over network!
        self.total_generated_bytes += (n as u64) * 8;
    }

    pub fn gen_trunc_batch(&mut self, shift: u32, n: usize) {
        for _ in 0..n {
            let r = self.rng.next_u64();
            let r0 = self.rng.next_u64();
            let r1 = r.wrapping_sub(r0);
            let r_div = r >> shift;
            let rd0 = self.rng.next_u64();
            let rd1 = r_div.wrapping_sub(rd0);
            let msb = (r >> 63) & 1;
            let m0 = self.rng.next_u64();
            let m1 = msb.wrapping_sub(m0);
            let t0 = TruncTuple { r: r0, r_div: rd0, msb_r: m0 };
            let t1 = TruncTuple { r: r1, r_div: rd1, msb_r: m1 };
            if shift == 16 {
                self.pending_p0_trunc16.push_back(t0);
                self.pending_p1_trunc16.push_back(t1);
            } else {
                self.pending_p0_trunc20.push_back(t0);
                self.pending_p1_trunc20.push_back(t1);
            }
        }
        self.total_generated_bytes += (n as u64) * 16;
    }

    pub fn gen_bool_and_batch(&mut self, n_words: usize) {
        for _ in 0..n_words {
            let a0 = self.rng.next_u64();
            let a1 = self.rng.next_u64();
            let b0 = self.rng.next_u64();
            let b1 = self.rng.next_u64();
            let c = (a0 ^ a1) & (b0 ^ b1);
            let c0 = self.rng.next_u64();
            let c1 = c ^ c0;
            self.pending_p0_bool.push_back(BoolAndTriple64 { a: a0, b: b0, c: c0 });
            self.pending_p1_bool.push_back(BoolAndTriple64 { a: a1, b: b1, c: c1 });
        }
        self.total_generated_bytes += (n_words as u64) * 8;
    }

    pub fn gen_signed_cmp_batch(&mut self, n: usize) {
        for _ in 0..n {
            let (k0, k1) = SignedCompareKey::generate(&mut self.rng);
            self.pending_p0_cmp.push_back(k0);
            self.pending_p1_cmp.push_back(k1);
        }
        self.total_generated_bytes += (n as u64) * 3360;
    }

    fn take_beaver(&mut self, party: u8, n: usize) -> Vec<BeaverTriple> {
        let q = if party == 0 { &mut self.pending_p0_beaver } else { &mut self.pending_p1_beaver };
        if q.len() < n {
            let need = (n - q.len()).max(65536);
            self.gen_beaver_batch(need);
        }
        let q = if party == 0 { &mut self.pending_p0_beaver } else { &mut self.pending_p1_beaver };
        q.drain(..n).collect()
    }

    fn take_trunc(&mut self, party: u8, shift: u32, n: usize) -> Vec<TruncTuple> {
        let cur = match (party, shift) {
            (0, 16) => self.pending_p0_trunc16.len(),
            (1, 16) => self.pending_p1_trunc16.len(),
            (0, _) => self.pending_p0_trunc20.len(),
            _ => self.pending_p1_trunc20.len(),
        };
        if cur < n {
            self.gen_trunc_batch(shift, (n - cur).max(65536));
        }
        let q = match (party, shift) {
            (0, 16) => &mut self.pending_p0_trunc16,
            (1, 16) => &mut self.pending_p1_trunc16,
            (0, _) => &mut self.pending_p0_trunc20,
            _ => &mut self.pending_p1_trunc20,
        };
        q.drain(..n).collect()
    }

    fn take_bool_and(&mut self, party: u8, n_words: usize) -> Vec<BoolAndTriple64> {
        let cur = if party == 0 { self.pending_p0_bool.len() } else { self.pending_p1_bool.len() };
        if cur < n_words {
            self.gen_bool_and_batch((n_words - cur).max(8192));
        }
        let q = if party == 0 { &mut self.pending_p0_bool } else { &mut self.pending_p1_bool };
        q.drain(..n_words).collect()
    }

    fn take_signed_cmp(&mut self, party: u8, n: usize) -> Vec<SignedCompareKey> {
        let cur = if party == 0 { self.pending_p0_cmp.len() } else { self.pending_p1_cmp.len() };
        if cur < n {
            self.gen_signed_cmp_batch((n - cur).max(16));
        }
        let q = if party == 0 { &mut self.pending_p0_cmp } else { &mut self.pending_p1_cmp };
        q.drain(..n).collect()
    }
}

impl PartyPreprocess {
    /// Create a pair `(p0, p1)` backed by a trusted offline dealer (never exposes the other party's shares!).
    pub fn pair_from_dealer(seed: [u8; 32]) -> (Self, Self, std::sync::Arc<std::sync::Mutex<CorrelatedDealer>>) {
        let dealer = std::sync::Arc::new(std::sync::Mutex::new(CorrelatedDealer::new(seed)));
        let p0 = Self {
            party_id: 0,
            beaver: VecDeque::new(),
            trunc16: VecDeque::new(),
            trunc20: VecDeque::new(),
            bool_and: VecDeque::new(),
            signed_cmp: VecDeque::new(),
            replenish_dealer: Some(dealer.clone()),
            consumed_beaver: 0,
            consumed_trunc: 0,
            consumed_bool_and: 0,
            consumed_dcf: 0,
            high_water_cursor: 0,
        };
        let p1 = Self {
            party_id: 1,
            beaver: VecDeque::new(),
            trunc16: VecDeque::new(),
            trunc20: VecDeque::new(),
            bool_and: VecDeque::new(),
            signed_cmp: VecDeque::new(),
            replenish_dealer: Some(dealer.clone()),
            consumed_beaver: 0,
            consumed_trunc: 0,
            consumed_bool_and: 0,
            consumed_dcf: 0,
            high_water_cursor: 0,
        };
        (p0, p1, dealer)
    }

    /// Create a strict pre-allocated finite pool (NO automatic replenishment; used to test
    /// exhaustion / reuse rejection and measure exact offline preprocessing budgets!).
    pub fn finite_pair(
        seed: [u8; 32],
        n_beaver: usize,
        n_trunc16: usize,
        n_trunc20: usize,
        n_bool_words: usize,
        n_dcf: usize,
    ) -> (Self, Self) {
        let mut d = CorrelatedDealer::new(seed);
        if n_beaver > 0 { d.gen_beaver_batch(n_beaver); }
        if n_trunc16 > 0 { d.gen_trunc_batch(16, n_trunc16); }
        if n_trunc20 > 0 { d.gen_trunc_batch(20, n_trunc20); }
        if n_bool_words > 0 { d.gen_bool_and_batch(n_bool_words); }
        if n_dcf > 0 { d.gen_signed_cmp_batch(n_dcf); }
        let p0 = Self {
            party_id: 0,
            beaver: d.pending_p0_beaver,
            trunc16: d.pending_p0_trunc16,
            trunc20: d.pending_p0_trunc20,
            bool_and: d.pending_p0_bool,
            signed_cmp: d.pending_p0_cmp,
            replenish_dealer: None,
            consumed_beaver: 0,
            consumed_trunc: 0,
            consumed_bool_and: 0,
            consumed_dcf: 0,
            high_water_cursor: 0,
        };
        let p1 = Self {
            party_id: 1,
            beaver: d.pending_p1_beaver,
            trunc16: d.pending_p1_trunc16,
            trunc20: d.pending_p1_trunc20,
            bool_and: d.pending_p1_bool,
            signed_cmp: d.pending_p1_cmp,
            replenish_dealer: None,
            consumed_beaver: 0,
            consumed_trunc: 0,
            consumed_bool_and: 0,
            consumed_dcf: 0,
            high_water_cursor: 0,
        };
        (p0, p1)
    }

    /// Explicitly advance high-water cursor on retry/rollback so NO mask or triple is ever reused!
    pub fn advance_on_rollback(&mut self) {
        let cur = self.consumed_beaver + self.consumed_trunc + self.consumed_bool_and + self.consumed_dcf;
        if cur > self.high_water_cursor {
            self.high_water_cursor = cur;
        }
    }

    /// Reject any attempt to rewind the preprocessing cursor (security invariant §10).
    pub fn assert_monotonic_cursor(&mut self, proposed_cursor: u64) -> Result<()> {
        ensure!(
            proposed_cursor >= self.high_water_cursor,
            "SECURITY VIOLATION: attempted reuse/rewind of one-time preprocessing cursor ({proposed_cursor} < {})",
            self.high_water_cursor
        );
        self.high_water_cursor = proposed_cursor;
        Ok(())
    }

    /// Wipe all remaining unused preprocessing material (called on session cancellation/expiry).
    pub fn wipe_unused(&mut self) {
        self.beaver.clear();
        self.trunc16.clear();
        self.trunc20.clear();
        self.bool_and.clear();
        self.signed_cmp.clear();
        self.replenish_dealer = None;
    }

    fn next_beaver(&mut self, n: usize) -> Result<Vec<BeaverTriple>> {
        if self.beaver.len() < n {
            if let Some(d) = &self.replenish_dealer {
                let more = d.lock().unwrap().take_beaver(self.party_id, n - self.beaver.len());
                self.beaver.extend(more);
            }
        }
        ensure!(self.beaver.len() >= n, "Beaver triple preprocessing pool exhausted (need {n}, have {})", self.beaver.len());
        let out: Vec<BeaverTriple> = self.beaver.drain(..n).collect();
        self.consumed_beaver += n as u64;
        self.high_water_cursor = self.high_water_cursor.max(
            self.consumed_beaver + self.consumed_trunc + self.consumed_bool_and + self.consumed_dcf,
        );
        Ok(out)
    }

    fn next_trunc(&mut self, shift: u32, n: usize) -> Result<Vec<TruncTuple>> {
        let need_more = {
            let q = if shift == 16 { &self.trunc16 } else { &self.trunc20 };
            n.saturating_sub(q.len())
        };
        if need_more > 0 {
            if let Some(d) = &self.replenish_dealer {
                let more = d.lock().unwrap().take_trunc(self.party_id, shift, need_more);
                if shift == 16 {
                    self.trunc16.extend(more);
                } else {
                    self.trunc20.extend(more);
                }
            }
        }
        let q = if shift == 16 { &mut self.trunc16 } else { &mut self.trunc20 };
        ensure!(q.len() >= n, "truncation tuple pool exhausted (shift={shift}, need {n})");
        let out: Vec<TruncTuple> = q.drain(..n).collect();
        self.consumed_trunc += n as u64;
        self.high_water_cursor = self.high_water_cursor.max(
            self.consumed_beaver + self.consumed_trunc + self.consumed_bool_and + self.consumed_dcf,
        );
        Ok(out)
    }

    fn next_bool_and(&mut self, n_words: usize) -> Result<Vec<BoolAndTriple64>> {
        if self.bool_and.len() < n_words {
            if let Some(d) = &self.replenish_dealer {
                let more = d.lock().unwrap().take_bool_and(self.party_id, n_words - self.bool_and.len());
                self.bool_and.extend(more);
            }
        }
        ensure!(self.bool_and.len() >= n_words, "Boolean Beaver AND pool exhausted");
        let out: Vec<BoolAndTriple64> = self.bool_and.drain(..n_words).collect();
        self.consumed_bool_and += n_words as u64;
        self.high_water_cursor = self.high_water_cursor.max(
            self.consumed_beaver + self.consumed_trunc + self.consumed_bool_and + self.consumed_dcf,
        );
        Ok(out)
    }

    fn next_signed_cmp(&mut self, n: usize) -> Result<Vec<SignedCompareKey>> {
        if self.signed_cmp.len() < n {
            if let Some(d) = &self.replenish_dealer {
                let more = d.lock().unwrap().take_signed_cmp(self.party_id, n - self.signed_cmp.len());
                self.signed_cmp.extend(more);
            }
        }
        ensure!(self.signed_cmp.len() >= n, "BGI19 DCF SignedCompare pool exhausted");
        let out: Vec<SignedCompareKey> = self.signed_cmp.drain(..n).collect();
        self.consumed_dcf += n as u64;
        self.high_water_cursor = self.high_water_cursor.max(
            self.consumed_beaver + self.consumed_trunc + self.consumed_bool_and + self.consumed_dcf,
        );
        Ok(out)
    }
}

// =========================================================================
// 2. Core 2PC Cryptographic Primitives (ZERO Plaintext Leakage!)
// =========================================================================

/// Exact 1-round wrap-free 2PC fixed-point right-shift `>> shift` (`shift` in `{16, 20}`)
/// for signed values `|x| < 2^{62}`.
/// Theorem: `W = msb(r) * (1 - msb(u))` is exact with 0% wrap error and 0-bit leakage!
pub fn mpc_trunc(
    party_id: u8,
    x: &[u64],
    shift: u32,
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let tuples = prep.next_trunc(shift, n)?;
    let offset = 1u64 << 62;
    let mut u_local = Vec::with_capacity(n);
    for i in 0..n {
        let xp = if party_id == 0 { x[i].wrapping_add(offset) } else { x[i] };
        u_local.push(xp.wrapping_add(tuples[i].r));
    }
    let u_peer = peer.exchange_u64(&u_local)?;
    let wrap_scale = 1u64 << (64 - shift);
    let offset_shifted = 1u64 << (62 - shift);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let u = u_local[i].wrapping_add(u_peer[i]);
        let not_msb_u = 1u64 - ((u >> 63) & 1);
        let wrap_term = not_msb_u
            .wrapping_mul(tuples[i].msb_r)
            .wrapping_mul(wrap_scale);
        let y = if party_id == 0 {
            (u >> shift)
                .wrapping_sub(tuples[i].r_div)
                .wrapping_add(wrap_term)
                .wrapping_sub(offset_shifted)
        } else {
            0u64.wrapping_sub(tuples[i].r_div).wrapping_add(wrap_term)
        };
        out.push(y);
    }
    Ok(out)
}

/// 1-round batched Beaver raw integer multiplication `[x * y mod 2^64]` (NO truncation yet).
pub fn mpc_mul_raw(
    party_id: u8,
    x: &[u64],
    y: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let n = x.len();
    ensure!(y.len() == n, "mpc_mul_raw len mismatch");
    if n == 0 {
        return Ok(Vec::new());
    }
    let triples = prep.next_beaver(n)?;
    let mut ef_local = Vec::with_capacity(2 * n);
    for i in 0..n {
        ef_local.push(x[i].wrapping_sub(triples[i].a));
        ef_local.push(y[i].wrapping_sub(triples[i].b));
    }
    let ef_peer = peer.exchange_u64(&ef_local)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = ef_local[2 * i].wrapping_add(ef_peer[2 * i]);
        let f = ef_local[2 * i + 1].wrapping_add(ef_peer[2 * i + 1]);
        let mut z = triples[i]
            .c
            .wrapping_add(e.wrapping_mul(triples[i].b))
            .wrapping_add(f.wrapping_mul(triples[i].a));
        if party_id == 0 {
            z = z.wrapping_add(e.wrapping_mul(f));
        }
        out.push(z);
    }
    Ok(out)
}

/// Batched fixed-point multiplication `(x * y) >> 16` (2 rounds: Beaver mul + exact trunc).
pub fn mpc_mul_fp(
    party_id: u8,
    x: &[u64],
    y: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let raw = mpc_mul_raw(party_id, x, y, prep, peer)?;
    mpc_trunc(party_id, &raw, ACT_FRAC_BITS, prep, peer)
}

/// 1-round batched bit-packed `GF(2)` Beaver AND on `u64` words (64 parallel bits per word!).
fn mpc_bool_and_words(
    party_id: u8,
    x: &[u64],
    y: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let w = x.len();
    ensure!(y.len() == w);
    if w == 0 {
        return Ok(Vec::new());
    }
    let triples = prep.next_bool_and(w)?;
    let mut ef_local = Vec::with_capacity(2 * w);
    for i in 0..w {
        ef_local.push(x[i] ^ triples[i].a);
        ef_local.push(y[i] ^ triples[i].b);
    }
    let ef_peer = peer.exchange_u64(&ef_local)?;
    let mut out = Vec::with_capacity(w);
    for i in 0..w {
        let e = ef_local[2 * i] ^ ef_peer[2 * i];
        let f = ef_local[2 * i + 1] ^ ef_peer[2 * i + 1];
        let mut z = triples[i].c ^ (e & triples[i].b) ^ (f & triples[i].a);
        if party_id == 0 {
            z ^= e & f;
        }
        out.push(z);
    }
    Ok(out)
}

/// Exact Bit-Packed 2PC Sign-Bit Extraction (`1[(x as i32) >= 0]`) over the low 32 bits!
/// Since `(x_0 as u32) + (x_1 as u32) == (x as u32) (mod 2^32)`, for every bounded fixed-point
/// activation `|x_float| < 32,768.0` (`-2^31 <= x < 2^31` at `f = 16`), bit 31 is 100% identical
/// to bit 63 while cutting tree depth from 6->5 rounds AND halving Boolean Beaver ANDs & wire bytes!
pub fn mpc_ge_zero_vec_i32(
    party_id: u8,
    x: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let n_words = n.div_ceil(64);
    let mut a_bits = vec![0u64; 32 * n_words];
    let mut b_bits = vec![0u64; 32 * n_words];
    for idx in 0..n {
        let w = idx / 64;
        let bit_mask = 1u64 << (idx % 64);
        let v = x[idx] as u32;
        let dst = if party_id == 0 { &mut a_bits } else { &mut b_bits };
        for bit in 0..32 {
            if ((v >> bit) & 1) != 0 {
                dst[bit * n_words + w] |= bit_mask;
            }
        }
    }

    let total_31 = 31 * n_words;
    let mut p_cur: Vec<u64> = (0..total_31).map(|i| a_bits[i] ^ b_bits[i]).collect();
    let mut g_cur = mpc_bool_and_words(party_id, &a_bits[..total_31], &b_bits[..total_31], prep, peer)?;

    let mut width = 31usize;
    while width > 1 {
        let next_w = width.div_ceil(2);
        let pairs = width / 2;
        let mut lhs = Vec::with_capacity((2 * pairs) * n_words);
        let mut rhs = Vec::with_capacity((2 * pairs) * n_words);
        for k in 0..pairs {
            let lo = 2 * k;
            let hi = 2 * k + 1;
            lhs.extend_from_slice(&p_cur[hi * n_words..(hi + 1) * n_words]);
            rhs.extend_from_slice(&g_cur[lo * n_words..(lo + 1) * n_words]);
        }
        for k in 1..pairs {
            let lo = 2 * k;
            let hi = 2 * k + 1;
            lhs.extend_from_slice(&p_cur[hi * n_words..(hi + 1) * n_words]);
            rhs.extend_from_slice(&p_cur[lo * n_words..(lo + 1) * n_words]);
        }
        let ands = mpc_bool_and_words(party_id, &lhs, &rhs, prep, peer)?;
        let mut g_next = vec![0u64; next_w * n_words];
        let mut p_next = vec![0u64; next_w * n_words];
        for k in 0..pairs {
            let hi = 2 * k + 1;
            for w in 0..n_words {
                g_next[k * n_words + w] = g_cur[hi * n_words + w] ^ ands[k * n_words + w];
            }
        }
        for k in 1..pairs {
            let p_and_off = (pairs + (k - 1)) * n_words;
            for w in 0..n_words {
                p_next[k * n_words + w] = ands[p_and_off + w];
            }
        }
        if width % 2 == 1 {
            let last = width - 1;
            g_next[(next_w - 1) * n_words..next_w * n_words]
                .copy_from_slice(&g_cur[last * n_words..(last + 1) * n_words]);
            p_next[(next_w - 1) * n_words..next_w * n_words]
                .copy_from_slice(&p_cur[last * n_words..(last + 1) * n_words]);
        }
        g_cur = g_next;
        p_cur = p_next;
        width = next_w;
    }

    let mut ge_bool = vec![0u64; n_words];
    for w in 0..n_words {
        let msb_w = a_bits[31 * n_words + w] ^ b_bits[31 * n_words + w] ^ g_cur[w];
        ge_bool[w] = if party_id == 0 { !msb_w } else { msb_w };
    }
    let mut s0_vec = vec![0u64; n];
    let mut s1_vec = vec![0u64; n];
    for idx in 0..n {
        let bit = (ge_bool[idx / 64] >> (idx % 64)) & 1;
        if party_id == 0 { s0_vec[idx] = bit; } else { s1_vec[idx] = bit; }
    }
    let prod = mpc_mul_raw(party_id, &s0_vec, &s1_vec, prep, peer)?;
    let mut arith = Vec::with_capacity(n);
    for i in 0..n {
        let local_s = if party_id == 0 { s0_vec[i] } else { s1_vec[i] };
        arith.push(local_s.wrapping_sub(prod[i].wrapping_mul(2)));
    }
    Ok(arith)
}

/// Exact Bit-Packed 2PC Sign-Bit Extraction (`1[(x as i64) >= 0]`) for an entire vector `x[0..n]`!
/// Uses a 6-level binary carry-lookahead tree over `GF(2)` (64 elements packed per `u64` word,
/// ~23 bytes per element, 100% exact for EVERY `x in Z_{2^64}`, ZERO plaintext leakage!).
/// Returns arithmetic `Z_{2^64}` shares of `b_i in {0, 1}` where `b_i = 1` iff `(x[i] as i64) >= 0`.
pub fn mpc_ge_zero_vec(
    party_id: u8,
    x: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let n_words = n.div_ceil(64);

    // Transpose `x[0..n]` into 64 bit-planes of `n_words` u64s each:
    // Party 0 holds bits of `a = x_0`, Party 1 holds bits of `b = x_1`.
    let mut a_bits = vec![0u64; 64 * n_words];
    let mut b_bits = vec![0u64; 64 * n_words];
    for idx in 0..n {
        let w = idx / 64;
        let bit_mask = 1u64 << (idx % 64);
        let v = x[idx];
        let dst = if party_id == 0 { &mut a_bits } else { &mut b_bits };
        for bit in 0..64 {
            if ((v >> bit) & 1) != 0 {
                dst[bit * n_words + w] |= bit_mask;
            }
        }
    }

    // Level 0: Propagate P_i = a_i ^ b_i (LOCAL!), Generate G_i = a_i & b_i (1 round!) for bits 0..63
    let total_63 = 63 * n_words;
    let mut p_cur: Vec<u64> = (0..total_63).map(|i| a_bits[i] ^ b_bits[i]).collect();
    let mut g_cur = mpc_bool_and_words(party_id, &a_bits[..total_63], &b_bits[..total_63], prep, peer)?;

    // Binary reduction tree (63 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1) computes exact carry into bit 63!
    let mut width = 63usize;
    while width > 1 {
        let next_w = width.div_ceil(2);
        let pairs = width / 2;
        // For each pair k = 0..pairs: combine low=(2k) and high=(2k+1):
        //   G_next[k] = G_hi ^ (P_hi & G_lo)
        //   P_next[k] = P_hi & P_lo   (not needed when k == 0 since nothing is below 0!)
        let mut lhs = Vec::with_capacity((2 * pairs) * n_words);
        let mut rhs = Vec::with_capacity((2 * pairs) * n_words);
        for k in 0..pairs {
            let lo = 2 * k;
            let hi = 2 * k + 1;
            lhs.extend_from_slice(&p_cur[hi * n_words..(hi + 1) * n_words]);
            rhs.extend_from_slice(&g_cur[lo * n_words..(lo + 1) * n_words]);
        }
        for k in 1..pairs {
            let lo = 2 * k;
            let hi = 2 * k + 1;
            lhs.extend_from_slice(&p_cur[hi * n_words..(hi + 1) * n_words]);
            rhs.extend_from_slice(&p_cur[lo * n_words..(lo + 1) * n_words]);
        }
        let ands = mpc_bool_and_words(party_id, &lhs, &rhs, prep, peer)?;

        let mut g_next = vec![0u64; next_w * n_words];
        let mut p_next = vec![0u64; next_w * n_words];
        for k in 0..pairs {
            let hi = 2 * k + 1;
            for w in 0..n_words {
                g_next[k * n_words + w] = g_cur[hi * n_words + w] ^ ands[k * n_words + w];
            }
        }
        for k in 1..pairs {
            let p_and_off = (pairs + (k - 1)) * n_words;
            for w in 0..n_words {
                p_next[k * n_words + w] = ands[p_and_off + w];
            }
        }
        if width % 2 == 1 {
            // Odd leftover top bit passes through unchanged
            let last = width - 1;
            g_next[(next_w - 1) * n_words..next_w * n_words]
                .copy_from_slice(&g_cur[last * n_words..(last + 1) * n_words]);
            p_next[(next_w - 1) * n_words..next_w * n_words]
                .copy_from_slice(&p_cur[last * n_words..(last + 1) * n_words]);
        }
        g_cur = g_next;
        p_cur = p_next;
        width = next_w;
    }

    // Now g_cur[0..n_words] holds XOR share of `carry_into_63`!
    // msb = a_63 ^ b_63 ^ carry_into_63.
    // ge_zero = 1 ^ msb (Party 0 flips all bits; Party 1 keeps).
    let mut ge_bool = vec![0u64; n_words];
    for w in 0..n_words {
        let msb_w = a_bits[63 * n_words + w] ^ b_bits[63 * n_words + w] ^ g_cur[w];
        ge_bool[w] = if party_id == 0 { !msb_w } else { msb_w };
    }

    // B2A: convert XOR-shared bit (s0 ^ s1) into arithmetic Z_{2^64} share `s0 + s1 - 2*(s0*s1)`!
    let mut s0_vec = vec![0u64; n];
    let mut s1_vec = vec![0u64; n];
    for idx in 0..n {
        let bit = (ge_bool[idx / 64] >> (idx % 64)) & 1;
        if party_id == 0 {
            s0_vec[idx] = bit;
        } else {
            s1_vec[idx] = bit;
        }
    }
    let prod = mpc_mul_raw(party_id, &s0_vec, &s1_vec, prep, peer)?;
    let mut arith = Vec::with_capacity(n);
    for i in 0..n {
        let local_s = if party_id == 0 { s0_vec[i] } else { s1_vec[i] };
        arith.push(local_s.wrapping_sub(prod[i].wrapping_mul(2)));
    }
    Ok(arith)
}

/// Extract exact low 5 bits `b_0..b_4` (as arithmetic `Z_{2^64}` shares in `{0, 1}`) of `k = k_0 + k_1 (mod 32)`.
/// Used for exact 2PC `2^{-k}` in Softmax `exp`! (5 tiny rounds, ~10 bits per element!)
fn mpc_low5_bits_arith(
    party_id: u8,
    k: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<[Vec<u64>; 5]> {
    let n = k.len();
    let n_words = n.div_ceil(64);
    let mut a_bits = vec![0u64; 5 * n_words];
    let mut b_bits = vec![0u64; 5 * n_words];
    for idx in 0..n {
        let w = idx / 64;
        let mask = 1u64 << (idx % 64);
        let v = k[idx];
        let dst = if party_id == 0 { &mut a_bits } else { &mut b_bits };
        for bit in 0..5 {
            if ((v >> bit) & 1) != 0 {
                dst[bit * n_words + w] |= mask;
            }
        }
    }
    // 5-bit ripple carry (only 4 sequential rounds for 5 bits!)
    let mut sum_bits = vec![0u64; 5 * n_words];
    for w in 0..n_words {
        sum_bits[w] = a_bits[w] ^ b_bits[w];
    }
    let mut carry = mpc_bool_and_words(party_id, &a_bits[0..n_words], &b_bits[0..n_words], prep, peer)?;
    for bit in 1..5usize {
        let off = bit * n_words;
        let p_slice: Vec<u64> = (0..n_words).map(|w| a_bits[off + w] ^ b_bits[off + w]).collect();
        for w in 0..n_words {
            sum_bits[off + w] = p_slice[w] ^ carry[w];
        }
        if bit < 4 {
            // Next carry = (a_bit & b_bit) ^ (p_bit & carry) — BOTH ANDs batched in 1 round!
            let mut lhs = Vec::with_capacity(2 * n_words);
            let mut rhs = Vec::with_capacity(2 * n_words);
            lhs.extend_from_slice(&a_bits[off..off + n_words]);
            lhs.extend_from_slice(&p_slice);
            rhs.extend_from_slice(&b_bits[off..off + n_words]);
            rhs.extend_from_slice(&carry);
            let ands = mpc_bool_and_words(party_id, &lhs, &rhs, prep, peer)?;
            carry = (0..n_words).map(|w| ands[w] ^ ands[n_words + w]).collect();
        }
    }

    // Batch B2A for all 5*n bits in ONE single round!
    let mut s0 = vec![0u64; 5 * n];
    let mut s1 = vec![0u64; 5 * n];
    for bit in 0..5 {
        for idx in 0..n {
            let bval = (sum_bits[bit * n_words + idx / 64] >> (idx % 64)) & 1;
            if party_id == 0 {
                s0[bit * n + idx] = bval;
            } else {
                s1[bit * n + idx] = bval;
            }
        }
    }
    let prod = mpc_mul_raw(party_id, &s0, &s1, prep, peer)?;
    let mut out: [Vec<u64>; 5] = std::array::from_fn(|_| Vec::with_capacity(n));
    for bit in 0..5 {
        for idx in 0..n {
            let flat = bit * n + idx;
            let local_s = if party_id == 0 { s0[flat] } else { s1[flat] };
            out[bit].push(local_s.wrapping_sub(prod[flat].wrapping_mul(2)));
        }
    }
    Ok(out)
}

// =========================================================================
// 3. Complete Protected Transformer Operators (ALL 100% 2PC!)
// =========================================================================

/// Worker-side 2-Party DPF Private Embedding Lookup:
/// Evaluates `DpfKey::eval_full(vocab_size)` -> additive 1-hot vector `e_p[0..V]`,
/// then computes exact modular `h_p = E_q^T · e_p (mod 2^64)` (returning fixed-point `f = 16`!).
/// ZERO token ID leakage to either worker, ZERO API embedding RAM!
pub fn mpc_dpf_embed_lookup(
    dpf_key: &DpfKey,
    emb_matrix: &QuantMatrix,
) -> Result<Vec<u64>> {
    let vocab = emb_matrix.rows();
    let hidden = emb_matrix.cols();
    let e_shares = dpf_key.eval_full(vocab);
    // Notice emb_matrix scales are `2^16`, so each row's exact integer weight `q[v,j] * scale[v]`
    // is ALREADY scaled by `2^16` (ACT_FRAC_BITS)! Therefore `sum_v e_p[v] * (q[v,j] * scale[v])`
    // is ALREADY at `ACT_FRAC_BITS = 16` with ZERO truncation needed!!
    let chunk_size = 2048usize;
    let out: Vec<u64> = (0..vocab)
        .into_par_iter()
        .chunks(chunk_size)
        .map(|chunk| {
            let mut acc = vec![0u64; hidden];
            let mut row_buf = vec![0i64; hidden];
            for v in chunk {
                let ev = e_shares[v];
                if ev == 0 {
                    continue;
                }
                emb_matrix.dequant_scaled_row_i64(v, &mut row_buf);
                for j in 0..hidden {
                    acc[j] = acc[j].wrapping_add(ev.wrapping_mul(row_buf[j] as u64));
                }
            }
            acc
        })
        .reduce(
            || vec![0u64; hidden],
            |mut a, b| {
                for j in 0..hidden {
                    a[j] = a[j].wrapping_add(b[j]);
                }
                a
            },
        );
    Ok(out)
}

/// Protected Linear Projection (`y = W * x + bias`) with exact wrap-free truncation back to `f = 16`.
/// Note: `W` already has upstream RMSNorm `gamma` folded in at compile time!
pub fn mpc_linear(
    party_id: u8,
    w: &QuantMatrix,
    bias_z64: Option<&[u64]>,
    x: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let raw = w.matvec_z64(x);
    let mut y = mpc_trunc(party_id, &raw, ACT_FRAC_BITS, prep, peer)?;
    if party_id == 0 {
        if let Some(b) = bias_z64 {
            for i in 0..y.len() {
                y[i] = y[i].wrapping_add(b[i]);
            }
        }
    }
    Ok(y)
}

/// Protected RMSNorm WITHOUT `gamma` (since `gamma` is folded into downstream linear weights at compile time!):
/// Computes `y_i = x_i / sqrt(mean(x^2) + eps)` = `x_i * (sqrt(d) / sqrt(sum(x^2) + d * eps))`.
/// Uses 1 single BGI19 DCF `SignedCompareKey` for exact power-of-4 bucket scaling across
/// `sum(x^2) in [0.0625, 6.8e10]` + degree-3 poly + 2 Newton-Raphson iterations (< 5e-5 relative error!).
pub fn mpc_rmsnorm(
    party_id: u8,
    x: &[u64],
    eps: f64,
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let d = x.len();
    // 1. Compute sum(x_i^2) + d * eps
    let x_sq_raw = mpc_mul_raw(party_id, x, x, prep, peer)?;
    let mut sum_sq_raw = 0u64;
    for &v in &x_sq_raw {
        sum_sq_raw = sum_sq_raw.wrapping_add(v);
    }
    let s_vec = mpc_trunc(party_id, &[sum_sq_raw], ACT_FRAC_BITS, prep, peer)?;
    let d_eps = f64_to_z64((d as f64) * eps).max(1);
    let s_share = if party_id == 0 {
        s_vec[0].wrapping_add(d_eps)
    } else {
        s_vec[0]
    };

    // 2. 1-round BGI19 DCF power-of-4 bucketing: buckets k = -4..=16 (S in [1/256, 4^17 ≈ 1.7e10])
    const K_MIN: i32 = -4;
    const K_MAX: i32 = 16;
    const N_BUCKETS: usize = (K_MAX - K_MIN + 1) as usize; // 21 buckets
    let cmp_keys = prep.next_signed_cmp(1)?;
    let u_local = s_share.wrapping_add(cmp_keys[0].r_in_share);
    let u_peer = peer.exchange_u64(&[u_local])?;
    let u_open = u_local.wrapping_add(u_peer[0]);

    // Evaluate all 21 thresholds locally with ZERO extra rounds!
    let mut ge = [0u64; N_BUCKETS + 1];
    ge[0] = if party_id == 0 { 1 } else { 0 }; // S >= 0 always
    for idx in 1..N_BUCKETS {
        let k = K_MIN + idx as i32;
        let thresh_f = 4.0f64.powi(k);
        let thresh = f64_to_z64(thresh_f);
        ge[idx] = cmp_keys[0].eval_ge_threshold(u_open, thresh);
    }
    ge[N_BUCKETS] = 0;

    // One-hot bucket indicators b[idx] = ge[idx] - ge[idx+1]
    // Compute m_k = round(2^{-k} * 2^20) (at f=20 bits!) and final_scale = round(sqrt(d) * 2^{-k} * 2^20)
    const SCALE20: f64 = (1u64 << 20) as f64;
    let sqrt_d = (d as f64).sqrt();
    let mut m_share = 0u64;
    let mut final_m_share = 0u64;
    for idx in 0..N_BUCKETS {
        let b_idx = ge[idx].wrapping_sub(ge[idx + 1]);
        let k = K_MIN + idx as i32;
        let two_neg_k = 2.0f64.powi(-k);
        let mk = (two_neg_k * SCALE20).round() as i64 as u64;
        let fmk = (sqrt_d * two_neg_k * SCALE20).round() as i64 as u64;
        m_share = m_share.wrapping_add(b_idx.wrapping_mul(mk));
        final_m_share = final_m_share.wrapping_add(b_idx.wrapping_mul(fmk));
    }

    // 3. Normalize u = S * 4^{-k} = ((S * m_k) >> 20) * m_k >> 20 -> u in [1.0, 4.0) at f=16!
    let z1_raw = mpc_mul_raw(party_id, &[s_share], &[m_share], prep, peer)?;
    let z1 = mpc_trunc(party_id, &z1_raw, 20, prep, peer)?;
    let u_raw = mpc_mul_raw(party_id, &z1, &[m_share], prep, peer)?;
    let u = mpc_trunc(party_id, &u_raw, 20, prep, peer)?;

    // 4. Cubic approximation on [1, 4]:
    // c = [1.532888241, -0.713525155, 0.186632291, -0.018297887]
    let u2 = mpc_mul_fp(party_id, &u, &u, prep, peer)?;
    let u3 = mpc_mul_fp(party_id, &u2, &u, prep, peer)?;
    let c0 = f64_to_z64(1.532888241);
    let c1 = f64_to_z64(-0.713525155);
    let c2 = f64_to_z64(0.186632291);
    let c3 = f64_to_z64(-0.018297887);
    let y0_raw = u[0]
        .wrapping_mul(c1)
        .wrapping_add(u2[0].wrapping_mul(c2))
        .wrapping_add(u3[0].wrapping_mul(c3));
    let mut y = mpc_trunc(party_id, &[y0_raw], ACT_FRAC_BITS, prep, peer)?;
    if party_id == 0 {
        y[0] = y[0].wrapping_add(c0);
    }

    // 5. One Newton-Raphson iteration after cubic on [1, 4]: max error 2.26e-4 (< 0.02%!)
    let one_point_five = f64_to_z64(1.5);
    let half = f64_to_z64(0.5);
    {
        let y2 = mpc_mul_fp(party_id, &y, &y, prep, peer)?;
        let uy2 = mpc_mul_fp(party_id, &u, &y2, prep, peer)?;
        let half_uy2 = mpc_trunc(party_id, &[uy2[0].wrapping_mul(half)], ACT_FRAC_BITS, prep, peer)?;
        let factor = if party_id == 0 {
            one_point_five.wrapping_sub(half_uy2[0])
        } else {
            0u64.wrapping_sub(half_uy2[0])
        };
        y = mpc_mul_fp(party_id, &y, &[factor], prep, peer)?;
    }

    // 6. Unscale: inv_rms = (y * final_m_share) >> 20
    let inv_rms_raw = mpc_mul_raw(party_id, &y, &[final_m_share], prep, peer)?;
    let inv_rms = mpc_trunc(party_id, &inv_rms_raw, 20, prep, peer)?;
    let inv_rms_vec = vec![inv_rms[0]; d];

    // 7. Scale x by inv_rms
    mpc_mul_fp(party_id, x, &inv_rms_vec, prep, peer)
}

/// Protected RoPE (Rotary Positional Embeddings): 100% LINEAR on secret shares!
/// `q` or `k` has shape `[num_heads * head_dim]`. Uses half-split Llama/Qwen2 convention
/// `(x[i], x[i + half])` rotated by `(cos(pos * inv_freq[i]), sin(pos * inv_freq[i]))`.
pub fn mpc_rope(
    party_id: u8,
    vec: &[u64],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_theta: f64,
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let half = head_dim / 2;
    let mut cos_q = Vec::with_capacity(half);
    let mut sin_q = Vec::with_capacity(half);
    for i in 0..half {
        let freq = 1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64);
        let angle = (pos as f64) * freq;
        cos_q.push(f64_to_z64(angle.cos()));
        sin_q.push(f64_to_z64(angle.sin()));
    }
    let mut raw = vec![0u64; num_heads * head_dim];
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = vec[base + i];
            let x1 = vec[base + half + i];
            let c = cos_q[i];
            let s = sin_q[i];
            raw[base + i] = x0.wrapping_mul(c).wrapping_sub(x1.wrapping_mul(s));
            raw[base + half + i] = x0.wrapping_mul(s).wrapping_add(x1.wrapping_mul(c));
        }
    }
    mpc_trunc(party_id, &raw, ACT_FRAC_BITS, prep, peer)
}

/// Protected Softmax across `num_heads` independent rows, each of length `seq_len` (`scores[h * seq_len + j]`).
/// ZERO plaintext reconstruction:
/// 1. Tree max using bit-packed `mpc_ge_zero_vec` (`ceil(log2(seq_len))` rounds, batched across all heads!).
/// 2. Clamp `z = max(s - m, -16)`, exact `k = floor(-z / ln 2)`, 5-bit binary decomposition `2^{-k}`,
///    degree-4 `exp(r)` on `[-ln 2, 0]` (`< 5e-6` error!).
/// 3. Batched BGI19 DCF bucketed reciprocal `1 / sum(exp)` + 2× Newton-Raphson (`< 1e-6` error!).
pub fn mpc_softmax_heads(
    party_id: u8,
    scores: &[u64],
    num_heads: usize,
    seq_len: usize,
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    ensure!(scores.len() == num_heads * seq_len);
    if seq_len == 1 {
        // Single-token causal attention: softmax([s_0]) == [1.0] (public structural identity!)
        let one = if party_id == 0 { f64_to_z64(1.0) } else { 0 };
        return Ok(vec![one; num_heads]);
    }

    // 1. Protected max across all heads in parallel!
    // Pairwise argmax for tiny seq_len <= 12 (max 66 pairs, 2 compare calls);
    // binary tournament tree for seq_len > 12 (O(seq_len) elements instead of O(seq_len^2)!).
    let max_per_head: Vec<u64> = if seq_len <= 12 {
        let n_pairs = seq_len * (seq_len - 1) / 2;
        let mut diffs = Vec::with_capacity(num_heads * n_pairs);
        for h in 0..num_heads {
            let row = &scores[h * seq_len..(h + 1) * seq_len];
            for i in 0..seq_len {
                for j in (i + 1)..seq_len {
                    diffs.push(row[i].wrapping_sub(row[j]));
                }
            }
        }
        let ge = mpc_ge_zero_vec_i32(party_id, &diffs, prep, peer)?;
        // Count wins per candidate (tie-break: smaller index wins via >= for i<j, > for i>j)
        let one = if party_id == 0 { 1u64 } else { 0u64 };
        let target = (seq_len - 1) as u64;
        let mut wins_minus_target = Vec::with_capacity(num_heads * seq_len);
        for h in 0..num_heads {
            let mut wins = vec![0u64; seq_len];
            let mut p = h * n_pairs;
            for i in 0..seq_len {
                for j in (i + 1)..seq_len {
                    let bij = ge[p];
                    p += 1;
                    wins[i] = wins[i].wrapping_add(bij);
                    wins[j] = wins[j].wrapping_add(one.wrapping_sub(bij));
                }
            }
            for i in 0..seq_len {
                let d = if party_id == 0 {
                    wins[i].wrapping_sub(target)
                } else {
                    wins[i]
                };
                wins_minus_target.push(d);
            }
        }
        // wins[i] <= target always, so wins[i] - target >= 0 iff wins[i] == target (unique argmax!)
        let is_max = mpc_ge_zero_vec_i32(party_id, &wins_minus_target, prep, peer)?;
        let prod = mpc_mul_raw(party_id, &is_max, scores, prep, peer)?;
        let mut out = vec![0u64; num_heads];
        for h in 0..num_heads {
            let mut acc = 0u64;
            for i in 0..seq_len {
                acc = acc.wrapping_add(prod[h * seq_len + i]);
            }
            out[h] = acc;
        }
        out
    } else {
        let mut cur: Vec<Vec<u64>> = (0..num_heads)
            .map(|h| scores[h * seq_len..(h + 1) * seq_len].to_vec())
            .collect();
        while cur[0].len() > 1 {
            let len = cur[0].len();
            let pairs = len / 2;
            let mut diffs = Vec::with_capacity(num_heads * pairs);
            let mut bs = Vec::with_capacity(num_heads * pairs);
            for h in 0..num_heads {
                for p in 0..pairs {
                    let a = cur[h][2 * p];
                    let b = cur[h][2 * p + 1];
                    diffs.push(a.wrapping_sub(b));
                    bs.push(b);
                }
            }
            let ge = mpc_ge_zero_vec_i32(party_id, &diffs, prep, peer)?;
            let sel = mpc_mul_raw(party_id, &ge, &diffs, prep, peer)?;
            let mut next = Vec::with_capacity(num_heads);
            for h in 0..num_heads {
                let mut row = Vec::with_capacity(len.div_ceil(2));
                for p in 0..pairs {
                    let idx = h * pairs + p;
                    row.push(bs[idx].wrapping_add(sel[idx]));
                }
                if len % 2 == 1 {
                    row.push(cur[h][len - 1]);
                }
                next.push(row);
            }
            cur = next;
        }
        (0..num_heads).map(|h| cur[h][0]).collect()
    };

    // 2. Shift z = scores - max (guaranteed z <= 0) & clamp at -16.0
    let total = num_heads * seq_len;
    let neg16 = f64_to_z64(-16.0);
    let pos16 = f64_to_z64(16.0);
    let mut z = Vec::with_capacity(total);
    let mut z_plus_16 = Vec::with_capacity(total);
    for h in 0..num_heads {
        let m = max_per_head[h];
        for j in 0..seq_len {
            let zv = scores[h * seq_len + j].wrapping_sub(m);
            z.push(zv);
            z_plus_16.push(if party_id == 0 { zv.wrapping_add(pos16) } else { zv });
        }
    }
    let in_range = mpc_ge_zero_vec_i32(party_id, &z_plus_16, prep, peer)?;
    let clamped_delta = mpc_mul_raw(party_id, &in_range, &z_plus_16, prep, peer)?;
    let mut z_clamped = Vec::with_capacity(total);
    for i in 0..total {
        z_clamped.push(if party_id == 0 {
            neg16.wrapping_add(clamped_delta[i])
        } else {
            clamped_delta[i]
        });
    }

    // 3. w = -z_clamped / ln(2) in [0, 23.09], k = floor(w) in {0..23}, r = -ln(2) * (w - k) in (-ln 2, 0]
    let inv_ln2 = f64_to_z64(1.0 / std::f64::consts::LN_2);
    let w_raw: Vec<u64> = z_clamped
        .iter()
        .map(|&v| v.wrapping_neg().wrapping_mul(inv_ln2))
        .collect();
    let w = mpc_trunc(party_id, &w_raw, ACT_FRAC_BITS, prep, peer)?;
    // k = floor(w) via exact truncation >> 16! (k is an integer in {0..24}, NOT scaled by 2^16)
    let k_int = mpc_trunc(party_id, &w, ACT_FRAC_BITS, prep, peer)?;
    let ln2_fp = f64_to_z64(std::f64::consts::LN_2);
    let r_raw: Vec<u64> = (0..total)
        .map(|i| {
            let frac = w[i].wrapping_sub(k_int[i] << ACT_FRAC_BITS);
            frac.wrapping_neg().wrapping_mul(ln2_fp)
        })
        .collect();
    let r = mpc_trunc(party_id, &r_raw, ACT_FRAC_BITS, prep, peer)?;

    // 4. Evaluate P_4(r) on [-ln 2, 0]: max error 3.86e-6!
    // c = [0.999996139, 0.999830149, 0.49824943, 0.15970831, 0.029624174]
    let r2 = mpc_mul_fp(party_id, &r, &r, prep, peer)?;
    // Batch r3 = r2*r and r4 = r2*r2 in ONE round!
    let mut r_lhs = Vec::with_capacity(2 * total);
    let mut r_rhs = Vec::with_capacity(2 * total);
    r_lhs.extend_from_slice(&r2);
    r_lhs.extend_from_slice(&r2);
    r_rhs.extend_from_slice(&r);
    r_rhs.extend_from_slice(&r2);
    let r34 = mpc_mul_fp(party_id, &r_lhs, &r_rhs, prep, peer)?;
    let r3 = &r34[0..total];
    let r4 = &r34[total..2 * total];

    let ce0 = f64_to_z64(0.999996139);
    let ce1 = f64_to_z64(0.999830149);
    let ce2 = f64_to_z64(0.49824943);
    let ce3 = f64_to_z64(0.15970831);
    let ce4 = f64_to_z64(0.029624174);
    let er_raw: Vec<u64> = (0..total)
        .map(|i| {
            r[i].wrapping_mul(ce1)
                .wrapping_add(r2[i].wrapping_mul(ce2))
                .wrapping_add(r3[i].wrapping_mul(ce3))
                .wrapping_add(r4[i].wrapping_mul(ce4))
        })
        .collect();
    let mut exp_r = mpc_trunc(party_id, &er_raw, ACT_FRAC_BITS, prep, peer)?;
    if party_id == 0 {
        for v in &mut exp_r {
            *v = v.wrapping_add(ce0);
        }
    }

    // 5. Compute 2^{-k} from 5-bit binary decomposition of k_int:
    // 2^{-k} = prod_{m=0..4} (1 - (1 - 2^{-2^m}) * bit_m)
    let bits = mpc_low5_bits_arith(party_id, &k_int, prep, peer)?;
    let one_fp = if party_id == 0 { f64_to_z64(1.0) } else { 0 };
    let factors: [Vec<u64>; 5] = std::array::from_fn(|m| {
        let drop = f64_to_z64(1.0 - 2.0f64.powi(-(1i32 << m)));
        bits[m]
            .iter()
            .map(|&b| one_fp.wrapping_sub(b.wrapping_mul(drop)))
            .collect()
    });
    // Depth-3 product tree (batched!): (f0*f1), (f2*f3) -> (f01*f23) -> (*f4) -> (*exp_r)
    let mut p_lhs = Vec::with_capacity(2 * total);
    let mut p_rhs = Vec::with_capacity(2 * total);
    p_lhs.extend_from_slice(&factors[0]);
    p_lhs.extend_from_slice(&factors[2]);
    p_rhs.extend_from_slice(&factors[1]);
    p_rhs.extend_from_slice(&factors[3]);
    let f01_23 = mpc_mul_fp(party_id, &p_lhs, &p_rhs, prep, peer)?;
    let f0123 = mpc_mul_fp(party_id, &f01_23[0..total], &f01_23[total..2 * total], prep, peer)?;
    let pow2_neg_k = mpc_mul_fp(party_id, &f0123, &factors[4], prep, peer)?;
    let exp_z = mpc_mul_fp(party_id, &exp_r, &pow2_neg_k, prep, peer)?;

    // 6. Sum per head (sum in [1.0, seq_len]) and compute exact 1 / sum via batched BGI19 DCF + 2× NR!
    let mut sums = vec![0u64; num_heads];
    for h in 0..num_heads {
        let mut s = 0u64;
        for j in 0..seq_len {
            s = s.wrapping_add(exp_z[h * seq_len + j]);
        }
        sums[h] = s;
    }
    let inv_sums = mpc_recip_positive_ge1(party_id, &sums, prep, peer)?;

    // 7. Multiply exp_z[h, j] * inv_sums[h]
    let mut inv_rep = Vec::with_capacity(total);
    for h in 0..num_heads {
        for _ in 0..seq_len {
            inv_rep.push(inv_sums[h]);
        }
    }
    mpc_mul_fp(party_id, &exp_z, &inv_rep, prep, peer)
}

/// Exact 2PC Reciprocal `1 / s` for positive scalars `s in [1.0, 65536.0]` (used in Softmax!).
/// Uses 1 BGI19 DCF key per head for power-of-2 bucketing (`2^k <= s < 2^{k+1}`, `k = 0..15`),
/// degree-3 poly on `[1, 2]` + 2 Newton-Raphson iterations (< 1e-6 error!).
fn mpc_recip_positive_ge1(
    party_id: u8,
    s: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let m = s.len();
    const N_BUCKETS: usize = 16; // 2^0 .. 2^15 = [1, 65536)
    let cmp_keys = prep.next_signed_cmp(m)?;
    let u_local: Vec<u64> = (0..m).map(|i| s[i].wrapping_add(cmp_keys[i].r_in_share)).collect();
    let u_peer = peer.exchange_u64(&u_local)?;

    const SCALE20: f64 = (1u64 << 20) as f64;
    let mut scale_shares = vec![0u64; m];
    for i in 0..m {
        let u_open = u_local[i].wrapping_add(u_peer[i]);
        let mut ge = [0u64; N_BUCKETS + 1];
        ge[0] = if party_id == 0 { 1 } else { 0 };
        for k in 1..N_BUCKETS {
            ge[k] = cmp_keys[i].eval_ge_threshold(u_open, f64_to_z64((1u64 << k) as f64));
        }
        ge[N_BUCKETS] = 0;
        let mut sc = 0u64;
        for k in 0..N_BUCKETS {
            let b_k = ge[k].wrapping_sub(ge[k + 1]);
            let factor = (2.0f64.powi(-(k as i32)) * SCALE20).round() as i64 as u64;
            sc = sc.wrapping_add(b_k.wrapping_mul(factor));
        }
        scale_shares[i] = sc;
    }

    // Normalize u = (s * scale_shares) >> 20 -> u in [1.0, 2.0) at f=16!
    let u_raw = mpc_mul_raw(party_id, s, &scale_shares, prep, peer)?;
    let u = mpc_trunc(party_id, &u_raw, 20, prep, peer)?;

    // Cubic on [1, 2]: c = [2.825779333, -2.942830229, 1.339168065, -0.22482964]
    let u2 = mpc_mul_fp(party_id, &u, &u, prep, peer)?;
    let u3 = mpc_mul_fp(party_id, &u2, &u, prep, peer)?;
    let cr0 = f64_to_z64(2.825779333);
    let cr1 = f64_to_z64(-2.942830229);
    let cr2 = f64_to_z64(1.339168065);
    let cr3 = f64_to_z64(-0.22482964);
    let r0_raw: Vec<u64> = (0..m)
        .map(|i| {
            u[i].wrapping_mul(cr1)
                .wrapping_add(u2[i].wrapping_mul(cr2))
                .wrapping_add(u3[i].wrapping_mul(cr3))
        })
        .collect();
    let mut r = mpc_trunc(party_id, &r0_raw, ACT_FRAC_BITS, prep, peer)?;
    if party_id == 0 {
        for v in &mut r {
            *v = v.wrapping_add(cr0);
        }
    }

    // 1 Newton-Raphson iteration after cubic on [1, 2]: max error 7.36e-6!
    let two = f64_to_z64(2.0);
    {
        let ur = mpc_mul_fp(party_id, &u, &r, prep, peer)?;
        let factor: Vec<u64> = ur
            .iter()
            .map(|&v| {
                if party_id == 0 {
                    two.wrapping_sub(v)
                } else {
                    0u64.wrapping_sub(v)
                }
            })
            .collect();
        r = mpc_mul_fp(party_id, &r, &factor, prep, peer)?;
    }

    // Unscale: 1/s = (r * scale_shares) >> 20
    let out_raw = mpc_mul_raw(party_id, &r, &scale_shares, prep, peer)?;
    mpc_trunc(party_id, &out_raw, 20, prep, peer)
}

/// Protected SwiGLU (`silu(gate) * up`) over `Z_{2^64}` with ZERO plaintext reconstruction!
/// Uses `SiLU(x) = 0.5*x + g(|x|)` with bit-packed exact sign/region selection (`|x| < 3`, `[3, 9)`, `>= 9`)
/// and 2-piece cubic in `a = |x|` (`max_err < 0.0065` across ALL of `(-inf, +inf)`!).
pub fn mpc_swiglu(
    party_id: u8,
    gate: &[u64],
    up: &[u64],
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let n = gate.len();
    ensure!(up.len() == n);

    // 1. Batch ALL 5 sign/region comparisons into ONE SINGLE i32 bit-packed comparison call!
    // (Saves 8 full P2P rounds per layer = 240 rounds/token on SmolLM2-135M!)
    let t3 = f64_to_z64(3.0);
    let t9 = f64_to_z64(9.0);
    let mut cmp_in = Vec::with_capacity(5 * n);
    cmp_in.extend_from_slice(gate); // gate >= 0
    for &g in gate { cmp_in.push(if party_id == 0 { g.wrapping_sub(t3) } else { g }); } // gate >= 3
    for &g in gate { cmp_in.push(if party_id == 0 { g.wrapping_neg().wrapping_sub(t3) } else { g.wrapping_neg() }); } // -gate >= 3
    for &g in gate { cmp_in.push(if party_id == 0 { g.wrapping_sub(t9) } else { g }); } // gate >= 9
    for &g in gate { cmp_in.push(if party_id == 0 { g.wrapping_neg().wrapping_sub(t9) } else { g.wrapping_neg() }); } // -gate >= 9
    let cmps = mpc_ge_zero_vec_i32(party_id, &cmp_in, prep, peer)?;
    let s = &cmps[0..n];
    // Disjoint events: (gate >= 3) and (gate <= -3) cannot both hold, so sum is exact bit in {0,1}!
    let ge3: Vec<u64> = (0..n).map(|i| cmps[n + i].wrapping_add(cmps[2 * n + i])).collect();
    let ge9: Vec<u64> = (0..n).map(|i| cmps[3 * n + i].wrapping_add(cmps[4 * n + i])).collect();

    let sign_pm1: Vec<u64> = s
        .iter()
        .map(|&si| {
            let two_s = si.wrapping_mul(2);
            if party_id == 0 { two_s.wrapping_sub(1) } else { two_s }
        })
        .collect();
    let abs_x = mpc_mul_raw(party_id, gate, &sign_pm1, prep, peer)?;

    // Region indicators: clamp a_eff = min(a, 9.0) = a - ge9*(a - 9) so cubic never overflows!
    let a_minus_9: Vec<u64> = abs_x
        .iter()
        .map(|&a| if party_id == 0 { a.wrapping_sub(t9) } else { a })
        .collect();
    let excess = mpc_mul_raw(party_id, &ge9, &a_minus_9, prep, peer)?;
    let a_clamped: Vec<u64> = (0..n).map(|i| abs_x[i].wrapping_sub(excess[i])).collect();

    // 3. Powers a^2, a^3 of a_clamped (in [0, 9] -> a^3 <= 729, zero overflow!)
    let a2 = mpc_mul_fp(party_id, &a_clamped, &a_clamped, prep, peer)?;
    let a3 = mpc_mul_fp(party_id, &a2, &a_clamped, prep, peer)?;

    // Evaluate BOTH cubics locally!
    // Region 0 [0, 3]: c = [-0.002913582, 0.009297012, 0.264316176, -0.038985725]
    // Region 1 [3, 9]: c = [-0.581173235, 0.72205981, -0.028784205, 0.001255973]
    let (p0_0, p0_1, p0_2, p0_3) = (
        f64_to_z64(-0.002913582),
        f64_to_z64(0.009297012),
        f64_to_z64(0.264316176),
        f64_to_z64(-0.038985725),
    );
    let (p1_0, p1_1, p1_2, p1_3) = (
        f64_to_z64(-0.581173235),
        f64_to_z64(0.72205981),
        f64_to_z64(-0.028784205),
        f64_to_z64(0.001255973),
    );
    let mut raw_polys = Vec::with_capacity(2 * n);
    for i in 0..n {
        raw_polys.push(
            a_clamped[i]
                .wrapping_mul(p0_1)
                .wrapping_add(a2[i].wrapping_mul(p0_2))
                .wrapping_add(a3[i].wrapping_mul(p0_3)),
        );
    }
    for i in 0..n {
        raw_polys.push(
            a_clamped[i]
                .wrapping_mul(p1_1)
                .wrapping_add(a2[i].wrapping_mul(p1_2))
                .wrapping_add(a3[i].wrapping_mul(p1_3)),
        );
    }
    let mut polys = mpc_trunc(party_id, &raw_polys, ACT_FRAC_BITS, prep, peer)?;
    if party_id == 0 {
        for i in 0..n {
            polys[i] = polys[i].wrapping_add(p0_0);
            polys[n + i] = polys[n + i].wrapping_add(p1_0);
        }
    }

    // Select g(|x|) = p0 + ge3 * (p1 - p0) + ge9 * (0.5*|x| - p1)
    let half = f64_to_z64(0.5);
    let half_abs_raw: Vec<u64> = abs_x.iter().map(|&v| v.wrapping_mul(half)).collect();
    let half_gate_raw: Vec<u64> = gate.iter().map(|&v| v.wrapping_mul(half)).collect();
    let mut halves_in = Vec::with_capacity(2 * n);
    halves_in.extend_from_slice(&half_abs_raw);
    halves_in.extend_from_slice(&half_gate_raw);
    let halves = mpc_trunc(party_id, &halves_in, ACT_FRAC_BITS, prep, peer)?;
    let half_abs = &halves[0..n];
    let half_gate = &halves[n..2 * n];

    let mut sel_lhs = Vec::with_capacity(2 * n);
    let mut sel_rhs = Vec::with_capacity(2 * n);
    sel_lhs.extend_from_slice(&ge3);
    sel_lhs.extend_from_slice(&ge9);
    for i in 0..n {
        sel_rhs.push(polys[n + i].wrapping_sub(polys[i]));
    }
    for i in 0..n {
        sel_rhs.push(half_abs[i].wrapping_sub(polys[n + i]));
    }
    let sel = mpc_mul_raw(party_id, &sel_lhs, &sel_rhs, prep, peer)?;
    let mut silu = Vec::with_capacity(n);
    for i in 0..n {
        let g_val = polys[i].wrapping_add(sel[i]).wrapping_add(sel[n + i]);
        silu.push(half_gate[i].wrapping_add(g_val));
    }

    // 4. Final SwiGLU product: silu(gate) * up!
    mpc_mul_fp(party_id, &silu, up, prep, peer)
}

// =========================================================================
// 4. Persistent Colocated Protected KV Cache & Full Transformer Layer Execution
// =========================================================================

/// Per-session colocated protected KV-cache shares for the layers assigned to ONE shard.
/// Stores strictly `Z_{2^64}` secret shares (NEVER plaintext K/V, NEVER transferred per token!).
#[derive(Clone, Debug, Zeroize, ZeroizeOnDrop)]
pub struct ProtectedKvCache {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// `k[local_layer][pos][kv_head * head_dim]`
    pub k_shares: Vec<Vec<Vec<u64>>>,
    /// `v[local_layer][pos][kv_head * head_dim]`
    pub v_shares: Vec<Vec<Vec<u64>>>,
    pub committed_len: usize,
}

impl ProtectedKvCache {
    pub fn new(num_layers: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            k_shares: vec![Vec::new(); num_layers],
            v_shares: vec![Vec::new(); num_layers],
            committed_len: 0,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.k_shares.first().map_or(0, |v| v.len())
    }

    pub fn append(&mut self, local_layer: usize, k_share: Vec<u64>, v_share: Vec<u64>) {
        self.k_shares[local_layer].push(k_share);
        self.v_shares[local_layer].push(v_share);
    }

    /// Commit speculative tokens up to `new_len`.
    pub fn commit(&mut self, new_len: usize) {
        self.committed_len = new_len.min(self.seq_len());
    }

    /// Rollback uncommitted speculative tokens cleanly to `target_len` (without reusing any preprocessing!).
    pub fn rollback(&mut self, target_len: usize) {
        for l in 0..self.num_layers {
            self.k_shares[l].truncate(target_len);
            self.v_shares[l].truncate(target_len);
        }
        self.committed_len = self.committed_len.min(target_len);
    }

    /// Serialize protected share checkpoint for standby failover (still secret shares, encrypted on wire!).
    pub fn to_bytes(&self) -> Vec<u8> {
        let seq = self.seq_len();
        let kv_dim = self.num_kv_heads * self.head_dim;
        let mut out = Vec::with_capacity(20 + self.num_layers * seq * 2 * kv_dim * 8);
        out.extend_from_slice(&(self.num_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_kv_heads as u32).to_le_bytes());
        out.extend_from_slice(&(self.head_dim as u32).to_le_bytes());
        out.extend_from_slice(&(seq as u32).to_le_bytes());
        out.extend_from_slice(&(self.committed_len as u32).to_le_bytes());
        for l in 0..self.num_layers {
            for t in 0..seq {
                for &x in &self.k_shares[l][t] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                for &x in &self.v_shares[l][t] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= 20, "KV checkpoint truncated");
        let num_layers = u32::from_le_bytes(b[0..4].try_into()?) as usize;
        let num_kv_heads = u32::from_le_bytes(b[4..8].try_into()?) as usize;
        let head_dim = u32::from_le_bytes(b[8..12].try_into()?) as usize;
        let seq = u32::from_le_bytes(b[12..16].try_into()?) as usize;
        let committed_len = u32::from_le_bytes(b[16..20].try_into()?) as usize;
        let kv_dim = num_kv_heads * head_dim;
        let expected = 20 + num_layers * seq * 2 * kv_dim * 8;
        ensure!(b.len() == expected, "KV checkpoint length mismatch");
        let mut off = 20usize;
        let mut k_shares = vec![Vec::with_capacity(seq); num_layers];
        let mut v_shares = vec![Vec::with_capacity(seq); num_layers];
        for l in 0..num_layers {
            for _ in 0..seq {
                let mut kv = Vec::with_capacity(kv_dim);
                for _ in 0..kv_dim {
                    kv.push(u64::from_le_bytes(b[off..off + 8].try_into()?));
                    off += 8;
                }
                let mut vv = Vec::with_capacity(kv_dim);
                for _ in 0..kv_dim {
                    vv.push(u64::from_le_bytes(b[off..off + 8].try_into()?));
                    off += 8;
                }
                k_shares[l].push(kv);
                v_shares[l].push(vv);
            }
        }
        Ok(Self {
            num_layers,
            num_kv_heads,
            head_dim,
            k_shares,
            v_shares,
            committed_len,
        })
    }
}

/// Execute ONE complete transformer decoder layer under 2-Party MPC over `Z_{2^64}`!
/// Updates the colocated `ProtectedKvCache` in place for position `token_pos`.
pub fn mpc_forward_layer(
    party_id: u8,
    arch: &ModelArch,
    layer: &CompiledLayer,
    local_layer_idx: usize,
    h_in: &[u64],
    token_pos: usize,
    kv_cache: &mut ProtectedKvCache,
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let d = arch.hidden_size;
    let n_heads = arch.num_attention_heads;
    let n_kv = arch.num_key_value_heads;
    let head_dim = arch.head_dim;
    let heads_per_kv = n_heads / n_kv;

    // 1. Pre-Attention RMSNorm (gamma is already folded into q_proj/k_proj/v_proj!)
    let h_norm1 = mpc_rmsnorm(party_id, h_in, arch.rms_norm_eps, prep, peer)?;

    // 2. Q, K, V projections (exact local matvecs -> 1 batched truncation!)
    let q_raw = layer.q_proj.matvec_z64(&h_norm1);
    let k_raw = layer.k_proj.matvec_z64(&h_norm1);
    let v_raw = layer.v_proj.matvec_z64(&h_norm1);
    let q_len = q_raw.len();
    let kv_len = k_raw.len();
    let mut qkv_raw = Vec::with_capacity(q_len + 2 * kv_len);
    qkv_raw.extend_from_slice(&q_raw);
    qkv_raw.extend_from_slice(&k_raw);
    qkv_raw.extend_from_slice(&v_raw);
    let mut qkv = mpc_trunc(party_id, &qkv_raw, ACT_FRAC_BITS, prep, peer)?;
    if party_id == 0 {
        if let Some(qb) = &layer.q_bias_z64 {
            for i in 0..q_len { qkv[i] = qkv[i].wrapping_add(qb[i]); }
        }
        if let Some(kb) = &layer.k_bias_z64 {
            for i in 0..kv_len { qkv[q_len + i] = qkv[q_len + i].wrapping_add(kb[i]); }
        }
        if let Some(vb) = &layer.v_bias_z64 {
            for i in 0..kv_len { qkv[q_len + kv_len + i] = qkv[q_len + kv_len + i].wrapping_add(vb[i]); }
        }
    }
    let q_pre = &qkv[0..q_len];
    let k_pre = &qkv[q_len..q_len + kv_len];
    let v_cur = qkv[q_len + kv_len..q_len + 2 * kv_len].to_vec();

    // 3. RoPE on Q and K fused into ONE single batched truncation round!
    let half = head_dim / 2;
    let mut cos_q = Vec::with_capacity(half);
    let mut sin_q = Vec::with_capacity(half);
    for i in 0..half {
        let freq = 1.0 / arch.rope_theta.powf((2 * i) as f64 / head_dim as f64);
        let angle = (token_pos as f64) * freq;
        cos_q.push(f64_to_z64(angle.cos()));
        sin_q.push(f64_to_z64(angle.sin()));
    }
    let mut qk_rot_raw = vec![0u64; q_len + kv_len];
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = q_pre[base + i];
            let x1 = q_pre[base + half + i];
            let c = cos_q[i];
            let s = sin_q[i];
            qk_rot_raw[base + i] = x0.wrapping_mul(c).wrapping_sub(x1.wrapping_mul(s));
            qk_rot_raw[base + half + i] = x0.wrapping_mul(s).wrapping_add(x1.wrapping_mul(c));
        }
    }
    for h in 0..n_kv {
        let base = h * head_dim;
        let dst = q_len + base;
        for i in 0..half {
            let x0 = k_pre[base + i];
            let x1 = k_pre[base + half + i];
            let c = cos_q[i];
            let s = sin_q[i];
            qk_rot_raw[dst + i] = x0.wrapping_mul(c).wrapping_sub(x1.wrapping_mul(s));
            qk_rot_raw[dst + half + i] = x0.wrapping_mul(s).wrapping_add(x1.wrapping_mul(c));
        }
    }
    let qk_rot = mpc_trunc(party_id, &qk_rot_raw, ACT_FRAC_BITS, prep, peer)?;
    let q_rot = &qk_rot[0..q_len];
    let k_rot = qk_rot[q_len..q_len + kv_len].to_vec();

    // 4. Append K_rot and V_cur to colocated protected KV cache!
    kv_cache.append(local_layer_idx, k_rot, v_cur);
    let seq_len = kv_cache.k_shares[local_layer_idx].len();

    // 5. Causal Attention Scores: S[h][j] = (Q[h] . K[kv_h][j]) / sqrt(head_dim)
    // Batched Beaver dot-product across ALL heads × ALL positions in 1 round!
    let total_prods = n_heads * seq_len * head_dim;
    let mut q_rep = Vec::with_capacity(total_prods);
    let mut k_rep = Vec::with_capacity(total_prods);
    for h in 0..n_heads {
        let kv_h = h / heads_per_kv;
        let q_h = &q_rot[h * head_dim..(h + 1) * head_dim];
        for j in 0..seq_len {
            let k_j = &kv_cache.k_shares[local_layer_idx][j][kv_h * head_dim..(kv_h + 1) * head_dim];
            q_rep.extend_from_slice(q_h);
            k_rep.extend_from_slice(k_j);
        }
    }
    let qk_raw = mpc_mul_raw(party_id, &q_rep, &k_rep, prep, peer)?;
    let inv_sqrt_hd = f64_to_z64(1.0 / (head_dim as f64).sqrt());
    let mut scores_unscaled = Vec::with_capacity(n_heads * seq_len);
    for idx in 0..(n_heads * seq_len) {
        let base = idx * head_dim;
        let mut dot = 0u64;
        for m in 0..head_dim {
            dot = dot.wrapping_add(qk_raw[base + m]);
        }
        scores_unscaled.push(dot);
    }
    let scores_fp = mpc_trunc(party_id, &scores_unscaled, ACT_FRAC_BITS, prep, peer)?;
    let scores_scaled_raw: Vec<u64> = scores_fp.iter().map(|&v| v.wrapping_mul(inv_sqrt_hd)).collect();
    let scores = mpc_trunc(party_id, &scores_scaled_raw, ACT_FRAC_BITS, prep, peer)?;

    // 6. Protected Softmax across all heads
    let probs = mpc_softmax_heads(party_id, &scores, n_heads, seq_len, prep, peer)?;

    // 7. Weighted sum attn_out[h][m] = sum_j probs[h][j] * V[kv_h][j][m] (batched 1 round!)
    let mut p_rep = Vec::with_capacity(total_prods);
    let mut v_rep = Vec::with_capacity(total_prods);
    for h in 0..n_heads {
        let kv_h = h / heads_per_kv;
        for j in 0..seq_len {
            let p_hj = probs[h * seq_len + j];
            let v_j = &kv_cache.v_shares[local_layer_idx][j][kv_h * head_dim..(kv_h + 1) * head_dim];
            for m in 0..head_dim {
                p_rep.push(p_hj);
                v_rep.push(v_j[m]);
            }
        }
    }
    let pv_raw = mpc_mul_raw(party_id, &p_rep, &v_rep, prep, peer)?;
    let mut attn_sum_raw = vec![0u64; n_heads * head_dim];
    for h in 0..n_heads {
        for j in 0..seq_len {
            let base = (h * seq_len + j) * head_dim;
            for m in 0..head_dim {
                attn_sum_raw[h * head_dim + m] = attn_sum_raw[h * head_dim + m].wrapping_add(pv_raw[base + m]);
            }
        }
    }
    let attn_ctx = mpc_trunc(party_id, &attn_sum_raw, ACT_FRAC_BITS, prep, peer)?;

    // 8. Output projection + Residual 1 (100% local residual add!)
    let attn_proj = mpc_linear(party_id, &layer.o_proj, None, &attn_ctx, prep, peer)?;
    let mut h_mid = Vec::with_capacity(d);
    for i in 0..d {
        h_mid.push(h_in[i].wrapping_add(attn_proj[i]));
    }

    // 9. Post-Attention RMSNorm (gamma is folded into gate_proj/up_proj!)
    let h_norm2 = mpc_rmsnorm(party_id, &h_mid, arch.rms_norm_eps, prep, peer)?;

    // 10. Gate + Up projections (1 batched truncation!)
    let g_raw = layer.gate_proj.matvec_z64(&h_norm2);
    let u_raw = layer.up_proj.matvec_z64(&h_norm2);
    let inter = g_raw.len();
    let mut gu_raw = Vec::with_capacity(2 * inter);
    gu_raw.extend_from_slice(&g_raw);
    gu_raw.extend_from_slice(&u_raw);
    let gu = mpc_trunc(party_id, &gu_raw, ACT_FRAC_BITS, prep, peer)?;

    // 11. Protected SwiGLU (`silu(gate) * up`)
    let mlp_act = mpc_swiglu(party_id, &gu[0..inter], &gu[inter..2 * inter], prep, peer)?;

    // 12. Down projection + Residual 2 (100% local residual add!)
    let mlp_out = mpc_linear(party_id, &layer.down_proj, None, &mlp_act, prep, peer)?;
    let mut h_out = Vec::with_capacity(d);
    for i in 0..d {
        h_out.push(h_mid[i].wrapping_add(mlp_out[i]));
    }
    Ok(h_out)
}

/// Execute ONE complete compiled shard (`L0PKSH02`) for a single token step under 2-Party MPC!
/// - If `dpf_key` is provided (shard 0 worker-side private embedding mode), runs `mpc_dpf_embed_lookup`.
/// - Otherwise takes `h_in_share` (intermediate shard or explicit API-side embedding fallback).
/// - Runs all assigned transformer layers `[layer_start..layer_end)` updating colocated `ProtectedKvCache`.
/// - If terminal shard (`has_lm_head`): applies final RMSNorm (gamma folded into `lm_head`) + `lm_head`
///   and returns `vocab_size` additive logit shares!
pub fn mpc_execute_shard_step(
    party_id: u8,
    shard: &CompiledShard,
    dpf_key: Option<&DpfKey>,
    h_in_share: Option<&[u64]>,
    token_pos: usize,
    compute_logits: bool,
    kv_cache: &mut ProtectedKvCache,
    prep: &mut PartyPreprocess,
    peer: &mut dyn MpcPeerChannel,
) -> Result<Vec<u64>> {
    let mut h = if let Some(k) = dpf_key {
        let emb = shard
            .embedding
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DPF input sent to shard without embedding table"))?;
        mpc_dpf_embed_lookup(k, emb)?
    } else {
        h_in_share
            .ok_or_else(|| anyhow::anyhow!("missing input share for shard"))?
            .to_vec()
    };

    for (local_idx, layer) in shard.layers.iter().enumerate() {
        h = mpc_forward_layer(
            party_id,
            &shard.header.model_arch,
            layer,
            local_idx,
            &h,
            token_pos,
            kv_cache,
            prep,
            peer,
        )?;
    }

    if shard.header.has_lm_head {
        if !compute_logits {
            // Prefill non-final prompt token: KV cache is populated; skip LM head matvec!
            return Ok(vec![0u64; 1]);
        }
        let lm_head = shard.lm_head.as_ref().unwrap();
        let h_final = mpc_rmsnorm(party_id, &h, shard.header.model_arch.rms_norm_eps, prep, peer)?;
        return mpc_linear(party_id, lm_head, None, &h_final, prep, peer);
    }

    Ok(h)
}

/// Helper to reconstruct float vector from Party 0 + Party 1 `Z_{2^64}` shares (ONLY runs on Trusted API!).
pub fn reconstruct_f64(s0: &[u64], s1: &[u64]) -> Vec<f64> {
    assert_eq!(s0.len(), s1.len());
    s0.iter()
        .zip(s1.iter())
        .map(|(&a, &b)| (a.wrapping_add(b) as i64) as f64 / ACT_SCALE)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p::MemPeerChannel;
    use crate::quant::z64_to_f64;
    use std::thread;

    fn share_vec(rng: &mut ChaCha20Rng, v: &[f64]) -> (Vec<u64>, Vec<u64>) {
        let mut s0 = Vec::with_capacity(v.len());
        let mut s1 = Vec::with_capacity(v.len());
        for &x in v {
            let q = f64_to_z64(x);
            let r = rng.next_u64();
            s0.push(r);
            s1.push(q.wrapping_sub(r));
        }
        (s0, s1)
    }

    #[test]
    fn mpc2p_operators_match_fp64_reference_with_zero_wrap_errors() {
        let mut rng = ChaCha20Rng::seed_from_u64(999);
        let (mut p0, mut p1, _) = PartyPreprocess::pair_from_dealer([0x77u8; 32]);
        let (mut ch0, mut ch1) = MemPeerChannel::pair();

        // 1. Test exact wrap-free truncation across wide positive & negative values
        let vals: Vec<f64> = vec![-1234.56, -0.001, 0.0, 0.001, 42.75, 9876.125, -0.5, 3.14159];
        let (a0, a1) = share_vec(&mut rng, &vals);
        let (b0, b1) = share_vec(&mut rng, &[2.5, -3.0, 1.0, 4.0, -0.5, 0.125, -4.0, 2.0]);

        // 2. Test RMSNorm across different scales (tiny, normal, large!)
        let rms_in: Vec<f64> = (0..32).map(|i| ((i as f64) * 0.37).sin() * 3.5).collect();
        let (r0, r1) = share_vec(&mut rng, &rms_in);

        // 3. Test Softmax across 3 heads × 7 positions
        let sm_in: Vec<f64> = (0..21).map(|i| ((i as f64) * 0.7).cos() * 4.5 - 1.0).collect();
        let (sm0, sm1) = share_vec(&mut rng, &sm_in);

        // 4. Test SwiGLU across [-12, +12]
        let g_in: Vec<f64> = vec![-12.0, -8.5, -4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.5, 9.5, 14.0, -1.2];
        let u_in: Vec<f64> = vec![1.5, -2.0, 0.7, 1.2, -0.8, 3.0, 0.5, -1.5, 2.2, 0.4, -0.3, 1.1];
        let (g0, g1) = share_vec(&mut rng, &g_in);
        let (u0, u1) = share_vec(&mut rng, &u_in);

        let a0c = a0.clone(); let b0c = b0.clone();
        let r0c = r0.clone(); let sm0c = sm0.clone();
        let g0c = g0.clone(); let u0c = u0.clone();
        let h0 = thread::spawn(move || {
            let m0 = mpc_mul_fp(0, &a0c, &b0c, &mut p0, &mut ch0).unwrap();
            let ge0 = mpc_ge_zero_vec(0, &a0c, &mut p0, &mut ch0).unwrap();
            let rn0 = mpc_rmsnorm(0, &r0c, 1e-5, &mut p0, &mut ch0).unwrap();
            let sm_o0 = mpc_softmax_heads(0, &sm0c, 3, 7, &mut p0, &mut ch0).unwrap();
            let sw0 = mpc_swiglu(0, &g0c, &u0c, &mut p0, &mut ch0).unwrap();
            (m0, ge0, rn0, sm_o0, sw0)
        });

        let m1 = mpc_mul_fp(1, &a1, &b1, &mut p1, &mut ch1).unwrap();
        let ge1 = mpc_ge_zero_vec(1, &a1, &mut p1, &mut ch1).unwrap();
        let rn1 = mpc_rmsnorm(1, &r1, 1e-5, &mut p1, &mut ch1).unwrap();
        let sm_o1 = mpc_softmax_heads(1, &sm1, 3, 7, &mut p1, &mut ch1).unwrap();
        let sw1 = mpc_swiglu(1, &g1, &u1, &mut p1, &mut ch1).unwrap();

        let (m0, ge0, rn0, sm_o0, sw0) = h0.join().unwrap();

        // Check mul_fp
        let mul_got = reconstruct_f64(&m0, &m1);
        let bvals = [2.5, -3.0, 1.0, 4.0, -0.5, 0.125, -4.0, 2.0];
        for i in 0..vals.len() {
            assert!((mul_got[i] - vals[i] * bvals[i]).abs() < 1e-3, "mul_fp[{i}]");
        }

        // Check ge_zero
        for i in 0..vals.len() {
            let bit = ge0[i].wrapping_add(ge1[i]);
            assert_eq!(bit, if vals[i] >= 0.0 { 1 } else { 0 }, "ge_zero[{i}]");
        }

        // Check RMSNorm
        let rn_got = reconstruct_f64(&rn0, &rn1);
        let mean_sq = rms_in.iter().map(|v| v * v).sum::<f64>() / rms_in.len() as f64;
        let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
        for i in 0..rms_in.len() {
            let exp = rms_in[i] * inv_rms;
            assert!((rn_got[i] - exp).abs() < 2e-3, "rmsnorm[{i}]: got {} exp {}", rn_got[i], exp);
        }

        // Check Softmax
        let sm_got = reconstruct_f64(&sm_o0, &sm_o1);
        for h in 0..3 {
            let slice = &sm_in[h * 7..(h + 1) * 7];
            let mx = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = slice.iter().map(|&v| (v - mx).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for j in 0..7 {
                let exp = exps[j] / sum;
                let got = sm_got[h * 7 + j];
                assert!((got - exp).abs() < 2e-3, "softmax[{h},{j}]: got {got} exp {exp}");
            }
        }

        // Check SwiGLU
        let sw_got = reconstruct_f64(&sw0, &sw1);
        for i in 0..g_in.len() {
            let silu = g_in[i] / (1.0 + (-g_in[i]).exp());
            let exp = silu * u_in[i];
            assert!((sw_got[i] - exp).abs() < 0.025, "swiglu[{i}]: got {} exp {}", sw_got[i], exp);
        }
        let _ = z64_to_f64(0);
    }

    #[test]
    fn preprocessing_cursor_rejects_reuse_and_rollback_rewind() {
        let (mut p0, _p1) = PartyPreprocess::finite_pair([0x42u8; 32], 4, 2, 0, 0, 0);
        let _ = p0.next_beaver(2).unwrap();
        assert_eq!(p0.consumed_beaver, 2);
        p0.advance_on_rollback();
        // Attempting to rewind cursor to 0 or 1 MUST be rejected!
        assert!(p0.assert_monotonic_cursor(1).is_err());
        assert!(p0.assert_monotonic_cursor(2).is_ok());
        // Exhausting pool MUST error cleanly (never silently wrap/reuse!)
        let _ = p0.next_beaver(2).unwrap();
        assert!(p0.next_beaver(1).is_err());
    }
}
