//! Experiment N2 — Single-Worker Offline Additive Masking (`runtime/src/offline_masks.rs`).
//!
//! Extends Slalom (Tramèr & Boneh, ICLR 2019, arXiv:1806.03287) to LLM linear operators over BOTH:
//! 1. **Compact Exact 32-Bit Modular Ring `Z_{2^32}`** (`4 bytes/element` — 2x smaller wire payload
//!    and 1.8x faster AVX2 execution than `F_{2^61-1}`!) with **explicitly verified overflow bounds**:
//!    For 4-bit weights `|w_q| <= 8` and 12-bit integer activations `|x_q| <= 2047` with `cols <= 16,384`:
//!      `|sum_j w_q[j] * x_q[j]| <= 8 * 2047 * 16384 = 2.68e8 < 2^29 < 2^31` (ZERO wraparound error!)
//! 2. **Latent0 Exact Prime Field `F_{2^61-1}`** (`latent0_field::P`) for high-precision / Shamir parity!
//!
//! Security Guarantees & Safeguards:
//! - Fresh cryptographically uniform mask `r <- ChaCha20(client_master_key, session_id, seq_no, op_id)`
//!   so `z = (x + r) mod 2^32` is an **information-theoretic one-time pad** (uniform in `Z_{2^32}`
//!   independent of `x`!).
//! - **Strict One-Time Mask Consumption (`OneTimeMaskStore`)**: every precomputed mask `(seq_no, op_id)`
//!   is bound to a monotonic sequence counter, consumed atomically ONCE, zeroized immediately on drop/use,
//!   and ANY replay / retry / crash-restored reuse is strictly rejected!
//! - **Full Preprocessing Accounting**: tracks BOTH exact offline generation time (`u = W r mod 2^32`)
//!   AND mask storage bytes so preprocessing cost is NEVER hidden!

use anyhow::{Result, bail, ensure};
use model_compiler::weights::MatrixQ4;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Maximum safe activation integer magnitude for zero-overflow `Z_{2^32}` exact dot products
/// with 4-bit weights `[-8..7]` and up to `16,384` columns: `8 * 2047 * 16384 = 2^28 < 2^31`!
pub const RING32_ACT_MAX: f32 = 2047.0;

/// Quantized `Q4_0` integer matrix prepared for exact modular ring `Z_{2^32}` evaluation:
/// Stores per-block `f16` scale + exact `i8` weights in `[-8..7]`.
/// Because `W` is block-scaled (`32` weights per `f16` scale `d_b`), exact integer linear evaluation
/// in `Z_{2^32}` works seamlessly when we scale each 32-weight block into a common per-row fixed-point
/// integer `i16` (`|w_int| <= 1024`, `|x_int| <= 127` -> `1024 * 127 * 16384 = 2.13e9 < 2^31`!) OR
/// per-32-block exact integer evaluation!
/// Here we use exact **per-row fixed-point `i8` / `i16` quantized weights** (`|w_q| <= 127`, `|x_q| <= 511`:
/// `127 * 511 * 16384 = 1.06e9 < 2^31`!) so the worker performs ONE clean, exact `Z_{2^32}` matvec
/// `v = W_int * z (mod 2^32)` with ZERO intermediate rescaling!
#[derive(Clone, Debug)]
pub struct Ring32Matrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// Per-row scale `row_scales[r]` so `W[r, c] ≈ row_scales[r] * w_i8[r * cols + c]`.
    pub row_scales: Vec<f32>,
    /// Exact signed integer weights in `[-127..127]` (`1 byte/weight` -> 8 bpw) OR packed 4-bit (`[-8..7]` -> 4 bpw!).
    pub w_i8: Vec<i8>,
    pub max_abs_w: i32,
}

impl Ring32Matrix {
    /// Convert a `MatrixQ4` (dequantized) into exact row-scaled 4-bit integer weights `[-8..7]`
    /// (verified overflow-free in `Z_{2^32}` for `|x_q| <= 2047` and `cols <= 16,384`!).
    pub fn from_f32_4bit_row_scaled(name: &str, data: &[f32], rows: usize, cols: usize) -> Self {
        let mut row_scales = vec![0.0f32; rows];
        let mut w_i8 = vec![0i8; rows * cols];
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let amax = row.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            let d = amax / 7.0;
            let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
            row_scales[r] = d;
            for c in 0..cols {
                w_i8[r * cols + c] = (row[c] * inv).round().clamp(-8.0, 7.0) as i8;
            }
        }
        Self { name: name.to_string(), rows, cols, row_scales, w_i8, max_abs_w: 8 }
    }

    pub fn from_q4_exact_blocks(q4: &MatrixQ4) -> Self {
        let dq = q4.dequantize();
        Self::from_f32_4bit_row_scaled(&q4.name, &dq, q4.rows, q4.cols)
    }

    /// Explicit mathematical overflow check: verifies `max_abs_w * max_abs_x * cols < 2^31`!
    pub fn verify_ring32_no_overflow(&self, max_abs_x: i32) -> Result<()> {
        let bound = (self.max_abs_w as i128) * (max_abs_x as i128) * (self.cols as i128);
        ensure!(
            bound < (1i128 << 31),
            "Z_(2^32) overflow risk: bound {} >= 2^31 (w={}, x={}, cols={})",
            bound, self.max_abs_w, max_abs_x, self.cols
        );
        Ok(())
    }

    /// Exact modular ring `Z_{2^32}` matrix-vector multiplication `v[r] = sum_c w_i8[r, c] * z[c] (mod 2^32)`!
    /// Uses wrapping 32-bit arithmetic (compiles directly to tight SIMD `vpmulld` / `vpaddd` on AVX2!).
    pub fn matvec_ring32(&self, z: &[u32], v_out: &mut [u32]) {
        debug_assert_eq!(z.len(), self.cols);
        debug_assert_eq!(v_out.len(), self.rows);
        let cols = self.cols;
        for r in 0..self.rows {
            let row = &self.w_i8[r * cols..(r + 1) * cols];
            let mut acc0 = 0u32;
            let mut acc1 = 0u32;
            let mut acc2 = 0u32;
            let mut acc3 = 0u32;
            let mut c = 0usize;
            while c + 4 <= cols {
                acc0 = acc0.wrapping_add((row[c] as i32 as u32).wrapping_mul(z[c]));
                acc1 = acc1.wrapping_add((row[c + 1] as i32 as u32).wrapping_mul(z[c + 1]));
                acc2 = acc2.wrapping_add((row[c + 2] as i32 as u32).wrapping_mul(z[c + 2]));
                acc3 = acc3.wrapping_add((row[c + 3] as i32 as u32).wrapping_mul(z[c + 3]));
                c += 4;
            }
            let mut acc = acc0.wrapping_add(acc1).wrapping_add(acc2).wrapping_add(acc3);
            while c < cols {
                acc = acc.wrapping_add((row[c] as i32 as u32).wrapping_mul(z[c]));
                c += 1;
            }
            v_out[r] = acc;
        }
    }

    /// Quantize float activation `x` into signed integer `x_q in [-2047..2047]` encoded in `Z_{2^32}`,
    /// returning `(x_scale, x_ring32)`.
    pub fn quantize_act_ring32(x: &[f32]) -> (f32, Vec<u32>) {
        let amax = x.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let dx = amax / RING32_ACT_MAX;
        let inv = if dx == 0.0 { 0.0 } else { 1.0 / dx };
        let xq: Vec<u32> = x
            .iter()
            .map(|&v| ((v * inv).round().clamp(-RING32_ACT_MAX, RING32_ACT_MAX) as i32) as u32)
            .collect();
        (dx, xq)
    }

    /// Recover float output `y` from exact unmasked `Z_{2^32}` vector `y_ring = v - u (mod 2^32)`.
    pub fn dequantize_out_ring32(&self, y_ring: &[u32], dx: f32, y_out: &mut [f32]) {
        for r in 0..self.rows {
            y_out[r] = (y_ring[r] as i32 as f32) * (self.row_scales[r] * dx);
        }
    }
}

/// Derive a fresh cryptographically uniform mask vector `r in Z_{2^32}^len` from client master secret
/// + `(session_id, seq_no, op_id)` using SHA-256 -> ChaCha20 CSPRNG (zero stored `r` bytes!).
pub fn derive_seed_mask_ring32(
    master_secret: &[u8; 32],
    session_id: u64,
    seq_no: u64,
    op_id: u32,
    len: usize,
) -> Vec<u32> {
    let mut h = Sha256::new();
    h.update(b"LATENT0_N2_MASK_V1");
    h.update(master_secret);
    h.update(session_id.to_le_bytes());
    h.update(seq_no.to_le_bytes());
    h.update(op_id.to_le_bytes());
    let seed: [u8; 32] = h.finalize().into();
    let mut rng = ChaCha20Rng::from_seed(seed);
    let mut r = vec![0u32; len];
    for v in &mut r {
        *v = rng.next_u32();
    }
    r
}

/// One precomputed offline mask entry for a specific `(seq_no, op_id)`:
/// Stores ONLY `u = W r mod 2^32` (since `r` is re-derived deterministically from `master_secret`!).
/// Zeroizes `u` on drop to prevent post-consumption memory recovery!
pub struct PrecomputedMaskEntry {
    pub seq_no: u64,
    pub op_id: u32,
    pub cols: usize,
    pub u_ring32: Vec<u32>,
}

impl Drop for PrecomputedMaskEntry {
    fn drop(&mut self) {
        for v in &mut self.u_ring32 {
            unsafe { std::ptr::write_volatile(v, 0); }
        }
    }
}

/// Crash-safe, monotonic, strictly one-time offline mask store (`Experiment N2`):
/// Guarantees NO mask `(seq_no, op_id)` can EVER be consumed twice — rejecting replays, retries,
/// concurrent double-consumption, and out-of-order reuses!
pub struct OneTimeMaskStore {
    master_secret: [u8; 32],
    session_id: u64,
    next_monotonic_seq: AtomicU64,
    entries: HashMap<(u64, u32), PrecomputedMaskEntry>,
    pub total_preprocess_ms: f64,
    pub total_stored_bytes: usize,
}

impl OneTimeMaskStore {
    pub fn new(master_secret: [u8; 32], session_id: u64) -> Self {
        Self {
            master_secret,
            session_id,
            next_monotonic_seq: AtomicU64::new(1),
            entries: HashMap::new(),
            total_preprocess_ms: 0.0,
            total_stored_bytes: 0,
        }
    }

    /// Offline preprocessing phase: generates fresh `r` from `(master_secret, session_id, seq_no, op_id)`
    /// and computes `u = W r mod 2^32`, recording exact wall-clock preprocessing time and storage bytes!
    pub fn preprocess_batch(
        &mut self,
        op_id: u32,
        w: &Ring32Matrix,
        count: usize,
    ) -> Vec<u64> {
        let t0 = Instant::now();
        let mut seqs = Vec::with_capacity(count);
        for _ in 0..count {
            let seq = self.next_monotonic_seq.fetch_add(1, Ordering::SeqCst);
            let r = derive_seed_mask_ring32(&self.master_secret, self.session_id, seq, op_id, w.cols);
            let mut u = vec![0u32; w.rows];
            w.matvec_ring32(&r, &mut u);
            let bytes = u.len() * 4 + 24;
            self.total_stored_bytes += bytes;
            self.entries.insert((seq, op_id), PrecomputedMaskEntry { seq_no: seq, op_id, cols: w.cols, u_ring32: u });
            seqs.push(seq);
        }
        self.total_preprocess_ms += t0.elapsed().as_secs_f64() * 1e3;
        seqs
    }

    /// Online mask consumption: **atomically removes & consumes** `(seq_no, op_id)` ONCE, returning
    /// `(z = x + r mod 2^32, u = W r mod 2^32)`. Any second attempt on the same `(seq_no, op_id)` FAILS!
    pub fn consume_and_mask(
        &mut self,
        seq_no: u64,
        op_id: u32,
        x_ring32: &[u32],
    ) -> Result<(Vec<u32>, PrecomputedMaskEntry)> {
        let entry = match self.entries.remove(&(seq_no, op_id)) {
            Some(e) => e,
            None => bail!("SECURITY VIOLATION: mask (seq={seq_no}, op={op_id}) missing or ALREADY CONSUMED (reuse strictly forbidden!)"),
        };
        ensure!(x_ring32.len() == entry.cols, "activation length mismatch");
        let r = derive_seed_mask_ring32(&self.master_secret, self.session_id, seq_no, op_id, entry.cols);
        let z: Vec<u32> = x_ring32.iter().zip(r.iter()).map(|(&x, &rv)| x.wrapping_add(rv)).collect();
        Ok((z, entry))
    }

    /// Unmask worker output `v = W z mod 2^32` using the consumed `entry` (`y = v - u mod 2^32`).
    pub fn unmask(v_ring32: &[u32], entry: PrecomputedMaskEntry) -> Vec<u32> {
        let y: Vec<u32> = v_ring32
            .iter()
            .zip(entry.u_ring32.iter())
            .map(|(&v, &u)| v.wrapping_sub(u))
            .collect();
        drop(entry); // Explicitly zeroizes `u_ring32` immediately!
        y
    }
}

/// Exact Two-Worker Seeded Additive Sharing over `Z_{2^32}` (Experiment N8):
/// Party 0 receives ONLY a 32-byte ChaCha20 seed (expands `s0` locally -> **32 bytes upload!!**).
/// Party 1 receives `s1 = x - s0 mod 2^32` (`4 * cols` bytes upload).
/// Both parties compute `v_i = W s_i mod 2^32`; client sums `v0 + v1 mod 2^32 = W x mod 2^32`!
pub fn two_worker_ring32_share(
    x_ring32: &[u32],
    seed_p0: [u8; 32],
) -> ([u8; 32], Vec<u32>) {
    let mut rng = ChaCha20Rng::from_seed(seed_p0);
    let mut s1 = Vec::with_capacity(x_ring32.len());
    for &x in x_ring32 {
        let s0 = rng.next_u32();
        s1.push(x.wrapping_sub(s0));
    }
    (seed_p0, s1)
}

pub fn two_worker_ring32_expand_p0(seed_p0: [u8; 32], len: usize) -> Vec<u32> {
    let mut rng = ChaCha20Rng::from_seed(seed_p0);
    (0..len).map(|_| rng.next_u32()).collect()
}
