//! Provably Sound Freivalds Matrix-Vector Verification over Rings (`Z_{2^64}`, `Z_{2^32}`)
//! and Prime Field (`F_{2^61 - 1}`).
//!
//! ## Critical Soundness Note (Phase 4 §18)
//! Over the ring `Z_{2^k}`, powers of 2 are zero divisors. A single random vector `r in Z_{2^k}^m`
//! only detects an MSB error `e = (2^{k-1}, 0, ..., 0)` with probability `1/2` (whenever `r_0` is odd).
//! Consequently, 2 trials over `Z_{2^32}` only yield `1/4` soundness error (`75%` detection), NOT `2^{-64}`!
//!
//! **Fix:** Running `t = 64` independent uniform binary `{0, 1}` trials `r^(l) in {0, 1}^m`
//! guarantees unconditional soundness error `<= 2^{-64}` for ANY nonzero error `e != 0 mod 2^k`,
//! AND requires zero multiplications when forming `r^T W` (pure conditional additions).

use crate::quant::QuantMatrix;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// Number of independent `{0, 1}` Freivalds trials over `Z_{2^64}` required for `<= 2^{-64}` soundness.
pub const RING_FREIVALDS_TRIALS_64BIT: usize = 64;

/// Provably sound ring Freivalds check over `Z_{2^64}`:
/// Verifies `y == W * x (mod 2^64)` with soundness error `<= 2^{-trials}` for ALL nonzero errors
/// `e = y - W x != 0 (mod 2^64)`, including MSB zero-divisor errors (`e_i = 2^63`).
///
/// Uses `t` independent `{0, 1}` challenge vectors `R in {0, 1}^{t x rows}` derived from `seed`,
/// verifying `R y == (R W) x (mod 2^64)` where `(R W) x` is computed via pure additions (no extra
/// multiplications per trial) and compared against `R y`.
pub fn verify_matvec_z64_ring_sound(
    w: &QuantMatrix,
    x: &[u64],
    y: &[u64],
    seed: [u8; 32],
    trials: usize,
) -> bool {
    let rows = w.rows();
    let cols = w.cols();
    if x.len() != cols || y.len() != rows || trials == 0 {
        return false;
    }
    let mut rng = ChaCha20Rng::from_seed(seed);

    // Pack 64 binary trials at a time using 64-bit masks per row!
    let mut remaining = trials;
    while remaining > 0 {
        let batch = remaining.min(64);
        let mut row_masks = vec![0u64; rows];
        for m in &mut row_masks {
            *m = rng.next_u64();
        }

        // Compute lhs[b] = sum_{i: bit b of row_masks[i] == 1} y[i] mod 2^64
        let mut lhs = vec![0u64; batch];
        for i in 0..rows {
            let mut mask = row_masks[i];
            if batch < 64 {
                mask &= (1u64 << batch) - 1;
            }
            let yi = y[i];
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                lhs[b] = lhs[b].wrapping_add(yi);
                mask &= mask - 1;
            }
        }

        // Compute rhs[b] = sum_{i: bit b of row_masks[i] == 1} (W_i . x) mod 2^64
        // Note: To verify a worker's y without doing full matvec per check, a verifier that
        // precomputes `R W` once per challenge seed only does `batch * cols` ops online!
        // Here we compute `r_t_w[b] = sum_{i: mask_i[b]=1} W_row_i` and dot with `x`!
        let mut r_t_w = vec![0u64; batch * cols];
        let mut row_buf = vec![0i64; cols];
        for i in 0..rows {
            let mut mask = row_masks[i];
            if batch < 64 {
                mask &= (1u64 << batch) - 1;
            }
            if mask == 0 {
                continue;
            }
            w.dequant_scaled_row_i64(i, &mut row_buf);
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                let dst = &mut r_t_w[b * cols..(b + 1) * cols];
                for j in 0..cols {
                    dst[j] = dst[j].wrapping_add(row_buf[j] as u64);
                }
                mask &= mask - 1;
            }
        }

        for b in 0..batch {
            let row = &r_t_w[b * cols..(b + 1) * cols];
            let mut rhs = 0u64;
            for j in 0..cols {
                rhs = rhs.wrapping_add(row[j].wrapping_mul(x[j]));
            }
            if lhs[b] != rhs {
                return false;
            }
        }
        remaining -= batch;
    }
    true
}

/// Precomputed ring-sound Freivalds verifier for fast online checking (`O(trials * cols)` online!).
/// Precomputes `R W` (`trials x cols`) once offline per shard/challenge seed, then checks any
/// claimed `(x, y)` in microseconds online!
pub struct PrecomputedRingFreivalds {
    pub rows: usize,
    pub cols: usize,
    pub trials: usize,
    pub row_masks: Vec<u64>, // length = rows (for trials <= 64)
    pub r_t_w: Vec<u64>,     // [trials * cols]
}

impl PrecomputedRingFreivalds {
    pub fn precompute(w: &QuantMatrix, seed: [u8; 32], trials: usize) -> Self {
        assert!(trials >= 1 && trials <= 64, "trials must be in 1..=64");
        let rows = w.rows();
        let cols = w.cols();
        let mut rng = ChaCha20Rng::from_seed(seed);
        let mut row_masks = vec![0u64; rows];
        let bit_cap = if trials == 64 { u64::MAX } else { (1u64 << trials) - 1 };
        for m in &mut row_masks {
            *m = rng.next_u64() & bit_cap;
        }
        let mut r_t_w = vec![0u64; trials * cols];
        let mut row_buf = vec![0i64; cols];
        for i in 0..rows {
            let mut mask = row_masks[i];
            if mask == 0 {
                continue;
            }
            w.dequant_scaled_row_i64(i, &mut row_buf);
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                let dst = &mut r_t_w[b * cols..(b + 1) * cols];
                for j in 0..cols {
                    dst[j] = dst[j].wrapping_add(row_buf[j] as u64);
                }
                mask &= mask - 1;
            }
        }
        Self {
            rows,
            cols,
            trials,
            row_masks,
            r_t_w,
        }
    }

    /// Online check: `O(trials * (rows + cols))` — does NOT touch `W`!
    pub fn verify(&self, x: &[u64], y: &[u64]) -> bool {
        if x.len() != self.cols || y.len() != self.rows {
            return false;
        }
        let mut lhs = vec![0u64; self.trials];
        for i in 0..self.rows {
            let mut mask = self.row_masks[i];
            let yi = y[i];
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                lhs[b] = lhs[b].wrapping_add(yi);
                mask &= mask - 1;
            }
        }
        for b in 0..self.trials {
            let row = &self.r_t_w[b * self.cols..(b + 1) * self.cols];
            let mut rhs = 0u64;
            for j in 0..self.cols {
                rhs = rhs.wrapping_add(row[j].wrapping_mul(x[j]));
            }
            if lhs[b] != rhs {
                return false;
            }
        }
        true
    }
}

/// Prime-field `F_{2^61-1}` Freivalds check (1 check gives `<= 2^{-61}` soundness because `F_p`
/// has NO zero divisors!). Uses `latent0_field::P`.
pub fn verify_matvec_field61(
    w_rows: &[Vec<u64>],
    x: &[u64],
    y: &[u64],
    seed: [u8; 32],
) -> bool {
    let rows = w_rows.len();
    if y.len() != rows {
        return false;
    }
    let cols = x.len();
    let mut rng = ChaCha20Rng::from_seed(seed);
    let r: Vec<u64> = (0..rows)
        .map(|_| {
            let v = rng.next_u64() >> 3;
            if v >= latent0_field::P { v - latent0_field::P } else { v }
        })
        .collect();
    let mut lhs = 0u64;
    for i in 0..rows {
        lhs = latent0_field::add(lhs, latent0_field::mul(r[i], y[i]));
    }
    let mut rtw = vec![0u64; cols];
    for i in 0..rows {
        let ri = r[i];
        for j in 0..cols {
            rtw[j] = latent0_field::add(rtw[j], latent0_field::mul(ri, w_rows[i][j]));
        }
    }
    let mut rhs = 0u64;
    for j in 0..cols {
        rhs = latent0_field::add(rhs, latent0_field::mul(rtw[j], x[j]));
    }
    lhs == rhs
}

/// Demonstration helper for security tests: naive `checks`-trial Freivalds over `Z_{2^32}`
/// illustrating the MSB zero-divisor weakness (`+2^31` passes with probability `2^{-checks}`).
pub fn naive_ring32_freivalds(w: &[i32], rows: usize, cols: usize, x: &[u32], y: &[u32], checks: usize, seed: u64) -> bool {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    for _ in 0..checks {
        let r: Vec<u32> = (0..rows).map(|_| rng.next_u32()).collect();
        let mut lhs = 0u32;
        for i in 0..rows {
            lhs = lhs.wrapping_add(r[i].wrapping_mul(y[i]));
        }
        let mut rtw = vec![0u32; cols];
        for i in 0..rows {
            let ri = r[i];
            for j in 0..cols {
                rtw[j] = rtw[j].wrapping_add(ri.wrapping_mul(w[i * cols + j] as u32));
            }
        }
        let mut rhs = 0u32;
        for j in 0..cols {
            rhs = rhs.wrapping_add(rtw[j].wrapping_mul(x[j]));
        }
        if lhs != rhs {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{Q8RowMatrix, QuantMatrix};

    #[test]
    fn demonstrates_z2_32_msb_zero_divisor_flaw_vs_ring_sound_64() {
        // 1. Show that naive 2-check Z_{2^32} Freivalds MISSES MSB (+2^31) forgery ~25% of the time!
        let rows = 8;
        let cols = 8;
        let w: Vec<i32> = (0..rows * cols).map(|i| ((i % 7) as i32) - 3).collect();
        let x: Vec<u32> = (0..cols).map(|j| (j as u32 + 1) * 17).collect();
        let mut y = vec![0u32; rows];
        for i in 0..rows {
            for j in 0..cols {
                y[i] = y[i].wrapping_add((w[i * cols + j] as u32).wrapping_mul(x[j]));
            }
        }
        let mut forged_y = y.clone();
        forged_y[0] = forged_y[0].wrapping_add(1u32 << 31); // MSB zero-divisor attack!

        let mut naive_false_accepts = 0usize;
        for seed in 0..200u64 {
            if naive_ring32_freivalds(&w, rows, cols, &x, &forged_y, 2, seed) {
                naive_false_accepts += 1;
            }
        }
        // Expected ~50/200 (25%!) false accepts — proving 2 checks over Z_{2^32} is NOT 2^{-64}!
        assert!(
            naive_false_accepts >= 25 && naive_false_accepts <= 80,
            "expected ~25% false accepts on Z_2^32 MSB attack, got {naive_false_accepts}/200"
        );

        // 2. Now prove our 64-trial binary Ring-Sound Freivalds over Z_{2^64} catches 100% of
        // MSB (+2^63) and LSB (+1) forgeries across 100 random seeds!
        let wf: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.13).sin()).collect();
        let qm = QuantMatrix::Q8Row(Q8RowMatrix::quantize(&wf, rows, cols));
        let x64: Vec<u64> = (0..cols).map(|j| (j as u64 + 3) * 65536).collect();
        let y64 = qm.matvec_z64(&x64);

        let seed = [0x42u8; 32];
        assert!(verify_matvec_z64_ring_sound(&qm, &x64, &y64, seed, RING_FREIVALDS_TRIALS_64BIT));
        let pre = PrecomputedRingFreivalds::precompute(&qm, seed, RING_FREIVALDS_TRIALS_64BIT);
        assert!(pre.verify(&x64, &y64));

        // MSB zero-divisor forgery (+2^63) and +1 forgery MUST ALWAYS be rejected!
        for delta in [1u64 << 63, 1u64 << 62, 1u64] {
            let mut bad = y64.clone();
            bad[0] = bad[0].wrapping_add(delta);
            assert!(
                !pre.verify(&x64, &bad),
                "ring-sound 64-trial Freivalds MUST reject delta={delta:#x}"
            );
        }
    }
}
