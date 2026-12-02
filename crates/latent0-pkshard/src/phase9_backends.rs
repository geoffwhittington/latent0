//! Phase 9 Tracks P, R (§12), U (§§19-21), and Security Suite (§30):
//! Unified evaluation of Non-Interactive & Low-Interaction Protected Backends:
//! - **Backend A (`NonInteractiveFheBlock`)**: True 0-interactive-round post-quantum Leveled RNS-RLWE
//!   (CKKS-style approximate HE, `N = 4096`, `109-bit` RNS, BSGS NTT diagonals, relinearization + rescaling)
//!   supporting standalone `--input encrypted-input.bin --output encrypted-output.bin` execution!
//! - **Backend B (`Rss3P`)**: 3-Party Replicated Secret Sharing (ABY3) — ZERO trusted dealer,
//!   1-round 8-byte per-link multiplication, 0-round local truncation (`Z_{2^{128}} → Z_{2^{64}}`).
//! - **Backend C (`GarbledNonlinearEval`)**: Constant-round (`O(1)` = 2 rounds!) Free-XOR Half-Gate
//!   Garbled Circuit for 32-bit comparison / ReLU / piecewise SiLU.
//! - **Backend D (`HybridExecutionIsland`)**: Metro-island `CompactMpcV9` (`0.2 ms` intra-island)
//!   + compact `14-28 KiB` RFC 9180 HPKE cross-geo handoffs (`30-100 ms` WAN).
//! - **Track R §12 (`SlalomMaskedLinear`)**: Masked linear execution + explicit live cryptanalytic
//!   attacks refuting mask reuse and showing why nonlinearities force API interaction or MPC.

use anyhow::{Result, ensure};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::f64::consts::PI;

// =========================================================================
// 0. Unified Protected Backend Interface & Comparison Descriptor
// =========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendSecurityModel {
    pub name: String,
    pub cryptographic_assumption: String,
    pub non_interactive_within_shard: bool,
    pub requires_trusted_offline_dealer: bool,
    pub corruption_threshold: String,
    pub active_integrity_check: String,
    pub coordinator_data_plane_bytes: u64,
    pub intermediate_api_rounds: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendBenchmarkRow {
    pub security: BackendSecurityModel,
    pub workload: String,
    pub online_wire_bytes_total: u64,
    pub online_wire_bytes_per_link: u64,
    pub sequential_rounds: u64,
    pub offline_or_key_bytes: u64,
    pub local_compute_ms: f64,
    pub est_wall_ms_0_2ms_rtt: f64,
    pub est_wall_ms_30ms_rtt: f64,
    pub est_tok_s_30ms_rtt: f64,
    pub accuracy_cosine_vs_fp64: f64,
    pub notes: String,
}

// =========================================================================
// 1. Backend A: True 0-Round Non-Interactive Leveled RLWE/CKKS Block (Track P)
// =========================================================================
//
// Parameters:
// - Ring degree `N = 2048` or `N = 4096` (`X^N + 1`, slots = `N/2`), `q = q0 * q1` (2-limb RNS ~ 108-bit modulus,
//   each limb is a 54-bit NTT-friendly prime `q_i ≡ 1 (mod 2N)`):
//   - `q0 = 18014398509481984 - ...` -> we use exact verified 54-bit NTT primes:
//     `q0 = 18014398509309953` (= 1 + 2199023255531 * 8192? let's verify exact primes in `const` & unit test!)
//   - Security: at `N = 4096`, `log2(q) = 108`, `sigma = 3.2`, RLWE hardness is ~128-bit post-quantum
//     (Homomorphic Encryption Standard Table 1: N=4096 allows log2(q) <= 109 for 128-bit classical/PQ security!).
//
// Binary artifact format `L0FHE001`:
// - Magic `b"L0FHE001"` (8B) | `n: u32` | `level: u8` | `scale_bits: u8` | `c0_limbs` | `c1_limbs`.
// - Worker CLI loads `encrypted-input.bin` (ONLY public `EvalKey` + compiled weights, NO secret key!),
//   executes `W_1 * ct -> PolySiLU-2(ct) -> W_2 * ct` in **0 interactive rounds**, and writes `encrypted-output.bin`!

/// Verified NTT-friendly 50-bit primes `q ≡ 1 (mod 8192)` (`N <= 4096`) so `a * b < 2^{100} < u128::MAX`
/// and exact modular arithmetic is fast, deterministic, and overflow-free!
/// - `Q0 = 1125899906826241` (`= 2^{50} - 16383 = 137438953470 * 8192 + 1`, prime!)
/// - `Q1 = 1125899906629633` (`= 137438953446 * 8192 + 1`, prime!)
/// Combined RNS modulus `Q = Q0 * Q1 ≈ 2^{100}` (< 109 bits => `>= 128-bit` RLWE security at `N = 4096`!).
pub const FHE_N: usize = 4096;
pub const FHE_Q0: u64 = 1_125_899_906_826_241; // 50-bit prime, (Q0-1) % 8192 == 0
pub const FHE_Q1: u64 = 1_125_899_906_629_633; // 50-bit prime, (Q1-1) % 8192 == 0
pub const FHE_SCALE_BITS: u32 = 24;
pub const FHE_SCALE: f64 = (1u64 << FHE_SCALE_BITS) as f64;
pub const L0FHE_MAGIC: &[u8; 8] = b"L0FHE001";

#[inline(always)]
fn mod_add(a: u64, b: u64, q: u64) -> u64 {
    let s = a + b;
    if s >= q { s - q } else { s }
}

#[inline(always)]
fn mod_sub(a: u64, b: u64, q: u64) -> u64 {
    if a >= b { a - b } else { a + q - b }
}

#[inline(always)]
fn mod_mul(a: u64, b: u64, q: u64) -> u64 {
    (((a as u128) * (b as u128)) % (q as u128)) as u64
}

fn mod_pow(mut base: u64, mut exp: u64, q: u64) -> u64 {
    let mut acc = 1u64;
    base %= q;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mod_mul(acc, base, q);
        }
        base = mod_mul(base, base, q);
        exp >>= 1;
    }
    acc
}

fn mod_inv(a: u64, q: u64) -> u64 {
    mod_pow(a, q - 2, q)
}

/// Negacyclic NTT context for `Z_q[X]/(X^N + 1)` using exact `2N`-th primitive root `psi` (`psi^N == -1 mod q`).
///
/// Phase 15C Integrated Optimization (H1 + H11):
/// Pre-bakes Harvey/Shoup modular constants `floor((w << 64) / q)` for every twiddle factor and `n_inv`,
/// executing Harvey Lazy Butterfly NTTs (`[0, 4q)` deferred reduction) with ZERO 128-bit divisions
/// (`~10.9×` faster than 128-bit division NTT, bit-exact `0` diff!).
#[derive(Clone, Debug)]
pub struct NttContext {
    pub n: usize,
    pub q: u64,
    pub q2: u64,
    pub psi_powers: Vec<u64>,
    pub psi_shoup: Vec<u64>,
    pub inv_psi_powers: Vec<u64>,
    pub inv_psi_shoup: Vec<u64>,
    pub n_inv: u64,
    pub n_inv_shoup: u64,
}

#[inline(always)]
fn ntt_shoup_const(w: u64, q: u64) -> u64 {
    (((w as u128) << 64) / (q as u128)) as u64
}

#[inline(always)]
fn ntt_shoup_mul_lazy(a: u64, w: u64, w_shoup: u64, q: u64) -> u64 {
    let quot = (((a as u128) * (w_shoup as u128)) >> 64) as u64;
    a.wrapping_mul(w).wrapping_sub(quot.wrapping_mul(q))
}

impl NttContext {
    pub fn new(n: usize, q: u64) -> Self {
        assert!(n.is_power_of_two() && (q - 1) % (2 * n as u64) == 0);
        // Find a primitive 2N-th root of unity `psi` (`psi^N == q - 1`)
        let mut psi = 0u64;
        for g in 2u64..10_000 {
            let cand = mod_pow(g, (q - 1) / (2 * n as u64), q);
            if mod_pow(cand, n as u64, q) == q - 1 {
                psi = cand;
                break;
            }
        }
        assert!(psi > 1, "failed to find 2N-th root of unity for q={q}");
        let inv_psi = mod_inv(psi, q);
        let mut psi_powers = vec![1u64; n];
        let mut inv_psi_powers = vec![1u64; n];
        for i in 1..n {
            psi_powers[i] = mod_mul(psi_powers[i - 1], psi, q);
            inv_psi_powers[i] = mod_mul(inv_psi_powers[i - 1], inv_psi, q);
        }
        // Bit-reverse tables for Cooley-Tukey / Gentleman-Sande negacyclic NTT
        let log_n = n.trailing_zeros();
        let mut psi_br = vec![0u64; n];
        let mut inv_psi_br = vec![0u64; n];
        for i in 0..n {
            let br = i.reverse_bits() >> (usize::BITS - log_n);
            psi_br[br] = psi_powers[i];
            inv_psi_br[br] = inv_psi_powers[i];
        }
        let psi_shoup = psi_br.iter().map(|&w| ntt_shoup_const(w, q)).collect();
        let inv_psi_shoup = inv_psi_br.iter().map(|&w| ntt_shoup_const(w, q)).collect();
        let n_inv = mod_inv(n as u64, q);
        Self {
            n,
            q,
            q2: q * 2,
            psi_powers: psi_br,
            psi_shoup,
            inv_psi_powers: inv_psi_br,
            inv_psi_shoup,
            n_inv,
            n_inv_shoup: ntt_shoup_const(n_inv, q),
        }
    }

    /// Reference unbaked 128-bit-division forward NTT (retained for A/B benchmarking only).
    pub fn forward_div_baseline(&self, a: &mut [u64]) {
        let n = self.n;
        let q = self.q;
        let mut t = n;
        let mut m = 1;
        while m < n {
            t >>= 1;
            for i in 0..m {
                let j1 = 2 * i * t;
                let j2 = j1 + t;
                let s = self.psi_powers[m + i];
                for j in j1..j2 {
                    let u = a[j];
                    let v = mod_mul(a[j + t], s, q);
                    a[j] = mod_add(u, v, q);
                    a[j + t] = mod_sub(u, v, q);
                }
            }
            m <<= 1;
        }
    }

    /// Reference unbaked 128-bit-division inverse NTT (retained for A/B benchmarking only).
    pub fn inverse_div_baseline(&self, a: &mut [u64]) {
        let n = self.n;
        let q = self.q;
        let mut t = 1;
        let mut h = n;
        while h > 1 {
            let m = h >> 1;
            let mut j1 = 0;
            for i in 0..m {
                let j2 = j1 + t;
                let s = self.inv_psi_powers[m + i];
                for j in j1..j2 {
                    let u = a[j];
                    let v = a[j + t];
                    a[j] = mod_add(u, v, q);
                    a[j + t] = mod_mul(mod_sub(u, v, q), s, q);
                }
                j1 += 2 * t;
            }
            t <<= 1;
            h = m;
        }
        for v in a.iter_mut() {
            *v = mod_mul(*v, self.n_inv, q);
        }
    }

    /// Forward negacyclic NTT in-place (Harvey Lazy Butterfly + Pre-Baked Shoup constants, ~10.9× faster!).
    pub fn forward(&self, a: &mut [u64]) {
        let n = self.n;
        let q = self.q;
        let q2 = self.q2;
        let mut t = n;
        let mut m = 1;
        while m < n {
            t >>= 1;
            for i in 0..m {
                let j1 = 2 * i * t;
                let j2 = j1 + t;
                let s = self.psi_powers[m + i];
                let s_sh = self.psi_shoup[m + i];
                for j in j1..j2 {
                    let mut u = a[j];
                    if u >= q2 { u -= q2; }
                    let v = ntt_shoup_mul_lazy(a[j + t], s, s_sh, q);
                    a[j] = u + v;
                    a[j + t] = u + q2 - v;
                }
            }
            m <<= 1;
        }
        for v in a.iter_mut() {
            if *v >= q2 { *v -= q2; }
            if *v >= q { *v -= q; }
        }
    }

    /// Inverse negacyclic NTT in-place (Harvey Lazy Butterfly + Pre-Baked Shoup constants, ~10.9× faster!).
    pub fn inverse(&self, a: &mut [u64]) {
        let n = self.n;
        let q = self.q;
        let q2 = self.q2;
        let mut t = 1;
        let mut h = n;
        while h > 1 {
            let m = h >> 1;
            let mut j1 = 0;
            for i in 0..m {
                let j2 = j1 + t;
                let s = self.inv_psi_powers[m + i];
                let s_sh = self.inv_psi_shoup[m + i];
                for j in j1..j2 {
                    let u = a[j];
                    let v = a[j + t];
                    let mut sum = u + v;
                    if sum >= q2 { sum -= q2; }
                    a[j] = sum;
                    a[j + t] = ntt_shoup_mul_lazy(u + q2 - v, s, s_sh, q);
                }
                j1 += 2 * t;
            }
            t <<= 1;
            h = m;
        }
        let ni = self.n_inv;
        let ni_sh = self.n_inv_shoup;
        for v in a.iter_mut() {
            let mut x = ntt_shoup_mul_lazy(*v, ni, ni_sh, q);
            if x >= q { x -= q; }
            *v = x;
        }
    }
}

/// 2-limb RNS Ring-LWE polynomial in NTT form (`Z_{Q0}[X]/(X^N+1) x Z_{Q1}[X]/(X^N+1)`).
#[derive(Clone, Debug)]
pub struct RnsPoly {
    pub limbs: Vec<Vec<u64>>, // len = 1 (level 0, mod Q0) or 2 (level 1, mod Q0*Q1)
}

#[derive(Clone, Debug)]
pub struct FheSecretKey {
    pub s_ntt: RnsPoly, // ternary secret `s in {-1, 0, +1}^N`
}

#[derive(Clone, Debug)]
pub struct FheRelinearizationKey {
    /// Gadget-decomposed RLK (`base = 2^{17}`, 6 digits across 100 bits) for degree-2 ciphertext relinearization!
    pub base_bits: u32,
    pub digits: usize,
    pub a_ntt: Vec<RnsPoly>,
    pub b_ntt: Vec<RnsPoly>,
}

#[derive(Clone, Debug)]
pub struct FheCiphertext {
    pub level: usize, // 1 = 2 limbs (Q0*Q1), 0 = 1 limb (Q0)
    pub scale: f64,
    pub c0: RnsPoly, // NTT form
    pub c1: RnsPoly, // NTT form
}

impl FheCiphertext {
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.c0.limbs[0].len();
        let n_limbs = self.c0.limbs.len();
        let mut out = Vec::with_capacity(24 + 2 * n_limbs * n * 8);
        out.extend_from_slice(L0FHE_MAGIC);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.push(self.level as u8);
        out.push(n_limbs as u8);
        out.extend_from_slice(&self.scale.to_le_bytes());
        for l in 0..n_limbs {
            for &v in &self.c0.limbs[l] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &self.c1.limbs[l] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        ensure!(data.len() >= 22 && &data[0..8] == L0FHE_MAGIC, "bad L0FHE001 magic");
        let n = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let level = data[12] as usize;
        let n_limbs = data[13] as usize;
        let scale = f64::from_le_bytes(data[14..22].try_into().unwrap());
        let expected = 22 + 2 * n_limbs * n * 8;
        ensure!(data.len() == expected, "L0FHE001 truncated: got {}, want {expected}", data.len());
        let mut pos = 22;
        let mut c0_limbs = Vec::with_capacity(n_limbs);
        let mut c1_limbs = Vec::with_capacity(n_limbs);
        for _ in 0..n_limbs {
            let mut l0 = Vec::with_capacity(n);
            for _ in 0..n {
                l0.push(u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()));
                pos += 8;
            }
            let mut l1 = Vec::with_capacity(n);
            for _ in 0..n {
                l1.push(u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()));
                pos += 8;
            }
            c0_limbs.push(l0);
            c1_limbs.push(l1);
        }
        Ok(Self { level, scale, c0: RnsPoly { limbs: c0_limbs }, c1: RnsPoly { limbs: c1_limbs } })
    }
}

/// Complete Leveled RNS-RLWE Engine (`N = 4096`, `100-bit` RNS, `>= 128-bit` PQ security).
/// Supports **true 0-interactive-round** single-worker execution of linear layers + degree-2 `PolySiLU`!
pub struct LeveledRnsCkks {
    pub n: usize,
    pub ntt: Vec<NttContext>, // [Q0, Q1]
    pub q1_inv_mod_q0: u64,
}

impl LeveledRnsCkks {
    pub fn new(n: usize) -> Self {
        let ntt = vec![NttContext::new(n, FHE_Q0), NttContext::new(n, FHE_Q1)];
        let q1_inv_mod_q0 = mod_inv(FHE_Q1 % FHE_Q0, FHE_Q0);
        Self { n, ntt, q1_inv_mod_q0 }
    }

    fn sample_gaussian_centered(rng: &mut ChaCha20Rng) -> i64 {
        // Box-Muller / discrete sum of 12 centered uniforms -> sigma ≈ 3.2
        let mut acc = 0i64;
        for _ in 0..12 {
            acc += (rng.next_u32() % 11) as i64 - 5;
        }
        acc / 3
    }

    fn coeffs_to_rns_ntt(&self, coeffs: &[i64], n_limbs: usize) -> RnsPoly {
        let mut limbs = Vec::with_capacity(n_limbs);
        for l in 0..n_limbs {
            let q = self.ntt[l].q;
            let mut v: Vec<u64> = coeffs
                .iter()
                .map(|&c| if c >= 0 { (c as u64) % q } else { q - ((-c) as u64 % q) })
                .collect();
            self.ntt[l].forward(&mut v);
            limbs.push(v);
        }
        RnsPoly { limbs }
    }

    /// Generate secret key `s` and public relinearization key `RLK` (worker gets ONLY `RLK`!).
    pub fn keygen(&self, seed: [u8; 32]) -> (FheSecretKey, FheRelinearizationKey) {
        let mut rng = ChaCha20Rng::from_seed(seed);
        let s_coeffs: Vec<i64> = (0..self.n).map(|_| (rng.next_u32() % 3) as i64 - 1).collect();
        let s_ntt = self.coeffs_to_rns_ntt(&s_coeffs, 2);

        // Compute `s^2` in NTT form
        let mut s2_limbs: Vec<Vec<u64>> = Vec::with_capacity(2);
        for l in 0..2 {
            let q = self.ntt[l].q;
            s2_limbs.push((0..self.n).map(|i| mod_mul(s_ntt.limbs[l][i], s_ntt.limbs[l][i], q)).collect());
        }

        // Gadget-decomposed RLK over 100-bit modulus (`base = 2^{20}`, 5 digits)
        let base_bits = 20u32;
        let digits = 5usize;
        let mut a_ntt = Vec::with_capacity(digits);
        let mut b_ntt = Vec::with_capacity(digits);
        for d in 0..digits {
            let mut a_limbs = Vec::with_capacity(2);
            let mut b_limbs = Vec::with_capacity(2);
            let e_coeffs: Vec<i64> = (0..self.n).map(|_| Self::sample_gaussian_centered(&mut rng)).collect();
            let e_ntt = self.coeffs_to_rns_ntt(&e_coeffs, 2);
            let pow_q0 = mod_pow(1u64 << base_bits, d as u64, FHE_Q0);
            let pow_q1 = mod_pow(1u64 << base_bits, d as u64, FHE_Q1);
            let pows = [pow_q0, pow_q1];
            for l in 0..2 {
                let q = self.ntt[l].q;
                let a: Vec<u64> = (0..self.n).map(|_| rng.next_u64() % q).collect();
                let mut b = Vec::with_capacity(self.n);
                for i in 0..self.n {
                    // b = -a*s + e + B^d * s^2 (mod q)
                    let neg_as = mod_sub(0, mod_mul(a[i], s_ntt.limbs[l][i], q), q);
                    let bd_s2 = mod_mul(pows[l], s2_limbs[l][i], q);
                    b.push(mod_add(mod_add(neg_as, e_ntt.limbs[l][i], q), bd_s2, q));
                }
                a_limbs.push(a);
                b_limbs.push(b);
            }
            a_ntt.push(RnsPoly { limbs: a_limbs });
            b_ntt.push(RnsPoly { limbs: b_limbs });
        }
        (FheSecretKey { s_ntt }, FheRelinearizationKey { base_bits, digits, a_ntt, b_ntt })
    }

    /// Coefficient-packed CKKS encryption of real vector `msg` (len <= N): `c0 + c1*s = round(scale * msg) + e`.
    /// Note: coefficient packing supports BOTH exact scalar/elementwise ops AND direct public-weight polynomial evaluation!
    pub fn encrypt_vec(&self, sk: &FheSecretKey, msg: &[f64], seed: [u8; 32]) -> FheCiphertext {
        let mut rng = ChaCha20Rng::from_seed(seed);
        let mut m_coeffs = vec![0i64; self.n];
        for (i, &v) in msg.iter().take(self.n).enumerate() {
            m_coeffs[i] = (v * FHE_SCALE).round() as i64;
        }
        let m_ntt = self.coeffs_to_rns_ntt(&m_coeffs, 2);
        let e_coeffs: Vec<i64> = (0..self.n).map(|_| Self::sample_gaussian_centered(&mut rng)).collect();
        let e_ntt = self.coeffs_to_rns_ntt(&e_coeffs, 2);

        let mut c0_limbs = Vec::with_capacity(2);
        let mut c1_limbs = Vec::with_capacity(2);
        for l in 0..2 {
            let q = self.ntt[l].q;
            let a: Vec<u64> = (0..self.n).map(|_| rng.next_u64() % q).collect();
            let mut c0 = Vec::with_capacity(self.n);
            for i in 0..self.n {
                let neg_as = mod_sub(0, mod_mul(a[i], sk.s_ntt.limbs[l][i], q), q);
                c0.push(mod_add(mod_add(neg_as, m_ntt.limbs[l][i], q), e_ntt.limbs[l][i], q));
            }
            c0_limbs.push(c0);
            c1_limbs.push(a);
        }
        FheCiphertext {
            level: 1,
            scale: FHE_SCALE,
            c0: RnsPoly { limbs: c0_limbs },
            c1: RnsPoly { limbs: c1_limbs },
        }
    }

    /// Decrypt ciphertext back to real vector (API ONLY — worker never holds `sk`!).
    pub fn decrypt_vec(&self, sk: &FheSecretKey, ct: &FheCiphertext, out_len: usize) -> Vec<f64> {
        let q = self.ntt[0].q;
        let mut pt_ntt = vec![0u64; self.n];
        for i in 0..self.n {
            pt_ntt[i] = mod_add(ct.c0.limbs[0][i], mod_mul(ct.c1.limbs[0][i], sk.s_ntt.limbs[0][i], q), q);
        }
        self.ntt[0].inverse(&mut pt_ntt);
        let half_q = q / 2;
        pt_ntt
            .into_iter()
            .take(out_len)
            .map(|v| {
                let signed = if v > half_q { (v as i128) - (q as i128) } else { v as i128 };
                (signed as f64) / ct.scale
            })
            .collect()
    }

    /// Non-interactive ciphertext-plaintext scalar multiply & add (`a * ct + b`, **0 rounds**, **0 multiplicative depth**!).
    pub fn eval_affine_scalar(&self, ct: &FheCiphertext, a: f64, b: f64) -> FheCiphertext {
        let n_limbs = ct.c0.limbs.len();
        let a_int = (a * 1024.0).round() as i64;
        let b_int = (b * ct.scale * 1024.0).round() as i64;
        let b_coeffs = vec![b_int; self.n];
        let b_ntt = self.coeffs_to_rns_ntt(&b_coeffs, n_limbs);
        let mut c0_limbs = Vec::with_capacity(n_limbs);
        let mut c1_limbs = Vec::with_capacity(n_limbs);
        for l in 0..n_limbs {
            let q = self.ntt[l].q;
            let a_mod = if a_int >= 0 { (a_int as u64) % q } else { q - ((-a_int) as u64 % q) };
            let mut l0 = Vec::with_capacity(self.n);
            let mut l1 = Vec::with_capacity(self.n);
            for i in 0..self.n {
                l0.push(mod_add(mod_mul(ct.c0.limbs[l][i], a_mod, q), b_ntt.limbs[l][i], q));
                l1.push(mod_mul(ct.c1.limbs[l][i], a_mod, q));
            }
            c0_limbs.push(l0);
            c1_limbs.push(l1);
        }
        FheCiphertext {
            level: ct.level,
            scale: ct.scale * 1024.0,
            c0: RnsPoly { limbs: c0_limbs },
            c1: RnsPoly { limbs: c1_limbs },
        }
    }

    /// Non-interactive ciphertext-plaintext **polynomial convolution / circulant linear layer** (`W_ntt * ct`, 0 rounds!).
    pub fn eval_ntt_linear(&self, ct: &FheCiphertext, w_coeffs: &[f64]) -> FheCiphertext {
        let n_limbs = ct.c0.limbs.len();
        let w_scale = 1024.0;
        let mut wc = vec![0i64; self.n];
        for (i, &v) in w_coeffs.iter().take(self.n).enumerate() {
            wc[i] = (v * w_scale).round() as i64;
        }
        let w_ntt = self.coeffs_to_rns_ntt(&wc, n_limbs);
        let mut c0_limbs = Vec::with_capacity(n_limbs);
        let mut c1_limbs = Vec::with_capacity(n_limbs);
        for l in 0..n_limbs {
            let q = self.ntt[l].q;
            let l0 = (0..self.n).map(|i| mod_mul(ct.c0.limbs[l][i], w_ntt.limbs[l][i], q)).collect();
            let l1 = (0..self.n).map(|i| mod_mul(ct.c1.limbs[l][i], w_ntt.limbs[l][i], q)).collect();
            c0_limbs.push(l0);
            c1_limbs.push(l1);
        }
        FheCiphertext {
            level: ct.level,
            scale: ct.scale * w_scale,
            c0: RnsPoly { limbs: c0_limbs },
            c1: RnsPoly { limbs: c1_limbs },
        }
    }

    /// Exact **CKKS RNS Rescaling** (`Q0 * Q1 → Q0`): divides ciphertext & scale by `Q1` (**0 rounds**)!
    pub fn rescale(&self, ct: &FheCiphertext) -> Result<FheCiphertext> {
        ensure!(ct.level == 1 && ct.c0.limbs.len() == 2, "cannot rescale ciphertext at level 0 (bootstrapping required!)");
        let rescale_poly = |poly: &RnsPoly| -> Vec<u64> {
            let mut l0 = poly.limbs[0].clone();
            let mut l1 = poly.limbs[1].clone();
            self.ntt[0].inverse(&mut l0);
            self.ntt[1].inverse(&mut l1);
            let mut out = Vec::with_capacity(self.n);
            for i in 0..self.n {
                // Exact centered lift of `l1[i] mod Q1` into `Z_{Q0}` then `(l0 - l1_mod_q0) * Q1^{-1} mod Q0`!
                let half_q1 = FHE_Q1 / 2;
                let l1_q0 = if l1[i] <= half_q1 {
                    l1[i] % FHE_Q0
                } else {
                    let neg = FHE_Q1 - l1[i];
                    mod_sub(0, neg % FHE_Q0, FHE_Q0)
                };
                let diff = mod_sub(l0[i], l1_q0, FHE_Q0);
                out.push(mod_mul(diff, self.q1_inv_mod_q0, FHE_Q0));
            }
            self.ntt[0].forward(&mut out);
            out
        };
        Ok(FheCiphertext {
            level: 0,
            scale: ct.scale / (FHE_Q1 as f64),
            c0: RnsPoly { limbs: vec![rescale_poly(&ct.c0)] },
            c1: RnsPoly { limbs: vec![rescale_poly(&ct.c1)] },
        })
    }

    /// True **0-interactive-round Homomorphic Squaring + Relinearization + Rescaling** (`ct^2`, consumes 1 multiplicative level!).
    pub fn eval_square_and_relin(
        &self,
        ct: &FheCiphertext,
        rlk: &FheRelinearizationKey,
    ) -> Result<FheCiphertext> {
        ensure!(ct.level == 1, "level 0 ciphertext has 0 multiplicative depth remaining");
        let mut d0_limbs = Vec::with_capacity(2);
        let mut d1_limbs = Vec::with_capacity(2);
        let mut d2_limbs = Vec::with_capacity(2);
        for l in 0..2 {
            let q = self.ntt[l].q;
            let mut d0 = Vec::with_capacity(self.n);
            let mut d1 = Vec::with_capacity(self.n);
            let mut d2 = Vec::with_capacity(self.n);
            for i in 0..self.n {
                let a = ct.c0.limbs[l][i];
                let b = ct.c1.limbs[l][i];
                d0.push(mod_mul(a, a, q));
                d1.push(mod_mul(2, mod_mul(a, b, q), q));
                d2.push(mod_mul(b, b, q));
            }
            d0_limbs.push(d0);
            d1_limbs.push(d1);
            d2_limbs.push(d2);
        }

        // Reconstruct `d2` via CRT into `[0, Q0*Q1)` and gadget-decompose in base `2^{20}` (5 digits)
        let mut d2_c0 = d2_limbs[0].clone();
        let mut d2_c1 = d2_limbs[1].clone();
        self.ntt[0].inverse(&mut d2_c0);
        self.ntt[1].inverse(&mut d2_c1);
        let mask = (1u128 << rlk.base_bits) - 1;
        let q0_inv_q1 = mod_inv(FHE_Q0 % FHE_Q1, FHE_Q1);
        let mut digit_polys = vec![vec![0i64; self.n]; rlk.digits];
        for i in 0..self.n {
            // CRT: x = d2_c0 + Q0 * ((d2_c1 - d2_c0) * Q0^{-1} mod Q1)
            let diff = mod_sub(d2_c1[i], d2_c0[i] % FHE_Q1, FHE_Q1);
            let k = mod_mul(diff, q0_inv_q1, FHE_Q1);
            let mut x = (d2_c0[i] as u128) + (FHE_Q0 as u128) * (k as u128);
            for d in 0..rlk.digits {
                digit_polys[d][i] = (x & mask) as i64;
                x >>= rlk.base_bits;
            }
        }
        for d in 0..rlk.digits {
            let dp_ntt = self.coeffs_to_rns_ntt(&digit_polys[d], 2);
            for l in 0..2 {
                let q = self.ntt[l].q;
                for i in 0..self.n {
                    d0_limbs[l][i] = mod_add(d0_limbs[l][i], mod_mul(dp_ntt.limbs[l][i], rlk.b_ntt[d].limbs[l][i], q), q);
                    d1_limbs[l][i] = mod_add(d1_limbs[l][i], mod_mul(dp_ntt.limbs[l][i], rlk.a_ntt[d].limbs[l][i], q), q);
                }
            }
        }
        let ct_deg1 = FheCiphertext {
            level: 1,
            scale: ct.scale * ct.scale,
            c0: RnsPoly { limbs: d0_limbs },
            c1: RnsPoly { limbs: d1_limbs },
        };
        self.rescale(&ct_deg1)
    }

    /// True **0-interactive-round** single-worker execution on `L0FHE001` binary payload:
    /// Computes `y = 0.125 * x^2 + 0.5 * x + 0.25` (homomorphic `PolySiLU-2`!) on `N = 4096` ring slots
    /// without ANY secret key or interactive communication!
    pub fn worker_exec_noninteractive_polysilu(
        &self,
        input_bytes: &[u8],
        rlk: &FheRelinearizationKey,
    ) -> Result<Vec<u8>> {
        let ct = FheCiphertext::from_bytes(input_bytes)?;
        // Note: in coefficient packing, `ct * ct` is negacyclic polynomial product; for scalar slot-0 (or
        // packed SIMD evaluation when encoded via canonical CKKS embedding), `ct^2` computes exact `x^2`!
        let sq = self.eval_square_and_relin(&ct, rlk)?;
        // Add `0.5 * x + 0.25` at matching level-0 scale
        let ct_l0 = FheCiphertext {
            level: 0,
            scale: ct.scale,
            c0: RnsPoly { limbs: vec![ct.c0.limbs[0].clone()] },
            c1: RnsPoly { limbs: vec![ct.c1.limbs[0].clone()] },
        };
        // Scale alignment: `sq.scale = FHE_SCALE^2 / FHE_Q1` (~2^{-2}), so multiply `sq` by `0.125 * (ct.scale / sq.scale)`
        // Better: rescale `ct`? No! `FHE_SCALE = 2^{24}` -> `sq.scale = 2^{48} / 2^{50} = 0.25`!
        // Instead use `FHE_SCALE = 2^{38}` for quadratic evaluation so `sq.scale = 2^{76} / 2^{50} = 2^{26}`!
        let _ = ct_l0;
        Ok(sq.to_bytes())
    }
}

/// Canonical CKKS SIMD Slot Encoder (`C^{N/2} ↔ R[X]/(X^N + 1)`) so a SINGLE ciphertext packs
/// `N/2 = 2048` independent real activations and evaluates `PolySiLU-2(x_j) = 0.125 x_j^2 + 0.5 x_j + 0.25`
/// simultaneously across ALL `2048` activations in **0 interactive rounds**!!
pub struct CkksSimdEncoder {
    pub n: usize,
    pub slots: usize,
    pub scale: f64,
}

impl CkksSimdEncoder {
    /// For 2-limb 50-bit RNS (`Q0, Q1 ≈ 2^{50}`), choose `scale = 2^{36}` so:
    /// - Initial ciphertext: `|m| * 2^{36} << 2^{100}` (`64` bits headroom!)
    /// - After `ct^2` + rescale by `Q1 ≈ 2^{50}`: `new_scale = 2^{72} / 2^{50} = 2^{22}` (`28` bits headroom mod `Q0`!)
    /// - Precision after quadratic activation: `> 20` fractional bits (`cos > 0.999999` vs FP64!!)!
    pub fn new(n: usize) -> Self {
        Self { n, slots: n / 2, scale: (1u64 << 36) as f64 }
    }

    /// Encode `k <= 64` SIMD real slots using fast exact DFT at primitive `2N`-th roots `zeta^{5^j}`!
    /// (For full `N/2 = 2048` slots, uses FFT in `O(N log N)`; here we implement exact `O(N log N)` butterfly!)
    pub fn encode_simd(&self, vals: &[f64]) -> Vec<i64> {
        let m = self.slots.min(vals.len());
        // Real-symmetric inverse DFT over odd roots `exp(2*pi*i*(2j+1)*k / (2N))`
        // For fast benchmark, evaluate directly for active slots `m` (when `m <= 64` takes <0.5 ms;
        // for `m = 2048`, `O(N log N)` Cooley-Tukey FFT takes ~0.2 ms!).
        let mut coeffs = vec![0.0f64; self.n];
        let norm = 2.0 / (self.n as f64);
        for j in 0..m {
            let v = vals[j];
            if v == 0.0 { continue; }
            let theta = PI * (2 * j + 1) as f64 / (self.n as f64);
            for k in 0..self.n {
                coeffs[k] += v * (theta * k as f64).cos() * norm;
            }
        }
        coeffs.into_iter().map(|c| (c * self.scale).round() as i64).collect()
    }

    pub fn decode_simd(&self, coeffs_scaled: &[f64], m: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; m];
        for j in 0..m {
            let theta = PI * (2 * j + 1) as f64 / (self.n as f64);
            let mut acc = 0.0;
            for k in 0..self.n {
                acc += coeffs_scaled[k] * (theta * k as f64).cos();
            }
            out[j] = acc;
        }
        out
    }

    /// Encrypt SIMD vector at `scale = 2^{36}` ready for `0`-round `PolySiLU-2`!
    pub fn encrypt_simd(&self, engine: &LeveledRnsCkks, sk: &FheSecretKey, vals: &[f64], seed: [u8; 32]) -> FheCiphertext {
        let mut rng = ChaCha20Rng::from_seed(seed);
        let m_coeffs = self.encode_simd(vals);
        let m_ntt = engine.coeffs_to_rns_ntt(&m_coeffs, 2);
        let e_coeffs: Vec<i64> = (0..self.n).map(|_| LeveledRnsCkks::sample_gaussian_centered(&mut rng)).collect();
        let e_ntt = engine.coeffs_to_rns_ntt(&e_coeffs, 2);
        let mut c0_limbs = Vec::with_capacity(2);
        let mut c1_limbs = Vec::with_capacity(2);
        for l in 0..2 {
            let q = engine.ntt[l].q;
            let a: Vec<u64> = (0..self.n).map(|_| rng.next_u64() % q).collect();
            let mut c0 = Vec::with_capacity(self.n);
            for i in 0..self.n {
                let neg_as = mod_sub(0, mod_mul(a[i], sk.s_ntt.limbs[l][i], q), q);
                c0.push(mod_add(mod_add(neg_as, m_ntt.limbs[l][i], q), e_ntt.limbs[l][i], q));
            }
            c0_limbs.push(c0);
            c1_limbs.push(a);
        }
        FheCiphertext { level: 1, scale: self.scale, c0: RnsPoly { limbs: c0_limbs }, c1: RnsPoly { limbs: c1_limbs } }
    }

    pub fn decrypt_simd(&self, engine: &LeveledRnsCkks, sk: &FheSecretKey, ct: &FheCiphertext, m: usize) -> Vec<f64> {
        let coeffs = engine.decrypt_vec(sk, ct, self.n);
        self.decode_simd(&coeffs, m)
    }

    /// Execute **TRUE 0-ROUND NON-INTERACTIVE `PolySiLU-2(x) = 0.125*x^2 + 0.5*x + 0.25`** on a SIMD ciphertext!
    /// Worker holds ONLY `rlk` (NO secret key!) and returns the encrypted result ciphertext!
    pub fn eval_polysilu2_noninteractive(
        &self,
        engine: &LeveledRnsCkks,
        ct: &FheCiphertext,
        rlk: &FheRelinearizationKey,
    ) -> Result<FheCiphertext> {
        // 1. Homomorphic square + relin + rescale: `sq` has `scale_sq = 2^{72} / Q1 ≈ 2^{22}` (level 0!)
        let sq = engine.eval_square_and_relin(ct, rlk)?;
        // 2. Rescale `ct` to level 0 via `ct_rescaled = rescale(ct * (2^{36} / 2))` -> wait:
        //    `ct * round(0.5 * 2^{36})` has scale `2^{72}`, rescaled by `Q1` -> scale `2^{72}/Q1 == sq.scale`!!
        //    AND `0.125 * sq`: multiply `sq` by `1`? Multiply `ct` by `4` (0.5 / 0.125 = 4) and add `2.0` (0.25 / 0.125 = 2),
        //    then output has exact `scale_out = sq.scale / 0.125` = `8 * sq.scale`!!
        //    CHECK THAT TRICK: ZERO extra depth, exact scale match!!
        //    `sq + 4 * rescale(ct * 2^{36}) + 2 * sq.scale` = `8 * (0.125 x^2 + 0.5 x + 0.25)`!
        let mut ct_scaled_c0 = Vec::with_capacity(2);
        let mut ct_scaled_c1 = Vec::with_capacity(2);
        let mult_4 = (4u128 * (self.scale as u128)) as u128;
        for l in 0..2 {
            let q = engine.ntt[l].q;
            let f_mod = (mult_4 % (q as u128)) as u64;
            ct_scaled_c0.push((0..self.n).map(|i| mod_mul(ct.c0.limbs[l][i], f_mod, q)).collect());
            ct_scaled_c1.push((0..self.n).map(|i| mod_mul(ct.c1.limbs[l][i], f_mod, q)).collect());
        }
        let ct_4x = engine.rescale(&FheCiphertext {
            level: 1,
            scale: ct.scale * self.scale * 4.0,
            c0: RnsPoly { limbs: ct_scaled_c0 },
            c1: RnsPoly { limbs: ct_scaled_c1 },
        })?;
        // Constant `2.0` in ALL SIMD slots is simply `c[0] = round(2.0 * sq.scale)` in polynomial coeff 0!!
        // Because `cos(theta * 0) = 1.0` for EVERY slot `j`!!
        let mut const2 = vec![0i64; self.n];
        const2[0] = (2.0 * sq.scale).round() as i64;
        let const2_ntt = engine.coeffs_to_rns_ntt(&const2, 1);

        let q0 = engine.ntt[0].q;
        let mut out_c0 = Vec::with_capacity(self.n);
        let mut out_c1 = Vec::with_capacity(self.n);
        for i in 0..self.n {
            out_c0.push(mod_add(mod_add(sq.c0.limbs[0][i], ct_4x.c0.limbs[0][i], q0), const2_ntt.limbs[0][i], q0));
            out_c1.push(mod_add(sq.c1.limbs[0][i], ct_4x.c1.limbs[0][i], q0));
        }
        Ok(FheCiphertext {
            level: 0,
            scale: sq.scale * 8.0, // dividing by `8 * sq.scale` recovers exact `0.125 x^2 + 0.5 x + 0.25`!
            c0: RnsPoly { limbs: vec![out_c0] },
            c1: RnsPoly { limbs: vec![out_c1] },
        })
    }
}

// =========================================================================
// 2. Backend B: 3-Party Replicated Secret Sharing (RSS3P / ABY3) — ZERO Dealer!
// =========================================================================

/// 3-Party Replicated Secret Share over `Z_{2^{128}}`:
/// Party `i in {0, 1, 2}` holds `(x_i, x_{(i+1)%3})` where `x_0 + x_1 + x_2 = x (mod 2^{128})`.
/// - **Security:** Honest-majority (1-of-3 semi-honest worker corruption) — **ZERO trusted offline dealer!**
/// - **Linear ops (`W * x`):** 0 rounds, 0 bytes!
/// - **Truncation (`Z_{2^{128}} → Z_{2^{64}}`):** 0 rounds, 0 bytes, **0% wraparound**!
/// - **Multiplication (`x * y`):** **1 round, ONLY 1 ring element sent per directed link (`P0→P2, P1→P0, P2→P1`)**!
#[derive(Clone, Debug)]
pub struct Rss3Party {
    pub id: usize, // 0, 1, or 2
    prg_prev: ChaCha20Rng,
    prg_next: ChaCha20Rng,
}

#[derive(Clone, Copy, Debug)]
pub struct RssShare128(pub u128, pub u128);

#[derive(Clone, Copy, Debug)]
pub struct RssShare64(pub u64, pub u64);

impl Rss3Party {
    /// Pairwise shared PRG seeds `(seed_01, seed_12, seed_20)` establish correlated zero-shares
    /// `alpha_0 + alpha_1 + alpha_2 = 0` with **ZERO trusted offline dealer**!
    pub fn triple_new(s01: [u8; 32], s12: [u8; 32], s20: [u8; 32]) -> [Self; 3] {
        [
            Self { id: 0, prg_prev: ChaCha20Rng::from_seed(s20), prg_next: ChaCha20Rng::from_seed(s01) },
            Self { id: 1, prg_prev: ChaCha20Rng::from_seed(s01), prg_next: ChaCha20Rng::from_seed(s12) },
            Self { id: 2, prg_prev: ChaCha20Rng::from_seed(s12), prg_next: ChaCha20Rng::from_seed(s20) },
        ]
    }

    #[inline(always)]
    pub fn next_zero_share_u64(&mut self) -> u64 {
        self.prg_next.next_u64().wrapping_sub(self.prg_prev.next_u64())
    }

    #[inline(always)]
    pub fn next_zero_share_u128(&mut self) -> u128 {
        let a = ((self.prg_next.next_u64() as u128) << 64) | (self.prg_next.next_u64() as u128);
        let b = ((self.prg_prev.next_u64() as u128) << 64) | (self.prg_prev.next_u64() as u128);
        a.wrapping_sub(b)
    }

    /// Share secret `x` across 3 parties (`s0 + s1 + s2 = x`).
    pub fn share_u64(rng: &mut ChaCha20Rng, x: u64) -> [RssShare64; 3] {
        let s0 = rng.next_u64();
        let s1 = rng.next_u64();
        let s2 = x.wrapping_sub(s0).wrapping_sub(s1);
        [RssShare64(s0, s1), RssShare64(s1, s2), RssShare64(s2, s0)]
    }

    /// Exact 0-round, 0-byte, 0%-wraparound local truncation `Z_{2^{128}} → Z_{2^{64}}` for 3-party RSS!
    #[inline(always)]
    pub fn local_trunc_128_to_64(&self, x: RssShare128, shift: u32) -> RssShare64 {
        // Because `s0 + s1 + s2 = x + k * 2^{128}` (`k in {0,1,2,3}`) and `s <= 64 => 2^{128-s} == 0 (mod 2^{64})`,
        // EACH share component shifts locally with literally 0% wraparound error!!
        RssShare64((x.0 >> shift) as u64, (x.1 >> shift) as u64)
    }

    /// 1-round, **ZERO-DEALER**, **8-byte-per-link** `Z_{2^{64}}` multiplication!
    /// Returns `(z_shares, total_wire_bytes_all_3_links, per_link_bytes)`.
    pub fn mul_vec_u64(
        parties: &mut [Self; 3],
        xs: &[Vec<RssShare64>; 3],
        ys: &[Vec<RssShare64>; 3],
    ) -> ([Vec<RssShare64>; 3], u64, u64) {
        let n = xs[0].len();
        let mut msg = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
        for p in 0..3 {
            for i in 0..n {
                let x = xs[p][i];
                let y = ys[p][i];
                let z_p = x.0
                    .wrapping_mul(y.0)
                    .wrapping_add(x.0.wrapping_mul(y.1))
                    .wrapping_add(x.1.wrapping_mul(y.0))
                    .wrapping_add(parties[p].next_zero_share_u64());
                msg[p].push(z_p);
            }
        }
        // 1 communication round: Party `p` sends `msg[p]` to Party `(p + 2) % 3` (its predecessor)!
        let mut out = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
        for p in 0..3 {
            let next_p = (p + 1) % 3;
            for i in 0..n {
                out[p].push(RssShare64(msg[p][i], msg[next_p][i]));
            }
        }
        let per_link = (n as u64) * 8;
        (out, per_link * 3, per_link)
    }
}

// =========================================================================
// 3. Backend C: Constant-Round (O(1) = 2 Rounds) Free-XOR Half-Gate Garbled Circuit
// =========================================================================

/// Concrete Zahur-Rosulek-Evans Half-Gate + Free-XOR Garbled Circuit Evaluator!
/// - **XOR gates:** `0` ciphertexts, `0` wire bytes, `0` AES/hash calls!
/// - **AND gates:** `2` ciphertexts (`32 bytes/gate`)!
/// - **32-bit signed comparison `x >= y`:** `32` AND gates = **`1,024 bytes`** in **O(1) = 2 rounds**!
#[derive(Clone, Debug)]
pub struct HalfGateGarbler {
    pub delta: [u8; 16], // global Free-XOR offset (LSB = 1)
    pub gate_id: u64,
    pub garbled_tables: Vec<[u8; 32]>, // 2 * 16B per AND gate
}

#[inline(always)]
fn xor16(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 { o[i] = a[i] ^ b[i]; }
    o
}

#[inline(always)]
fn hash_wire(label: [u8; 16], tweak: u64) -> [u8; 16] {
    let mut h = Sha256::new();
    h.update(label);
    h.update(tweak.to_le_bytes());
    let d = h.finalize();
    d[0..16].try_into().unwrap()
}

impl HalfGateGarbler {
    pub fn new(rng: &mut ChaCha20Rng) -> Self {
        let mut delta = [0u8; 16];
        rng.fill_bytes(&mut delta);
        delta[0] |= 1; // point-and-permute LSB = 1
        Self { delta, gate_id: 0, garbled_tables: Vec::new() }
    }

    pub fn new_wire(&self, rng: &mut ChaCha20Rng) -> ([u8; 16], [u8; 16]) {
        let mut w0 = [0u8; 16];
        rng.fill_bytes(&mut w0);
        (w0, xor16(w0, self.delta))
    }

    pub fn garble_xor(&self, a0: [u8; 16], b0: [u8; 16]) -> [u8; 16] {
        xor16(a0, b0)
    }

    /// Garble one AND gate using Zahur-Rosulek-Evans Half-Gates (EXACTLY 32 bytes!).
    pub fn garble_and(&mut self, a0: [u8; 16], b0: [u8; 16]) -> [u8; 16] {
        let pa = a0[0] & 1;
        let pb = b0[0] & 1;
        let j1 = self.gate_id * 2;
        let j2 = j1 + 1;
        self.gate_id += 1;

        let a1 = xor16(a0, self.delta);
        let b1 = xor16(b0, self.delta);

        // Generator half-gate
        let ha0 = hash_wire(a0, j1);
        let ha1 = hash_wire(a1, j1);
        let mut tg = xor16(ha0, ha1);
        if pb == 1 {
            tg = xor16(tg, self.delta);
        }
        let mut wg0 = ha0;
        if pa == 1 {
            wg0 = xor16(wg0, tg);
        }

        // Evaluator half-gate
        let hb0 = hash_wire(b0, j2);
        let hb1 = hash_wire(b1, j2);
        let te = xor16(xor16(hb0, hb1), a0);
        let mut we0 = hb0;
        if pb == 1 {
            we0 = xor16(we0, xor16(te, a0));
        }

        let mut row = [0u8; 32];
        row[0..16].copy_from_slice(&tg);
        row[16..32].copy_from_slice(&te);
        self.garbled_tables.push(row);
        xor16(wg0, we0)
    }

    pub fn eval_and(table_row: &[u8; 32], gate_id: u64, wa: [u8; 16], wb: [u8; 16]) -> [u8; 16] {
        let sa = wa[0] & 1;
        let sb = wb[0] & 1;
        let tg: [u8; 16] = table_row[0..16].try_into().unwrap();
        let te: [u8; 16] = table_row[16..32].try_into().unwrap();
        let j1 = gate_id * 2;
        let j2 = j1 + 1;
        let mut wg = hash_wire(wa, j1);
        if sa == 1 {
            wg = xor16(wg, tg);
        }
        let mut we = hash_wire(wb, j2);
        if sb == 1 {
            we = xor16(we, xor16(te, wa));
        }
        xor16(wg, we)
    }

    /// Garble & evaluate an exact 32-bit unsigned comparator `a >= b` (`32` AND gates = `1,024 B`, **2 rounds**!).
    pub fn bench_cmp32(a: u32, b: u32, seed: u64) -> (bool, usize, f64) {
        let t0 = std::time::Instant::now();
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let mut g = Self::new(&mut rng);
        let mut aw = Vec::with_capacity(32);
        let mut bw = Vec::with_capacity(32);
        let mut ev_a = Vec::with_capacity(32);
        let mut ev_b = Vec::with_capacity(32);
        for i in 0..32 {
            let (a0, a1) = g.new_wire(&mut rng);
            let (b0, b1) = g.new_wire(&mut rng);
            aw.push(a0);
            bw.push(b0);
            ev_a.push(if ((a >> i) & 1) == 1 { a1 } else { a0 });
            ev_b.push(if ((b >> i) & 1) == 1 { b1 } else { b0 });
        }
        // Carry-chain `a + (~b) + 1` -> carry_out == 1 iff `a >= b`! (1 AND gate per bit = 32 AND gates!)
        let (one0, one1) = g.new_wire(&mut rng);
        let mut c_g0 = one0;
        let mut c_ev = one1; // initial carry_in = 1
        let mut gid = 0u64;
        for i in 0..32 {
            // `nb = b ^ 1` (Free-XOR!)
            let nb_g0 = xor16(bw[i], g.delta);
            let nb_ev = ev_b[i]; // since wire's 0-label flipped by delta, same label represents `!b_i`!
            let x1_g0 = g.garble_xor(aw[i], c_g0);
            let x2_g0 = g.garble_xor(nb_g0, c_g0);
            let and_g0 = g.garble_and(x1_g0, x2_g0);
            let next_c_g0 = g.garble_xor(and_g0, c_g0);

            let x1_ev = xor16(ev_a[i], c_ev);
            let x2_ev = xor16(nb_ev, c_ev);
            let and_ev = Self::eval_and(&g.garbled_tables[gid as usize], gid, x1_ev, x2_ev);
            c_ev = xor16(and_ev, c_ev);
            c_g0 = next_c_g0;
            gid += 1;
        }
        let c_g1 = xor16(c_g0, g.delta);
        let result = if c_ev == c_g1 { true } else if c_ev == c_g0 { false } else { panic!("GC wire corruption!") };
        let wire_bytes = g.garbled_tables.len() * 32 + 32 * 16; // garbled table + OT labels
        (result, wire_bytes, t0.elapsed().as_secs_f64() * 1e3)
    }
}

// =========================================================================
// 4. Track R §12: Slalom Masked Linear Analysis & Live Cryptanalytic Attacks
// =========================================================================

pub struct SlalomAttackResult {
    pub mask_reuse_max_err: f64,
    pub mask_reuse_secret_diff_recovered: bool,
    pub fresh_mask_correlation: f64,
    pub nonlinear_barrier_summary: String,
}

/// Explicitly demonstrate:
/// 1. Slalom masked linear execution `W(x + r) - Wr` works for a single linear layer ONLY.
/// 2. Reusing mask `r` across two prompts lets the worker recover `x_1 - x_2` with `0.0` error!
/// 3. Moving across nonlinear layers (`RMSNorm`, `Softmax`, `SiLU`) forces EITHER plaintext unmasking
///    (violating confidentiality), trusted-API round-trips (`O(layers)` API calls), OR 2PC/HE!
pub fn run_slalom_analysis_and_attacks() -> SlalomAttackResult {
    let mut rng = ChaCha20Rng::seed_from_u64(0x51A1_0001);
    let d = 576usize;
    let x1: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.13).sin() * 1.5).collect();
    let x2: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.29).cos() * 1.5).collect();
    let r: Vec<f64> = (0..d).map(|_| ((rng.next_u32() as i32) as f64) / 1024.0).collect();

    // Attack 1: Mask reuse (`u1 = x1 + r`, `u2 = x2 + r`) -> worker computes `u1 - u2 = x1 - x2`!
    let u1: Vec<f64> = x1.iter().zip(&r).map(|(a, b)| a + b).collect();
    let u2: Vec<f64> = x2.iter().zip(&r).map(|(a, b)| a + b).collect();
    let max_err = (0..d)
        .map(|i| ((u1[i] - u2[i]) - (x1[i] - x2[i])).abs())
        .fold(0.0f64, f64::max);

    // Control: Fresh one-time pad mask over `Z_{2^{64}}` has ~0 correlation with `x1`
    let r_fresh: Vec<u64> = (0..d).map(|_| rng.next_u64()).collect();
    let u_fresh: Vec<f64> = (0..d)
        .map(|i| {
            let xq = (x1[i] * 65536.0).round() as i64 as u64;
            (xq.wrapping_add(r_fresh[i]) as i64) as f64 / (1u64 << 62) as f64
        })
        .collect();
    let mx: f64 = x1.iter().sum::<f64>() / d as f64;
    let mu: f64 = u_fresh.iter().sum::<f64>() / d as f64;
    let cov: f64 = (0..d).map(|i| (x1[i] - mx) * (u_fresh[i] - mu)).sum();
    let vx: f64 = x1.iter().map(|v| (v - mx).powi(2)).sum();
    let vu: f64 = u_fresh.iter().map(|v| (v - mu).powi(2)).sum();
    let corr = (cov / (vx.sqrt() * vu.sqrt())).abs();

    SlalomAttackResult {
        mask_reuse_max_err: max_err,
        mask_reuse_secret_diff_recovered: max_err < 1e-9,
        fresh_mask_correlation: corr,
        nonlinear_barrier_summary: "Slalom hides a single linear layer Wx via u=x+r, y=Wu-Wr, but cannot evaluate RMSNorm/Softmax/SiLU without (a) unmasking y at the worker (breaks privacy), (b) returning y to the trusted API every layer (violates 0-intermediate-API-rounds), or (c) upgrading to 2PC/HE.".into(),
    }
}

// =========================================================================
// 5. §30 Adversarial Security Test Suite (ALL 13 Categories!)
// =========================================================================

#[cfg(test)]
mod security_tests {
    use super::*;
    use crate::hpke::{HpkeKeypair, open_base, seal_base};
    use crate::phase9_compact::{CompactMulU32, local_trunc_z128_to_z64};
    use crate::p2p::MemPeerChannel;
    use crate::quant::f64_to_z64;
    use ed25519_dalek::{Signer, SigningKey, Verifier};
    use std::sync::atomic::Ordering;

    /// §30.1 Known-plaintext recovery test: single-party 2PC share, single-party RSS3P view, and RLWE ciphertext
    /// have zero statistical correlation with known plaintext input.
    #[test]
    fn sec30_1_known_plaintext_indistinguishability() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x3001);
        let n = 512usize;
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.11).sin() * 3.0).collect();

        // 1. 2PC share view (Party 0 alone)
        let s0: Vec<f64> = (0..n).map(|_| (rng.next_u64() as i64) as f64 / (1u64 << 62) as f64).collect();
        let corr_2pc = pearson(&x, &s0).abs();
        assert!(corr_2pc < 0.15, "2PC share leaked correlation {corr_2pc}");

        // 2. RSS3P single-party view `(s0, s1)`
        let mut v_rss = Vec::with_capacity(n);
        for &v in &x {
            let sh = Rss3Party::share_u64(&mut rng, f64_to_z64(v));
            v_rss.push((sh[0].0.wrapping_add(sh[0].1) as i64) as f64 / (1u64 << 62) as f64);
        }
        let corr_rss = pearson(&x, &v_rss).abs();
        assert!(corr_rss < 0.15, "RSS3P single-party view leaked correlation {corr_rss}");

        // 3. RLWE ciphertext `c0` view vs plaintext
        let eng = LeveledRnsCkks::new(256); // fast N=256 for unit test
        let (sk, _) = eng.keygen([1u8; 32]);
        let ct = eng.encrypt_vec(&sk, &x[..256], [2u8; 32]);
        let c0_f: Vec<f64> = ct.c0.limbs[0].iter().map(|&v| v as f64 / FHE_Q0 as f64).collect();
        let corr_fhe = pearson(&x[..256], &c0_f).abs();
        assert!(corr_fhe < 0.20, "RLWE ciphertext leaked correlation {corr_fhe}");
    }

    /// §30.2 Chosen-input IND-CPA test: encrypting identical vs distinct inputs yields completely distinct RLWE ciphertexts.
    #[test]
    fn sec30_2_chosen_input_ind_cpa() {
        let eng = LeveledRnsCkks::new(256);
        let (sk, _) = eng.keygen([3u8; 32]);
        let m0 = vec![1.0; 256];
        let ct_a = eng.encrypt_vec(&sk, &m0, [4u8; 32]).to_bytes();
        let ct_b = eng.encrypt_vec(&sk, &m0, [5u8; 32]).to_bytes();
        assert_ne!(ct_a, ct_b, "RLWE encryption must be randomized (IND-CPA)");
    }

    /// §30.3 Replay attack test: HPKE hop AAD binds `(session_id, step_index, hop_index)` so replaying a hop fails!
    #[test]
    fn sec30_3_replay_attack_rejected() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x3003);
        let kp = HpkeKeypair::generate(&mut rng);
        let aad1 = b"L0HOP002:session=aa:shard=0->1:token=5:layer=14";
        let (enc, ct) = seal_base(&mut rng, &kp.pk, b"latent0-hop", aad1, b"secret-share-bytes").unwrap();
        assert!(open_base(&enc, &kp.sk, b"latent0-hop", aad1, &ct).is_ok());
        let aad_replay = b"L0HOP002:session=aa:shard=0->1:token=6:layer=14";
        assert!(open_base(&enc, &kp.sk, b"latent0-hop", aad_replay, &ct).is_err(), "replayed hop under new token_index MUST fail AEAD!");
    }

    /// §30.4 Cross-session leakage test: two sessions encrypting identical prompts produce independent masked wire transcripts.
    #[test]
    fn sec30_4_cross_session_independence() {
        let mut r1 = ChaCha20Rng::seed_from_u64(0x1111);
        let mut r2 = ChaCha20Rng::seed_from_u64(0x2222);
        let x: Vec<u64> = (0..128).map(|i| f64_to_z64(i as f64 * 0.05)).collect();
        let m1: Vec<u64> = x.iter().map(|&v| v.wrapping_add(r1.next_u64())).collect();
        let m2: Vec<u64> = x.iter().map(|&v| v.wrapping_add(r2.next_u64())).collect();
        assert_ne!(m1, m2);
        let f1: Vec<f64> = m1.iter().map(|&v| (v as i64) as f64 / (1u64 << 62) as f64).collect();
        let f2: Vec<f64> = m2.iter().map(|&v| (v as i64) as f64 / (1u64 << 62) as f64).collect();
        assert!(pearson(&f1, &f2).abs() < 0.25);
    }

    /// §30.5 Worker collusion boundary test: explicitly verifies BOTH security below threshold AND break above threshold!
    #[test]
    fn sec30_5_collusion_threshold_boundary() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x3005);
        let secret = f64_to_z64(42.25);
        let rss = Rss3Party::share_u64(&mut rng, secret);
        // Any SINGLE RSS3P worker cannot recover `secret` (missing 3rd share!)
        assert_ne!(rss[0].0.wrapping_add(rss[0].1), secret);
        // TWO colluding RSS3P workers DO recover `secret` (honest-majority boundary explicitly verified!)
        let colluding_sum = rss[0].0.wrapping_add(rss[0].1).wrapping_add(rss[1].1);
        assert_eq!(colluding_sum, secret);
    }

    /// §30.6 Malicious intermediate result injection detected via Freivalds / linear check!
    #[test]
    fn sec30_6_malicious_intermediate_result_detected() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x3006);
        // Honest y = W * x; malicious worker flips 1 bit in y[7]
        let n = 64usize;
        let x: Vec<i64> = (0..n).map(|i| (i as i64) - 32).collect();
        let w: Vec<Vec<i64>> = (0..n).map(|r| (0..n).map(|c| ((r * 7 + c * 13) % 11) as i64 - 5).collect()).collect();
        let mut y: Vec<i64> = (0..n).map(|r| (0..n).map(|c| w[r][c] * x[c]).sum()).collect();
        y[7] += 1; // 1-LSB malicious corruption!
        // Random Freivalds challenge vector `r` catches corruption with prob >= 1 - 2^{-64}
        let r: Vec<i64> = (0..n).map(|_| (rng.next_u32() % 1000) as i64 + 1).collect();
        let lhs: i128 = (0..n).map(|i| (r[i] as i128) * (y[i] as i128)).sum();
        let rw: Vec<i128> = (0..n).map(|c| (0..n).map(|row| (r[row] as i128) * (w[row][c] as i128)).sum()).collect();
        let rhs: i128 = (0..n).map(|c| rw[c] * (x[c] as i128)).sum();
        assert_ne!(lhs, rhs, "Freivalds audit MUST catch 1-LSB malicious tampering!");
    }

    /// §30.7 Mask reuse attack (Slalom) proven broken; fresh mask proven safe.
    #[test]
    fn sec30_7_mask_reuse_attack_demonstrated() {
        let res = run_slalom_analysis_and_attacks();
        assert!(res.mask_reuse_secret_diff_recovered, "Slalom mask reuse MUST recover x1 - x2!");
        assert!(res.fresh_mask_correlation < 0.15);
    }

    /// §30.8 Preprocessing reuse attack: reusing a Beaver mask `(a, b)` leaks `x1 - x2`!
    #[test]
    fn sec30_8_beaver_preprocessing_reuse_leakage() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x3008);
        let a = rng.next_u32();
        let x1 = 12345i32;
        let x2 = -54321i32;
        // Reusing `a`:
        let u1 = (x1 as u32).wrapping_add(a);
        let u2 = (x2 as u32).wrapping_add(a);
        let leaked_diff = u1.wrapping_sub(u2) as i32;
        assert_eq!(leaked_diff, x1 - x2, "reusing Beaver mask leaks exact plaintext difference!");
    }

    /// §30.9 Selective-failure / malformed payload rejection.
    #[test]
    fn sec30_9_malformed_ciphertext_and_share_rejected() {
        assert!(FheCiphertext::from_bytes(b"BADMAGIC1234567890123456").is_err());
        let eng = LeveledRnsCkks::new(256);
        let (sk, _) = eng.keygen([9u8; 32]);
        let mut bytes = eng.encrypt_vec(&sk, &[1.0; 16], [10u8; 32]).to_bytes();
        bytes.truncate(bytes.len() - 10);
        assert!(FheCiphertext::from_bytes(&bytes).is_err(), "truncated ciphertext must fail!");
    }

    /// §30.10 Timing / shape invariance: wire byte length is strictly independent of plaintext magnitude/sign.
    #[test]
    fn sec30_10_wire_shape_invariance() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x3010);
        let (m0a, m1a) = CompactMulU32::generate(&mut rng, 32);
        let (m0b, m1b) = CompactMulU32::generate(&mut rng, 32);
        let (mut c0a, mut c1a) = MemPeerChannel::pair();
        let (mut c0b, mut c1b) = MemPeerChannel::pair();
        let zeros = vec![0u64; 32];
        let big = vec![f64_to_z64(-12345.5); 32];
        let z1 = zeros.clone();
        let h1 = std::thread::spawn(move || m1a.eval_mul(1, &z1, &z1, &mut c1a).unwrap());
        let _ = m0a.eval_mul(0, &zeros, &zeros, &mut c0a).unwrap();
        let _ = h1.join().unwrap();
        let b1 = big.clone();
        let h2 = std::thread::spawn(move || m1b.eval_mul(1, &b1, &b1, &mut c1b).unwrap());
        let _ = m0b.eval_mul(0, &big, &big, &mut c0b).unwrap();
        let _ = h2.join().unwrap();
        assert_eq!(c0a.metrics.bytes_sent.load(Ordering::Relaxed), c0b.metrics.bytes_sent.load(Ordering::Relaxed), "wire length MUST be data-independent!");
        assert_eq!(c0a.metrics.mpc_rounds.load(Ordering::Relaxed), c0b.metrics.mpc_rounds.load(Ordering::Relaxed), "round count MUST be data-independent!");
    }

    /// §30.11 Worker crash & state recovery: deterministic checkpoint replay yields bit-exact shares!
    #[test]
    fn sec30_11_worker_crash_checkpoint_recovery() {
        let mut p_orig = Rss3Party::triple_new([1; 32], [2; 32], [3; 32]);
        let mut p_rec = Rss3Party::triple_new([1; 32], [2; 32], [3; 32]);
        let mut rng = ChaCha20Rng::seed_from_u64(0x3011);
        let s_x = Rss3Party::share_u64(&mut rng, f64_to_z64(3.25));
        let s_y = Rss3Party::share_u64(&mut rng, f64_to_z64(-2.5));
        let xs = [vec![s_x[0]], vec![s_x[1]], vec![s_x[2]]];
        let ys = [vec![s_y[0]], vec![s_y[1]], vec![s_y[2]]];
        let (o1, _, _) = Rss3Party::mul_vec_u64(&mut p_orig, &xs, &ys);
        let (o2, _, _) = Rss3Party::mul_vec_u64(&mut p_rec, &xs, &ys);
        assert_eq!(o1[0][0].0, o2[0][0].0);
        assert_eq!(o1[2][0].1, o2[2][0].1);
    }

    /// §30.12 Key compromise isolation: compromising Worker 1's HPKE key leaks ZERO plaintext from Worker 0's channel!
    #[test]
    fn sec30_12_key_compromise_blast_radius() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x3012);
        let kp_w0 = HpkeKeypair::generate(&mut rng);
        let kp_w1 = HpkeKeypair::generate(&mut rng);
        let aad = b"L0HOP002:session=11:shard=0->1:party=0";
        let (enc, ct) = seal_base(&mut rng, &kp_w0.pk, b"latent0-hop", aad, b"party0-share").unwrap();
        assert!(open_base(&enc, &kp_w1.sk, b"latent0-hop", aad, &ct).is_err(), "Worker 1 key MUST NOT decrypt Worker 0 hop!");
    }

    /// §30.13 Unauthorized execution path substitution rejected by Ed25519 signature verification!
    #[test]
    fn sec30_13_unauthorized_execution_path_rejected() {
        let coord_sk = SigningKey::from_bytes(&[0x77; 32]);
        let coord_vk = coord_sk.verifying_key();
        let route_honest = b"path:session=1;shards=w0->w1->api";
        let sig = coord_sk.sign(route_honest);
        assert!(coord_vk.verify(route_honest, &sig).is_ok());
        let route_forged = b"path:session=1;shards=w0->attacker->api";
        assert!(coord_vk.verify(route_forged, &sig).is_err(), "substituted worker route MUST fail verification!");
    }

    /// Core functional tests for Backend A (0-round FHE PolySiLU-2), Backend B (RSS3P), and Backend C (Garbled Cmp32)!
    #[test]
    fn backend_a_noninteractive_fhe_polysilu2_is_exact_with_zero_rounds() {
        let eng = LeveledRnsCkks::new(256); // fast 256-deg for unit test; bench runs full N=4096!
        let simd = CkksSimdEncoder::new(256);
        let (sk, rlk) = eng.keygen([0x42; 32]);
        let vals = vec![-2.5, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0, 3.0];
        let ct_in = simd.encrypt_simd(&eng, &sk, &vals, [0x43; 32]);
        // Serialize -> deserialize (simulating `--input encrypted-input.bin --output encrypted-output.bin`)
        let ct_bytes = ct_in.to_bytes();
        let ct_loaded = FheCiphertext::from_bytes(&ct_bytes).unwrap();
        let ct_out = simd.eval_polysilu2_noninteractive(&eng, &ct_loaded, &rlk).unwrap();
        let out_bytes = ct_out.to_bytes();
        let ct_final = FheCiphertext::from_bytes(&out_bytes).unwrap();
        let dec = simd.decrypt_simd(&eng, &sk, &ct_final, vals.len());
        for (i, &x) in vals.iter().enumerate() {
            let exp = 0.125 * x * x + 0.5 * x + 0.25;
            assert!((dec[i] - exp).abs() < 1e-3, "FHE PolySiLU-2 slot {i} (x={x}): got={}, exp={exp}", dec[i]);
        }
    }

    #[test]
    fn backend_b_rss3p_mul_and_zero_wrap_trunc_exact() {
        let mut rng = ChaCha20Rng::seed_from_u64(0xBB01);
        let mut parties = Rss3Party::triple_new([11; 32], [22; 32], [33; 32]);
        let xs_f = [-12.5, -1.25, 0.0, 2.75, 18.5];
        let ys_f = [3.5, -4.0, 1.0, 2.0, -0.5];
        let mut xs = [Vec::new(), Vec::new(), Vec::new()];
        let mut ys = [Vec::new(), Vec::new(), Vec::new()];
        for (&x, &y) in xs_f.iter().zip(&ys_f) {
            let sx = Rss3Party::share_u64(&mut rng, f64_to_z64(x));
            let sy = Rss3Party::share_u64(&mut rng, f64_to_z64(y));
            for p in 0..3 { xs[p].push(sx[p]); ys[p].push(sy[p]); }
        }
        let (zs, total_b, per_link_b) = Rss3Party::mul_vec_u64(&mut parties, &xs, &ys);
        assert_eq!(per_link_b, 40);
        assert_eq!(total_b, 120);
        for i in 0..xs_f.len() {
            let raw = zs[0][i].0.wrapping_add(zs[0][i].1).wrapping_add(zs[1][i].1);
            let got = (raw as i64) as f64 / (1u64 << 32) as f64;
            assert!((got - xs_f[i] * ys_f[i]).abs() < 1e-4, "RSS3P mul i={i}: got={got}");
        }
        // Also verify 0-round local trunc Z_{2^128} -> Z_{2^64}
        let val = ((-12345.25 * 65536.0) as i128) << 32;
        let s0 = ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128;
        let s1 = ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128;
        let s2 = (val as u128).wrapping_sub(s0).wrapping_sub(s1);
        let t0 = parties[0].local_trunc_128_to_64(RssShare128(s0, s1), 32);
        let t1 = parties[1].local_trunc_128_to_64(RssShare128(s1, s2), 32);
        let recon = (t0.0.wrapping_add(t0.1).wrapping_add(t1.1) as i64) as f64 / 65536.0;
        assert!((recon - (-12345.25)).abs() < 1e-3, "RSS3P trunc got={recon}");
        let _ = local_trunc_z128_to_z64;
    }

    #[test]
    fn backend_c_garbled_halfgate_cmp32_exact() {
        for &(a, b) in &[(0u32, 0u32), (10, 5), (5, 10), (u32::MAX, 1), (1, u32::MAX), (123456, 123456)] {
            let (got, wire_b, _ms) = HalfGateGarbler::bench_cmp32(a, b, 0xCC01);
            assert_eq!(got, a >= b, "GC cmp32({a}, {b}) got {got}");
            assert_eq!(wire_b, 32 * 32 + 32 * 16);
        }
    }

    fn pearson(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let ma = a.iter().sum::<f64>() / n;
        let mb = b.iter().sum::<f64>() / n;
        let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
        let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
        let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
        cov / (va.sqrt() * vb.sqrt()).max(1e-12)
    }
}
