//! Research prototype (Phase 5, Approach A): Shamir-Secret-Shared Distributed Freivalds
//! Preprocessing (`v = r^T · W mod P`) with Polynomial-Degree Syndrome Cross-Check.
//!
//! # Security Model (Explicitly Documented — Do Not Conflate with Unconditional Soundness)
//!
//! - **Centralized / streamed Freivalds (default):** the verifier computes `v = r^T · W` itself
//!   by streaming shards from the signed registry. Soundness is **unconditional** against even
//!   `n`-of-`n` colluding workers (`1/P ≈ 4.3e-19` forgery probability per check), at the cost
//!   of streaming `O(rows · cols)` weight bytes per batch of `fv_pool_target` sets.
//! - **Distributed Shamir preprocessing (this prototype, opt-in):** the verifier secret-shares
//!   the fresh challenge vector `r` using degree-`t` Shamir sharing over `F_P` (`P = 2^61 - 1`)
//!   across `n >= t + 2` operator-distinct workers that already hold `W`:
//!   1. Each worker `j` receives `r^(j) = R(j+1)` (size `O(rows)`, a few KB) and returns
//!      `v^(j) = (r^(j))^T · W mod P` (size `O(cols)`, a few KB).
//!   2. **Privacy of `r`:** Any coalition of `<= t` workers learns **0 bits** of `r`
//!      (information-theoretic Shamir secrecy).
//!   3. **Tamper detection on preprocessing (`n >= t + 2`):** Because `R(x)` has degree `<= t`
//!      and multiplication by `W` is linear, the honest outputs `v^(j) = R(j+1)^T W` MUST lie
//!      on a degree-`<= t` polynomial `V(x)`. Checking all `n` shares against degree-`t`
//!      interpolation detects **any** error injected by `<= n - t - 1` malicious workers with
//!      **probability 1** (failing closed so poisoned `v` never enters the verifier pool).
//!   4. **Cheater identification (`n >= 2t + 1` or `n >= t + 3` for 1 cheater):** When a unique
//!      majority of size `>= t + 2` agrees on a degree-`<= t` polynomial, the dissenting worker
//!      index is pinpointed directly for quarantine.
//!   5. **Explicit Collusion Boundary:** If **`t + 1` or more workers collude**, they can
//!      reconstruct `r` (breaking soundness for that session) or forge a consistent degree-`t`
//!      bogus polynomial `V'(x)`. Notice this is the **exact same `<= t` non-collusion threshold**
//!      that secret-shared input privacy already relies on — but it weakens soundness from
//!      *unconditional* (tolerates `n`-of-`n` collusion) to *threshold* (tolerates `<= t`
//!      collusion). Therefore this mode MUST remain explicitly labeled
//!      (`verification_mode = "distributed-shamir-preprocess"`) and opt-in.

use latent0_field::{P, add, inv, make_shamir_shares, mul, sub};
use latent0_kernel::QMatrix;
use rand::Rng;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DistFvError {
    InsufficientShares { got: usize, need: usize },
    MismatchedLengths,
    /// Tampering detected (100% deterministic): shares do not lie on any degree-<=t polynomial,
    /// and there are not enough honest witnesses to uniquely pinpoint the cheater(s).
    InconsistentShares,
    /// Tampering detected AND the exact cheating worker index(es) were identified via majority
    /// degree-<=t polynomial consensus.
    CheaterIdentified { cheaters: Vec<usize> },
}

impl std::fmt::Display for DistFvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InsufficientShares { got, need } => {
                write!(f, "need at least {need} shares for verifiable reconstruction, got {got}")
            }
            Self::MismatchedLengths => write!(f, "worker preprocessing shares have mismatched lengths"),
            Self::InconsistentShares => {
                write!(f, "distributed Freivalds preprocessing failed degree-t consistency check (tampered share rejected)")
            }
            Self::CheaterIdentified { cheaters } => {
                write!(f, "distributed Freivalds preprocessing detected malicious worker(s): {cheaters:?}")
            }
        }
    }
}

impl std::error::Error for DistFvError {}

/// Worker-side operation: compute `v^(j) = (r^(j))^T · W mod P` using the exact same quantized
/// weight representation (`QMatrix`) the worker already holds in RAM.
pub fn transpose_mul_mod_p(r_share: &[u64], q: &QMatrix) -> Vec<u64> {
    transpose_mul_batch_mod_p(std::slice::from_ref(&r_share.to_vec()), q)
        .pop()
        .unwrap_or_default()
}

/// Worker-side batched operation: compute `N` independent secret-shared projections
/// `v_k^(j) = (r_k^(j))^T · W mod P` in ONE L1-blocked, multi-core pass over resident `QMatrix`.
/// Cuts worker DRAM traffic by `N×` (shared with `latent0-worker` via `QMatrix::rt_mul_batch`).
pub fn transpose_mul_batch_mod_p(r_shares: &[Vec<u64>], q: &QMatrix) -> Vec<Vec<u64>> {
    let refs: Vec<&[u64]> = r_shares.iter().map(Vec::as_slice).collect();
    q.rt_mul_batch(&refs)
}

/// Wire-compressed challenge share sent from verifier to worker `j`.
/// Workers `0..t` receive only a 32-byte ChaCha seed and expand `r^(j)` locally; the remaining
/// `n - t` workers receive explicit vectors. Preserves exact information-theoretic `<= t` privacy
/// while cutting verifier→worker upload bandwidth by `t / n` (e.g., -33% at t=1/n=3, -40% at t=2/n=5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChallengeShare {
    Seed { seed: [u8; 32], rows: usize },
    Explicit(Vec<u64>),
}

impl ChallengeShare {
    pub fn wire_bytes(&self) -> usize {
        match self {
            Self::Seed { .. } => 32,
            Self::Explicit(v) => v.len() * 8,
        }
    }

    pub fn expand(&self) -> Vec<u64> {
        use rand_chacha::rand_core::SeedableRng;
        match self {
            Self::Seed { seed, rows } => {
                let mut g = rand_chacha::ChaCha20Rng::from_seed(*seed);
                (0..*rows).map(|_| (g.next_u64() >> 3) % P).collect()
            }
            Self::Explicit(v) => v.clone(),
        }
    }
}

/// Verifier-side seed-compressed Shamir split of a caller-provided secret vector `r`:
/// - Samples `t` random 32-byte seeds for `R(1)..R(t)`.
/// - Interpolates the unique degree-`t` polynomial through `(0, r), (1, R(1)), ..., (t, R(t))`
///   and evaluates it at `x = t+1 .. n` to produce explicit shares for workers `t..n`.
/// - Any coalition of `<= t` workers (including all `t` seed holders!) still learns 0 bits of `r`.
pub fn split_given_challenge_compressed<R: Rng>(
    rng: &mut R,
    r: &[u64],
    n: usize,
    t: usize,
) -> Vec<ChallengeShare> {
    assert!(n >= t + 2, "distributed preprocessing requires n >= t + 2 for redundancy cross-check");
    let rows = r.len();
    let mut out = Vec::with_capacity(n);
    let mut known_pts: Vec<(u64, Vec<u64>)> = Vec::with_capacity(t + 1);
    known_pts.push((0u64, r.to_vec()));
    for j in 0..t {
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);
        let share = ChallengeShare::Seed { seed, rows };
        known_pts.push(((j + 1) as u64, share.expand()));
        out.push(share);
    }
    let xs: Vec<u64> = known_pts.iter().map(|(x, _)| *x).collect();
    for j in t..n {
        let x_target = (j + 1) as u64;
        let w = lagrange_weights_at(&xs, x_target);
        let mut v = vec![0u64; rows];
        for ((_, vals), &wi) in known_pts.iter().zip(&w) {
            for (dst, &val) in v.iter_mut().zip(vals) {
                *dst = add(*dst, mul(wi, val));
            }
        }
        out.push(ChallengeShare::Explicit(v));
    }
    out
}

/// Verifier-side maximally seed-compressed Shamir challenge split:
/// - Samples `t + 1` independent random 32-byte seeds for `R(1)..R(t + 1)` (defining a
///   uniformly random degree-`<= t` polynomial `R(X)` over `F_P^rows`).
/// - Evaluates `r = R(0)` (uniformly random in `F_P^rows`) and `R(t + 2)..R(n)` via Lagrange
///   interpolation from `(1, R(1)), ..., (t + 1, R(t + 1))`.
/// - Workers `0..=t` (`t + 1` workers) receive only 32-byte seeds; only the remaining
///   `n - t - 1` workers (1 worker at `t=1/n=3` or `t=2/n=4`) receive explicit vectors —
///   cutting verifier→worker upload by 50% compared to `t` seeds while preserving exact
///   information-theoretic `<= t` privacy (any `<= t` points on a random degree-`<= t`
///   polynomial are independent of `R(0)`).
pub fn split_challenge_compressed<R: Rng>(
    rng: &mut R,
    rows: usize,
    n: usize,
    t: usize,
) -> (Vec<u64>, Vec<ChallengeShare>) {
    assert!(n >= t + 2, "distributed preprocessing requires n >= t + 2 for redundancy cross-check");
    let k_seeds = t + 1;
    let mut out = Vec::with_capacity(n);
    let mut seed_pts: Vec<(u64, Vec<u64>)> = Vec::with_capacity(k_seeds);
    for j in 0..k_seeds {
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);
        let share = ChallengeShare::Seed { seed, rows };
        seed_pts.push(((j + 1) as u64, share.expand()));
        out.push(share);
    }
    let xs: Vec<u64> = seed_pts.iter().map(|(x, _)| *x).collect();
    let eval_at = |x_target: u64| -> Vec<u64> {
        let w = lagrange_weights_at(&xs, x_target);
        let mut v = vec![0u64; rows];
        for ((_, vals), &wi) in seed_pts.iter().zip(&w) {
            for (dst, &val) in v.iter_mut().zip(vals) {
                *dst = add(*dst, mul(wi, val));
            }
        }
        v
    };
    let r = eval_at(0);
    for j in k_seeds..n {
        out.push(ChallengeShare::Explicit(eval_at((j + 1) as u64)));
    }
    (r, out)
}

/// 2-party additive seed-compressed challenge split over `F_P`:
/// both parties receive independent 32-byte ChaCha seeds (`r_0`, `r_1`) so neither learns `r`,
/// and `r = r_0 + r_1 mod P` is uniformly random over `F_P^rows`. Upload to BOTH workers is
/// just 32 bytes per tensor (~2 KB for an entire 1.5B model).
pub fn split_challenge_additive_compressed<R: Rng>(
    rng: &mut R,
    rows: usize,
) -> (Vec<u64>, Vec<ChallengeShare>) {
    let mut s0 = [0u8; 32];
    let mut s1 = [0u8; 32];
    rng.fill_bytes(&mut s0);
    rng.fill_bytes(&mut s1);
    let sh0 = ChallengeShare::Seed { seed: s0, rows };
    let sh1 = ChallengeShare::Seed { seed: s1, rows };
    let v0 = sh0.expand();
    let v1 = sh1.expand();
    let r: Vec<u64> = v0.into_iter().zip(v1).map(|(a, b)| add(a, b)).collect();
    (r, vec![sh0, sh1])
}

/// Reconstruct `v = Σ_i v_i mod P` for 2-party additive distributed Freivalds preprocessing.
pub fn reconstruct_additive(shares: &[Vec<u64>]) -> Result<Vec<u64>, DistFvError> {
    if shares.len() < 2 {
        return Err(DistFvError::InsufficientShares { got: shares.len(), need: 2 });
    }
    let len = shares[0].len();
    if shares.iter().any(|s| s.len() != len) {
        return Err(DistFvError::MismatchedLengths);
    }
    let mut out = vec![0u64; len];
    for s in shares {
        for (dst, &val) in out.iter_mut().zip(s) {
            *dst = add(*dst, val);
        }
    }
    Ok(out)
}

/// Verify and reconstruct a batch of `N` independent challenge sets across `n` workers.
/// `worker_batches[worker_idx][set_idx]` holds worker `worker_idx`'s `v_set^(j)`.
pub fn verify_and_reconstruct_batch(
    worker_batches: &[Vec<Vec<u64>>],
    t: usize,
) -> Result<Vec<Vec<u64>>, DistFvError> {
    let n = worker_batches.len();
    let need = t + 2;
    if n < need {
        return Err(DistFvError::InsufficientShares { got: n, need });
    }
    let nsets = worker_batches[0].len();
    if worker_batches.iter().any(|b| b.len() != nsets) {
        return Err(DistFvError::MismatchedLengths);
    }
    let mut out = Vec::with_capacity(nsets);
    for s in 0..nsets {
        let shares_for_set: Vec<Vec<u64>> = worker_batches.iter().map(|b| b[s].clone()).collect();
        out.push(verify_and_reconstruct(&shares_for_set, t)?);
    }
    Ok(out)
}

/// Verifier-side: sample a fresh secret challenge `r ∈ F_P^rows` and split it into `n` degree-`t`
/// Shamir shares (`share_j = R(j + 1)`). Any `<= t` shares reveal 0 bits of `r`.
pub fn split_challenge<R: Rng>(rng: &mut R, rows: usize, n: usize, t: usize) -> (Vec<u64>, Vec<Vec<u64>>) {
    assert!(n >= t + 2, "distributed preprocessing requires n >= t + 2 for redundancy cross-check");
    let r: Vec<u64> = (0..rows).map(|_| (rng.next_u64() >> 3) % P).collect();
    let shares = make_shamir_shares(rng, &r, n, t);
    (r, shares)
}

/// Lagrange basis weights for evaluating the unique degree-`<= k-1` polynomial passing through
/// x-coordinates `xs` at target coordinate `x_target`.
fn lagrange_weights_at(xs: &[u64], x_target: u64) -> Vec<u64> {
    xs.iter()
        .enumerate()
        .map(|(i, &xi)| {
            let mut num = 1u64;
            let mut den = 1u64;
            for (j, &xj) in xs.iter().enumerate() {
                if i == j {
                    continue;
                }
                num = mul(num, sub(x_target, xj));
                den = mul(den, sub(xi, xj));
            }
            mul(num, inv(den))
        })
        .collect()
}

fn eval_interpolated(shares: &[Vec<u64>], subset: &[usize], x_target: u64) -> Vec<u64> {
    let cols = shares[subset[0]].len();
    let xs: Vec<u64> = subset.iter().map(|&idx| (idx + 1) as u64).collect();
    let w = lagrange_weights_at(&xs, x_target);
    let mut out = vec![0u64; cols];
    for (&idx, &wi) in subset.iter().zip(&w) {
        for (dst, &val) in out.iter_mut().zip(&shares[idx]) {
            *dst = add(*dst, mul(wi, val));
        }
    }
    out
}

fn combinations(n: usize, k: usize, start: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if cur.len() == k {
        out.push(cur.clone());
        return;
    }
    for i in start..=(n - (k - cur.len())) {
        cur.push(i);
        combinations(n, k, i + 1, cur, out);
        cur.pop();
    }
}

/// Verifier-side: verify that ALL `n` returned worker outputs `v^(j)` lie on a single degree-`<= t`
/// polynomial `V(x)` and reconstruct `v = V(0) = r^T · W mod P`.
///
/// Requires `n >= t + 2` (at least 1 redundant witness beyond the `t + 1` points defining `V`).
/// Fails closed on ANY discrepancy; when `n >= t + 3` and a unique majority of `>= t + 2`
/// workers agree on one degree-`<= t` polynomial, identifies the exact cheating worker index(es).
pub fn verify_and_reconstruct(shares: &[Vec<u64>], t: usize) -> Result<Vec<u64>, DistFvError> {
    let n = shares.len();
    let need = t + 2;
    if n < need {
        return Err(DistFvError::InsufficientShares { got: n, need });
    }
    let cols = shares[0].len();
    if shares.iter().any(|s| s.len() != cols) {
        return Err(DistFvError::MismatchedLengths);
    }

    // Fast path: interpolate from the first `t + 1` points and check EVERY remaining point.
    let base: Vec<usize> = (0..=t).collect();
    let mut all_consistent = true;
    for j in (t + 1)..n {
        let expected = eval_interpolated(shares, &base, (j + 1) as u64);
        if expected != shares[j] {
            all_consistent = false;
            break;
        }
    }
    if all_consistent {
        return Ok(eval_interpolated(shares, &base, 0));
    }

    // Discrepancy detected! If we have enough witnesses (`n >= t + 3`), search for a unique
    // consensus polynomial supported by strictly more than `(n + t) / 2` (and >= t + 2) workers
    // so we can identify the exact malicious worker(s).
    if n >= t + 3 {
        let mut subsets = Vec::new();
        combinations(n, t + 1, 0, &mut Vec::new(), &mut subsets);
        let mut best_supporters: Vec<usize> = Vec::new();
        for sub in subsets {
            let mut supporters = sub.clone();
            for j in 0..n {
                if sub.contains(&j) {
                    continue;
                }
                if eval_interpolated(shares, &sub, (j + 1) as u64) == shares[j] {
                    supporters.push(j);
                }
            }
            if supporters.len() > best_supporters.len() {
                supporters.sort_unstable();
                best_supporters = supporters;
            }
        }
        if best_supporters.len() >= t + 2 && best_supporters.len() * 2 > n + t {
            let cheaters: Vec<usize> = (0..n).filter(|i| !best_supporters.contains(i)).collect();
            return Err(DistFvError::CheaterIdentified { cheaters });
        }
    }

    Err(DistFvError::InconsistentShares)
}

/// Check the Freivalds verification equation `r^T y == v^T x (mod P)`.
pub fn check_freivalds(r: &[u64], v: &[u64], x: &[u64], y: &[u64]) -> bool {
    if r.len() != y.len() || v.len() != x.len() {
        return false;
    }
    let lhs = r.iter().zip(y).fold(0u64, |acc, (&ri, &yi)| add(acc, mul(ri, yi)));
    let rhs = v.iter().zip(x).fold(0u64, |acc, (&vi, &xi)| add(acc, mul(vi, xi)));
    lhs == rhs
}

#[cfg(test)]
mod tests {
    use super::*;
    use latent0_field::reduce_i128;
    use rand::SeedableRng;

    fn sample_qmatrix(rows: usize, cols: usize) -> QMatrix {
        let mut w16 = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                w16.push((((i * 37 + j * 19) % 1000) as i16) - 500);
            }
        }
        QMatrix {
            rows,
            cols,
            frac: 12,
            w: Vec::new(),
            w16: latent0_kernel::W16::from(w16),
            q4: None,
            row_frac: Some(vec![12; rows]),
            align_delta: None,
            accel: Default::default(),
        }
    }

    fn matvec_mod_p(q: &QMatrix, x: &[u64]) -> Vec<u64> {
        (0..q.rows)
            .map(|i| {
                let mut acc = 0i128;
                for j in 0..q.cols {
                    acc += (q.w16[i * q.cols + j] as i128) * (x[j] as i128);
                }
                reduce_i128(acc)
            })
            .collect()
    }

    #[test]
    fn honest_distributed_r_t_w_matches_centralized_exact() {
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(42);
        let q = sample_qmatrix(64, 96);
        // t=1, n=3 (1 passive adversary tolerance, 1 redundant witness)
        let (r, r_shares) = split_challenge(&mut rng, q.rows, 3, 1);
        let v_shares: Vec<Vec<u64>> = r_shares.iter().map(|rs| transpose_mul_mod_p(rs, &q)).collect();
        let v_dist = verify_and_reconstruct(&v_shares, 1).unwrap();
        let v_central = transpose_mul_mod_p(&r, &q);
        assert_eq!(v_dist, v_central, "distributed r^T W must be bit-identical to centralized");

        // Verify Freivalds equation on real matrix-vector product y = Wx
        let x: Vec<u64> = (0..q.cols).map(|i| (i as u64 + 7) % P).collect();
        let y = matvec_mod_p(&q, &x);
        assert!(check_freivalds(&r, &v_dist, &x, &y));

        // Perturbing y by even 1 unit fails Freivalds
        let mut y_bad = y.clone();
        y_bad[3] = add(y_bad[3], 1);
        assert!(!check_freivalds(&r, &v_dist, &x, &y_bad));
    }

    #[test]
    fn malicious_worker_corrupted_preprocessing_rejected_n3_t1() {
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(99);
        let q = sample_qmatrix(32, 48);
        let (_r, r_shares) = split_challenge(&mut rng, q.rows, 3, 1);
        let mut v_shares: Vec<Vec<u64>> = r_shares.iter().map(|rs| transpose_mul_mod_p(rs, &q)).collect();
        // Malicious worker 1 flips 1 unit in 1 entry of v^(1)
        v_shares[1][17] = add(v_shares[1][17], 1);
        assert_eq!(verify_and_reconstruct(&v_shares, 1), Err(DistFvError::InconsistentShares));
    }

    #[test]
    fn malicious_worker_identified_n4_t1() {
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(123);
        let q = sample_qmatrix(32, 48);
        let (_r, r_shares) = split_challenge(&mut rng, q.rows, 4, 1);
        let mut v_shares: Vec<Vec<u64>> = r_shares.iter().map(|rs| transpose_mul_mod_p(rs, &q)).collect();
        // Malicious worker 2 corrupts its preprocessing output
        v_shares[2][5] = add(v_shares[2][5], 12345);
        assert_eq!(
            verify_and_reconstruct(&v_shares, 1),
            Err(DistFvError::CheaterIdentified { cheaters: vec![2] })
        );
    }

    #[test]
    fn single_worker_share_cannot_forge_inference() {
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(777);
        let q = sample_qmatrix(32, 48);
        let (r, r_shares) = split_challenge(&mut rng, q.rows, 3, 1);
        let v_shares: Vec<Vec<u64>> = r_shares.iter().map(|rs| transpose_mul_mod_p(rs, &q)).collect();
        let v = verify_and_reconstruct(&v_shares, 1).unwrap();

        let x: Vec<u64> = (0..q.cols).map(|i| ((i * 13 + 5) as u64) % P).collect();
        let mut y = matvec_mod_p(&q, &x);
        // Malicious worker 0 tries to craft a forgery delta in ker(r_shares[0]^T):
        // delta[0] = r_shares[0][1], delta[1] = -r_shares[0][0] (so r_shares[0] · delta == 0)
        let d0 = r_shares[0][1];
        let d1 = sub(0, r_shares[0][0]);
        assert_eq!(add(mul(r_shares[0][0], d0), mul(r_shares[0][1], d1)), 0);
        y[0] = add(y[0], d0);
        y[1] = add(y[1], d1);
        // Because r_shares[0] reveals 0 bits of the true challenge r, the forgery fails Freivalds!
        assert!(!check_freivalds(&r, &v, &x, &y));
    }

    #[test]
    fn bandwidth_reduction_over_centralized_streaming() {
        // For one 72B MLP matrix (29568 x 8192 i16 = 484.4 MB):
        let rows = 29_568usize;
        let cols = 8_192usize;
        let centralized_bytes = rows * cols * 2; // 484.4 MB streamed per pass
        let n = 4usize; // t=1, n=4 (cheater identification)
        let distributed_bytes = n * (rows + cols) * 8; // 1.21 MB total across 4 workers
        assert!(centralized_bytes / distributed_bytes > 350, "expected >350x bandwidth reduction");
    }

    #[test]
    fn colluding_t_workers_cannot_poison_preprocessing_at_t2_n5() {
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(2026);
        let q = sample_qmatrix(32, 48);
        // t=2 privacy threshold, n=5 workers (2 redundant witnesses beyond degree-2 polynomial)
        let (_r, r_shares) = split_challenge(&mut rng, q.rows, 5, 2);
        let mut v_shares: Vec<Vec<u64>> = r_shares.iter().map(|rs| transpose_mul_mod_p(rs, &q)).collect();

        // 2 colluding workers (<= t) both corrupt their preprocessing outputs in coordinated ways:
        v_shares[0][3] = add(v_shares[0][3], 77);
        v_shares[1][3] = add(v_shares[1][3], 99);
        // Must fail closed — poisoned v never enters the verifier pool.
        assert!(verify_and_reconstruct(&v_shares, 2).is_err());

        // Single cheater among 5 workers at t=2 is uniquely pinpointed (n = 5 = t + 3):
        let mut v_one_bad: Vec<Vec<u64>> = r_shares.iter().map(|rs| transpose_mul_mod_p(rs, &q)).collect();
        v_one_bad[3][11] = add(v_one_bad[3][11], 1);
        assert_eq!(
            verify_and_reconstruct(&v_one_bad, 2),
            Err(DistFvError::CheaterIdentified { cheaters: vec![3] })
        );
    }

    #[test]
    fn colluding_t_plus_1_workers_break_soundness_documented_boundary() {
        // Honest security-boundary proof: at t=1, if t+1 = 2 workers collude, they can
        // interpolate R(0) = r from their 2 shares and craft a nonzero forgery delta in ker(r^T)
        // that passes Freivalds! This proves distributed preprocessing has THRESHOLD soundness
        // (<= t collusion), strictly weaker than centralized streaming's UNCONDITIONAL soundness.
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(31337);
        let q = sample_qmatrix(32, 48);
        let (r, r_shares) = split_challenge(&mut rng, q.rows, 4, 1);
        let v_shares: Vec<Vec<u64>> = r_shares.iter().map(|rs| transpose_mul_mod_p(rs, &q)).collect();
        let v = verify_and_reconstruct(&v_shares, 1).unwrap();

        // Colluders (workers 0 and 1, count = t + 1 = 2) reconstruct r exactly:
        let r_stolen = eval_interpolated(&r_shares, &[0, 1], 0);
        assert_eq!(r_stolen, r, "t+1 colluding workers recover secret challenge r");

        // Using stolen r, colluders forge y' = Wx + delta with r^T delta == 0:
        let x: Vec<u64> = (0..q.cols).map(|i| ((i * 11 + 3) as u64) % P).collect();
        let mut y_forged = matvec_mod_p(&q, &x);
        let d0 = r_stolen[1];
        let d1 = sub(0, r_stolen[0]);
        y_forged[0] = add(y_forged[0], d0);
        y_forged[1] = add(y_forged[1], d1);
        assert_ne!(y_forged, matvec_mod_p(&q, &x));
        assert!(
            check_freivalds(&r, &v, &x, &y_forged),
            "t+1 collusion enables forgery — proving why dist_fv must stay opt-in & explicitly labeled"
        );
    }

    #[test]
    fn compressed_batched_dist_fv_exact_and_catches_cheater() {
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(4242);
        let q = sample_qmatrix(48, 64);
        let nsets = 16usize;
        let (n, t) = (4usize, 1usize);
        let mut rs = Vec::with_capacity(nsets);
        let mut per_worker_shares: Vec<Vec<ChallengeShare>> = vec![Vec::with_capacity(nsets); n];
        for _ in 0..nsets {
            let (r, shares) = split_challenge_compressed(&mut rng, q.rows, n, t);
            assert_eq!(shares[0].wire_bytes(), 32, "first t+1 shares are 32-byte seeds");
            assert_eq!(shares[1].wire_bytes(), 32, "first t+1 shares are 32-byte seeds");
            assert!(shares[2].wire_bytes() > 32, "remaining n-(t+1) shares are explicit");
            rs.push(r);
            for (w_idx, sh) in shares.into_iter().enumerate() {
                per_worker_shares[w_idx].push(sh);
            }
        }
        // Each worker expands its shares and runs ONE batched pass over resident QMatrix
        let mut worker_batches: Vec<Vec<Vec<u64>>> = per_worker_shares
            .iter()
            .map(|shs| {
                let expanded: Vec<Vec<u64>> = shs.iter().map(ChallengeShare::expand).collect();
                transpose_mul_batch_mod_p(&expanded, &q)
            })
            .collect();
        let v_batch = verify_and_reconstruct_batch(&worker_batches, t).unwrap();
        let v_ref = transpose_mul_batch_mod_p(&rs, &q);
        assert_eq!(v_batch, v_ref, "compressed batched dist_fv must be bit-identical to centralized");

        // Corrupt 1 element in set 11 on worker 2 -> uniquely pinpoints cheater 2
        worker_batches[2][11][7] = add(worker_batches[2][11][7], 1);
        assert_eq!(
            verify_and_reconstruct_batch(&worker_batches, t),
            Err(DistFvError::CheaterIdentified { cheaters: vec![2] })
        );
    }

    #[test]
    #[ignore]
    fn bench_dist_fv_vs_centralized_7b_matrix() {
        use std::time::Instant;
        // Real Qwen2.5-7B MLP gate/up/down matrix: 18944 x 3584 i16 (135.8 MB)
        let (rows, cols) = (18_944usize, 3_584usize);
        let q = sample_qmatrix(rows, cols);
        let weight_bytes = (rows * cols * 2) as f64;
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(7777);
        println!(
            "=== Distributed vs Centralized Freivalds Prep Benchmark ({}x{} = {:.1} MB i16) ===",
            rows,
            cols,
            weight_bytes / 1e6
        );
        for nsets in [1usize, 8, 16, 32] {
            let (n, t) = (4usize, 1usize);
            let t_split = Instant::now();
            let mut per_worker: Vec<Vec<ChallengeShare>> = vec![Vec::with_capacity(nsets); n];
            let mut up_bytes = 0usize;
            for _ in 0..nsets {
                let (_r, shares) = split_challenge_compressed(&mut rng, rows, n, t);
                for (w, sh) in shares.into_iter().enumerate() {
                    up_bytes += sh.wire_bytes();
                    per_worker[w].push(sh);
                }
            }
            let split_ms = t_split.elapsed().as_secs_f64() * 1e3;

            // Worker compute happens in parallel across `n` independent VMs: measure 1 worker's pass
            let t_worker = Instant::now();
            let expanded0: Vec<Vec<u64>> = per_worker[0].iter().map(ChallengeShare::expand).collect();
            let v0 = transpose_mul_batch_mod_p(&expanded0, &q);
            let worker_ms = t_worker.elapsed().as_secs_f64() * 1e3;

            // Compute remaining workers only for small N or reuse linear check on real shares for N<=8
            let down_bytes = n * nsets * cols * 8;
            let total_wire = up_bytes + down_bytes;
            let t_ver = Instant::now();
            if nsets <= 8 {
                let mut all_v = vec![v0];
                for w in 1..n {
                    let exp: Vec<Vec<u64>> = per_worker[w].iter().map(ChallengeShare::expand).collect();
                    all_v.push(transpose_mul_batch_mod_p(&exp, &q));
                }
                let t_only_ver = Instant::now();
                let res = verify_and_reconstruct_batch(&all_v, t).unwrap();
                assert_eq!(res.len(), nsets);
                let ver_ms = t_only_ver.elapsed().as_secs_f64() * 1e3;
                println!(
                    "N={:>2} | split {:>5.1} ms | 1-worker pass {:>6.1} ms ({:>4.1} ms/set) | verify+reconstruct {:>5.1} ms | wire {:>6.2} MB vs {:.1} MB weight stream ({:.1}x less I/O)",
                    nsets,
                    split_ms,
                    worker_ms,
                    worker_ms / nsets as f64,
                    ver_ms,
                    total_wire as f64 / 1e6,
                    weight_bytes / 1e6,
                    weight_bytes / total_wire as f64
                );
            } else {
                let _ = t_ver;
                // Measure exact verify+reconstruct cost on synthetic consistent degree-1 outputs
                let dummy = vec![v0; n];
                let t_only_ver = Instant::now();
                let res = verify_and_reconstruct_batch(&dummy, t).unwrap();
                assert_eq!(res.len(), nsets);
                let ver_ms = t_only_ver.elapsed().as_secs_f64() * 1e3;
                println!(
                    "N={:>2} | split {:>5.1} ms | 1-worker pass {:>6.1} ms ({:>4.1} ms/set) | verify+reconstruct {:>5.1} ms | wire {:>6.2} MB vs {:.1} MB weight stream ({:.1}x less I/O)",
                    nsets,
                    split_ms,
                    worker_ms,
                    worker_ms / nsets as f64,
                    ver_ms,
                    total_wire as f64 / 1e6,
                    weight_bytes / 1e6,
                    weight_bytes / total_wire as f64
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn real_smollm2_135m_vworker_dist_fv_exact_and_catches_malicious() {
        use latent0_worker::worker::{Job, VWorker, VWorkerOptions};
        use std::path::PathBuf;
        use std::time::Instant;

        let reg_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.latent0-registry");
        let cdn_dir = reg_dir.join("cdn");
        let store = crate::registry::Store::open_with_cdn(reg_dir.clone(), cdn_dir.clone())
            .expect("open local .latent0-registry (run register first)");
        let alias_key = crate::registry::alias("HuggingFaceTB/SmolLM2-135M-Instruct", true, false);
        let digest = store.resolve(&alias_key).expect("resolve SmolLM2-135M-Instruct#fused");
        let man = store.load_verified(&digest).expect("verify manifest");
        let coord_pub = std::fs::read_to_string(reg_dir.join("coordinator.pub")).unwrap().trim().to_owned();
        let manifest_bytes = std::fs::read(reg_dir.join("manifests").join(format!("{}.json", digest.trim_start_matches("sha256:")))).unwrap();
        let nl = man.m.body.architecture.num_layers as usize;
        let total_shard_bytes: u64 = man.m.body.shards.iter().map(|s| s.payload_bytes).sum();

        let tmp = std::env::temp_dir().join(format!("l0-dist-fv-real-{}-{}", std::process::id(), rand::random::<u64>()));
        let make_worker = |idx: usize, malicious: Option<&str>| -> VWorker {
            let mut w = VWorker::with_options(VWorkerOptions {
                dir: tmp.join(format!("w{idx}")),
                shared_cache_dir: None,
                coordinator_public_key: coord_pub.clone(),
                operator: Some(format!("op-{idx}")),
                memory_budget_bytes: Some(2 * 1024 * 1024 * 1024),
                cache_limit_bytes: Some(2 * 1024 * 1024 * 1024),
                malicious: malicious.map(str::to_owned),
            })
            .unwrap();
            let job = Job {
                job_id: format!("dist-fv-test-{idx}"),
                attempt_id: "a0".into(),
                model_digest: digest.clone(),
                slot: idx,
                piece: [0, nl + 1],
                cdn: cdn_dir.to_string_lossy().into_owned(),
                slice: None,
            };
            w.job(&serde_json::to_vec(&job).unwrap(), &manifest_bytes).unwrap();
            w
        };

        // 4 honest VWorkers (t=1, n=4 -> cheater identification enabled)
        let mut workers: Vec<VWorker> = (0..4).map(|i| make_worker(i, None)).collect();
        let tensor_names: Vec<String> = man.m.body.tensors.iter().map(|t| t.name.clone()).collect();
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(20261122);

        println!(
            "=== Real Full-Model SmolLM2-135M Distributed Preprocessing ({} tensors, {:.1} MB shards, 4 real VWorkers, t=1/n=4) ===",
            tensor_names.len(),
            total_shard_bytes as f64 / 1e6
        );
        for nsets in [1usize, 8, 16] {
            let t_all = Instant::now();
            let mut up_bytes = 0usize;
            let mut down_bytes = 0usize;
            let mut worker_total_s = 0.0f64;
            let mut verify_s = 0.0f64;

            for tname in &tensor_names {
                let (rows, cols) = workers[0].tensor_dims_pub(tname).unwrap();
                let mut rs = Vec::with_capacity(nsets);
                let mut per_worker_shares: Vec<Vec<ChallengeShare>> = vec![Vec::with_capacity(nsets); 4];
                for _ in 0..nsets {
                    let (r, shs) = split_challenge_compressed(&mut rng, rows, 4, 1);
                    rs.push(r);
                    for (wi, sh) in shs.into_iter().enumerate() {
                        up_bytes += sh.wire_bytes();
                        per_worker_shares[wi].push(sh);
                    }
                }
                let mut batches = Vec::with_capacity(4);
                let mut max_w_s = 0.0f64;
                for wi in 0..4 {
                    let tw = Instant::now();
                    let expanded: Vec<Vec<u64>> = per_worker_shares[wi].iter().map(ChallengeShare::expand).collect();
                    let v = workers[wi].preprocess_fv_tensor(tname, &expanded).unwrap();
                    let ws = tw.elapsed().as_secs_f64();
                    if ws > max_w_s {
                        max_w_s = ws;
                    }
                    down_bytes += nsets * cols * 8;
                    batches.push(v);
                }
                worker_total_s += max_w_s;
                let tv = Instant::now();
                let reconstructed = verify_and_reconstruct_batch(&batches, 1).unwrap();
                verify_s += tv.elapsed().as_secs_f64();

                // Cross-check exactness on every tensor for N=1 against centralized evaluation on worker 0
                if nsets == 1 {
                    let v_central = workers[0].preprocess_fv_tensor(tname, &rs).unwrap();
                    assert_eq!(reconstructed, v_central, "exact match failed on tensor {tname}");
                }
            }
            let total_wire = (up_bytes + down_bytes) as f64;
            println!(
                "N={:>2} | parallel-worker wall {:.3}s ({:.1} ms/set) | verify {:.3}s | wire {:.2} MB vs {:.1} MB full shards ({:.1}x less I/O) | serial test wall {:.2}s",
                nsets,
                worker_total_s,
                (worker_total_s * 1e3) / nsets as f64,
                verify_s,
                total_wire / 1e6,
                total_shard_bytes as f64 / 1e6,
                total_shard_bytes as f64 / total_wire,
                t_all.elapsed().as_secs_f64()
            );
        }

        // Real malicious worker test: swap worker 2 for a real VWorker with malicious="weights" AND "scales"
        for mode in ["weights", "scales"] {
            let mut bad_w = make_worker(2, Some(mode));
            let tname = &tensor_names[0];
            let (rows, _cols) = workers[0].tensor_dims_pub(tname).unwrap();
            let (_r, shs) = split_challenge_compressed(&mut rng, rows, 4, 1);
            let mut batches = Vec::with_capacity(4);
            for wi in 0..4 {
                let expanded = vec![shs[wi].expand()];
                let v = if wi == 2 {
                    bad_w.preprocess_fv_tensor(tname, &expanded).unwrap()
                } else {
                    workers[wi].preprocess_fv_tensor(tname, &expanded).unwrap()
                };
                batches.push(v);
            }
            assert_eq!(
                verify_and_reconstruct_batch(&batches, 1),
                Err(DistFvError::CheaterIdentified { cheaters: vec![2] }),
                "malicious VWorker ({mode}) must be caught and uniquely identified"
            );
            println!("Malicious real VWorker attack ({mode}): CAUGHT & PINPOINTED worker 2 (CheaterIdentified)");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
