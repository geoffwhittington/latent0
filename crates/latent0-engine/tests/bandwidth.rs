//! Bandwidth reductions of the secret-sharing wire, checked in isolation:
//! 61-bit packing, seed-compressed Shamir shares, and compact λ-weighted replies.

use latent0_engine::ss::{self, P};
use rand::{Rng, RngExt, SeedableRng};

fn rng() -> rand_chacha::ChaCha20Rng {
    rand_chacha::ChaCha20Rng::seed_from_u64(7)
}

#[test]
fn packing_is_lossless() {
    let mut r = rng();
    for w in [1u32, 7, 33, 52, 61, 64] {
        for len in [0usize, 1, 7, 8, 9, 1000] {
            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            let v: Vec<u64> = (0..len).map(|_| r.next_u64() & mask).collect();
            let b = ss::pack_fixed(&v, w);
            assert_eq!(b.len(), (len * w as usize).div_ceil(8));
            assert_eq!(ss::unpack_fixed(&b, w, len).unwrap(), v, "w {w} len {len}");
        }
    }
}

/// Seeded Shamir: any t+1 shares reconstruct, and the seeded parties' shares are exactly
/// their seed expansions (so a seed reveals no more than the share it replaces).
#[test]
fn seeded_shamir_reconstructs_from_any_subset() {
    let mut r = rng();
    for (n, t) in [(3usize, 1usize), (4, 2), (5, 2), (5, 3)] {
        let v: Vec<u64> = (0..257).map(|_| (r.next_u64() >> 3) % P).collect();
        let (seeds, full) = ss::make_seeded_shamir(&mut r, &v, n, t);
        assert_eq!((seeds.len(), full.len()), (t, n - t));
        let shares: Vec<Vec<u64>> = seeds.iter().map(|s| ss::expand_seed(*s, v.len())).chain(full).collect();
        // every (t+1)-subset reconstructs v
        for mask in 0u32..(1 << n) {
            if mask.count_ones() as usize != t + 1 {
                continue;
            }
            let idx: Vec<usize> = (0..n).filter(|i| mask >> i & 1 == 1).collect();
            let l = ss::lagrange_at_zero(&idx);
            let rec: Vec<u64> = (0..v.len()).map(|k| idx.iter().zip(&l).fold(0, |a, (&i, &c)| ss::add(a, ss::mul(c, shares[i][k])))).collect();
            assert_eq!(rec, v, "n {n} t {t} subset {idx:?}");
        }
        // all n shares lie on ONE degree-t polynomial
        let first: Vec<usize> = (0..=t).collect();
        let nodes: Vec<u64> = first.iter().map(|i| (*i + 1) as u64).collect();
        for i in t + 1..n {
            let l = ss::lagrange_at(&nodes, (i + 1) as u64);
            for k in 0..v.len() {
                let pred = first.iter().zip(&l).fold(0, |a, (&j, &c)| ss::add(a, ss::mul(c, shares[j][k])));
                assert_eq!(pred, shares[i][k]);
            }
        }
    }
}

/// The full shares of seeded Shamir are uniform on their own (chi-square over 16 bins),
/// for a constant secret: nothing about v leaks through a full share.
#[test]
fn seeded_shamir_full_shares_look_uniform() {
    let mut r = rng();
    let v = vec![ss::encode(1.5, 30); 40_000];
    let (_, full) = ss::make_seeded_shamir(&mut r, &v, 4, 2);
    for f in &full {
        let mut bins = [0f64; 16];
        for x in f {
            bins[(x >> 57) as usize & 15] += 1.0;
        }
        let e = f.len() as f64 / 16.0;
        let chi: f64 = bins.iter().map(|b| (b - e) * (b - e) / e).sum();
        assert!(chi < 40.0, "chi2 {chi}");
    }
}

/// Compact replies reconstruct Σ λ_i y_i exactly whenever |Y| < 2^(k-1), including the
/// extreme values, with Shamir λ's (n=4, t=2 active set of 3) and additive λ = 1.
#[test]
fn compact_replies_are_exact_within_the_bound() {
    let mut r = rng();
    for (m, shamir) in [(3usize, true), (2, false), (4, false), (5, true)] {
        let c = ss::compact_high_bits(m);
        for k in [2u32, 20, 44, 52, 59] {
            if k + c > 64 {
                continue;
            }
            let lim = (1i64 << (k - 1)) - 1;
            let mut ys: Vec<i64> = vec![0, 1, -1, lim, -lim];
            ys.extend((0..300).map(|_| r.random_range(-lim..=lim)));
            let target: Vec<u64> = ys.iter().map(|y| ss::reduce_i128(*y as i128)).collect();
            // shares of the targets with the right λ's
            let idx: Vec<usize> = (0..m).collect();
            let lam: Vec<u64> = if shamir { ss::lagrange_at_zero(&idx) } else { vec![1; m] };
            let sh: Vec<Vec<u64>> = if shamir {
                // Shamir with t = m-1 so that exactly these m points reconstruct
                ss::make_shamir_shares(&mut r, &target, m, m - 1)
            } else {
                ss::make_shares(&mut r, &target, m)
            };
            let replies: Vec<Vec<u64>> = (0..m)
                .map(|i| {
                    let b = ss::compact_encode(&sh[i], lam[i], k, c);
                    ss::unpack_fixed(&b, k + c, target.len()).unwrap()
                })
                .collect();
            assert_eq!(ss::compact_decode(&replies, k, c).unwrap(), target, "m {m} k {k} shamir {shamir}");
        }
    }
}

/// Out-of-bound values or a tampered reply give a WRONG reconstruction, never an error
/// that could be mistaken for success: the exact Freivalds check on the result is what
/// rejects them (and the client then escalates to full replies).
#[test]
fn compact_out_of_bound_or_tampered_is_wrong_not_silent() {
    let mut r = rng();
    let (m, k) = (3usize, 30u32);
    let c = ss::compact_high_bits(m);
    let target: Vec<u64> = (0..200).map(|i| ss::reduce_i128(((1i64 << 40) + i) as i128)).collect(); // > 2^(k-1)
    let sh = ss::make_shares(&mut r, &target, m);
    let replies: Vec<Vec<u64>> = (0..m).map(|i| ss::unpack_fixed(&ss::compact_encode(&sh[i], 1, k, c), k + c, target.len()).unwrap()).collect();
    assert_ne!(ss::compact_decode(&replies, k, c).unwrap(), target);
    let ok: Vec<u64> = (0..200).map(|i| ss::reduce_i128(i as i128 - 100)).collect();
    let sh = ss::make_shares(&mut r, &ok, m);
    let mut replies: Vec<Vec<u64>> = (0..m).map(|i| ss::unpack_fixed(&ss::compact_encode(&sh[i], 1, k, c), k + c, ok.len()).unwrap()).collect();
    replies[1][5] ^= 1 << 3;
    let got = ss::compact_decode(&replies, k, c).unwrap();
    assert_ne!(got[5], ok[5]);
}
