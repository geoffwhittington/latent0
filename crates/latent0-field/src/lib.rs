//! Finite-field arithmetic, secret sharing, and compact encodings used by Latent0.
//!
//! Values are elements of the Mersenne prime field `F_(2^61-1)`. Functions in this
//! crate are deterministic except where an RNG is passed explicitly. The crate does
//! not load models, read environment variables, or perform network or process I/O.

pub mod dpf;

use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng};

pub const P: u64 = (1u64 << 61) - 1;

#[inline]
pub fn reduce_i128(v: i128) -> u64 {
    v.rem_euclid(P as i128) as u64
}

#[inline]
pub fn add(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P { s - P } else { s }
}

#[inline]
pub fn sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + P - b }
}

#[inline]
pub fn mul(a: u64, b: u64) -> u64 {
    let x = a as u128 * b as u128;
    let s = ((x as u64) & P) + (x >> 61) as u64;
    if s >= P { s - P } else { s }
}

#[inline]
pub fn to_signed(v: u64) -> i64 {
    if v > P / 2 {
        v as i64 - P as i64
    } else {
        v as i64
    }
}

pub fn inv(a: u64) -> u64 {
    let (mut base, mut e, mut r) = (a, P - 2, 1u64);
    while e > 0 {
        if e & 1 == 1 {
            r = mul(r, base);
        }
        base = mul(base, base);
        e >>= 1;
    }
    r
}

/// Additive n-of-n sharing; each of the first n-1 shares is uniform in the field.
pub fn make_shares<R: Rng>(rng: &mut R, v: &[u64], n: usize) -> Vec<Vec<u64>> {
    assert!(n > 0, "sharing needs at least one party");
    let mut shares: Vec<Vec<u64>> = (0..n - 1)
        .map(|_| {
            v.iter()
                .map(|_| rng.next_u64() >> 3)
                .map(|r| if r >= P { r - P } else { r })
                .collect()
        })
        .collect();
    let last = v
        .iter()
        .enumerate()
        .map(|(k, &x)| shares.iter().fold(x, |acc, s| sub(acc, s[k])))
        .collect();
    shares.push(last);
    shares
}

/// Expand a share from a 32-byte ChaCha20 seed, exactly as the worker does.
/// Uses bulk `fill_bytes` into a stack buffer (bit-identical to `ChaCha20Rng::next_u64` on all targets).
pub fn expand_seed(seed: [u8; 32], len: usize) -> Vec<u64> {
    let mut r = rand_chacha::ChaCha20Rng::from_seed(seed);
    let mut out = Vec::with_capacity(len);
    let mut buf = [0u8; 4096];
    let mut rem = len;
    while rem > 0 {
        let take = rem.min(512);
        let nbytes = take * 8;
        r.fill_bytes(&mut buf[..nbytes]);
        for c in buf[..nbytes].chunks_exact(8) {
            let x = u64::from_le_bytes(c.try_into().unwrap()) >> 3;
            out.push(if x >= P { x - P } else { x });
        }
        rem -= take;
    }
    out
}

/// Seed-compressed additive sharing; the final party gets the correction share.
/// Streams ChaCha20 chunks in-place with zero temporary `Vec<u64>` allocations.
pub fn make_seeded_shares<R: Rng>(rng: &mut R, v: &[u64], n: usize) -> (Vec<[u8; 32]>, Vec<u64>) {
    assert!(n > 0, "sharing needs at least one party");
    let seeds: Vec<[u8; 32]> = (0..n - 1)
        .map(|_| {
            let mut s = [0u8; 32];
            rng.fill_bytes(&mut s);
            s
        })
        .collect();
    let mut last = v.to_vec();
    let mut buf = [0u8; 4096];
    for sd in &seeds {
        let mut r = rand_chacha::ChaCha20Rng::from_seed(*sd);
        for chunk in last.chunks_mut(512) {
            let nbytes = chunk.len() * 8;
            r.fill_bytes(&mut buf[..nbytes]);
            for (x, c) in chunk.iter_mut().zip(buf[..nbytes].chunks_exact(8)) {
                let rv = u64::from_le_bytes(c.try_into().unwrap()) >> 3;
                let rv = if rv >= P { rv - P } else { rv };
                *x = sub(*x, rv);
            }
        }
    }
    (seeds, last)
}

/// Shamir t-of-n sharing: `share_i = f(i+1)` for a random degree-t polynomial `f`.
pub fn make_shamir_shares<R: Rng>(rng: &mut R, v: &[u64], n: usize, t: usize) -> Vec<Vec<u64>> {
    let coeffs: Vec<Vec<u64>> = (0..t)
        .map(|_| v.iter().map(|_| (rng.next_u64() >> 3) % P).collect())
        .collect();
    (0..n)
        .map(|i| {
            let x = (i + 1) as u64;
            v.iter()
                .enumerate()
                .map(|(k, &val)| {
                    let mut acc = 0u64;
                    for c in coeffs.iter().rev() {
                        acc = mul(add(acc, c[k]), x);
                    }
                    add(acc, val)
                })
                .collect()
        })
        .collect()
}

/// Lagrange basis values at `x` for the given distinct field nodes.
pub fn lagrange_at(nodes: &[u64], x: u64) -> Vec<u64> {
    nodes
        .iter()
        .map(|&xi| {
            let (mut num, mut den) = (1u64, 1u64);
            for &xj in nodes {
                if xj != xi {
                    num = mul(num, sub(x, xj));
                    den = mul(den, sub(xi, xj));
                }
            }
            mul(num, inv(den))
        })
        .collect()
}

/// Fill a sub-slice `out` (starting at element offset `elem_offset` of the full share vector)
/// for `t = 2, n = 3` seed-compressed Shamir sharing (`f(3) = v + 3*(s2 - s1)`).
/// Uses `ChaCha20Rng::set_word_pos` so callers can parallelize across chunks with 100%
/// bit-identical output to [`make_seeded_shamir`].
pub fn fill_seeded_shamir_t2_n3_chunk(
    seed1: [u8; 32],
    seed2: [u8; 32],
    v_chunk: &[u64],
    elem_offset: usize,
    out: &mut [u64],
) {
    assert_eq!(v_chunk.len(), out.len());
    let mut r1 = rand_chacha::ChaCha20Rng::from_seed(seed1);
    let mut r2 = rand_chacha::ChaCha20Rng::from_seed(seed2);
    let word_pos = (elem_offset as u128) * 2;
    r1.set_word_pos(word_pos);
    r2.set_word_pos(word_pos);
    let mut b1 = [0u8; 4096];
    let mut b2 = [0u8; 4096];
    for (vc, oc) in v_chunk.chunks(512).zip(out.chunks_mut(512)) {
        let nb = vc.len() * 8;
        r1.fill_bytes(&mut b1[..nb]);
        r2.fill_bytes(&mut b2[..nb]);
        for (k, (&vk, dst)) in vc.iter().zip(oc.iter_mut()).enumerate() {
            let s1_raw = u64::from_le_bytes(b1[k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
            let s1 = if s1_raw >= P { s1_raw - P } else { s1_raw };
            let s2_raw = u64::from_le_bytes(b2[k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
            let s2 = if s2_raw >= P { s2_raw - P } else { s2_raw };
            let d = sub(s2, s1);
            let d3 = add(d, add(d, d));
            *dst = add(vk, d3);
        }
    }
}

/// Compute one full-vector Shamir share chunk at party index `full_slot` (`x = full_slot + 1`)
/// given secret chunk `v_chunk` (at `x = 0`) and `t` seeded parties at `seed_slots`
/// (`x_j = seed_slots[j] + 1`). Uses exact `ChaCha20Rng::set_word_pos((elem_offset as u128) * 2)`
/// so chunks can be computed in parallel across threads while matching `expand_seed` bit-for-bit.
pub fn fill_seeded_shamir_at_slot_chunk(
    seeds: &[[u8; 32]],
    seed_slots: &[usize],
    full_slot: usize,
    v_chunk: &[u64],
    elem_offset: usize,
    out: &mut [u64],
) {
    let t = seeds.len();
    assert_eq!(t, seed_slots.len());
    assert_eq!(v_chunk.len(), out.len());
    let mut nodes: Vec<u64> = Vec::with_capacity(t + 1);
    nodes.push(0u64);
    for &s in seed_slots {
        nodes.push((s + 1) as u64);
    }
    let l = lagrange_at(&nodes, (full_slot + 1) as u64);
    let word_pos = (elem_offset as u128) * 2;
    let mut rngs: Vec<rand_chacha::ChaCha20Rng> = seeds
        .iter()
        .map(|s| {
            let mut r = rand_chacha::ChaCha20Rng::from_seed(*s);
            r.set_word_pos(word_pos);
            r
        })
        .collect();
    let mut bufs: Vec<[u8; 4096]> = vec![[0u8; 4096]; t];
    let mut known_chunk: Vec<[u64; 512]> = vec![[0u64; 512]; t];
    for (vc, oc) in v_chunk.chunks(512).zip(out.chunks_mut(512)) {
        let clen = vc.len();
        let nb = clen * 8;
        for j in 0..t {
            rngs[j].fill_bytes(&mut bufs[j][..nb]);
            for k in 0..clen {
                let x = u64::from_le_bytes(bufs[j][k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
                known_chunk[j][k] = if x >= P { x - P } else { x };
            }
        }
        for (k, (&vk, dst)) in vc.iter().zip(oc.iter_mut()).enumerate() {
            let mut acc = mul(l[0], vk);
            for j in 0..t {
                acc = add(acc, mul(l[j + 1], known_chunk[j][k]));
            }
            *dst = acc;
        }
    }
}

/// Seed-compressed Shamir t-of-n sharing with the same distribution as full Shamir shares.
/// Streams ChaCha20 seeds in 512-element stack chunks (zero temporary `Vec<u64>` allocations)
/// and uses multiplication-free exact Lagrange identities for common `(t, n)` tuples:
///   - `t=1, n=2`: `f(2) = 2*s1 - v`
///   - `t=1, n=3`: `f(2) = 2*s1 - v`, `f(3) = f(2) + (s1 - v)`
///   - `t=2, n=3`: `f(3) = v + 3*(s2 - s1)`
///   - `t=2, n=4`: `f(3) = v + 3*(s2 - s1)`, `f(4) = 2*f(3) - 2*s1 + v`
pub fn make_seeded_shamir<R: Rng>(
    rng: &mut R,
    v: &[u64],
    n: usize,
    t: usize,
) -> (Vec<[u8; 32]>, Vec<Vec<u64>>) {
    let seeds: Vec<[u8; 32]> = (0..t)
        .map(|_| {
            let mut s = [0u8; 32];
            rng.fill_bytes(&mut s);
            s
        })
        .collect();
    let len = v.len();
    if t == 2 && n == 3 {
        let mut r1 = rand_chacha::ChaCha20Rng::from_seed(seeds[0]);
        let mut r2 = rand_chacha::ChaCha20Rng::from_seed(seeds[1]);
        let mut out3 = Vec::with_capacity(len);
        let mut b1 = [0u8; 4096];
        let mut b2 = [0u8; 4096];
        for chunk in v.chunks(512) {
            let nb = chunk.len() * 8;
            r1.fill_bytes(&mut b1[..nb]);
            r2.fill_bytes(&mut b2[..nb]);
            for (k, &vk) in chunk.iter().enumerate() {
                let s1_raw = u64::from_le_bytes(b1[k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
                let s1 = if s1_raw >= P { s1_raw - P } else { s1_raw };
                let s2_raw = u64::from_le_bytes(b2[k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
                let s2 = if s2_raw >= P { s2_raw - P } else { s2_raw };
                let d = sub(s2, s1);
                let d3 = add(d, add(d, d));
                out3.push(add(vk, d3));
            }
        }
        return (seeds, vec![out3]);
    }
    if t == 2 && n == 4 {
        let mut r1 = rand_chacha::ChaCha20Rng::from_seed(seeds[0]);
        let mut r2 = rand_chacha::ChaCha20Rng::from_seed(seeds[1]);
        let mut out3 = Vec::with_capacity(len);
        let mut out4 = Vec::with_capacity(len);
        let mut b1 = [0u8; 4096];
        let mut b2 = [0u8; 4096];
        for chunk in v.chunks(512) {
            let nb = chunk.len() * 8;
            r1.fill_bytes(&mut b1[..nb]);
            r2.fill_bytes(&mut b2[..nb]);
            for (k, &vk) in chunk.iter().enumerate() {
                let s1_raw = u64::from_le_bytes(b1[k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
                let s1 = if s1_raw >= P { s1_raw - P } else { s1_raw };
                let s2_raw = u64::from_le_bytes(b2[k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
                let s2 = if s2_raw >= P { s2_raw - P } else { s2_raw };
                let d = sub(s2, s1);
                let f3 = add(vk, add(d, add(d, d)));
                let f4 = add(sub(add(f3, f3), add(s1, s1)), vk);
                out3.push(f3);
                out4.push(f4);
            }
        }
        return (seeds, vec![out3, out4]);
    }
    if t == 1 && (n == 2 || n == 3) {
        let mut r1 = rand_chacha::ChaCha20Rng::from_seed(seeds[0]);
        let mut out2 = Vec::with_capacity(len);
        let mut out3 = if n == 3 { Vec::with_capacity(len) } else { Vec::new() };
        let mut b1 = [0u8; 4096];
        for chunk in v.chunks(512) {
            let nb = chunk.len() * 8;
            r1.fill_bytes(&mut b1[..nb]);
            for (k, &vk) in chunk.iter().enumerate() {
                let s1_raw = u64::from_le_bytes(b1[k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
                let s1 = if s1_raw >= P { s1_raw - P } else { s1_raw };
                let d = sub(s1, vk);
                let f2 = add(s1, d);
                out2.push(f2);
                if n == 3 {
                    out3.push(add(f2, d));
                }
            }
        }
        return if n == 3 {
            (seeds, vec![out2, out3])
        } else {
            (seeds, vec![out2])
        };
    }
    let nodes: Vec<u64> = std::iter::once(0u64)
        .chain((0..t).map(|j| (j + 1) as u64))
        .collect();
    let ls: Vec<Vec<u64>> = (t..n).map(|i| lagrange_at(&nodes, (i + 1) as u64)).collect();
    let mut full: Vec<Vec<u64>> = (t..n).map(|_| Vec::with_capacity(len)).collect();
    let mut rngs: Vec<rand_chacha::ChaCha20Rng> = seeds
        .iter()
        .map(|s| rand_chacha::ChaCha20Rng::from_seed(*s))
        .collect();
    let mut bufs: Vec<[u8; 4096]> = vec![[0u8; 4096]; t];
    let mut known_chunk: Vec<[u64; 512]> = vec![[0u64; 512]; t];
    for chunk in v.chunks(512) {
        let clen = chunk.len();
        let nb = clen * 8;
        for j in 0..t {
            rngs[j].fill_bytes(&mut bufs[j][..nb]);
            for k in 0..clen {
                let x = u64::from_le_bytes(bufs[j][k * 8..k * 8 + 8].try_into().unwrap()) >> 3;
                known_chunk[j][k] = if x >= P { x - P } else { x };
            }
        }
        for (o_idx, l) in ls.iter().enumerate() {
            let dst = &mut full[o_idx];
            for (k, &vk) in chunk.iter().enumerate() {
                let mut acc = mul(l[0], vk);
                for j in 0..t {
                    acc = add(acc, mul(l[j + 1], known_chunk[j][k]));
                }
                dst.push(acc);
            }
        }
    }
    (seeds, full)
}

/// Lagrange reconstruction coefficients at zero for party indices (evaluation points i+1).
pub fn lagrange_at_zero(idx: &[usize]) -> Vec<u64> {
    idx.iter()
        .map(|&i| {
            let xi = (i + 1) as u64;
            let (mut num, mut den) = (1u64, 1u64);
            for &j in idx {
                if j != i {
                    let xj = (j + 1) as u64;
                    num = mul(num, xj);
                    den = mul(den, sub(xj, xi));
                }
            }
            mul(num, inv(den))
        })
        .collect()
}

/// Pack unsigned values into a little-endian bit stream, `w` bits per value.
/// Writes 64-bit words at a time (`4-6x` faster than byte-by-byte) with identical wire format.
pub fn pack_fixed(vals: &[u64], w: u32) -> Vec<u8> {
    assert!((1..=64).contains(&w));
    let nbytes = (vals.len() * w as usize).div_ceil(8);
    let mut out = vec![0u8; nbytes];
    let mask: u64 = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
    let mut acc: u128 = 0;
    let mut bits: u32 = 0;
    let mut pos: usize = 0;
    for &v in vals {
        acc |= ((v & mask) as u128) << bits;
        bits += w;
        if bits >= 64 {
            let word = (acc as u64).to_le_bytes();
            out[pos..pos + 8].copy_from_slice(&word);
            pos += 8;
            acc >>= 64;
            bits -= 64;
        }
    }
    while bits >= 8 {
        out[pos] = acc as u8;
        pos += 1;
        acc >>= 8;
        bits -= 8;
    }
    if bits > 0 {
        out[pos] = acc as u8;
    }
    out
}

/// Unpack `len` unsigned `w`-bit values from a little-endian bit stream.
/// Reads 64-bit words at a time (`4-6x` faster than byte-by-byte) with identical wire format.
pub fn unpack_fixed(b: &[u8], w: u32, len: usize) -> Result<Vec<u64>> {
    ensure!((1..=64).contains(&w), "bad bit width");
    ensure!(
        b.len() == (len * w as usize).div_ceil(8),
        "packed length mismatch"
    );
    let mask: u64 = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
    let mut out = Vec::with_capacity(len);
    let (mut acc, mut bits, mut pos) = (0u128, 0u32, 0usize);
    for _ in 0..len {
        if bits < w {
            if pos + 8 <= b.len() {
                let word = u64::from_le_bytes(b[pos..pos + 8].try_into().unwrap());
                acc |= (word as u128) << bits;
                pos += 8;
                bits += 64;
            } else {
                while bits < w {
                    acc |= (b[pos] as u128) << bits;
                    pos += 1;
                    bits += 8;
                }
            }
        }
        out.push((acc as u64) & mask);
        acc >>= w;
        bits -= w;
    }
    Ok(out)
}

/// Encode a λ-weighted compact reply directly into a packed bit stream (zero intermediate `Vec<u64>`).
pub fn compact_encode(y: &[u64], lam: u64, k: u32, c: u32) -> Vec<u8> {
    let w = k + c;
    assert!((1..=64).contains(&w));
    let maskk = (1u64 << k) - 1;
    let s = 61 - c;
    let nbytes = (y.len() * w as usize).div_ceil(8);
    let mut out = vec![0u8; nbytes];
    let mut acc: u128 = 0;
    let mut bits: u32 = 0;
    let mut pos: usize = 0;
    for &v in y {
        let u = mul(lam, v);
        let packed = (u & maskk) | ((u >> s) << k);
        acc |= (packed as u128) << bits;
        bits += w;
        if bits >= 64 {
            out[pos..pos + 8].copy_from_slice(&(acc as u64).to_le_bytes());
            pos += 8;
            acc >>= 64;
            bits -= 64;
        }
    }
    while bits >= 8 {
        out[pos] = acc as u8;
        pos += 1;
        acc >>= 8;
        bits -= 8;
    }
    if bits > 0 {
        out[pos] = acc as u8;
    }
    out
}

/// Reconstruct a field result from bounded λ-weighted compact replies.
/// Uses exact Mersenne-prime (`P = 2^61 - 1`) division-free reduction (bit-identical to `u128` division).
pub fn compact_decode(replies: &[Vec<u64>], k: u32, c: u32) -> Result<Vec<u64>> {
    let m = replies.len();
    ensure!(
        m >= 1 && (m as u64) <= 1u64 << (c - 2),
        "too many replies for {c} high bits"
    );
    ensure!(
        k >= 2 && k <= 59 && c >= 2 && k + c <= 64,
        "bad compact parameters"
    );
    let len = replies[0].len();
    ensure!(
        replies.iter().all(|r| r.len() == len),
        "compact reply lengths differ"
    );
    let maskk = (1u64 << k) - 1;
    let half_k = 1u64 << (k - 1);
    let full_k = 1u64 << k;
    let s = 61 - c;
    let half_p = (P as u128) >> 1;
    let mut out = Vec::with_capacity(len);
    #[inline(always)]
    fn finish_elem(sl: u64, sh: u128, s: u32, half_p: u128, maskk: u64, half_k: u64, full_k: u64) -> u64 {
        let x = (sh << s) + half_p;
        let q0 = (x >> 61) as u64;
        let r0 = (x as u64) & P;
        let rem = r0 + q0;
        let q1 = rem >> 61;
        let mut mm = q0 + q1;
        if (rem & P) + q1 >= P {
            mm += 1;
        }
        let y = sl.wrapping_add(mm) & maskk;
        if y >= half_k { P - (full_k - y) } else { y }
    }
    if m == 3 {
        let (r0, r1, r2) = (replies[0].as_slice(), replies[1].as_slice(), replies[2].as_slice());
        for j in 0..len {
            let (v0, v1, v2) = (r0[j], r1[j], r2[j]);
            let sl = (v0 & maskk).wrapping_add(v1 & maskk).wrapping_add(v2 & maskk);
            let sh = ((v0 >> k) + (v1 >> k) + (v2 >> k)) as u128;
            out.push(finish_elem(sl, sh, s, half_p, maskk, half_k, full_k));
        }
        return Ok(out);
    }
    if m == 2 {
        let (r0, r1) = (replies[0].as_slice(), replies[1].as_slice());
        for j in 0..len {
            let (v0, v1) = (r0[j], r1[j]);
            let sl = (v0 & maskk).wrapping_add(v1 & maskk);
            let sh = ((v0 >> k) + (v1 >> k)) as u128;
            out.push(finish_elem(sl, sh, s, half_p, maskk, half_k, full_k));
        }
        return Ok(out);
    }
    for j in 0..len {
        let mut sl = 0u64;
        let mut sh = 0u128;
        for r in replies {
            let v = r[j];
            sl = sl.wrapping_add(v & maskk);
            sh += (v >> k) as u128;
        }
        out.push(finish_elem(sl, sh, s, half_p, maskk, half_k, full_k));
    }
    Ok(out)
}

/// Fused single-pass unpack + compact decode directly from packed `(k + c)`-bit byte streams
/// into `out` (zero intermediate `Vec<u64>` allocations per party).
/// Bit-identical to `unpack_fixed` followed by `compact_decode`.
pub fn compact_decode_packed_into(
    packed: &[&[u8]],
    k: u32,
    c: u32,
    out: &mut [u64],
) -> Result<()> {
    let m = packed.len();
    ensure!(
        m >= 1 && (m as u64) <= 1u64 << (c - 2),
        "too many replies for {c} high bits"
    );
    ensure!(
        k >= 2 && k <= 59 && c >= 2 && k + c <= 64,
        "bad compact parameters"
    );
    let len = out.len();
    let w = k + c;
    let nbytes = (len * w as usize).div_ceil(8);
    ensure!(
        packed.iter().all(|b| b.len() == nbytes),
        "packed compact reply length mismatch"
    );
    let mask_w: u64 = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
    let maskk = (1u64 << k) - 1;
    let half_k = 1u64 << (k - 1);
    let full_k = 1u64 << k;
    let s = 61 - c;
    let half_p = (P as u128) >> 1;

    #[inline(always)]
    fn finish_elem(sl: u64, sh: u128, s: u32, half_p: u128, maskk: u64, half_k: u64, full_k: u64) -> u64 {
        let x = (sh << s) + half_p;
        let q0 = (x >> 61) as u64;
        let r0 = (x as u64) & P;
        let rem = r0 + q0;
        let q1 = rem >> 61;
        let mut mm = q0 + q1;
        if (rem & P) + q1 >= P {
            mm += 1;
        }
        let y = sl.wrapping_add(mm) & maskk;
        if y >= half_k { P - (full_k - y) } else { y }
    }

    // All `m` streams share identical bit-width `w` and length `len`.
    // Fast branchless u64-load path when `w <= 57`: any `w`-bit value starting at bit offset `j*w`
    // fits completely inside ONE unaligned 8-byte little-endian load (`(j*w)%8 + w <= 7 + 57 = 64`),
    // removing all `u128` shifts and loop-carried dependencies.
    if m == 3 {
        let (b0, b1, b2) = (packed[0], packed[1], packed[2]);
        let wu = w as usize;
        if w <= 57 && len > 0 {
            let safe_len = if nbytes >= 8 {
                (((nbytes - 8) * 8) / wu + 1).min(len)
            } else {
                0
            };
            let mut bit_off = 0usize;
            for dst in &mut out[..safe_len] {
                let byte_off = bit_off >> 3;
                let sh_bit = (bit_off & 7) as u32;
                let v0 = (u64::from_le_bytes(b0[byte_off..byte_off + 8].try_into().unwrap()) >> sh_bit) & mask_w;
                let v1 = (u64::from_le_bytes(b1[byte_off..byte_off + 8].try_into().unwrap()) >> sh_bit) & mask_w;
                let v2 = (u64::from_le_bytes(b2[byte_off..byte_off + 8].try_into().unwrap()) >> sh_bit) & mask_w;
                bit_off += wu;
                let sl = (v0 & maskk).wrapping_add(v1 & maskk).wrapping_add(v2 & maskk);
                let sh = ((v0 >> k) + (v1 >> k) + (v2 >> k)) as u128;
                *dst = finish_elem(sl, sh, s, half_p, maskk, half_k, full_k);
            }
            for dst in &mut out[safe_len..] {
                let byte_off = bit_off >> 3;
                let sh_bit = (bit_off & 7) as u32;
                let mut w0 = 0u64;
                let mut w1 = 0u64;
                let mut w2 = 0u64;
                let avail = nbytes - byte_off;
                for bi in 0..avail {
                    w0 |= (b0[byte_off + bi] as u64) << (bi * 8);
                    w1 |= (b1[byte_off + bi] as u64) << (bi * 8);
                    w2 |= (b2[byte_off + bi] as u64) << (bi * 8);
                }
                let v0 = (w0 >> sh_bit) & mask_w;
                let v1 = (w1 >> sh_bit) & mask_w;
                let v2 = (w2 >> sh_bit) & mask_w;
                bit_off += wu;
                let sl = (v0 & maskk).wrapping_add(v1 & maskk).wrapping_add(v2 & maskk);
                let sh = ((v0 >> k) + (v1 >> k) + (v2 >> k)) as u128;
                *dst = finish_elem(sl, sh, s, half_p, maskk, half_k, full_k);
            }
            return Ok(());
        }
        let (mut a0, mut a1, mut a2) = (0u128, 0u128, 0u128);
        let (mut bits, mut pos) = (0u32, 0usize);
        for dst in out.iter_mut() {
            if bits < w {
                if pos + 8 <= nbytes {
                    let w0 = u64::from_le_bytes(b0[pos..pos + 8].try_into().unwrap());
                    let w1 = u64::from_le_bytes(b1[pos..pos + 8].try_into().unwrap());
                    let w2 = u64::from_le_bytes(b2[pos..pos + 8].try_into().unwrap());
                    a0 |= (w0 as u128) << bits;
                    a1 |= (w1 as u128) << bits;
                    a2 |= (w2 as u128) << bits;
                    pos += 8;
                    bits += 64;
                } else {
                    while bits < w {
                        a0 |= (b0[pos] as u128) << bits;
                        a1 |= (b1[pos] as u128) << bits;
                        a2 |= (b2[pos] as u128) << bits;
                        pos += 1;
                        bits += 8;
                    }
                }
            }
            let v0 = (a0 as u64) & mask_w;
            let v1 = (a1 as u64) & mask_w;
            let v2 = (a2 as u64) & mask_w;
            a0 >>= w;
            a1 >>= w;
            a2 >>= w;
            bits -= w;
            let sl = (v0 & maskk).wrapping_add(v1 & maskk).wrapping_add(v2 & maskk);
            let sh = ((v0 >> k) + (v1 >> k) + (v2 >> k)) as u128;
            *dst = finish_elem(sl, sh, s, half_p, maskk, half_k, full_k);
        }
        return Ok(());
    }
    if m == 2 {
        let (b0, b1) = (packed[0], packed[1]);
        let wu = w as usize;
        if w <= 57 && len > 0 {
            let safe_len = if nbytes >= 8 {
                (((nbytes - 8) * 8) / wu + 1).min(len)
            } else {
                0
            };
            let mut bit_off = 0usize;
            for dst in &mut out[..safe_len] {
                let byte_off = bit_off >> 3;
                let sh_bit = (bit_off & 7) as u32;
                let v0 = (u64::from_le_bytes(b0[byte_off..byte_off + 8].try_into().unwrap()) >> sh_bit) & mask_w;
                let v1 = (u64::from_le_bytes(b1[byte_off..byte_off + 8].try_into().unwrap()) >> sh_bit) & mask_w;
                bit_off += wu;
                let sl = (v0 & maskk).wrapping_add(v1 & maskk);
                let sh = ((v0 >> k) + (v1 >> k)) as u128;
                *dst = finish_elem(sl, sh, s, half_p, maskk, half_k, full_k);
            }
            for dst in &mut out[safe_len..] {
                let byte_off = bit_off >> 3;
                let sh_bit = (bit_off & 7) as u32;
                let (mut w0, mut w1) = (0u64, 0u64);
                let avail = nbytes - byte_off;
                for bi in 0..avail {
                    w0 |= (b0[byte_off + bi] as u64) << (bi * 8);
                    w1 |= (b1[byte_off + bi] as u64) << (bi * 8);
                }
                let v0 = (w0 >> sh_bit) & mask_w;
                let v1 = (w1 >> sh_bit) & mask_w;
                bit_off += wu;
                let sl = (v0 & maskk).wrapping_add(v1 & maskk);
                let sh = ((v0 >> k) + (v1 >> k)) as u128;
                *dst = finish_elem(sl, sh, s, half_p, maskk, half_k, full_k);
            }
            return Ok(());
        }
        let (mut a0, mut a1) = (0u128, 0u128);
        let (mut bits, mut pos) = (0u32, 0usize);
        for dst in out.iter_mut() {
            if bits < w {
                if pos + 8 <= nbytes {
                    let w0 = u64::from_le_bytes(b0[pos..pos + 8].try_into().unwrap());
                    let w1 = u64::from_le_bytes(b1[pos..pos + 8].try_into().unwrap());
                    a0 |= (w0 as u128) << bits;
                    a1 |= (w1 as u128) << bits;
                    pos += 8;
                    bits += 64;
                } else {
                    while bits < w {
                        a0 |= (b0[pos] as u128) << bits;
                        a1 |= (b1[pos] as u128) << bits;
                        pos += 1;
                        bits += 8;
                    }
                }
            }
            let v0 = (a0 as u64) & mask_w;
            let v1 = (a1 as u64) & mask_w;
            a0 >>= w;
            a1 >>= w;
            bits -= w;
            let sl = (v0 & maskk).wrapping_add(v1 & maskk);
            let sh = ((v0 >> k) + (v1 >> k)) as u128;
            *dst = finish_elem(sl, sh, s, half_p, maskk, half_k, full_k);
        }
        return Ok(());
    }
    let mut accs = vec![0u128; m];
    let (mut bits, mut pos) = (0u32, 0usize);
    for dst in out.iter_mut() {
        if bits < w {
            if pos + 8 <= nbytes {
                for (a, b) in accs.iter_mut().zip(packed.iter()) {
                    let word = u64::from_le_bytes(b[pos..pos + 8].try_into().unwrap());
                    *a |= (word as u128) << bits;
                }
                pos += 8;
                bits += 64;
            } else {
                while bits < w {
                    for (a, b) in accs.iter_mut().zip(packed.iter()) {
                        *a |= (b[pos] as u128) << bits;
                    }
                    pos += 1;
                    bits += 8;
                }
            }
        }
        let mut sl = 0u64;
        let mut sh = 0u128;
        for a in accs.iter_mut() {
            let v = (*a as u64) & mask_w;
            *a >>= w;
            sl = sl.wrapping_add(v & maskk);
            sh += (v >> k) as u128;
        }
        bits -= w;
        *dst = finish_elem(sl, sh, s, half_p, maskk, half_k, full_k);
    }
    Ok(())
}

/// Convenience allocating wrapper around [`compact_decode_packed_into`].
pub fn compact_decode_packed(packed: &[&[u8]], k: u32, c: u32, len: usize) -> Result<Vec<u64>> {
    let mut out = vec![0u64; len];
    compact_decode_packed_into(packed, k, c, &mut out)?;
    Ok(out)
}

pub fn compact_high_bits(m: usize) -> u32 {
    (usize::BITS - (m.max(1) - 1).leading_zeros()) + 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_arithmetic_and_packing_roundtrip() {
        assert_eq!(add(P - 1, 2), 1);
        assert_eq!(mul(P - 1, P - 1), 1);
        let values = [0, 1, (1 << 20) - 1, 17];
        let packed = pack_fixed(&values, 20);
        assert_eq!(unpack_fixed(&packed, 20, values.len()).unwrap(), values);
    }

    #[test]
    fn seeded_shares_reconstruct() {
        let values = [0, 1, P - 1, 42];
        let mut rng = rand::rng();
        let (seeds, last) = make_seeded_shares(&mut rng, &values, 4);
        let mut sum = last;
        for seed in seeds {
            for (x, y) in sum.iter_mut().zip(expand_seed(seed, values.len())) {
                *x = add(*x, y);
            }
        }
        assert_eq!(sum, values);
    }

    #[test]
    fn seeded_shamir_at_arbitrary_slots_reconstructs_exact() {
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(1337);
        let len = 1300usize;
        let secret: Vec<u64> = (0..len).map(|_| (rng.next_u64() >> 3) % P).collect();
        // t=2, n=4 with remote slots [2, 3] seeded and nearby slots [0, 1] full
        let seed_slots = [2usize, 3usize];
        let mut s0 = [0u8; 32];
        let mut s1 = [0u8; 32];
        rng.fill_bytes(&mut s0);
        rng.fill_bytes(&mut s1);
        let seeds = [s0, s1];
        let mut full0 = vec![0u64; len];
        let mut full1 = vec![0u64; len];
        // Test split across chunk boundaries (offset 0 and offset 512)
        fill_seeded_shamir_at_slot_chunk(&seeds, &seed_slots, 0, &secret[..512], 0, &mut full0[..512]);
        fill_seeded_shamir_at_slot_chunk(&seeds, &seed_slots, 0, &secret[512..], 512, &mut full0[512..]);
        fill_seeded_shamir_at_slot_chunk(&seeds, &seed_slots, 1, &secret[..512], 0, &mut full1[..512]);
        fill_seeded_shamir_at_slot_chunk(&seeds, &seed_slots, 1, &secret[512..], 512, &mut full1[512..]);
        let shares = [full0, full1, expand_seed(s0, len), expand_seed(s1, len)];
        // Every 3-of-4 subset must reconstruct `secret` bit-for-bit!
        for subset in [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
            let lam = lagrange_at_zero(&subset);
            for k in 0..len {
                let mut acc = 0u64;
                for (j, &idx) in subset.iter().enumerate() {
                    acc = add(acc, mul(lam[j], shares[idx][k]));
                }
                assert_eq!(acc, secret[k], "mismatch at k={k} subset={subset:?}");
            }
        }
    }

    #[test]
    fn compact_encode_decode_matches_reference() {
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(42);
        for &(m, k) in &[(3usize, 32u32), (3, 45), (4, 52), (4, 56)] {
            let c = compact_high_bits(m);
            let idx: Vec<usize> = (0..m).collect();
            let lam = lagrange_at_zero(&idx);
            let half = 1i64 << (k - 2);
            let plain: Vec<u64> = (0..257)
                .map(|j| {
                    let s = match j {
                        0 => 0,
                        1 => 1,
                        2 => -1,
                        3 => half - 1,
                        4 => -half,
                        _ => (rng.next_u64() as i64) % half,
                    };
                    reduce_i128(s as i128)
                })
                .collect();
            let shares = make_shamir_shares(&mut rng, &plain, m, m - 1);
            let packed: Vec<Vec<u8>> = shares
                .iter()
                .zip(&lam)
                .map(|(s, &l)| compact_encode(s, l, k, c))
                .collect();
            let replies: Vec<Vec<u64>> = packed
                .iter()
                .map(|enc| unpack_fixed(enc, k + c, plain.len()).unwrap())
                .collect();
            let got = compact_decode(&replies, k, c).unwrap();
            assert_eq!(got, plain, "mismatch for m={m}, k={k}, c={c}");
            let packed_refs: Vec<&[u8]> = packed.iter().map(|b| b.as_slice()).collect();
            let got_packed = compact_decode_packed(&packed_refs, k, c, plain.len()).unwrap();
            assert_eq!(got_packed, plain, "packed mismatch for m={m}, k={k}, c={c}");
        }
    }

    #[test]
    fn fast_seeded_shamir_and_expand_match_reference() {
        for len in [0usize, 1, 7, 511, 512, 513, 1500] {
            let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(100 + len as u64);
            let mut sd = [0u8; 32];
            rng.fill_bytes(&mut sd);
            let fast = expand_seed(sd, len);
            let mut r_ref = rand_chacha::ChaCha20Rng::from_seed(sd);
            let ref_v: Vec<u64> = (0..len)
                .map(|_| {
                    let x = r_ref.next_u64() >> 3;
                    if x >= P { x - P } else { x }
                })
                .collect();
            assert_eq!(fast, ref_v, "expand_seed mismatch at len={len}");

            let v: Vec<u64> = (0..len).map(|_| (rng.next_u64() >> 3) % P).collect();
            for &(n, t) in &[(2usize, 1usize), (3, 1), (3, 2), (4, 2), (5, 3)] {
                let mut r1 = rand_chacha::ChaCha20Rng::seed_from_u64(777 + n as u64 * 10 + t as u64);
                let (seeds, full) = make_seeded_shamir(&mut r1, &v, n, t);
                let mut all: Vec<Vec<u64>> = seeds.iter().map(|s| expand_seed(*s, len)).collect();
                all.extend(full);
                let idx: Vec<usize> = (n - (t + 1)..n).collect();
                let lam = lagrange_at_zero(&idx);
                let mut rec = vec![0u64; len];
                for (&pi, &c) in idx.iter().zip(&lam) {
                    for k in 0..len {
                        rec[k] = add(rec[k], mul(c, all[pi][k]));
                    }
                }
                assert_eq!(rec, v, "shamir reconstruct failed for n={n} t={t} len={len}");
                if n == 3 && t == 2 && len > 0 {
                    let mut chunked = vec![0u64; len];
                    for (ci, dst) in chunked.chunks_mut(137).enumerate() {
                        let off = ci * 137;
                        fill_seeded_shamir_t2_n3_chunk(
                            seeds[0],
                            seeds[1],
                            &v[off..off + dst.len()],
                            off,
                            dst,
                        );
                    }
                    assert_eq!(chunked, all[2], "chunked t=2,n=3 mismatch at len={len}");
                }
            }
        }
    }
}
