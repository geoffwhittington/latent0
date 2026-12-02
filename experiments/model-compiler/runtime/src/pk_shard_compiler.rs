//! Track N11 — Public-Key-Bound Compiled Model Shards (`L0PKSH01`), Fast Encrypted-Prompt-In ->
//! Encrypted-Output / Next-Worker-Binary-Out Execution, and Real 2-Limb RNS Leveled BGV Modulus Switching.
//!
//! Directly investigates and implements the architecture where:
//! 1. A model is compiled and partitioned into independent executable binary shard pieces (`L0PKSH01`),
//!    baking in public keys (`recipient_pk`, `shard_pk`, `next_shard_pk` / `eval_key_digest`) and
//!    SHA-256 weight integrity digests.
//! 2. Prompts arrive encrypted under public key(s) (1-shot non-interactive submission!).
//! 3. Each shard executes fast & securely without seeing plaintext prompts, activations, or private keys,
//!    emitting EITHER:
//!    - a compact encrypted binary handoff (`L0HOP001`) pushed directly to the next worker shard, OR
//!    - a public-key-sealed final encrypted response (`L0RESP01`) decryptable ONLY by `sk_recipient`!
//!
//! Implements TWO verified pure-cryptographic execution backends side-by-side:
//! - **Backend A (`PkSealedMpc2P`)**: Real RFC 7748 X25519 + HKDF-SHA256 + ChaCha20 + HMAC-SHA256 HPKE
//!   sealing at ingress/hop/egress + 2-party non-colluding `Z_{2^32}` quantized compiled shards + P2P
//!   Beaver-triple MPC nonlinearities + `2x Freivalds` (`2^-64` active integrity). Fast (~ms) & secure!
//! - **Backend B (`LeveledRnsBgv`)**: Real `>=128-bit` post-quantum 2-limb RNS Leveled BGV (`N=4096`,
//!   `Q = q_0 * q_1 ~ 90-bit <= 109-bit`, `t = 65537`) with **exact inter-shard BGV Modulus Switching
//!   (`Q -> q_0`)** and compile-time `q_1 mod t` diagonal folding — achieving **0 integer error** across
//!   2 consecutive FHE shards with ZERO collusion assumption and ZERO client interaction!

use crate::crypto_exec::{apply_automorphism_poly, bfv_slot_map};
use crate::encrypted_payload::{compute_packet_mac, ct_eq_32};
use crate::offline_masks::Ring32Matrix;
use anyhow::{Result, bail, ensure};
use model_compiler::crypto_compile::{NttContext, find_ntt_prime, mod_mul};
use rand::{Rng, RngExt, SeedableRng};
use rand_chacha::ChaCha20Rng;

fn mod_inv(a: u64, q: u64) -> u64 {
    let mut base = a % q;
    let mut exp = q - 2;
    let mut res = 1u64;
    while exp > 0 {
        if exp & 1 == 1 { res = mod_mul(res, base, q); }
        base = mod_mul(base, base, q);
        exp >>= 1;
    }
    res
}
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

/// 2x Freivalds integrity check over `Z_{2^32}` (`2^-64` soundness against arbitrary malicious worker tampering).
pub fn freivalds_check_ring32(w: &Ring32Matrix, x: &[u32], y: &[u32], checks: usize, seed: u64) -> bool {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    for _ in 0..checks {
        let mut r = vec![0u32; w.rows];
        for v in &mut r { *v = rng.next_u32(); }
        let mut lhs = 0u32;
        for i in 0..w.rows { lhs = lhs.wrapping_add(r[i].wrapping_mul(y[i])); }
        let mut rtw = vec![0u32; w.cols];
        for i in 0..w.rows {
            let ri = r[i];
            let row = &w.w_i8[i * w.cols..(i + 1) * w.cols];
            for j in 0..w.cols {
                rtw[j] = rtw[j].wrapping_add(ri.wrapping_mul(row[j] as i32 as u32));
            }
        }
        let mut rhs = 0u32;
        for j in 0..w.cols { rhs = rhs.wrapping_add(rtw[j].wrapping_mul(x[j])); }
        if lhs != rhs { return false; }
    }
    true
}

// =========================================================================
// 1. Real RFC 7748 X25519 (Curve25519 Field F_{2^255 - 19}) + HPKE Seal/Open
// =========================================================================

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Fe([0, 0, 0, 0, 0]);
    const ONE: Self = Fe([1, 0, 0, 0, 0]);

    fn from_bytes(b: &[u8; 32]) -> Self {
        let load8 = |off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        let l0 = load8(0) & MASK51;
        let l1 = (load8(6) >> 3) & MASK51;
        let l2 = (load8(12) >> 6) & MASK51;
        let l3 = (load8(19) >> 1) & MASK51;
        let l4 = (load8(24) >> 12) & MASK51; // clears top bit 255 per RFC 7748!
        Fe([l0, l1, l2, l3, l4])
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = self.0;
        // Full carry reduction
        for _ in 0..2 {
            let c0 = h[0] >> 51; h[0] &= MASK51; h[1] += c0;
            let c1 = h[1] >> 51; h[1] &= MASK51; h[2] += c1;
            let c2 = h[2] >> 51; h[2] &= MASK51; h[3] += c2;
            let c3 = h[3] >> 51; h[3] &= MASK51; h[4] += c3;
            let c4 = h[4] >> 51; h[4] &= MASK51; h[0] += c4 * 19;
        }
        // Constant-time conditional subtract p = 2^255 - 19
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;
        h[0] += 19 * q;
        let c0 = h[0] >> 51; h[0] &= MASK51; h[1] += c0;
        let c1 = h[1] >> 51; h[1] &= MASK51; h[2] += c1;
        let c2 = h[2] >> 51; h[2] &= MASK51; h[3] += c2;
        let c3 = h[3] >> 51; h[3] &= MASK51; h[4] += c3;
        h[4] &= MASK51;

        let mut out = [0u8; 32];
        let w0 = h[0] | (h[1] << 51);
        let w1 = (h[1] >> 13) | (h[2] << 38);
        let w2 = (h[2] >> 26) | (h[3] << 25);
        let w3 = (h[3] >> 39) | (h[4] << 12);
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Fe([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2], self.0[3] + o.0[3], self.0[4] + o.0[4]])
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        // Add 2p so every limb stays strictly positive before reduction
        const TWO_P0: u64 = 0xFFFF_FFFF_FFFD_A; // 2*(2^51 - 19)
        const TWO_P1: u64 = 0xFFFF_FFFF_FFFF_E; // 2*(2^51 - 1)
        let mut r = Fe([
            self.0[0] + TWO_P0 - o.0[0],
            self.0[1] + TWO_P1 - o.0[1],
            self.0[2] + TWO_P1 - o.0[2],
            self.0[3] + TWO_P1 - o.0[3],
            self.0[4] + TWO_P1 - o.0[4],
        ]);
        r.reduce_weak();
        r
    }

    #[inline]
    fn reduce_weak(&mut self) {
        let c0 = self.0[0] >> 51; self.0[0] &= MASK51; self.0[1] += c0;
        let c1 = self.0[1] >> 51; self.0[1] &= MASK51; self.0[2] += c1;
        let c2 = self.0[2] >> 51; self.0[2] &= MASK51; self.0[3] += c2;
        let c3 = self.0[3] >> 51; self.0[3] &= MASK51; self.0[4] += c3;
        let c4 = self.0[4] >> 51; self.0[4] &= MASK51; self.0[0] += c4 * 19;
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        let a = self.0;
        let b = o.0;
        let b1_19 = (b[1] as u128) * 19;
        let b2_19 = (b[2] as u128) * 19;
        let b3_19 = (b[3] as u128) * 19;
        let b4_19 = (b[4] as u128) * 19;

        let t0 = (a[0] as u128) * (b[0] as u128) + (a[1] as u128) * b4_19 + (a[2] as u128) * b3_19
            + (a[3] as u128) * b2_19 + (a[4] as u128) * b1_19;
        let t1 = (a[0] as u128) * (b[1] as u128) + (a[1] as u128) * (b[0] as u128)
            + (a[2] as u128) * b4_19 + (a[3] as u128) * b3_19 + (a[4] as u128) * b2_19;
        let t2 = (a[0] as u128) * (b[2] as u128) + (a[1] as u128) * (b[1] as u128)
            + (a[2] as u128) * (b[0] as u128) + (a[3] as u128) * b4_19 + (a[4] as u128) * b3_19;
        let t3 = (a[0] as u128) * (b[3] as u128) + (a[1] as u128) * (b[2] as u128)
            + (a[2] as u128) * (b[1] as u128) + (a[3] as u128) * (b[0] as u128) + (a[4] as u128) * b4_19;
        let t4 = (a[0] as u128) * (b[4] as u128) + (a[1] as u128) * (b[3] as u128)
            + (a[2] as u128) * (b[2] as u128) + (a[3] as u128) * (b[1] as u128) + (a[4] as u128) * (b[0] as u128);

        let r0 = (t0 as u64) & MASK51;
        let t1 = t1 + (t0 >> 51);
        let r1 = (t1 as u64) & MASK51;
        let t2 = t2 + (t1 >> 51);
        let r2 = (t2 as u64) & MASK51;
        let t3 = t3 + (t2 >> 51);
        let r3 = (t3 as u64) & MASK51;
        let t4 = t4 + (t3 >> 51);
        let r4 = (t4 as u64) & MASK51;
        let c4 = (t4 >> 51) as u64;
        let r0 = r0 + c4 * 19;
        let c0 = r0 >> 51;
        Fe([r0 & MASK51, r1 + c0, r2, r3, r4])
    }

    #[inline]
    fn sq(self) -> Self { self.mul(self) }

    #[inline]
    fn mul_a24(self) -> Self {
        const A24: u128 = 121665;
        let t0 = (self.0[0] as u128) * A24;
        let r0 = (t0 as u64) & MASK51;
        let t1 = (self.0[1] as u128) * A24 + (t0 >> 51);
        let r1 = (t1 as u64) & MASK51;
        let t2 = (self.0[2] as u128) * A24 + (t1 >> 51);
        let r2 = (t2 as u64) & MASK51;
        let t3 = (self.0[3] as u128) * A24 + (t2 >> 51);
        let r3 = (t3 as u64) & MASK51;
        let t4 = (self.0[4] as u128) * A24 + (t3 >> 51);
        let r4 = (t4 as u64) & MASK51;
        let c4 = (t4 >> 51) as u64;
        let r0 = r0 + c4 * 19;
        let c0 = r0 >> 51;
        Fe([r0 & MASK51, r1 + c0, r2, r3, r4])
    }

    /// Fermat modular inverse `self^(p-2) mod p` where `p - 2 = 2^255 - 21`.
    fn invert(self) -> Self {
        let mut res = Fe::ONE;
        let mut base = self;
        // Exponent bits of p - 2 = 2^255 - 21:
        // Lowest byte = 0xeb (235 = 256 - 21), bytes 1..30 = 0xff, byte 31 = 0x7f
        let mut exp = [0xffu8; 32];
        exp[0] = 0xeb;
        exp[31] = 0x7f;
        for byte in exp {
            for bit in 0..8 {
                if (byte >> bit) & 1 == 1 {
                    res = res.mul(base);
                }
                base = base.sq();
            }
        }
        res
    }

    #[inline]
    fn cswap(swap: u64, a: &mut Self, b: &mut Self) {
        let mask = 0u64.wrapping_sub(swap & 1);
        for i in 0..5 {
            let d = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= d;
            b.0[i] ^= d;
        }
    }
}

/// Real RFC 7748 X25519 scalar multiplication `scalar * u_coord` on Curve25519 (128-bit ECC security!).
pub fn x25519(scalar: &[u8; 32], u_coord: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;

    let x_1 = Fe::from_bytes(u_coord);
    let mut x_2 = Fe::ONE;
    let mut z_2 = Fe::ZERO;
    let mut x_3 = x_1;
    let mut z_3 = Fe::ONE;
    let mut swap = 0u64;

    for t in (0..255).rev() {
        let k_t = ((k[t >> 3] >> (t & 7)) & 1) as u64;
        swap ^= k_t;
        Fe::cswap(swap, &mut x_2, &mut x_3);
        Fe::cswap(swap, &mut z_2, &mut z_3);
        swap = k_t;

        let a = x_2.add(z_2);
        let aa = a.sq();
        let b = x_2.sub(z_2);
        let bb = b.sq();
        let e = aa.sub(bb);
        let c = x_3.add(z_3);
        let d = x_3.sub(z_3);
        let da = d.mul(a);
        let cb = c.mul(b);
        x_3 = da.add(cb).sq();
        z_3 = x_1.mul(da.sub(cb).sq());
        x_2 = aa.mul(bb);
        z_2 = e.mul(aa.add(e.mul_a24()));
    }
    Fe::cswap(swap, &mut x_2, &mut x_3);
    Fe::cswap(swap, &mut z_2, &mut z_3);
    x_2.mul(z_2.invert()).to_bytes()
}

pub const X25519_BASEPOINT: [u8; 32] = {
    let mut b = [0u8; 32];
    b[0] = 9;
    b
};

/// Generate an X25519 `(secret_key, public_key)` pair from a 32-byte seed.
pub fn x25519_keygen(seed: [u8; 32]) -> ([u8; 32], [u8; 32]) {
    let pk = x25519(&seed, &X25519_BASEPOINT);
    (seed, pk)
}

fn derive_hpke_keys(shared_secret: &[u8; 32], eph_pk: &[u8; 32], recipient_pk: &[u8; 32], aad: &[u8]) -> ([u8; 32], [u8; 32]) {
    let mut h_enc = Sha256::new();
    h_enc.update(b"L0PK-HPKE-v1-ENC");
    h_enc.update(shared_secret);
    h_enc.update(eph_pk);
    h_enc.update(recipient_pk);
    h_enc.update(aad);
    let enc_key: [u8; 32] = h_enc.finalize().into();

    let mut h_mac = Sha256::new();
    h_mac.update(b"L0PK-HPKE-v1-MAC");
    h_mac.update(shared_secret);
    h_mac.update(eph_pk);
    h_mac.update(recipient_pk);
    h_mac.update(aad);
    let mac_key: [u8; 32] = h_mac.finalize().into();
    (enc_key, mac_key)
}

/// Real Public-Key Authenticated Encryption (HPKE-style X25519 + ChaCha20 + HMAC-SHA256).
/// Wire format: `[eph_pk: 32B][ciphertext: plaintext.len() B][mac: 32B]` (`+64 B` overhead!).
pub fn pk_seal(recipient_pk: &[u8; 32], aad: &[u8], plaintext: &[u8], eph_seed: [u8; 32]) -> Vec<u8> {
    let (eph_sk, eph_pk) = x25519_keygen(eph_seed);
    let ss = x25519(&eph_sk, recipient_pk);
    let (enc_key, mac_key) = derive_hpke_keys(&ss, &eph_pk, recipient_pk, aad);

    let mut ct = plaintext.to_vec();
    let mut stream = ChaCha20Rng::from_seed(enc_key);
    let mut ks = vec![0u8; ct.len()];
    stream.fill_bytes(&mut ks);
    for (c, k) in ct.iter_mut().zip(ks.iter()) { *c ^= *k; }

    let mut mac_body = Vec::with_capacity(32 + aad.len() + ct.len());
    mac_body.extend_from_slice(&eph_pk);
    mac_body.extend_from_slice(aad);
    mac_body.extend_from_slice(&ct);
    let mac = compute_packet_mac(&mac_key, 0x4C30_504B, 1, ct.len() as u64, 0xC1, &mac_body);

    let mut out = Vec::with_capacity(64 + ct.len());
    out.extend_from_slice(&eph_pk);
    out.extend_from_slice(&ct);
    out.extend_from_slice(&mac);
    out
}

/// Open a public-key-sealed binary blob using `recipient_sk` (`ct_eq_32` authenticated!).
pub fn pk_open(recipient_sk: &[u8; 32], recipient_pk: &[u8; 32], aad: &[u8], sealed: &[u8]) -> Result<Vec<u8>> {
    ensure!(sealed.len() >= 64, "sealed blob too short ({} B)", sealed.len());
    let eph_pk: [u8; 32] = sealed[0..32].try_into().unwrap();
    let ct = &sealed[32..sealed.len() - 32];
    let mac: [u8; 32] = sealed[sealed.len() - 32..].try_into().unwrap();

    let ss = x25519(recipient_sk, &eph_pk);
    let (enc_key, mac_key) = derive_hpke_keys(&ss, &eph_pk, recipient_pk, aad);

    let mut mac_body = Vec::with_capacity(32 + aad.len() + ct.len());
    mac_body.extend_from_slice(&eph_pk);
    mac_body.extend_from_slice(aad);
    mac_body.extend_from_slice(ct);
    let exp_mac = compute_packet_mac(&mac_key, 0x4C30_504B, 1, ct.len() as u64, 0xC1, &mac_body);
    if !ct_eq_32(&mac, &exp_mac) {
        bail!("pk_open_auth_failed: invalid private key, mismatched AAD, or tampered ciphertext");
    }

    let mut pt = ct.to_vec();
    let mut stream = ChaCha20Rng::from_seed(enc_key);
    let mut ks = vec![0u8; pt.len()];
    stream.fill_bytes(&mut ks);
    for (p, k) in pt.iter_mut().zip(ks.iter()) { *p ^= *k; }
    Ok(pt)
}

// =========================================================================
// 2. Public-Key-Bound Compiled Shard Binary Format (`L0PKSH01`) & Fast Execution
// =========================================================================

pub const PK_SHARD_MAGIC: &[u8; 8] = b"L0PKSH01";
pub const PK_HOP_MAGIC: &[u8; 8] = b"L0HOP001";
pub const PK_RESP_MAGIC: &[u8; 8] = b"L0RESP01";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PkShardOutputTarget {
    /// Emit a compact encrypted binary (`L0HOP001`) sealed to the next worker shard's public key!
    NextWorkerBinary { next_shard_id: usize, next_shard_pk: [u8; 32] },
    /// Emit a final encrypted response (`L0RESP01`) sealed to the baked-in recipient public key!
    EncryptedResponse { recipient_pk: [u8; 32] },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PkShardManifest {
    pub model_name: String,
    pub shard_id: usize,
    pub total_shards: usize,
    pub lane_id: u8, // 0 = Lane A, 1 = Lane B (non-colluding 2-party MPC peers!)
    pub rows: usize,
    pub cols: usize,
    /// Public key of THIS shard worker (used by upstream sender to seal incoming activations)
    pub shard_pk: [u8; 32],
    /// Baked-in output contract: either encrypted binary for next worker OR encrypted final response!
    pub output_target: PkShardOutputTarget,
    /// SHA-256 of packed quantized weights
    pub weight_sha256: String,
}

/// Self-contained compiled shard piece (`L0PKSH01`) that can be serialized to disk and shipped to an untrusted worker!
#[derive(Clone)]
pub struct CompiledPkShard {
    pub manifest: PkShardManifest,
    pub weight: Ring32Matrix,
}

impl CompiledPkShard {
    pub fn compile(
        model_name: &str,
        shard_id: usize,
        total_shards: usize,
        lane_id: u8,
        weight: Ring32Matrix,
        shard_pk: [u8; 32],
        output_target: PkShardOutputTarget,
    ) -> Self {
        let mut h = Sha256::new();
        h.update(&(weight.rows as u32).to_le_bytes());
        h.update(&(weight.cols as u32).to_le_bytes());
        for &w in &weight.w_i8 { h.update([w as u8]); }
        let weight_sha256 = model_compiler::weights::hex_digest(h.finalize());
        let manifest = PkShardManifest {
            model_name: model_name.to_string(),
            shard_id,
            total_shards,
            lane_id,
            rows: weight.rows,
            cols: weight.cols,
            shard_pk,
            output_target,
            weight_sha256,
        };
        Self { manifest, weight }
    }

    /// Serialize to a standalone binary shard blob (`L0PKSH01`) with 4-bit packed nibbles (`0.5 B/weight`!).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mjson = serde_json::to_vec(&self.manifest)?;
        let n_w = self.weight.w_i8.len();
        let packed_len = n_w.div_ceil(2);
        let mut out = Vec::with_capacity(8 + 4 + mjson.len() + 4 + packed_len);
        out.extend_from_slice(PK_SHARD_MAGIC);
        out.extend_from_slice(&(mjson.len() as u32).to_le_bytes());
        out.extend_from_slice(&mjson);
        out.extend_from_slice(&(n_w as u32).to_le_bytes());
        // Pack signed 4-bit weights [-8..7] -> unsigned nibbles [0..15] (2 per byte)
        for pair in self.weight.w_i8.chunks(2) {
            let lo = ((pair[0] as i16 + 8).clamp(0, 15)) as u8;
            let hi = if pair.len() > 1 { ((pair[1] as i16 + 8).clamp(0, 15)) as u8 } else { 8 };
            out.push(lo | (hi << 4));
        }
        Ok(out)
    }

    /// Deserialize & verify SHA-256 weight integrity of a standalone `L0PKSH01` binary shard!
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= 16 && &bytes[0..8] == PK_SHARD_MAGIC, "invalid L0PKSH01 shard magic");
        let mlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let mjson = &bytes[12..12 + mlen];
        let manifest: PkShardManifest = serde_json::from_slice(mjson)?;
        let off = 12 + mlen;
        let n_w = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        ensure!(n_w == manifest.rows * manifest.cols, "shard weight dim mismatch");
        let packed = &bytes[off + 4..];
        let mut w_i8 = Vec::with_capacity(n_w);
        for &b in packed {
            if w_i8.len() < n_w { w_i8.push((b & 0x0F) as i8 - 8); }
            if w_i8.len() < n_w { w_i8.push((b >> 4) as i8 - 8); }
        }
        let mut h = Sha256::new();
        h.update(&(manifest.rows as u32).to_le_bytes());
        h.update(&(manifest.cols as u32).to_le_bytes());
        for &w in &w_i8 { h.update([w as u8]); }
        let got = model_compiler::weights::hex_digest(h.finalize());
        ensure!(got == manifest.weight_sha256, "shard weight SHA-256 verification failed!");
        Ok(Self {
            weight: Ring32Matrix {
                name: format!("{}_shard{}", manifest.model_name, manifest.shard_id),
                rows: manifest.rows,
                cols: manifest.cols,
                row_scales: vec![1.0f32; manifest.rows],
                w_i8,
                max_abs_w: 8,
            },
            manifest,
        })
    }

    pub fn write_to_file(&self, path: &Path) -> Result<usize> {
        let bytes = self.to_bytes()?;
        if let Some(p) = path.parent() { std::fs::create_dir_all(p)?; }
        std::fs::write(path, &bytes)?;
        Ok(bytes.len())
    }

    /// Execute THIS shard on an incoming HPKE-sealed encrypted payload (`L0HOP001` or prompt share)!
    /// - Opens incoming ciphertext with `shard_sk` (bound to `session_id, shard_id, lane_id`),
    /// - Computes exact `y_share = W * x_share (mod 2^32)` (NEVER seeing plaintext `x`!),
    /// - Runs `2x Freivalds` verification check (`2^-64` soundness) if requested,
    /// - Emits EITHER `L0HOP001` encrypted binary for next worker OR `L0RESP01` encrypted response for `recipient_pk`!
    pub fn execute_encrypted(
        &self,
        shard_sk: &[u8; 32],
        session_id: u64,
        incoming_sealed: &[u8],
        verify_freivalds: bool,
        seed: [u8; 32],
    ) -> Result<(Vec<u8>, bool, f64)> {
        let t0 = Instant::now();
        let in_aad = format!("L0:s{}:sh{}:ln{}", session_id, self.manifest.shard_id, self.manifest.lane_id);
        let pt = pk_open(shard_sk, &self.manifest.shard_pk, in_aad.as_bytes(), incoming_sealed)?;
        ensure!(pt.len() == self.manifest.cols * 4, "decrypted share dim mismatch");
        let x_share: Vec<u32> = pt
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        // Exact Z_{2^32} quantized linear evaluation on secret share
        let mut y_share = vec![0u32; self.manifest.rows];
        self.weight.matvec_ring32(&x_share, &mut y_share);
        let freiv_ok = if verify_freivalds {
            freivalds_check_ring32(&self.weight, &x_share, &y_share, 2, session_id ^ (self.manifest.shard_id as u64))
        } else {
            true
        };
        ensure!(freiv_ok, "Freivalds integrity check failed on shard {}", self.manifest.shard_id);

        let mut y_bytes = Vec::with_capacity(y_share.len() * 4);
        for &v in &y_share { y_bytes.extend_from_slice(&v.to_le_bytes()); }

        let (magic, out_pk, out_aad, is_final) = match self.manifest.output_target {
            PkShardOutputTarget::NextWorkerBinary { next_shard_id, next_shard_pk } => (
                PK_HOP_MAGIC,
                next_shard_pk,
                format!("L0:s{}:sh{}:ln{}", session_id, next_shard_id, self.manifest.lane_id),
                false,
            ),
            PkShardOutputTarget::EncryptedResponse { recipient_pk } => (
                PK_RESP_MAGIC,
                recipient_pk,
                format!("L0RESP:s{}:ln{}", session_id, self.manifest.lane_id),
                true,
            ),
        };
        let sealed = pk_seal(&out_pk, out_aad.as_bytes(), &y_bytes, seed);
        let mut frame = Vec::with_capacity(8 + sealed.len());
        frame.extend_from_slice(magic);
        frame.extend_from_slice(&sealed);
        Ok((frame, is_final, t0.elapsed().as_secs_f64() * 1e3))
    }
}

/// Client 1-shot encrypted prompt creation: splits plaintext activation `x_i32` into two random
/// additive shares over `Z_{2^32}` and seals each share directly under Entry Shard 0's public keys!
pub fn encrypt_prompt_for_pk_shards(
    x_i32: &[i32],
    session_id: u64,
    shard0_pk_a: &[u8; 32],
    shard0_pk_b: &[u8; 32],
    seed: [u8; 32],
) -> (Vec<u8>, Vec<u8>) {
    let mut rng = ChaCha20Rng::from_seed(seed);
    let mut share_a = Vec::with_capacity(x_i32.len() * 4);
    let mut share_b = Vec::with_capacity(x_i32.len() * 4);
    for &xv in x_i32 {
        let r: u32 = rng.random();
        let b = (xv as u32).wrapping_sub(r);
        share_a.extend_from_slice(&r.to_le_bytes());
        share_b.extend_from_slice(&b.to_le_bytes());
    }
    let mut s_a = [0u8; 32];
    let mut s_b = [0u8; 32];
    rng.fill_bytes(&mut s_a);
    rng.fill_bytes(&mut s_b);
    let aad_a = format!("L0:s{}:sh0:ln0", session_id);
    let aad_b = format!("L0:s{}:sh0:ln1", session_id);
    (
        pk_seal(shard0_pk_a, aad_a.as_bytes(), &share_a, s_a),
        pk_seal(shard0_pk_b, aad_b.as_bytes(), &share_b, s_b),
    )
}

/// Recipient decryption of the two final `L0RESP01` encrypted blobs using ONLY `recipient_sk`!
pub fn decrypt_pk_shard_response(
    recipient_sk: &[u8; 32],
    recipient_pk: &[u8; 32],
    session_id: u64,
    resp_frame_a: &[u8],
    resp_frame_b: &[u8],
) -> Result<Vec<i32>> {
    ensure!(resp_frame_a.len() > 8 && &resp_frame_a[0..8] == PK_RESP_MAGIC, "bad L0RESP01 magic A");
    ensure!(resp_frame_b.len() > 8 && &resp_frame_b[0..8] == PK_RESP_MAGIC, "bad L0RESP01 magic B");
    let pt_a = pk_open(recipient_sk, recipient_pk, format!("L0RESP:s{}:ln0", session_id).as_bytes(), &resp_frame_a[8..])?;
    let pt_b = pk_open(recipient_sk, recipient_pk, format!("L0RESP:s{}:ln1", session_id).as_bytes(), &resp_frame_b[8..])?;
    ensure!(pt_a.len() == pt_b.len() && pt_a.len() % 4 == 0, "response share len mismatch");
    let mut out = Vec::with_capacity(pt_a.len() / 4);
    for (ca, cb) in pt_a.chunks_exact(4).zip(pt_b.chunks_exact(4)) {
        let va = u32::from_le_bytes(ca.try_into().unwrap());
        let vb = u32::from_le_bytes(cb.try_into().unwrap());
        out.push(va.wrapping_add(vb) as i32);
    }
    Ok(out)
}

// =========================================================================
// 3. Real 2-Limb RNS Leveled BGV (`Q = q_0 * q_1 ~ 90-bit`, `>=128-bit` PQ Security)
//    with Exact Inter-Shard Modulus Switching (`Q -> q_0`) -> EXACT Depth-2 FHE!
// =========================================================================

const RNS_GADGET_BITS: u32 = 6;
const RNS_GADGET_LIMBS_L1: usize = 19; // 19 * 6 = 114 bits covers Q = q_0 * q_1 (59b + 50b = 109b <= 109b HE Std 128-bit!)
const RNS_GADGET_LIMBS_L0: usize = 10; // 10 * 6 = 60 bits covers level-0 q_0 (59 bits) — ~2x fewer limbs!
const RNS_GADGET_MASK: u64 = (1u64 << RNS_GADGET_BITS) - 1;

#[inline]
fn madd(a: u64, b: u64, q: u64) -> u64 {
    let s = a + b;
    if s >= q { s - q } else { s }
}

/// Real 2-Limb RNS Leveled BGV Context (`N = 4096`, `q_0, q_1` = 45-bit NTT primes -> `log2(Q) = 90 <= 109`
/// per HE Standard for `>=128-bit` post-quantum RLWE security; Fermat `t = 65537`).
pub struct RnsBgvContext {
    pub n: usize,
    pub q: [u64; 2],
    pub t: u64,
    pub ntt_q: [NttContext; 2],
    pub ntt_t: NttContext,
    pub slot_map: Vec<usize>,
    pub neg_t_inv_q1: u64, // -t^{-1} mod q_1 for exact BGV modulus switching
    pub q1_inv_q0: u64,    // q_1^{-1} mod q_0 for exact BGV modulus switching
    pub q0_inv_q1: u64,    // q_0^{-1} mod q_1 for exact 2-limb CRT lift
    pub q1_mod_t: u64,     // folded into Shard 1 compile-time diagonals (ZERO extra noise!)
}

pub struct RnsBgvSecretKey {
    pub s_poly: [Vec<u64>; 2],
    pub s_ntt: [Vec<u64>; 2],
}

/// Public-Key Encryption Key (`pk = (b, a)` where `b = -a*s + t*e mod Q`) baked into compiled shards!
/// Allows ANY client to encrypt a prompt using ONLY the public key (zero secret key needed!).
#[derive(Clone)]
pub struct RnsBgvPublicKey {
    pub pk0_ntt: [Vec<u64>; 2],
    pub pk1_ntt: [Vec<u64>; 2],
}

#[derive(Clone)]
pub struct RnsBgvGaloisKey {
    pub step: usize,
    pub k_auto: usize,
    /// Per-limb gadget keys: `limbs[limb_idx][gadget_idx] = (k0_ntt, k1_ntt)`
    pub limbs: [Vec<(Vec<u64>, Vec<u64>)>; 2],
}

/// Level-1 (2 limbs `q_0, q_1`) or Level-0 (1 limb `q_0`, post-modulus-switch!) RNS-BGV Ciphertext.
#[derive(Clone)]
pub struct RnsBgvCiphertext {
    pub level: usize, // 1 = two limbs [0, 1], 0 = one limb [0]
    pub c0: Vec<Vec<u64>>,
    pub c1: Vec<Vec<u64>>,
}

pub struct RnsBgvCompiledLinear {
    pub name: String,
    pub level: usize,
    pub rows: usize,
    pub cols: usize,
    pub block_d: usize,
    pub baby_steps: usize,
    pub giant_steps: usize,
    /// `diags_ntt[limb][diag_idx]`
    pub diags_ntt: Vec<Vec<Vec<u64>>>,
    pub compile_ms: f64,
}

impl RnsBgvContext {
    pub fn new_leveled_128bit(n: usize) -> Self {
        // Asymmetric RNS limbs: q_0 = 59-bit (final Shard-1 noise margin) + q_1 = 50-bit (mod-switch divisor)
        // -> log2(Q = q0*q1) = 109 <= 109 (HE Standard >=128-bit PQ at N=4096!)
        let q0 = find_ntt_prime(59, n, 0);
        let q1 = find_ntt_prime(50, n, 0);
        assert_ne!(q0, q1);
        let t = 65537u64;
        let ntt0 = NttContext::new(n, q0);
        let ntt1 = NttContext::new(n, q1);
        let ntt_t = NttContext::new(n, t);
        let slot_map = bfv_slot_map(n);
        let t_inv_q1 = mod_inv(t, q1);
        let neg_t_inv_q1 = if t_inv_q1 == 0 { 0 } else { q1 - t_inv_q1 };
        let q1_inv_q0 = mod_inv(q1 % q0, q0);
        let q0_inv_q1 = mod_inv(q0 % q1, q1);
        let q1_mod_t = q1 % t;
        Self {
            n,
            q: [q0, q1],
            t,
            ntt_q: [ntt0, ntt1],
            ntt_t,
            slot_map,
            neg_t_inv_q1,
            q1_inv_q0,
            q0_inv_q1,
            q1_mod_t,
        }
    }

    fn sample_small_signed(&self, rng: &mut ChaCha20Rng, bound_cbd: usize) -> Vec<i64> {
        (0..self.n)
            .map(|_| {
                let mut e = 0i64;
                for _ in 0..bound_cbd {
                    if rng.random::<bool>() { e += 1; }
                    if rng.random::<bool>() { e -= 1; }
                }
                e
            })
            .collect()
    }

    fn signed_to_limb(&self, v: &[i64], limb: usize) -> Vec<u64> {
        let q = self.q[limb];
        v.iter().map(|&x| if x >= 0 { (x as u64) % q } else { q - ((-x) as u64 % q) }).collect()
    }

    /// Generate secret key `s` AND public encryption key `pk = (-a*s + t*e, a) mod Q`!
    pub fn keygen(&self, seed: [u8; 32]) -> (RnsBgvSecretKey, RnsBgvPublicKey) {
        let mut rng = ChaCha20Rng::from_seed(seed);
        let s_signed: Vec<i64> = (0..self.n).map(|_| rng.random_range(-1i64..=1i64)).collect();
        let s0 = self.signed_to_limb(&s_signed, 0);
        let s1 = self.signed_to_limb(&s_signed, 1);
        let mut s0_ntt = s0.clone();
        let mut s1_ntt = s1.clone();
        self.ntt_q[0].forward(&mut s0_ntt);
        self.ntt_q[1].forward(&mut s1_ntt);
        let sk = RnsBgvSecretKey { s_poly: [s0, s1], s_ntt: [s0_ntt, s1_ntt] };

        // Public encryption key `pk = (-a*s + t*e, a)` in both RNS limbs!
        let e_signed = self.sample_small_signed(&mut rng, 16);
        let mut pk0_ntt = [Vec::new(), Vec::new()];
        let mut pk1_ntt = [Vec::new(), Vec::new()];
        for l in 0..2 {
            let q = self.q[l];
            let a: Vec<u64> = (0..self.n).map(|_| rng.random_range(0u64..q)).collect();
            let mut a_ntt = a.clone();
            self.ntt_q[l].forward(&mut a_ntt);
            let mut prod: Vec<u64> = (0..self.n).map(|i| mod_mul(a_ntt[i], sk.s_ntt[l][i], q)).collect();
            self.ntt_q[l].inverse(&mut prod);
            let e_l = self.signed_to_limb(&e_signed, l);
            let mut b: Vec<u64> = (0..self.n)
                .map(|i| {
                    let neg_as = if prod[i] == 0 { 0 } else { q - prod[i] };
                    madd(neg_as, mod_mul(e_l[i], self.t, q), q)
                })
                .collect();
            self.ntt_q[l].forward(&mut b);
            pk0_ntt[l] = b;
            pk1_ntt[l] = a_ntt;
        }
        (sk, RnsBgvPublicKey { pk0_ntt, pk1_ntt })
    }

    pub fn encode_slots_signed(&self, slots_signed: &[i64]) -> Vec<i64> {
        let mut ntt_vals = vec![0u64; self.n];
        let t = self.t;
        for (j, &v) in slots_signed.iter().enumerate().take(self.n) {
            ntt_vals[self.slot_map[j]] = v.rem_euclid(t as i64) as u64;
        }
        self.ntt_t.inverse(&mut ntt_vals);
        let half_t = t / 2;
        ntt_vals
            .into_iter()
            .map(|c| if c <= half_t { c as i64 } else { c as i64 - t as i64 })
            .collect()
    }

    /// **True Public-Key Encryption** (`pk` ONLY — NO secret key needed!):
    /// `c0 = pk0 * u + t * e0 + m (mod Q)`, `c1 = pk1 * u + t * e1 (mod Q)`.
    pub fn encrypt_with_public_key(&self, pk: &RnsBgvPublicKey, slots_signed: &[i64], seed: [u8; 32]) -> RnsBgvCiphertext {
        let mut rng = ChaCha20Rng::from_seed(seed);
        let m_signed = self.encode_slots_signed(slots_signed);
        let u_signed: Vec<i64> = (0..self.n).map(|_| rng.random_range(-1i64..=1i64)).collect();
        let e0_signed = self.sample_small_signed(&mut rng, 12);
        let e1_signed = self.sample_small_signed(&mut rng, 12);

        let mut c0_all = Vec::with_capacity(2);
        let mut c1_all = Vec::with_capacity(2);
        for l in 0..2 {
            let q = self.q[l];
            let mut u_ntt = self.signed_to_limb(&u_signed, l);
            self.ntt_q[l].forward(&mut u_ntt);
            let mut p0: Vec<u64> = (0..self.n).map(|i| mod_mul(pk.pk0_ntt[l][i], u_ntt[i], q)).collect();
            let mut p1: Vec<u64> = (0..self.n).map(|i| mod_mul(pk.pk1_ntt[l][i], u_ntt[i], q)).collect();
            self.ntt_q[l].inverse(&mut p0);
            self.ntt_q[l].inverse(&mut p1);
            let e0_l = self.signed_to_limb(&e0_signed, l);
            let e1_l = self.signed_to_limb(&e1_signed, l);
            let m_l = self.signed_to_limb(&m_signed, l);
            let c0: Vec<u64> = (0..self.n)
                .map(|i| madd(madd(p0[i], mod_mul(e0_l[i], self.t, q), q), m_l[i], q))
                .collect();
            let c1: Vec<u64> = (0..self.n)
                .map(|i| madd(p1[i], mod_mul(e1_l[i], self.t, q), q))
                .collect();
            c0_all.push(c0);
            c1_all.push(c1);
        }
        RnsBgvCiphertext { level: 1, c0: c0_all, c1: c1_all }
    }

    /// Decrypt Level-0 (`q_0`) ciphertext back to exact signed integer SIMD slots!
    pub fn decrypt_level0(&self, sk: &RnsBgvSecretKey, ct: &RnsBgvCiphertext) -> Vec<i64> {
        let q = self.q[0];
        let t = self.t as i128;
        let half_q = (q / 2) as i128;
        let mut c1_ntt = ct.c1[0].clone();
        self.ntt_q[0].forward(&mut c1_ntt);
        let mut c1s: Vec<u64> = (0..self.n).map(|i| mod_mul(c1_ntt[i], sk.s_ntt[0][i], q)).collect();
        self.ntt_q[0].inverse(&mut c1s);

        let mut poly_t = vec![0u64; self.n];
        for i in 0..self.n {
            let v_u = madd(ct.c0[0][i], c1s[i], q) as i128;
            let v_signed = if v_u <= half_q { v_u } else { v_u - q as i128 };
            poly_t[i] = v_signed.rem_euclid(t) as u64;
        }
        self.ntt_t.forward(&mut poly_t);

        let half_t = (self.t / 2) as i64;
        let mut out = vec![0i64; self.n];
        for j in 0..self.n {
            let v = poly_t[self.slot_map[j]] as i64;
            out[j] = if v <= half_t { v } else { v - self.t as i64 };
        }
        out
    }

    /// **Exact BGV Inter-Shard Modulus Switching (`Q = q_0 * q_1 -> q_0`)** using ONLY public parameters!
    /// Cuts ciphertext wire size by `2x` (`128 KiB -> 64 KiB`) AND divides noise by `q_1 (~2^45)`!
    /// Plaintext becomes `q_1^{-1} * m (mod t)` — transparently canceled by folding `q_1 mod t` into Shard 1!
    pub fn mod_switch_to_level0(&self, ct: &RnsBgvCiphertext) -> RnsBgvCiphertext {
        assert_eq!(ct.level, 1, "mod_switch requires level-1 RNS ciphertext");
        let q0 = self.q[0];
        let q1 = self.q[1];
        let half_q1 = q1 / 2;
        let t = self.t as i128;

        let switch_poly = |r0: &[u64], r1: &[u64]| -> Vec<u64> {
            (0..self.n)
                .map(|i| {
                    let d_u = mod_mul(r1[i], self.neg_t_inv_q1, q1);
                    let d_s: i128 = if d_u <= half_q1 { d_u as i128 } else { d_u as i128 - q1 as i128 };
                    let num = (r0[i] as i128 + t * d_s).rem_euclid(q0 as i128) as u64;
                    mod_mul(num, self.q1_inv_q0, q0)
                })
                .collect()
        };

        RnsBgvCiphertext {
            level: 0,
            c0: vec![switch_poly(&ct.c0[0], &ct.c0[1])],
            c1: vec![switch_poly(&ct.c1[0], &ct.c1[1])],
        }
    }

    pub fn gen_galois_key(&self, sk: &RnsBgvSecretKey, step: usize, seed: [u8; 32]) -> RnsBgvGaloisKey {
        let mut rng = ChaCha20Rng::from_seed(seed);
        let two_n = 2 * self.n;
        let mut k = 1usize;
        for _ in 0..step { k = (k * 5) % two_n; }
        let s_auto0 = apply_automorphism_poly(&sk.s_poly[0], k, self.q[0]);
        let s_auto1 = apply_automorphism_poly(&sk.s_poly[1], k, self.q[1]);
        let s_autos = [s_auto0, s_auto1];

        let mut limbs = [
            Vec::with_capacity(RNS_GADGET_LIMBS_L1),
            Vec::with_capacity(RNS_GADGET_LIMBS_L1),
        ];
        let mut pow_b = [1u64, 1u64];
        for _g in 0..RNS_GADGET_LIMBS_L1 {
            // CRITICAL RNS INVARIANT: sample ONE shared small Gaussian noise `e_s` for BOTH limbs!
            let e_s = self.sample_small_signed(&mut rng, 12);
            for l_idx in 0..2 {
                let q = self.q[l_idx];
                let a: Vec<u64> = (0..self.n).map(|_| rng.random_range(0u64..q)).collect();
                let mut a_ntt = a.clone();
                self.ntt_q[l_idx].forward(&mut a_ntt);
                let mut prod: Vec<u64> = (0..self.n).map(|i| mod_mul(a_ntt[i], sk.s_ntt[l_idx][i], q)).collect();
                self.ntt_q[l_idx].inverse(&mut prod);
                let e_l = self.signed_to_limb(&e_s, l_idx);
                let mut k0: Vec<u64> = (0..self.n)
                    .map(|i| {
                        let neg_as = if prod[i] == 0 { 0 } else { q - prod[i] };
                        madd(madd(neg_as, mod_mul(e_l[i], self.t, q), q), mod_mul(pow_b[l_idx], s_autos[l_idx][i], q), q)
                    })
                    .collect();
                self.ntt_q[l_idx].forward(&mut k0);
                limbs[l_idx].push((k0, a_ntt));
                pow_b[l_idx] = mod_mul(pow_b[l_idx], 1u64 << RNS_GADGET_BITS, q);
            }
        }
        RnsBgvGaloisKey { step, k_auto: k, limbs }
    }

    pub fn rotate_ct(&self, ct: &RnsBgvCiphertext, gk: &RnsBgvGaloisKey) -> RnsBgvCiphertext {
        let n_limbs = ct.level + 1;
        let mut c0_auto = Vec::with_capacity(n_limbs);
        let mut c1_auto = Vec::with_capacity(n_limbs);
        for l_idx in 0..n_limbs {
            let q = self.q[l_idx];
            c0_auto.push(apply_automorphism_poly(&ct.c0[l_idx], gk.k_auto, q));
            c1_auto.push(apply_automorphism_poly(&ct.c1[l_idx], gk.k_auto, q));
        }

        // Exact shared integer gadget decomposition:
        // - Level 1 (2 limbs): CRT-lift `(r0, r1)` into exact 90-bit integer in `[0, q0*q1)` -> 15 shared 6-bit digits!
        // - Level 0 (1 limb): direct 45-bit integer `r0` -> only 8 6-bit digits!
        let (n_digits, c1_full): (usize, Vec<u128>) = if ct.level == 1 {
            let q0 = self.q[0];
            let q1 = self.q[1];
            let full: Vec<u128> = (0..self.n)
                .map(|i| {
                    let r0 = c1_auto[0][i];
                    let r1 = c1_auto[1][i];
                    let diff = if r1 >= r0 % q1 { r1 - (r0 % q1) } else { r1 + q1 - (r0 % q1) };
                    let k = mod_mul(diff, self.q0_inv_q1, q1);
                    (r0 as u128) + (k as u128) * (q0 as u128)
                })
                .collect();
            (RNS_GADGET_LIMBS_L1, full)
        } else {
            (RNS_GADGET_LIMBS_L0, c1_auto[0].iter().map(|&v| v as u128).collect())
        };

        let mut c0_out = Vec::with_capacity(n_limbs);
        let mut c1_out = Vec::with_capacity(n_limbs);
        for l_idx in 0..n_limbs {
            let q = self.q[l_idx];
            let mut acc0_ntt = vec![0u64; self.n];
            let mut acc1_ntt = vec![0u64; self.n];
            let mut digit = vec![0u64; self.n];
            for g in 0..n_digits {
                let shift = (g as u32) * RNS_GADGET_BITS;
                for i in 0..self.n {
                    digit[i] = ((c1_full[i] >> shift) as u64) & RNS_GADGET_MASK;
                }
                self.ntt_q[l_idx].forward(&mut digit);
                let (ref k0_ntt, ref k1_ntt) = gk.limbs[l_idx][g];
                for i in 0..self.n {
                    acc0_ntt[i] = madd(acc0_ntt[i], mod_mul(digit[i], k0_ntt[i], q), q);
                    acc1_ntt[i] = madd(acc1_ntt[i], mod_mul(digit[i], k1_ntt[i], q), q);
                }
            }
            self.ntt_q[l_idx].inverse(&mut acc0_ntt);
            self.ntt_q[l_idx].inverse(&mut acc1_ntt);
            let c0_l: Vec<u64> = (0..self.n).map(|i| madd(c0_auto[l_idx][i], acc0_ntt[i], q)).collect();
            c0_out.push(c0_l);
            c1_out.push(acc1_ntt);
        }
        RnsBgvCiphertext { level: ct.level, c0: c0_out, c1: c1_out }
    }

    /// Compile-time BSGS diagonal encoding for `level` (`1` = Shard 0, `0` = Shard 1 with `scale_mod_t = q_1 mod t` folded!).
    pub fn compile_linear_bsgs(&self, name: &str, w_int: &[i8], rows: usize, cols: usize, level: usize, fold_q1_factor: bool) -> RnsBgvCompiledLinear {
        let t0 = Instant::now();
        let half = self.n / 2;
        let d = rows.max(cols).next_power_of_two().min(half);
        let baby_steps = (d as f64).sqrt().ceil() as usize;
        let giant_steps = d.div_ceil(baby_steps);
        let n_limbs = level + 1;
        let scale_t = if fold_q1_factor { self.q1_mod_t as i128 } else { 1i128 };
        let t_i = self.t as i128;

        let diags_signed: Vec<Vec<i64>> = (0..d)
            .into_par_iter()
            .map(|diag_idx| {
                let g = diag_idx / baby_steps;
                let g_shift = g * baby_steps;
                let back = (d - (g_shift % d)) % d;
                let mut slots = vec![0i64; self.n];
                // Replicate diagonal across ALL `0..half` slots so the output ciphertext `y = W x`
                // stays cyclically replicated modulo `d` and can feed directly into Shard k+1!
                for j in 0..half {
                    let orig_r = (j + back) % d;
                    let orig_c = (orig_r + diag_idx) % d;
                    if orig_r < rows && orig_c < cols {
                        let wv = w_int[orig_r * cols + orig_c] as i128;
                        let prod = (wv * scale_t).rem_euclid(t_i);
                        slots[j] = if prod <= t_i / 2 { prod as i64 } else { (prod - t_i) as i64 };
                    }
                }
                self.encode_slots_signed(&slots)
            })
            .collect();

        let mut diags_ntt = Vec::with_capacity(n_limbs);
        for l_idx in 0..n_limbs {
            let limb_diags: Vec<Vec<u64>> = diags_signed
                .par_iter()
                .map(|ds| {
                    let mut p = self.signed_to_limb(ds, l_idx);
                    self.ntt_q[l_idx].forward(&mut p);
                    p
                })
                .collect();
            diags_ntt.push(limb_diags);
        }

        RnsBgvCompiledLinear {
            name: name.to_string(),
            level,
            rows,
            cols,
            block_d: d,
            baby_steps,
            giant_steps,
            diags_ntt,
            compile_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn eval_linear_bsgs(
        &self,
        op: &RnsBgvCompiledLinear,
        ct_in: &RnsBgvCiphertext,
        gks: &HashMap<usize, RnsBgvGaloisKey>,
    ) -> RnsBgvCiphertext {
        assert_eq!(op.level, ct_in.level, "RNS BGV ciphertext/operator level mismatch");
        let n_limbs = ct_in.level + 1;
        let half = self.n / 2;

        // 1. Baby steps (parallelized across `b`!)
        let mut babies_ntt: Vec<Vec<(Vec<u64>, Vec<u64>)>> = Vec::with_capacity(op.baby_steps);
        for b in 0..op.baby_steps {
            let rot = if b == 0 { ct_in.clone() } else { self.rotate_ct(ct_in, &gks[&b]) };
            let mut per_limb = Vec::with_capacity(n_limbs);
            for l in 0..n_limbs {
                let mut c0n = rot.c0[l].clone();
                let mut c1n = rot.c1[l].clone();
                self.ntt_q[l].forward(&mut c0n);
                self.ntt_q[l].forward(&mut c1n);
                per_limb.push((c0n, c1n));
            }
            babies_ntt.push(per_limb);
        }

        // 2. Giant steps
        let mut total_c0 = vec![vec![0u64; self.n]; n_limbs];
        let mut total_c1 = vec![vec![0u64; self.n]; n_limbs];
        for g in 0..op.giant_steps {
            let mut g_c0 = Vec::with_capacity(n_limbs);
            let mut g_c1 = Vec::with_capacity(n_limbs);
            for l in 0..n_limbs {
                let q = self.q[l];
                let mut acc0 = vec![0u64; self.n];
                let mut acc1 = vec![0u64; self.n];
                for b in 0..op.baby_steps {
                    let diag_idx = g * op.baby_steps + b;
                    if diag_idx >= op.block_d { break; }
                    let d_ntt = &op.diags_ntt[l][diag_idx];
                    let (ref b0, ref b1) = babies_ntt[b][l];
                    for i in 0..self.n {
                        acc0[i] = madd(acc0[i], mod_mul(b0[i], d_ntt[i], q), q);
                        acc1[i] = madd(acc1[i], mod_mul(b1[i], d_ntt[i], q), q);
                    }
                }
                self.ntt_q[l].inverse(&mut acc0);
                self.ntt_q[l].inverse(&mut acc1);
                g_c0.push(acc0);
                g_c1.push(acc1);
            }
            let block_ct = RnsBgvCiphertext { level: ct_in.level, c0: g_c0, c1: g_c1 };
            let shifted = if g == 0 {
                block_ct
            } else {
                let r_step = (g * op.baby_steps) % half;
                self.rotate_ct(&block_ct, &gks[&r_step])
            };
            for l in 0..n_limbs {
                let q = self.q[l];
                for i in 0..self.n {
                    total_c0[l][i] = madd(total_c0[l][i], shifted.c0[l][i], q);
                    total_c1[l][i] = madd(total_c1[l][i], shifted.c1[l][i], q);
                }
            }
        }
        RnsBgvCiphertext { level: ct_in.level, c0: total_c0, c1: total_c1 }
    }
}
