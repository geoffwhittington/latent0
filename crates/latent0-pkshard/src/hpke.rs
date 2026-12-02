//! Exact RFC 9180 HPKE Base Mode Implementation
//! - KEM: `DHKEM(X25519, HKDF-SHA256)` (`kem_id = 0x0020`)
//! - KDF: `HKDF-SHA256` (`kdf_id = 0x0001`)
//! - AEAD: `ChaCha20Poly1305` (`aead_id = 0x0003`)
//!
//! Backed exclusively by audited cryptographic crates already in `Cargo.lock`:
//! - `curve25519-dalek` (RFC 7748 constant-time X25519 Montgomery ladder)
//! - `hmac` + `sha2` (RFC 2104 HMAC-SHA256 / RFC 5869 HKDF-SHA256)
//! - `chacha20poly1305` (RFC 8439 ChaCha20-Poly1305 AEAD)
//! - `zeroize` (automatic zeroization of secret scalars, shared secrets, and key schedules)

use anyhow::{Result, bail, ensure};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use curve25519_dalek::MontgomeryPoint;
use curve25519_dalek::constants::X25519_BASEPOINT;
use hmac::{Hmac, Mac};
use rand::RngCore;
use sha2::Sha256;
use zeroize::{Zeroize, ZeroizeOnDrop};

type HmacSha256 = Hmac<Sha256>;

pub const KEM_ID_X25519_HKDF_SHA256: u16 = 0x0020;
pub const KDF_ID_HKDF_SHA256: u16 = 0x0001;
pub const AEAD_ID_CHACHA20_POLY1305: u16 = 0x0003;
pub const MODE_BASE: u8 = 0x00;

pub const N_SECRET: usize = 32;
pub const N_ENC: usize = 32;
pub const N_PK: usize = 32;
pub const N_SK: usize = 32;
pub const N_K: usize = 32;
pub const N_N: usize = 12;

/// X25519 keypair for RFC 9180 HPKE. Secret bytes are zeroized on drop.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct HpkeKeypair {
    pub sk: [u8; 32],
    #[zeroize(skip)]
    pub pk: [u8; 32],
}

impl HpkeKeypair {
    /// Generate a fresh random X25519 keypair via OS/CSPRNG (`DeriveKeyPair` per RFC 9180 §7.1.3).
    pub fn generate<R: RngCore>(rng: &mut R) -> Self {
        let mut ikm = [0u8; 32];
        rng.fill_bytes(&mut ikm);
        let kp = Self::derive_key_pair(&ikm);
        ikm.zeroize();
        kp
    }

    /// RFC 9180 §7.1.3 `DeriveKeyPair(ikm)` for `DHKEM(X25519, HKDF-SHA256)`.
    pub fn derive_key_pair(ikm: &[u8]) -> Self {
        let suite_id = kem_suite_id();
        let dkp_prk = labeled_extract(&suite_id, b"", b"dkp_prk", ikm);
        let sk_vec = labeled_expand(&suite_id, &dkp_prk, b"sk", b"", N_SK);
        let mut sk = [0u8; 32];
        sk.copy_from_slice(&sk_vec);
        let pk = x25519_public_from_secret(&sk);
        Self { sk, pk }
    }

    /// Construct directly from a raw 32-byte X25519 private scalar.
    pub fn from_secret(sk: [u8; 32]) -> Self {
        let pk = x25519_public_from_secret(&sk);
        Self { sk, pk }
    }
}

/// RFC 7748 X25519 scalar multiplication via `curve25519-dalek::MontgomeryPoint::mul_clamped`.
#[inline]
pub fn x25519_dh(sk: &[u8; 32], pk: &[u8; 32]) -> Result<[u8; 32]> {
    let pt = MontgomeryPoint(*pk);
    let out = pt.mul_clamped(*sk).to_bytes();
    // Reject low-order points (all-zero shared secret per RFC 7748 §6.1 / RFC 9180 §7.1).
    let mut acc = 0u8;
    for &b in &out {
        acc |= b;
    }
    ensure!(acc != 0, "X25519 shared secret is all-zero (invalid/low-order peer public key)");
    Ok(out)
}

#[inline]
pub fn x25519_public_from_secret(sk: &[u8; 32]) -> [u8; 32] {
    X25519_BASEPOINT.mul_clamped(*sk).to_bytes()
}

fn kem_suite_id() -> [u8; 5] {
    let mut s = [0u8; 5];
    s[0..3].copy_from_slice(b"KEM");
    s[3..5].copy_from_slice(&KEM_ID_X25519_HKDF_SHA256.to_be_bytes());
    s
}

fn hpke_suite_id() -> [u8; 10] {
    let mut s = [0u8; 10];
    s[0..4].copy_from_slice(b"HPKE");
    s[4..6].copy_from_slice(&KEM_ID_X25519_HKDF_SHA256.to_be_bytes());
    s[6..8].copy_from_slice(&KDF_ID_HKDF_SHA256.to_be_bytes());
    s[8..10].copy_from_slice(&AEAD_ID_CHACHA20_POLY1305.to_be_bytes());
    s
}

/// RFC 5869 `HKDF-Extract(salt, ikm)` with SHA-256.
pub fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    let zero_salt = [0u8; 32];
    let key = if salt.is_empty() { &zero_salt[..] } else { salt };
    let mut mac = <HmacSha256 as Mac>::new_from_slice(key).expect("HMAC accepts any key size");
    mac.update(ikm);
    mac.finalize().into_bytes().into()
}

/// RFC 5869 `HKDF-Expand(prk, info, L)` with SHA-256.
pub fn hkdf_expand(prk: &[u8; 32], info: &[u8], len: usize) -> Vec<u8> {
    assert!(len <= 255 * 32, "HKDF-Expand length exceeds RFC 5869 limit");
    let mut out = Vec::with_capacity(len);
    let mut prev: Vec<u8> = Vec::new();
    let mut counter: u8 = 1;
    while out.len() < len {
        let mut mac = <HmacSha256 as Mac>::new_from_slice(prk).expect("HMAC accepts 32-byte key");
        mac.update(&prev);
        mac.update(info);
        mac.update(&[counter]);
        let block = mac.finalize().into_bytes();
        let take = (len - out.len()).min(32);
        out.extend_from_slice(&block[..take]);
        prev = block.to_vec();
        counter = counter.wrapping_add(1);
    }
    out
}

/// RFC 9180 §4 `LabeledExtract(salt, label, ikm)`.
fn labeled_extract(suite_id: &[u8], salt: &[u8], label: &[u8], ikm: &[u8]) -> [u8; 32] {
    let mut labeled_ikm = Vec::with_capacity(7 + suite_id.len() + label.len() + ikm.len());
    labeled_ikm.extend_from_slice(b"HPKE-v1");
    labeled_ikm.extend_from_slice(suite_id);
    labeled_ikm.extend_from_slice(label);
    labeled_ikm.extend_from_slice(ikm);
    let prk = hkdf_extract(salt, &labeled_ikm);
    labeled_ikm.zeroize();
    prk
}

/// RFC 9180 §4 `LabeledExpand(prk, label, info, L)`.
fn labeled_expand(suite_id: &[u8], prk: &[u8; 32], label: &[u8], info: &[u8], len: usize) -> Vec<u8> {
    let mut labeled_info = Vec::with_capacity(2 + 7 + suite_id.len() + label.len() + info.len());
    labeled_info.extend_from_slice(&(len as u16).to_be_bytes());
    labeled_info.extend_from_slice(b"HPKE-v1");
    labeled_info.extend_from_slice(suite_id);
    labeled_info.extend_from_slice(label);
    labeled_info.extend_from_slice(info);
    hkdf_expand(prk, &labeled_info, len)
}

/// RFC 9180 §4.1 `ExtractAndExpand(dh, kem_context)`.
fn extract_and_expand(dh: &[u8; 32], kem_context: &[u8]) -> [u8; 32] {
    let suite_id = kem_suite_id();
    let eae_prk = labeled_extract(&suite_id, b"", b"eae_prk", dh);
    let ss_vec = labeled_expand(&suite_id, &eae_prk, b"shared_secret", kem_context, N_SECRET);
    let mut ss = [0u8; 32];
    ss.copy_from_slice(&ss_vec);
    ss
}

/// RFC 9180 §4.1 deterministic `Encap` given ephemeral IKM `ikm_e` (for test vectors & auditing).
pub fn encap_deterministic(pk_r: &[u8; 32], ikm_e: &[u8]) -> Result<([u8; 32], [u8; 32])> {
    let eph = HpkeKeypair::derive_key_pair(ikm_e);
    let mut dh = x25519_dh(&eph.sk, pk_r)?;
    let mut kem_context = [0u8; 64];
    kem_context[0..32].copy_from_slice(&eph.pk);
    kem_context[32..64].copy_from_slice(pk_r);
    let shared_secret = extract_and_expand(&dh, &kem_context);
    dh.zeroize();
    Ok((shared_secret, eph.pk))
}

/// RFC 9180 §4.1 `Decap(enc, skR)`.
pub fn decap(enc: &[u8; 32], sk_r: &[u8; 32]) -> Result<[u8; 32]> {
    let pk_r = x25519_public_from_secret(sk_r);
    let mut dh = x25519_dh(sk_r, enc)?;
    let mut kem_context = [0u8; 64];
    kem_context[0..32].copy_from_slice(enc);
    kem_context[32..64].copy_from_slice(&pk_r);
    let shared_secret = extract_and_expand(&dh, &kem_context);
    dh.zeroize();
    Ok(shared_secret)
}

/// RFC 9180 §5.1 `KeySchedule` Context (Base Mode, supports multi-message sequencing).
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct HpkeContext {
    key: [u8; N_K],
    base_nonce: [u8; N_N],
    exporter_secret: [u8; N_SECRET],
    seq: u64,
}

impl HpkeContext {
    fn key_schedule_base(shared_secret: &[u8; 32], info: &[u8]) -> Self {
        let suite_id = hpke_suite_id();
        let psk_id_hash = labeled_extract(&suite_id, b"", b"psk_id_hash", b"");
        let info_hash = labeled_extract(&suite_id, b"", b"info_hash", info);

        let mut ks_context = Vec::with_capacity(1 + 32 + 32);
        ks_context.push(MODE_BASE);
        ks_context.extend_from_slice(&psk_id_hash);
        ks_context.extend_from_slice(&info_hash);

        let secret = labeled_extract(&suite_id, shared_secret, b"secret", b"");
        let key_vec = labeled_expand(&suite_id, &secret, b"key", &ks_context, N_K);
        let nonce_vec = labeled_expand(&suite_id, &secret, b"base_nonce", &ks_context, N_N);
        let exp_vec = labeled_expand(&suite_id, &secret, b"exp", &ks_context, N_SECRET);

        let mut key = [0u8; N_K];
        let mut base_nonce = [0u8; N_N];
        let mut exporter_secret = [0u8; N_SECRET];
        key.copy_from_slice(&key_vec);
        base_nonce.copy_from_slice(&nonce_vec);
        exporter_secret.copy_from_slice(&exp_vec);

        Self {
            key,
            base_nonce,
            exporter_secret,
            seq: 0,
        }
    }

    fn compute_nonce(&self) -> [u8; N_N] {
        let mut nonce = self.base_nonce;
        let seq_be = self.seq.to_be_bytes();
        for i in 0..8 {
            nonce[N_N - 8 + i] ^= seq_be[i];
        }
        nonce
    }

    /// RFC 9180 §5.2 `ContextS.Seal(aad, pt)`.
    pub fn seal(&mut self, aad: &[u8], pt: &[u8]) -> Result<Vec<u8>> {
        if self.seq == u64::MAX {
            bail!("HPKE message sequence overflow");
        }
        let nonce_bytes = self.compute_nonce();
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&self.key));
        let ct = cipher
            .encrypt(Nonce::from_slice(&nonce_bytes), Payload { msg: pt, aad })
            .map_err(|_| anyhow::anyhow!("HPKE ChaCha20Poly1305 seal failed"))?;
        self.seq += 1;
        Ok(ct)
    }

    /// RFC 9180 §5.2 `ContextR.Open(aad, ct)`.
    pub fn open(&mut self, aad: &[u8], ct: &[u8]) -> Result<Vec<u8>> {
        if self.seq == u64::MAX {
            bail!("HPKE message sequence overflow");
        }
        let nonce_bytes = self.compute_nonce();
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&self.key));
        let pt = cipher
            .decrypt(Nonce::from_slice(&nonce_bytes), Payload { msg: ct, aad })
            .map_err(|_| anyhow::anyhow!("HPKE ChaCha20Poly1305 open failed (authentication/AAD mismatch)"))?;
        self.seq += 1;
        Ok(pt)
    }

    pub fn key(&self) -> &[u8; N_K] {
        &self.key
    }

    pub fn base_nonce(&self) -> &[u8; N_N] {
        &self.base_nonce
    }

    pub fn exporter_secret(&self) -> &[u8; N_SECRET] {
        &self.exporter_secret
    }
}

/// RFC 9180 §5.1.1 `SetupBaseS(pkR, info)` using fresh CSPRNG ephemeral key.
pub fn setup_base_s<R: RngCore>(rng: &mut R, pk_r: &[u8; 32], info: &[u8]) -> Result<([u8; 32], HpkeContext)> {
    let mut ikm_e = [0u8; 32];
    rng.fill_bytes(&mut ikm_e);
    let res = setup_base_s_deterministic(pk_r, info, &ikm_e);
    ikm_e.zeroize();
    res
}

/// Deterministic `SetupBaseS` for RFC 9180 vector validation.
pub fn setup_base_s_deterministic(
    pk_r: &[u8; 32],
    info: &[u8],
    ikm_e: &[u8],
) -> Result<([u8; 32], HpkeContext)> {
    let (mut ss, enc) = encap_deterministic(pk_r, ikm_e)?;
    let ctx = HpkeContext::key_schedule_base(&ss, info);
    ss.zeroize();
    Ok((enc, ctx))
}

/// RFC 9180 §5.1.1 `SetupBaseR(enc, skR, info)`.
pub fn setup_base_r(enc: &[u8; 32], sk_r: &[u8; 32], info: &[u8]) -> Result<HpkeContext> {
    let mut ss = decap(enc, sk_r)?;
    let ctx = HpkeContext::key_schedule_base(&ss, info);
    ss.zeroize();
    Ok(ctx)
}

/// RFC 9180 §6.1 Single-Shot `SealBase(pkR, info, aad, pt)` -> `(enc, ct)`.
pub fn seal_base<R: RngCore>(
    rng: &mut R,
    pk_r: &[u8; 32],
    info: &[u8],
    aad: &[u8],
    pt: &[u8],
) -> Result<([u8; 32], Vec<u8>)> {
    let (enc, mut ctx) = setup_base_s(rng, pk_r, info)?;
    let ct = ctx.seal(aad, pt)?;
    Ok((enc, ct))
}

/// RFC 9180 §6.1 Single-Shot `OpenBase(enc, skR, info, aad, ct)` -> `pt`.
pub fn open_base(
    enc: &[u8; 32],
    sk_r: &[u8; 32],
    info: &[u8],
    aad: &[u8],
    ct: &[u8],
) -> Result<Vec<u8>> {
    let mut ctx = setup_base_r(enc, sk_r, info)?;
    ctx.open(aad, ct)
}

/// Hex encoding helper (lowercase).
pub fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Hex decoding helper.
pub fn from_hex(s: &str) -> Result<Vec<u8>> {
    let s = s.trim();
    ensure!(s.len() % 2 == 0, "odd hex length");
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char).to_digit(16).ok_or_else(|| anyhow::anyhow!("bad hex"))?;
        let lo = (bytes[i + 1] as char).to_digit(16).ok_or_else(|| anyhow::anyhow!("bad hex"))?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

pub fn from_hex_32(s: &str) -> Result<[u8; 32]> {
    let v = from_hex(s)?;
    ensure!(v.len() == 32, "expected 32 bytes, got {}", v.len());
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&v);
    Ok(arr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn rfc7748_section_6_1_x25519_vectors() {
        // Official RFC 7748 Section 6.1 test vectors
        let alice_sk = from_hex_32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a").unwrap();
        let alice_pk_exp = from_hex_32("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a").unwrap();
        let bob_sk = from_hex_32("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb").unwrap();
        let bob_pk_exp = from_hex_32("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f").unwrap();
        let ss_exp = from_hex_32("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742").unwrap();

        assert_eq!(x25519_public_from_secret(&alice_sk), alice_pk_exp);
        assert_eq!(x25519_public_from_secret(&bob_sk), bob_pk_exp);
        assert_eq!(x25519_dh(&alice_sk, &bob_pk_exp).unwrap(), ss_exp);
        assert_eq!(x25519_dh(&bob_sk, &alice_pk_exp).unwrap(), ss_exp);
    }

    #[test]
    fn rfc9180_appendix_a2_1_dhkem_x25519_chacha20poly1305_base_vector() {
        // Official IETF RFC 9180 Appendix A.2.1 exact test vector:
        // mode=0 (Base), kem_id=0x0020 DHKEM(X25519, HKDF-SHA256),
        // kdf_id=0x0001 HKDF-SHA256, aead_id=0x0003 ChaCha20Poly1305
        let ikm_e = from_hex("909a9b35d3dc4713a5e72a4da274b55d3d3821a37e5d099e74a647db583a904b").unwrap();
        let sk_rm = from_hex_32("8057991eef8f1f1af18f4a9491d16a1ce333f695d4db8e38da75975c4478e0fb").unwrap();
        let enc_exp = from_hex_32("1afa08d3dec047a643885163f1180476fa7ddb54c6a8029ea33f95796bf2ac4a").unwrap();
        let nonce_exp = from_hex("5c4d98150661b848853b547f").unwrap();
        let ct_exp = from_hex(
            "1c5250d8034ec2b784ba2cfd69dbdb8af406cfe3ff938e131f0def8c8b60b4db21993c62ce81883d2dd1b51a28",
        )
        .unwrap();
        let info = from_hex("4f6465206f6e2061204772656369616e2055726e").unwrap(); // "Ode on a Grecian Urn"
        let pt = b"Beauty is truth, truth beauty";
        let aad = from_hex("436f756e742d30").unwrap(); // "Count-0"

        let kp_r = HpkeKeypair::from_secret(sk_rm);
        let (enc, mut ctx_s) = setup_base_s_deterministic(&kp_r.pk, &info, &ikm_e).unwrap();
        assert_eq!(enc, enc_exp, "RFC 9180 A.2.1 enc mismatch");
        assert_eq!(&ctx_s.base_nonce()[..], &nonce_exp[..], "RFC 9180 A.2.1 base_nonce mismatch");

        let ct = ctx_s.seal(&aad, pt).unwrap();
        assert_eq!(ct, ct_exp, "RFC 9180 A.2.1 seq-0 ciphertext mismatch");

        let mut ctx_r = setup_base_r(&enc, &kp_r.sk, &info).unwrap();
        assert_eq!(ctx_s.key(), ctx_r.key());
        assert_eq!(ctx_s.exporter_secret(), ctx_r.exporter_secret());
        let opened = ctx_r.open(&aad, &ct).unwrap();
        assert_eq!(opened, pt);

        // Tampering with AAD MUST fail!
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let (enc2, ct2) = seal_base(&mut rng, &kp_r.pk, &info, &aad, pt).unwrap();
        assert!(open_base(&enc2, &kp_r.sk, &info, b"Count-1", &ct2).is_err());
        assert_eq!(open_base(&enc2, &kp_r.sk, &info, &aad, &ct2).unwrap(), pt);
    }
}
