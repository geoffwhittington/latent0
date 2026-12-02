//! Pure-Rust PBKDF2-HMAC-SHA256 password hashing (RFC 2898 / NIST SP 800-132).
//!
//! Uses a 16-byte CSPRNG salt, 310,000 iterations of HMAC-SHA256, 32-byte derived key,
//! and constant-time equality checks. Stored in PHC-style versioned format:
//! `$pbkdf2-sha256$i=310000$<32-hex-salt>$<64-hex-dk>`.

use rand::RngCore;
use sha2::{Digest, Sha256};

pub const MIN_PASSWORD_LEN: usize = 10;
pub const MAX_PASSWORD_LEN: usize = 128;
pub const DEFAULT_ITERATIONS: u32 = 310_000;
const SALT_LEN: usize = 16;
const DK_LEN: usize = 32;

pub fn validate_password_policy(password: &str) -> Result<(), &'static str> {
    let len = password.chars().count();
    if len < MIN_PASSWORD_LEN {
        return Err("password must be at least 10 characters long");
    }
    if len > MAX_PASSWORD_LEN {
        return Err("password must be at most 128 characters long");
    }
    Ok(())
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = Sha256::digest(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let out = outer.finalize();
    let mut res = [0u8; 32];
    res.copy_from_slice(&out);
    res
}

/// PBKDF2-HMAC-SHA256 for a single 32-byte block (`dkLen = 32`).
pub fn pbkdf2_hmac_sha256_32(password: &[u8], salt: &[u8], iterations: u32) -> [u8; DK_LEN] {
    let mut salt_block = Vec::with_capacity(salt.len() + 4);
    salt_block.extend_from_slice(salt);
    salt_block.extend_from_slice(&1u32.to_be_bytes());

    let mut u = hmac_sha256(password, &salt_block);
    let mut t = u;
    for _ in 1..iterations {
        u = hmac_sha256(password, &u);
        for j in 0..DK_LEN {
            t[j] ^= u[j];
        }
    }
    t
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char).to_digit(16)?;
        let lo = (bytes[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn hash_password(password: &str) -> String {
    let mut salt = [0u8; SALT_LEN];
    rand::thread_rng().fill_bytes(&mut salt);
    let dk = pbkdf2_hmac_sha256_32(password.as_bytes(), &salt, DEFAULT_ITERATIONS);
    format!(
        "$pbkdf2-sha256$i={}${}${}",
        DEFAULT_ITERATIONS,
        hex_encode(&salt),
        hex_encode(&dk)
    )
}

pub fn verify_password(password: &str, encoded: &str) -> bool {
    let parts: Vec<&str> = encoded.split('$').collect();
    // ["", "pbkdf2-sha256", "i=310000", "<salt_hex>", "<dk_hex>"]
    if parts.len() != 5 || !parts[0].is_empty() || parts[1] != "pbkdf2-sha256" {
        return false;
    }
    let Some(iters) = parts[2]
        .strip_prefix("i=")
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&i| (10_000..=5_000_000).contains(&i))
    else {
        return false;
    };
    let (Some(salt), Some(expected)) = (hex_decode(parts[3]), hex_decode(parts[4])) else {
        return false;
    };
    if salt.len() < 8 || expected.len() != DK_LEN {
        return false;
    }
    let actual = pbkdf2_hmac_sha256_32(password.as_bytes(), &salt, iters);
    ct_eq(&actual, &expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbkdf2_hmac_sha256_matches_standard_test_vectors() {
        // Known PBKDF2-HMAC-SHA256 vector (password="password", salt="salt", c=1, dkLen=32)
        let dk1 = pbkdf2_hmac_sha256_32(b"password", b"salt", 1);
        assert_eq!(
            hex_encode(&dk1),
            "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
        );
        // c=2
        let dk2 = pbkdf2_hmac_sha256_32(b"password", b"salt", 2);
        assert_eq!(
            hex_encode(&dk2),
            "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"
        );
        // c=4096
        let dk4096 = pbkdf2_hmac_sha256_32(b"password", b"salt", 4096);
        assert_eq!(
            hex_encode(&dk4096),
            "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a"
        );
    }

    #[test]
    fn hash_and_verify_round_trip_and_policy() {
        assert!(validate_password_policy("short").is_err());
        assert!(validate_password_policy("correct horse battery staple").is_ok());

        let h = hash_password("correct horse battery staple");
        assert!(h.starts_with("$pbkdf2-sha256$i=310000$"));
        assert!(verify_password("correct horse battery staple", &h));
        assert!(!verify_password("wrong password here", &h));
        assert!(!verify_password("correct horse battery staple", "invalid-hash"));
    }
}
