//! RFC 6238 TOTP (HMAC-SHA1, 6 digits, 30s period) + RFC 4648 Base32 for mandatory 2FA.
//!
//! Zero external crate dependencies; verified directly against RFC 4226 & RFC 6238 test vectors.

use rand::RngCore;

pub const TOTP_PERIOD_SECS: u64 = 30;
pub const TOTP_DIGITS: u32 = 6;
/// Allow +/- 1 time step (+/- 30s) for minor device clock drift.
pub const TOTP_SKEW_STEPS: i64 = 1;

const BASE32_ALPHABET: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

/// Generate a cryptographically random 160-bit (20-byte) TOTP secret encoded as unpadded Base32.
pub fn generate_secret_b32() -> String {
    let mut raw = [0u8; 20];
    rand::rngs::OsRng.fill_bytes(&mut raw);
    base32_encode(&raw)
}

/// RFC 4648 Base32 encoding (uppercase, unpadded — standard for authenticator apps).
pub fn base32_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() * 8).div_ceil(5));
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    for &b in data {
        acc = (acc << 8) | (b as u32);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(BASE32_ALPHABET[((acc >> bits) & 0x1f) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(BASE32_ALPHABET[((acc << (5 - bits)) & 0x1f) as usize] as char);
    }
    out
}

/// RFC 4648 Base32 decoding (case-insensitive, ignores spaces/hyphens/padding).
pub fn base32_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((s.len() * 5) / 8);
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    for b in s.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a',
            b'2'..=b'7' => (b - b'2') + 26,
            b'=' | b' ' | b'-' | b'\t' | b'\r' | b'\n' => continue,
            _ => return None,
        };
        acc = (acc << 5) | (val as u32);
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

/// Minimal RFC 3174 SHA-1 (used exclusively for standard RFC 6238 HMAC-SHA1 TOTP compatibility
/// with Google Authenticator, 1Password, Authy, Apple Passwords, and Bitwarden).
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x67452301;
    let mut h1: u32 = 0xEFCDAB89;
    let mut h2: u32 = 0x98BADCFE;
    let mut h3: u32 = 0x10325476;
    let mut h4: u32 = 0xC3D2E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDCu32),
                _ => (b ^ c ^ d, 0xCA62C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

fn hmac_sha1(key: &[u8], msg: &[u8]) -> [u8; 20] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let digest = sha1(key);
        k_block[..20].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut i_pad = Vec::with_capacity(64 + msg.len());
    let mut o_pad = Vec::with_capacity(64 + 20);
    for &b in &k_block {
        i_pad.push(b ^ 0x36);
        o_pad.push(b ^ 0x5c);
    }
    i_pad.extend_from_slice(msg);
    let inner = sha1(&i_pad);
    o_pad.extend_from_slice(&inner);
    sha1(&o_pad)
}

/// Compute an RFC 4226 HOTP code of `digits` digits for counter `step`.
pub fn hotp_code(secret_bytes: &[u8], step: u64, digits: u32) -> u32 {
    let mac = hmac_sha1(secret_bytes, &step.to_be_bytes());
    let offset = (mac[19] & 0x0f) as usize;
    let bin = (((mac[offset] & 0x7f) as u32) << 24)
        | ((mac[offset + 1] as u32) << 16)
        | ((mac[offset + 2] as u32) << 8)
        | (mac[offset + 3] as u32);
    bin % 10u32.pow(digits)
}

/// Verify a 6-digit user-provided TOTP code at Unix timestamp `now_secs`.
/// Returns `Some(matched_step)` if valid and strictly greater than `last_used_step` (anti-replay).
pub fn verify_totp_code(
    secret_b32: &str,
    code_raw: &str,
    now_secs: u64,
    last_used_step: Option<i64>,
) -> Option<i64> {
    let clean: String = code_raw.chars().filter(|c| !c.is_whitespace() && *c != '-').collect();
    if clean.len() != TOTP_DIGITS as usize || !clean.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let provided: u32 = clean.parse().ok()?;
    let secret = base32_decode(secret_b32)?;
    if secret.is_empty() {
        return None;
    }
    let current_step = (now_secs / TOTP_PERIOD_SECS) as i64;
    for delta in -TOTP_SKEW_STEPS..=TOTP_SKEW_STEPS {
        let step = current_step + delta;
        if step < 0 {
            continue;
        }
        if let Some(prev) = last_used_step {
            if step <= prev {
                continue;
            }
        }
        let expected = hotp_code(&secret, step as u64, TOTP_DIGITS);
        // Constant-time-style equality check over 32-bit integer
        if (expected ^ provided) == 0 {
            return Some(step);
        }
    }
    None
}

fn percent_encode_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Build the standard `otpauth://totp/...` URI for QR code scanning in authenticator apps.
pub fn otpauth_uri(issuer: &str, account_email: &str, secret_b32: &str) -> String {
    let iss_enc = percent_encode_label(issuer);
    let acct_enc = percent_encode_label(account_email);
    format!(
        "otpauth://totp/{iss_enc}:{acct_enc}?secret={secret_b32}&issuer={iss_enc}&algorithm=SHA1&digits={TOTP_DIGITS}&period={TOTP_PERIOD_SECS}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc4226_hotp_vectors_match_exactly() {
        let secret = b"12345678901234567890";
        let expected = [
            755224u32, 287082, 359152, 969429, 338314,
            254676, 287922, 162583, 399871, 520489,
        ];
        for (counter, &exp) in expected.iter().enumerate() {
            assert_eq!(hotp_code(secret, counter as u64, 6), exp, "counter {counter}");
        }
    }

    #[test]
    fn rfc6238_totp_sha1_vectors_and_anti_replay() {
        let secret_b32 = base32_encode(b"12345678901234567890");
        assert_eq!(base32_decode(&secret_b32).unwrap(), b"12345678901234567890");
        // RFC 6238 Appendix B: t=59 -> 94287082 (6-digit: 287082), t=1111111109 -> 07081804 (081804)
        assert_eq!(verify_totp_code(&secret_b32, "287082", 59, None), Some(1));
        // Anti-replay rejects reusing the same step
        assert_eq!(verify_totp_code(&secret_b32, "287082", 59, Some(1)), None);
        // Clock skew +/- 1 step accepted
        assert_eq!(verify_totp_code(&secret_b32, "287082", 65, None), Some(1));
        assert_eq!(verify_totp_code(&secret_b32, "081804", 1111111109, None), Some(37037036));
        assert_eq!(verify_totp_code(&secret_b32, "005924", 1234567890, None), Some(41152263));
        // Wrong code rejected
        assert_eq!(verify_totp_code(&secret_b32, "000000", 1234567890, None), None);
    }
}
