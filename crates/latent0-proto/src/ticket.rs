//! Short-lived coordinator relay tickets, minted by the account API, checked by coordinators.
//!
//! Public clients and contributors must never hold the coordinator's master bearer token. The
//! API (which knows which account may use which worker) mints a ticket per worker and role:
//!
//! `l0t1.<base64url(json claims)>.<base64url(HMAC-SHA256(key, "l0t1." + claims_b64))>`
//!
//! claims = `{"w": worker id, "r": "worker"|"client", "exp": unix seconds, "sid": session?}`.
//! The key (`LATENT0_RELAY_TICKET_KEY`, hex, ≥ 32 bytes) is shared by the API and every
//! coordinator instance. A ticket only opens the relay for one worker id in one role until it
//! expires; the coordinator still relays Noise ciphertext only, so a ticket grants no access
//! to any user data.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;

const PREFIX: &str = "l0t1.";
/// Accepted clock skew between the API and a coordinator, seconds.
pub const MAX_SKEW_S: u64 = 30;
/// Tickets further in the future than this are rejected (bounds a leaked key's blast radius).
pub const MAX_TTL_S: u64 = 900;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketClaims {
    pub w: String,
    pub r: String,
    pub exp: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sid: Option<String>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TicketError {
    #[error("malformed ticket")]
    Malformed,
    #[error("bad ticket signature")]
    BadSignature,
    #[error("ticket expired")]
    Expired,
    #[error("ticket expiry too far in the future")]
    TooLong,
    #[error("ticket is for another worker")]
    WrongWorker,
    #[error("ticket is for another role")]
    WrongRole,
    #[error("ticket key must be hex of at least 32 bytes")]
    BadKey,
}

pub fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn key_from_hex(hex: &str) -> Result<Vec<u8>, TicketError> {
    let hex = hex.trim();
    if hex.len() % 2 != 0 || hex.len() < 64 {
        return Err(TicketError::BadKey);
    }
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| TicketError::BadKey)).collect()
}

fn mac(key: &[u8], signed: &[u8]) -> Hmac<Sha256> {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(key).expect("HMAC accepts any key length");
    m.update(signed);
    m
}

/// Mint a ticket valid for `ttl_s` seconds (clamped to [`MAX_TTL_S`]).
pub fn mint_ticket(key: &[u8], worker_id: &str, role: &str, ttl_s: u64, sid: Option<&str>) -> String {
    let claims = TicketClaims { w: worker_id.into(), r: role.into(), exp: now_unix() + ttl_s.min(MAX_TTL_S), sid: sid.map(Into::into) };
    let body = B64.encode(serde_json::to_vec(&claims).expect("claims serialize"));
    let signed = format!("{PREFIX}{body}");
    let tag = B64.encode(mac(key, signed.as_bytes()).finalize().into_bytes());
    format!("{signed}.{tag}")
}

pub fn mint_ticket_hex(key_hex: &str, worker_id: &str, role: &str, ttl_s: u64, sid: Option<&str>) -> Result<String, TicketError> {
    Ok(mint_ticket(&key_from_hex(key_hex)?, worker_id, role, ttl_s, sid))
}

/// Check a ticket for `worker_id` in `role` at time `now` (unix seconds).
pub fn verify_ticket(key: &[u8], token: &str, worker_id: &str, role: &str, now: u64) -> Result<TicketClaims, TicketError> {
    let rest = token.strip_prefix(PREFIX).ok_or(TicketError::Malformed)?;
    let (body, tag) = rest.split_once('.').ok_or(TicketError::Malformed)?;
    let tag = B64.decode(tag).map_err(|_| TicketError::Malformed)?;
    // constant-time comparison
    mac(key, format!("{PREFIX}{body}").as_bytes()).verify_slice(&tag).map_err(|_| TicketError::BadSignature)?;
    let claims: TicketClaims = serde_json::from_slice(&B64.decode(body).map_err(|_| TicketError::Malformed)?).map_err(|_| TicketError::Malformed)?;
    if claims.exp + MAX_SKEW_S < now {
        return Err(TicketError::Expired);
    }
    if claims.exp > now + MAX_TTL_S + MAX_SKEW_S {
        return Err(TicketError::TooLong);
    }
    if claims.w != worker_id {
        return Err(TicketError::WrongWorker);
    }
    if claims.r != role {
        return Err(TicketError::WrongRole);
    }
    Ok(claims)
}

/// Check a ticket for ANY worker in `role` at the current time (used by session-keyed control routes).
pub fn verify_any(key: &[u8], token: &str, role: &str) -> Result<TicketClaims, TicketError> {
    let rest = token.strip_prefix(PREFIX).ok_or(TicketError::Malformed)?;
    let (body, tag) = rest.split_once('.').ok_or(TicketError::Malformed)?;
    let tag = B64.decode(tag).map_err(|_| TicketError::Malformed)?;
    mac(key, format!("{PREFIX}{body}").as_bytes()).verify_slice(&tag).map_err(|_| TicketError::BadSignature)?;
    let claims: TicketClaims = serde_json::from_slice(&B64.decode(body).map_err(|_| TicketError::Malformed)?).map_err(|_| TicketError::Malformed)?;
    let now = now_unix();
    if claims.exp + MAX_SKEW_S < now {
        return Err(TicketError::Expired);
    }
    if claims.exp > now + MAX_TTL_S + MAX_SKEW_S {
        return Err(TicketError::TooLong);
    }
    if claims.r != role {
        return Err(TicketError::WrongRole);
    }
    Ok(claims)
}

/// Whether a bearer value looks like a ticket (vs the master token).
pub fn is_ticket(bearer: &str) -> bool {
    bearer.starts_with(PREFIX)
}

#[cfg(test)]
mod tests {
    use super::*;
    const KEY: &[u8] = b"0123456789abcdef0123456789abcdef";

    #[test]
    fn valid_ticket_verifies() {
        let t = mint_ticket(KEY, "w1", "client", 60, Some("s"));
        let c = verify_ticket(KEY, &t, "w1", "client", now_unix()).unwrap();
        assert_eq!(c.sid.as_deref(), Some("s"));
        assert!(is_ticket(&t));
    }

    #[test]
    fn rejects_wrong_worker_role_key_tamper_expiry_and_far_future() {
        let t = mint_ticket(KEY, "w1", "client", 60, None);
        let now = now_unix();
        assert_eq!(verify_ticket(KEY, &t, "w2", "client", now), Err(TicketError::WrongWorker));
        assert_eq!(verify_ticket(KEY, &t, "w1", "worker", now), Err(TicketError::WrongRole));
        assert_eq!(verify_ticket(b"another-key-another-key-another!", &t, "w1", "client", now), Err(TicketError::BadSignature));
        let mut bad = t.clone();
        let i = PREFIX.len() + 3;
        bad.replace_range(i..i + 1, if &t[i..i + 1] == "A" { "B" } else { "A" });
        assert!(verify_ticket(KEY, &bad, "w1", "client", now).is_err());
        assert_eq!(verify_ticket(KEY, &t, "w1", "client", now + 60 + MAX_SKEW_S + 1), Err(TicketError::Expired));
        // a ticket minted with exp far ahead (forged claims need the key; simulate by clock)
        assert_eq!(verify_ticket(KEY, &t, "w1", "client", now.saturating_sub(MAX_TTL_S + MAX_SKEW_S + 61)), Err(TicketError::TooLong));
        assert_eq!(verify_ticket(KEY, "master-token", "w1", "client", now), Err(TicketError::Malformed));
    }

    #[test]
    fn ttl_is_clamped() {
        let t = mint_ticket(KEY, "w", "worker", 10_000, None);
        let c = verify_ticket(KEY, &t, "w", "worker", now_unix()).unwrap();
        assert!(c.exp <= now_unix() + MAX_TTL_S);
    }

    #[test]
    fn hex_keys_must_be_long_enough() {
        assert_eq!(key_from_hex("abcd"), Err(TicketError::BadKey));
        assert_eq!(key_from_hex(&"ab".repeat(32)).unwrap().len(), 32);
    }
}
