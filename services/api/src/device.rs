//! Device-code login (RFC 8628 style) for the CLI, the desktop app and headless machines.
//!
//! 1. The device calls `POST /v1/auth/device` (no auth) and gets a secret `device_code`, a short
//!    `user_code` (`BCDF-GHJK`) and a verification URL to show the user.
//! 2. A signed-in user approves (or denies) the code: `POST /v1/auth/device/approve` with a user
//!    token, from the website or another signed-in CLI (`latent0 login --approve CODE`).
//! 3. The device polls `POST /v1/auth/device/token` with its device code. It gets
//!    `authorization_pending`, `slow_down`, `access_denied` or `expired_token` (HTTP 400, as in
//!    RFC 8628 §3.5), and once approved a user token, exactly once.
//!
//! Only hashes of device codes are stored. User codes are short, so approvals are rate limited
//! per user and per client IP (wrong or expired codes count, and so do attempts in flight):
//! guessing a stranger's live code would otherwise attach their device to the guesser's account.
//! Starting a login is limited per IP. Before approving, `POST /v1/auth/device/lookup` shows the
//! requesting device's name, IP and age, so a user can spot a code someone else sent them
//! (approving a stranger's code hands that stranger a login to the account).

use crate::{ApiError, AppState, authenticate, hash_token, issue_token_tx, random_token};
use axum::Json;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use rand::RngCore;
use serde::Deserialize;
use serde_json::{Value, json};
use sqlx::Row;
use uuid::Uuid;

/// Lifetime of a device request, seconds.
const EXPIRES_IN_S: i64 = 600;
/// Minimum polling interval, seconds (raised by 5 on every `slow_down`).
const INTERVAL_S: i32 = 5;
/// Failed (and in-flight) approvals allowed per user and per client IP per window.
const MAX_FAILURES: i64 = 10;
const FAILURE_WINDOW_S: i64 = 600;
/// Device logins one client IP may start per minute (creation is unauthenticated).
const STARTS_PER_IP_PER_MIN: i64 = 10;
/// Backstop on pending requests network-wide (far above real traffic; the per-IP limit is the
/// real control).
const MAX_PENDING: i64 = 100_000;
/// User-code alphabet: 20 consonants, no vowels (no accidental words) and no look-alikes.
const ALPHABET: &[u8] = b"BCDFGHJKLMNPQRSTVWXZ";

fn new_user_code() -> String {
    let mut out = String::with_capacity(9);
    let mut rng = rand::thread_rng();
    for i in 0..8 {
        if i == 4 {
            out.push('-');
        }
        // rejection sampling: no modulo bias (256 = 12·20 + 16)
        let c = loop {
            let mut b = [0u8; 1];
            rng.fill_bytes(&mut b);
            if (b[0] as usize) < 240 {
                break ALPHABET[b[0] as usize % ALPHABET.len()];
            }
        };
        out.push(c as char);
    }
    out
}

/// Normalise what a person typed: case, spaces and dashes do not matter.
pub fn normalize_user_code(s: &str) -> Option<String> {
    let c: String = s.chars().filter(|c| !c.is_whitespace() && *c != '-').map(|c| c.to_ascii_uppercase()).collect();
    if c.len() != 8 || !c.bytes().all(|b| ALPHABET.contains(&b)) {
        return None;
    }
    Some(format!("{}-{}", &c[..4], &c[4..]))
}

/// The client's address: the peer, or the proxy's `X-Forwarded-For` (last hop) when the peer
/// is a local reverse proxy. IPv6 clients are grouped by /64.
pub fn client_ip(peer: std::net::SocketAddr, headers: &HeaderMap) -> String {
    let mut ip = peer.ip();
    if ip.is_loopback() {
        if let Some(f) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()).and_then(|v| v.rsplit(',').next()).and_then(|v| v.trim().parse().ok()) {
            ip = f;
        }
    }
    match ip {
        std::net::IpAddr::V6(v6) if v6.to_ipv4_mapped().is_none() => {
            let s = v6.segments();
            format!("{:x}:{:x}:{:x}:{:x}::/64", s[0], s[1], s[2], s[3])
        }
        std::net::IpAddr::V6(v6) => v6.to_ipv4_mapped().unwrap().to_string(),
        v4 => v4.to_string(),
    }
}

/// A device name as shown to the approving user: letters, digits and plain punctuation only
/// (no control, bidi-override or zero-width characters that could disguise it).
pub fn clean_name(s: &str) -> String {
    let c: String = s.chars().map(|c| if c.is_whitespace() { ' ' } else { c }).filter(|c| c.is_alphanumeric() || " .-_:()/@'+,#".contains(*c)).take(80).collect();
    c.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Redis counter with a fixed window starting at its first increment; returns the new value.
async fn bump(state: &AppState, key: &str, by: i64, window_s: i64) -> Result<i64, ApiError> {
    let mut c = state.redis.get_multiplexed_async_connection().await.map_err(ApiError::internal)?;
    redis::cmd("EVAL")
        .arg("local n=redis.call('INCRBY',KEYS[1],ARGV[1]); if redis.call('TTL',KEYS[1])<0 then redis.call('EXPIRE',KEYS[1],ARGV[2]) end; return n")
        .arg(1)
        .arg(key)
        .arg(by)
        .arg(window_s)
        .query_async(&mut c)
        .await
        .map_err(ApiError::internal)
}

/// Count an approval attempt against the user and the IP *before* it runs (concurrent attempts
/// cannot all pass the check); a successful attempt is uncounted again by [`attempt_ok`].
async fn attempt(state: &AppState, user: Uuid, ip: &str) -> Result<[String; 2], ApiError> {
    let keys = [format!("latent0:rate:device-fail:user:{user}"), format!("latent0:rate:device-fail:ip:{ip}")];
    let mut over = false;
    for k in &keys {
        over |= bump(state, k, 1, FAILURE_WINDOW_S).await? > MAX_FAILURES;
    }
    if over {
        return Err(ApiError::rate_limited("too many wrong device codes; wait a few minutes"));
    }
    Ok(keys)
}

async fn attempt_ok(state: &AppState, keys: &[String; 2]) -> Result<(), ApiError> {
    for k in keys {
        bump(state, k, -1, FAILURE_WINDOW_S).await?;
    }
    Ok(())
}

/// Delete device logins that expired more than a day ago (run periodically).
pub async fn housekeeping(db: sqlx::PgPool) {
    loop {
        if let Err(e) = sqlx::query("DELETE FROM device_logins WHERE expires_at < now() - interval '1 day'").execute(&db).await {
            eprintln!("device login housekeeping: {e}");
        }
        tokio::time::sleep(std::time::Duration::from_secs(600)).await;
    }
}

fn verification_uri() -> String {
    let web = std::env::var("LATENT0_WEB_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
    format!("{}/link", web.trim_end_matches('/'))
}

#[derive(Deserialize, Default)]
pub struct DeviceRequest {
    /// shown to the approving user, e.g. "latent0 CLI on build-01"
    #[serde(default)]
    pub client_name: Option<String>,
}

/// `POST /v1/auth/device`: start a device login.
pub async fn start(State(state): State<AppState>, ConnectInfo(peer): ConnectInfo<std::net::SocketAddr>, headers: HeaderMap, body: Option<Json<DeviceRequest>>) -> Result<Json<Value>, ApiError> {
    let ip = client_ip(peer, &headers);
    if bump(&state, &format!("latent0:rate:device-start:{ip}"), 1, 60).await? > STARTS_PER_IP_PER_MIN {
        return Err(ApiError::rate_limited("too many device logins from this address; try again in a minute"));
    }
    let name = clean_name(&body.and_then(|Json(b)| b.client_name).unwrap_or_default());
    let pending: i64 = sqlx::query_scalar("SELECT count(*) FROM device_logins WHERE state='pending' AND expires_at > now()")
        .fetch_one(&state.db)
        .await
        .map_err(ApiError::internal)?;
    if pending >= MAX_PENDING {
        return Err(ApiError::rate_limited("too many pending device logins; try again shortly"));
    }
    let device_code = random_token("device");
    // a collision with a live user code is retried (unique partial index)
    for _ in 0..5 {
        let user_code = new_user_code();
        let r = sqlx::query("INSERT INTO device_logins(id,device_code_hash,user_code,client_name,expires_at,interval_s,requester_ip) VALUES($1,$2,$3,$4,now()+make_interval(secs => $5),$6,$7)")
            .bind(Uuid::new_v4())
            .bind(hash_token(&device_code).to_vec())
            .bind(&user_code)
            .bind(&name)
            .bind(EXPIRES_IN_S as f64)
            .bind(INTERVAL_S)
            .bind(&ip)
            .execute(&state.db)
            .await;
        match r {
            Ok(_) => {
                let uri = verification_uri();
                return Ok(Json(json!({
                    "device_code": device_code,
                    "user_code": user_code,
                    "verification_uri": uri,
                    "verification_uri_complete": format!("{uri}?code={user_code}"),
                    "expires_in": EXPIRES_IN_S,
                    "interval": INTERVAL_S,
                })));
            }
            Err(sqlx::Error::Database(e)) if e.is_unique_violation() => continue,
            Err(e) => return Err(ApiError::internal(e)),
        }
    }
    Err(ApiError::unavailable("could not allocate a user code"))
}

#[derive(Deserialize)]
pub struct ApproveRequest {
    pub user_code: String,
    /// true: refuse the request instead (the device gets `access_denied`)
    #[serde(default)]
    pub deny: bool,
}

#[derive(Deserialize)]
pub struct LookupRequest {
    pub user_code: String,
}

/// `POST /v1/auth/device/lookup` (login token): what is asking to sign in with this code
/// (name, address, age), shown before approval. Wrong codes count like failed approvals.
pub async fn lookup(State(state): State<AppState>, ConnectInfo(peer): ConnectInfo<std::net::SocketAddr>, headers: HeaderMap, Json(body): Json<LookupRequest>) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let keys = attempt(&state, p.user_id, &client_ip(peer, &headers)).await?;
    let Some(code) = normalize_user_code(&body.user_code) else { return Err(ApiError::not_found()) };
    let row = sqlx::query("SELECT client_name,requester_ip,created_at,EXTRACT(EPOCH FROM now()-created_at)::bigint AS age_s FROM device_logins WHERE user_code=$1 AND state='pending' AND expires_at > now()")
        .bind(&code)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?
        .ok_or_else(ApiError::not_found)?;
    attempt_ok(&state, &keys).await?;
    Ok(Json(json!({
        "user_code": code,
        "client_name": row.get::<String, _>("client_name"),
        "requester_ip": row.get::<String, _>("requester_ip"),
        "requested_at": row.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
        "age_s": row.get::<i64, _>("age_s"),
    })))
}

/// `POST /v1/auth/device/approve` (login token): link the waiting device to this account.
pub async fn approve(State(state): State<AppState>, ConnectInfo(peer): ConnectInfo<std::net::SocketAddr>, headers: HeaderMap, Json(body): Json<ApproveRequest>) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let keys = attempt(&state, p.user_id, &client_ip(peer, &headers)).await?;
    let code = normalize_user_code(&body.user_code);
    let new_state = if body.deny { "denied" } else { "approved" };
    let row = match &code {
        Some(c) => sqlx::query("UPDATE device_logins SET state=$2,user_id=$3,decided_at=now() WHERE user_code=$1 AND state='pending' AND expires_at > now() RETURNING client_name,requester_ip,created_at")
            .bind(c)
            .bind(new_state)
            .bind(p.user_id)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?,
        None => None,
    };
    // a miss stays counted (the attempt was charged up front)
    let row = row.ok_or_else(ApiError::not_found)?;
    attempt_ok(&state, &keys).await?;
    Ok(Json(json!({
        "state": new_state,
        "user_code": code,
        "client_name": row.get::<String, _>("client_name"),
        "requester_ip": row.get::<String, _>("requester_ip"),
        "requested_at": row.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
    })))
}

#[derive(Deserialize)]
pub struct TokenRequest {
    pub device_code: String,
}

fn oauth_error(code: &str, description: &str, interval: Option<i32>) -> Response {
    let mut v = json!({"error": code, "error_description": description});
    if let Some(i) = interval {
        v["interval"] = json!(i);
    }
    (StatusCode::BAD_REQUEST, Json(v)).into_response()
}

/// `POST /v1/auth/device/token` (no auth; the device code is the secret): poll for the result.
pub async fn token(State(state): State<AppState>, Json(body): Json<TokenRequest>) -> Result<Response, ApiError> {
    let hash = hash_token(body.device_code.trim()).to_vec();
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let Some(row) = sqlx::query(
        "SELECT id,state,user_id,client_name,interval_s,(expires_at <= now()) AS expired,
                (last_poll_at IS NOT NULL AND last_poll_at > now() - make_interval(secs => interval_s::double precision - 1.0)) AS too_fast
         FROM device_logins WHERE device_code_hash=$1 FOR UPDATE",
    )
    .bind(&hash)
    .fetch_optional(&mut *tx)
    .await
    .map_err(ApiError::internal)?
    else {
        return Ok(oauth_error("invalid_grant", "unknown device code", None));
    };
    let id: Uuid = row.get("id");
    let st: String = row.get("state");
    let interval: i32 = row.get("interval_s");
    if st == "consumed" {
        return Ok(oauth_error("invalid_grant", "this device code was already used", None));
    }
    if row.get::<bool, _>("expired") {
        return Ok(oauth_error("expired_token", "the device code expired; start a new login", None));
    }
    if st == "denied" {
        sqlx::query("UPDATE device_logins SET state='consumed',consumed_at=now() WHERE id=$1").bind(id).execute(&mut *tx).await.map_err(ApiError::internal)?;
        tx.commit().await.map_err(ApiError::internal)?;
        return Ok(oauth_error("access_denied", "the login was denied", None));
    }
    if st == "pending" {
        if row.get::<bool, _>("too_fast") {
            let slower = (interval + 5).min(60);
            sqlx::query("UPDATE device_logins SET interval_s=$2,last_poll_at=now() WHERE id=$1").bind(id).bind(slower).execute(&mut *tx).await.map_err(ApiError::internal)?;
            tx.commit().await.map_err(ApiError::internal)?;
            return Ok(oauth_error("slow_down", "polling too fast", Some(slower)));
        }
        sqlx::query("UPDATE device_logins SET last_poll_at=now() WHERE id=$1").bind(id).execute(&mut *tx).await.map_err(ApiError::internal)?;
        tx.commit().await.map_err(ApiError::internal)?;
        return Ok(oauth_error("authorization_pending", "waiting for the user to approve the code", Some(interval)));
    }
    // approved: issue a user token exactly once
    let user: Uuid = row.get::<Option<Uuid>, _>("user_id").ok_or_else(|| ApiError::internal("approved device login without a user"))?;
    let name: String = row.get("client_name");
    let label = if name.is_empty() { "device login".to_owned() } else { format!("device login: {name}") };
    let issued = issue_token_tx(&mut tx, user, "user", &label).await?;
    sqlx::query("UPDATE device_logins SET state='consumed',consumed_at=now() WHERE id=$1").bind(id).execute(&mut *tx).await.map_err(ApiError::internal)?;
    tx.commit().await.map_err(ApiError::internal)?;
    Ok(Json(json!({"user_id": user, "user_token": issued.token, "token_type": "Bearer"})).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_codes_are_well_formed_and_normalise() {
        for _ in 0..1000 {
            let c = new_user_code();
            assert_eq!(c.len(), 9);
            assert_eq!(normalize_user_code(&c).as_deref(), Some(c.as_str()));
            assert_eq!(normalize_user_code(&c.to_lowercase().replace('-', " ")).as_deref(), Some(c.as_str()));
        }
        assert!(normalize_user_code("ABCD-EFGH").is_none(), "vowels are not in the alphabet");
        assert!(normalize_user_code("BCDF-GHJ").is_none());
        assert!(normalize_user_code("BCDF-GHJKL").is_none());
    }

    #[test]
    fn names_cannot_hide_characters() {
        assert_eq!(clean_name("latent0 CLI on build-01"), "latent0 CLI on build-01");
        assert_eq!(clean_name("my\u{202e}gnp.exe\u{200b} box\n\tx"), "mygnp.exe box x");
        assert_eq!(clean_name("Jörg's Mäc"), "Jörg's Mäc");
        assert_eq!(clean_name(&"a".repeat(200)).len(), 80);
    }

    #[test]
    fn client_ip_uses_the_proxy_header_only_from_loopback() {
        let mut h = HeaderMap::new();
        h.insert("x-forwarded-for", "1.2.3.4, 5.6.7.8".parse().unwrap());
        assert_eq!(client_ip("127.0.0.1:9".parse().unwrap(), &h), "5.6.7.8");
        assert_eq!(client_ip("9.9.9.9:9".parse().unwrap(), &h), "9.9.9.9");
        assert_eq!(client_ip("[2001:db8:1:2:3:4:5:6]:9".parse().unwrap(), &HeaderMap::new()), "2001:db8:1:2::/64");
    }
}
