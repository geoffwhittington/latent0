//! Public Cloudflare Turnstile-protected prompt tester (`/v1/public/demo/*`).
//!
//! Lets website visitors submit a short test prompt directly in the browser to watch the real
//! distributed Latent0 network execute verified inference live—with strict server-side Turnstile
//! verification, per-IP & global concurrency limits, and privacy-sanitized verification receipts
//! (never leaking raw worker IDs or endpoint URLs).

use axum::{
    extract::{ConnectInfo, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::time::Duration;
use uuid::Uuid;

use crate::{api_models, device, enqueue_task, resolve_model, stream_channel, ApiError, AppState};

/// Dedicated system user UUID for public Turnstile-gated demo prompts so they stay isolated from
/// authenticated accounts and anonymous volunteer workers (`...-0001`).
pub const DEMO_USER_ID: Uuid = Uuid::from_u128(2);

const DEFAULT_MAX_PROMPT_CHARS: usize = 500;
const DEFAULT_MAX_TOKENS: u32 = 64;
const DEFAULT_IP_PER_HOUR: i64 = 6;
const DEFAULT_IP_PER_MIN: i64 = 2;
const DEFAULT_MAX_ACTIVE_DEMO_TASKS: i64 = 3;
const TURNSTILE_SITEVERIFY_URL: &str = "https://challenges.cloudflare.com/turnstile/v0/siteverify";

#[derive(Clone, Debug)]
struct DemoConfig {
    site_key: Option<String>,
    secret_key: Option<String>,
    allow_unverified_dev: bool,
    allowed_hostnames: Vec<String>,
    max_prompt_chars: usize,
    max_tokens: u32,
    ip_per_hour: i64,
    ip_per_min: i64,
    max_active_tasks: i64,
}

impl DemoConfig {
    fn from_env() -> Self {
        let non_empty = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        };
        let site_key = non_empty("LATENT0_TURNSTILE_SITE_KEY");
        let secret_key = non_empty("LATENT0_TURNSTILE_SECRET_KEY");
        let allow_unverified_dev =
            std::env::var("LATENT0_DEMO_ALLOW_UNVERIFIED").as_deref() == Ok("1");
        let allowed_hostnames = non_empty("LATENT0_TURNSTILE_ALLOWED_HOSTNAMES")
            .map(|raw| {
                raw.split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let max_prompt_chars = std::env::var("LATENT0_DEMO_MAX_PROMPT_CHARS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MAX_PROMPT_CHARS)
            .clamp(32, 2000);
        let max_tokens = std::env::var("LATENT0_DEMO_MAX_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MAX_TOKENS)
            .clamp(8, 256);
        let ip_per_hour = std::env::var("LATENT0_DEMO_IP_PER_HOUR")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_IP_PER_HOUR)
            .clamp(1, 120);
        let ip_per_min = std::env::var("LATENT0_DEMO_IP_PER_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_IP_PER_MIN)
            .clamp(1, 20);
        let max_active_tasks = std::env::var("LATENT0_DEMO_MAX_CONCURRENT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MAX_ACTIVE_DEMO_TASKS)
            .clamp(1, 16);
        Self {
            site_key,
            secret_key,
            allow_unverified_dev,
            allowed_hostnames,
            max_prompt_chars,
            max_tokens,
            ip_per_hour,
            ip_per_min,
            max_active_tasks,
        }
    }

    fn turnstile_configured(&self) -> bool {
        self.site_key.is_some() && self.secret_key.is_some()
    }

    fn is_enabled(&self) -> bool {
        self.turnstile_configured() || self.allow_unverified_dev
    }
}

#[derive(Deserialize)]
pub struct DemoPromptRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub turnstile_token: Option<String>,
}

/// Extract client IP honoring `CF-Connecting-IP` (when behind loopback proxy / Cloudflare),
/// falling back to `device::client_ip`.
fn demo_client_ip(peer: std::net::SocketAddr, headers: &HeaderMap) -> String {
    if peer.ip().is_loopback() {
        if let Some(cf_ip) = headers
            .get("cf-connecting-ip")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<std::net::IpAddr>().ok())
        {
            return match cf_ip {
                std::net::IpAddr::V6(v6) if v6.to_ipv4_mapped().is_none() => {
                    let s = v6.segments();
                    format!("{:x}:{:x}:{:x}:{:x}::/64", s[0], s[1], s[2], s[3])
                }
                std::net::IpAddr::V6(v6) => v6.to_ipv4_mapped().unwrap().to_string(),
                v4 => v4.to_string(),
            };
        }
    }
    device::client_ip(peer, headers)
}

fn validate_prompt(raw: &str, max_chars: usize) -> Result<String, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad("prompt must not be empty"));
    }
    if trimmed.chars().count() > max_chars {
        return Err(ApiError::bad(&format!(
            "prompt exceeds maximum length of {max_chars} characters"
        )));
    }
    if trimmed.chars().any(|c| c.is_control() && c != '\n' && c != '\t') {
        return Err(ApiError::bad("prompt contains invalid control characters"));
    }
    Ok(trimmed.to_owned())
}

/// Parse Cloudflare Turnstile `siteverify` JSON response, enforcing `success == true` and
/// optional hostname allowlist.
fn evaluate_turnstile_response(
    body: &Value,
    allowed_hostnames: &[String],
) -> Result<(), String> {
    if body["success"].as_bool() != Some(true) {
        let codes: Vec<&str> = body["error-codes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let detail = if codes.is_empty() {
            "verification rejected".to_owned()
        } else {
            codes.join(", ")
        };
        return Err(format!("Cloudflare Turnstile verification failed ({detail})"));
    }
    if !allowed_hostnames.is_empty() {
        let host = body["hostname"]
            .as_str()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if host.is_empty() || !allowed_hostnames.iter().any(|h| h == &host) {
            return Err(format!(
                "Cloudflare Turnstile hostname mismatch ({host:?})"
            ));
        }
    }
    Ok(())
}

async fn verify_turnstile(
    secret: &str,
    token: &str,
    remote_ip: &str,
    allowed_hostnames: &[String],
) -> Result<(), ApiError> {
    let token = token.trim();
    if token.is_empty() || token.len() > 4096 {
        return Err(ApiError::bad(
            "missing or invalid Cloudflare Turnstile token",
        ));
    }
    let secret_owned = secret.to_owned();
    let token_owned = token.to_owned();
    let ip_owned = remote_ip.to_owned();
    let allowed = allowed_hostnames.to_vec();

    let result = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(8))
            .build();
        let resp = agent
            .post(TURNSTILE_SITEVERIFY_URL)
            .send_form(&[
                ("secret", secret_owned.as_str()),
                ("response", token_owned.as_str()),
                ("remoteip", ip_owned.as_str()),
            ])
            .map_err(|e| format!("Turnstile verification service unreachable: {e}"))?;
        let text = resp
            .into_string()
            .map_err(|e| format!("Turnstile response read error: {e}"))?;
        let json: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Turnstile invalid JSON response: {e}"))?;
        evaluate_turnstile_response(&json, &allowed)
    })
    .await
    .map_err(ApiError::internal)?;

    match result {
        Ok(()) => Ok(()),
        Err(msg) => Err(ApiError(StatusCode::FORBIDDEN, msg)),
    }
}

/// Strip raw `report` (which may include internal worker identifiers/endpoints) and keep only
/// safe aggregate verification metrics for public web visitors.
pub fn sanitize_verification_meta(latent0: &Value) -> Value {
    json!({
        "verified": latent0["verified"].as_bool().unwrap_or(false),
        "privacy_model": latent0["privacy_model"].as_str().unwrap_or("Shamir secret sharing with Freivalds checks"),
        "receipts_verified": latent0["receipts_verified"],
        "receipts_rejected": latent0["receipts_rejected"],
        "round_trips": latent0["round_trips"],
        "wall_s": latent0["wall_s"],
        "prefill_wall_s": latent0["prefill_wall_s"],
        "decode_tok_per_s": latent0["decode_tok_per_s"],
        "decode_wall_ms": latent0["decode_wall_ms"],
        "workers_used": latent0["workers_used"],
        "pieces": latent0["pieces"],
        "slices": latent0["slices"],
    })
}

/// Authorized public-demo chat parameters returned after Turnstile + rate-limit + fleet checks.
pub struct UnauthChatPermit {
    pub user_id: Uuid,
    pub max_tokens: u64,
}

/// Authorize an unauthenticated OpenAI-compatible `/v1/chat/completions` call via Cloudflare
/// Turnstile (`X-Turnstile-Token` header or `turnstile_token` body field), enforcing per-IP
/// limits, global demo concurrency, prompt length, and public fleet readiness.
pub async fn authorize_unauthenticated_chat(
    state: &AppState,
    peer: std::net::SocketAddr,
    headers: &HeaderMap,
    total_prompt_chars: usize,
    body_turnstile_token: Option<&str>,
    requested_max_tokens: Option<u64>,
) -> Result<UnauthChatPermit, ApiError> {
    let cfg = DemoConfig::from_env();
    if !cfg.is_enabled() {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "Unauthenticated access to /v1/chat/completions requires Cloudflare Turnstile, which is not configured yet on this server. Sign in or provide a Bearer API token.".into(),
        ));
    }
    if total_prompt_chars == 0 {
        return Err(ApiError::bad("prompt must not be empty"));
    }
    if total_prompt_chars > cfg.max_prompt_chars {
        return Err(ApiError::bad(&format!(
            "Unauthenticated prompt exceeds maximum length of {} characters. Sign in for full-length prompts.",
            cfg.max_prompt_chars
        )));
    }
    let ip = demo_client_ip(peer, headers);

    // 1. Per-IP rate limits BEFORE spending Turnstile/inference resources.
    let burst = bump_demo_rate(state, &format!("latent0:demo:min:{ip}"), 60).await?;
    if burst > cfg.ip_per_min {
        return Err(ApiError::rate_limited(
            "Too many unauthenticated prompts in one minute. Please wait a moment and try again.",
        ));
    }
    let hourly = bump_demo_rate(state, &format!("latent0:demo:hr:{ip}"), 3600).await?;
    if hourly > cfg.ip_per_hour {
        return Err(ApiError::rate_limited(&format!(
            "Hourly public demo limit reached ({}/hr per IP). Sign in with free starter credits or run `latent0 run` locally.",
            cfg.ip_per_hour
        )));
    }

    // 2. Verify Cloudflare Turnstile server-side (header or JSON field; fail closed).
    let token = body_turnstile_token
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            headers
                .get("x-turnstile-token")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_default();
    if let Some(secret) = cfg.secret_key.as_deref() {
        verify_turnstile(secret, token, &ip, &cfg.allowed_hostnames).await?;
    } else if !cfg.allow_unverified_dev {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "Cloudflare Turnstile secret is not configured.".into(),
        ));
    }

    // 3. Fast-fail if no public worker quorum is online so visitors never hang on an empty fleet.
    let online_ops = count_online_public_operators(state).await?;
    if online_ops < 2 {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "No public worker quorum is online right now ({online_ops} operator{} available; need at least 2, or 4 for t=2 distributed Freivalds). Connect a node with `latent0 contribute --public` to bring the live network online.",
                if online_ops == 1 { "" } else { "s" }
            ),
        ));
    }

    // 4. Global demo concurrency cap so unauthenticated tests cannot starve logged-in traffic.
    // Allow a small FIFO queue so visitors wait for a free slot instead of failing immediately.
    let active_demo: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM tasks WHERE user_id=$1 AND kind='chat.completion' AND status IN ('queued','processing')",
    )
    .bind(DEMO_USER_ID)
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;
    if active_demo >= cfg.max_active_tasks.saturating_mul(4).max(4) {
        return Err(ApiError::rate_limited(
            "Public test queue is currently full. Please retry in a moment.",
        ));
    }

    // 5. Ensure dedicated demo user exists.
    sqlx::query("INSERT INTO users(id) VALUES($1) ON CONFLICT (id) DO NOTHING")
        .bind(DEMO_USER_ID)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;

    let max_tokens = requested_max_tokens
        .unwrap_or(48)
        .clamp(1, cfg.max_tokens as u64);
    Ok(UnauthChatPermit {
        user_id: DEMO_USER_ID,
        max_tokens,
    })
}

/// Resolved pool target for an authenticated `/v1/chat/completions` request.
pub struct ResolvedChatPool {
    pub pool_id: Option<Uuid>,
    pub pool_slug: String,
    pub public_only: bool,
}

/// Validate a logged-in user's requested `pool` slug (from body or `X-Latent0-Pool` header).
/// - `"public"` routes strictly to public-serving workers.
/// - Any other slug must exist and be owned by or shared with `user_id` via `pool_members`.
pub async fn resolve_chat_pool(
    state: &AppState,
    user_id: Uuid,
    requested: Option<&str>,
) -> Result<Option<ResolvedChatPool>, ApiError> {
    let Some(raw) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let slug = raw.to_ascii_lowercase();
    if slug == "public" {
        let online_ops = count_online_public_operators(state).await?;
        if online_ops < 2 {
            return Err(ApiError(
                StatusCode::SERVICE_UNAVAILABLE,
                format!(
                    "Public network has {online_ops} online operator{} right now (need at least 2). Connect a worker with `latent0 contribute --public` or select one of your own pools.",
                    if online_ops == 1 { "" } else { "s" }
                ),
            ));
        }
        return Ok(Some(ResolvedChatPool {
            pool_id: Some(crate::platform::PUBLIC_POOL_ID),
            pool_slug: "public".into(),
            public_only: true,
        }));
    }

    let row = sqlx::query(
        "SELECT p.id, p.slug, p.kind, p.routing_policy
         FROM pools p
         WHERE lower(p.slug) = $1
           AND (
               p.kind = 'public'
               OR p.owner_user_id = $2
               OR EXISTS (SELECT 1 FROM pool_members m WHERE m.pool_id = p.id AND m.user_id = $2)
           )
         LIMIT 1",
    )
    .bind(&slug)
    .bind(user_id)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let Some(row) = row else {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            format!("Pool {raw:?} not found or you do not have access to it."),
        ));
    };
    use sqlx::Row;
    let pool_id: Uuid = row.get("id");
    let canonical_slug: String = row.get("slug");
    let kind: String = row.get("kind");
    let routing_policy: Value = row.get("routing_policy");
    let allows_public_overflow = routing_policy
        .get("public_network_enabled")
        .and_then(|v| v.as_bool())
        .unwrap_or(kind == "personal");
    if kind == "public" || pool_id == crate::platform::PUBLIC_POOL_ID {
        return Ok(Some(ResolvedChatPool {
            pool_id: Some(crate::platform::PUBLIC_POOL_ID),
            pool_slug: canonical_slug,
            public_only: true,
        }));
    }

    // Fast-fail ONLY if this private pool has < 2 distinct ONLINE operators (busy workers still
    // count as online so prompts wait cleanly in the FIFO queue until a slot frees up).
    let pool_ops: i64 = sqlx::query_scalar(
        "SELECT count(DISTINCT w.user_id::text || ':' || COALESCE(
            (SELECT 'operator:'||substr(c.v,10) FROM jsonb_array_elements_text(w.capabilities) WITH ORDINALITY AS c(v,n)
             WHERE c.v LIKE 'operator:_%' AND octet_length(c.v) <= 137 ORDER BY c.n LIMIT 1),
            'worker:'||w.id))
         FROM workers w
         WHERE (
             w.home_pool_id = $1
             OR EXISTS (
                 SELECT 1 FROM worker_pool_authorizations a
                 WHERE a.worker_id = w.id AND a.target_pool_id = $1 AND a.enabled = true
             )
         )
           AND w.state IN ('online','available','busy')
           AND w.last_seen_at > now() - interval '20 seconds'",
    )
    .bind(pool_id)
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;
    if pool_ops < 2 {
        let public_ops = if allows_public_overflow {
            count_online_public_operators(state).await?
        } else {
            0
        };
        if public_ops < 2 {
            return Err(ApiError(
                StatusCode::SERVICE_UNAVAILABLE,
                format!(
                    "Pool \"{canonical_slug}\" currently has {pool_ops} online operator{} (need at least 2 to run secret-shared inference). Connect workers to this pool or switch to Public Network.",
                    if pool_ops == 1 { "" } else { "s" }
                ),
            ));
        }
    }

    Ok(Some(ResolvedChatPool {
        pool_id: Some(pool_id),
        pool_slug: canonical_slug,
        public_only: false,
    }))
}

async fn count_online_public_operators(state: &AppState) -> Result<i64, ApiError> {
    let n: i64 = sqlx::query_scalar(
        "SELECT count(DISTINCT w.user_id::text || ':' || COALESCE(
            (SELECT 'operator:'||substr(c.v,10) FROM jsonb_array_elements_text(w.capabilities) WITH ORDINALITY AS c(v,n)
             WHERE c.v LIKE 'operator:_%' AND octet_length(c.v) <= 137 ORDER BY c.n LIMIT 1),
            'worker:'||w.id))
         FROM workers w
         WHERE (w.capabilities ? 'pool:network')
           AND (w.home_pool_id IS NULL OR EXISTS (
               SELECT 1 FROM pools hp WHERE hp.id=w.home_pool_id
                 AND (hp.kind='public' OR COALESCE((hp.contribution_policy->>'allow_public_serving')::boolean, false)=true)
           ))
           AND w.state IN ('online','available','busy')
           AND w.last_seen_at > now() - interval '20 seconds'",
    )
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;
    Ok(n)
}

async fn bump_demo_rate(state: &AppState, key: &str, window_s: i64) -> Result<i64, ApiError> {
    let mut c = state
        .redis
        .get_multiplexed_async_connection()
        .await
        .map_err(ApiError::internal)?;
    let n: i64 = redis::cmd("EVAL")
        .arg("local n=redis.call('INCR',KEYS[1]); if redis.call('TTL',KEYS[1])<0 then redis.call('EXPIRE',KEYS[1],ARGV[1]) end; return n")
        .arg(1)
        .arg(key)
        .arg(window_s)
        .query_async(&mut c)
        .await
        .map_err(ApiError::internal)?;
    Ok(n)
}

/// `GET /v1/public/demo/config`: public configuration for the website Turnstile prompt tester.
pub async fn config(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let cfg = DemoConfig::from_env();
    let models = api_models();
    let online_ops = count_online_public_operators(&state).await.unwrap_or(0);
    let reason = if cfg.is_enabled() {
        Value::Null
    } else {
        json!("turnstile_not_configured")
    };
    Ok(Json(json!({
        "enabled": cfg.is_enabled(),
        "reason": reason,
        "turnstile_required": !cfg.allow_unverified_dev || cfg.turnstile_configured(),
        "turnstile_site_key": cfg.site_key,
        "max_prompt_chars": cfg.max_prompt_chars,
        "max_tokens": cfg.max_tokens,
        "rate_limit_per_ip_per_hour": cfg.ip_per_hour,
        "max_concurrent": cfg.max_active_tasks,
        "models": models,
        "default_model": models.first().cloned(),
        "online_operators": online_ops,
        "fleet_ready": online_ops >= 2,
    })))
}

/// `POST /v1/public/demo/prompt`: Turnstile-verified public prompt test streamed as SSE over the
/// real distributed Latent0 network.
pub async fn run_prompt(
    State(state): State<AppState>,
    ConnectInfo(peer): ConnectInfo<std::net::SocketAddr>,
    headers: HeaderMap,
    Json(body): Json<DemoPromptRequest>,
) -> Result<Response, ApiError> {
    let cfg = DemoConfig::from_env();
    if !cfg.is_enabled() {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "Public prompt tester is waiting for Cloudflare Turnstile configuration on this server.".into(),
        ));
    }

    let prompt = validate_prompt(&body.prompt, cfg.max_prompt_chars)?;
    let Some(model) = resolve_model(body.model.as_deref()) else {
        return Err(ApiError::bad("unsupported model"));
    };
    let max_tokens = body.max_tokens.unwrap_or(48).clamp(1, cfg.max_tokens);
    let ip = demo_client_ip(peer, &headers);

    // 1. Check per-IP rate limits BEFORE spending Turnstile/inference resources.
    let burst = bump_demo_rate(&state, &format!("latent0:demo:min:{ip}"), 60).await?;
    if burst > cfg.ip_per_min {
        return Err(ApiError::rate_limited(
            "Too many test prompts in one minute. Please wait a moment and try again.",
        ));
    }
    let hourly = bump_demo_rate(&state, &format!("latent0:demo:hr:{ip}"), 3600).await?;
    if hourly > cfg.ip_per_hour {
        return Err(ApiError::rate_limited(&format!(
            "Hourly public demo limit reached ({}/hr per IP). Sign in with free starter credits or run `latent0 run` locally.",
            cfg.ip_per_hour
        )));
    }

    // 2. Verify Cloudflare Turnstile server-side (fail closed when secret key is configured).
    if let Some(secret) = cfg.secret_key.as_deref() {
        let token = body.turnstile_token.as_deref().unwrap_or_default();
        verify_turnstile(secret, token, &ip, &cfg.allowed_hostnames).await?;
    } else if !cfg.allow_unverified_dev {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "Cloudflare Turnstile secret is not configured.".into(),
        ));
    }

    // 3. Fast-fail if no public worker quorum is online so visitors never wait on an empty fleet.
    let online_ops = count_online_public_operators(&state).await?;
    if online_ops < 2 {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "No public worker quorum is online right now ({online_ops} operator{} available; need at least 2, or 4 for t=2 distributed Freivalds). Connect a node with `latent0 contribute --public` to bring the live network online.",
                if online_ops == 1 { "" } else { "s" }
            ),
        ));
    }

    // 4. Enforce global demo concurrency cap so public tests cannot starve authenticated traffic.
    let active_demo: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM tasks WHERE user_id=$1 AND kind='chat.completion' AND status IN ('queued','processing')",
    )
    .bind(DEMO_USER_ID)
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;
    if active_demo >= cfg.max_active_tasks {
        return Err(ApiError::rate_limited(
            "Public test queue is currently busy serving other visitors. Please retry in a few seconds.",
        ));
    }

    // 5. Ensure dedicated demo system user exists and enqueue a real verified chat.completion task.
    sqlx::query("INSERT INTO users(id) VALUES($1) ON CONFLICT (id) DO NOTHING")
        .bind(DEMO_USER_ID)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;

    let payload = json!({
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a concise, helpful AI assistant running on the Latent0 verified distributed inference network. Answer clearly in 1–3 sentences."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "stream": true,
        "demo": true
    });

    let task_id = Uuid::new_v4();
    let mut pubsub = state
        .redis
        .get_async_pubsub()
        .await
        .map_err(ApiError::internal)?;
    pubsub
        .subscribe(stream_channel(task_id))
        .await
        .map_err(ApiError::internal)?;

    let _ = enqueue_task(
        &state,
        DEMO_USER_ID,
        Some(task_id),
        "chat.completion".into(),
        payload,
    )
    .await?;

    Ok(demo_sse(pubsub, model).into_response())
}

fn demo_sse(
    pubsub: redis::aio::PubSub,
    model: String,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct StreamState {
        messages: redis::aio::PubSubStream,
        model: String,
        sent_start: bool,
        finished: bool,
    }
    let state = StreamState {
        messages: pubsub.into_on_message(),
        model,
        sent_start: false,
        finished: false,
    };
    let events = futures_util::stream::unfold(state, |mut state| async move {
        if state.finished {
            return None;
        }
        if !state.sent_start {
            state.sent_start = true;
            return Some((
                Event::default().data(
                    json!({"type":"status","phase":"scheduled","model":state.model}).to_string(),
                ),
                state,
            ));
        }
        loop {
            let message = match tokio::time::timeout(
                Duration::from_secs(180),
                state.messages.next(),
            )
            .await
            {
                Ok(Some(m)) => m,
                Ok(None) => {
                    return None;
                }
                Err(_) => {
                    state.finished = true;
                    return Some((
                        Event::default().data(
                            json!({"type":"error","message":"Live network test timed out waiting for workers."}).to_string(),
                        ),
                        state,
                    ));
                }
            };
            let payload = match message.get_payload::<String>() {
                Ok(p) => p,
                Err(_) => continue,
            };
            let event: Value = match serde_json::from_str(&payload) {
                Ok(v) => v,
                Err(_) => continue,
            };
            match event["type"].as_str() {
                Some("token") => {
                    if let Some(text) = event["text"].as_str() {
                        return Some((
                            Event::default()
                                .data(json!({"type":"token","text":text}).to_string()),
                            state,
                        ));
                    }
                }
                Some("done") => {
                    state.finished = true;
                    return Some((
                        Event::default().data(
                            json!({
                                "type": "done",
                                "model": state.model,
                                "finish_reason": event["finish_reason"],
                                "usage": event["usage"],
                                "verification": sanitize_verification_meta(&event["latent0"]),
                            })
                            .to_string(),
                        ),
                        state,
                    ));
                }
                Some("error") => {
                    state.finished = true;
                    let msg = event["message"]
                        .as_str()
                        .unwrap_or("Verified inference failed");
                    return Some((
                        Event::default()
                            .data(json!({"type":"error","message":msg}).to_string()),
                        state,
                    ));
                }
                _ => continue,
            }
        }
    });
    Sse::new(events.map(Ok)).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turnstile_response_enforces_success_and_optional_hostname() {
        assert!(evaluate_turnstile_response(&json!({"success": true, "hostname": "latent0.com"}), &[]).is_ok());
        assert!(evaluate_turnstile_response(
            &json!({"success": true, "hostname": "latent0.com"}),
            &["latent0.com".into(), "www.latent0.com".into()]
        )
        .is_ok());
        assert!(evaluate_turnstile_response(
            &json!({"success": true, "hostname": "evil.example"}),
            &["latent0.com".into()]
        )
        .is_err());
        let err = evaluate_turnstile_response(
            &json!({"success": false, "error-codes": ["timeout-or-duplicate"]}),
            &[],
        )
        .unwrap_err();
        assert!(err.contains("timeout-or-duplicate"));
    }

    #[test]
    fn sanitize_verification_strips_raw_report_and_worker_ids() {
        let raw = json!({
            "task_id": "abc",
            "verified": true,
            "privacy_model": "Shamir secret sharing with Freivalds checks",
            "receipts_verified": 4500,
            "receipts_rejected": 0,
            "round_trips": 62,
            "wall_s": 7.5,
            "prefill_wall_s": 0.3,
            "decode_tok_per_s": 7.01,
            "decode_wall_ms": 4200,
            "workers_used": 4,
            "pieces": 1,
            "slices": 1,
            "report": {
                "workers": [{"worker_id": "secret-alice-box", "endpoint_url": "ws://10.0.0.5:9000"}]
            }
        });
        let clean = sanitize_verification_meta(&raw);
        let s = clean.to_string();
        assert!(!s.contains("secret-alice-box"));
        assert!(!s.contains("10.0.0.5"));
        assert!(clean.get("report").is_none());
        assert_eq!(clean["verified"], true);
        assert_eq!(clean["receipts_verified"], 4500);
        assert_eq!(clean["workers_used"], 4);
    }

    #[test]
    fn validate_demo_prompt_enforces_bounds_and_control_chars() {
        assert!(validate_prompt("   ", 500).is_err());
        assert!(validate_prompt(&"a".repeat(501), 500).is_err());
        assert!(validate_prompt("hello\x00world", 500).is_err());
        assert_eq!(
            validate_prompt("  What is the capital of Finland?\n", 500).ok().as_deref(),
            Some("What is the capital of Finland?")
        );
    }
}
