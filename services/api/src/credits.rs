//! Credits, scoped tokens and client-run private inference sessions.
//!
//! The private client runs on the user's device (CLI, desktop, SDK). The API never sees the
//! prompt: it only learns the model, a token-count estimate, the session's worker assignment
//! and, at settlement, token counts plus per-worker verified reply counts.
//!
//! Flow (see docs/CREDITS_AND_SDK.md):
//! 1. `POST /v1/sessions`: quote, atomically reserve credits (402 if not enough), schedule an
//!    operator-distinct quorum from the network pool, return endpoints (+ relay tickets).
//! 2. The client runs the verified secret-sharing session directly with those workers.
//! 3. `POST /v1/sessions/{id}/settle`: charge the actual cost (≤ the reservation), release the
//!    rest, and pay the workers that served client-verified replies (80% of the charge; the
//!    rest is the network fee). Unsettled sessions expire after their lease and are released.
//!
//! Earning is a transfer from a paying requester to workers in proportion to verified work:
//! credits are never minted for being online, and a client that lies in its settlement can
//! only move its own reserved credits (it cannot inflate its balance).

use crate::{ApiError, AppState, Principal, authenticate, operator_label, threshold_for_shares};
use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};
use sqlx::Row;
use uuid::Uuid;

/// Extra weight (percent) on the paid replies of the anchor party's workers: the critical-path
/// party whose round trip sets the user's speed (`scheduler::Role::Anchor`). Paid out of the
/// same worker pool (the user's charge does not change), so it rewards fast, nearby volunteers
/// at the expense of the seed parties, whose latency precompute hides.
/// `LATENT0_ANCHOR_BONUS_PCT`, default 25, 0..=200.
pub fn anchor_bonus_percent() -> i64 {
    std::env::var("LATENT0_ANCHOR_BONUS_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(25).clamp(0, 200)
}

/// Share of a settled charge paid to the workers (the rest is the network fee), percent.
pub fn worker_share_percent() -> i64 {
    std::env::var("LATENT0_WORKER_SHARE_PERCENT").ok().and_then(|v| v.parse().ok()).unwrap_or(80).clamp(0, 100)
}

/// Credits granted once to a new account (default 0: earn by contributing or buy).
pub fn signup_grant() -> i64 {
    std::env::var("LATENT0_SIGNUP_GRANT_CREDITS").ok().and_then(|v| v.parse().ok()).unwrap_or(0).max(0)
}

/// A region is used for placement only if it has this many times `shares` independent operators.
const REGION_POOL_FACTOR: usize = 3;

/// Unsettled sessions a user may have expire in 24 h before new sessions are refused.
const MAX_UNSETTLED_PER_DAY: i64 = 5;
/// Session lease: reservations and worker slots are held at most this long.
const SESSION_LEASE_S: i64 = 3600;

/// How long a session holds its workers without a renewal from the client
/// (`POST /v1/sessions/{id}/renew`, every ~45 s while generating). A client that dies stops
/// renewing and its workers return to the pool within this time (the credit reservation keeps
/// its own, longer lease for settlement). `LATENT0_WORKER_LEASE_S` (30..3600, default 180).
fn worker_lease_s() -> i64 {
    std::env::var("LATENT0_WORKER_LEASE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(180).clamp(30, 3600)
}

/// Price in milli-credits per (prompt token, completion token) by model size class.
/// `LATENT0_PRICE_MILLI="prompt,completion"` overrides it for every model (tests, operators).
pub fn price_milli(model: &str) -> (i64, i64) {
    if let Some((p, c)) = std::env::var("LATENT0_PRICE_MILLI").ok().and_then(|v| {
        let (a, b) = v.split_once(',')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    }) {
        return (p, c);
    }
    let m = model.to_ascii_lowercase();
    let size = |tags: &[&str]| tags.iter().any(|t| m.contains(t));
    if size(&["135m", "360m"]) {
        (50, 200)
    } else if size(&["0.5b", "500m"]) {
        (100, 400)
    } else if size(&["1.5b", "1.7b"]) {
        (250, 1000)
    } else if size(&["3b"]) {
        (500, 2000)
    } else {
        (1000, 4000)
    }
}

/// Credits for a token count (rounded up; at least 1 for any work).
pub fn cost(model: &str, prompt_tokens: i64, completion_tokens: i64) -> i64 {
    let (p, c) = price_milli(model);
    let milli = prompt_tokens.max(0) * p + completion_tokens.max(0) * c;
    ((milli + 999) / 1000).max(1)
}

/// Authenticate a principal that may use `scope` ("inference" | "contribute"): user tokens,
/// legacy kinds (api = inference, contributor = contribute) or scoped tokens.
pub async fn authenticate_scope(state: &AppState, headers: &HeaderMap, scope: &str) -> Result<Principal, ApiError> {
    let legacy = match scope {
        "inference" => "api",
        "contribute" => "contributor",
        _ => return Err(ApiError::bad("unknown scope")),
    };
    // a login token has every scope (effective_scopes), so the scope alone decides
    authenticate(state, headers, &[legacy]).await
}

pub async fn balance_of(db: &sqlx::PgPool, user: Uuid) -> Result<(i64, i64), ApiError> {
    let row = sqlx::query(
        "SELECT COALESCE((SELECT SUM(amount) FROM credit_ledger WHERE user_id=$1),0)::bigint AS balance,
                COALESCE((SELECT SUM(reserved) FROM inference_sessions WHERE user_id=$1 AND ((state='reserved' AND expires_at > now()) OR state='settling')),0)::bigint AS held",
    )
    .bind(user)
    .fetch_one(db)
    .await
    .map_err(ApiError::internal)?;
    Ok((row.get("balance"), row.get("held")))
}

/// `GET /v1/credits`: balance, held reservations, available, totals and recent entries.
pub async fn get_credits(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let p = match authenticate_scope(&state, &headers, "inference").await {
        Ok(p) => p,
        Err(_) => authenticate_scope(&state, &headers, "contribute").await?,
    };
    let (balance, held) = balance_of(&state.db, p.user_id).await?;
    let totals = sqlx::query(
        "SELECT COALESCE(SUM(amount) FILTER (WHERE kind='earn'),0)::bigint AS earned,
                COALESCE(-SUM(amount) FILTER (WHERE kind='charge'),0)::bigint AS spent,
                COALESCE(SUM(amount) FILTER (WHERE kind IN ('grant','purchase','adjust')),0)::bigint AS granted,
                COUNT(*) FILTER (WHERE kind='earn')::bigint AS earn_entries
         FROM credit_ledger WHERE user_id=$1",
    )
    .bind(p.user_id)
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;
    let recent = sqlx::query("SELECT kind,amount,session_id,worker_id,note,created_at FROM credit_ledger WHERE user_id=$1 ORDER BY id DESC LIMIT 20")
        .bind(p.user_id)
        .fetch_all(&state.db)
        .await
        .map_err(ApiError::internal)?
        .into_iter()
        .map(|r| {
            json!({
                "kind": r.get::<String, _>("kind"),
                "amount": r.get::<i64, _>("amount"),
                "session_id": r.get::<Option<Uuid>, _>("session_id"),
                "worker_id": r.get::<Option<String>, _>("worker_id"),
                "note": r.get::<String, _>("note"),
                "created_at": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
            })
        })
        .collect::<Vec<_>>();
    Ok(Json(json!({
        "balance": balance,
        "held": held,
        "available": balance - held,
        "earned_total": totals.get::<i64, _>("earned"),
        "spent_total": totals.get::<i64, _>("spent"),
        "granted_total": totals.get::<i64, _>("granted"),
        "verified_payouts": totals.get::<i64, _>("earn_entries"),
        "recent": recent,
    })))
}

#[derive(Deserialize)]
pub struct QuoteRequest {
    pub model: Option<String>,
    #[serde(default)]
    pub prompt_tokens: i64,
    pub max_tokens: i64,
}

fn check_quote(q: &QuoteRequest) -> Result<String, ApiError> {
    if !(1..=4096).contains(&q.max_tokens) || !(0..=131072).contains(&q.prompt_tokens) {
        return Err(ApiError::bad("max_tokens must be 1..=4096 and prompt_tokens 0..=131072"));
    }
    crate::resolve_model(q.model.as_deref()).ok_or_else(|| ApiError::bad("unknown model"))
}

/// `POST /v1/credits/quote`: the reservation needed for a request (worst case: all
/// `max_tokens` generated). Running on your own workers / inside your own pool always costs 0 credits.
pub async fn quote(State(state): State<AppState>, headers: HeaderMap, Json(q): Json<QuoteRequest>) -> Result<Json<Value>, ApiError> {
    let p = authenticate_scope(&state, &headers, "inference").await?;
    let model = check_quote(&q)?;
    let mut reserve = cost(&model, q.prompt_tokens, q.max_tokens);
    let (balance, held) = balance_of(&state.db, p.user_id).await?;
    let available = balance - held;
    let token_pool_id: Option<Uuid> = sqlx::query_scalar("SELECT pool_id FROM tokens WHERE id=$1")
        .bind(p.token_id)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?
        .flatten();
    let own_or_pool_online: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM workers w
         WHERE (
             w.user_id=$1
             OR ($2::uuid IS NOT NULL AND (
                 w.home_pool_id=$2
                 OR EXISTS (
                     SELECT 1 FROM worker_pool_authorizations a
                     WHERE a.worker_id=w.id AND a.target_pool_id=$2 AND a.enabled=true
                 )
             ))
         )
           AND w.state IN ('online','available')
           AND w.last_seen_at > now() - interval '20 seconds'
           AND (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) < w.session_slots",
    )
    .bind(p.user_id)
    .bind(token_pool_id)
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;
    if own_or_pool_online >= 2 {
        reserve = 0;
    }
    let (pm, cm) = price_milli(&model);
    Ok(Json(json!({
        "model": model,
        "reserve": reserve,
        "available": available,
        "sufficient": available >= reserve,
        "own_pool_free": own_or_pool_online >= 2,
        "price": {"prompt_milli_credits_per_token": pm, "completion_milli_credits_per_token": cm},
    })))
}

#[derive(Deserialize)]
pub struct ScopedTokenRequest {
    pub label: String,
    pub scopes: Vec<String>,
}

/// Token permissions. A login token (kind `user`) has all three; a scoped token has the ones
/// it was created with:
/// * `account`: manage the account (tokens, devices, workers, payout, profile),
/// * `inference`: run private inference (quote, sessions, settle, balance, usage, models),
/// * `contribute`: contribute compute (register workers, heartbeats, relay tickets, usage reports).
pub const SCOPES: [&str; 3] = ["account", "inference", "contribute"];

/// `POST /v1/tokens`: a token with any combination of `account`, `inference` and `contribute`
/// (needs a login token or an `account` token).
pub async fn create_scoped_token(State(state): State<AppState>, headers: HeaderMap, Json(body): Json<ScopedTokenRequest>) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let label = crate::checked_label(body.label)?;
    let mut scopes: Vec<String> = Vec::new();
    for s in body.scopes {
        let s = s.trim().to_ascii_lowercase();
        if !SCOPES.contains(&s.as_str()) {
            return Err(ApiError::bad("scopes must be account, inference and/or contribute"));
        }
        if !scopes.contains(&s) {
            scopes.push(s);
        }
    }
    if scopes.is_empty() {
        return Err(ApiError::bad("at least one scope is required"));
    }
    scopes.sort();
    // kind `scoped`: permissions come from the scopes alone (authenticate())
    let token_id = Uuid::new_v4();
    let token = crate::random_token("scoped");
    sqlx::query("INSERT INTO tokens (id,user_id,kind,label,token_hash,scopes) VALUES ($1,$2,'scoped',$3,$4,$5)")
        .bind(token_id)
        .bind(p.user_id)
        .bind(&label)
        .bind(crate::hash_token(&token).to_vec())
        .bind(&scopes)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    Ok(Json(json!({"token_id": token_id, "token": token, "label": label, "scopes": scopes})))
}

/// `GET /v1/tokens` (account): this account's live tokens (never the secrets).
pub async fn list_tokens(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let rows = sqlx::query("SELECT id,kind,label,scopes,created_at FROM tokens WHERE user_id=$1 AND revoked_at IS NULL ORDER BY created_at")
        .bind(p.user_id)
        .fetch_all(&state.db)
        .await
        .map_err(ApiError::internal)?;
    let data: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let kind: String = r.get("kind");
            json!({
                "token_id": r.get::<Uuid, _>("id"),
                "label": r.get::<String, _>("label"),
                "scopes": effective_scopes(&kind, &r.get::<Vec<String>, _>("scopes")),
                "created_at": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
                "current": r.get::<Uuid, _>("id") == p.token_id,
            })
        })
        .collect();
    Ok(Json(json!({"data": data})))
}

/// `DELETE /v1/tokens/{id}` (account): revoke one of this account's tokens.
pub async fn delete_token(State(state): State<AppState>, Path(id): Path<Uuid>, headers: HeaderMap) -> Result<StatusCode, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    let n = sqlx::query("UPDATE tokens SET revoked_at=now() WHERE id=$1 AND user_id=$2 AND revoked_at IS NULL")
        .bind(id)
        .bind(p.user_id)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?
        .rows_affected();
    if n == 0 {
        return Err(ApiError::not_found());
    }
    Ok(StatusCode::NO_CONTENT)
}

/// What a token may do: login tokens everything; legacy kinds their implied scope plus any
/// stored scopes; `scoped` tokens exactly their scopes.
pub fn effective_scopes(kind: &str, stored: &[String]) -> Vec<String> {
    let mut s: Vec<String> = match kind {
        "user" => SCOPES.iter().map(|x| x.to_string()).collect(),
        "api" => vec!["inference".into()],
        "contributor" => vec!["contribute".into()],
        _ => Vec::new(),
    };
    for x in stored {
        if SCOPES.contains(&x.as_str()) && !s.contains(x) {
            s.push(x.clone());
        }
    }
    s.sort();
    s
}

#[derive(Deserialize)]
pub struct GrantRequest {
    pub user_id: Uuid,
    pub amount: i64,
    #[serde(default)]
    pub note: String,
}

/// `POST /v1/admin/credits/grant` (administrators only): add credits (purchases are out of scope).
pub async fn admin_grant(State(state): State<AppState>, headers: HeaderMap, Json(body): Json<GrantRequest>) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    if !crate::is_admin(p.user_id) {
        return Err(ApiError(StatusCode::FORBIDDEN, "administrator only".into()));
    }
    if body.amount == 0 || body.amount.abs() > 1_000_000_000 {
        return Err(ApiError::bad("amount out of range"));
    }
    let kind = if body.amount > 0 { "grant" } else { "adjust" };
    sqlx::query("INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES($1,$2,$3,$4)")
        .bind(body.user_id)
        .bind(kind)
        .bind(body.amount)
        .bind(format!("admin {}: {}", p.user_id, body.note.chars().take(200).collect::<String>()))
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    let (balance, held) = balance_of(&state.db, body.user_id).await?;
    Ok(Json(json!({"user_id": body.user_id, "balance": balance, "available": balance - held})))
}

#[derive(Deserialize)]
pub struct SessionRequest {
    pub model: Option<String>,
    #[serde(default)]
    pub prompt_tokens: i64,
    pub max_tokens: i64,
    /// Shamir shares (default 3, threshold 2): 2..=5.
    pub shares: Option<usize>,
    /// MB slicing: cells per party (each holds ~1/slices of the model's rows), 1..=8
    pub slices: Option<usize>,
    /// requester's network region: prefer a quorum of workers advertising `region:<r>`
    pub region: Option<String>,
    /// S8: when the online workers cannot hold the model in RAM, place pieces larger than a
    /// worker's RAM on its disk cache (slower: the excess is read from disk every token).
    /// Default true; false = RAM-only placements (503 if none).
    #[serde(default)]
    pub allow_swap: Option<bool>,
    /// Largest cell (one piece × one row slice of one party) a node is given, in bytes. When the
    /// model does not fit the workers' RAM (or slices are requested), the model is cut into
    /// pieces × slices of at most this size (default `LATENT0_API_MAX_CELL_BYTES` or 1 GiB);
    /// the slices of a piece run on different nodes of a party at the same time.
    #[serde(default)]
    pub max_cell_bytes: Option<u64>,
    /// Client verification mode (`auto` | `distributed` | `centralized`).
    /// When `auto` (default) and >= 4 independent operators are online, the scheduler prefers
    /// `shares = 4` (`t = 2, n = 4`) so lightweight clients run distributed Freivalds + 3-party
    /// DPF-PIR without lowering collusion threshold `t`. When `distributed`, fails closed if
    /// fewer than `t + 2` independent operators can be scheduled.
    #[serde(default)]
    pub verify_mode: Option<String>,
}

/// `POST /v1/sessions`: reserve credits and schedule a verified worker quorum from the network
/// pool for a client that runs on the user's own device.
pub async fn create_session(State(state): State<AppState>, headers: HeaderMap, Json(req): Json<SessionRequest>) -> Result<(StatusCode, Json<Value>), ApiError> {
    let p = authenticate_scope(&state, &headers, "inference").await?;
    let model = check_quote(&QuoteRequest { model: req.model.clone(), prompt_tokens: req.prompt_tokens, max_tokens: req.max_tokens })?;
    let requested_shares = req.shares;
    let mut shares = requested_shares.unwrap_or(3);
    if !(1..=5).contains(&shares) {
        return Err(ApiError::bad("shares must be 1..=5"));
    }
    let mut reserve = cost(&model, req.prompt_tokens, req.max_tokens);
    let session_id = Uuid::new_v4();
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    // one reservation at a time per user: lock the user row
    sqlx::query("SELECT id FROM users WHERE id=$1 FOR UPDATE").bind(p.user_id).execute(&mut *tx).await.map_err(ApiError::internal)?;
    let unsettled: i64 = sqlx::query_scalar("SELECT count(*) FROM inference_sessions WHERE user_id=$1 AND state='expired' AND created_at > now() - interval '24 hours'")
        .bind(p.user_id)
        .fetch_one(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    if unsettled >= MAX_UNSETTLED_PER_DAY {
        return Err(ApiError(StatusCode::TOO_MANY_REQUESTS, "too many unsettled sessions in the last 24 hours".into()));
    }
    let row = sqlx::query(
        "SELECT COALESCE((SELECT SUM(amount) FROM credit_ledger WHERE user_id=$1),0)::bigint AS balance,
                COALESCE((SELECT SUM(reserved) FROM inference_sessions WHERE user_id=$1 AND ((state='reserved' AND expires_at > now()) OR state='settling')),0)::bigint AS held",
    )
    .bind(p.user_id)
    .fetch_one(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    let available = row.get::<i64, _>("balance") - row.get::<i64, _>("held");
    let token_pool_id: Option<Uuid> = sqlx::query_scalar("SELECT pool_id FROM tokens WHERE id=$1")
        .bind(p.token_id)
        .fetch_optional(&mut *tx)
        .await
        .map_err(ApiError::internal)?
        .flatten();
    // Pools themselves dictate whether inference requests using that pool's API key may go out
    // to the Public Latent0 Network (`routing_policy.public_network_enabled`). Unscoped user/API
    // keys default to public network allowed.
    let (pool_slug_opt, pool_allows_public_outbound): (Option<String>, bool) = match token_pool_id {
        Some(pid) => {
            let row = sqlx::query(
                "SELECT slug, kind, COALESCE((routing_policy->>'public_network_enabled')::boolean, false) AS pub_out
                 FROM pools WHERE id=$1",
            )
            .bind(pid)
            .fetch_optional(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
            match row {
                Some(r) => {
                    let slug: String = r.get("slug");
                    let kind: String = r.get("kind");
                    let pub_out: bool = kind == "public" || r.get::<bool, _>("pub_out");
                    (Some(slug), pub_out)
                }
                None => (None, false),
            }
        }
        None => (None, true),
    };
    // Own-pool / own-worker 0-credit path: running on your own workers or inside your own pool
    // NEVER consumes credits and NEVER earns credits (credits are strictly for serving public requests).
    let own_only_zero_credit = available < reserve || !pool_allows_public_outbound;
    // Candidate pool:
    // - the requester's own workers (when unscoped or matching pool),
    // - workers authorized for the token's pool,
    // - plus external public-network workers ONLY when BOTH:
    //   (1) the requesting pool allows outbound public inference (`$5 = true`), AND
    //   (2) the worker advertises `pool:network` AND its home pool allows public serving.
    // Other accounts' workers are one operator per ACCOUNT (self-declared labels are ignored),
    // so one account never holds two share slots of a job. Quarantined workers are excluded.
    let rows = sqlx::query(
        "SELECT w.id,w.user_id,w.home_pool_id,w.endpoint_url,w.public_key,w.capabilities,
                ($3::uuid IS NOT NULL AND (
                    w.home_pool_id=$3
                    OR EXISTS (
                        SELECT 1 FROM worker_pool_authorizations a
                        WHERE a.worker_id=w.id AND a.target_pool_id=$3 AND a.enabled=true
                    )
                )) AS in_token_pool,
                COALESCE(CASE WHEN p.override_until > now() THEN p.tier_override END, p.tier, 'probation') AS tier,
                p.score AS rep_score,
                COALESCE((SELECT r.rtt_ms FROM user_worker_rtt r WHERE r.user_id=$1 AND r.worker_id=w.id AND r.updated_at > now() - interval '7 days') + COALESCE((p.profile->'per_model_compute_ms'->>$2)::float8, (p.profile->>'compute_ms')::float8, 0), (p.profile->>'relay_rtt_ms')::float8 + COALESCE((p.profile->'per_model_compute_ms'->>$2)::float8, (p.profile->>'compute_ms')::float8, 0), (p.profile->'per_region_reply_ms'->>($4::text || '|' || $2))::float8, (p.profile->'per_region_net_ms'->>$4::text)::float8 + COALESCE((p.profile->'per_model_compute_ms'->>$2)::float8, (p.profile->>'compute_ms')::float8), (p.profile->'per_model_reply_ms'->>$2)::float8, (p.profile->>'reply_ms')::float8) AS reply_ms,
                COALESCE((p.profile->'per_model_compute_ms'->>$2)::float8, (p.profile->>'compute_ms')::float8) AS compute_ms,
                (p.profile->>'reply_jitter_ms')::float8 AS jitter_ms,
                (p.profile->>'load_s')::float8 AS load_s,
                (p.profile->>'bw_mbps')::float8 AS bw_mbps,
                (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id)::float8 / GREATEST(w.session_slots,1) AS load,
                GREATEST(w.session_slots - (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id), 0)::int8 AS free_slots,
                COALESCE((SELECT array_agg(DISTINCT c.piece_start::text||':'||c.piece_end::text) FROM worker_model_cache c WHERE c.worker_id=w.id AND c.model=$2 AND ($6::text IS NULL OR c.model_digest=$6) AND c.loaded_at > now() - interval '30 days'),'{}'::text[]) AS warm
         FROM workers w LEFT JOIN worker_perf p ON p.worker_id=w.id
         WHERE (
             ($3::uuid IS NULL AND w.user_id=$1)
             OR ($5::boolean = true AND w.capabilities ? 'pool:network' AND (
                 w.home_pool_id IS NULL
                 OR EXISTS (
                     SELECT 1 FROM pools hp
                     WHERE hp.id = w.home_pool_id
                       AND (hp.kind = 'public' OR COALESCE((hp.contribution_policy->>'allow_public_serving')::boolean, false) = true)
                 )
             ))
             OR ($3::uuid IS NOT NULL AND (
                 w.home_pool_id=$3
                 OR EXISTS (
                     SELECT 1 FROM worker_pool_authorizations a
                     WHERE a.worker_id=w.id AND a.target_pool_id=$3 AND a.enabled=true
                 )
             ))
         )
           AND w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds'
           AND (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) < w.session_slots
           AND NOT EXISTS (SELECT 1 FROM worker_perf q JOIN workers qw ON qw.id=q.worker_id WHERE (qw.id=w.id OR (w.public_key<>'' AND qw.public_key=w.public_key)) AND COALESCE(CASE WHEN q.override_until > now() THEN q.tier_override END, q.tier)='quarantined')
         ORDER BY load ASC, w.last_seen_at DESC LIMIT 256",
    )
    .bind(p.user_id)
    .bind(&model)
    .bind(token_pool_id)
    // latency as measured from the requester's region when known, else from this API's region
    .bind(req.region.as_deref().filter(|r| crate::reputation::valid_region(r)).map(str::to_owned).or_else(crate::reputation::api_region))
    .bind(pool_allows_public_outbound)
    .bind(crate::scheduler::resolve_model_digest(&model))
    .fetch_all(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    let weights = crate::reputation::Weights::from_env();
    let explore = crate::reputation::explore_claim(&session_id, &weights);
    let mut cands = Vec::new();
    let mut info: Vec<Value> = Vec::new();
    let mut info_caps: Vec<Value> = Vec::new();
    let mut own_pool_flags: Vec<bool> = Vec::new();
    for r in rows {
        let id: String = r.get("id");
        let owner: Uuid = r.get("user_id");
        let in_token_pool: bool = r.get("in_token_pool");
        let is_own_or_pool = owner == p.user_id || in_token_pool;
        if own_only_zero_credit && !is_own_or_pool {
            continue;
        }
        let caps: Value = r.get("capabilities");
        let raw_tier = crate::reputation::Tier::parse(r.get::<String, _>("tier").as_str());
        let Some(tier) = raw_tier.and_then(|t| crate::reputation::rank(t, explore)) else { continue };
        let explore_this = explore && raw_tier == Some(crate::reputation::Tier::Probation);
        let op = if is_own_or_pool { format!("own:{}", operator_label(&caps, &id)) } else { format!("user:{owner}") };
        let warm: Vec<String> = r.get("warm");
        cands.push(crate::scheduler::Cand {
            id: id.clone(),
            op,
            mem: crate::scheduler::advertised_mem(&caps),
            load: r.get::<f64, _>("load"),
            warm: warm.iter().filter_map(|w| w.split_once(':')).filter_map(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).collect(),
            tier,
            reply_ms: r.get::<Option<f64>, _>("reply_ms"),
            compute_ms: r.get::<Option<f64>, _>("compute_ms"),
            explore: explore_this,
            jitter_ms: r.get::<Option<f64>, _>("jitter_ms"),
            rep_score: r.get::<Option<f64>, _>("rep_score"),
            load_s: r.get::<Option<f64>, _>("load_s"),
            bw_mbps: r.get::<Option<f64>, _>("bw_mbps"),
            round_bytes: crate::scheduler::model_round_bytes(&model),
            slots: r.get::<i64, _>("free_slots").clamp(1, 64) as usize,
            disk: crate::scheduler::advertised_disk(&caps),
        });
        // a reachable direct address the worker advertises (`direct:ws://host:port`): the client
        // tries it before the relay (same pinned Noise key, no relay detour). Loopback and RFC1918
        // private LAN addresses are only exposed to the worker's own account / same pool so
        // remote/public clients never waste time probing unreachable private addresses.
        let is_private_direct = |d: &str| {
            let after = d.split_once("://").map(|(_, r)| r).unwrap_or("");
            let host = after.split('/').next().unwrap_or("");
            let host = host.rsplit_once(':').map_or(host, |(h, _)| h);
            host == "127.0.0.1"
                || host == "localhost"
                || host == "[::1]"
                || host.starts_with("10.")
                || host.starts_with("192.168.")
                || host.starts_with("172.16.")
                || host.starts_with("172.17.")
                || host.starts_with("172.18.")
                || host.starts_with("172.19.")
                || host.starts_with("172.2")
                || host.starts_with("172.30.")
                || host.starts_with("172.31.")
        };
        let direct = caps
            .as_array()
            .and_then(|a| a.iter().filter_map(|c| c.as_str()).find_map(|c| c.strip_prefix("direct:")))
            .filter(|d| (d.starts_with("ws://") || d.starts_with("wss://")) && d.len() <= 200)
            .filter(|d| !is_private_direct(d) || is_own_or_pool)
            .map(str::to_owned);
        let mut entry = json!({"id": id, "endpoint_url": r.get::<String, _>("endpoint_url"), "public_key": r.get::<String, _>("public_key")});
        if let Some(d) = direct {
            entry["direct_url"] = json!(d);
        }
        info.push(entry);
        info_caps.push(caps.clone());
        own_pool_flags.push(is_own_or_pool);
    }
    // Prefer own / same-pool workers exclusively whenever they can form the quorum (0 credits charged/earned).
    let own_ops_count = cands
        .iter()
        .zip(&own_pool_flags)
        .filter(|(_, own)| **own)
        .map(|(c, _)| c.op.as_str())
        .collect::<std::collections::BTreeSet<&str>>()
        .len();
    if own_ops_count >= shares.min(2) && (own_ops_count >= shares || requested_shares.is_none()) {
        let mut idx = 0usize;
        cands.retain(|_| { let k = own_pool_flags[idx]; idx += 1; k });
        let mut idx = 0usize;
        info.retain(|_| { let k = own_pool_flags[idx]; idx += 1; k });
        let mut idx = 0usize;
        info_caps.retain(|_| { let k = own_pool_flags[idx]; idx += 1; k });
        own_pool_flags.retain(|&k| k);
    }
    // Exploration reserves the anchor (and all-but-one seed parties) for established workers.
    // If the eligible pool doesn't have enough non-explore operators (e.g. a brand-new private
    // pool whose workers are all in `probation`), disable exploration so placement succeeds.
    let non_explore_ops: std::collections::BTreeSet<&str> = cands
        .iter()
        .filter(|c| !c.explore)
        .map(|c| c.op.as_str())
        .collect();
    if non_explore_ops.len() < shares.saturating_sub(1).max(1) {
        for c in &mut cands {
            c.explore = false;
        }
    }
    // If the caller did not pin an explicit share count:
    // - Upgrade default quorum to 4 independent operators (`t=2, n=4`) whenever >= 4 distinct
    //   operators are available (unless `verify_mode=centralized`), enabling zero-weight-download
    //   distributed Freivalds (`dist_fv`) + 3-party DPF-PIR without weakening `t=2` privacy.
    // - Otherwise, if only 2 distinct operators are online (and distributed verification is not
    //   strictly required), drop to 2-party additive + Freivalds rather than failing.
    let verify_mode_norm = req
        .verify_mode
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase());
    let strict_distributed = matches!(
        verify_mode_norm.as_deref(),
        Some("distributed" | "dist" | "dist_fv" | "lightweight")
    );
    let mut distinct_ops_count = cands.iter().map(|c| c.op.as_str()).collect::<std::collections::BTreeSet<&str>>().len();
    if requested_shares.is_none()
        && verify_mode_norm.as_deref() != Some("centralized")
        && distinct_ops_count >= 4
    {
        shares = 4;
    } else if requested_shares.is_none() && !strict_distributed && distinct_ops_count == 2 && shares > 2 {
        shares = 2;
    }
    if strict_distributed {
        let need_shares = requested_shares.unwrap_or(4);
        let thr = threshold_for_shares(need_shares);
        if need_shares < thr + 2 {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Err(ApiError::bad(&format!(
                "verify_mode=distributed requires shares >= threshold + 2 (got shares={need_shares}, threshold={thr}); request shares=4 (t=2) or omit shares; refusing to silently lower threshold"
            )));
        }
        shares = need_shares;
        if distinct_ops_count < shares {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Err(ApiError::unavailable(&format!(
                "verify_mode=distributed requires at least {shares} independent operators (only {distinct_ops_count} online); refusing to silently downgrade verification or collapse operators"
            )));
        }
    }
    // Single-worker own-pool mode: if only 1 worker is online AND it belongs to the requester's
    // own account or private pool, run verified 1-party execution (Freivalds + signed receipts +
    // shard LRU load/unload when RAM < model size). NEVER downgrade external/public workers to 1 party!
    if distinct_ops_count == 1 && own_ops_count == 1 && own_pool_flags.iter().all(|&own| own) && (requested_shares.is_none() || requested_shares == Some(1)) {
        shares = 1;
    } else if requested_shares == Some(1) {
        if own_ops_count == 0 {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Err(ApiError::bad("single-worker mode (shares=1) is only permitted on your own or private-pool workers"));
        }
        let mut idx = 0usize;
        cands.retain(|_| { let k = own_pool_flags[idx]; idx += 1; k });
        let mut idx = 0usize;
        info.retain(|_| { let k = own_pool_flags[idx]; idx += 1; k });
        let mut idx = 0usize;
        info_caps.retain(|_| { let k = own_pool_flags[idx]; idx += 1; k });
        own_pool_flags.retain(|&k| k);
        distinct_ops_count = cands.iter().map(|c| c.op.as_str()).collect::<std::collections::BTreeSet<&str>>().len();
        shares = 1;
    }
    if distinct_ops_count < shares.min(2) || cands.is_empty() {
        tx.rollback().await.map_err(ApiError::internal)?;
        if !pool_allows_public_outbound {
            let slug = pool_slug_opt.as_deref().unwrap_or("this pool");
            return Err(ApiError::unavailable(&format!(
                "pool '{slug}' does not allow public network inference (currently {distinct_ops_count} pool worker(s) online). Start workers in this pool with 'latent0 contribute --key <pool-key>' or enable public network routing in Pool Settings."
            )));
        }
        if available < reserve {
            return Err(ApiError(
                StatusCode::PAYMENT_REQUIRED,
                json!({"code":"insufficient_credits","available":available,"required":reserve}).to_string(),
            ));
        }
        return Err(ApiError::unavailable(&format!(
            "need at least 2 independent online workers for public verified inference, or 1 own-pool worker (currently {} online). Start workers with: latent0 contribute --public",
            distinct_ops_count
        )));
    }
    // region-aware placement: if the requester's region alone has enough independent operators
    // for every cell, schedule inside it (each round then pays the regional RTT, not the
    // cross-region one); otherwise use every region. Placement only: verification is unchanged.
    // Region tags are self-declared: a small regional pool would let a few colluding accounts
    // (all tagged with a sparse region) fill a whole quorum. So a region is used only when it
    // offers REGION_POOL_FACTOR × shares independent operators, and the global pool is the
    // fallback whenever the regional plan does not fit (review 2026-11-21, findings 1–2).
    let mut region_match = false;
    let all_cands = cands.clone();
    let all_info = info.clone();
    let all_own_pool_flags = own_pool_flags.clone();
    let slices_req = req.slices.unwrap_or(1).clamp(1, 8);
    if let Some(r) = req.region.as_deref().filter(|r| !r.is_empty() && r.len() <= 64) {
        let tag = format!("region:{r}");
        let local: Vec<usize> = (0..cands.len()).filter(|&c| info_caps[c].as_array().is_some_and(|a| a.iter().any(|v| v.as_str() == Some(&tag)))).collect();
        let ops: std::collections::BTreeSet<&str> = local.iter().map(|&c| cands[c].op.as_str()).collect();
        if ops.len() >= REGION_POOL_FACTOR * shares && local.len() >= shares * slices_req {
            let keep: std::collections::BTreeSet<usize> = local.into_iter().collect();
            let mut i = 0;
            cands.retain(|_| { let k = keep.contains(&i); i += 1; k });
            let mut i = 0;
            info.retain(|_| { let k = keep.contains(&i); i += 1; k });
            let mut i = 0;
            own_pool_flags.retain(|_| { let k = keep.contains(&i); i += 1; k });
            region_match = true;
        }
    }
    crate::scheduler::fill_unmeasured(&mut cands);
    let layer_bytes = crate::scheduler::kernel_layer_bytes(&model);
    let slices = req.slices.unwrap_or(1);
    if !(1..=8).contains(&slices) {
        return Err(ApiError::bad("slices must be 1..=8"));
    }
    // Placement. A model that fits the workers' RAM keeps the plain layer-piece plan. Otherwise
    // (or with slices / a cell cap requested) it is cut into cells = pieces × row slices of at
    // most `max_cell_bytes`; the client maps grid cell c to (piece c / slices, slice c % slices).
    let allow_swap = req.allow_swap.unwrap_or(true);
    let max_pieces = std::env::var("LATENT0_API_MAX_PIECES").ok().and_then(|v| v.parse().ok()).unwrap_or(32usize).clamp(1, 256);
    let max_cell = req
        .max_cell_bytes
        .or_else(|| std::env::var("LATENT0_API_MAX_CELL_BYTES").ok().and_then(|v| v.parse().ok()))
        .unwrap_or(1u64 << 30)
        .max(1 << 20);
    let want_cells = slices > 1 || req.max_cell_bytes.is_some();
    // (grid plan, real piece ranges, slices, bytes per grid cell)
    type Placed = (crate::scheduler::Plan, Vec<(usize, usize)>, usize, Vec<u64>);
    let plan_for = |cands: &[crate::scheduler::Cand]| -> Result<Placed, String> {
        let Some(b) = &layer_bytes else {
            let p = crate::scheduler::plan_elastic(cands, shares, &[0], Some(1), 1, allow_swap)?;
            return Ok((p.clone(), p.ranges, 1, vec![0]));
        };
        let cells = |s: Option<usize>| crate::scheduler::plan_cells(cands, shares, b, s, max_cell, allow_swap).map(|c| (c.plan, c.pieces, c.slices, c.cell_bytes));
        if want_cells {
            return cells((slices > 1).then_some(slices));
        }
        let layered = crate::scheduler::plan_elastic(cands, shares, b, None, max_pieces, allow_swap);
        match layered {
            Ok(p) if !p.swap => {
                let pb = crate::scheduler::piece_bytes(b, &p.ranges);
                Ok((p.clone(), p.ranges, 1, pb))
            }
            // swapping (or nothing fits): small cells whose slices run in parallel
            other => cells(None).or_else(|e| {
                other.map(|p| {
                    let pb = crate::scheduler::piece_bytes(b, &p.ranges);
                    (p.clone(), p.ranges, 1, pb)
                })
                .map_err(|_| e)
            }),
        }
    };
    let mut plan = plan_for(&cands);
    // regional plan did not fit (or only by swapping): fall back to the global pool
    if region_match && plan.as_ref().map_or(true, |p| p.0.swap) {
        let mut global = all_cands;
        crate::scheduler::fill_unmeasured(&mut global);
        let g = plan_for(&global);
        if g.is_ok() || plan.is_err() {
            region_match = false;
            cands = global;
            info = all_info;
            own_pool_flags = all_own_pool_flags;
            plan = g;
        }
    }
    let (plan, piece_ranges, slices, pbytes) = match plan {
        Ok(p) => p,
        Err(why) => {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Err(ApiError::unavailable(&why));
        }
    };
    // If every assigned worker is the requester's own worker or belongs to the requester's pool,
    // reserve 0 credits (own-pool inference neither spends nor earns credits).
    if plan.grid.iter().flatten().all(|&c| own_pool_flags[c]) {
        reserve = 0;
    }
    // cells per worker in this plan (several pieces of ONE party on one node, one slot each)
    let mut cells_of: std::collections::BTreeMap<usize, i64> = std::collections::BTreeMap::new();
    for &c in plan.grid.iter().flatten() {
        *cells_of.entry(c).or_default() += 1;
    }
    // Share the same scheduler advisory lock and canonical worker_id lock order as
    // `claim_cloud_task` so private sessions and hosted prompts acquire workers all-or-nothing
    // with zero deadlock or partial-lock contention.
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended('latent0:worker_scheduler', 0))")
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    let mut lock_order: Vec<(usize, i64)> = cells_of.into_iter().collect();
    lock_order.sort_by(|(a, _), (b, _)| cands[*a].id.cmp(&cands[*b].id));
    for (c, k) in lock_order {
        let locked: Option<String> = sqlx::query_scalar(
            "SELECT id FROM workers WHERE id=$1 AND state IN ('online','available') FOR UPDATE SKIP LOCKED",
        )
            .bind(&cands[c].id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        if locked.is_none() {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Err(ApiError::unavailable("workers are busy; try again"));
        }
        // re-read capacity after the lock: a concurrent session may have committed meanwhile
        let free: bool = sqlx::query_scalar("SELECT (SELECT count(*) FROM task_workers WHERE worker_id=$1) + $2 <= session_slots FROM workers WHERE id=$1")
            .bind(&cands[c].id)
            .bind(k)
            .fetch_one(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        if !free {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Err(ApiError::unavailable("workers are busy; try again"));
        }
    }
    // party-major: the first row is the anchor party (critical path; paid the anchor bonus)
    let assigned: Vec<Value> = plan
        .grid
        .iter()
        .enumerate()
        .flat_map(|(party, row)| row.iter().map(move |&c| (party, c)))
        .map(|(party, c)| {
            let mut w = info[c].clone();
            if party == 0 && shares > 2 {
                w["anchor"] = json!(true);
            }
            w
        })
        .collect();
    let spares: Vec<Value> = crate::scheduler::spares(&cands, &plan, &pbytes, 3).into_iter().map(|c| info[c].clone()).collect();
    // a client.session task row carries the worker reservations (shared capacity accounting)
    sqlx::query("INSERT INTO tasks(id,user_id,kind,status,payload,lease_until) VALUES($1,$2,'client.session','processing',$3,now()+make_interval(secs => $4))")
        .bind(session_id)
        .bind(p.user_id)
        .bind(json!({"model": model}))
        .bind(worker_lease_s() as f64)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    // one reservation row per cell (a worker holding k pieces uses k of its session slots)
    for (cell, w) in assigned.iter().enumerate() {
        sqlx::query("INSERT INTO task_workers(task_id,worker_id,cell) VALUES($1,$2,$3) ON CONFLICT DO NOTHING")
            .bind(session_id)
            .bind(w["id"].as_str())
            .bind(cell as i32)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
    }
    sqlx::query("INSERT INTO inference_sessions(id,user_id,token_id,model,state,reserved,max_tokens,workers,expires_at) VALUES($1,$2,$3,$4,'reserved',$5,$6,$7,now()+make_interval(secs => $8))")
        .bind(session_id)
        .bind(p.user_id)
        .bind(p.token_id)
        .bind(&model)
        .bind(reserve)
        .bind(req.max_tokens as i32)
        // assigned workers and offered spares are the only payable workers of this session
        .bind(json!(assigned.iter().chain(&spares).collect::<Vec<_>>()))
        .bind(SESSION_LEASE_S as f64)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    tx.commit().await.map_err(ApiError::internal)?;
    for w in &assigned {
        if let Some(wid) = w["id"].as_str() {
            crate::network::record_worker_event(wid, "process", Some(&model), None, None, None);
        }
    }
    crate::network::notify_change();
    let pieces = piece_ranges.len();
    let tickets = relay_tickets(&assigned, &spares, session_id);
    eprintln!(
        "session {session_id} reserved {reserve} credits; quorum {shares} shares{} | {}",
        if pieces > 1 || slices > 1 { format!(" x {pieces} pieces x {slices} slices {piece_ranges:?}") } else { String::new() },
        plan.grid.iter().flatten().map(|&c| format!("{}({})", cands[c].id, cands[c].op)).collect::<Vec<_>>().join(" ")
    );
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "session_id": session_id,
            "model": model,
            "reserved": reserve,
            "shares": shares,
            "threshold": threshold_for_shares(shares),
            "pieces": pieces,
            "piece_plan": if pieces > 1 { json!(piece_ranges) } else { Value::Null },
            "slices": slices,
            "region_match": region_match,
            "workers": assigned,
            "spares": spares,
            "relay_tickets": tickets,
            "expires_in_s": SESSION_LEASE_S,
            "worker_lease_s": worker_lease_s(),
            // S8: how the model was placed (RAM or swapping from disk caches) and how many
            // pieces one node holds at most
            "placement": {
                "mode": if plan.swap { "swap" } else { "ram" },
                "swap_bytes_per_token": plan.swap_bytes_per_token,
                "est_swap_s_per_token": crate::scheduler::swap_seconds_per_token(&plan),
                "max_pieces_per_worker": plan.max_pieces_per_worker(),
                "max_cell_bytes": pbytes.iter().copied().max().unwrap_or(0),
            },
        })),
    ))
}

/// Client relay tickets for the assigned workers and spares (`LATENT0_RELAY_TICKET_KEY`):
/// lets a public client open relay sessions without the coordinator's master token.
pub(crate) fn relay_tickets(assigned: &[Value], spares: &[Value], session: Uuid) -> Value {
    let Some(key) = std::env::var("LATENT0_RELAY_TICKET_KEY").ok().filter(|k| !k.is_empty()) else {
        return Value::Null;
    };
    let mut out = serde_json::Map::new();
    for w in assigned.iter().chain(spares) {
        if let Some(id) = w["id"].as_str() {
            match crate::mint_relay_ticket(&key, id, "client", SESSION_LEASE_S.min(900) as u64, &session.to_string()) {
                Ok(t) => {
                    out.insert(id.to_string(), Value::String(t));
                }
                Err(e) => eprintln!("relay ticket for {id} failed: {e}"),
            }
        }
    }
    Value::Object(out)
}


/// `POST /v1/sessions/{id}/renew`: the client is still generating; keep its workers.
pub async fn renew_session(State(state): State<AppState>, Path(id): Path<Uuid>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let p = authenticate_scope(&state, &headers, "inference").await?;
    let n = sqlx::query("UPDATE tasks t SET lease_until=now()+make_interval(secs => $3),updated_at=now() FROM inference_sessions s WHERE t.id=$1 AND t.kind='client.session' AND t.status='processing' AND s.id=t.id AND s.user_id=$2 AND s.state='reserved'")
        .bind(id)
        .bind(p.user_id)
        .bind(worker_lease_s() as f64)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?
        .rows_affected();
    if n == 0 {
        return Err(ApiError::not_found());
    }
    Ok(Json(json!({"session_id": id, "worker_lease_s": worker_lease_s()})))
}

#[derive(Deserialize, serde::Serialize)]
pub struct SettleRequest {
    /// the verified job id the workers attest their replies under
    #[serde(default)]
    pub job_id: Option<String>,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    #[serde(default)]
    pub workers: Vec<WorkerUsage>,
    /// "completed" or "failed"
    #[serde(default)]
    pub outcome: Option<String>,
}

#[derive(Deserialize, serde::Serialize, Clone)]
pub struct WorkerUsage {
    pub worker_id: String,
    pub verified_replies: i64,
    /// this user's client-measured network round trip to the worker (ms): remembered per user
    /// (`user_worker_rtt`) to pick that user's critical-path worker; never used for anyone else
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<f64>,
    /// client-observed sustained wire bandwidth for this worker during the session (Mbps)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bw_mbps: Option<f64>,
}

/// Seconds to wait for workers' usage attestations before a settlement becomes final.
fn settle_grace_s() -> f64 {
    std::env::var("LATENT0_SETTLE_GRACE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(20.0f64).clamp(0.0, 600.0)
}

/// `POST /v1/sessions/{id}/settle`: record the client's claim and free the workers. The
/// reservation stays held until [`finalize_sessions`] charges max(claim, attested floor).
pub async fn settle_session(State(state): State<AppState>, Path(id): Path<Uuid>, headers: HeaderMap, Json(body): Json<SettleRequest>) -> Result<Json<Value>, ApiError> {
    let p = authenticate_scope(&state, &headers, "inference").await?;
    if body.prompt_tokens < 0 || body.completion_tokens < 0 || body.workers.len() > 64 || body.workers.iter().any(|w| w.verified_replies < 0) || body.job_id.as_ref().is_some_and(|j| j.len() > 128) {
        return Err(ApiError::bad("invalid settlement"));
    }
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    // an expired reservation no longer counts as held (see balance_of), so it must not be
    // settleable either: otherwise held credits could be spent twice
    let row = sqlx::query("SELECT model,state,reserved,workers,(expires_at <= now()) AS expired FROM inference_sessions WHERE id=$1 AND user_id=$2 FOR UPDATE")
        .bind(id)
        .bind(p.user_id)
        .fetch_optional(&mut *tx)
        .await
        .map_err(ApiError::internal)?
        .ok_or_else(ApiError::not_found)?;
    if row.get::<String, _>("state") != "reserved" || row.get::<bool, _>("expired") {
        return Err(ApiError::conflict("session already settled or expired"));
    }
    let model: String = row.get("model");
    let reserved: i64 = row.get("reserved");
    let claimed = if body.prompt_tokens + body.completion_tokens == 0 { 0 } else { cost(&model, body.prompt_tokens, body.completion_tokens).min(reserved) };
    sqlx::query("UPDATE inference_sessions SET state='settling',job_id=$2,claim=$3,settle_after=now()+make_interval(secs => $4) WHERE id=$1")
        .bind(id)
        .bind(&body.job_id)
        .bind(json!(body))
        .bind(settle_grace_s())
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    sqlx::query("UPDATE tasks SET status='completed',lease_until=NULL,updated_at=now() WHERE id=$1 AND kind='client.session'").bind(id).execute(&mut *tx).await.map_err(ApiError::internal)?;
    sqlx::query("DELETE FROM task_workers WHERE task_id=$1").bind(id).execute(&mut *tx).await.map_err(ApiError::internal)?;
    // per-user latency memory + global sustained bandwidth profile: only for this session's workers
    let assigned: Value = row.get("workers");
    for w in &body.workers {
        if !assigned.as_array().is_some_and(|a| a.iter().any(|x| x["id"].as_str() == Some(w.worker_id.as_str()))) {
            continue;
        }
        if let Some(ms) = w.rtt_ms.filter(|m| m.is_finite() && (0.0..60_000.0).contains(m)) {
            sqlx::query(
                "INSERT INTO user_worker_rtt(user_id,worker_id,rtt_ms,samples,updated_at) VALUES($1,$2,$3,1,now())
                 ON CONFLICT (user_id,worker_id) DO UPDATE SET rtt_ms = user_worker_rtt.rtt_ms + 0.3 * ($3 - user_worker_rtt.rtt_ms), samples = user_worker_rtt.samples + 1, updated_at = now()",
            )
            .bind(p.user_id)
            .bind(&w.worker_id)
            .bind(ms)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        }
        if let Some(mbps) = w.bw_mbps.filter(|b| b.is_finite() && (0.05..=100_000.0).contains(b)) {
            sqlx::query(
                "INSERT INTO worker_perf(worker_id, profile) VALUES($1, jsonb_build_object('bw_mbps', $2::float8))
                 ON CONFLICT (worker_id) DO UPDATE SET profile = jsonb_set(
                     worker_perf.profile,
                     '{bw_mbps}',
                     to_jsonb(COALESCE((worker_perf.profile->>'bw_mbps')::float8, $2::float8) * 0.7 + $2::float8 * 0.3)
                 )",
            )
            .bind(&w.worker_id)
            .bind(mbps)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        }
    }
    tx.commit().await.map_err(ApiError::internal)?;
    if let Some(arr) = assigned.as_array() {
        for w in arr {
            if let Some(wid) = w["id"].as_str() {
                crate::network::record_worker_event(wid, "waiting", None, None, None, None);
            }
        }
    }
    crate::network::notify_change();
    crate::network::record_task_tokens(
        &model,
        body.prompt_tokens.max(0) as u64,
        body.completion_tokens.max(0) as u64,
        None,
        0,
    );
    let _ = crate::network::count_task(
        &state.db,
        Some(&model),
        true,
        body.prompt_tokens,
        body.completion_tokens,
        0,
    )
    .await;
    state.dispatch.notify_one();
    Ok(Json(json!({"session_id": id, "state": "settling", "charged": claimed, "released": reserved - claimed, "final_after_s": settle_grace_s()})))
}

/// `POST /v1/workers/{id}/usage`: a worker attests the receipts it signed in a verified job.
pub async fn report_usage(State(state): State<AppState>, Path(worker_id): Path<String>, headers: HeaderMap, Json(body): Json<Value>) -> Result<axum::http::StatusCode, ApiError> {
    let p = authenticate_scope(&state, &headers, "contribute").await?;
    let job = body["job_id"].as_str().filter(|j| !j.is_empty() && j.len() <= 128).ok_or_else(|| ApiError::bad("job_id required"))?;
    let replies = body["replies"].as_i64().filter(|n| (0..=10_000_000).contains(n)).ok_or_else(|| ApiError::bad("replies out of range"))?;
    // the cell (S8: a worker holding several pieces of a job attests each; settlement sums them)
    let part = body["part"].as_str().unwrap_or("").chars().take(64).collect::<String>();
    let parts: i64 = sqlx::query_scalar("SELECT count(*) FROM worker_job_reports WHERE worker_id=$1 AND job_id=$2").bind(&worker_id).bind(job).fetch_one(&state.db).await.map_err(ApiError::internal)?;
    if parts >= 64 {
        return Err(ApiError::bad("too many cells reported for this job"));
    }
    let done = sqlx::query("INSERT INTO worker_job_reports(worker_id,job_id,part,replies) SELECT id,$2,$5,$3 FROM workers WHERE id=$1 AND user_id=$4 ON CONFLICT (worker_id,job_id,part) DO UPDATE SET replies=GREATEST(worker_job_reports.replies,EXCLUDED.replies),reported_at=now()")
        .bind(&worker_id)
        .bind(job)
        .bind(replies)
        .bind(p.user_id)
        .bind(&part)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    if done.rows_affected() == 0 {
        return Err(ApiError::not_found());
    }
    Ok(axum::http::StatusCode::NO_CONTENT)
}

/// Rounds one worker serves per generated token at one position per pass (2·layers + 2).
fn rounds_per_token(model: &str) -> i64 {
    crate::scheduler::kernel_layer_bytes(model).map(|b| 2 * (b.len() as i64 - 1).max(1) + 2).unwrap_or(62)
}

/// Final settlement arithmetic (pure, unit-tested).
///
/// * Per assigned worker, the replies to pay for: the client's claim capped by the worker's
///   own attestation; a worker the client left out is paid for its attestation capped by the
///   median attestation (one worker cannot inflate its own pay); with no attestation at all
///   the client's claim stands (legacy workers).
/// * Charge: max(client token cost, attested floor), capped by the reservation. The floor
///   prices the median attested replies as one-position passes, so speculative sessions (more
///   tokens per pass) are never overcharged by it.
/// * Workers share `share%` of the charge in proportion to their paid replies.
/// * Anchor-party workers (`anchor`) weigh their paid replies `100 + anchor_bonus` percent.
#[allow(clippy::too_many_arguments)]
pub fn settle_math(model: &str, reserved: i64, claimed_cost: i64, shares: usize, claims: &[(String, i64)], attested: &[(String, i64)], allowed: &[String], share_percent: i64, anchor: &[String], anchor_bonus: i64) -> (i64, Vec<(String, i64, i64)>) {
    let mut med: Vec<i64> = attested.iter().filter(|(w, _)| allowed.contains(w)).map(|(_, n)| *n).collect();
    med.sort_unstable();
    let median = if med.is_empty() { None } else { Some(med[med.len() / 2]) };
    let mut basis: Vec<(String, i64)> = Vec::new();
    for w in allowed {
        if basis.iter().any(|(x, _)| x == w) {
            continue;
        }
        let claim = claims.iter().find(|(x, _)| x == w).map(|(_, n)| *n);
        let att = attested.iter().find(|(x, _)| x == w).map(|(_, n)| *n);
        let n = match (claim, att, median) {
            (Some(c), Some(a), _) => c.min(a),
            (None, Some(a), Some(m)) => a.min(m),
            (Some(c), None, _) => c,
            _ => 0,
        };
        if n > 0 {
            basis.push((w.clone(), n.min(10_000_000)));
        }
    }
    let (p, c) = price_milli(model);
    let _ = p;
    let floor = match median {
        // median attested replies of one worker ≈ passes × rounds/pass; price passes as tokens
        Some(m) => {
            let passes = m / rounds_per_token(model).max(1);
            (passes * c + 999) / 1000
        }
        None => 0,
    };
    let _ = shares;
    let charge = claimed_cost.max(floor).min(reserved).max(0);
    let pool = charge * share_percent / 100;
    // pay weight: replies, ×(1 + bonus) for the anchor party
    let weight = |w: &str, n: i64| if anchor.iter().any(|a| a == w) { n * (100 + anchor_bonus) } else { n * 100 };
    let total: i64 = basis.iter().map(|(w, n)| weight(w, *n)).sum();
    // proportional shares rounded by largest remainder, so the whole pool is paid out (plain
    // floor division paid nothing at all when a small pool was split several ways)
    let mut paid: Vec<(String, i64, i64)> = basis.iter().map(|(w, n)| (w.clone(), *n, if total > 0 { pool * weight(w, *n) / total } else { 0 })).collect();
    if total > 0 {
        let mut rest = pool - paid.iter().map(|p| p.2).sum::<i64>();
        let mut order: Vec<usize> = (0..paid.len()).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse((pool * weight(&paid[i].0, paid[i].1)) % total), i));
        for i in order {
            if rest <= 0 {
                break;
            }
            paid[i].2 += 1;
            rest -= 1;
        }
    }
    (charge, paid)
}

/// Settle a completed **hosted** task (the API ran the verified client): charge the requester
/// for the tokens it got, capped by its available balance (zero-balance users stay on the free
/// tier, as before), and pay the worker share to the workers of other accounts in proportion to
/// their client-verified replies, anchor party weighted (`anchor_bonus_percent`). Idempotent
/// per task (`credit_ledger.task_id`, never `session_id`: task ids are client-chosen). Returns (charge, workers paid).
#[allow(clippy::too_many_arguments)]
pub async fn settle_hosted(db: &sqlx::PgPool, task_id: Uuid, user: Uuid, model: &str, prompt_tokens: i64, completion_tokens: i64, outcomes: &Value, anchor: &[String]) -> anyhow::Result<(i64, usize)> {
    let mut tx = db.begin().await?;
    // the same per-user lock as create_session: a reservation and a hosted charge never both
    // spend the same available balance
    sqlx::query("SELECT id FROM users WHERE id=$1 FOR UPDATE").bind(user).execute(&mut *tx).await?;
    let done: bool = sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM credit_ledger WHERE task_id=$1)").bind(task_id).fetch_one(&mut *tx).await?;
    if done {
        tx.commit().await?;
        return Ok((0, 0));
    }
    let replies: Vec<(String, i64)> = outcomes
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| o["outcome"].as_str() == Some("completed"))
        .filter_map(|o| Some((o["worker_id"].as_str()?.to_owned(), o["replies"].as_i64()?)))
        .filter(|(_, n)| *n > 0)
        .collect();
    let ids: Vec<String> = replies.iter().map(|(w, _)| w.clone()).collect();
    // workers of other accounts only: running on your own machines neither costs nor earns
    let payable: Vec<String> = sqlx::query_scalar("SELECT id FROM workers WHERE id = ANY($1) AND user_id <> $2").bind(&ids).bind(user).fetch_all(&mut *tx).await?;
    if payable.is_empty() || prompt_tokens + completion_tokens == 0 {
        tx.commit().await?;
        return Ok((0, 0));
    }
    let row = sqlx::query(
        "SELECT COALESCE((SELECT SUM(amount) FROM credit_ledger WHERE user_id=$1),0)::bigint AS balance,
                COALESCE((SELECT SUM(reserved) FROM inference_sessions WHERE user_id=$1 AND ((state='reserved' AND expires_at > now()) OR state='settling')),0)::bigint AS held",
    )
    .bind(user)
    .fetch_one(&mut *tx)
    .await?;
    let available = (row.get::<i64, _>("balance") - row.get::<i64, _>("held")).max(0);
    let full = cost(model, prompt_tokens, completion_tokens);
    let charge_cap = full.min(available);
    let (charge, paid) = settle_math(model, charge_cap, charge_cap, payable.len(), &replies, &replies, &payable, worker_share_percent(), anchor, anchor_bonus_percent());
    if charge > 0 {
        sqlx::query("INSERT INTO credit_ledger(user_id,kind,amount,task_id,note) VALUES($1,'charge',$2,$3,$4)")
            .bind(user)
            .bind(-charge)
            .bind(task_id)
            .bind(format!("{model}: {prompt_tokens} prompt + {completion_tokens} completion tokens (hosted; cost {full})"))
            .execute(&mut *tx)
            .await?;
    }
    let mut n = 0;
    for (w, replies, amount) in &paid {
        if *amount <= 0 {
            continue;
        }
        let wrow = sqlx::query("SELECT user_id, home_pool_id FROM workers WHERE id=$1")
            .bind(w)
            .fetch_one(&mut *tx)
            .await?;
        let owner: Uuid = wrow.get("user_id");
        let home_pool_id: Option<Uuid> = wrow.get("home_pool_id");
        if owner == crate::platform::PUBLIC_VOLUNTEER_USER_ID {
            continue;
        }
        let note = format!("{replies} verified replies{} (hosted)", if anchor.contains(w) { ", anchor" } else { "" });
        sqlx::query("INSERT INTO credit_ledger(user_id,kind,amount,task_id,worker_id,note) VALUES($1,'earn',$2,$3,$4,$5)")
            .bind(owner)
            .bind(amount)
            .bind(task_id)
            .bind(w)
            .bind(&note)
            .execute(&mut *tx)
            .await?;
        if let Some(hpid) = home_pool_id.filter(|&pid| pid != crate::platform::PUBLIC_POOL_ID) {
            let idem = format!("hosted:{task_id}:worker:{w}");
            sqlx::query(
                "INSERT INTO pool_credit_ledger(id,pool_id,idempotency_key,kind,amount,actor_user_id,worker_id,note)
                 VALUES($1,$2,$3,'earn',$4,$5,$6,$7)
                 ON CONFLICT (idempotency_key) DO NOTHING",
            )
            .bind(Uuid::new_v4())
            .bind(hpid)
            .bind(&idem)
            .bind(amount)
            .bind(owner)
            .bind(w)
            .bind(&note)
            .execute(&mut *tx)
            .await?;
        }
        n += 1;
    }
    tx.commit().await?;
    Ok((charge, n))
}

/// Make settlements final once their grace period is over (run periodically).
pub async fn finalize_sessions(db: &sqlx::PgPool) -> anyhow::Result<usize> {
    let mut done = 0;
    loop {
        let mut tx = db.begin().await?;
        let Some(row) = sqlx::query("SELECT id,user_id,token_id,model,reserved,workers,job_id,claim FROM inference_sessions WHERE state='settling' AND settle_after <= now() ORDER BY settle_after LIMIT 1 FOR UPDATE SKIP LOCKED")
            .fetch_optional(&mut *tx)
            .await?
        else {
            tx.commit().await?;
            return Ok(done);
        };
        let id: Uuid = row.get("id");
        let user: Uuid = row.get("user_id");
        let token_id: Uuid = row.get("token_id");
        let model: String = row.get("model");
        let reserved: i64 = row.get("reserved");
        let workers: Value = row.get("workers");
        let job: Option<String> = row.get("job_id");
        let claim: SettleRequest = serde_json::from_value(row.get::<Value, _>("claim"))?;
        let allowed: Vec<String> = workers.as_array().into_iter().flatten().filter_map(|w| w["id"].as_str().map(str::to_owned)).collect();
        let anchor: Vec<String> = workers.as_array().into_iter().flatten().filter(|w| w["anchor"].as_bool() == Some(true)).filter_map(|w| w["id"].as_str().map(str::to_owned)).collect();
        let token_pool_id: Option<Uuid> = sqlx::query_scalar("SELECT pool_id FROM tokens WHERE id=$1")
            .bind(token_id)
            .fetch_optional(&mut *tx)
            .await?
            .flatten();
        // Workers only earn credits when serving external/public requests (never for the requester's
        // own account or inside the requester's own pool).
        let payable_public: Vec<String> = sqlx::query_scalar(
            "SELECT w.id FROM workers w
             WHERE w.id = ANY($1)
               AND w.user_id <> $2
               AND ($3::uuid IS NULL OR (
                   COALESCE(w.home_pool_id, '00000000-0000-0000-0000-000000000000'::uuid) <> $3
                   AND NOT EXISTS (
                       SELECT 1 FROM worker_pool_authorizations a
                       WHERE a.worker_id=w.id AND a.target_pool_id=$3 AND a.enabled=true
                   )
               ))",
        )
        .bind(&allowed)
        .bind(user)
        .bind(token_pool_id)
        .fetch_all(&mut *tx)
        .await?;
        let attested: Vec<(String, i64)> = match &job {
            Some(j) => sqlx::query("SELECT worker_id,SUM(replies)::int8 AS replies FROM worker_job_reports WHERE job_id=$1 AND worker_id = ANY($2) GROUP BY worker_id")
                .bind(j)
                .bind(&allowed)
                .fetch_all(&mut *tx)
                .await?
                .into_iter()
                .map(|r| (r.get::<String, _>("worker_id"), r.get::<i64, _>("replies")))
                .collect(),
            None => Vec::new(),
        };
        let claims: Vec<(String, i64)> = claim.workers.iter().map(|w| (w.worker_id.clone(), w.verified_replies)).collect();
        let claimed_cost = if claim.prompt_tokens + claim.completion_tokens == 0 { 0 } else { cost(&model, claim.prompt_tokens, claim.completion_tokens) };
        let (charge, paid) = if payable_public.is_empty() {
            // Entire session ran on requester's own workers / own pool: 0 credits charged, 0 earned.
            (0, Vec::new())
        } else {
            settle_math(&model, reserved, claimed_cost, payable_public.len(), &claims, &attested, &payable_public, worker_share_percent(), &anchor, anchor_bonus_percent())
        };
        if charge > 0 {
            sqlx::query("INSERT INTO credit_ledger(user_id,kind,amount,session_id,note) VALUES($1,'charge',$2,$3,$4)")
                .bind(user)
                .bind(-charge)
                .bind(id)
                .bind(format!("{model}: {} prompt + {} completion tokens (claimed {claimed_cost}, {} attestations)", claim.prompt_tokens, claim.completion_tokens, attested.len()))
                .execute(&mut *tx)
                .await?;
        }
        let mut distributed = 0;
        let mut out = Vec::new();
        for (w, n, amount) in &paid {
            if *amount <= 0 {
                continue;
            }
            let wrow = sqlx::query("SELECT user_id, home_pool_id FROM workers WHERE id=$1")
                .bind(w)
                .fetch_one(&mut *tx)
                .await?;
            let owner: Uuid = wrow.get("user_id");
            let home_pool_id: Option<Uuid> = wrow.get("home_pool_id");
            if owner == crate::platform::PUBLIC_VOLUNTEER_USER_ID {
                // Anonymous `--public` worker without an account/contribution token:
                // verified work is recorded but cannot be credited to a user account.
                out.push(json!({"worker_id": w, "verified_replies": n, "credits": 0, "uncredited_anonymous": true}));
                continue;
            }
            let note = format!("{n} verified replies{}", if anchor.contains(w) { ", anchor" } else { "" });
            sqlx::query("INSERT INTO credit_ledger(user_id,kind,amount,session_id,worker_id,note) VALUES($1,'earn',$2,$3,$4,$5)")
                .bind(owner)
                .bind(amount)
                .bind(id)
                .bind(w)
                .bind(&note)
                .execute(&mut *tx)
                .await?;
            // Also reflect earned public credits in the worker's non-public home pool ledger.
            if let Some(hpid) = home_pool_id.filter(|&pid| pid != crate::platform::PUBLIC_POOL_ID) {
                let idem = format!("session:{id}:worker:{w}");
                sqlx::query(
                    "INSERT INTO pool_credit_ledger(id,pool_id,idempotency_key,kind,amount,actor_user_id,session_id,worker_id,note)
                     VALUES($1,$2,$3,'earn',$4,$5,$6,$7,$8)
                     ON CONFLICT (idempotency_key) DO NOTHING",
                )
                .bind(Uuid::new_v4())
                .bind(hpid)
                .bind(&idem)
                .bind(amount)
                .bind(owner)
                .bind(id)
                .bind(w)
                .bind(&note)
                .execute(&mut *tx)
                .await?;
            }
            distributed += amount;
            out.push(json!({"worker_id": w, "verified_replies": n, "credits": amount}));
        }
        sqlx::query("UPDATE inference_sessions SET state='settled',charged=$2,prompt_tokens=$3,completion_tokens=$4,settled_at=now(),outcome=$5 WHERE id=$1")
            .bind(id)
            .bind(charge)
            .bind(claim.prompt_tokens as i32)
            .bind(claim.completion_tokens as i32)
            .bind(json!({"outcome": claim.outcome, "paid": out, "fee": charge - distributed, "claimed": claimed_cost, "attestations": attested.len()}))
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        done += 1;
    }
}

/// Background loop: finalize settlements and expire stale session leases every few seconds.
pub async fn finalizer(db: sqlx::PgPool) {
    loop {
        let mut changed = false;
        match expire_sessions(&db).await {
            Ok(n) if n > 0 => changed = true,
            Ok(_) => {}
            Err(e) => eprintln!("session expirer: {e:#}"),
        }
        match finalize_sessions(&db).await {
            Ok(n) if n > 0 => changed = true,
            Ok(_) => {}
            Err(e) => eprintln!("settlement finalizer: {e:#}"),
        }
        if changed {
            crate::network::notify_change();
        }
        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
    }
}

/// Expire unsettled sessions and release any orphaned worker slot reservations.
pub async fn expire_sessions(db: &sqlx::PgPool) -> anyhow::Result<u64> {
    let s = sqlx::query("UPDATE inference_sessions SET state='expired' WHERE state='reserved' AND expires_at < now()")
        .execute(db)
        .await?
        .rows_affected();
    let t = sqlx::query("UPDATE tasks SET status='expired',lease_until=NULL,updated_at=now() WHERE kind='client.session' AND status='processing' AND lease_until < now()")
        .execute(db)
        .await?
        .rows_affected();
    let tw = sqlx::query("DELETE FROM task_workers tw USING tasks t WHERE tw.task_id=t.id AND t.status IN ('expired','completed','failed')")
        .execute(db)
        .await?
        .rows_affected();
    Ok(s + t + tw)
}

/// `GET /v1/usage`: recent sessions (tokens, charges) and earnings per day.
pub async fn usage(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let p = match authenticate_scope(&state, &headers, "inference").await {
        Ok(p) => p,
        Err(_) => authenticate_scope(&state, &headers, "contribute").await?,
    };
    let sessions = sqlx::query("SELECT id,model,state,reserved,charged,prompt_tokens,completion_tokens,created_at FROM inference_sessions WHERE user_id=$1 ORDER BY created_at DESC LIMIT 20")
        .bind(p.user_id)
        .fetch_all(&state.db)
        .await
        .map_err(ApiError::internal)?
        .into_iter()
        .map(|r| {
            json!({
                "session_id": r.get::<Uuid, _>("id"),
                "model": r.get::<String, _>("model"),
                "state": r.get::<String, _>("state"),
                "reserved": r.get::<i64, _>("reserved"),
                "charged": r.get::<i64, _>("charged"),
                "prompt_tokens": r.get::<i32, _>("prompt_tokens"),
                "completion_tokens": r.get::<i32, _>("completion_tokens"),
                "created_at": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
            })
        })
        .collect::<Vec<_>>();
    let daily = sqlx::query("SELECT created_at::date AS day, SUM(amount) FILTER (WHERE kind='earn')::bigint AS earned, COUNT(*) FILTER (WHERE kind='earn')::bigint AS payouts, COALESCE(-SUM(amount) FILTER (WHERE kind='charge'),0)::bigint AS spent FROM credit_ledger WHERE user_id=$1 AND created_at > now() - interval '30 days' GROUP BY 1 ORDER BY 1 DESC")
        .bind(p.user_id)
        .fetch_all(&state.db)
        .await
        .map_err(ApiError::internal)?
        .into_iter()
        .map(|r| {
            json!({
                "day": r.get::<chrono::NaiveDate, _>("day").to_string(),
                "earned": r.get::<Option<i64>, _>("earned").unwrap_or(0),
                "payouts": r.get::<i64, _>("payouts"),
                "spent": r.get::<i64, _>("spent"),
            })
        })
        .collect::<Vec<_>>();
    Ok(Json(json!({"sessions": sessions, "daily": daily})))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(v: &[(&str, i64)]) -> Vec<(String, i64)> {
        v.iter().map(|(w, n)| (w.to_string(), *n)).collect()
    }

    #[test]
    fn the_anchor_party_earns_its_bonus_from_the_same_pool() {
        let m = "HuggingFaceTB/SmolLM2-135M-Instruct";
        let allowed: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let att = ws(&[("a", 1000), ("b", 1000), ("c", 1000)]);
        let (charge0, flat) = settle_math(m, 1000, 1000, 3, &att, &att, &allowed, 80, &[], 0);
        let (charge, paid) = settle_math(m, 1000, 1000, 3, &att, &att, &allowed, 80, &["a".to_string()], 25);
        assert_eq!(charge, charge0, "the user pays the same");
        let sum = |v: &[(String, i64, i64)]| v.iter().map(|p| p.2).sum::<i64>();
        assert_eq!(sum(&paid), sum(&flat), "the pool is redistributed, not grown");
        let a = paid.iter().find(|p| p.0 == "a").unwrap().2;
        let b = paid.iter().find(|p| p.0 == "b").unwrap().2;
        assert!(a > b && (a as f64 / b as f64 - 1.25).abs() < 0.02, "anchor earns 1.25x per reply ({a} vs {b})");
        // a worker that did no attested work earns nothing, anchor or not
        let (_, paid) = settle_math(m, 1000, 1000, 3, &ws(&[("b", 1000), ("c", 1000)]), &ws(&[("b", 1000), ("c", 1000)]), &allowed, 80, &["a".to_string()], 25);
        assert!(paid.iter().all(|p| p.0 != "a"));
    }

    #[test]
    fn small_pools_are_paid_out_in_full() {
        let w = |s: &str| s.to_string();
        let allowed = vec![w("a"), w("b"), w("c")];
        let claims = vec![(w("a"), 307), (w("b"), 307), (w("c"), 307)];
        let (charge, paid) = settle_math("HuggingFaceTB/SmolLM2-135M-Instruct", 10, 3, 3, &claims, &claims, &allowed, 80, &[], 0);
        assert_eq!(charge, 3);
        assert_eq!(paid.iter().map(|p| p.2).sum::<i64>(), 2, "the whole worker pool (80% of 3) is paid");
        assert!(paid.iter().all(|p| p.2 <= 1));
    }

    #[test]
    fn a_client_claiming_zero_still_pays_for_attested_work() {
        let m = "HuggingFaceTB/SmolLM2-135M-Instruct";
        let allowed: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let att = ws(&[("a", 2043), ("b", 2043), ("c", 2043)]);
        // honest claim
        let (charge, paid) = settle_math(m, 9, 9, 3, &att, &att, &allowed, 80, &[], 0);
        assert_eq!(charge, 9);
        assert_eq!(paid.iter().map(|p| p.2).sum::<i64>(), 7, "the whole pool (80% of 9, floored) is paid; no rounding loss");
        // the client claims nothing: the attested floor (~33 passes x 0.2) is charged and paid
        let (charge, paid) = settle_math(m, 9, 0, 3, &[], &att, &allowed, 80, &[], 0);
        assert!(charge >= 6, "floor charge {charge}");
        assert!(paid.iter().all(|p| p.2 > 0));
        // never more than the reservation
        let (charge, _) = settle_math(m, 5, 0, 3, &[], &att, &allowed, 80, &[], 0);
        assert_eq!(charge, 5);
    }

    #[test]
    fn one_worker_cannot_inflate_its_own_pay_or_the_charge() {
        let m = "HuggingFaceTB/SmolLM2-135M-Instruct";
        let allowed: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let att = ws(&[("a", 2043), ("b", 2043), ("c", 9_000_000)]);
        let (charge, paid) = settle_math(m, 100, 9, 3, &ws(&[("a", 2043), ("b", 2043), ("c", 2043)]), &att, &allowed, 80, &[], 0);
        assert!(charge <= 9 + 1, "an outlier attestation must not raise the charge: {charge}");
        let c = paid.iter().find(|p| p.0 == "c").unwrap();
        assert_eq!(c.1, 2043, "pay is capped by the client's claim");
        // workers outside the session are never paid
        let (_, paid) = settle_math(m, 9, 9, 3, &ws(&[("z", 5000)]), &ws(&[("z", 5000)]), &allowed, 80, &[], 0);
        assert!(paid.is_empty());
    }

    #[test]
    fn cost_rounds_up_and_scales_with_model_size() {
        assert_eq!(cost("HuggingFaceTB/SmolLM2-135M-Instruct", 40, 32), 9); // 2000 + 6400 milli
        assert_eq!(cost("HuggingFaceTB/SmolLM2-135M-Instruct", 1, 0), 1);
        assert!(cost("Qwen/Qwen2.5-7B-Instruct", 40, 32) > cost("Qwen/Qwen2.5-1.5B-Instruct", 40, 32));
        assert!(cost("Qwen/Qwen2.5-1.5B-Instruct", 40, 32) > cost("Qwen/Qwen2.5-0.5B-Instruct", 40, 32));
    }
}

/// `POST /v1/workers/{id}/relay-ticket`: a short-lived coordinator ticket (role worker) for a
/// worker owned by the caller, so contributors never need the coordinator's master token.
pub async fn worker_relay_ticket(State(state): State<AppState>, Path(worker_id): Path<String>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let p = authenticate_scope(&state, &headers, "contribute").await?;
    let owned: Option<String> = sqlx::query_scalar("SELECT id FROM workers WHERE id=$1 AND user_id=$2")
        .bind(&worker_id)
        .bind(p.user_id)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?;
    if owned.is_none() {
        return Err(ApiError::not_found());
    }
    let key = std::env::var("LATENT0_RELAY_TICKET_KEY").ok().filter(|k| !k.is_empty()).ok_or_else(|| ApiError::not_implemented("relay tickets are not configured on this API"))?;
    let ticket = crate::mint_relay_ticket(&key, &worker_id, "worker", 900, "").map_err(ApiError::internal)?;
    Ok(Json(json!({"worker_id": worker_id, "ticket": ticket, "expires_in_s": 900})))
}
