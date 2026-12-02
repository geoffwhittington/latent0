use anyhow::Context;
use axum::extract::{ConnectInfo, Path, State, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use clap::Parser;
use futures_util::StreamExt;
use rand::RngCore;
use redis::AsyncCommands;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sqlx::{Connection, PgConnection, PgPool, Row, postgres::PgPoolOptions};
use std::convert::Infallible;
use std::net::SocketAddr;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

mod credits;
mod device;
mod platform;
mod versions;
mod warmer;
mod network;
mod reputation;
mod regions;
mod scheduler;
mod sched_sim;
mod totp;
mod password;
mod demo;

#[derive(Parser)]
#[command(
    name = "latent0-api",
    about = "Latent0 accounts, task API and worker event service"
)]
struct Args {
    #[arg(long, env = "LATENT0_API_BIND", default_value = "127.0.0.1:8788")]
    bind: SocketAddr,
    #[arg(long, env = "DATABASE_URL")]
    database_url: String,
    #[arg(long, env = "REDIS_URL", default_value = "redis://127.0.0.1/")]
    redis_url: String,
    /// Permit a non-loopback HTTP bind. Put a TLS terminator in front of this listener.
    #[arg(long)]
    allow_non_loopback: bool,
}

#[derive(Clone)]
struct AppState {
    db: PgPool,
    /// which worker releases and protocols may serve (versions.rs)
    versions: versions::Policy,
    redis: redis::Client,
    /// Wakes the task dispatcher when work may be claimable (task queued, workers freed or
    /// back online); the dispatcher still polls as a fallback.
    dispatch: std::sync::Arc<tokio::sync::Notify>,
}

const API_REQUESTS_PER_MINUTE: i64 = 600;
const MAX_QUEUED_CLOUD_TASKS_PER_USER: i64 = 1024;

#[derive(Clone, Debug, Deserialize)]
struct CatalogModel {
    key: String,
    friendly_name: String,
    status: String,
    hf_id: String,
    capabilities: CatalogCapabilities,
    verification: Value,
}

#[derive(Clone, Debug, Deserialize)]
struct CatalogCapabilities {
    text: bool,
    verified: bool,
}

#[derive(Deserialize)]
struct CatalogDoc {
    models: Vec<CatalogModel>,
}

fn load_catalog_models() -> Vec<CatalogModel> {
    let path = std::env::var("LATENT0_MODELS_CATALOG").unwrap_or_else(|_| "models.json".into());
    let Ok(bytes) = std::fs::read(&path) else {
        return Vec::new();
    };
    let Ok(doc) = serde_json::from_slice::<CatalogDoc>(&bytes) else {
        return Vec::new();
    };
    let allowed_statuses: Vec<String> = std::env::var("LATENT0_ALLOWED_STATUSES")
        .unwrap_or_else(|_| "stable,beta".into())
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let reg_dir = latent0_platform::models::resolve_registry_dir(None);
    let registered = latent0_platform::models::registered_aliases(&reg_dir);
    doc.models
        .into_iter()
        .filter(|m| {
            m.capabilities.text
                && m.capabilities.verified
                && allowed_statuses.iter().any(|s| s == &m.status)
                && (registered.is_empty() || registered.contains_key(&m.hf_id))
        })
        .collect()
}

/// Models this API serves (`LATENT0_API_MODELS`, or active verified entries from `models.json`).
fn api_models() -> Vec<String> {
    let env_models: Vec<String> = std::env::var("LATENT0_API_MODELS")
        .unwrap_or_default()
        .split(',')
        .map(|m| m.trim().to_owned())
        .filter(|m| !m.is_empty())
        .collect();
    if !env_models.is_empty() {
        return env_models;
    }
    let catalog = load_catalog_models();
    if !catalog.is_empty() {
        return catalog.into_iter().map(|m| m.hf_id).collect();
    }
    vec!["HuggingFaceTB/SmolLM2-135M-Instruct".into()]
}

fn resolve_model(requested: Option<&str>) -> Option<String> {
    let env_models: Vec<String> = std::env::var("LATENT0_API_MODELS")
        .unwrap_or_default()
        .split(',')
        .map(|m| m.trim().to_owned())
        .filter(|m| !m.is_empty())
        .collect();
    if env_models.is_empty() {
        let catalog = load_catalog_models();
        if !catalog.is_empty() {
            return match requested {
                None | Some("latent0-default") => Some(catalog[0].hf_id.clone()),
                Some(req) => catalog
                    .iter()
                    .find(|m| m.key == req || m.hf_id == req)
                    .map(|m| m.hf_id.clone()),
            };
        }
    }
    let models = api_models();
    match requested {
        None | Some("latent0-default") => Some(models[0].clone()),
        Some(m) => models.iter().find(|x| x.as_str() == m).cloned(),
    }
}

/// The model family's default ChatML system turn (public; its KV may be shared).
fn default_system_turn(model: &str) -> &'static str {
    if model.starts_with("Qwen/") {
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    } else {
        "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
    }
}

/// Concurrent sessions a worker offers (`sessions:N` capability, 1..=16, default 1).
fn session_slots(capabilities: &[String]) -> i32 {
    capabilities
        .iter()
        .find_map(|c| c.strip_prefix("sessions:").and_then(|n| n.parse::<i32>().ok()))
        .unwrap_or(1)
        .clamp(1, 16)
}

/// The operator (trust domain) a worker belongs to: its `operator:<label>` capability, or the
/// worker itself. Workers of one operator are one trust domain for share placement.
fn operator_label(capabilities: &Value, worker_id: &str) -> String {
    capabilities
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter_map(|c| c.strip_prefix("operator:"))
        .find(|o| !o.is_empty() && o.len() <= 128)
        .map(|o| format!("operator:{o}"))
        .unwrap_or_else(|| format!("worker:{worker_id}"))
}

/// Up to `n` candidates (in preference order) with pairwise-distinct operators.
#[cfg_attr(not(test), allow(dead_code))]
fn pick_operator_distinct<T>(candidates: Vec<(T, String)>, n: usize) -> Vec<T> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for (c, op) in candidates {
        if out.len() == n {
            break;
        }
        if seen.insert(op) {
            out.push(c);
        }
    }
    out
}

fn threshold_for_shares(shares: usize) -> usize {
    if shares <= 1 {
        return 0;
    }
    ((shares + 1) / 2).clamp(1, shares.saturating_sub(1).max(1))
}

fn effective_threshold_for_shares(shares: usize) -> usize {
    if shares <= 1 {
        return 0;
    }
    if let Ok(v) = std::env::var("LATENT0_API_THRESHOLD") {
        if let Ok(t) = v.trim().parse::<usize>() {
            if t >= 1 && t < shares {
                return t;
            }
        }
    }
    threshold_for_shares(shares)
}

fn target_api_shares() -> usize {
    std::env::var("LATENT0_API_SHARES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|s| s.clamp(2, 5))
        .unwrap_or(4)
}

fn worker_allocation(available: usize) -> Option<(usize, usize)> {
    if available < 2 {
        return None;
    }
    // Four Shamir shares (t=2, n=4) are the default target so lightweight clients run
    // threshold-sound distributed Freivalds + 3-party DPF-PIR without weakening t=2 privacy.
    // When only 2 or 3 independent operators are online, `available.min(target)` schedules 2 or 3.
    let target = target_api_shares();
    let shares = available.min(target);
    let assigned = if available >= shares * 2 {
        shares + available % shares
    } else {
        available
    };
    Some((shares, assigned))
}

fn http_to_ws_origin(url: &str) -> String {
    let u = url.trim().trim_end_matches('/');
    if let Some(rest) = u.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = u.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        u.to_owned()
    }
}

/// Rewrite hosted coordinator WebSocket relay URLs (e.g. `wss://coord.latent0.com/v1/workers/...`)
/// to the co-located loopback coordinator (`ws://127.0.0.1:8787/v1/workers/...`) when
/// `LATENT0_COORDINATOR_INTERNAL_URL` is configured. This eliminates an unnecessary local
/// Nginx TLS decrypt/re-encrypt hop on every frame while preserving 100% end-to-end Noise NK
/// encryption between `serve-client` and every worker.
fn internal_relay_endpoint_with(
    endpoint_url: &str,
    public_coord: Option<&str>,
    internal_coord: Option<&str>,
) -> String {
    let Some(internal_raw) = internal_coord.map(str::trim).filter(|s| !s.is_empty()) else {
        return endpoint_url.to_owned();
    };
    let Some(public_raw) = public_coord.map(str::trim).filter(|s| !s.is_empty()) else {
        return endpoint_url.to_owned();
    };
    let public_ws = http_to_ws_origin(public_raw);
    let internal_ws = http_to_ws_origin(internal_raw);
    if public_ws == internal_ws {
        return endpoint_url.to_owned();
    }
    if let Some(suffix) = endpoint_url.strip_prefix(&public_ws) {
        if suffix.is_empty() || suffix.starts_with('/') {
            return format!("{internal_ws}{suffix}");
        }
    }
    endpoint_url.to_owned()
}

fn internal_relay_endpoint(endpoint_url: &str) -> String {
    let internal = std::env::var("LATENT0_COORDINATOR_INTERNAL_URL").ok();
    let public = std::env::var("LATENT0_COORDINATOR_URL").ok();
    internal_relay_endpoint_with(endpoint_url, public.as_deref(), internal.as_deref())
}

#[derive(Serialize)]
struct NewAccount {
    user_id: Uuid,
    user_token: String,
    contributor_token: String,
    api_token: String,
}

#[derive(Deserialize)]
struct NewToken {
    label: String,
}

#[derive(Serialize)]
struct TokenCreated {
    token_id: Uuid,
    token: String,
    label: String,
}

#[derive(Deserialize)]
struct WorkerRegistration {
    worker_id: String,
    public_key: String,
    endpoint_url: String,
    capabilities: Vec<String>,
}

#[derive(Deserialize)]
struct WorkerHeartbeat {
    state: String,
    #[serde(default)]
    residency: Option<Value>,
}

#[derive(Deserialize)]
struct NewTask {
    id: Option<Uuid>,
    kind: String,
    payload: Value,
}

#[derive(Deserialize, Serialize)]
struct EncryptedEnvelope {
    version: u8,
    algorithm: String,
    nonce: String,
    ciphertext: String,
}

#[derive(Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    stream: Option<bool>,
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    temperature: Option<f64>,
    tools: Option<Value>,
    response_format: Option<Value>,
    /// latent0 extension: speculative decoding on the API's verified client, `auto` (default)
    /// or `off` (baselines). Greedy output is identical either way.
    draft: Option<String>,
    /// latent0 extension: execution security mode: `"shamir"` (default), `"ring32"` (2-party
    /// additive Z_{2^32} + AVX2 + exact F_P Freivalds), `"ring32-gpu"` (client-aided masked GPU),
    /// `"tee"` (1-RTT attested hardware TEE), or `"hybrid"` (per-shard TEE + Ring32/Shamir).
    #[serde(default)]
    security_mode: Option<String>,
    /// latent0 extension: explicit privacy policy: `"crypto_only"` (no TEE), `"tee_attested"`
    /// (hardware-attested TEE only), or `"any_approved"` (permits validated hybrid execution).
    #[serde(default)]
    privacy_policy: Option<String>,
    /// latent0 extension: optional pool slug for logged-in users (`"public"` or any pool the user belongs to).
    #[serde(default, alias = "pool_slug")]
    pool: Option<String>,
    /// latent0 extension: Cloudflare Turnstile token required when calling `/v1/chat/completions` without an `Authorization` Bearer token.
    #[serde(default)]
    turnstile_token: Option<String>,
}

/// `draft` request field: `Some(true)` = run without a draft.
fn parse_draft_field(v: Option<&str>) -> Result<bool, ApiError> {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto") => Ok(false),
        Some("off" | "none" | "no" | "false" | "0") => Ok(true),
        Some(other) => Err(ApiError::bad(&format!("unsupported draft {other:?}: the hosted API takes auto or off"))),
    }
}

/// `security_mode` request field: `"shamir"` (default), `"ring32"`, `"ring32-gpu"`, `"tee"`, or `"hybrid"`.
fn parse_security_mode_field(v: Option<&str>) -> Result<Option<&'static str>, ApiError> {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto" | "shamir") => Ok(None),
        Some("ring32") => Ok(Some("ring32")),
        Some("ring32-gpu" | "ring32_gpu") => Ok(Some("ring32-gpu")),
        Some("tee") => Ok(Some("tee")),
        Some("hybrid") => Ok(Some("hybrid")),
        Some(other) => Err(ApiError::bad(&format!(
            "unsupported security_mode {other:?}: expected shamir, ring32, ring32-gpu, tee, or hybrid"
        ))),
    }
}

/// `privacy_policy` request field: `"crypto_only"`, `"tee_attested"`, or `"any_approved"`.
fn parse_privacy_policy_field(
    v: Option<&str>,
    security_mode: Option<&str>,
) -> Result<scheduler::PrivacyPolicy, ApiError> {
    let policy = match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") => match security_mode {
            Some("tee") => scheduler::PrivacyPolicy::TeeAttested,
            Some("hybrid") => scheduler::PrivacyPolicy::AnyApproved,
            _ => scheduler::PrivacyPolicy::CryptoOnly,
        },
        Some("crypto_only" | "crypto-only") => scheduler::PrivacyPolicy::CryptoOnly,
        Some("tee_attested" | "tee-attested") => scheduler::PrivacyPolicy::TeeAttested,
        Some("any_approved" | "any-approved") => scheduler::PrivacyPolicy::AnyApproved,
        Some(other) => {
            return Err(ApiError::bad(&format!(
                "unsupported privacy_policy {other:?}: expected crypto_only, tee_attested, or any_approved"
            )));
        }
    };
    // Enforce strict policy/mode compatibility: never silently weaken requested privacy guarantees!
    match (policy, security_mode) {
        (scheduler::PrivacyPolicy::CryptoOnly, Some("tee" | "hybrid")) => {
            return Err(ApiError::bad(
                "privacy_policy=crypto_only forbids TEE or hybrid execution modes",
            ));
        }
        (scheduler::PrivacyPolicy::TeeAttested, Some("ring32" | "ring32-gpu" | "hybrid")) => {
            return Err(ApiError::bad(
                "privacy_policy=tee_attested forbids non-TEE cryptographic or hybrid modes",
            ));
        }
        _ => {}
    }
    Ok(policy)
}

fn worker_has_cap(caps: &Value, exact: &str) -> bool {
    caps.as_array()
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(exact)))
}

fn worker_has_tee_cap(caps: &Value, allow_dev: bool) -> bool {
    caps.as_array().is_some_and(|arr| {
        arr.iter().any(|v| {
            let Some(s) = v.as_str() else { return false };
            let Some(plat) = s.strip_prefix("tee:") else { return false };
            if plat == "dev-unattested-local" {
                allow_dev
            } else {
                !plat.is_empty()
            }
        })
    })
}

#[derive(Deserialize, Serialize, Clone)]
struct ChatMessage {
    role: String,
    content: Value,
}

#[derive(Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<ModelInfo>,
}

#[derive(Serialize)]
struct ModelInfo {
    id: String,
    object: &'static str,
    owned_by: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    friendly_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verification: Option<Value>,
}

#[derive(Clone)]
struct Principal {
    user_id: Uuid,
    token_id: Uuid,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        args.bind.ip().is_loopback() || args.allow_non_loopback,
        "non-loopback API binds require --allow-non-loopback and TLS termination"
    );
    let db = PgPoolOptions::new()
        .max_connections(20)
        .connect(&args.database_url)
        .await?;
    sqlx::migrate!("./migrations").run(&db).await?;
    let redis = redis::Client::open(args.redis_url)?;
    let mut conn = redis.get_multiplexed_async_connection().await?;
    let _: String = redis::cmd("PING").query_async(&mut conn).await?;
    let versions = versions::Policy::from_env();
    let outdated = versions::enforce(&db, &versions).await?;
    eprintln!(
        "worker version policy: minimum {}, protocols {}, latest {} ({outdated} known workers marked outdated)",
        versions::show(versions.min),
        versions.protocols.join(","),
        versions.latest
    );
    let state = AppState { db, redis, versions, dispatch: std::sync::Arc::new(tokio::sync::Notify::new()) };
    recover_expired_tasks(&state).await?;
    // public aggregate network telemetry (cached summary + per-minute samples)
    tokio::spawn(network::sampler(state.db.clone(), api_models()));
    tokio::spawn(credits::finalizer(state.db.clone()));
    tokio::spawn(device::housekeeping(state.db.clone()));
    tokio::spawn(warmer::warmer(state.clone()));
    if let Some(region) = reputation::api_region() {
        tokio::spawn(regions::heartbeat(state.db.clone(), region));
    }
    tokio::spawn(regions::poll_relay_rtt(state.db.clone()));
    let dispatcher_state = state.clone();
    tokio::spawn(async move {
        loop {
            if let Err(error) = dispatch_outbox(&dispatcher_state).await {
                eprintln!("Redis outbox delivery will retry: {}", error.1);
            }
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
    });
    let mut dispatcher_lock = PgConnection::connect(&args.database_url).await?;
    let is_dispatcher: bool =
        sqlx::query_scalar("SELECT pg_try_advisory_lock(5494765677012332593)")
            .fetch_one(&mut dispatcher_lock)
            .await?;
    if is_dispatcher {
        let task_state = state.clone();
        tokio::spawn(async move {
            let _lock_connection = dispatcher_lock;
            task_dispatcher(task_state).await;
        });
    } else {
        eprintln!(
            "another API instance owns the task dispatcher lock; serving API without a second dispatcher"
        );
    }
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/users", post(create_user))
        .route("/v1/auth/discover", post(auth_discover))
        .route("/v1/auth/login/password", post(login_password))
        .route("/v1/auth/login/2fa", post(login_2fa))
        .route("/v1/auth/password/change", post(change_password))
        .route("/v1/auth/register/start", post(start_totp_registration))
        .route("/v1/auth/register/complete", post(complete_totp_registration))
        .route("/v1/auth/totp/login", post(totp_login))
        .route("/v1/auth/totp/setup", post(totp_setup))
        .route("/v1/auth/totp/confirm", post(totp_confirm))
        .route("/v1/auth/magic-link", post(request_magic_link))
        .route("/v1/auth/verify", post(verify_magic_link))
        .route("/v1/auth/device", post(device::start))
        .route("/v1/auth/device/lookup", post(device::lookup))
        .route("/v1/auth/device/approve", post(device::approve))
        .route("/v1/auth/device/token", post(device::token))
        .route("/v1/me", get(me).delete(delete_account))
        .route("/v1/me/delete-preview", get(delete_account_preview))
        .route("/v1/contributor-tokens", post(create_contributor_token))
        .route("/v1/api-tokens", get(list_api_tokens).post(create_api_token))
        .route("/v1/api-tokens/{id}", delete(revoke_api_token))
        .route("/v1/workers/register", post(register_worker))
        .route("/v1/workers", get(list_workers).post(create_worker_web))
        .route("/v1/workers/{id}", get(get_worker_web).patch(update_worker_web))
        .route("/v1/workers/{id}/rotate-token", post(rotate_worker_token))
        .route("/v1/worker-groups", get(list_worker_groups).post(create_worker_group))
        .route(
            "/v1/worker-groups/{id}",
            get(get_worker_group)
                .patch(update_worker_group)
                .delete(delete_worker_group),
        )
        .route("/v1/earnings", get(get_earnings))
        .route("/v1/payout-account", get(get_payout_account).put(upsert_payout_account))
        .route("/v1/workers/{id}/events", get(worker_events))
        .route("/v1/workers/{id}/heartbeat", post(worker_heartbeat))
        .route("/v1/workers/{id}/commands", post(publish_command))
        .route("/v1/tasks", post(create_task))
        .route("/v1/tasks/{id}", get(get_task))
        .route("/v1/tasks/{id}/claim", post(claim_task))
        .route("/v1/tasks/{id}/result", post(complete_task))
        .route("/v1/tasks/{id}/release", post(release_task))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(models))
        .route("/v1/credits", get(credits::get_credits))
        .route("/v1/credits/quote", post(credits::quote))
        .route("/v1/tokens", post(credits::create_scoped_token).get(credits::list_tokens))
        .route("/v1/tokens/{id}", delete(credits::delete_token))
        .route("/v1/tokens/revoke", post(revoke_tokens))
        .route("/v1/admin/credits/grant", post(credits::admin_grant))
        .route("/v1/admin/prefetch", post(warmer::admin_prefetch))
        .route("/v1/admin/residency/evict", post(warmer::admin_evict))
        .route("/v1/admin/residency/invalidate", post(warmer::admin_invalidate))
        .route("/v1/admin/planner/export", get(admin_planner_export))
        .route("/v1/sessions", post(credits::create_session))
        .route("/v1/sessions/{id}/settle", post(credits::settle_session))
        .route("/v1/sessions/{id}/renew", post(credits::renew_session))
        .route("/v1/usage", get(credits::usage))
        .route("/v1/workers/{id}/relay-ticket", post(credits::worker_relay_ticket))
        .route("/v1/workers/{id}/usage", post(credits::report_usage))
        .route("/v1/network/summary", get(network_summary))
        .route("/v1/network/workers", get(network_workers))
        .route("/v1/network/metrics", get(network_metrics))
        .route("/v1/network/history", get(network_history))
        .route("/v1/network/stream", get(network_stream))
        .route("/v1/network/planner", get(network_planner))
        .route("/v1/context", get(platform::get_context))
        .route("/v1/catalog/models", get(platform::catalog_models))
        .route("/v1/models/manage/jobs", get(platform::list_model_jobs))
        .route("/v1/models/manage/enable", post(platform::enable_model))
        .route("/v1/models/manage/disable", post(platform::disable_model))
        .route("/v1/models/manage/remove", post(platform::remove_model))
        .route("/v1/stats/public", get(platform::public_stats))
        .route("/v1/public/demo/config", get(demo::config))
        .route("/v1/public/demo/prompt", post(demo::run_prompt))
        .route("/v1/public/pools", get(platform::list_public_contribution_pools))
        .route("/v1/public/pools/{slug}", get(platform::get_public_pool_info))
        .route("/v1/badges/pool/{slug}", get(platform::pool_badge_svg))
        .route("/v1/pools", get(platform::list_pools).post(platform::create_pool))
        .route("/v1/pools/{slug}", get(platform::get_pool))
        .route(
            "/v1/pools/{slug}/authorize-contributor",
            post(platform::authorize_pool_contributor),
        )
        .route(
            "/v1/pools/{slug}/contribution-key/rotate",
            post(platform::rotate_pool_contribution_key),
        )
        .route(
            "/v1/pools/{slug}/api-keys",
            get(platform::list_pool_api_keys).post(platform::create_pool_api_key),
        )
        .route(
            "/v1/pools/{slug}/api-keys/{token_id}",
            delete(platform::revoke_pool_api_key),
        )
        .route("/v1/pools/{slug}/summary", get(platform::pool_summary))
        .route("/v1/pools/{slug}/stats", get(platform::pool_stats))
        .route("/v1/pools/{slug}/credits", get(platform::pool_credits))
        .route("/v1/pools/{slug}/credits/transfer", post(platform::transfer_pool_credits))
        .route("/v1/pools/{slug}/routing", axum::routing::put(platform::update_pool_routing))
        .route("/v1/pools/{slug}/routing/dry-run", post(platform::dry_run_routing))
        .route("/v1/pools/{slug}/grants", post(platform::create_pool_grant))
        .route("/v1/pools/{slug}/grants/{grant_id}", delete(platform::revoke_pool_grant))
        .route(
            "/v1/pools/{slug}/members",
            get(platform::list_pool_members).post(platform::add_pool_member),
        )
        .route(
            "/v1/pools/{slug}/members/{user_id}",
            axum::routing::patch(platform::update_pool_member).delete(platform::remove_pool_member),
        )
        .route(
            "/v1/pools/{slug}/contribution-tokens",
            get(platform::list_pool_contribution_tokens).post(platform::create_pool_contribution_token),
        )
        .route(
            "/v1/pools/{slug}/contribution-tokens/{token_id}",
            delete(platform::revoke_pool_contribution_token),
        )
        .route("/v1/workers/enroll", post(platform::enroll_worker))
        .route("/v1/workers/{id}/performance", get(worker_performance))
        .route("/v1/admin/workers/{id}/tier", post(admin_set_tier))
        .layer(RequestBodyLimitLayer::new(12 * 1024 * 1024))
        .layer(TraceLayer::new_for_http())
        .with_state(state);
    // LATENT0_API_PREWARM=0: no hosted-chat client (the private client path does not need it)
    if std::env::var_os("LATENT0_COORDINATOR_TOKEN").is_some() && std::env::var("LATENT0_API_PREWARM").map_or(true, |v| v != "0") {
        verified_client::prewarm(&api_models()[0]);
    }
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    eprintln!("Latent0 API listening on {}", listener.local_addr()?);
    // Relay rounds and SSE deltas are small latency-bound frames: disable Nagle.
    let listener = axum::serve::ListenerExt::tap_io(listener, |tcp: &mut tokio::net::TcpStream| {
        let _ = tcp.set_nodelay(true);
    });
    // peer addresses for per-client limits (device login); behind the local reverse proxy the
    // client is the proxy's X-Forwarded-For. Cap graceful drain at 2s so long-lived SSE streams
    // (`/v1/network/stream`) never stall `systemctl restart` for 90s and trigger Cloudflare 502s.
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let mut server_task = tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .with_graceful_shutdown(async {
            let _ = shutdown_rx.await;
        })
        .await
    });
    tokio::select! {
        res = &mut server_task => {
            res??;
            return Ok(());
        }
        _ = async {
            #[cfg(unix)]
            {
                let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = async {
                        if let Some(s) = sigterm.as_mut() {
                            s.recv().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    } => {}
                }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
        } => {
            let _ = shutdown_tx.send(());
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut server_task).await;
            server_task.abort();
        }
    }
    Ok(())
}

async fn health() -> Json<Value> {
    Json(json!({"status":"ok","service":"api","api_version":"v1"}))
}

#[derive(Deserialize, Default)]
struct CreateUserRequest {
    email: Option<String>,
}

#[derive(Deserialize)]
struct MagicLinkRequest {
    email: String,
    #[serde(default)]
    create: bool,
}

#[derive(Deserialize)]
struct VerifyMagicLinkRequest {
    token: String,
}

fn normalize_email(raw: &str) -> Result<String, ApiError> {
    let email = raw.trim().to_lowercase();
    let Some((local, domain)) = email.split_once('@') else {
        return Err(ApiError::bad("invalid email address"));
    };
    if local.is_empty() || domain.is_empty() || !domain.contains('.') || email.len() > 254 {
        return Err(ApiError::bad("invalid email address"));
    }
    Ok(email)
}

async fn issue_login_challenge(
    state: &AppState,
    user_id: Uuid,
    email: &str,
) -> Result<(), ApiError> {
    let token = random_token("magic");
    let challenge_id = Uuid::new_v4();
    sqlx::query(
        "INSERT INTO login_challenges (id, user_id, email, token_hash, expires_at) VALUES ($1, $2, $3, $4, now() + interval '15 minutes')",
    )
    .bind(challenge_id)
    .bind(user_id)
    .bind(email)
    .bind(hash_token(&token).to_vec())
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let web_base = std::env::var("LATENT0_WEB_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
    let link = format!("{}/auth/verify?token={token}", web_base.trim_end_matches('/'));
    eprintln!("============================================================");
    eprintln!("[Latent0 Auth] Passwordless login for {email}");
    eprintln!("Magic link:  {link}");
    eprintln!("Login token: {token}");
    eprintln!("============================================================");
    Ok(())
}

async fn create_user(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Result<Json<NewAccount>, ApiError> {
    let req: CreateUserRequest = if body.is_empty() {
        CreateUserRequest::default()
    } else {
        serde_json::from_slice(&body).map_err(|_| ApiError::bad("invalid JSON body"))?
    };
    let email = match req.email.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(normalize_email(raw)?),
        _ => None,
    };

    let user_id = Uuid::new_v4();
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let insert_res = sqlx::query("INSERT INTO users (id, email) VALUES ($1, $2)")
        .bind(user_id)
        .bind(&email)
        .execute(&mut *tx)
        .await;
    if let Err(err) = insert_res {
        if err
            .as_database_error()
            .and_then(|d| d.code())
            .is_some_and(|c| c == "23505")
        {
            return Err(ApiError::conflict("an account with that email already exists"));
        }
        return Err(ApiError::internal(err));
    }
    let user = issue_token_tx(&mut tx, user_id, "user", "CLI login").await?;
    let contributor = issue_token_tx(&mut tx, user_id, "contributor", "first contributor").await?;
    let api = issue_token_tx(&mut tx, user_id, "api", "default API key").await?;
    let grant = credits::signup_grant();
    if grant > 0 {
        sqlx::query("INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES($1,'grant',$2,'signup grant')")
            .bind(user_id)
            .bind(grant)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
    }
    tx.commit().await.map_err(ApiError::internal)?;
    Ok(Json(NewAccount {
        user_id,
        user_token: user.token,
        contributor_token: contributor.token,
        api_token: api.token,
    }))
}

#[derive(Deserialize)]
struct AuthDiscoverRequest {
    email: String,
}

#[derive(Deserialize)]
struct PasswordLoginRequest {
    email: String,
    password: String,
}

#[derive(Deserialize)]
struct Login2faRequest {
    challenge_id: Uuid,
    code: String,
}

#[derive(Deserialize)]
struct ChangePasswordRequest {
    #[serde(default)]
    current_password: Option<String>,
    new_password: String,
}

#[derive(Deserialize)]
struct TotpRegisterStartRequest {
    email: String,
    password: String,
}

#[derive(Deserialize)]
struct TotpRegisterCompleteRequest {
    registration_id: Uuid,
    code: String,
}

#[derive(Deserialize)]
struct TotpLoginRequest {
    #[allow(dead_code)]
    email: String,
    #[allow(dead_code)]
    code: String,
}

#[derive(Deserialize)]
struct TotpConfirmRequest {
    secret: String,
    code: String,
}

fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn bump_auth_rate(state: &AppState, key: &str, window_s: i64) -> Result<i64, ApiError> {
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

/// Step 1 of email-first sign-in (SAML SSO ready):
/// inspects the email/domain to decide whether to route to an enterprise SAML IdP or to
/// standard password + 2FA sign-in. Never reveals whether an individual email is registered.
async fn auth_discover(
    State(state): State<AppState>,
    Json(body): Json<AuthDiscoverRequest>,
) -> Result<Json<Value>, ApiError> {
    let email = normalize_email(&body.email)?;
    let sso_provider: Option<String> = sqlx::query_scalar(
        "SELECT sso_provider FROM users WHERE lower(email) = $1 AND sso_provider IS NOT NULL LIMIT 1",
    )
    .bind(&email)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?
    .flatten();

    if let Some(provider) = sso_provider {
        return Ok(Json(json!({
            "email": email,
            "method": "saml",
            "sso_enabled": true,
            "sso_provider": provider,
            "sso_url": Value::Null,
        })));
    }
    Ok(Json(json!({
        "email": email,
        "method": "password",
        "sso_enabled": false,
        "sso_provider": Value::Null,
        "sso_url": Value::Null,
    })))
}

/// Step 2 of sign-in: verify email + password. When TOTP 2FA is configured (mandatory on all
/// registered accounts), returns a short-lived single-use `challenge_id` instead of a session
/// token so the authenticator app acts as a true second factor.
async fn login_password(
    State(state): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(body): Json<PasswordLoginRequest>,
) -> Result<Json<Value>, ApiError> {
    let email = normalize_email(&body.email)?;
    if body.password.is_empty() || body.password.len() > 256 {
        return Err(ApiError::unauthorized());
    }
    let ip = device::client_ip(peer, &headers);
    if bump_auth_rate(&state, &format!("latent0:auth:pw-ip:{ip}"), 900).await? > 25 {
        return Err(ApiError::rate_limited(
            "too many sign-in attempts from this address; wait a few minutes",
        ));
    }
    if bump_auth_rate(&state, &format!("latent0:auth:pw-email:{email}"), 900).await? > 12 {
        return Err(ApiError::rate_limited(
            "too many sign-in attempts for this account; wait a few minutes",
        ));
    }

    let row = sqlx::query(
        "SELECT id, email, password_hash, totp_secret_b32, sso_provider
         FROM users
         WHERE lower(email) = $1",
    )
    .bind(&email)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?;

    // Dummy hash keeps response timing uniform for nonexistent accounts.
    const DUMMY_HASH: &str =
        "$pbkdf2-sha256$i=310000$00112233445566778899aabbccddeeff$0000000000000000000000000000000000000000000000000000000000000000";

    let (user_id, stored_hash, totp_secret, sso_provider): (
        Option<Uuid>,
        String,
        Option<String>,
        Option<String>,
    ) = match row {
        Some(r) => (
            Some(r.get::<Uuid, _>("id")),
            r.get::<Option<String>, _>("password_hash")
                .unwrap_or_else(|| DUMMY_HASH.to_owned()),
            r.get::<Option<String>, _>("totp_secret_b32"),
            r.get::<Option<String>, _>("sso_provider"),
        ),
        None => (None, DUMMY_HASH.to_owned(), None, None),
    };

    if sso_provider.is_some() {
        return Err(ApiError::bad(
            "this account signs in with SAML SSO rather than a password",
        ));
    }

    let pw = body.password.clone();
    let hash_for_check = stored_hash.clone();
    let valid = tokio::task::spawn_blocking(move || password::verify_password(&pw, &hash_for_check))
        .await
        .map_err(ApiError::internal)?;

    let Some(user_id) = user_id else {
        return Err(ApiError(
            StatusCode::UNAUTHORIZED,
            "Invalid email or password.".into(),
        ));
    };
    if !valid {
        return Err(ApiError(
            StatusCode::UNAUTHORIZED,
            "Invalid email or password.".into(),
        ));
    }

    if totp_secret.is_some() {
        let challenge_id = Uuid::new_v4();
        sqlx::query(
            "INSERT INTO two_factor_challenges (id, user_id, expires_at)
             VALUES ($1, $2, now() + interval '5 minutes')",
        )
        .bind(challenge_id)
        .bind(user_id)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
        return Ok(Json(json!({
            "status": "requires_2fa",
            "challenge_id": challenge_id,
            "email": email,
            "two_factor_method": "totp",
            "expires_in_seconds": 300,
        })));
    }

    // Account has a password but no TOTP configured yet — sign in and prompt 2FA setup.
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let user = issue_token_tx(&mut tx, user_id, "user", "password login").await?;
    tx.commit().await.map_err(ApiError::internal)?;
    Ok(Json(json!({
        "status": "authenticated",
        "user_id": user_id,
        "email": email,
        "user_token": user.token,
        "totp_enabled": false,
    })))
}

/// Step 3 of sign-in: complete 2-factor authentication using the 6-digit TOTP authenticator code
/// against the short-lived `challenge_id` issued by `POST /v1/auth/login/password`.
async fn login_2fa(
    State(state): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(body): Json<Login2faRequest>,
) -> Result<Json<Value>, ApiError> {
    let ip = device::client_ip(peer, &headers);
    if bump_auth_rate(&state, &format!("latent0:auth:2fa-ip:{ip}"), 900).await? > 25 {
        return Err(ApiError::rate_limited(
            "too many 2FA verification attempts; wait a few minutes",
        ));
    }

    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let row = sqlx::query(
        "SELECT c.user_id, u.email, u.totp_secret_b32, u.totp_last_step
         FROM two_factor_challenges c
         JOIN users u ON u.id = c.user_id
         WHERE c.id = $1 AND c.consumed_at IS NULL AND c.expires_at > now()
         FOR UPDATE OF c, u",
    )
    .bind(body.challenge_id)
    .fetch_optional(&mut *tx)
    .await
    .map_err(ApiError::internal)?
    .ok_or_else(|| {
        ApiError(
            StatusCode::UNAUTHORIZED,
            "2FA sign-in session expired or invalid; please sign in again.".into(),
        )
    })?;

    let user_id: Uuid = row.get("user_id");
    let email: Option<String> = row.get("email");
    let secret: String = row
        .get::<Option<String>, _>("totp_secret_b32")
        .ok_or_else(ApiError::unauthorized)?;
    let last_step: Option<i64> = row.get("totp_last_step");

    let matched_step = totp::verify_totp_code(&secret, &body.code, unix_now_secs(), last_step)
        .ok_or_else(|| {
            ApiError(
                StatusCode::UNAUTHORIZED,
                "Invalid or already-used 6-digit authenticator code.".into(),
            )
        })?;

    sqlx::query("UPDATE two_factor_challenges SET consumed_at = now() WHERE id = $1")
        .bind(body.challenge_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;

    sqlx::query("UPDATE users SET totp_last_step = $1 WHERE id = $2")
        .bind(matched_step)
        .bind(user_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;

    let user = issue_token_tx(&mut tx, user_id, "user", "password+2FA login").await?;
    tx.commit().await.map_err(ApiError::internal)?;

    Ok(Json(json!({
        "status": "authenticated",
        "user_id": user_id,
        "email": email,
        "user_token": user.token,
        "totp_enabled": true,
    })))
}

/// Set or change password for a signed-in user (verifies current password if already set).
async fn change_password(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ChangePasswordRequest>,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    if let Err(msg) = password::validate_password_policy(&body.new_password) {
        return Err(ApiError::bad(msg));
    }
    let existing_hash: Option<String> =
        sqlx::query_scalar("SELECT password_hash FROM users WHERE id = $1")
            .bind(principal.user_id)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?
            .flatten();
    if let Some(existing) = existing_hash {
        let cur = body.current_password.unwrap_or_default();
        let ok = tokio::task::spawn_blocking(move || password::verify_password(&cur, &existing))
            .await
            .map_err(ApiError::internal)?;
        if !ok {
            return Err(ApiError(
                StatusCode::UNAUTHORIZED,
                "Current password is incorrect.".into(),
            ));
        }
    }
    let new_pw = body.new_password.clone();
    let new_hash = tokio::task::spawn_blocking(move || password::hash_password(&new_pw))
        .await
        .map_err(ApiError::internal)?;
    sqlx::query("UPDATE users SET password_hash = $1 WHERE id = $2")
        .bind(&new_hash)
        .bind(principal.user_id)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    Ok(Json(json!({ "password_updated": true })))
}

/// Step 1 of registration (zero outbound email required):
/// validates email uniqueness and password strength, hashes the password, and returns a fresh
/// RFC 6238 Base32 secret + `otpauth://` URI so the user configures mandatory 2FA before activation.
async fn start_totp_registration(
    State(state): State<AppState>,
    Json(body): Json<TotpRegisterStartRequest>,
) -> Result<Json<Value>, ApiError> {
    let email = normalize_email(&body.email)?;
    if let Err(msg) = password::validate_password_policy(&body.password) {
        return Err(ApiError::bad(msg));
    }
    let exists: Option<Uuid> =
        sqlx::query_scalar("SELECT id FROM users WHERE lower(email) = $1")
            .bind(&email)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?;
    if exists.is_some() {
        return Err(ApiError::conflict("an account with that email already exists"));
    }
    let pw = body.password.clone();
    let pw_hash = tokio::task::spawn_blocking(move || password::hash_password(&pw))
        .await
        .map_err(ApiError::internal)?;
    let reg_id = Uuid::new_v4();
    let secret = totp::generate_secret_b32();
    let uri = totp::otpauth_uri("Latent0", &email, &secret);
    sqlx::query(
        "INSERT INTO pending_registrations (id, email, password_hash, totp_secret_b32, expires_at)
         VALUES ($1, $2, $3, $4, now() + interval '15 minutes')",
    )
    .bind(reg_id)
    .bind(&email)
    .bind(&pw_hash)
    .bind(&secret)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;
    Ok(Json(json!({
        "registration_id": reg_id,
        "email": email,
        "secret": secret,
        "otpauth_uri": uri,
        "digits": totp::TOTP_DIGITS,
        "period": totp::TOTP_PERIOD_SECS,
        "expires_in_seconds": 900,
    })))
}

/// Step 2 of registration: verifies the 6-digit authenticator code against the pending
/// registration, then atomically creates the user with both password AND mandatory TOTP 2FA enabled.
async fn complete_totp_registration(
    State(state): State<AppState>,
    Json(body): Json<TotpRegisterCompleteRequest>,
) -> Result<Json<Value>, ApiError> {
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let row = sqlx::query(
        "SELECT email, password_hash, totp_secret_b32
         FROM pending_registrations
         WHERE id = $1 AND consumed_at IS NULL AND expires_at > now()
         FOR UPDATE",
    )
    .bind(body.registration_id)
    .fetch_optional(&mut *tx)
    .await
    .map_err(ApiError::internal)?
    .ok_or_else(|| ApiError::bad("registration session expired or invalid; please start again"))?;

    let email: String = row.get("email");
    let password_hash: Option<String> = row.get("password_hash");
    let password_hash = password_hash
        .ok_or_else(|| ApiError::bad("registration session missing password; please start again"))?;
    let secret: String = row.get("totp_secret_b32");
    let matched_step = totp::verify_totp_code(&secret, &body.code, unix_now_secs(), None)
        .ok_or_else(|| {
            ApiError::bad(
                "invalid 6-digit authenticator code; verify the code in your authenticator app and try again",
            )
        })?;

    let user_id = Uuid::new_v4();
    let insert_res = sqlx::query(
        "INSERT INTO users (id, email, password_hash, totp_secret_b32, totp_enabled_at, totp_last_step)
         VALUES ($1, $2, $3, $4, now(), $5)",
    )
    .bind(user_id)
    .bind(&email)
    .bind(&password_hash)
    .bind(&secret)
    .bind(matched_step)
    .execute(&mut *tx)
    .await;
    if let Err(err) = insert_res {
        if err
            .as_database_error()
            .and_then(|d| d.code())
            .is_some_and(|c| c == "23505")
        {
            return Err(ApiError::conflict("an account with that email already exists"));
        }
        return Err(ApiError::internal(err));
    }

    sqlx::query("UPDATE pending_registrations SET consumed_at = now() WHERE id = $1")
        .bind(body.registration_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;

    let user = issue_token_tx(&mut tx, user_id, "user", "password+2FA signup").await?;
    let contributor = issue_token_tx(&mut tx, user_id, "contributor", "first contributor").await?;
    let api = issue_token_tx(&mut tx, user_id, "api", "default API key").await?;
    let grant = credits::signup_grant();
    if grant > 0 {
        sqlx::query(
            "INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES($1,'grant',$2,'signup grant')",
        )
        .bind(user_id)
        .bind(grant)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    }
    tx.commit().await.map_err(ApiError::internal)?;

    Ok(Json(json!({
        "user_id": user_id,
        "email": email,
        "user_token": user.token,
        "contributor_token": contributor.token,
        "api_token": api.token,
        "totp_enabled": true,
    })))
}

/// Deprecated TOTP-only login endpoint: authenticator is strictly a second factor after password.
async fn totp_login(
    State(_state): State<AppState>,
    Json(_body): Json<TotpLoginRequest>,
) -> Result<Json<Value>, ApiError> {
    Err(ApiError::bad(
        "authenticator-only login is disabled; sign in with your password first (/v1/auth/login/password), then verify 2FA (/v1/auth/login/2fa)",
    ))
}

/// Generate a fresh TOTP secret for an already-authenticated user (to enable or rotate 2FA).
async fn totp_setup(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let email: Option<String> = sqlx::query_scalar("SELECT email FROM users WHERE id = $1")
        .bind(principal.user_id)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?
        .flatten();
    let label = email.unwrap_or_else(|| principal.user_id.to_string());
    let secret = totp::generate_secret_b32();
    let uri = totp::otpauth_uri("Latent0", &label, &secret);
    Ok(Json(json!({
        "email": label,
        "secret": secret,
        "otpauth_uri": uri,
        "digits": totp::TOTP_DIGITS,
        "period": totp::TOTP_PERIOD_SECS,
    })))
}

/// Confirm & activate TOTP 2FA on an already-authenticated account.
async fn totp_confirm(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<TotpConfirmRequest>,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let secret_clean = body.secret.trim().to_ascii_uppercase();
    let decoded = totp::base32_decode(&secret_clean)
        .filter(|b| b.len() >= 16 && b.len() <= 64)
        .ok_or_else(|| ApiError::bad("invalid TOTP secret"))?;
    let _ = decoded;
    let matched_step = totp::verify_totp_code(&secret_clean, &body.code, unix_now_secs(), None)
        .ok_or_else(|| ApiError::bad("invalid 6-digit authenticator code"))?;
    sqlx::query(
        "UPDATE users SET totp_secret_b32 = $1, totp_enabled_at = now(), totp_last_step = $2 WHERE id = $3",
    )
    .bind(&secret_clean)
    .bind(matched_step)
    .bind(principal.user_id)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;
    Ok(Json(json!({ "totp_enabled": true })))
}

async fn request_magic_link(
    State(state): State<AppState>,
    Json(body): Json<MagicLinkRequest>,
) -> Result<Json<Value>, ApiError> {
    let email = normalize_email(&body.email)?;
    let existing: Option<Uuid> =
        sqlx::query_scalar("SELECT id FROM users WHERE lower(email) = $1")
            .bind(&email)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?;

    let user_id = match existing {
        Some(id) => id,
        None if body.create => {
            let new_id = Uuid::new_v4();
            let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
            sqlx::query("INSERT INTO users (id, email) VALUES ($1, $2)")
                .bind(new_id)
                .bind(&email)
                .execute(&mut *tx)
                .await
                .map_err(ApiError::internal)?;
            let _ = issue_token_tx(&mut tx, new_id, "contributor", "first contributor").await?;
            let _ = issue_token_tx(&mut tx, new_id, "api", "default API key").await?;
            tx.commit().await.map_err(ApiError::internal)?;
            new_id
        }
        None => {
            return Err(ApiError::not_found());
        }
    };

    issue_login_challenge(&state, user_id, &email).await?;
    Ok(Json(json!({
        "sent": true,
        "email": email,
        "expires_in_seconds": 900
    })))
}

async fn verify_magic_link(
    State(state): State<AppState>,
    Json(body): Json<VerifyMagicLinkRequest>,
) -> Result<Json<Value>, ApiError> {
    let token = body.token.trim();
    if token.is_empty() {
        return Err(ApiError::bad("token is required"));
    }
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let row = sqlx::query(
        "UPDATE login_challenges SET consumed_at = now() WHERE token_hash = $1 AND consumed_at IS NULL AND expires_at > now() RETURNING user_id, email",
    )
    .bind(hash_token(token).to_vec())
    .fetch_optional(&mut *tx)
    .await
    .map_err(ApiError::internal)?
    .ok_or_else(ApiError::unauthorized)?;

    let user_id: Uuid = row.get("user_id");
    let email: String = row.get("email");
    let user = issue_token_tx(&mut tx, user_id, "user", "email login").await?;
    tx.commit().await.map_err(ApiError::internal)?;

    Ok(Json(json!({
        "user_id": user_id,
        "email": email,
        "user_token": user.token
    })))
}

async fn issue_token_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    user_id: Uuid,
    kind: &str,
    label: &str,
) -> Result<TokenCreated, ApiError> {
    let token_id = Uuid::new_v4();
    let token = random_token(kind);
    sqlx::query("INSERT INTO tokens (id,user_id,kind,label,token_hash) VALUES ($1,$2,$3,$4,$5)")
        .bind(token_id)
        .bind(user_id)
        .bind(kind)
        .bind(label)
        .bind(hash_token(&token).to_vec())
        .execute(&mut **tx)
        .await
        .map_err(ApiError::internal)?;
    Ok(TokenCreated {
        token_id,
        token,
        label: label.to_owned(),
    })
}

async fn issue_token(
    state: &AppState,
    user_id: Uuid,
    kind: &str,
    label: &str,
) -> Result<TokenCreated, ApiError> {
    let token_id = Uuid::new_v4();
    let token = random_token(kind);
    sqlx::query("INSERT INTO tokens (id,user_id,kind,label,token_hash) VALUES ($1,$2,$3,$4,$5)")
        .bind(token_id)
        .bind(user_id)
        .bind(kind)
        .bind(label)
        .bind(hash_token(&token).to_vec())
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    Ok(TokenCreated {
        token_id,
        token,
        label: label.to_owned(),
    })
}

async fn create_contributor_token(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<NewToken>,
) -> Result<Json<TokenCreated>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    Ok(Json(
        issue_token(
            &state,
            principal.user_id,
            "contributor",
            &checked_label(body.label)?,
        )
        .await?,
    ))
}

async fn create_api_token(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<NewToken>,
) -> Result<Json<TokenCreated>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    Ok(Json(
        issue_token(
            &state,
            principal.user_id,
            "api",
            &checked_label(body.label)?,
        )
        .await?,
    ))
}

async fn list_api_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let rows = sqlx::query(
        "SELECT id, label, created_at FROM tokens WHERE user_id=$1 AND kind='api' AND revoked_at IS NULL ORDER BY created_at DESC",
    )
    .bind(principal.user_id)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let tokens = rows
        .into_iter()
        .map(|r| {
            json!({
                "id": r.get::<Uuid, _>("id"),
                "label": r.get::<String, _>("label"),
                "created_at": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
            })
        })
        .collect::<Vec<_>>();
    Ok(Json(json!({"object": "list", "data": tokens})))
}

async fn revoke_api_token(
    State(state): State<AppState>,
    Path(token_id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let updated = sqlx::query(
        "UPDATE tokens SET revoked_at = now() WHERE id=$1 AND user_id=$2 AND kind='api' AND revoked_at IS NULL",
    )
    .bind(token_id)
    .bind(principal.user_id)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?;
    if updated.rows_affected() == 0 {
        return Err(ApiError::not_found());
    }
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct RevokeTokensRequest {
    tokens: Vec<String>,
}

/// `POST /v1/tokens/revoke` (logout): revoke the listed raw tokens. A login token may revoke any
/// token of its own account; any other token may revoke only itself. Unknown or foreign tokens
/// are skipped silently (no oracle for other accounts' tokens). Returns how many were revoked.
async fn revoke_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<RevokeTokensRequest>,
) -> Result<Json<Value>, ApiError> {
    if body.tokens.is_empty() || body.tokens.len() > 64 {
        return Err(ApiError::bad("tokens must list 1 to 64 tokens"));
    }
    let principal = authenticate(&state, &headers, &["user", "api", "contributor"]).await?;
    let is_login: bool = sqlx::query_scalar("SELECT kind='user' OR 'account' = ANY(scopes) FROM tokens WHERE id=$1")
        .bind(principal.token_id)
        .fetch_one(&state.db)
        .await
        .map_err(ApiError::internal)?;
    let hashes: Vec<Vec<u8>> = body.tokens.iter().map(|t| hash_token(t.trim()).to_vec()).collect();
    let revoked = sqlx::query(
        "UPDATE tokens SET revoked_at=now() WHERE user_id=$1 AND revoked_at IS NULL AND token_hash = ANY($2) AND ($3 OR id=$4)",
    )
    .bind(principal.user_id)
    .bind(&hashes)
    .bind(is_login)
    .bind(principal.token_id)
    .execute(&state.db)
    .await
    .map_err(ApiError::internal)?
    .rows_affected();
    Ok(Json(json!({"revoked": revoked})))
}

fn checked_label(label: String) -> Result<String, ApiError> {
    let label = label.trim();
    if label.is_empty() || label.len() > 80 {
        return Err(ApiError::bad("label must contain 1 to 80 characters"));
    }
    Ok(label.to_owned())
}

async fn me(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let row = sqlx::query("SELECT email, (password_hash IS NOT NULL) AS has_password, (totp_secret_b32 IS NOT NULL) AS totp_enabled, sso_provider, (SELECT count(*) FROM tokens WHERE user_id=$1 AND kind='contributor' AND revoked_at IS NULL) AS contributor_tokens, (SELECT count(*) FROM tokens WHERE user_id=$1 AND kind='api' AND revoked_at IS NULL) AS api_tokens, (SELECT count(*) FROM workers WHERE user_id=$1) AS workers, (SELECT count(*) FROM worker_groups WHERE user_id=$1) AS worker_groups FROM users WHERE id=$1")
        .bind(principal.user_id).fetch_one(&state.db).await.map_err(ApiError::internal)?;
    Ok(Json(
        json!({
            "user_id": principal.user_id,
            "email": row.get::<Option<String>, _>("email"),
            "has_password": row.get::<bool, _>("has_password"),
            "totp_enabled": row.get::<bool, _>("totp_enabled"),
            "sso_provider": row.get::<Option<String>, _>("sso_provider"),
            "contributor_tokens": row.get::<i64, _>("contributor_tokens"),
            "api_tokens": row.get::<i64, _>("api_tokens"),
            "workers": row.get::<i64, _>("workers"),
            "worker_groups": row.get::<i64, _>("worker_groups")
        }),
    ))
}

#[derive(Deserialize, Default)]
struct DeleteAccountRequest {
    #[serde(default)]
    confirm: String,
    #[serde(default)]
    password: Option<String>,
}

/// Preview which pools will be deleted vs transferred if the signed-in user deletes their account.
async fn delete_account_preview(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let uid = principal.user_id;

    let rows = sqlx::query(
        "SELECT p.id, p.slug, p.name, p.kind, p.owner_user_id,
                (p.owner_user_id = $1 OR EXISTS (
                    SELECT 1 FROM pool_members m
                    WHERE m.pool_id = p.id AND m.user_id = $1 AND m.role = 'owner'
                )) AS user_is_owner,
                (SELECT count(DISTINCT owner_uid) FROM (
                    SELECT p.owner_user_id AS owner_uid WHERE p.owner_user_id <> $1
                    UNION
                    SELECT m2.user_id AS owner_uid FROM pool_members m2
                    WHERE m2.pool_id = p.id AND m2.user_id <> $1 AND m2.role = 'owner'
                ) other_owners) AS other_owners_count,
                (SELECT m3.role FROM pool_members m3 WHERE m3.pool_id = p.id AND m3.user_id = $1 LIMIT 1) AS member_role
         FROM pools p
         WHERE p.kind <> 'public'
           AND p.id <> $2
           AND (
               p.owner_user_id = $1
               OR EXISTS (SELECT 1 FROM pool_members m WHERE m.pool_id = p.id AND m.user_id = $1)
           )
         ORDER BY p.created_at ASC",
    )
    .bind(uid)
    .bind(platform::PUBLIC_POOL_ID)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let mut pools_to_delete = Vec::new();
    let mut pools_to_transfer = Vec::new();
    let mut pools_leaving = Vec::new();

    for r in rows {
        let id: Uuid = r.get("id");
        let slug: String = r.get("slug");
        let name: String = r.get("name");
        let kind: String = r.get("kind");
        let user_is_owner: bool = r.get("user_is_owner");
        let other_owners: i64 = r.get("other_owners_count");
        let member_role: Option<String> = r.get("member_role");

        if user_is_owner {
            if other_owners > 0 {
                pools_to_transfer.push(json!({
                    "id": id,
                    "slug": slug,
                    "name": name,
                    "kind": kind,
                    "other_owners": other_owners,
                }));
            } else {
                pools_to_delete.push(json!({
                    "id": id,
                    "slug": slug,
                    "name": name,
                    "kind": kind,
                }));
            }
        } else {
            pools_leaving.push(json!({
                "id": id,
                "slug": slug,
                "name": name,
                "kind": kind,
                "role": member_role.unwrap_or_else(|| "member".to_string()),
            }));
        }
    }

    Ok(Json(json!({
        "pools_to_delete": pools_to_delete,
        "pools_to_transfer": pools_to_transfer,
        "pools_leaving": pools_leaving,
    })))
}

/// Permanently delete the signed-in user's account.
///
/// Atomically deletes every non-public pool where the user is the last user with `owner` rights,
/// transfers primary ownership on pools that have another `owner`, cleans up non-cascading
/// references, and deletes the user record (cascading tokens, workers, credentials, etc.).
async fn delete_account(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<DeleteAccountRequest>,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let uid = principal.user_id;

    if uid == platform::PUBLIC_VOLUNTEER_USER_ID {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "System volunteer account cannot be deleted.".into(),
        ));
    }

    if body.confirm.trim() != "DELETE" {
        return Err(ApiError::bad(
            "Type DELETE in the confirmation field to permanently delete your account.",
        ));
    }

    let existing_hash: Option<String> =
        sqlx::query_scalar("SELECT password_hash FROM users WHERE id = $1")
            .bind(uid)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?
            .flatten();

    if let Some(existing) = existing_hash {
        let supplied = body.password.unwrap_or_default();
        if supplied.is_empty() {
            return Err(ApiError(
                StatusCode::UNAUTHORIZED,
                "Enter your current password to confirm account deletion.".into(),
            ));
        }
        let ok = tokio::task::spawn_blocking(move || password::verify_password(&supplied, &existing))
            .await
            .map_err(ApiError::internal)?;
        if !ok {
            return Err(ApiError(
                StatusCode::UNAUTHORIZED,
                "Current password is incorrect.".into(),
            ));
        }
    }

    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;

    // Inspect all non-public pools where this user has owner rights (either as primary
    // `pools.owner_user_id` or via `pool_members.role = 'owner'`).
    let owned_pools = sqlx::query(
        "SELECT p.id, p.slug, p.name, p.owner_user_id
         FROM pools p
         WHERE p.kind <> 'public'
           AND p.id <> $2
           AND (
               p.owner_user_id = $1
               OR EXISTS (
                   SELECT 1 FROM pool_members m
                   WHERE m.pool_id = p.id AND m.user_id = $1 AND m.role = 'owner'
               )
           )
         FOR UPDATE OF p",
    )
    .bind(uid)
    .bind(platform::PUBLIC_POOL_ID)
    .fetch_all(&mut *tx)
    .await
    .map_err(ApiError::internal)?;

    let mut deleted_pools = Vec::new();
    let mut transferred_pools = Vec::new();

    for row in owned_pools {
        let pool_id: Uuid = row.get("id");
        let slug: String = row.get("slug");
        let name: String = row.get("name");
        let current_owner: Uuid = row.get("owner_user_id");

        // Find another distinct user with owner rights on this pool.
        let other_owner: Option<Uuid> = sqlx::query_scalar(
            "SELECT user_id FROM (
                 SELECT owner_user_id AS user_id, TIMESTAMPTZ 'epoch' AS joined_at
                 FROM pools
                 WHERE id = $1 AND owner_user_id <> $2
                 UNION
                 SELECT user_id, joined_at
                 FROM pool_members
                 WHERE pool_id = $1 AND user_id <> $2 AND role = 'owner'
             ) owners
             ORDER BY joined_at ASC, user_id ASC
             LIMIT 1",
        )
        .bind(pool_id)
        .bind(uid)
        .fetch_optional(&mut *tx)
        .await
        .map_err(ApiError::internal)?;

        if let Some(next_owner) = other_owner {
            if current_owner == uid {
                sqlx::query(
                    "UPDATE pools SET owner_user_id = $2, updated_at = now() WHERE id = $1",
                )
                .bind(pool_id)
                .bind(next_owner)
                .execute(&mut *tx)
                .await
                .map_err(ApiError::internal)?;
            }
            sqlx::query(
                "INSERT INTO pool_members (pool_id, user_id, role)
                 VALUES ($1, $2, 'owner')
                 ON CONFLICT (pool_id, user_id) DO UPDATE SET role = 'owner'",
            )
            .bind(pool_id)
            .bind(next_owner)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;

            transferred_pools.push(json!({
                "id": pool_id,
                "slug": slug,
                "name": name,
                "new_owner_user_id": next_owner,
            }));
        } else {
            // Last user on this pool with owner rights -> permanently delete the pool.
            sqlx::query("DELETE FROM pools WHERE id = $1")
                .bind(pool_id)
                .execute(&mut *tx)
                .await
                .map_err(ApiError::internal)?;

            deleted_pools.push(json!({
                "id": pool_id,
                "slug": slug,
                "name": name,
            }));
        }
    }

    // Reassign non-cascading attribution FKs on any surviving pools (e.g. transferred or
    // admin-managed pools) so deleting the user record never violates FK constraints.
    sqlx::query(
        "UPDATE pool_permission_grants g
         SET granted_by = p.owner_user_id
         FROM pools p
         WHERE g.pool_id = p.id AND g.granted_by = $1",
    )
    .bind(uid)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;

    sqlx::query(
        "UPDATE pool_contribution_tokens t
         SET created_by = p.owner_user_id
         FROM pools p
         WHERE t.pool_id = p.id AND t.created_by = $1",
    )
    .bind(uid)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;

    // Delete historical tasks submitted by this user (tasks.user_id has no ON DELETE CASCADE).
    sqlx::query("DELETE FROM tasks WHERE user_id = $1")
        .bind(uid)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;

    // Delete the user (cascades tokens, workers, worker_groups, pool_members, credits,
    // payout_accounts, daily_earnings, device sessions, 2FA/login challenges, identities, etc.).
    let deleted = sqlx::query("DELETE FROM users WHERE id = $1")
        .bind(uid)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;

    if deleted.rows_affected() == 0 {
        return Err(ApiError::not_found());
    }

    tx.commit().await.map_err(ApiError::internal)?;

    eprintln!(
        "user account deleted: user_id={} deleted_pools={} transferred_pools={}",
        uid,
        deleted_pools.len(),
        transferred_pools.len(),
    );

    Ok(Json(json!({
        "deleted": true,
        "user_id": uid,
        "deleted_pools": deleted_pools,
        "transferred_pools": transferred_pools,
    })))
}

#[derive(Deserialize)]
struct WebWorkerCreate {
    worker_id: Option<String>,
    name: Option<String>,
    display_name: Option<String>,
    endpoint_url: Option<String>,
    capabilities: Option<Vec<String>>,
    group_id: Option<Uuid>,
}

#[derive(Deserialize)]
struct WebWorkerPatch {
    display_name: Option<String>,
    /// UUID string to assign to a group, or "" to remove from group.
    group_id: Option<String>,
    state: Option<String>,
}

fn validate_worker_id(id: &str) -> Result<(), ApiError> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        return Err(ApiError::bad(
            "worker_id must be 1..=128 alphanumeric, '-', '_', or '.' characters",
        ));
    }
    Ok(())
}

fn slugify_worker_id(name: &str) -> String {
    let mut slug: String = name
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let slug = slug.trim_matches('-');
    let prefix = if slug.is_empty() { "worker" } else { slug };
    let short_id = &Uuid::new_v4().to_string()[..8];
    let mut out = format!("{}-{}", &prefix[..prefix.len().min(48)], short_id);
    if out.len() > 128 {
        out.truncate(128);
    }
    out
}

async fn create_worker_web(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<WebWorkerCreate>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let display_name = body
        .name
        .as_deref()
        .or(body.display_name.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(80).collect::<String>());

    let worker_id = match body.worker_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => {
            validate_worker_id(id)?;
            id.to_owned()
        }
        None => {
            let Some(ref n) = display_name else {
                return Err(ApiError::bad("name is required"));
            };
            slugify_worker_id(n)
        }
    };

    let endpoint_url = body.endpoint_url.as_deref().unwrap_or("").trim();
    if !endpoint_url.is_empty()
        && !(endpoint_url.starts_with("ws://") || endpoint_url.starts_with("wss://"))
    {
        return Err(ApiError::bad("endpoint_url must start with ws:// or wss://"));
    }
    if let Some(gid) = body.group_id {
        let owns_group: Option<Uuid> =
            sqlx::query_scalar("SELECT id FROM worker_groups WHERE id=$1 AND user_id=$2")
                .bind(gid)
                .bind(principal.user_id)
                .fetch_optional(&state.db)
                .await
                .map_err(ApiError::internal)?;
        if owns_group.is_none() {
            return Err(ApiError::bad("group_id not found"));
        }
    }
    let capabilities = body.capabilities.unwrap_or_default();
    let slots = session_slots(&capabilities);

    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let token = issue_token_tx(
        &mut tx,
        principal.user_id,
        "contributor",
        &format!("worker:{worker_id}"),
    )
    .await?;

    let inserted = sqlx::query(
        "INSERT INTO workers(id,user_id,contributor_token_id,contributor_token,public_key,endpoint_url,capabilities,state,session_slots,group_id,display_name) VALUES($1,$2,$3,$4,'',$5,$6,'offline',$7,$8,$9) ON CONFLICT(id) DO NOTHING",
    )
    .bind(&worker_id)
    .bind(principal.user_id)
    .bind(token.token_id)
    .bind(&token.token)
    .bind(endpoint_url)
    .bind(json!(capabilities))
    .bind(slots)
    .bind(body.group_id)
    .bind(&display_name)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;

    if inserted.rows_affected() == 0 {
        return Err(ApiError::conflict("a worker with that id already exists"));
    }
    tx.commit().await.map_err(ApiError::internal)?;

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "worker_id": worker_id,
            "display_name": display_name,
            "endpoint_url": endpoint_url,
            "capabilities": capabilities,
            "session_slots": slots,
            "group_id": body.group_id,
            "contributor_token": token.token,
            "state": "offline"
        })),
    ))
}

async fn get_worker_web(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let sql = format!("{WORKER_SELECT_SQL} WHERE w.id=$1 AND w.user_id=$2");
    let row = sqlx::query(&sql)
        .bind(&worker_id)
        .bind(principal.user_id)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?
        .ok_or_else(ApiError::not_found)?;

    let mut val = row_to_worker_json(&row);
    let contributor_token: Option<String> = sqlx::query_scalar(
        "SELECT contributor_token FROM workers WHERE id=$1 AND user_id=$2",
    )
    .bind(&worker_id)
    .bind(principal.user_id)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?
    .flatten();
    val["contributor_token"] = json!(contributor_token);
    Ok(Json(val))
}

async fn rotate_worker_token(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let old_token_id: Option<Option<Uuid>> = sqlx::query_scalar(
        "SELECT contributor_token_id FROM workers WHERE id=$1 AND user_id=$2",
    )
    .bind(&worker_id)
    .bind(principal.user_id)
    .fetch_optional(&mut *tx)
    .await
    .map_err(ApiError::internal)?;

    let Some(old_tid) = old_token_id else {
        return Err(ApiError::not_found());
    };
    if let Some(tid) = old_tid {
        sqlx::query("UPDATE tokens SET revoked_at=now() WHERE id=$1 AND user_id=$2")
            .bind(tid)
            .bind(principal.user_id)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
    }
    let token = issue_token_tx(
        &mut tx,
        principal.user_id,
        "contributor",
        &format!("worker:{worker_id}"),
    )
    .await?;
    sqlx::query(
        "UPDATE workers SET contributor_token_id=$1, contributor_token=$2 WHERE id=$3 AND user_id=$4",
    )
    .bind(token.token_id)
    .bind(&token.token)
    .bind(&worker_id)
    .bind(principal.user_id)
    .execute(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    tx.commit().await.map_err(ApiError::internal)?;

    Ok(Json(json!({
        "worker_id": worker_id,
        "contributor_token": token.token
    })))
}

async fn update_worker_web(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<WebWorkerPatch>,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let exists: Option<String> =
        sqlx::query_scalar("SELECT id FROM workers WHERE id=$1 AND user_id=$2")
            .bind(&worker_id)
            .bind(principal.user_id)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?;
    if exists.is_none() {
        return Err(ApiError::not_found());
    }

    if let Some(ref name) = body.display_name {
        let trimmed = name.trim();
        let val: Option<String> = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.chars().take(80).collect())
        };
        sqlx::query("UPDATE workers SET display_name=$1 WHERE id=$2 AND user_id=$3")
            .bind(val)
            .bind(&worker_id)
            .bind(principal.user_id)
            .execute(&state.db)
            .await
            .map_err(ApiError::internal)?;
    }

    if let Some(ref gid_raw) = body.group_id {
        let gid: Option<Uuid> = if gid_raw.trim().is_empty() {
            None
        } else {
            let parsed = Uuid::parse_str(gid_raw.trim())
                .map_err(|_| ApiError::bad("group_id must be a valid UUID or empty"))?;
            let owns: Option<Uuid> =
                sqlx::query_scalar("SELECT id FROM worker_groups WHERE id=$1 AND user_id=$2")
                    .bind(parsed)
                    .bind(principal.user_id)
                    .fetch_optional(&state.db)
                    .await
                    .map_err(ApiError::internal)?;
            if owns.is_none() {
                return Err(ApiError::bad("group_id not found"));
            }
            Some(parsed)
        };
        sqlx::query("UPDATE workers SET group_id=$1 WHERE id=$2 AND user_id=$3")
            .bind(gid)
            .bind(&worker_id)
            .bind(principal.user_id)
            .execute(&state.db)
            .await
            .map_err(ApiError::internal)?;
    }

    if let Some(ref st) = body.state {
        if !["available", "paused", "offline"].contains(&st.as_str()) {
            return Err(ApiError::bad("state must be available, paused, or offline"));
        }
        // the owner may pause or resume a worker, but not revive one the version policy
        // refused: an outdated worker stays outdated until it registers with a supported build
        let row = sqlx::query("SELECT state,version,protocol FROM workers WHERE id=$1 AND user_id=$2")
            .bind(&worker_id)
            .bind(principal.user_id)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?
            .ok_or_else(ApiError::not_found)?;
        if st != "offline" && state.versions.check(&row.get::<String, _>("version"), &row.get::<String, _>("protocol")).is_err() {
            return Err(ApiError::upgrade_required("this worker runs an unsupported latent0 version; upgrade it"));
        }
        sqlx::query("UPDATE workers SET state=$1 WHERE id=$2 AND user_id=$3")
            .bind(st)
            .bind(&worker_id)
            .bind(principal.user_id)
            .execute(&state.db)
            .await
            .map_err(ApiError::internal)?;
    }

    Ok(Json(json!({"worker_id": worker_id, "updated": true})))
}

async fn register_worker(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut body): Json<WorkerRegistration>,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["contributor"]).await?;
    let (version, protocol) = versions::from_capabilities(&body.capabilities);
    if let Err(reason) = state.versions.check(&version, &protocol) {
        return Err(ApiError::upgrade_required(&reason));
    }
    if body.worker_id.is_empty()
        || body.worker_id.len() > 128
        || body.public_key.len() != 64
        || !(body.endpoint_url.starts_with("ws://") || body.endpoint_url.starts_with("wss://"))
    {
        return Err(ApiError::bad("invalid worker registration"));
    }
    // a link key belongs to one account: another account must not register a copy of it
    // (it could be scheduled next to the real worker and collect its earnings)
    let foreign: bool = sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM workers WHERE lower(public_key)=lower($1) AND user_id<>$2)")
        .bind(&body.public_key)
        .bind(principal.user_id)
        .fetch_one(&state.db)
        .await
        .map_err(ApiError::internal)?;
    if foreign {
        return Err(ApiError::conflict("this worker key is registered to another account"));
    }
    // Pool policy is the single source of truth for whether a pool-enrolled worker may serve
    // public network inference (`pool:network`). Enforce it on every registration so CLI or
    // Desktop flags can never override a private pool's policy.
    let home_pool_policy: Option<bool> = sqlx::query_scalar(
        "SELECT (p.kind = 'public' OR COALESCE((p.contribution_policy->>'allow_public_serving')::boolean, false))
         FROM workers w JOIN pools p ON p.id = w.home_pool_id
         WHERE w.id = $1 AND w.user_id = $2",
    )
    .bind(&body.worker_id)
    .bind(principal.user_id)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?;
    if let Some(allow_pub) = home_pool_policy {
        if allow_pub {
            if !body.capabilities.iter().any(|c| c == "pool:network") {
                body.capabilities.push("pool:network".into());
            }
        } else {
            body.capabilities.retain(|c| c != "pool:network");
        }
    }
    let inserted = sqlx::query("INSERT INTO workers(id,user_id,contributor_token_id,public_key,endpoint_url,capabilities,state,last_seen_at) VALUES($1,$2,$3,$4,$5,$6,'online',now()) ON CONFLICT(id) DO UPDATE SET contributor_token_id=EXCLUDED.contributor_token_id, public_key=EXCLUDED.public_key, endpoint_url=EXCLUDED.endpoint_url, capabilities=EXCLUDED.capabilities, state='online', last_seen_at=now() WHERE workers.user_id=EXCLUDED.user_id AND (workers.public_key=EXCLUDED.public_key OR workers.public_key='')")
        .bind(&body.worker_id).bind(principal.user_id).bind(principal.token_id).bind(&body.public_key).bind(&body.endpoint_url).bind(json!(body.capabilities)).execute(&state.db).await.map_err(ApiError::internal)?;
    if inserted.rows_affected() == 0 {
        return Err(ApiError::conflict(
            "worker id is owned by another account or pinned to a different key",
        ));
    }
    sqlx::query("UPDATE workers SET session_slots=$1,version=$3,protocol=$4 WHERE id=$2")
        .bind(session_slots(&body.capabilities))
        .bind(&body.worker_id)
        .bind(&version)
        .bind(&protocol)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    let caps_json = json!(body.capabilities);
    publish(&state, &format!("worker:{}:events", body.worker_id), json!({"type":"worker.registered","worker_id":body.worker_id,"endpoint_url":body.endpoint_url})).await?;
    network::record_worker_event(&body.worker_id, "waiting", None, None, None, Some(&caps_json));
    network::notify_change();
    // Newly connected (empty) worker: trigger popularity-driven preload check so it gets a
    // hot model preloaded right away instead of sitting cold until a user waits on it.
    warmer::trigger_soon(state.clone());
    Ok(Json(json!({"worker_id":body.worker_id,"state":"online","latest_version":state.versions.latest,"min_version":versions::show(state.versions.min)})))
}

async fn worker_heartbeat(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<WorkerHeartbeat>,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["contributor"]).await?;
    if !["available", "paused", "offline"].contains(&body.state.as_str()) {
        return Err(ApiError::bad("state must be available, paused, or offline"));
    }
    let row = sqlx::query("SELECT version,protocol FROM workers WHERE id=$1 AND user_id=$2 AND contributor_token_id=$3")
        .bind(&worker_id).bind(principal.user_id).bind(principal.token_id)
        .fetch_optional(&state.db).await.map_err(ApiError::internal)?
        .ok_or_else(ApiError::not_found)?;
    // a worker the version policy refuses stays `outdated` (never scheduled) until it upgrades
    let refused = state.versions.check(&row.get::<String, _>("version"), &row.get::<String, _>("protocol")).err();
    let new_state = if refused.is_some() && body.state != "offline" { "outdated" } else { body.state.as_str() };
    sqlx::query("UPDATE workers SET state=$1,last_seen_at=now() WHERE id=$2 AND user_id=$3 AND contributor_token_id=$4")
        .bind(new_state).bind(&worker_id).bind(principal.user_id).bind(principal.token_id)
        .execute(&state.db).await.map_err(ApiError::internal)?;
    if let Some(reason) = refused {
        network::record_worker_event(&worker_id, "invalid", None, None, None, None);
        return Err(ApiError::upgrade_required(&reason));
    }
    match new_state {
        "offline" => {
            network::record_worker_event(&worker_id, "offline", None, None, None, None);
            network::notify_change();
        }
        "paused" => {
            network::record_worker_event(&worker_id, "unload", None, None, None, None);
            network::notify_change();
        }
        _ => network::record_worker_event(&worker_id, "heartbeat", None, None, None, None),
    }
    if let Some(residency) = body.residency.as_ref() {
        network::record_worker_residency(&worker_id, None, residency);
    }
    if body.state == "available" {
        network::notify_change();
        state.dispatch.notify_one();
    }
    Ok(Json(json!({"state": new_state, "latest_version": state.versions.latest, "min_version": versions::show(state.versions.min)})))
}

const WORKER_SELECT_SQL: &str = "SELECT w.id,w.display_name,w.group_id,g.name AS group_name,w.public_key,w.endpoint_url,CASE WHEN w.last_seen_at IS NULL OR w.last_seen_at < now() - interval '20 seconds' THEN 'offline' WHEN NOT ((SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) < w.session_slots) THEN 'busy' ELSE w.state END AS state,w.capabilities,w.session_slots,(SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) AS active_sessions,w.last_seen_at,COALESCE((SELECT jsonb_agg(jsonb_build_object('model',c.model,'model_digest',c.model_digest,'piece_start',c.piece_start,'piece_end',c.piece_end,'shard_digests',c.shard_digests,'fetch_stats',c.fetch_stats,'piece_bytes',c.piece_bytes,'ready_s',c.ready_s,'loaded_at',c.loaded_at,'last_task_id',c.last_task_id) ORDER BY c.loaded_at DESC) FROM worker_model_cache c WHERE c.worker_id=w.id AND c.loaded_at > now() - interval '30 days'),'[]'::jsonb) AS warm_models FROM workers w LEFT JOIN worker_groups g ON g.id=w.group_id";

fn row_to_worker_json(row: &sqlx::postgres::PgRow) -> Value {
    json!({
        "worker_id": row.get::<String, _>("id"),
        "display_name": row.get::<Option<String>, _>("display_name"),
        "group_id": row.get::<Option<Uuid>, _>("group_id"),
        "group_name": row.get::<Option<String>, _>("group_name"),
        "public_key": row.get::<String, _>("public_key"),
        "endpoint_url": row.get::<String, _>("endpoint_url"),
        "state": row.get::<String, _>("state"),
        "capabilities": row.get::<Value, _>("capabilities"),
        "session_slots": row.get::<i32, _>("session_slots"),
        "active_sessions": row.get::<i64, _>("active_sessions"),
        "warm_models": row.get::<Value, _>("warm_models"),
        "last_seen_at": row.try_get::<chrono::DateTime<chrono::Utc>, _>("last_seen_at").ok(),
    })
}

async fn list_workers(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["api"]).await?;
    let sql = format!("{WORKER_SELECT_SQL} WHERE w.user_id=$1 ORDER BY w.id");
    let rows = sqlx::query(&sql)
        .bind(principal.user_id)
        .fetch_all(&state.db)
        .await
        .map_err(ApiError::internal)?;
    let workers = rows.iter().map(row_to_worker_json).collect::<Vec<_>>();
    Ok(Json(json!({"object":"list","data":workers})))
}

#[derive(Deserialize)]
struct WorkerGroupCreate {
    name: String,
    description: Option<String>,
}

#[derive(Deserialize)]
struct WorkerGroupPatch {
    name: Option<String>,
    description: Option<String>,
}

async fn list_worker_groups(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["api"]).await?;
    let rows = sqlx::query(
        "SELECT g.id, g.name, g.description, g.created_at,
                count(w.id) AS total_workers,
                count(w.id) FILTER (WHERE w.last_seen_at >= now() - interval '20 seconds' AND w.state IN ('available', 'online')) AS online_workers,
                count(w.id) FILTER (WHERE w.last_seen_at >= now() - interval '20 seconds' AND (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) >= w.session_slots) AS busy_workers,
                count(w.id) FILTER (WHERE w.state = 'paused') AS paused_workers,
                COALESCE(sum(w.session_slots), 0) AS total_session_slots,
                COALESCE(sum((SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id)), 0)::bigint AS active_sessions
         FROM worker_groups g
         LEFT JOIN workers w ON w.group_id = g.id
         WHERE g.user_id = $1
         GROUP BY g.id
         ORDER BY g.created_at DESC",
    )
    .bind(principal.user_id)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let groups = rows
        .into_iter()
        .map(|r| {
            let total: i64 = r.get("total_workers");
            let online: i64 = r.get("online_workers");
            let busy: i64 = r.get("busy_workers");
            let paused: i64 = r.get("paused_workers");
            let offline = (total - online - busy - paused).max(0);
            json!({
                "id": r.get::<Uuid, _>("id"),
                "name": r.get::<String, _>("name"),
                "description": r.get::<String, _>("description"),
                "created_at": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
                "summary": {
                    "total_workers": total,
                    "online_workers": online,
                    "busy_workers": busy,
                    "paused_workers": paused,
                    "offline_workers": offline,
                    "total_session_slots": r.get::<i64, _>("total_session_slots"),
                    "active_sessions": r.get::<i64, _>("active_sessions"),
                }
            })
        })
        .collect::<Vec<_>>();

    Ok(Json(json!({"object": "list", "data": groups})))
}

async fn create_worker_group(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<WorkerGroupCreate>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let name = checked_label(body.name)?;
    let description = body
        .description
        .unwrap_or_default()
        .trim()
        .chars()
        .take(280)
        .collect::<String>();
    let id = Uuid::new_v4();
    let res = sqlx::query(
        "INSERT INTO worker_groups (id, user_id, name, description) VALUES ($1, $2, $3, $4)",
    )
    .bind(id)
    .bind(principal.user_id)
    .bind(&name)
    .bind(&description)
    .execute(&state.db)
    .await;

    if let Err(err) = res {
        if err
            .as_database_error()
            .and_then(|d| d.code())
            .is_some_and(|c| c == "23505")
        {
            return Err(ApiError::conflict("a group with that name already exists"));
        }
        return Err(ApiError::internal(err));
    }

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "id": id,
            "name": name,
            "description": description,
            "summary": {
                "total_workers": 0,
                "online_workers": 0,
                "busy_workers": 0,
                "paused_workers": 0,
                "offline_workers": 0,
                "total_session_slots": 0,
                "active_sessions": 0
            }
        })),
    ))
}

async fn get_worker_group(
    State(state): State<AppState>,
    Path(group_id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["api"]).await?;
    let group_row = sqlx::query(
        "SELECT id, name, description, created_at FROM worker_groups WHERE id=$1 AND user_id=$2",
    )
    .bind(group_id)
    .bind(principal.user_id)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?
    .ok_or_else(ApiError::not_found)?;

    let sql = format!("{WORKER_SELECT_SQL} WHERE w.user_id=$1 AND w.group_id=$2 ORDER BY w.id");
    let worker_rows = sqlx::query(&sql)
        .bind(principal.user_id)
        .bind(group_id)
        .fetch_all(&state.db)
        .await
        .map_err(ApiError::internal)?;

    let workers = worker_rows.iter().map(row_to_worker_json).collect::<Vec<_>>();
    let total_workers = workers.len() as i64;
    let mut online_workers = 0i64;
    let mut busy_workers = 0i64;
    let mut paused_workers = 0i64;
    let mut offline_workers = 0i64;
    let mut total_session_slots = 0i64;
    let mut active_sessions = 0i64;

    for w in &workers {
        match w["state"].as_str().unwrap_or("offline") {
            "online" | "available" => online_workers += 1,
            "busy" => busy_workers += 1,
            "paused" => paused_workers += 1,
            _ => offline_workers += 1,
        }
        total_session_slots += w["session_slots"].as_i64().unwrap_or(0);
        active_sessions += w["active_sessions"].as_i64().unwrap_or(0);
    }

    Ok(Json(json!({
        "id": group_row.get::<Uuid, _>("id"),
        "name": group_row.get::<String, _>("name"),
        "description": group_row.get::<String, _>("description"),
        "created_at": group_row.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
        "summary": {
            "total_workers": total_workers,
            "online_workers": online_workers,
            "busy_workers": busy_workers,
            "paused_workers": paused_workers,
            "offline_workers": offline_workers,
            "total_session_slots": total_session_slots,
            "active_sessions": active_sessions,
        },
        "workers": workers,
    })))
}

async fn update_worker_group(
    State(state): State<AppState>,
    Path(group_id): Path<Uuid>,
    headers: HeaderMap,
    Json(body): Json<WorkerGroupPatch>,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let existing = sqlx::query(
        "SELECT name, description FROM worker_groups WHERE id=$1 AND user_id=$2",
    )
    .bind(group_id)
    .bind(principal.user_id)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?
    .ok_or_else(ApiError::not_found)?;

    let name = match body.name {
        Some(n) => checked_label(n)?,
        None => existing.get::<String, _>("name"),
    };
    let description = match body.description {
        Some(d) => d.trim().chars().take(280).collect::<String>(),
        None => existing.get::<String, _>("description"),
    };

    sqlx::query("UPDATE worker_groups SET name=$1, description=$2 WHERE id=$3 AND user_id=$4")
        .bind(&name)
        .bind(&description)
        .bind(group_id)
        .bind(principal.user_id)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;

    Ok(Json(json!({"id": group_id, "name": name, "description": description})))
}

async fn delete_worker_group(
    State(state): State<AppState>,
    Path(group_id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let deleted = sqlx::query("DELETE FROM worker_groups WHERE id=$1 AND user_id=$2")
        .bind(group_id)
        .bind(principal.user_id)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    if deleted.rows_affected() == 0 {
        return Err(ApiError::not_found());
    }
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct EarningsQuery {
    days: Option<i64>,
}

async fn get_earnings(
    State(state): State<AppState>,
    axum::extract::Query(query): axum::extract::Query<EarningsQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let days = query.days.unwrap_or(30).clamp(7, 90);

    let totals = sqlx::query(
        "SELECT
            COALESCE(SUM(amount_cents) FILTER (WHERE day = CURRENT_DATE), 0)::bigint AS today_cents,
            COALESCE(SUM(amount_cents) FILTER (WHERE day >= date_trunc('month', CURRENT_DATE)::date), 0)::bigint AS month_cents,
            COALESCE(SUM(amount_cents), 0)::bigint AS total_cents,
            COALESCE(SUM(verified_rounds), 0)::bigint AS total_rounds,
            COALESCE(SUM(tokens_processed), 0)::bigint AS total_tokens
         FROM daily_earnings
         WHERE user_id = $1",
    )
    .bind(principal.user_id)
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let daily_rows = sqlx::query(
        "SELECT d::date AS day,
                COALESCE(e.verified_rounds, 0) AS verified_rounds,
                COALESCE(e.tokens_processed, 0) AS tokens_processed,
                COALESCE(e.amount_cents, 0) AS amount_cents
         FROM generate_series(CURRENT_DATE - ($2 - 1) * interval '1 day', CURRENT_DATE, interval '1 day') AS d
         LEFT JOIN daily_earnings e ON e.user_id = $1 AND e.day = d::date
         ORDER BY d::date ASC",
    )
    .bind(principal.user_id)
    .bind(days)
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let daily = daily_rows
        .into_iter()
        .map(|r| {
            json!({
                "day": r.get::<chrono::NaiveDate, _>("day").to_string(),
                "verified_rounds": r.get::<i64, _>("verified_rounds"),
                "tokens_processed": r.get::<i64, _>("tokens_processed"),
                "amount_cents": r.get::<i64, _>("amount_cents"),
            })
        })
        .collect::<Vec<_>>();

    Ok(Json(json!({
        "currency": "EUR",
        "today_cents": totals.get::<i64, _>("today_cents"),
        "month_cents": totals.get::<i64, _>("month_cents"),
        "total_cents": totals.get::<i64, _>("total_cents"),
        "total_rounds": totals.get::<i64, _>("total_rounds"),
        "total_tokens": totals.get::<i64, _>("total_tokens"),
        "daily": daily,
    })))
}

#[derive(Deserialize)]
struct PayoutAccountPayload {
    account_holder: String,
    iban: String,
    bic: Option<String>,
    bank_name: Option<String>,
}

async fn get_payout_account(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let row = sqlx::query(
        "SELECT account_holder, iban, bic, bank_name, currency, updated_at FROM payout_accounts WHERE user_id=$1",
    )
    .bind(principal.user_id)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?;

    match row {
        Some(r) => Ok(Json(json!({
            "account_holder": r.get::<String, _>("account_holder"),
            "iban": r.get::<String, _>("iban"),
            "bic": r.get::<String, _>("bic"),
            "bank_name": r.get::<String, _>("bank_name"),
            "currency": r.get::<String, _>("currency"),
            "updated_at": r.get::<chrono::DateTime<chrono::Utc>, _>("updated_at"),
        }))),
        None => Ok(Json(Value::Null)),
    }
}

async fn upsert_payout_account(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<PayoutAccountPayload>,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let holder = checked_label(body.account_holder)?;
    let iban: String = body
        .iban
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_uppercase();
    if iban.len() < 10 || iban.len() > 34 || !iban.chars().all(|c| c.is_ascii_alphanumeric()) {
        return Err(ApiError::bad("IBAN must be 10..=34 alphanumeric characters"));
    }
    let bic = body
        .bic
        .unwrap_or_default()
        .trim()
        .to_uppercase()
        .chars()
        .take(16)
        .collect::<String>();
    let bank_name = body
        .bank_name
        .unwrap_or_default()
        .trim()
        .chars()
        .take(100)
        .collect::<String>();

    let row = sqlx::query(
        "INSERT INTO payout_accounts (user_id, account_holder, iban, bic, bank_name, currency, updated_at)
         VALUES ($1, $2, $3, $4, $5, 'EUR', now())
         ON CONFLICT (user_id) DO UPDATE SET
           account_holder = EXCLUDED.account_holder,
           iban = EXCLUDED.iban,
           bic = EXCLUDED.bic,
           bank_name = EXCLUDED.bank_name,
           updated_at = now()
         RETURNING account_holder, iban, bic, bank_name, currency, updated_at",
    )
    .bind(principal.user_id)
    .bind(&holder)
    .bind(&iban)
    .bind(&bic)
    .bind(&bank_name)
    .fetch_one(&state.db)
    .await
    .map_err(ApiError::internal)?;

    Ok(Json(json!({
        "account_holder": row.get::<String, _>("account_holder"),
        "iban": row.get::<String, _>("iban"),
        "bic": row.get::<String, _>("bic"),
        "bank_name": row.get::<String, _>("bank_name"),
        "currency": row.get::<String, _>("currency"),
        "updated_at": row.get::<chrono::DateTime<chrono::Utc>, _>("updated_at"),
    })))
}

async fn create_task(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<NewTask>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let principal = authenticate(&state, &headers, &["api"]).await?;
    if body.kind == "e2ee.chat.completion" {
        validate_envelope_value(&body.payload)?;
    }
    enqueue_task(&state, principal.user_id, body.id, body.kind, body.payload).await
}

async fn chat_completions(
    State(state): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(body): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    if body.messages.is_empty() {
        return Err(ApiError::bad("messages must not be empty"));
    }
    validate_chat_messages(&body.messages)?;
    let streaming = body.stream.unwrap_or(false);
    if body.tools.is_some() {
        return Err(ApiError::not_implemented(
            "tool calls are not implemented yet",
        ));
    }
    let json_schema: Option<Value> = match body.response_format.as_ref() {
        None => None,
        Some(rf) => match rf["type"].as_str() {
            None | Some("text") => None,
            Some("json_object") => Some(json!({"type": "object"})),
            Some("json_schema") => {
                let schema = rf["json_schema"]["schema"].clone();
                if !schema.is_object() {
                    return Err(ApiError::bad("response_format.json_schema.schema must be an object"));
                }
                Some(schema)
            }
            Some(other) => return Err(ApiError::bad(&format!("unsupported response_format.type {other:?}"))),
        },
    };
    if body
        .temperature
        .is_some_and(|temperature| temperature != 0.0)
    {
        return Err(ApiError::not_implemented(
            "only greedy decoding (temperature 0) is supported",
        ));
    }
    let Some(model) = resolve_model(body.model.as_deref()) else {
        return Err(ApiError::bad("unsupported model"));
    };
    let requested_max_tokens = body.max_completion_tokens.or(body.max_tokens);
    let no_draft = parse_draft_field(body.draft.as_deref())?;
    let security_mode = parse_security_mode_field(body.security_mode.as_deref())?;
    let privacy_policy = parse_privacy_policy_field(body.privacy_policy.as_deref(), security_mode)?;
    // If the user explicitly asked for `privacy_policy=tee_attested` without `security_mode`,
    // route strictly to `"tee"` (never silently weakening to Shamir!).
    let security_mode = match (privacy_policy, security_mode) {
        (scheduler::PrivacyPolicy::TeeAttested, None) => Some("tee"),
        (_, m) => m,
    };

    let has_auth_header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| !s.trim().is_empty());

    let (user_id, max_tokens, is_public_demo, resolved_pool) = if has_auth_header {
        // Logged-in callers (API token or browser session token) skip Turnstile and may choose a pool.
        let principal = authenticate(&state, &headers, &["api", "user"]).await?;
        enforce_chat_rate_limit(&state, principal.token_id).await?;
        let pool_req = body.pool.as_deref().or_else(|| {
            headers
                .get("x-latent0-pool")
                .and_then(|v| v.to_str().ok())
        });
        let pool = demo::resolve_chat_pool(&state, principal.user_id, pool_req).await?;
        let mt = requested_max_tokens.unwrap_or(256).clamp(1, 4096);
        (principal.user_id, mt, false, pool)
    } else {
        // Unauthenticated OpenAI-compatible access requires a valid Cloudflare Turnstile token
        // and runs strictly on the public network with safe demo caps.
        let total_chars: usize = body
            .messages
            .iter()
            .filter_map(|m| m.content.as_str())
            .map(|s| s.trim().chars().count())
            .sum();
        let permit = demo::authorize_unauthenticated_chat(
            &state,
            peer,
            &headers,
            total_chars,
            body.turnstile_token.as_deref(),
            requested_max_tokens,
        )
        .await?;
        (
            permit.user_id,
            permit.max_tokens,
            true,
            Some(demo::ResolvedChatPool {
                pool_id: Some(platform::PUBLIC_POOL_ID),
                pool_slug: "public".into(),
                public_only: true,
            }),
        )
    };

    let mut payload =
        json!({"model":model,"messages":body.messages,"max_tokens":max_tokens,"stream":streaming});
    if no_draft {
        payload["no_draft"] = json!(true);
    }
    if let Some(mode) = security_mode {
        payload["security_mode"] = json!(mode);
    }
    payload["privacy_policy"] = json!(privacy_policy.as_str());
    if let Some(schema) = json_schema {
        payload["json_schema"] = schema;
    }
    if is_public_demo {
        payload["demo"] = json!(true);
    }
    if let Some(pool) = &resolved_pool {
        if let Some(pid) = pool.pool_id {
            payload["pool_id"] = json!(pid.to_string());
        }
        payload["pool_slug"] = json!(pool.pool_slug);
        if pool.public_only {
            payload["public_only"] = json!(true);
        }
    }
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
        user_id,
        Some(task_id),
        "chat.completion".into(),
        payload,
    )
    .await?;
    let initial_pos: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM tasks WHERE kind='chat.completion' AND status='queued' AND created_at <= (SELECT created_at FROM tasks WHERE id=$1)",
    )
    .bind(task_id)
    .fetch_one(&state.db)
    .await
    .unwrap_or(1)
    .max(1);
    let initial_detail = if initial_pos > 1 {
        format!("Queued (position #{initial_pos}) — waiting for an available worker slot…")
    } else {
        "Queued — matching verified workers…".to_owned()
    };
    publish_and_persist_task_status(
        &state.db,
        &state.redis,
        task_id,
        "queued",
        &initial_detail,
        json!({"queue_position": initial_pos}),
    )
    .await;
    if streaming {
        let stream_model = model;
        Ok(chat_completion_sse(
            pubsub,
            task_id,
            stream_model,
            is_public_demo,
        )
        .into_response())
    } else {
        wait_for_chat_result(&state, user_id, task_id, pubsub, is_public_demo)
            .await
            .map(Json)
            .map(IntoResponse::into_response)
    }
}

fn stream_channel(task_id: Uuid) -> String {
    format!("latent0:task:{task_id}:stream")
}

fn queue_wait_timeout_secs() -> u64 {
    std::env::var("LATENT0_QUEUE_WAIT_TIMEOUT_S")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(180)
        .clamp(15, 900)
}

async fn publish_and_persist_task_status(
    db: &PgPool,
    redis_client: &redis::Client,
    task_id: Uuid,
    phase: &str,
    detail: &str,
    meta: Value,
) {
    let now_iso = chrono::Utc::now().to_rfc3339();
    let entry = json!({
        "phase": phase,
        "detail": detail,
        "at": now_iso,
        "meta": meta,
    });
    let updated = sqlx::query(
        "UPDATE tasks
         SET status_phase = $2,
             status_detail = $3,
             status_updated_at = now(),
             status_history = COALESCE(status_history, '[]'::jsonb) || jsonb_build_array($4::jsonb)
         WHERE id = $1
           AND status NOT IN ('completed', 'failed')",
    )
    .bind(task_id)
    .bind(phase)
    .bind(detail)
    .bind(&entry)
    .execute(db)
    .await;
    if !matches!(updated, Ok(ref res) if res.rows_affected() > 0) {
        return;
    }

    let mut payload = json!({
        "type": "status",
        "task_id": task_id.to_string(),
        "phase": phase,
        "detail": detail,
        "updated_at": now_iso,
    });
    if let Some(obj) = meta.as_object() {
        for (k, v) in obj {
            payload[k] = v.clone();
        }
    }
    if let Ok(mut conn) = redis_client.get_multiplexed_async_connection().await {
        let _: Result<usize, _> = redis::cmd("PUBLISH")
            .arg(stream_channel(task_id))
            .arg(payload.to_string())
            .query_async(&mut conn)
            .await;
    }
}

async fn maintain_queued_tasks(
    state: &AppState,
    last_positions: &mut std::collections::HashMap<Uuid, i64>,
) {
    let timeout_s = queue_wait_timeout_secs() as i64;
    // 1. Expire queued chat tasks that exceeded the queue wait timeout cleanly.
    if let Ok(expired_rows) = sqlx::query(
        "UPDATE tasks
         SET status = 'failed',
             status_phase = 'failed',
             status_detail = $2,
             status_updated_at = now(),
             result = jsonb_build_object('error', $2::text),
             updated_at = now()
         WHERE kind = 'chat.completion'
           AND status = 'queued'
           AND created_at < now() - make_interval(secs => $1)
         RETURNING id",
    )
    .bind(timeout_s)
    .bind(format!(
        "Timed out after {timeout_s}s waiting for an available worker slot"
    ))
    .fetch_all(&state.db)
    .await
    {
        if !expired_rows.is_empty() {
            let msg = format!("Timed out after {timeout_s}s waiting for an available worker slot");
            if let Ok(mut conn) = state.redis.get_multiplexed_async_connection().await {
                for row in expired_rows {
                    let tid: Uuid = row.get("id");
                    last_positions.remove(&tid);
                    let _: Result<usize, _> = redis::cmd("PUBLISH")
                        .arg(stream_channel(tid))
                        .arg(json!({"type":"error","message":msg}).to_string())
                        .query_async(&mut conn)
                        .await;
                }
            }
        }
    }

    // 2. Publish real FIFO queue position updates for waiting chat tasks.
    if let Ok(rows) = sqlx::query(
        "SELECT id, extract(epoch from (now() - created_at))::bigint AS waited_s
         FROM tasks
         WHERE kind = 'chat.completion' AND status = 'queued'
         ORDER BY created_at ASC
         LIMIT 128",
    )
    .fetch_all(&state.db)
    .await
    {
        let mut active_ids = std::collections::HashSet::with_capacity(rows.len());
        let total = rows.len() as i64;
        for (idx, row) in rows.iter().enumerate() {
            let tid: Uuid = row.get("id");
            let waited_s: i64 = row.get("waited_s");
            let pos = (idx as i64) + 1;
            active_ids.insert(tid);
            let prev = last_positions.get(&tid).copied();
            if prev != Some(pos) && waited_s >= 1 {
                last_positions.insert(tid, pos);
                let detail = format!(
                    "Waiting for an available worker slot (queue position #{pos} of {total}, waited {waited_s}s / max {timeout_s}s)…"
                );
                publish_and_persist_task_status(
                    &state.db,
                    &state.redis,
                    tid,
                    "queued",
                    &detail,
                    json!({"queue_position": pos, "queue_length": total, "waited_s": waited_s}),
                )
                .await;
            }
        }
        last_positions.retain(|id, _| active_ids.contains(id));
    }
}

fn chat_completion_sse(
    pubsub: redis::aio::PubSub,
    task_id: Uuid,
    model: String,
    sanitize_public: bool,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct StreamState {
        messages: redis::aio::PubSubStream,
        task_id: Uuid,
        model: String,
        created: i64,
        first: bool,
        send_done: bool,
        finished: bool,
        sanitize_public: bool,
    }
    let state = StreamState {
        messages: pubsub.into_on_message(),
        task_id,
        model,
        created: chrono::Utc::now().timestamp(),
        first: true,
        send_done: false,
        finished: false,
        sanitize_public,
    };
    let events = futures_util::stream::unfold(state, |mut state| async move {
        if state.finished {
            return None;
        }
        if state.send_done {
            state.finished = true;
            return Some((Event::default().data("[DONE]"), state));
        }
        loop {
            let message = match tokio::time::timeout(
                std::time::Duration::from_secs(60 * 60),
                state.messages.next(),
            )
            .await
            {
                Ok(Some(message)) => message,
                Ok(None) => return None,
                Err(_) => {
                    state.send_done = true;
                    return Some((
                        Event::default().data(
                            json!({"error":{"message":"verified inference timed out"}}).to_string(),
                        ),
                        state,
                    ));
                }
            };
            let payload = message.get_payload::<String>().ok()?;
            let event: Value = serde_json::from_str(&payload).ok()?;
            match event["type"].as_str()? {
                "status" => {
                    let mut st = event.clone();
                    if let Some(obj) = st.as_object_mut() {
                        obj.remove("type");
                    }
                    let chunk = json!({
                        "id": format!("chatcmpl-{}", state.task_id.simple()),
                        "object": "chat.completion.chunk",
                        "created": state.created,
                        "model": &state.model,
                        "choices": [],
                        "latent0_status": st,
                    });
                    return Some((Event::default().data(chunk.to_string()), state));
                }
                "token" => {
                    let content = event["text"].as_str()?;
                    let mut delta = serde_json::Map::new();
                    if state.first {
                        delta.insert("role".into(), json!("assistant"));
                        state.first = false;
                    }
                    delta.insert("content".into(), json!(content));
                    return Some((
                        Event::default().data(chat_chunk(
                            state.task_id,
                            &state.model,
                            state.created,
                            Value::Object(delta),
                            Value::Null,
                            Value::Null,
                            Value::Null,
                        )),
                        state,
                    ));
                }
                "done" => {
                    let delta = if state.first {
                        state.first = false;
                        json!({"role":"assistant"})
                    } else {
                        json!({})
                    };
                    let latent0_meta = if state.sanitize_public {
                        demo::sanitize_verification_meta(&event["latent0"])
                    } else {
                        event["latent0"].clone()
                    };
                    state.send_done = true;
                    return Some((
                        Event::default().data(chat_chunk(
                            state.task_id,
                            &state.model,
                            state.created,
                            delta,
                            event["finish_reason"].clone(),
                            event["usage"].clone(),
                            latent0_meta,
                        )),
                        state,
                    ));
                }
                "error" => {
                    state.send_done = true;
                    let msg = event["message"].as_str().unwrap_or("verified inference failed");
                    return Some((
                        Event::default().data(
                            json!({"error":{"message":msg}}).to_string(),
                        ),
                        state,
                    ));
                }
                _ => continue,
            }
        }
    })
    .map(Ok::<Event, Infallible>);
    Sse::new(events).keep_alive(KeepAlive::default())
}

fn chat_chunk(
    task_id: Uuid,
    model: &str,
    created: i64,
    delta: Value,
    finish_reason: Value,
    usage: Value,
    metadata: Value,
) -> String {
    let mut chunk = json!({
        "id":format!("chatcmpl-{}", task_id.simple()),
        "object":"chat.completion.chunk",
        "created":created,
        "model":model,
        "choices":[{"index":0,"delta":delta,"finish_reason":finish_reason}]
    });
    if !usage.is_null() {
        chunk["usage"] = usage;
    }
    if !metadata.is_null() {
        chunk["latent0"] = metadata;
    }
    chunk.to_string()
}

fn extract_data_url_b64(url: &str) -> Result<String, ApiError> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(ApiError::bad(
            "image_url must be a data: URL (base64 PNG or JPEG); remote URLs are not fetched",
        ));
    };
    let Some((meta, data)) = rest.split_once(',') else {
        return Err(ApiError::bad("malformed data: URL"));
    };
    if !meta.ends_with(";base64")
        || !(meta.starts_with("image/png")
            || meta.starts_with("image/jpeg")
            || meta.starts_with("image/jpg"))
    {
        return Err(ApiError::bad("image_url must be base64 image/png or image/jpeg"));
    }
    let trimmed = data.trim();
    if trimmed.is_empty() || trimmed.len() > (8 << 20) * 4 / 3 + 16 {
        return Err(ApiError::bad("image larger than 8 MiB or empty"));
    }
    Ok(trimmed.to_owned())
}

fn parse_message_content(content: &Value, image_b64: &mut Option<String>) -> Result<String, ApiError> {
    match content {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for p in parts {
                match p["type"].as_str() {
                    Some("text" | "input_text") => {
                        let s = p["text"].as_str().ok_or_else(|| ApiError::bad("text part must be a string"))?;
                        text.push_str(s);
                    }
                    Some("image_url") => {
                        if image_b64.is_some() {
                            return Err(ApiError::bad("at most one image per request"));
                        }
                        let url = p["image_url"]["url"]
                            .as_str()
                            .or_else(|| p["image_url"].as_str())
                            .unwrap_or("");
                        *image_b64 = Some(extract_data_url_b64(url)?);
                    }
                    _ => return Err(ApiError::bad("unsupported multimodal content part")),
                }
            }
            Ok(text)
        }
        _ => Err(ApiError::bad("message content must be a string or an array of text/image_url parts")),
    }
}

fn validate_chat_messages(messages: &[ChatMessage]) -> Result<(), ApiError> {
    let mut img = None;
    for message in messages {
        if !["system", "user", "assistant"].contains(&message.role.as_str()) {
            return Err(ApiError::bad(
                "messages must use system/user/assistant roles and text or image_url content",
            ));
        }
        let _ = parse_message_content(&message.content, &mut img)?;
    }
    Ok(())
}

fn strip_markers(content: &str, markers: &[&str]) -> String {
    let mut text = content.to_owned();
    loop {
        let next = markers.iter().fold(text.clone(), |t, m| t.replace(m, ""));
        if next == text {
            return text;
        }
        text = next;
    }
}

/// Public web UI system prompt (non-secret; safe to share its KV prefix in `PUBLIC_SCOPE`).
const WEB_PUBLIC_SYSTEM_PROMPT: &str = "You are a concise, helpful AI assistant running on the Latent0 verified distributed inference network. Answer clearly in 1–3 sentences.";

fn format_hosted_prompt(model: &str, pairs: &[(String, String)]) -> (String, Option<String>) {
    let m = model.to_ascii_lowercase();
    let name = m.rsplit('/').next().unwrap_or(&m);
    if name.starts_with("glm-4.5") || name.starts_with("glm-4.6") || name.starts_with("glm-4.7") || name.starts_with("glm-5") {
        const M: &[&str] = &["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<|endoftext|>", "<think>", "</think>"];
        let mut p = String::from("[gMASK]<sop>");
        for (role, content) in pairs {
            let tag = match role.as_str() {
                "system" => "<|system|>",
                "assistant" => "<|assistant|></think>",
                _ => "<|user|>",
            };
            p.push_str(tag);
            let c = strip_markers(content, M);
            p.push_str(if role == "assistant" { c.trim() } else { &c });
        }
        p.push_str("<|assistant|></think>");
        return (p, None);
    }
    if name.starts_with("deepseek-v2") || name.starts_with("deepseek-v3") {
        const M: &[&str] = &["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "User:", "Assistant:"];
        let mut p = String::from("<｜begin▁of▁sentence｜>");
        for (role, content) in pairs {
            let c = strip_markers(content, M);
            match role.as_str() {
                "system" => p.push_str(&format!("{c}\n\n")),
                "assistant" => p.push_str(&format!("Assistant: {c}<｜end▁of▁sentence｜>")),
                _ => p.push_str(&format!("User: {c}\n\n")),
            }
        }
        p.push_str("Assistant:");
        return (p, None);
    }
    let default_system_turn = default_system_turn(model);
    let default_system = pairs.first().is_none_or(|(role, _)| role != "system");
    let public_prefix = if default_system {
        Some(default_system_turn.to_owned())
    } else if pairs
        .first()
        .is_some_and(|(role, content)| role == "system" && content.trim() == WEB_PUBLIC_SYSTEM_PROMPT)
    {
        Some(format!("<|im_start|>system\n{WEB_PUBLIC_SYSTEM_PROMPT}<|im_end|>\n"))
    } else {
        None
    };
    let mut prompt = String::new();
    if default_system {
        prompt.push_str(default_system_turn);
    }
    for (role, content) in pairs {
        let content = strip_chat_markers(content);
        prompt.push_str("<|im_start|>");
        prompt.push_str(role);
        prompt.push('\n');
        prompt.push_str(&content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    (prompt, public_prefix)
}

async fn enqueue_task(
    state: &AppState,
    user_id: Uuid,
    requested_id: Option<Uuid>,
    kind: String,
    payload: Value,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    if kind.is_empty() || kind.len() > 80 {
        return Err(ApiError::bad("invalid task kind"));
    }
    let id = requested_id.unwrap_or_else(Uuid::new_v4);
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    if kind == "chat.completion" {
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
            .bind(user_id.to_string())
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        let queued: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM tasks WHERE user_id=$1 AND kind='chat.completion' AND status='queued'",
        )
        .bind(user_id)
        .fetch_one(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
        if queued >= MAX_QUEUED_CLOUD_TASKS_PER_USER {
            return Err(ApiError::rate_limited("cloud inference queue is full"));
        }
    }
    sqlx::query("INSERT INTO tasks(id,user_id,kind,payload) VALUES($1,$2,$3,$4)")
        .bind(id)
        .bind(user_id)
        .bind(&kind)
        .bind(&payload)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    queue_event_tx(
        &mut tx,
        "tasks:available",
        task_created_event(id, user_id, &kind),
    )
    .await?;
    if kind != "chat.completion" {
        let worker_rows = sqlx::query("SELECT w.id AS id FROM workers w WHERE w.user_id=$1 AND w.state IN ('online','available') AND (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) < w.session_slots AND w.last_seen_at > now() - interval '20 seconds'")
            .bind(user_id)
            .fetch_all(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        for worker in worker_rows {
            let worker_id: String = worker.get("id");
            queue_event_tx(
                &mut tx,
                &format!("worker:{worker_id}:events"),
                json!({"type":"task.offer","task_id":id,"kind":kind}),
            )
            .await?;
        }
    }
    tx.commit().await.map_err(ApiError::internal)?;
    state.dispatch.notify_one();
    if let Err(error) = dispatch_outbox(state).await {
        eprintln!(
            "task {id} is durable and its Redis events will retry: {}",
            error.1
        );
    }
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({"id":id,"kind":kind,"status":"queued"})),
    ))
}

fn task_created_event(id: Uuid, user_id: Uuid, kind: &str) -> Value {
    json!({"type":"task.created","task_id":id,"user_id":user_id,"kind":kind})
}

#[derive(Clone)]
struct ClaimedWorker {
    id: String,
    endpoint_url: String,
    public_key: String,
    /// advertised capabilities (incl. `verified-id:<id>`, the worker's signed HELLO identity)
    capabilities: Value,
}

struct ClaimedTask {
    id: Uuid,
    user_id: Uuid,
    payload: Value,
    shares: usize,
    workers: Vec<ClaimedWorker>,
    /// unreserved replacement candidates: other online workers of operators not in the
    /// quorum; used only if a party dies, and still subject to the client's exposure ledger
    spares: Vec<ClaimedWorker>,
    /// layer ranges when each party is split over several workers (empty: one piece);
    /// `workers` is then party-major: (party p, piece s) at p * pieces + s
    pieces: Vec<(usize, usize)>,
    /// parallel row slices per piece (1 = plain layer pieces)
    slices: usize,
    /// kernel bytes per cell (planning estimate)
    piece_bytes: Vec<u64>,
    /// optional per-worker coordinator relay tickets (`worker_id -> ticket`)
    relay_tickets: Value,
    /// number of assigned workers that do not yet have this model warm/cached
    cold_workers: usize,
    /// approximate total model shard size per party in bytes (0 if unknown)
    model_bytes: u64,
}

async fn recover_expired_tasks(state: &AppState) -> anyhow::Result<()> {
    // client-run sessions are not requeued: they expire and release their reservation
    credits::expire_sessions(&state.db).await?;
    sqlx::query("UPDATE tasks SET status='queued',lease_until=NULL,updated_at=now() WHERE status='processing' AND lease_until < now() AND kind<>'client.session'")
        .execute(&state.db)
        .await?;
    sqlx::query("DELETE FROM task_workers tw WHERE NOT EXISTS (SELECT 1 FROM tasks WHERE tasks.id=tw.task_id AND tasks.status='processing' AND tasks.lease_until >= now())")
        .execute(&state.db)
        .await?;
    sqlx::query("UPDATE workers SET active_task_id=NULL WHERE active_task_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM tasks WHERE tasks.id=workers.active_task_id AND tasks.status='processing' AND tasks.lease_until >= now())")
        .execute(&state.db)
        .await?;
    Ok(())
}

/// Outcome of one claim attempt.
enum Claim {
    Task(ClaimedTask),
    /// nothing eligible
    Idle,
    /// the oldest eligible task could not get a quorum right now (locked or full workers):
    /// skip it for this dispatch pass so it cannot block other users' tasks
    Skip(Uuid),
}

async fn claim_cloud_task(state: &AppState, skip: &[Uuid]) -> Result<Claim, ApiError> {
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    // Serialize multi-worker allocation across dispatchers and client sessions so prompts
    // acquire a complete quorum all-or-nothing and can never deadlock holding half a quorum.
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended('latent0:worker_scheduler', 0))")
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    // Eligible workers: the public network pool (`pool:network`, gated by home pool's
    // `allow_public_serving` policy) PLUS the requester's own workers, with per-account
    // operator isolation matching `credits::create_session`.
    let task = sqlx::query("SELECT t.id,t.user_id,t.payload,(EXTRACT(EPOCH FROM now()-t.created_at)*1000)::float8 AS age_ms FROM tasks t WHERE t.status='queued' AND t.kind='chat.completion' AND NOT (t.id = ANY($1)) AND (SELECT count(DISTINCT w.user_id::text || ':' || COALESCE((SELECT 'operator:'||substr(c.v,10) FROM jsonb_array_elements_text(w.capabilities) WITH ORDINALITY AS c(v,n) WHERE c.v LIKE 'operator:_%' AND octet_length(c.v) <= 137 ORDER BY c.n LIMIT 1), 'worker:'||w.id)) FROM workers w WHERE (CASE WHEN (t.payload->>'pool_id') IS NOT NULL AND COALESCE((t.payload->>'public_only')::boolean, false) = false THEN (w.home_pool_id = (t.payload->>'pool_id')::uuid OR EXISTS (SELECT 1 FROM worker_pool_authorizations a WHERE a.worker_id=w.id AND a.target_pool_id=(t.payload->>'pool_id')::uuid AND a.enabled=true)) WHEN COALESCE((t.payload->>'public_only')::boolean, false) = true THEN ((w.capabilities ? 'pool:network') AND (w.home_pool_id IS NULL OR EXISTS (SELECT 1 FROM pools hp WHERE hp.id=w.home_pool_id AND (hp.kind='public' OR COALESCE((hp.contribution_policy->>'allow_public_serving')::boolean, false)=true)))) ELSE (((w.capabilities ? 'pool:network') AND (w.home_pool_id IS NULL OR EXISTS (SELECT 1 FROM pools hp WHERE hp.id=w.home_pool_id AND (hp.kind='public' OR COALESCE((hp.contribution_policy->>'allow_public_serving')::boolean, false)=true)))) OR w.user_id=t.user_id) END) AND w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds' AND (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) < w.session_slots) >= CASE WHEN (t.payload->>'security_mode') = 'tee' THEN 1 WHEN (t.payload->>'security_mode') IN ('ring32','ring32-gpu') THEN 2 WHEN EXISTS(SELECT 1 FROM tasks active WHERE active.user_id=t.user_id AND active.kind='chat.completion' AND active.status='processing') THEN 3 ELSE 2 END ORDER BY (EXISTS(SELECT 1 FROM workers ownw WHERE ownw.user_id=t.user_id AND ownw.state IN ('online','available') AND ownw.last_seen_at > now() - interval '20 seconds' AND (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=ownw.id) < ownw.session_slots)) DESC, t.created_at,t.id LIMIT 1 FOR UPDATE OF t SKIP LOCKED")
        .bind(skip)
        .fetch_optional(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    let Some(task) = task else {
        tx.commit().await.map_err(ApiError::internal)?;
        return Ok(Claim::Idle);
    };
    let task_id: Uuid = task.get("id");
    let user_id: Uuid = task.get("user_id");
    let payload: Value = task.get("payload");
    let age_ms: f64 = task.get("age_ms");
    let requested_pool_id: Option<Uuid> = payload["pool_id"]
        .as_str()
        .and_then(|s| Uuid::parse_str(s).ok());
    let public_only = payload["public_only"].as_bool().unwrap_or(false);
    let requested_model = resolve_model(payload["model"].as_str()).unwrap_or_else(|| api_models()[0].clone());
    let requested_model = requested_model.as_str();
    let op_counts = sqlx::query(
        "SELECT
            count(DISTINCT CASE WHEN (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) < w.session_slots
                THEN w.user_id::text || ':' || COALESCE((SELECT 'operator:'||substr(c.v,10) FROM jsonb_array_elements_text(w.capabilities) WITH ORDINALITY AS c(v,n) WHERE c.v LIKE 'operator:_%' AND octet_length(c.v) <= 137 ORDER BY c.n LIMIT 1), 'worker:'||w.id)
                END)::bigint AS available,
            count(DISTINCT w.user_id::text || ':' || COALESCE((SELECT 'operator:'||substr(c.v,10) FROM jsonb_array_elements_text(w.capabilities) WITH ORDINALITY AS c(v,n) WHERE c.v LIKE 'operator:_%' AND octet_length(c.v) <= 137 ORDER BY c.n LIMIT 1), 'worker:'||w.id))::bigint AS total_online
         FROM workers w
         WHERE (CASE
                WHEN $2::uuid IS NOT NULL AND $3::boolean = false THEN (w.home_pool_id = $2::uuid OR EXISTS (SELECT 1 FROM worker_pool_authorizations a WHERE a.worker_id=w.id AND a.target_pool_id=$2::uuid AND a.enabled=true))
                WHEN $3::boolean = true THEN ((w.capabilities ? 'pool:network') AND (w.home_pool_id IS NULL OR EXISTS (SELECT 1 FROM pools hp WHERE hp.id=w.home_pool_id AND (hp.kind='public' OR COALESCE((hp.contribution_policy->>'allow_public_serving')::boolean, false)=true))))
                ELSE (((w.capabilities ? 'pool:network') AND (w.home_pool_id IS NULL OR EXISTS (SELECT 1 FROM pools hp WHERE hp.id=w.home_pool_id AND (hp.kind='public' OR COALESCE((hp.contribution_policy->>'allow_public_serving')::boolean, false)=true)))) OR w.user_id=$1)
                END)
           AND w.state IN ('online','available')
           AND w.last_seen_at > now() - interval '20 seconds'",
    )
    .bind(user_id)
    .bind(requested_pool_id)
    .bind(public_only)
    .fetch_one(&mut *tx)
    .await
    .map_err(ApiError::internal)?;
    let available: i64 = op_counts.get("available");
    let total_online: i64 = op_counts.get("total_online");
    let security_mode = payload["security_mode"].as_str().unwrap_or("shamir");
    let shares = if security_mode == "tee" {
        if available < 1 {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
        1usize
    } else if matches!(security_mode, "ring32" | "ring32-gpu") {
        if available < 2 {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
        2usize
    } else {
        let desired_shares = (total_online.max(0) as usize).min(target_api_shares());
        if desired_shares < 2 || (available.max(0) as usize) < desired_shares {
            // Not enough free workers for a full quorum while another prompt holds the fleet:
            // lock ZERO workers and wait until the running prompt releases them.
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
        let Some((s, _)) = worker_allocation(available as usize) else {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        };
        s
    };
    // Every eligible worker from the selected pool, public network pool, or requester's own account.
    // Quarantined workers (confirmed verification failures) are never scheduled.
    // A preload command can be pending or fail. Only a verified load is evidence for cache affinity.
    let rows = sqlx::query("SELECT w.id,w.user_id,w.endpoint_url,w.public_key,w.capabilities,(w.session_slots - (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id))::bigint AS free_slots,COALESCE(CASE WHEN p.override_until > now() THEN p.tier_override END, p.tier, 'probation') AS tier,p.score AS rep_score,COALESCE((p.profile->'per_region_reply_ms'->>($3::text || '|' || $2))::float8, (p.profile->'per_region_net_ms'->>$3::text)::float8 + COALESCE((p.profile->'per_model_compute_ms'->>$2)::float8, (p.profile->>'compute_ms')::float8), (p.profile->>'relay_rtt_ms')::float8 + COALESCE((p.profile->'per_model_compute_ms'->>$2)::float8, (p.profile->>'compute_ms')::float8, 0), (p.profile->'per_model_reply_ms'->>$2)::float8, (p.profile->>'reply_ms')::float8) AS reply_ms,COALESCE((p.profile->'per_model_compute_ms'->>$2)::float8, (p.profile->>'compute_ms')::float8) AS compute_ms,COALESCE(p.profile->'per_region_net_ms','{}'::jsonb) AS region_net,(p.profile->>'reply_jitter_ms')::float8 AS jitter_ms,(p.profile->>'load_s')::float8 AS load_s,(p.profile->>'bw_mbps')::float8 AS bw_mbps,(SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id)::float8 / GREATEST(w.session_slots,1) AS load,COALESCE((SELECT array_agg(DISTINCT c.piece_start::text||':'||c.piece_end::text) FROM worker_model_cache c WHERE c.worker_id=w.id AND c.model=$2 AND ($6::text IS NULL OR c.model_digest=$6) AND c.loaded_at > now() - interval '30 days'),'{}'::text[]) AS warm FROM workers w LEFT JOIN worker_perf p ON p.worker_id=w.id WHERE (CASE WHEN $4::uuid IS NOT NULL AND $5::boolean = false THEN (w.home_pool_id = $4::uuid OR EXISTS (SELECT 1 FROM worker_pool_authorizations a WHERE a.worker_id=w.id AND a.target_pool_id=$4::uuid AND a.enabled=true)) WHEN $5::boolean = true THEN ((w.capabilities ? 'pool:network') AND (w.home_pool_id IS NULL OR EXISTS (SELECT 1 FROM pools hp WHERE hp.id=w.home_pool_id AND (hp.kind='public' OR COALESCE((hp.contribution_policy->>'allow_public_serving')::boolean, false)=true)))) ELSE (((w.capabilities ? 'pool:network') AND (w.home_pool_id IS NULL OR EXISTS (SELECT 1 FROM pools hp WHERE hp.id=w.home_pool_id AND (hp.kind='public' OR COALESCE((hp.contribution_policy->>'allow_public_serving')::boolean, false)=true)))) OR w.user_id=$1) END) AND w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds' AND (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) < w.session_slots AND NOT EXISTS (SELECT 1 FROM worker_perf q JOIN workers qw ON qw.id=q.worker_id WHERE (qw.id=w.id OR (w.public_key<>'' AND qw.public_key=w.public_key)) AND COALESCE(CASE WHEN q.override_until > now() THEN q.tier_override END, q.tier)='quarantined') ORDER BY load ASC, w.last_seen_at DESC LIMIT 256")
        .bind(user_id)
        .bind(requested_model)
        .bind(reputation::api_region())
        .bind(requested_pool_id)
        .bind(public_only)
        .bind(scheduler::resolve_model_digest(requested_model))
        .fetch_all(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    let tee_allow_dev = matches!(
        std::env::var("LATENT0_TEE_ALLOW_DEV").ok().as_deref(),
        Some("1" | "true" | "yes" | "on")
    );
    if security_mode == "tee" {
        let mut best: Option<(f64, f64, ClaimedWorker)> = None;
        for row in &rows {
            let caps: Value = row.get("capabilities");
            if !worker_has_tee_cap(&caps, tee_allow_dev) {
                continue;
            }
            let load: f64 = row.get("load");
            let reply_ms: f64 = row.get::<Option<f64>, _>("reply_ms").unwrap_or(50.0);
            let w = ClaimedWorker {
                id: row.get("id"),
                endpoint_url: row.get("endpoint_url"),
                public_key: row.get("public_key"),
                capabilities: caps,
            };
            let better = match &best {
                None => true,
                Some((bl, br, _)) => (load, reply_ms) < (*bl, *br),
            };
            if better {
                best = Some((load, reply_ms, w));
            }
        }
        let Some((_, _, chosen)) = best else {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        };
        let locked: Option<String> = sqlx::query_scalar(
            "SELECT id FROM workers WHERE id=$1 AND state IN ('online','available') FOR UPDATE SKIP LOCKED",
        )
        .bind(&chosen.id)
        .fetch_optional(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
        if locked.is_none() {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
        let free: bool = sqlx::query_scalar(
            "SELECT (SELECT count(*) FROM task_workers WHERE worker_id=$1) + 1 <= session_slots FROM workers WHERE id=$1",
        )
        .bind(&chosen.id)
        .fetch_one(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
        if !free {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
        sqlx::query("UPDATE tasks SET status='processing',attempts=attempts+1,lease_until=now()+interval '5 minutes',updated_at=now() WHERE id=$1")
            .bind(task_id)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        sqlx::query("UPDATE workers SET active_task_id=$1 WHERE id=$2")
            .bind(task_id)
            .bind(&chosen.id)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        sqlx::query("INSERT INTO task_workers(task_id,worker_id,cell) VALUES($1,$2,0) ON CONFLICT DO NOTHING")
            .bind(task_id)
            .bind(&chosen.id)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        tx.commit().await.map_err(ApiError::internal)?;
        let assigned_json = vec![json!({"id": chosen.id, "endpoint_url": chosen.endpoint_url})];
        let relay_tickets = credits::relay_tickets(&assigned_json, &[], task_id);
        eprintln!("task {task_id} TEE worker claimed: {} (1-RTT Noise_NK)", chosen.id);
        return Ok(Claim::Task(ClaimedTask {
            id: task_id,
            user_id,
            payload,
            shares: 1,
            workers: vec![chosen],
            spares: Vec::new(),
            pieces: Vec::new(),
            slices: 1,
            piece_bytes: Vec::new(),
            relay_tickets,
            cold_workers: 0,
            model_bytes: 0,
        }));
    }
    let rows = if matches!(security_mode, "ring32" | "ring32-gpu") {
        let r32: Vec<_> = rows
            .into_iter()
            .filter(|row| worker_has_cap(&row.get::<Value, _>("capabilities"), "ring:u32"))
            .collect();
        if security_mode == "ring32-gpu"
            && !r32
                .iter()
                .any(|row| worker_has_cap(&row.get::<Value, _>("capabilities"), "ring:u32-gpu"))
        {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
        r32
    } else {
        rows
    };
    let weights = reputation::Weights::from_env();
    // Exploration reserves the anchor party (and all-but-one seed parties) for established workers.
    // Only enable exploration when enough distinct non-probation operators are available; otherwise
    // a new pool whose workers are all in `probation` would fail placement and stay `queued` forever
    // on any task whose deterministic `explore_claim` hash evaluates to true.
    let non_probation_ops: std::collections::HashSet<String> = rows
        .iter()
        .filter_map(|row| {
            let raw_tier = reputation::Tier::parse(row.get::<String, _>("tier").as_str());
            if matches!(raw_tier, Some(reputation::Tier::Probation) | Some(reputation::Tier::Quarantined) | None) {
                return None;
            }
            let id: String = row.get("id");
            let owner: Uuid = row.get("user_id");
            let capabilities: Value = row.get("capabilities");
            Some(format!("{owner}:{}", operator_label(&capabilities, &id)))
        })
        .collect();
    let explore = non_probation_ops.len() >= shares.saturating_sub(1).max(1)
        && reputation::explore_claim(&task_id, &weights);
    let mut claimed: Vec<ClaimedWorker> = Vec::with_capacity(rows.len());
    let mut cands: Vec<scheduler::Cand> = Vec::with_capacity(rows.len());
    let mut region_perf: Vec<(std::collections::BTreeMap<String, f64>, Option<f64>)> = Vec::with_capacity(rows.len());
    for row in rows {
        let id: String = row.get("id");
        let owner: Uuid = row.get("user_id");
        let capabilities: Value = row.get("capabilities");
        let warm: Vec<String> = row.get("warm");
        let raw_tier = reputation::Tier::parse(row.get::<String, _>("tier").as_str());
        let Some(tier) = raw_tier.and_then(|t| reputation::rank(t, explore)) else { continue };
        let explore_this = explore && raw_tier == Some(reputation::Tier::Probation);
        cands.push(scheduler::Cand {
            id: id.clone(),
            op: format!("{owner}:{}", operator_label(&capabilities, &id)),
            mem: scheduler::advertised_mem(&capabilities),
            load: row.get::<f64, _>("load"),
            warm: warm.iter().filter_map(|w| w.split_once(':')).filter_map(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).collect(),
            tier,
            reply_ms: row.get::<Option<f64>, _>("reply_ms"),
            compute_ms: row.get::<Option<f64>, _>("compute_ms"),
            explore: explore_this,
            jitter_ms: row.get::<Option<f64>, _>("jitter_ms"),
            rep_score: row.get::<Option<f64>, _>("rep_score"),
            load_s: row.get::<Option<f64>, _>("load_s"),
            bw_mbps: row.get::<Option<f64>, _>("bw_mbps"),
            round_bytes: scheduler::model_round_bytes(requested_model),
            slots: row.get::<i64, _>("free_slots").clamp(1, 64) as usize,
            disk: scheduler::advertised_disk(&capabilities),
        });
        region_perf.push((serde_json::from_value(row.get::<Value, _>("region_net")).unwrap_or_default(), row.get::<Option<f64>, _>("compute_ms")));
        claimed.push(ClaimedWorker { id, endpoint_url: row.get("endpoint_url"), public_key: row.get("public_key"), capabilities });
    }
    // Regional instances: leave the task briefly to a live region whose nearest eligible worker
    // is clearly closer (its rounds are faster); after LATENT0_API_REGION_DEFER_MS anyone runs it.
    if let Some(mine) = reputation::api_region() {
        let others: Vec<(String, f64)> = regions::live_regions(&state.db, &mine)
            .await
            .into_iter()
            .filter_map(|r| regions::best_anchor_ms(&region_perf, &r).map(|ms| (r, ms)))
            .collect();
        if let Some(better) = regions::defer_to(regions::best_anchor_ms(&region_perf, &mine), &others, age_ms, regions::max_defer_ms(), task_id.as_u128() % 4 == 0) {
            eprintln!("task {task_id}: deferring to region {better} (nearer worker)");
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
    }
    scheduler::fill_unmeasured(&mut cands);
    let layer_bytes = scheduler::kernel_layer_bytes(requested_model);
    let forced = std::env::var("LATENT0_API_PIECES").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&p| p >= 1);
    let forced_slices = std::env::var("LATENT0_API_SLICES").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&s| s >= 1);
    let max_pieces = std::env::var("LATENT0_API_MAX_PIECES").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32).clamp(1, 256);
    let max_cell = std::env::var("LATENT0_API_MAX_CELL_BYTES").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1u64 << 30).max(1 << 20);
    let placed = match &layer_bytes {
        Some(b) if forced_slices.is_some_and(|s| s > 1) => {
            let s = forced_slices.unwrap().clamp(1, 16);
            if let Some(p) = forced {
                scheduler::plan_pieces(b, p)
                    .ok_or_else(|| format!("cannot split into {p} pieces"))
                    .and_then(|ranges| {
                        let pb = scheduler::piece_bytes(b, &ranges);
                        let cells: Vec<u64> = pb.iter().flat_map(|&bytes| std::iter::repeat_n(bytes / s as u64, s)).collect();
                        let n = cells.len();
                        scheduler::plan_elastic(&cands, shares, &cells, Some(n), n, true)
                            .map(|plan| (plan, ranges, s, cells))
                    })
            } else {
                scheduler::plan_cells(&cands, shares, b, Some(s), max_cell, true)
                    .map(|c| (c.plan, c.pieces, c.slices, c.cell_bytes))
            }
        }
        Some(b) => {
            let layered = scheduler::plan_elastic(&cands, shares, b, forced, max_pieces, true);
            match layered {
                Ok(p) if !p.swap => {
                    let pb = scheduler::piece_bytes(b, &p.ranges);
                    Ok((p.clone(), p.ranges, 1usize, pb))
                }
                other => scheduler::plan_cells(&cands, shares, b, None, max_cell, true)
                    .map(|c| (c.plan, c.pieces, c.slices, c.cell_bytes))
                    .or_else(|e| {
                        other
                            .map(|p| {
                                let pb = scheduler::piece_bytes(b, &p.ranges);
                                (p.clone(), p.ranges, 1usize, pb)
                            })
                            .map_err(|_| e)
                    }),
            }
        }
        None => scheduler::plan_elastic(&cands, shares, &[0], Some(1), 1, true).map(|p| (p.clone(), p.ranges, 1usize, vec![0])),
    };
    let Ok((plan, piece_ranges, slices, pbytes)) = placed else {
        tx.rollback().await.map_err(ApiError::internal)?;
        return Ok(Claim::Skip(task_id));
    };
    let mut cells_of: std::collections::BTreeMap<usize, i64> = std::collections::BTreeMap::new();
    for &c in plan.grid.iter().flatten() {
        *cells_of.entry(c).or_default() += 1;
    }
    // Lock workers strictly in canonical worker_id order so concurrent transactions can never
    // deadlock or leave partial locks behind.
    let mut lock_order: Vec<(usize, i64)> = cells_of.into_iter().collect();
    lock_order.sort_by(|(a, _), (b, _)| cands[*a].id.cmp(&cands[*b].id));
    for (c, k) in lock_order {
        let id = &cands[c].id;
        let locked: Option<String> = sqlx::query_scalar(
            "SELECT id FROM workers WHERE id=$1 AND state IN ('online','available') FOR UPDATE SKIP LOCKED",
        )
            .bind(id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        if locked.is_none() {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
        let free: bool = sqlx::query_scalar("SELECT (SELECT count(*) FROM task_workers WHERE worker_id=$1) + $2 <= session_slots FROM workers WHERE id=$1")
            .bind(id)
            .bind(k)
            .fetch_one(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        if !free {
            tx.rollback().await.map_err(ApiError::internal)?;
            return Ok(Claim::Skip(task_id));
        }
    }
    let pieces = piece_ranges.len();
    // Deterministic slice affinity: within each (party, piece), sort the `slices` workers by
    // worker_id so Slice 0..r-1 always map to the same physical worker across back-to-back
    // requests instead of swapping slice caches on minor RTT jitter.
    let mut plan = plan;
    if slices > 1 {
        for row in &mut plan.grid {
            for s in 0..pieces {
                let slice_group = &mut row[s * slices..(s + 1) * slices];
                slice_group.sort_by(|&a, &b| cands[a].id.cmp(&cands[b].id));
            }
        }
    }
    // party-major: worker for (party p, piece s, slice k) at index (p * pieces + s) * slices + k
    let workers: Vec<ClaimedWorker> = plan.grid.iter().flatten().map(|&c| claimed[c].clone()).collect();
    eprintln!(
        "task {task_id} quorum at {} ms: {shares} shares + 0 spare{} | {}",
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0),
        if pieces > 1 || slices > 1 { format!(" x {pieces} pieces x {slices} slices {piece_ranges:?}") } else { String::new() },
        plan.grid.iter().flatten().map(|&c| format!("{}({})", cands[c].id, cands[c].op)).collect::<Vec<_>>().join(" ")
    );

    sqlx::query("UPDATE tasks SET status='processing',attempts=attempts+1,lease_until=now()+interval '5 minutes',updated_at=now() WHERE id=$1")
        .bind(task_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    for (cell, worker) in workers.iter().enumerate() {
        sqlx::query("UPDATE workers SET active_task_id=$1 WHERE id=$2")
            .bind(task_id)
            .bind(&worker.id)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        sqlx::query("INSERT INTO task_workers(task_id,worker_id,cell) VALUES($1,$2,$3) ON CONFLICT DO NOTHING")
            .bind(task_id)
            .bind(&worker.id)
            .bind(cell as i32)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
    }
    tx.commit().await.map_err(ApiError::internal)?;
    // If any scheduled cell had to fall back to a cold worker, trigger the popularity warmer
    // so additional idle/empty workers preload this model ahead of incoming traffic.
    let cold_workers: usize = plan
        .grid
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|&(idx, &c)| {
                    let p = idx / slices.max(1);
                    piece_ranges.get(p).is_some_and(|r| !cands[c].warm.contains(r))
                })
                .count()
        })
        .sum();
    let had_cold_cell = cold_workers > 0;
    let model_bytes: u64 = pbytes.iter().copied().sum();
    if had_cold_cell {
        warmer::trigger_soon(state.clone());
    }
    // Feed real inference demand (warm/cold, region, pool, workers used) to the coordinator's
    // adaptive self-learning residency planner (fire-and-forget; zero added request latency).
    {
        let model_owned = requested_model.to_owned();
        let region_owned = reputation::api_region().unwrap_or_else(|| "global".into());
        let used_ids: Vec<String> = workers.iter().map(|w| w.id.clone()).collect();
        let backend = if pieces > 1 { "ss-unfused" } else { "ss-cpu" };
        report_planner_demand_async(model_owned, backend.to_owned(), region_owned, "public".into(), !had_cold_cell, used_ids);
    }
    let spares: Vec<ClaimedWorker> = scheduler::spares(&cands, &plan, &pbytes, 3).into_iter().map(|c| claimed[c].clone()).collect();
    let assigned_json: Vec<Value> = workers.iter().map(|w| json!({"id": w.id, "endpoint_url": w.endpoint_url})).collect();
    let spares_json: Vec<Value> = spares.iter().map(|w| json!({"id": w.id, "endpoint_url": w.endpoint_url})).collect();
    let relay_tickets = credits::relay_tickets(&assigned_json, &spares_json, task_id);
    Ok(Claim::Task(ClaimedTask {
        id: task_id,
        user_id,
        payload,
        shares,
        workers,
        spares,
        pieces: if pieces > 1 { piece_ranges } else { Vec::new() },
        slices,
        piece_bytes: pbytes,
        relay_tickets,
        cold_workers,
        model_bytes,
    }))
}

async fn task_dispatcher(state: AppState) {
    // Worker reservations bound active work. Keep claiming immediately while
    // complete worker groups remain; queued requests resume as workers are freed.
    let mut last_recovery = std::time::Instant::now();
    let mut last_queue_check = std::time::Instant::now();
    let mut last_queue_positions: std::collections::HashMap<Uuid, i64> =
        std::collections::HashMap::new();
    let mut skipped: Vec<Uuid> = Vec::new();
    loop {
        if last_recovery.elapsed() >= std::time::Duration::from_secs(30) {
            if let Err(error) = recover_expired_tasks(&state).await {
                eprintln!("task lease recovery failed: {error}");
            }
            last_recovery = std::time::Instant::now();
        }
        if last_queue_check.elapsed() >= std::time::Duration::from_secs(2) {
            maintain_queued_tasks(&state, &mut last_queue_positions).await;
            last_queue_check = std::time::Instant::now();
        }
        match claim_cloud_task(&state, &skipped).await {
            Ok(Claim::Skip(id)) => skipped.push(id),
            Ok(Claim::Task(task)) => {
                let task_state = state.clone();
                tokio::spawn(async move {
                    execute_claimed_task(task_state, task).await;
                });
            }
            Ok(Claim::Idle) => {
                // a new pass after waiting: previously skipped tasks are tried again
                skipped.clear();
                tokio::select! {
                    _ = state.dispatch.notified() => {}
                    _ = tokio::time::sleep(std::time::Duration::from_millis(250)) => {}
                }
            }
            Err(error) => {
                eprintln!("cloud task claim failed: {}", error.1);
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            }
        }
    }
}

struct WorkerLockGuard {
    db: PgPool,
    dispatch: std::sync::Arc<tokio::sync::Notify>,
    task_id: Uuid,
    armed: bool,
}

impl WorkerLockGuard {
    fn new(
        db: PgPool,
        dispatch: std::sync::Arc<tokio::sync::Notify>,
        task_id: Uuid,
        armed: bool,
    ) -> Self {
        Self { db, dispatch, task_id, armed }
    }

    async fn release_now(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        if let Err(error) = sqlx::query(
            "WITH freed AS (DELETE FROM task_workers WHERE task_id=$1) UPDATE workers SET active_task_id=NULL WHERE active_task_id=$1",
        )
        .bind(self.task_id)
        .execute(&self.db)
        .await
        {
            eprintln!("could not release workers for task {}: {error}", self.task_id);
        }
        self.dispatch.notify_one();
    }
}

impl Drop for WorkerLockGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let db = self.db.clone();
        let dispatch = self.dispatch.clone();
        let task_id = self.task_id;
        tokio::spawn(async move {
            let _ = sqlx::query(
                "WITH freed AS (DELETE FROM task_workers WHERE task_id=$1) UPDATE workers SET active_task_id=NULL WHERE active_task_id=$1",
            )
            .bind(task_id)
            .execute(&db)
            .await;
            dispatch.notify_one();
        });
    }
}

async fn execute_claimed_task(state: AppState, task: ClaimedTask) {
    let task_id = task.id;
    let task_workers = task.workers.clone();
    let mut lock_guard = WorkerLockGuard::new(
        state.db.clone(),
        state.dispatch.clone(),
        task_id,
        !task_workers.is_empty(),
    );
    let task_user = task.user_id;
    let shares = task.shares;
    let cold_workers = task.cold_workers;
    let model_bytes = task.model_bytes;
    let security_mode = task.payload["security_mode"]
        .as_str()
        .unwrap_or("shamir")
        .to_owned();
    let threshold: Option<usize> = match security_mode.as_str() {
        "tee" | "ring32" | "ring32-gpu" => None,
        _ => Some(effective_threshold_for_shares(shares)),
    };
    let size_hint = if model_bytes >= 1_000_000_000 {
        format!(" (~{:.2} GB)", model_bytes as f64 / 1e9)
    } else if model_bytes >= 1_000_000 {
        format!(" (~{:.0} MB)", model_bytes as f64 / 1e6)
    } else {
        String::new()
    };
    let (init_phase, init_detail) = if security_mode == "tee" {
        (
            "attesting_tee",
            "Locked confidential TEE worker — attesting enclave & starting 1-RTT inference…".to_string(),
        )
    } else if cold_workers > 0 {
        (
            "downloading_shards",
            format!(
                "Model isn't warm yet on {cold_workers}/{} worker{} — workers are downloading model weights{size_hint} from registry.latent0.com (one-time per worker, then cached)…",
                task_workers.len(),
                if task_workers.len() == 1 { "" } else { "s" }
            ),
        )
    } else if matches!(security_mode.as_str(), "ring32" | "ring32-gpu") {
        (
            "scheduling",
            format!(
                "Locked {} warm worker{} ({}) — starting…",
                task_workers.len(),
                if task_workers.len() == 1 { "" } else { "s" },
                if security_mode == "ring32-gpu" {
                    "client-aided masked GPU Z_2^32 + Freivalds"
                } else {
                    "2-party additive Z_2^32 + Freivalds"
                }
            ),
        )
    } else {
        (
            "scheduling",
            format!(
                "Locked {} warm worker{} (model already loaded in RAM; t={}, n={shares}) — starting…",
                task_workers.len(),
                if task_workers.len() == 1 { "" } else { "s" },
                threshold.unwrap_or(0),
            ),
        )
    };
    publish_and_persist_task_status(
        &state.db,
        &state.redis,
        task_id,
        init_phase,
        &init_detail,
        json!({
            "shares": shares,
            "threshold": threshold,
            "workers": task_workers.len(),
            "cold_workers": cold_workers,
            "model_bytes": model_bytes,
        }),
    )
    .await;
    // party-major assignment: the first party's cells are the anchor (critical path)
    let anchor_ids: Vec<String> = if task.shares > 2 { task.workers.iter().take(task.workers.len() / task.shares.max(1)).map(|w| w.id.clone()).collect() } else { Vec::new() };
    let streaming = task.payload["stream"].as_bool().unwrap_or(false);
    let redis_client = state.redis.clone();
    let db = state.db.clone();
    let runtime = tokio::runtime::Handle::current();
    let cloud_timeout_s: u64 = std::env::var("LATENT0_CLOUD_TASK_TIMEOUT_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(900)
        .clamp(60, 3600);
    let idle_timeout_s: u64 = std::env::var("LATENT0_CLOUD_IDLE_TIMEOUT_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(180)
        .clamp(30, 1800);
    let download_timeout_s: u64 = std::env::var("LATENT0_CLOUD_DOWNLOAD_TIMEOUT_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600)
        .clamp(60, 3600);
    let cancel_handle = verified_client::CancelHandle::new();
    let terminal_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let started_at = std::time::Instant::now();
    let last_progress_ms = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let in_download = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(cold_workers > 0));
    let mut blocking = tokio::task::spawn_blocking({
        let cancel_handle = cancel_handle.clone();
        let terminal_flag = terminal_flag.clone();
        let last_progress_ms = last_progress_ms.clone();
        let in_download = in_download.clone();
        move || {
            run_verified_completion(
                task,
                Some(redis_client),
                streaming,
                db,
                runtime,
                cancel_handle,
                terminal_flag,
                started_at,
                last_progress_ms,
                in_download,
            )
        }
    });
    let mut watchdog = tokio::time::interval(std::time::Duration::from_secs(1));
    watchdog.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    watchdog.tick().await;
    let execution = loop {
        tokio::select! {
            joined = &mut blocking => break joined,
            _ = watchdog.tick() => {
                let total_s = started_at.elapsed().as_secs();
                let last_ms = last_progress_ms.load(std::sync::atomic::Ordering::Relaxed);
                let idle_s = (started_at.elapsed().as_millis() as u64).saturating_sub(last_ms) / 1000;
                let active_idle_limit = if in_download.load(std::sync::atomic::Ordering::Relaxed) {
                    download_timeout_s
                } else {
                    idle_timeout_s
                };
                if total_s >= cloud_timeout_s || idle_s >= active_idle_limit {
                    terminal_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                    cancel_handle.cancel();
                    // Give the cancelled blocking thread up to 3s to exit and drop its worker
                    // relay sessions cleanly before we unlock the workers in Postgres.
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_secs(3),
                        &mut blocking,
                    )
                    .await;
                    let reason = if total_s >= cloud_timeout_s {
                        format!(
                            "verified inference exceeded max task duration ({cloud_timeout_s}s)"
                        )
                    } else if in_download.load(std::sync::atomic::Ordering::Relaxed) {
                        format!(
                            "verified inference timed out after {active_idle_limit}s waiting for workers to download and load model weights"
                        )
                    } else {
                        format!(
                            "verified inference timed out after {active_idle_limit}s with no worker progress"
                        )
                    };
                    break Ok(Err(anyhow::anyhow!("{reason}")));
                }
            }
        }
    };
    terminal_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    // The worker sessions are over: free all locked workers atomically before slower
    // bookkeeping so the next queued prompt can immediately lock them and run.
    lock_guard.release_now().await;
    let mut terminal_event;
    let outcome = match execution {
        Ok(Ok(mut result)) => {
            terminal_event = Some(json!({
                "type":"done",
                "finish_reason":result["choices"][0]["finish_reason"],
                "usage":result["usage"],
                "latent0":result["latent0"]
            }));
            let warmth = result
                .as_object_mut()
                .and_then(|object| object.remove("_worker_warmth"))
                .unwrap_or_else(|| json!([]));
            let perf = result.as_object_mut().and_then(|object| object.remove("_worker_perf")).unwrap_or_else(|| json!([]));
            if let Err(error) = record_worker_outcomes(&state.db, task_id, &perf).await {
                eprintln!("could not record worker performance for task {task_id}: {error:#}");
            }
            let model_name = result["model"].as_str().map(str::to_owned);
            // hosted credits: the requester pays (up to its balance), other accounts' workers earn
            match credits::settle_hosted(
                &state.db,
                task_id,
                task_user,
                model_name.as_deref().unwrap_or_default(),
                result["usage"]["prompt_tokens"].as_i64().unwrap_or(0),
                result["usage"]["completion_tokens"].as_i64().unwrap_or(0),
                &perf,
                &anchor_ids,
            )
            .await
            {
                Ok((charge, paid)) if charge > 0 => eprintln!("task {task_id}: charged {charge} credits, paid {paid} workers"),
                Ok(_) => {}
                Err(error) => eprintln!("could not settle credits for task {task_id}: {error:#}"),
            }
            let input_tokens = result["usage"]["prompt_tokens"].as_i64().unwrap_or(0);
            let output_tokens = result["usage"]["completion_tokens"].as_i64().unwrap_or(0);
            let decode_wall_ms = result["latent0"]["decode_wall_ms"].as_i64().unwrap_or(0);
            if let Err(error) = network::count_task(
                &state.db,
                model_name.as_deref(),
                true,
                input_tokens,
                output_tokens,
                decode_wall_ms,
            )
            .await
            {
                eprintln!("could not count task {task_id}: {error:#}");
            }
            if let Err(error) = record_worker_model_cache(&state.db, task_id, &warmth).await {
                eprintln!(
                    "could not record verified worker cache inventory for task {task_id}: {error:#}"
                );
            }
            let receipts = result["latent0"]["receipts_verified"].as_u64().unwrap_or(0);
            let done_detail = format!(
                "Verified & complete · {output_tokens} token{} · {receipts} signed receipts",
                if output_tokens == 1 { "" } else { "s" }
            );
            sqlx::query(
                "UPDATE tasks
                 SET status='completed',
                     status_phase='completed',
                     status_detail=$3,
                     status_updated_at=now(),
                     status_history = COALESCE(status_history, '[]'::jsonb) || jsonb_build_array(jsonb_build_object('phase','completed','detail',$3,'at',now())),
                     result=$2,
                     lease_until=NULL,
                     updated_at=now()
                 WHERE id=$1",
            )
            .bind(task_id)
            .bind(result)
            .bind(&done_detail)
            .execute(&state.db)
            .await
            .map(|_| ())
            .map_err(|error| error.to_string())
        }
        Ok(Err(error)) => {
            let msg = format!("{error:#}");
            terminal_event = Some(json!({"type":"error","message":msg}));
            let failure = json!({"error":msg});
            let stored = sqlx::query(
                "UPDATE tasks
                 SET status='failed',
                     status_phase='failed',
                     status_detail=$3,
                     status_updated_at=now(),
                     status_history = COALESCE(status_history, '[]'::jsonb) || jsonb_build_array(jsonb_build_object('phase','failed','detail',$3,'at',now())),
                     result=$2,
                     lease_until=NULL,
                     updated_at=now()
                 WHERE id=$1",
            )
            .bind(task_id)
            .bind(failure)
            .bind(&msg)
                .execute(&state.db)
                .await
                .map(|_| ())
                .map_err(|db_error| db_error.to_string());
            eprintln!("cloud task {task_id} failed: {error:#}");
            let _ = network::count_task(&state.db, None, false, 0, 0, 0).await;
            stored
        }
        Err(error) => {
            terminal_event = Some(json!({"type":"error"}));
            eprintln!("cloud task {task_id} execution join failed: {error}");
            sqlx::query("UPDATE tasks SET status='failed',result=$2,lease_until=NULL,updated_at=now() WHERE id=$1")
                .bind(task_id)
                .bind(json!({"error":"verified inference worker failed"}))
                .execute(&state.db)
                .await
                .map(|_| ())
                .map_err(|db_error| db_error.to_string())
        }
    };
    if let Err(error) = outcome {
        eprintln!("could not settle cloud task {task_id}: {error}");
        terminal_event = Some(json!({"type":"error"}));
    }
    if let Some(event) = terminal_event {
        if let Err(error) = publish_chat_stream_event(&state, task_id, event).await {
            eprintln!("could not publish final stream event for task {task_id}: {error}");
        }
    }
}

async fn publish_chat_stream_event(
    state: &AppState,
    task_id: Uuid,
    event: Value,
) -> anyhow::Result<()> {
    let mut connection = state.redis.get_multiplexed_async_connection().await?;
    let _: usize = connection
        .publish(stream_channel(task_id), event.to_string())
        .await?;
    Ok(())
}

/// Remove the template's special tokens from user content, repeatedly, so nested
/// fragments like `<|im_<|im_end|>start|>` cannot reassemble into a marker.
fn strip_chat_markers(content: &str) -> String {
    const MARKERS: [&str; 3] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
    let mut text = content.to_owned();
    loop {
        let next = MARKERS.iter().fold(text.clone(), |t, m| t.replace(m, ""));
        if next == text {
            return text;
        }
        text = next;
    }
}

/// S5: a replacement worker chosen at failure time, when the claim-time spares are used up or
/// gone. Same rules as claim-time spares: the task owner's own online workers, least loaded
/// first, of an operator that does not already hold a share of this job. The worker is reserved
/// (`task_workers`, capacity re-read under its row lock) so it is accounted and released with
/// the task. The client still pins its identity key and admits it through the exposure ledger.
#[allow(clippy::too_many_arguments)]
async fn fresh_spare(
    db: &PgPool,
    task_id: Uuid,
    user_id: Uuid,
    model: &str,
    need: Option<u64>,
    range: Option<(usize, usize)>,
    exclude_ids: &[String],
    exclude_ops: &std::collections::BTreeSet<String>,
) -> anyhow::Result<Option<ClaimedWorker>> {
    let mut tx = db.begin().await?;
    // quarantined identities (by worker id or Noise key, so re-registering does not clear it)
    // are never offered as spares either
    let rows = sqlx::query("SELECT w.id,w.user_id,w.endpoint_url,w.public_key,w.capabilities FROM workers w WHERE (w.capabilities ? 'pool:network' OR w.user_id=$1) AND w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds' AND NOT EXISTS (SELECT 1 FROM worker_perf q JOIN workers qw ON qw.id=q.worker_id WHERE (qw.id=w.id OR (w.public_key<>'' AND qw.public_key=w.public_key)) AND COALESCE(CASE WHEN q.override_until > now() THEN q.tier_override END, q.tier)='quarantined') ORDER BY EXISTS(SELECT 1 FROM worker_model_cache c WHERE c.worker_id=w.id AND c.model=$2 AND c.loaded_at > now() - interval '30 days') DESC, (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id)::float / w.session_slots ASC, w.last_seen_at DESC LIMIT 64")
        .bind(user_id)
        .bind(model)
        .fetch_all(&mut *tx)
        .await?;
    // piece-aware: able to hold the piece (advertised memory), then holding exactly that piece
    let warm_range: Option<String> = range.map(|(a, b)| format!("{a}:{b}"));
    let mut ordered: Vec<(bool, sqlx::postgres::PgRow)> = Vec::new();
    for row in rows {
        let id: String = row.get("id");
        let caps: Value = row.get("capabilities");
        if need.is_some_and(|n| scheduler::advertised_mem(&caps).is_some_and(|m| m < n)) {
            continue;
        }
        let exact: bool = match &warm_range {
            Some(r) => sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM worker_model_cache c WHERE c.worker_id=$1 AND c.model=$2 AND (c.piece_start::text||':'||c.piece_end::text)=$3)")
                .bind(&id)
                .bind(model)
                .bind(r)
                .fetch_one(&mut *tx)
                .await?,
            None => false,
        };
        ordered.push((!exact, row));
    }
    ordered.sort_by_key(|(cold, _)| *cold);
    for (_, row) in ordered {
        let id: String = row.get("id");
        let op = operator_label(&row.get::<Value, _>("capabilities"), &id);
        if exclude_ids.contains(&id) || exclude_ops.contains(&op) {
            continue;
        }
        let locked: Option<String> = sqlx::query_scalar("SELECT id FROM workers WHERE id=$1 FOR UPDATE SKIP LOCKED")
            .bind(&id)
            .fetch_optional(&mut *tx)
            .await?;
        if locked.is_none() {
            continue;
        }
        let free: bool = sqlx::query_scalar("SELECT (SELECT count(*) FROM task_workers WHERE worker_id=$1) < session_slots FROM workers WHERE id=$1")
            .bind(&id)
            .fetch_one(&mut *tx)
            .await?;
        if !free {
            continue;
        }
        sqlx::query("INSERT INTO task_workers(task_id,worker_id) VALUES($1,$2) ON CONFLICT DO NOTHING")
            .bind(task_id)
            .bind(&id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        return Ok(Some(ClaimedWorker { id, endpoint_url: row.get("endpoint_url"), public_key: row.get("public_key"), capabilities: row.get("capabilities") }));
    }
    tx.rollback().await?;
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn run_verified_completion(
    mut task: ClaimedTask,
    stream_redis: Option<redis::Client>,
    publish_tokens: bool,
    db: PgPool,
    runtime: tokio::runtime::Handle,
    cancel_handle: verified_client::CancelHandle,
    terminal_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    started_at: std::time::Instant,
    last_progress_ms: std::sync::Arc<std::sync::atomic::AtomicU64>,
    in_download: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> anyhow::Result<Value> {
    let model = resolve_model(task.payload["model"].as_str()).context("unsupported model")?;
    let model = model.as_str();
    let messages: Vec<ChatMessage> = serde_json::from_value(task.payload["messages"].clone())?;
    anyhow::ensure!(!messages.is_empty(), "messages must not be empty");
    let mut image_b64: Option<String> = None;
    let mut pairs: Vec<(String, String)> = Vec::with_capacity(messages.len());
    for message in &messages {
        anyhow::ensure!(
            ["system", "user", "assistant"].contains(&message.role.as_str()),
            "unsupported chat role"
        );
        let text = parse_message_content(&message.content, &mut image_b64)
            .map_err(|e| anyhow::anyhow!("{}", e.1))?;
        pairs.push((message.role.clone(), text));
    }
    let (prompt, public_prefix) = format_hosted_prompt(model, &pairs);
    let max_tokens = task.payload["max_tokens"]
        .as_u64()
        .unwrap_or(256)
        .clamp(1, 4096);
    let security_mode = task.payload["security_mode"]
        .as_str()
        .unwrap_or("shamir")
        .to_owned();
    if security_mode == "tee" {
        anyhow::ensure!(
            task.workers.len() == 1,
            "TEE mode requires exactly one online TEE worker"
        );
    } else {
        anyhow::ensure!(
            task.workers.len() >= 2,
            "at least two online workers are required"
        );
    }
    let shares = task.shares;
    let threshold: Option<usize> = match security_mode.as_str() {
        "tee" | "ring32" | "ring32-gpu" => None,
        _ => Some(effective_threshold_for_shares(shares)),
    };
    let mut publisher = stream_redis.as_ref().and_then(|client| client.get_connection().ok());
    if stream_redis.is_some() && publisher.is_none() {
        eprintln!(
            "token streaming for task {} is unavailable; inference will continue",
            task.id
        );
    }
    let ticket_map: Option<serde_json::Map<String, Value>> = task.relay_tickets.as_object().map(|t| {
        task.workers
            .iter()
            .chain(task.spares.iter())
            .filter_map(|w| {
                t.get(&w.id)
                    .map(|tk| (internal_relay_endpoint(&w.endpoint_url), tk.clone()))
            })
            .collect()
    });
    let mut request = json!({
        "model": model,
        "prompt": prompt,
        "max_new_tokens": max_tokens,
        "shares": shares,
        "threshold": threshold,
        "security_mode": security_mode,
        // party-major: shares × pieces × slices endpoints (loopback coordinator shortcut
        // bypasses local Nginx double-TLS while keeping Noise NK end-to-end encrypted)
        "worker_endpoints": task.workers.iter()
            .map(|worker| format!("{}={}", internal_relay_endpoint(&worker.endpoint_url), worker.public_key)).collect::<Vec<_>>(),
        "replacement_endpoints": task.spares.iter()
            .map(|worker| format!("{}={}", internal_relay_endpoint(&worker.endpoint_url), worker.public_key)).collect::<Vec<_>>(),
        "pieces": task.pieces.len().max(1),
        "piece_plan": if task.pieces.is_empty() { None } else { Some(task.pieces.clone()) },
        "slices": task.slices.max(1),
        "stop_at_eos": true,
        // client-side KV prefix reuse: within this account only, plus known public system turns
        "cache_scope": task.user_id.to_string(),
        "public_prefix": public_prefix,
        // the client may ask for a replacement chosen at failure time (S5)
        "spare_on_demand": true,
        "no_draft": task.payload["no_draft"].as_bool().unwrap_or(false),
        "cold_workers": task.cold_workers,
        "model_bytes": task.model_bytes,
    });
    if let Some(schema) = task.payload.get("json_schema").filter(|v| !v.is_null()) {
        request["json_schema"] = schema.clone();
    }
    if let Some(img) = image_b64 {
        request["image_b64"] = Value::String(img);
        request["vlm_messages"] = json!(pairs);
        request["public_prefix"] = Value::Null;
    }
    if let Some(tm) = ticket_map.filter(|m| !m.is_empty()) {
        request["relay_tickets"] = Value::Object(tm);
    }
    let task_id = task.id;
    let pieces_len = task.pieces.len().max(1);
    let slices_len = task.slices.max(1);
    let piece_label = |piece_idx: usize| -> String {
        task.pieces
            .get(piece_idx)
            .map(|(a, b)| format!("L{a}..{b}"))
            .unwrap_or_else(|| format!("piece-{piece_idx}"))
    };
    let assigned_tiles: Vec<(String, String)> = task
        .workers
        .iter()
        .enumerate()
        .map(|(idx, w)| {
            let piece_idx = (idx / slices_len) % pieces_len;
            let shard = piece_label(piece_idx);
            network::prepare_worker_load(&w.id, model, &shard, Some(&w.capabilities));
            (w.id.clone(), shard)
        })
        .collect();
    let mut fresh: Vec<ClaimedWorker> = Vec::new();
    let mut need_spare = |slot: usize, piece: usize| -> Option<String> {
        let range = task.pieces.get(piece).copied();
        let shard = range
            .map(|(a, b)| format!("L{a}..{b}"))
            .unwrap_or_else(|| format!("piece-{piece}"));
        if let Some(failed_w) = task.workers.get(slot) {
            network::record_worker_event(&failed_w.id, "invalid", Some(model), Some(&shard), None, None);
        }
        let need = task.piece_bytes.get(piece).copied().filter(|b| *b > 0).map(scheduler::need);
        let exclude_ids: Vec<String> = task.workers.iter().chain(task.spares.iter()).chain(fresh.iter()).map(|w| w.id.clone()).collect();
        let exclude_ops: std::collections::BTreeSet<String> =
            task.workers.iter().chain(task.spares.iter()).chain(fresh.iter()).map(|w| operator_label(&w.capabilities, &w.id)).collect();
        // all eligible workers may be busy at the moment of failure: wait a little for one to
        // free up (`LATENT0_SPARE_WAIT_S`, default 30) before the request fails closed
        let wait = std::time::Duration::from_secs(std::env::var("LATENT0_SPARE_WAIT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(30));
        let deadline = std::time::Instant::now() + wait;
        let found = loop {
            let r = runtime.block_on(fresh_spare(&db, task_id, task.user_id, model, need, range, &exclude_ids, &exclude_ops));
            if !matches!(r, Ok(None)) || std::time::Instant::now() >= deadline {
                break r;
            }
            std::thread::sleep(std::time::Duration::from_secs(2));
        };
        match found {
            Ok(Some(w)) => {
                eprintln!("task {task_id} slot {slot} piece {piece}: fresh spare {} ({})", w.id, operator_label(&w.capabilities, &w.id));
                network::prepare_worker_load(&w.id, model, &shard, Some(&w.capabilities));
                let endpoint = format!("{}={}", internal_relay_endpoint(&w.endpoint_url), w.public_key);
                fresh.push(w);
                Some(endpoint)
            }
            Ok(None) => {
                eprintln!("task {task_id} slot {slot} piece {piece}: no fresh spare available");
                None
            }
            Err(error) => {
                eprintln!("task {task_id} slot {slot} piece {piece}: fresh spare lookup failed: {error:#}");
                None
            }
        }
    };
    let mut marked_processing = false;
    let mut streamed_output_tokens = 0u64;
    let status_redis = stream_redis.clone();
    let status_db = db.clone();
    let status_rt = runtime.clone();
    let shares_meta = task.shares;
    let workers_meta = task.workers.len();
    let touch_progress = || {
        last_progress_ms.store(
            started_at.elapsed().as_millis() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    };
    let mut on_status = |phase: &str, detail: &str| {
        if terminal_flag.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        touch_progress();
        if phase != "downloading_shards" {
            in_download.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(rc) = status_redis.as_ref() {
            let db_c = status_db.clone();
            let rc_c = rc.clone();
            let ph = phase.to_owned();
            let dt = detail.to_owned();
            let meta = json!({
                "shares": shares_meta,
                "threshold": threshold,
                "workers": workers_meta,
            });
            status_rt.spawn(async move {
                publish_and_persist_task_status(&db_c, &rc_c, task_id, &ph, &dt, meta).await;
            });
        }
    };
    let assigned_for_ready: Vec<ClaimedWorker> =
        task.workers.iter().chain(task.spares.iter()).cloned().collect();
    let mut on_ready = |verified_ready: &Value| {
        if terminal_flag.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        touch_progress();
        in_download.store(false, std::sync::atomic::Ordering::Relaxed);
        if let Ok(warmth) = extract_worker_warmth(&assigned_for_ready, model, verified_ready, false) {
            if !warmth.is_empty() {
                let db_c = status_db.clone();
                let warmth_val = Value::Array(warmth);
                status_rt.spawn(async move {
                    if let Err(error) = record_worker_model_cache(&db_c, task_id, &warmth_val).await {
                        eprintln!(
                            "could not record early worker cache inventory for task {task_id}: {error:#}"
                        );
                    }
                });
            }
        }
    };
    let generated_report = verified_client::generate(
        model,
        &request,
        &cancel_handle,
        &mut need_spare,
        &mut on_status,
        &mut on_ready,
        &mut |text| {
            if terminal_flag.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            touch_progress();
            in_download.store(false, std::sync::atomic::Ordering::Relaxed);
            if !marked_processing {
                marked_processing = true;
                for (wid, shard) in &assigned_tiles {
                    network::record_worker_event(wid, "process", Some(model), Some(shard), None, None);
                }
                if let Some(rc) = status_redis.as_ref() {
                    let db_c = status_db.clone();
                    let rc_c = rc.clone();
                    let meta = json!({
                        "shares": shares_meta,
                        "threshold": threshold,
                        "workers": workers_meta,
                    });
                    status_rt.spawn(async move {
                        publish_and_persist_task_status(
                            &db_c,
                            &rc_c,
                            task_id,
                            "streaming",
                            "Streaming verified tokens…",
                            meta,
                        )
                        .await;
                    });
                }
            }
            streamed_output_tokens = streamed_output_tokens.saturating_add(1);
            network::record_live_output_token(model, 1);
            if publish_tokens {
                if let Some(connection) = publisher.as_mut() {
                    let result = redis::cmd("PUBLISH")
                        .arg(stream_channel(task_id))
                        .arg(json!({"type":"token","text":text}).to_string())
                        .query::<usize>(connection);
                    if let Err(error) = result {
                        eprintln!("token streaming for task {task_id} stopped: {error}");
                        publisher = None;
                    }
                }
            }
        },
    );
    drop(need_spare);
    // spares picked at failure time are assigned workers of this task from now on (readiness
    // records of replacement parties map to them)
    task.spares.extend(fresh);
    let inference_report = match generated_report {
        Ok(r) => r,
        Err(e) => {
            // a failed job still says who failed verification or departed: record that (by pinned
            // identity) before failing, so a cheater that makes jobs fail is quarantined
            if let Some(facts) = e.downcast_ref::<FailedSession>().and_then(|f| f.facts.as_ref()) {
                let outcomes = worker_outcomes(&task, facts, false);
                if let Err(err) = runtime.block_on(record_worker_outcomes(&db, task_id, &outcomes)) {
                    eprintln!("could not record worker outcomes for failed task {task_id}: {err:#}");
                }
            }
            return Err(e);
        }
    };
    {
        let stats = &inference_report["stats"];
        let ss = &stats["secret_sharing"];
        eprintln!(
            "task {} verified: setup {:.2}s (worker load {:.2}s, freivalds {:.3}s) | prefill {} tokens ({} cached) {:.2}s | decode {} tokens {:.2}s | client wall {:.2}s | receipts {} rejected {} | rounds {} | up {:.2} MB down {:.2} MB | prefill {} draft {}",
            task.id,
            inference_report["session_setup_s"].as_f64().unwrap_or(0.0),
            ss["load_wall_s"].as_f64().unwrap_or(0.0),
            ss["freivalds_setup_s"].as_f64().unwrap_or(0.0),
            stats["prompt_tokens"],
            inference_report["prefix_tokens_reused"],
            stats["prefill_wall_s"].as_f64().unwrap_or(0.0),
            stats["generated_tokens"],
            stats["per_generated_token_wall_s"].as_array().map(|v| v.iter().filter_map(Value::as_f64).fold(0.0, |a, b| a + b)).unwrap_or(0.0),
            stats["wall_s"].as_f64().unwrap_or(0.0),
            ss["verified"]["receipts_verified"],
            ss["verified"]["receipts_rejected"],
            stats["round_trips"],
            ss["bytes_up"].as_f64().unwrap_or(0.0) / 1e6,
            ss["bytes_down_wire"].as_f64().unwrap_or(0.0) / 1e6,
            inference_report["prefill_protocol"],
            inference_report["decode"],
        );
    }
    let generated = inference_report["generated"]
        .as_str()
        .context("inference report omitted generated text")?;
    let prompt_tokens = inference_report["stats"]["prompt_tokens"]
        .as_u64()
        .unwrap_or(0);
    let completion_tokens = inference_report["stats"]["generated_tokens"]
        .as_u64()
        .unwrap_or(max_tokens);
    let verified_stats = if security_mode == "tee" {
        &inference_report["verified"]
    } else {
        &inference_report["stats"]["secret_sharing"]["verified"]
    };
    let all_assigned: Vec<ClaimedWorker> =
        task.workers.iter().chain(task.spares.iter()).cloned().collect();
    let worker_warmth = if security_mode == "tee" {
        Vec::new()
    } else {
        extract_worker_warmth(&all_assigned, model, verified_stats, true)?
    };
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    let decode_times: Vec<f64> = inference_report["stats"]["per_generated_token_wall_s"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_f64).filter(|x| *x > 0.0).collect())
        .unwrap_or_default();
    let decode_wall: f64 = if security_mode == "tee" {
        inference_report["stats"]["decode_wall_s"]
            .as_f64()
            .unwrap_or_else(|| decode_times.iter().sum())
    } else {
        decode_times.iter().sum()
    };
    let decode_tps = if security_mode == "tee" {
        inference_report["stats"]["decode_tok_s"]
            .as_f64()
            .map(|v| (v * 1000.0).round() / 1000.0)
    } else if !decode_times.is_empty() && decode_wall > 0.0 {
        Some((decode_times.len() as f64 / decode_wall * 1000.0).round() / 1000.0)
    } else {
        None
    };
    let privacy_model = match security_mode.as_str() {
        "tee" => {
            if inference_report["tee_attested"].as_bool().unwrap_or(false) {
                "Attested hardware TEE (1-RTT Noise_NK)"
            } else {
                "Unattested local TEE dev simulation (1-RTT Noise_NK)"
            }
        }
        "ring32-gpu" => "Client-aided masked GPU Z_{2^32} + non-colluding seed helper + exact F_P Freivalds",
        "ring32" => "2-party additive Z_{2^32} secret sharing with exact F_P Freivalds checks",
        "hybrid" => "Validated per-shard hybrid (attested TEE + Ring32/Shamir via client Noise_NK)",
        _ => "Shamir secret sharing with Freivalds checks",
    };
    let privacy_policy = task.payload["privacy_policy"]
        .as_str()
        .unwrap_or("crypto_only");
    let verification_mode = match security_mode.as_str() {
        "tee" => verified_stats["verification_mode"]
            .as_str()
            .unwrap_or("tee-attested"),
        _ => verified_stats["verification_mode"]
            .as_str()
            .unwrap_or("independent-streamed"),
    };
    network::record_task_tokens(
        model,
        prompt_tokens,
        completion_tokens,
        if decode_wall > 0.0 { Some(decode_wall) } else { None },
        streamed_output_tokens,
    );
    Ok(json!({
        "id": format!("chatcmpl-{}", task.id.simple()),
        "object":"chat.completion",
        "created":created,
        "model":model,
        "choices":[{"index":0,"message":{"role":"assistant","content":generated},"finish_reason":inference_report["finish_reason"].as_str().unwrap_or(if completion_tokens >= max_tokens {"length"} else {"stop"})}],
        "usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,"total_tokens":prompt_tokens+completion_tokens},
        "latent0":{
            "task_id":task.id,
            "verified":true,
            "security_mode":security_mode,
            "privacy_policy":privacy_policy,
            "privacy_model":privacy_model,
            "verification_mode":verification_mode,
            "tee_platform":inference_report.get("tee_platform").cloned().unwrap_or(Value::Null),
            "tee_attested":inference_report.get("tee_attested").cloned().unwrap_or(Value::Null),
            "tee_measurement":inference_report.get("tee_measurement").cloned().unwrap_or(Value::Null),
            "ring32_rounds":inference_report["stats"]["secret_sharing"]["ring32_rounds"],
            "verified_job":inference_report["job_id"],
            "receipts_verified":verified_stats["receipts_verified"],
            "receipts_rejected":verified_stats["receipts_rejected"],
            "round_trips":inference_report["stats"]["round_trips"].as_u64().or_else(|| inference_report["stats"]["rounds"].as_u64()),
            "wall_s":inference_report["stats"]["wall_s"],
            "prefill_wall_s":inference_report["stats"]["prefill_wall_s"],
            "decode_tok_per_s":decode_tps,
            "decode_wall_ms":(decode_wall * 1000.0).round() as i64,
            "workers_used":task.workers.len(),
            "pieces":task.pieces.len().max(1),
            "slices":task.slices.max(1),
            // reused client-side KV positions and the verified job that computed them
            "prefix_tokens_reused":inference_report["prefix_tokens_reused"],
            "prefix_verified_in_job":inference_report["prefix_source_job"],
            "report":inference_report
        },
        "_worker_warmth":worker_warmth,
        "_worker_perf":worker_outcomes(&task, verified_stats, true)
    }))
}

/// Per-worker outcomes of a verified job (or a failed one: `completed` false) for the reputation
/// profiles. Attribution is by the pinned Noise identity key the scheduler assigned and the link
/// handshake authenticated (`workers.public_key`), never by a self-declared label. Failure
/// classes come from the client's structured records: `cheater_endpoint_keys` (failed the
/// client's checks) and `departures[].kind` (exited / unresponsive / policy).
fn worker_outcomes(task: &ClaimedTask, facts: &Value, completed: bool) -> Value {
    let account = |key: &str| -> Option<String> {
        task.workers.iter().chain(task.spares.iter()).find(|w| !w.public_key.is_empty() && w.public_key.eq_ignore_ascii_case(key)).map(|w| w.id.clone())
    };
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for k in facts["cheater_endpoint_keys"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        if let Some(id) = account(k) {
            if seen.insert(id.clone()) {
                out.push(json!({"worker_id": id, "outcome": "failed_verification"}));
            }
        }
    }
    for d in facts["departures"].as_array().into_iter().flatten() {
        let (Some(k), Some(kind)) = (d["endpoint_key"].as_str(), d["kind"].as_str()) else { continue };
        let outcome = match kind {
            "exited" => "exited",
            "unresponsive" => "unresponsive",
            _ => continue, // "verification" is covered above; "policy" says nothing about quality
        };
        if let Some(id) = account(k) {
            if seen.insert(id.clone()) {
                out.push(json!({"worker_id": id, "outcome": outcome}));
            }
        }
    }
    if completed {
        let model_name = facts["model"].as_str().map(str::to_owned);
        let ready_load_by_wid: std::collections::HashMap<String, f64> = facts["ready"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|pair| {
                let info = pair.get(1)?;
                let wid = info["worker_id"].as_str()?.to_owned();
                let load_s = info["fetch"]["fetch_s"].as_f64().unwrap_or(0.0)
                    + info["resident"]["load_s"].as_f64().unwrap_or(0.0);
                (load_s > 0.0).then_some((wid, load_s))
            })
            .collect();
        // one entry per (worker, cell): a worker holding several cells of its party is summed,
        // so it is paid and measured for all of its verified replies (not just the first cell)
        // (id, replies, reply_s, compute_s, misses, load_s, timed_replies, timed_compute_s)
        #[allow(clippy::type_complexity)]
        let mut agg: Vec<(String, i64, f64, Option<f64>, i64, Option<f64>, Option<i64>, Option<f64>)> = Vec::new();
        for p in facts["per_worker"].as_array().into_iter().flatten() {
            let Some(k) = p["endpoint_key"].as_str() else { continue };
            let Some(id) = account(k) else { continue };
            if seen.contains(&id) {
                continue; // already reported as a cheater or a departure
            }
            let load_s = p["worker_id"].as_str().and_then(|wid| ready_load_by_wid.get(wid).copied());
            let (replies, reply_s, compute_s, misses) = (p["replies"].as_i64().unwrap_or(0), p["reply_s"].as_f64().unwrap_or(0.0), p["compute_s"].as_f64(), p["lease_misses"].as_i64().unwrap_or(0));
            let (timed, timed_compute) = (p["timed_replies"].as_i64(), p["timed_compute_s"].as_f64());
            match agg.iter_mut().find(|a| a.0 == id) {
                Some(a) => {
                    a.1 += replies;
                    a.2 += reply_s;
                    a.3 = match (a.3, compute_s) {
                        (Some(x), Some(y)) => Some(x + y),
                        (x, y) => x.or(y),
                    };
                    a.4 += misses;
                    a.5 = a.5.or(load_s);
                    a.6 = match (a.6, timed) {
                        (Some(x), Some(y)) => Some(x + y),
                        (x, y) => x.or(y),
                    };
                    a.7 = match (a.7, timed_compute) {
                        (Some(x), Some(y)) => Some(x + y),
                        (x, y) => x.or(y),
                    };
                }
                None => agg.push((id, replies, reply_s, compute_s, misses, load_s, timed, timed_compute)),
            }
        }
        for (id, replies, reply_s, compute_s, misses, load_s, timed, timed_compute) in agg {
            seen.insert(id.clone());
            out.push(json!({
                "worker_id": id,
                "outcome": "completed",
                "replies": replies,
                "timed_replies": timed,
                "reply_s": reply_s,
                "compute_s": compute_s,
                "timed_compute_s": timed_compute,
                "lease_misses": misses,
                "load_s": load_s,
                "model": model_name,
            }));
        }
    }
    Value::Array(out)
}

/// Apply job outcomes to `worker_perf` (row-locked read-modify-write) and log events.
async fn record_worker_outcomes(db: &PgPool, task_id: Uuid, outcomes: &Value) -> anyhow::Result<()> {
    let w = reputation::Weights::from_env();
    let fleet: Option<f64> = sqlx::query_scalar("SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY (profile->>'reply_ms')::float8) FROM worker_perf WHERE profile ? 'reply_ms' AND profile->>'reply_ms' IS NOT NULL")
        .fetch_one(db)
        .await?;
    for o in outcomes.as_array().into_iter().flatten() {
        let Some(id) = o["worker_id"].as_str() else { continue };
        let outcome = match o["outcome"].as_str() {
            // latency is averaged over the TIMED replies (precomputed seed replies are not
            // latency samples); older clients without the field: all replies
            Some("completed") => reputation::Outcome::Completed {
                replies: o["timed_replies"].as_i64().unwrap_or_else(|| o["replies"].as_i64().unwrap_or(0)),
                reply_s: o["reply_s"].as_f64().unwrap_or(0.0),
                compute_s: o["timed_compute_s"].as_f64().or_else(|| o["compute_s"].as_f64()),
                load_s: o["load_s"].as_f64(),
                lease_misses: o["lease_misses"].as_i64().unwrap_or(0),
                model: o["model"].as_str().map(str::to_owned),
                region: reputation::api_region(),
            },
            Some("exited") => reputation::Outcome::Exited,
            Some("unresponsive") => reputation::Outcome::Unresponsive,
            Some("failed_verification") => reputation::Outcome::FailedVerification,
            _ => continue,
        };
        let mut tx = db.begin().await?;
        sqlx::query("INSERT INTO worker_perf(worker_id) VALUES($1) ON CONFLICT DO NOTHING").bind(id).execute(&mut *tx).await?;
        let row = sqlx::query("SELECT profile,tier FROM worker_perf WHERE worker_id=$1 FOR UPDATE").bind(id).fetch_one(&mut *tx).await?;
        let mut profile: reputation::Profile = serde_json::from_value(row.get::<Value, _>("profile")).unwrap_or_default();
        let old_tier: String = row.get("tier");
        reputation::record(&mut profile, &outcome, &w);
        let sc = reputation::score(&profile, fleet, &w);
        sqlx::query("UPDATE worker_perf SET profile=$2,tier=$3,score=$4,updated_at=now() WHERE worker_id=$1")
            .bind(id)
            .bind(serde_json::to_value(&profile)?)
            .bind(sc.tier.as_str())
            .bind(sc.total)
            .execute(&mut *tx)
            .await?;
        sqlx::query("INSERT INTO worker_perf_events(worker_id,kind,detail) VALUES($1,$2,$3)")
            .bind(id)
            .bind(o["outcome"].as_str().unwrap_or("?"))
            .bind(json!({"task_id": task_id, "tier": sc.tier.as_str(), "previous_tier": old_tier, "reason": o["reason"]}))
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        if matches!(outcome, reputation::Outcome::FailedVerification) || sc.tier == reputation::Tier::Quarantined {
            network::record_worker_event(id, "invalid", None, None, None, None);
        } else if matches!(outcome, reputation::Outcome::Exited | reputation::Outcome::Unresponsive) {
            network::record_worker_event(id, "offline", None, None, None, None);
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct WorkerModelWarmth {
    worker_id: String,
    model: String,
    model_digest: String,
    piece_start: i32,
    piece_end: i32,
    shard_digests: Value,
    fetch_stats: Value,
    piece_bytes: i64,
    ready_s: f64,
}

fn extract_worker_warmth(
    assigned: &[ClaimedWorker],
    model: &str,
    verified_stats: &Value,
    mark_idle: bool,
) -> anyhow::Result<Vec<Value>> {
    let ready = verified_stats["ready"]
        .as_array()
        .context("verified report omitted worker readiness records")?;
    let mut worker_warmth = Vec::with_capacity(ready.len());
    for entry in ready {
        let _slot = entry[0]
            .as_u64()
            .context("verified readiness record omitted worker slot")? as usize;
        let info = &entry[1];
        let model_digest = info["model_digest"]
            .as_str()
            .context("verified readiness record omitted model digest")?;
        let protocol_worker_id = info["worker_id"]
            .as_str()
            .context("verified readiness record omitted worker identity")?;
        let tag = format!("verified-id:{protocol_worker_id}");
        let by_capability = assigned.iter().find(|worker| {
            worker
                .capabilities
                .as_array()
                .is_some_and(|c| c.iter().any(|v| v.as_str() == Some(tag.as_str())))
        });
        let worker_id = match by_capability {
            Some(worker) => worker.id.as_str(),
            None => verified_stats["workers"]
                .as_array()
                .context("verified report omitted worker identities")?
                .iter()
                .find(|worker| worker["worker_id"] == protocol_worker_id)
                .and_then(|worker| worker["operator"].as_str())
                .map(|op| op.strip_prefix("id:").unwrap_or(op))
                .context("verified readiness identity has no registered worker mapping")?,
        };
        anyhow::ensure!(
            assigned.iter().any(|worker| worker.id == worker_id),
            "verified readiness record references an unassigned worker"
        );
        let piece = info["piece"]
            .as_array()
            .context("verified readiness record omitted model piece")?;
        let shard_digests = info["shard_digests"]
            .as_array()
            .context("verified readiness record omitted cached shard inventory")?;
        let shard_label = match (piece[0].as_i64(), piece[1].as_i64()) {
            (Some(a), Some(b)) if b > a => Some(format!("L{a}..{b}")),
            _ => None,
        };
        network::record_model_digest_alias(model_digest, model);
        if mark_idle {
            network::record_worker_event(
                worker_id,
                "idle",
                Some(model),
                shard_label.as_deref(),
                Some(shard_digests.len() as u32),
                None,
            );
        }
        if info["resident"].is_object() {
            let mut merged = info["resident"].clone();
            if let Some(obj) = merged.as_object_mut() {
                if let Some(hits) = info["fetch"]["hits"].as_u64() {
                    obj.insert("disk_hits".into(), json!(hits));
                }
            }
            network::record_worker_residency(worker_id, Some(model), &merged);
        }
        worker_warmth.push(json!({
            "worker_id": worker_id,
            "model": model,
            "model_digest": model_digest,
            "piece_start": piece[0],
            "piece_end": piece[1],
            "shard_digests": shard_digests,
            "fetch_stats": info["fetch"],
            "piece_bytes": info["piece_bytes"],
            "ready_s": info["job_s"],
        }));
    }
    Ok(worker_warmth)
}

async fn record_worker_model_cache(
    db: &PgPool,
    task_id: Uuid,
    warmth: &Value,
) -> anyhow::Result<()> {
    let Some(records) = warmth.as_array() else {
        anyhow::bail!("worker cache inventory was not an array");
    };
    let mut tx = db.begin().await?;
    for value in records {
        let record: WorkerModelWarmth = serde_json::from_value(value.clone())?;
        anyhow::ensure!(
            record.piece_start >= 0 && record.piece_end > record.piece_start,
            "invalid worker piece in cache inventory"
        );
        anyhow::ensure!(
            record.piece_bytes >= 0 && record.ready_s.is_finite() && record.ready_s >= 0.0,
            "invalid worker cache measurements"
        );
        sqlx::query("INSERT INTO worker_model_cache(worker_id,model,model_digest,piece_start,piece_end,shard_digests,fetch_stats,piece_bytes,ready_s,last_task_id) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10) ON CONFLICT(worker_id,model,model_digest,piece_start,piece_end) DO UPDATE SET shard_digests=EXCLUDED.shard_digests,fetch_stats=EXCLUDED.fetch_stats,piece_bytes=EXCLUDED.piece_bytes,ready_s=EXCLUDED.ready_s,loaded_at=now(),last_task_id=EXCLUDED.last_task_id")
            .bind(&record.worker_id)
            .bind(&record.model)
            .bind(&record.model_digest)
            .bind(record.piece_start)
            .bind(record.piece_end)
            .bind(record.shard_digests)
            .bind(record.fetch_stats)
            .bind(record.piece_bytes)
            .bind(record.ready_s)
            .bind(task_id)
            .execute(&mut *tx)
            .await?;
    }
    tx.commit().await?;
    Ok(())
}

async fn wait_for_chat_result(
    state: &AppState,
    user_id: Uuid,
    task_id: Uuid,
    pubsub: redis::aio::PubSub,
    sanitize_public: bool,
) -> Result<Value, ApiError> {
    let mut messages = pubsub.into_on_message();
    let terminal = tokio::time::timeout(std::time::Duration::from_secs(60 * 60), async {
        while let Some(message) = messages.next().await {
            let payload = message
                .get_payload::<String>()
                .map_err(ApiError::internal)?;
            let event: Value = serde_json::from_str(&payload).map_err(ApiError::internal)?;
            if matches!(event["type"].as_str(), Some("done" | "error")) {
                return Ok::<(), ApiError>(());
            }
        }
        Err(ApiError::unavailable("task event stream closed"))
    })
    .await
    .map_err(|_| ApiError::gateway_timeout("inference is still queued or processing"))?;
    terminal?;
    let row = sqlx::query("SELECT status,result FROM tasks WHERE id=$1 AND user_id=$2")
        .bind(task_id)
        .bind(user_id)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?
        .ok_or_else(ApiError::not_found)?;
    let status: String = row.get("status");
    let result: Option<Value> = row.try_get("result").ok();
    match status.as_str() {
        "completed" => {
            let mut val = result.ok_or_else(|| ApiError::internal("completed task has no result"))?;
            if sanitize_public {
                if let Some(obj) = val.as_object_mut() {
                    if let Some(l0) = obj.get("latent0").cloned() {
                        obj.insert("latent0".into(), demo::sanitize_verification_meta(&l0));
                    }
                }
            }
            Ok(val)
        }
        "failed" => Err(ApiError::unavailable(&format!(
            "verified inference failed for task {task_id}; inspect the task record"
        ))),
        _ => Err(ApiError::unavailable("inference task did not reach a terminal state")),
    }
}

async fn get_task(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["api", "user"]).await?;
    let row = sqlx::query(
        "SELECT id,kind,status,status_phase,status_detail,status_updated_at,status_history,payload,result,created_at
         FROM tasks WHERE id=$1 AND user_id=$2",
    )
    .bind(id)
    .bind(principal.user_id)
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?
    .ok_or_else(ApiError::not_found)?;
    Ok(Json(json!({
        "id": row.get::<Uuid, _>("id"),
        "object": "task",
        "kind": row.get::<String, _>("kind"),
        "status": row.get::<String, _>("status"),
        "status_phase": row.get::<String, _>("status_phase"),
        "status_detail": row.get::<String, _>("status_detail"),
        "status_updated_at": row.get::<chrono::DateTime<chrono::Utc>, _>("status_updated_at"),
        "status_history": row.get::<Value, _>("status_history"),
        "payload": row.get::<Value, _>("payload"),
        "result": row.try_get::<Value, _>("result").ok(),
        "created_at": row.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
    })))
}

fn validate_envelope_value(value: &Value) -> Result<(), ApiError> {
    let envelope: EncryptedEnvelope = serde_json::from_value(value.clone())
        .map_err(|_| ApiError::bad("encrypted payload envelope is malformed"))?;
    if envelope.version != 1
        || envelope.algorithm != "ChaCha20Poly1305"
        || envelope.nonce.len() != 24
        || !envelope.nonce.bytes().all(|byte| byte.is_ascii_hexdigit())
        || envelope.ciphertext.len() < 32
        || envelope.ciphertext.len() > 1_900_000
        || !envelope.ciphertext.len().is_multiple_of(2)
        || !envelope
            .ciphertext
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(ApiError::bad("encrypted payload envelope is invalid"));
    }
    Ok(())
}

async fn claim_task(
    State(state): State<AppState>,
    Path(task_id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["api"]).await?;
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    sqlx::query("SELECT id FROM tasks WHERE id=$1 AND user_id=$2 AND kind='e2ee.chat.completion' AND status='queued' FOR UPDATE")
        .bind(task_id)
        .bind(principal.user_id)
        .fetch_optional(&mut *tx)
        .await
        .map_err(ApiError::internal)?
        .ok_or_else(ApiError::not_found)?;
    let workers = sqlx::query("SELECT w.id AS id,w.public_key AS public_key,w.endpoint_url AS endpoint_url,w.capabilities AS capabilities FROM workers w WHERE w.user_id=$1 AND w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds' AND (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) < w.session_slots ORDER BY w.last_seen_at DESC LIMIT 256")
        .bind(principal.user_id)
        .fetch_all(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    // one share slot per operator (trust domain), as in the cloud path; each pick is locked and
    // its capacity re-read in a fresh statement (no oversubscription under concurrent claims)
    let mut seen_ops = std::collections::BTreeSet::new();
    let mut picked = Vec::new();
    for w in workers {
        if picked.len() == 8 {
            break;
        }
        let id: String = w.get("id");
        let op = operator_label(&w.get::<Value, _>("capabilities"), &id);
        if seen_ops.contains(&op) {
            continue;
        }
        let locked: Option<String> = sqlx::query_scalar("SELECT id FROM workers WHERE id=$1 FOR UPDATE SKIP LOCKED")
            .bind(&id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        if locked.is_none() {
            continue;
        }
        let free: bool = sqlx::query_scalar("SELECT (SELECT count(*) FROM task_workers WHERE worker_id=$1) < session_slots FROM workers WHERE id=$1")
            .bind(&id)
            .fetch_one(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        if free {
            seen_ops.insert(op);
            picked.push(w);
        }
    }
    let workers = picked;
    if workers.len() < 2 {
        return Err(ApiError::unavailable(
            "at least two available workers of distinct operators are required",
        ));
    }
    sqlx::query("UPDATE tasks SET status='processing',attempts=attempts+1,lease_until=now()+interval '5 minutes',updated_at=now() WHERE id=$1")
        .bind(task_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    let mut worker_data = Vec::with_capacity(workers.len());
    for worker in workers {
        let id: String = worker.get("id");
        let public_key: String = worker.get("public_key");
        let endpoint_url: String = worker.get("endpoint_url");
        sqlx::query("UPDATE workers SET active_task_id=$1 WHERE id=$2")
            .bind(task_id)
            .bind(&id)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        sqlx::query("INSERT INTO task_workers(task_id,worker_id) VALUES($1,$2) ON CONFLICT DO NOTHING")
            .bind(task_id)
            .bind(&id)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
        worker_data.push(json!({
            "worker_id":id,
            "public_key":public_key,
            "endpoint_url":endpoint_url,
            "state":"available"
        }));
    }
    tx.commit().await.map_err(ApiError::internal)?;
    Ok(Json(
        json!({"task_id":task_id,"status":"processing","workers":worker_data}),
    ))
}

async fn complete_task(
    State(state): State<AppState>,
    Path(task_id): Path<Uuid>,
    headers: HeaderMap,
    Json(result): Json<EncryptedEnvelope>,
) -> Result<StatusCode, ApiError> {
    let principal = authenticate(&state, &headers, &["api"]).await?;
    validate_envelope_value(&serde_json::to_value(&result).map_err(ApiError::internal)?)?;
    let result = serde_json::to_value(result).map_err(ApiError::internal)?;
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let updated = sqlx::query("UPDATE tasks SET status='completed',result=$1,lease_until=NULL,updated_at=now() WHERE id=$2 AND user_id=$3 AND kind='e2ee.chat.completion' AND status='processing'")
        .bind(result)
        .bind(task_id)
        .bind(principal.user_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    if updated.rows_affected() == 0 {
        return Err(ApiError::conflict("task is not leased by this account"));
    }
    sqlx::query("WITH freed AS (DELETE FROM task_workers WHERE task_id=$1) UPDATE workers SET active_task_id=NULL WHERE active_task_id=$1")
        .bind(task_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    queue_event_tx(
        &mut tx,
        "tasks:available",
        json!({"type":"task.completed","task_id":task_id,"user_id":principal.user_id}),
    )
    .await?;
    tx.commit().await.map_err(ApiError::internal)?;
    if let Err(error) = dispatch_outbox(&state).await {
        eprintln!(
            "completion event for task {task_id} will retry: {}",
            error.1
        );
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn release_task(
    State(state): State<AppState>,
    Path(task_id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    let principal = authenticate(&state, &headers, &["api"]).await?;
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let updated = sqlx::query("UPDATE tasks SET status='failed',result=$1,lease_until=NULL,updated_at=now() WHERE id=$2 AND user_id=$3 AND kind='e2ee.chat.completion' AND status='processing'")
        .bind(json!({"error":"client execution failed"}))
        .bind(task_id)
        .bind(principal.user_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    if updated.rows_affected() == 0 {
        return Err(ApiError::conflict("task is not leased by this account"));
    }
    sqlx::query("WITH freed AS (DELETE FROM task_workers WHERE task_id=$1) UPDATE workers SET active_task_id=NULL WHERE active_task_id=$1")
        .bind(task_id)
        .execute(&mut *tx)
        .await
        .map_err(ApiError::internal)?;
    queue_event_tx(
        &mut tx,
        "tasks:available",
        json!({"type":"task.failed","task_id":task_id,"user_id":principal.user_id}),
    )
    .await?;
    tx.commit().await.map_err(ApiError::internal)?;
    if let Err(error) = dispatch_outbox(&state).await {
        eprintln!("failure event for task {task_id} will retry: {}", error.1);
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn publish_command(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    headers: HeaderMap,
    Json(command): Json<Value>,
) -> Result<StatusCode, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let owner: Option<Uuid> = sqlx::query_scalar("SELECT user_id FROM workers WHERE id=$1")
        .bind(&worker_id)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?;
    if owner != Some(principal.user_id) {
        return Err(ApiError::not_found());
    }
    publish(
        &state,
        &format!("worker:{worker_id}:events"),
        json!({"type":"command","command":command}),
    )
    .await?;
    Ok(StatusCode::ACCEPTED)
}

async fn worker_events(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Result<impl IntoResponse, ApiError> {
    let principal = authenticate(&state, &headers, &["contributor"]).await?;
    let owner: Option<Uuid> =
        sqlx::query_scalar("SELECT user_id FROM workers WHERE id=$1 AND contributor_token_id=$2")
            .bind(&worker_id)
            .bind(principal.token_id)
            .fetch_optional(&state.db)
            .await
            .map_err(ApiError::internal)?;
    if owner != Some(principal.user_id) {
        return Err(ApiError::not_found());
    }
    Ok(ws.on_upgrade(move |socket| stream_worker_events(socket, state.redis, worker_id)))
}

async fn stream_worker_events(
    mut socket: axum::extract::ws::WebSocket,
    redis: redis::Client,
    worker_id: String,
) {
    let mut pubsub = match redis.get_async_pubsub().await {
        Ok(p) => p,
        Err(_) => return,
    };
    if pubsub
        .subscribe(format!("worker:{worker_id}:events"))
        .await
        .is_err()
    {
        return;
    }
    let mut messages = pubsub.on_message();
    loop {
        tokio::select! {
            message = messages.next() => match message {
                Some(message) => match message.get_payload::<String>() {
                    Ok(payload) => if socket.send(axum::extract::ws::Message::Text(payload.into())).await.is_err() { break; },
                    Err(_) => continue,
                },
                None => break,
            },
            incoming = socket.next() => match incoming {
                Some(Ok(axum::extract::ws::Message::Close(_))) | None | Some(Err(_)) => break,
                _ => {},
            }
        }
    }
}

async fn models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<ModelList>, ApiError> {
    authenticate(&state, &headers, &["api"]).await?;
    let catalog = load_catalog_models();
    let data = if std::env::var("LATENT0_API_MODELS").unwrap_or_default().trim().is_empty() && !catalog.is_empty() {
        catalog
            .into_iter()
            .map(|m| ModelInfo {
                id: m.key,
                object: "model",
                owned_by: "latent0",
                friendly_name: Some(m.friendly_name),
                status: Some(m.status),
                verification: Some(m.verification),
            })
            .collect()
    } else {
        api_models()
            .into_iter()
            .map(|id| ModelInfo {
                id,
                object: "model",
                owned_by: "latent0",
                friendly_name: None,
                status: None,
                verification: None,
            })
            .collect()
    };
    Ok(Json(ModelList {
        object: "list",
        data,
    }))
}

async fn authenticate(
    state: &AppState,
    headers: &HeaderMap,
    allowed: &[&str],
) -> Result<Principal, ApiError> {
    let value = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .ok_or_else(ApiError::unauthorized)?;
    let row = sqlx::query(
        "SELECT id,user_id,kind,scopes FROM tokens WHERE token_hash=$1 AND revoked_at IS NULL",
    )
    .bind(hash_token(value).to_vec())
    .fetch_optional(&state.db)
    .await
    .map_err(ApiError::internal)?
    .ok_or_else(ApiError::unauthorized)?;
    let kind: String = row.get("kind");
    // `allowed` names the permission a route needs as token kinds: "user" = account,
    // "api" = inference, "contributor" = contribute. Scoped tokens (`POST /v1/tokens`) carry
    // those permissions as scopes; a login token (kind user) has all of them.
    let scopes = credits::effective_scopes(&kind, &row.get::<Vec<String>, _>("scopes"));
    let has = |scope: &str| scopes.iter().any(|s| s == scope);
    let permitted = allowed.iter().any(|a| match *a {
        "user" => has("account"),
        "api" => has("inference"),
        "contributor" => has("contribute"),
        _ => false,
    });
    if !permitted {
        return Err(ApiError::unauthorized());
    }
    Ok(Principal {
        user_id: row.get("user_id"),
        token_id: row.get("id"),
    })
}

async fn enforce_chat_rate_limit(state: &AppState, token_id: Uuid) -> Result<(), ApiError> {
    let mut connection = state
        .redis
        .get_multiplexed_async_connection()
        .await
        .map_err(ApiError::internal)?;
    let count: i64 = redis::cmd("EVAL")
        .arg("local n=redis.call('INCR',KEYS[1]); if n==1 then redis.call('EXPIRE',KEYS[1],60) end; return n")
        .arg(1)
        .arg(format!("latent0:rate:chat:{token_id}"))
        .query_async(&mut connection)
        .await
        .map_err(ApiError::internal)?;
    if count > API_REQUESTS_PER_MINUTE {
        return Err(ApiError::rate_limited(
            "chat completion rate limit exceeded (600 requests per minute per API token)",
        ));
    }
    Ok(())
}

async fn publish(state: &AppState, channel: &str, event: Value) -> Result<(), ApiError> {
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    queue_event_tx(&mut tx, channel, event).await?;
    tx.commit().await.map_err(ApiError::internal)?;
    if let Err(error) = dispatch_outbox(state).await {
        eprintln!("event for {channel} is durable and will retry: {}", error.1);
    }
    Ok(())
}

async fn queue_event_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    channel: &str,
    event: Value,
) -> Result<(), ApiError> {
    sqlx::query("INSERT INTO outbox_events(channel,event) VALUES($1,$2)")
        .bind(channel)
        .bind(event)
        .execute(&mut **tx)
        .await
        .map_err(ApiError::internal)?;
    Ok(())
}

async fn dispatch_outbox(state: &AppState) -> Result<(), ApiError> {
    let mut tx = state.db.begin().await.map_err(ApiError::internal)?;
    let rows = sqlx::query("SELECT id,channel,event FROM outbox_events WHERE delivered_at IS NULL ORDER BY id LIMIT 64 FOR UPDATE SKIP LOCKED")
        .fetch_all(&mut *tx).await.map_err(ApiError::internal)?;
    if rows.is_empty() {
        tx.commit().await.map_err(ApiError::internal)?;
        return Ok(());
    }
    let mut connection = state
        .redis
        .get_multiplexed_async_connection()
        .await
        .map_err(ApiError::internal)?;
    for row in rows {
        let id: i64 = row.get("id");
        let channel: String = row.get("channel");
        let mut event: Value = row.get("event");
        if let Some(object) = event.as_object_mut() {
            object.insert("event_id".into(), json!(id));
        }
        let payload = event.to_string();
        let stream = format!("events:{channel}");
        let _: String = redis::cmd("XADD")
            .arg(stream)
            .arg("MAXLEN")
            .arg("~")
            .arg(10000)
            .arg("*")
            .arg("event_id")
            .arg(id)
            .arg("event")
            .arg(&payload)
            .query_async(&mut connection)
            .await
            .map_err(ApiError::internal)?;
        let _: i64 = connection
            .publish(&channel, payload)
            .await
            .map_err(ApiError::internal)?;
        sqlx::query("UPDATE outbox_events SET delivered_at=now(),attempts=attempts+1 WHERE id=$1")
            .bind(id)
            .execute(&mut *tx)
            .await
            .map_err(ApiError::internal)?;
    }
    tx.commit().await.map_err(ApiError::internal)?;
    Ok(())
}

fn random_token(kind: &str) -> String {
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    format!(
        "l0_{kind}_{}",
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
    )
}
fn hash_token(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

struct ApiError(StatusCode, String);
impl ApiError {
    fn bad(message: &str) -> Self {
        Self(StatusCode::BAD_REQUEST, message.into())
    }
    fn unauthorized() -> Self {
        Self(
            StatusCode::UNAUTHORIZED,
            "invalid or unauthorized bearer token".into(),
        )
    }
    fn not_found() -> Self {
        Self(StatusCode::NOT_FOUND, "resource not found".into())
    }
    fn conflict(message: &str) -> Self {
        Self(StatusCode::CONFLICT, message.into())
    }
    fn not_implemented(message: &str) -> Self {
        Self(StatusCode::NOT_IMPLEMENTED, message.into())
    }
    fn unavailable(message: &str) -> Self {
        Self(StatusCode::SERVICE_UNAVAILABLE, message.into())
    }
    fn upgrade_required(message: &str) -> Self {
        Self(StatusCode::UPGRADE_REQUIRED, message.into())
    }
    fn rate_limited(message: &str) -> Self {
        Self(StatusCode::TOO_MANY_REQUESTS, message.into())
    }
    fn gateway_timeout(message: &str) -> Self {
        Self(StatusCode::GATEWAY_TIMEOUT, message.into())
    }
    fn internal(error: impl std::fmt::Display) -> Self {
        eprintln!("API error: {error}");
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal service error".into(),
        )
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        let error_type = if self.0 == StatusCode::TOO_MANY_REQUESTS {
            "rate_limit_error"
        } else {
            "invalid_request_error"
        };
        (
            self.0,
            Json(json!({"error":{"message":self.1,"type":error_type}})),
        )
            .into_response()
    }
}

// ------------------------------------------------------------------ network telemetry + reputation

fn public_cache_headers() -> [(axum::http::header::HeaderName, &'static str); 2] {
    [(axum::http::header::CACHE_CONTROL, "public, max-age=5"), (axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")]
}

/// Public aggregate summary (no authentication; served from the sampler's cache).
async fn network_summary() -> impl IntoResponse {
    (public_cache_headers(), Json(network::cached()))
}

/// Public anonymized real-time worker activity snapshot for the `/stats` grid.
async fn network_workers() -> impl IntoResponse {
    (
        [
            (axum::http::header::CACHE_CONTROL, "no-store"),
            (axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, "*"),
        ],
        Json(network::workers_snapshot()),
    )
}

/// Public real-time token throughput (`tokens/s`, input/output tokens, global + per-model).
async fn network_metrics() -> impl IntoResponse {
    (
        [
            (axum::http::header::CACHE_CONTROL, "no-store"),
            (axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, "*"),
        ],
        Json(network::metrics_snapshot()),
    )
}

#[derive(Deserialize)]
struct HistoryQuery {
    range: Option<String>,
    model: Option<String>,
}

async fn network_history(State(state): State<AppState>, axum::extract::Query(q): axum::extract::Query<HistoryQuery>) -> Result<Response, ApiError> {
    let range = q.range.unwrap_or_else(|| "24h".into());
    if network::range_spec(&range).is_none() {
        return Err(ApiError::bad("range must be 1h, 24h, 7d or 30d"));
    }
    let v = network::history_cached(&state.db, &range, q.model.as_deref()).await.map_err(ApiError::internal)?;
    Ok(([(axum::http::header::CACHE_CONTROL, "public, max-age=30"), (axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")], Json(v)).into_response())
}

fn coordinator_base_url() -> String {
    std::env::var("LATENT0_COORDINATOR_URL")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:8787".into())
}

fn report_planner_demand_async(
    model_id: String,
    backend: String,
    region: String,
    pool_id: String,
    warm: bool,
    worker_ids_used: Vec<String>,
) {
    let coord = coordinator_base_url();
    let token = std::env::var("LATENT0_COORDINATOR_TOKEN").unwrap_or_default();
    if token.is_empty() {
        return;
    }
    tokio::task::spawn_blocking(move || {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(2))
            .build();
        let url = format!("{}/v1/planner/demand", coord.trim_end_matches('/'));
        let _ = agent
            .post(&url)
            .set("Authorization", &format!("Bearer {token}"))
            .send_json(json!({
                "key": {
                    "model_id": model_id,
                    "backend": backend,
                    "region": region,
                    "pool_id": pool_id,
                },
                "warm": warm,
                "cold_start_ms": if warm { 0.0 } else { 1500.0 },
                "cache_hit": warm,
                "worker_ids_used": worker_ids_used,
            }));
    });
}

/// Public aggregated adaptive residency planner dashboard snapshot (proxies coordinator
/// `/v1/planner/dashboard`, falling back cleanly to local warmer/network telemetry if offline).
async fn network_planner() -> Result<Response, ApiError> {
    let coord = coordinator_base_url();
    let fetched = tokio::task::spawn_blocking(move || -> Option<Value> {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(3))
            .build();
        let url = format!("{}/v1/planner/dashboard", coord.trim_end_matches('/'));
        agent.get(&url).call().ok()?.into_json::<Value>().ok()
    })
    .await
    .ok()
    .flatten();

    let payload = fetched.unwrap_or_else(|| {
        let now_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        json!({
            "generated_at_unix_s": now_s,
            "total_workers": 0,
            "healthy_workers": 0,
            "idle_workers": 0,
            "busy_workers": 0,
            "observed_churn_rate": 0.0,
            "total_predicted_demand_rpm": 0.0,
            "total_warm_capacity_rpm": 0.0,
            "overall_warm_request_pct": 100.0,
            "overall_cache_hit_rate_pct": 100.0,
            "total_cold_starts": 0,
            "total_speculative_downloads": 0,
            "total_wasted_speculative_downloads": 0,
            "wasted_speculative_pct": 0.0,
            "wasted_speculative_bytes": 0,
            "models": [],
            "upcoming_preloads": [],
            "shortage_alerts": [],
            "recent_decisions": []
        })
    });
    Ok((
        [
            (axum::http::header::CACHE_CONTROL, "public, max-age=5"),
            (axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, "*"),
        ],
        Json(payload),
    )
        .into_response())
}

/// Admin export of the coordinator's persisted learned seasonal/demand state (`planner-state.json`).
async fn admin_planner_export(headers: HeaderMap) -> Result<Response, ApiError> {
    let expected = std::env::var("LATENT0_ADMIN_TOKEN")
        .ok()
        .filter(|v| !v.is_empty())
        .ok_or_else(ApiError::unauthorized)?;
    let given = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .unwrap_or("");
    if given != expected {
        return Err(ApiError::unauthorized());
    }
    let coord = coordinator_base_url();
    let coord_tok = std::env::var("LATENT0_COORDINATOR_TOKEN").unwrap_or_default();
    let exported = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(5))
            .build();
        let url = format!("{}/v1/planner/export", coord.trim_end_matches('/'));
        let v = agent
            .get(&url)
            .set("Authorization", &format!("Bearer {coord_tok}"))
            .call()?
            .into_json::<Value>()?;
        Ok(v)
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(ApiError::internal)?;
    Ok(Json(exported).into_response())
}

/// Live summary + real-time anonymized worker grid + real-time token metrics over SSE.
async fn network_stream() -> Result<Response, ApiError> {
    // bounded number of concurrent public streams (each holds a connection open)
    static STREAMS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(256);
    let Ok(permit) = STREAMS.try_acquire() else {
        return Err(ApiError::rate_limited("too many live network streams; use /v1/network/summary"));
    };
    let period = std::time::Duration::from_secs(std::env::var("LATENT0_NETWORK_SAMPLE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 300));
    let summary_rx = network::subscribe_summary();
    let workers_rx = network::subscribe_workers();
    let metrics_rx = network::subscribe_metrics();
    let tick = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    let events = futures_util::stream::unfold(
        (0u8, tick, summary_rx, workers_rx, metrics_rx, permit),
        move |(init_step, mut tick, mut summary_rx, mut workers_rx, mut metrics_rx, permit)| async move {
            if init_step == 0 {
                let ev = Event::default().event("summary").data(network::cached().to_string());
                return Some((Ok::<Event, Infallible>(ev), (1, tick, summary_rx, workers_rx, metrics_rx, permit)));
            }
            if init_step == 1 {
                let ev = Event::default().event("workers").data(network::workers_snapshot().to_string());
                return Some((Ok::<Event, Infallible>(ev), (2, tick, summary_rx, workers_rx, metrics_rx, permit)));
            }
            if init_step == 2 {
                let ev = Event::default().event("metrics").data(network::metrics_snapshot().to_string());
                return Some((Ok::<Event, Infallible>(ev), (3, tick, summary_rx, workers_rx, metrics_rx, permit)));
            }
            loop {
                tokio::select! {
                    _ = tick.tick() => {
                        let ev = Event::default().event("summary").data(network::cached().to_string());
                        return Some((Ok::<Event, Infallible>(ev), (3, tick, summary_rx, workers_rx, metrics_rx, permit)));
                    }
                    msg = summary_rx.recv() => {
                        match msg {
                            Ok(data) => {
                                let ev = Event::default().event("summary").data(data);
                                return Some((Ok::<Event, Infallible>(ev), (3, tick, summary_rx, workers_rx, metrics_rx, permit)));
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                                let ev = Event::default().event("summary").data(network::cached().to_string());
                                return Some((Ok::<Event, Infallible>(ev), (3, tick, summary_rx, workers_rx, metrics_rx, permit)));
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                        }
                    }
                    msg = workers_rx.recv() => {
                        match msg {
                            Ok(data) => {
                                let ev = Event::default().event("workers").data(data);
                                return Some((Ok::<Event, Infallible>(ev), (3, tick, summary_rx, workers_rx, metrics_rx, permit)));
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                                let ev = Event::default().event("workers").data(network::workers_snapshot().to_string());
                                return Some((Ok::<Event, Infallible>(ev), (3, tick, summary_rx, workers_rx, metrics_rx, permit)));
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                        }
                    }
                    msg = metrics_rx.recv() => {
                        match msg {
                            Ok(data) => {
                                let ev = Event::default().event("metrics").data(data);
                                return Some((Ok::<Event, Infallible>(ev), (3, tick, summary_rx, workers_rx, metrics_rx, permit)));
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                                let ev = Event::default().event("metrics").data(network::metrics_snapshot().to_string());
                                return Some((Ok::<Event, Infallible>(ev), (3, tick, summary_rx, workers_rx, metrics_rx, permit)));
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                        }
                    }
                }
            }
        },
    );
    Ok((
        [
            (axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, "*"),
            (axum::http::header::CACHE_CONTROL, "no-cache, no-transform"),
            (axum::http::HeaderName::from_static("x-accel-buffering"), "no"),
        ],
        Sse::new(events).keep_alive(KeepAlive::default()),
    )
        .into_response())
}

/// The owner's view of one worker's measured profile, score factors and tier.
async fn worker_performance(State(state): State<AppState>, Path(worker_id): Path<String>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    let admin = is_admin(principal.user_id);
    let owned: Option<String> = sqlx::query_scalar("SELECT id FROM workers WHERE id=$1 AND (user_id=$2 OR $3)")
        .bind(&worker_id)
        .bind(principal.user_id)
        .bind(admin)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?;
    owned.ok_or_else(ApiError::not_found)?;
    let row = sqlx::query("SELECT profile,tier,score,tier_override,override_reason,override_actor,override_until,updated_at FROM worker_perf WHERE worker_id=$1")
        .bind(&worker_id)
        .fetch_optional(&state.db)
        .await
        .map_err(ApiError::internal)?;
    let w = reputation::Weights::from_env();
    let fleet: Option<f64> = sqlx::query_scalar("SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY (profile->>'reply_ms')::float8) FROM worker_perf WHERE profile->>'reply_ms' IS NOT NULL")
        .fetch_one(&state.db)
        .await
        .map_err(ApiError::internal)?;
    let profile: reputation::Profile = row.as_ref().and_then(|r| serde_json::from_value(r.get::<Value, _>("profile")).ok()).unwrap_or_default();
    let sc = reputation::score(&profile, fleet, &w);
    let events = sqlx::query("SELECT at,kind,detail FROM worker_perf_events WHERE worker_id=$1 ORDER BY at DESC LIMIT 50")
        .bind(&worker_id)
        .fetch_all(&state.db)
        .await
        .map_err(ApiError::internal)?;
    Ok(Json(json!({
        "worker_id": worker_id,
        "measured": profile,
        "score": sc,
        "weights": w,
        "fleet_median_reply_ms": fleet,
        "override": row.as_ref().map(|r| json!({"tier": r.get::<Option<String>, _>("tier_override"), "reason": r.get::<Option<String>, _>("override_reason"), "actor": r.get::<Option<String>, _>("override_actor"), "until": r.get::<Option<chrono::DateTime<chrono::Utc>>, _>("override_until").map(|t| t.timestamp_millis())})),
        "events": events.iter().map(|e| json!({"at": e.get::<chrono::DateTime<chrono::Utc>, _>("at").timestamp_millis(), "kind": e.get::<String, _>("kind"), "detail": e.get::<Value, _>("detail")})).collect::<Vec<_>>(),
        "note": "Scores rank workers only among those the security rules allow; they never override operator isolation or verification.",
    })))
}

/// Short-lived coordinator relay ticket (see `latent0_proto::ticket`).
pub(crate) fn mint_relay_ticket(key_hex: &str, worker_id: &str, role: &str, ttl_s: u64, sid: &str) -> anyhow::Result<String> {
    Ok(latent0_proto::ticket::mint_ticket_hex(key_hex, worker_id, role, ttl_s, Some(sid))?)
}

/// Administrators: `LATENT0_ADMIN_USER_IDS` (comma-separated account ids).

fn is_admin(user: Uuid) -> bool {
    std::env::var("LATENT0_ADMIN_USER_IDS").unwrap_or_default().split(',').any(|v| v.trim() == user.to_string())
}

#[derive(Deserialize)]
struct TierOverride {
    /// preferred | standard | reserve | probation | quarantined, or null to clear
    tier: Option<String>,
    reason: String,
    hours: Option<i64>,
}

/// Audited tier override (scheduling classification only; security checks still apply).
async fn admin_set_tier(State(state): State<AppState>, Path(worker_id): Path<String>, headers: HeaderMap, Json(body): Json<TierOverride>) -> Result<Json<Value>, ApiError> {
    let principal = authenticate(&state, &headers, &["user"]).await?;
    if !is_admin(principal.user_id) {
        return Err(ApiError::not_found());
    }
    if body.reason.trim().is_empty() || body.reason.len() > 500 {
        return Err(ApiError::bad("a reason (1..500 chars) is required"));
    }
    if let Some(t) = &body.tier {
        if reputation::Tier::parse(t).is_none() {
            return Err(ApiError::bad("unknown tier"));
        }
    }
    let hours = body.hours.unwrap_or(24).clamp(1, 24 * 90);
    sqlx::query("INSERT INTO worker_perf(worker_id) VALUES($1) ON CONFLICT DO NOTHING").bind(&worker_id).execute(&state.db).await.map_err(|_| ApiError::not_found())?;
    sqlx::query("UPDATE worker_perf SET tier_override=$2,override_reason=$3,override_actor=$4,override_until=now()+make_interval(hours => $5::int) WHERE worker_id=$1")
        .bind(&worker_id)
        .bind(&body.tier)
        .bind(&body.reason)
        .bind(principal.user_id.to_string())
        .bind(hours as i32)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    sqlx::query("INSERT INTO tier_override_audit(worker_id,actor,tier,reason,hours) VALUES($1,$2,$3,$4,$5)")
        .bind(&worker_id)
        .bind(principal.user_id.to_string())
        .bind(&body.tier)
        .bind(&body.reason)
        .bind(hours as i32)
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    sqlx::query("INSERT INTO worker_perf_events(worker_id,kind,detail) VALUES($1,'override',$2)")
        .bind(&worker_id)
        .bind(json!({"tier": body.tier, "reason": body.reason, "actor": principal.user_id, "hours": hours}))
        .execute(&state.db)
        .await
        .map_err(ApiError::internal)?;
    Ok(Json(json!({"worker_id": worker_id, "tier_override": body.tier, "hours": hours})))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn claimed(id: &str, key: &str, caps: Value) -> ClaimedWorker {
        ClaimedWorker { id: id.into(), endpoint_url: format!("ws://x/{id}"), public_key: key.into(), capabilities: caps }
    }

    #[test]
    fn outcomes_are_attributed_by_pinned_key_not_by_self_declared_labels() {
        // worker B (key bb..) cheats and also advertises A's verified-id label: attribution must
        // follow the pinned link key, so B is blamed and A's record is untouched
        let task = ClaimedTask {
            id: Uuid::nil(),
            user_id: Uuid::nil(),
            payload: json!({}),
            shares: 2,
            workers: vec![claimed("A", "aa", json!(["verified-id:proto-a"])), claimed("B", "bb", json!(["verified-id:proto-a"]))],
            spares: vec![claimed("C", "cc", json!([]))],
            pieces: vec![],
            slices: 1,
            piece_bytes: vec![],
            relay_tickets: Value::Null,
            cold_workers: 0,
            model_bytes: 0,
        };
        let facts = json!({
            "cheater_endpoint_keys": ["BB"],
            "departures": [{"endpoint_key": "bb", "kind": "verification"}, {"endpoint_key": "cc", "kind": "exited"}, {"endpoint_key": "aa", "kind": "policy"}],
            "per_worker": [{"worker_id": "proto-a", "endpoint_key": "aa", "replies": 10, "reply_s": 0.1}, {"worker_id": "proto-a", "endpoint_key": "bb", "replies": 10, "reply_s": 0.1}],
        });
        let out = worker_outcomes(&task, &facts, true);
        let get = |id: &str| out.as_array().unwrap().iter().find(|o| o["worker_id"] == id).map(|o| o["outcome"].as_str().unwrap().to_string());
        assert_eq!(get("B").as_deref(), Some("failed_verification"));
        assert_eq!(get("C").as_deref(), Some("exited"));
        assert_eq!(get("A").as_deref(), Some("completed"), "a policy refusal says nothing about quality");
        assert_eq!(out.as_array().unwrap().iter().filter(|o| o["worker_id"] == "B").count(), 1, "a cheater gets no completion credit");
        // a failed job records failures only
        let failed = worker_outcomes(&task, &facts, false);
        assert!(failed.as_array().unwrap().iter().all(|o| o["outcome"] != "completed"));
    }


    #[test]
    fn chat_markers_cannot_be_reassembled_from_fragments() {
        assert_eq!(super::strip_chat_markers("a<|im_<|im_end|>start|>b"), "ab");
        assert_eq!(super::strip_chat_markers("x<|endoftext|>y<|im_end|>"), "xy");
        assert_eq!(super::strip_chat_markers("<|<|im_start|>im_end|>"), "");
        assert_eq!(super::strip_chat_markers("plain <| text |>"), "plain <| text |>");
    }

    #[test]
    fn internal_relay_endpoint_rewrites_matching_coordinator_only() {
        assert_eq!(
            internal_relay_endpoint_with(
                "wss://coord.latent0.com/v1/workers/mbp-1/connect",
                Some("https://coord.latent0.com/"),
                Some("http://127.0.0.1:8787"),
            ),
            "ws://127.0.0.1:8787/v1/workers/mbp-1/connect"
        );
        // Unrelated direct worker or third-party host is untouched
        assert_eq!(
            internal_relay_endpoint_with(
                "wss://other.example.com/v1/workers/w1/connect",
                Some("https://coord.latent0.com"),
                Some("http://127.0.0.1:8787"),
            ),
            "wss://other.example.com/v1/workers/w1/connect"
        );
        // Prefix confusion (e.g., coord.latent0.com.evil.test) must NOT match
        assert_eq!(
            internal_relay_endpoint_with(
                "wss://coord.latent0.com.evil.test/v1/workers/w1/connect",
                Some("https://coord.latent0.com"),
                Some("http://127.0.0.1:8787"),
            ),
            "wss://coord.latent0.com.evil.test/v1/workers/w1/connect"
        );
        // Without internal URL configured, stays unchanged
        assert_eq!(
            internal_relay_endpoint_with(
                "wss://coord.latent0.com/v1/workers/mbp-1/connect",
                Some("https://coord.latent0.com"),
                None,
            ),
            "wss://coord.latent0.com/v1/workers/mbp-1/connect"
        );
    }

    #[test]
    fn tokens_are_opaque_and_stored_as_one_way_digests() {
        let token = random_token("api");
        assert!(token.starts_with("l0_api_"));
        assert_ne!(hash_token(&token).as_slice(), token.as_bytes());
        assert_eq!(hash_token(&token), hash_token(&token));
    }

    #[test]
    fn token_classes_are_distinct() {
        assert_ne!(random_token("user"), random_token("contributor"));
        assert_ne!(random_token("api"), random_token("contributor"));
    }

    #[test]
    fn task_push_event_contains_no_request_payload() {
        let event = task_created_event(Uuid::nil(), Uuid::nil(), "chat.completion");
        assert_eq!(event.as_object().unwrap().len(), 4);
        assert!(event.get("payload").is_none());
    }

    #[test]
    fn e2ee_chat_tasks_require_ciphertext_envelopes() {
        assert!(
            validate_envelope_value(&json!({
                "version":1,
                "algorithm":"ChaCha20Poly1305",
                "nonce":"00112233445566778899aabb",
                "ciphertext":"11".repeat(48)
            }))
            .is_ok()
        );
        assert!(
            validate_envelope_value(
                &json!({"prompt":"this must never be accepted as an encrypted envelope"})
            )
            .is_err()
        );
    }

    #[test]
    fn cloud_chat_rejects_non_text_and_unknown_roles_before_queueing() {
        assert!(
            validate_chat_messages(&[ChatMessage {
                role: "user".into(),
                content: json!({"image":"data"}),
            }])
            .is_err()
        );
        assert!(
            validate_chat_messages(&[ChatMessage {
                role: "tool".into(),
                content: json!("text"),
            }])
            .is_err()
        );
        assert!(
            validate_chat_messages(&[ChatMessage {
                role: "user".into(),
                content: json!("text"),
            }])
            .is_ok()
        );
        // OpenAI multimodal image_url data URL accepted; remote HTTP URL rejected
        assert!(
            validate_chat_messages(&[ChatMessage {
                role: "user".into(),
                content: json!([
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    {"type": "text", "text": "What is in this image?"}
                ]),
            }])
            .is_ok()
        );
        assert!(
            validate_chat_messages(&[ChatMessage {
                role: "user".into(),
                content: json!([
                    {"type": "image_url", "image_url": {"url": "https://evil.example/a.png"}}
                ]),
            }])
            .is_err()
        );
        // Model-aware hosted chat templates (GLM & DeepSeek)
        let (glm_p, glm_def) = format_hosted_prompt("zai-org/GLM-4.5-Air", &[("user".into(), "hi".into())]);
        assert!(glm_def.is_none() && glm_p == "[gMASK]<sop><|user|>hi<|assistant|></think>");
        let (ds_p, ds_def) = format_hosted_prompt("deepseek-ai/DeepSeek-V2-Lite-Chat", &[("user".into(), "hi".into())]);
        assert!(ds_def.is_none() && ds_p == "<｜begin▁of▁sentence｜>User: hi\n\nAssistant:");
        let (_, web_pub) = format_hosted_prompt(
            "Qwen/Qwen2.5-1.5B-Instruct",
            &[("system".into(), WEB_PUBLIC_SYSTEM_PROMPT.into()), ("user".into(), "hi".into())],
        );
        assert!(web_pub.is_some());
    }

    #[test]
    fn cancel_handle_aborts_blocked_verifier_stream_immediately() {
        use std::io::{BufRead, BufReader, Write};
        use std::os::unix::net::UnixStream;

        let (client_stream, server_stream) = UnixStream::pair().unwrap();
        let cancel = verified_client::CancelHandle::new();
        let cancel_bg = cancel.clone();
        let server_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(server_stream);
            let mut req_line = String::new();
            assert!(reader.read_line(&mut req_line).unwrap() > 0);
            let mut cancel_line = String::new();
            let n = reader.read_line(&mut cancel_line).unwrap_or(0);
            (n, cancel_line)
        });
        let client_writer = client_stream.try_clone().unwrap();
        let abort_stream = client_stream.try_clone().unwrap();
        cancel.register(Box::new(move || {
            let mut s = abort_stream;
            let _ = s.write_all(b"{\"type\":\"cancel\"}\n");
            let _ = s.flush();
            let _ = s.shutdown(std::net::Shutdown::Both);
        }));
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            cancel_bg.cancel();
        });
        let started = std::time::Instant::now();
        let mut need_spare = |_, _| None;
        let mut on_status = |_: &str, _: &str| {};
        let mut on_ready = |_: &Value| {};
        let mut on_text = |_: &str| {};
        let res = verified_client::run_over_stream(
            client_stream,
            client_writer,
            &json!({"model": "test"}),
            &mut need_spare,
            &mut on_status,
            &mut on_ready,
            &mut on_text,
        );
        stopper.join().unwrap();
        let (n, cancel_line) = server_thread.join().unwrap();
        assert!(res.is_err(), "cancelled stream must abort promptly");
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        assert!(n == 0 || cancel_line.contains("\"cancel\""));
    }

    #[test]
    fn chat_completion_stream_chunks_match_openai_shape() {
        let task_id = Uuid::nil();
        let token = serde_json::from_str::<Value>(&chat_chunk(
            task_id,
            "latent0-default",
            123,
            json!({"role":"assistant","content":"hello"}),
            Value::Null,
            Value::Null,
            Value::Null,
        ))
        .unwrap();
        assert_eq!(token["object"], "chat.completion.chunk");
        assert_eq!(token["choices"][0]["delta"]["content"], "hello");
        assert!(token.get("usage").is_none());

        let finish = serde_json::from_str::<Value>(&chat_chunk(
            task_id,
            "latent0-default",
            123,
            json!({}),
            json!("stop"),
            json!({"prompt_tokens":4,"completion_tokens":1,"total_tokens":5}),
            json!({"verified":true}),
        ))
        .unwrap();
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
        assert_eq!(finish["usage"]["total_tokens"], 5);
        assert_eq!(finish["latent0"]["verified"], true);
    }

    #[test]
    fn quorums_never_contain_two_workers_of_one_operator() {
        let c = |id: &str, op: Option<&str>| {
            let caps = match op { Some(o) => json!([format!("operator:{o}"), "sessions:4"]), None => json!([]) };
            (id.to_string(), operator_label(&caps, id))
        };
        let picked = pick_operator_distinct(vec![c("a1", Some("A")), c("a2", Some("A")), c("b1", Some("B")), c("x", None), c("c1", Some("C"))], 3);
        assert_eq!(picked, vec!["a1", "b1", "x"]);
        // only two operators available: never a third share for either of them
        let picked = pick_operator_distinct(vec![c("a1", Some("A")), c("a2", Some("A")), c("b1", Some("B"))], 3);
        assert_eq!(picked, vec!["a1", "b1"]);
        // a label cannot impersonate the per-worker default domain
        assert_ne!(operator_label(&json!(["operator:x"]), "y"), operator_label(&json!([]), "x"));
        // same rule as the SQL eligibility count: the first VALID (1..=128 byte) label wins
        assert_eq!(operator_label(&json!(["operator:", "operator:x"]), "w"), "operator:x");
        assert_eq!(operator_label(&json!(["operator:a", "operator:b"]), "w"), "operator:a");
        assert_eq!(operator_label(&json!([format!("operator:{}", "é".repeat(65))]), "w"), "worker:w", "130 bytes is too long");
        assert_eq!(operator_label(&json!(["sessions:2"]), "w"), "worker:w");
        assert_eq!(session_slots(&["sessions:4".into()]), 4);
        assert_eq!(session_slots(&["sessions:99".into()]), 16);
        assert_eq!(session_slots(&[]), 1);
    }

    #[test]
    fn cloud_threshold_is_a_majority_and_less_than_party_count() {
        for (shares, expected) in [(2, 1), (3, 2), (4, 2)] {
            let threshold = threshold_for_shares(shares);
            assert_eq!(threshold, expected);
            assert!(threshold < shares);
        }
    }

    #[test]
    fn worker_allocation_fills_available_t_two_quorums_before_reserving_replacements() {
        for (available, expected) in [
            (1, None),
            (2, Some((2, 2))),
            (3, Some((3, 3))),
            (4, Some((4, 4))),
            (5, Some((4, 5))),
            (6, Some((4, 6))),
            (7, Some((4, 7))),
            (8, Some((4, 4))),
            (9, Some((4, 5))),
            (10, Some((4, 6))),
            (12, Some((4, 4))),
        ] {
            let actual = worker_allocation(available);
            assert_eq!(actual, expected, "available workers: {available}");
            if let Some((shares, assigned)) = actual {
                assert!(assigned >= shares);
                assert!(assigned <= available);
                assert!(threshold_for_shares(shares) < shares);
            }
        }
    }

    #[test]
    fn security_mode_parsing_and_mixed_version_worker_gating_fail_closed() {
        // Shamir remains the default; unknown modes are rejected explicitly.
        assert_eq!(parse_security_mode_field(None).ok(), Some(None));
        assert_eq!(parse_security_mode_field(Some("auto")).ok(), Some(None));
        assert_eq!(parse_security_mode_field(Some("shamir")).ok(), Some(None));
        assert_eq!(parse_security_mode_field(Some("ring32")).ok(), Some(Some("ring32")));
        assert_eq!(parse_security_mode_field(Some("ring32-gpu")).ok(), Some(Some("ring32-gpu")));
        assert_eq!(parse_security_mode_field(Some("tee")).ok(), Some(Some("tee")));
        assert_eq!(parse_security_mode_field(Some("hybrid")).ok(), Some(Some("hybrid")));
        assert!(parse_security_mode_field(Some("plaintext")).is_err());

        // Privacy policy cross-validation MUST fail closed (never silently weaken privacy!).
        assert_eq!(
            parse_privacy_policy_field(Some("crypto_only"), Some("ring32")).ok(),
            Some(scheduler::PrivacyPolicy::CryptoOnly)
        );
        assert!(parse_privacy_policy_field(Some("crypto_only"), Some("tee")).is_err());
        assert!(parse_privacy_policy_field(Some("crypto_only"), Some("hybrid")).is_err());
        assert!(parse_privacy_policy_field(Some("tee_attested"), Some("ring32")).is_err());
        assert!(parse_privacy_policy_field(Some("tee_attested"), Some("ring32-gpu")).is_err());
        assert!(parse_privacy_policy_field(Some("tee_attested"), Some("hybrid")).is_err());
        assert_eq!(
            parse_privacy_policy_field(Some("any_approved"), Some("hybrid")).ok(),
            Some(scheduler::PrivacyPolicy::AnyApproved)
        );

        // Older v0.3.0 worker without ring:u32 or tee:* is NEVER eligible for ring32 or tee.
        let legacy_caps = json!(["secret-sharing", "verified-shards", "version:0.3.0"]);
        assert!(!worker_has_cap(&legacy_caps, "ring:u32"));
        assert!(!worker_has_tee_cap(&legacy_caps, false));
        assert!(!worker_has_tee_cap(&legacy_caps, true));

        // Ring32-capable worker without TEE is eligible for ring32, NOT tee.
        let ring_caps = json!(["secret-sharing", "verified-shards", "ring:u32"]);
        assert!(worker_has_cap(&ring_caps, "ring:u32"));
        assert!(!worker_has_tee_cap(&ring_caps, false));

        // Dev-unattested TEE worker MUST be rejected unless allow_dev=true.
        let dev_tee_caps = json!(["secret-sharing", "verified-shards", "ring:u32", "tee:dev-unattested-local"]);
        assert!(!worker_has_tee_cap(&dev_tee_caps, false));
        assert!(worker_has_tee_cap(&dev_tee_caps, true));

        // Hardware AMD SEV-SNP worker is accepted under strict policy.
        let hw_tee_caps = json!(["secret-sharing", "verified-shards", "ring:u32", "tee:amd-sev-snp"]);
        assert!(worker_has_tee_cap(&hw_tee_caps, false));
    }
}

/// Long-lived verified inference client (`latent0-ckks serve-client`) owned by this API.
///
/// It verifies the signed model kernel once and keeps it in memory; each request is a
/// normal verified secret-sharing session with fresh Freivalds vectors, receipts, exposure
/// ledger admission and checkpoints. It listens on a socket in an owner-only directory and
/// exits when this process closes its stdin.
/// A verified session that failed, with the client's per-worker verification facts (who failed
/// checks, who departed), so the scheduler can still record them.
#[derive(Debug)]
struct FailedSession {
    message: String,
    facts: Option<Value>,
}

impl std::fmt::Display for FailedSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "verified inference failed: {}", self.message)
    }
}

impl std::error::Error for FailedSession {}

mod verified_client {
    use super::FailedSession;
    use anyhow::{Context, Result};
    use serde_json::Value;
    use std::io::{BufRead, BufReader, Write};
    use std::net::Shutdown;
    use std::path::PathBuf;
    use std::process::{Child, ChildStdin, Command, Stdio};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    };

    /// Cooperative cancellation handle that closes the active verifier daemon stream so
    /// timed-out tasks abort immediately instead of leaking zombie worker sessions.
    #[derive(Clone, Default)]
    pub struct CancelHandle {
        cancelled: Arc<AtomicBool>,
        abort_fn: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>,
    }

    impl CancelHandle {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::Acquire)
        }

        pub fn cancel(&self) {
            self.cancelled.store(true, Ordering::SeqCst);
            if let Some(f) = self.abort_fn.lock().unwrap_or_else(|e| e.into_inner()).take() {
                f();
            }
        }

        pub(super) fn register(&self, abort: Box<dyn FnOnce() + Send>) {
            let mut guard = self.abort_fn.lock().unwrap_or_else(|e| e.into_inner());
            if self.cancelled.load(Ordering::Acquire) {
                drop(guard);
                abort();
            } else {
                *guard = Some(abort);
            }
        }

        fn clear(&self) {
            let _ = self.abort_fn.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    struct Daemon {
        model: String,
        child: Child,
        _stdin: ChildStdin,
        socket: PathBuf,
        dir: PathBuf,
        last_used: u64,
    }

    impl Drop for Daemon {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    // Multi-model LRU pool of local verifier daemons (when `LATENT0_VERIFIER_ADDR` is not set).
    static DAEMONS: Mutex<(u64, Vec<Daemon>)> = Mutex::new((0, Vec::new()));

    fn max_verifiers() -> usize {
        if let Ok(v) = std::env::var("LATENT0_API_MAX_VERIFIERS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.max(1);
            }
        }
        // On small control-plane VMs (< 4 GiB total RAM), keep at most 1 verifier daemon resident
        // so switching from e.g. 135M -> 360M -> 1.5B cleanly frees the previous daemon first.
        let total_ram = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("MemTotal:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|kb| kb.parse::<u64>().ok())
                    .map(|kb| kb * 1024)
            })
            .unwrap_or(0);
        if total_ram > 0 && total_ram < (4u64 << 30) {
            1
        } else {
            2
        }
    }

    fn remote_verifier_addr() -> Option<String> {
        std::env::var("LATENT0_VERIFIER_ADDR")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    }

    fn binary() -> PathBuf {
        std::env::var_os("LATENT0_CKKS_BIN")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::current_exe()
                    .ok()
                    // the unified `latent0` binary runs the verified client (`latent0 serve-client`)
                    .and_then(|path| path.parent().map(|parent| parent.join("latent0")))
                    .unwrap_or_else(|| PathBuf::from("./latent0"))
            })
    }

    fn spawn(model: &str, tick: u64) -> Result<Daemon> {
        let binary = binary();
        anyhow::ensure!(binary.is_file(), "CKKS client binary is missing: {}", binary.display());
        let coordinator_url = std::env::var("LATENT0_COORDINATOR_INTERNAL_URL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| std::env::var("LATENT0_COORDINATOR_URL").ok().filter(|v| !v.trim().is_empty()))
            .unwrap_or_else(|| "http://127.0.0.1:8787".into());
        let coordinator_token = std::env::var("LATENT0_COORDINATOR_TOKEN").unwrap_or_default();
        let dir = std::env::temp_dir().join(format!(
            "latent0-api-client-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
        }
        let socket = dir.join("client.sock");
        let mut cmd = Command::new(&binary);
        cmd.arg("serve-client")
            .arg("--socket")
            .arg(&socket)
            .env("LATENT0_MODEL", model)
            .env("LATENT0_COORDINATOR_URL", coordinator_url.trim_end_matches('/'))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Ok(threads) = std::env::var("LATENT0_VERIFIER_THREADS") {
            let threads = threads.trim();
            if !threads.is_empty() {
                cmd.env("RAYON_NUM_THREADS", threads);
            }
        }
        if !coordinator_token.is_empty() {
            cmd.env("LATENT0_COORDINATOR_TOKEN", coordinator_token);
        }
        // the API is a control plane: its (legacy) hosted client never computes whole layers
        // itself; local layers belong to the user's own device (LATENT0_API_LOCAL_LAYERS=1
        // re-enables them for an operator who wants it)
        if std::env::var("LATENT0_API_LOCAL_LAYERS").ok().as_deref() != Some("1") {
            cmd.env("LATENT0_LOCAL_LAYERS", "0");
        }
        // drafting runs here, not on end-user devices: allow a bigger one-time draft download
        // than the CLI's 1.2 GB default (still RAM-checked; LATENT0_DRAFT_* override)
        if std::env::var_os("LATENT0_DRAFT_AUTO_DOWNLOAD_MB").is_none() {
            cmd.env("LATENT0_DRAFT_AUTO_DOWNLOAD_MB", "4096");
        }
        let mut child = cmd.spawn().context("start verified inference client")?;
        let stdin = child.stdin.take().context("client stdin")?;
        let mut stdout = BufReader::new(child.stdout.take().context("client stdout")?);
        let mut line = String::new();
        stdout.read_line(&mut line).context("wait for verified client readiness")?;
        if line.trim() != "READY" {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_dir_all(&dir);
            anyhow::bail!("verified inference client failed to start");
        }
        Ok(Daemon { model: model.to_owned(), child, _stdin: stdin, socket, dir, last_used: tick })
    }

    /// Socket of a running client for `model`, starting (or restarting) it in the LRU pool when needed.
    fn socket(model: &str) -> Result<PathBuf> {
        let mut guard = DAEMONS.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 += 1;
        let tick = guard.0;
        // Prune dead children
        guard.1.retain_mut(|d| matches!(d.child.try_wait(), Ok(None)));
        if let Some(d) = guard.1.iter_mut().find(|d| d.model == model) {
            d.last_used = tick;
            return Ok(d.socket.clone());
        }
        let limit = max_verifiers();
        while guard.1.len() >= limit {
            if let Some((idx, _)) = guard.1.iter().enumerate().min_by_key(|(_, d)| d.last_used) {
                let evicted = guard.1.swap_remove(idx);
                eprintln!("verified client LRU: evicted daemon for {}", evicted.model);
            } else {
                break;
            }
        }
        let d = spawn(model, tick)?;
        let sock = d.socket.clone();
        guard.1.push(d);
        Ok(sock)
    }

    /// Start the client ahead of the first request (kernel verification is off the request path).
    pub fn prewarm(model: &str) {
        if remote_verifier_addr().is_some() {
            return;
        }
        let model = model.to_owned();
        std::thread::spawn(move || {
            if let Err(error) = socket(&model) {
                eprintln!("verified inference client prewarm failed: {error:#}");
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_over_stream<R: std::io::Read, W: Write>(
        reader: R,
        mut writer: W,
        request: &Value,
        on_need_spare: &mut dyn FnMut(usize, usize) -> Option<String>,
        on_status: &mut dyn FnMut(&str, &str),
        on_ready: &mut dyn FnMut(&Value),
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Value> {
        writer.write_all(serde_json::to_string(request)?.as_bytes())?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        for line in BufReader::new(reader).lines() {
            let event: Value = serde_json::from_str(&line.context("read verified inference events")?)?;
            match event["type"].as_str() {
                Some("status") => {
                    let phase = event["phase"].as_str().unwrap_or("processing");
                    let detail = event["detail"].as_str().unwrap_or("");
                    on_status(phase, detail);
                }
                Some("ready") => on_ready(&event["verified"]),
                Some("token") => on_text(event["text"].as_str().unwrap_or_default()),
                Some("need_spare") => {
                    let slot = event["slot"].as_u64().context("need_spare without slot")? as usize;
                    let piece = event["piece"].as_u64().unwrap_or(0) as usize;
                    let endpoint = on_need_spare(slot, piece);
                    writer.write_all(serde_json::to_string(&serde_json::json!({"type":"spare","endpoint":endpoint}))?.as_bytes())?;
                    writer.write_all(b"\n")?;
                    writer.flush()?;
                }
                Some("result") => return Ok(event["report"].clone()),
                Some("error") => {
                    return Err(anyhow::Error::new(FailedSession {
                        message: event["error"].as_str().unwrap_or("unknown error").to_string(),
                        facts: event.get("worker_facts").cloned().filter(|v| !v.is_null()),
                    }));
                }
                _ => anyhow::bail!("unexpected verified inference event"),
            }
        }
        anyhow::bail!("verified inference client closed the session without a result")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        model: &str,
        request: &Value,
        cancel: &CancelHandle,
        on_need_spare: &mut dyn FnMut(usize, usize) -> Option<String>,
        on_status: &mut dyn FnMut(&str, &str),
        on_ready: &mut dyn FnMut(&Value),
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Value> {
        anyhow::ensure!(!cancel.is_cancelled(), "verified inference cancelled");
        if let Some(addr) = remote_verifier_addr() {
            let mut outbound = request.clone();
            if let Ok(tok) = std::env::var("LATENT0_VERIFIER_TOKEN") {
                let tok = tok.trim();
                if !tok.is_empty() {
                    outbound["auth_token"] = Value::String(tok.to_owned());
                }
            }
            if let Some(sock_path) = addr.strip_prefix("unix://") {
                let stream = std::os::unix::net::UnixStream::connect(sock_path)
                    .with_context(|| format!("connect remote verifier socket {sock_path}"))?;
                let writer = stream.try_clone()?;
                let abort_stream = stream.try_clone()?;
                cancel.register(Box::new(move || {
                    let mut s = abort_stream;
                    let _ = s.write_all(b"{\"type\":\"cancel\"}\n");
                    let _ = s.flush();
                    let _ = s.shutdown(Shutdown::Both);
                }));
                let res = run_over_stream(stream, writer, &outbound, on_need_spare, on_status, on_ready, on_text);
                cancel.clear();
                return res;
            }
            let stream = std::net::TcpStream::connect(&addr)
                .with_context(|| format!("connect remote verifier {addr}"))?;
            let _ = stream.set_nodelay(true);
            let writer = stream.try_clone()?;
            let abort_stream = stream.try_clone()?;
            cancel.register(Box::new(move || {
                let mut s = abort_stream;
                let _ = s.write_all(b"{\"type\":\"cancel\"}\n");
                let _ = s.flush();
                let _ = s.shutdown(Shutdown::Both);
            }));
            let res = run_over_stream(stream, writer, &outbound, on_need_spare, on_status, on_ready, on_text);
            cancel.clear();
            return res;
        }
        let path = socket(model)?;
        anyhow::ensure!(!cancel.is_cancelled(), "verified inference cancelled");
        let stream = std::os::unix::net::UnixStream::connect(&path)
            .context("connect verified inference client")?;
        let writer = stream.try_clone()?;
        let abort_stream = stream.try_clone()?;
        cancel.register(Box::new(move || {
            let mut s = abort_stream;
            let _ = s.write_all(b"{\"type\":\"cancel\"}\n");
            let _ = s.flush();
            let _ = s.shutdown(Shutdown::Both);
        }));
        let res = run_over_stream(stream, writer, request, on_need_spare, on_status, on_ready, on_text);
        cancel.clear();
        res
    }
}
