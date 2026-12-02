//! Unified standalone server runtime for `latent0` and `latent0 serve`.
//!
//! Combines inside one executable (while retaining independent `--role` deployment):
//! - Embedded shared web frontend (`services/web/build`, with SPA fallback)
//! - Trusted backend deployment context (`/v1/context` -> `local` | `desktop`)
//! - Local API gateway (OpenAI `/v1/chat/completions`, `/v1/models`)
//! - Pools, cross-pool grants, 19-point policy-aware scheduler & dry-run
//! - Tokenless cryptographic worker enrollment (`/v1/workers/enroll`)
//! - Pool-scoped idempotent credit ledger
//! - Shared model catalog, durable registration jobs, enable/disable/remove
//! - Streaming Range-capable registry artifact server (`/v1/registry/{*path}`)
//! - Embedded WebSocket coordinator relay (`/v1/workers/{id}/session`)
//! - Authorization-scoped statistics (anonymous public blocks + permission-filtered pool cards)
//! - Eligible local worker (strictly local by default; NEVER auto-joins public network or auto-downloads models)

use anyhow::{Context, Result, ensure};
use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use latent0_platform::enrollment::{ContributionPolicy, WorkerEnrollmentRequest, WorkerResourceLedger};
use latent0_platform::models::{
    ModelJobState, build_catalog, ensure_removable, parse_byte_range, resolve_registry_dir,
    safe_registry_artifact_path,
};
use latent0_platform::pools::{
    GrantQuotas, Permission, PermissionGrant, PermissionTarget, PoolKind, WorkerDisclosurePolicy,
    WorkerPoolAuthorization, evaluate_pool_access,
};
use latent0_platform::routing::{
    ComputeRoutingPolicy, PlacementRequest, SchedulerWorkerCandidate, evaluate_placement,
};
use latent0_platform::stats::{
    CoarseWorkerState, PoolDashboardSummary, PoolWorkerQuery, ScopeActivityCounters,
    project_pool_stats, project_public_stats,
};
use latent0_platform::store::{EnrolledWorkerRecord, PlatformStore, generate_token, sha256_hex};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::sync::{Mutex, mpsc};
use uuid::Uuid;

mod embedded_web {
    include!(concat!(env!("OUT_DIR"), "/embedded_web.rs"));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServeRole {
    All,
    Coordinator,
    Api,
    Registry,
}

impl ServeRole {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" | "standalone" => Ok(Self::All),
            "coordinator" => Ok(Self::Coordinator),
            "api" => Ok(Self::Api),
            "registry" => Ok(Self::Registry),
            other => anyhow::bail!("unknown --role {other:?}: expected all, coordinator, api, or registry"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ServeOptions {
    pub bind: SocketAddr,
    pub role: ServeRole,
    pub registry_dir: PathBuf,
    pub state_path: PathBuf,
    pub start_local_worker: bool,
    pub desktop_mode: bool,
    pub headless: bool,
    pub allow_non_loopback: bool,
}

type WaitingRelays = BTreeMap<String, Vec<mpsc::Sender<WebSocket>>>;

#[derive(Clone)]
pub struct LocalServerState {
    pub store: Arc<RwLock<PlatformStore>>,
    pub role: ServeRole,
    pub bind: SocketAddr,
    pub desktop_mode: bool,
    pub is_loopback: bool,
    pub admin_token_sha256: String,
    pub registry_dir: PathBuf,
    pub local_worker_id: String,
    pub local_worker_running: Arc<std::sync::atomic::AtomicBool>,
    pub waiting_relays: Arc<Mutex<WaitingRelays>>,
    pub pkshard_runtime: Arc<crate::pkshard_api::PkShardApiRuntime>,
}

/// Load or generate a persistent 0600 local admin key (never logged or printed).
fn load_or_create_admin_key(state_dir: &std::path::Path) -> Result<String> {
    if let Ok(env_key) = std::env::var("LATENT0_ADMIN_TOKEN") {
        if env_key.trim().len() >= 16 {
            return Ok(env_key.trim().to_owned());
        }
    }
    let key_path = state_dir.join("admin.key");
    if let Ok(existing) = std::fs::read_to_string(&key_path) {
        if existing.trim().len() >= 16 {
            return Ok(existing.trim().to_owned());
        }
    }
    std::fs::create_dir_all(state_dir)?;
    let key = generate_token("admin");
    std::fs::write(&key_path, &key)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(key)
}

/// Register or update the eligible local worker in the personal pool (NEVER auto-joins public!).
fn register_local_worker_in_store(store: &mut PlatformStore, running: bool) -> Result<String> {
    let (owner_id, personal_pool_id) = store.default_owner();
    let host = std::env::var("HOSTNAME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .unwrap_or_else(|| "local-machine".into());
    let worker_id = format!("local-{}", owner_id.simple().to_string()[..8].to_owned());
    let cores = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(2);
    let total_ram = latent0_verify::meminfo("MemTotal:").max(4 << 30);
    let budget_ram = (total_ram / 2).max(2 << 30);
    let now = Utc::now();

    let existing_policy = store
        .state
        .workers
        .get(&worker_id)
        .map(|w| w.contribution_policy.clone())
        .unwrap_or_else(ContributionPolicy::default);

    let record = EnrolledWorkerRecord {
        worker_id: worker_id.clone(),
        display_name: format!("{host} (Local)"),
        owner_user_id: owner_id,
        home_pool_id: personal_pool_id,
        public_key: sha256_hex(&format!("local-key:{worker_id}")),
        credential_sha256: sha256_hex(&format!("local-cred:{worker_id}")),
        endpoint_url: format!("ws://127.0.0.1/v1/workers/{worker_id}/session"),
        operator_domain: format!("local:{owner_id}"),
        region: Some("local".into()),
        max_threads: cores,
        max_memory_bytes: budget_ram,
        max_disk_bytes: 20 << 30,
        gpu_name: None,
        gpu_memory_bytes: 0,
        contribution_policy: existing_policy,
        pool_authorizations: vec![WorkerPoolAuthorization {
            worker_id: worker_id.clone(),
            worker_owner_user_id: owner_id,
            target_pool_id: personal_pool_id,
            enabled: true,
            disclosure: WorkerDisclosurePolicy::full(),
        }],
        online: running,
        state: if running { CoarseWorkerState::Available } else { CoarseWorkerState::Other },
        models_ready: store.state.enabled_models.iter().cloned().collect(),
        active_jobs: 0,
        completed_jobs: store.state.workers.get(&worker_id).map_or(0, |w| w.completed_jobs),
        credits_earned: store.state.workers.get(&worker_id).map_or(0, |w| w.credits_earned),
        last_heartbeat_at: now,
        created_at: store.state.workers.get(&worker_id).map_or(now, |w| w.created_at),
    };
    store.state.workers.insert(worker_id.clone(), record);
    store
        .state
        .worker_ledgers
        .entry(worker_id.clone())
        .or_insert_with(|| WorkerResourceLedger::new(&worker_id, 2, budget_ram));
    store.save()?;
    Ok(worker_id)
}

/// Build the unified Axum router (exposed publicly for both `latent0 serve` and integration tests).
pub fn build_router(state: LocalServerState) -> Router {
    let api_routes = Router::new()
        .route("/health", get(health))
        .route("/v1/context", get(get_context))
        .route("/v1/me", get(get_me))
        .route("/v1/status", get(get_status))
        // OpenAI-compatible API
        .route("/v1/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        // Phase 4 Sessions, Control-Plane ExecutionPaths & Operational Dashboard
        .route("/v1/sessions", get(list_sessions).post(create_session))
        .route("/v1/sessions/{id}", get(get_session_status))
        .route("/v1/sessions/{id}/cancel", post(cancel_session_endpoint))
        .route("/v1/dashboard/execution-paths", get(dashboard_execution_paths))
        .route("/v1/p2p/workers", get(list_p2p_workers))
        .route("/v1/p2p/workers/register", post(register_p2p_worker))
        .route("/v1/paths/plan", post(plan_execution_path))
        .route("/v1/paths/renew", post(renew_execution_path))
        .route("/v1/paths/failover", post(failover_execution_path))
        .route("/v1/paths/{id}/cancel", post(cancel_execution_path))
        .route("/v1/paths/receipts", post(record_execution_receipt))
        .route("/v1/paths/stats", get(execution_path_stats))
        // Pools, cross-pool grants, routing, dry-run, credits
        .route("/v1/pools", get(list_pools).post(create_pool))
        .route("/v1/pools/{slug}", get(get_pool))
        .route(
            "/v1/pools/{slug}/contribution-key/rotate",
            post(rotate_pool_contribution_key),
        )
        .route(
            "/v1/pools/{slug}/api-keys",
            get(list_pool_api_keys).post(create_pool_api_key),
        )
        .route(
            "/v1/pools/{slug}/api-keys/{token_id}",
            delete(revoke_pool_api_key),
        )
        .route("/v1/pools/{slug}/summary", get(pool_summary))
        .route("/v1/pools/{slug}/stats", get(pool_stats))
        .route("/v1/pools/{slug}/routing", put(update_pool_routing))
        .route("/v1/pools/{slug}/routing/dry-run", post(dry_run_routing))
        .route("/v1/pools/{slug}/grants", post(create_pool_grant))
        .route("/v1/pools/{slug}/grants/{grant_id}", delete(revoke_pool_grant))
        .route(
            "/v1/pools/{slug}/members",
            get(list_pool_members).post(add_pool_member),
        )
        .route(
            "/v1/pools/{slug}/members/{user_id}",
            axum::routing::patch(update_pool_member).delete(remove_pool_member),
        )
        .route(
            "/v1/pools/{slug}/contribution-tokens",
            get(list_pool_contribution_tokens).post(create_pool_contribution_token),
        )
        .route(
            "/v1/pools/{slug}/contribution-tokens/{token_id}",
            delete(revoke_pool_contribution_token),
        )
        .route("/v1/pools/{slug}/credits", get(pool_credits))
        // Shared Model Catalog & Management
        .route("/v1/catalog/models", get(catalog_models))
        .route("/v1/models/manage/enable", post(enable_model))
        .route("/v1/models/manage/disable", post(disable_model))
        .route("/v1/models/manage/remove", post(remove_model))
        .route("/v1/models/manage/jobs", get(list_model_jobs))
        // Registry Artifact Serving (streaming + HTTP Range)
        .route("/v1/registry/{*path}", get(serve_registry_artifact))
        // Stats (Public anonymous blocks + network compatibility routes)
        .route("/v1/stats/public", get(public_stats))
        .route("/v1/network/summary", get(public_stats))
        .route("/v1/network/workers", get(public_stats))
        // Workers & Tokenless Enrollment & Embedded Coordinator Relay
        .route("/v1/workers", get(list_workers))
        .route("/v1/workers/enroll", post(enroll_worker))
        .route("/v1/workers/register", post(coordinator_register_worker))
        .route("/v1/workers/{id}/heartbeat", post(coordinator_heartbeat))
        .route("/v1/workers/{id}/session", get(coordinator_relay_session))
        // Tokens & Credits
        .route("/v1/api-tokens", get(list_tokens).post(create_token))
        .route("/v1/api-tokens/{id}", delete(revoke_token))
        .route("/v1/tokens", get(list_tokens).post(create_token))
        .route("/v1/tokens/{id}", delete(revoke_token))
        .route("/v1/credits", get(default_credits))
        // Local/Desktop runtime controls
        .route("/v1/local/runtime", get(get_local_runtime).post(update_local_runtime))
        .route("/v1/local/contribution", put(update_local_contribution));

    let mut app = Router::new()
        .merge(api_routes.clone())
        .nest("/api", api_routes);

    if matches!(state.role, ServeRole::All) {
        app = app
            .route("/", get(serve_spa_index))
            .fallback(get(serve_embedded_frontend));
    }

    app.with_state(state)
}

pub fn create_state(opts: &ServeOptions) -> Result<LocalServerState> {
    ensure!(
        opts.bind.ip().is_loopback() || opts.allow_non_loopback,
        "refusing non-loopback bind {} without --allow-non-loopback",
        opts.bind
    );
    let state_dir = opts
        .state_path
        .parent()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let admin_key = load_or_create_admin_key(&state_dir)?;
    let mut store = PlatformStore::open(opts.state_path.clone(), Some(&opts.registry_dir))?;
    let start_worker = opts.start_local_worker && matches!(opts.role, ServeRole::All | ServeRole::Api);
    let local_worker_id = register_local_worker_in_store(&mut store, start_worker)?;

    Ok(LocalServerState {
        store: Arc::new(RwLock::new(store)),
        role: opts.role,
        bind: opts.bind,
        desktop_mode: opts.desktop_mode,
        is_loopback: opts.bind.ip().is_loopback(),
        admin_token_sha256: sha256_hex(&admin_key),
        registry_dir: opts.registry_dir.clone(),
        local_worker_id,
        local_worker_running: Arc::new(std::sync::atomic::AtomicBool::new(start_worker)),
        waiting_relays: Arc::new(Mutex::new(BTreeMap::new())),
        pkshard_runtime: Arc::new(crate::pkshard_api::PkShardApiRuntime::new(
            opts.registry_dir.clone(),
        )),
    })
}

pub fn run_serve(opts: ServeOptions) -> Result<()> {
    let state = create_state(&opts)?;
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(opts.bind)
            .await
            .with_context(|| format!("bind {}", opts.bind))?;
        let actual_addr = listener.local_addr()?;
        let (pool_slug, worker_count, network_label) = {
            let s = state.store.read().unwrap_or_else(|e| e.into_inner());
            let (_, pid) = s.default_owner();
            let slug = s.state.pools.get(&pid).map(|p| p.slug.clone()).unwrap_or_else(|| "personal".into());
            let online = s.state.workers.values().filter(|w| w.online).count();
            let pub_on = s.state.workers.values().any(|w| w.contribution_policy.public_enabled);
            (slug, online, if pub_on { "Local + Public (opt-in)" } else { "Local" })
        };

        if !opts.headless {
            println!("Latent0 is running\n");
            if matches!(opts.role, ServeRole::All) {
                println!("Dashboard: http://{actual_addr}");
            }
            println!("API:       http://{actual_addr}/v1");
            println!("Pool:      {pool_slug}");
            println!("Workers:   {worker_count}");
            println!("Network:   {network_label}");
        }

        let app = build_router(state.clone());
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await?;
        Ok::<(), anyhow::Error>(())
    })
}

async fn shutdown_signal() {
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = terminate => {}
    }
}

// ---------------------------------------------------------------------------
// Local Admin & Inference Auth Helpers (Section 3)
// ---------------------------------------------------------------------------

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

fn is_same_loopback_origin(headers: &HeaderMap) -> bool {
    let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) else {
        return true; // non-browser clients send no Origin
    };
    origin.starts_with("http://127.0.0.1")
        || origin.starts_with("http://localhost")
        || origin.starts_with("http://[::1]")
}

/// Authenticate administrative endpoints:
/// - Off-loopback: strictly requires `Authorization: Bearer <admin-token>` (never exposes unauthenticated admin APIs!).
/// - Loopback: rejects cross-site Origin headers; accepts same-origin local dashboard OR valid bearer token.
fn check_admin_access(state: &LocalServerState, headers: &HeaderMap) -> Result<Uuid, (StatusCode, Json<Value>)> {
    if let Some(tok) = bearer_token(headers) {
        if sha256_hex(tok) == state.admin_token_sha256 {
            let s = state.store.read().unwrap_or_else(|e| e.into_inner());
            return Ok(s.default_owner().0);
        }
        let s = state.store.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = s.authenticate_token(tok) {
            if t.scopes.contains("account") || t.scopes.contains("admin") {
                return Ok(t.user_id);
            }
        }
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "invalid administrative credential"}})),
        ));
    }
    if state.is_loopback && is_same_loopback_origin(headers) {
        let s = state.store.read().unwrap_or_else(|e| e.into_inner());
        return Ok(s.default_owner().0);
    }
    Err((
        StatusCode::UNAUTHORIZED,
        Json(json!({"error": {"message": "administrative authentication required"}})),
    ))
}

/// Authenticate protected inference endpoints (`/v1/chat/completions`, `/v1/models`).
/// ALWAYS requires an explicit Bearer inference API token (Section 16).
fn check_inference_token(
    state: &LocalServerState,
    headers: &HeaderMap,
) -> Result<(Uuid, Uuid, BTreeSet<String>, BTreeSet<String>), (StatusCode, Json<Value>)> {
    let Some(tok) = bearer_token(headers) else {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "Authorization: Bearer <inference-token> required", "type": "authentication_error"}})),
        ));
    };
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let Some(t) = s.authenticate_token(tok) else {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "invalid or revoked API token", "type": "authentication_error"}})),
        ));
    };
    if !t.scopes.contains("inference") {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": {"message": "token lacks inference scope", "type": "permission_error"}})),
        ));
    }
    Ok((t.user_id, t.pool_id, t.scopes.clone(), t.allowed_models.clone()))
}

// ---------------------------------------------------------------------------
// Core Endpoints
// ---------------------------------------------------------------------------

async fn health() -> Json<Value> {
    Json(json!({"status": "ok", "service": "latent0-local", "api_version": "v1"}))
}

async fn get_context(State(state): State<LocalServerState>) -> Json<Value> {
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let (_, pid) = s.default_owner();
    let default_slug = s.state.pools.get(&pid).map(|p| p.slug.clone()).unwrap_or_else(|| "personal".into());
    let mode = if state.desktop_mode { "desktop" } else { "local" };
    Json(json!({
        "mode": mode,
        "local_setup_required": !s.state.setup_completed,
        "default_pool_slug": default_slug,
        "version": env!("CARGO_PKG_VERSION"),
        "features": {
            "marketing": false,
            "docs": false,
            "pricing": false,
            "local_runtime_controls": true,
            "public_stats": false,
            "pool_stats": true,
            "model_management": true,
        }
    }))
}

async fn get_me(State(state): State<LocalServerState>, headers: HeaderMap) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let user = s.state.users.get(&uid);
    Ok(Json(json!({
        "user_id": uid,
        "email": user.and_then(|u| u.email.clone()),
        "display_name": user.map(|u| u.display_name.clone()).unwrap_or_else(|| "Local Owner".into()),
        "workers": s.state.workers.len(),
        "pools": s.state.pools.len(),
        "api_tokens": s.state.tokens.iter().filter(|t| t.revoked_at.is_none()).count(),
    })))
}

async fn get_status(State(state): State<LocalServerState>) -> Json<Value> {
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let (_, pid) = s.default_owner();
    let slug = s.state.pools.get(&pid).map(|p| p.slug.clone()).unwrap_or_else(|| "personal".into());
    let online = s.state.workers.values().filter(|w| w.online).count();
    let available = s.state.workers.values().filter(|w| w.online && w.state == CoarseWorkerState::Available).count();
    let public_on = s.state.workers.values().any(|w| w.contribution_policy.public_enabled);
    Json(json!({
        "status": "running",
        "mode": if state.desktop_mode { "desktop" } else { "local" },
        "dashboard_url": format!("http://{}", state.bind),
        "api_url": format!("http://{}/v1", state.bind),
        "pool": slug,
        "pools_count": s.state.pools.len(),
        "workers_online": online,
        "workers_available": available,
        "enabled_models": s.state.enabled_models.iter().cloned().collect::<Vec<_>>(),
        "registry_dir": s.state.registry_dir,
        "network": if public_on { "Local + Public" } else { "Local" },
    }))
}

// ---------------------------------------------------------------------------
// OpenAI-Compatible API (Section 16)
// ---------------------------------------------------------------------------

async fn openai_models(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let (_uid, pool_id, _scopes, allowed_models) = check_inference_token(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let pool = s.state.pools.get(&pool_id);
    let mut models: Vec<Value> = Vec::new();
    for m in &s.state.enabled_models {
        if s.state.disabled_models.contains(m) {
            continue;
        }
        if !allowed_models.is_empty() && !allowed_models.contains(m) {
            continue;
        }
        if let Some(p) = pool {
            if !p.model_policy.allowed_models.is_empty() && !p.model_policy.allowed_models.contains(m) {
                continue;
            }
        }
        models.push(json!({"id": m, "object": "model", "owned_by": "latent0"}));
    }
    Ok(Json(json!({"object": "list", "data": models})))
}

#[derive(Deserialize)]
struct OpenAiChatBody {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    max_tokens: Option<i64>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    pool: Option<String>,
}

fn parse_chat_turns(messages: &[Value]) -> Vec<latent0_pkshard::api_gateway::ChatTurn> {
    messages
        .iter()
        .map(|m| latent0_pkshard::api_gateway::ChatTurn {
            role: m["role"].as_str().unwrap_or("user").to_string(),
            content: m["content"].as_str().unwrap_or("").to_string(),
        })
        .collect()
}

fn parse_stop_sequences(stop: &Option<Value>) -> Vec<String> {
    match stop {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

fn is_fixture_alias_only(registry_dir: &std::path::Path, model_id: &str) -> bool {
    let Ok(bytes) = std::fs::read(registry_dir.join("aliases.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
        return false;
    };
    v.as_object().is_some_and(|map| {
        map.iter().any(|(k, val)| {
            k.starts_with(model_id)
                && val.as_str().is_some_and(|s| s.starts_with("sha256:fixture"))
        })
    })
}

async fn openai_chat_completions(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(body): Json<OpenAiChatBody>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let (uid, token_pool_id, scopes, allowed_models) = check_inference_token(&state, &headers)?;
    if body.messages.is_empty() {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "messages must be non-empty"}}))));
    }

    // Never auto-register models referenced by inference requests (Section 16)!
    let eval = {
        let s = state.store.read().unwrap_or_else(|e| e.into_inner());
        if !s.state.enabled_models.contains(&body.model) || s.state.disabled_models.contains(&body.model) {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": format!("model '{}' is not enabled in this registry (inference never auto-registers models)", body.model)}})),
            ));
        }
        let pool = match body.pool.as_deref() {
            Some(slug) => s.pool_by_slug(slug).cloned(),
            None => s.state.pools.get(&token_pool_id).cloned(),
        }
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "target pool not found"}}))))?;

        let subj = s.subject_for(uid);
        let access = evaluate_pool_access(&pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
        let bal = s.state.credits.pool_balance(pool.id, Utc::now());
        let cands = build_candidates(&s);
        let req = PlacementRequest {
            subject: subj,
            requesting_pool: pool.clone(),
            token_scopes: scopes,
            token_allowed_models: allowed_models,
            model_id: body.model.clone(),
            required_memory_bytes: 0,
            estimated_tokens: body.max_tokens.unwrap_or(64).clamp(1, 4096),
            payer_pool_id: pool.id,
            payer_available_credits: bal.available,
            payer_external_spent_today: 0,
            credit_spend_authorized: access.has(Permission::SpendCredits),
            credit_spend_remaining_limit: None,
            credit_spend_allows_public: pool.routing_policy.public_network_enabled,
            credit_spend_allowed_pools: pool.routing_policy.allowed_pool_ids.iter().copied().collect(),
            now: Utc::now(),
        };
        let eval = evaluate_placement(&req, &s.state.pools, &s.state.memberships, &s.state.grants, &cands);
        (pool.id, eval)
    };

    let (pool_id, placement) = eval;
    if !placement.authorized {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": {"message": placement.summary, "placement": placement}})),
        ));
    }

    let session_id = Uuid::new_v4();
    let session_id_str = session_id.to_string();
    let completion_id = format!("chatcmpl-{}", session_id.simple());
    let created = Utc::now().timestamp();
    let turns = parse_chat_turns(&body.messages);
    let sampling = latent0_pkshard::api_gateway::SamplingParams {
        max_tokens: body.max_tokens.unwrap_or(64).clamp(1, 2048) as usize,
        temperature: body.temperature.unwrap_or(0.0),
        top_p: body.top_p.unwrap_or(1.0),
        top_k: body.top_k.unwrap_or(0),
        stop_sequences: parse_stop_sequences(&body.stop),
        seed: 42,
    };

    // Reserve credits upfront (0 credits for own workers!)
    let reserve_amt = placement.estimated_external_credits;
    {
        let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
        s.state
            .credits
            .reserve(session_id, pool_id, uid, None, &body.model, reserve_amt, 300, Utc::now())
            .map_err(|e| (StatusCode::PAYMENT_REQUIRED, Json(json!({"error": {"message": e}}))))?;
    }

    // Check if a real compiled Phase 4 L0PKSH02 distributed cluster is available for this model!
    let has_real_cluster = state
        .pkshard_runtime
        .get_or_boot_cluster(&body.model)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": format!("booting compiled shard cluster: {e:#}")}}))))?
        .is_some();

    if has_real_cluster {
        let model_name = body.model.clone();
        let pool_id_str = pool_id.to_string();
        if body.stream.unwrap_or(false) {
            // Real OpenAI SSE token-by-token streaming from distributed 2PC workers!
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
            let rt_handle = state.pkshard_runtime.clone();
            let store_arc = state.store.clone();
            let selected_workers = placement.selected.clone();
            let cid = completion_id.clone();
            let m_clone = model_name.clone();
            let sid_clone = session_id_str.clone();
            tokio::task::spawn_blocking(move || {
                let mut sent_role = false;
                let res = rt_handle.run_distributed_chat(
                    &sid_clone,
                    &pool_id_str,
                    &m_clone,
                    &turns,
                    &sampling,
                    |_tok_id, piece| {
                        let delta = if !sent_role {
                            sent_role = true;
                            json!({"role": "assistant", "content": piece})
                        } else {
                            json!({"content": piece})
                        };
                        let chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": m_clone,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}],
                        });
                        let _ = tx.send(Ok(Event::default().data(chunk.to_string())));
                    },
                );
                // Settle credits after completion
                if let Ok(mut s) = store_arc.write() {
                    let now = Utc::now();
                    let _ = s.state.credits.settle(session_id, reserve_amt, &[], 80, now);
                    for sel in &selected_workers {
                        if let Some(w) = s.state.workers.get_mut(&sel.worker_id) {
                            w.completed_jobs += 1;
                            w.last_heartbeat_at = now;
                        }
                    }
                    s.state.pool_activity.entry(pool_id).or_default().completed_requests += 1;
                    let _ = s.save();
                }
                let finish_reason = match &res {
                    Ok(Some(rep)) => rep.finish_reason.clone(),
                    _ => "stop".into(),
                };
                let final_chunk = json!({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": m_clone,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                });
                let _ = tx.send(Ok(Event::default().data(final_chunk.to_string())));
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
            });
            let stream = futures_util::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|ev| (ev, rx))
            });
            return Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response());
        } else {
            // Non-streaming real distributed 2PC completion!
            let rt_handle = state.pkshard_runtime.clone();
            let m_clone = model_name.clone();
            let sid_clone = session_id_str.clone();
            let report = tokio::task::spawn_blocking(move || {
                rt_handle.run_distributed_chat(
                    &sid_clone,
                    &pool_id_str,
                    &m_clone,
                    &turns,
                    &sampling,
                    |_, _| {},
                )
            })
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": format!("inference join error: {e}")}}))))?
            .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": format!("distributed inference failed: {e:#}")}}))))?
            .ok_or_else(|| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "compiled shard cluster unavailable"}}))))?;

            let credits_charged = {
                let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
                let now = Utc::now();
                let (charged, _) = s
                    .state
                    .credits
                    .settle(session_id, reserve_amt, &[], 80, now)
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))))?;
                for sel in &placement.selected {
                    if let Some(w) = s.state.workers.get_mut(&sel.worker_id) {
                        w.completed_jobs += 1;
                        w.last_heartbeat_at = now;
                    }
                }
                s.state.pool_activity.entry(pool_id).or_default().completed_requests += 1;
                let _ = s.save();
                charged
            };

            return Ok(Json(json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": body.model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": report.generated_text,
                    },
                    "finish_reason": report.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": report.prompt_tokens,
                    "completion_tokens": report.generated_tokens,
                    "total_tokens": report.prompt_tokens + report.generated_tokens,
                },
                "latent0": {
                    "backend": "pk_sealed_mpc2p_v1",
                    "session_id": report.session_id,
                    "execution_path_id": report.path_id,
                    "pool_id": pool_id,
                    "own_compute_only": !placement.uses_external_compute,
                    "hybrid": placement.hybrid,
                    "credits_charged": credits_charged,
                    "workers_selected": placement.selected.len(),
                    "ttft_ms": report.ttft_ms,
                    "decode_tok_s": report.decode_tok_s,
                    "coordinator_payload_bytes": report.coordinator_payload_bytes,
                    "coordinator_decode_requests": report.coordinator_decode_requests,
                    "worker_artifact_reloads": report.worker_artifact_reloads,
                    "receipts_verified": report.receipts_verified,
                }
            })).into_response());
        }
    }

    // Only tiny unit-test fixtures (`sha256:fixture*` in aliases.json) may use placement-only mode;
    // real production models NEVER return synthetic or placement-only completions!
    if !is_fixture_alias_only(&state.registry_dir, &body.model) {
        let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
        let _ = s.state.credits.settle(session_id, 0, &[], 80, Utc::now());
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": {
                    "message": format!(
                        "no compiled L0PKSH02 shards found for model '{}'; compile with `latent0-shard compile --model {} --shards 2 --out-dir .latent0-shards/<name>`",
                        body.model, body.model
                    )
                }
            })),
        ));
    }

    let prompt_text = body
        .messages
        .last()
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let prompt_tokens = (prompt_text.split_whitespace().count() as i64).max(1);
    let completion_tokens = 12i64;
    let credits_charged = {
        let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
        let now = Utc::now();
        let (charged, _) = s
            .state
            .credits
            .settle(session_id, reserve_amt, &[], 80, now)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))))?;
        for sel in &placement.selected {
            if let Some(w) = s.state.workers.get_mut(&sel.worker_id) {
                w.completed_jobs += 1;
                w.last_heartbeat_at = now;
            }
        }
        let act = s.state.pool_activity.entry(pool_id).or_default();
        act.completed_requests += 1;
        let _ = s.save();
        charged
    };

    Ok(Json(json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": body.model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": format!("[latent0 local verified placement across {} worker(s)] Received: {}", placement.selected.len(), prompt_text)
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "latent0": {
            "pool_id": pool_id,
            "own_compute_only": !placement.uses_external_compute,
            "hybrid": placement.hybrid,
            "credits_charged": credits_charged,
            "workers_selected": placement.selected.len(),
        }
    })).into_response())
}

// ---------------------------------------------------------------------------
// Phase 4: Sessions, Control-Plane ExecutionPaths & Operational Dashboard
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CreateSessionBody {
    model: String,
    #[serde(default = "default_pool_str")]
    pool_id: String,
}
fn default_pool_str() -> String { "personal".into() }

async fn create_session(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(body): Json<CreateSessionBody>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let _ = check_inference_token(&state, &headers)?;
    let sid = Uuid::new_v4().to_string();
    let _ = state.pkshard_runtime.begin_session(&sid, &body.model, &body.pool_id);
    Ok((StatusCode::CREATED, Json(json!({"session_id": sid, "model": body.model, "status": "running"}))))
}

async fn list_sessions(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    let sessions: Vec<_> = state.pkshard_runtime.sessions.read().unwrap().values().cloned().collect();
    Ok(Json(json!({"data": sessions})))
}

async fn get_session_status(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    let rec = state
        .pkshard_runtime
        .sessions
        .read()
        .unwrap()
        .get(&id)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "session not found"}}))))?;
    Ok(Json(json!(rec)))
}

async fn cancel_session_endpoint(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    let active = state
        .pkshard_runtime
        .cancel_session(&id)
        .map_err(|e| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": e.to_string()}}))))?;
    Ok(Json(json!({"session_id": id, "cancelled": true, "was_active": active})))
}

async fn dashboard_execution_paths(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    Ok(Json(state.pkshard_runtime.dashboard_snapshot()))
}

async fn register_p2p_worker(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(desc): Json<latent0_proto::execution_path::P2pWorkerDescriptor>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    let wid = desc.worker_id.clone();
    state.pkshard_runtime.register_p2p_worker(desc);
    Ok(Json(json!({"registered": true, "worker_id": wid})))
}

async fn list_p2p_workers(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    Ok(Json(json!({"data": state.pkshard_runtime.list_p2p_workers()})))
}

async fn plan_execution_path(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(req): Json<latent0_proto::execution_path::PlanPathRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    let resp = state
        .pkshard_runtime
        .plan_path(&req)
        .map_err(|e| (StatusCode::CONFLICT, Json(json!({"error": {"message": format!("{e:#}")}}))))?;
    Ok(Json(json!(resp)))
}

async fn renew_execution_path(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(req): Json<latent0_proto::execution_path::RenewWindowRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    let resp = state
        .pkshard_runtime
        .renew_window(&req)
        .map_err(|e| (StatusCode::CONFLICT, Json(json!({"error": {"message": format!("{e:#}")}}))))?;
    Ok(Json(json!(resp)))
}

async fn failover_execution_path(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(req): Json<latent0_proto::execution_path::FailoverRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    let resp = state
        .pkshard_runtime
        .failover(&req)
        .map_err(|e| (StatusCode::CONFLICT, Json(json!({"error": {"message": format!("{e:#}")}}))))?;
    Ok(Json(json!(resp)))
}

async fn cancel_execution_path(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    state
        .pkshard_runtime
        .planner
        .cancel_path(&id)
        .map_err(|e| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": format!("{e:#}")}}))))?;
    Ok(Json(json!({"path_id": id, "cancelled": true})))
}

async fn record_execution_receipt(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(receipt): Json<latent0_proto::execution_path::SignedShardReceipt>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    state
        .pkshard_runtime
        .record_receipt(receipt)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": format!("{e:#}")}}))))?;
    Ok(Json(json!({"recorded": true})))
}

async fn execution_path_stats(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _ = check_admin_access(&state, &headers)?;
    Ok(Json(json!(state.pkshard_runtime.control_plane_stats())))
}

fn build_candidates(s: &PlatformStore) -> Vec<SchedulerWorkerCandidate> {
    s.state
        .workers
        .values()
        .map(|w| {
            let free_slots = s
                .state
                .worker_ledgers
                .get(&w.worker_id)
                .map_or(1, |l| l.free_slots());
            SchedulerWorkerCandidate {
                worker_id: w.worker_id.clone(),
                owner_user_id: w.owner_user_id,
                home_pool_id: w.home_pool_id,
                operator_domain: w.operator_domain.clone(),
                online: w.online,
                available_slots: free_slots,
                memory_bytes: w.max_memory_bytes,
                disk_bytes: w.max_disk_bytes,
                models_ready: w.models_ready.iter().cloned().collect(),
                region: w.region.clone(),
                latency_ms: 1.5,
                external_cost_milli_per_token: 200,
                supports_verified: true,
                accepting_external: w.contribution_policy.enabled,
                pool_authorizations: w.pool_authorizations.clone(),
                public_opted_in: w.contribution_policy.public_enabled,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Pools, Grants, Routing & Dry-Run
// ---------------------------------------------------------------------------

async fn list_pools(State(state): State<LocalServerState>, headers: HeaderMap) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let subj = s.subject_for(uid);
    let data: Vec<Value> = s
        .state
        .pools
        .values()
        .filter(|p| {
            let acc = evaluate_pool_access(p, &subj, &s.state.memberships, &s.state.grants, Utc::now());
            !acc.permissions.is_empty()
        })
        .map(|p| {
            let allow_pub_serving =
                p.kind == PoolKind::Public || p.contribution_policy.allow_public_serving;
            let allow_pub_out =
                p.kind == PoolKind::Public || p.routing_policy.public_network_enabled;
            json!({
                "id": p.id,
                "slug": p.slug,
                "name": p.name,
                "description": p.description,
                "kind": p.kind,
                "owner_user_id": p.owner_user_id,
                "allow_public_contributions": p.contribution_policy.allow_public_contributions,
                "allow_public_serving": allow_pub_serving,
                "allow_public_outbound": allow_pub_out,
                "contribution_policy": p.contribution_policy,
                "routing_policy": p.routing_policy,
                "model_policy": p.model_policy,
                "created_at": p.created_at,
            })
        })
        .collect();
    Ok(Json(json!({ "data": data })))
}

#[derive(Deserialize)]
struct CreatePoolReq {
    name: String,
    slug: Option<String>,
    #[serde(default)]
    description: String,
    #[serde(default = "default_team")]
    kind: String,
    #[serde(default)]
    allow_public_contributions: bool,
    #[serde(default)]
    allow_public_serving: Option<bool>,
    #[serde(default)]
    routing_policy: Option<ComputeRoutingPolicy>,
}
fn default_team() -> String { "team".into() }

async fn create_pool(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(body): Json<CreatePoolReq>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let kind = match body.kind.as_str() {
        "community" => PoolKind::Community,
        _ => PoolKind::Team,
    };
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let mut pool = s
        .create_pool(uid, &body.name, body.slug.as_deref(), &body.description, kind, body.allow_public_contributions)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e.to_string()}}))))?;
    let initial_routing = body.routing_policy.unwrap_or_else(|| ComputeRoutingPolicy {
        mode: latent0_platform::routing::RoutingMode::OwnFirst,
        public_network_enabled: false,
        ..ComputeRoutingPolicy::default()
    });
    if let Some(stored) = s.state.pools.get_mut(&pool.id) {
        stored.routing_policy = initial_routing;
        if let Some(aps) = body.allow_public_serving {
            stored.contribution_policy.allow_public_serving = aps;
        }
        pool = stored.clone();
    }
    let _ = s.save();
    let contrib_key = s.state.pool_contribution_keys.get(&pool.id).cloned();
    let mut val = serde_json::to_value(pool).unwrap();
    if let Some(obj) = val.as_object_mut() {
        obj.insert("contribution_key".into(), json!(contrib_key));
    }
    Ok((StatusCode::CREATED, Json(val)))
}

async fn get_pool(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let access = evaluate_pool_access(&pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    let contribution_key = if access.has(Permission::ManageWorkers) || access.has(Permission::ManagePoolConfig) {
        s.ensure_pool_contribution_key(pool.id, uid).ok()
    } else {
        None
    };
    Ok(Json(json!({
        "pool": pool,
        "contribution_key": contribution_key,
        "effective_permissions": access.permissions,
    })))
}

async fn rotate_pool_contribution_key(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let access = evaluate_pool_access(&pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    if !access.has(Permission::ManageWorkers) && !access.has(Permission::ManagePoolConfig) {
        return Err((StatusCode::FORBIDDEN, Json(json!({"error": {"message": "ManageWorkers permission required"}}))));
    }
    let key = s
        .rotate_pool_contribution_key(pool.id, uid)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))))?;
    Ok(Json(json!({
        "pool_id": pool.id,
        "pool_slug": pool.slug,
        "contribution_key": key,
    })))
}

#[derive(Deserialize, Default)]
struct CreatePoolApiKeyReq {
    #[serde(default)]
    label: String,
}

async fn list_pool_api_keys(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let data: Vec<Value> = s
        .state
        .tokens
        .iter()
        .filter(|t| t.pool_id == pool.id && t.revoked_at.is_none())
        .map(|t| {
            json!({
                "id": t.id,
                "token_id": t.id,
                "pool_id": t.pool_id,
                "pool_slug": pool.slug,
                "label": t.label,
                "scopes": t.scopes,
                "created_at": t.created_at,
            })
        })
        .collect();
    Ok(Json(json!({ "object": "list", "pool_id": pool.id, "pool_slug": pool.slug, "data": data })))
}

async fn create_pool_api_key(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CreatePoolApiKeyReq>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let label = if body.label.trim().is_empty() {
        format!("{} API key", pool.name)
    } else {
        body.label.trim().to_owned()
    };
    let (tok, raw) = s
        .create_token(uid, pool.id, &label, BTreeSet::from(["inference".into()]), BTreeSet::new())
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))))?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "id": tok.id,
            "token_id": tok.id,
            "token": raw,
            "label": tok.label,
            "pool_id": pool.id,
            "pool_slug": pool.slug,
        })),
    ))
}

async fn revoke_pool_api_key(
    State(state): State<LocalServerState>,
    Path((slug, token_id)): Path<(String, Uuid)>,
    headers: HeaderMap,
) -> Result<StatusCode, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool_id = s
        .pool_by_slug(&slug)
        .map(|p| p.id)
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    if let Some(t) = s.state.tokens.iter_mut().find(|t| t.id == token_id && t.pool_id == pool_id && t.revoked_at.is_none()) {
        t.revoked_at = Some(Utc::now());
        let _ = s.save();
        return Ok(StatusCode::NO_CONTENT);
    }
    Err((StatusCode::NOT_FOUND, Json(json!({"error": {"message": "API key not found"}}))))
}

#[derive(Deserialize)]
struct UpdateRoutingReq {
    #[serde(flatten)]
    policy: ComputeRoutingPolicy,
    #[serde(default)]
    allow_public_serving: Option<bool>,
}

async fn update_pool_routing(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(req): Json<UpdateRoutingReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool_id = s
        .pool_by_slug(&slug)
        .map(|p| p.id)
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let pool = s.state.pools.get(&pool_id).unwrap();
    let access = evaluate_pool_access(pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    if !access.has(Permission::ManagePoolConfig) {
        return Err((StatusCode::FORBIDDEN, Json(json!({"error": {"message": "ManagePoolConfig required"}}))));
    }
    let mut allow_serving_final = false;
    if let Some(p) = s.state.pools.get_mut(&pool_id) {
        p.routing_policy = req.policy.clone();
        if let Some(allow_serving) = req.allow_public_serving {
            p.contribution_policy.allow_public_serving = allow_serving || p.kind == PoolKind::Public;
        }
        allow_serving_final = p.kind == PoolKind::Public || p.contribution_policy.allow_public_serving;
        p.updated_at = Utc::now();
    }
    s.record_audit(
        pool_id,
        Some(uid),
        "pool.routing_updated",
        json!({"mode": req.policy.mode, "allow_public_serving": allow_serving_final}),
    );
    let _ = s.save();
    Ok(Json(json!({
        "pool_id": pool_id,
        "slug": slug,
        "routing_policy": req.policy,
        "allow_public_serving": allow_serving_final,
    })))
}

#[derive(Deserialize)]
struct DryRunReq {
    model_id: String,
    #[serde(default = "default_est_toks")]
    estimated_tokens: i64,
}
fn default_est_toks() -> i64 { 256 }

async fn dry_run_routing(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<DryRunReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let access = evaluate_pool_access(&pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    let bal = s.state.credits.pool_balance(pool.id, Utc::now());
    let req = PlacementRequest {
        subject: subj,
        requesting_pool: pool.clone(),
        token_scopes: BTreeSet::from(["inference".into()]),
        token_allowed_models: BTreeSet::new(),
        model_id: body.model_id,
        required_memory_bytes: 0,
        estimated_tokens: body.estimated_tokens,
        payer_pool_id: pool.id,
        payer_available_credits: bal.available,
        payer_external_spent_today: 0,
        credit_spend_authorized: access.has(Permission::SpendCredits),
        credit_spend_remaining_limit: None,
        credit_spend_allows_public: pool.routing_policy.public_network_enabled,
        credit_spend_allowed_pools: pool.routing_policy.allowed_pool_ids.iter().copied().collect(),
        now: Utc::now(),
    };
    let cands = build_candidates(&s);
    let eval = evaluate_placement(&req, &s.state.pools, &s.state.memberships, &s.state.grants, &cands);
    Ok(Json(serde_json::to_value(eval).unwrap()))
}

#[derive(Deserialize)]
struct CreateGrantReq {
    target: PermissionTarget,
    permissions: BTreeSet<Permission>,
    #[serde(default)]
    quotas: GrantQuotas,
    #[serde(default)]
    expires_at: Option<chrono::DateTime<Utc>>,
    #[serde(default)]
    note: String,
}

async fn create_pool_grant(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CreateGrantReq>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool_id = s
        .pool_by_slug(&slug)
        .map(|p| p.id)
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let grant = PermissionGrant {
        id: Uuid::new_v4(),
        pool_id,
        target: body.target,
        permissions: body.permissions,
        quotas: body.quotas,
        granted_by: uid,
        created_at: Utc::now(),
        expires_at: body.expires_at,
        revoked_at: None,
        note: body.note,
    };
    let id = grant.id;
    s.add_permission_grant(grant)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))))?;
    Ok((StatusCode::CREATED, Json(json!({"id": id, "pool_id": pool_id}))))
}

async fn revoke_pool_grant(
    State(state): State<LocalServerState>,
    Path((slug, grant_id)): Path<(String, Uuid)>,
    headers: HeaderMap,
) -> Result<StatusCode, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool_id = s
        .pool_by_slug(&slug)
        .map(|p| p.id)
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    if let Some(g) = s.state.grants.iter_mut().find(|g| g.id == grant_id && g.pool_id == pool_id) {
        g.revoked_at = Some(Utc::now());
    }
    s.record_audit(pool_id, Some(uid), "pool.grant_revoked", json!({"grant_id": grant_id}));
    let _ = s.save();
    Ok(StatusCode::NO_CONTENT)
}

fn parse_local_member_role(
    raw: &str,
) -> Result<latent0_platform::pools::PoolRole, (StatusCode, Json<Value>)> {
    use latent0_platform::pools::PoolRole;
    match raw.trim().to_ascii_lowercase().as_str() {
        "administrator" | "admin" => Ok(PoolRole::Administrator),
        "operator" => Ok(PoolRole::Operator),
        "developer" | "dev" | "member" => Ok(PoolRole::Developer),
        "viewer" => Ok(PoolRole::Viewer),
        _ => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "invalid role; expected administrator, operator, developer, or viewer"}})),
        )),
    }
}

fn role_label(role: latent0_platform::pools::PoolRole) -> &'static str {
    use latent0_platform::pools::PoolRole;
    match role {
        PoolRole::Owner => "owner",
        PoolRole::Administrator => "administrator",
        PoolRole::Operator => "operator",
        PoolRole::Developer => "developer",
        PoolRole::Viewer => "viewer",
    }
}

async fn list_pool_members(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let mut members: Vec<Value> = s
        .state
        .memberships
        .iter()
        .filter(|m| m.pool_id == pool.id)
        .map(|m| {
            let is_owner = m.user_id == pool.owner_user_id;
            json!({
                "user_id": m.user_id,
                "email": if m.user_id == uid { Some("local@device") } else { None },
                "role": if is_owner { "owner" } else { role_label(m.role) },
                "is_owner": is_owner,
                "is_self": m.user_id == uid,
                "joined_at": m.joined_at,
            })
        })
        .collect();
    if !members.iter().any(|m| m["is_owner"].as_bool() == Some(true)) {
        members.insert(
            0,
            json!({
                "user_id": pool.owner_user_id,
                "email": "local@device",
                "role": "owner",
                "is_owner": true,
                "is_self": pool.owner_user_id == uid,
                "joined_at": pool.created_at,
            }),
        );
    }
    Ok(Json(json!({
        "pool_id": pool.id,
        "pool_slug": pool.slug,
        "can_manage": true,
        "members": members,
    })))
}

#[derive(Deserialize)]
struct LocalAddMemberReq {
    #[serde(default)]
    identifier: Option<String>,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default)]
    role: Option<String>,
}

async fn add_pool_member(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<LocalAddMemberReq>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let raw = body
        .identifier
        .as_deref()
        .or(body.user_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "Provide a user UUID or email"}}))))?;
    let target_uid = Uuid::parse_str(raw).unwrap_or_else(|_| {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(raw.to_ascii_lowercase().as_bytes());
        let mut bytes = [0u8; 16];
        bytes.copy_from_slice(&digest[..16]);
        Uuid::from_bytes(bytes)
    });
    let role = parse_local_member_role(body.role.as_deref().unwrap_or("developer"))?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    if target_uid == pool.owner_user_id {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "Owner is already a member"}}))));
    }
    let now = Utc::now();
    if let Some(existing) = s
        .state
        .memberships
        .iter_mut()
        .find(|m| m.pool_id == pool.id && m.user_id == target_uid)
    {
        existing.role = role;
    } else {
        s.state.memberships.push(latent0_platform::pools::PoolMember {
            pool_id: pool.id,
            user_id: target_uid,
            role,
            extra_permissions: Default::default(),
            denied_permissions: Default::default(),
            invited_by: Some(uid),
            joined_at: now,
        });
    }
    let _ = s.save();
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "user_id": target_uid,
            "email": if raw.contains('@') { Some(raw) } else { None },
            "role": role_label(role),
            "is_owner": false,
            "is_self": target_uid == uid,
            "joined_at": now,
        })),
    ))
}

#[derive(Deserialize)]
struct LocalUpdateMemberReq {
    role: String,
}

async fn update_pool_member(
    State(state): State<LocalServerState>,
    Path((slug, target_uid)): Path<(String, Uuid)>,
    headers: HeaderMap,
    Json(body): Json<LocalUpdateMemberReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let role = parse_local_member_role(&body.role)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    if target_uid == pool.owner_user_id {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "Cannot change the pool owner's role"}}))));
    }
    let joined_at = if let Some(m) = s
        .state
        .memberships
        .iter_mut()
        .find(|m| m.pool_id == pool.id && m.user_id == target_uid)
    {
        m.role = role;
        m.joined_at
    } else {
        return Err((StatusCode::NOT_FOUND, Json(json!({"error": {"message": "member not found"}}))));
    };
    let _ = s.save();
    Ok(Json(json!({
        "user_id": target_uid,
        "email": Value::Null,
        "role": role_label(role),
        "is_owner": false,
        "is_self": target_uid == uid,
        "joined_at": joined_at,
    })))
}

async fn remove_pool_member(
    State(state): State<LocalServerState>,
    Path((slug, target_uid)): Path<(String, Uuid)>,
    headers: HeaderMap,
) -> Result<StatusCode, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    if target_uid == pool.owner_user_id {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "Cannot remove the pool owner"}}))));
    }
    let before = s.state.memberships.len();
    s.state
        .memberships
        .retain(|m| !(m.pool_id == pool.id && m.user_id == target_uid));
    if s.state.memberships.len() == before {
        return Err((StatusCode::NOT_FOUND, Json(json!({"error": {"message": "member not found"}}))));
    }
    let _ = s.save();
    Ok(StatusCode::NO_CONTENT)
}

async fn pool_credits(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let pool = s.pool_by_slug(&slug).ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let bal = s.state.credits.pool_balance(pool.id, Utc::now());
    Ok(Json(serde_json::to_value(bal).unwrap()))
}

async fn default_credits(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let (_, pid) = s.default_owner();
    let bal = s.state.credits.pool_balance(pid, Utc::now());
    Ok(Json(serde_json::to_value(bal).unwrap()))
}

// ---------------------------------------------------------------------------
// Shared Stats Projections (Sections 17–22)
// ---------------------------------------------------------------------------

async fn public_stats(State(state): State<LocalServerState>) -> Json<Value> {
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let workers = s.worker_telemetry();
    let proj = project_public_stats(&workers, &s.state.public_activity, Utc::now());
    Json(serde_json::to_value(proj).unwrap())
}

async fn pool_summary(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let pool = s.pool_by_slug(&slug).ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let access = evaluate_pool_access(pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    let workers = s.worker_telemetry();
    let pool_workers: Vec<_> = workers
        .iter()
        .filter(|w| w.home_pool_id == pool.id || w.assigned_pool_ids.contains(&pool.id))
        .collect();
    let online = pool_workers.iter().filter(|w| w.online).count();
    let available = pool_workers
        .iter()
        .filter(|w| w.online && w.state == CoarseWorkerState::Available)
        .count();
    let active_jobs: u64 = pool_workers.iter().map(|w| w.active_jobs as u64).sum();
    let bal = s.state.credits.pool_balance(pool.id, Utc::now());
    let mut hardware = latent0_platform::stats::HardwareCapacity::default();
    for w in pool_workers.iter().filter(|w| w.online) {
        hardware.add_worker(w);
    }
    let summary = PoolDashboardSummary {
        pool_id: pool.id,
        pool_slug: pool.slug.clone(),
        pool_name: pool.name.clone(),
        workers_total: pool_workers.len(),
        workers_online: online,
        workers_available: available,
        active_jobs,
        enabled_models: s.state.enabled_models.difference(&s.state.disabled_models).count(),
        credits_available: access.has(Permission::ViewFinancials).then_some(bal.available),
        hardware,
        status: if online == 0 {
            "offline".into()
        } else if available > 0 {
            "healthy".into()
        } else {
            "busy".into()
        },
        stats_path: format!("/pools/{}/stats", pool.slug),
    };
    Ok(Json(serde_json::to_value(summary).unwrap()))
}

async fn pool_stats(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    Query(query): Query<PoolWorkerQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let pool = s.pool_by_slug(&slug).ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let access = evaluate_pool_access(pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    let workers = s.worker_telemetry();
    let bal = s.state.credits.pool_balance(pool.id, Utc::now());
    let mut act = s.state.pool_activity.get(&pool.id).cloned().unwrap_or_else(ScopeActivityCounters::default);
    act.available_models = s.state.enabled_models.difference(&s.state.disabled_models).cloned().collect();
    let history = s.state.pool_history.get(&pool.id).cloned().unwrap_or_default();
    let proj = project_pool_stats(
        pool.id,
        &pool.slug,
        &pool.name,
        &access,
        &workers,
        &act,
        Some(bal.available),
        &history,
        &query,
        Utc::now(),
    )
    .map_err(|e| (StatusCode::FORBIDDEN, Json(json!({"error": {"message": e}}))))?;
    Ok(Json(serde_json::to_value(proj).unwrap()))
}

// ---------------------------------------------------------------------------
// Shared Model Catalog, Management & Streaming Range Registry Serving (Sections 12–15)
// ---------------------------------------------------------------------------

async fn catalog_models(State(state): State<LocalServerState>) -> Json<Value> {
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let reg = PathBuf::from(&s.state.registry_dir);
    let entries = build_catalog(
        None,
        &reg,
        &s.state.enabled_models,
        &s.state.disabled_models,
        &s.state.published_public_models,
        &s.state.model_jobs,
    );
    Json(json!({ "data": entries, "registry_dir": s.state.registry_dir }))
}

#[derive(Deserialize)]
struct ModelActionReq {
    model_id: String,
    #[serde(default)]
    pool_slug: Option<String>,
}

async fn enable_model(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(body): Json<ModelActionReq>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool_id = body
        .pool_slug
        .as_deref()
        .and_then(|slug| s.pool_by_slug(slug).map(|p| p.id))
        .unwrap_or_else(|| s.default_owner().1);
    let reg = PathBuf::from(&s.state.registry_dir);
    let aliases = latent0_platform::models::registered_aliases(&reg);
    let already_registered = aliases.contains_key(&body.model_id);
    let mut job = s
        .queue_model_job(&body.model_id, Some(pool_id), true)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))))?;

    if already_registered {
        job.state = ModelJobState::Completed;
        job.progress_percent = 100;
        job.stage = "ready".into();
        job.manifest_digest = aliases.get(&body.model_id).cloned();
        if let Some(j) = s.state.model_jobs.iter_mut().find(|j| j.id == job.id) {
            *j = job.clone();
        }
        s.state.enabled_models.insert(body.model_id.clone());
        s.state.disabled_models.remove(&body.model_id);
        for w in s.state.workers.values_mut() {
            if !w.models_ready.contains(&body.model_id) {
                w.models_ready.push(body.model_id.clone());
            }
        }
        let _ = s.save();
    } else {
        // Incomplete artifacts are NEVER marked ready! The job stays queued until prepared
        // via `latent0 models register <model>` or the background preparer.
        s.state.disabled_models.remove(&body.model_id);
        let _ = s.save();
    }
    Ok((StatusCode::ACCEPTED, Json(json!({"job": job, "already_registered": already_registered}))))
}

async fn disable_model(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(body): Json<ModelActionReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    // Disabling prevents new scheduling without deleting artifacts (Section 13).
    s.state.disabled_models.insert(body.model_id.clone());
    let _ = s.save();
    Ok(Json(json!({"model_id": body.model_id, "disabled": true, "artifacts_deleted": false})))
}

async fn remove_model(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(body): Json<ModelActionReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    ensure_removable(&body.model_id, &s.state.active_job_models)
        .map_err(|e| (StatusCode::CONFLICT, Json(json!({"error": {"message": e}}))))?;
    s.state.enabled_models.remove(&body.model_id);
    s.state.disabled_models.remove(&body.model_id);
    for w in s.state.workers.values_mut() {
        w.models_ready.retain(|m| m != &body.model_id);
    }
    let _ = s.save();
    Ok(Json(json!({"model_id": body.model_id, "removed": true})))
}

async fn list_model_jobs(State(state): State<LocalServerState>, headers: HeaderMap) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let mut jobs = s.state.model_jobs.clone();
    jobs.reverse();
    Ok(Json(json!({ "data": jobs })))
}

/// Streaming + HTTP Range registry artifact server (Section 13).
/// Never loads complete model files into memory and requires authorization by default.
async fn serve_registry_artifact(
    State(state): State<LocalServerState>,
    Path(rel_path): Path<String>,
    headers: HeaderMap,
) -> Response {
    // Require either admin access, valid inference token, or enrolled worker credential
    let authorized = check_admin_access(&state, &headers).is_ok()
        || check_inference_token(&state, &headers).is_ok()
        || bearer_token(&headers).is_some_and(|tok| {
            let h = sha256_hex(tok);
            let s = state.store.read().unwrap_or_else(|e| e.into_inner());
            s.state.workers.values().any(|w| w.credential_sha256 == h)
        });
    if !authorized {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "registry artifact access requires authorization"}})),
        )
            .into_response();
    }

    let Some(full_path) = safe_registry_artifact_path(&state.registry_dir, &rel_path) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "invalid registry path"}}))).into_response();
    };
    let Ok(meta) = tokio::fs::metadata(&full_path).await else {
        return (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "artifact not found"}}))).into_response();
    };
    if !meta.is_file() {
        return (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "artifact not found"}}))).into_response();
    }
    let file_len = meta.len();
    let Ok(mut file) = tokio::fs::File::open(&full_path).await else {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": "failed to open artifact"}}))).into_response();
    };

    let (status, start, end) = if let Some(range_hdr) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        let Some((s, e)) = parse_byte_range(range_hdr, file_len) else {
            return (
                StatusCode::RANGE_NOT_SATISFIABLE,
                [(header::CONTENT_RANGE, format!("bytes */{file_len}"))],
            )
                .into_response();
        };
        if file.seek(std::io::SeekFrom::Start(s)).await.is_err() {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
        (StatusCode::PARTIAL_CONTENT, s, e)
    } else {
        (StatusCode::OK, 0, file_len.saturating_sub(1))
    };

    let to_read = if file_len == 0 { 0 } else { end - start + 1 };
    let stream = futures_util::stream::unfold((file, to_read), |(mut f, mut rem)| async move {
        if rem == 0 {
            return None;
        }
        let chunk_sz = (rem as usize).min(64 * 1024);
        let mut buf = vec![0u8; chunk_sz];
        match f.read(&mut buf).await {
            Ok(0) => None,
            Ok(n) => {
                buf.truncate(n);
                rem = rem.saturating_sub(n as u64);
                Some((Ok::<Vec<u8>, std::io::Error>(buf), (f, rem)))
            }
            Err(e) => Some((Err(e), (f, 0))),
        }
    });

    let mut resp = Response::builder()
        .status(status)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, to_read)
        .header(header::CONTENT_TYPE, if rel_path.ends_with(".json") { "application/json" } else { "application/octet-stream" });
    if status == StatusCode::PARTIAL_CONTENT {
        resp = resp.header(header::CONTENT_RANGE, format!("bytes {start}-{end}/{file_len}"));
    }
    resp.body(Body::from_stream(stream)).unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

// ---------------------------------------------------------------------------
// Workers, Tokenless Enrollment & Embedded Coordinator Relay
// ---------------------------------------------------------------------------

async fn list_workers(State(state): State<LocalServerState>, headers: HeaderMap) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let data: Vec<Value> = s
        .state
        .workers
        .values()
        .map(|w| {
            json!({
                "worker_id": w.worker_id,
                "display_name": w.display_name,
                "state": if !w.online { "offline" } else if w.active_jobs > 0 { "busy" } else { "available" },
                "endpoint_url": w.endpoint_url,
                "public_opted_in": w.contribution_policy.public_enabled,
                "contribution_policy": w.contribution_policy,
                "models_ready": w.models_ready,
            })
        })
        .collect();
    Ok(Json(json!({ "data": data })))
}

#[derive(Deserialize)]
struct CreatePoolContribTokenReq {
    label: String,
    #[serde(default)]
    expires_at: Option<chrono::DateTime<Utc>>,
}

async fn list_pool_contribution_tokens(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let access = evaluate_pool_access(pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    if !access.has(Permission::ManageWorkers) && !access.has(Permission::ManagePoolConfig) {
        return Err((StatusCode::FORBIDDEN, Json(json!({"error": {"message": "ManageWorkers permission required"}}))));
    }
    let data: Vec<Value> = s
        .state
        .pool_contribution_tokens
        .iter()
        .filter(|t| t.pool_id == pool.id && t.revoked_at.is_none())
        .map(|t| {
            json!({
                "token_id": t.id,
                "pool_id": t.pool_id,
                "label": t.label,
                "created_at": t.created_at,
                "expires_at": t.expires_at,
            })
        })
        .collect();
    Ok(Json(json!({ "data": data })))
}

async fn create_pool_contribution_token(
    State(state): State<LocalServerState>,
    Path(slug): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CreatePoolContribTokenReq>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let access = evaluate_pool_access(&pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    if !access.has(Permission::ManageWorkers) && !access.has(Permission::ManagePoolConfig) {
        return Err((StatusCode::FORBIDDEN, Json(json!({"error": {"message": "ManageWorkers permission required"}}))));
    }
    let (tok, raw) = s
        .create_pool_contribution_token(pool.id, uid, &body.label, body.expires_at)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))))?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "token_id": tok.id,
            "pool_id": tok.pool_id,
            "pool_slug": pool.slug,
            "label": tok.label,
            "token": raw,
            "expires_at": tok.expires_at,
        })),
    ))
}

async fn revoke_pool_contribution_token(
    State(state): State<LocalServerState>,
    Path((slug, token_id)): Path<(String, Uuid)>,
    headers: HeaderMap,
) -> Result<StatusCode, (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = s
        .pool_by_slug(&slug)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "pool not found"}}))))?;
    let subj = s.subject_for(uid);
    let access = evaluate_pool_access(&pool, &subj, &s.state.memberships, &s.state.grants, Utc::now());
    if !access.has(Permission::ManageWorkers) && !access.has(Permission::ManagePoolConfig) {
        return Err((StatusCode::FORBIDDEN, Json(json!({"error": {"message": "ManageWorkers permission required"}}))));
    }
    let _ = s.revoke_pool_contribution_token(pool.id, uid, token_id);
    Ok(StatusCode::NO_CONTENT)
}

async fn enroll_worker(
    State(state): State<LocalServerState>,
    Json(req): Json<WorkerEnrollmentRequest>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    if req.worker_id.is_empty() || req.public_key.len() != 64 || !req.public_key.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "valid worker_id and 64-hex public_key required"}}))));
    }
    let expected = latent0_platform::enrollment::enrollment_proof_digest(
        &req.worker_id,
        &req.public_key,
        &req.target_pool_slug,
        &req.challenge_nonce,
    );
    if req.signature_hex != expected {
        return Err((StatusCode::UNAUTHORIZED, Json(json!({"error": {"message": "invalid worker enrollment proof"}}))));
    }
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool = if req.target_pool_slug.trim().is_empty() {
        let Some(raw_tok) = req.enrollment_token.as_deref().map(str::trim).filter(|t| !t.is_empty()) else {
            return Err((StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "provide a contribution key (--key) or target pool slug (--pool)"}}))));
        };
        s.find_pool_by_contribution_token(raw_tok, Utc::now())
            .cloned()
            .ok_or_else(|| (StatusCode::FORBIDDEN, Json(json!({"error": {"message": "invalid, expired, or revoked contribution key"}}))))?
    } else {
        let pool = s
            .pool_by_slug(&req.target_pool_slug)
            .cloned()
            .ok_or_else(|| (StatusCode::NOT_FOUND, Json(json!({"error": {"message": format!("pool '{}' not found", req.target_pool_slug)}}))))?;

        if !pool.contribution_policy.allow_public_contributions {
            let Some(raw_tok) = req.enrollment_token.as_deref().map(str::trim).filter(|t| !t.is_empty()) else {
                return Err((
                    StatusCode::FORBIDDEN,
                    Json(json!({"error": {"message": format!("pool '{}' is private; pass its contribution key with --key <key>", pool.slug)}})),
                ));
            };
            if !s.verify_pool_contribution_token(pool.id, raw_tok, Utc::now()) {
                return Err((
                    StatusCode::FORBIDDEN,
                    Json(json!({"error": {"message": format!("invalid, revoked, or wrong-pool contribution key for pool '{}'", pool.slug)}})),
                ));
            }
        }
        pool
    };

    let raw_cred = generate_token("wrk");
    let now = Utc::now();
    let rec = EnrolledWorkerRecord {
        worker_id: req.worker_id.clone(),
        display_name: req.display_name.clone(),
        owner_user_id: pool.owner_user_id,
        home_pool_id: pool.id,
        public_key: req.public_key.clone(),
        credential_sha256: sha256_hex(&raw_cred),
        endpoint_url: format!("ws://{}/v1/workers/{}/session", state.bind, req.worker_id),
        operator_domain: format!("worker:{}", req.worker_id),
        region: req.region.clone(),
        max_threads: req.max_threads.max(1),
        max_memory_bytes: req.max_memory_bytes.max(1 << 30),
        max_disk_bytes: req.max_disk_bytes.max(1 << 30),
        gpu_name: req.gpu_name.clone(),
        gpu_memory_bytes: req.gpu_memory_bytes,
        contribution_policy: req.contribution_policy.clone(),
        pool_authorizations: vec![WorkerPoolAuthorization {
            worker_id: req.worker_id.clone(),
            worker_owner_user_id: pool.owner_user_id,
            target_pool_id: pool.id,
            enabled: true,
            disclosure: WorkerDisclosurePolicy::default(),
        }],
        online: true,
        state: CoarseWorkerState::Available,
        models_ready: Vec::new(),
        active_jobs: 0,
        completed_jobs: 0,
        credits_earned: 0,
        last_heartbeat_at: now,
        created_at: now,
    };
    s.state.workers.insert(req.worker_id.clone(), rec);
    s.state
        .worker_ledgers
        .entry(req.worker_id.clone())
        .or_insert_with(|| WorkerResourceLedger::new(&req.worker_id, 2, req.max_memory_bytes.max(1 << 30)));
    s.record_audit(pool.id, None, "worker.enrolled", json!({"worker_id": req.worker_id}));
    let _ = s.save();
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "worker_id": req.worker_id,
            "pool_id": pool.id,
            "pool_slug": pool.slug,
            "worker_credential": raw_cred,
            "approved": !pool.contribution_policy.require_approval,
            "enrolled_at": now,
        })),
    ))
}

async fn coordinator_register_worker(
    State(state): State<LocalServerState>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let wid = body["worker_id"].as_str().unwrap_or_default().to_owned();
    if wid.is_empty() {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "worker_id required"}}))));
    }
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    if let Some(w) = s.state.workers.get_mut(&wid) {
        w.online = true;
        w.last_heartbeat_at = Utc::now();
    }
    Ok(Json(json!({"worker_id": wid, "registered": true})))
}

async fn coordinator_heartbeat(
    State(state): State<LocalServerState>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> StatusCode {
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    if let Some(w) = s.state.workers.get_mut(&id) {
        w.last_heartbeat_at = Utc::now();
        match body["state"].as_str() {
            Some("offline") => {
                w.online = false;
                w.state = CoarseWorkerState::Other;
            }
            Some("busy") => {
                w.online = true;
                w.state = CoarseWorkerState::Busy;
            }
            _ => {
                w.online = true;
                w.state = CoarseWorkerState::Available;
            }
        }
    }
    StatusCode::NO_CONTENT
}

/// Embedded WebSocket relay pairing worker <-> client sessions (same blind opaque frame relay!).
async fn coordinator_relay_session(
    State(state): State<LocalServerState>,
    Path(id): Path<String>,
    Query(params): Query<BTreeMap<String, String>>,
    ws: WebSocketUpgrade,
) -> Response {
    let role = params.get("role").map(String::as_str).unwrap_or("worker").to_owned();
    ws.on_upgrade(move |socket| async move {
        if role == "client" {
            let tx_opt = {
                let mut map = state.waiting_relays.lock().await;
                map.get_mut(&id).and_then(|q| q.pop())
            };
            if let Some(tx) = tx_opt {
                let _ = tx.send(socket).await;
            }
        } else {
            let (tx, mut rx) = mpsc::channel::<WebSocket>(1);
            {
                let mut map = state.waiting_relays.lock().await;
                map.entry(id.clone()).or_default().push(tx);
            }
            if let Some(peer) = rx.recv().await {
                bridge_websockets(socket, peer).await;
            }
        }
    })
}

async fn bridge_websockets(a: WebSocket, b: WebSocket) {
    let (mut a_tx, mut a_rx) = a.split();
    let (mut b_tx, mut b_rx) = b.split();
    let a_to_b = async {
        while let Some(Ok(msg)) = a_rx.next().await {
            if matches!(msg, Message::Close(_)) || b_tx.send(msg).await.is_err() {
                break;
            }
        }
    };
    let b_to_a = async {
        while let Some(Ok(msg)) = b_rx.next().await {
            if matches!(msg, Message::Close(_)) || a_tx.send(msg).await.is_err() {
                break;
            }
        }
    };
    tokio::select! {
        _ = a_to_b => {}
        _ = b_to_a => {}
    }
}

// ---------------------------------------------------------------------------
// API Tokens & Local Runtime Controls
// ---------------------------------------------------------------------------

async fn list_tokens(State(state): State<LocalServerState>, headers: HeaderMap) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let data: Vec<Value> = s
        .state
        .tokens
        .iter()
        .filter(|t| t.revoked_at.is_none())
        .map(|t| {
            json!({
                "token_id": t.id,
                "label": t.label,
                "pool_id": t.pool_id,
                "scopes": t.scopes,
                "created_at": t.created_at,
            })
        })
        .collect();
    Ok(Json(json!({ "data": data })))
}

#[derive(Deserialize)]
struct CreateTokenReq {
    label: String,
    #[serde(default)]
    scopes: Vec<String>,
    #[serde(default)]
    pool_slug: Option<String>,
    #[serde(default)]
    allowed_models: Vec<String>,
}

async fn create_token(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(body): Json<CreateTokenReq>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    let pool_id = body
        .pool_slug
        .as_deref()
        .and_then(|slug| s.pool_by_slug(slug).map(|p| p.id))
        .unwrap_or_else(|| s.default_owner().1);
    let scopes: BTreeSet<String> = if body.scopes.is_empty() {
        BTreeSet::from(["inference".into()])
    } else {
        body.scopes.into_iter().collect()
    };
    let allowed: BTreeSet<String> = body.allowed_models.into_iter().collect();
    let (tok, raw) = s
        .create_token(uid, pool_id, &body.label, scopes, allowed)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))))?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "token_id": tok.id,
            "token": raw,
            "label": tok.label,
            "pool_id": tok.pool_id,
            "scopes": tok.scopes,
        })),
    ))
}

async fn revoke_token(
    State(state): State<LocalServerState>,
    Path(id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<StatusCode, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = s.state.tokens.iter_mut().find(|t| t.id == id) {
        t.revoked_at = Some(Utc::now());
        let _ = s.save();
        return Ok(StatusCode::NO_CONTENT);
    }
    Err((StatusCode::NOT_FOUND, Json(json!({"error": {"message": "token not found"}}))))
}

async fn get_local_runtime(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let s = state.store.read().unwrap_or_else(|e| e.into_inner());
    let running = state.local_worker_running.load(std::sync::atomic::Ordering::Relaxed);
    let policy = s
        .state
        .workers
        .get(&state.local_worker_id)
        .map(|w| w.contribution_policy.clone())
        .unwrap_or_default();
    Ok(Json(json!({
        "worker_id": state.local_worker_id,
        "worker_running": running,
        "api_endpoint": format!("http://{}/v1", state.bind),
        "registry_dir": s.state.registry_dir,
        "network_mode": if policy.public_enabled { "Local + Public (opt-in)" } else { "Local" },
        "contribution_policy": policy,
    })))
}

#[derive(Deserialize)]
struct UpdateRuntimeReq {
    worker_running: Option<bool>,
}

async fn update_local_runtime(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(body): Json<UpdateRuntimeReq>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    if let Some(run) = body.worker_running {
        state.local_worker_running.store(run, std::sync::atomic::Ordering::Relaxed);
        let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = s.state.workers.get_mut(&state.local_worker_id) {
            w.online = run;
            w.state = if run { CoarseWorkerState::Available } else { CoarseWorkerState::Other };
            w.last_heartbeat_at = Utc::now();
        }
        let _ = s.save();
    }
    get_local_runtime(State(state), headers).await
}

async fn update_local_contribution(
    State(state): State<LocalServerState>,
    headers: HeaderMap,
    Json(policy): Json<ContributionPolicy>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let _uid = check_admin_access(&state, &headers)?;
    let mut s = state.store.write().unwrap_or_else(|e| e.into_inner());
    if let Some(w) = s.state.workers.get_mut(&state.local_worker_id) {
        w.contribution_policy = policy.clone();
    }
    let _ = s.save();
    Ok(Json(json!({"worker_id": state.local_worker_id, "contribution_policy": policy})))
}

// ---------------------------------------------------------------------------
// Embedded Shared Frontend Serving (SPA + static assets)
// ---------------------------------------------------------------------------

async fn serve_spa_index() -> Response {
    if let Some((mime, bytes)) = embedded_web::get_asset("/index.html") {
        let mut resp = Response::new(Body::from(bytes));
        resp.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
        return resp;
    }
    (StatusCode::SERVICE_UNAVAILABLE, "Embedded web UI missing").into_response()
}

async fn serve_embedded_frontend(uri: axum::http::Uri) -> Response {
    let path = uri.path();
    if let Some((mime, bytes)) = embedded_web::get_asset(path) {
        let mut resp = Response::new(Body::from(bytes));
        resp.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
        return resp;
    }
    // SPA history fallback for client-side routes (/dashboard, /pools/:slug/stats, etc.)
    serve_spa_index().await
}

/// Helper to build default serve options for `latent0` / `latent0 serve`.
pub fn default_serve_options(
    bind: &str,
    role: &str,
    registry_dir: Option<PathBuf>,
    no_worker: bool,
    desktop_mode: bool,
    headless: bool,
    allow_non_loopback: bool,
) -> Result<ServeOptions> {
    let bind_addr: SocketAddr = bind.parse().context("--bind must be HOST:PORT (e.g. 127.0.0.1:8080)")?;
    let role = ServeRole::parse(role)?;
    let registry_dir = resolve_registry_dir(registry_dir.as_deref());
    let state_path = latent0_sdk::config_dir().join("platform-state.json");
    Ok(ServeOptions {
        bind: bind_addr,
        role,
        registry_dir,
        state_path,
        start_local_worker: !no_worker,
        desktop_mode,
        headless,
        allow_non_loopback,
    })
}
