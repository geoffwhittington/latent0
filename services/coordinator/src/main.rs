mod cluster;
mod p2p_control;
mod residency_planner;
mod store;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use cluster::{Cluster, Route};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, watch, Mutex};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

#[derive(Parser)]
#[command(name = "latent0-coordinator", about = "Latent0 worker registry API")]
struct Args {
    #[arg(long, default_value = "127.0.0.1:8787")]
    bind: SocketAddr,
    #[arg(long, env = "LATENT0_COORDINATOR_TOKEN")]
    token: String,
    /// Permit a non-loopback HTTP bind. Put a TLS terminator in front of this listener.
    #[arg(long)]
    allow_non_loopback: bool,
    /// JSON registry snapshot. Defaults to .latent0-coordinator/workers.json.
    #[arg(
        long,
        env = "LATENT0_COORDINATOR_STATE",
        default_value = ".latent0-coordinator/workers.json"
    )]
    state_file: std::path::PathBuf,
    /// Cluster mode: comma-separated base URLs of every coordinator instance
    /// (`http://c1:8790,http://c2:8790`). Empty = single instance (no ownership checks).
    #[arg(long, env = "LATENT0_COORDINATOR_PEERS", default_value = "")]
    peers: String,
    /// This instance's own base URL; must be one of `--peers`.
    #[arg(long, env = "LATENT0_COORDINATOR_SELF")]
    self_url: Option<String>,
    /// Epoch of the configured peer set. Bump it on every membership change; instances adopt
    /// the highest-epoch view they see (also settable at runtime: POST /v1/cluster/view).
    #[arg(long, env = "LATENT0_COORDINATOR_EPOCH", default_value_t = 1)]
    epoch: u64,
    /// Ownership lease lifetime; also the peer-liveness window.
    #[arg(long, env = "LATENT0_COORDINATOR_LEASE_MS", default_value_t = 10_000)]
    lease_ms: u64,
    #[arg(long, env = "LATENT0_COORDINATOR_PROBE_MS", default_value_t = 1_000)]
    probe_ms: u64,
    /// After losing ownership of a worker, close its idle relays after this long.
    #[arg(long, env = "LATENT0_COORDINATOR_HANDOFF_GRACE_MS", default_value_t = 2_000)]
    handoff_grace_ms: u64,
    /// On SIGTERM, let paired (in-flight) sessions run this long before closing them.
    #[arg(long, env = "LATENT0_COORDINATOR_DRAIN_MS", default_value_t = 30_000)]
    drain_ms: u64,
    /// Optional UDP bind for built-in RFC 5389 STUN reflector (e.g. `0.0.0.0:3478`) enabling
    /// automatic NAT traversal & UDP hole punching between physical machines (0 B inference data).
    #[arg(long, env = "LATENT0_COORDINATOR_UDP_BIND")]
    udp_bind: Option<SocketAddr>,
    /// Minimum worker version allowed to receive workloads (e.g. `0.2.0`). Older workers get
    /// `426 Upgrade Required` with the active signed upgrade directive instead of workloads.
    #[arg(long, env = "LATENT0_COORDINATOR_MIN_WORKER_VERSION")]
    min_worker_version: Option<String>,
    /// Persistent JSON file for the adaptive residency planner's learned demand/seasonality state.
    /// Defaults to `planner-state.json` alongside `--state-file` so restarts never start from zero.
    #[arg(long, env = "LATENT0_PLANNER_STATE")]
    planner_state_file: Option<std::path::PathBuf>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct SignedArtifact {
    url: String,
    sha256: String,
    size_bytes: u64,
    signature: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct UpgradeDirective {
    version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min_version: Option<String>,
    #[serde(default)]
    artifacts: BTreeMap<String, SignedArtifact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    platform: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    signature: Option<String>,
    #[serde(default)]
    force: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    notes: Option<String>,
}

fn default_max_unavailable_percent() -> u8 {
    25
}
fn default_wave_interval_secs() -> u64 {
    10
}
fn default_promote_majority_percent() -> u8 {
    51
}
fn default_inflight_timeout_secs() -> u64 {
    120
}
fn default_true() -> bool {
    true
}

/// Workers seen within this window (or holding an active relay) count as connected capacity
/// during rolling upgrades.
const CONNECTED_WORKER_TTL_MS: u128 = 90_000;

#[derive(Clone, Debug, Deserialize, Serialize)]
struct RolloutConfig {
    /// Explicit cap on workers upgrading simultaneously. When unset, computed from
    /// `max_unavailable_percent` (at least 1, and always leaving >= 1 serving when >= 2 connected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_concurrent: Option<usize>,
    /// Maximum percentage of connected workers upgrading at the same time (1..=100, default 25).
    #[serde(default = "default_max_unavailable_percent")]
    max_unavailable_percent: u8,
    /// Minimum seconds between starting consecutive rollout waves (default 10; 0 allowed).
    #[serde(default = "default_wave_interval_secs")]
    wave_interval_secs: u64,
    /// Percentage of connected workers that must be live on the new version before it is
    /// automatically promoted to the default `min_version` (default 51 = strict majority > 50%).
    #[serde(default = "default_promote_majority_percent")]
    promote_majority_percent: u8,
    /// Seconds before an in-flight worker that failed to upgrade releases its slot so it cannot
    /// stall the rest of the rollout (default 120).
    #[serde(default = "default_inflight_timeout_secs")]
    inflight_timeout_secs: u64,
    /// Automatically promote `min_version` once majority of connected workers have upgraded (default true).
    #[serde(default = "default_true")]
    auto_promote_min_version: bool,
    /// Target `min_version` to enforce upon majority promotion (defaults to `directive.version`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target_min_version: Option<String>,
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            max_concurrent: None,
            max_unavailable_percent: default_max_unavailable_percent(),
            wave_interval_secs: default_wave_interval_secs(),
            promote_majority_percent: default_promote_majority_percent(),
            inflight_timeout_secs: default_inflight_timeout_secs(),
            auto_promote_min_version: true,
            target_min_version: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum RolloutPhase {
    Rolling,
    Promoted,
}

#[derive(Clone, Debug)]
struct RolloutState {
    directive: UpgradeDirective,
    config: RolloutConfig,
    target_min_version: String,
    phase: RolloutPhase,
    started_at_ms: u128,
    last_wave_at_ms: u128,
    promoted_at_ms: Option<u128>,
    wave_number: u32,
    in_flight: BTreeMap<String, u128>,
    deferred: BTreeSet<String>,
    require_relay_ready: bool,
}

#[derive(Clone, Debug, Serialize)]
struct RolloutStatus {
    phase: &'static str,
    min_version: Option<String>,
    target_version: Option<String>,
    target_min_version: Option<String>,
    connected_workers: usize,
    upgraded_ready_workers: usize,
    majority_needed: usize,
    promote_majority_percent: u8,
    wave_number: u32,
    in_flight_workers: Vec<String>,
    deferred_workers: Vec<String>,
    version_counts: BTreeMap<String, usize>,
    started_at_unix_ms: Option<u128>,
    promoted_at_unix_ms: Option<u128>,
}

#[derive(Clone, Debug, Deserialize)]
struct AdminUpgradeRequest {
    #[serde(flatten)]
    directive: UpgradeDirective,
    /// Optional target worker IDs (empty = broadcast fleet-wide).
    #[serde(default)]
    worker_ids: Vec<String>,
    /// Gradual wave-by-wave rollout configuration. Defaults to enabled on fleet-wide upgrades
    /// when `min_version` is omitted and `immediate` is false.
    #[serde(default)]
    rollout: Option<RolloutConfig>,
    /// Force immediate fleet-wide `min_version` enforcement instead of gradual rolling rollout.
    #[serde(default)]
    immediate: bool,
}

#[derive(Default)]
struct UpgradePolicyState {
    min_version: Option<String>,
    latest_directive: Option<UpgradeDirective>,
    per_worker_directive: BTreeMap<String, UpgradeDirective>,
    rollout: Option<RolloutState>,
}

fn parse_semver(v: &str) -> Option<(u64, u64, u64)> {
    let core = v.trim().trim_start_matches('v').split(['-', '+']).next()?;
    let mut it = core.split('.').map(|p| p.parse::<u64>().ok());
    let out = (it.next()??, it.next().unwrap_or(Some(0))?, it.next().unwrap_or(Some(0))?);
    if it.next().is_some() {
        return None;
    }
    Some(out)
}

fn version_from_caps(caps: &[String]) -> Option<String> {
    caps.iter()
        .find_map(|c| c.strip_prefix("version:"))
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn is_version_below(worker_ver: Option<&str>, min_ver: Option<&str>) -> bool {
    let Some(min_s) = min_ver.filter(|s| !s.trim().is_empty()) else {
        return false;
    };
    let Some(min_v) = parse_semver(min_s) else {
        return false;
    };
    if min_v == (0, 0, 0) {
        return false;
    }
    let Some(wv) = worker_ver.and_then(parse_semver) else {
        return true; // missing/unparseable version treated as outdated when min_version > 0.0.0
    };
    wv < min_v
}

fn directive_applies(dir: &UpgradeDirective, worker_ver: Option<&str>) -> bool {
    if dir.force {
        return true;
    }
    let Some(target) = parse_semver(&dir.version) else {
        return false;
    };
    match worker_ver.and_then(parse_semver) {
        Some(cur) => target > cur,
        None => true,
    }
}

type Waiting = BTreeMap<String, Vec<(u64, mpsc::Sender<WebSocket>)>>;

#[derive(Clone, Debug, Deserialize, Serialize)]
struct PunchOffer {
    session_id: String,
    worker_id: String,
    client_candidates: Vec<String>,
    punch_token_hex: String,
    conn_id: u64,
    #[serde(default)]
    created_at_ms: u128,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct PunchAnswer {
    session_id: String,
    worker_candidates: Vec<String>,
    #[serde(default)]
    created_at_ms: u128,
}

#[derive(Default)]
struct PunchBroker {
    offers_by_worker: BTreeMap<String, Vec<PunchOffer>>,
    worker_notify: BTreeMap<String, Arc<tokio::sync::Notify>>,
    answers_by_session: BTreeMap<String, PunchAnswer>,
    answer_notify: BTreeMap<String, Arc<tokio::sync::Notify>>,
}

/// Concurrent idle relays one worker may hold (its session capacity is its own policy;
/// this bounds coordinator state per worker).
const MAX_RELAY_SLOTS: usize = 16;

#[derive(Clone)]
struct AppState {
    token: Arc<String>,
    workers: Arc<RwLock<BTreeMap<String, WorkerRecord>>>,
    /// Idle relays per worker (a worker may keep up to MAX_RELAY_SLOTS open so it can
    /// serve several independent sessions concurrently).
    waiting_workers: Arc<Mutex<Waiting>>,
    /// One cancel sender per relay session, keyed by (worker id, relay id): a paired
    /// session keeps its own entry while the worker opens its next waiting relay.
    relay_cancellations: Arc<Mutex<BTreeMap<(String, u64), watch::Sender<bool>>>>,
    next_relay_id: Arc<AtomicU64>,
    store: Arc<dyn store::RegistryStore>,
    /// `None` = single-instance mode (today's behaviour, no ownership checks).
    cluster: Option<Arc<Cluster>>,
    /// `LATENT0_RELAY_TICKET_KEY`: when set, per-worker routes also accept a short-lived
    /// relay ticket (`latent0_proto::ticket`) scoped to one worker id and role.
    ticket_key: Option<Arc<Vec<u8>>>,
    /// Phase 4 strictly control-plane-only ExecutionPath planner (0 B inference payload!).
    p2p_control: Arc<p2p_control::P2pControlPlane>,
    /// Control-plane-only UDP hole-punch rendezvous broker (exchanges UDP candidates only).
    punch: Arc<Mutex<PunchBroker>>,
    /// Signed worker binary upgrade directives & minimum version gate.
    upgrade: Arc<RwLock<UpgradePolicyState>>,
    /// Adaptive, self-learning model & shard residency planner (persisted across restarts).
    planner: Arc<residency_planner::ResidencyPlanner>,
    /// Optional disk path for atomic `planner-state.json` persistence.
    planner_state_path: Arc<Option<std::path::PathBuf>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct WorkerRegistration {
    worker_id: String,
    public_key: String,
    platform: String,
    capabilities: Vec<String>,
    max_threads: u32,
    max_memory_bytes: u64,
    max_cache_bytes: u64,
    schedule: Vec<ScheduleWindow>,
    smart_mode: bool,
    endpoint_url: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ScheduleWindow {
    days: Vec<String>,
    start: String,
    end: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Heartbeat {
    state: WorkerState,
    threads_in_use: u32,
    memory_bytes: u64,
    cache_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    residency_shards: Option<Vec<residency_planner::ShardResidency>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum WorkerState {
    Registered,
    Available,
    Busy,
    Paused,
    Outdated,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct WorkerRecord {
    registration: WorkerRegistration,
    heartbeat: Heartbeat,
    relay_connected: bool,
    registered_at_unix_ms: u128,
    last_seen_unix_ms: u128,
    /// smoothed round trip coordinator <-> worker over an idle relay (WebSocket ping/pong,
    /// measured here, not reported by the worker): the scheduler's latency for "which worker is
    /// nearest to clients of this relay"
    #[serde(default)]
    relay_rtt_ms: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
struct ErrorBody {
    error: String,
}

#[derive(Clone, Debug, Serialize)]
struct Health {
    status: &'static str,
    api_version: &'static str,
}

type ApiError = (StatusCode, Json<ErrorBody>);

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        args.bind.ip().is_loopback() || args.allow_non_loopback,
        "refusing a non-loopback plain-HTTP bind without --allow-non-loopback (put TLS in front)"
    );
    anyhow::ensure!(
        !args.token.trim().is_empty(),
        "coordinator bearer token is required"
    );
    let store: Arc<dyn store::RegistryStore> = Arc::new(store::JsonFileStore::new(&args.state_file));
    let mut state = AppState::new(args.token.clone(), store)?;
    let planner_path = args.planner_state_file.clone().unwrap_or_else(|| {
        args.state_file
            .parent()
            .map(|p| p.join("planner-state.json"))
            .unwrap_or_else(|| std::path::PathBuf::from(".latent0-coordinator/planner-state.json"))
    });
    match state.planner.load_from_file(&planner_path) {
        Ok(true) => eprintln!(
            "Latent0 residency planner restored learned demand & seasonality from {}",
            planner_path.display()
        ),
        Ok(false) => {}
        Err(e) => eprintln!(
            "warning: failed to load planner state {}: {e}",
            planner_path.display()
        ),
    }
    state.planner_state_path = Arc::new(Some(planner_path));
    if let Some(min_v) = args.min_worker_version.clone().filter(|v| !v.trim().is_empty()) {
        state.upgrade.write().unwrap_or_else(|e| e.into_inner()).min_version = Some(min_v);
    }
    // Read from the environment only (never a CLI flag: argv is visible to other users).
    if let Ok(hex) = std::env::var("LATENT0_RELAY_TICKET_KEY") {
        let key = latent0_proto::ticket::key_from_hex(&hex)
            .map_err(|error| anyhow::anyhow!("LATENT0_RELAY_TICKET_KEY: {error}"))?;
        state.ticket_key = Some(Arc::new(key));
    }
    let peers = latent0_proto::cluster::parse_peer_list(&args.peers);
    if !peers.is_empty() {
        let self_url = args
            .self_url
            .clone()
            .ok_or_else(|| anyhow::anyhow!("LATENT0_COORDINATOR_SELF is required with peers"))?;
        let cluster = Cluster::new(cluster::ClusterConfig {
            self_url,
            view: cluster::View::new(args.epoch, &peers)?,
            token: args.token.clone(),
            lease_ttl: Duration::from_millis(args.lease_ms),
            probe_interval: Duration::from_millis(args.probe_ms),
            handoff_grace: Duration::from_millis(args.handoff_grace_ms),
            drain_timeout: Duration::from_millis(args.drain_ms),
        })?;
        state.cluster = Some(Arc::new(cluster));
        eprintln!(
            "Latent0 coordinator cluster mode: self {}, {} peers, epoch {}",
            state.cluster.as_ref().map(|c| c.self_url.as_str()).unwrap_or_default(),
            peers.len(),
            args.epoch
        );
    }
    let maintenance = state.cluster.is_some().then(|| spawn_cluster_tasks(state.clone()));
    let rollout_task = {
        let rollout_state = state.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(1));
            loop {
                ticker.tick().await;
                let rolling = rollout_state
                    .upgrade
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .rollout
                    .as_ref()
                    .is_some_and(|r| r.phase == RolloutPhase::Rolling);
                if rolling {
                    let _ = reconcile_rollout(&rollout_state).await;
                }
            }
        })
    };
    let planner_task = {
        let p_state = state.clone();
        let tick_s: u64 = std::env::var("LATENT0_PLANNER_TICK_S")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15)
            .clamp(2, 300);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(tick_s));
            let mut ticks = 0u64;
            loop {
                ticker.tick().await;
                let now_ms_val = now_ms();
                let now_s = (now_ms_val / 1000) as u64;
                let active_ids: std::collections::HashSet<String> = {
                    let workers = p_state.workers.read().unwrap_or_else(|e| e.into_inner());
                    workers
                        .iter()
                        .filter(|(_, r)| now_ms_val.saturating_sub(r.last_seen_unix_ms) <= 60_000)
                        .map(|(id, _)| id.clone())
                        .collect()
                };
                p_state.planner.prune_stale_workers(&active_ids);
                let _ = p_state.planner.plan_tick(now_s);
                ticks += 1;
                if ticks % 4 == 0 {
                    if let Some(ref p) = *p_state.planner_state_path {
                        let _ = p_state.planner.save_to_file(p, now_s);
                    }
                }
            }
        })
    };
    let stun_task = if let Some(udp_addr) = args.udp_bind {
        let udp = tokio::net::UdpSocket::bind(udp_addr).await?;
        eprintln!(
            "Latent0 coordinator STUN UDP reflector listening on {} (authenticated: Latent0 worker/client tickets only; unauthenticated packets silently dropped)",
            udp.local_addr()?
        );
        let stun_token = state.token.clone();
        let stun_ticket_key = state.ticket_key.clone();
        let auth_check = move |tok: &str| -> bool {
            if !stun_token.is_empty() && constant_time_eq(tok.as_bytes(), stun_token.as_bytes()) {
                return true;
            }
            if let Some(key) = stun_ticket_key.as_ref() {
                return latent0_proto::ticket::verify_any(key, tok, "worker").is_ok()
                    || latent0_proto::ticket::verify_any(key, tok, "client").is_ok();
            }
            false
        };
        Some(tokio::spawn(latent0_proto::nat::serve_stun_udp_authenticated(udp, auth_check)))
    } else {
        None
    };
    let app = build_app(state.clone())
        .layer(RequestBodyLimitLayer::new(64 * 1024))
        .layer(TraceLayer::new_for_http());
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    eprintln!(
        "Latent0 coordinator API listening on {}",
        listener.local_addr()?
    );
    // Relay rounds and SSE deltas are small latency-bound frames: disable Nagle.
    let listener = axum::serve::ListenerExt::tap_io(listener, |tcp: &mut tokio::net::TcpStream| {
        let _ = tcp.set_nodelay(true);
    });
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown(state))
        .await?;
    if let Some(task) = maintenance {
        task.abort();
    }
    rollout_task.abort();
    planner_task.abort();
    if let Some(task) = stun_task {
        task.abort();
    }
    Ok(())
}

impl AppState {
    fn new(token: String, store: Arc<dyn store::RegistryStore>) -> anyhow::Result<Self> {
        let workers = store.load()?;
        let p2p_control = Arc::new(p2p_control::P2pControlPlane::new(&token));
        let planner = Arc::new(residency_planner::ResidencyPlanner::default());
        for (model_id, backend) in [
            ("HuggingFaceTB/SmolLM2-135M-Instruct", "ss-cpu"),
            ("HuggingFaceTB/SmolLM2-360M-Instruct", "ss-cpu"),
            ("Qwen/Qwen2.5-1.5B-Instruct", "ss-cpu"),
            ("Qwen/Qwen2.5-7B-Instruct", "ss-unfused"),
            ("Qwen/Qwen2.5-32B-Instruct", "ss-unfused"),
            ("Qwen/Qwen2.5-72B-Instruct", "ss-unfused"),
        ] {
            planner.register_model(residency_planner::ModelProfile::default_for(model_id, backend));
        }
        // Hydrate planner ONLY with recently active worker records (not stale offline ghosts)
        let hydrate_cutoff = now_ms().saturating_sub(120_000);
        for rec in workers.values() {
            if rec.last_seen_unix_ms >= hydrate_cutoff {
                planner.upsert_worker(planner_worker_from_record(rec));
            }
        }
        Ok(Self {
            token: Arc::new(token),
            workers: Arc::new(RwLock::new(workers)),
            waiting_workers: Arc::new(Mutex::new(BTreeMap::new())),
            relay_cancellations: Arc::new(Mutex::new(BTreeMap::new())),
            next_relay_id: Arc::new(AtomicU64::new(1)),
            store,
            cluster: None,
            ticket_key: None,
            p2p_control,
            punch: Arc::new(Mutex::new(PunchBroker::default())),
            upgrade: Arc::new(RwLock::new(UpgradePolicyState::default())),
            planner,
            planner_state_path: Arc::new(None),
        })
    }

    fn peer_client(&self) -> Option<(Arc<Cluster>, Arc<cluster::PeerClient>)> {
        let cluster = self.cluster.clone()?;
        let client = cluster::PeerClient::new(&cluster.token, cluster.probe_interval.max(Duration::from_millis(500)));
        Some((cluster, Arc::new(client)))
    }
}

fn build_app(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/workers", get(list_workers))
        .route("/v1/workers/register", post(register_worker))
        .route(
            "/v1/workers/{id}",
            get(get_worker).delete(deregister_worker),
        )
        .route("/v1/workers/{id}/heartbeat", post(heartbeat))
        .route("/v1/workers/{id}/session", get(worker_session))
        .route("/v1/workers/{id}/verify-ticket", post(verify_client_ticket))
        .route("/v1/cluster/state", get(cluster_state))
        .route("/v1/cluster/view", post(cluster_view))
        .route("/v1/cluster/replica", post(cluster_replica))
        // Phase 4 strictly control-plane-only ExecutionPath endpoints (0 B inference payload!)
        .route("/v1/p2p/workers", get(p2p_list_workers))
        .route("/v1/p2p/workers/register", post(p2p_register_worker))
        .route("/v1/paths/plan", post(p2p_plan_path))
        .route("/v1/paths/renew", post(p2p_renew_path))
        .route("/v1/paths/failover", post(p2p_failover_path))
        .route("/v1/paths/{id}/cancel", post(p2p_cancel_path))
        .route("/v1/paths/stats", get(p2p_stats))
        // Control-plane-only UDP NAT hole-punch signaling (zero inference payload)
        .route("/v1/p2p/punch/offer", post(p2p_punch_offer))
        .route("/v1/p2p/punch/poll/{worker_id}", get(p2p_punch_poll))
        .route("/v1/p2p/punch/answer/{session_id}", post(p2p_punch_answer_post).get(p2p_punch_answer_get))
        // Signed worker binary upgrade control plane
        .route("/v1/admin/upgrade", post(admin_set_upgrade))
        .route("/v1/upgrade/latest", get(get_latest_upgrade))
        .route("/v1/upgrade/status", get(get_upgrade_status))
        .route("/v1/workers/{id}/upgrade", get(get_worker_upgrade))
        // Adaptive, self-learning model & shard residency planner control plane
        .route("/v1/planner/demand", post(planner_record_demand))
        .route("/v1/planner/worker-state", post(planner_update_worker_state))
        .route("/v1/planner/models", post(planner_register_model))
        .route("/v1/planner/tick", post(planner_run_tick))
        .route("/v1/planner/dashboard", get(planner_dashboard))
        .route("/v1/planner/export", get(planner_export))
        .route("/v1/planner/actions/{id}", get(planner_worker_actions))
        .route("/v1/planner/actions/{id}/ack", post(planner_ack_action))
        .with_state(state)
}

/// Single instance: stop on Ctrl-C as before. Cluster mode: on SIGTERM / Ctrl-C, drain
/// (advertise `draining`, hand every worker to the live peers, close idle relays after the
/// handoff grace, let paired sessions run up to the drain timeout), then stop.
async fn shutdown(state: AppState) {
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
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
    if let Some(cluster) = &state.cluster {
        eprintln!("coordinator draining (timeout {:?})", cluster.drain_timeout);
        drain(&state, cluster).await;
    }
    if let Some(ref p) = *state.planner_state_path {
        let now_s = (now_ms() / 1000) as u64;
        if let Err(e) = state.planner.save_to_file(p, now_s) {
            eprintln!("warning: failed to persist planner state on shutdown: {e}");
        }
    }
}

/// Runs a drain to completion: returns when no relay (idle or paired) is left, or after
/// the drain timeout with everything left force-closed. The maintenance task does the
/// per-worker handoff (it sees `draining` and stops owning every id).
async fn drain(state: &AppState, cluster: &Cluster) {
    cluster.begin_drain();
    loop {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if state.relay_cancellations.lock().await.is_empty() {
            return;
        }
        if cluster.drain_expired() {
            let mut cancellations = state.relay_cancellations.lock().await;
            for (_, cancel) in std::mem::take(&mut *cancellations) {
                let _ = cancel.send(true);
            }
            return;
        }
    }
}

/// Probes peers (adopting newer views), renews or revokes leases, and closes the idle
/// relays of workers this instance no longer owns so they reconnect to the new owner.
fn spawn_cluster_tasks(state: AppState) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let Some((cluster, client)) = state.peer_client() else { return };
        let mut interval = tokio::time::interval(cluster.probe_interval);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            interval.tick().await;
            let probes: Vec<_> = cluster
                .probe_targets()
                .into_iter()
                .map(|peer| {
                    let client = Arc::clone(&client);
                    tokio::task::spawn_blocking(move || {
                        let state = client.get_json::<cluster::PeerState>(&peer, "/v1/cluster/state");
                        (peer, state)
                    })
                })
                .collect();
            for probe in probes {
                if let Ok((peer, peer_state)) = probe.await {
                    cluster.observe(&peer, peer_state);
                }
            }
            let idle: BTreeSet<String> = state.waiting_workers.lock().await.keys().cloned().collect();
            for id in cluster.maintain(&idle) {
                close_idle_relays(&state, &id).await;
            }
        }
    })
}

/// Closes the idle (unpaired) relays of `id`; paired sessions are untouched.
async fn close_idle_relays(state: &AppState, id: &str) {
    let relays: Vec<u64> = state
        .waiting_workers
        .lock()
        .await
        .remove(id)
        .map(|slots| slots.into_iter().map(|(relay, _)| relay).collect())
        .unwrap_or_default();
    let mut cancellations = state.relay_cancellations.lock().await;
    for relay in relays {
        if let Some(cancel) = cancellations.remove(&(id.to_owned(), relay)) {
            let _ = cancel.send(true);
        }
    }
    drop(cancellations);
    set_relay_connected(&state.workers, id, false);
}

async fn health() -> Json<Health> {
    Json(Health {
        status: "ok",
        api_version: "v1",
    })
}

async fn p2p_register_worker(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(desc): Json<latent0_proto::execution_path::P2pWorkerDescriptor>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !authorized(&headers, &state) {
        return Err((StatusCode::UNAUTHORIZED, Json(ErrorBody { error: "unauthorized".into() })));
    }
    let id = desc.worker_id.clone();
    state.p2p_control.register_worker(desc);
    Ok(Json(serde_json::json!({"registered": true, "worker_id": id})))
}

async fn p2p_list_workers(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !authorized(&headers, &state) {
        return Err((StatusCode::UNAUTHORIZED, Json(ErrorBody { error: "unauthorized".into() })));
    }
    Ok(Json(serde_json::json!({"data": state.p2p_control.list_workers()})))
}

async fn p2p_plan_path(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<latent0_proto::execution_path::PlanPathRequest>,
) -> Result<Json<latent0_proto::execution_path::PlanPathResponse>, ApiError> {
    if !authorized(&headers, &state) {
        return Err((StatusCode::UNAUTHORIZED, Json(ErrorBody { error: "unauthorized".into() })));
    }
    state
        .p2p_control
        .plan_path(&req)
        .map(Json)
        .map_err(|e| (StatusCode::CONFLICT, Json(ErrorBody { error: e })))
}

async fn p2p_renew_path(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<latent0_proto::execution_path::RenewWindowRequest>,
) -> Result<Json<latent0_proto::execution_path::RenewWindowResponse>, ApiError> {
    if !authorized(&headers, &state) {
        return Err((StatusCode::UNAUTHORIZED, Json(ErrorBody { error: "unauthorized".into() })));
    }
    state
        .p2p_control
        .renew_window(&req)
        .map(Json)
        .map_err(|e| (StatusCode::CONFLICT, Json(ErrorBody { error: e })))
}

async fn p2p_failover_path(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<latent0_proto::execution_path::FailoverRequest>,
) -> Result<Json<latent0_proto::execution_path::FailoverResponse>, ApiError> {
    if !authorized(&headers, &state) {
        return Err((StatusCode::UNAUTHORIZED, Json(ErrorBody { error: "unauthorized".into() })));
    }
    state
        .p2p_control
        .failover(&req)
        .map(Json)
        .map_err(|e| (StatusCode::CONFLICT, Json(ErrorBody { error: e })))
}

async fn p2p_cancel_path(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !authorized(&headers, &state) {
        return Err((StatusCode::UNAUTHORIZED, Json(ErrorBody { error: "unauthorized".into() })));
    }
    state
        .p2p_control
        .cancel_path(&id)
        .map(|_| Json(serde_json::json!({"path_id": id, "cancelled": true})))
        .map_err(|e| (StatusCode::NOT_FOUND, Json(ErrorBody { error: e })))
}

async fn p2p_stats(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<latent0_proto::execution_path::ControlPlaneStats>, ApiError> {
    if !authorized(&headers, &state) {
        return Err((StatusCode::UNAUTHORIZED, Json(ErrorBody { error: "unauthorized".into() })));
    }
    Ok(Json(state.p2p_control.stats()))
}

// =========================================================================
// Control-plane-only UDP NAT Hole-Punch Signaling (0 B inference payload!)
// =========================================================================

fn prune_punch_broker(broker: &mut PunchBroker, now: u128) {
    const TTL_MS: u128 = 20_000;
    for offers in broker.offers_by_worker.values_mut() {
        offers.retain(|o| now.saturating_sub(o.created_at_ms) <= TTL_MS);
    }
    broker.offers_by_worker.retain(|_, v| !v.is_empty());
    broker
        .answers_by_session
        .retain(|_, a| now.saturating_sub(a.created_at_ms) <= TTL_MS);
    if broker.answer_notify.len() > 512 {
        broker.answer_notify.clear();
    }
}

fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

async fn p2p_punch_offer(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut offer): Json<PunchOffer>,
) -> Result<StatusCode, ApiError> {
    if offer.worker_id.is_empty()
        || offer.session_id.is_empty()
        || offer.session_id.len() > 128
        || offer.punch_token_hex.len() != 32
        || offer.client_candidates.is_empty()
        || offer.client_candidates.len() > 8
    {
        return Err(error(StatusCode::BAD_REQUEST, "invalid punch offer"));
    }
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &offer.worker_id, "client") {
        return Err(unauthorized());
    }
    let now = unix_ms();
    offer.created_at_ms = now;
    let notify = {
        let mut broker = state.punch.lock().await;
        prune_punch_broker(&mut broker, now);
        let q = broker.offers_by_worker.entry(offer.worker_id.clone()).or_default();
        if q.len() >= 16 {
            q.remove(0);
        }
        let wid = offer.worker_id.clone();
        q.push(offer);
        broker
            .worker_notify
            .entry(wid)
            .or_insert_with(|| Arc::new(tokio::sync::Notify::new()))
            .clone()
    };
    notify.notify_one();
    Ok(StatusCode::ACCEPTED)
}

async fn p2p_punch_poll(
    State(state): State<AppState>,
    Path(worker_id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &worker_id, "worker") {
        return Err(unauthorized());
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let notify = {
            let mut broker = state.punch.lock().await;
            prune_punch_broker(&mut broker, unix_ms());
            if let Some(q) = broker.offers_by_worker.get_mut(&worker_id) {
                if !q.is_empty() {
                    let offer = q.remove(0);
                    return Ok((StatusCode::OK, Json(offer)).into_response());
                }
            }
            broker
                .worker_notify
                .entry(worker_id.clone())
                .or_insert_with(|| Arc::new(tokio::sync::Notify::new()))
                .clone()
        };
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        if rem.is_zero() {
            return Ok(StatusCode::NO_CONTENT.into_response());
        }
        if tokio::time::timeout(rem, notify.notified()).await.is_err() {
            return Ok(StatusCode::NO_CONTENT.into_response());
        }
    }
}

async fn p2p_punch_answer_post(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
    Json(mut ans): Json<PunchAnswer>,
) -> Result<StatusCode, ApiError> {
    if session_id.is_empty()
        || session_id.len() > 128
        || ans.worker_candidates.is_empty()
        || ans.worker_candidates.len() > 8
    {
        return Err(error(StatusCode::BAD_REQUEST, "invalid punch answer"));
    }
    // Accept master token or any valid worker ticket
    let ok_auth = authorized(&headers, &state)
        || state
            .ticket_key
            .as_ref()
            .and_then(|k| {
                let raw = headers.get("authorization")?.to_str().ok()?.strip_prefix("Bearer ")?;
                latent0_proto::ticket::verify_any(k, raw, "worker").ok()
            })
            .is_some();
    if !ok_auth {
        return Err(unauthorized());
    }
    let now = unix_ms();
    ans.session_id = session_id.clone();
    ans.created_at_ms = now;
    let notify = {
        let mut broker = state.punch.lock().await;
        prune_punch_broker(&mut broker, now);
        broker.answers_by_session.insert(session_id.clone(), ans);
        broker
            .answer_notify
            .entry(session_id)
            .or_insert_with(|| Arc::new(tokio::sync::Notify::new()))
            .clone()
    };
    notify.notify_waiters();
    Ok(StatusCode::ACCEPTED)
}

async fn p2p_punch_answer_get(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let ok_auth = authorized(&headers, &state)
        || state
            .ticket_key
            .as_ref()
            .and_then(|k| {
                let raw = headers.get("authorization")?.to_str().ok()?.strip_prefix("Bearer ")?;
                latent0_proto::ticket::verify_any(k, raw, "client").ok()
            })
            .is_some();
    if !ok_auth {
        return Err(unauthorized());
    }
    let deadline = tokio::time::Instant::now() + Duration::from_millis(3000);
    loop {
        let notify = {
            let mut broker = state.punch.lock().await;
            if let Some(ans) = broker.answers_by_session.remove(&session_id) {
                broker.answer_notify.remove(&session_id);
                return Ok((StatusCode::OK, Json(ans)).into_response());
            }
            broker
                .answer_notify
                .entry(session_id.clone())
                .or_insert_with(|| Arc::new(tokio::sync::Notify::new()))
                .clone()
        };
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        if rem.is_zero() {
            return Ok(StatusCode::NO_CONTENT.into_response());
        }
        if tokio::time::timeout(rem, notify.notified()).await.is_err() {
            return Ok(StatusCode::NO_CONTENT.into_response());
        }
    }
}

fn authorized(headers: &HeaderMap, state: &AppState) -> bool {
    let expected = format!("Bearer {}", state.token);
    headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| constant_time_eq(value.as_bytes(), expected.as_bytes()))
}

/// A relay ticket in `Authorization: Bearer l0t1....`, valid for exactly this worker id
/// and role. Where tickets are accepted (the master token works everywhere):
/// * role `worker` for W: `POST /v1/workers/register` with body worker_id W,
///   `POST /v1/workers/W/heartbeat`, and `/v1/workers/W/session` as role worker;
/// * role `client` for W: `/v1/workers/W/session` as role client only.
///
/// Listing, get, delete and the cluster routes stay master-token only. The ticket is never
/// logged (the trace layer records method and URI, not headers).
fn ticket_authorized(headers: &HeaderMap, state: &AppState, worker_id: &str, role: &str) -> bool {
    let Some(key) = &state.ticket_key else { return false };
    if role != "worker" && role != "client" {
        return false;
    }
    let Some(ticket) = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .filter(|value| latent0_proto::ticket::is_ticket(value))
    else {
        return false;
    };
    latent0_proto::ticket::verify_ticket(key, ticket, worker_id, role, latent0_proto::ticket::now_unix())
        .is_ok()
}

#[derive(Deserialize)]
struct VerifyTicket {
    ticket: String,
}

/// `POST /v1/workers/{id}/verify-ticket`: a worker serving a DIRECT link (no relay) asks whether
/// the ticket a client presented is a valid client ticket for this worker (or the operator's
/// master token on self-hosted networks). The caller authenticates as the worker itself.
/// Stateless (the HMAC key is shared by all instances), so no cluster redirect.
async fn verify_client_ticket(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<VerifyTicket>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &id, "worker") {
        return Err(unauthorized());
    }
    let master_ok = !state.token.is_empty() && constant_time_eq(body.ticket.as_bytes(), state.token.as_bytes());
    let ticket_ok = state.ticket_key.as_ref().is_some_and(|key| {
        latent0_proto::ticket::is_ticket(&body.ticket)
            && latent0_proto::ticket::verify_ticket(key, &body.ticket, &id, "client", latent0_proto::ticket::now_unix()).is_ok()
    });
    if master_ok || ticket_ok {
        Ok(Json(serde_json::json!({"valid": true})))
    } else {
        Err(error(StatusCode::FORBIDDEN, "ticket is not valid for this worker"))
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut difference = left.len() ^ right.len();
    for index in 0..left.len().max(right.len()) {
        difference |= usize::from(
            left.get(index).copied().unwrap_or(0) ^ right.get(index).copied().unwrap_or(0),
        );
    }
    difference == 0
}

fn error(status: StatusCode, message: &str) -> ApiError {
    (
        status,
        Json(ErrorBody {
            error: message.into(),
        }),
    )
}

fn unauthorized() -> ApiError {
    error(StatusCode::UNAUTHORIZED, "unauthorized")
}

fn invalid(message: &str) -> ApiError {
    error(StatusCode::BAD_REQUEST, message)
}

fn not_found(message: &str) -> ApiError {
    error(StatusCode::NOT_FOUND, message)
}

fn persistence_error(_: anyhow::Error) -> ApiError {
    error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "coordinator registry persistence failed",
    )
}

fn is_peer_request(headers: &HeaderMap) -> bool {
    headers.contains_key(cluster::PEER_HEADER)
}

/// Cluster routing for a per-worker request. `Ok(None)`: serve locally. `Ok(Some(..))`:
/// answer with this response: a redirect to the owner, or 503 + Retry-After (no quorum,
/// handoff fence, no lease). `Err`: 508 (redirect loop).
///
/// Redirects are `307 Temporary Redirect` for both plain HTTP and WebSocket upgrades: 307
/// keeps the method and body (POST register/heartbeat), it is answered before the upgrade
/// so no socket is held, and generic HTTP tooling and proxies understand it. Browsers'
/// WebSocket API does not follow redirects, but no browser talks to the relay. The owner is
/// also named in `x-latent0-owner`. WebSocket redirects carry a ws/wss Location.
fn cluster_route(
    state: &AppState,
    headers: &HeaderMap,
    route: Route,
    path: &str,
    websocket: bool,
) -> Result<Option<Response>, ApiError> {
    let Some(cluster) = &state.cluster else { return Ok(None) };
    // the redirect Location is built from the decoded worker id: only plain ids may be routed
    // (review 2026-11-20: `x%3F` would otherwise change the route on the owner)
    if !path.bytes().all(|b| b.is_ascii_alphanumeric() || b"/-_.".contains(&b)) {
        return Err(error(StatusCode::BAD_REQUEST, "invalid worker id"));
    }
    match route {
        Route::Local => Ok(None),
        Route::Unavailable(reason) => {
            // retryable: the worker's / client's backoff path tries again
            let mut response = error(StatusCode::SERVICE_UNAVAILABLE, reason).into_response();
            response
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, HeaderValue::from_static("1"));
            Ok(Some(response))
        }
        Route::Redirect(owner) => {
            let hops = headers
                .get(cluster::REDIRECT_HOPS_HEADER)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(0);
            if hops >= cluster::MAX_REDIRECT_HOPS {
                return Err(error(
                    StatusCode::LOOP_DETECTED,
                    "coordinator instances disagree about the owner of this worker",
                ));
            }
            let location = if websocket {
                owner
                    .replacen("https://", "wss://", 1)
                    .replacen("http://", "ws://", 1)
            } else {
                owner.clone()
            } + path;
            let mut response = StatusCode::TEMPORARY_REDIRECT.into_response();
            let headers = response.headers_mut();
            if let Ok(value) = HeaderValue::from_str(&location) {
                headers.insert(axum::http::header::LOCATION, value);
            }
            if let Ok(value) = HeaderValue::from_str(&owner) {
                headers.insert(cluster::OWNER_HEADER, value);
            }
            headers.insert(cluster::EPOCH_HEADER, HeaderValue::from(cluster.epoch()));
            Ok(Some(response))
        }
    }
}

fn minute_of_day(value: &str) -> Option<u16> {
    let mut parts = value.split(':');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(hour), Some(minute), None) => {
            let (hour, minute) = (hour.parse::<u8>().ok()?, minute.parse::<u8>().ok()?);
            (hour < 24 && minute < 60).then_some(hour as u16 * 60 + minute as u16)
        }
        _ => None,
    }
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

/// Process/relay state that is stale once it leaves the instance that observed it (after a
/// restart, or in a record replicated to a peer).
fn reset_transient(worker: &mut WorkerRecord) {
    worker.relay_connected = false;
    worker.heartbeat.state = WorkerState::Registered;
    worker.heartbeat.threads_in_use = 0;
    worker.heartbeat.memory_bytes = 0;
    worker.heartbeat.cache_bytes = 0;
}

fn valid_worker_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

fn valid_registration(registration: &WorkerRegistration) -> bool {
    !(!valid_worker_id(&registration.worker_id)
        || registration.public_key.len() != 64
        || !registration
            .public_key
            .bytes()
            .all(|b| b.is_ascii_hexdigit())
        || registration.platform.is_empty()
        || !(registration.endpoint_url.starts_with("ws://")
            || registration.endpoint_url.starts_with("wss://"))
        || registration.endpoint_url[registration.endpoint_url.find("://").unwrap_or(0) + 3..]
            .split('/')
            .next()
            .unwrap_or_default()
            .is_empty()
        || registration.max_threads == 0
        || registration.max_memory_bytes == 0
        || registration.max_cache_bytes == 0
        || registration.capabilities.len() > 64
        || registration.schedule.len() > 64
        || registration.schedule.iter().any(|window| {
            window.days.is_empty()
                || window.days.iter().any(|day| {
                    !["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].contains(&day.as_str())
                })
                || minute_of_day(&window.start).is_none()
                || minute_of_day(&window.end).is_none()
                || minute_of_day(&window.start) >= minute_of_day(&window.end)
        }))
}

/// Cluster mode: makes sure the local registry has `id`, pulling the record from a live
/// peer if this instance became the owner after the worker registered elsewhere.
async fn ensure_record(state: &AppState, id: &str) -> bool {
    if state
        .workers
        .read()
        .unwrap_or_else(|error| error.into_inner())
        .contains_key(id)
    {
        return true;
    }
    let Some((cluster, client)) = state.peer_client() else { return false };
    if !valid_worker_id(id) {
        return false;
    }
    let path = format!("/v1/workers/{id}");
    for peer in cluster.live_peers() {
        let client = Arc::clone(&client);
        let path = path.clone();
        let fetched = tokio::task::spawn_blocking(move || client.get_json::<WorkerRecord>(&peer, &path))
            .await
            .ok()
            .flatten();
        if let Some(record) = fetched {
            if record.registration.worker_id == id && valid_registration(&record.registration) {
                let _ = store_replica(state, record);
                return true;
            }
        }
    }
    false
}

/// Inserts a record received from a peer (never overriding a pinned key; keeps local live
/// state if the record already exists).
fn store_replica(state: &AppState, mut record: WorkerRecord) -> Result<(), ApiError> {
    let mut workers = state
        .workers
        .write()
        .unwrap_or_else(|error| error.into_inner());
    let id = record.registration.worker_id.clone();
    let mut updated = workers.clone();
    match updated.get_mut(&id) {
        Some(existing) if existing.registration.public_key != record.registration.public_key => {
            return Err(error(StatusCode::CONFLICT, "worker id is already pinned to another key"));
        }
        Some(existing) => existing.registration = record.registration,
        None => {
            reset_transient(&mut record);
            updated.insert(id, record);
        }
    }
    state.store.save(&updated).map_err(persistence_error)?;
    *workers = updated;
    Ok(())
}

/// Best-effort background fan-out of a registry change to every live peer.
fn fan_out(state: &AppState, method: &'static str, path: String, body: Option<serde_json::Value>) {
    let Some((cluster, client)) = state.peer_client() else { return };
    for peer in cluster.live_peers() {
        let client = Arc::clone(&client);
        let path = path.clone();
        let body = body.clone();
        tokio::task::spawn_blocking(move || match body {
            Some(body) => client.send_json(method, &peer, &path, &body),
            None => client.delete(&peer, &path),
        });
    }
}

fn upgrade_required_response(reason: impl Into<String>, min_version: Option<String>, directive: Option<UpgradeDirective>) -> Response {
    (
        StatusCode::UPGRADE_REQUIRED,
        Json(serde_json::json!({
            "error": reason.into(),
            "min_version": min_version,
            "upgrade": directive,
        })),
    )
        .into_response()
}

fn is_version_at_least(worker_ver: Option<&str>, target_ver: &str) -> bool {
    let Some(tv) = parse_semver(target_ver) else {
        return false;
    };
    let Some(wv) = worker_ver.and_then(parse_semver) else {
        return false;
    };
    wv >= tv
}

fn majority_needed(connected: usize, promote_majority_percent: u8) -> usize {
    if connected == 0 {
        return 0;
    }
    let pct = promote_majority_percent.clamp(1, 100) as usize;
    ((connected * pct) + 99) / 100
}

fn active_upgrade_for(state: &AppState, worker_id: &str, worker_ver: Option<&str>) -> (bool, Option<String>, Option<UpgradeDirective>) {
    let pol = state.upgrade.read().unwrap_or_else(|e| e.into_inner());
    let outdated = is_version_below(worker_ver, pol.min_version.as_deref());
    if let Some(dir) = pol.per_worker_directive.get(worker_id) {
        let dir = (directive_applies(dir, worker_ver) || outdated).then(|| dir.clone());
        return (outdated, pol.min_version.clone(), dir);
    }
    if let Some(rollout) = pol.rollout.as_ref() {
        if rollout.phase == RolloutPhase::Rolling {
            let selected = rollout.in_flight.contains_key(worker_id) || outdated;
            let dir = if selected && (directive_applies(&rollout.directive, worker_ver) || outdated) {
                Some(rollout.directive.clone())
            } else {
                None
            };
            return (outdated, pol.min_version.clone(), dir);
        }
    }
    let dir = pol
        .latest_directive
        .as_ref()
        .filter(|d| directive_applies(d, worker_ver) || outdated)
        .cloned();
    (outdated, pol.min_version.clone(), dir)
}

async fn evict_idle_relays_for_worker(state: &AppState, worker_id: &str) -> usize {
    let relay_ids: Vec<u64> = {
        let mut waiting = state.waiting_workers.lock().await;
        waiting
            .remove(worker_id)
            .map(|slots| slots.into_iter().map(|(rid, _)| rid).collect())
            .unwrap_or_default()
    };
    let mut evicted = 0usize;
    for rid in relay_ids {
        if let Some(cancel) = remove_cancel_session(&state.relay_cancellations, worker_id, rid).await {
            let _ = cancel.send(true);
            evicted += 1;
        }
    }
    set_relay_connected(&state.workers, worker_id, false);
    evicted
}

/// Mark every registered worker below `active_min` as `WorkerState::Outdated` and evict its idle
/// relays so it stops receiving workloads and gets `426 Upgrade Required` on next contact.
async fn enforce_min_version(state: &AppState, active_min: Option<&str>) -> (Vec<String>, usize) {
    let Some(min_s) = active_min.filter(|s| !s.trim().is_empty()) else {
        return (Vec::new(), 0);
    };
    let outdated_ids: Vec<String> = {
        let mut workers = state.workers.write().unwrap_or_else(|e| e.into_inner());
        let mut ids = Vec::new();
        for (wid, rec) in workers.iter_mut() {
            let wv = version_from_caps(&rec.registration.capabilities);
            if is_version_below(wv.as_deref(), Some(min_s)) {
                rec.heartbeat.state = WorkerState::Outdated;
                ids.push(wid.clone());
            }
        }
        if !ids.is_empty() {
            let _ = state.store.save(&workers);
        }
        ids
    };
    let mut evicted_relays = 0usize;
    for wid in &outdated_ids {
        evicted_relays += evict_idle_relays_for_worker(state, wid).await;
    }
    (outdated_ids, evicted_relays)
}

#[derive(Clone)]
struct ActiveWorkerSnap {
    id: String,
    version: Option<String>,
    relay_connected: bool,
    state: WorkerState,
    auto_upgrade_disabled: bool,
}

fn snapshot_active_workers(state: &AppState, now: u128) -> (Vec<ActiveWorkerSnap>, BTreeMap<String, usize>, bool) {
    let workers = state.workers.read().unwrap_or_else(|e| e.into_inner());
    let mut active = Vec::new();
    let mut version_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut any_relay = false;
    for (wid, rec) in workers.iter() {
        let recent = now.saturating_sub(rec.last_seen_unix_ms) <= CONNECTED_WORKER_TTL_MS;
        if !rec.relay_connected && !recent {
            continue;
        }
        if rec.heartbeat.state == WorkerState::Paused {
            continue;
        }
        if rec.relay_connected {
            any_relay = true;
        }
        let ver = version_from_caps(&rec.registration.capabilities);
        *version_counts
            .entry(ver.clone().unwrap_or_else(|| "unknown".into()))
            .or_insert(0) += 1;
        let auto_upgrade_disabled = rec
            .registration
            .capabilities
            .iter()
            .any(|c| c == "auto_upgrade:false");
        active.push(ActiveWorkerSnap {
            id: wid.clone(),
            version: ver,
            relay_connected: rec.relay_connected,
            state: rec.heartbeat.state.clone(),
            auto_upgrade_disabled,
        });
    }
    (active, version_counts, any_relay)
}

/// Advance gradual rollout waves and automatically promote `min_version` once a majority of
/// connected workers are live and ready on the new version. Guarantees we never evict all
/// workers simultaneously when >= 2 workers are connected.
async fn reconcile_rollout(state: &AppState) -> (Vec<String>, usize) {
    let now = now_ms();
    let (active, _, any_relay) = snapshot_active_workers(state, now);
    let active_map: BTreeMap<&str, &ActiveWorkerSnap> =
        active.iter().map(|w| (w.id.as_str(), w)).collect();

    let promoted_min: Option<String> = {
        let mut pol = state.upgrade.write().unwrap_or_else(|e| e.into_inner());
        let mut promote_to: Option<String> = None;
        if let Some(rollout) = pol.rollout.as_mut() {
            if any_relay {
                rollout.require_relay_ready = true;
            }
            if rollout.phase == RolloutPhase::Rolling {
                let target_ver = rollout.directive.version.clone();
                let require_relay = rollout.require_relay_ready;
                let timeout_ms = rollout.config.inflight_timeout_secs as u128 * 1000;

                // 1. Clean up completed, deregistered, or timed-out in-flight workers.
                let mut completed = Vec::new();
                let mut timed_out = Vec::new();
                for (wid, dispatched_ms) in &rollout.in_flight {
                    match active_map.get(wid.as_str()) {
                        None => completed.push(wid.clone()),
                        Some(w) => {
                            let ready = is_version_at_least(w.version.as_deref(), &target_ver)
                                && (!require_relay || w.relay_connected || w.state == WorkerState::Busy);
                            if ready {
                                completed.push(wid.clone());
                            } else if timeout_ms > 0 && now.saturating_sub(*dispatched_ms) >= timeout_ms {
                                timed_out.push(wid.clone());
                            }
                        }
                    }
                }
                for wid in completed {
                    rollout.in_flight.remove(&wid);
                    rollout.deferred.remove(&wid);
                }
                for wid in timed_out {
                    rollout.in_flight.remove(&wid);
                    rollout.deferred.insert(wid);
                }
                // Drop deferred entries for workers that upgraded manually or left.
                rollout.deferred.retain(|wid| {
                    active_map.get(wid.as_str()).is_some_and(|w| !is_version_at_least(w.version.as_deref(), &target_ver))
                });

                // 2. Check majority condition across currently connected workers.
                let connected = active.len();
                let upgraded_ready = active
                    .iter()
                    .filter(|w| {
                        is_version_at_least(w.version.as_deref(), &target_ver)
                            && (!require_relay || w.relay_connected || w.state == WorkerState::Busy)
                    })
                    .count();
                let needed = majority_needed(connected, rollout.config.promote_majority_percent);

                if rollout.config.auto_promote_min_version && connected > 0 && upgraded_ready >= needed {
                    rollout.phase = RolloutPhase::Promoted;
                    rollout.promoted_at_ms = Some(now);
                    rollout.in_flight.clear();
                    rollout.deferred.clear();
                    let next_min = rollout.target_min_version.clone();
                    eprintln!(
                        "Latent0 rollout promoted: {upgraded_ready}/{connected} connected workers ready on >= {target_ver} (majority needed: {needed}) -> default min_version is now {next_min}"
                    );
                    promote_to = Some(next_min);
                } else if connected > 0 {
                    // 3. Dispatch next wave while keeping serving capacity alive.
                    let base_budget = match rollout.config.max_concurrent {
                        Some(m) => m.max(1),
                        None => (connected * (rollout.config.max_unavailable_percent.clamp(1, 100) as usize) / 100).max(1),
                    };
                    // Zero-downtime capacity guard: whenever >= 2 workers are connected,
                    // never upgrade all of them at once — leave at least 1 serving.
                    let max_inflight = if connected >= 2 {
                        base_budget.min(connected - 1).max(1)
                    } else {
                        1
                    };
                    let interval_ms = rollout.config.wave_interval_secs as u128 * 1000;
                    let interval_elapsed = rollout.wave_number == 0
                        || now.saturating_sub(rollout.last_wave_at_ms) >= interval_ms;
                    if interval_elapsed && rollout.in_flight.len() < max_inflight {
                        let slots = max_inflight - rollout.in_flight.len();
                        let mut candidates: Vec<&ActiveWorkerSnap> = active
                            .iter()
                            .filter(|w| {
                                !is_version_at_least(w.version.as_deref(), &target_ver)
                                    && directive_applies(&rollout.directive, w.version.as_deref())
                                    && !rollout.in_flight.contains_key(&w.id)
                                    && !rollout.deferred.contains(&w.id)
                                    && !w.auto_upgrade_disabled
                            })
                            .collect();
                        // Prefer idle/available relay-connected workers before busy ones.
                        candidates.sort_by(|a, b| {
                            let a_busy = a.state == WorkerState::Busy;
                            let b_busy = b.state == WorkerState::Busy;
                            a_busy
                                .cmp(&b_busy)
                                .then_with(|| b.relay_connected.cmp(&a.relay_connected))
                                .then_with(|| a.id.cmp(&b.id))
                        });
                        let picked: Vec<String> =
                            candidates.into_iter().take(slots).map(|w| w.id.clone()).collect();
                        if !picked.is_empty() {
                            rollout.wave_number = rollout.wave_number.saturating_add(1);
                            rollout.last_wave_at_ms = now;
                            for wid in &picked {
                                rollout.in_flight.insert(wid.clone(), now);
                            }
                            eprintln!(
                                "Latent0 rollout wave {}: upgrading {:?} -> {target_ver} ({upgraded_ready}/{connected} ready, majority needed: {needed})",
                                rollout.wave_number, picked
                            );
                        }
                    }
                }
            }
        }
        if let Some(ref next_min) = promote_to {
            let should_bump = match pol.min_version.as_deref().and_then(parse_semver) {
                None => true,
                Some(cur) => parse_semver(next_min).is_some_and(|nv| nv > cur),
            };
            if should_bump {
                pol.min_version = Some(next_min.clone());
            }
        }
        promote_to.and_then(|_| pol.min_version.clone())
    };

    if let Some(min_v) = promoted_min {
        enforce_min_version(state, Some(&min_v)).await
    } else {
        (Vec::new(), 0)
    }
}

fn rollout_status_snapshot(state: &AppState) -> RolloutStatus {
    let now = now_ms();
    let (active, version_counts, any_relay) = snapshot_active_workers(state, now);
    let pol = state.upgrade.read().unwrap_or_else(|e| e.into_inner());
    let connected = active.len();
    match pol.rollout.as_ref() {
        Some(r) => {
            let require_relay = r.require_relay_ready || any_relay;
            let upgraded_ready = active
                .iter()
                .filter(|w| {
                    is_version_at_least(w.version.as_deref(), &r.directive.version)
                        && (!require_relay || w.relay_connected || w.state == WorkerState::Busy)
                })
                .count();
            let needed = majority_needed(connected, r.config.promote_majority_percent);
            RolloutStatus {
                phase: match r.phase {
                    RolloutPhase::Rolling => "rolling",
                    RolloutPhase::Promoted => "promoted",
                },
                min_version: pol.min_version.clone(),
                target_version: Some(r.directive.version.clone()),
                target_min_version: Some(r.target_min_version.clone()),
                connected_workers: connected,
                upgraded_ready_workers: upgraded_ready,
                majority_needed: needed,
                promote_majority_percent: r.config.promote_majority_percent,
                wave_number: r.wave_number,
                in_flight_workers: r.in_flight.keys().cloned().collect(),
                deferred_workers: r.deferred.iter().cloned().collect(),
                version_counts,
                started_at_unix_ms: Some(r.started_at_ms),
                promoted_at_unix_ms: r.promoted_at_ms,
            }
        }
        None => RolloutStatus {
            phase: "idle",
            min_version: pol.min_version.clone(),
            target_version: pol.latest_directive.as_ref().map(|d| d.version.clone()),
            target_min_version: pol.min_version.clone(),
            connected_workers: connected,
            upgraded_ready_workers: 0,
            majority_needed: 0,
            promote_majority_percent: default_promote_majority_percent(),
            wave_number: 0,
            in_flight_workers: Vec::new(),
            deferred_workers: Vec::new(),
            version_counts,
            started_at_unix_ms: None,
            promoted_at_unix_ms: None,
        },
    }
}

/// Admin endpoint: push a signed binary upgrade command fleet-wide or to specific workers.
///
/// Fleet-wide upgrades default to a **gradual rolling rollout** (when `rollout` is supplied or
/// `min_version` is omitted and `immediate` is false): small waves of workers upgrade while the
/// rest continue serving inference workloads, and once a majority of connected workers are live
/// on the new version, the coordinator automatically promotes `min_version` to make it the default.
/// Passing `immediate: true` (or explicit `min_version` without `rollout`) enforces `min_version`
/// immediately and evicts outdated workers right away.
async fn admin_set_upgrade(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AdminUpgradeRequest>,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    if parse_semver(&req.directive.version).is_none() {
        return Err(invalid("upgrade directive version must be semver (e.g. 0.2.1)"));
    }
    if req.directive.artifacts.is_empty() && req.directive.url.as_deref().unwrap_or("").is_empty() {
        return Err(invalid("upgrade directive must provide artifacts map or url/sha256/signature"));
    }
    let min_ver = req.directive.min_version.clone();
    if let Some(ref mv) = min_ver {
        if parse_semver(mv).is_none() {
            return Err(invalid("min_version must be semver"));
        }
    }
    if let Some(ref r) = req.rollout {
        if let Some(ref tmv) = r.target_min_version {
            if parse_semver(tmv).is_none() {
                return Err(invalid("rollout.target_min_version must be semver"));
            }
        }
    }

    let use_rollout = req.worker_ids.is_empty()
        && !req.immediate
        && (req.rollout.is_some() || min_ver.is_none());

    let now = now_ms();
    let any_relay = {
        let (_, _, r) = snapshot_active_workers(&state, now);
        r
    };

    {
        let mut pol = state.upgrade.write().unwrap_or_else(|e| e.into_inner());
        if req.worker_ids.is_empty() {
            pol.latest_directive = Some(req.directive.clone());
            if use_rollout {
                let cfg = req.rollout.clone().unwrap_or_default();
                let target_min = cfg
                    .target_min_version
                    .clone()
                    .or_else(|| min_ver.clone())
                    .unwrap_or_else(|| req.directive.version.clone());
                pol.rollout = Some(RolloutState {
                    directive: req.directive.clone(),
                    config: cfg,
                    target_min_version: target_min,
                    phase: RolloutPhase::Rolling,
                    started_at_ms: now,
                    last_wave_at_ms: now,
                    promoted_at_ms: None,
                    wave_number: 0,
                    in_flight: BTreeMap::new(),
                    deferred: BTreeSet::new(),
                    require_relay_ready: any_relay,
                });
            } else {
                pol.rollout = None;
                if let Some(mv) = min_ver.clone() {
                    pol.min_version = Some(mv);
                }
            }
        } else {
            for wid in &req.worker_ids {
                pol.per_worker_directive.insert(wid.clone(), req.directive.clone());
            }
            if let Some(mv) = min_ver.clone() {
                pol.min_version = Some(mv);
            }
        }
    }

    let (outdated_ids, evicted_relays) = if use_rollout {
        reconcile_rollout(&state).await
    } else {
        let active_min = state.upgrade.read().unwrap_or_else(|e| e.into_inner()).min_version.clone();
        enforce_min_version(&state, active_min.as_deref()).await
    };

    let status = rollout_status_snapshot(&state);
    Ok(Json(serde_json::json!({
        "ok": true,
        "version": req.directive.version,
        "min_version": status.min_version,
        "targeted_workers": req.worker_ids,
        "outdated_workers_marked": outdated_ids,
        "evicted_outdated_relays": evicted_relays,
        "rollout": status,
    }))
    .into_response())
}

async fn get_latest_upgrade(State(state): State<AppState>) -> Result<Response, ApiError> {
    let status = rollout_status_snapshot(&state);
    let pol = state.upgrade.read().unwrap_or_else(|e| e.into_inner());
    match &pol.latest_directive {
        Some(dir) => Ok(Json(serde_json::json!({
            "min_version": pol.min_version,
            "upgrade": dir,
            "rollout": status,
        }))
        .into_response()),
        None => Ok(StatusCode::NO_CONTENT.into_response()),
    }
}

async fn get_upgrade_status(State(state): State<AppState>) -> Result<Response, ApiError> {
    let _ = reconcile_rollout(&state).await;
    Ok(Json(rollout_status_snapshot(&state)).into_response())
}

async fn get_worker_upgrade(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &id, "worker") {
        return Err(unauthorized());
    }
    let _ = reconcile_rollout(&state).await;
    let wv = state
        .workers
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .and_then(|r| version_from_caps(&r.registration.capabilities));
    let (outdated, min_ver, dir) = active_upgrade_for(&state, &id, wv.as_deref());
    match dir {
        Some(d) => Ok(Json(serde_json::json!({
            "outdated": outdated,
            "min_version": min_ver,
            "upgrade": d,
        }))
        .into_response()),
        None => Ok(StatusCode::NO_CONTENT.into_response()),
    }
}

fn planner_worker_from_record(rec: &WorkerRecord) -> residency_planner::PlannerWorker {
    let caps = &rec.registration.capabilities;
    let cap_val = |prefix: &str| -> Option<String> {
        caps.iter()
            .find_map(|c| c.strip_prefix(prefix))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    };
    let operator = cap_val("operator:").unwrap_or_else(|| rec.registration.worker_id.clone());
    let region = cap_val("region:").unwrap_or_else(|| "global".into());
    let mut pool_ids: Vec<String> = caps
        .iter()
        .filter_map(|c| c.strip_prefix("pool:"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| if s == "network" { "public".into() } else { s.to_owned() })
        .collect();
    let home_pool_id = cap_val("group:")
        .filter(|g| g != "public" && g != "network")
        .or_else(|| pool_ids.iter().find(|p| p.as_str() != "public").cloned());
    let connected_pool_ids: Vec<String> = caps
        .iter()
        .filter_map(|c| c.strip_prefix("connected_pool:"))
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "public" && *s != "network")
        .filter(|s| home_pool_id.as_deref() != Some(*s))
        .map(ToOwned::to_owned)
        .collect();
    if let Some(hp) = &home_pool_id {
        if !pool_ids.iter().any(|p| p == hp) {
            pool_ids.push(hp.clone());
        }
    }
    for cp in &connected_pool_ids {
        if !pool_ids.iter().any(|p| p == cp) {
            pool_ids.push(cp.clone());
        }
    }
    let public_opted_in = pool_ids.iter().any(|p| p == "public") || pool_ids.is_empty();
    if public_opted_in && !pool_ids.iter().any(|p| p == "public") {
        pool_ids.push("public".into());
    }
    let has_gpu = caps.iter().any(|c| c == "accel:gpu");
    let mut backends = vec!["ss-cpu".into(), "ss-unfused".into()];
    if has_gpu {
        backends.push("ss-gpu".into());
    }
    let max_sessions = cap_val("sessions:")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1)
        .max(1);
    let now_s = (now_ms() / 1000) as u64;
    residency_planner::PlannerWorker {
        worker_id: rec.registration.worker_id.clone(),
        operator,
        region,
        home_pool_id,
        connected_pool_ids,
        pool_ids,
        public_opted_in,
        backends,
        max_memory_bytes: rec.registration.max_memory_bytes,
        max_cache_bytes: rec.registration.max_cache_bytes,
        max_vram_bytes: if has_gpu { rec.registration.max_memory_bytes } else { 0 },
        max_sessions,
        active_sessions: if rec.heartbeat.state == WorkerState::Busy { 1 } else { 0 },
        busy_inference: rec.heartbeat.state == WorkerState::Busy,
        healthy: !matches!(rec.heartbeat.state, WorkerState::Outdated | WorkerState::Paused),
        reliability_score: 0.85,
        download_mbps: 150.0,
        rtt_ms: rec.relay_rtt_ms.unwrap_or(25.0),
        joined_at_unix_s: (rec.registered_at_unix_ms / 1000) as u64,
        last_seen_unix_s: (rec.last_seen_unix_ms / 1000).max(now_s as u128) as u64,
        shards: rec.heartbeat.residency_shards.clone().unwrap_or_default(),
    }
}

#[derive(Deserialize)]
struct PlannerWorkerStateUpdate {
    worker_id: String,
    #[serde(default)]
    busy_inference: bool,
    #[serde(default)]
    active_sessions: u32,
    #[serde(default)]
    shards: Vec<residency_planner::ShardResidency>,
}

async fn planner_record_demand(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(ev): Json<residency_planner::DemandEvent>,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    let now_s = (now_ms() / 1000) as u64;
    state.planner.record_demand(ev, now_s);
    Ok(StatusCode::ACCEPTED.into_response())
}

async fn planner_update_worker_state(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(upd): Json<PlannerWorkerStateUpdate>,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &upd.worker_id, "worker") {
        return Err(unauthorized());
    }
    let now_s = (now_ms() / 1000) as u64;
    state.planner.update_worker_residency(
        &upd.worker_id,
        upd.busy_inference,
        upd.active_sessions,
        upd.shards,
        now_s,
    );
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn planner_register_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(profile): Json<residency_planner::ModelProfile>,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    state.planner.register_model(profile);
    Ok(StatusCode::OK.into_response())
}

async fn planner_run_tick(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    let now_s = (now_ms() / 1000) as u64;
    let actions = state.planner.plan_tick(now_s);
    if let Some(ref p) = *state.planner_state_path {
        let _ = state.planner.save_to_file(p, now_s);
    }
    let snapshot = state.planner.dashboard_snapshot(now_s);
    Ok(Json(serde_json::json!({
        "ok": true,
        "scheduled_actions": actions,
        "dashboard": snapshot,
    }))
    .into_response())
}

async fn planner_dashboard(State(state): State<AppState>) -> Result<Response, ApiError> {
    let now_s = (now_ms() / 1000) as u64;
    Ok(Json(state.planner.dashboard_snapshot(now_s)).into_response())
}

async fn planner_export(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    let now_s = (now_ms() / 1000) as u64;
    Ok(Json(state.planner.export_state(now_s)).into_response())
}

async fn planner_worker_actions(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &id, "worker") {
        return Err(unauthorized());
    }
    let actions = state.planner.take_actions_for_worker(&id);
    Ok(Json(serde_json::json!({ "actions": actions })).into_response())
}

async fn planner_ack_action(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(action): Json<residency_planner::ResidencyAction>,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &id, "worker") {
        return Err(unauthorized());
    }
    if action.worker_id != id {
        return Err(invalid("action.worker_id does not match path worker id"));
    }
    let now_s = (now_ms() / 1000) as u64;
    state.planner.apply_residency_action(&action, now_s);
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn register_worker(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(registration): Json<WorkerRegistration>,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state)
        && !ticket_authorized(&headers, &state, &registration.worker_id, "worker")
    {
        return Err(unauthorized());
    }
    if !valid_registration(&registration) {
        return Err(invalid("invalid worker registration"));
    }
    if let Some(cluster) = &state.cluster {
        let route = cluster.route_registry(&registration.worker_id);
        if let Some(redirect) = cluster_route(&state, &headers, route, "/v1/workers/register", false)? {
            return Ok(redirect);
        }
        // a record replicated earlier pins the key cluster-wide
        ensure_record(&state, &registration.worker_id).await;
    }
    let now = now_ms();
    let worker_ver = version_from_caps(&registration.capabilities);
    let (outdated, _, _) = active_upgrade_for(&state, &registration.worker_id, worker_ver.as_deref());
    let heartbeat = Heartbeat {
        state: if outdated { WorkerState::Outdated } else { WorkerState::Registered },
        threads_in_use: 0,
        memory_bytes: 0,
        cache_bytes: 0,
        residency_shards: None,
    };
    let record = WorkerRecord {
        registration,
        heartbeat,
        relay_connected: false,
        registered_at_unix_ms: now,
        last_seen_unix_ms: now,
        relay_rtt_ms: None,
    };
    {
        let mut workers = state
            .workers
            .write()
            .unwrap_or_else(|error| error.into_inner());
        if workers
            .get(&record.registration.worker_id)
            .is_some_and(|existing| existing.registration.public_key != record.registration.public_key)
        {
            return Err(error(
                StatusCode::CONFLICT,
                "worker id is already pinned to another key",
            ));
        }
        let mut updated = workers.clone();
        updated.insert(record.registration.worker_id.clone(), record.clone());
        state.store.save(&updated).map_err(persistence_error)?;
        *workers = updated;
    }
    if state.cluster.is_some() {
        if let Ok(body) = serde_json::to_value(&record) {
            fan_out(&state, "POST", "/v1/cluster/replica".into(), Some(body));
        }
    }
    state.planner.upsert_worker(planner_worker_from_record(&record));
    let _ = reconcile_rollout(&state).await;
    let (outdated, min_ver, upgrade_dir) = active_upgrade_for(&state, &record.registration.worker_id, worker_ver.as_deref());
    if outdated {
        evict_idle_relays_for_worker(&state, &record.registration.worker_id).await;
        return Ok(upgrade_required_response(
            format!(
                "worker version {} is older than minimum {}; upgrade required before serving workloads",
                worker_ver.as_deref().unwrap_or("unknown"),
                min_ver.as_deref().unwrap_or("?")
            ),
            min_ver,
            upgrade_dir,
        ));
    }
    // Immediately guess & return a preload action for newly connected empty workers so they start
    // downloading & loading the hottest model shard right on connect (zero wait for first request).
    let now_s = (now_ms() / 1000) as u64;
    let connect_actions = if upgrade_dir.is_none() {
        state.planner.plan_on_worker_connect(&record.registration.worker_id, now_s)
    } else {
        Vec::new()
    };
    let mut resp_val = serde_json::to_value(&record).unwrap_or_else(|_| serde_json::json!({}));
    if !connect_actions.is_empty() {
        if let Some(obj) = resp_val.as_object_mut() {
            obj.insert("residency_actions".into(), serde_json::json!(connect_actions));
        }
    }
    Ok(Json(resp_val).into_response())
}

async fn heartbeat(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(update): Json<Heartbeat>,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &id, "worker") {
        return Err(unauthorized());
    }
    if let Some(cluster) = &state.cluster {
        let route = cluster.route_registry(&id);
        if let Some(redirect) = cluster_route(&state, &headers, route, &format!("/v1/workers/{id}/heartbeat"), false)? {
            return Ok(redirect);
        }
        ensure_record(&state, &id).await;
    }
    let worker_ver = {
        let mut workers = state
            .workers
            .write()
            .unwrap_or_else(|error| error.into_inner());
        let Some(record) = workers.get_mut(&id) else {
            return Err(not_found("worker not found"));
        };
        if update.threads_in_use > record.registration.max_threads
            || update.memory_bytes > record.registration.max_memory_bytes
            || update.cache_bytes > record.registration.max_cache_bytes
        {
            return Err(invalid("heartbeat exceeds registered worker limits"));
        }
        let wv = version_from_caps(&record.registration.capabilities);
        let (outdated, _, _) = active_upgrade_for(&state, &id, wv.as_deref());
        let is_busy = update.state == WorkerState::Busy;
        let shards_opt = update.residency_shards.clone();
        record.heartbeat = if outdated {
            Heartbeat { state: WorkerState::Outdated, ..update }
        } else {
            update
        };
        record.last_seen_unix_ms = now_ms();
        state.store.save(&workers).map_err(persistence_error)?;
        (wv, is_busy, shards_opt)
    };
    let (worker_ver, is_busy, shards_opt) = worker_ver;
    let now_s = (now_ms() / 1000) as u64;
    if let Some(shards) = shards_opt {
        state.planner.update_worker_residency(&id, is_busy, if is_busy { 1 } else { 0 }, shards, now_s);
    }
    let _ = reconcile_rollout(&state).await;
    let (outdated, min_ver, upgrade_dir) = active_upgrade_for(&state, &id, worker_ver.as_deref());
    if outdated {
        evict_idle_relays_for_worker(&state, &id).await;
        return Ok(upgrade_required_response(
            format!(
                "worker version {} is older than minimum {}; upgrade required",
                worker_ver.as_deref().unwrap_or("unknown"),
                min_ver.as_deref().unwrap_or("?")
            ),
            min_ver,
            upgrade_dir,
        ));
    }
    // Never deliver speculative preload/eviction actions to busy workers!
    let residency_actions = if !is_busy && upgrade_dir.is_none() {
        state.planner.take_actions_for_worker(&id)
    } else {
        Vec::new()
    };
    if upgrade_dir.is_some() || !residency_actions.is_empty() {
        let mut body = serde_json::Map::new();
        if let Some(mv) = min_ver {
            body.insert("min_version".into(), serde_json::json!(mv));
        }
        if let Some(dir) = upgrade_dir {
            body.insert("upgrade".into(), serde_json::json!(dir));
        }
        if !residency_actions.is_empty() {
            body.insert("residency_actions".into(), serde_json::json!(residency_actions));
        }
        return Ok((StatusCode::OK, Json(serde_json::Value::Object(body))).into_response());
    }
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn get_worker(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    if let Some(cluster) = state.cluster.as_ref().filter(|_| !is_peer_request(&headers)) {
        let route = cluster.route_registry(&id);
        if let Some(redirect) = cluster_route(&state, &headers, route, &format!("/v1/workers/{id}"), false)? {
            return Ok(redirect);
        }
        ensure_record(&state, &id).await;
    }
    let workers = state
        .workers
        .read()
        .unwrap_or_else(|error| error.into_inner());
    workers
        .get(&id)
        .cloned()
        .map(|record| Json(record).into_response())
        .ok_or_else(|| not_found("worker not found"))
}

/// Single instance: the local registry. Cluster mode: the union over all live peers (each
/// asked with the peer header so it answers from local state), one record per worker id,
/// preferring the copy whose instance holds a relay, then the most recently seen.
async fn list_workers(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Vec<WorkerRecord>>, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    let mut merged: BTreeMap<String, WorkerRecord> = state
        .workers
        .read()
        .unwrap_or_else(|error| error.into_inner())
        .clone();
    if !is_peer_request(&headers) {
        if let Some((cluster, client)) = state.peer_client() {
            let fetches: Vec<_> = cluster
                .live_peers()
                .into_iter()
                .map(|peer| {
                    let client = Arc::clone(&client);
                    tokio::task::spawn_blocking(move || client.get_json::<Vec<WorkerRecord>>(&peer, "/v1/workers"))
                })
                .collect();
            for fetch in fetches {
                for record in fetch.await.ok().flatten().unwrap_or_default() {
                    let id = record.registration.worker_id.clone();
                    let replace = merged.get(&id).is_none_or(|current| {
                        (record.relay_connected, record.last_seen_unix_ms)
                            > (current.relay_connected, current.last_seen_unix_ms)
                    });
                    if replace {
                        merged.insert(id, record);
                    }
                }
            }
        }
    }
    Ok(Json(merged.into_values().collect()))
}

async fn deregister_worker(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    let peer_request = is_peer_request(&headers);
    if let Some(cluster) = state.cluster.as_ref().filter(|_| !peer_request) {
        let route = cluster.route_registry(&id);
        if let Some(redirect) = cluster_route(&state, &headers, route, &format!("/v1/workers/{id}"), false)? {
            return Ok(redirect);
        }
        ensure_record(&state, &id).await;
    }
    let removed = {
        let mut workers = state
            .workers
            .write()
            .unwrap_or_else(|error| error.into_inner());
        let mut updated = workers.clone();
        let removed = updated.remove(&id).is_some();
        if removed {
            state.store.save(&updated).map_err(persistence_error)?;
            *workers = updated;
        }
        removed
    };
    if removed {
        state.waiting_workers.lock().await.remove(&id);
        let mut cancellations = state.relay_cancellations.lock().await;
        let keys: Vec<(String, u64)> = cancellations.keys().filter(|(worker, _)| *worker == id).cloned().collect();
        for key in keys {
            if let Some(cancel) = cancellations.remove(&key) {
                let _ = cancel.send(true);
            }
        }
        drop(cancellations);
        if state.cluster.is_some() && !peer_request {
            fan_out(&state, "DELETE", format!("/v1/workers/{id}"), None);
        }
        state.planner.remove_worker(&id);
        let _ = reconcile_rollout(&state).await;
        Ok(StatusCode::NO_CONTENT.into_response())
    } else {
        Err(not_found("worker not found"))
    }
}

async fn cluster_state(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    let cluster = state.cluster.as_ref().ok_or_else(|| not_found("not in cluster mode"))?;
    Ok(Json(cluster.status_json()))
}

/// Installs a newer peer view at runtime (scale up/down). Peers pick it up on their next
/// probe of this instance. The epoch must increase.
async fn cluster_view(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(view): Json<cluster::View>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    let cluster = state.cluster.as_ref().ok_or_else(|| not_found("not in cluster mode"))?;
    let view = cluster::View::new(view.epoch, &view.peers).map_err(|e| invalid(&e.to_string()))?;
    if !cluster.adopt(view) {
        return Err(error(StatusCode::CONFLICT, "view epoch must be newer than the current one"));
    }
    Ok(Json(cluster.status_json()))
}

/// A registration replicated by the owning peer.
async fn cluster_replica(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(record): Json<WorkerRecord>,
) -> Result<StatusCode, ApiError> {
    if !authorized(&headers, &state) {
        return Err(unauthorized());
    }
    if state.cluster.is_none() {
        return Err(not_found("not in cluster mode"));
    }
    if !valid_registration(&record.registration) {
        return Err(invalid("invalid worker registration"));
    }
    store_replica(&state, record)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn worker_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    websocket: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    let role = headers
        .get("x-latent0-session-role")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    // The relay route takes the master token or a ticket for exactly (this worker, role):
    // a worker ticket opens idle relays, a client ticket pairs with one.
    if !authorized(&headers, &state) && !ticket_authorized(&headers, &state, &id, role) {
        return Err(unauthorized());
    }
    if let Some(cluster) = &state.cluster {
        let route = match role {
            "worker" => cluster.route_relay(&id),
            "client" => cluster.route_session(&id),
            _ => Route::Local,
        };
        let path = format!("/v1/workers/{id}/session");
        if let Some(redirect) = cluster_route(&state, &headers, route, &path, true)? {
            return Ok(redirect);
        }
        if role == "worker" {
            ensure_record(&state, &id).await;
        }
    }
    match role {
        "worker" => {
            let reg_info = {
                let workers = state
                    .workers
                    .read()
                    .unwrap_or_else(|error| error.into_inner());
                workers.get(&id).map(|r| {
                    (
                        version_from_caps(&r.registration.capabilities),
                        r.heartbeat.state == WorkerState::Outdated,
                    )
                })
            };
            let Some((worker_ver, marked_outdated)) = reg_info else {
                return Err(not_found("worker is not registered"));
            };
            let (outdated, min_ver, upgrade_dir) = active_upgrade_for(&state, &id, worker_ver.as_deref());
            if outdated || marked_outdated {
                return Ok(upgrade_required_response(
                    format!(
                        "worker version {} is outdated (minimum {}); upgrade required instead of opening a workload relay",
                        worker_ver.as_deref().unwrap_or("unknown"),
                        min_ver.as_deref().unwrap_or("?")
                    ),
                    min_ver,
                    upgrade_dir,
                ));
            }
            let (sender, receiver) = mpsc::channel(1);
            let (cancel_sender, cancel_receiver) = watch::channel(false);
            let relay_id = state.next_relay_id.fetch_add(1, Ordering::Relaxed);
            {
                let mut waiting = state.waiting_workers.lock().await;
                let slots = waiting.entry(id.clone()).or_default();
                if slots.len() >= MAX_RELAY_SLOTS {
                    return Err(error(
                        StatusCode::CONFLICT,
                        "worker already has the maximum number of idle relays",
                    ));
                }
                slots.push((relay_id, sender));
            }
            state
                .relay_cancellations
                .lock()
                .await
                .insert((id.clone(), relay_id), cancel_sender);
            if !state
                .workers
                .read()
                .unwrap_or_else(|error| error.into_inner())
                .contains_key(&id)
            {
                remove_relay_session(&state.waiting_workers, &id, relay_id).await;
                remove_cancel_session(&state.relay_cancellations, &id, relay_id).await;
                return Err(not_found("worker was deregistered"));
            }
            set_relay_connected(&state.workers, &id, true);
            let _ = reconcile_rollout(&state).await;
            let waiting = Arc::clone(&state.waiting_workers);
            let failed_waiting = Arc::clone(&state.waiting_workers);
            let cancellations = Arc::clone(&state.relay_cancellations);
            let failed_cancellations = Arc::clone(&state.relay_cancellations);
            let workers = Arc::clone(&state.workers);
            let failed_workers = Arc::clone(&state.workers);
            let failed_id = id.clone();
            let failed_relay_id = relay_id;
            let websocket = websocket.on_failed_upgrade(move |_| {
                let waiting = Arc::clone(&failed_waiting);
                let cancellations = Arc::clone(&failed_cancellations);
                let workers = Arc::clone(&failed_workers);
                let id = failed_id.clone();
                tokio::spawn(async move {
                    remove_relay_session(&waiting, &id, failed_relay_id).await;
                    if let Some(cancel) =
                        remove_cancel_session(&cancellations, &id, failed_relay_id).await
                    {
                        let _ = cancel.send(true);
                    }
                    set_relay_connected_if_session(&workers, &waiting, &id, failed_relay_id, false)
                        .await;
                });
            });
            let relay_id_for_close = relay_id;
            Ok(websocket.on_upgrade(move |socket| async move {
                if let Some((worker_sink, worker_stream, client, cancelled)) =
                    wait_for_client(socket, receiver, cancel_receiver, Some((Arc::clone(&workers), id.clone()))).await
                {
                    // Paired: free the waiting slot now, so the worker can open its next
                    // relay session as soon as this one ends (no 409 reconnect race).
                    remove_relay_session(&waiting, &id, relay_id_for_close).await;
                    relay_websocket_halves(worker_sink, worker_stream, client, cancelled).await;
                }
                remove_relay_session(&waiting, &id, relay_id_for_close).await;
                remove_cancel_session(&cancellations, &id, relay_id_for_close).await;
                set_relay_connected_if_session(&workers, &waiting, &id, relay_id_for_close, false)
                    .await;
            }))
        }
        "client" => {
            // Refuse to dispatch any workload to an outdated worker!
            let is_outdated = {
                let workers = state
                    .workers
                    .read()
                    .unwrap_or_else(|error| error.into_inner());
                workers.get(&id).is_some_and(|r| {
                    let wv = version_from_caps(&r.registration.capabilities);
                    r.heartbeat.state == WorkerState::Outdated
                        || active_upgrade_for(&state, &id, wv.as_deref()).0
                })
            };
            if is_outdated {
                return Err(error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "worker is outdated and must upgrade before serving workloads",
                ));
            }
            // pair with the first idle relay of this worker that can take a client
            let permit = {
                let waiting = state.waiting_workers.lock().await;
                let mut permit = None;
                for (_, sender) in waiting.get(&id).into_iter().flatten() {
                    if let Ok(p) = sender.clone().try_reserve_owned() {
                        permit = Some(p);
                        break;
                    }
                }
                permit
            }
            .ok_or_else(|| error(StatusCode::SERVICE_UNAVAILABLE, "worker has no idle relay"))?;
            Ok(websocket.on_upgrade(move |client| async move {
                permit.send(client);
            }))
        }
        _ => Err(invalid("x-latent0-session-role must be worker or client")),
    }
}

fn set_relay_connected(
    workers: &RwLock<BTreeMap<String, WorkerRecord>>,
    worker_id: &str,
    connected: bool,
) {
    if let Some(worker) = workers
        .write()
        .unwrap_or_else(|error| error.into_inner())
        .get_mut(worker_id)
    {
        worker.relay_connected = connected;
    }
}

async fn remove_relay_session(sessions: &Mutex<Waiting>, id: &str, relay_id: u64) {
    let mut sessions = sessions.lock().await;
    if let Some(slots) = sessions.get_mut(id) {
        slots.retain(|(current, _)| *current != relay_id);
        if slots.is_empty() {
            sessions.remove(id);
        }
    }
}

async fn remove_cancel_session(
    sessions: &Mutex<BTreeMap<(String, u64), watch::Sender<bool>>>,
    id: &str,
    relay_id: u64,
) -> Option<watch::Sender<bool>> {
    sessions.lock().await.remove(&(id.to_owned(), relay_id))
}

async fn set_relay_connected_if_session(
    workers: &RwLock<BTreeMap<String, WorkerRecord>>,
    sessions: &Mutex<Waiting>,
    id: &str,
    relay_id: u64,
    connected: bool,
) {
    let sessions = sessions.lock().await;
    // another relay of this worker is still waiting: the worker stays connected
    if sessions
        .get(id)
        .is_some_and(|slots| slots.iter().any(|(current, _)| *current != relay_id))
    {
        return;
    }
    set_relay_connected(workers, id, connected);
}

type WorkerHalves = (
    futures_util::stream::SplitSink<WebSocket, Message>,
    futures_util::stream::SplitStream<WebSocket>,
    WebSocket,
    watch::Receiver<bool>,
);

/// Keep an idle worker relay alive until a client pairs with it (returns both halves and
/// the client) or the worker leaves / the session is cancelled (returns None).
type RttTarget = (Arc<RwLock<BTreeMap<String, WorkerRecord>>>, String);

fn rtt_epoch() -> std::time::Instant {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(std::time::Instant::now)
}

/// Fold one ping/pong sample into the worker's `relay_rtt_ms` (EWMA 0.3).
fn record_relay_rtt(workers: &RwLock<BTreeMap<String, WorkerRecord>>, id: &str, rtt_ms: f64) {
    if !(rtt_ms.is_finite() && rtt_ms >= 0.0 && rtt_ms < 60_000.0) {
        return;
    }
    if let Some(w) = workers.write().unwrap_or_else(|e| e.into_inner()).get_mut(id) {
        w.relay_rtt_ms = Some(w.relay_rtt_ms.map_or(rtt_ms, |old| old + 0.3 * (rtt_ms - old)));
    }
}

async fn wait_for_client(
    worker: WebSocket,
    mut clients: mpsc::Receiver<WebSocket>,
    mut cancelled: watch::Receiver<bool>,
    rtt: Option<RttTarget>,
) -> Option<WorkerHalves> {
    let (mut worker_sink, mut worker_stream) = worker.split();
    // ping the idle relay to measure coordinator <-> worker latency (LATENT0_RELAY_PING_MS,
    // default 5000; 0 = off). The payload is our own send time, echoed back in the pong.
    let every = std::env::var("LATENT0_RELAY_PING_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(5000);
    let period = std::time::Duration::from_millis(every.max(100));
    // first ping one period after the relay opened (a relay usually pairs within moments)
    let mut ping = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    ping.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = ping.tick(), if every > 0 && rtt.is_some() => {
                let sent = rtt_epoch().elapsed().as_micros() as u64;
                if worker_sink.send(Message::Ping(sent.to_le_bytes().to_vec().into())).await.is_err() { return None; }
            }
            client = clients.recv() => {
                // paired: refuse further clients on this relay (they get 503 and retry the
                // worker's next relay instead of being handed a socket nobody reads)
                clients.close();
                return client.map(|client| (worker_sink, worker_stream, client, cancelled));
            }
            message = worker_stream.next() => match message {
                Some(Ok(Message::Ping(payload))) => {
                    if worker_sink.send(Message::Pong(payload)).await.is_err() { return None; }
                }
                Some(Ok(Message::Pong(payload))) => {
                    if let (Some((workers, id)), Ok(b)) = (&rtt, <[u8; 8]>::try_from(payload.as_ref())) {
                        let now = rtt_epoch().elapsed().as_micros() as u64;
                        record_relay_rtt(workers, id, now.saturating_sub(u64::from_le_bytes(b)) as f64 / 1e3);
                    }
                }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return None,
                Some(Ok(_)) => return None,
            },
            _ = cancelled.changed() => return None,
        }
    }
}

/// Full-duplex pipelined WebSocket relay: pumps `worker -> client` and `client -> worker`
/// concurrently (so backpressure in one direction never stalls the other) and coalesces
/// immediately-ready burst frames (e.g. 64 KiB Noise chunks) with `feed()` + one `flush()`.
async fn relay_websocket_halves(
    worker_sink: futures_util::stream::SplitSink<WebSocket, Message>,
    worker_stream: futures_util::stream::SplitStream<WebSocket>,
    client: WebSocket,
    mut cancelled: watch::Receiver<bool>,
) {
    use futures_util::FutureExt;

    async fn pump(
        mut rx: futures_util::stream::SplitStream<WebSocket>,
        mut tx: futures_util::stream::SplitSink<WebSocket, Message>,
    ) {
        // Send periodic WebSocket Ping keepalives during quiet intervals (e.g., while a
        // worker downloads large model shards or computes distributed Freivalds preprocessing)
        // so reverse proxies (Cloudflare / Nginx) and NAT gateways never drop active sessions.
        let mut keepalive = tokio::time::interval(std::time::Duration::from_secs(20));
        keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        keepalive.tick().await; // consume immediate first tick
        loop {
            let next_msg = tokio::select! {
                msg = rx.next() => msg,
                _ = keepalive.tick() => {
                    if tx.send(Message::Ping(Default::default())).await.is_err() {
                        break;
                    }
                    continue;
                }
            };
            let Some(Ok(first)) = next_msg else {
                break;
            };
            keepalive.reset();
            let mut close = matches!(first, Message::Close(_));
            if tx.feed(first).await.is_err() {
                break;
            }
            if !close {
                // Coalesce any already-buffered frames into the same write/flush burst.
                for _ in 0..31 {
                    match rx.next().now_or_never() {
                        Some(Some(Ok(msg))) => {
                            close = matches!(msg, Message::Close(_));
                            if tx.feed(msg).await.is_err() {
                                return;
                            }
                            if close {
                                break;
                            }
                        }
                        Some(Some(Err(_))) | Some(None) => {
                            let _ = tx.flush().await;
                            return;
                        }
                        None => break,
                    }
                }
            }
            if tx.flush().await.is_err() || close {
                break;
            }
        }
        let _ = tx.close().await;
    }

    let (client_sink, client_stream) = client.split();
    let w2c = pump(worker_stream, client_sink);
    let c2w = pump(client_stream, worker_sink);
    tokio::select! {
        _ = cancelled.changed() => {}
        _ = w2c => {}
        _ = c2w => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    fn test_state() -> AppState {
        AppState::new("test-token".into(), Arc::new(store::MemoryStore::default())).unwrap()
    }

    #[tokio::test]
    async fn stale_relay_cleanup_preserves_a_newer_session_for_same_worker() {
        let sessions: Mutex<Waiting> = Mutex::new(BTreeMap::new());
        let cancellations = Mutex::new(BTreeMap::new());
        let (old_sender, _) = mpsc::channel::<WebSocket>(1);
        let (new_sender, _) = mpsc::channel::<WebSocket>(1);
        let (old_cancel, _) = watch::channel(false);
        let (new_cancel, _) = watch::channel(false);
        sessions
            .lock()
            .await
            .insert("worker".into(), vec![(2, new_sender)]);
        cancellations
            .lock()
            .await
            .insert(("worker".to_string(), 2), new_cancel);

        remove_relay_session(&sessions, "worker", 1).await;
        assert!(remove_cancel_session(&cancellations, "worker", 1)
            .await
            .is_none());

        let sessions = sessions.lock().await;
        assert_eq!(sessions.get("worker").map(|v| v.iter().map(|(id, _)| *id).collect::<Vec<_>>()), Some(vec![2]));
        drop(sessions);
        let cancellations = cancellations.lock().await;
        assert!(cancellations.contains_key(&("worker".to_string(), 2)));
        drop((old_sender, old_cancel));
    }

    #[test]
    fn coordinator_registry_survives_restart_and_resets_transient_state() {
        let path = std::env::temp_dir().join(format!(
            "latent0-coordinator-persist-test-{}-{}.json",
            std::process::id(),
            rand_suffix()
        ));
        let mut records = BTreeMap::new();
        records.insert(
            "worker-a".into(),
            WorkerRecord {
                registration: WorkerRegistration {
                    worker_id: "worker-a".into(),
                    public_key: "ab".repeat(32),
                    platform: "linux-x86_64".into(),
                    capabilities: vec!["verified-shards".into()],
                    max_threads: 4,
                    max_memory_bytes: 1024,
                    max_cache_bytes: 2048,
                    schedule: vec![],
                    smart_mode: false,
                    endpoint_url: "ws://127.0.0.1/session".into(),
                },
                heartbeat: Heartbeat {
                    state: WorkerState::Available,
                    threads_in_use: 2,
                    memory_bytes: 512,
                    cache_bytes: 1024,
                    residency_shards: None,
                },
                relay_connected: true,
                registered_at_unix_ms: 10,
                last_seen_unix_ms: 20,
                relay_rtt_ms: None,
            },
        );

        let file_store = store::JsonFileStore::new(&path);
        store::RegistryStore::save(&file_store, &records).unwrap();
        let restored = store::RegistryStore::load(&file_store).unwrap();
        let worker = &restored["worker-a"];
        assert_eq!(worker.registration.max_threads, 4);
        assert!(!worker.relay_connected);
        assert!(matches!(worker.heartbeat.state, WorkerState::Registered));
        assert_eq!(worker.heartbeat.threads_in_use, 0);
        std::fs::remove_file(path).unwrap();
    }

    fn rand_suffix() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64
    }

    fn app() -> Router {
        app_with_state(test_state())
    }

    fn app_with_state(state: AppState) -> Router {
        build_app(state)
    }

    fn session_request(
        endpoint: &str,
        role: &str,
    ) -> tokio_tungstenite::tungstenite::handshake::client::Request {
        use tokio_tungstenite::tungstenite::client::IntoClientRequest;
        let mut request = endpoint.into_client_request().unwrap();
        request
            .headers_mut()
            .insert("authorization", "Bearer test-token".parse().unwrap());
        request
            .headers_mut()
            .insert("x-latent0-session-role", role.parse().unwrap());
        request
    }

    #[tokio::test]
    async fn authenticated_websocket_pair_relays_opaque_frames_both_ways() {
        let state = test_state();
        let now = now_ms();
        state.workers.write().unwrap().insert(
            "worker-a".into(),
            WorkerRecord {
                registration: WorkerRegistration {
                    worker_id: "worker-a".into(),
                    public_key: "ab".repeat(32),
                    platform: "linux-x86_64".into(),
                    capabilities: vec!["verified-shards".into()],
                    max_threads: 2,
                    max_memory_bytes: 1024,
                    max_cache_bytes: 2048,
                    schedule: vec![],
                    smart_mode: false,
                    endpoint_url: "ws://127.0.0.1:0/v1/workers/worker-a/session".into(),
                },
                heartbeat: Heartbeat {
                    state: WorkerState::Registered,
                    threads_in_use: 0,
                    memory_bytes: 0,
                    cache_bytes: 0,
                    residency_shards: None,
                },
                relay_connected: false,
                registered_at_unix_ms: now,
                last_seen_unix_ms: now,
                relay_rtt_ms: None,
            },
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server =
            tokio::spawn(
                async move { axum::serve(listener, app_with_state(state)).await.unwrap() },
            );
        let endpoint = format!("ws://{address}/v1/workers/worker-a/session");
        let (mut worker, _) =
            tokio_tungstenite::connect_async(session_request(&endpoint, "worker"))
                .await
                .unwrap();
        let (mut client, _) =
            tokio_tungstenite::connect_async(session_request(&endpoint, "client"))
                .await
                .unwrap();

        let payload = vec![0, 1, 2, 255];
        client
            .send(tokio_tungstenite::tungstenite::Message::Binary(
                payload.clone().into(),
            ))
            .await
            .unwrap();
        assert_eq!(
            worker.next().await.unwrap().unwrap(),
            tokio_tungstenite::tungstenite::Message::Binary(payload.into())
        );
        let control_shaped_text = "opaque encrypted protocol data";
        worker
            .send(tokio_tungstenite::tungstenite::Message::Text(
                control_shaped_text.into(),
            ))
            .await
            .unwrap();
        assert_eq!(
            client.next().await.unwrap().unwrap(),
            tokio_tungstenite::tungstenite::Message::Text(control_shaped_text.into())
        );

        drop(client);
        drop(worker);
        server.abort();
    }

    /// After pairing, the worker's waiting slot is free at once: a further client gets 503
    /// (retryable) rather than a dead socket, the worker can open its next relay while the
    /// first session continues (no 409), and that does not cancel the first session.
    #[tokio::test]
    async fn paired_relay_frees_the_slot_without_disturbing_the_live_session() {
        use tokio_tungstenite::tungstenite::Message as Ws;
        let state = test_state();
        let now = now_ms();
        let mut record = WorkerRecord {
            registration: WorkerRegistration {
                worker_id: "worker-b".into(),
                public_key: "cd".repeat(32),
                platform: "linux-x86_64".into(),
                capabilities: vec!["verified-shards".into()],
                max_threads: 1,
                max_memory_bytes: 1024,
                max_cache_bytes: 2048,
                schedule: vec![],
                smart_mode: false,
                endpoint_url: "ws://127.0.0.1:0/v1/workers/worker-b/session".into(),
            },
            heartbeat: Heartbeat {
                state: WorkerState::Registered,
                threads_in_use: 0,
                memory_bytes: 0,
                cache_bytes: 0,
                residency_shards: None,
            },
            relay_connected: false,
            registered_at_unix_ms: now,
            last_seen_unix_ms: now,
            relay_rtt_ms: None,
        };
        record.heartbeat.threads_in_use = 0;
        state.workers.write().unwrap().insert("worker-b".into(), record);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app_with_state(state)).await.unwrap() });
        let endpoint = format!("ws://{address}/v1/workers/worker-b/session");
        let (mut worker1, _) = tokio_tungstenite::connect_async(session_request(&endpoint, "worker")).await.unwrap();
        let (mut client1, _) = tokio_tungstenite::connect_async(session_request(&endpoint, "client")).await.unwrap();
        client1.send(Ws::Binary(vec![1].into())).await.unwrap();
        assert_eq!(worker1.next().await.unwrap().unwrap(), Ws::Binary(vec![1].into()));
        // no waiting relay now: 503, which clients retry
        let refused = tokio_tungstenite::connect_async(session_request(&endpoint, "client")).await;
        assert!(refused.unwrap_err().to_string().contains("503"), "second client must get 503");
        // the worker can open its next relay while session 1 is live
        let (mut worker2, _) = tokio_tungstenite::connect_async(session_request(&endpoint, "worker")).await.unwrap();
        let (mut client2, _) = tokio_tungstenite::connect_async(session_request(&endpoint, "client")).await.unwrap();
        client2.send(Ws::Binary(vec![2].into())).await.unwrap();
        assert_eq!(worker2.next().await.unwrap().unwrap(), Ws::Binary(vec![2].into()));
        // session 1 still relays in both directions
        worker1.send(Ws::Binary(vec![3].into())).await.unwrap();
        assert_eq!(client1.next().await.unwrap().unwrap(), Ws::Binary(vec![3].into()));
        client1.send(Ws::Binary(vec![4].into())).await.unwrap();
        assert_eq!(worker1.next().await.unwrap().unwrap(), Ws::Binary(vec![4].into()));
        drop((client1, client2, worker1, worker2));
        server.abort();
    }

    /// A worker with several idle relays serves several clients concurrently; each pair is
    /// an independent byte pipe, and slots are bounded.
    #[tokio::test]
    async fn one_worker_serves_concurrent_sessions_through_several_relays() {
        use tokio_tungstenite::tungstenite::Message as Ws;
        let state = test_state();
        let now = now_ms();
        let record = WorkerRecord {
            registration: WorkerRegistration {
                worker_id: "worker-c".into(),
                public_key: "ef".repeat(32),
                platform: "linux-x86_64".into(),
                capabilities: vec!["verified-shards".into()],
                max_threads: 1,
                max_memory_bytes: 1024,
                max_cache_bytes: 2048,
                schedule: vec![],
                smart_mode: false,
                endpoint_url: "ws://127.0.0.1:0/v1/workers/worker-c/session".into(),
            },
            heartbeat: Heartbeat { state: WorkerState::Registered, threads_in_use: 0, memory_bytes: 0, cache_bytes: 0, residency_shards: None },
            relay_connected: false,
            registered_at_unix_ms: now,
            last_seen_unix_ms: now,
            relay_rtt_ms: None,
        };
        state.workers.write().unwrap().insert("worker-c".into(), record);
        let waiting = Arc::clone(&state.waiting_workers);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app_with_state(state)).await.unwrap() });
        let endpoint = format!("ws://{address}/v1/workers/worker-c/session");
        let mut relays = Vec::new();
        for _ in 0..3 {
            relays.push(tokio_tungstenite::connect_async(session_request(&endpoint, "worker")).await.unwrap().0);
        }
        for _ in 0..50 {
            if waiting.lock().await.get("worker-c").map_or(0, Vec::len) == 3 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(waiting.lock().await.get("worker-c").map_or(0, Vec::len), 3);
        let mut clients = Vec::new();
        for _ in 0..3 {
            clients.push(tokio_tungstenite::connect_async(session_request(&endpoint, "client")).await.unwrap().0);
        }
        // a fourth client finds no idle relay: 503 (retryable)
        let refused = tokio_tungstenite::connect_async(session_request(&endpoint, "client")).await;
        assert!(refused.unwrap_err().to_string().contains("503"));
        // every client reaches exactly one relay; pairs do not cross
        for (i, c) in clients.iter_mut().enumerate() {
            c.send(Ws::Binary(vec![i as u8].into())).await.unwrap();
        }
        let mut seen = Vec::new();
        for r in relays.iter_mut() {
            let Ws::Binary(b) = r.next().await.unwrap().unwrap() else { panic!("binary expected") };
            r.send(Ws::Binary(vec![b[0] + 100].into())).await.unwrap();
            seen.push(b[0]);
        }
        seen.sort();
        assert_eq!(seen, vec![0, 1, 2]);
        for (i, c) in clients.iter_mut().enumerate() {
            assert_eq!(c.next().await.unwrap().unwrap(), Ws::Binary(vec![i as u8 + 100].into()));
        }
        drop((clients, relays));
        server.abort();
    }

    #[test]
    fn coordinator_relay_preserves_end_to_end_noise_and_worker_identity_pin() {
        use latent0_proto::Control;
        use std::io::{Read, Write};

        let root = std::env::temp_dir().join(format!(
            "latent0-coordinator-relay-{}-{}",
            std::process::id(),
            now_ms()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let identity_path = root.join("worker.identity");
        let identity = latent0_proto::noise::NoiseIdentity::generate().unwrap();
        identity.save_to(&identity_path).unwrap();
        let key_hex = identity
            .public
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();

        let state = test_state();
        let now = now_ms();
        state.workers.write().unwrap().insert(
            "worker-noise".into(),
            WorkerRecord {
                registration: WorkerRegistration {
                    worker_id: "worker-noise".into(),
                    public_key: key_hex.clone(),
                    platform: "linux-x86_64".into(),
                    capabilities: vec!["verified-shards".into()],
                    max_threads: 2,
                    max_memory_bytes: 1024,
                    max_cache_bytes: 2048,
                    schedule: vec![],
                    smart_mode: false,
                    endpoint_url: "ws://127.0.0.1:0/v1/workers/worker-noise/session".into(),
                },
                heartbeat: Heartbeat {
                    state: WorkerState::Registered,
                    threads_in_use: 0,
                    memory_bytes: 0,
                    cache_bytes: 0,
                    residency_shards: None,
                },
                relay_connected: false,
                registered_at_unix_ms: now,
                last_seen_unix_ms: now,
                relay_rtt_ms: None,
            },
        );
        let worker_records = Arc::clone(&state.workers);
        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        std_listener.set_nonblocking(true).unwrap();
        let address = std_listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let server = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(std_listener).unwrap();
                axum::serve(listener, app_with_state(state))
                    .with_graceful_shutdown(async {
                        let _ = shutdown_rx.await;
                    })
                    .await
                    .unwrap();
            });
        });
        let endpoint = format!("ws://{address}/v1/workers/worker-noise/session");
        let worker_endpoint = endpoint.clone();
        let worker_identity =
            latent0_proto::noise::NoiseIdentity::load_from(&identity_path).unwrap();
        let worker = std::thread::spawn(move || {
            let (mut reader, mut writer) =
                latent0_proto::byte_stream::connect_relay_worker_blocking(
                    &worker_endpoint,
                    "test-token",
                    &worker_identity,
                )
                .unwrap();
            writer
                .send_control(Control::Hello {
                    identity: worker_identity
                        .public
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect(),
                    capabilities: vec!["verified-shards".into()],
                    max_memory_bytes: 1024,
                })
                .unwrap();
            let mut request = [0; 12];
            reader.read_exact(&mut request).unwrap();
            assert_eq!(&request, b"private data");
            writer.write_all(b"worker reply").unwrap();
        });
        let mut attempts = 0;
        let (mut reader, mut writer) = loop {
            match latent0_proto::byte_stream::connect_relay_client_blocking(
                &endpoint,
                "test-token",
                &identity.public,
            ) {
                Ok(link) => break link,
                Err(error) => {
                    attempts += 1;
                    assert!(
                        attempts < 100,
                        "worker relay did not become available: {error}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            }
        };
        assert!(
            matches!(reader.recv_control().unwrap(), Control::Hello { identity, .. } if identity == key_hex)
        );
        assert!(worker_records.read().unwrap()["worker-noise"].relay_connected);
        writer.write_all(b"private data").unwrap();
        let mut reply = [0; 12];
        reader.read_exact(&mut reply).unwrap();
        assert_eq!(&reply, b"worker reply");
        worker.join().unwrap();
        drop(reader);
        drop(writer);
        for _ in 0..100 {
            if !worker_records.read().unwrap()["worker-noise"].relay_connected {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!worker_records.read().unwrap()["worker-noise"].relay_connected);
        let _ = shutdown_tx.send(());
        server.join().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn health_is_public_and_registry_requires_bearer_auth() {
        let app = app();
        let health = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);
        let workers = app
            .oneshot(
                Request::builder()
                    .uri("/v1/workers")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(workers.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn authenticated_worker_registration_and_heartbeat_obey_limits() {
        let app = app();
        let body = serde_json::to_vec(&WorkerRegistration {
            worker_id: "worker-a".into(),
            public_key: "ab".repeat(32),
            platform: "linux-x86_64".into(),
            capabilities: vec!["verified-shards".into()],
            max_threads: 4,
            max_memory_bytes: 1_000_000,
            max_cache_bytes: 2_000_000,
            schedule: vec![ScheduleWindow {
                days: vec!["Mon".into()],
                start: "09:00".into(),
                end: "17:00".into(),
            }],
            smart_mode: true,
            endpoint_url: "ws://127.0.0.1:8745/worker-a".into(),
        })
        .unwrap();
        let register = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(register.status(), StatusCode::OK);
        let conflicting = serde_json::to_vec(&WorkerRegistration {
            worker_id: "worker-a".into(),
            public_key: "cd".repeat(32),
            platform: "linux-x86_64".into(),
            capabilities: vec!["verified-shards".into()],
            max_threads: 4,
            max_memory_bytes: 1_000_000,
            max_cache_bytes: 2_000_000,
            schedule: vec![],
            smart_mode: false,
            endpoint_url: "ws://127.0.0.1:8745/worker-a".into(),
        })
        .unwrap();
        let takeover = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(conflicting))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(takeover.status(), StatusCode::CONFLICT);
        let heartbeat = app.clone().oneshot(Request::builder()
            .method("POST").uri("/v1/workers/worker-a/heartbeat")
            .header("authorization", "Bearer test-token")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"state":"busy","threads_in_use":2,"memory_bytes":500,"cache_bytes":1000}"#)).unwrap()).await.unwrap();
        assert_eq!(heartbeat.status(), StatusCode::NO_CONTENT);
        let over_limit = app.oneshot(Request::builder()
            .method("POST").uri("/v1/workers/worker-a/heartbeat")
            .header("authorization", "Bearer test-token")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"state":"busy","threads_in_use":5,"memory_bytes":500,"cache_bytes":1000}"#)).unwrap()).await.unwrap();
        assert_eq!(over_limit.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn upgrade_command_evicts_outdated_workers_blocks_workloads_and_serves_signed_directive() {
        let app = app();
        // 1. Register an older 0.1.0 worker before min_version is raised
        let reg_old = serde_json::to_vec(&WorkerRegistration {
            worker_id: "worker-old".into(),
            public_key: "11".repeat(32),
            platform: "linux-x86_64".into(),
            capabilities: vec!["verified-shards".into(), "version:0.1.0".into(), "protocol:latent0-ss/3".into()],
            max_threads: 4,
            max_memory_bytes: 1_000_000,
            max_cache_bytes: 2_000_000,
            schedule: vec![],
            smart_mode: false,
            endpoint_url: "ws://127.0.0.1:8787/v1/workers/worker-old/session".into(),
        })
        .unwrap();
        let r = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(reg_old))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);

        // 2. Admin pushes signed upgrade command requiring >= 0.2.0
        let upg_body = serde_json::json!({
            "version": "0.2.0",
            "min_version": "0.2.0",
            "artifacts": {
                "linux-x86_64": {
                    "url": "https://cdn.latent0.com/releases/latent0-0.2.0",
                    "sha256": "aa".repeat(32),
                    "size_bytes": 12345,
                    "signature": "bb".repeat(64)
                }
            }
        });
        let push = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/admin/upgrade")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&upg_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(push.status(), StatusCode::OK);

        // 3. Running 0.1.0 worker's next heartbeat gets 426 Upgrade Required WITH the upgrade directive!
        let hb_old = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/worker-old/heartbeat")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"state":"available","threads_in_use":0,"memory_bytes":0,"cache_bytes":0}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(hb_old.status(), StatusCode::UPGRADE_REQUIRED);
        let hb_bytes = axum::body::to_bytes(hb_old.into_body(), 1024 * 64).await.unwrap();
        let hb_json: serde_json::Value = serde_json::from_slice(&hb_bytes).unwrap();
        assert_eq!(hb_json["upgrade"]["version"], "0.2.0");

        // 4. Fresh older worker connecting at 0.1.5 gets 426 Upgrade Required + directive (never online)
        let reg_stale = serde_json::to_vec(&WorkerRegistration {
            worker_id: "worker-stale".into(),
            public_key: "22".repeat(32),
            platform: "linux-x86_64".into(),
            capabilities: vec!["verified-shards".into(), "version:0.1.5".into()],
            max_threads: 4,
            max_memory_bytes: 1_000_000,
            max_cache_bytes: 2_000_000,
            schedule: vec![],
            smart_mode: false,
            endpoint_url: "ws://127.0.0.1:8787/v1/workers/worker-stale/session".into(),
        })
        .unwrap();
        let r_stale = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(reg_stale))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_stale.status(), StatusCode::UPGRADE_REQUIRED);

        // 5. Upgraded 0.2.0 worker registers cleanly (200 OK)
        let reg_new = serde_json::to_vec(&WorkerRegistration {
            worker_id: "worker-old".into(),
            public_key: "11".repeat(32),
            platform: "linux-x86_64".into(),
            capabilities: vec!["verified-shards".into(), "version:0.2.0".into(), "protocol:latent0-ss/3".into()],
            max_threads: 4,
            max_memory_bytes: 1_000_000,
            max_cache_bytes: 2_000_000,
            schedule: vec![],
            smart_mode: false,
            endpoint_url: "ws://127.0.0.1:8787/v1/workers/worker-old/session".into(),
        })
        .unwrap();
        let r_new = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(reg_new))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_new.status(), StatusCode::OK);

        // 6. Push optional newer 0.2.1 upgrade (keeping min_version 0.2.0) -> 0.2.0 heartbeat returns 200 OK with upgrade directive
        let upg2 = serde_json::json!({
            "version": "0.2.1",
            "min_version": "0.2.0",
            "artifacts": {
                "linux-x86_64": {
                    "url": "https://cdn.latent0.com/releases/latent0-0.2.1",
                    "sha256": "cc".repeat(32),
                    "size_bytes": 12345,
                    "signature": "dd".repeat(64)
                }
            }
        });
        let push2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/admin/upgrade")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&upg2).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(push2.status(), StatusCode::OK);
        let hb_live = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/worker-old/heartbeat")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"state":"available","threads_in_use":0,"memory_bytes":0,"cache_bytes":0}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(hb_live.status(), StatusCode::OK);
        let live_bytes = axum::body::to_bytes(hb_live.into_body(), 1024 * 64).await.unwrap();
        let live_json: serde_json::Value = serde_json::from_slice(&live_bytes).unwrap();
        assert_eq!(live_json["upgrade"]["version"], "0.2.1");
    }

    #[tokio::test]
    async fn rolling_upgrade_spreads_gradually_and_promotes_default_on_majority() {
        let app = app();

        let reg = |id: &str, key_byte: &str, ver: &str, auto_upg: bool| {
            let mut caps = vec!["verified-shards".into(), format!("version:{ver}")];
            if !auto_upg {
                caps.push("auto_upgrade:false".into());
            }
            serde_json::to_vec(&WorkerRegistration {
                worker_id: id.into(),
                public_key: key_byte.repeat(32),
                platform: "linux-x86_64".into(),
                capabilities: caps,
                max_threads: 4,
                max_memory_bytes: 1_000_000,
                max_cache_bytes: 2_000_000,
                schedule: vec![],
                smart_mode: false,
                endpoint_url: format!("ws://127.0.0.1:8787/v1/workers/{id}/session"),
            })
            .unwrap()
        };

        // 1. Register 4 workers on 0.1.0 (w4 has --no-auto-upgrade)
        for (id, kb, auto_upg) in [("w1", "11", true), ("w2", "22", true), ("w3", "33", true), ("w4", "44", false)] {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/workers/register")
                        .header("authorization", "Bearer test-token")
                        .header("content-type", "application/json")
                        .body(Body::from(reg(id, kb, "0.1.0", auto_upg)))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::OK);
        }

        // 2. Push 0.2.0 rolling rollout (no immediate min_version cutover; max 1 worker per wave)
        let push_body = serde_json::json!({
            "version": "0.2.0",
            "rollout": {
                "max_concurrent": 1,
                "wave_interval_secs": 0,
                "promote_majority_percent": 51
            },
            "artifacts": {
                "linux-x86_64": {
                    "url": "https://cdn.latent0.com/releases/latent0-0.2.0",
                    "sha256": "aa".repeat(32),
                    "size_bytes": 12345,
                    "signature": "bb".repeat(64)
                }
            }
        });
        let push = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/admin/upgrade")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&push_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(push.status(), StatusCode::OK);
        let push_json: serde_json::Value =
            serde_json::from_slice(&axum::body::to_bytes(push.into_body(), 1024 * 64).await.unwrap()).unwrap();
        assert_eq!(push_json["rollout"]["phase"], "rolling");
        assert!(push_json["min_version"].is_null(), "min_version must NOT bump before majority");
        assert_eq!(push_json["rollout"]["wave_number"], 1);
        assert_eq!(push_json["rollout"]["majority_needed"], 3);
        assert_eq!(push_json["rollout"]["in_flight_workers"], serde_json::json!(["w1"]));

        // Helper for worker heartbeat
        let hb = |id: &str| {
            let app = app.clone();
            let uri = format!("/v1/workers/{id}/heartbeat");
            async move {
                let resp = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(&uri)
                            .header("authorization", "Bearer test-token")
                            .header("content-type", "application/json")
                            .body(Body::from(r#"{"state":"available","threads_in_use":0,"memory_bytes":0,"cache_bytes":0}"#))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = resp.status();
                let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
                (status, bytes)
            }
        };

        // Wave 1: ONLY w1 receives the upgrade directive; w2, w3, w4 keep serving (204)!
        let (st1, b1) = hb("w1").await;
        assert_eq!(st1, StatusCode::OK);
        let j1: serde_json::Value = serde_json::from_slice(&b1).unwrap();
        assert_eq!(j1["upgrade"]["version"], "0.2.0");
        for other in ["w2", "w3", "w4"] {
            let (st, _) = hb(other).await;
            assert_eq!(st, StatusCode::NO_CONTENT, "{other} must keep serving during wave 1");
        }

        // 3. w1 upgrades to 0.2.0 -> 1/4 ready (not majority) -> Wave 2 picks w2
        let r1 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(reg("w1", "11", "0.2.0", true)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);

        let st_resp = app
            .clone()
            .oneshot(Request::builder().method("GET").uri("/v1/upgrade/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let st_json: serde_json::Value =
            serde_json::from_slice(&axum::body::to_bytes(st_resp.into_body(), 1024 * 64).await.unwrap()).unwrap();
        assert_eq!(st_json["phase"], "rolling");
        assert!(st_json["min_version"].is_null());
        assert_eq!(st_json["upgraded_ready_workers"], 1);
        assert_eq!(st_json["in_flight_workers"], serde_json::json!(["w2"]));
        assert_eq!(hb("w2").await.0, StatusCode::OK);
        assert_eq!(hb("w3").await.0, StatusCode::NO_CONTENT);

        // 4. w2 upgrades to 0.2.0 -> 2/4 = 50% (NOT strict majority yet!) -> Wave 3 picks w3 (skipping w4)
        let r2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(reg("w2", "22", "0.2.0", true)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);

        let st_resp2 = app
            .clone()
            .oneshot(Request::builder().method("GET").uri("/v1/upgrade/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let st_json2: serde_json::Value =
            serde_json::from_slice(&axum::body::to_bytes(st_resp2.into_body(), 1024 * 64).await.unwrap()).unwrap();
        assert_eq!(st_json2["phase"], "rolling");
        assert!(st_json2["min_version"].is_null(), "50% is not strict majority");
        assert_eq!(st_json2["upgraded_ready_workers"], 2);
        assert_eq!(st_json2["in_flight_workers"], serde_json::json!(["w3"]));
        assert_eq!(hb("w3").await.0, StatusCode::OK);
        assert_eq!(hb("w4").await.0, StatusCode::NO_CONTENT);

        // 5. w3 upgrades to 0.2.0 -> 3/4 = 75% >= 51% MAJORITY -> 0.2.0 promoted to default min_version!
        let r3 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(reg("w3", "33", "0.2.0", true)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::OK);

        let st_resp3 = app
            .clone()
            .oneshot(Request::builder().method("GET").uri("/v1/upgrade/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let st_json3: serde_json::Value =
            serde_json::from_slice(&axum::body::to_bytes(st_resp3.into_body(), 1024 * 64).await.unwrap()).unwrap();
        assert_eq!(st_json3["phase"], "promoted");
        assert_eq!(st_json3["min_version"], "0.2.0");
        assert_eq!(st_json3["upgraded_ready_workers"], 3);

        // Remaining outdated worker w4 now gets 426 Upgrade Required (zero workloads)!
        let (st4, b4) = hb("w4").await;
        assert_eq!(st4, StatusCode::UPGRADE_REQUIRED);
        let j4: serde_json::Value = serde_json::from_slice(&b4).unwrap();
        assert_eq!(j4["min_version"], "0.2.0");
        assert_eq!(j4["upgrade"]["version"], "0.2.0");

        // Any brand-new outdated worker joining after promotion gets 426 immediately!
        let r_old_new = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/register")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(reg("w5", "55", "0.1.5", true)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_old_new.status(), StatusCode::UPGRADE_REQUIRED);
    }

    #[tokio::test]
    async fn planner_http_flow_schedules_preloads_delivers_on_idle_heartbeat_and_exports_state() {
        let app = app();

        // 1. Register 3 distinct-operator workers in eu-west public pool
        for (id, kb, op) in [("pw-1", "11", "op-1"), ("pw-2", "22", "op-2"), ("pw-3", "33", "op-3")] {
            let body = serde_json::to_vec(&WorkerRegistration {
                worker_id: id.into(),
                public_key: kb.repeat(32),
                platform: "linux-x86_64".into(),
                capabilities: vec![
                    "verified-shards".into(),
                    "version:0.2.0".into(),
                    format!("operator:{op}"),
                    "region:eu-west".into(),
                    "pool:network".into(),
                ],
                max_threads: 4,
                max_memory_bytes: 16 << 30,
                max_cache_bytes: 32 << 30,
                schedule: vec![],
                smart_mode: false,
                endpoint_url: format!("ws://127.0.0.1:8787/v1/workers/{id}/session"),
            })
            .unwrap();
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/workers/register")
                        .header("authorization", "Bearer test-token")
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::OK);
        }

        // 2. Report demand for SmolLM2-135M across an elapsed bucket -> trigger planner tick
        let t0 = (now_ms() / 1000) as u64 - 400;
        for _ in 0..10 {
            let ev = serde_json::json!({
                "key": {
                    "model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
                    "backend": "ss-cpu",
                    "region": "eu-west",
                    "pool_id": "public"
                },
                "warm": false,
                "cold_start_ms": 950.0,
                "cache_hit": false,
                "timestamp_unix_s": t0
            });
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/planner/demand")
                        .header("authorization", "Bearer test-token")
                        .header("content-type", "application/json")
                        .body(Body::from(serde_json::to_vec(&ev).unwrap()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::ACCEPTED);
        }

        let tick_r = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/planner/tick")
                    .header("authorization", "Bearer test-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tick_r.status(), StatusCode::OK);
        let tick_json: serde_json::Value =
            serde_json::from_slice(&axum::body::to_bytes(tick_r.into_body(), 1024 * 64).await.unwrap()).unwrap();
        assert_eq!(tick_json["scheduled_actions"].as_array().unwrap().len(), 3, "should schedule 3 distinct-operator shards for 135M path");

        // 3. Busy worker heartbeat MUST NOT receive speculative preload actions!
        let hb_busy = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/pw-1/heartbeat")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"state":"busy","threads_in_use":2,"memory_bytes":0,"cache_bytes":0}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(hb_busy.status(), StatusCode::NO_CONTENT, "busy worker must never be interrupted with speculative preloads");

        // 4. Idle worker heartbeat receives its proactive residency action!
        let hb_idle = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/workers/pw-1/heartbeat")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"state":"available","threads_in_use":0,"memory_bytes":0,"cache_bytes":0}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(hb_idle.status(), StatusCode::OK);
        let hb_json: serde_json::Value =
            serde_json::from_slice(&axum::body::to_bytes(hb_idle.into_body(), 1024 * 64).await.unwrap()).unwrap();
        assert_eq!(hb_json["residency_actions"][0]["model_id"], "HuggingFaceTB/SmolLM2-135M-Instruct");

        // 5. Dashboard & Export endpoints expose all required observability & persisted learning data!
        let dash_r = app
            .clone()
            .oneshot(Request::builder().method("GET").uri("/v1/planner/dashboard").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(dash_r.status(), StatusCode::OK);
        let dash_json: serde_json::Value =
            serde_json::from_slice(&axum::body::to_bytes(dash_r.into_body(), 1024 * 128).await.unwrap()).unwrap();
        assert_eq!(dash_json["total_workers"], 3);
        assert_eq!(dash_json["models"][0]["key"]["model_id"], "HuggingFaceTB/SmolLM2-135M-Instruct");
        assert!(!dash_json["recent_decisions"].as_array().unwrap().is_empty());

        let exp_r = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/planner/export")
                    .header("authorization", "Bearer test-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(exp_r.status(), StatusCode::OK);
        let exp_json: serde_json::Value =
            serde_json::from_slice(&axum::body::to_bytes(exp_r.into_body(), 1024 * 128).await.unwrap()).unwrap();
        assert_eq!(exp_json["schema_version"], 1);
        assert_eq!(exp_json["demand_series"].as_array().unwrap().len(), 1);
    }
}

#[cfg(test)]
mod cluster_tests;

#[cfg(test)]
mod ticket_gate_tests;

#[cfg(test)]
mod residency_sim;
