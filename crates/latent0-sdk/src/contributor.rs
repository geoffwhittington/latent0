//! Contribute compute from this process: register a worker, keep relays open at the
//! coordinator, and serve verified secret-sharing sessions in-process (no worker service,
//! no child process). Earnings arrive as credits for client-verified replies only.

use anyhow::{Context, Result, ensure};
use latent0_engine::node::{NodeConfig, PartyPool};
use latent0_proto::byte_stream::RelayShutdown;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct ContributorConfig {
    /// account API origin and a token with the `contribute` scope
    pub api_url: String,
    pub token: String,
    /// coordinator (relay) origin, e.g. https://relay.latent0.com
    pub coordinator_url: String,
    /// display name ("Home GPU"); the identity is managed automatically
    pub name: String,
    pub group: Option<String>,
    /// Additional connected pool slugs authorized for this worker (priority tier 1, after home pool `group`).
    pub connected_pools: Vec<String>,
    /// identity, verified-shard cache and ledgers live here
    pub data_dir: PathBuf,
    pub threads: usize,
    /// concurrent sessions (relay slots)
    pub slots: usize,
    pub memory_limit_bytes: u64,
    pub cache_limit_bytes: u64,
    pub gpu: Option<String>,
    /// hex Ed25519 key of the coordinator's model registry (verified shards)
    pub registry_public_key: String,
    /// serve other accounts' sessions (the network pool); false = only this account's
    pub network_pool: bool,
    /// trust-domain label for this account's own quorums (default: one per worker)
    pub operator: Option<String>,
    pub shared_cache_dir: Option<PathBuf>,
    /// network region label (e.g. "eu-west"): the scheduler prefers quorums inside the
    /// requester's region (fewer milliseconds per round); placement only, never trust
    pub region: Option<String>,
    /// Accept direct client links on this address (e.g. "0.0.0.0:7443") besides the relay, and
    /// advertise `direct_url` so clients skip the relay detour (Noise NK pinned either way).
    pub direct_listen: Option<String>,
    /// The public `ws://host:port` clients use for `direct_listen` (a port forward / cloud IP).
    pub direct_url: Option<String>,
    /// Whether this worker allows automatic signed self-upgrade (default true; when false,
    /// advertises `auto_upgrade:false` so rolling upgrades don't stall waiting on it).
    pub auto_upgrade: bool,
}

#[derive(Debug, Clone)]
pub enum ContributorEvent {
    Registered { worker_id: String },
    RelayReady { slots: usize },
    SessionDone { ok: bool, error: Option<String> },
    /// account credits changed (earned from verified work, or spent)
    Credits { available: i64, delta: i64 },
    /// coordinator (or API) issued a signed binary upgrade directive for this worker
    UpgradeRequested(crate::updater::UpgradeDirective),
    /// clear human-readable operational status update (preload start/finish, session details, etc.)
    Status { worker_id: String, message: String },
    Warning(String),
}

pub struct Contributor {
    pub worker_id: String,
    pub public_key: String,
    stop: Arc<AtomicBool>,
    offline_sent: Arc<AtomicBool>,
    pool: Arc<PartyPool>,
    shutdown: RelayShutdown,
    connected_relays: Arc<AtomicUsize>,
    threads: Vec<std::thread::JoinHandle<()>>,
    api: crate::Api,
    pub last_available: Arc<AtomicI64>,
}

/// Discover this host's primary non-loopback LAN IPv4 address via a zero-packet UDP route lookup.
/// Falls back to `127.0.0.1` when no LAN route is present.
pub fn discover_local_lan_ipv4() -> std::net::Ipv4Addr {
    for target in ["1.1.1.1:80", "8.8.8.8:80", "192.0.2.1:80"] {
        if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") {
            if sock.connect(target).is_ok() {
                if let Ok(std::net::SocketAddr::V4(v4)) = sock.local_addr() {
                    let ip = *v4.ip();
                    if !ip.is_loopback() && !ip.is_unspecified() && !ip.is_link_local() {
                        return ip;
                    }
                }
            }
        }
    }
    std::net::Ipv4Addr::LOCALHOST
}

fn slug(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    if s.is_empty() { "worker".into() } else { s.chars().take(40).collect() }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The coordinator bearer for this worker: the operator's master token when configured
/// (`LATENT0_COORDINATOR_TOKEN`, self-hosted networks), else a short-lived ticket from the API.
fn relay_bearer(api: &crate::Api, worker_id: &str) -> Result<String> {
    if let Some(t) = std::env::var("LATENT0_COORDINATOR_TOKEN").ok().filter(|t| !t.is_empty()) {
        return Ok(t);
    }
    api.worker_relay_ticket(worker_id)?
        .context("the API issues no relay tickets and LATENT0_COORDINATOR_TOKEN is not set")
}

fn ws_origin(http: &str) -> Result<String> {
    if let Some(r) = http.strip_prefix("https://") {
        Ok(format!("wss://{}", r.trim_end_matches('/')))
    } else if let Some(r) = http.strip_prefix("http://") {
        Ok(format!("ws://{}", r.trim_end_matches('/')))
    } else {
        anyhow::bail!("coordinator URL must use http(s)://")
    }
}

impl Contributor {
    /// Register and start serving. Returns once the worker is registered and its relays are
    /// being opened; sessions are served on background threads until [`Contributor::stop`]
    /// (or process exit).
    pub fn start(cfg: ContributorConfig, events: Option<Sender<ContributorEvent>>) -> Result<Self> {
        Self::start_inner(cfg, events, false)
    }

    /// Start with a dedicated, resizable CPU pool and apply the shard storage budgets.
    pub fn start_with_resource_limits(cfg: ContributorConfig, events: Option<Sender<ContributorEvent>>) -> Result<Self> {
        Self::start_inner(cfg, events, true)
    }

    fn start_inner(cfg: ContributorConfig, events: Option<Sender<ContributorEvent>>, limit_resources: bool) -> Result<Self> {
        ensure!(cfg.threads > 0 && (1..=16).contains(&cfg.slots), "threads must be > 0 and slots 1..=16");
        ensure!(!limit_resources || (cfg.slots == 1 && cfg.shared_cache_dir.is_none()), "resource limits require one slot and a dedicated disk cache");
        let emit = {
            let events = events.clone();
            move |e: ContributorEvent| {
                if let Some(tx) = &events {
                    let _ = tx.send(e);
                }
            }
        };
        std::fs::create_dir_all(&cfg.data_dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&cfg.data_dir, std::fs::Permissions::from_mode(0o700))?;
        }
        // automatic identity: Noise link key + stable worker id per data dir
        let identity_file = cfg.data_dir.join("identity.noise");
        if !identity_file.exists() {
            latent0_proto::noise::NoiseIdentity::generate()
                .and_then(|i| i.save_to(&identity_file))
                .map_err(|e| anyhow::anyhow!("create worker identity: {e}"))?;
        }
        let identity = latent0_proto::noise::NoiseIdentity::load_from(&identity_file).map_err(|e| anyhow::anyhow!("load worker identity: {e}"))?;
        let public_key = hex(&identity.public);
        let id_file = cfg.data_dir.join("worker_id");
        let worker_id = match std::fs::read_to_string(&id_file) {
            Ok(s) if !s.trim().is_empty() => s.trim().to_owned(),
            _ => {
                let id = format!("{}-{}", slug(&cfg.name), &public_key[..10]);
                std::fs::write(&id_file, &id)?;
                id
            }
        };
        let verified_dir = cfg.data_dir.join("verified");
        std::fs::create_dir_all(&verified_dir)?;
        let verified_id = latent0_engine::verify::load_or_create_identity_for(&verified_dir, cfg.operator.clone())?.id;
        // Apply a reduced disk budget before advertising the restarted worker. A shared
        // cache is managed collectively by its operator.
        if limit_resources {
            let cache = latent0_engine::cache::Cache::open_with_limit(verified_dir.join("cache"), cfg.cache_limit_bytes)?;
            cache.evict_for(0, &Default::default(), &mut Default::default())?;
        }
        let per_session_mem = cfg.memory_limit_bytes / cfg.slots as u64;
        let mut capabilities = vec![
            "secret-sharing".to_string(),
            "verified-shards".into(),
            "nat:udp-punch".into(),
            format!("sessions:{}", cfg.slots),
            format!("mem:{per_session_mem}"),
            format!("threads:{}", cfg.threads),
            format!("verified-id:{verified_id}"),
            format!("name:{}", cfg.name.chars().take(64).collect::<String>()),
        ];
        capabilities.extend(latent0_engine::node::hardware_capabilities());
        capabilities.extend(crate::version_capabilities());
        if !cfg.auto_upgrade {
            capabilities.push("auto_upgrade:false".into());
        }
        // S8: the shard cache on disk (the scheduler may place a piece larger than a slot's RAM up
        // to this size; the worker's LRU then streams the excess every token)
        capabilities.push(format!("disk:{}", cfg.cache_limit_bytes));
        if cfg.network_pool {
            capabilities.push("pool:network".into());
        }
        if let Some(op) = cfg.operator.as_ref().filter(|o| !o.is_empty()) {
            capabilities.push(format!("operator:{op}"));
        }
        if let Some(g) = cfg.group.as_ref().filter(|g| !g.is_empty()) {
            let clean: String = g.chars().take(64).collect();
            capabilities.push(format!("group:{clean}"));
            if clean != "network" && clean != "public" {
                capabilities.push(format!("pool:{clean}"));
            }
        }
        for cp in &cfg.connected_pools {
            let clean: String = cp.trim().chars().take(64).collect();
            if !clean.is_empty() && clean != "network" && clean != "public" {
                capabilities.push(format!("connected_pool:{clean}"));
                capabilities.push(format!("pool:{clean}"));
            }
        }
        capabilities.push("quant:q4_g32".into());
        let gpu_on = cfg.gpu.as_ref().is_some_and(|g| !g.is_empty());
        if gpu_on {
            capabilities.push("accel:gpu".into());
        }
        let (gpus, vram, unified) = detect_gpu_inventory(gpu_on, cfg.memory_limit_bytes);
        if gpus > 0 {
            capabilities.push(format!("gpus:{gpus}"));
        }
        if vram > 0 {
            capabilities.push(format!("vram:{vram}"));
        }
        if unified {
            capabilities.push("gpu_unified:1".into());
        }
        if let Some(r) = cfg.region.as_ref().filter(|r| !r.is_empty() && r.len() <= 64) {
            capabilities.push(format!("region:{r}"));
        }
        let direct_listener = match (&cfg.direct_listen, &cfg.direct_url) {
            (Some(bind), Some(url)) if url.starts_with("ws://") || url.starts_with("wss://") => {
                let l = std::net::TcpListener::bind(bind).with_context(|| format!("bind direct link listener {bind}"))?;
                capabilities.push(format!("direct:{url}"));
                Some(l)
            }
            (Some(_), _) => anyhow::bail!("--direct-listen needs --direct-url ws://<public host>:<port>"),
            (None, None) => {
                // Automatic direct local-network listener (zero-STUN LAN + loopback):
                // Binds `0.0.0.0:0` and advertises this host's LAN IPv4 (`direct:ws://<lan_ip>:<port>`)
                // so any client on the same office/home network (or same machine) drops directly to
                // local LAN TCP/WS without STUN or coordinator relay, while keeping the exact same
                // pinned Noise NK handshake + Freivalds verification.
                // Opt out via LATENT0_AUTO_DIRECT=0.
                let auto_on = !matches!(std::env::var("LATENT0_AUTO_DIRECT").ok().as_deref(), Some("0" | "false" | "no" | "off"));
                if auto_on {
                    let lan_ip = discover_local_lan_ipv4();
                    let bind_addr = if lan_ip.is_loopback() { "127.0.0.1:0" } else { "0.0.0.0:0" };
                    match std::net::TcpListener::bind(bind_addr).or_else(|_| std::net::TcpListener::bind("127.0.0.1:0")) {
                        Ok(l) => {
                            if let Ok(addr) = l.local_addr() {
                                let adv_ip = if addr.ip().is_loopback() {
                                    std::net::Ipv4Addr::LOCALHOST
                                } else {
                                    lan_ip
                                };
                                capabilities.push(format!("direct:ws://{adv_ip}:{}", addr.port()));
                                Some(l)
                            } else {
                                None
                            }
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        let coordinator = cfg.coordinator_url.trim_end_matches('/').to_owned();
        // relay bearers are tickets or the master token: never over plain ws to a remote host
        crate::api::check_origin(&coordinator)?;
        let endpoint = format!("{}/v1/workers/{worker_id}/session", ws_origin(&coordinator)?);
        let api = crate::Api::new(&cfg.api_url, &cfg.token)?;
        if let Err(e) = api.register_worker(&worker_id, &public_key, &endpoint, &capabilities) {
            if e.downcast_ref::<crate::ApiStatus>().is_some_and(|s| s.status == 426) {
                let dir = fetch_latest_upgrade(&coordinator).ok().flatten();
                return Err(crate::updater::UpgradeRequiredError {
                    reason: format!("{e:#}"),
                    directive: dir,
                }
                .into());
            }
            return Err(e).context("register worker with the account API");
        }
        let bearer = relay_bearer(&api, &worker_id)?;
        let reg_payload = json!({
            "worker_id": worker_id,
            "public_key": public_key,
            "platform": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            "capabilities": capabilities,
            "max_threads": cfg.threads,
            "max_memory_bytes": cfg.memory_limit_bytes,
            "max_cache_bytes": cfg.cache_limit_bytes,
            "schedule": [],
            "smart_mode": false,
            "endpoint_url": endpoint,
        });
        // If coordinator is temporarily offline at startup (e.g. restarting), retry with gradual
        // backoff up to 30m. Auth/conflict/426 upgrade errors return immediately.
        let initial_residency_actions = {
            let mut backoff = Duration::from_secs(1);
            loop {
                match coordinator_register_payload(&coordinator, &bearer, reg_payload.clone()) {
                    Ok(actions) => break actions,
                    Err(e) if is_transient_coordinator_error(&e) => {
                        emit(ContributorEvent::Warning(format!(
                            "coordinator offline during registration, retrying in {}s (max 30m): {e:#}",
                            backoff.as_secs().max(1)
                        )));
                        std::thread::sleep(backoff);
                        backoff = next_reconnect_backoff(backoff);
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        let reg_payload = Arc::new(reg_payload);
        emit(ContributorEvent::Registered { worker_id: worker_id.clone() });
        let node = NodeConfig {
            identity_file,
            party_id: 0,
            threads: cfg.threads,
            verified_worker_dir: Some(verified_dir),
            coordinator_public_key: Some(cfg.registry_public_key.clone()),
            operator: cfg.operator.clone(),
            memory_limit_bytes: Some(per_session_mem),
            cache_limit_bytes: Some(cfg.cache_limit_bytes),
            gpu: cfg.gpu.clone(),
            shared_cache_dir: cfg.shared_cache_dir.clone(),
            // Test-only fault-injection hook (never set in normal use; matches LATENT0_TEST_* hooks)
            malicious: std::env::var("LATENT0_TEST_MALICIOUS_MODE").ok().filter(|v| !v.trim().is_empty()),
        };
        let pool = Arc::new(if limit_resources {
            PartyPool::with_resource_limits(node)?
        } else {
            PartyPool::new(node)?
        });
        if let Err(e) = pool.prewarm() {
            emit(ContributorEvent::Warning(format!("prewarm skipped: {e:#}")));
        }
        if !initial_residency_actions.is_empty() {
            execute_residency_actions_async(
                initial_residency_actions,
                pool.clone(),
                coordinator.clone(),
                bearer.clone(),
                worker_id.clone(),
                emit.clone(),
            );
        }
        // direct links: each accepted TCP socket is authenticated by the same pinned Noise
        // handshake as a relayed one and served by the same party host pool
        // a client must present its API-minted session ticket, confirmed by our coordinator
        if let Some(listener) = direct_listener {
            let (pool, emit, api, worker_id, coordinator) = (pool.clone(), emit.clone(), api.clone(), worker_id.clone(), coordinator.clone());
            std::thread::spawn(move || {
                for socket in listener.incoming().flatten() {
                    let _ = socket.set_nodelay(true);
                    let (pool, emit, api, worker_id, coordinator) = (pool.clone(), emit.clone(), api.clone(), worker_id.clone(), coordinator.clone());
                    std::thread::spawn(move || {
                        let verify = |ticket: &str| -> bool {
                            relay_bearer(&api, &worker_id)
                                .and_then(|b| coordinator_post(&coordinator, &format!("/v1/workers/{worker_id}/verify-ticket"), &b, json!({"ticket": ticket})))
                                .is_ok()
                        };
                        let r = latent0_engine::node::serve_direct_connection(socket, &pool, &verify);
                        emit(ContributorEvent::SessionDone { ok: r.is_ok(), error: r.err().map(|e| format!("{e:#}")) });
                    });
                }
            });
        }
        let stop = Arc::new(AtomicBool::new(false));
        let offline_sent = Arc::new(AtomicBool::new(false));
        let shutdown = RelayShutdown::default();
        let connected_relays = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::with_capacity(cfg.slots + 1);
        // relay slots: each keeps one idle relay at the coordinator and serves one session
        for _slot in 0..cfg.slots {
            let (pool, stop, api, worker_id, endpoint, coordinator, reg_payload, emit) = (
                pool.clone(),
                stop.clone(),
                api.clone(),
                worker_id.clone(),
                endpoint.clone(),
                coordinator.clone(),
                reg_payload.clone(),
                emit.clone(),
            );
            let shutdown = shutdown.clone();
            let connected_relays = connected_relays.clone();
            threads.push(std::thread::spawn(move || {
                let mut backoff = Duration::from_secs(1);
                let mut relay_warned = false;
                while !stop.load(Ordering::SeqCst) {
                    let bearer = match relay_bearer(&api, &worker_id) {
                        Ok(b) => b,
                        Err(e) => {
                            emit(ContributorEvent::Warning(format!(
                                "relay credentials unavailable, retrying in {}s (max 30m): {e:#}",
                                backoff.as_secs().max(1)
                            )));
                            sleep_unless_stopped(backoff, &stop);
                            backoff = next_reconnect_backoff(backoff);
                            continue;
                        }
                    };
                    let started = Instant::now();
                    // test hook (`LATENT0_TEST_RELAY_VIA`): open the relay through another origin (a
                    // WAN-simulating proxy) while the advertised endpoint stays the coordinator's
                    let relay_endpoint = match std::env::var("LATENT0_TEST_RELAY_VIA").ok().filter(|v| !v.is_empty() && crate::api::check_origin(v).is_ok()) {
                        Some(via) => match (ws_origin(&via), endpoint.split_once("/v1/")) {
                            (Ok(o), Some((_, path))) => format!("{o}/v1/{path}"),
                            _ => endpoint.clone(),
                        },
                        None => endpoint.clone(),
                    };
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let mut connected = false;
                    let result = latent0_engine::node::serve_relay_connection_cancellable(
                        &relay_endpoint, &bearer, &pool, &shutdown, || {
                            connected_relays.fetch_add(1, Ordering::Relaxed);
                            connected = true;
                        },
                    );
                    if connected {
                        connected_relays.fetch_sub(1, Ordering::Relaxed);
                    }
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    match result {
                        Ok(()) => {
                            let elapsed_s = started.elapsed().as_secs_f64();
                            backoff = Duration::from_secs(1);
                            relay_warned = false;
                            emit(ContributorEvent::Status {
                                worker_id: worker_id.clone(),
                                message: format!("session completed in {elapsed_s:.1}s (verified by client); slot returned to ready pool"),
                            });
                            emit(ContributorEvent::SessionDone { ok: true, error: None });
                        }
                        Err(e) if latent0_engine::node::is_relay_connect_error(&e) => {
                            // The relay dropped before any session started (coordinator restart,
                            // network outage, or 404 after coordinator state reset). Gradually
                            // build exponential backoff up to 30m so workers survive long outages
                            // and reconnect automatically as soon as the coordinator returns.
                            let msg = format!("{e:#}");
                            if msg.contains("404") {
                                let _ = coordinator_register_payload(&coordinator, &bearer, (*reg_payload).clone());
                            }
                            if connected && started.elapsed() > Duration::from_secs(2) {
                                backoff = Duration::from_secs(1);
                                relay_warned = false;
                            }
                            if !relay_warned || backoff >= Duration::from_secs(10) {
                                emit(ContributorEvent::Warning(format!(
                                    "coordinator relay unavailable, reconnecting in {}s (max 30m): {msg}",
                                    backoff.as_secs().max(1)
                                )));
                                relay_warned = true;
                            }
                            sleep_unless_stopped(backoff, &stop);
                            backoff = next_reconnect_backoff(backoff);
                        }
                        Err(e) => {
                            // a session that ran and failed is always reported; one that fails
                            // fast again and again also backs off
                            emit(ContributorEvent::SessionDone { ok: false, error: Some(format!("{e:#}")) });
                            if started.elapsed() <= Duration::from_secs(2) {
                                sleep_unless_stopped(backoff, &stop);
                                backoff = next_reconnect_backoff(backoff);
                            } else {
                                backoff = Duration::from_secs(1);
                            }
                        }
                    }
                }
            }));
        }
        // Background UDP NAT hole-punch responder: long-polls the coordinator control plane for
        // punch offers (0 B inference payload on coordinator), discovers [lan, reflexive] UDP
        // candidates via STUN, punches directly to the client, and serves via pinned Noise_NK.
        if !matches!(std::env::var("LATENT0_P2P_UDP").ok().as_deref(), Some("0" | "false" | "no" | "off")) {
            let (pool, stop, api, worker_id, coordinator, emit) = (pool.clone(), stop.clone(), api.clone(), worker_id.clone(), coordinator.clone(), emit.clone());
            threads.push(std::thread::spawn(move || {
                let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(14)).build();
                let mut backoff = Duration::from_millis(250);
                while !stop.load(Ordering::SeqCst) {
                    let Ok(bearer) = relay_bearer(&api, &worker_id) else {
                        sleep_unless_stopped(Duration::from_secs(3), &stop);
                        continue;
                    };
                    let url = format!("{coordinator}/v1/p2p/punch/poll/{worker_id}");
                    let resp = agent
                        .get(&url)
                        .set("Authorization", &format!("Bearer {bearer}"))
                        .call();
                    match resp {
                        Ok(r) if r.status() == 204 => {
                            backoff = Duration::from_millis(250);
                            continue;
                        }
                        Ok(r) => {
                            backoff = Duration::from_millis(250);
                            let Ok(offer) = r.into_json::<serde_json::Value>() else { continue };
                            let Some(session_id) = offer["session_id"].as_str().map(str::to_owned) else { continue };
                            let Some(token_hex) = offer["punch_token_hex"].as_str() else { continue };
                            let Some(conn_id) = offer["conn_id"].as_u64() else { continue };
                            let peer_cands: Vec<std::net::SocketAddr> = offer["client_candidates"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(|v| v.as_str()?.parse().ok())
                                .collect();
                            let Ok(tok_vec) = (0..16)
                                .map(|i| u8::from_str_radix(&token_hex[i * 2..i * 2 + 2], 16))
                                .collect::<Result<Vec<u8>, _>>()
                            else {
                                continue;
                            };
                            if tok_vec.len() != 16 || peer_cands.is_empty() {
                                continue;
                            }
                            let mut punch_token = [0u8; 16];
                            punch_token.copy_from_slice(&tok_vec);
                            let (pool, api, worker_id, coordinator, emit, bearer_now) = (pool.clone(), api.clone(), worker_id.clone(), coordinator.clone(), emit.clone(), bearer.clone());
                            std::thread::spawn(move || {
                                let Ok((sock, my_cands)) = latent0_proto::byte_stream::bind_and_gather_udp_candidates_blocking(
                                    Some(&coordinator),
                                    Some(&bearer_now),
                                    true,
                                    Duration::from_millis(500),
                                ) else {
                                    return;
                                };
                                let cand_strs: Vec<String> = my_cands.iter().map(ToString::to_string).collect();
                                let _ = coordinator_post(
                                    &coordinator,
                                    &format!("/v1/p2p/punch/answer/{session_id}"),
                                    &bearer_now,
                                    json!({"session_id": session_id, "worker_candidates": cand_strs}),
                                );
                                let verify = |ticket: &str| -> bool {
                                    coordinator_post(&coordinator, &format!("/v1/workers/{worker_id}/verify-ticket"), &bearer_now, json!({"ticket": ticket}))
                                        .or_else(|_| {
                                            relay_bearer(&api, &worker_id)
                                                .and_then(|b| coordinator_post(&coordinator, &format!("/v1/workers/{worker_id}/verify-ticket"), &b, json!({"ticket": ticket})))
                                        })
                                        .is_ok()
                                };
                                let r = latent0_engine::node::serve_direct_udp(sock, &peer_cands, punch_token, conn_id, &pool, &verify);
                                match r {
                                    Ok(_) => emit(ContributorEvent::SessionDone { ok: true, error: None }),
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        if msg.contains("UDP hole punch") {
                                            // Normal NAT fallback: client automatically switches to the
                                            // encrypted WebSocket relay without losing the session.
                                            emit(ContributorEvent::Status {
                                                worker_id: worker_id.clone(),
                                                message: "direct UDP punch timed out (NAT/firewall); falling back to encrypted relay".into(),
                                            });
                                        } else {
                                            emit(ContributorEvent::SessionDone { ok: false, error: Some(msg) });
                                        }
                                    }
                                }
                            });
                        }
                        Err(_) => {
                            sleep_unless_stopped(backoff, &stop);
                            backoff = next_reconnect_backoff(backoff);
                        }
                    }
                }
            }));
        }
        emit(ContributorEvent::RelayReady { slots: cfg.slots });
        let last_available = Arc::new(AtomicI64::new(i64::MIN));
        // heartbeats (API + coordinator) and credit updates
        {
            let (stop, offline_sent, api, worker_id, coordinator, reg_payload, last, emit) = (
                stop.clone(),
                offline_sent.clone(),
                api.clone(),
                worker_id.clone(),
                coordinator.clone(),
                reg_payload.clone(),
                last_available.clone(),
                emit.clone(),
            );
            let pool_for_reports = pool.clone();
            threads.push(std::thread::spawn(move || {
                let mut tick = 0u64;
                let mut upgrade_noted = false;
                let mut last_upgrade_emitted: Option<(String, String, String)> = None;
                let mut api_down = false;
                let mut api_backoff = Duration::from_secs(2);
                let mut next_api_hb = Instant::now();
                let mut coord_down = false;
                let mut coord_backoff = Duration::from_secs(1);
                let mut next_coord_hb = Instant::now();
                let hb_interval_s: u64 = std::env::var("LATENT0_HEARTBEAT_INTERVAL_S")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(5)
                    .clamp(1, 30);
                while !stop.load(Ordering::SeqCst) {
                    if tick % hb_interval_s == 0 {
                        let res_snap = pool_for_reports.residency_snapshot();
                        let residency = res_snap
                            .as_ref()
                            .and_then(|s| serde_json::to_value(s).ok());
                        let mut api_outdated = false;
                        if Instant::now() >= next_api_hb {
                            match api.heartbeat_with_residency(&worker_id, "available", residency) {
                                Ok(v) => {
                                    if api_down {
                                        api_down = false;
                                        api_backoff = Duration::from_secs(2);
                                        emit(ContributorEvent::Warning("reconnected to API".into()));
                                    }
                                    next_api_hb = Instant::now();
                                    // tell the user once per run that a newer release exists
                                    if let Some(latest) = v["latest_version"].as_str() {
                                        if !upgrade_noted && crate::newer(latest, &crate::effective_version()) {
                                            upgrade_noted = true;
                                            emit(ContributorEvent::Warning(format!("latent0 {latest} is available (this is {}); upgrade when convenient", crate::effective_version())));
                                        }
                                    }
                                }
                                // outdated builds are not scheduled: say so and fetch signed upgrade directive
                                Err(e) if e.downcast_ref::<crate::ApiStatus>().is_some_and(|s| s.status == 426) => {
                                    api_outdated = true;
                                    if tick % 300 == 0 {
                                        emit(ContributorEvent::Warning(format!("this latent0 ({}) can no longer serve the network: {e:#}", crate::effective_version())));
                                    }
                                }
                                Err(e) => {
                                    let wait_s = api_backoff.as_secs().max(2);
                                    if !api_down || api_backoff >= Duration::from_secs(15) {
                                        emit(ContributorEvent::Warning(format!(
                                            "API temporarily unavailable, reconnecting in {wait_s}s: {e:#}"
                                        )));
                                    }
                                    api_down = true;
                                    next_api_hb = Instant::now() + api_backoff;
                                    api_backoff = (api_backoff * 2).min(Duration::from_secs(30));
                                }
                            }
                        }
                        if Instant::now() >= next_coord_hb {
                            if let Ok(b) = relay_bearer(&api, &worker_id) {
                                let shards_payload = res_snap.as_ref().map(residency_shards_for_planner);
                                match coordinator_heartbeat(&coordinator, &b, &worker_id, "available", shards_payload) {
                                    Ok((Some(dir), _actions)) => {
                                        if coord_down {
                                            coord_down = false;
                                            emit(ContributorEvent::Warning("reconnected to coordinator".into()));
                                        }
                                        coord_backoff = Duration::from_secs(1);
                                        next_coord_hb = Instant::now();
                                        let (sig_key, art_url) = dir
                                            .artifact_for(&crate::updater::current_platform())
                                            .map(|a| (a.sha256, a.url))
                                            .unwrap_or_default();
                                        let tag = (dir.version.clone(), sig_key, art_url);
                                        if dir.applies_to(&crate::effective_version()) && last_upgrade_emitted.as_ref() != Some(&tag) {
                                            last_upgrade_emitted = Some(tag);
                                            emit(ContributorEvent::UpgradeRequested(dir));
                                        }
                                    }
                                    Ok((None, actions)) => {
                                        if coord_down {
                                            coord_down = false;
                                            emit(ContributorEvent::Warning("reconnected to coordinator".into()));
                                        }
                                        coord_backoff = Duration::from_secs(1);
                                        next_coord_hb = Instant::now();
                                        if !actions.is_empty() && !api_outdated {
                                            execute_residency_actions_async(
                                                actions,
                                                pool_for_reports.clone(),
                                                coordinator.clone(),
                                                b.clone(),
                                                worker_id.clone(),
                                                emit.clone(),
                                            );
                                        }
                                        if api_outdated {
                                            if let Ok(Some(dir)) = fetch_worker_upgrade(&coordinator, &b, &worker_id)
                                                .or_else(|_| fetch_latest_upgrade(&coordinator))
                                            {
                                                let (sig_key, art_url) = dir
                                                    .artifact_for(&crate::updater::current_platform())
                                                    .map(|a| (a.sha256, a.url))
                                                    .unwrap_or_default();
                                                let tag = (dir.version.clone(), sig_key, art_url);
                                                if dir.applies_to(&crate::effective_version()) && last_upgrade_emitted.as_ref() != Some(&tag) {
                                                    last_upgrade_emitted = Some(tag);
                                                    emit(ContributorEvent::UpgradeRequested(dir));
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        if msg.contains("404") {
                                            // Coordinator restarted with fresh state: re-register automatically!
                                            match coordinator_register_payload(&coordinator, &b, (*reg_payload).clone()) {
                                                Ok(actions) => {
                                                    coord_backoff = Duration::from_secs(1);
                                                    next_coord_hb = Instant::now();
                                                    emit(ContributorEvent::Warning("re-registered with restarted coordinator".into()));
                                                    if !actions.is_empty() {
                                                        execute_residency_actions_async(
                                                            actions,
                                                            pool_for_reports.clone(),
                                                            coordinator.clone(),
                                                            b.clone(),
                                                            worker_id.clone(),
                                                            emit.clone(),
                                                        );
                                                    }
                                                }
                                                Err(re) => {
                                                    if let Some(upg) = re.downcast_ref::<crate::updater::UpgradeRequiredError>() {
                                                        if let Some(dir) = upg.directive.clone() {
                                                            emit(ContributorEvent::UpgradeRequested(dir));
                                                        }
                                                    } else {
                                                        emit(ContributorEvent::Warning(format!(
                                                            "coordinator re-register failed, retrying in {}s (max 30m): {re:#}",
                                                            coord_backoff.as_secs().max(1)
                                                        )));
                                                        next_coord_hb = Instant::now() + coord_backoff;
                                                        coord_backoff = next_reconnect_backoff(coord_backoff);
                                                    }
                                                }
                                            }
                                        } else {
                                            coord_down = true;
                                            emit(ContributorEvent::Warning(format!(
                                                "coordinator heartbeat failed, retrying in {}s (max 30m): {msg}",
                                                coord_backoff.as_secs().max(1)
                                            )));
                                            next_coord_hb = Instant::now() + coord_backoff;
                                            coord_backoff = next_reconnect_backoff(coord_backoff);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // attest verified work for settlement (each finished session's signed receipts)
                    let served: Vec<(String, String, u64)> = std::mem::take(&mut *pool_for_reports.stats.served.lock().unwrap_or_else(|e| e.into_inner()));
                    for (job, part, n) in served {
                        if let Err(e) = api.report_usage(&worker_id, &job, &part, n) {
                            emit(ContributorEvent::Warning(format!("usage report: {e:#}")));
                        }
                    }
                    if tick % 2 == 0 {
                        if let Ok(c) = api.credits() {
                            let prev = last.swap(c.available, Ordering::SeqCst);
                            if prev != i64::MIN && prev != c.available {
                                emit(ContributorEvent::Credits { available: c.available, delta: c.available - prev });
                            }
                        }
                    }
                    tick += 1;
                    std::thread::sleep(Duration::from_secs(1));
                }
                if !offline_sent.swap(true, Ordering::SeqCst) {
                    let _ = api.heartbeat(&worker_id, "offline");
                }
                if let Ok(b) = relay_bearer(&api, &worker_id) {
                    let _ = coordinator_heartbeat(&coordinator, &b, &worker_id, "paused", None);
                }
            }));
        }
        Ok(Self { worker_id, public_key, stop, offline_sent, pool, api, last_available, shutdown, connected_relays, threads })
    }

    /// Sessions served so far (started, ok, failed).
    pub fn sessions(&self) -> (u64, u64, u64) {
        let s = &self.pool.stats;
        (s.sessions_started.load(Ordering::Relaxed), s.sessions_ok.load(Ordering::Relaxed), s.sessions_failed.load(Ordering::Relaxed))
    }

    /// Worker relay sockets open at the coordinator, including idle sockets.
    pub fn connected_relays(&self) -> usize {
        self.connected_relays.load(Ordering::Relaxed)
    }

    /// Number of authenticated sessions currently running.
    pub fn active_sessions(&self) -> u64 {
        self.pool.stats.sessions_active.load(Ordering::Relaxed)
    }

    /// Close this worker's relays, wait for local work and heartbeats to finish, and
    /// report completed work. Use this before restarting a contributor in the same process.
    pub fn shutdown(mut self) -> (u64, u64, u64) {
        self.stop.store(true, Ordering::SeqCst);
        self.shutdown.cancel();
        for thread in self.threads.drain(..) {
            if thread.join().is_err() {
                eprintln!("a contributor thread panicked during shutdown");
            }
        }
        self.flush_usage();
        self.sessions()
    }

    /// Stop accepting new sessions and mark the worker offline immediately so the scheduler
    /// and live dashboard never see a phantom worker. Idempotent (safe from Drop too).
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.shutdown.cancel();
        if !self.offline_sent.swap(true, Ordering::SeqCst) {
            let _ = self.api.heartbeat(&self.worker_id, "offline");
        }
        self.flush_usage();
    }

    fn flush_usage(&self) {
        // attest finished sessions now: the process may exit before the background reporter
        let served: Vec<(String, String, u64)> = std::mem::take(&mut *self.pool.stats.served.lock().unwrap_or_else(|e| e.into_inner()));
        for (job, part, n) in served {
            let _ = self.api.report_usage(&self.worker_id, &job, &part, n);
        }
    }
}

impl Drop for Contributor {
    fn drop(&mut self) {
        if !self.threads.is_empty() {
            self.stop();
        }
    }
}

/// Sleep up to `d`, waking early when `stop` is set (keeps shutdown prompt during backoff).
fn sleep_unless_stopped(d: Duration, stop: &AtomicBool) {
    let end = Instant::now() + d;
    while !stop.load(Ordering::SeqCst) {
        let now = Instant::now();
        if now >= end {
            break;
        }
        std::thread::sleep((end - now).min(Duration::from_millis(100)));
    }
}

fn parse_upgrade_from_body(body: &str) -> Option<crate::updater::UpgradeDirective> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let upg = v.get("upgrade").filter(|x| !x.is_null()).unwrap_or(&v);
    serde_json::from_value(upg.clone()).ok()
}

fn fetch_latest_upgrade(coordinator: &str) -> Result<Option<crate::updater::UpgradeDirective>> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(10)).build();
    let url = format!("{}/v1/upgrade/latest", coordinator.trim_end_matches('/'));
    match agent.get(&url).call() {
        Ok(resp) if resp.status() == 204 => Ok(None),
        Ok(resp) => {
            let text = resp.into_string().unwrap_or_default();
            Ok(parse_upgrade_from_body(&text))
        }
        Err(_) => Ok(None),
    }
}

fn fetch_worker_upgrade(coordinator: &str, bearer: &str, worker_id: &str) -> Result<Option<crate::updater::UpgradeDirective>> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(10)).build();
    let url = format!("{}/v1/workers/{worker_id}/upgrade", coordinator.trim_end_matches('/'));
    match agent.get(&url).set("Authorization", &format!("Bearer {bearer}")).call() {
        Ok(resp) if resp.status() == 204 => Ok(None),
        Ok(resp) => {
            let text = resp.into_string().unwrap_or_default();
            Ok(parse_upgrade_from_body(&text))
        }
        Err(_) => Ok(None),
    }
}

/// Maximum reconnect backoff when the coordinator is offline (30 minutes).
pub const MAX_RECONNECT_BACKOFF: Duration = Duration::from_secs(30 * 60);

/// Gradual exponential backoff (`1.5×` per failure, building slowly from ~1s up to 30 minutes).
pub fn next_reconnect_backoff(cur: Duration) -> Duration {
    let base = cur.max(Duration::from_secs(1));
    let ms = base.as_millis().saturating_mul(3) / 2;
    let bumped = Duration::from_millis(ms.max(base.as_millis() + 500) as u64);
    bumped.min(MAX_RECONNECT_BACKOFF)
}

fn is_transient_coordinator_error(err: &anyhow::Error) -> bool {
    if err.downcast_ref::<crate::updater::UpgradeRequiredError>().is_some() {
        return false;
    }
    let msg = format!("{err:#}");
    // Permanent client/auth/conflict rejections must not retry forever
    if msg.contains("coordinator answered 400")
        || msg.contains("coordinator answered 401")
        || msg.contains("coordinator answered 403")
        || msg.contains("coordinator answered 409")
        || msg.contains("coordinator answered 426")
    {
        return false;
    }
    true
}

fn coordinator_register_payload(
    coordinator: &str,
    bearer: &str,
    body: serde_json::Value,
) -> Result<Vec<serde_json::Value>> {
    match coordinator_post_raw(coordinator, "/v1/workers/register", bearer, body) {
        Ok((200..=299, text)) => Ok(parse_residency_actions_from_body(&text)),
        Ok((426, text)) => {
            let directive = parse_upgrade_from_body(&text).or_else(|| fetch_latest_upgrade(coordinator).ok().flatten());
            Err(crate::updater::UpgradeRequiredError {
                reason: if text.is_empty() { "coordinator requires worker upgrade (426)".into() } else { text },
                directive,
            }
            .into())
        }
        Ok((code, text)) => anyhow::bail!(
            "register worker with the coordinator: HTTP {code}: {}",
            crate::api::summarize_http_error(code, &text)
        ),
        Err(e) => Err(e).context("register worker with the coordinator"),
    }
}

static DIGEST_TO_MODEL: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, String>>> =
    std::sync::OnceLock::new();
static IN_FLIGHT_PRELOADS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashSet<(String, String, usize, usize)>>,
> = std::sync::OnceLock::new();

fn remember_digest_model(digest: &str, model_id: &str) {
    if digest.is_empty() || model_id.is_empty() || model_id.starts_with("sha256:") {
        return;
    }
    let map = DIGEST_TO_MODEL.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(mut g) = map.lock() {
        g.insert(digest.to_owned(), model_id.to_owned());
    }
}

fn canonical_model_for_digest(digest: &str) -> String {
    let map = DIGEST_TO_MODEL.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(g) = map.lock() {
        if let Some(m) = g.get(digest) {
            return m.clone();
        }
    }
    digest.to_owned()
}

fn residency_shards_for_planner(snap: &latent0_engine::worker::ResidencySnapshot) -> serde_json::Value {
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let shards: Vec<serde_json::Value> = snap
        .resident_models
        .iter()
        .map(|m| {
            let model_id = canonical_model_for_digest(&m.model_digest);
            json!({
                "model_id": model_id,
                "model_digest": m.model_digest,
                "piece_index": 0,
                "num_pieces": 1,
                "tier": "execution_ready",
                "bytes": m.bytes,
                "loaded_at_unix_s": now_s,
                "last_used_unix_s": now_s,
                "pinned_for_inference": false,
                "speculative": false,
                "served_request": true
            })
        })
        .collect();
    serde_json::Value::Array(shards)
}

fn parse_residency_actions_from_body(body: &str) -> Vec<serde_json::Value> {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.get("residency_actions").and_then(|a| a.as_array()).cloned())
        .unwrap_or_default()
}

/// Execute proactive residency actions (`evict`, `download`, `compile_bake`, `preload_ram`,
/// `preload_gpu`) in a background thread strictly while hosts are idle (`Pool::prefetch` /
/// `Pool::evict_model` use `try_lock` so active inference is NEVER interrupted, and Ed25519
/// manifest + SHA-256 shard verification is always enforced). Deduplicates in-flight preloads
/// and quietly skips models already resident in RAM while still ACKing with the resolved digest.
fn execute_residency_actions_async<F>(
    actions: Vec<serde_json::Value>,
    pool: Arc<PartyPool>,
    coordinator: String,
    bearer: String,
    worker_id: String,
    emit: F,
) where
    F: Fn(ContributorEvent) + Send + Sync + 'static,
{
    let cdn = std::env::var("LATENT0_CDN_URL")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://registry.latent0.com".into());
    std::thread::spawn(move || {
        let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(20)).build();
        let inflight = IN_FLIGHT_PRELOADS.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
        for mut act in actions {
            let kind = act["kind"].as_str().unwrap_or("").to_owned();
            let model_id = act["model_id"].as_str().unwrap_or("").to_owned();
            let digest_in = act["model_digest"].as_str().unwrap_or("").to_owned();
            if kind == "evict" {
                let target = if !digest_in.is_empty() { digest_in.as_str() } else { model_id.as_str() };
                if !target.is_empty() {
                    emit(ContributorEvent::Status {
                        worker_id: worker_id.clone(),
                        message: format!("evicting idle model {model_id} from RAM cache per planner"),
                    });
                    let _ = pool.evict_model(target);
                    let _ = coordinator_post(
                        &coordinator,
                        &format!("/v1/planner/actions/{worker_id}/ack"),
                        &bearer,
                        act.clone(),
                    );
                }
                continue;
            }
            let digest = if !digest_in.is_empty() {
                digest_in.clone()
            } else {
                let aliases_url = format!("{}/aliases.json", cdn.trim_end_matches('/'));
                let Ok(resp) = agent.get(&aliases_url).call() else { continue };
                let Ok(map) = resp.into_json::<std::collections::BTreeMap<String, String>>() else { continue };
                let Some(d) = map
                    .get(&format!("{model_id}#fused"))
                    .or_else(|| map.get(&format!("{model_id}#unfused")))
                    .or_else(|| map.get(&model_id))
                    .cloned()
                else {
                    continue;
                };
                d
            };
            remember_digest_model(&digest, &model_id);
            act["model_digest"] = json!(digest);

            let num_pieces = act["num_pieces"].as_u64().unwrap_or(1).max(1) as usize;
            let piece_idx = (act["piece_index"].as_u64().unwrap_or(0) as usize).min(num_pieces - 1);

            // Fast path: already resident in RAM -> ACK with resolved digest quietly (no spam!).
            if let Some(snap) = pool.residency_snapshot() {
                if snap.resident_models.iter().any(|m| m.model_digest == digest && m.bytes > 0) {
                    let _ = coordinator_post(
                        &coordinator,
                        &format!("/v1/planner/actions/{worker_id}/ack"),
                        &bearer,
                        act.clone(),
                    );
                    continue;
                }
            }

            let dedup_key = (worker_id.clone(), digest.clone(), piece_idx, num_pieces);
            {
                let mut g = inflight.lock().unwrap_or_else(|e| e.into_inner());
                if !g.insert(dedup_key.clone()) {
                    continue;
                }
            }

            let hex = digest.trim_start_matches("sha256:");
            let man_url = format!("{}/manifests/{hex}.json", cdn.trim_end_matches('/'));
            let manifest_res = agent.get(&man_url).call().ok().and_then(|r| r.into_string().ok());
            let Some(man_text) = manifest_res else {
                inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&dedup_key);
                continue;
            };
            let Ok(man_val) = serde_json::from_str::<serde_json::Value>(&man_text) else {
                inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&dedup_key);
                continue;
            };
            let num_layers = man_val["body"]["architecture"]["num_layers"].as_u64().unwrap_or(0) as usize;
            let total_layers = num_layers + 1;
            let start = (piece_idx * total_layers) / num_pieces;
            let end = (((piece_idx + 1) * total_layers) / num_pieces).max(start + 1).min(total_layers);
            emit(ContributorEvent::Status {
                worker_id: worker_id.clone(),
                message: format!(
                    "preloading {model_id} L{start}..{end} (piece {}/{num_pieces}) from {cdn}...",
                    piece_idx + 1
                ),
            });
            let job = json!({
                "job_id": act["action_id"].as_str().unwrap_or("residency-preload"),
                "attempt_id": "planner-preload",
                "model_digest": digest,
                "slot": 0,
                "piece": [start, end],
                "cdn": cdn,
            });
            let Ok(job_bytes) = serde_json::to_vec(&job) else {
                inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&dedup_key);
                continue;
            };
            let t_pre = Instant::now();
            match pool.prefetch(&job_bytes, man_text.as_bytes()) {
                Ok(rep) => {
                    let dl_mb = rep.fetch.bytes_downloaded as f64 / (1024.0 * 1024.0);
                    let ram_mb = rep.resident.resident_bytes as f64 / (1024.0 * 1024.0);
                    let cache_note = if rep.fetch.bytes_downloaded == 0 {
                        "0.0 MB downloaded (cached)".to_owned()
                    } else {
                        format!("{dl_mb:.1} MB downloaded")
                    };
                    emit(ContributorEvent::Status {
                        worker_id: worker_id.clone(),
                        message: format!(
                            "ready: {model_id} L{start}..{end} ({} shards, {cache_note}, {ram_mb:.1} MB in RAM) in {:.1}s",
                            rep.shard_digests.len(),
                            t_pre.elapsed().as_secs_f64()
                        ),
                    });
                    let _ = coordinator_post(
                        &coordinator,
                        &format!("/v1/planner/actions/{worker_id}/ack"),
                        &bearer,
                        act.clone(),
                    );
                }
                Err(e) => {
                    let msg = e.to_string();
                    if !msg.starts_with("busy:") {
                        emit(ContributorEvent::Warning(format!(
                            "[{worker_id}] preload {model_id} L{start}..{end} failed after {:.1}s: {msg}",
                            t_pre.elapsed().as_secs_f64()
                        )));
                    }
                }
            }
            inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&dedup_key);
        }
    });
}

fn coordinator_heartbeat(
    coordinator: &str,
    bearer: &str,
    worker_id: &str,
    state: &str,
    residency_shards: Option<serde_json::Value>,
) -> Result<(Option<crate::updater::UpgradeDirective>, Vec<serde_json::Value>)> {
    let mut payload = json!({"state": state, "threads_in_use": 0, "memory_bytes": 0, "cache_bytes": 0});
    if let Some(shards) = residency_shards {
        payload["residency_shards"] = shards;
    }
    match coordinator_post_raw(
        coordinator,
        &format!("/v1/workers/{worker_id}/heartbeat"),
        bearer,
        payload,
    ) {
        Ok((204, _)) => Ok((None, Vec::new())),
        Ok((200..=299, text)) => Ok((parse_upgrade_from_body(&text), parse_residency_actions_from_body(&text))),
        Ok((426, text)) => Ok((
            parse_upgrade_from_body(&text).or_else(|| fetch_latest_upgrade(coordinator).ok().flatten()),
            Vec::new(),
        )),
        Ok((code, text)) => anyhow::bail!(
            "coordinator heartbeat: HTTP {code}: {}",
            crate::api::summarize_http_error(code, &text)
        ),
        Err(e) => Err(e).context("coordinator heartbeat"),
    }
}

fn coordinator_post(coordinator: &str, path: &str, bearer: &str, body: serde_json::Value) -> Result<()> {
    match coordinator_post_raw(coordinator, path, bearer, body)? {
        (200..=299, _) => Ok(()),
        (code, text) => anyhow::bail!(
            "coordinator answered HTTP {code}: {}",
            crate::api::summarize_http_error(code, &text)
        ),
    }
}

/// POST to the coordinator, following cluster ownership redirects (307) by hand: ureq does
/// not follow a 307 for POST and would report it as success. The bearer is re-sent only to
/// the same scheme and host (a cluster peer behind the same name) or a peer listed in
/// `LATENT0_COORDINATOR_PEERS`, at most 3 hops.
fn coordinator_post_raw(coordinator: &str, path: &str, bearer: &str, body: serde_json::Value) -> Result<(u16, String)> {
    let agent = ureq::AgentBuilder::new().redirects(0).timeout(Duration::from_secs(30)).build();
    let origin_of = |u: &str| -> Option<(String, String)> {
        let (scheme, rest) = u.split_once("://")?;
        let auth = rest.split('/').next()?;
        if auth.contains('@') {
            return None;
        }
        let host = auth.rsplit_once(':').map_or(auth, |(h, _)| h).to_ascii_lowercase();
        Some((scheme.to_ascii_lowercase(), host))
    };
    let base = origin_of(coordinator).context("bad coordinator URL")?;
    let peers: Vec<String> = std::env::var("LATENT0_COORDINATOR_PEERS").unwrap_or_default().split(',').map(|p| p.trim().trim_end_matches('/').to_owned()).filter(|p| !p.is_empty()).collect();
    let mut url = format!("{coordinator}{path}");
    for _ in 0..4 {
        let r = agent.post(&url).set("Authorization", &format!("Bearer {bearer}")).send_json(body.clone());
        match r {
            Ok(resp) if (300..400).contains(&resp.status()) => {
                let loc = resp.header("location").context("redirect without Location")?.to_owned();
                let o = origin_of(&loc).context("untrusted redirect")?;
                let trusted = o == base || peers.iter().any(|p| loc.starts_with(&format!("{p}/")));
                ensure!(trusted, "refusing to follow a coordinator redirect off the cluster: {loc}");
                crate::api::check_origin(&loc)?;
                url = loc;
            }
            Ok(resp) => {
                let status = resp.status();
                let text = resp.into_string().unwrap_or_default();
                return Ok((status, text));
            }
            Err(ureq::Error::Status(code, resp)) => {
                let text = resp.into_string().unwrap_or_default();
                return Ok((code, text));
            }
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::bail!("too many coordinator redirects")
}

/// Detect connected GPUs, video memory (bytes), and whether memory is unified (e.g. Apple Silicon
/// M-series Macs).
///
/// - On Apple Silicon (`macos` + `aarch64`), M-series unified memory is shared between CPU and
///   Metal GPU; Apple's Metal `recommendedMaxWorkingSetSize` is ~75% of total physical RAM, so
///   we report `1` unified GPU with `min(75% of physical RAM, worker memory budget)` (or 75% of
///   physical RAM if no budget is set) and `unified = true`.
/// - On Linux/Windows discrete GPUs, probes NVIDIA (`nvidia-smi`) or AMD/DRM sysfs
///   (`/sys/class/drm/card*/device/mem_info_vram_total`) for exact GPU count and total VRAM bytes.
pub fn detect_gpu_inventory(gpu_enabled: bool, max_memory_bytes: u64) -> (u32, u64, bool) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let _ = gpu_enabled;
        let total_ram = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let metal_budget = if total_ram > 0 {
            (total_ram.saturating_mul(3)) / 4
        } else {
            max_memory_bytes
        };
        let unified_vram = if max_memory_bytes > 0 && metal_budget > 0 {
            max_memory_bytes.min(metal_budget)
        } else {
            metal_budget.max(max_memory_bytes)
        };
        return (1, unified_vram, true);
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = max_memory_bytes;
        // 1. NVIDIA discrete GPUs via `nvidia-smi` (MiB per GPU, one line per device)
        if let Ok(out) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                let mut count = 0u32;
                let mut total_mib = 0u64;
                for line in text.lines() {
                    if let Ok(mib) = line.trim().parse::<u64>() {
                        if mib > 0 {
                            count += 1;
                            total_mib = total_mib.saturating_add(mib);
                        }
                    }
                }
                if count > 0 {
                    return (count, total_mib.saturating_mul(1024 * 1024), false);
                }
            }
        }
        // 2. Linux AMD/DRM sysfs (`mem_info_vram_total` in bytes)
        #[cfg(target_os = "linux")]
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            let mut count = 0u32;
            let mut total_bytes = 0u64;
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if !s.starts_with("card") || s.contains('-') {
                    continue;
                }
                let p = entry.path().join("device/mem_info_vram_total");
                if let Ok(raw) = std::fs::read_to_string(p) {
                    if let Ok(bytes) = raw.trim().parse::<u64>() {
                        if bytes > 0 {
                            count += 1;
                            total_bytes = total_bytes.saturating_add(bytes);
                        }
                    }
                }
            }
            if count > 0 {
                return (count, total_bytes, false);
            }
        }
        // 3. Fallback: GPU enabled via wgpu/Vulkan/DX12 without vendor VRAM query
        if gpu_enabled {
            (1, 0, false)
        } else {
            (0, 0, false)
        }
    }
}

#[cfg(test)]
mod reconnect_tests {
    use super::*;

    #[test]
    fn reconnect_backoff_builds_gradually_up_to_30_minutes() {
        let mut b = Duration::from_secs(1);
        let mut steps = 0usize;
        let mut prev = Duration::ZERO;
        while b < MAX_RECONNECT_BACKOFF {
            assert!(b > prev, "backoff must strictly increase before cap");
            prev = b;
            b = next_reconnect_backoff(b);
            steps += 1;
            assert!(steps < 100, "backoff must converge within reasonable steps");
        }
        assert_eq!(b, Duration::from_secs(30 * 60));
        assert!(steps >= 15, "backoff should build gradually (got {steps} steps)");
        assert_eq!(next_reconnect_backoff(b), MAX_RECONNECT_BACKOFF);
    }
}
