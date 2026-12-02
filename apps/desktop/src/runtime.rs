use crate::settings::{Login, PoolOption, Preferences, Resources, SLOTS, WorkerAccount};
use latent0_sdk::{
    Api, ApiStatus, Contributor, ContributorConfig, ContributorEvent,
    profile::{DEFAULT_API_URL, DEFAULT_COORDINATOR_PUBKEY, DEFAULT_COORDINATOR_URL},
};

/// Fetch pools accessible to `token`, always appending the Public Latent0 Network option.
pub fn fetch_pools(api_url: &str, token: &str) -> Vec<PoolOption> {
    let mut pools: Vec<PoolOption> = Vec::new();
    if !token.trim().is_empty() && !token.trim().starts_with("l0_pcontrib_") {
        if let Ok(api) = Api::new(api_url, token) {
            if let Ok(resp) = api.list_pools() {
                if let Some(arr) = resp["data"].as_array().or_else(|| resp.as_array()) {
                    for p in arr {
                        let slug = p["slug"].as_str().unwrap_or("").trim().to_string();
                        if slug.is_empty() {
                            continue;
                        }
                        let name = p["name"]
                            .as_str()
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or(&slug)
                            .to_string();
                        let is_public =
                            slug == "public" || p["kind"].as_str() == Some("public");
                        let allow_public_serving = is_public
                            || p["allow_public_serving"].as_bool().unwrap_or_else(|| {
                                p["contribution_policy"]["allow_public_serving"]
                                    .as_bool()
                                    .unwrap_or(false)
                            });
                        let allow_public_outbound = is_public
                            || p["allow_public_outbound"].as_bool().unwrap_or_else(|| {
                                p["routing_policy"]["public_network_enabled"]
                                    .as_bool()
                                    .unwrap_or(false)
                            });
                        if !pools.iter().any(|x| x.slug == slug) {
                            pools.push(PoolOption {
                                slug,
                                name,
                                is_public,
                                allow_public_serving,
                                allow_public_outbound,
                            });
                        }
                    }
                }
            }
        }
    }
    if !pools.iter().any(|p| p.slug == "public") {
        pools.push(PoolOption {
            slug: "public".into(),
            name: "Public Latent0 Network".into(),
            is_public: true,
            allow_public_serving: true,
            allow_public_outbound: true,
        });
    }
    pools
}

/// Validate a pasted API token or one/more comma-separated pool contribution keys (`l0_pcontrib_*`).
/// Returns `(user_id, display_label, is_pool_key)`.
pub fn identify_token(api_url: &str, token: &str) -> anyhow::Result<(String, String, bool)> {
    let tok = token.trim();
    anyhow::ensure!(!tok.is_empty(), "Paste an API token or one/more pool contribution keys.");
    let parts: Vec<&str> = tok
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if !parts.is_empty() && parts.iter().all(|p| p.starts_with("l0_pcontrib_")) {
        let label = if parts.len() == 1 {
            let short = &parts[0][..parts[0].len().min(20)];
            format!("Pool Key ({short}…)")
        } else {
            format!("{} Pool Keys", parts.len())
        };
        return Ok(("pool-contributor".into(), label, true));
    }
    let api = Api::new(api_url, tok)?;
    let me = api.me()?;
    let user_id = me["user_id"]
        .as_str()
        .or_else(|| me["id"].as_str())
        .unwrap_or("account")
        .to_string();
    let label = me["email"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&user_id)
        .to_string();
    Ok((user_id, label, false))
}

fn revoke_login(login: Login) {
    std::thread::spawn(move || match Api::new(&login.api_url, &login.token) {
        Ok(api) => {
            if let Err(error) = api.revoke_tokens(std::slice::from_ref(&login.token)) {
                eprintln!("Could not revoke the desktop token: {error:#}");
            }
        }
        Err(error) => eprintln!("Could not revoke the desktop token: {error:#}"),
    });
}
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone)]
pub struct Network {
    pub api_url: String,
    coordinator_url: String,
    registry_public_key: String,
}

impl Network {
    pub fn from_environment() -> Self {
        let value = |name, default: &str| {
            std::env::var(name)
                .ok()
                .filter(|value| !value.trim().is_empty())
                .unwrap_or_else(|| default.to_owned())
        };
        Self {
            api_url: value("LATENT0_API_URL", DEFAULT_API_URL)
                .trim_end_matches('/')
                .into(),
            coordinator_url: value("LATENT0_COORDINATOR_URL", DEFAULT_COORDINATOR_URL),
            registry_public_key: value("LATENT0_COORDINATOR_PUBKEY", DEFAULT_COORDINATOR_PUBKEY),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    NeedsAccount,
    Paused,
    Scheduled,
    Connecting,
    Available,
    Working,
    Stopping,
    ConnectionIssue,
}

impl Phase {
    pub fn title(self) -> &'static str {
        match self {
            Self::NeedsAccount => "Connect your account",
            Self::Paused => "Contribution paused",
            Self::Scheduled => "Waiting for schedule",
            Self::Connecting => "Connecting",
            Self::Available => "Ready for work",
            Self::Working => "Contributing",
            Self::Stopping => "Going offline",
            Self::ConnectionIssue => "Connection issue",
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Status {
    pub phase: Phase,
    pub busy: u64,
    pub completed: u64,
    pub credits: Option<i64>,
    pub detail: Option<String>,
}

impl Status {
    pub fn new(phase: Phase) -> Self {
        Self {
            phase,
            busy: 0,
            completed: 0,
            credits: None,
            detail: None,
        }
    }
}

enum Command {
    Apply(Preferences),
    Quit,
}

pub struct Runtime {
    commands: mpsc::Sender<Command>,
    pub status: Arc<Mutex<Status>>,
    pub thread: Option<thread::JoinHandle<()>>,
}

#[derive(Clone, PartialEq, Eq)]
struct WorkerRunSpec {
    account: WorkerAccount,
    resources: Resources,
    selected_pools: Vec<String>,
    public_enabled: bool,
    only_when_idle: bool,
    gpu_enabled: bool,
    auto_upgrade: bool,
    worker_name: Option<String>,
}

struct Running {
    settings: WorkerRunSpec,
    worker: Contributor,
    events: mpsc::Receiver<ContributorEvent>,
    warning: Option<String>,
}

impl Runtime {
    pub fn start(network: Network, directory: PathBuf, preferences: Preferences) -> Self {
        let (commands, receiver) = mpsc::channel();
        let phase = inactive_phase(&preferences, &network.api_url);
        let status = Arc::new(Mutex::new(Status::new(phase)));
        let worker_status = status.clone();
        let thread =
            thread::spawn(move || run(network, directory, preferences, receiver, worker_status));
        Self {
            commands,
            status,
            thread: Some(thread),
        }
    }

    pub fn apply(&self, preferences: Preferences) {
        let _ = self.commands.send(Command::Apply(preferences));
    }

    pub fn quit(&self) {
        let _ = self.commands.send(Command::Quit);
    }
}

fn inactive_phase(preferences: &Preferences, api_url: &str) -> Phase {
    if !preferences.can_contribute(api_url) {
        Phase::NeedsAccount
    } else if !preferences.enabled {
        Phase::Paused
    } else if !preferences.schedule.is_open() {
        Phase::Scheduled
    } else {
        Phase::Connecting
    }
}

fn run(
    network: Network,
    directory: PathBuf,
    mut preferences: Preferences,
    commands: mpsc::Receiver<Command>,
    status: Arc<Mutex<Status>>,
) {
    let publish = |value| *status.lock().unwrap_or_else(|error| error.into_inner()) = value;
    let mut running: Option<Running> = None;
    let mut target = None;
    let mut retry_at = Some(Instant::now());
    let mut startup_error = None;
    let mut delay = Duration::from_secs(2);
    let mut completed = 0;
    let mut retired = Vec::new();

    loop {
        match commands.recv_timeout(Duration::from_millis(250)) {
            Ok(Command::Apply(next)) => apply(next, &mut preferences, &mut retired),
            Ok(Command::Quit) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        // Apply the latest settings before changing worker state.
        while let Ok(command) = commands.try_recv() {
            match command {
                Command::Apply(next) => apply(next, &mut preferences, &mut retired),
                Command::Quit => {
                    if let Some(current) = running {
                        publish(Status::new(Phase::Stopping));
                        current.worker.shutdown();
                    }
                    retired.drain(..).for_each(revoke_login);
                    return;
                }
            }
        }

        let phase = inactive_phase(&preferences, &network.api_url);
        let desired = (phase == Phase::Connecting)
            .then(|| preferences.worker_account(&network.api_url, &directory))
            .flatten()
            .map(|account| {
                let pools = preferences.effective_pools();
                WorkerRunSpec {
                    account,
                    resources: preferences.resources.for_device(),
                    public_enabled: preferences.public_contribution_enabled
                        || pools.iter().any(|p| p == "public"),
                    selected_pools: pools,
                    only_when_idle: preferences.only_when_idle,
                    gpu_enabled: preferences.gpu_enabled,
                    auto_upgrade: preferences.auto_upgrade,
                    worker_name: preferences.worker_name.clone(),
                }
            });

        if target != desired {
            target = desired;
            retry_at = Some(Instant::now());
            startup_error = None;
            delay = Duration::from_secs(2);
        }

        if running
            .as_ref()
            .is_some_and(|current| Some(&current.settings) != target.as_ref())
            && let Some(current) = running.take()
        {
            publish(Status::new(Phase::Stopping));
            completed += current.worker.shutdown().1;
            // Recheck the clock and queued preferences after the worker finishes shutting down.
            continue;
        }

        retired.drain(..).for_each(revoke_login);

        if running.is_none()
            && let Some(settings) = target.as_ref()
            && retry_at.is_some_and(|instant| Instant::now() >= instant)
        {
            publish(Status::new(Phase::Connecting));
            match start(&network, settings) {
                Ok(worker) => {
                    running = Some(worker);
                    startup_error = None;
                }
                Err(error) => {
                    let code = error
                        .downcast_ref::<ApiStatus>()
                        .map(|status| status.status);
                    startup_error = Some(match code {
                        Some(401 | 403) => "The token was rejected. Check its contribute permission or sign in again.".into(),
                        Some(426) => "This version must be updated before it can contribute.".into(),
                        _ => format!("{error:#}"),
                    });
                    retry_at = if matches!(code, Some(401 | 403 | 426)) {
                        None
                    } else {
                        Some(Instant::now() + delay)
                    };
                    delay = (delay * 2).min(Duration::from_secs(30));
                }
            }
            // Connection can take time. Check for a closed schedule or a pending pause first.
            continue;
        }

        let mut next = Status::new(phase);
        if let Some(current) = running.as_mut() {
            for event in current.events.try_iter() {
                match event {
                    ContributorEvent::Warning(message) => current.warning = Some(message),
                    ContributorEvent::UpgradeRequested(dir) => {
                        current.warning = Some(format!("Upgrade available: latent0 {}", dir.version));
                    }
                    ContributorEvent::SessionDone { ok: true, .. } => current.warning = None,
                    _ => {}
                }
            }
            next.busy = current.worker.active_sessions();
            next.completed = current.worker.sessions().1;
            let balance = current
                .worker
                .last_available
                .load(std::sync::atomic::Ordering::Relaxed);
            next.credits = (balance != i64::MIN).then_some(balance);
            next.phase = if next.busy > 0 {
                Phase::Working
            } else if current.worker.connected_relays() == 0 {
                Phase::Connecting
            } else {
                Phase::Available
            };
            next.detail = current.warning.clone();
        } else if let Some(error) = &startup_error {
            next.phase = Phase::ConnectionIssue;
            next.detail = Some(error.clone());
        }
        next.completed += completed;
        publish(next);
    }

    if let Some(current) = running {
        publish(Status::new(Phase::Stopping));
        current.worker.shutdown();
    }
    retired.drain(..).for_each(revoke_login);
}

fn apply(next: Preferences, current: &mut Preferences, retired: &mut Vec<crate::settings::Login>) {
    if current.login != next.login
        && let Some(login) = current.login.take()
    {
        retired.push(login);
    }
    *current = next;
}

fn start(network: &Network, settings: &WorkerRunSpec) -> anyhow::Result<Running> {
    let account = &settings.account;
    let resources = &settings.resources;
    let (sender, events) = mpsc::channel();
    let hostname = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .ok();
    let name = settings
        .worker_name
        .as_deref()
        .filter(|n| !n.trim().is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            hostname.filter(|name| !name.trim().is_empty()).map_or_else(
                || "Latent0 Desktop".into(),
                |name| format!("{name} (Desktop)"),
            )
        });
    let raw_tok = account.token.to_string();
    let is_anonymous = raw_tok.trim().is_empty();
    let pool_keys: Vec<String> = raw_tok
        .split(',')
        .map(str::trim)
        .filter(|s| s.starts_with("l0_pcontrib_"))
        .map(ToOwned::to_owned)
        .collect();
    let is_pool_key = !pool_keys.is_empty();
    let target_pools: Vec<String> = if is_anonymous {
        vec!["public".to_string()]
    } else if is_pool_key {
        // Pool keys resolve their target pools directly on the API!
        Vec::new()
    } else if settings.selected_pools.is_empty() {
        vec!["public".to_string()]
    } else {
        settings.selected_pools.clone()
    };
    let target_pool = target_pools.first().cloned().unwrap_or_default();

    // Always use the real Noise identity for cryptographic worker enrollment so
    // `workers.public_key` matches during `POST /v1/workers/register`.
    std::fs::create_dir_all(&account.identity_dir)?;
    let identity_file = account.identity_dir.join("identity.noise");
    if !identity_file.exists() {
        latent0_proto::noise::NoiseIdentity::generate()
            .and_then(|i| i.save_to(&identity_file))
            .map_err(|e| anyhow::anyhow!("create worker identity: {e}"))?;
    }
    let identity = latent0_proto::noise::NoiseIdentity::load_from(&identity_file)
        .map_err(|e| anyhow::anyhow!("load worker identity: {e}"))?;
    let pub_hex: String = identity.public.iter().map(|b| format!("{b:02x}")).collect();
    let slug_id: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    let wid_file = account.identity_dir.join("worker_id");
    let wid = match std::fs::read_to_string(&wid_file) {
        Ok(s) if !s.trim().is_empty() => s.trim().to_owned(),
        _ => {
            let base = if slug_id.is_empty() { "desktop" } else { &slug_id };
            let id = format!("{}-{}", &base[..base.len().min(36)], &pub_hex[..10]);
            let _ = std::fs::write(&wid_file, &id);
            id
        }
    };

    let nonce = format!(
        "desktop-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let sig = latent0_platform::enrollment::enrollment_proof_digest(
        &wid,
        &pub_hex,
        &target_pool,
        &nonce,
    );
    let policy = latent0_platform::enrollment::ContributionPolicy {
        enabled: true,
        public_enabled: target_pools.iter().any(|p| p == "public"),
        only_when_idle: settings.only_when_idle,
        max_cpu_percent: 50,
        max_ram_bytes: resources.memory_mib << 20,
        max_disk_bytes: resources.cache_mib << 20,
        gpu_enabled: settings.gpu_enabled,
        local_demand_action: latent0_platform::enrollment::LocalDemandAction::Drain,
        target_pool_slugs: target_pools.clone(),
    };
    let first_tok = if is_anonymous {
        None
    } else if is_pool_key {
        pool_keys.first().cloned()
    } else {
        Some(raw_tok.clone())
    };
    let extra_toks: Vec<String> = if is_pool_key {
        pool_keys.iter().skip(1).cloned().collect()
    } else {
        Vec::new()
    };
    let enroll_req = latent0_platform::enrollment::WorkerEnrollmentRequest {
        worker_id: wid,
        display_name: name.clone(),
        public_key: pub_hex,
        target_pool_slug: target_pool.clone(),
        enrollment_token: first_tok,
        extra_enrollment_tokens: extra_toks,
        challenge_nonce: nonce,
        signature_hex: sig,
        max_threads: resources.threads as u32,
        max_memory_bytes: resources.memory_mib << 20,
        max_disk_bytes: resources.cache_mib << 20,
        gpu_name: settings.gpu_enabled.then(|| "auto".into()),
        gpu_memory_bytes: 0,
        region: std::env::var("LATENT0_REGION").ok(),
        contribution_policy: policy,
    };

    let enroll_resp = if is_anonymous || is_pool_key {
        Api::enroll_worker_anonymous(&network.api_url, serde_json::to_value(&enroll_req)?)
    } else {
        Api::new(&network.api_url, &raw_tok)?
            .enroll_worker(serde_json::to_value(&enroll_req)?)
    };

    // Pool policy dictates `network_pool`, never client-side toggles!
    let (effective_token, network_pool, resolved_group, connected_pools, startup_warning) = match enroll_resp {
        Ok(resp) => {
            let cred = resp["worker_credential"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| raw_tok.clone());
            let resolved_pool = resp["primary_pool_slug"]
                .as_str()
                .or_else(|| resp["pool_slug"].as_str())
                .unwrap_or(&target_pool)
                .to_string();
            let connected: Vec<String> = resp["connected_pool_slugs"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let pub_serving = resp["public_serving_allowed"]
                .as_bool()
                .unwrap_or(resolved_pool == "public");
            let warn = resp["warning"]
                .as_str()
                .or_else(|| resp["policy_note"].as_str())
                .map(ToOwned::to_owned);
            let grp = if resolved_pool.is_empty() || resolved_pool == "public" {
                None
            } else {
                Some(resolved_pool)
            };
            (cred, pub_serving, grp, connected, warn)
        }
        Err(err) => {
            // Anonymous and pool-key enrollments MUST succeed via /v1/workers/enroll!
            if is_anonymous || is_pool_key {
                return Err(err);
            }
            // Fallback for older APIs without /v1/workers/enroll when using an account token
            let grp = target_pools.iter().find(|p| p.as_str() != "public").cloned();
            let connected: Vec<String> = target_pools
                .iter()
                .filter(|p| p.as_str() != "public" && grp.as_deref() != Some(p.as_str()))
                .cloned()
                .collect();
            (raw_tok, target_pools.iter().any(|p| p == "public"), grp, connected, None)
        }
    };

    let worker = Contributor::start_with_resource_limits(
        ContributorConfig {
            api_url: network.api_url.clone(),
            token: effective_token,
            coordinator_url: network.coordinator_url.clone(),
            name,
            group: resolved_group,
            connected_pools,
            data_dir: account.identity_dir.clone(),
            threads: resources.threads,
            slots: SLOTS,
            memory_limit_bytes: resources.memory_mib << 20,
            cache_limit_bytes: resources.cache_mib << 20,
            gpu: settings.gpu_enabled.then(|| "auto".into()),
            registry_public_key: network.registry_public_key.clone(),
            network_pool,
            operator: None,
            shared_cache_dir: None,
            region: std::env::var("LATENT0_REGION").ok(),
            direct_listen: None,
            direct_url: None,
            auto_upgrade: settings.auto_upgrade && latent0_sdk::updater::auto_upgrade_enabled(),
        },
        Some(sender),
    )?;
    Ok(Running {
        settings: settings.clone(),
        worker,
        events,
        warning: startup_warning,
    })
}
