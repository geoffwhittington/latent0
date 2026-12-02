//! In-process contributor host: serves verified secret-sharing sessions for remote clients
//! inside the calling process (the `latent0` CLI, the desktop app, or any SDK embedder).
//!
//! This replaces the separate `latent0-worker` service and its `ss-party` child process.
//! Earlier each client session was pumped over pipes into an isolated child; now the party
//! protocol (`ss::party_session`) runs on a thread of this process over the network stream.
//!
//! What stays the same (security):
//! * The outer link is the Noise-authenticated WebSocket (direct, or through the coordinator
//!   relay) with this worker's pinned static key; every session additionally runs the party's
//!   own Noise handshake, so the coordinator relays ciphertext only.
//! * Verified mode: shards come from the CDN and are checked against the coordinator-signed
//!   registry; every reply carries a signed receipt; the client Freivalds-checks every
//!   outsourced linear map. A contributor never holds a key of the client.
//! * A host never sees more than its own share slot of a job (the client and scheduler
//!   enforce one slot per operator).
//!
//! What changed: there is no process boundary between the party computation and the rest of
//! the program. For a dedicated contributor (`latent0 contribute`, `worker run`) the process
//! holds only shares of other users' data and its own contribute token, so the boundary
//! protected little. ACCEPTED RISK (review 2026-11-20): with `latent0 run/chat --contribute` or
//! the desktop app, the same process also holds the user's own prompt, the private client and
//! the account tokens while it parses untrusted party traffic (including memory-mapped shards).
//! A memory-safety bug in the party path could then expose them. The party code is safe Rust
//! apart from the mmap of verified shard files; a separate-process mode for that case is a
//! follow-up (see docs/CREDITS_AND_SDK.md). Resource limits are enforced in-process (memory
//! budget LRU, thread pool size, disk cache limit).
//! Several contributors may share a process. A resource-limited party pool owns its CPU
//! threads. The standard pool uses the global CPU pool and the GPU kernel is process-wide
//! ([`NodeConfig::install_runtime`]).

use anyhow::{Context, Result, ensure};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// One contributor's configuration (identity, verified-worker state, resource limits).
#[derive(Clone, Debug, Default)]
pub struct NodeConfig {
    /// Noise static identity file (0600), pinned by clients.
    pub identity_file: PathBuf,
    pub party_id: usize,
    /// Rayon threads for share arithmetic.
    pub threads: usize,
    /// Verified-worker directory: identity for receipts, shard cache, ledgers.
    pub verified_worker_dir: Option<PathBuf>,
    /// Coordinator registry public key (hex), required in verified mode.
    pub coordinator_public_key: Option<String>,
    /// Exposure-ledger trust domain (operator label).
    pub operator: Option<String>,
    pub memory_limit_bytes: Option<u64>,
    pub cache_limit_bytes: Option<u64>,
    /// GPU adapter for the exact share kernel (verified workers only).
    pub gpu: Option<String>,
    /// Content-addressed shard store shared by co-located workers of ONE operator.
    pub shared_cache_dir: Option<PathBuf>,
    /// Test hook: misbehave (`tamper`, `slow`, ...). Never set in normal use.
    pub malicious: Option<String>,
}

impl NodeConfig {
    /// Process-wide runtime setup (share-arithmetic thread pool, optional GPU kernel).
    /// Idempotent; the first caller's thread count sizes the process pool.
    pub fn install_runtime(&self) -> Result<()> {
        ensure!(self.threads > 0, "worker thread limit must be positive");
        ensure!(std::env::var_os("LATENT0_CKKS_KEY").is_none(), "a contributor must not hold key material");
        let _ = rayon::ThreadPoolBuilder::new().num_threads(self.threads).build_global();
        self.install_accelerator();
        Ok(())
    }

    fn install_accelerator(&self) {
        if let Some(gpu) = self.gpu.as_deref().filter(|g| !g.is_empty()) {
            if self.verified_worker_dir.is_none() {
                eprintln!("GPU ignored: the GPU kernel is only used by verified workers");
            } else if !latent0_kernel::accel_installed() {
                match latent0_gpu::install(gpu) {
                    Ok(Some(name)) => eprintln!("share kernel on GPU: {name} (CPU fallback enabled)"),
                    Ok(None) => {}
                    Err(e) => {
                        if gpu.eq_ignore_ascii_case("auto") || gpu == "1" {
                            eprintln!("no hardware GPU detected, using CPU kernel ({e:#})");
                        } else {
                            eprintln!("GPU unavailable ({gpu}), falling back to CPU kernel: {e:#}");
                        }
                    }
                }
            }
        }
    }

    fn vworker_options(&self) -> Result<Option<crate::worker::VWorkerOptions>> {
        let Some(dir) = &self.verified_worker_dir else { return Ok(None) };
        std::fs::create_dir_all(dir)?;
        if let Some(shared) = &self.shared_cache_dir {
            std::fs::create_dir_all(shared)?;
        }
        Ok(Some(crate::worker::VWorkerOptions {
            dir: dir.clone(),
            shared_cache_dir: self.shared_cache_dir.clone(),
            coordinator_public_key: self
                .coordinator_public_key
                .clone()
                .context("verified workers require a pinned coordinator public key")?,
            operator: self.operator.clone(),
            memory_budget_bytes: self.memory_limit_bytes,
            cache_limit_bytes: self.cache_limit_bytes,
            malicious: self.malicious.clone(),
        }))
    }
}

/// Per-host state that persists across sessions: the verified worker (identity, cache,
/// resident shards). Every session still gets fresh per-session protocol state.
struct Host {
    vw: Option<crate::worker::VWorker>,
}

/// Session counters for status displays.
#[derive(Default)]
pub struct NodeStats {
    pub sessions_started: AtomicU64,
    pub sessions_active: AtomicU64,
    pub sessions_ok: AtomicU64,
    pub sessions_failed: AtomicU64,
    /// (verified job id, receipts signed in it) per finished session, for usage attestation
    /// to the account API; drained by the contributor runtime
    /// (job id, cell = "slot:start-end[/slice]", receipts): one entry per cell, so a worker
    /// holding several cells of a job attests each (S8 packing)
    pub served: Mutex<Vec<(String, String, u64)>>,
}

/// Idle in-process party hosts (at most one per concurrent session).
pub struct PartyPool {
    config: NodeConfig,
    identity: latent0_proto::noise::NoiseIdentity,
    channel_identity: crate::channel::Identity,
    idle: Mutex<Vec<Host>>,
    compute: Option<rayon::ThreadPool>,
    prefetch_busy: std::sync::atomic::AtomicBool,
    pub stats: NodeStats,
}

impl PartyPool {
    pub fn new(config: NodeConfig) -> Result<Self> {
        Self::with_compute_pool(config, false)
    }

    /// Use a per-worker CPU pool and enforce the resident shard RAM budget.
    pub fn with_resource_limits(config: NodeConfig) -> Result<Self> {
        Self::with_compute_pool(config, true)
    }

    fn with_compute_pool(config: NodeConfig, limit_resources: bool) -> Result<Self> {
        // the GPU kernel is process-wide: it is only acceptable where the client Freivalds-checks
        // every party output (verified workers), so an unverified pool may not share a process
        // with an installed accelerator
        ensure!(
            config.verified_worker_dir.is_some() || !latent0_kernel::accel_installed(),
            "an unverified party host cannot run in a process with a GPU kernel installed"
        );
        let compute = if limit_resources {
            ensure!(config.threads > 0, "worker thread limit must be positive");
            ensure!(std::env::var_os("LATENT0_CKKS_KEY").is_none(), "a contributor must not hold key material");
            config.install_accelerator();
            Some(rayon::ThreadPoolBuilder::new().num_threads(config.threads).build()?)
        } else {
            config.install_runtime()?;
            let n = rayon::current_num_threads();
            if n != config.threads {
                eprintln!("note: the process-wide share-arithmetic pool has {n} threads (first contributor's limit); this contributor asked for {}", config.threads);
            }
            None
        };
        let identity = latent0_proto::noise::NoiseIdentity::load_from(&config.identity_file)
            .map_err(|e| anyhow::anyhow!("load pinned worker Noise identity: {e}"))?;
        let channel_identity = crate::channel::load_identity(&config.identity_file)?;
        ensure!(channel_identity.public == identity.public, "Noise identity mismatch");
        Ok(Self {
            config,
            identity,
            channel_identity,
            idle: Mutex::new(Vec::new()),
            compute,
            prefetch_busy: std::sync::atomic::AtomicBool::new(false),
            stats: NodeStats::default(),
        })
    }

    pub fn config(&self) -> &NodeConfig {
        &self.config
    }

    pub fn public_key_hex(&self) -> String {
        hex(&self.identity.public)
    }

    fn new_host(&self) -> Result<Host> {
        let vw = if let Some(options) = self.config.vworker_options()? {
            let mut w = crate::worker::VWorker::with_options(options)?;
            if self.compute.is_some() {
                w.enforce_ram_budget();
            }
            let t = std::time::Instant::now();
            match w.preload_last() {
                Ok(true) => eprintln!("[party {}] preloaded the last signed piece in {:.1}s", self.config.party_id, t.elapsed().as_secs_f64()),
                Ok(false) => {}
                Err(e) => {
                    w.job = None;
                    eprintln!("[party {}] warm preload skipped: {e:#}", self.config.party_id);
                }
            }
            Some(w)
        } else {
            None
        };
        Ok(Host { vw })
    }

    /// Prepare one host ahead of the first session (shard preload off the request path).
    pub fn prewarm(&self) -> Result<()> {
        let host = self.new_host()?;
        self.idle.lock().unwrap_or_else(|e| e.into_inner()).push(host);
        Ok(())
    }

    /// S8 coordinator prefetch: load a piece AHEAD of any session, through the same verified
    /// path as a real job (the coordinator-signed manifest is checked against the pinned key,
    /// shards are fetched into the disk cache and hash-checked, then preloaded into RAM within
    /// the budget). The host goes back to the idle pool warm, so the next session for that piece
    /// starts without the download; the disk cache's LRU evicts cold models to make room (that
    /// is the "unload a section, load another" step). Only an idle host is used: a busy worker
    /// skips the prefetch. A forged command cannot load unsigned weights (signature check).
    pub fn prefetch(&self, job_json: &[u8], manifest: &[u8]) -> Result<crate::worker::ReadyInfo> {
        // one prefetch at a time per worker pool (not process-wide, so `-n 3` workers preload in parallel)
        if self.prefetch_busy.swap(true, Ordering::SeqCst) {
            anyhow::bail!("busy: another prefetch is running");
        }
        struct Release<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::SeqCst);
            }
        }
        let _release = Release(&self.prefetch_busy);
        let Some(mut host) = self.idle.lock().unwrap_or_else(|e| e.into_inner()).pop() else {
            anyhow::bail!("busy: no idle host to prefetch on");
        };
        let r = match host.vw.as_mut() {
            Some(w) => w.job(job_json, manifest).map(|(_receipt, info)| info),
            None => Err(anyhow::anyhow!("prefetch needs a verified worker host")),
        };
        self.give_back(host);
        r
    }

    /// Explicit scheduler-driven eviction of a model's shards across all idle hosts.
    /// Busy hosts finish their active session undisturbed (preserving security isolation).
    pub fn evict_model(&self, model_digest: &str) -> crate::worker::EvictionReport {
        let mut guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = crate::worker::EvictionReport {
            shards_evicted: 0,
            bytes_freed: 0,
            reason: "explicit".into(),
        };
        for host in guard.iter_mut() {
            if let Some(w) = host.vw.as_mut() {
                let rep = w.evict_model(model_digest);
                total.shards_evicted += rep.shards_evicted;
                total.bytes_freed = total.bytes_freed.saturating_add(rep.bytes_freed);
            }
        }
        total
    }

    /// Explicit scheduler-driven model-version invalidation across all idle hosts.
    pub fn invalidate_model_version(
        &self,
        obsolete_model_digest: &str,
        active_model_digest: Option<&str>,
    ) -> crate::worker::EvictionReport {
        let mut guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = crate::worker::EvictionReport {
            shards_evicted: 0,
            bytes_freed: 0,
            reason: "version_invalidation".into(),
        };
        for host in guard.iter_mut() {
            if let Some(w) = host.vw.as_mut() {
                let rep = w.invalidate_model_version(obsolete_model_digest, active_model_digest);
                total.shards_evicted += rep.shards_evicted;
                total.bytes_freed = total.bytes_freed.saturating_add(rep.bytes_freed);
            }
        }
        total
    }

    /// Aggregate residency snapshot across idle hosts (for worker heartbeats & network metrics).
    pub fn residency_snapshot(&self) -> Option<crate::worker::ResidencySnapshot> {
        let guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let mut agg: Option<crate::worker::ResidencySnapshot> = None;
        let mut models: std::collections::BTreeMap<String, (usize, u64)> = std::collections::BTreeMap::new();
        for host in guard.iter() {
            let Some(w) = host.vw.as_ref() else { continue };
            let snap = w.residency_snapshot();
            for m in &snap.resident_models {
                let e = models.entry(m.model_digest.clone()).or_insert((0, 0));
                e.0 = e.0.max(m.shards);
                e.1 = e.1.max(m.bytes);
            }
            match agg.as_mut() {
                None => agg = Some(snap),
                Some(a) => {
                    a.budget_bytes = a.budget_bytes.saturating_add(snap.budget_bytes);
                    a.resident_bytes = a.resident_bytes.saturating_add(snap.resident_bytes);
                    a.peak_resident_bytes = a.peak_resident_bytes.max(snap.peak_resident_bytes);
                    a.ram_hits += snap.ram_hits;
                    a.disk_hits += snap.disk_hits;
                    a.disk_misses += snap.disk_misses;
                    a.loads += snap.loads;
                    a.reloads += snap.reloads;
                    a.evictions += snap.evictions;
                    a.explicit_evictions += snap.explicit_evictions;
                    a.pressure_evictions += snap.pressure_evictions;
                    a.version_evictions += snap.version_evictions;
                }
            }
        }
        if let Some(a) = agg.as_mut() {
            a.resident_models = models
                .into_iter()
                .map(|(model_digest, (shards, bytes))| crate::worker::ResidentModelInfo {
                    model_digest,
                    shards,
                    bytes,
                })
                .collect();
        }
        agg
    }

    fn take(&self) -> Result<Host> {
        match self.idle.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            Some(h) => Ok(h),
            None => self.new_host(),
        }
    }

    fn give_back(&self, host: Host) {
        self.idle.lock().unwrap_or_else(|e| e.into_inner()).push(host);
    }
}

/// Authenticates one TCP socket with typed Noise, then serves the session in-process.
pub fn serve_connection(socket: std::net::TcpStream, pool: &PartyPool) -> Result<()> {
    let (reader, writer) = latent0_proto::byte_stream::accept_noise_websocket_stream_blocking(socket, &pool.identity)
        .context("upgrade and authenticate worker WebSocket")?;
    serve_authenticated(reader, writer, pool)
}

/// A direct (non-relay) TCP/WebSocket connection: authenticate with Noise, send HELLO,
/// verify the client's session ticket, and serve in-process.
pub fn serve_direct_connection(socket: std::net::TcpStream, pool: &PartyPool, verify_ticket: &dyn Fn(&str) -> bool) -> Result<()> {
    let (reader, writer) = latent0_proto::byte_stream::accept_noise_websocket_stream_blocking(socket, &pool.identity)
        .context("upgrade and authenticate direct worker WebSocket")?;
    serve_direct_transport(reader, writer, pool, verify_ticket)
}

/// A direct NAT-traversed (UDP hole-punched) Noise connection: authenticate with the worker's
/// static Noise key over the punched UDP socket, verify the API-minted session ticket, and serve.
pub fn serve_direct_udp(
    socket: std::net::UdpSocket,
    peer_candidates: &[std::net::SocketAddr],
    punch_token: [u8; 16],
    conn_id: u64,
    pool: &PartyPool,
    verify_ticket: &dyn Fn(&str) -> bool,
) -> Result<std::net::SocketAddr> {
    let (reader, writer, peer) = latent0_proto::byte_stream::accept_noise_udp_blocking(
        socket,
        peer_candidates,
        punch_token,
        conn_id,
        &pool.identity,
        std::time::Duration::from_millis(2800),
    )
    .context("UDP hole punch and Noise authenticate")?;
    serve_direct_transport(reader, writer, pool, verify_ticket)?;
    Ok(peer)
}

/// Advertised hardware and protocol capabilities for this worker node.
///
/// Trust rule: capabilities advertised here are **claimed** traits used for scheduling hints only.
/// In particular, `tee:*` + `tee_claimed:true` NEVER grants trusted status on its own — clients
/// MUST still execute `TEE_ATTEST_CMD` and verify the hardware certificate chain & fresh nonce.
pub fn hardware_capabilities() -> Vec<String> {
    let mut caps = vec![
        format!("arch:{}", std::env::consts::ARCH),
        "ring:u32".to_string(),
    ];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            caps.push("isa:avx2".into());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            caps.push("isa:fma".into());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            caps.push("isa:avx512".into());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        caps.push("isa:neon".into());
    }
    caps.extend(latent0_gpu::adapter_capabilities());
    if let Some(tee_cap) = crate::tee::tee_capability() {
        caps.push(tee_cap);
        caps.push("tee_claimed:true".into());
        caps.push("tee-shard:v1".into());
    }
    caps
}

fn serve_direct_transport(
    mut reader: latent0_proto::byte_stream::BlockingReader<latent0_proto::BoxTransport>,
    mut writer: latent0_proto::byte_stream::BlockingWriter<latent0_proto::BoxTransport>,
    pool: &PartyPool,
    verify_ticket: &dyn Fn(&str) -> bool,
) -> Result<()> {
    let mut capabilities = vec![
        "secret-sharing".into(),
        "verified-shards".into(),
        "q4_g32".into(),
        "direct-ticket".into(),
    ];
    capabilities.extend(hardware_capabilities());
    writer
        .send_control(latent0_proto::Control::Hello {
            identity: hex(&pool.identity.public),
            capabilities,
            max_memory_bytes: pool.config.memory_limit_bytes.unwrap_or(0),
        })
        .context("send worker HELLO")?;
    match reader.recv_control().context("read the client's session ticket")? {
        latent0_proto::Control::Ticket { ticket } => ensure!(verify_ticket(&ticket), "direct link refused: session ticket not valid for this worker"),
        other => anyhow::bail!("direct link refused: expected a session ticket, got {other:?}"),
    }
    serve_after_hello(reader, writer, pool)
}

/// Error context of a relay that failed before any session started (connect, upgrade, or the
/// idle wait for a client). Callers treat it as a reconnect, not as a failed compute task.
pub const RELAY_CONNECT_CONTEXT: &str = "connect authenticated coordinator relay";

/// True if `e` failed while connecting/waiting on the relay, before a session started.
pub fn is_relay_connect_error(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.to_string() == RELAY_CONNECT_CONTEXT)
}

/// Connects outward to the coordinator relay, then serves the authenticated client session.
pub fn serve_relay_connection(endpoint: &str, token: &str, pool: &PartyPool) -> Result<()> {
    let (reader, writer) = latent0_proto::byte_stream::connect_relay_worker_blocking(endpoint, token, &pool.identity)
        .context(RELAY_CONNECT_CONTEXT)?;
    serve_authenticated(reader, writer, pool)
}

/// Serve a relay that can be closed without shutting down the host process.
pub fn serve_relay_connection_cancellable(
    endpoint: &str,
    token: &str,
    pool: &PartyPool,
    shutdown: &latent0_proto::byte_stream::RelayShutdown,
    on_open: impl FnOnce(),
) -> Result<()> {
    let (reader, writer) = latent0_proto::byte_stream::connect_relay_worker_cancellable(
        endpoint, token, &pool.identity, shutdown, on_open,
    ).context(RELAY_CONNECT_CONTEXT)?;
    serve_authenticated(reader, writer, pool)
}

fn serve_authenticated(
    reader: latent0_proto::byte_stream::BlockingReader<latent0_proto::BoxTransport>,
    mut writer: latent0_proto::byte_stream::BlockingWriter<latent0_proto::BoxTransport>,
    pool: &PartyPool,
) -> Result<()> {
    let mut capabilities = vec![
        "secret-sharing".into(),
        "verified-shards".into(),
        "q4_g32".into(),
    ];
    capabilities.extend(hardware_capabilities());
    writer
        .send_control(latent0_proto::Control::Hello {
            identity: hex(&pool.identity.public),
            capabilities,
            max_memory_bytes: pool.config.memory_limit_bytes.unwrap_or(0),
        })
        .context("send worker HELLO")?;
    serve_after_hello(reader, writer, pool)
}

fn serve_after_hello(
    reader: latent0_proto::byte_stream::BlockingReader<latent0_proto::BoxTransport>,
    writer: latent0_proto::byte_stream::BlockingWriter<latent0_proto::BoxTransport>,
    pool: &PartyPool,
) -> Result<()> {
    let mut host = pool.take()?;
    pool.stats.sessions_started.fetch_add(1, Ordering::Relaxed);
    pool.stats.sessions_active.fetch_add(1, Ordering::Relaxed);
    let signed_before = host.vw.as_ref().map_or(0, |w| w.receipts_signed);
    let tag = std::env::var("LATENT0_SS_PROC_TAG").unwrap_or_default();
    let result = crate::ss::party_session_on(
        pool.config.party_id,
        &tag,
        &pool.config.malicious,
        &pool.channel_identity,
        &mut host.vw,
        Box::new(reader),
        Box::new(writer),
        pool.compute.as_ref(),
    );
    if let Some(w) = host.vw.as_ref() {
        let signed = w.receipts_signed - signed_before;
        if let (Some(job), true) = (w.job.as_ref(), signed > 0) {
            let mut served = pool.stats.served.lock().unwrap_or_else(|e| e.into_inner());
            let (sj, sr) = job.slice_jr();
            served.push((job.job_id.clone(), format!("{}:{}-{}/{sj}of{sr}", job.slot, job.piece[0], job.piece[1]), signed));
            if served.len() > 1024 {
                served.remove(0);
            }
        }
    }
    match &result {
        Ok(()) => pool.stats.sessions_ok.fetch_add(1, Ordering::Relaxed),
        Err(_) => pool.stats.sessions_failed.fetch_add(1, Ordering::Relaxed),
    };
    pool.stats.sessions_active.fetch_sub(1, Ordering::Relaxed);
    // Per-session protocol state is dropped with the session; content-addressed resident shards
    // in `host.vw` are retained across inference and verification-prep jobs until an explicit
    // eviction, memory-pressure LRU decision, model-version invalidation, or shutdown.
    pool.give_back(host);
    result
}
