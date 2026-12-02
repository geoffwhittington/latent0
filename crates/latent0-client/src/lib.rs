//! Stable, typed configuration shared by Latent0 client implementations.

use std::path::PathBuf;
use std::time::Duration;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkerTransportMode {
    #[default]
    InProcess,
    WebSocket,
}

/// MoE expert execution & privacy policy.
///
/// Strict-privacy dense MoE (`DenseStrict`) is the immutable default: workers execute all experts
/// identically with fresh shares of zero for unselected experts, leaking zero routing metadata.
/// `SparseRoutingDisclosed` is an explicit opt-in that executes only router-selected experts on
/// workers (cutting CPU compute and wire traffic by up to `E / top_k`), at the explicitly
/// documented cost of disclosing active expert IDs for layers `>= dense_prefix_layers` to the
/// workers executing those layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoeRoutingMode {
    #[default]
    DenseStrict,
    SparseRoutingDisclosed {
        /// Leading MoE layers kept dense (e.g., `1` prevents direct layer-0 token-embedding lookup).
        dense_prefix_layers: usize,
    },
}

/// A remotely hosted worker connection and its out-of-band pinned Noise identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerEndpoint {
    pub url: String,
    pub identity_key: [u8; 32],
}

/// Asked for one fresh replacement worker for a share slot once the configured
/// `replacement_endpoints` are used up (e.g. the scheduler picks a worker that became
/// available after the task started). `Ok(None)` = no worker available. The endpoint is
/// pinned and admitted by the client's exposure ledger exactly like a configured one.
#[derive(Clone)]
/// Called with `(party, piece index)`.
pub struct SpareProvider(pub std::sync::Arc<dyn Fn(usize, usize) -> Result<Option<WorkerEndpoint>, String> + Send + Sync>);

impl std::fmt::Debug for SpareProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SpareProvider")
    }
}

#[derive(Clone, Debug)]
pub struct SessionConfig {
    /// Number of independent share-holding parties.
    pub parties: usize,
    /// Shamir privacy threshold; `None` selects additive sharing.
    pub threshold: Option<usize>,
    pub verify_mac: bool,
    pub verify_freivalds: bool,
    pub expected_round_latency: Duration,
    /// Test-only adversarial worker modes. Production callers should leave empty.
    pub malicious_parties: Vec<(usize, String)>,
    /// Worker threads per local process; zero selects the legacy automatic setting.
    pub worker_threads: usize,
    /// Model id to load; `None` uses the research model's default.
    pub model_id: Option<String>,
    /// Number of model pieces per party (unless an explicit plan is supplied).
    pub shards: usize,
    /// Contiguous `[start, end)` model layer ranges, including the LM head.
    pub shard_plan: Option<Vec<(usize, usize)>>,
    /// MB slicing: every piece of every party is served by this many cells, each computing
    /// one output-row slice of every op (1 = whole pieces). Verified mode only.
    pub slices: usize,
    pub fused_rounds: bool,
    pub i32_weights: bool,
    pub verified_workers: bool,
    pub masked_relay: bool,
    pub encrypt_worker_links: bool,
    pub full_vector_shares: bool,
    pub lease_timeout: Duration,
    pub hedge_deadline: Duration,
    pub max_lease_strikes: u32,
    pub max_replacements: usize,
    pub max_parallel_loads: usize,
    pub compact_replies: bool,
    pub legacy_wire: bool,
    pub activation_bits: i32,
    /// Verified model registry directory; `None` selects the binary adapter default.
    pub registry_dir: Option<PathBuf>,
    /// Verified shard CDN mirror; `None` selects the binary adapter default.
    pub cdn_dir: Option<PathBuf>,
    /// Root for verified worker identities and shard caches.
    pub workers_root: Option<PathBuf>,
    /// Directory for exposure and checkpoint ledgers.
    pub ledger_dir: Option<PathBuf>,
    /// Maximum resident model data per verified worker.
    pub worker_memory_limit_bytes: Option<u64>,
    /// Maximum content-addressed cache size per verified worker.
    pub worker_cache_limit_bytes: Option<u64>,
    /// Native worker executable; `None` uses the current executable.
    pub worker_executable: Option<PathBuf>,
    /// Host home directory to expose to a native worker.
    pub worker_home: Option<PathBuf>,
    /// Model cache roots for classic local workers. Verified workers ignore these.
    pub worker_hf_home: Option<PathBuf>,
    pub worker_hf_hub_cache: Option<PathBuf>,
    /// Underlying transport for local worker links.
    pub worker_transport: WorkerTransportMode,
    /// Remote workers, ordered by `party * shards + shard`.
    pub worker_endpoints: Vec<WorkerEndpoint>,
    /// Fresh remote workers consumed in order when a verified remote slot is replaced.
    pub replacement_endpoints: Vec<WorkerEndpoint>,
    /// Asked for further replacements at failure time, after `replacement_endpoints`.
    pub spare_provider: Option<SpareProvider>,
    /// MoE expert routing execution mode (default: `DenseStrict`).
    pub moe_routing: MoeRoutingMode,
    /// Cooperative cancellation flag checked during setup, Freivalds preprocessing, and
    /// inference rounds. Setting this to `true` aborts the session promptly and closes
    /// all worker links so workers are immediately released.
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Opt-in 2-party additive Z_{2^32} ring fast tier (`n == 2, threshold == None`):
    /// uses native AVX2 `vpmaddwd` `i16 × i16 → i32` arithmetic (4 B/elem wire), far-party
    /// seed precomputation, and exact `F_P` Freivalds verification (2^{-61} soundness) with
    /// automatic `F_P` fallback on any outlier wraparound or tamper.
    pub ring32: bool,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("at least two parties are required")]
    TooFewParties,
    #[error("threshold must satisfy 1 <= threshold < parties")]
    InvalidThreshold,
    #[error("malicious party index is outside the party set")]
    InvalidMaliciousParty,
    #[error("at least one shard is required")]
    NoShards,
    #[error("remote workers require WebSocket transport")]
    RemoteWorkersRequireWebSocket,
    #[error("remote worker links must use end-to-end Noise encryption")]
    RemoteWorkersRequireEncryption,
    #[error("remote workers cannot use local masked-relay sockets")]
    RemoteWorkersRequireDirectLinks,
    #[error("remote worker endpoint count must equal parties × pieces × slices")]
    InvalidRemoteWorkerCount,
    #[error("invalid remote worker URL or identity key")]
    InvalidRemoteWorkerEndpoint,
}

impl SessionConfig {
    pub fn new(parties: usize) -> Self {
        Self {
            parties,
            threshold: None,
            verify_mac: false,
            verify_freivalds: false,
            expected_round_latency: Duration::ZERO,
            malicious_parties: Vec::new(),
            worker_threads: 1,
            model_id: None,
            shards: 1,
            shard_plan: None,
            slices: 1,
            fused_rounds: true,
            i32_weights: false,
            verified_workers: false,
            masked_relay: false,
            encrypt_worker_links: true,
            full_vector_shares: false,
            lease_timeout: Duration::from_secs(30),
            hedge_deadline: Duration::from_millis(250),
            max_lease_strikes: 1,
            max_replacements: 8,
            max_parallel_loads: usize::MAX,
            compact_replies: true,
            legacy_wire: false,
            activation_bits: 20,
            registry_dir: None,
            cdn_dir: None,
            workers_root: None,
            ledger_dir: None,
            worker_memory_limit_bytes: None,
            worker_cache_limit_bytes: None,
            worker_executable: None,
            worker_home: None,
            worker_hf_home: None,
            worker_hf_hub_cache: None,
            worker_transport: WorkerTransportMode::InProcess,
            worker_endpoints: Vec::new(),
            replacement_endpoints: Vec::new(),
            spare_provider: None,
            moe_routing: MoeRoutingMode::DenseStrict,
            cancel: None,
            ring32: false,
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.parties < 1 || (self.parties == 1 && (!self.verified_workers || self.threshold.is_some())) {
            return Err(ConfigError::TooFewParties);
        }
        if self.threshold.is_some_and(|t| t == 0 || t >= self.parties) {
            return Err(ConfigError::InvalidThreshold);
        }
        if self
            .malicious_parties
            .iter()
            .any(|(i, _)| *i >= self.parties)
        {
            return Err(ConfigError::InvalidMaliciousParty);
        }
        if self.shards == 0 {
            return Err(ConfigError::NoShards);
        }
        if !self.worker_endpoints.is_empty() {
            if self.worker_transport != WorkerTransportMode::WebSocket {
                return Err(ConfigError::RemoteWorkersRequireWebSocket);
            }
            if !self.encrypt_worker_links {
                return Err(ConfigError::RemoteWorkersRequireEncryption);
            }
            if self.masked_relay {
                return Err(ConfigError::RemoteWorkersRequireDirectLinks);
            }
            let expected = self
                .parties
                .checked_mul(self.shard_plan.as_ref().map_or(self.shards, Vec::len))
                .and_then(|c| c.checked_mul(self.slices.max(1)))
                .ok_or(ConfigError::InvalidRemoteWorkerCount)?;
            if self.worker_endpoints.len() != expected {
                return Err(ConfigError::InvalidRemoteWorkerCount);
            }
            if self
                .worker_endpoints
                .iter()
                .chain(&self.replacement_endpoints)
                .any(|worker| {
                    !(worker.url.starts_with("ws://") || worker.url.starts_with("wss://"))
                        || worker.url[worker.url.find("://").unwrap_or(0) + 3..]
                            .split('/')
                            .next()
                            .unwrap_or_default()
                            .is_empty()
                        || worker.identity_key.iter().all(|byte| *byte == 0)
                })
            {
                return Err(ConfigError::InvalidRemoteWorkerEndpoint);
            }
        } else if !self.replacement_endpoints.is_empty() {
            return Err(ConfigError::RemoteWorkersRequireWebSocket);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_party_and_threshold_bounds() {
        let mut cfg = SessionConfig::new(4);
        cfg.threshold = Some(2);
        cfg.malicious_parties.push((3, "drop".into()));
        assert_eq!(cfg.validate(), Ok(()));
        cfg.threshold = Some(4);
        assert_eq!(cfg.validate(), Err(ConfigError::InvalidThreshold));
        cfg.threshold = None;
        cfg.worker_threads = 0;
        assert_eq!(cfg.validate(), Ok(())); // zero retains the legacy automatic setting
        cfg.malicious_parties.push((4, "drop".into()));
        assert_eq!(cfg.validate(), Err(ConfigError::InvalidMaliciousParty));
        cfg.malicious_parties.clear();
        cfg.parties = 1;
        assert_eq!(cfg.validate(), Err(ConfigError::TooFewParties));
        cfg.verified_workers = true;
        assert_eq!(cfg.validate(), Ok(()));
        cfg.threshold = Some(1);
        assert_eq!(cfg.validate(), Err(ConfigError::TooFewParties));
        cfg.parties = 0;
        cfg.threshold = None;
        assert_eq!(cfg.validate(), Err(ConfigError::TooFewParties));
    }

    #[test]
    fn validates_remote_worker_assignments_and_identity_pins() {
        let mut cfg = SessionConfig::new(2);
        let endpoint = WorkerEndpoint {
            url: "ws://127.0.0.1:9000/worker/a".into(),
            identity_key: [7; 32],
        };
        cfg.worker_transport = WorkerTransportMode::WebSocket;
        cfg.worker_endpoints = vec![endpoint.clone(), endpoint.clone()];
        cfg.worker_endpoints[1].url = "wss://coordinator.example/v1/workers/b/session".into();
        cfg.replacement_endpoints.push(WorkerEndpoint {
            url: "ws://127.0.0.1:9001/worker/replacement".into(),
            identity_key: [8; 32],
        });
        assert_eq!(cfg.validate(), Ok(()));

        cfg.worker_endpoints[1] = endpoint.clone();
        cfg.worker_endpoints.pop();
        assert_eq!(cfg.validate(), Err(ConfigError::InvalidRemoteWorkerCount));
        cfg.worker_endpoints.push(endpoint.clone());
        cfg.worker_transport = WorkerTransportMode::InProcess;
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::RemoteWorkersRequireWebSocket)
        );
        cfg.worker_transport = WorkerTransportMode::WebSocket;
        cfg.worker_endpoints[1].url = "https://127.0.0.1/worker".into();
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::InvalidRemoteWorkerEndpoint)
        );
        cfg.worker_endpoints[1] = WorkerEndpoint {
            url: "ws://127.0.0.1/worker".into(),
            identity_key: [0; 32],
        };
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::InvalidRemoteWorkerEndpoint)
        );
        cfg.worker_endpoints[1] = endpoint;
        cfg.encrypt_worker_links = false;
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::RemoteWorkersRequireEncryption)
        );
        cfg.encrypt_worker_links = true;
        cfg.masked_relay = true;
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::RemoteWorkersRequireDirectLinks)
        );
    }
}
