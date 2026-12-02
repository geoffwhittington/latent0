//! Production Phase 4 Public-Key-Bound Distributed Inference Runtime Bridge for `apps/cli/src/server.rs`.
//!
//! Manages live `LocalDistributedCluster` instances (per compiled model), active inference sessions
//! with cancellation handles, control-plane `ExecutionPath` telemetry, and operational dashboard
//! snapshots — STRICTLY NEVER storing or logging plaintext prompts, tokens, activations, shares,
//! or private inference payloads!

use anyhow::{Result, bail};
use chrono::{DateTime, Utc};
use latent0_pkshard::api_gateway::{
    ChatTurn, GenerationReport, InputMode, LocalDistributedCluster, SamplingParams,
};
use latent0_pkshard::artifact::CompiledModelManifest;
use latent0_pkshard::coordinator_planner::ControlPlanePlanner;
use latent0_proto::execution_path::{
    ControlPlaneStats, ExecutionPath, FailoverRequest, FailoverResponse, P2pWorkerDescriptor,
    PlanPathRequest, PlanPathResponse, RenewWindowRequest, RenewWindowResponse, SignedShardReceipt,
};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

#[derive(Clone, Debug, Serialize)]
pub struct SessionStatusRecord {
    pub session_id: String,
    pub path_id: Option<String>,
    pub model_id: String,
    pub pool_id: String,
    pub status: String, // "running" | "completed" | "cancelled" | "failed"
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub coordinator_payload_bytes: u64,
    pub coordinator_decode_requests: u64,
    pub worker_artifact_reloads: u64,
    pub failovers_recovered: u64,
    pub receipts_verified: u64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Shared Phase 4 runtime attached to `LocalServerState`.
pub struct PkShardApiRuntime {
    pub planner: Arc<ControlPlanePlanner>,
    pub clusters: Mutex<HashMap<String, Arc<Mutex<LocalDistributedCluster>>>>,
    pub sessions: RwLock<HashMap<String, SessionStatusRecord>>,
    pub cancel_flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
    pub registry_dir: PathBuf,
}

impl PkShardApiRuntime {
    pub fn new(registry_dir: PathBuf) -> Self {
        let mut seed = [0u8; 32];
        rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut seed);
        let sk = ed25519_dalek::SigningKey::from_bytes(&seed);
        Self {
            planner: ControlPlanePlanner::new(sk),
            clusters: Mutex::new(HashMap::new()),
            sessions: RwLock::new(HashMap::new()),
            cancel_flags: Mutex::new(HashMap::new()),
            registry_dir,
        }
    }

    /// Locate a compiled `L0PKSH02` manifest for `model_id`, checking:
    /// 1. `LATENT0_PKSHARD_MANIFEST` env var
    /// 2. `<registry_dir>/pkshards/<safe_model>/manifest.json`
    /// 3. `./.latent0-shards/<short>/manifest.json`
    pub fn find_manifest_for(&self, model_id: &str) -> Option<PathBuf> {
        if let Ok(p) = std::env::var("LATENT0_PKSHARD_MANIFEST") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                if let Ok(b) = std::fs::read(&pb) {
                    if let Ok(m) = serde_json::from_slice::<CompiledModelManifest>(&b) {
                        if m.model_id == model_id {
                            return Some(pb);
                        }
                    }
                }
            }
        }
        let safe = model_id.replace('/', "__");
        let reg_cand = self.registry_dir.join("pkshards").join(&safe).join("manifest.json");
        if reg_cand.exists() {
            return Some(reg_cand);
        }
        // Scan `.latent0-shards/*/manifest.json` if present
        let local_shards = Path::new(".latent0-shards");
        if let Ok(entries) = std::fs::read_dir(local_shards) {
            for ent in entries.flatten() {
                let mp = ent.path().join("manifest.json");
                if mp.exists() {
                    if let Ok(b) = std::fs::read(&mp) {
                        if let Ok(m) = serde_json::from_slice::<CompiledModelManifest>(&b) {
                            if m.model_id == model_id && m.shards.iter().all(|s| s.file_path.exists()) {
                                return Some(mp);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// Explicitly attach a pre-booted cluster (useful for live integration tests and daemon startup).
    pub fn attach_cluster(&self, cluster: LocalDistributedCluster) {
        let model_id = cluster.manifest.model_id.clone();
        // Mirror worker descriptors into top-level control plane for unified dashboard visibility
        for w in cluster.planner.list_workers() {
            self.planner.register_worker(w);
        }
        self.clusters
            .lock()
            .unwrap()
            .insert(model_id, Arc::new(Mutex::new(cluster)));
    }

    /// Get or lazily boot the persistent 2-lane P2P cluster for `model_id`.
    pub fn get_or_boot_cluster(&self, model_id: &str) -> Result<Option<Arc<Mutex<LocalDistributedCluster>>>> {
        if let Some(existing) = self.clusters.lock().unwrap().get(model_id).cloned() {
            return Ok(Some(existing));
        }
        let Some(manifest_path) = self.find_manifest_for(model_id) else {
            return Ok(None);
        };
        let bytes = std::fs::read(&manifest_path)?;
        let manifest: CompiledModelManifest = serde_json::from_slice(&bytes)?;
        let cluster = LocalDistributedCluster::boot_from_manifest(manifest, true, false)?;
        for w in cluster.planner.list_workers() {
            self.planner.register_worker(w);
        }
        let arc = Arc::new(Mutex::new(cluster));
        self.clusters
            .lock()
            .unwrap()
            .insert(model_id.to_string(), arc.clone());
        Ok(Some(arc))
    }

    /// Register a new active session handle (returns its `Arc<AtomicBool>` cancel flag).
    pub fn begin_session(&self, session_id: &str, model_id: &str, pool_id: &str) -> Arc<AtomicBool> {
        let cancel = Arc::new(AtomicBool::new(false));
        let now = Utc::now();
        self.sessions.write().unwrap().insert(
            session_id.to_string(),
            SessionStatusRecord {
                session_id: session_id.to_string(),
                path_id: None,
                model_id: model_id.to_string(),
                pool_id: pool_id.to_string(),
                status: "running".into(),
                prompt_tokens: 0,
                generated_tokens: 0,
                ttft_ms: 0.0,
                decode_tok_s: 0.0,
                coordinator_payload_bytes: 0,
                coordinator_decode_requests: 0,
                worker_artifact_reloads: 0,
                failovers_recovered: 0,
                receipts_verified: 0,
                created_at: now,
                updated_at: now,
            },
        );
        self.cancel_flags
            .lock()
            .unwrap()
            .insert(session_id.to_string(), cancel.clone());
        cancel
    }

    pub fn finish_session(&self, session_id: &str, report: &GenerationReport) {
        if let Some(rec) = self.sessions.write().unwrap().get_mut(session_id) {
            rec.path_id = Some(report.path_id.clone());
            rec.status = if report.finish_reason == "cancelled" {
                "cancelled".into()
            } else {
                "completed".into()
            };
            rec.prompt_tokens = report.prompt_tokens;
            rec.generated_tokens = report.generated_tokens;
            rec.ttft_ms = report.ttft_ms;
            rec.decode_tok_s = report.decode_tok_s;
            rec.coordinator_payload_bytes = report.coordinator_payload_bytes;
            rec.coordinator_decode_requests = report.coordinator_decode_requests;
            rec.worker_artifact_reloads = report.worker_artifact_reloads;
            rec.failovers_recovered = report.failovers_recovered;
            rec.receipts_verified = report.receipts_verified;
            rec.updated_at = Utc::now();
        }
        self.cancel_flags.lock().unwrap().remove(session_id);
    }

    pub fn fail_session(&self, session_id: &str) {
        if let Some(rec) = self.sessions.write().unwrap().get_mut(session_id) {
            rec.status = "failed".into();
            rec.updated_at = Utc::now();
        }
        self.cancel_flags.lock().unwrap().remove(session_id);
    }

    pub fn cancel_session(&self, session_id: &str) -> Result<bool> {
        if let Some(flag) = self.cancel_flags.lock().unwrap().get(session_id) {
            flag.store(true, Ordering::SeqCst);
            if let Some(rec) = self.sessions.write().unwrap().get_mut(session_id) {
                rec.status = "cancelled".into();
                rec.updated_at = Utc::now();
            }
            return Ok(true);
        }
        if self.sessions.read().unwrap().contains_key(session_id) {
            return Ok(false);
        }
        bail!("session {session_id} not found")
    }

    /// Execute real distributed inference (blocking, called inside `tokio::task::spawn_blocking`),
    /// forwarding every streamed token piece through `on_token`!
    pub fn run_distributed_chat<F>(
        &self,
        session_id: &str,
        pool_id: &str,
        model_id: &str,
        messages: &[ChatTurn],
        params: &SamplingParams,
        on_token: F,
    ) -> Result<Option<GenerationReport>>
    where
        F: FnMut(u32, &str),
    {
        let Some(cluster_arc) = self.get_or_boot_cluster(model_id)? else {
            return Ok(None);
        };
        let cancel = self.begin_session(session_id, model_id, pool_id);
        let mut cluster = cluster_arc.lock().unwrap();
        let res = cluster.generate_chat(
            messages,
            params,
            InputMode::WorkerDpfEmbedding,
            64,
            0,
            cancel,
            on_token,
        );
        match res {
            Ok(report) => {
                self.finish_session(session_id, &report);
                Ok(Some(report))
            }
            Err(e) => {
                self.fail_session(session_id);
                Err(e)
            }
        }
    }

    // Control-plane passthroughs (0 B inference payload!)
    pub fn register_p2p_worker(&self, w: P2pWorkerDescriptor) {
        self.planner.register_worker(w);
    }
    pub fn list_p2p_workers(&self) -> Vec<P2pWorkerDescriptor> {
        self.planner.list_workers()
    }
    pub fn plan_path(&self, req: &PlanPathRequest) -> Result<PlanPathResponse> {
        self.planner.plan_path(req)
    }
    pub fn renew_window(&self, req: &RenewWindowRequest) -> Result<RenewWindowResponse> {
        self.planner.renew_window(req)
    }
    pub fn failover(&self, req: &FailoverRequest) -> Result<FailoverResponse> {
        self.planner.handle_failover(req)
    }
    pub fn record_receipt(&self, r: SignedShardReceipt) -> Result<()> {
        self.planner.record_receipt(r)
    }
    pub fn control_plane_stats(&self) -> ControlPlaneStats {
        self.planner.stats()
    }
    pub fn active_paths(&self) -> Vec<ExecutionPath> {
        self.planner.list_active_paths()
    }

    /// Operational dashboard view (§21) — strictly NEVER exposes private payloads!
    pub fn dashboard_snapshot(&self) -> serde_json::Value {
        let mut workers = self.planner.list_workers();
        let mut paths = self.planner.list_active_paths();
        let mut stats = self.planner.stats();
        for c_arc in self.clusters.lock().unwrap().values() {
            if let Ok(c) = c_arc.try_lock() {
                let cs = c.planner.stats();
                stats.total_paths_planned += cs.total_paths_planned;
                stats.total_window_renewals += cs.total_window_renewals;
                stats.total_failovers += cs.total_failovers;
                stats.total_receipts_recorded += cs.total_receipts_recorded;
                stats.credits_reserved_total += cs.credits_reserved_total;
                stats.credits_settled_total += cs.credits_settled_total;
                for p in c.planner.list_active_paths() {
                    if !paths.iter().any(|x| x.path_id == p.path_id) {
                        paths.push(p);
                    }
                }
                for w in c.planner.list_workers() {
                    if !workers.iter().any(|x| x.worker_id == w.worker_id) {
                        workers.push(w);
                    }
                }
            }
        }
        let sessions: Vec<SessionStatusRecord> = self.sessions.read().unwrap().values().cloned().collect();
        let agg_tok_s: f64 = sessions.iter().map(|s| s.decode_tok_s).sum();
        serde_json::json!({
            "coordinator_inference_payload_bytes": 0,
            "control_plane": stats,
            "active_execution_paths": paths,
            "workers": workers,
            "sessions": sessions,
            "aggregate_decode_tok_s": agg_tok_s,
            "privacy_notice": "strictly control-plane metadata only; zero private prompts, tokens, activations, shares, or outputs exposed",
        })
    }
}
