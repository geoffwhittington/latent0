//! Strictly Control-Plane-Only Phase 4 `ExecutionPath` Planner for `services/coordinator`.
//!
//! Zero model weights loaded. Zero inference payloads relayed (`inference_payload_bytes_relayed == 0`).
//! Enforces strict cross-lane trust-domain independence across primary lanes, standbys, and failover history.

use latent0_proto::execution_path::{
    ControlPlaneStats, EXECUTION_PATH_VERSION, ExecutionPath, FailoverRequest, FailoverResponse,
    LaneAssignment, P2pWorkerDescriptor, PlanPathRequest, PlanPathResponse, RenewWindowRequest,
    RenewWindowResponse, StageAssignment, TrustDomain,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn hex_encode(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        use std::fmt::Write;
        let _ = write!(&mut s, "{x:02x}");
    }
    s
}

struct ActiveRoute {
    path: ExecutionPath,
    historical_domains: [Vec<TrustDomain>; 2],
    cancelled: bool,
}

pub struct P2pControlPlane {
    /// Coordinator signing secret seed (HMAC/SHA256 route attestation or Ed25519 key id).
    signing_secret: [u8; 32],
    pub coord_pk_hex: String,
    workers: RwLock<BTreeMap<String, P2pWorkerDescriptor>>,
    routes: RwLock<HashMap<String, ActiveRoute>>,
    stats: RwLock<ControlPlaneStats>,
}

impl P2pControlPlane {
    pub fn new(token: &str) -> Self {
        let mut h = Sha256::new();
        h.update(b"latent0:coordinator:control-plane-key:v1:");
        h.update(token.as_bytes());
        let secret: [u8; 32] = h.finalize().into();
        let pub_digest: [u8; 32] = Sha256::digest(&secret).into();
        Self {
            signing_secret: secret,
            coord_pk_hex: hex_encode(&pub_digest),
            workers: RwLock::new(BTreeMap::new()),
            routes: RwLock::new(HashMap::new()),
            stats: RwLock::new(ControlPlaneStats::default()),
        }
    }

    fn attest(&self, path: &mut ExecutionPath) {
        path.coordinator_ed25519_pk_hex = self.coord_pk_hex.clone();
        path.coordinator_signature_hex.clear();
        let dig = path.canonical_signing_digest();
        let mut h = Sha256::new();
        h.update(&self.signing_secret);
        h.update(&dig);
        let sig1: [u8; 32] = h.finalize().into();
        let mut h2 = Sha256::new();
        h2.update(&sig1);
        h2.update(&self.signing_secret);
        let sig2: [u8; 32] = h2.finalize().into();
        let mut full = [0u8; 64];
        full[0..32].copy_from_slice(&sig1);
        full[32..64].copy_from_slice(&sig2);
        path.coordinator_signature_hex = hex_encode(&full);
    }

    pub fn register_worker(&self, mut w: P2pWorkerDescriptor) {
        w.healthy = true;
        w.last_heartbeat_unix_ms = now_ms();
        let mut map = self.workers.write().unwrap();
        map.insert(w.worker_id.clone(), w);
        let mut st = self.stats.write().unwrap();
        st.registered_workers = map.len();
        st.healthy_workers = map.values().filter(|x| x.healthy).count();
        st.control_plane_requests_total += 1;
    }

    pub fn list_workers(&self) -> Vec<P2pWorkerDescriptor> {
        self.workers.read().unwrap().values().cloned().collect()
    }

    pub fn stats(&self) -> ControlPlaneStats {
        let s = self.stats.read().unwrap().clone();
        debug_assert_eq!(s.inference_payload_bytes_relayed, 0);
        s
    }

    pub fn plan_path(&self, req: &PlanPathRequest) -> Result<PlanPathResponse, String> {
        let mut wg = self.workers.write().unwrap();
        let accel_pref = req.accelerator_preference.as_ref();
        let cands: Vec<P2pWorkerDescriptor> = wg
            .values()
            .filter(|w| {
                if !(w.healthy
                    && w.active_sessions < w.max_sessions
                    && (w.pool_ids.iter().any(|p| p == &req.pool_id) || w.public_opted_in))
                {
                    return false;
                }
                if let Some(pref) = accel_pref {
                    if pref.min_vram_free_mb > 0 {
                        let has_vram_gpu = w.gpu_capabilities.iter().any(|g| {
                            g.vram_free_mb >= pref.min_vram_free_mb
                                && pref
                                    .required_crypto_backend
                                    .as_ref()
                                    .map(|cb| g.supported_crypto_backends.iter().any(|b| b == cb))
                                    .unwrap_or(true)
                        });
                        if !has_vram_gpu && !pref.allow_cpu_fallback {
                            return false;
                        }
                    } else if let Some(ref cb) = pref.required_crypto_backend {
                        let has_cb = w.gpu_capabilities.iter().any(|g| {
                            g.supported_crypto_backends.iter().any(|b| b == cb)
                        });
                        if !has_cb && !pref.allow_cpu_fallback {
                            return false;
                        }
                    }
                }
                true
            })
            .cloned()
            .collect();

        let total_shards = req
            .preferred_shards
            .or_else(|| {
                cands
                    .iter()
                    .flat_map(|w| w.artifacts.iter())
                    .find(|a| a.model_id == req.model_id)
                    .map(|a| a.total_shards)
            })
            .ok_or_else(|| format!("no healthy workers advertise artifacts for '{}'", req.model_id))?;

        let mut by_shard = vec![Vec::new(); total_shards as usize];
        for w in &cands {
            for a in &w.artifacts {
                if a.model_id == req.model_id && a.total_shards == total_shards && a.shard_index < total_shards {
                    by_shard[a.shard_index as usize].push((w, a));
                }
            }
        }
        for list in &mut by_shard {
            list.sort_by(|(w1, a1), (w2, a2)| {
                let g1_score = w1
                    .gpu_capabilities
                    .iter()
                    .map(|g| g.measured_z64_gops)
                    .fold(0.0f64, f64::max);
                let g2_score = w2
                    .gpu_capabilities
                    .iter()
                    .map(|g| g.measured_z64_gops)
                    .fold(0.0f64, f64::max);
                a2.resident_in_ram
                    .cmp(&a1.resident_in_ram)
                    .then_with(|| g2_score.total_cmp(&g1_score))
                    .then_with(|| w1.rtt_ms_estimate.total_cmp(&w2.rtt_ms_estimate))
            });
        }

        // Phase 15: Single-Worker Confidential Execution (`single_worker_fhe_v1`):
        // Eliminates BOTH non-colluding operator-pair matching AND metro proximity!
        // Works on ANY single healthy worker (even if only 1 operator exists in the pool).
        if req.privacy_mode == "single_worker_fhe_v1" {
            let mut p0s = Vec::with_capacity(total_shards as usize);
            let mut warm = 0usize;
            let mut cold = 0usize;
            for s in 0..total_shards as usize {
                let a = by_shard[s]
                    .first()
                    .copied()
                    .ok_or_else(|| format!("no healthy worker for single_worker_fhe_v1 shard {s}"))?;
                if a.1.resident_in_ram { warm += 1; } else { cold += 1; }
                p0s.push(a);
            }
            let n = total_shards as usize;
            let mut st0 = Vec::with_capacity(n);
            for s in 0..n {
                let (w0, a0) = p0s[s];
                st0.push(StageAssignment {
                    stage_index: s as u16,
                    party_id: 0,
                    worker_id: w0.worker_id.clone(),
                    trust_domain: w0.trust_domain.clone(),
                    worker_ed25519_pk_hex: w0.ed25519_pk_hex.clone(),
                    worker_x25519_pk_hex: w0.x25519_pk_hex.clone(),
                    p2p_endpoint: w0.p2p_endpoint.clone(),
                    artifact_id: a0.artifact_id.clone(),
                    layer_start: a0.layer_start,
                    layer_end: a0.layer_end,
                    permitted_predecessor: if s == 0 { "api".into() } else { p0s[s - 1].0.worker_id.clone() },
                    permitted_successor: if s + 1 == n { "api".into() } else { p0s[s + 1].0.worker_id.clone() },
                    peer_mpc_worker_id: "none_single_worker_fhe".into(),
                    peer_mpc_endpoint: String::new(),
                    peer_mpc_x25519_pk_hex: String::new(),
                    standby_worker_ids: Vec::new(),
                });
            }
            let now = now_ms();
            let path_id = format!("path-fhe-{now}-{}", req.session_id);
            let mut path = ExecutionPath {
                version: EXECUTION_PATH_VERSION,
                path_id: path_id.clone(),
                session_id: req.session_id.clone(),
                model_id: req.model_id.clone(),
                model_version: p0s[0].1.artifact_id.clone(),
                privacy_mode: req.privacy_mode.clone(),
                route_epoch: 1,
                api_recipient_x25519_pk_hex: req.api_recipient_x25519_pk_hex.clone(),
                api_recipient_endpoint: req.api_recipient_endpoint.clone(),
                pool_id: req.pool_id.clone(),
                context_budget: req.context_budget,
                generation_budget: req.generation_budget,
                window_tokens: req.window_tokens.max(1),
                window_start_pos: 0,
                window_end_pos: req.window_tokens.max(1),
                speculative_batch_limit: req.speculative_batch_limit,
                issued_at_unix_ms: now,
                expires_at_unix_ms: now + 600_000,
                estimated_credits: (req.window_tokens as u64) * (total_shards as u64),
                lanes: vec![LaneAssignment { party_id: 0, stages: st0 }],
                coordinator_ed25519_pk_hex: String::new(),
                coordinator_signature_hex: String::new(),
            };
            path.verify_lane_independence()?;
            self.attest(&mut path);
            let mut reserved = 0usize;
            for st in &path.lanes[0].stages {
                if let Some(w) = wg.get_mut(&st.worker_id) {
                    w.active_sessions += 1;
                    reserved += 1;
                }
            }
            drop(wg);
            let d0: Vec<TrustDomain> = path.lanes[0].stages.iter().map(|s| s.trust_domain.clone()).collect();
            self.routes.write().unwrap().insert(
                path_id,
                ActiveRoute { path: path.clone(), historical_domains: [d0, Vec::new()], cancelled: false },
            );
            let mut st = self.stats.write().unwrap();
            st.total_paths_planned += 1;
            st.active_paths = self.routes.read().unwrap().values().filter(|r| !r.cancelled).count();
            st.control_plane_requests_total += 1;
            return Ok(PlanPathResponse {
                path,
                warm_artifacts_used: warm,
                cold_artifacts_needed: cold,
                reserved_worker_count: reserved,
            });
        }

        let mut d0: Vec<TrustDomain> = Vec::new();
        let mut d1: Vec<TrustDomain> = Vec::new();
        let mut p0s = Vec::new();
        let mut p1s = Vec::new();
        let mut warm = 0usize;
        let mut cold = 0usize;
        for s in 0..total_shards as usize {
            let list = &by_shard[s];
            let a = list
                .iter()
                .find(|(w, _)| !d1.iter().any(|d| d.conflicts_with(&w.trust_domain)))
                .copied()
                .ok_or_else(|| format!("no independent Lane 0 worker for shard {s}"))?;
            d0.push(a.0.trust_domain.clone());
            p0s.push(a);
            if a.1.resident_in_ram { warm += 1; } else { cold += 1; }

            let b = list
                .iter()
                .find(|(w, _)| w.worker_id != a.0.worker_id && !d0.iter().any(|d| d.conflicts_with(&w.trust_domain)))
                .copied()
                .ok_or_else(|| format!("no trust-domain-independent Lane 1 worker for shard {s}"))?;
            d1.push(b.0.trust_domain.clone());
            p1s.push(b);
            if b.1.resident_in_ram { warm += 1; } else { cold += 1; }
        }

        let n = total_shards as usize;
        let mut st0 = Vec::with_capacity(n);
        let mut st1 = Vec::with_capacity(n);
        for s in 0..n {
            let (w0, a0) = p0s[s];
            let (w1, a1) = p1s[s];
            st0.push(StageAssignment {
                stage_index: s as u16,
                party_id: 0,
                worker_id: w0.worker_id.clone(),
                trust_domain: w0.trust_domain.clone(),
                worker_ed25519_pk_hex: w0.ed25519_pk_hex.clone(),
                worker_x25519_pk_hex: w0.x25519_pk_hex.clone(),
                p2p_endpoint: w0.p2p_endpoint.clone(),
                artifact_id: a0.artifact_id.clone(),
                layer_start: a0.layer_start,
                layer_end: a0.layer_end,
                permitted_predecessor: if s == 0 { "api".into() } else { p0s[s - 1].0.worker_id.clone() },
                permitted_successor: if s + 1 == n { "api".into() } else { p0s[s + 1].0.worker_id.clone() },
                peer_mpc_worker_id: w1.worker_id.clone(),
                peer_mpc_endpoint: w1.p2p_endpoint.clone(),
                peer_mpc_x25519_pk_hex: w1.x25519_pk_hex.clone(),
                standby_worker_ids: Vec::new(),
            });
            st1.push(StageAssignment {
                stage_index: s as u16,
                party_id: 1,
                worker_id: w1.worker_id.clone(),
                trust_domain: w1.trust_domain.clone(),
                worker_ed25519_pk_hex: w1.ed25519_pk_hex.clone(),
                worker_x25519_pk_hex: w1.x25519_pk_hex.clone(),
                p2p_endpoint: w1.p2p_endpoint.clone(),
                artifact_id: a1.artifact_id.clone(),
                layer_start: a1.layer_start,
                layer_end: a1.layer_end,
                permitted_predecessor: if s == 0 { "api".into() } else { p1s[s - 1].0.worker_id.clone() },
                permitted_successor: if s + 1 == n { "api".into() } else { p1s[s + 1].0.worker_id.clone() },
                peer_mpc_worker_id: w0.worker_id.clone(),
                peer_mpc_endpoint: w0.p2p_endpoint.clone(),
                peer_mpc_x25519_pk_hex: w0.x25519_pk_hex.clone(),
                standby_worker_ids: Vec::new(),
            });
        }

        let now = now_ms();
        let path_id = format!("path-{now}-{}", req.session_id);
        let mut path = ExecutionPath {
            version: EXECUTION_PATH_VERSION,
            path_id: path_id.clone(),
            session_id: req.session_id.clone(),
            model_id: req.model_id.clone(),
            model_version: p0s[0].1.artifact_id.clone(),
            privacy_mode: req.privacy_mode.clone(),
            route_epoch: 1,
            api_recipient_x25519_pk_hex: req.api_recipient_x25519_pk_hex.clone(),
            api_recipient_endpoint: req.api_recipient_endpoint.clone(),
            pool_id: req.pool_id.clone(),
            context_budget: req.context_budget,
            generation_budget: req.generation_budget,
            window_tokens: req.window_tokens.max(1),
            window_start_pos: 0,
            window_end_pos: req.window_tokens.max(1),
            speculative_batch_limit: req.speculative_batch_limit,
            issued_at_unix_ms: now,
            expires_at_unix_ms: now + 600_000,
            estimated_credits: (req.window_tokens as u64) * (total_shards as u64) * 2,
            lanes: vec![
                LaneAssignment { party_id: 0, stages: st0 },
                LaneAssignment { party_id: 1, stages: st1 },
            ],
            coordinator_ed25519_pk_hex: String::new(),
            coordinator_signature_hex: String::new(),
        };
        path.verify_lane_independence()?;
        self.attest(&mut path);

        let mut reserved = 0usize;
        for lane in &path.lanes {
            for st in &lane.stages {
                if let Some(w) = wg.get_mut(&st.worker_id) {
                    w.active_sessions += 1;
                    reserved += 1;
                }
            }
        }
        drop(wg);

        self.routes.write().unwrap().insert(
            path_id,
            ActiveRoute { path: path.clone(), historical_domains: [d0, d1], cancelled: false },
        );
        let mut st = self.stats.write().unwrap();
        st.total_paths_planned += 1;
        st.active_paths = self.routes.read().unwrap().values().filter(|r| !r.cancelled).count();
        st.control_plane_requests_total += 1;

        Ok(PlanPathResponse {
            path,
            warm_artifacts_used: warm,
            cold_artifacts_needed: cold,
            reserved_worker_count: reserved,
        })
    }

    pub fn renew_window(&self, req: &RenewWindowRequest) -> Result<RenewWindowResponse, String> {
        let mut rg = self.routes.write().unwrap();
        let r = rg.get_mut(&req.path_id).ok_or_else(|| "unknown path_id".to_string())?;
        if r.cancelled { return Err("path cancelled".into()); }
        if r.path.route_epoch != req.current_epoch { return Err("stale epoch".into()); }
        r.path.window_end_pos = (r.path.window_end_pos + req.add_tokens)
            .min(r.path.context_budget + r.path.generation_budget);
        self.attest(&mut r.path);
        let updated = r.path.clone();
        drop(rg);
        let mut st = self.stats.write().unwrap();
        st.total_window_renewals += 1;
        st.control_plane_requests_total += 1;
        Ok(RenewWindowResponse { path: updated })
    }

    pub fn failover(&self, req: &FailoverRequest) -> Result<FailoverResponse, String> {
        let mut wg = self.workers.write().unwrap();
        if let Some(fw) = wg.get_mut(&req.failed_worker_id) {
            fw.healthy = false;
            fw.active_sessions = fw.active_sessions.saturating_sub(1);
        }
        let mut rg = self.routes.write().unwrap();
        let r = rg.get_mut(&req.path_id).ok_or_else(|| "unknown path_id".to_string())?;
        let party = req.failed_party_id as usize;
        let other = 1 - party;
        let sidx = req.failed_stage_index as usize;
        let art = r.path.lanes[party].stages[sidx].artifact_id.clone();
        let rep = wg
            .values()
            .find(|w| {
                w.healthy
                    && w.worker_id != req.failed_worker_id
                    && w.artifacts.iter().any(|a| a.artifact_id == art)
                    && !r.historical_domains[other].iter().any(|d| d.conflicts_with(&w.trust_domain))
            })
            .cloned()
            .ok_or_else(|| "no trust-domain-independent standby available".to_string())?;
        r.path.route_epoch += 1;
        let new_epoch = r.path.route_epoch;
        let rep_id = rep.worker_id.clone();
        r.path.lanes[party].stages[sidx].worker_id = rep_id.clone();
        r.path.lanes[party].stages[sidx].trust_domain = rep.trust_domain.clone();
        r.path.lanes[party].stages[sidx].p2p_endpoint = rep.p2p_endpoint.clone();
        r.path.lanes[party].stages[sidx].worker_x25519_pk_hex = rep.x25519_pk_hex.clone();
        r.historical_domains[party].push(rep.trust_domain);
        r.path.verify_lane_independence()?;
        self.attest(&mut r.path);
        let updated = r.path.clone();
        drop(rg);
        drop(wg);
        let mut st = self.stats.write().unwrap();
        st.total_failovers += 1;
        st.control_plane_requests_total += 1;
        Ok(FailoverResponse { path: updated, replacement_worker_id: rep_id, new_epoch })
    }

    pub fn cancel_path(&self, path_id: &str) -> Result<(), String> {
        let mut rg = self.routes.write().unwrap();
        let r = rg.get_mut(path_id).ok_or_else(|| "unknown path_id".to_string())?;
        r.cancelled = true;
        let active = rg.values().filter(|x| !x.cancelled).count();
        drop(rg);
        let mut st = self.stats.write().unwrap();
        st.active_paths = active;
        st.control_plane_requests_total += 1;
        Ok(())
    }
}

#[cfg(test)]
mod phase14_gpu_tests {
    use super::*;
    use latent0_proto::execution_path::{
        AcceleratorPreference, GpuCapabilityAdvertisement, ShardArtifactRef,
    };

    fn mk_gpu_worker(
        id: &str,
        op: &str,
        org: &str,
        backend: &str,
        vram_free_mb: u64,
        gops: f64,
    ) -> P2pWorkerDescriptor {
        P2pWorkerDescriptor {
            worker_id: id.into(),
            trust_domain: TrustDomain::new(op, org, format!("infra:{op}")),
            ed25519_pk_hex: "00".repeat(32),
            x25519_pk_hex: "11".repeat(32),
            p2p_endpoint: format!("127.0.0.1:{}", 30000 + vram_free_mb % 1000),
            target_abi: backend.into(),
            max_memory_bytes: 16 << 30,
            free_memory_bytes: 12 << 30,
            max_sessions: 4,
            active_sessions: 0,
            pool_ids: vec!["public".into()],
            public_opted_in: true,
            artifacts: vec![ShardArtifactRef {
                artifact_id: "sha256:qwen7b-s0".into(),
                model_id: "Qwen/Qwen2.5-7B-Instruct".into(),
                shard_index: 0,
                total_shards: 1,
                layer_start: 0,
                layer_end: 28,
                target_abi: backend.into(),
                quant_format: "q4_g64_z64".into(),
                size_bytes: 3800 << 20,
                resident_in_ram: true,
            }],
            gpu_capabilities: vec![GpuCapabilityAdvertisement {
                device_name: format!("{backend}-device"),
                backend: backend.into(),
                vram_total_mb: vram_free_mb + 512,
                vram_free_mb,
                measured_z64_gops: gops,
                measured_ntt_ops_per_s: 1200.0,
                supported_crypto_backends: vec!["compact_mpc_v10".into(), "ckks_n8192".into()],
                supports_gpu_resident_kv: true,
                supports_async_overlap: true,
                validation_status: "functionally_tested".into(),
            }],
            rtt_ms_estimate: 1.2,
            healthy: true,
            last_heartbeat_unix_ms: 0,
        }
    }

    #[test]
    fn phase14_coordinator_plans_heterogeneous_nvidia_amd_gpu_lanes_with_zero_data_plane() {
        let cp = P2pControlPlane::new("test-secret");
        // Under-VRAM 2GB GPU must be filtered out when 4GB is required with no CPU fallback
        cp.register_worker(mk_gpu_worker("w-small-2g", "op:small", "org:small", "vulkan-compute", 2048, 25.0));
        // Distinct-operator heterogeneous NVIDIA + AMD consumer GPUs (4-8GB VRAM)
        cp.register_worker(mk_gpu_worker("w-nv-8g", "op:nv", "org:nv", "nvidia-cuda", 8192, 95.0));
        cp.register_worker(mk_gpu_worker("w-amd-6g", "op:amd", "org:amd", "amd-rocm-hip", 6144, 72.0));

        let req = PlanPathRequest {
            session_id: "sess-p14-gpu".into(),
            model_id: "Qwen/Qwen2.5-7B-Instruct".into(),
            pool_id: "public".into(),
            context_budget: 2048,
            generation_budget: 128,
            window_tokens: 64,
            privacy_mode: "pk_sealed_mpc2p_v1".into(),
            api_recipient_x25519_pk_hex: "22".repeat(32),
            api_recipient_endpoint: "127.0.0.1:40000".into(),
            speculative_batch_limit: 4,
            max_credits: None,
            preferred_shards: Some(1),
            accelerator_preference: Some(AcceleratorPreference {
                min_vram_free_mb: 4096,
                required_crypto_backend: Some("compact_mpc_v10".into()),
                allow_heterogeneous_lanes: true,
                allow_cpu_fallback: false,
            }),
        };

        let resp = cp.plan_path(&req).expect("heterogeneous NVIDIA + AMD GPU path must succeed");
        assert_eq!(resp.path.lanes[0].stages[0].worker_id, "w-nv-8g");
        assert_eq!(resp.path.lanes[1].stages[0].worker_id, "w-amd-6g");
        assert_eq!(cp.stats().inference_payload_bytes_relayed, 0);
    }

    #[test]
    fn phase15_coordinator_plans_single_worker_fhe_with_only_one_operator_and_zero_data_plane() {
        let cp = P2pControlPlane::new("test-secret-fhe");
        // ONLY ONE worker/operator in the entire network!
        cp.register_worker(mk_gpu_worker("w-solo-rtx", "op:solo", "org:solo", "nvidia-cuda", 8192, 95.0));

        // 1. MPC still strictly refuses 1 operator!
        let mpc_req = PlanPathRequest {
            session_id: "sess-mpc-fail".into(),
            model_id: "Qwen/Qwen2.5-7B-Instruct".into(),
            pool_id: "public".into(),
            context_budget: 512,
            generation_budget: 32,
            window_tokens: 32,
            privacy_mode: "pk_sealed_mpc2p_v1".into(),
            api_recipient_x25519_pk_hex: "22".repeat(32),
            api_recipient_endpoint: "127.0.0.1:40000".into(),
            speculative_batch_limit: 1,
            max_credits: None,
            preferred_shards: Some(1),
            accelerator_preference: None,
        };
        assert!(cp.plan_path(&mpc_req).is_err(), "MPC must still require 2 distinct operators");

        // 2. Single-Worker FHE succeeds on that SINGLE untrusted worker (0 peers, 0 metro constraint, 0B coord relay)!
        let mut fhe_req = mpc_req;
        fhe_req.session_id = "sess-fhe-solo".into();
        fhe_req.privacy_mode = "single_worker_fhe_v1".into();
        let resp = cp.plan_path(&fhe_req).expect("single_worker_fhe_v1 must succeed on 1 worker");
        assert_eq!(resp.path.lanes.len(), 1);
        assert_eq!(resp.path.lanes[0].stages[0].worker_id, "w-solo-rtx");
        assert_eq!(resp.path.lanes[0].stages[0].peer_mpc_worker_id, "none_single_worker_fhe");
        assert_eq!(cp.stats().inference_payload_bytes_relayed, 0);
    }
}
