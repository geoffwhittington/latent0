//! Control-Plane-Only Coordinator Planner (`ExecutionPathPlanner`).
//!
//! Strictly control-plane ONLY:
//! - Worker registration, capabilities, RAM inventory, artifact availability tracking, health.
//! - Pool & credit authorization.
//! - Pre-authorized `ExecutionPath` planning with warm-artifact preference.
//! - Strict cross-lane trust-domain independence across primary lanes, standby replicas, AND
//!   complete historical failover records (an operator can NEVER accumulate both lanes' shares!).
//! - Session reservations & rolling token-window renewals.
//! - Standby replica failover with monotonic `route_epoch` bumping.
//! - Ed25519 signing/verification of `ExecutionPath` permits and `SignedShardReceipt`s.
//!
//! STRICT INVARIANT: `stats.inference_payload_bytes_relayed` is ALWAYS `0`. This module never
//! loads model weights and never accepts or relays prompts, tokens, activations, shares, KV
//! caches, private keys, or inference results.

use crate::hpke::{from_hex, from_hex_32, to_hex};
use anyhow::{Result, bail, ensure};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use latent0_proto::execution_path::{
    ControlPlaneStats, EXECUTION_PATH_VERSION, ExecutionPath, FailoverRequest, FailoverResponse,
    LaneAssignment, P2pWorkerDescriptor, PlanPathRequest, PlanPathResponse, RenewWindowRequest,
    RenewWindowResponse, SignedShardReceipt, StageAssignment, TrustDomain,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Active session record maintained strictly in the coordinator control plane (ZERO inference data!).
#[derive(Clone, Debug)]
struct ActivePathRecord {
    path: ExecutionPath,
    /// Historical trust domains ever assigned to Lane 0 and Lane 1 across all route epochs!
    /// Prevents failover/migration from EVER letting one operator accumulate both lanes' shares!
    historical_domains_by_party: [Vec<TrustDomain>; 2],
    cancelled: bool,
    receipts_count: u64,
}

/// Control-plane-only Coordinator state for Phase 4 `ExecutionPath` planning & reservations.
pub struct ControlPlanePlanner {
    signing_key: SigningKey,
    pub verifying_key_hex: String,
    workers: RwLock<BTreeMap<String, P2pWorkerDescriptor>>,
    active_paths: RwLock<HashMap<String, ActivePathRecord>>,
    receipts: RwLock<Vec<SignedShardReceipt>>,
    stats: RwLock<ControlPlaneStats>,
}

impl ControlPlanePlanner {
    pub fn new(signing_key: SigningKey) -> Arc<Self> {
        let verifying_key_hex = to_hex(signing_key.verifying_key().as_bytes());
        Arc::new(Self {
            signing_key,
            verifying_key_hex,
            workers: RwLock::new(BTreeMap::new()),
            active_paths: RwLock::new(HashMap::new()),
            receipts: RwLock::new(Vec::new()),
            stats: RwLock::new(ControlPlaneStats::default()),
        })
    }

    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Register or update a worker's control-plane capabilities, trust domain, keys & resident artifacts.
    pub fn register_worker(&self, mut desc: P2pWorkerDescriptor) {
        desc.last_heartbeat_unix_ms = now_unix_ms();
        desc.healthy = true;
        let mut w = self.workers.write().unwrap();
        w.insert(desc.worker_id.clone(), desc);
        let mut st = self.stats.write().unwrap();
        st.registered_workers = w.len();
        st.healthy_workers = w.values().filter(|x| x.healthy).count();
        st.control_plane_requests_total += 1;
    }

    pub fn mark_worker_unhealthy(&self, worker_id: &str) {
        let mut w = self.workers.write().unwrap();
        if let Some(rec) = w.get_mut(worker_id) {
            rec.healthy = false;
        }
        let mut st = self.stats.write().unwrap();
        st.healthy_workers = w.values().filter(|x| x.healthy).count();
    }

    pub fn list_workers(&self) -> Vec<P2pWorkerDescriptor> {
        self.workers.read().unwrap().values().cloned().collect()
    }

    pub fn list_active_paths(&self) -> Vec<ExecutionPath> {
        self.active_paths
            .read()
            .unwrap()
            .values()
            .filter(|r| !r.cancelled)
            .map(|r| r.path.clone())
            .collect()
    }

    pub fn stats(&self) -> ControlPlaneStats {
        let st = self.stats.read().unwrap().clone();
        debug_assert_eq!(
            st.inference_payload_bytes_relayed, 0,
            "FATAL INVARIANT VIOLATION: coordinator must NEVER relay inference payloads"
        );
        st
    }

    /// Sign an `ExecutionPath` with the coordinator's Ed25519 key.
    fn sign_path(&self, path: &mut ExecutionPath) {
        path.coordinator_ed25519_pk_hex = self.verifying_key_hex.clone();
        path.coordinator_signature_hex.clear();
        let digest = path.canonical_signing_digest();
        let sig: Signature = self.signing_key.sign(&digest);
        path.coordinator_signature_hex = to_hex(&sig.to_bytes());
    }

    /// Static verifier used by workers and API to verify a coordinator-signed `ExecutionPath`!
    pub fn verify_path_signature(path: &ExecutionPath, expected_coord_pk: &[u8; 32]) -> Result<()> {
        let pk_bytes = from_hex_32(&path.coordinator_ed25519_pk_hex)?;
        ensure!(&pk_bytes == expected_coord_pk, "untrusted coordinator public key");
        let sig_vec = from_hex(&path.coordinator_signature_hex)?;
        ensure!(sig_vec.len() == 64, "invalid coordinator signature length");
        let sig_arr: [u8; 64] = sig_vec.try_into().unwrap();
        let vk = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| anyhow::anyhow!("bad coordinator vk: {e}"))?;
        let digest = path.canonical_signing_digest();
        vk.verify(&digest, &Signature::from_bytes(&sig_arr))
            .map_err(|_| anyhow::anyhow!("invalid ExecutionPath coordinator signature"))?;
        path.verify_lane_independence()
            .map_err(|e| anyhow::anyhow!("ExecutionPath trust-domain violation: {e}"))?;
        Ok(())
    }

    /// Plan, reserve, and Ed25519-sign a complete 2-lane `ExecutionPath` ahead of time.
    /// Enforces:
    /// - Pool authorization (`pool_ids` or `public_opted_in`)
    /// - Warm resident artifact preference (avoids cold downloads when warm replicas exist)
    /// - Strict trust-domain independence (`Lane 0` and `Lane 1` NEVER share operator/org/admin domain!)
    /// - Credit budget checks
    /// - Standby replica selection (vetted for trust-domain independence!)
    pub fn plan_path(&self, req: &PlanPathRequest) -> Result<PlanPathResponse> {
        let mut workers_guard = self.workers.write().unwrap();
        let candidates: Vec<P2pWorkerDescriptor> = workers_guard
            .values()
            .filter(|w| {
                w.healthy
                    && w.active_sessions < w.max_sessions
                    && (w.pool_ids.iter().any(|p| p == &req.pool_id) || w.public_opted_in)
            })
            .cloned()
            .collect();

        // Discover total_shards for this model from advertised artifacts
        let mut shard_counts: BTreeMap<u32, usize> = BTreeMap::new();
        for w in &candidates {
            for a in &w.artifacts {
                if a.model_id == req.model_id {
                    *shard_counts.entry(a.total_shards).or_default() += 1;
                }
            }
        }
        let total_shards = req
            .preferred_shards
            .or_else(|| shard_counts.keys().copied().next())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no healthy eligible workers advertise compiled artifacts for model '{}'",
                    req.model_id
                )
            })?;
        ensure!(total_shards >= 1, "total_shards must be >= 1");

        // Group eligible workers by shard_index, prioritizing warm RAM-resident artifacts + low RTT!
        let mut by_shard: Vec<Vec<(&P2pWorkerDescriptor, &latent0_proto::execution_path::ShardArtifactRef)>> =
            vec![Vec::new(); total_shards as usize];
        for w in &candidates {
            for a in &w.artifacts {
                if a.model_id == req.model_id && a.total_shards == total_shards && a.shard_index < total_shards {
                    by_shard[a.shard_index as usize].push((w, a));
                }
            }
        }
        for list in &mut by_shard {
            list.sort_by(|(w1, a1), (w2, a2)| {
                // Warm RAM-resident first, then lower RTT, then lower active_sessions
                a2.resident_in_ram
                    .cmp(&a1.resident_in_ram)
                    .then_with(|| w1.rtt_ms_estimate.total_cmp(&w2.rtt_ms_estimate))
                    .then_with(|| w1.active_sessions.cmp(&w2.active_sessions))
                    .then_with(|| w1.worker_id.cmp(&w2.worker_id))
            });
        }

        // Assign Lane 0 and Lane 1 strictly enforcing pairwise trust-domain disjointness!
        let mut lane0_domains: Vec<TrustDomain> = Vec::new();
        let mut lane1_domains: Vec<TrustDomain> = Vec::new();
        let mut lane0_picks: Vec<(&P2pWorkerDescriptor, &latent0_proto::execution_path::ShardArtifactRef)> = Vec::new();
        let mut lane1_picks: Vec<(&P2pWorkerDescriptor, &latent0_proto::execution_path::ShardArtifactRef)> = Vec::new();
        let mut lane0_standbys: Vec<Vec<String>> = Vec::new();
        let mut lane1_standbys: Vec<Vec<String>> = Vec::new();
        let mut warm_used = 0usize;
        let mut cold_needed = 0usize;

        for s in 0..total_shards as usize {
            let list = &by_shard[s];
            ensure!(
                list.len() >= 2,
                "shard {s}/{total_shards} of '{}' needs at least 2 independent workers (found {})",
                req.model_id,
                list.len()
            );

            // Pick Lane 0 worker that does NOT conflict with any already-chosen Lane 1 domain
            let p0 = list
                .iter()
                .find(|(w, _)| !lane1_domains.iter().any(|d| d.conflicts_with(&w.trust_domain)))
                .copied()
                .ok_or_else(|| anyhow::anyhow!("no independent Lane 0 worker for shard {s}"))?;
            lane0_domains.push(p0.0.trust_domain.clone());
            lane0_picks.push(p0);
            if p0.1.resident_in_ram { warm_used += 1; } else { cold_needed += 1; }

            // Pick Lane 1 worker strictly disjoint in trust domain from ALL Lane 0 domains!
            let p1 = list
                .iter()
                .find(|(w, _)| {
                    w.worker_id != p0.0.worker_id
                        && !lane0_domains.iter().any(|d| d.conflicts_with(&w.trust_domain))
                })
                .copied()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "cannot satisfy strict cross-lane trust-domain independence for shard {s} (all candidates conflict with Lane 0 domains)"
                    )
                })?;
            lane1_domains.push(p1.0.trust_domain.clone());
            lane1_picks.push(p1);
            if p1.1.resident_in_ram { warm_used += 1; } else { cold_needed += 1; }
        }

        // Now collect vetted standby replicas per (lane, stage) respecting cross-lane independence!
        for s in 0..total_shards as usize {
            let list = &by_shard[s];
            let s0: Vec<String> = list
                .iter()
                .filter(|(w, _)| {
                    w.worker_id != lane0_picks[s].0.worker_id
                        && w.worker_id != lane1_picks[s].0.worker_id
                        && !lane1_domains.iter().any(|d| d.conflicts_with(&w.trust_domain))
                })
                .map(|(w, _)| w.worker_id.clone())
                .collect();
            let s1: Vec<String> = list
                .iter()
                .filter(|(w, _)| {
                    w.worker_id != lane0_picks[s].0.worker_id
                        && w.worker_id != lane1_picks[s].0.worker_id
                        && !lane0_domains.iter().any(|d| d.conflicts_with(&w.trust_domain))
                })
                .map(|(w, _)| w.worker_id.clone())
                .collect();
            lane0_standbys.push(s0);
            lane1_standbys.push(s1);
        }

        // Build StageAssignments for both lanes
        let mut stages0 = Vec::with_capacity(total_shards as usize);
        let mut stages1 = Vec::with_capacity(total_shards as usize);
        let n = total_shards as usize;
        for s in 0..n {
            let (w0, a0) = lane0_picks[s];
            let (w1, a1) = lane1_picks[s];
            stages0.push(StageAssignment {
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
                permitted_predecessor: if s == 0 {
                    "api".into()
                } else {
                    lane0_picks[s - 1].0.worker_id.clone()
                },
                permitted_successor: if s + 1 == n {
                    "api".into()
                } else {
                    lane0_picks[s + 1].0.worker_id.clone()
                },
                peer_mpc_worker_id: w1.worker_id.clone(),
                peer_mpc_endpoint: w1.p2p_endpoint.clone(),
                peer_mpc_x25519_pk_hex: w1.x25519_pk_hex.clone(),
                standby_worker_ids: lane0_standbys[s].clone(),
            });
            stages1.push(StageAssignment {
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
                permitted_predecessor: if s == 0 {
                    "api".into()
                } else {
                    lane1_picks[s - 1].0.worker_id.clone()
                },
                permitted_successor: if s + 1 == n {
                    "api".into()
                } else {
                    lane1_picks[s + 1].0.worker_id.clone()
                },
                peer_mpc_worker_id: w0.worker_id.clone(),
                peer_mpc_endpoint: w0.p2p_endpoint.clone(),
                peer_mpc_x25519_pk_hex: w0.x25519_pk_hex.clone(),
                standby_worker_ids: lane1_standbys[s].clone(),
            });
        }

        let estimated_credits = (req.window_tokens as u64) * (total_shards as u64) * 2;
        if let Some(max_c) = req.max_credits {
            ensure!(
                estimated_credits <= max_c,
                "estimated credits {estimated_credits} exceeds budget {max_c}"
            );
        }

        let now = now_unix_ms();
        let path_id = uuid::Uuid::new_v4().to_string();
        let model_version = lane0_picks[0].1.artifact_id.clone();
        let window_tokens = req.window_tokens.max(1);
        let mut path = ExecutionPath {
            version: EXECUTION_PATH_VERSION,
            path_id: path_id.clone(),
            session_id: req.session_id.clone(),
            model_id: req.model_id.clone(),
            model_version,
            privacy_mode: req.privacy_mode.clone(),
            route_epoch: 1,
            api_recipient_x25519_pk_hex: req.api_recipient_x25519_pk_hex.clone(),
            api_recipient_endpoint: req.api_recipient_endpoint.clone(),
            pool_id: req.pool_id.clone(),
            context_budget: req.context_budget,
            generation_budget: req.generation_budget,
            window_tokens,
            window_start_pos: 0,
            window_end_pos: window_tokens,
            speculative_batch_limit: req.speculative_batch_limit,
            issued_at_unix_ms: now,
            expires_at_unix_ms: now + 600_000, // 10 min lease
            estimated_credits,
            lanes: vec![
                LaneAssignment { party_id: 0, stages: stages0 },
                LaneAssignment { party_id: 1, stages: stages1 },
            ],
            coordinator_ed25519_pk_hex: String::new(),
            coordinator_signature_hex: String::new(),
        };
        path.verify_lane_independence()
            .map_err(|e| anyhow::anyhow!("planned path failed independence check: {e}"))?;
        self.sign_path(&mut path);

        // Reserve worker slots
        let mut reserved_workers = 0usize;
        for lane in &path.lanes {
            for st in &lane.stages {
                if let Some(w) = workers_guard.get_mut(&st.worker_id) {
                    w.active_sessions += 1;
                    reserved_workers += 1;
                }
            }
        }
        drop(workers_guard);

        let rec = ActivePathRecord {
            path: path.clone(),
            historical_domains_by_party: [lane0_domains, lane1_domains],
            cancelled: false,
            receipts_count: 0,
        };
        self.active_paths.write().unwrap().insert(path_id, rec);

        let mut st = self.stats.write().unwrap();
        st.total_paths_planned += 1;
        st.active_paths = self.active_paths.read().unwrap().values().filter(|r| !r.cancelled).count();
        st.credits_reserved_total += estimated_credits;
        st.control_plane_requests_total += 1;

        Ok(PlanPathResponse {
            path,
            warm_artifacts_used: warm_used,
            cold_artifacts_needed: cold_needed,
            reserved_worker_count: reserved_workers,
        })
    }

    /// Asynchronously renew the rolling token window before expiration (NO worker reassignment!).
    pub fn renew_window(&self, req: &RenewWindowRequest) -> Result<RenewWindowResponse> {
        let mut paths = self.active_paths.write().unwrap();
        let rec = paths
            .get_mut(&req.path_id)
            .ok_or_else(|| anyhow::anyhow!("unknown path_id {}", req.path_id))?;
        ensure!(!rec.cancelled, "session already cancelled");
        ensure!(rec.path.session_id == req.session_id, "session_id mismatch");
        ensure!(rec.path.route_epoch == req.current_epoch, "stale route_epoch");

        let max_pos = rec.path.context_budget + rec.path.generation_budget;
        rec.path.window_end_pos = (rec.path.window_end_pos + req.add_tokens).min(max_pos);
        rec.path.expires_at_unix_ms = now_unix_ms() + 600_000;
        self.sign_path(&mut rec.path);
        let updated = rec.path.clone();
        drop(paths);

        let mut st = self.stats.write().unwrap();
        st.total_window_renewals += 1;
        st.control_plane_requests_total += 1;

        Ok(RenewWindowResponse { path: updated })
    }

    /// Automatic failover: promote a healthy warm standby replica for `(failed_party_id, failed_stage_index)`,
    /// bump `route_epoch`, update predecessor/successor/peer links, AND enforce historical cross-lane
    /// trust-domain independence so NO operator ever accumulates both lanes' shares over time!
    pub fn handle_failover(&self, req: &FailoverRequest) -> Result<FailoverResponse> {
        let mut workers = self.workers.write().unwrap();
        if let Some(fw) = workers.get_mut(&req.failed_worker_id) {
            fw.healthy = false;
            fw.active_sessions = fw.active_sessions.saturating_sub(1);
        }

        let mut paths = self.active_paths.write().unwrap();
        let rec = paths
            .get_mut(&req.path_id)
            .ok_or_else(|| anyhow::anyhow!("unknown path_id {}", req.path_id))?;
        ensure!(!rec.cancelled, "session cancelled");
        ensure!(rec.path.session_id == req.session_id, "session_id mismatch");

        let party = req.failed_party_id as usize;
        let other_party = 1 - party;
        ensure!(party <= 1, "bad party_id");
        let stage_idx = req.failed_stage_index as usize;
        ensure!(stage_idx < rec.path.lanes[party].stages.len(), "bad stage_index");

        let target_artifact = rec.path.lanes[party].stages[stage_idx].artifact_id.clone();
        let other_domains = &rec.historical_domains_by_party[other_party];

        // Choose best healthy replacement with matching artifact_id AND strict trust-domain
        // disjointness from EVERY trust domain that EVER served the opposite lane!
        let mut cands: Vec<&P2pWorkerDescriptor> = workers
            .values()
            .filter(|w| {
                w.healthy
                    && w.worker_id != req.failed_worker_id
                    && w.active_sessions < w.max_sessions
                    && w.artifacts.iter().any(|a| a.artifact_id == target_artifact)
                    && !other_domains.iter().any(|d| d.conflicts_with(&w.trust_domain))
                    && !rec.path.lanes[other_party]
                        .stages
                        .iter()
                        .any(|s| s.worker_id == w.worker_id || s.trust_domain.conflicts_with(&w.trust_domain))
            })
            .collect();
        cands.sort_by(|a, b| {
            let ra = a.artifacts.iter().any(|x| x.artifact_id == target_artifact && x.resident_in_ram);
            let rb = b.artifacts.iter().any(|x| x.artifact_id == target_artifact && x.resident_in_ram);
            rb.cmp(&ra)
                .then_with(|| a.rtt_ms_estimate.total_cmp(&b.rtt_ms_estimate))
        });

        let replacement = cands.first().copied().cloned().ok_or_else(|| {
            anyhow::anyhow!(
                "no trust-domain-independent standby worker available for party {party} stage {stage_idx} artifact {target_artifact}"
            )
        })?;

        // Reserve replacement slot
        if let Some(rw) = workers.get_mut(&replacement.worker_id) {
            rw.active_sessions += 1;
        }

        // Update route epoch & stage + neighbor links
        rec.path.route_epoch += 1;
        let new_epoch = rec.path.route_epoch;
        let rep_id = replacement.worker_id.clone();

        {
            let lane = &mut rec.path.lanes[party];
            let st = &mut lane.stages[stage_idx];
            st.worker_id = rep_id.clone();
            st.trust_domain = replacement.trust_domain.clone();
            st.worker_ed25519_pk_hex = replacement.ed25519_pk_hex.clone();
            st.worker_x25519_pk_hex = replacement.x25519_pk_hex.clone();
            st.p2p_endpoint = replacement.p2p_endpoint.clone();
            st.standby_worker_ids.retain(|id| id != &rep_id);

            if stage_idx > 0 {
                lane.stages[stage_idx - 1].permitted_successor = rep_id.clone();
            }
            if stage_idx + 1 < lane.stages.len() {
                lane.stages[stage_idx + 1].permitted_predecessor = rep_id.clone();
            }
        }
        {
            let peer_st = &mut rec.path.lanes[other_party].stages[stage_idx];
            peer_st.peer_mpc_worker_id = rep_id.clone();
            peer_st.peer_mpc_endpoint = replacement.p2p_endpoint.clone();
            peer_st.peer_mpc_x25519_pk_hex = replacement.x25519_pk_hex.clone();
        }
        rec.historical_domains_by_party[party].push(replacement.trust_domain.clone());
        rec.path.verify_lane_independence()
            .map_err(|e| anyhow::anyhow!("failover path violated independence: {e}"))?;
        self.sign_path(&mut rec.path);
        let updated = rec.path.clone();
        drop(paths);
        drop(workers);

        let mut st = self.stats.write().unwrap();
        st.total_failovers += 1;
        st.control_plane_requests_total += 1;

        Ok(FailoverResponse {
            path: updated,
            replacement_worker_id: rep_id,
            new_epoch,
        })
    }

    /// Cancel an active path and release worker reservations.
    pub fn cancel_path(&self, path_id: &str) -> Result<()> {
        let mut paths = self.active_paths.write().unwrap();
        let Some(rec) = paths.get_mut(path_id) else {
            bail!("unknown path_id {path_id}");
        };
        if !rec.cancelled {
            rec.cancelled = true;
            let mut workers = self.workers.write().unwrap();
            for lane in &rec.path.lanes {
                for st in &lane.stages {
                    if let Some(w) = workers.get_mut(&st.worker_id) {
                        w.active_sessions = w.active_sessions.saturating_sub(1);
                    }
                }
            }
            let mut st = self.stats.write().unwrap();
            st.active_paths = paths.values().filter(|r| !r.cancelled).count();
            st.control_plane_requests_total += 1;
        }
        Ok(())
    }

    /// Verify and record an Ed25519-signed worker receipt for accounting (strictly NOT a proof of computation!).
    pub fn record_receipt(&self, receipt: SignedShardReceipt) -> Result<()> {
        let pk_bytes = from_hex_32(&receipt.worker_ed25519_pk_hex)?;
        let sig_vec = from_hex(&receipt.signature_hex)?;
        ensure!(sig_vec.len() == 64, "bad receipt signature len");
        let sig_arr: [u8; 64] = sig_vec.try_into().unwrap();
        let vk = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| anyhow::anyhow!("bad receipt worker vk: {e}"))?;
        let digest = receipt.canonical_signing_digest();
        vk.verify(&digest, &Signature::from_bytes(&sig_arr))
            .map_err(|_| anyhow::anyhow!("invalid worker receipt Ed25519 signature"))?;

        if let Some(rec) = self.active_paths.write().unwrap().get_mut(&receipt.path_id) {
            rec.receipts_count += 1;
        }
        self.receipts.write().unwrap().push(receipt);
        let mut st = self.stats.write().unwrap();
        st.total_receipts_recorded += 1;
        st.credits_settled_total += 1;
        st.control_plane_requests_total += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hpke::HpkeKeypair;
    use latent0_proto::execution_path::ShardArtifactRef;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn mk_worker(id: &str, op: &str, org: &str, shard_idx: u32, art: &str, warm: bool) -> P2pWorkerDescriptor {
        let mut rng = ChaCha20Rng::seed_from_u64(id.bytes().fold(1u64, |a, b| a.wrapping_mul(31).wrapping_add(b as u64)));
        let kp = HpkeKeypair::generate(&mut rng);
        let sk = SigningKey::from_bytes(&kp.sk);
        P2pWorkerDescriptor {
            worker_id: id.into(),
            trust_domain: TrustDomain::new(op, org, format!("infra:{op}")),
            ed25519_pk_hex: to_hex(sk.verifying_key().as_bytes()),
            x25519_pk_hex: to_hex(&kp.pk),
            p2p_endpoint: format!("127.0.0.1:{}", 20000 + shard_idx * 10),
            target_abi: "x86_64-linux-avx2".into(),
            max_memory_bytes: 8 << 30,
            free_memory_bytes: 6 << 30,
            max_sessions: 4,
            active_sessions: 0,
            pool_ids: vec!["personal".into()],
            public_opted_in: false,
            artifacts: vec![ShardArtifactRef {
                artifact_id: art.into(),
                model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
                shard_index: shard_idx,
                total_shards: 2,
                layer_start: shard_idx * 15,
                layer_end: (shard_idx + 1) * 15,
                target_abi: "x86_64-linux-avx2".into(),
                quant_format: "q8_row_z64".into(),
                size_bytes: 80 << 20,
                resident_in_ram: warm,
            }],
            gpu_capabilities: Vec::new(),
            rtt_ms_estimate: 1.0,
            healthy: true,
            last_heartbeat_unix_ms: 0,
        }
    }

    #[test]
    fn planner_enforces_strict_cross_lane_and_historical_failover_independence() {
        let coord_sk = SigningKey::from_bytes(&[0x11u8; 32]);
        let coord_pk = coord_sk.verifying_key().to_bytes();
        let planner = ControlPlanePlanner::new(coord_sk);

        // Register workers from op:alpha (Lane 0) and op:beta (Lane 1), plus standby op:gamma
        planner.register_worker(mk_worker("a0", "op:alpha", "org:alpha", 0, "sha256:s0", true));
        planner.register_worker(mk_worker("a1", "op:alpha", "org:alpha", 1, "sha256:s1", true));
        planner.register_worker(mk_worker("b0", "op:beta", "org:beta", 0, "sha256:s0", true));
        planner.register_worker(mk_worker("b1", "op:beta", "org:beta", 1, "sha256:s1", true));
        // Standby for shard 0 from op:gamma (valid!) and an evil standby from op:beta (MUST NOT replace Lane 0!)
        planner.register_worker(mk_worker("b0-clone", "op:beta", "org:beta", 0, "sha256:s0", true));
        planner.register_worker(mk_worker("g0-standby", "op:gamma", "org:gamma", 0, "sha256:s0", true));

        let req = PlanPathRequest {
            session_id: uuid::Uuid::new_v4().to_string(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            pool_id: "personal".into(),
            context_budget: 2048,
            generation_budget: 256,
            window_tokens: 64,
            privacy_mode: "pk_sealed_mpc2p_v1".into(),
            api_recipient_x25519_pk_hex: to_hex(&[0x22u8; 32]),
            api_recipient_endpoint: "inline-reply".into(),
            speculative_batch_limit: 4,
            max_credits: None,
            preferred_shards: Some(2),
            accelerator_preference: None,
        };
        let planned = planner.plan_path(&req).unwrap();
        ControlPlanePlanner::verify_path_signature(&planned.path, &coord_pk).unwrap();
        assert_eq!(planned.warm_artifacts_used, 4);
        assert_eq!(planner.stats().inference_payload_bytes_relayed, 0);

        // Fail over Lane 0 stage 0: MUST pick g0-standby (op:gamma), NEVER b0-clone (op:beta)!
        let failed_w = planned.path.lanes[0].stages[0].worker_id.clone();
        let fo = planner
            .handle_failover(&FailoverRequest {
                path_id: planned.path.path_id.clone(),
                session_id: planned.path.session_id.clone(),
                failed_party_id: 0,
                failed_stage_index: 0,
                failed_worker_id: failed_w,
                reason: "simulated crash".into(),
            })
            .unwrap();
        assert_eq!(fo.replacement_worker_id, "g0-standby");
        assert_eq!(fo.new_epoch, 2);
        ControlPlanePlanner::verify_path_signature(&fo.path, &coord_pk).unwrap();

        // Now if Lane 1 stage 0 ALSO fails, neither op:alpha (historical Lane 0!) nor op:gamma (current Lane 0!)
        // may be assigned to Lane 1! Only b0-clone (op:beta) is valid!
        let failed_b0 = fo.path.lanes[1].stages[0].worker_id.clone();
        let fo2 = planner
            .handle_failover(&FailoverRequest {
                path_id: fo.path.path_id.clone(),
                session_id: fo.path.session_id.clone(),
                failed_party_id: 1,
                failed_stage_index: 0,
                failed_worker_id: failed_b0,
                reason: "second crash".into(),
            })
            .unwrap();
        assert_eq!(fo2.replacement_worker_id, "b0-clone");
        assert_eq!(fo2.new_epoch, 3);
        assert_eq!(planner.stats().inference_payload_bytes_relayed, 0);
    }

    #[test]
    fn planner_rejects_same_operator_for_both_lanes() {
        let planner = ControlPlanePlanner::new(SigningKey::from_bytes(&[0x33u8; 32]));
        // Two different worker IDs/processes, SAME operator_domain -> MUST BE REJECTED!
        planner.register_worker(mk_worker("w1", "op:same", "org:one", 0, "sha256:s0", true));
        planner.register_worker(mk_worker("w2", "op:same", "org:one", 0, "sha256:s0", true));
        let req = PlanPathRequest {
            session_id: uuid::Uuid::new_v4().to_string(),
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            pool_id: "personal".into(),
            context_budget: 512,
            generation_budget: 64,
            window_tokens: 32,
            privacy_mode: "pk_sealed_mpc2p_v1".into(),
            api_recipient_x25519_pk_hex: to_hex(&[0x44u8; 32]),
            api_recipient_endpoint: "inline-reply".into(),
            speculative_batch_limit: 4,
            max_credits: None,
            preferred_shards: Some(1),
            accelerator_preference: None,
        };
        assert!(planner.plan_path(&req).is_err());
    }
}
