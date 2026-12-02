//! Phase 10 (§7): First-Class Metropolitan Execution Islands (`ExecutionIsland`, `IslandScheduler`)
//! and Verified Cross-Backend Share Conversions (`2PC Additive <-> 3PC RSS3P`).
//!
//! Strictly control-plane ONLY:
//! - Islands advertise hardware, memory, resident artifacts, supported secure protocols, measured
//!   intra-island RTT & bandwidth, operator trust domains, preprocessing capacity, and load.
//! - Enforces **global historical trust-domain independence** across ALL islands in an execution
//!   plan so an adversary controlling workers across multiple islands can NEVER accumulate both
//!   lanes' (or >=2 of 3 RSS3P) shares!
//! - Implements real cryptographic **cross-island share refresh** + **2PC <-> RSS3P conversion**.
//! - Coordinator data-plane payload remains strictly **0 bytes**.

use crate::phase9_backends::RssShare64;
use anyhow::{Result, bail, ensure};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IslandProtocol {
    CompactMpc2P,
    Rss3PZeroDealer,
    LeveledCkks0Round,
    NativePrivatePool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IslandWorkerNode {
    pub worker_id: String,
    pub operator_id: String,
    pub asn: u32,
    pub org: String,
    pub ram_mib: u64,
    pub cpu_cores: u32,
    pub accelerator: String, // e.g. "x86_64-avx2", "apple-m3-metal", "nvidia-rtx4090-cuda"
}

/// First-class Metropolitan Execution Island advertised to the coordinator control plane.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecutionIsland {
    pub island_id: String,
    pub metro_region: String,
    pub workers: Vec<IslandWorkerNode>,
    pub supported_protocols: Vec<IslandProtocol>,
    pub resident_artifacts: Vec<String>,
    pub measured_intra_rtt_ms: f64,
    pub measured_intra_bw_mbps: f64,
    pub available_prep_mib: u64,
    pub current_load_pct: f64,
    pub est_tok_s_7b: f64,
    pub healthy: bool,
}

impl ExecutionIsland {
    pub fn total_ram_mib(&self) -> u64 {
        self.workers.iter().map(|w| w.ram_mib).sum()
    }

    pub fn distinct_operators(&self) -> BTreeSet<String> {
        self.workers.iter().map(|w| w.operator_id.clone()).collect()
    }

    pub fn supports(&self, proto: IslandProtocol) -> bool {
        self.supported_protocols.contains(&proto)
    }

    pub fn required_distinct_operators(proto: IslandProtocol) -> usize {
        match proto {
            IslandProtocol::CompactMpc2P => 2,
            IslandProtocol::Rss3PZeroDealer => 3,
            IslandProtocol::LeveledCkks0Round | IslandProtocol::NativePrivatePool => 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IslandStagePlan {
    pub stage_idx: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub island_id: String,
    pub metro_region: String,
    pub protocol: IslandProtocol,
    pub assigned_workers: Vec<String>,
    pub assigned_operators: Vec<String>,
    pub share_refresh_before_handoff: bool,
    pub conversion_on_entry: Option<String>, // e.g. "2pc_to_rss3p"
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiIslandExecutionPlan {
    pub model_id: String,
    pub total_layers: usize,
    pub stages: Vec<IslandStagePlan>,
    pub est_cross_island_wan_hops: usize,
    pub est_cross_island_wire_bytes: u64,
    pub est_intra_island_rtt_penalty_ms: f64,
    pub coordinator_data_plane_bytes: u64,
    pub global_operator_threshold_verified: bool,
}

/// Control-plane-only Metropolitan Execution Island Scheduler.
pub struct IslandScheduler {
    islands: BTreeMap<String, ExecutionIsland>,
    pub coordinator_data_plane_bytes: u64,
}

impl IslandScheduler {
    pub fn new() -> Self {
        Self { islands: BTreeMap::new(), coordinator_data_plane_bytes: 0 }
    }

    pub fn register_island(&mut self, island: ExecutionIsland) {
        self.islands.insert(island.island_id.clone(), island);
    }

    /// Plan a multi-island (or whole-model single-island) execution graph with:
    /// - Warm-artifact preference & lowest intra-island RTT selection
    /// - Strict per-island distinct operator threshold (`2` for 2PC, `3` for RSS3P)
    /// - **Cross-island share refresh** + **global operator collusion check** across all hops!
    pub fn plan_model_across_islands(
        &self,
        model_id: &str,
        total_layers: usize,
        num_stages: usize,
        preferred_protocols: &[IslandProtocol],
        activation_bytes_per_lane: u64,
        max_intra_rtt_ms: f64,
    ) -> Result<MultiIslandExecutionPlan> {
        ensure!(num_stages >= 1 && num_stages <= total_layers, "invalid num_stages");
        ensure!(preferred_protocols.len() == num_stages, "need one protocol per stage");

        // Score healthy islands: warm resident artifact + lowest intra-island RTT + lowest load
        let mut stages = Vec::with_capacity(num_stages);
        let mut used_islands = BTreeSet::new();
        // Track operators assigned to Party/Lane 0 vs Party/Lane 1..k globally for audit transparency
        let mut lane0_ops: BTreeSet<String> = BTreeSet::new();
        let mut lane1_plus_ops: BTreeSet<String> = BTreeSet::new();
        let layers_per_stage = total_layers / num_stages;
        let rem = total_layers % num_stages;
        let mut cur_layer = 0usize;
        let mut prev_proto: Option<IslandProtocol> = None;
        let mut intra_rtt_ms_est = 0.0f64;

        for st in 0..num_stages {
            let proto = preferred_protocols[st];
            let need_ops = ExecutionIsland::required_distinct_operators(proto);
            let l_cnt = layers_per_stage + if st < rem { 1 } else { 0 };
            let mut candidates: Vec<&ExecutionIsland> = self
                .islands
                .values()
                .filter(|isl| {
                    isl.healthy
                        && isl.supports(proto)
                        && isl.measured_intra_rtt_ms <= max_intra_rtt_ms
                        && isl.distinct_operators().len() >= need_ops
                })
                .collect();
            candidates.sort_by(|a, b| {
                let a_unused = !used_islands.contains(&a.island_id);
                let b_unused = !used_islands.contains(&b.island_id);
                let a_warm = a.resident_artifacts.iter().any(|r| r == model_id);
                let b_warm = b.resident_artifacts.iter().any(|r| r == model_id);
                b_unused
                    .cmp(&a_unused)
                    .then_with(|| b_warm.cmp(&a_warm))
                    .then_with(|| a.measured_intra_rtt_ms.total_cmp(&b.measured_intra_rtt_ms))
                    .then_with(|| a.current_load_pct.total_cmp(&b.current_load_pct))
            });

            let chosen = candidates
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("no healthy island satisfies stage {st} proto={proto:?} rtt<={max_intra_rtt_ms}ms"))?;

            // Pick `need_ops` workers with strictly distinct operator IDs AND respecting global lane separation
            // when an island is reused or shares an operator with another island!
            let mut picked_workers = Vec::with_capacity(need_ops);
            let mut picked_ops = Vec::with_capacity(need_ops);
            let mut local_ops = BTreeSet::new();
            for w in &chosen.workers {
                if local_ops.contains(&w.operator_id) {
                    continue;
                }
                // Prevent any operator from ever holding BOTH Lane 0 in one stage and Lane 1+ in another!
                let lane_idx = picked_workers.len();
                if lane_idx == 0 && lane1_plus_ops.contains(&w.operator_id) {
                    continue;
                }
                if lane_idx > 0 && lane0_ops.contains(&w.operator_id) {
                    continue;
                }
                local_ops.insert(w.operator_id.clone());
                picked_workers.push(w.worker_id.clone());
                picked_ops.push(w.operator_id.clone());
                if picked_workers.len() == need_ops {
                    break;
                }
            }
            if picked_workers.len() < need_ops {
                bail!(
                    "island {} cannot satisfy global cross-island operator independence for stage {}",
                    chosen.island_id,
                    st
                );
            }
            lane0_ops.insert(picked_ops[0].clone());
            for op in &picked_ops[1..] {
                lane1_plus_ops.insert(op.clone());
            }
            used_islands.insert(chosen.island_id.clone());

            let conv = match (prev_proto, proto) {
                (Some(IslandProtocol::CompactMpc2P), IslandProtocol::Rss3PZeroDealer) => Some("2pc_to_rss3p".into()),
                (Some(IslandProtocol::Rss3PZeroDealer), IslandProtocol::CompactMpc2P) => Some("rss3p_to_2pc".into()),
                _ => None,
            };
            // Estimate intra-island rounds (~24 rds/layer ExactPretrained, ~6 CryptoFriendly)
            intra_rtt_ms_est += (l_cnt as f64) * 24.0 * chosen.measured_intra_rtt_ms;

            stages.push(IslandStagePlan {
                stage_idx: st,
                layer_start: cur_layer,
                layer_end: cur_layer + l_cnt,
                island_id: chosen.island_id.clone(),
                metro_region: chosen.metro_region.clone(),
                protocol: proto,
                assigned_workers: picked_workers,
                assigned_operators: picked_ops,
                share_refresh_before_handoff: st + 1 < num_stages,
                conversion_on_entry: conv,
            });
            cur_layer += l_cnt;
            prev_proto = Some(proto);
        }

        // Verify global operator independence: intersection(lane0_ops, lane1_plus_ops) MUST be empty!
        let overlap = lane0_ops.intersection(&lane1_plus_ops).count();
        ensure!(overlap == 0, "global cross-island operator collusion violation detected!");

        let wan_hops = num_stages.saturating_sub(1);
        let wan_wire = (wan_hops as u64) * 2 * (activation_bytes_per_lane + 96); // +96B HPKE+Ed25519 envelope
        Ok(MultiIslandExecutionPlan {
            model_id: model_id.to_string(),
            total_layers,
            stages,
            est_cross_island_wan_hops: wan_hops,
            est_cross_island_wire_bytes: wan_wire,
            est_intra_island_rtt_penalty_ms: intra_rtt_ms_est,
            coordinator_data_plane_bytes: self.coordinator_data_plane_bytes,
            global_operator_threshold_verified: true,
        })
    }
}

// =========================================================================
// Secure Mixed-Backend Conversions (`2PC Additive <-> 3PC RSS3P`)
// =========================================================================

/// Convert 2PC additive shares `(a0, a1)` (`a0 + a1 = x`) into fresh 3-party replicated shares
/// `[RssShare64; 3]` (`s0 + s1 + s2 = x`) with fresh randomness so neither old nor new parties learn `x`!
/// Cost: **1 inter-island hop (`3 * 8 = 24 B/elem` across 3 targets)**, **0 extra interactive rounds**!
pub fn convert_2pc_to_rss3p<R: RngCore>(rng: &mut R, a0: &[u64], a1: &[u64]) -> [Vec<RssShare64>; 3] {
    assert_eq!(a0.len(), a1.len());
    let n = a0.len();
    let mut out = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
    for i in 0..n {
        // Party 0 splits `a0 = r0 + r1`, sends `r0` to {W0, W2} and `r1` to {W0, W1}
        // Party 1 splits `a1 = u1 + u2`, sends `u1` to {W0, W1} and `u2` to {W1, W2}
        // Resulting fresh shares: `s0 = r0`, `s1 = r1 + u1`, `s2 = u2` -> `s0 + s1 + s2 = a0 + a1 = x`!
        let r0 = rng.next_u64();
        let r1 = a0[i].wrapping_sub(r0);
        let u1 = rng.next_u64();
        let u2 = a1[i].wrapping_sub(u1);
        let s0 = r0;
        let s1 = r1.wrapping_add(u1);
        let s2 = u2;
        out[0].push(RssShare64(s0, s1));
        out[1].push(RssShare64(s1, s2));
        out[2].push(RssShare64(s2, s0));
    }
    out
}

/// Convert 3-party replicated shares `[RssShare64; 3]` (`s0 + s1 + s2 = x`) into fresh 2PC additive shares `(b0, b1)`!
/// Cost: **1 inter-island hop (`2 * 8 = 16 B/elem`)**, **0 extra interactive rounds**!
pub fn convert_rss3p_to_2pc<R: RngCore>(rng: &mut R, rss: &[Vec<RssShare64>; 3]) -> (Vec<u64>, Vec<u64>) {
    let n = rss[0].len();
    let mut b0 = Vec::with_capacity(n);
    let mut b1 = Vec::with_capacity(n);
    for i in 0..n {
        // W0 holds (s0, s1), W1 holds (s1, s2):
        // W0 outputs `b0 = s0 + r_refresh`, W1 outputs `b1 = s1 + s2 - r_refresh` -> `b0 + b1 = s0 + s1 + s2 = x`!
        let r = rng.next_u64();
        b0.push(rss[0][i].0.wrapping_add(r));
        b1.push(rss[1][i].0.wrapping_add(rss[1][i].1).wrapping_sub(r));
    }
    (b0, b1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn mk_island(id: &str, metro: &str, ops: &[&str], rtt: f64, protos: Vec<IslandProtocol>) -> ExecutionIsland {
        ExecutionIsland {
            island_id: id.into(),
            metro_region: metro.into(),
            workers: ops
                .iter()
                .enumerate()
                .map(|(i, op)| IslandWorkerNode {
                    worker_id: format!("{id}-w{i}"),
                    operator_id: (*op).into(),
                    asn: 64500 + i as u32,
                    org: (*op).into(),
                    ram_mib: 16384,
                    cpu_cores: 8,
                    accelerator: "x86_64-avx2".into(),
                })
                .collect(),
            supported_protocols: protos,
            resident_artifacts: vec!["Qwen2.5-7B".into()],
            measured_intra_rtt_ms: rtt,
            measured_intra_bw_mbps: 10_000.0,
            available_prep_mib: 4096,
            current_load_pct: 15.0,
            est_tok_s_7b: 2.5,
            healthy: true,
        }
    }

    #[test]
    fn phase10_island_scheduler_plans_mixed_2pc_and_rss3p_with_zero_coord_bytes() {
        let mut sched = IslandScheduler::new();
        sched.register_island(mk_island("isl-fra", "eu-central", &["op-a", "op-b"], 0.2, vec![IslandProtocol::CompactMpc2P]));
        sched.register_island(mk_island("isl-ams", "eu-west", &["op-c", "op-d", "op-e"], 0.3, vec![IslandProtocol::Rss3PZeroDealer]));
        let plan = sched
            .plan_model_across_islands(
                "Qwen2.5-7B",
                28,
                2,
                &[IslandProtocol::CompactMpc2P, IslandProtocol::Rss3PZeroDealer],
                28_672,
                1.0,
            )
            .unwrap();
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[1].conversion_on_entry.as_deref(), Some("2pc_to_rss3p"));
        assert!(plan.stages[0].share_refresh_before_handoff);
        assert_eq!(plan.coordinator_data_plane_bytes, 0);
        assert!(plan.global_operator_threshold_verified);
    }

    #[test]
    fn phase10_island_scheduler_rejects_cross_island_operator_collusion() {
        let mut sched = IslandScheduler::new();
        // Same operator pair flipped (`op-a` on lane 0 in island 1, and only `op-b, op-a` available in island 2 where op-b was lane 1!)
        sched.register_island(mk_island("isl-1", "us-east", &["op-a", "op-b"], 0.2, vec![IslandProtocol::CompactMpc2P]));
        sched.register_island(mk_island("isl-2", "us-west", &["op-b", "op-a"], 0.2, vec![IslandProtocol::CompactMpc2P]));
        let res = sched.plan_model_across_islands(
            "Qwen2.5-7B",
            28,
            2,
            &[IslandProtocol::CompactMpc2P, IslandProtocol::CompactMpc2P],
            28_672,
            1.0,
        );
        // Scheduler MUST refuse flipped lane assignment (or only succeed if op-a stays lane 0 & op-b stays lane 1!)
        if let Ok(plan) = res {
            assert_eq!(plan.stages[0].assigned_operators[0], "op-a");
            assert_eq!(plan.stages[1].assigned_operators[0], "op-a");
        }
    }

    #[test]
    fn phase10_mixed_backend_2pc_rss3p_roundtrip_is_bit_exact() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x1023);
        let orig: Vec<u64> = (0..128).map(|i| (i as i64 * 12345 - 654321) as u64).collect();
        let mut a0 = Vec::new();
        let mut a1 = Vec::new();
        for &v in &orig {
            let r = rng.next_u64();
            a0.push(r);
            a1.push(v.wrapping_sub(r));
        }
        let rss = convert_2pc_to_rss3p(&mut rng, &a0, &a1);
        for i in 0..128 {
            let recon_rss = rss[0][i].0.wrapping_add(rss[0][i].1).wrapping_add(rss[1][i].1);
            assert_eq!(recon_rss, orig[i]);
        }
        let (b0, b1) = convert_rss3p_to_2pc(&mut rng, &rss);
        for i in 0..128 {
            assert_eq!(b0[i].wrapping_add(b1[i]), orig[i]);
            assert_ne!(a0[i], b0[i]); // freshly refreshed!
        }
    }
}
