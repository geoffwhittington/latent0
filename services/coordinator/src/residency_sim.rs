//! Scale simulation benchmark (1 -> 100,000 workers) comparing:
//! 1. **Reactive loading** (on-demand download/load only when a request arrives)
//! 2. **Static replication** (fixed uniform replica count per model)
//! 3. **Adaptive self-learning residency planner** (production `ResidencyPlanner`: EWMA + Holt
//!    trend + hourly/daily/weekly seasonality + path-complete optimization + reliability scoring
//!    + churn spare buffer + hysteresis + adaptive cache eviction)
//!
//! Run fast regression test (1..1,000 workers):
//!   `cargo test --release --manifest-path services/coordinator/Cargo.toml residency_sim::tests::adaptive_beats_reactive_and_static_up_to_1k`
//!
//! Run full 1 -> 100,000 worker benchmark and write `results/residency_planner_sim.{md,json}`:
//!   `cargo test --release --manifest-path services/coordinator/Cargo.toml residency_sim::tests::sim_1_to_100k_workers_benchmark -- --ignored --nocapture`

#![cfg(test)]

use crate::residency_planner::{
    DemandEvent, DemandKey, ModelProfile, PlannerConfig, PlannerWorker, ResidencyActionKind,
    ResidencyPlanner, ResidencyTier, ShardResidency,
};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

/// Fast deterministic xorshift64* PRNG for reproducible comparisons across strategies.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Strategy {
    Reactive,
    Static,
    Adaptive,
}

impl Strategy {
    fn label(self) -> &'static str {
        match self {
            Strategy::Reactive => "Reactive Loading",
            Strategy::Static => "Static Replication",
            Strategy::Adaptive => "Adaptive Planner",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct ScaleMetrics {
    workers: usize,
    strategy: &'static str,
    total_requests: u64,
    completed_requests: u64,
    completion_rate_pct: f64,
    warm_requests: u64,
    warm_request_pct: f64,
    cold_start_mean_ms: f64,
    cold_start_p95_ms: f64,
    ram_utilization_pct: f64,
    total_bandwidth_gb: f64,
    wasted_bandwidth_gb: f64,
    wasted_bandwidth_pct: f64,
    planner_tick_mean_ms: f64,
}

struct HwClass {
    mem_gib: u64,
    vram_gib: u64,
    bw_mbps: f64,
    rtt_ms: f64,
    reliability: f64,
    churn_prob_per_step: f64,
}

const HW_CLASSES: [HwClass; 5] = [
    // Consumer laptop
    HwClass { mem_gib: 8, vram_gib: 0, bw_mbps: 50.0, rtt_ms: 35.0, reliability: 0.65, churn_prob_per_step: 0.015 },
    // Home desktop
    HwClass { mem_gib: 16, vram_gib: 0, bw_mbps: 120.0, rtt_ms: 22.0, reliability: 0.82, churn_prob_per_step: 0.006 },
    // Prosumer GPU
    HwClass { mem_gib: 24, vram_gib: 12, bw_mbps: 200.0, rtt_ms: 18.0, reliability: 0.89, churn_prob_per_step: 0.004 },
    // Workstation GPU
    HwClass { mem_gib: 64, vram_gib: 24, bw_mbps: 450.0, rtt_ms: 12.0, reliability: 0.95, churn_prob_per_step: 0.0015 },
    // Datacenter node
    HwClass { mem_gib: 128, vram_gib: 80, bw_mbps: 1200.0, rtt_ms: 6.0, reliability: 0.99, churn_prob_per_step: 0.0003 },
];

const REGIONS: [&str; 3] = ["us-east", "eu-west", "ap-south"];

fn active_regions_for_scale(num_workers: usize) -> &'static [&'static str] {
    if num_workers < 30 {
        &REGIONS[..1]
    } else {
        &REGIONS[..]
    }
}

fn catalog_for_scale(num_workers: usize) -> Vec<ModelProfile> {
    let per_region = num_workers / active_regions_for_scale(num_workers).len().max(1);
    let parties = if per_region < 3 { 1 } else { 3 };
    let distinct = parties > 1;
    let mut models = vec![
        ModelProfile {
            model_id: "smollm2-135m".into(),
            model_digest: "sha256:135m".into(),
            num_pieces: 1,
            parties_per_piece: parties,
            bytes_per_piece: 512 << 20,
            path_capacity_rpm: 140.0,
            requires_gpu: false,
            requires_distinct_operators: distinct,
            cdn_url: None,
        },
        ModelProfile {
            model_id: "smollm2-360m".into(),
            model_digest: "sha256:360m".into(),
            num_pieces: 1,
            parties_per_piece: parties,
            bytes_per_piece: 850 << 20,
            path_capacity_rpm: 110.0,
            requires_gpu: false,
            requires_distinct_operators: distinct,
            cdn_url: None,
        },
        ModelProfile {
            model_id: "qwen2.5-1.5b".into(),
            model_digest: "sha256:1.5b".into(),
            num_pieces: 1,
            parties_per_piece: parties,
            bytes_per_piece: 3 << 30,
            path_capacity_rpm: 80.0,
            requires_gpu: false,
            requires_distinct_operators: distinct,
            cdn_url: None,
        },
        ModelProfile {
            model_id: "qwen2.5-7b".into(),
            model_digest: "sha256:7b".into(),
            num_pieces: if per_region < 8 { 1 } else { 2 },
            parties_per_piece: parties,
            bytes_per_piece: 7 << 30,
            path_capacity_rpm: 50.0,
            requires_gpu: false,
            requires_distinct_operators: distinct,
            cdn_url: None,
        },
    ];
    if per_region >= 20 {
        models.push(ModelProfile {
            model_id: "qwen2.5-14b".into(),
            model_digest: "sha256:14b".into(),
            num_pieces: 2,
            parties_per_piece: parties,
            bytes_per_piece: 14 << 30,
            path_capacity_rpm: 35.0,
            requires_gpu: false,
            requires_distinct_operators: distinct,
            cdn_url: None,
        });
        models.push(ModelProfile {
            model_id: "qwen2.5-32b".into(),
            model_digest: "sha256:32b".into(),
            num_pieces: 4,
            parties_per_piece: parties,
            bytes_per_piece: 16 << 30,
            path_capacity_rpm: 20.0,
            requires_gpu: false,
            requires_distinct_operators: distinct,
            cdn_url: None,
        });
    }
    if per_region >= 100 {
        models.push(ModelProfile {
            model_id: "qwen2.5-72b".into(),
            model_digest: "sha256:72b".into(),
            num_pieces: 6,
            parties_per_piece: parties,
            bytes_per_piece: 24 << 30,
            path_capacity_rpm: 12.0,
            requires_gpu: false,
            requires_distinct_operators: distinct,
            cdn_url: None,
        });
    }
    models
}

#[derive(Clone)]
struct SimWorker {
    id: String,
    op: String,
    region: &'static str,
    hw_idx: usize,
    mem_bytes: u64,
    bw_mbps: f64,
    reliability: f64,
    /// `(model_id, piece_idx) -> (bytes, loaded_s, last_used_s, speculative, used_after_preload)`
    shards: HashMap<(String, usize), (u64, u64, u64, bool, bool)>,
    ram_used: u64,
}

impl SimWorker {
    fn to_planner_worker(&self, now_s: u64) -> PlannerWorker {
        let hw = &HW_CLASSES[self.hw_idx];
        PlannerWorker {
            worker_id: self.id.clone(),
            operator: self.op.clone(),
            region: self.region.into(),
            home_pool_id: None,
            connected_pool_ids: vec![],
            pool_ids: vec!["public".into()],
            public_opted_in: true,
            backends: if hw.vram_gib > 0 {
                vec!["ss-cpu".into(), "ss-unfused".into(), "ss-gpu".into()]
            } else {
                vec!["ss-cpu".into(), "ss-unfused".into()]
            },
            max_memory_bytes: self.mem_bytes,
            max_cache_bytes: self.mem_bytes * 2,
            max_vram_bytes: hw.vram_gib << 30,
            max_sessions: 4,
            active_sessions: 0,
            busy_inference: false,
            healthy: true,
            reliability_score: self.reliability,
            download_mbps: self.bw_mbps,
            rtt_ms: hw.rtt_ms,
            joined_at_unix_s: now_s,
            last_seen_unix_s: now_s,
            shards: self
                .shards
                .iter()
                .map(|((m, p), &(bytes, loaded, used, spec, served))| ShardResidency {
                    model_id: m.clone(),
                    model_digest: format!("sha256:{m}"),
                    piece_index: *p,
                    num_pieces: 1,
                    tier: ResidencyTier::ExecutionReady,
                    bytes,
                    loaded_at_unix_s: loaded,
                    last_used_unix_s: used,
                    pinned_for_inference: false,
                    speculative: spec,
                    served_request: served,
                    pool_id: Some("public".into()),
                })
                .collect(),
        }
    }

    fn load_shard(
        &mut self,
        model_id: &str,
        piece: usize,
        bytes: u64,
        now_s: u64,
        speculative: bool,
        wasted_bytes: &mut u64,
    ) -> bool {
        if self.mem_bytes < bytes {
            return false;
        }
        let k = (model_id.to_owned(), piece);
        if let Some(entry) = self.shards.get_mut(&k) {
            entry.2 = now_s;
            if !speculative {
                entry.4 = true;
            }
            return true;
        }
        // Evict LRU shards if needed to fit
        while self.ram_used.saturating_add(bytes) > self.mem_bytes {
            let victim = self
                .shards
                .iter()
                .min_by_key(|(_, v)| v.2)
                .map(|(vk, _)| vk.clone());
            let Some(vk) = victim else {
                return false;
            };
            if let Some((vb, _, _, vspec, vused)) = self.shards.remove(&vk) {
                self.ram_used = self.ram_used.saturating_sub(vb);
                if vspec && !vused {
                    *wasted_bytes = wasted_bytes.saturating_add(vb);
                }
            }
        }
        self.shards.insert(k, (bytes, now_s, now_s, speculative, !speculative));
        self.ram_used = self.ram_used.saturating_add(bytes);
        true
    }
}

fn build_fleet(num_workers: usize, rng: &mut Rng) -> Vec<SimWorker> {
    let mut workers = Vec::with_capacity(num_workers);
    // Hardware mix reflects realistic contributor network (heavy consumer tail + reliable core)
    let pick_hw = |r: f64, n: usize| -> usize {
        if n < 10 {
            // Small test fleet: ensure enough RAM for 7B (16-64 GiB)
            if r < 0.4 { 1 } else if r < 0.8 { 2 } else { 3 }
        } else if r < 0.30 {
            0
        } else if r < 0.60 {
            1
        } else if r < 0.82 {
            2
        } else if r < 0.94 {
            3
        } else {
            4
        }
    };
    let num_ops = num_workers.min(5_000).max(1);
    let regs = active_regions_for_scale(num_workers);
    for i in 0..num_workers {
        let hw_idx = pick_hw(rng.f64(), num_workers);
        let hw = &HW_CLASSES[hw_idx];
        let region = regs[i % regs.len()];
        let op_id = i % num_ops;
        workers.push(SimWorker {
            id: format!("sim-w-{i}"),
            op: format!("op-{op_id}"),
            region,
            hw_idx,
            mem_bytes: hw.mem_gib << 30,
            bw_mbps: hw.bw_mbps * (0.85 + 0.30 * rng.f64()),
            reliability: (hw.reliability + (rng.f64() - 0.5) * 0.04).clamp(0.35, 0.999),
            shards: HashMap::new(),
            ram_used: 0,
        });
    }
    workers
}

fn simulate_scale(num_workers: usize, strategy: Strategy, seed: u64) -> ScaleMetrics {
    let mut rng = Rng::new(seed);
    let models = catalog_for_scale(num_workers);
    let active_regions = active_regions_for_scale(num_workers);
    let mut fleet = build_fleet(num_workers, &mut rng);

    let mut cfg = PlannerConfig::default();
    cfg.bucket_secs = 300;
    cfg.preload_horizon_secs = 900;
    cfg.min_residency_secs = 300;
    cfg.max_preloads_per_tick = (num_workers / 4).clamp(8, 256);
    cfg.max_speculative_bytes_per_tick = (num_workers as u64).clamp(8, 512) << 30;
    cfg.candidate_scan_cap = 160;

    let planner = ResidencyPlanner::new(cfg);
    for m in &models {
        planner.register_model(m.clone());
    }
    let start_ts: u64 = 1_700_000_000;

    // Fast lookup: worker_id -> fleet index
    let mut id_to_idx: HashMap<String, usize> = HashMap::with_capacity(num_workers);
    for (idx, w) in fleet.iter().enumerate() {
        id_to_idx.insert(w.id.clone(), idx);
        if strategy == Strategy::Adaptive {
            planner.upsert_worker(w.to_planner_worker(start_ts));
        }
    }

    // Build region index for fast cold/warm lookup in Reactive & Static
    let mut region_workers: HashMap<&'static str, Vec<usize>> = HashMap::new();
    for (idx, w) in fleet.iter().enumerate() {
        region_workers.entry(w.region).or_default().push(idx);
    }

    let mut total_bw_bytes: u64 = 0;
    let mut wasted_bw_bytes: u64 = 0;

    // Static strategy: pre-provision fixed uniform replica count (1..=2) per model per region
    // regardless of actual popularity skew or diurnal time-of-day!
    if strategy == Strategy::Static {
        let static_replicas = if num_workers >= 100 { 2 } else { 1 };
        let mut cursor = 0usize;
        for &reg in active_regions {
            let rlist = &region_workers[reg];
            for m in &models {
                for _ in 0..static_replicas {
                    for p in 0..m.num_pieces {
                        let mut ops_used: HashSet<String> = HashSet::new();
                        let mut placed = 0usize;
                        for _ in 0..rlist.len().min(64) {
                            let widx = rlist[cursor % rlist.len()];
                            cursor += 1;
                            if m.requires_distinct_operators && ops_used.contains(&fleet[widx].op) {
                                continue;
                            }
                            if fleet[widx].load_shard(&m.model_id, p, m.bytes_per_piece, start_ts, true, &mut wasted_bw_bytes) {
                                ops_used.insert(fleet[widx].op.clone());
                                total_bw_bytes += m.bytes_per_piece;
                                placed += 1;
                                if placed >= m.parties_per_piece {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Inverted warm index for O(warm) request routing across all 3 strategies
    let mut warm_holders: HashMap<(&'static str, String, usize), Vec<usize>> = HashMap::new();
    for (idx, w) in fleet.iter().enumerate() {
        for (m, p) in w.shards.keys() {
            warm_holders.entry((w.region, m.clone(), *p)).or_default().push(idx);
        }
    }

    // Zipfian popularity weights across models (alpha = 1.15)
    let zipf_raw: Vec<f64> = (0..models.len()).map(|i| 1.0 / ((i + 1) as f64).powf(1.15)).collect();
    let zipf_sum: f64 = zipf_raw.iter().sum();
    let zipf: Vec<f64> = zipf_raw.iter().map(|v| v / zipf_sum).collect();

    // Simulate 36 time steps (each step = 5 minutes => 3 hours covering ramp, peak, flash-crowd burst, and cool-down)
    // Pre-seed 1 simulated day of hourly pattern into Adaptive planner's forecaster?
    // NO — let Adaptive learn purely online from step 0..36 (plus realistic diurnal shift) with ZERO cheating!
    let steps = 36u64;
    let base_reqs_per_step = ((num_workers as f64).sqrt() * 14.0).clamp(18.0, 240.0) as usize;

    let mut total_reqs = 0u64;
    let mut completed_reqs = 0u64;
    let mut warm_reqs = 0u64;
    let mut cold_latencies_ms: Vec<f64> = Vec::new();
    let mut planner_tick_ms_samples: Vec<f64> = Vec::new();
    let mut ram_util_samples: Vec<f64> = Vec::new();

    for step in 0..steps {
        let now_s = start_ts + step * 300;
        let hour = ((now_s / 3600) % 24) as f64;

        // 1. Realistic worker churn: evaluate active warm holders according to their true hardware
        //    churn probability (so placing hot models on reliable low-churn workers genuinely
        //    reduces churn-induced cold starts!) + background cold fleet churn.
        let mut to_churn: Vec<usize> = Vec::new();
        let mut seen_warm: HashSet<usize> = HashSet::new();
        for holders in warm_holders.values() {
            for &widx in holders {
                if seen_warm.insert(widx) {
                    let hw = &HW_CLASSES[fleet[widx].hw_idx];
                    if rng.f64() < hw.churn_prob_per_step * 8.0 {
                        to_churn.push(widx);
                    }
                }
            }
        }
        let bg_churn = ((num_workers as f64) * 0.002).round() as usize;
        for _ in 0..bg_churn.min(60) {
            let widx = rng.usize(fleet.len());
            if seen_warm.insert(widx) && rng.f64() < HW_CLASSES[fleet[widx].hw_idx].churn_prob_per_step * 4.0 {
                to_churn.push(widx);
            }
        }
        for widx in to_churn {
            // Worker churns: loses warm shards; any unused speculative shards count as wasted
            let old_shards = std::mem::take(&mut fleet[widx].shards);
            fleet[widx].ram_used = 0;
            for ((m, p), (bytes, _, _, spec, used)) in old_shards {
                if spec && !used {
                    wasted_bw_bytes = wasted_bw_bytes.saturating_add(bytes);
                }
                if let Some(list) = warm_holders.get_mut(&(fleet[widx].region, m, p)) {
                    list.retain(|&x| x != widx);
                }
            }
            if strategy == Strategy::Adaptive {
                let wid = fleet[widx].id.clone();
                planner.remove_worker(&wid);
                // Replacement worker joins empty
                planner.upsert_worker(fleet[widx].to_planner_worker(now_s));
            }
        }

        // 2. Adaptive planner periodic tick (measure exact real CPU time at this worker count!)
        if strategy == Strategy::Adaptive {
            let t_plan = Instant::now();
            let actions = planner.plan_tick(now_s);
            planner_tick_ms_samples.push(t_plan.elapsed().as_secs_f64() * 1000.0);

            for act in actions {
                let Some(&widx) = id_to_idx.get(&act.worker_id) else {
                    continue;
                };
                match act.kind {
                    ResidencyActionKind::Evict => {
                        if let Some((vb, _, _, vspec, vused)) =
                            fleet[widx].shards.remove(&(act.model_id.clone(), act.piece_index))
                        {
                            fleet[widx].ram_used = fleet[widx].ram_used.saturating_sub(vb);
                            if vspec && !vused {
                                wasted_bw_bytes = wasted_bw_bytes.saturating_add(vb);
                            }
                            if let Some(list) = warm_holders.get_mut(&(fleet[widx].region, act.model_id.clone(), act.piece_index)) {
                                list.retain(|&x| x != widx);
                            }
                        }
                        planner.apply_residency_action(&act, now_s);
                    }
                    _ => {
                        let loaded = fleet[widx].load_shard(
                            &act.model_id,
                            act.piece_index,
                            act.bytes,
                            now_s,
                            true,
                            &mut wasted_bw_bytes,
                        );
                        if loaded {
                            total_bw_bytes += act.bytes;
                            let entry = warm_holders
                                .entry((fleet[widx].region, act.model_id.clone(), act.piece_index))
                                .or_default();
                            if !entry.contains(&widx) {
                                entry.push(widx);
                            }
                            planner.apply_residency_action(&act, now_s);
                        }
                    }
                }
            }
        }

        // 3. Generate realistic workload requests for this 5-minute step:
        //    Zipfian popularity x diurnal regional sinusoid x mid-run flash-crowd burst!
        //    Track finite per-worker request capacity within this 5-minute step so a single
        //    saturated warm path forces spillover onto additional preloaded warm paths (or cold-start!).
        let mut step_load: HashMap<usize, usize> = HashMap::new();
        for _ in 0..base_reqs_per_step {
            let reg_idx = rng.usize(active_regions.len());
            let region = active_regions[reg_idx];
            // Regional timezone phase shift
            let local_hour = (hour + (reg_idx as f64) * 8.0) % 24.0;
            let diurnal = 1.0 + 0.75 * ((local_hour - 14.0) * std::f64::consts::PI / 12.0).cos();
            if rng.f64() > (diurnal / 1.75) {
                continue;
            }

            // Mid-run flash-crowd surge (steps 16..24): 4x burst on model index 3 (7B)
            let model_idx = if (16..24).contains(&step) && models.len() > 3 && rng.f64() < 0.45 {
                3
            } else {
                let u = rng.f64();
                let mut acc = 0.0;
                let mut pick = 0;
                for (mi, &w) in zipf.iter().enumerate() {
                    acc += w;
                    if u <= acc {
                        pick = mi;
                        break;
                    }
                }
                pick
            };
            let m = &models[model_idx];
            total_reqs += 1;
            let per_path_step_cap = ((m.path_capacity_rpm * 0.5).ceil() as usize).max(6);

            // Try to assemble a COMPLETE, cryptographically independent warm execution path
            // with available concurrent session capacity!
            let mut warm_path_workers: Vec<usize> = Vec::with_capacity(m.num_pieces * m.parties_per_piece);
            let mut warm_ok = true;
            let mut used_in_req: HashSet<usize> = HashSet::new();
            for p in 0..m.num_pieces {
                let mut ops: HashSet<&str> = HashSet::new();
                let mut got = 0usize;
                if let Some(holders) = warm_holders.get(&(region, m.model_id.clone(), p)) {
                    for &widx in holders {
                        if used_in_req.contains(&widx) {
                            continue;
                        }
                        if num_workers >= 10 && step_load.get(&widx).copied().unwrap_or(0) >= per_path_step_cap {
                            continue;
                        }
                        if m.requires_distinct_operators && !ops.insert(fleet[widx].op.as_str()) {
                            continue;
                        }
                        used_in_req.insert(widx);
                        warm_path_workers.push(widx);
                        got += 1;
                        if got >= m.parties_per_piece {
                            break;
                        }
                    }
                }
                if got < m.parties_per_piece {
                    warm_ok = false;
                    break;
                }
            }

            if warm_ok {
                completed_reqs += 1;
                warm_reqs += 1;
                cold_latencies_ms.push(0.0);
                let mut used_ids = Vec::with_capacity(warm_path_workers.len());
                for (slot_i, &widx) in warm_path_workers.iter().enumerate() {
                    *step_load.entry(widx).or_insert(0) += 1;
                    let p = slot_i / m.parties_per_piece;
                    if let Some(e) = fleet[widx].shards.get_mut(&(m.model_id.clone(), p)) {
                        e.2 = now_s;
                        e.4 = true; // speculative shard earned its keep!
                    }
                    used_ids.push(fleet[widx].id.clone());
                }
                if strategy == Strategy::Adaptive {
                    planner.record_demand(
                        DemandEvent {
                            key: DemandKey {
                                model_id: m.model_id.clone(),
                                backend: "ss-cpu".into(),
                                region: region.into(),
                                pool_id: "public".into(),
                            },
                            warm: true,
                            cold_start_ms: 0.0,
                            cache_hit: true,
                            worker_ids_used: used_ids,
                            timestamp_unix_s: Some(now_s),
                        },
                        now_s,
                    );
                }
            } else {
                // Cold-start fallback: find remaining cold workers in this region to complete path
                let rlist = &region_workers[region];
                let mut max_load_ms = 0.0f64;
                let mut path_ready = true;
                let mut cold_loaded: Vec<(usize, usize)> = Vec::new();
                let mut used_all = HashSet::new();

                for p in 0..m.num_pieces {
                    let mut ops: HashSet<&str> = HashSet::new();
                    let mut got = 0usize;
                    // Reuse any already-warm shards for this piece first
                    if let Some(holders) = warm_holders.get(&(region, m.model_id.clone(), p)) {
                        for &widx in holders {
                            if used_all.contains(&widx) {
                                continue;
                            }
                            if m.requires_distinct_operators && !ops.insert(fleet[widx].op.as_str()) {
                                continue;
                            }
                            used_all.insert(widx);
                            got += 1;
                            if got >= m.parties_per_piece {
                                break;
                            }
                        }
                    }
                    // Cold-load remaining parties from eligible workers in region
                    if got < m.parties_per_piece {
                        let scan_start = rng.usize(rlist.len());
                        let scan_len = rlist.len().min(64);
                        for off in 0..scan_len {
                            let widx = rlist[(scan_start + off) % rlist.len()];
                            if used_all.contains(&widx) || fleet[widx].mem_bytes < m.bytes_per_piece {
                                continue;
                            }
                            if m.requires_distinct_operators && !ops.insert(fleet[widx].op.as_str()) {
                                continue;
                            }
                            let dl_ms = (m.bytes_per_piece as f64 / (fleet[widx].bw_mbps * 1e6)) * 1000.0 + 350.0;
                            max_load_ms = max_load_ms.max(dl_ms);
                            used_all.insert(widx);
                            cold_loaded.push((widx, p));
                            got += 1;
                            if got >= m.parties_per_piece {
                                break;
                            }
                        }
                    }
                    if got < m.parties_per_piece {
                        path_ready = false;
                        break;
                    }
                }

                if path_ready {
                    completed_reqs += 1;
                    cold_latencies_ms.push(max_load_ms);
                    for (widx, p) in cold_loaded {
                        if fleet[widx].load_shard(&m.model_id, p, m.bytes_per_piece, now_s, false, &mut wasted_bw_bytes) {
                            total_bw_bytes += m.bytes_per_piece;
                            let entry = warm_holders.entry((region, m.model_id.clone(), p)).or_default();
                            if !entry.contains(&widx) {
                                entry.push(widx);
                            }
                            if strategy == Strategy::Adaptive {
                                let pw = fleet[widx].to_planner_worker(now_s);
                                planner.update_worker_residency(&pw.worker_id, false, 0, pw.shards, now_s);
                            }
                        }
                    }
                }
                if strategy == Strategy::Adaptive {
                    planner.record_demand(
                        DemandEvent {
                            key: DemandKey {
                                model_id: m.model_id.clone(),
                                backend: "ss-cpu".into(),
                                region: region.into(),
                                pool_id: "public".into(),
                            },
                            warm: false,
                            cold_start_ms: max_load_ms,
                            cache_hit: false,
                            worker_ids_used: vec![],
                            timestamp_unix_s: Some(now_s),
                        },
                        now_s,
                    );
                }
            }
        }

        // Sample RAM utilization across fleet
        let mut tot_mem = 0u128;
        let mut used_mem = 0u128;
        for w in &fleet {
            tot_mem += w.mem_bytes as u128;
            used_mem += w.ram_used as u128;
        }
        if tot_mem > 0 {
            ram_util_samples.push(used_mem as f64 / tot_mem as f64 * 100.0);
        }
    }

    // Count remaining unused speculative shards at end of simulation as wasted speculative bandwidth
    for w in &fleet {
        for &(bytes, _, _, spec, used) in w.shards.values() {
            if spec && !used {
                wasted_bw_bytes = wasted_bw_bytes.saturating_add(bytes);
            }
        }
    }

    cold_latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let mean_cold = if cold_latencies_ms.is_empty() {
        0.0
    } else {
        cold_latencies_ms.iter().sum::<f64>() / cold_latencies_ms.len() as f64
    };
    let p95_cold = if cold_latencies_ms.is_empty() {
        0.0
    } else {
        cold_latencies_ms[((cold_latencies_ms.len() as f64 * 0.95) as usize).min(cold_latencies_ms.len() - 1)]
    };
    let mean_ram = if ram_util_samples.is_empty() {
        0.0
    } else {
        ram_util_samples.iter().sum::<f64>() / ram_util_samples.len() as f64
    };
    let mean_tick_ms = if planner_tick_ms_samples.is_empty() {
        0.0
    } else {
        planner_tick_ms_samples.iter().sum::<f64>() / planner_tick_ms_samples.len() as f64
    };

    let total_gb = total_bw_bytes as f64 / 1e9;
    let wasted_gb = wasted_bw_bytes as f64 / 1e9;
    let wasted_pct = if total_bw_bytes == 0 {
        0.0
    } else {
        wasted_bw_bytes as f64 / total_bw_bytes as f64 * 100.0
    };

    ScaleMetrics {
        workers: num_workers,
        strategy: strategy.label(),
        total_requests: total_reqs,
        completed_requests: completed_reqs,
        completion_rate_pct: (completed_reqs as f64 / total_reqs.max(1) as f64 * 1000.0).round() / 10.0,
        warm_requests: warm_reqs,
        warm_request_pct: (warm_reqs as f64 / total_reqs.max(1) as f64 * 1000.0).round() / 10.0,
        cold_start_mean_ms: (mean_cold * 10.0).round() / 10.0,
        cold_start_p95_ms: (p95_cold * 10.0).round() / 10.0,
        ram_utilization_pct: (mean_ram * 100.0).round() / 100.0,
        total_bandwidth_gb: (total_gb * 100.0).round() / 100.0,
        wasted_bandwidth_gb: (wasted_gb * 100.0).round() / 100.0,
        wasted_bandwidth_pct: (wasted_pct * 10.0).round() / 10.0,
        planner_tick_mean_ms: (mean_tick_ms * 100.0).round() / 100.0,
    }
}

mod tests {
    use super::*;

    #[test]
    fn adaptive_beats_reactive_and_static_up_to_1k() {
        for &n in &[10usize, 100, 1_000] {
            let reactive = simulate_scale(n, Strategy::Reactive, 42 + n as u64);
            let stat = simulate_scale(n, Strategy::Static, 42 + n as u64);
            let adaptive = simulate_scale(n, Strategy::Adaptive, 42 + n as u64);

            assert!(
                adaptive.warm_request_pct >= reactive.warm_request_pct - 0.5,
                "N={n}: adaptive warm% ({}) should match or beat reactive ({})",
                adaptive.warm_request_pct,
                reactive.warm_request_pct
            );
            assert!(
                adaptive.cold_start_mean_ms <= reactive.cold_start_mean_ms + 50.0,
                "N={n}: adaptive cold-start ({}) should match or beat reactive ({})",
                adaptive.cold_start_mean_ms,
                reactive.cold_start_mean_ms
            );
            if n >= 100 {
                assert!(
                    adaptive.wasted_bandwidth_gb < stat.wasted_bandwidth_gb,
                    "N={n}: adaptive wasted BW ({} GB) must be strictly lower than static ({} GB)",
                    adaptive.wasted_bandwidth_gb,
                    stat.wasted_bandwidth_gb
                );
            }
            assert!(
                adaptive.completion_rate_pct >= 98.0,
                "N={n}: completion rate must stay >= 98% (got {}%)",
                adaptive.completion_rate_pct
            );
        }
    }

    #[test]
    #[ignore]
    fn sim_1_to_100k_workers_benchmark() {
        let scales = [1usize, 10, 100, 1_000, 10_000, 100_000];
        let mut rows: Vec<ScaleMetrics> = Vec::new();
        for &n in &scales {
            for &strat in &[Strategy::Reactive, Strategy::Static, Strategy::Adaptive] {
                let m = simulate_scale(n, strat, 2026_1129 + n as u64);
                println!(
                    "N={:<7} | {:<18} | warm={:5.1}% | cold_mean={:7.1}ms | cold_p95={:8.1}ms | ram={:5.2}% | bw={:7.2}GB | wasted={:6.2}GB ({:4.1}%) | comp={:5.1}% | tick={:6.2}ms",
                    m.workers,
                    m.strategy,
                    m.warm_request_pct,
                    m.cold_start_mean_ms,
                    m.cold_start_p95_ms,
                    m.ram_utilization_pct,
                    m.total_bandwidth_gb,
                    m.wasted_bandwidth_gb,
                    m.wasted_bandwidth_pct,
                    m.completion_rate_pct,
                    m.planner_tick_mean_ms
                );
                rows.push(m);
            }
        }

        // Write reproducible markdown + JSON artifacts to results/residency_planner_sim.{md,json}
        let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let results_dir = repo_root.join("results");
        let _ = std::fs::create_dir_all(&results_dir);
        let json_path = results_dir.join("residency_planner_sim.json");
        let _ = std::fs::write(&json_path, serde_json::to_string_pretty(&rows).unwrap());

        let mut md = String::new();
        md.push_str("# Adaptive Residency Planner — 1 to 100,000 Worker Scale Simulation\n\n");
        md.push_str("Deterministic simulation comparing **Reactive Loading**, **Static Replication**, and the **Adaptive Self-Learning Residency Planner** (EWMA + Holt trend + hourly/daily/weekly seasonality + path-complete optimization + reliability preference + churn spare buffer + hysteresis/adaptive eviction) across heterogeneous hardware, Zipfian demand, diurnal waves, flash-crowd bursts, worker churn, and strict cryptographic operator independence.\n\n");
        md.push_str("| Workers | Strategy | Warm Req % | Cold-Start Mean (ms) | Cold-Start p95 (ms) | Fleet RAM Util % | Total BW (GB) | Wasted Speculative BW (GB / %) | Completion % | Planner Tick (ms) |\n");
        md.push_str("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for m in &rows {
            md.push_str(&format!(
                "| {} | {} | {:.1}% | {:.1} | {:.1} | {:.2}% | {:.2} | {:.2} ({:.1}%) | {:.1}% | {:.2} |\n",
                m.workers,
                m.strategy,
                m.warm_request_pct,
                m.cold_start_mean_ms,
                m.cold_start_p95_ms,
                m.ram_utilization_pct,
                m.total_bandwidth_gb,
                m.wasted_bandwidth_gb,
                m.wasted_bandwidth_pct,
                m.completion_rate_pct,
                m.planner_tick_mean_ms
            ));
        }
        let md_path = results_dir.join("residency_planner_sim.md");
        let _ = std::fs::write(&md_path, md);
        println!("\nSaved benchmark report to {}", md_path.display());
    }
}
