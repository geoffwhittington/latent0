//! Unified authorization-scoped statistics architecture (Sections 17–22).
//!
//! Enforces three distinct backend projections so privacy never depends on frontend hiding:
//! 1. `PublicStatsProjection`: aggregate network counts + **anonymous worker status blocks ONLY**
//!    (ephemeral per-snapshot keys, coarse `available | busy | other` state, ZERO worker IDs,
//!    ZERO names, ZERO hardware specs, ZERO model caches, ZERO workload details, ZERO history).
//! 2. `PoolStatsProjection`: pool-scoped summary + permission-filtered detailed worker views
//!    (enforcing BOTH viewer permissions AND contributor's `WorkerDisclosurePolicy` for
//!    cross-pool contributed workers), with filtering, sorting, and pagination.
//! 3. `AdminStatsProjection`: full operational telemetry for explicit administrators.
//!
//! Physical workers contributing to multiple pools are deduplicated in network totals.

use crate::pools::{EffectivePoolAccess, Permission, WorkerDisclosurePolicy};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

/// Coarse availability state for both public anonymous blocks and pool summaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoarseWorkerState {
    Available,
    Busy,
    Other,
}

/// Internal physical worker telemetry record (NEVER serialized directly to public endpoints!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhysicalWorkerTelemetry {
    pub worker_id: String,
    pub display_name: String,
    pub owner_user_id: Uuid,
    pub home_pool_id: Uuid,
    pub home_pool_slug: String,
    /// Pool IDs this worker is actively contributing to (including its home pool).
    pub assigned_pool_ids: BTreeSet<Uuid>,
    pub public_opted_in: bool,
    pub online: bool,
    pub state: CoarseWorkerState,
    pub cpu_cores: u32,
    pub cpu_utilization_pct: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub gpu_name: Option<String>,
    pub gpu_memory_bytes: u64,
    #[serde(default)]
    pub gpu_count: u32,
    #[serde(default)]
    pub gpu_unified: bool,
    pub disk_used_bytes: u64,
    pub disk_total_bytes: u64,
    pub models_ready: Vec<String>,
    pub active_jobs: u32,
    pub total_slots: u32,
    pub reserved_slots: u32,
    pub current_work_summary: String,
    pub contribution_enabled: bool,
    pub only_when_idle: bool,
    pub connection_health: String,
    pub last_heartbeat_at: DateTime<Utc>,
    pub avg_latency_ms: Option<f64>,
    pub completed_jobs: u64,
    pub credits_earned: i64,
    /// Per-target-pool disclosure policy chosen by the worker owner.
    #[serde(default)]
    pub disclosure_by_pool: BTreeMap<Uuid, WorkerDisclosurePolicy>,
}

/// Aggregate inference & health counters for a scope (public network or specific pool).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScopeActivityCounters {
    pub active_requests: u64,
    pub queued_requests: u64,
    pub completed_requests: u64,
    pub failed_requests: u64,
    pub tokens_per_second: f64,
    pub avg_latency_ms: Option<f64>,
    pub available_models: Vec<String>,
}

/// One historical telemetry point (for charts without introducing heavy extra infrastructure).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TelemetryHistoryPoint {
    pub timestamp: DateTime<Utc>,
    pub total_workers: usize,
    pub available_workers: usize,
    pub busy_workers: usize,
    pub active_requests: u64,
    pub completed_requests: u64,
    pub tokens_per_second: f64,
}

// ---------------------------------------------------------------------------
// 1. PUBLIC STATS PROJECTION (strictly anonymous blocks — Section 18)
// ---------------------------------------------------------------------------

/// One anonymous public worker block.
///
/// PRIVACY INVARIANT (Section 18):
/// Contains ONLY an ephemeral per-snapshot presentation key (`b-0`, `b-1`, ...) that is
/// sorted solely by coarse state (NEVER by worker ID or registration order, so it has ZERO
/// durable mapping to any internal worker identity) and its coarse availability state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicWorkerBlock {
    /// Ephemeral per-snapshot rendering key (`b-0`, `b-1`, ...); NOT a stable worker identifier.
    pub key: String,
    /// Only `available` | `busy` | `other`.
    pub state: CoarseWorkerState,
}

/// Aggregate hardware capacity across a set of online workers (strictly summed totals; carries
/// zero per-worker identifiers, GPU names, or individual machine specs).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareCapacity {
    pub cores: u64,
    pub memory_bytes: u64,
    pub vram_bytes: u64,
    pub gpus: u64,
    /// Number of connected GPUs using unified system memory (e.g., Apple Silicon M-series Macs).
    pub unified_gpus: u64,
    pub disk_bytes: u64,
}

impl HardwareCapacity {
    pub fn add_worker(&mut self, w: &PhysicalWorkerTelemetry) {
        self.cores = self.cores.saturating_add(w.cpu_cores as u64);
        self.memory_bytes = self.memory_bytes.saturating_add(w.ram_total_bytes);
        self.disk_bytes = self.disk_bytes.saturating_add(w.disk_total_bytes);
        let gpus = if w.gpu_count > 0 {
            w.gpu_count as u64
        } else if w.gpu_name.is_some() {
            1
        } else {
            0
        };
        self.gpus = self.gpus.saturating_add(gpus);
        if gpus > 0 {
            let vram = if w.gpu_memory_bytes > 0 {
                w.gpu_memory_bytes
            } else if w.gpu_unified {
                (w.ram_total_bytes.saturating_mul(3)) / 4
            } else {
                0
            };
            self.vram_bytes = self.vram_bytes.saturating_add(vram);
            if w.gpu_unified {
                self.unified_gpus = self.unified_gpus.saturating_add(gpus);
            }
        }
    }
}

/// Strict public network statistics response (Section 18 & 22).
/// Never includes worker IDs, names, IPs, per-worker hardware inventory, models per worker, or financials.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PublicStatsProjection {
    pub scope: String,
    pub updated_at: DateTime<Utc>,
    pub network_health: String,
    pub total_workers: usize,
    pub available_workers: usize,
    pub busy_workers: usize,
    pub other_workers: usize,
    pub active_requests: u64,
    pub completed_requests: u64,
    pub available_models: Vec<String>,
    pub tokens_per_second: f64,
    /// Network-wide aggregate hardware totals (cores, RAM, GPUs, VRAM, disk).
    #[serde(default)]
    pub hardware: HardwareCapacity,
    /// Anonymous status blocks — strictly state-only, sorted by state (no stable identity!).
    pub blocks: Vec<PublicWorkerBlock>,
}

/// Build the strictly privacy-preserving public stats projection.
/// Deduplicates physical workers by `worker_id` and strips ALL identifying/hardware/workload fields.
pub fn project_public_stats(
    workers: &[PhysicalWorkerTelemetry],
    activity: &ScopeActivityCounters,
    now: DateTime<Utc>,
) -> PublicStatsProjection {
    // Deduplicate physical workers opted into the public network and online.
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut available = 0usize;
    let mut busy = 0usize;
    let mut other = 0usize;
    let mut hardware = HardwareCapacity::default();

    for w in workers {
        if !w.public_opted_in || !w.online {
            continue;
        }
        if !seen.insert(w.worker_id.as_str()) {
            continue;
        }
        hardware.add_worker(w);
        match w.state {
            CoarseWorkerState::Available => available += 1,
            CoarseWorkerState::Busy => busy += 1,
            CoarseWorkerState::Other => other += 1,
        }
    }

    let total = available + busy + other;
    // Generate anonymous blocks ordered purely by coarse state (available, then busy, then other)
    // so the block index carries ZERO correlation to any individual worker's identity or history.
    let mut blocks = Vec::with_capacity(total);
    for _ in 0..available {
        blocks.push(PublicWorkerBlock {
            key: format!("b-{}", blocks.len()),
            state: CoarseWorkerState::Available,
        });
    }
    for _ in 0..busy {
        blocks.push(PublicWorkerBlock {
            key: format!("b-{}", blocks.len()),
            state: CoarseWorkerState::Busy,
        });
    }
    for _ in 0..other {
        blocks.push(PublicWorkerBlock {
            key: format!("b-{}", blocks.len()),
            state: CoarseWorkerState::Other,
        });
    }

    let health = if total == 0 {
        "idle".to_owned()
    } else if available > 0 {
        "healthy".to_owned()
    } else {
        "saturated".to_owned()
    };

    PublicStatsProjection {
        scope: "public".into(),
        updated_at: now,
        network_health: health,
        total_workers: total,
        available_workers: available,
        busy_workers: busy,
        other_workers: other,
        active_requests: activity.active_requests,
        completed_requests: activity.completed_requests,
        available_models: activity.available_models.clone(),
        tokens_per_second: activity.tokens_per_second,
        hardware,
        blocks,
    }
}

// ---------------------------------------------------------------------------
// 2. POOL STATS PROJECTION (permission-filtered detailed worker views — Section 19)
// ---------------------------------------------------------------------------

/// Permission-filtered worker card returned for an authenticated pool Stats view.
/// Fields are omitted (`None`) whenever either the viewer lacks the corresponding permission
/// OR (for cross-pool contributed workers) the contributor's disclosure policy forbids it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolWorkerView {
    pub worker_id: String,
    pub display_name: String,
    pub ownership: String, // "owned" | "contributed"
    pub contribution_source: String,
    pub online: bool,
    pub state: CoarseWorkerState,
    pub can_manage: bool,
    // Hardware details (requires ViewWorkerHardware + disclosure.show_hardware)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_cores: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_total_bytes: Option<u64>,
    // Operational details (requires ViewWorkerOps + disclosure.show_operational)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_ready: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_jobs: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_slots: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserved_slots: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_work: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connection_health: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_latency_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_jobs: Option<u64>,
    // Financials (requires ViewFinancials + disclosure.show_earnings)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credits_earned: Option<i64>,
}

/// Filter, sort, and pagination query for pool Stats worker listing (Section 19).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct PoolWorkerQuery {
    pub status: Option<String>,
    pub model: Option<String>,
    pub capability: Option<String>, // "gpu" | "cpu"
    pub ownership: Option<String>,  // "owned" | "contributed"
    pub source: Option<String>,
    pub sort_by: Option<String>,    // "name" | "status" | "jobs" | "ram"
    pub page: Option<usize>,
    pub page_size: Option<usize>,
}

/// Authenticated pool statistics projection (Section 19 & 22).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolStatsProjection {
    pub pool_id: Uuid,
    pub pool_slug: String,
    pub pool_name: String,
    pub updated_at: DateTime<Utc>,
    pub network_health: String,
    pub total_workers: usize,
    pub online_workers: usize,
    pub available_workers: usize,
    pub busy_workers: usize,
    pub other_workers: usize,
    pub active_requests: u64,
    pub queued_requests: u64,
    pub completed_requests: u64,
    pub failed_requests: u64,
    pub available_models: Vec<String>,
    pub compute_utilization_pct: f32,
    pub tokens_per_second: f64,
    pub avg_latency_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credit_balance: Option<i64>,
    #[serde(default)]
    pub hardware: HardwareCapacity,
    pub total_matching_workers: usize,
    pub page: usize,
    pub page_size: usize,
    pub workers: Vec<PoolWorkerView>,
    pub history: Vec<TelemetryHistoryPoint>,
}

/// Project pool statistics enforcing BOTH viewer permissions AND contributor disclosure policies.
pub fn project_pool_stats(
    pool_id: Uuid,
    pool_slug: &str,
    pool_name: &str,
    viewer_access: &EffectivePoolAccess,
    workers: &[PhysicalWorkerTelemetry],
    activity: &ScopeActivityCounters,
    credit_balance: Option<i64>,
    history: &[TelemetryHistoryPoint],
    query: &PoolWorkerQuery,
    now: DateTime<Utc>,
) -> Result<PoolStatsProjection, String> {
    if !viewer_access.has(Permission::ViewStats) {
        return Err(format!("viewer lacks ViewStats permission on pool '{pool_slug}'"));
    }

    let can_view_workers = viewer_access.has(Permission::ViewWorkers);
    let can_view_hw = viewer_access.has(Permission::ViewWorkerHardware);
    let can_view_ops = viewer_access.has(Permission::ViewWorkerOps);
    let can_view_fin = viewer_access.has(Permission::ViewFinancials);
    let can_manage_own = viewer_access.has(Permission::ManageWorkers);
    let can_manage_contrib = viewer_access.has(Permission::ManageContributedWorkers);

    // Collect deduplicated physical workers belonging or contributing to this pool
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut pool_workers: Vec<&PhysicalWorkerTelemetry> = Vec::new();
    for w in workers {
        if w.home_pool_id != pool_id && !w.assigned_pool_ids.contains(&pool_id) {
            continue;
        }
        if seen.insert(w.worker_id.as_str()) {
            pool_workers.push(w);
        }
    }

    let total_workers = pool_workers.len();
    let online_workers = pool_workers.iter().filter(|w| w.online).count();
    let available_workers = pool_workers
        .iter()
        .filter(|w| w.online && w.state == CoarseWorkerState::Available)
        .count();
    let busy_workers = pool_workers
        .iter()
        .filter(|w| w.online && w.state == CoarseWorkerState::Busy)
        .count();
    let other_workers = online_workers.saturating_sub(available_workers + busy_workers);

    let total_slots: u32 = pool_workers.iter().filter(|w| w.online).map(|w| w.total_slots.max(1)).sum();
    let reserved_slots: u32 = pool_workers.iter().filter(|w| w.online).map(|w| w.reserved_slots).sum();
    let mut hardware = HardwareCapacity::default();
    for w in pool_workers.iter().filter(|w| w.online) {
        hardware.add_worker(w);
    }
    let util_pct = if total_slots == 0 {
        0.0
    } else {
        ((reserved_slots as f32 / total_slots as f32) * 100.0).min(100.0)
    };

    let mut views: Vec<PoolWorkerView> = Vec::new();
    if can_view_workers {
        for w in &pool_workers {
            let is_owned = w.home_pool_id == pool_id;
            let disclosure = if is_owned {
                WorkerDisclosurePolicy::full()
            } else {
                w.disclosure_by_pool
                    .get(&pool_id)
                    .cloned()
                    .unwrap_or_default()
            };

            let allow_hw = can_view_hw && disclosure.show_hardware;
            let allow_ops = can_view_ops && disclosure.show_operational;
            let allow_fin = can_view_fin && disclosure.show_earnings;
            let allow_manage = if is_owned {
                can_manage_own
            } else {
                can_manage_contrib && disclosure.allow_remote_management
            };

            // Apply query filters (only filtering on fields the viewer is allowed to see!)
            if let Some(ref st) = query.status {
                let st_l = st.to_ascii_lowercase();
                let matches = match st_l.as_str() {
                    "available" => w.online && w.state == CoarseWorkerState::Available,
                    "busy" => w.online && w.state == CoarseWorkerState::Busy,
                    "offline" => !w.online,
                    "other" => w.online && w.state == CoarseWorkerState::Other,
                    _ => true,
                };
                if !matches {
                    continue;
                }
            }
            if let Some(ref own_f) = query.ownership {
                if (own_f == "owned" && !is_owned) || (own_f == "contributed" && is_owned) {
                    continue;
                }
            }
            if let Some(ref src_f) = query.source {
                if !src_f.is_empty() && !w.home_pool_slug.eq_ignore_ascii_case(src_f) {
                    continue;
                }
            }
            if let Some(ref cap_f) = query.capability {
                if allow_hw {
                    if cap_f == "gpu" && w.gpu_name.is_none() {
                        continue;
                    }
                    if cap_f == "cpu" && w.gpu_name.is_some() {
                        continue;
                    }
                }
            }
            if let Some(ref mod_f) = query.model {
                if allow_ops && !w.models_ready.iter().any(|m| m.eq_ignore_ascii_case(mod_f)) {
                    continue;
                }
            }

            let display_name = if disclosure.show_name {
                w.display_name.clone()
            } else {
                "Contributed worker".into()
            };
            let exposed_id = if is_owned || disclosure.show_name {
                w.worker_id.clone()
            } else {
                // Opaque pool-scoped handle when contributor hides identity
                format!("contrib-{}", &w.worker_id[..w.worker_id.len().min(6)])
            };

            views.push(PoolWorkerView {
                worker_id: exposed_id,
                display_name,
                ownership: if is_owned { "owned".into() } else { "contributed".into() },
                contribution_source: w.home_pool_slug.clone(),
                online: w.online,
                state: w.state,
                can_manage: allow_manage,
                cpu_cores: allow_hw.then_some(w.cpu_cores),
                ram_used_bytes: allow_hw.then_some(w.ram_used_bytes),
                ram_total_bytes: allow_hw.then_some(w.ram_total_bytes),
                gpu_name: if allow_hw { w.gpu_name.clone() } else { None },
                gpu_memory_bytes: allow_hw.then_some(w.gpu_memory_bytes),
                disk_used_bytes: allow_hw.then_some(w.disk_used_bytes),
                disk_total_bytes: allow_hw.then_some(w.disk_total_bytes),
                models_ready: allow_ops.then(|| w.models_ready.clone()),
                active_jobs: allow_ops.then_some(w.active_jobs),
                total_slots: allow_ops.then_some(w.total_slots),
                reserved_slots: allow_ops.then_some(w.reserved_slots),
                current_work: allow_ops.then(|| w.current_work_summary.clone()),
                connection_health: allow_ops.then(|| w.connection_health.clone()),
                last_heartbeat_at: allow_ops.then_some(w.last_heartbeat_at),
                avg_latency_ms: if allow_ops { w.avg_latency_ms } else { None },
                completed_jobs: allow_ops.then_some(w.completed_jobs),
                credits_earned: allow_fin.then_some(w.credits_earned),
            });
        }
    }

    // Sorting
    match query.sort_by.as_deref() {
        Some("status") => views.sort_by(|a, b| (!a.online).cmp(&(!b.online)).then_with(|| a.state.cmp(&b.state))),
        Some("jobs") => views.sort_by(|a, b| b.active_jobs.unwrap_or(0).cmp(&a.active_jobs.unwrap_or(0))),
        Some("ram") => views.sort_by(|a, b| b.ram_total_bytes.unwrap_or(0).cmp(&a.ram_total_bytes.unwrap_or(0))),
        _ => views.sort_by(|a, b| a.display_name.cmp(&b.display_name)),
    }

    // Pagination (never render thousands of detailed cards simultaneously)
    let total_matching = views.len();
    let page_size = query.page_size.unwrap_or(24).clamp(1, 100);
    let page = query.page.unwrap_or(1).max(1);
    let start = (page - 1).saturating_mul(page_size);
    let paged = if start >= views.len() {
        Vec::new()
    } else {
        views[start..(start + page_size).min(views.len())].to_vec()
    };

    let health = if online_workers == 0 {
        "offline".to_owned()
    } else if available_workers > 0 {
        "healthy".to_owned()
    } else {
        "busy".to_owned()
    };

    Ok(PoolStatsProjection {
        pool_id,
        pool_slug: pool_slug.to_owned(),
        pool_name: pool_name.to_owned(),
        updated_at: now,
        network_health: health,
        total_workers,
        online_workers,
        available_workers,
        busy_workers,
        other_workers,
        active_requests: activity.active_requests,
        queued_requests: activity.queued_requests,
        completed_requests: activity.completed_requests,
        failed_requests: activity.failed_requests,
        available_models: activity.available_models.clone(),
        compute_utilization_pct: util_pct,
        tokens_per_second: activity.tokens_per_second,
        avg_latency_ms: activity.avg_latency_ms,
        credit_balance: if can_view_fin { credit_balance } else { None },
        hardware,
        total_matching_workers: total_matching,
        page,
        page_size,
        workers: paged,
        history: history.to_vec(),
    })
}

/// Compact statistics summary for a pool dashboard (Section 20).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolDashboardSummary {
    pub pool_id: Uuid,
    pub pool_slug: String,
    pub pool_name: String,
    pub workers_total: usize,
    pub workers_online: usize,
    pub workers_available: usize,
    pub active_jobs: u64,
    pub enabled_models: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credits_available: Option<i64>,
    #[serde(default)]
    pub hardware: HardwareCapacity,
    pub status: String,
    pub stats_path: String,
}

/// Compact header live network indicator (Section 21).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeaderNetworkStatus {
    pub scope: String, // "public" | "local" | "pool:<slug>"
    pub label: String,
    pub live: bool,
    pub workers_online: usize,
    pub workers_available: usize,
    pub stats_path: String,
}

/// Full operational projection for explicit platform administrators only (Section 22).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdminStatsProjection {
    pub updated_at: DateTime<Utc>,
    pub physical_workers_total: usize,
    pub physical_workers_online: usize,
    pub public_opted_in_workers: usize,
    pub total_slots: u32,
    pub reserved_slots: u32,
    pub workers: Vec<PhysicalWorkerTelemetry>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_worker(id: &str, home_pool: Uuid, extra_pool: Option<Uuid>, public: bool, state: CoarseWorkerState) -> PhysicalWorkerTelemetry {
        let mut assigned = BTreeSet::from([home_pool]);
        if let Some(ep) = extra_pool {
            assigned.insert(ep);
        }
        PhysicalWorkerTelemetry {
            worker_id: id.into(),
            display_name: format!("Desktop-{id}"),
            owner_user_id: Uuid::new_v4(),
            home_pool_id: home_pool,
            home_pool_slug: "home-pool".into(),
            assigned_pool_ids: assigned,
            public_opted_in: public,
            online: true,
            state,
            cpu_cores: 24,
            cpu_utilization_pct: 25.0,
            ram_used_bytes: 18 << 30,
            ram_total_bytes: 64 << 30,
            gpu_name: Some("RTX 4090".into()),
            gpu_memory_bytes: 24 << 30,
            gpu_count: 1,
            gpu_unified: false,
            disk_used_bytes: 12 << 30,
            disk_total_bytes: 100 << 30,
            models_ready: vec!["HuggingFaceTB/SmolLM2-135M-Instruct".into()],
            active_jobs: if state == CoarseWorkerState::Busy { 2 } else { 0 },
            total_slots: 4,
            reserved_slots: if state == CoarseWorkerState::Busy { 2 } else { 0 },
            current_work_summary: if state == CoarseWorkerState::Busy { "Inference".into() } else { "Idle".into() },
            contribution_enabled: true,
            only_when_idle: true,
            connection_health: "healthy".into(),
            last_heartbeat_at: Utc::now(),
            avg_latency_ms: Some(14.5),
            completed_jobs: 42,
            credits_earned: 1500,
            disclosure_by_pool: BTreeMap::new(),
        }
    }

    #[test]
    fn public_projection_exposes_zero_worker_identifying_or_hardware_fields_and_deduplicates() {
        let p1 = Uuid::new_v4();
        let p2 = Uuid::new_v4();
        let w1 = sample_worker("secret-worker-alpha-99", p1, Some(p2), true, CoarseWorkerState::Available);
        let w1_dup = w1.clone();
        let w2 = sample_worker("secret-worker-beta-88", p1, None, true, CoarseWorkerState::Busy);
        let w_private = sample_worker("private-office-box", p1, None, false, CoarseWorkerState::Available);

        let proj = project_public_stats(&[w1, w1_dup, w2, w_private], &ScopeActivityCounters::default(), Utc::now());
        // Deduplicated and private excluded!
        assert_eq!(proj.total_workers, 2);
        assert_eq!(proj.available_workers, 1);
        assert_eq!(proj.busy_workers, 1);
        assert_eq!(proj.blocks.len(), 2);

        // Serialize to JSON and assert ZERO sensitive fields leak!
        let json = serde_json::to_string(&proj).unwrap();
        for forbidden in [
            "secret-worker",
            "Desktop-",
            "RTX 4090",
            "cpu_cores",
            "ram_total",
            "credits_earned",
            "home-pool",
            "owner_user_id",
            "slot_id",
            "SmolLM2",
        ] {
            assert!(!json.contains(forbidden), "public stats leaked forbidden token {forbidden:?}: {json}");
        }
    }

    #[test]
    fn cross_pool_worker_respects_contributor_disclosure_and_viewer_permissions() {
        let pool_a = Uuid::new_v4();
        let pool_b = Uuid::new_v4();
        let mut w_contrib = sample_worker("bob-workstation", pool_b, Some(pool_a), false, CoarseWorkerState::Available);
        // Bob only discloses status & name, hides hardware, ops, earnings, management
        w_contrib.disclosure_by_pool.insert(
            pool_a,
            WorkerDisclosurePolicy {
                show_name: true,
                show_status: true,
                show_hardware: false,
                show_operational: false,
                show_earnings: false,
                allow_remote_management: false,
            },
        );

        let owner_access = EffectivePoolAccess {
            pool_id: pool_a,
            permissions: crate::pools::PoolRole::Owner.default_permissions(),
            matched_grants: Vec::new(),
        };

        let proj = project_pool_stats(
            pool_a,
            "company-a",
            "Company A",
            &owner_access,
            &[w_contrib],
            &ScopeActivityCounters::default(),
            Some(1250),
            &[],
            &PoolWorkerQuery::default(),
            Utc::now(),
        )
        .unwrap();

        assert_eq!(proj.workers.len(), 1);
        let card = &proj.workers[0];
        assert_eq!(card.ownership, "contributed");
        assert!(card.cpu_cores.is_none());
        assert!(card.gpu_name.is_none());
        assert!(card.active_jobs.is_none());
        assert!(card.credits_earned.is_none());
        assert!(!card.can_manage);

        // Viewer with only ViewStats sees aggregate counts but NO worker cards and NO credit balance
        let viewer_access = EffectivePoolAccess {
            pool_id: pool_a,
            permissions: BTreeSet::from([Permission::ViewStats]),
            matched_grants: Vec::new(),
        };
        let proj_viewer = project_pool_stats(
            pool_a,
            "company-a",
            "Company A",
            &viewer_access,
            &[sample_worker("own-box", pool_a, None, false, CoarseWorkerState::Available)],
            &ScopeActivityCounters::default(),
            Some(1250),
            &[],
            &PoolWorkerQuery::default(),
            Utc::now(),
        )
        .unwrap();
        assert_eq!(proj_viewer.total_workers, 1);
        assert!(proj_viewer.workers.is_empty());
        assert!(proj_viewer.credit_balance.is_none());
    }

    #[test]
    fn aggregate_hardware_counts_discrete_and_apple_silicon_unified_memory() {
        let pool = Uuid::new_v4();
        let discrete = sample_worker("linux-4090", pool, None, true, CoarseWorkerState::Available);
        let mut mac = sample_worker("mac-studio-m4", pool, None, true, CoarseWorkerState::Available);
        mac.cpu_cores = 16;
        mac.ram_total_bytes = 64 << 30;
        mac.gpu_name = Some("Apple Silicon (Unified)".into());
        mac.gpu_count = 1;
        mac.gpu_unified = true;
        mac.gpu_memory_bytes = 48 << 30; // 75% Metal working set
        mac.disk_total_bytes = 200 << 30;

        let pub_proj = project_public_stats(&[discrete.clone(), mac.clone()], &ScopeActivityCounters::default(), Utc::now());
        assert_eq!(pub_proj.hardware.cores, 40);
        assert_eq!(pub_proj.hardware.memory_bytes, 128 << 30);
        assert_eq!(pub_proj.hardware.gpus, 2);
        assert_eq!(pub_proj.hardware.unified_gpus, 1);
        assert_eq!(pub_proj.hardware.vram_bytes, 72 << 30);
        assert_eq!(pub_proj.hardware.disk_bytes, 300 << 30);

        // Pool projection carries identical aggregate totals
        let viewer_access = EffectivePoolAccess {
            pool_id: pool,
            permissions: BTreeSet::from([Permission::ViewStats]),
            matched_grants: Vec::new(),
        };
        let pool_proj = project_pool_stats(
            pool,
            "my-pool",
            "My Pool",
            &viewer_access,
            &[discrete, mac],
            &ScopeActivityCounters::default(),
            None,
            &[],
            &PoolWorkerQuery::default(),
            Utc::now(),
        )
        .unwrap();
        assert_eq!(pool_proj.hardware, pub_proj.hardware);
    }
}
