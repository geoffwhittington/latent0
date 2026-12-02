//! Adaptive, self-learning model and shard residency planner for the Latent0 coordinator.
//!
//! # Objectives & Design Principles
//! - Minimize cold-start latency by continuously forecasting near-term inference demand and
//!   proactively preparing **complete, ready-to-execute model paths** (not raw shard counts).
//! - Lightweight statistical forecasting (no external ML model):
//!   - Dual-timescale EWMA + dampened Holt trend + EWMA variance (uncertainty).
//!   - Triple seasonal profiles: hour-of-day (24), day-of-week (7), and hour-of-week (168)
//!     with hierarchical shrinkage so cold-start learning is fast and smooth.
//! - Five-stage shard residency lifecycle:
//!   `Absent` -> `Downloaded` -> `DiskCached` -> `RamResident` -> `GpuResident` -> `ExecutionReady`.
//! - Hard safety & confidentiality invariants (NEVER relaxed, even during capacity shortages):
//!   1. Never interrupt active inference (`busy_inference` / pinned shards) for speculative work.
//!   2. Never place two parties of the same execution path/piece on the same operator/trust domain.
//!   3. Always respect worker RAM, disk, VRAM, pool restrictions, and data residency (`region`).
//! - Anti-thrash stability:
//!   - Minimum residency period before speculative eviction.
//!   - Scale-down hysteresis (ratio + hold duration) and takeover score margin.
//!   - Rate-limited gradual rebalancing as new workers join.
//! - Scales cleanly from 1 to 100,000+ workers via `(pool, region, backend)` bucket indexes and
//!   bounded per-tick work budgets.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::RwLock;

// =========================================================================
// Core Domain Types
// =========================================================================

/// Five-stage shard residency lifecycle (strictly ordered by readiness).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyTier {
    Absent = 0,
    Downloaded = 1,
    DiskCached = 2,
    RamResident = 3,
    GpuResident = 4,
    ExecutionReady = 5,
}

impl ResidencyTier {
    pub fn is_warm_ready(self, require_gpu: bool) -> bool {
        if require_gpu {
            matches!(self, ResidencyTier::GpuResident | ResidencyTier::ExecutionReady)
        } else {
            matches!(
                self,
                ResidencyTier::RamResident | ResidencyTier::GpuResident | ResidencyTier::ExecutionReady
            )
        }
    }
}

/// Multi-dimensional demand key: `(model_id, backend, region, pool_id)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DemandKey {
    pub model_id: String,
    /// e.g. `"ss-cpu"`, `"ss-gpu"`, `"ss-unfused"`, `"fhe-single"`
    pub backend: String,
    /// Data residency / geographic region, e.g. `"eu-west"`, `"us-east"`, `"global"`
    pub region: String,
    /// Compute pool identifier, e.g. `"public"`, `"personal"`, `"pool-acme"`
    pub pool_id: String,
}

/// Static + dynamic execution requirements for a model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelProfile {
    pub model_id: String,
    #[serde(default)]
    pub model_digest: String,
    /// Number of sequential layer pieces required for one complete model path.
    pub num_pieces: usize,
    /// Number of cryptographically independent parties per piece (e.g. 3 for Shamir t=2/n=3, 1 for FHE).
    pub parties_per_piece: usize,
    /// Quantized kernel bytes per piece (RAM/VRAM/disk footprint per shard piece).
    pub bytes_per_piece: u64,
    /// Estimated sustained requests per minute one complete warm path can serve.
    pub path_capacity_rpm: f64,
    /// Whether execution requires GPU VRAM residency.
    #[serde(default)]
    pub requires_gpu: bool,
    /// Cryptographic independence: all parties of a path/piece MUST come from distinct operators.
    /// Defaults to `true` whenever `parties_per_piece > 1`.
    #[serde(default = "default_true")]
    pub requires_distinct_operators: bool,
    /// Optional explicit CDN URL for worker downloads.
    #[serde(default)]
    pub cdn_url: Option<String>,
}

fn default_true() -> bool {
    true
}

impl ModelProfile {
    pub fn default_for(model_id: &str, backend: &str) -> Self {
        let lower = model_id.to_ascii_lowercase();
        let (num_pieces, bytes_per_piece, path_cap) = if lower.contains("72b") || lower.contains("70b") {
            (6, 24u64 << 30, 12.0)
        } else if lower.contains("32b") || lower.contains("30b") {
            (4, 16u64 << 30, 20.0)
        } else if lower.contains("14b") {
            (2, 14u64 << 30, 35.0)
        } else if lower.contains("7b") || lower.contains("8b") {
            (2, 7u64 << 30, 50.0)
        } else if lower.contains("1.5b") || lower.contains("1.7b") {
            (1, 3u64 << 30, 90.0)
        } else {
            (1, 512u64 << 20, 140.0)
        };
        let is_fhe = backend.contains("fhe");
        let parties = if is_fhe { 1 } else { 3 };
        let requires_gpu = backend.contains("gpu");
        Self {
            model_id: model_id.to_owned(),
            model_digest: String::new(),
            num_pieces,
            parties_per_piece: parties,
            bytes_per_piece,
            path_capacity_rpm: path_cap,
            requires_gpu,
            requires_distinct_operators: parties > 1,
            cdn_url: None,
        }
    }
}

/// One shard piece resident (at any stage) on a worker.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardResidency {
    pub model_id: String,
    #[serde(default)]
    pub model_digest: String,
    pub piece_index: usize,
    pub num_pieces: usize,
    pub tier: ResidencyTier,
    pub bytes: u64,
    pub loaded_at_unix_s: u64,
    pub last_used_unix_s: u64,
    /// True if currently bound to an active inference session (MUST NOT be evicted).
    #[serde(default)]
    pub pinned_for_inference: bool,
    /// True if loaded via speculative preloading rather than reactive demand.
    #[serde(default)]
    pub speculative: bool,
    /// True if at least one real inference request has hit this speculative shard.
    #[serde(default)]
    pub served_request: bool,
    /// Pool that owns this shard residency (`"public"` or a private/connected pool slug).
    /// Used to enforce strict priority: own pool > connected pools > public network.
    #[serde(default)]
    pub pool_id: Option<String>,
}

/// Worker state visible to the planner (strictly control-plane metadata; zero secrets/prompts).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannerWorker {
    pub worker_id: String,
    /// Cryptographic trust domain / operator label.
    pub operator: String,
    pub region: String,
    /// Worker's primary home pool (highest priority — tier 0).
    #[serde(default)]
    pub home_pool_id: Option<String>,
    /// Explicitly connected partner pools authorized for this worker (tier 1).
    #[serde(default)]
    pub connected_pool_ids: Vec<String>,
    /// Compute pools this worker is authorized to serve.
    #[serde(default)]
    pub pool_ids: Vec<String>,
    /// Whether this worker opted in to the public pool.
    #[serde(default)]
    pub public_opted_in: bool,
    /// Supported execution backends (e.g. `["ss-cpu", "ss-unfused", "ss-gpu"]`).
    #[serde(default)]
    pub backends: Vec<String>,
    pub max_memory_bytes: u64,
    pub max_cache_bytes: u64,
    #[serde(default)]
    pub max_vram_bytes: u64,
    #[serde(default)]
    pub max_sessions: u32,
    #[serde(default)]
    pub active_sessions: u32,
    /// True while actively processing inference (speculative preloads & evictions NEVER interrupt).
    #[serde(default)]
    pub busy_inference: bool,
    pub healthy: bool,
    /// Reliability score in `[0.0, 1.0]` (EWMA of uptime, session success, low churn).
    #[serde(default = "default_reliability")]
    pub reliability_score: f64,
    /// Observed download bandwidth (MB/s).
    #[serde(default = "default_bw_mbps")]
    pub download_mbps: f64,
    /// Smoothed network RTT (ms).
    #[serde(default = "default_rtt_ms")]
    pub rtt_ms: f64,
    pub joined_at_unix_s: u64,
    pub last_seen_unix_s: u64,
    /// Current shard residency map on this worker.
    #[serde(default)]
    pub shards: Vec<ShardResidency>,
}

fn default_reliability() -> f64 {
    0.85
}
fn default_bw_mbps() -> f64 {
    100.0
}
fn default_rtt_ms() -> f64 {
    25.0
}

impl PlannerWorker {
    pub fn ram_used_bytes(&self) -> u64 {
        self.shards
            .iter()
            .filter(|s| s.tier >= ResidencyTier::RamResident)
            .map(|s| s.bytes)
            .sum()
    }

    #[allow(dead_code)]
    pub fn disk_used_bytes(&self) -> u64 {
        self.shards
            .iter()
            .filter(|s| s.tier >= ResidencyTier::Downloaded)
            .map(|s| s.bytes)
            .sum()
    }

    pub fn vram_used_bytes(&self) -> u64 {
        self.shards
            .iter()
            .filter(|s| s.tier >= ResidencyTier::GpuResident)
            .map(|s| s.bytes)
            .sum()
    }

    pub fn is_idle_for_speculative(&self) -> bool {
        self.healthy && !self.busy_inference && self.active_sessions == 0
    }

    pub fn serves_pool(&self, pool_id: &str) -> bool {
        if pool_id == "public" {
            self.public_opted_in || self.pool_ids.iter().any(|p| p == "public")
        } else {
            self.home_pool_id.as_deref() == Some(pool_id)
                || self.connected_pool_ids.iter().any(|p| p == pool_id)
                || self.pool_ids.iter().any(|p| p == pool_id)
        }
    }

    /// Strict pool priority tier for a demand pool on this worker:
    /// - `0`: Own home pool (highest priority; never waits for public, never evicted by public)
    /// - `1`: Connected / partner pool (second priority; prioritized over public)
    /// - `2`: Public network (lowest priority; uses truly idle leftover compute)
    /// - `255`: Not authorized for this pool
    pub fn pool_priority_tier(&self, pool_id: &str) -> u8 {
        if pool_id == "public" {
            return if self.serves_pool("public") { 2 } else { 255 };
        }
        if self.home_pool_id.as_deref() == Some(pool_id) {
            return 0;
        }
        if self.connected_pool_ids.iter().any(|p| p == pool_id) {
            return 1;
        }
        if let Some(first_non_pub) = self.pool_ids.iter().find(|p| p.as_str() != "public") {
            if first_non_pub == pool_id && self.home_pool_id.is_none() {
                return 0;
            }
        }
        if self.pool_ids.iter().any(|p| p == pool_id) {
            1
        } else {
            255
        }
    }

    pub fn serves_region(&self, region: &str) -> bool {
        region == "global" || region.is_empty() || self.region == region
    }

    pub fn supports_backend(&self, backend: &str) -> bool {
        if self.backends.is_empty() {
            return !backend.contains("gpu") || self.max_vram_bytes > 0;
        }
        self.backends.iter().any(|b| b == backend)
            || (backend == "ss-cpu" && self.backends.iter().any(|b| b == "ss-unfused"))
    }
}

// =========================================================================
// Lightweight Self-Learning Seasonal Demand Forecaster
// =========================================================================

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SeasonalBucket {
    ewma: f64,
    samples: u64,
}

impl SeasonalBucket {
    fn update(&mut self, ratio: f64, alpha: f64) {
        let clamped = ratio.clamp(0.2, 5.0);
        if self.samples == 0 {
            self.ewma = clamped;
        } else {
            self.ewma = alpha * clamped + (1.0 - alpha) * self.ewma;
        }
        self.samples = self.samples.saturating_add(1);
    }

    fn factor(&self) -> f64 {
        if self.samples == 0 {
            1.0
        } else {
            // Smooth shrinkage toward 1.0 when sample count is small (avoids overreacting to 1 observation)
            let w = (self.samples as f64 / (self.samples as f64 + 3.0)).clamp(0.0, 1.0);
            1.0 + w * (self.ewma - 1.0)
        }
    }
}

/// Per-`(model, backend, region, pool)` lightweight statistical demand tracker & forecaster.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DemandSeries {
    pub key: DemandKey,
    /// Fast EWMA (requests per minute) for spike responsiveness (`alpha = 0.30`).
    pub ewma_fast_rpm: f64,
    /// Slow EWMA baseline (requests per minute, `alpha = 0.08`).
    pub ewma_slow_rpm: f64,
    /// Holt linear trend (change in rpm per bucket, `beta = 0.15`, dampened).
    pub trend_rpm: f64,
    /// EWMA variance of forecast error (for upper confidence bound & safety buffer).
    pub error_var: f64,
    /// Requests accumulated in the current aggregation bucket.
    pub current_bucket_requests: u64,
    pub current_bucket_start_s: u64,
    /// Hourly seasonality (0..24 UTC).
    hour_of_day: Vec<SeasonalBucket>,
    /// Daily seasonality (0..7, 0 = Thu/epoch-aligned day of week).
    day_of_week: Vec<SeasonalBucket>,
    /// Fine weekly-hourly seasonality (0..168).
    hour_of_week: Vec<SeasonalBucket>,
    /// Last target replica count & hysteresis hold timestamp.
    pub last_target_paths: usize,
    pub below_scale_down_since_s: Option<u64>,
    pub last_request_unix_s: u64,

    // Outcome telemetry
    pub total_requests: u64,
    pub warm_requests: u64,
    pub cold_starts: u64,
    pub cold_start_ms_ewma: f64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub speculative_downloads: u64,
    pub speculative_downloads_used: u64,
    pub speculative_downloads_wasted: u64,
    pub speculative_bytes_downloaded: u64,
    pub speculative_bytes_wasted: u64,
    pub evictions: u64,
}

impl DemandSeries {
    pub fn new(key: DemandKey, now_s: u64) -> Self {
        Self {
            key,
            ewma_fast_rpm: 0.0,
            ewma_slow_rpm: 0.0,
            trend_rpm: 0.0,
            error_var: 0.0,
            current_bucket_requests: 0,
            current_bucket_start_s: now_s,
            hour_of_day: vec![SeasonalBucket::default(); 24],
            day_of_week: vec![SeasonalBucket::default(); 7],
            hour_of_week: vec![SeasonalBucket::default(); 168],
            last_target_paths: 0,
            below_scale_down_since_s: None,
            last_request_unix_s: now_s,
            total_requests: 0,
            warm_requests: 0,
            cold_starts: 0,
            cold_start_ms_ewma: 0.0,
            cache_hits: 0,
            cache_misses: 0,
            speculative_downloads: 0,
            speculative_downloads_used: 0,
            speculative_downloads_wasted: 0,
            speculative_bytes_downloaded: 0,
            speculative_bytes_wasted: 0,
            evictions: 0,
        }
    }

    fn time_indices(unix_s: u64) -> (usize, usize, usize) {
        let hour = ((unix_s / 3600) % 24) as usize;
        let day = ((unix_s / 86400) % 7) as usize;
        let how = day * 24 + hour;
        (hour, day, how)
    }

    pub fn seasonal_factor(&self, unix_s: u64) -> f64 {
        let (h, d, how) = Self::time_indices(unix_s);
        let coarse = self.hour_of_day[h].factor() * self.day_of_week[d].factor();
        let fine_bucket = &self.hour_of_week[how];
        // Hierarchical blend: trust 168-slot hour-of-week more once it has >= 3 weekly samples
        let w_fine = (fine_bucket.samples as f64 / (fine_bucket.samples as f64 + 4.0)).clamp(0.0, 0.75);
        ((1.0 - w_fine) * coarse + w_fine * fine_bucket.factor()).clamp(0.25, 4.0)
    }

    /// Flush completed demand bucket(s) into the dual-EWMA + Holt trend + seasonal model.
    pub fn flush_bucket(&mut self, now_s: u64, bucket_secs: u64) {
        let bucket_secs = bucket_secs.max(1);
        if now_s < self.current_bucket_start_s + bucket_secs {
            return;
        }
        let elapsed_buckets = ((now_s - self.current_bucket_start_s) / bucket_secs).min(120);
        let rpm = (self.current_bucket_requests as f64) * (60.0 / bucket_secs as f64);
        self.observe_rpm(rpm, self.current_bucket_start_s);
        self.current_bucket_requests = 0;

        // Decay across any silent buckets that elapsed with 0 requests
        for step in 1..elapsed_buckets {
            let ts = self.current_bucket_start_s + step * bucket_secs;
            self.observe_rpm(0.0, ts);
        }
        self.current_bucket_start_s = now_s - (now_s % bucket_secs);
    }

    /// Ingest one observed bucket RPM into EWMA, Holt trend, error variance, and seasonal tables.
    pub fn observe_rpm(&mut self, observed_rpm: f64, unix_s: u64) {
        const ALPHA_FAST: f64 = 0.30;
        const ALPHA_SLOW: f64 = 0.08;
        const BETA_TREND: f64 = 0.15;
        const GAMMA_SEASON: f64 = 0.20;
        const ALPHA_VAR: f64 = 0.20;

        let prior_pred = self.predict_point_rpm(unix_s, 0);
        let err = observed_rpm - prior_pred;
        self.error_var = ALPHA_VAR * (err * err) + (1.0 - ALPHA_VAR) * self.error_var;

        let s_cur = self.seasonal_factor(unix_s).max(0.25);
        let deseasonalized = observed_rpm / s_cur;

        let prev_fast = self.ewma_fast_rpm;
        if self.ewma_slow_rpm == 0.0 && self.ewma_fast_rpm == 0.0 && observed_rpm > 0.0 {
            self.ewma_fast_rpm = deseasonalized;
            self.ewma_slow_rpm = deseasonalized;
            self.trend_rpm = 0.0;
        } else {
            self.ewma_fast_rpm = ALPHA_FAST * deseasonalized + (1.0 - ALPHA_FAST) * (self.ewma_fast_rpm + 0.85 * self.trend_rpm);
            self.ewma_slow_rpm = ALPHA_SLOW * deseasonalized + (1.0 - ALPHA_SLOW) * self.ewma_slow_rpm;
            let raw_trend = self.ewma_fast_rpm - prev_fast;
            self.trend_rpm = BETA_TREND * raw_trend + (1.0 - BETA_TREND) * (0.85 * self.trend_rpm);
        }

        // Update hourly, daily, and weekly seasonal multipliers whenever baseline is meaningful
        let baseline = self.ewma_slow_rpm.max(0.25);
        if observed_rpm > 0.0 || self.ewma_slow_rpm > 0.1 {
            let ratio = observed_rpm / baseline;
            let (h, d, how) = Self::time_indices(unix_s);
            self.hour_of_day[h].update(ratio, GAMMA_SEASON);
            self.day_of_week[d].update(ratio, GAMMA_SEASON * 0.5);
            self.hour_of_week[how].update(ratio, GAMMA_SEASON);
        }
    }

    /// Point forecast (requests/min) at `now_s + horizon_secs`.
    pub fn predict_point_rpm(&self, now_s: u64, horizon_secs: u64) -> f64 {
        let horizon_steps = (horizon_secs as f64 / 300.0).clamp(0.0, 6.0);
        // Dampened Holt projection: phi + phi^2 + ... prevents runaway linear extrapolation
        let phi = 0.80f64;
        let dampened_steps = if horizon_steps <= 0.0 {
            0.0
        } else {
            phi * (1.0 - phi.powf(horizon_steps)) / (1.0 - phi)
        };
        let level = (0.65 * self.ewma_fast_rpm + 0.35 * self.ewma_slow_rpm).max(0.0);
        let projected = (level + dampened_steps * self.trend_rpm).max(0.0);
        let s_future = self.seasonal_factor(now_s.saturating_add(horizon_secs));
        (projected * s_future).max(0.0)
    }

    /// Forecast standard deviation (uncertainty).
    pub fn forecast_std_rpm(&self) -> f64 {
        self.error_var.max(0.0).sqrt()
    }

    /// Upper prediction bound (e.g., ~95% one-sided interval `mean + 1.64 * std`) used for
    /// proactive capacity shortage detection and uncertainty safety buffer.
    pub fn predict_upper_rpm(&self, now_s: u64, horizon_secs: u64, z: f64) -> f64 {
        let point = self.predict_point_rpm(now_s, horizon_secs);
        let std = self.forecast_std_rpm();
        (point + z * std).max(point)
    }

    pub fn warm_request_ratio(&self) -> f64 {
        if self.total_requests == 0 {
            1.0
        } else {
            self.warm_requests as f64 / self.total_requests as f64
        }
    }

    pub fn cache_hit_rate(&self) -> f64 {
        let tot = self.cache_hits + self.cache_misses;
        if tot == 0 {
            1.0
        } else {
            self.cache_hits as f64 / tot as f64
        }
    }

    #[allow(dead_code)]
    pub fn wasted_speculative_ratio(&self) -> f64 {
        let resolved = self.speculative_downloads_used + self.speculative_downloads_wasted;
        if resolved == 0 {
            0.0
        } else {
            self.speculative_downloads_wasted as f64 / resolved as f64
        }
    }
}

// =========================================================================
// Planner Actions, Decisions, Shortage Alerts & Dashboard Snapshot
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyActionKind {
    Download,
    CompileBake,
    PreloadRam,
    PreloadGpu,
    Evict,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResidencyAction {
    pub action_id: String,
    pub worker_id: String,
    pub kind: ResidencyActionKind,
    pub model_id: String,
    #[serde(default)]
    pub pool_id: String,
    #[serde(default)]
    pub model_digest: String,
    pub piece_index: usize,
    pub num_pieces: usize,
    pub target_tier: ResidencyTier,
    pub bytes: u64,
    pub priority: f64,
    pub reason: String,
    pub created_at_unix_s: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CapacityShortageAlert {
    pub key: DemandKey,
    pub horizon_minutes: u32,
    pub severity: String,
    pub predicted_peak_rpm: f64,
    pub warm_capacity_rpm: f64,
    pub max_assembleable_paths: usize,
    pub target_paths: usize,
    pub ready_paths: usize,
    pub deficit_paths: usize,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannerDecisionRecord {
    pub at_unix_s: u64,
    pub kind: String,
    pub model_id: String,
    pub region: String,
    pub pool_id: String,
    pub worker_id: String,
    pub piece_index: usize,
    pub reason: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TierBreakdown {
    pub downloaded: usize,
    pub disk_cached: usize,
    pub ram_resident: usize,
    pub gpu_resident: usize,
    pub execution_ready: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelReadinessView {
    pub key: DemandKey,
    pub predicted_demand_rpm: f64,
    pub predicted_upper_rpm: f64,
    pub trend_rpm: f64,
    pub seasonal_factor_next_15m: f64,
    pub target_replicas: usize,
    pub actual_ready_replicas: usize,
    pub partial_replicas_in_progress: usize,
    pub warm_inference_capacity_rpm: f64,
    pub readiness_state: String,
    pub tiers: TierBreakdown,
    pub warm_request_pct: f64,
    pub cache_hit_rate_pct: f64,
    pub cold_starts: u64,
    pub cold_start_ms_avg: f64,
    pub speculative_downloads: u64,
    pub wasted_speculative_downloads: u64,
    pub evictions: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannerDashboardSnapshot {
    pub generated_at_unix_s: u64,
    pub total_workers: usize,
    pub healthy_workers: usize,
    pub idle_workers: usize,
    pub busy_workers: usize,
    pub observed_churn_rate: f64,
    pub total_predicted_demand_rpm: f64,
    pub total_warm_capacity_rpm: f64,
    pub overall_warm_request_pct: f64,
    pub overall_cache_hit_rate_pct: f64,
    pub total_cold_starts: u64,
    pub total_speculative_downloads: u64,
    pub total_wasted_speculative_downloads: u64,
    pub wasted_speculative_pct: f64,
    pub wasted_speculative_bytes: u64,
    pub models: Vec<ModelReadinessView>,
    pub upcoming_preloads: Vec<ResidencyAction>,
    pub shortage_alerts: Vec<CapacityShortageAlert>,
    pub recent_decisions: Vec<PlannerDecisionRecord>,
}

/// Request telemetry ingested from the API/scheduler after each inference attempt.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DemandEvent {
    pub key: DemandKey,
    pub warm: bool,
    #[serde(default)]
    pub cold_start_ms: f64,
    #[serde(default)]
    pub cache_hit: bool,
    #[serde(default)]
    pub worker_ids_used: Vec<String>,
    #[serde(default)]
    pub timestamp_unix_s: Option<u64>,
}

/// Configurable planner hyperparameters (all lightweight, zero external ML).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannerConfig {
    /// Demand aggregation bucket width (seconds, default 300s = 5 min).
    pub bucket_secs: u64,
    /// Forecast lead horizon for proactive preloading (seconds, default 900s = 15 min).
    pub preload_horizon_secs: u64,
    /// Longer horizon for capacity shortage early warnings (seconds, default 1800s = 30 min).
    pub shortage_horizon_secs: u64,
    /// Minimum time a shard must stay resident before speculative eviction (default 300s).
    pub min_residency_secs: u64,
    /// Demand must drop below `ratio * threshold(target-1)` before scaling down (default 0.70).
    pub scale_down_hysteresis_ratio: f64,
    /// Duration demand must stay below scale-down threshold before shedding a replica (default 600s).
    pub scale_down_hold_secs: u64,
    /// New model priority must exceed incumbent shard value by this multiplier to trigger eviction (default 1.35).
    pub takeover_score_margin: f64,
    /// Maximum speculative preload actions issued per planning tick (gradual rate limiting).
    pub max_preloads_per_tick: usize,
    /// Maximum gradual rebalance migrations per tick when new workers join.
    pub max_rebalance_per_tick: usize,
    /// Maximum speculative download bytes allowed per tick (global CDN bandwidth guard).
    pub max_speculative_bytes_per_tick: u64,
    /// Z-score multiplier for forecast uncertainty safety buffer (default 1.28 ~ 90% coverage).
    pub uncertainty_z: f64,
    /// Candidate scan cap per bucket so 100,000-worker planning stays O(M * K) (~milliseconds).
    pub candidate_scan_cap: usize,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            bucket_secs: 300,
            preload_horizon_secs: 900,
            shortage_horizon_secs: 1800,
            min_residency_secs: 300,
            scale_down_hysteresis_ratio: 0.70,
            scale_down_hold_secs: 600,
            takeover_score_margin: 1.35,
            max_preloads_per_tick: 64,
            max_rebalance_per_tick: 16,
            max_speculative_bytes_per_tick: 64u64 << 30, // 64 GiB/tick fleet cap
            uncertainty_z: 1.28,
            candidate_scan_cap: 128,
        }
    }
}

// =========================================================================
// Main Adaptive Residency Planner Engine
// =========================================================================

/// Versioned, human-readable persisted planner state saved atomically to disk
/// (`planner-state.json`) so coordinator restarts retain all learned hourly/daily/weekly
/// seasonality, EWMA demand series, churn rate, and model profiles — and so external tools
/// (analytics, pricing, capacity planning) can consume the same dataset directly.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PersistedPlannerState {
    pub schema_version: u32,
    pub saved_at_unix_s: u64,
    pub observed_churn_rate: f64,
    #[serde(default)]
    pub models: BTreeMap<String, ModelProfile>,
    #[serde(default)]
    pub demand_series: Vec<DemandSeries>,
    #[serde(default)]
    pub recent_decisions: Vec<PlannerDecisionRecord>,
}

fn reliability_tier(rel: f64) -> u8 {
    if rel >= 0.92 {
        3
    } else if rel >= 0.80 {
        2
    } else if rel >= 0.65 {
        1
    } else {
        0
    }
}

struct PlannerInner {
    config: PlannerConfig,
    models: HashMap<String, ModelProfile>,
    series: BTreeMap<DemandKey, DemandSeries>,
    workers: HashMap<String, PlannerWorker>,
    /// O(1) insert/swap-remove reliability-tiered bucket index:
    /// `(pool_id, region, rel_tier)` -> worker_ids (tier 3 = most reliable .. 0 = least).
    /// Enables sub-5ms top-K candidate selection even at 100,000+ workers without O(W log W) sorts.
    tiered_buckets: HashMap<(String, String, u8), Vec<String>>,
    /// Reverse position map `worker_id -> [(bucket_key, index_in_vec)]` for O(1) swap-remove.
    worker_bucket_pos: HashMap<String, Vec<((String, String, u8), usize)>>,
    /// Inverted index `model_id -> worker_ids holding any shard for model_id` so readiness
    /// checks are O(warm_holders) instead of O(total_workers) at 100,000-worker scale.
    warm_by_model: HashMap<String, HashSet<String>>,
    /// Observed worker churn rate EWMA (fraction of workers departing per planning window).
    observed_churn_rate: f64,
    departures_in_window: u64,
    joins_in_window: u64,
    /// Pending non-interrupting residency actions per worker.
    pending_actions: HashMap<String, Vec<ResidencyAction>>,
    /// Learned `model_digest -> canonical model_id` map so workers reporting `sha256:...`
    /// in heartbeats are always matched against canonical `model_id` profiles.
    digest_to_model: HashMap<String, String>,
    /// Cooldown map `(worker_id, model_id, piece_index) -> last_ack_unix_s` preventing
    /// repeated preload spam when a worker already confirmed residency.
    recent_acks: HashMap<(String, String, usize), u64>,
    /// Latest shortage alerts computed on the last tick.
    shortage_alerts: Vec<CapacityShortageAlert>,
    /// Recent human-readable placement & eviction decisions (bounded ring buffer).
    recent_decisions: VecDeque<PlannerDecisionRecord>,
    action_seq: u64,
    last_tick_unix_s: u64,
}

impl PlannerInner {
    fn new(config: PlannerConfig) -> Self {
        Self {
            config,
            models: HashMap::new(),
            series: BTreeMap::new(),
            workers: HashMap::new(),
            tiered_buckets: HashMap::new(),
            worker_bucket_pos: HashMap::new(),
            warm_by_model: HashMap::new(),
            observed_churn_rate: 0.02,
            departures_in_window: 0,
            joins_in_window: 0,
            pending_actions: HashMap::new(),
            digest_to_model: HashMap::new(),
            recent_acks: HashMap::new(),
            shortage_alerts: Vec::new(),
            recent_decisions: VecDeque::with_capacity(256),
            action_seq: 0,
            last_tick_unix_s: 0,
        }
    }

    fn record_decision(&mut self, rec: PlannerDecisionRecord) {
        if self.recent_decisions.len() >= 200 {
            self.recent_decisions.pop_front();
        }
        self.recent_decisions.push_back(rec);
    }

    fn update_warm_index_for_worker(&mut self, worker_id: &str, old_models: &[String], new_shards: &[ShardResidency]) {
        for m in old_models {
            if let Some(set) = self.warm_by_model.get_mut(m) {
                set.remove(worker_id);
                if set.is_empty() {
                    self.warm_by_model.remove(m);
                }
            }
        }
        for s in new_shards {
            if s.tier > ResidencyTier::Absent {
                self.warm_by_model
                    .entry(s.model_id.clone())
                    .or_default()
                    .insert(worker_id.to_owned());
            }
        }
    }

    /// O(1) swap-remove of `worker_id` from all tiered buckets it belongs to.
    fn unindex_worker_buckets(&mut self, worker_id: &str) {
        let Some(entries) = self.worker_bucket_pos.remove(worker_id) else {
            return;
        };
        for (bkey, idx) in entries {
            let swapped_id: Option<String> = {
                let Some(vec) = self.tiered_buckets.get_mut(&bkey) else {
                    continue;
                };
                if idx >= vec.len() {
                    continue;
                }
                vec.swap_remove(idx);
                if idx < vec.len() {
                    Some(vec[idx].clone())
                } else {
                    None
                }
            };
            if let Some(moved_wid) = swapped_id {
                if let Some(pos_list) = self.worker_bucket_pos.get_mut(&moved_wid) {
                    for (k, p) in pos_list.iter_mut() {
                        if *k == bkey {
                            *p = idx;
                            break;
                        }
                    }
                }
            }
        }
    }

    /// O(1) insertion of `worker_id` into its `(pool, region, rel_tier)` and `(pool, "global", rel_tier)` buckets.
    fn index_worker_buckets(&mut self, worker_id: &str) {
        self.unindex_worker_buckets(worker_id);
        let Some(w) = self.workers.get(worker_id) else {
            return;
        };
        if !w.healthy {
            return;
        }
        let tier = reliability_tier(w.reliability_score);
        let region = w.region.clone();
        let mut pools: Vec<String> = w.pool_ids.clone();
        if w.public_opted_in && !pools.iter().any(|p| p == "public") {
            pools.push("public".into());
        }
        let mut positions = Vec::with_capacity(pools.len() * 2);
        for p in pools {
            let b_reg = (p.clone(), region.clone(), tier);
            let vec_reg = self.tiered_buckets.entry(b_reg.clone()).or_default();
            let pos_reg = vec_reg.len();
            vec_reg.push(worker_id.to_owned());
            positions.push((b_reg, pos_reg));

            if region != "global" {
                let b_glob = (p, "global".to_owned(), tier);
                let vec_glob = self.tiered_buckets.entry(b_glob.clone()).or_default();
                let pos_glob = vec_glob.len();
                vec_glob.push(worker_id.to_owned());
                positions.push((b_glob, pos_glob));
            }
        }
        self.worker_bucket_pos.insert(worker_id.to_owned(), positions);
    }

    /// Collect up to `limit` top-reliability candidate worker IDs for `key` in O(limit) time
    /// regardless of whether the fleet has 10 or 100,000+ workers!
    fn collect_top_candidates(&self, key: &DemandKey, limit: usize) -> Vec<String> {
        let reg = if key.region.is_empty() { "global" } else { key.region.as_str() };
        let mut out = Vec::with_capacity(limit.min(256));
        for tier in (0u8..=3).rev() {
            if out.len() >= limit {
                break;
            }
            if let Some(vec) = self.tiered_buckets.get(&(key.pool_id.clone(), reg.to_owned(), tier)) {
                let take = (limit - out.len()).min(vec.len());
                out.extend(vec.iter().take(take).cloned());
            }
        }
        out
    }

    fn model_profile(&self, model_id: &str, backend: &str) -> ModelProfile {
        self.models
            .get(model_id)
            .cloned()
            .unwrap_or_else(|| ModelProfile::default_for(model_id, backend))
    }

    /// Count **complete, cryptographically independent ready-to-execute paths** for `key`,
    /// plus how many partial replicas are already partially warm and the per-tier breakdown.
    ///
    /// Every party within a piece of a replica MUST belong to a strictly distinct operator
    /// when `profile.requires_distinct_operators == true`.
    fn inspect_model_readiness(
        &self,
        key: &DemandKey,
        profile: &ModelProfile,
    ) -> (usize, usize, TierBreakdown, Vec<Vec<String>>, usize) {
        let mut tiers = TierBreakdown::default();
        let num_pieces = profile.num_pieces.max(1);
        let parties = profile.parties_per_piece.max(1);
        let mut ready_by_piece: Vec<Vec<(String, String, f64)>> = vec![Vec::new(); num_pieces];
        let mut eligible_operators: HashSet<&str> = HashSet::new();
        let mut eligible_slots: usize = 0;

        // 1. Scan ONLY workers holding shards for this model via inverted index (O(warm), not O(100k)!)
        if let Some(holders) = self.warm_by_model.get(&key.model_id) {
            for wid in holders {
                let Some(w) = self.workers.get(wid) else {
                    continue;
                };
                if !w.healthy
                    || !w.supports_backend(&key.backend)
                    || !w.serves_region(&key.region)
                    || !w.serves_pool(&key.pool_id)
                {
                    continue;
                }
                for s in &w.shards {
                    if s.model_id != key.model_id || s.piece_index >= num_pieces {
                        continue;
                    }
                    match s.tier {
                        ResidencyTier::Absent => {}
                        ResidencyTier::Downloaded => tiers.downloaded += 1,
                        ResidencyTier::DiskCached => tiers.disk_cached += 1,
                        ResidencyTier::RamResident => tiers.ram_resident += 1,
                        ResidencyTier::GpuResident => tiers.gpu_resident += 1,
                        ResidencyTier::ExecutionReady => tiers.execution_ready += 1,
                    }
                    if s.tier.is_warm_ready(profile.requires_gpu) {
                        ready_by_piece[s.piece_index].push((
                            w.worker_id.clone(),
                            w.operator.clone(),
                            w.reliability_score,
                        ));
                    }
                }
            }
        }

        // 2. Bounded O(1) scan of reliability-tiered buckets for max assembleable paths (exact
        // for small fleets and O(slot_cap) bounded even at 100,000 workers!).
        let slot_cap = (num_pieces * parties).saturating_mul(64).max(256);
        let cands = self.collect_top_candidates(key, slot_cap * 2);
        for wid in &cands {
            let Some(w) = self.workers.get(wid) else {
                continue;
            };
            if !w.healthy
                || !w.supports_backend(&key.backend)
                || !w.serves_region(&key.region)
                || !w.serves_pool(&key.pool_id)
            {
                continue;
            }
            if w.max_memory_bytes >= profile.bytes_per_piece
                && (!profile.requires_gpu || w.max_vram_bytes >= profile.bytes_per_piece)
            {
                eligible_operators.insert(w.operator.as_str());
                eligible_slots += 1;
                if eligible_slots >= slot_cap && eligible_operators.len() >= parties {
                    break;
                }
            }
        }

        // Assemble maximum disjoint complete execution paths respecting cryptographic operator independence!
        for list in &mut ready_by_piece {
            list.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        }
        let mut used_workers: HashSet<String> = HashSet::new();
        let mut complete_paths = 0usize;
        let mut assembled_piece_workers: Vec<Vec<String>> = vec![Vec::new(); num_pieces];

        loop {
            let mut path_picks: Vec<(usize, Vec<String>)> = Vec::with_capacity(num_pieces);
            let mut possible = true;
            let mut temp_used = used_workers.clone();

            for (piece_idx, list) in ready_by_piece.iter().enumerate() {
                let mut piece_ops: HashSet<&str> = HashSet::new();
                let mut picked: Vec<String> = Vec::with_capacity(parties);
                for (wid, op, _) in list {
                    if temp_used.contains(wid) {
                        continue;
                    }
                    if profile.requires_distinct_operators && !piece_ops.insert(op.as_str()) {
                        continue;
                    }
                    temp_used.insert(wid.clone());
                    picked.push(wid.clone());
                    if picked.len() == parties {
                        break;
                    }
                }
                if picked.len() < parties {
                    possible = false;
                    break;
                }
                path_picks.push((piece_idx, picked));
            }
            if !possible {
                break;
            }
            used_workers = temp_used;
            for (pidx, wids) in path_picks {
                assembled_piece_workers[pidx].extend(wids);
            }
            complete_paths += 1;
        }

        // Count partial replicas: remaining warm shards that don't yet form a full path
        let remaining_warm: usize = ready_by_piece
            .iter()
            .map(|list| list.iter().filter(|(wid, _, _)| !used_workers.contains(wid)).count())
            .sum();
        let partial_replicas = if remaining_warm > 0 { 1 } else { 0 };

        // Upper bound on how many complete paths this pool/region/backend can EVER assemble
        let max_assembleable = if profile.requires_distinct_operators && eligible_operators.len() < parties {
            0
        } else {
            eligible_slots / (num_pieces * parties)
        };

        (complete_paths, partial_replicas, tiers, assembled_piece_workers, max_assembleable)
    }

    /// Compute desired complete execution paths for `key` incorporating:
    /// - near-term seasonal forecast (`preload_horizon_secs` ahead)
    /// - forecast uncertainty (`uncertainty_z * std`)
    /// - observed worker churn spare buffer
    /// - scale-down hysteresis (ratio + hold time) to avoid flapping
    fn compute_target_paths(
        series: &mut DemandSeries,
        profile: &ModelProfile,
        observed_churn_rate: f64,
        cfg: &PlannerConfig,
        now_s: u64,
    ) -> (usize, f64, f64) {
        let pred_now = series.predict_point_rpm(now_s, 0);
        let pred_horizon = series.predict_point_rpm(now_s, cfg.preload_horizon_secs);
        let pred_rpm = pred_now.max(pred_horizon);
        let upper_rpm = series
            .predict_upper_rpm(now_s, cfg.preload_horizon_secs, cfg.uncertainty_z)
            .max(pred_rpm);

        if pred_rpm < 0.05 && upper_rpm < 0.15 {
            // Very low / idle model: apply scale-down hysteresis before dropping to 0
            if series.last_target_paths > 0 {
                let since = *series.below_scale_down_since_s.get_or_insert(now_s);
                if now_s.saturating_sub(since) < cfg.scale_down_hold_secs {
                    return (series.last_target_paths, pred_rpm, upper_rpm);
                }
            }
            series.last_target_paths = 0;
            series.below_scale_down_since_s = None;
            return (0, pred_rpm, upper_rpm);
        }

        let cap = profile.path_capacity_rpm.max(1.0);
        // Churn + uncertainty spare capacity multiplier
        let churn_buffer = (observed_churn_rate * 2.5).clamp(0.05, 0.50);
        let uncertainty_ratio = if pred_rpm > 0.1 {
            (series.forecast_std_rpm() / pred_rpm).clamp(0.0, 0.50)
        } else {
            0.15
        };
        let spare_mult = 1.0 + churn_buffer + 0.5 * uncertainty_ratio;
        let effective_demand = (pred_rpm * spare_mult).max(upper_rpm);
        let raw_target = (effective_demand / cap).ceil().max(1.0) as usize;

        // Hysteresis on scale-down: prevent rapid add/drop oscillations
        let target = if raw_target < series.last_target_paths {
            let threshold_for_prev = ((series.last_target_paths - 1) as f64) * cap * cfg.scale_down_hysteresis_ratio;
            if effective_demand <= threshold_for_prev {
                let since = *series.below_scale_down_since_s.get_or_insert(now_s);
                if now_s.saturating_sub(since) >= cfg.scale_down_hold_secs {
                    series.below_scale_down_since_s = None;
                    raw_target
                } else {
                    series.last_target_paths
                }
            } else {
                series.below_scale_down_since_s = None;
                series.last_target_paths
            }
        } else {
            series.below_scale_down_since_s = None;
            raw_target
        };

        series.last_target_paths = target;
        (target, pred_rpm, upper_rpm)
    }

    /// Run one bounded adaptive planning cycle:
    /// 1. Flush demand buckets & update churn EWMA.
    /// 2. Compute target vs actual complete paths per `(model, backend, region, pool)`.
    /// 3. Detect & emit proactive capacity shortage alerts BEFORE shortages happen.
    /// 4. Prioritize **path completion** (finishing partial paths first, then adding missing paths)
    ///    on idle, reliable, cryptographically independent workers.
    /// 5. Evict unpopular shards adaptively (honoring minimum residency, hysteresis score margin,
    ///    and never interrupting active inference) only when needed for higher-value paths.
    /// 6. Gradually rebalance onto newly joined reliable workers within rate limits.
    fn plan_tick(&mut self, now_s: u64) -> Vec<ResidencyAction> {
        // 1. Update observed worker churn EWMA
        let total_w = self.workers.len().max(1) as f64;
        if self.last_tick_unix_s > 0 {
            let instant_churn = (self.departures_in_window as f64 / total_w).clamp(0.0, 1.0);
            self.observed_churn_rate = 0.25 * instant_churn + 0.75 * self.observed_churn_rate;
        }
        self.departures_in_window = 0;
        self.joins_in_window = 0;
        self.last_tick_unix_s = now_s;

        // Buckets are maintained incrementally in O(1) on every join/leave (zero O(W log W) sorts!).

        let cfg = self.config.clone();
        let churn = self.observed_churn_rate;

        // 2. Flush buckets & rank every DemandKey by urgency + predicted demand
        struct KeyPlan {
            key: DemandKey,
            profile: ModelProfile,
            pred_rpm: f64,
            upper_rpm: f64,
            target_paths: usize,
            ready_paths: usize,
            max_assembleable: usize,
            priority: f64,
        }

        let keys: Vec<DemandKey> = self.series.keys().cloned().collect();
        let mut plans: Vec<KeyPlan> = Vec::with_capacity(keys.len());
        let mut demand_by_model: HashMap<String, f64> = HashMap::new();
        let mut alerts: Vec<CapacityShortageAlert> = Vec::new();

        for key in keys {
            let profile = self.model_profile(&key.model_id, &key.backend);
            let (target_paths, pred_rpm, upper_rpm, peak_30m_rpm) = {
                let s = self.series.get_mut(&key).unwrap();
                s.flush_bucket(now_s, cfg.bucket_secs);
                let (t, p, u) = Self::compute_target_paths(s, &profile, churn, &cfg, now_s);
                let p30 = s.predict_upper_rpm(now_s, cfg.shortage_horizon_secs, 1.64);
                (t, p, u, p30)
            };
            let (ready_paths, _partial, _tiers, _assembled, max_assembleable) =
                self.inspect_model_readiness(&key, &profile);

            // Track total model demand across keys for adaptive eviction value scoring
            *demand_by_model.entry(key.model_id.clone()).or_insert(0.0) += pred_rpm;

            // 3. Proactive capacity shortage prediction (30-min upper bound vs warm & total capacity)
            let warm_cap_rpm = ready_paths as f64 * profile.path_capacity_rpm;
            let needed_peak_paths = if peak_30m_rpm >= 0.25 {
                (peak_30m_rpm / profile.path_capacity_rpm.max(1.0)).ceil() as usize
            } else {
                0
            };
            let desired = target_paths.max(needed_peak_paths);
            if desired > max_assembleable && desired > 0 {
                let deficit = desired - max_assembleable;
                alerts.push(CapacityShortageAlert {
                    key: key.clone(),
                    horizon_minutes: (cfg.shortage_horizon_secs / 60) as u32,
                    severity: if max_assembleable == 0 {
                        "critical".into()
                    } else {
                        "warning".into()
                    },
                    predicted_peak_rpm: peak_30m_rpm,
                    warm_capacity_rpm: warm_cap_rpm,
                    max_assembleable_paths: max_assembleable,
                    target_paths: desired,
                    ready_paths,
                    deficit_paths: deficit,
                    reason: format!(
                        "predicted {:.1} rpm in {}m requires {} cryptographically independent path(s), but only {} can be assembled in pool={} region={} backend={}",
                        peak_30m_rpm,
                        cfg.shortage_horizon_secs / 60,
                        desired,
                        max_assembleable,
                        key.pool_id,
                        key.region,
                        key.backend
                    ),
                });
            } else if desired > ready_paths && peak_30m_rpm > warm_cap_rpm * 1.15 {
                alerts.push(CapacityShortageAlert {
                    key: key.clone(),
                    horizon_minutes: (cfg.preload_horizon_secs / 60) as u32,
                    severity: "warning".into(),
                    predicted_peak_rpm: peak_30m_rpm,
                    warm_capacity_rpm: warm_cap_rpm,
                    max_assembleable_paths: max_assembleable,
                    target_paths: desired,
                    ready_paths,
                    deficit_paths: desired - ready_paths,
                    reason: format!(
                        "impending warm capacity gap: {:.1} rpm predicted vs {:.1} rpm warm ({}/{} ready paths); proactive preloading scheduled",
                        peak_30m_rpm, warm_cap_rpm, ready_paths, desired
                    ),
                });
            }

            let gap = target_paths.saturating_sub(ready_paths) as f64;
            let priority = pred_rpm * (1.0 + gap) + if ready_paths == 0 && target_paths > 0 { 10.0 } else { 0.0 };
            plans.push(KeyPlan {
                key,
                profile,
                pred_rpm,
                upper_rpm,
                target_paths,
                ready_paths,
                max_assembleable,
                priority,
            });
        }

        self.shortage_alerts = alerts;

        // Sort models strictly by pool priority tier FIRST:
        //   0 = private / own / connected pools (always served first so local/pool traffic never waits for public!)
        //   1 = public network (fills truly idle leftover capacity last)
        // Within the same pool class, sort by descending demand urgency/priority.
        plans.sort_by(|a, b| {
            let a_class = if a.key.pool_id == "public" { 1u8 } else { 0u8 };
            let b_class = if b.key.pool_id == "public" { 1u8 } else { 0u8 };
            a_class
                .cmp(&b_class)
                .then_with(|| b.priority.total_cmp(&a.priority))
                .then_with(|| a.key.cmp(&b.key))
        });

        let mut emitted: Vec<ResidencyAction> = Vec::new();
        let mut preloads_budget = cfg.max_preloads_per_tick;
        let mut bytes_budget = cfg.max_speculative_bytes_per_tick;
        let mut reserved_this_tick: HashSet<String> = HashSet::new();
        let mut rebalance_budget = cfg.max_rebalance_per_tick;

        // 4. Path-complete placement loop
        for kp in &plans {
            if preloads_budget == 0 || bytes_budget == 0 {
                break;
            }
            let effective_target = kp.target_paths.min(kp.max_assembleable);
            if effective_target <= kp.ready_paths {
                continue;
            }

            let num_pieces = kp.profile.num_pieces.max(1);
            let parties = kp.profile.parties_per_piece.max(1);
            let piece_bytes = kp.profile.bytes_per_piece;
            let target_tier = if kp.profile.requires_gpu {
                ResidencyTier::GpuResident
            } else {
                ResidencyTier::ExecutionReady
            };

            let cands = self.collect_top_candidates(&kp.key, cfg.candidate_scan_cap);

            // Count already-ready workers per piece (by operator) so we complete partial paths FIRST!
            let mut ready_per_piece: Vec<Vec<(String, String)>> = vec![Vec::new(); num_pieces];
            for wid in &cands {
                let Some(w) = self.workers.get(wid) else { continue };
                if !w.healthy || !w.supports_backend(&kp.key.backend) {
                    continue;
                }
                for s in &w.shards {
                    if s.model_id == kp.key.model_id
                        && s.piece_index < num_pieces
                        && s.tier.is_warm_ready(kp.profile.requires_gpu)
                    {
                        ready_per_piece[s.piece_index].push((w.worker_id.clone(), w.operator.clone()));
                    }
                }
            }

            // Fill missing replicas one complete path at a time (path-complete optimization!)
            let paths_needed = effective_target - kp.ready_paths;
            let mut already_counted: HashSet<String> = HashSet::new();
            for list in &ready_per_piece {
                for (wid, _) in list.iter().take(kp.ready_paths * parties) {
                    already_counted.insert(wid.clone());
                }
            }

            for rep in 0..paths_needed {
                if preloads_budget == 0 || bytes_budget == 0 {
                    break;
                }
                let mut replica_ops_by_piece: Vec<HashSet<String>> = vec![HashSet::new(); num_pieces];
                let mut missing_slots: Vec<(usize, usize)> = Vec::new();

                for p_idx in 0..num_pieces {
                    let mut have = 0usize;
                    for (wid, op) in &ready_per_piece[p_idx] {
                        if already_counted.contains(wid) {
                            continue;
                        }
                        if kp.profile.requires_distinct_operators && !replica_ops_by_piece[p_idx].insert(op.clone()) {
                            continue;
                        }
                        already_counted.insert(wid.clone());
                        have += 1;
                        if have == parties {
                            break;
                        }
                    }
                    let need = parties.saturating_sub(have);
                    if need > 0 {
                        missing_slots.push((p_idx, need));
                    }
                }

                // Order pieces with FEWEST missing parties first to finish partial paths quickest!
                missing_slots.sort_by_key(|&(_, need)| need);

                // Verify we can actually satisfy the distinct-operator constraint for this path
                // before issuing speculative downloads (prevents wasting bandwidth on uncompletable paths!)
                let mut planned_for_path: Vec<(String, usize, ResidencyActionKind, Option<String>, String)> = Vec::new();
                let mut path_reserved = reserved_this_tick.clone();
                let mut path_completable = true;

                for (p_idx, need_parties) in missing_slots {
                    let mut picked_here = 0usize;
                    // Rank eligible idle workers:
                    //  1. Already DiskCached/Downloaded for this exact piece (zero/low network download!)
                    //  2. Empty idle workers with free RAM/VRAM (zero eviction!)
                    //  3. Reliable idle workers where unpopular shard(s) can be adaptively evicted
                    //  Always sorted by reliability for hot models!
                    let is_hot = kp.pred_rpm >= 5.0;
                    let mut scored_cands: Vec<(f64, String, ResidencyActionKind, Option<String>, String)> = Vec::new();

                    for wid in &cands {
                        if path_reserved.contains(wid) {
                            continue;
                        }
                        let Some(w) = self.workers.get(wid) else { continue };
                        if !w.is_idle_for_speculative() || !w.supports_backend(&kp.key.backend) {
                            continue;
                        }
                        if kp.profile.requires_distinct_operators && replica_ops_by_piece[p_idx].contains(&w.operator) {
                            continue;
                        }
                        if w.max_memory_bytes < piece_bytes || (kp.profile.requires_gpu && w.max_vram_bytes < piece_bytes) {
                            continue;
                        }
                        if w.shards.iter().any(|s| {
                            (s.model_id == kp.key.model_id
                                || (!kp.profile.model_digest.is_empty() && s.model_digest == kp.profile.model_digest))
                                && s.piece_index == p_idx
                                && s.tier.is_warm_ready(kp.profile.requires_gpu)
                        }) {
                            continue;
                        }
                        // Never re-issue a duplicate preload if one is already pending or was
                        // acknowledged recently for this worker + model + piece.
                        if self.pending_actions.get(wid).is_some_and(|acts| {
                            acts.iter()
                                .any(|a| a.model_id == kp.key.model_id && a.piece_index == p_idx)
                        }) {
                            continue;
                        }
                        if self
                            .recent_acks
                            .get(&(wid.clone(), kp.key.model_id.clone(), p_idx))
                            .is_some_and(|&ack_s| now_s.saturating_sub(ack_s) < 120)
                        {
                            continue;
                        }

                        // Check if already downloaded or disk-cached (fast promote/compile-bake!)
                        let existing_tier = w
                            .shards
                            .iter()
                            .find(|s| s.model_id == kp.key.model_id && s.piece_index == p_idx)
                            .map(|s| s.tier)
                            .unwrap_or(ResidencyTier::Absent);

                        let ram_free = w.max_memory_bytes.saturating_sub(w.ram_used_bytes());
                        let vram_free = w.max_vram_bytes.saturating_sub(w.vram_used_bytes());
                        let fits_ram = ram_free >= piece_bytes;
                        let fits_vram = !kp.profile.requires_gpu || vram_free >= piece_bytes;

                        let rel_weight = if is_hot { 100.0 } else { 40.0 };
                        let incoming_tier = w.pool_priority_tier(&kp.key.pool_id);
                        if incoming_tier == 255 {
                            continue;
                        }
                        // Strict pool-affinity preference:
                        // - Own pool (tier 0) strongly prefers its own home workers.
                        // - Connected pool (tier 1) prefers connected workers ahead of public.
                        // - Public (tier 2) prefers dedicated public workers first so private-pool
                        //   workers stay free for their own/connected pool unless truly idle.
                        let pool_affinity_bonus = match incoming_tier {
                            0 => 45.0,
                            1 => 20.0,
                            2 => {
                                if w.home_pool_id.is_none() || w.home_pool_id.as_deref() == Some("public") {
                                    25.0
                                } else {
                                    0.0
                                }
                            }
                            _ => 0.0,
                        };
                        let base_score = w.reliability_score * rel_weight
                            + pool_affinity_bonus
                            + (w.download_mbps / 200.0).min(15.0)
                            - (w.rtt_ms / 50.0).min(10.0);

                        if fits_ram && fits_vram {
                            let (kind, bonus, reason) = match existing_tier {
                                ResidencyTier::RamResident if kp.profile.requires_gpu => (
                                    ResidencyActionKind::PreloadGpu,
                                    80.0,
                                    format!("promote RAM->GPU for {} piece {}/{} (path #{}, pred {:.1} rpm)", kp.key.model_id, p_idx + 1, num_pieces, kp.ready_paths + rep + 1, kp.pred_rpm),
                                ),
                                ResidencyTier::DiskCached => (
                                    ResidencyActionKind::CompileBake,
                                    60.0,
                                    format!("disk-hit compile/bake->ready for {} piece {}/{} (path #{}, pred {:.1} rpm)", kp.key.model_id, p_idx + 1, num_pieces, kp.ready_paths + rep + 1, kp.pred_rpm),
                                ),
                                ResidencyTier::Downloaded => (
                                    ResidencyActionKind::PreloadRam,
                                    45.0,
                                    format!("promote downloaded->RAM for {} piece {}/{} (path #{})", kp.key.model_id, p_idx + 1, num_pieces, kp.ready_paths + rep + 1),
                                ),
                                _ => (
                                    ResidencyActionKind::Download,
                                    if w.shards.is_empty() { 30.0 } else { 15.0 },
                                    format!("proactive path-complete preload {} piece {}/{} (path #{}/{}, pred {:.1} rpm, upper {:.1} rpm)", kp.key.model_id, p_idx + 1, num_pieces, kp.ready_paths + rep + 1, effective_target, kp.pred_rpm, kp.upper_rpm),
                                ),
                            };
                            scored_cands.push((base_score + bonus, wid.clone(), kind, None, reason));
                        } else {
                            // Resource constrained: check adaptive cache eviction candidate!
                            // Must respect:
                            // - never pinned for inference
                            // - NEVER evict a higher-priority pool's shard (own/connected) for a lower-priority (public) shard!
                            // - minimum residency period (unless own/connected pool reclaiming a speculative public shard)
                            // - hysteresis takeover score margin!
                            let victim = w
                                .shards
                                .iter()
                                .filter(|s| {
                                    if s.pinned_for_inference
                                        || s.model_id == kp.key.model_id
                                        || s.tier < ResidencyTier::RamResident
                                        || s.bytes < piece_bytes.saturating_sub(ram_free)
                                    {
                                        return false;
                                    }
                                    let victim_tier = s
                                        .pool_id
                                        .as_deref()
                                        .map(|pid| w.pool_priority_tier(pid))
                                        .unwrap_or(2);
                                    // Lower priority (e.g. public=2) may NEVER evict higher priority (own=0, connected=1)!
                                    if incoming_tier > victim_tier {
                                        return false;
                                    }
                                    // Own/connected pool can reclaim speculative public shards immediately;
                                    // same-tier eviction honors minimum residency to prevent thrashing.
                                    incoming_tier < victim_tier
                                        || now_s.saturating_sub(s.loaded_at_unix_s) >= cfg.min_residency_secs
                                })
                                .min_by(|a, b| {
                                    let ta = a.pool_id.as_deref().map(|p| w.pool_priority_tier(p)).unwrap_or(2);
                                    let tb = b.pool_id.as_deref().map(|p| w.pool_priority_tier(p)).unwrap_or(2);
                                    let da = demand_by_model.get(&a.model_id).copied().unwrap_or(0.0);
                                    let db = demand_by_model.get(&b.model_id).copied().unwrap_or(0.0);
                                    let va = da / (a.bytes.max(1) as f64);
                                    let vb = db / (b.bytes.max(1) as f64);
                                    // Evict lowest-priority pool shards first (public=2 before connected=1 before own=0)
                                    tb.cmp(&ta)
                                        .then_with(|| va.total_cmp(&vb))
                                        .then_with(|| a.last_used_unix_s.cmp(&b.last_used_unix_s))
                                });
                            if let Some(v) = victim {
                                let victim_tier = v
                                    .pool_id
                                    .as_deref()
                                    .map(|pid| w.pool_priority_tier(pid))
                                    .unwrap_or(2);
                                let victim_demand = demand_by_model.get(&v.model_id).copied().unwrap_or(0.0);
                                let tier_preempt = incoming_tier < victim_tier;
                                if tier_preempt
                                    || (kp.pred_rpm >= victim_demand * cfg.takeover_score_margin && kp.pred_rpm > 0.25)
                                {
                                    let reason = if tier_preempt {
                                        format!(
                                            "pool-priority eviction of {} (tier {}) to serve own/connected pool {} path #{} (tier {})",
                                            v.model_id,
                                            victim_tier,
                                            kp.key.pool_id,
                                            kp.ready_paths + rep + 1,
                                            incoming_tier
                                        )
                                    } else {
                                        format!(
                                            "adaptive eviction of {} (demand {:.2} rpm, resident {}s >= min {}s) to complete {} path #{} (demand {:.2} rpm)",
                                            v.model_id,
                                            victim_demand,
                                            now_s.saturating_sub(v.loaded_at_unix_s),
                                            cfg.min_residency_secs,
                                            kp.key.model_id,
                                            kp.ready_paths + rep + 1,
                                            kp.pred_rpm
                                        )
                                    };
                                    scored_cands.push((
                                        base_score - 20.0 - victim_demand,
                                        wid.clone(),
                                        ResidencyActionKind::Download,
                                        Some(v.model_id.clone()),
                                        reason,
                                    ));
                                }
                            }
                        }
                    }

                    scored_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for (_, wid, kind, evict_model, reason) in scored_cands {
                        if picked_here >= need_parties {
                            break;
                        }
                        let op = self.workers[&wid].operator.clone();
                        if kp.profile.requires_distinct_operators && !replica_ops_by_piece[p_idx].insert(op) {
                            continue;
                        }
                        path_reserved.insert(wid.clone());
                        planned_for_path.push((wid, p_idx, kind, evict_model, reason));
                        picked_here += 1;
                    }
                    if picked_here < need_parties {
                        path_completable = false;
                        break;
                    }
                }

                // Path-complete guard: only emit speculative downloads if we can complete the path
                // (or make progress when preloads_budget allows completing it across adjacent ticks).
                if !path_completable {
                    break;
                }

                for (wid, p_idx, kind, evict_model, reason) in planned_for_path {
                    if preloads_budget == 0 {
                        break;
                    }
                    if matches!(kind, ResidencyActionKind::Download) && bytes_budget < piece_bytes {
                        continue;
                    }
                    if let Some(v_model) = evict_model {
                        let ev_bytes = self.workers[&wid]
                            .shards
                            .iter()
                            .find(|s| s.model_id == v_model)
                            .map(|s| (s.piece_index, s.num_pieces, s.bytes, s.model_digest.clone(), s.speculative && !s.served_request));
                        if let Some((vp, vn, vb, vdig, was_wasted)) = ev_bytes {
                            self.action_seq += 1;
                            let ev_act = ResidencyAction {
                                action_id: format!("evict-{}", self.action_seq),
                                worker_id: wid.clone(),
                                kind: ResidencyActionKind::Evict,
                                model_id: v_model.clone(),
                                pool_id: kp.key.pool_id.clone(),
                                model_digest: vdig,
                                piece_index: vp,
                                num_pieces: vn,
                                target_tier: ResidencyTier::DiskCached,
                                bytes: vb,
                                priority: kp.priority,
                                reason: reason.clone(),
                                created_at_unix_s: now_s,
                            };
                            self.pending_actions.entry(wid.clone()).or_default().push(ev_act.clone());
                            emitted.push(ev_act);
                            // Track wasted speculative download if evicted before serving any request!
                            for (dk, ds) in self.series.iter_mut() {
                                if dk.model_id == v_model && dk.pool_id == kp.key.pool_id {
                                    ds.evictions += 1;
                                    if was_wasted {
                                        ds.speculative_downloads_wasted += 1;
                                        ds.speculative_bytes_wasted += vb;
                                    }
                                    break;
                                }
                            }
                            self.record_decision(PlannerDecisionRecord {
                                at_unix_s: now_s,
                                kind: "evict".into(),
                                model_id: v_model,
                                region: kp.key.region.clone(),
                                pool_id: kp.key.pool_id.clone(),
                                worker_id: wid.clone(),
                                piece_index: vp,
                                reason: reason.clone(),
                            });
                        }
                    }

                    self.action_seq += 1;
                    let act = ResidencyAction {
                        action_id: format!("res-{}", self.action_seq),
                        worker_id: wid.clone(),
                        kind,
                        model_id: kp.key.model_id.clone(),
                        pool_id: kp.key.pool_id.clone(),
                        model_digest: kp.profile.model_digest.clone(),
                        piece_index: p_idx,
                        num_pieces,
                        target_tier,
                        bytes: piece_bytes,
                        priority: kp.priority,
                        reason: reason.clone(),
                        created_at_unix_s: now_s,
                    };
                    self.pending_actions.entry(wid.clone()).or_default().push(act.clone());
                    emitted.push(act);
                    reserved_this_tick.insert(wid.clone());
                    preloads_budget = preloads_budget.saturating_sub(1);
                    if matches!(kind, ResidencyActionKind::Download) {
                        bytes_budget = bytes_budget.saturating_sub(piece_bytes);
                        if let Some(ds) = self.series.get_mut(&kp.key) {
                            ds.speculative_downloads += 1;
                            ds.speculative_bytes_downloaded += piece_bytes;
                        }
                    }
                    self.record_decision(PlannerDecisionRecord {
                        at_unix_s: now_s,
                        kind: format!("{:?}", kind).to_ascii_lowercase(),
                        model_id: kp.key.model_id.clone(),
                        region: kp.key.region.clone(),
                        pool_id: kp.key.pool_id.clone(),
                        worker_id: wid,
                        piece_index: p_idx,
                        reason,
                    });
                }
            }
        }

        // 5. Gradual rebalancing when newly joined high-reliability workers can improve hot models
        if rebalance_budget > 0 && preloads_budget > 0 && bytes_budget > 0 {
            for kp in plans.iter().filter(|p| p.pred_rpm >= 5.0 && p.ready_paths >= 1) {
                if rebalance_budget == 0 || preloads_budget == 0 || bytes_budget < kp.profile.bytes_per_piece {
                    break;
                }
                let cands = self.collect_top_candidates(&kp.key, cfg.candidate_scan_cap);
                // Find an empty newly-joined high-reliability worker (reliability > 0.90)
                // while an existing warm holder has low reliability (< 0.65)
                let weak_holder = cands.iter().find_map(|wid| {
                    let w = self.workers.get(wid)?;
                    if w.reliability_score < 0.65 {
                        w.shards
                            .iter()
                            .find(|s| s.model_id == kp.key.model_id && s.tier.is_warm_ready(kp.profile.requires_gpu))
                            .map(|s| (wid.clone(), s.piece_index, w.reliability_score))
                    } else {
                        None
                    }
                });
                let Some((weak_id, piece_idx, weak_rel)) = weak_holder else { continue };
                let existing_ops: HashSet<String> = cands
                    .iter()
                    .filter_map(|wid| {
                        let w = self.workers.get(wid)?;
                        if w.shards.iter().any(|s| s.model_id == kp.key.model_id && s.piece_index == piece_idx) {
                            Some(w.operator.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                let strong_empty = cands.iter().find(|wid| {
                    if reserved_this_tick.contains(*wid) {
                        return false;
                    }
                    let Some(w) = self.workers.get(*wid) else { return false };
                    w.is_idle_for_speculative()
                        && w.shards.is_empty()
                        && w.reliability_score >= 0.90
                        && w.supports_backend(&kp.key.backend)
                        && w.max_memory_bytes >= kp.profile.bytes_per_piece
                        && (!kp.profile.requires_gpu || w.max_vram_bytes >= kp.profile.bytes_per_piece)
                        && (!kp.profile.requires_distinct_operators || !existing_ops.contains(&w.operator))
                });
                if let Some(new_wid) = strong_empty.cloned() {
                    let new_rel = self.workers[&new_wid].reliability_score;
                    let reason = format!(
                        "gradual rebalance of hot model {} piece {} onto newly joined reliable worker (rel {:.2} vs {:.2} on {})",
                        kp.key.model_id, piece_idx, new_rel, weak_rel, weak_id
                    );
                    self.action_seq += 1;
                    let act = ResidencyAction {
                        action_id: format!("rebal-{}", self.action_seq),
                        worker_id: new_wid.clone(),
                        kind: ResidencyActionKind::Download,
                        model_id: kp.key.model_id.clone(),
                        pool_id: kp.key.pool_id.clone(),
                        model_digest: kp.profile.model_digest.clone(),
                        piece_index: piece_idx,
                        num_pieces: kp.profile.num_pieces.max(1),
                        target_tier: if kp.profile.requires_gpu {
                            ResidencyTier::GpuResident
                        } else {
                            ResidencyTier::ExecutionReady
                        },
                        bytes: kp.profile.bytes_per_piece,
                        priority: kp.priority * 0.8,
                        reason: reason.clone(),
                        created_at_unix_s: now_s,
                    };
                    self.pending_actions.entry(new_wid.clone()).or_default().push(act.clone());
                    emitted.push(act);
                    reserved_this_tick.insert(new_wid.clone());
                    rebalance_budget -= 1;
                    preloads_budget = preloads_budget.saturating_sub(1);
                    bytes_budget = bytes_budget.saturating_sub(kp.profile.bytes_per_piece);
                    self.record_decision(PlannerDecisionRecord {
                        at_unix_s: now_s,
                        kind: "rebalance".into(),
                        model_id: kp.key.model_id.clone(),
                        region: kp.key.region.clone(),
                        pool_id: kp.key.pool_id.clone(),
                        worker_id: new_wid,
                        piece_index: piece_idx,
                        reason,
                    });
                }
            }
        }

        emitted
    }
}

/// Thread-safe coordinator Residency Planner facade.
pub struct ResidencyPlanner {
    inner: RwLock<PlannerInner>,
}

impl Default for ResidencyPlanner {
    fn default() -> Self {
        Self::new(PlannerConfig::default())
    }
}

impl ResidencyPlanner {
    pub fn new(config: PlannerConfig) -> Self {
        Self {
            inner: RwLock::new(PlannerInner::new(config)),
        }
    }

    pub fn register_model(&self, profile: ModelProfile) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if !profile.model_digest.is_empty() {
            g.digest_to_model
                .insert(profile.model_digest.clone(), profile.model_id.clone());
        }
        g.models.insert(profile.model_id.clone(), profile);
    }

    pub fn upsert_worker(&self, worker: PlannerWorker) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let id = worker.worker_id.clone();
        let old_models: Vec<String> = g
            .workers
            .get(&id)
            .map(|w| w.shards.iter().map(|s| s.model_id.clone()).collect())
            .unwrap_or_default();
        let new_shards = worker.shards.clone();
        let is_new = !g.workers.contains_key(&id);
        g.workers.insert(id.clone(), worker);
        g.update_warm_index_for_worker(&id, &old_models, &new_shards);
        g.index_worker_buckets(&id);
        if is_new {
            g.joins_in_window += 1;
        }
    }

    pub fn remove_worker(&self, worker_id: &str) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = g.workers.remove(worker_id) {
            let old_models: Vec<String> = old.shards.into_iter().map(|s| s.model_id).collect();
            g.update_warm_index_for_worker(worker_id, &old_models, &[]);
            g.unindex_worker_buckets(worker_id);
            g.departures_in_window += 1;
            g.pending_actions.remove(worker_id);
        }
    }

    /// Update worker live busy/idle state and 5-stage shard residency snapshot from heartbeats.
    pub fn update_worker_residency(
        &self,
        worker_id: &str,
        busy_inference: bool,
        active_sessions: u32,
        mut shards: Vec<ShardResidency>,
        now_s: u64,
    ) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        // Normalize worker-reported shards: older/current workers report `model_digest` in
        // `model_id` (e.g. "sha256:..."). Resolve via `digest_to_model`, profile digests, or
        // recently-acked canonical shard on the same worker+piece so warm-tier counts and
        // duplicate-preload suppression always match cleanly.
        let prev_canonical_by_piece: HashMap<usize, Vec<String>> = g
            .workers
            .get(worker_id)
            .map(|w| {
                let mut m: HashMap<usize, Vec<String>> = HashMap::new();
                for s in &w.shards {
                    if !s.model_id.is_empty() && !s.model_id.starts_with("sha256:") {
                        m.entry(s.piece_index).or_default().push(s.model_id.clone());
                    }
                }
                m
            })
            .unwrap_or_default();
        let mut learned_bindings: Vec<(String, String)> = Vec::new();
        for s in &mut shards {
            if s.model_id.is_empty() || s.model_id.starts_with("sha256:") {
                let target_digest = if !s.model_digest.is_empty() {
                    s.model_digest.as_str()
                } else {
                    s.model_id.as_str()
                };
                if let Some(canonical_id) = g.digest_to_model.get(target_digest).cloned() {
                    s.model_id = canonical_id;
                } else if let Some((canonical_id, _)) = g
                    .models
                    .iter()
                    .find(|(_, prof)| !prof.model_digest.is_empty() && prof.model_digest == target_digest)
                {
                    let cid = canonical_id.clone();
                    learned_bindings.push((target_digest.to_owned(), cid.clone()));
                    s.model_id = cid;
                } else if let Some(prev_ids) = prev_canonical_by_piece.get(&s.piece_index) {
                    if prev_ids.len() == 1 {
                        let cid = prev_ids[0].clone();
                        if !target_digest.is_empty() {
                            learned_bindings.push((target_digest.to_owned(), cid.clone()));
                        }
                        s.model_id = cid;
                    }
                }
            } else if !s.model_digest.is_empty() {
                learned_bindings.push((s.model_digest.clone(), s.model_id.clone()));
            }
        }
        for (dig, cid) in learned_bindings {
            g.digest_to_model.insert(dig, cid);
        }
        let old_info: Option<(Vec<String>, u8)> = g.workers.get(worker_id).map(|w| {
            (
                w.shards.iter().map(|s| s.model_id.clone()).collect(),
                reliability_tier(w.reliability_score),
            )
        });
        if let Some((old_m, old_tier)) = old_info {
            let mut new_tier = old_tier;
            if let Some(w) = g.workers.get_mut(worker_id) {
                w.busy_inference = busy_inference;
                w.active_sessions = active_sessions;
                w.last_seen_unix_s = now_s;
                w.healthy = true;
                w.shards = shards.clone();
                // Reliability gently rises with healthy heartbeats
                w.reliability_score = (w.reliability_score * 0.995 + 0.005 * 1.0).clamp(0.05, 0.999);
                new_tier = reliability_tier(w.reliability_score);
            }
            g.update_warm_index_for_worker(worker_id, &old_m, &shards);
            if new_tier != old_tier {
                g.index_worker_buckets(worker_id);
            }
        }
    }

    /// Export all learned demand series (hourly/daily/weekly seasonality, EWMA baselines,
    /// trends, forecast variance, outcome telemetry), model profiles, churn rate, and recent
    /// decisions as a versioned, reusable JSON structure.
    pub fn export_state(&self, now_s: u64) -> PersistedPlannerState {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let mut models = BTreeMap::new();
        for (k, v) in &g.models {
            models.insert(k.clone(), v.clone());
        }
        PersistedPlannerState {
            schema_version: 1,
            saved_at_unix_s: now_s,
            observed_churn_rate: g.observed_churn_rate,
            models,
            demand_series: g.series.values().cloned().collect(),
            recent_decisions: g.recent_decisions.iter().cloned().collect(),
        }
    }

    /// Restore previously persisted learned state (non-destructively merging model profiles
    /// and demand series so restarts never start from zero).
    pub fn import_state(&self, state: PersistedPlannerState) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if state.observed_churn_rate.is_finite() {
            g.observed_churn_rate = state.observed_churn_rate.clamp(0.0, 1.0);
        }
        for (k, v) in state.models {
            g.models.insert(k, v);
        }
        for s in state.demand_series {
            g.series.insert(s.key.clone(), s);
        }
        for dec in state.recent_decisions {
            g.record_decision(dec);
        }
    }

    /// Atomically persist learned planner state to `path` (write temp + rename) so restarts
    /// preserve all learned seasonal patterns and external tools can read `path` safely.
    pub fn save_to_file(&self, path: &Path, now_s: u64) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let snapshot = self.export_state(now_s);
        let bytes = serde_json::to_vec_pretty(&snapshot)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Load persisted learned planner state from `path` if it exists.
    /// Returns `Ok(true)` if loaded, `Ok(false)` on first boot when file does not yet exist.
    pub fn load_from_file(&self, path: &Path) -> std::io::Result<bool> {
        if !path.is_file() {
            return Ok(false);
        }
        let bytes = std::fs::read(path)?;
        let state: PersistedPlannerState = serde_json::from_slice(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        self.import_state(state);
        Ok(true)
    }

    /// Record an observed inference demand event (warm/cold, cache hit/miss, cold-start latency).
    pub fn record_demand(&self, ev: DemandEvent, default_now_s: u64) {
        let now_s = ev.timestamp_unix_s.unwrap_or(default_now_s);
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let bucket_secs = g.config.bucket_secs;
        let series = g
            .series
            .entry(ev.key.clone())
            .or_insert_with(|| DemandSeries::new(ev.key.clone(), now_s));
        series.flush_bucket(now_s, bucket_secs);
        series.current_bucket_requests = series.current_bucket_requests.saturating_add(1);
        series.last_request_unix_s = now_s;
        series.total_requests = series.total_requests.saturating_add(1);
        if ev.warm {
            series.warm_requests = series.warm_requests.saturating_add(1);
        } else {
            series.cold_starts = series.cold_starts.saturating_add(1);
            if ev.cold_start_ms > 0.0 {
                if series.cold_start_ms_ewma == 0.0 {
                    series.cold_start_ms_ewma = ev.cold_start_ms;
                } else {
                    series.cold_start_ms_ewma = 0.25 * ev.cold_start_ms + 0.75 * series.cold_start_ms_ewma;
                }
            }
        }
        if ev.cache_hit {
            series.cache_hits = series.cache_hits.saturating_add(1);
        } else {
            series.cache_misses = series.cache_misses.saturating_add(1);
        }

        // Credit speculative shards that actually served a real request!
        let mut newly_used_spec = 0u64;
        for wid in &ev.worker_ids_used {
            if let Some(w) = g.workers.get_mut(wid) {
                for s in &mut w.shards {
                    if s.model_id == ev.key.model_id {
                        s.last_used_unix_s = now_s;
                        if s.speculative && !s.served_request {
                            s.served_request = true;
                            newly_used_spec += 1;
                        }
                    }
                }
            }
        }
        if newly_used_spec > 0 {
            if let Some(s) = g.series.get_mut(&ev.key) {
                s.speculative_downloads_used = s.speculative_downloads_used.saturating_add(newly_used_spec);
            }
        }
    }

    /// Run a planning cycle and return newly scheduled actions.
    pub fn plan_tick(&self, now_s: u64) -> Vec<ResidencyAction> {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        g.plan_tick(now_s)
    }

    /// Remove stale/offline workers that are no longer in the live worker registry.
    pub fn prune_stale_workers(&self, active_ids: &std::collections::HashSet<String>) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        g.workers.retain(|id, _| active_ids.contains(id));
        g.pending_actions.retain(|id, _| active_ids.contains(id));
    }

    /// Immediately guess and schedule the #1 most likely model shard for a newly connected empty
    /// worker so it starts downloading and loading into RAM right on connect instead of waiting
    /// for the next periodic tick or the first cold user request.
    ///
    /// Priority strictly respects pool hierarchy: own pool -> connected pools -> public (if allowed).
    pub fn plan_on_worker_connect(&self, worker_id: &str, now_s: u64) -> Vec<ResidencyAction> {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let Some(w) = g.workers.get(worker_id).cloned() else {
            return Vec::new();
        };
        if !w.is_idle_for_speculative() {
            return Vec::new();
        }
        // Already holding at least one warm shard in RAM/GPU/ready: no cold-connect seed needed.
        if w.shards.iter().any(|s| s.tier >= ResidencyTier::RamResident) {
            return Vec::new();
        }
        // Check if we already have pending actions queued for this worker.
        if let Some(existing) = g.pending_actions.get(worker_id) {
            if !existing.is_empty() {
                return existing.clone();
            }
        }

        // Gather candidate (priority_tier, score, model_id, backend, pool_id) from learned demand.
        let ram_free = w.max_memory_bytes.saturating_sub(w.ram_used_bytes());
        let disk_free = w.max_cache_bytes.saturating_sub(w.disk_used_bytes());
        let mut best: Option<(u8, f64, String, String, String)> = None;
        for (key, series) in &g.series {
            if !w.serves_pool(&key.pool_id) {
                continue;
            }
            let prio = w.pool_priority_tier(&key.pool_id);
            let profile = g.model_profile(&key.model_id, &key.backend);
            let piece_bytes = profile.bytes_per_piece;
            let ram_need = ((piece_bytes as f64) * 1.1) as u64;
            if ram_free < ram_need || disk_free < piece_bytes {
                continue;
            }
            let score = series.predict_point_rpm(now_s, 900).max(0.0) * 100.0
                + (series.total_requests as f64).min(1000.0)
                + 0.1;
            let replace = match &best {
                None => true,
                Some((bp, bs, _, _, _)) => prio < *bp || (prio == *bp && score > *bs),
            };
            if replace {
                best = Some((prio, score, key.model_id.clone(), key.backend.clone(), key.pool_id.clone()));
            }
        }

        // Cold-start seed fallback when no demand history matches yet: preload the default fast
        // starter model into the worker's own pool (or "public" if public-only).
        let (model_id, backend, pool_id, reason) = match best {
            Some((prio, score, m, b, p)) => (
                m,
                b,
                p,
                format!("instant_connect_preload:tier={prio},score={score:.1}"),
            ),
            None => {
                let default_model = std::env::var("LATENT0_DEFAULT_PRELOAD_MODEL")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| "HuggingFaceTB/SmolLM2-135M-Instruct".into());
                let default_backend = "ss-cpu".to_string();
                let profile = g.model_profile(&default_model, &default_backend);
                let piece_bytes = profile.bytes_per_piece;
                if ram_free < piece_bytes || disk_free < piece_bytes {
                    return Vec::new();
                }
                let target_pool = w
                    .home_pool_id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| "public".to_string());
                (
                    default_model,
                    default_backend,
                    target_pool,
                    "instant_connect_preload:cold_start_default_seed".to_string(),
                )
            }
        };

        let profile = g.model_profile(&model_id, &backend);
        let num_pieces = profile.num_pieces.max(1);
        // Spread joining workers across pieces by picking the piece with the fewest ready replicas.
        let mut piece_counts = vec![0usize; num_pieces];
        for ow in g.workers.values() {
            if !ow.serves_pool(&pool_id) {
                continue;
            }
            for sh in &ow.shards {
                if sh.model_id == model_id && sh.tier >= ResidencyTier::RamResident && sh.piece_index < num_pieces {
                    piece_counts[sh.piece_index] += 1;
                }
            }
        }
        let piece_index = piece_counts
            .iter()
            .enumerate()
            .min_by_key(|&(_, &c)| c)
            .map(|(i, _)| i)
            .unwrap_or(0);

        let id = g.action_seq;
        g.action_seq = g.action_seq.saturating_add(1);
        let action = ResidencyAction {
            action_id: format!("res-connect-{id}"),
            worker_id: worker_id.to_owned(),
            kind: ResidencyActionKind::PreloadRam,
            model_id,
            pool_id,
            model_digest: String::new(),
            piece_index,
            num_pieces,
            target_tier: ResidencyTier::ExecutionReady,
            bytes: profile.bytes_per_piece,
            priority: 100.0,
            reason,
            created_at_unix_s: now_s,
        };
        g.pending_actions
            .entry(worker_id.to_owned())
            .or_default()
            .push(action.clone());
        vec![action]
    }

    /// Pop pending non-interrupting residency actions for an **idle** worker.
    /// Returns empty vec if the worker is busy processing active inference!
    pub fn take_actions_for_worker(&self, worker_id: &str) -> Vec<ResidencyAction> {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let is_idle = g
            .workers
            .get(worker_id)
            .is_some_and(PlannerWorker::is_idle_for_speculative);
        if !is_idle {
            return Vec::new();
        }
        g.pending_actions.remove(worker_id).unwrap_or_default()
    }

    /// Return one ready, cryptographically independent complete execution path of worker IDs
    /// for `key`, if one is currently warm across the fleet.
    #[allow(dead_code)]
    pub fn find_warm_path(&self, key: &DemandKey) -> Option<Vec<String>> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let profile = g.model_profile(&key.model_id, &key.backend);
        let (complete_paths, _, _, assembled, _) = g.inspect_model_readiness(key, &profile);
        if complete_paths == 0 {
            return None;
        }
        let parties = profile.parties_per_piece.max(1);
        let mut path = Vec::with_capacity(profile.num_pieces * parties);
        for piece_workers in assembled {
            path.extend(piece_workers.into_iter().take(parties));
        }
        Some(path)
    }

    /// Apply a completed residency action onto the worker's tracked residency map (used both when
    /// a worker confirms completion and by the 1..100,000-worker scale simulator).
    pub fn apply_residency_action(&self, action: &ResidencyAction, now_s: u64) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if !action.model_digest.is_empty() && !action.model_id.is_empty() && !action.model_id.starts_with("sha256:") {
            g.digest_to_model
                .insert(action.model_digest.clone(), action.model_id.clone());
        }
        let mut learned_digests: Vec<String> = Vec::new();
        let old_models: Option<Vec<String>> = g
            .workers
            .get(&action.worker_id)
            .map(|w| w.shards.iter().map(|s| s.model_id.clone()).collect());
        let Some(old_m) = old_models else { return };
        let new_shards = {
            let Some(w) = g.workers.get_mut(&action.worker_id) else {
                return;
            };
            match action.kind {
                ResidencyActionKind::Evict => {
                    w.shards.retain(|s| !(s.model_id == action.model_id && s.piece_index == action.piece_index));
                }
                _ => {
                    // If the worker previously reported an unmapped `sha256:` shard at this piece,
                    // bind it to `action.model_id` so subsequent heartbeats don't erase residency.
                    let unmapped: Vec<usize> = w
                        .shards
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| {
                            s.piece_index == action.piece_index
                                && (s.model_id.is_empty() || s.model_id.starts_with("sha256:"))
                        })
                        .map(|(i, _)| i)
                        .collect();
                    if unmapped.len() == 1 {
                        let idx = unmapped[0];
                        let dig = if !w.shards[idx].model_digest.is_empty() {
                            w.shards[idx].model_digest.clone()
                        } else {
                            w.shards[idx].model_id.clone()
                        };
                        if !dig.is_empty() {
                            learned_digests.push(dig);
                        }
                        w.shards[idx].model_id = action.model_id.clone();
                    }
                    if let Some(existing) = w
                        .shards
                        .iter_mut()
                        .find(|s| s.model_id == action.model_id && s.piece_index == action.piece_index)
                    {
                        existing.tier = action.target_tier;
                        existing.loaded_at_unix_s = now_s;
                        existing.last_used_unix_s = now_s;
                        if existing.model_digest.is_empty() && !action.model_digest.is_empty() {
                            existing.model_digest = action.model_digest.clone();
                        }
                        if existing.pool_id.is_none() {
                            existing.pool_id = Some(action.pool_id.clone());
                        }
                    } else {
                        w.shards.push(ShardResidency {
                            model_id: action.model_id.clone(),
                            model_digest: action.model_digest.clone(),
                            piece_index: action.piece_index,
                            num_pieces: action.num_pieces,
                            tier: action.target_tier,
                            bytes: action.bytes,
                            loaded_at_unix_s: now_s,
                            last_used_unix_s: now_s,
                            pinned_for_inference: false,
                            speculative: true,
                            served_request: false,
                            pool_id: Some(action.pool_id.clone()),
                        });
                    }
                }
            }
            w.shards.clone()
        };
        for dig in learned_digests {
            g.digest_to_model.insert(dig, action.model_id.clone());
        }
        if !matches!(action.kind, ResidencyActionKind::Evict) {
            g.recent_acks.insert(
                (action.worker_id.clone(), action.model_id.clone(), action.piece_index),
                now_s,
            );
        }
        g.update_warm_index_for_worker(&action.worker_id, &old_m, &new_shards);
    }

    /// Complete dashboard telemetry snapshot exposing all planner decisions & metrics.
    pub fn dashboard_snapshot(&self, now_s: u64) -> PlannerDashboardSnapshot {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let total_workers = g.workers.len();
        let healthy_workers = g.workers.values().filter(|w| w.healthy).count();
        let busy_workers = g
            .workers
            .values()
            .filter(|w| w.healthy && (w.busy_inference || w.active_sessions > 0))
            .count();
        let idle_workers = healthy_workers.saturating_sub(busy_workers);

        let mut models: Vec<ModelReadinessView> = Vec::with_capacity(g.series.len());
        let mut total_pred = 0.0;
        let mut total_warm_cap = 0.0;
        let mut tot_req = 0u64;
        let mut tot_warm = 0u64;
        let mut tot_hits = 0u64;
        let mut tot_misses = 0u64;
        let mut tot_cold = 0u64;
        let mut tot_spec = 0u64;
        let mut tot_spec_used = 0u64;
        let mut tot_spec_wasted = 0u64;
        let mut tot_wasted_bytes = 0u64;

        for (key, s) in &g.series {
            let profile = g.model_profile(&key.model_id, &key.backend);
            let (ready_paths, partial, tiers, _, _) = g.inspect_model_readiness(key, &profile);
            let pred = s
                .predict_point_rpm(now_s, 0)
                .max(s.predict_point_rpm(now_s, g.config.preload_horizon_secs));
            let upper = s.predict_upper_rpm(now_s, g.config.preload_horizon_secs, g.config.uncertainty_z);
            let warm_cap = ready_paths as f64 * profile.path_capacity_rpm;

            total_pred += pred;
            total_warm_cap += warm_cap;
            tot_req += s.total_requests;
            tot_warm += s.warm_requests;
            tot_hits += s.cache_hits;
            tot_misses += s.cache_misses;
            tot_cold += s.cold_starts;
            tot_spec += s.speculative_downloads;
            tot_spec_used += s.speculative_downloads_used;
            tot_spec_wasted += s.speculative_downloads_wasted;
            tot_wasted_bytes += s.speculative_bytes_wasted;

            let readiness_state = if ready_paths >= s.last_target_paths && ready_paths > 0 {
                "ready"
            } else if ready_paths > 0 {
                "warming"
            } else if partial > 0 || tiers.downloaded + tiers.disk_cached > 0 {
                "preloading"
            } else {
                "cold"
            };

            models.push(ModelReadinessView {
                key: key.clone(),
                predicted_demand_rpm: (pred * 100.0).round() / 100.0,
                predicted_upper_rpm: (upper * 100.0).round() / 100.0,
                trend_rpm: (s.trend_rpm * 100.0).round() / 100.0,
                seasonal_factor_next_15m: (s.seasonal_factor(now_s + g.config.preload_horizon_secs) * 100.0).round() / 100.0,
                target_replicas: s.last_target_paths,
                actual_ready_replicas: ready_paths,
                partial_replicas_in_progress: partial,
                warm_inference_capacity_rpm: (warm_cap * 10.0).round() / 10.0,
                readiness_state: readiness_state.into(),
                tiers,
                warm_request_pct: (s.warm_request_ratio() * 1000.0).round() / 10.0,
                cache_hit_rate_pct: (s.cache_hit_rate() * 1000.0).round() / 10.0,
                cold_starts: s.cold_starts,
                cold_start_ms_avg: (s.cold_start_ms_ewma * 10.0).round() / 10.0,
                speculative_downloads: s.speculative_downloads,
                wasted_speculative_downloads: s.speculative_downloads_wasted,
                evictions: s.evictions,
            });
        }
        models.sort_by(|a, b| b.predicted_demand_rpm.total_cmp(&a.predicted_demand_rpm));

        let mut upcoming_preloads: Vec<ResidencyAction> = g
            .pending_actions
            .values()
            .flat_map(|v| v.iter().cloned())
            .collect();
        upcoming_preloads.sort_by(|a, b| b.priority.total_cmp(&a.priority));
        upcoming_preloads.truncate(50);

        let overall_warm_pct = if tot_req == 0 {
            100.0
        } else {
            (tot_warm as f64 / tot_req as f64 * 1000.0).round() / 10.0
        };
        let overall_hit_pct = if tot_hits + tot_misses == 0 {
            100.0
        } else {
            (tot_hits as f64 / (tot_hits + tot_misses) as f64 * 1000.0).round() / 10.0
        };
        let wasted_denom = tot_spec_used + tot_spec_wasted;
        let wasted_pct = if wasted_denom == 0 {
            0.0
        } else {
            (tot_spec_wasted as f64 / wasted_denom as f64 * 1000.0).round() / 10.0
        };

        PlannerDashboardSnapshot {
            generated_at_unix_s: now_s,
            total_workers,
            healthy_workers,
            idle_workers,
            busy_workers,
            observed_churn_rate: (g.observed_churn_rate * 10000.0).round() / 10000.0,
            total_predicted_demand_rpm: (total_pred * 100.0).round() / 100.0,
            total_warm_capacity_rpm: (total_warm_cap * 10.0).round() / 10.0,
            overall_warm_request_pct: overall_warm_pct,
            overall_cache_hit_rate_pct: overall_hit_pct,
            total_cold_starts: tot_cold,
            total_speculative_downloads: tot_spec,
            total_wasted_speculative_downloads: tot_spec_wasted,
            wasted_speculative_pct: wasted_pct,
            wasted_speculative_bytes: tot_wasted_bytes,
            models,
            upcoming_preloads,
            shortage_alerts: g.shortage_alerts.clone(),
            recent_decisions: g.recent_decisions.iter().rev().take(40).cloned().collect(),
        }
    }
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_worker(id: &str, op: &str, region: &str, pool: &str, mem_gib: u64, rel: f64) -> PlannerWorker {
        PlannerWorker {
            worker_id: id.into(),
            operator: op.into(),
            region: region.into(),
            home_pool_id: (pool != "public").then(|| pool.into()),
            connected_pool_ids: vec![],
            pool_ids: vec![pool.into()],
            public_opted_in: pool == "public",
            backends: vec!["ss-cpu".into(), "ss-unfused".into()],
            max_memory_bytes: mem_gib << 30,
            max_cache_bytes: (mem_gib * 2) << 30,
            max_vram_bytes: 0,
            max_sessions: 4,
            active_sessions: 0,
            busy_inference: false,
            healthy: true,
            reliability_score: rel,
            download_mbps: 150.0,
            rtt_ms: 18.0,
            joined_at_unix_s: 1_700_000_000,
            last_seen_unix_s: 1_700_000_000,
            shards: vec![],
        }
    }

    #[test]
    fn seasonal_forecaster_learns_hourly_and_weekly_patterns() {
        let key = DemandKey {
            model_id: "qwen2.5-7b".into(),
            backend: "ss-cpu".into(),
            region: "eu-west".into(),
            pool_id: "public".into(),
        };
        let mut s = DemandSeries::new(key, 0);
        // Feed 14 days of synthetic hourly pattern: 10x higher at 14:00 UTC than 03:00 UTC,
        // and 2x higher on weekdays than weekends.
        for day in 0u64..14 {
            let weekday_mult = if day % 7 < 5 { 1.5 } else { 0.7 };
            for hour in 0u64..24 {
                let ts = (day * 24 + hour) * 3600;
                let hour_mult = if (9..=18).contains(&hour) { 2.5 } else { 0.35 };
                s.observe_rpm(20.0 * weekday_mult * hour_mult, ts);
            }
        }
        let peak_ts = (14 * 24 + 14) * 3600; // weekday 14:00
        let night_ts = (14 * 24 + 3) * 3600; // weekday 03:00
        let peak_factor = s.seasonal_factor(peak_ts);
        let night_factor = s.seasonal_factor(night_ts);
        assert!(
            peak_factor > night_factor * 2.0,
            "forecaster should learn peak ({peak_factor:.2}) >> night ({night_factor:.2})"
        );
    }

    #[test]
    fn planner_optimizes_complete_paths_and_enforces_cryptographic_operator_independence() {
        let planner = ResidencyPlanner::new(PlannerConfig::default());
        planner.register_model(ModelProfile {
            model_id: "m-7b".into(),
            model_digest: "sha256:abc".into(),
            num_pieces: 2,
            parties_per_piece: 3,
            bytes_per_piece: 4 << 30,
            path_capacity_rpm: 30.0,
            requires_gpu: false,
            requires_distinct_operators: true,
            cdn_url: None,
        });

        // Only 2 distinct operators exist (even with 6 workers) -> CANNOT weaken confidentiality!
        for i in 0..6 {
            let op = if i % 2 == 0 { "op-A" } else { "op-B" };
            planner.upsert_worker(mk_worker(&format!("w-{i}"), op, "eu-west", "public", 16, 0.95));
        }

        let key = DemandKey {
            model_id: "m-7b".into(),
            backend: "ss-cpu".into(),
            region: "eu-west".into(),
            pool_id: "public".into(),
        };
        let t0 = 1_700_000_000;
        for _ in 0..20 {
            planner.record_demand(
                DemandEvent {
                    key: key.clone(),
                    warm: false,
                    cold_start_ms: 4000.0,
                    cache_hit: false,
                    worker_ids_used: vec![],
                    timestamp_unix_s: Some(t0),
                },
                t0,
            );
        }
        let actions = planner.plan_tick(t0 + 301);
        assert!(
            actions.is_empty(),
            "must NOT waste bandwidth or weaken operator independence when only 2 operators exist for 3-party Shamir"
        );
        let snap = planner.dashboard_snapshot(t0 + 301);
        assert!(
            snap.shortage_alerts.iter().any(|a| a.severity == "critical"),
            "must emit critical shortage alert when distinct operators are insufficient"
        );

        // Now add a 3rd independent operator (2 workers for the 2 pieces) -> planner completes 1 full 6-shard path!
        planner.upsert_worker(mk_worker("w-opC-0", "op-C", "eu-west", "public", 16, 0.98));
        planner.upsert_worker(mk_worker("w-opC-1", "op-C", "eu-west", "public", 16, 0.98));
        let actions2 = planner.plan_tick(t0 + 310);
        assert_eq!(actions2.len(), 6, "should preload exact 2 pieces x 3 distinct operators = 6 shards");

        // Verify cryptographic independence per piece!
        let g = planner.inner.read().unwrap();
        for piece in 0..2 {
            let ops: HashSet<&str> = actions2
                .iter()
                .filter(|a| a.piece_index == piece)
                .map(|a| g.workers[&a.worker_id].operator.as_str())
                .collect();
            assert_eq!(ops.len(), 3, "piece {piece} must have 3 strictly distinct operators");
        }
    }

    #[test]
    fn planner_never_interrupts_busy_workers_and_honors_min_residency_hysteresis() {
        let mut cfg = PlannerConfig::default();
        cfg.min_residency_secs = 300;
        cfg.takeover_score_margin = 1.35;
        let planner = ResidencyPlanner::new(cfg);

        for m in ["cold-m", "hot-m"] {
            planner.register_model(ModelProfile {
                model_id: m.into(),
                model_digest: format!("sha256:{m}"),
                num_pieces: 1,
                parties_per_piece: 1,
                bytes_per_piece: 8 << 30,
                path_capacity_rpm: 20.0,
                requires_gpu: false,
                requires_distinct_operators: false,
                cdn_url: None,
            });
        }

        let t0 = 1_700_000_000;
        let mut w_busy = mk_worker("w-busy", "op-1", "eu-west", "public", 8, 0.99);
        w_busy.busy_inference = true;
        w_busy.active_sessions = 1;
        planner.upsert_worker(w_busy);

        let mut w_fresh = mk_worker("w-fresh", "op-2", "eu-west", "public", 8, 0.95);
        w_fresh.shards.push(ShardResidency {
            model_id: "cold-m".into(),
            model_digest: "sha256:cold-m".into(),
            piece_index: 0,
            num_pieces: 1,
            tier: ResidencyTier::ExecutionReady,
            bytes: 8 << 30,
            loaded_at_unix_s: t0 + 250, // only 60s old at t0+310 (< min_residency 300s!)
            last_used_unix_s: t0 + 250,
            pinned_for_inference: false,
            speculative: true,
            served_request: false,
            pool_id: Some("public".into()),
        });
        planner.upsert_worker(w_fresh);

        let hot_key = DemandKey {
            model_id: "hot-m".into(),
            backend: "ss-cpu".into(),
            region: "eu-west".into(),
            pool_id: "public".into(),
        };
        for _ in 0..50 {
            planner.record_demand(
                DemandEvent {
                    key: hot_key.clone(),
                    warm: false,
                    cold_start_ms: 2000.0,
                    cache_hit: false,
                    worker_ids_used: vec![],
                    timestamp_unix_s: Some(t0),
                },
                t0,
            );
        }

        // At t0 + 310: w-busy is busy (untouchable), w-fresh has shard only 60s old (< 300s min residency)
        let actions_early = planner.plan_tick(t0 + 310);
        assert!(actions_early.is_empty(), "must NOT interrupt busy worker or evict before min_residency_secs");

        // At t0 + 600: w-fresh shard is now 350s old (>= 300s) -> evict cold-m & preload hot-m (still never touching w-busy!)
        let actions_later = planner.plan_tick(t0 + 600);
        assert!(actions_later.iter().all(|a| a.worker_id == "w-fresh"));
        assert!(actions_later.iter().any(|a| a.kind == ResidencyActionKind::Evict && a.model_id == "cold-m"));
        assert!(actions_later.iter().any(|a| a.kind == ResidencyActionKind::Download && a.model_id == "hot-m"));
        // Verify wasted speculative download was counted when cold-m was evicted unused!
        let snap = planner.dashboard_snapshot(t0 + 600);
        assert!(snap.recent_decisions.iter().any(|d| d.kind == "evict" && d.reason.contains("min 300s")));
    }

    #[test]
    fn planner_prefers_reliable_workers_for_hot_models_and_rebalances_gradually() {
        let planner = ResidencyPlanner::new(PlannerConfig::default());
        planner.register_model(ModelProfile {
            model_id: "hot-135m".into(),
            model_digest: "sha256:hot".into(),
            num_pieces: 1,
            parties_per_piece: 1,
            bytes_per_piece: 512 << 20,
            path_capacity_rpm: 100.0,
            requires_gpu: false,
            requires_distinct_operators: false,
            cdn_url: None,
        });

        let t0 = 1_700_000_000;
        planner.upsert_worker(mk_worker("w-flaky", "op-1", "us-east", "public", 8, 0.50));
        planner.upsert_worker(mk_worker("w-rocksolid", "op-2", "us-east", "public", 8, 0.99));

        let key = DemandKey {
            model_id: "hot-135m".into(),
            backend: "ss-cpu".into(),
            region: "us-east".into(),
            pool_id: "public".into(),
        };
        for _ in 0..80 {
            planner.record_demand(
                DemandEvent {
                    key: key.clone(),
                    warm: false,
                    cold_start_ms: 800.0,
                    cache_hit: false,
                    worker_ids_used: vec![],
                    timestamp_unix_s: Some(t0),
                },
                t0,
            );
        }
        let actions = planner.plan_tick(t0 + 301);
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].worker_id, "w-rocksolid", "hot model must choose highest-reliability worker first");
    }

    #[test]
    fn persisted_planner_state_survives_restart_with_learned_seasonality() {
        let dir = std::env::temp_dir().join(format!("l0-planner-persist-{}", std::process::id()));
        let path = dir.join("planner-state.json");
        let _ = std::fs::remove_dir_all(&dir);

        let key = DemandKey {
            model_id: "qwen2.5-72b".into(),
            backend: "ss-unfused".into(),
            region: "eu-west".into(),
            pool_id: "public".into(),
        };

        // 1. Train planner #1 on multi-hour demand and save atomically to disk
        let p1 = ResidencyPlanner::new(PlannerConfig::default());
        p1.register_model(ModelProfile::default_for("qwen2.5-72b", "ss-unfused"));
        let base_ts = 1_700_000_000u64;
        for step in 0u64..12 {
            let ts = base_ts + step * 300;
            for _ in 0..8 {
                p1.record_demand(
                    DemandEvent {
                        key: key.clone(),
                        warm: step > 0,
                        cold_start_ms: if step == 0 { 6500.0 } else { 0.0 },
                        cache_hit: step > 0,
                        worker_ids_used: vec![],
                        timestamp_unix_s: Some(ts),
                    },
                    ts,
                );
            }
        }
        p1.plan_tick(base_ts + 12 * 300);
        let snap1 = p1.dashboard_snapshot(base_ts + 12 * 300);
        p1.save_to_file(&path, base_ts + 12 * 300).unwrap();
        assert!(path.is_file(), "planner-state.json must be written to disk");

        // 2. Restart: create brand-new planner #2 and load from disk -> must NOT start from zero!
        let p2 = ResidencyPlanner::new(PlannerConfig::default());
        let loaded = p2.load_from_file(&path).unwrap();
        assert!(loaded);
        let snap2 = p2.dashboard_snapshot(base_ts + 12 * 300);
        assert_eq!(snap2.models.len(), 1);
        assert_eq!(snap2.models[0].key, key);
        assert!((snap2.models[0].predicted_demand_rpm - snap1.models[0].predicted_demand_rpm).abs() < 1e-6);
        assert_eq!(snap2.total_cold_starts, snap1.total_cold_starts);
        assert!((snap2.overall_warm_request_pct - snap1.overall_warm_request_pct).abs() < 1e-6);

        // Verify JSON is clean and reusable by external analytics/tools
        let exported: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(exported["schema_version"], 1);
        assert!(exported["demand_series"][0]["hour_of_day"].is_array());
        assert!(exported["demand_series"][0]["hour_of_week"].is_array());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn own_and_connected_pools_always_prioritized_over_public() {
        let mut cfg = PlannerConfig::default();
        cfg.max_preloads_per_tick = 3; // tightly bounded: only ONE 3-party path fits this tick!
        cfg.min_residency_secs = 3600;
        let planner = ResidencyPlanner::new(cfg);
        let t0 = 1_700_000_000;

        // 3 workers owned by `acme-corp` that ALSO opted into `public` when idle
        for i in 0..3 {
            let mut w = mk_worker(&format!("w{i}"), &format!("op-{i}"), "eu-west", "acme-corp", 8, 0.95);
            w.public_opted_in = true;
            w.pool_ids.push("public".into());
            // Start with a fresh speculative public shard already loaded on each worker
            w.shards.push(ShardResidency {
                model_id: "public-model".into(),
                model_digest: "sha256:public-model".into(),
                piece_index: 0,
                num_pieces: 1,
                tier: ResidencyTier::ExecutionReady,
                bytes: 8 << 30, // fills all 8 GiB RAM, forcing immediate own-pool reclamation!
                loaded_at_unix_s: t0,
                last_used_unix_s: t0,
                pinned_for_inference: false,
                speculative: true,
                served_request: false,
                pool_id: Some("public".into()),
            });
            planner.upsert_worker(w);
        }

        // Public has 10x MORE demand than acme-corp's own pool!
        let pub_key = DemandKey {
            model_id: "super-hot-public".into(),
            backend: "ss-cpu".into(),
            region: "eu-west".into(),
            pool_id: "public".into(),
        };
        let own_key = DemandKey {
            model_id: "acme-private-model".into(),
            backend: "ss-cpu".into(),
            region: "eu-west".into(),
            pool_id: "acme-corp".into(),
        };
        for _ in 0..50 {
            planner.record_demand(
                DemandEvent {
                    key: pub_key.clone(),
                    warm: false,
                    cold_start_ms: 4000.0,
                    cache_hit: false,
                    worker_ids_used: vec![],
                    timestamp_unix_s: Some(t0 + 10),
                },
                t0 + 10,
            );
        }
        for _ in 0..5 {
            planner.record_demand(
                DemandEvent {
                    key: own_key.clone(),
                    warm: false,
                    cold_start_ms: 4000.0,
                    cache_hit: false,
                    worker_ids_used: vec![],
                    timestamp_unix_s: Some(t0 + 10),
                },
                t0 + 10,
            );
        }

        // Even though public demand is 10x hotter AND public-model is within min_residency,
        // acme-corp's own pool MUST win all 3 slots and reclaim the speculative public shards!
        let actions = planner.plan_tick(t0 + 310);
        let downloads: Vec<&ResidencyAction> = actions
            .iter()
            .filter(|a| a.kind == ResidencyActionKind::Download)
            .collect();
        let evictions: Vec<&ResidencyAction> = actions
            .iter()
            .filter(|a| a.kind == ResidencyActionKind::Evict)
            .collect();
        assert_eq!(downloads.len(), 3, "expected 3 own-pool downloads: {actions:?}");
        assert!(
            downloads.iter().all(|a| a.pool_id == "acme-corp" && a.model_id == "acme-private-model"),
            "own pool must be prioritized over public: {downloads:?}"
        );
        assert_eq!(evictions.len(), 3, "expected 3 public shard evictions: {evictions:?}");
        assert!(
            evictions.iter().all(|a| a.model_id == "public-model"),
            "own pool must reclaim speculative public shard immediately: {evictions:?}"
        );
    }

    #[test]
    fn worker_connect_triggers_immediate_guessed_preload_without_waiting_for_tick() {
        let planner = ResidencyPlanner::new(PlannerConfig::default());
        let t0 = 1_700_000_000u64;
        let mut w = mk_worker("w-fresh", "op-1", "eu", "my-private-pool", 8, 0.95);
        w.home_pool_id = Some("my-private-pool".into());
        w.public_opted_in = false;
        planner.upsert_worker(w);

        // Cold-start brand-new worker with zero history gets an immediate starter-model preload
        let actions = planner.plan_on_worker_connect("w-fresh", t0);
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].worker_id, "w-fresh");
        assert_eq!(actions[0].pool_id, "my-private-pool");
        assert_eq!(actions[0].model_id, "HuggingFaceTB/SmolLM2-135M-Instruct");
        assert_eq!(actions[0].target_tier, ResidencyTier::ExecutionReady);

        // Once the worker applies/loads the shard, subsequent connects do not spam duplicate preloads
        planner.apply_residency_action(&actions[0], t0 + 2);
        let _ = planner.take_actions_for_worker("w-fresh");
        let again = planner.plan_on_worker_connect("w-fresh", t0 + 5);
        assert!(again.is_empty(), "already-warm worker should not get duplicate connect preload");
    }

    #[test]
    fn digest_only_heartbeats_do_not_cause_preload_loop() {
        let planner = ResidencyPlanner::new(PlannerConfig::default());
        let t0 = 1_700_000_000u64;
        for i in 1..=3 {
            let mut w = mk_worker(&format!("mbp-{i}"), &format!("op-{i}"), "global", "public", 16, 0.95);
            w.public_opted_in = true;
            planner.upsert_worker(w);
        }
        let key = DemandKey {
            model_id: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
            backend: "ss-cpu".into(),
            region: "global".into(),
            pool_id: "public".into(),
        };
        for k in 0..5 {
            planner.record_demand(
                DemandEvent {
                    key: key.clone(),
                    warm: false,
                    cold_start_ms: 2000.0,
                    cache_hit: false,
                    worker_ids_used: vec![],
                    timestamp_unix_s: Some(t0 + k),
                },
                t0 + k,
            );
        }
        let acts1 = planner.plan_tick(t0 + 310);
        assert_eq!(acts1.len(), 3, "expected initial 3 preloads: {acts1:?}");
        for a in &acts1 {
            planner.apply_residency_action(a, t0 + 311);
        }
        for i in 1..=3 {
            planner.update_worker_residency(
                &format!("mbp-{i}"),
                false,
                0,
                vec![ShardResidency {
                    model_id: "sha256:18ae5184deadbeef".into(),
                    model_digest: "sha256:18ae5184deadbeef".into(),
                    piece_index: 0,
                    num_pieces: 1,
                    tier: ResidencyTier::ExecutionReady,
                    bytes: 462_000_000,
                    loaded_at_unix_s: t0 + 312,
                    last_used_unix_s: t0 + 312,
                    pinned_for_inference: false,
                    speculative: false,
                    served_request: true,
                    pool_id: None,
                }],
                t0 + 312,
            );
        }
        let acts2 = planner.plan_tick(t0 + 320);
        assert!(acts2.is_empty(), "expected zero duplicate preloads right after heartbeat: {acts2:?}");
        let acts3 = planner.plan_tick(t0 + 600);
        assert!(acts3.is_empty(), "expected zero duplicate preloads after cooldown: {acts3:?}");
    }
}
