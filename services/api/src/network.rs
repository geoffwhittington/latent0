//! Public, aggregated network telemetry (see docs/NETWORK_TELEMETRY.md).
//!
//! The API aggregates worker and task state in one background sampler:
//! - every `LATENT0_NETWORK_SAMPLE_S` seconds (default 10) it refreshes a cached summary;
//! - once a minute it stores an aggregate row in `network_samples`;
//! - it prunes rows by a retention policy.
//!
//! Public handlers only read that cache (or the stored rows), so visitors never cause
//! coordinator or per-request database work, and nothing per-worker leaves the server: no ids,
//! endpoints, operators, models per worker, or per-operator counts.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sqlx::{PgPool, Row};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

static SUMMARY: RwLock<Option<(Instant, Value)>> = RwLock::new(None);

/// Anonymized real-time worker tile for the public `/stats` activity grid.
/// Carries zero user/operator/network identifiers (keyed by salted per-process hash `w-<8hex>`).
#[derive(Clone, Debug, serde::Serialize)]
pub struct WorkerTile {
    pub slot_id: String,
    /// `waiting` | `load` | `process` | `unload` | `idle`
    pub activity: String,
    pub model: Option<String>,
    pub shard: Option<String>,
    pub shard_count: Option<u32>,
    pub gpu: bool,
    pub threads: u32,
    pub mem_gib: f32,
    pub updated_at_ms: u64,
    pub transitions: u64,
    #[serde(skip)]
    changed_at: Instant,
    #[serde(skip)]
    last_seen: Instant,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct WorkerTransition {
    pub at_ms: u64,
    pub slot_id: String,
    pub activity: String,
    pub model: Option<String>,
    pub shard: Option<String>,
}

struct ActivityState {
    tiles: BTreeMap<String, WorkerTile>,
    recent: VecDeque<WorkerTransition>,
    version: u64,
}

static ACTIVITY: OnceLock<RwLock<ActivityState>> = OnceLock::new();
static ACTIVITY_TX: OnceLock<tokio::sync::broadcast::Sender<String>> = OnceLock::new();
static METRICS_TX: OnceLock<tokio::sync::broadcast::Sender<String>> = OnceLock::new();
static SUMMARY_TX: OnceLock<tokio::sync::broadcast::Sender<String>> = OnceLock::new();
static WAKE_SAMPLER: OnceLock<tokio::sync::Notify> = OnceLock::new();
static ANON_SALT: OnceLock<[u8; 16]> = OnceLock::new();

fn summary_tx() -> &'static tokio::sync::broadcast::Sender<String> {
    SUMMARY_TX.get_or_init(|| tokio::sync::broadcast::channel(128).0)
}

pub fn subscribe_summary() -> tokio::sync::broadcast::Receiver<String> {
    summary_tx().subscribe()
}

fn wake_sampler() -> &'static tokio::sync::Notify {
    WAKE_SAMPLER.get_or_init(tokio::sync::Notify::new)
}

/// Wake the background network telemetry sampler immediately after worker connect, disconnect,
/// heartbeat state transition, or session start/settlement so live dashboards update within ~150 ms.
pub fn notify_change() {
    wake_sampler().notify_one();
}

#[derive(Clone, Debug, Default)]
struct TokenSecBucket {
    sec: u64,
    input: u64,
    output: u64,
}

#[derive(Clone, Debug, Default)]
struct ModelTokenAcc {
    buckets: VecDeque<TokenSecBucket>,
    // Rolling 1h + 24h DB-backed totals (refreshed by sampler, incremented live between ticks)
    input_1h_db: u64,
    output_1h_db: u64,
    tasks_1h_db: u64,
    decode_ms_1h_db: u64,
    input_24h_db: u64,
    output_24h_db: u64,
    // Live deltas since last DB refresh (so streaming tokens appear immediately without double-counting)
    live_input_delta: u64,
    live_output_delta: u64,
    live_tasks_delta: u64,
    last_decode_tok_s: Option<(Instant, f64)>,
}

#[derive(Clone, Debug, Default)]
struct WorkerResidencyEntry {
    ram_hits: u64,
    disk_hits: u64,
    loads: u64,
    reloads: u64,
    evictions: u64,
    explicit_evictions: u64,
    pressure_evictions: u64,
    version_evictions: u64,
    resident_bytes: u64,
    budget_bytes: u64,
    /// (model_name_or_digest, shards, bytes)
    models: Vec<(String, u64, u64)>,
    updated_at: Option<Instant>,
}

struct TokenMetricsState {
    by_model: BTreeMap<String, ModelTokenAcc>,
    known_models: Vec<String>,
    digest_to_model: BTreeMap<String, String>,
    residency_by_slot: BTreeMap<String, WorkerResidencyEntry>,
    popularity: Vec<Value>,
    last_broadcast: Option<Instant>,
}

static TOKEN_METRICS: OnceLock<RwLock<TokenMetricsState>> = OnceLock::new();

fn token_metrics_state() -> &'static RwLock<TokenMetricsState> {
    TOKEN_METRICS.get_or_init(|| {
        RwLock::new(TokenMetricsState {
            by_model: BTreeMap::new(),
            known_models: Vec::new(),
            digest_to_model: BTreeMap::new(),
            residency_by_slot: BTreeMap::new(),
            popularity: Vec::new(),
            last_broadcast: None,
        })
    })
}

/// Update the live popularity ranking computed by the warmer (exposed in `/v1/network/metrics`).
pub fn update_popularity_metrics(entries: Vec<Value>) {
    let payload = {
        let mut st = token_metrics_state().write().unwrap_or_else(|e| e.into_inner());
        st.popularity = entries;
        build_metrics_snapshot_locked(&st).to_string()
    };
    let _ = metrics_tx().send(payload);
}

/// Bind a content-addressed `model_digest` to its public model ID for residency reporting.
pub fn record_model_digest_alias(model_digest: &str, model_name: &str) {
    if model_digest.is_empty() || model_name.is_empty() {
        return;
    }
    if let Ok(mut st) = token_metrics_state().write() {
        st.digest_to_model.insert(model_digest.to_owned(), model_name.to_owned());
    }
}

/// Record anonymized per-worker shard residency telemetry (RAM/disk cache hits, evictions,
/// reloads, and retained models) from worker heartbeats or completed verified jobs.
pub fn record_worker_residency(worker_id: &str, model_hint: Option<&str>, residency: &Value) {
    let slot_id = anonymize_worker_id(worker_id);
    let now = Instant::now();
    let payload_opt = {
        let Ok(mut st) = token_metrics_state().write() else { return };
        let ram_hits = residency["ram_hits"]
            .as_u64()
            .or_else(|| residency["resident_reuses"].as_u64())
            .unwrap_or(0);
        let disk_hits = residency["disk_hits"]
            .as_u64()
            .or_else(|| residency["hits"].as_u64())
            .unwrap_or(0);
        let loads = residency["loads"].as_u64().unwrap_or(0);
        let reloads = residency["reloads"].as_u64().unwrap_or(0);
        let evictions = residency["evictions"].as_u64().unwrap_or(0);
        let explicit_evictions = residency["explicit_evictions"].as_u64().unwrap_or(0);
        let pressure_evictions = residency["pressure_evictions"].as_u64().unwrap_or(0);
        let version_evictions = residency["version_evictions"].as_u64().unwrap_or(0);
        let resident_bytes = residency["resident_bytes"].as_u64().unwrap_or(0);
        let budget_bytes = residency["budget_bytes"].as_u64().unwrap_or(0);

        let mut models = Vec::new();
        if let Some(arr) = residency["resident_models"].as_array() {
            for item in arr {
                let dig = item["model_digest"].as_str().unwrap_or_default();
                let name = item["model"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| st.digest_to_model.get(dig).cloned())
                    .or_else(|| model_hint.map(str::to_owned))
                    .unwrap_or_else(|| dig.to_owned());
                let shards = item["shards"].as_u64().unwrap_or(0);
                let bytes = item["bytes"].as_u64().unwrap_or(0);
                if !name.is_empty() && (shards > 0 || bytes > 0) {
                    models.push((name, shards, bytes));
                }
            }
        } else if let Some(m) = model_hint.filter(|m| !m.is_empty()) {
            if resident_bytes > 0 {
                models.push((m.to_owned(), residency["preloaded_shards"].as_u64().unwrap_or(0), resident_bytes));
            }
        }

        let entry = st.residency_by_slot.entry(slot_id).or_default();
        entry.ram_hits = entry.ram_hits.max(ram_hits);
        entry.disk_hits = entry.disk_hits.max(disk_hits);
        entry.loads = entry.loads.max(loads);
        entry.reloads = entry.reloads.max(reloads);
        entry.evictions = entry.evictions.max(evictions);
        entry.explicit_evictions = entry.explicit_evictions.max(explicit_evictions);
        entry.pressure_evictions = entry.pressure_evictions.max(pressure_evictions);
        entry.version_evictions = entry.version_evictions.max(version_evictions);
        entry.resident_bytes = resident_bytes;
        if budget_bytes > 0 {
            entry.budget_bytes = budget_bytes;
        }
        entry.models = models;
        entry.updated_at = Some(now);

        let should_push = st
            .last_broadcast
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(500));
        if should_push {
            st.last_broadcast = Some(now);
            Some(build_metrics_snapshot_locked(&st).to_string())
        } else {
            None
        }
    };
    if let Some(payload) = payload_opt {
        let _ = metrics_tx().send(payload);
    }
}

fn build_residency_summary_locked(st: &TokenMetricsState) -> Value {
    let mut ram_hits = 0u64;
    let mut disk_hits = 0u64;
    let mut loads = 0u64;
    let mut reloads = 0u64;
    let mut evictions = 0u64;
    let mut explicit_evictions = 0u64;
    let mut pressure_evictions = 0u64;
    let mut version_evictions = 0u64;
    let mut resident_bytes = 0u64;
    let mut budget_bytes = 0u64;
    let mut resident_workers = 0u64;
    let mut by_model: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();

    for entry in st.residency_by_slot.values() {
        ram_hits = ram_hits.saturating_add(entry.ram_hits);
        disk_hits = disk_hits.saturating_add(entry.disk_hits);
        loads = loads.saturating_add(entry.loads);
        reloads = reloads.saturating_add(entry.reloads);
        evictions = evictions.saturating_add(entry.evictions);
        explicit_evictions = explicit_evictions.saturating_add(entry.explicit_evictions);
        pressure_evictions = pressure_evictions.saturating_add(entry.pressure_evictions);
        version_evictions = version_evictions.saturating_add(entry.version_evictions);

        let active = entry.updated_at.is_some_and(|t| t.elapsed() < Duration::from_secs(120));
        if active && entry.resident_bytes > 0 {
            resident_workers += 1;
            resident_bytes = resident_bytes.saturating_add(entry.resident_bytes);
            budget_bytes = budget_bytes.saturating_add(entry.budget_bytes);
            for (model, shards, bytes) in &entry.models {
                let m = by_model.entry(model.clone()).or_insert((0, 0, 0));
                m.0 += 1;
                m.1 = m.1.saturating_add(*shards);
                m.2 = m.2.saturating_add(*bytes);
            }
        }
    }

    let models_json: serde_json::Map<String, Value> = by_model
        .into_iter()
        .map(|(m, (workers, shards, bytes))| {
            (m, json!({"workers": workers, "shards": shards, "resident_bytes": bytes}))
        })
        .collect();

    json!({
        "cache_hits": ram_hits.saturating_add(disk_hits),
        "ram_hits": ram_hits,
        "disk_hits": disk_hits,
        "loads": loads,
        "reloads": reloads,
        "evictions": evictions,
        "explicit_evictions": explicit_evictions,
        "pressure_evictions": pressure_evictions,
        "version_evictions": version_evictions,
        "resident_bytes": resident_bytes,
        "budget_bytes": budget_bytes,
        "resident_workers": resident_workers,
        "by_model": models_json,
    })
}

fn metrics_tx() -> &'static tokio::sync::broadcast::Sender<String> {
    METRICS_TX.get_or_init(|| tokio::sync::broadcast::channel(128).0)
}

/// Subscribe to real-time token throughput (`tokens/s`, input/output tokens, per-model) SSE pushes.
pub fn subscribe_metrics() -> tokio::sync::broadcast::Receiver<String> {
    metrics_tx().subscribe()
}

fn now_sec() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn push_bucket(buckets: &mut VecDeque<TokenSecBucket>, sec: u64, input: u64, output: u64) {
    if let Some(back) = buckets.back_mut() {
        if back.sec == sec {
            back.input = back.input.saturating_add(input);
            back.output = back.output.saturating_add(output);
        } else {
            buckets.push_back(TokenSecBucket { sec, input, output });
        }
    } else {
        buckets.push_back(TokenSecBucket { sec, input, output });
    }
    let cutoff = sec.saturating_sub(65);
    while buckets.front().is_some_and(|b| b.sec < cutoff) {
        buckets.pop_front();
    }
}

fn summarize_acc(acc: &ModelTokenAcc, cur_sec: u64) -> Value {
    let mut in_1m = 0u64;
    let mut out_1m = 0u64;
    let mut out_10s = 0u64;
    for b in &acc.buckets {
        if b.sec + 60 > cur_sec {
            in_1m = in_1m.saturating_add(b.input);
            out_1m = out_1m.saturating_add(b.output);
        }
        if b.sec + 10 > cur_sec {
            out_10s = out_10s.saturating_add(b.output);
        }
    }
    let live_tps = if out_10s > 0 {
        (out_10s as f64 / 10.0 * 100.0).round() / 100.0
    } else if out_1m > 0 {
        (out_1m as f64 / 60.0 * 100.0).round() / 100.0
    } else {
        0.0
    };
    let decode_tok_s = acc
        .last_decode_tok_s
        .filter(|(at, _)| at.elapsed() < Duration::from_secs(600))
        .map(|(_, v)| (v * 100.0).round() / 100.0)
        .or_else(|| {
            if acc.decode_ms_1h_db > 0 && acc.output_1h_db > 0 {
                Some(((acc.output_1h_db as f64 / (acc.decode_ms_1h_db as f64 / 1000.0)) * 100.0).round() / 100.0)
            } else {
                None
            }
        });
    let input_1h = acc.input_1h_db.saturating_add(acc.live_input_delta);
    let output_1h = acc.output_1h_db.saturating_add(acc.live_output_delta);
    let input_24h = acc.input_24h_db.saturating_add(acc.live_input_delta);
    let output_24h = acc.output_24h_db.saturating_add(acc.live_output_delta);
    let tasks_1h = acc.tasks_1h_db.saturating_add(acc.live_tasks_delta);
    let avg_tps_1h = ((output_1h as f64 / 3600.0) * 100.0).round() / 100.0;
    json!({
        "tokens_per_s": live_tps,
        "decode_tok_per_s": decode_tok_s,
        "avg_tokens_per_s_1h": avg_tps_1h,
        "input_tokens_1m": in_1m,
        "output_tokens_1m": out_1m,
        "input_tokens_1h": input_1h,
        "output_tokens_1h": output_1h,
        "input_tokens_24h": input_24h,
        "output_tokens_24h": output_24h,
        "tasks_1h": tasks_1h,
    })
}

fn build_metrics_snapshot_locked(st: &TokenMetricsState) -> Value {
    let cur_sec = now_sec();
    let mut by_model = serde_json::Map::new();
    let mut models_set: std::collections::BTreeSet<String> = st.known_models.iter().cloned().collect();
    let mut tot_in_1m = 0u64;
    let mut tot_out_1m = 0u64;
    let mut tot_out_10s = 0u64;
    let mut tot_in_1h = 0u64;
    let mut tot_out_1h = 0u64;
    let mut tot_in_24h = 0u64;
    let mut tot_out_24h = 0u64;
    let mut tot_tasks_1h = 0u64;
    let mut tot_decode_ms_1h = 0u64;
    let mut tot_out_1h_db = 0u64;
    let mut latest_decode: Option<(Instant, f64)> = None;

    for (model, acc) in &st.by_model {
        models_set.insert(model.clone());
        let entry = summarize_acc(acc, cur_sec);
        tot_in_1m = tot_in_1m.saturating_add(entry["input_tokens_1m"].as_u64().unwrap_or(0));
        tot_out_1m = tot_out_1m.saturating_add(entry["output_tokens_1m"].as_u64().unwrap_or(0));
        for b in &acc.buckets {
            if b.sec + 10 > cur_sec {
                tot_out_10s = tot_out_10s.saturating_add(b.output);
            }
        }
        tot_in_1h = tot_in_1h.saturating_add(entry["input_tokens_1h"].as_u64().unwrap_or(0));
        tot_out_1h = tot_out_1h.saturating_add(entry["output_tokens_1h"].as_u64().unwrap_or(0));
        tot_in_24h = tot_in_24h.saturating_add(entry["input_tokens_24h"].as_u64().unwrap_or(0));
        tot_out_24h = tot_out_24h.saturating_add(entry["output_tokens_24h"].as_u64().unwrap_or(0));
        tot_tasks_1h = tot_tasks_1h.saturating_add(entry["tasks_1h"].as_u64().unwrap_or(0));
        tot_decode_ms_1h = tot_decode_ms_1h.saturating_add(acc.decode_ms_1h_db);
        tot_out_1h_db = tot_out_1h_db.saturating_add(acc.output_1h_db);
        if let Some((at, v)) = acc.last_decode_tok_s {
            if at.elapsed() < Duration::from_secs(600) && latest_decode.is_none_or(|(prev, _)| at > prev) {
                latest_decode = Some((at, v));
            }
        }
        by_model.insert(model.clone(), entry);
    }

    // Ensure every offered model has an entry so filtering by any model is clean
    for m in &models_set {
        if !by_model.contains_key(m) {
            by_model.insert(m.clone(), summarize_acc(&ModelTokenAcc::default(), cur_sec));
        }
    }

    let tot_live_tps = if tot_out_10s > 0 {
        (tot_out_10s as f64 / 10.0 * 100.0).round() / 100.0
    } else if tot_out_1m > 0 {
        (tot_out_1m as f64 / 60.0 * 100.0).round() / 100.0
    } else {
        0.0
    };
    let tot_decode_tok_s = latest_decode
        .map(|(_, v)| (v * 100.0).round() / 100.0)
        .or_else(|| {
            if tot_decode_ms_1h > 0 && tot_out_1h_db > 0 {
                Some(((tot_out_1h_db as f64 / (tot_decode_ms_1h as f64 / 1000.0)) * 100.0).round() / 100.0)
            } else {
                None
            }
        });
    let tot_avg_1h = ((tot_out_1h as f64 / 3600.0) * 100.0).round() / 100.0;

    let residency = build_residency_summary_locked(st);
    json!({
        "updated_at_ms": now_ms(),
        "window_s": 60,
        "models": models_set.into_iter().collect::<Vec<_>>(),
        "total": {
            "tokens_per_s": tot_live_tps,
            "decode_tok_per_s": tot_decode_tok_s,
            "avg_tokens_per_s_1h": tot_avg_1h,
            "input_tokens_1m": tot_in_1m,
            "output_tokens_1m": tot_out_1m,
            "input_tokens_1h": tot_in_1h,
            "output_tokens_1h": tot_out_1h,
            "input_tokens_24h": tot_in_24h,
            "output_tokens_24h": tot_out_24h,
            "tasks_1h": tot_tasks_1h,
        },
        "by_model": by_model,
        "residency": residency,
        "popularity": st.popularity,
    })
}

/// Public real-time token throughput snapshot (`tokens/s`, input/output tokens, global + per-model).
pub fn metrics_snapshot() -> Value {
    match token_metrics_state().read() {
        Ok(st) => build_metrics_snapshot_locked(&st),
        Err(_) => json!({"updated_at_ms": now_ms(), "window_s": 60, "models": [], "total": {}, "by_model": {}}),
    }
}

/// Record a streaming output token in real time (throttled to ~4 Hz SSE broadcast).
pub fn record_live_output_token(model: &str, count: u64) {
    if count == 0 {
        return;
    }
    let sec = now_sec();
    let now = Instant::now();
    let payload_opt = {
        let Ok(mut st) = token_metrics_state().write() else { return };
        let acc = st.by_model.entry(model.to_owned()).or_default();
        push_bucket(&mut acc.buckets, sec, 0, count);
        acc.live_output_delta = acc.live_output_delta.saturating_add(count);
        let should_push = st
            .last_broadcast
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(250));
        if should_push {
            st.last_broadcast = Some(now);
            Some(build_metrics_snapshot_locked(&st).to_string())
        } else {
            None
        }
    };
    if let Some(payload) = payload_opt {
        let _ = metrics_tx().send(payload);
    }
}

/// Record exact input/output tokens and decode speed when a verified task or session completes.
pub fn record_task_tokens(
    model: &str,
    input_tokens: u64,
    output_tokens: u64,
    decode_wall_s: Option<f64>,
    already_streamed_output: u64,
) {
    let sec = now_sec();
    let now = Instant::now();
    let rem_output = output_tokens.saturating_sub(already_streamed_output);
    let payload_opt = {
        let Ok(mut st) = token_metrics_state().write() else { return };
        let acc = st.by_model.entry(model.to_owned()).or_default();
        if input_tokens > 0 || rem_output > 0 {
            push_bucket(&mut acc.buckets, sec, input_tokens, rem_output);
        }
        acc.live_input_delta = acc.live_input_delta.saturating_add(input_tokens);
        acc.live_output_delta = acc.live_output_delta.saturating_add(rem_output);
        acc.live_tasks_delta = acc.live_tasks_delta.saturating_add(1);
        if let Some(wall) = decode_wall_s.filter(|w| *w > 0.001) {
            if output_tokens > 0 {
                acc.last_decode_tok_s = Some((now, output_tokens as f64 / wall));
            }
        }
        st.last_broadcast = Some(now);
        Some(build_metrics_snapshot_locked(&st).to_string())
    };
    if let Some(payload) = payload_opt {
        let _ = metrics_tx().send(payload);
    }
}

/// Reconcile per-model 1h and 24h token aggregates from Postgres so counters survive restarts.
pub async fn sync_metrics_from_db(db: &PgPool, offered_models: &[String]) -> anyhow::Result<()> {
    let rows = sqlx::query(
        "SELECT model,
                COALESCE(sum(input_tokens) FILTER (WHERE at > now() - interval '1 hour'), 0)::bigint AS in_1h,
                COALESCE(sum(output_tokens) FILTER (WHERE at > now() - interval '1 hour'), 0)::bigint AS out_1h,
                COALESCE(sum(tasks_verified) FILTER (WHERE at > now() - interval '1 hour'), 0)::bigint AS tasks_1h,
                COALESCE(sum(decode_wall_ms) FILTER (WHERE at > now() - interval '1 hour'), 0)::bigint AS decode_ms_1h,
                COALESCE(sum(input_tokens), 0)::bigint AS in_24h,
                COALESCE(sum(output_tokens), 0)::bigint AS out_24h
         FROM network_model_counters
         WHERE at > now() - interval '24 hours'
         GROUP BY model",
    )
    .fetch_all(db)
    .await?;

    let payload = {
        let Ok(mut st) = token_metrics_state().write() else { return Ok(()) };
        st.known_models = offered_models.to_vec();
        // Reset DB-backed baseline for all models before applying fresh DB sums
        for acc in st.by_model.values_mut() {
            acc.input_1h_db = 0;
            acc.output_1h_db = 0;
            acc.tasks_1h_db = 0;
            acc.decode_ms_1h_db = 0;
            acc.input_24h_db = 0;
            acc.output_24h_db = 0;
            acc.live_input_delta = 0;
            acc.live_output_delta = 0;
            acc.live_tasks_delta = 0;
        }
        for r in &rows {
            let model: String = r.get("model");
            let acc = st.by_model.entry(model).or_default();
            acc.input_1h_db = r.get::<i64, _>("in_1h").max(0) as u64;
            acc.output_1h_db = r.get::<i64, _>("out_1h").max(0) as u64;
            acc.tasks_1h_db = r.get::<i64, _>("tasks_1h").max(0) as u64;
            acc.decode_ms_1h_db = r.get::<i64, _>("decode_ms_1h").max(0) as u64;
            acc.input_24h_db = r.get::<i64, _>("in_24h").max(0) as u64;
            acc.output_24h_db = r.get::<i64, _>("out_24h").max(0) as u64;
        }
        build_metrics_snapshot_locked(&st).to_string()
    };
    let _ = metrics_tx().send(payload);
    Ok(())
}

fn activity_state() -> &'static RwLock<ActivityState> {
    ACTIVITY.get_or_init(|| {
        RwLock::new(ActivityState {
            tiles: BTreeMap::new(),
            recent: VecDeque::with_capacity(48),
            version: 0,
        })
    })
}

fn activity_tx() -> &'static tokio::sync::broadcast::Sender<String> {
    ACTIVITY_TX.get_or_init(|| tokio::sync::broadcast::channel(128).0)
}

/// Stable-per-process opaque slot tag (`w-<8hex>`) with zero reversible PII or worker IDs.
pub fn anonymize_worker_id(worker_id: &str) -> String {
    let salt = ANON_SALT.get_or_init(|| {
        let mut b = [0u8; 16];
        rand::RngCore::fill_bytes(&mut rand::thread_rng(), &mut b);
        b
    });
    let mut h = Sha256::new();
    h.update(salt);
    h.update(worker_id.as_bytes());
    let d = h.finalize();
    format!("w-{:02x}{:02x}{:02x}{:02x}", d[0], d[1], d[2], d[3])
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn parse_caps_summary(caps: &Value) -> (bool, u32, f32) {
    let mut gpu = false;
    let mut threads = 0u32;
    let mut mem_bytes = 0u64;
    if let Some(arr) = caps.as_array() {
        for item in arr.iter().filter_map(Value::as_str) {
            if item == "accel:gpu" {
                gpu = true;
            } else if let Some(v) = item.strip_prefix("threads:") {
                if let Ok(n) = v.parse::<u32>() {
                    threads = n.min(4096);
                }
            } else if let Some(v) = item.strip_prefix("mem:") {
                if let Ok(n) = v.parse::<u64>() {
                    mem_bytes = n.min(1 << 44);
                }
            }
        }
    }
    let mem_gib = ((mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() as f32 / 10.0;
    (gpu, threads, mem_gib)
}

/// Build the strictly privacy-preserving public anonymous worker block snapshot (Section 18).
///
/// PRIVACY INVARIANT:
/// Never exposes worker names, worker IDs, stable slot IDs, hardware specs (CPU/GPU/RAM/disk),
/// loaded models/shards, utilization, earnings, or per-worker transition histories.
/// Returns ONLY coarse aggregate counts and state-ordered ephemeral blocks (`available`, `busy`, `other`).
fn build_workers_snapshot_locked(st: &ActivityState) -> Value {
    let mut available = 0usize;
    let mut busy = 0usize;
    let mut other = 0usize;

    for w in st.tiles.values() {
        match w.activity.as_str() {
            "idle" | "waiting" => available += 1,
            "process" | "load" | "unload" => busy += 1,
            _ => other += 1,
        }
    }

    let total = available + busy + other;
    let mut blocks: Vec<Value> = Vec::with_capacity(total);
    for _ in 0..available {
        blocks.push(json!({ "key": format!("b-{}", blocks.len()), "state": "available" }));
    }
    for _ in 0..busy {
        blocks.push(json!({ "key": format!("b-{}", blocks.len()), "state": "busy" }));
    }
    for _ in 0..other {
        blocks.push(json!({ "key": format!("b-{}", blocks.len()), "state": "other" }));
    }

    json!({
        "version": st.version,
        "updated_at_ms": now_ms(),
        "total": total,
        "counts": {
            "available": available,
            "busy": busy,
            "other": other,
        },
        "blocks": blocks,
    })
}

/// Public cached snapshot of strictly anonymous worker status blocks for `/v1/network/workers`.
pub fn workers_snapshot() -> Value {
    match activity_state().read() {
        Ok(st) => build_workers_snapshot_locked(&st),
        Err(_) => json!({"version": 0, "total": 0, "counts": {"available": 0, "busy": 0, "other": 0}, "blocks": []}),
    }
}

/// Subscribe to instant anonymized worker activity updates (SSE push).
pub fn subscribe_workers() -> tokio::sync::broadcast::Receiver<String> {
    activity_tx().subscribe()
}

/// Transition a worker into a job: if it previously held a different model/shard, emit `unload`
/// first and then `load`; if it already holds the exact model/shard warm, go straight to `process`.
pub fn prepare_worker_load(
    worker_id: &str,
    model: &str,
    shard: &str,
    caps: Option<&Value>,
) {
    let slot_id = anonymize_worker_id(worker_id);
    let prev = activity_state()
        .read()
        .ok()
        .and_then(|st| st.tiles.get(&slot_id).map(|t| (t.model.clone(), t.shard.clone())));
    match prev {
        Some((Some(pm), Some(ps))) if pm == model && ps == shard => {
            record_worker_event(worker_id, "process", Some(model), Some(shard), None, caps);
        }
        Some((Some(pm), ps)) if pm != model || ps.as_deref() != Some(shard) => {
            record_worker_event(worker_id, "unload", Some(&pm), ps.as_deref(), None, caps);
            record_worker_event(worker_id, "load", Some(model), Some(shard), None, caps);
        }
        _ => {
            record_worker_event(worker_id, "load", Some(model), Some(shard), None, caps);
        }
    }
}

/// Record a real-time state transition for a worker and broadcast immediately to `/stats` listeners.
/// Workers that go `offline` or become `invalid` are removed immediately so they disappear from the grid.
pub fn record_worker_event(
    worker_id: &str,
    activity: &str,
    model: Option<&str>,
    shard: Option<&str>,
    shard_count: Option<u32>,
    caps: Option<&Value>,
) {
    let slot_id = anonymize_worker_id(worker_id);
    let ts = now_ms();
    let now = Instant::now();
    let payload_opt = {
        let Ok(mut st) = activity_state().write() else { return };
        if matches!(activity, "offline" | "invalid") {
            if st.tiles.remove(&slot_id).is_some() {
                st.version += 1;
                Some(build_workers_snapshot_locked(&st).to_string())
            } else {
                None
            }
        } else {
            let prev_act = st.tiles.get(&slot_id).map(|t| t.activity.clone());
            let prev_model = st.tiles.get(&slot_id).and_then(|t| t.model.clone());
            let prev_shard = st.tiles.get(&slot_id).and_then(|t| t.shard.clone());
            let (gpu, threads, mem_gib) = caps
                .map(parse_caps_summary)
                .or_else(|| st.tiles.get(&slot_id).map(|t| (t.gpu, t.threads, t.mem_gib)))
                .unwrap_or((false, 0, 0.0));

            let normalized = if activity == "newly_connected" { "waiting" } else { activity };
            let prev_changed_at = st.tiles.get(&slot_id).map(|t| t.changed_at);
            let effective_activity = if normalized == "heartbeat" {
                match st.tiles.get(&slot_id) {
                    Some(t) if t.activity == "unload" && t.changed_at.elapsed() >= Duration::from_secs(6) => {
                        if t.model.is_some() { "idle" } else { "waiting" }
                    }
                    Some(_) => {
                        if let Some(tile) = st.tiles.get_mut(&slot_id) {
                            tile.last_seen = now;
                        }
                        return;
                    }
                    None => "waiting",
                }
            } else {
                normalized
            };

            let next_model = model.map(str::to_owned).or(prev_model.clone());
            let next_shard = shard.map(str::to_owned).or(prev_shard.clone());
            let next_sc = shard_count.or_else(|| st.tiles.get(&slot_id).and_then(|t| t.shard_count));
            let changed = prev_act.as_deref() != Some(effective_activity)
                || prev_model != next_model
                || prev_shard != next_shard;

            let transitions = st.tiles.get(&slot_id).map_or(1, |t| if changed { t.transitions + 1 } else { t.transitions });
            st.tiles.insert(
                slot_id.clone(),
                WorkerTile {
                    slot_id: slot_id.clone(),
                    activity: effective_activity.to_owned(),
                    model: next_model.clone(),
                    shard: next_shard.clone(),
                    shard_count: next_sc,
                    gpu,
                    threads,
                    mem_gib,
                    updated_at_ms: ts,
                    transitions,
                    changed_at: if changed { now } else { prev_changed_at.unwrap_or(now) },
                    last_seen: now,
                },
            );
            if changed {
                st.version += 1;
                st.recent.push_front(WorkerTransition {
                    at_ms: ts,
                    slot_id,
                    activity: effective_activity.to_owned(),
                    model: next_model,
                    shard: next_shard,
                });
                while st.recent.len() > 40 {
                    st.recent.pop_back();
                }
                Some(build_workers_snapshot_locked(&st).to_string())
            } else {
                None
            }
        }
    };
    if let Some(payload) = payload_opt {
        let _ = activity_tx().send(payload);
    }
}

/// Reconcile real-time worker activity tiles against Postgres (only active, online, non-quarantined
/// workers stay on the grid; offline or invalid workers are removed immediately).
pub async fn sync_workers_from_db(db: &PgPool) -> anyhow::Result<()> {
    let rows = sqlx::query(
        "SELECT w.id, w.state, w.capabilities,
                (w.last_seen_at IS NOT NULL AND w.last_seen_at > now() - interval '20 seconds') AS online,
                (SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id) AS active_sessions,
                COALESCE(CASE WHEN p.override_until > now() THEN p.tier_override END, p.tier, 'probation') AS tier,
                c.model AS cached_model,
                c.piece_start,
                c.piece_end,
                COALESCE(jsonb_array_length(c.shard_digests), 0)::int AS shard_cnt
         FROM workers w
         LEFT JOIN worker_perf p ON p.worker_id = w.id
         LEFT JOIN LATERAL (
             SELECT model, piece_start, piece_end, shard_digests
             FROM worker_model_cache
             WHERE worker_id = w.id AND loaded_at > now() - interval '30 days'
             ORDER BY loaded_at DESC
             LIMIT 1
         ) c ON true
         WHERE w.last_seen_at > now() - interval '20 seconds'
           AND w.state IN ('online', 'available', 'paused')
           AND COALESCE(CASE WHEN p.override_until > now() THEN p.tier_override END, p.tier, 'probation') <> 'quarantined'
         ORDER BY w.last_seen_at DESC NULLS LAST
         LIMIT 2048",
    )
    .fetch_all(db)
    .await?;

    let now = Instant::now();
    let ts = now_ms();
    let payload_opt = {
        let Ok(mut st) = activity_state().write() else { return Ok(()) };
        let mut any_changed = false;
        let mut seen = std::collections::HashSet::with_capacity(rows.len());

        for r in &rows {
            let wid: String = r.get("id");
            let wstate: String = r.get("state");
            let online: bool = r.get("online");
            let tier: String = r.get("tier");
            if !online || wstate == "offline" || wstate == "outdated" || tier == "quarantined" {
                continue;
            }
            let slot_id = anonymize_worker_id(&wid);
            seen.insert(slot_id.clone());
            let busy: i64 = r.get("active_sessions");
            let caps: Value = r.get("capabilities");
            let (gpu, threads, mem_gib) = parse_caps_summary(&caps);
            let cached_model: Option<String> = r.get("cached_model");
            let p_start: Option<i32> = r.get("piece_start");
            let p_end: Option<i32> = r.get("piece_end");
            let shard_cnt: i32 = r.get("shard_cnt");
            let cached_shard = match (p_start, p_end) {
                (Some(a), Some(b)) if b > a => Some(format!("L{a}..{b}")),
                _ => None,
            };
            let sc_opt = if shard_cnt > 0 { Some(shard_cnt as u32) } else { None };

            let prev = st.tiles.get(&slot_id).cloned();
            let next_model = cached_model.or_else(|| prev.as_ref().and_then(|t| t.model.clone()));
            let next_shard = cached_shard.or_else(|| prev.as_ref().and_then(|t| t.shard.clone()));
            let next_sc = sc_opt.or_else(|| prev.as_ref().and_then(|t| t.shard_count));

            let desired = if busy > 0 {
                match prev.as_ref().map(|t| t.activity.as_str()) {
                    Some("load") if prev.as_ref().is_some_and(|t| t.changed_at.elapsed() < Duration::from_secs(45)) => "load",
                    _ => "process",
                }
            } else {
                match prev.as_ref().map(|t| t.activity.as_str()) {
                    Some("unload") if prev.as_ref().is_some_and(|t| t.changed_at.elapsed() < Duration::from_secs(6)) => "unload",
                    Some("load") if prev.as_ref().is_some_and(|t| t.changed_at.elapsed() < Duration::from_secs(20)) => "load",
                    _ if next_model.is_some() => "idle",
                    _ => "waiting",
                }
            };

            let changed = prev.as_ref().is_none_or(|p| {
                p.activity != desired || p.model != next_model || p.shard != next_shard || p.gpu != gpu
            });
            let transitions = prev.as_ref().map_or(1, |p| if changed { p.transitions + 1 } else { p.transitions });
            st.tiles.insert(
                slot_id.clone(),
                WorkerTile {
                    slot_id: slot_id.clone(),
                    activity: desired.to_owned(),
                    model: next_model.clone(),
                    shard: next_shard.clone(),
                    shard_count: next_sc,
                    gpu,
                    threads,
                    mem_gib,
                    updated_at_ms: if changed { ts } else { prev.as_ref().map_or(ts, |p| p.updated_at_ms) },
                    transitions,
                    changed_at: if changed { now } else { prev.as_ref().map_or(now, |p| p.changed_at) },
                    last_seen: now,
                },
            );
            if changed {
                any_changed = true;
                st.recent.push_front(WorkerTransition {
                    at_ms: ts,
                    slot_id,
                    activity: desired.to_owned(),
                    model: next_model,
                    shard: next_shard,
                });
                while st.recent.len() > 40 {
                    st.recent.pop_back();
                }
            }
        }

        // Immediately remove any tile that is no longer online & valid in Postgres
        let before = st.tiles.len();
        st.tiles.retain(|k, _| seen.contains(k));
        if st.tiles.len() != before {
            any_changed = true;
        }
        if any_changed {
            st.version += 1;
            Some(build_workers_snapshot_locked(&st).to_string())
        } else {
            None
        }
    };
    if let Some(payload) = payload_opt {
        let _ = activity_tx().send(payload);
    }
    Ok(())
}

fn sample_every() -> Duration {
    Duration::from_secs(std::env::var("LATENT0_NETWORK_SAMPLE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 300))
}

fn retention_days() -> i64 {
    std::env::var("LATENT0_NETWORK_RETENTION_DAYS").ok().and_then(|v| v.parse().ok()).unwrap_or(30).clamp(1, 3650)
}

const CONNECTED: &str = "w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds'";

/// Advertised integer capability `prefix:<n>` of a worker, as SQL, clamped to 2^40 (a worker
/// cannot overflow the network sums: aggregates use numeric arithmetic anyway).
fn cap_sql(prefix: &str) -> String {
    format!("LEAST(COALESCE((SELECT substr(c, {})::numeric FROM jsonb_array_elements_text(w.capabilities) c WHERE c ~ '^{prefix}:[0-9]{{1,18}}$' LIMIT 1), 0), 1099511627776)", prefix.len() + 2)
}

/// Small counts that could reveal one user's activity (when a request finished, how long its
/// answer was) are suppressed: 0 stays 0, 1..k-1 become null ("fewer than k").
fn coarse(n: i64, k: i64) -> Value {
    if n == 0 || n >= k { json!(n) } else { Value::Null }
}

/// k for suppressing user-activity counts (`LATENT0_NETWORK_MIN_COUNT`, default 5).
fn min_count() -> i64 {
    std::env::var("LATENT0_NETWORK_MIN_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(5).max(1)
}

/// Default verified Shamir quorum size (`t=2, n=4` distributed Freivalds) used for warm-fleet sizing.
const WARM_GOAL_SHARES: u64 = 4;
/// Typical consumer contributor RAM budget (8 GiB) used to translate required warm RAM into
/// an equivalent node count.
const WARM_GOAL_REF_NODE_RAM_BYTES: u64 = 8u64 << 30;
/// Exact inverse of `scheduler::need(b) = b + b/10 + 256 MiB` for an 8 GiB reference node.
const WARM_GOAL_USABLE_WEIGHT_PER_NODE: u64 =
    ((WARM_GOAL_REF_NODE_RAM_BYTES - (256u64 << 20)) * 10) / 11;

struct RegisteredModelFootprint {
    model: String,
    layer_bytes: Option<Vec<u64>>,
    ready: bool,
    warm: bool,
}

/// Partition contiguous layers greedily into the minimum number of pieces whose `scheduler::need`
/// fits within `ref_node_ram`. Returns `(pieces_per_party, total_ram_per_party_bytes)`.
fn pack_model_pieces_for_ref_node(layer_bytes: &[u64], ref_node_ram: u64) -> (u64, u64) {
    if layer_bytes.is_empty() {
        return (1, crate::scheduler::need(0));
    }
    let usable = ((ref_node_ram.saturating_sub(256u64 << 20)) * 10) / 11;
    let mut pieces = 0u64;
    let mut ram_per_party = 0u64;
    let mut cur = 0u64;
    for &lb in layer_bytes {
        if cur > 0 && cur.saturating_add(lb) > usable {
            pieces += 1;
            ram_per_party = ram_per_party.saturating_add(crate::scheduler::need(cur));
            cur = lb;
        } else {
            cur = cur.saturating_add(lb);
        }
    }
    if cur > 0 || pieces == 0 {
        pieces += 1;
        ram_per_party = ram_per_party.saturating_add(crate::scheduler::need(cur));
    }
    (pieces, ram_per_party)
}

fn next_replica_tier(current_replicas: u64) -> u64 {
    match current_replicas {
        0 => 1,
        1 => 2,
        2 => 3,
        3..=4 => 5,
        5..=9 => 10,
        n => ((n / 10) + 1) * 10,
    }
}

fn frontier_headroom_label(spare_ram_bytes: u64) -> &'static str {
    let gib = spare_ram_bytes / (1u64 << 30);
    if gib >= 1200 {
        "Enough spare RAM to warm-load a 400B+ frontier model (Q4) or 150B+ (i16)"
    } else if gib >= 320 {
        "Enough spare RAM to warm-load a 100B+ MoE or 70B+ dense model"
    } else if gib >= 80 {
        "Enough spare RAM to warm-load a 30B+ model"
    } else if gib >= 24 {
        "Enough spare RAM to warm-load a 7B–14B model"
    } else {
        "Full catalog fits warm — additional nodes add parallel replicas and instant failover"
    }
}

/// Dynamically compute what it takes to keep EVERY registered model warm in RAM simultaneously
/// across `n=4` (`t=2, n=4`) independent operators, plus the automatic post-milestone state once
/// the connected fleet reaches 100% warm coverage.
fn compute_warm_fleet_goal(
    footprints: &[RegisteredModelFootprint],
    connected_nodes: u64,
    connected_ram_bytes: u64,
    auth_accounts: u64,
) -> Value {
    let shares = WARM_GOAL_SHARES;
    let ref_ram = WARM_GOAL_REF_NODE_RAM_BYTES;
    let mut total_weight_bytes = 0u64;
    let mut total_ram_per_party = 0u64;
    let mut total_dedicated_pieces = 0u64;
    let mut estimated_count = 0usize;
    let mut per_model: Vec<(u64, Value)> = Vec::with_capacity(footprints.len());

    for fp in footprints {
        let (weight_bytes, pieces_per_party, ram_per_party, estimated) = match &fp.layer_bytes {
            Some(lb) if !lb.is_empty() => {
                let wb: u64 = lb.iter().copied().sum();
                let (p, rpp) = pack_model_pieces_for_ref_node(lb, ref_ram);
                (wb, p, rpp, false)
            }
            _ => {
                estimated_count += 1;
                let fallback_w = 1u64 << 30; // conservative 1 GiB estimate if manifest not yet cached
                (fallback_w, 1, crate::scheduler::need(fallback_w), true)
            }
        };
        let warm_ram_bytes = ram_per_party.saturating_mul(shares);
        let nodes_needed = pieces_per_party.saturating_mul(shares);
        total_weight_bytes = total_weight_bytes.saturating_add(weight_bytes);
        total_ram_per_party = total_ram_per_party.saturating_add(ram_per_party);
        total_dedicated_pieces = total_dedicated_pieces.saturating_add(pieces_per_party);
        per_model.push((
            weight_bytes,
            json!({
                "model": fp.model,
                "weight_bytes": weight_bytes,
                "ram_per_party_bytes": ram_per_party,
                "warm_ram_bytes": warm_ram_bytes,
                "pieces_per_party": pieces_per_party,
                "nodes_needed": nodes_needed,
                "ready": fp.ready,
                "warm": fp.warm,
                "estimated": estimated,
            }),
        ));
    }
    per_model.sort_by_key(|(wb, _)| *wb);

    let total_warm_ram_bytes = total_ram_per_party.saturating_mul(shares);
    // Pack smaller models into shared 8 GiB node RAM budgets per party (always a multiple of `shares`).
    let nodes_per_party = if total_ram_per_party == 0 {
        1
    } else {
        total_ram_per_party.div_ceil(ref_ram).max(1)
    };
    let target_nodes = nodes_per_party.saturating_mul(shares);
    let dedicated_slot_nodes = total_dedicated_pieces.max(1).saturating_mul(shares);

    let ram_coverage_ratio = if total_warm_ram_bytes > 0 {
        connected_ram_bytes as f64 / total_warm_ram_bytes as f64
    } else {
        0.0
    };
    let node_coverage_ratio = if target_nodes > 0 {
        connected_nodes as f64 / target_nodes as f64
    } else {
        0.0
    };
    let operator_quorum_met = auth_accounts >= shares;
    let warm_models_count = footprints.iter().filter(|f| f.warm).count();
    let ready_models_count = footprints.iter().filter(|f| f.ready).count();
    let all_models_warm = !footprints.is_empty() && warm_models_count >= footprints.len();
    let capacity_reached =
        !footprints.is_empty() && connected_ram_bytes >= total_warm_ram_bytes && operator_quorum_met;

    let status = if capacity_reached && all_models_warm {
        "full_warm_unlocked"
    } else if capacity_reached {
        "warming"
    } else {
        "building"
    };

    let warm_replicas_possible = if total_warm_ram_bytes > 0 && operator_quorum_met {
        connected_ram_bytes / total_warm_ram_bytes
    } else {
        0
    };
    let next_tier_replicas = next_replica_tier(warm_replicas_possible);
    let next_tier_ram_bytes = total_warm_ram_bytes.saturating_mul(next_tier_replicas);
    let next_tier_nodes = target_nodes.saturating_mul(next_tier_replicas);
    let spare_ram_bytes = connected_ram_bytes.saturating_sub(total_warm_ram_bytes);

    // Dynamic milestone markers along the 0 -> 1x bar (cumulative RAM-packed nodes by sorted model size)
    let mut cum_ram_party = 0u64;
    let mut milestones: Vec<Value> = Vec::new();
    for (_, item) in &per_model {
        cum_ram_party = cum_ram_party.saturating_add(item["ram_per_party_bytes"].as_u64().unwrap_or(0));
        let cum_nodes = cum_ram_party.div_ceil(ref_ram).max(1).saturating_mul(shares);
        let short_name = item["model"]
            .as_str()
            .unwrap_or("")
            .rsplit('/')
            .next()
            .unwrap_or("")
            .replace("-Instruct", "");
        milestones.push(json!({
            "model": short_name,
            "cumulative_nodes": cum_nodes,
            "cumulative_ram_bytes": cum_ram_party.saturating_mul(shares),
        }));
    }

    json!({
        "status": status,
        "basis": "registered_manifests",
        "shares": shares,
        "ref_node_ram_bytes": ref_ram,
        "usable_weight_per_node_bytes": WARM_GOAL_USABLE_WEIGHT_PER_NODE,
        "registered_models": footprints.len(),
        "ready_models": ready_models_count,
        "warm_models": warm_models_count,
        "estimated_models": estimated_count,
        "total_weight_bytes": total_weight_bytes,
        "total_ram_per_party_bytes": total_ram_per_party,
        "total_warm_ram_bytes": total_warm_ram_bytes,
        "target_nodes": target_nodes,
        "dedicated_slot_nodes": dedicated_slot_nodes,
        "connected_nodes": connected_nodes,
        "connected_ram_bytes": connected_ram_bytes,
        "ram_coverage_ratio": ram_coverage_ratio,
        "node_coverage_ratio": node_coverage_ratio,
        "operator_quorum_met": operator_quorum_met,
        "capacity_reached": capacity_reached,
        "all_models_warm": all_models_warm,
        "warm_replicas_possible": warm_replicas_possible,
        "next_tier_replicas": next_tier_replicas,
        "next_tier_ram_bytes": next_tier_ram_bytes,
        "next_tier_nodes": next_tier_nodes,
        "spare_ram_bytes": spare_ram_bytes,
        "frontier_headroom_label": frontier_headroom_label(spare_ram_bytes),
        "milestones": milestones,
        "models": per_model.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
    })
}

/// Current aggregate state (counts and sums only).
pub async fn compute(db: &PgPool, models: &[String]) -> anyhow::Result<Value> {
    let threads = cap_sql("threads");
    let mem = cap_sql("mem");
    let disk = cap_sql("disk");
    let gpus_cap = cap_sql("gpus");
    let vram = cap_sql("vram");
    let load = "(SELECT count(*) FROM task_workers tw WHERE tw.worker_id=w.id)";
    let q = format!(
        "SELECT count(*) AS connected,
                count(*) FILTER (WHERE {load} < w.session_slots) AS available,
                count(*) FILTER (WHERE {load} > 0) AS busy,
                count(*) FILTER (WHERE w.capabilities ? 'accel:gpu') AS gpu,
                count(*) FILTER (WHERE w.capabilities ? 'quant:q4_g32' OR w.capabilities ? 'q4') AS q4_workers,
                LEAST(COALESCE(sum({threads}), 0), 9e18)::bigint AS threads_adv,
                LEAST(COALESCE(sum({threads} * GREATEST(w.session_slots - {load}, 0) / GREATEST(w.session_slots, 1)), 0), 9e18)::bigint AS threads_avail,
                LEAST(COALESCE(sum({mem} * w.session_slots), 0), 9e18)::bigint AS mem_adv,
                LEAST(COALESCE(sum({mem} * GREATEST(w.session_slots - {load}, 0)), 0), 9e18)::bigint AS mem_avail,
                LEAST(COALESCE(sum({disk}), 0), 9e18)::bigint AS disk_adv,
                LEAST(COALESCE(sum(CASE WHEN {gpus_cap} > 0 THEN {gpus_cap} WHEN w.capabilities ? 'accel:gpu' THEN 1 ELSE 0 END), 0), 9e18)::bigint AS gpus_total,
                LEAST(COALESCE(sum(CASE WHEN {vram} > 0 THEN {vram} WHEN w.capabilities ? 'gpu_unified:1' THEN ({mem} * w.session_slots * 3 / 4) ELSE 0 END), 0), 9e18)::bigint AS vram_adv,
                count(*) FILTER (WHERE w.capabilities ? 'gpu_unified:1') AS unified_gpus,
                COALESCE(sum({load}), 0)::bigint AS sessions,
                count(DISTINCT w.user_id) FILTER (WHERE w.user_id <> '00000000-0000-0000-0000-000000000001'::uuid) AS auth_accounts,
                count(*) FILTER (WHERE w.user_id = '00000000-0000-0000-0000-000000000001'::uuid) AS anon_workers,
                count(DISTINCT COALESCE((SELECT c FROM jsonb_array_elements_text(w.capabilities) c WHERE c LIKE 'operator:_%' LIMIT 1), w.id)) AS domains
         FROM workers w WHERE {CONNECTED}"
    );
    let r = sqlx::query(&q).fetch_one(db).await?;
    let registered: i64 = sqlx::query_scalar("SELECT count(*) FROM workers").fetch_one(db).await?;
    let window = sqlx::query(
        "SELECT COALESCE(sum(tasks_verified), 0)::bigint AS ok, COALESCE(sum(tasks_failed), 0)::bigint AS failed, COALESCE(sum(tokens_verified), 0)::bigint AS tokens
         FROM network_counters WHERE at > now() - interval '1 hour'",
    )
    .fetch_one(db)
    .await?;
    // All-time cumulative totals across settled private sessions, completed hosted tasks, and
    // aggregate counters (takes GREATEST so pruned counter rows never reduce cumulative totals).
    let cum_counters = sqlx::query(
        "SELECT COALESCE(sum(tasks_verified), 0)::bigint AS ok, COALESCE(sum(tokens_verified), 0)::bigint AS tokens
         FROM network_counters",
    )
    .fetch_one(db)
    .await?;
    let cum_model = sqlx::query(
        "SELECT COALESCE(sum(input_tokens), 0)::bigint AS in_toks,
                COALESCE(sum(output_tokens), 0)::bigint AS out_toks
         FROM network_model_counters",
    )
    .fetch_one(db)
    .await?;
    let cum_sessions = sqlx::query(
        "SELECT count(*)::bigint AS n,
                COALESCE(sum(prompt_tokens), 0)::bigint AS in_toks,
                COALESCE(sum(completion_tokens), 0)::bigint AS out_toks
         FROM inference_sessions WHERE state='settled'",
    )
    .fetch_one(db)
    .await?;
    let cum_tasks = sqlx::query(
        "SELECT count(*)::bigint AS n,
                COALESCE(sum(COALESCE((result->'usage'->>'prompt_tokens')::bigint, 0)), 0)::bigint AS in_toks,
                COALESCE(sum(COALESCE((result->'usage'->>'completion_tokens')::bigint, 0)), 0)::bigint AS out_toks
         FROM tasks WHERE status='completed'",
    )
    .fetch_one(db)
    .await?;
    let cumulative_completed_requests = cum_counters
        .get::<i64, _>("ok")
        .max(cum_sessions.get::<i64, _>("n").saturating_add(cum_tasks.get::<i64, _>("n")));
    let cumulative_input_tokens = cum_model
        .get::<i64, _>("in_toks")
        .max(cum_sessions.get::<i64, _>("in_toks").saturating_add(cum_tasks.get::<i64, _>("in_toks")));
    let cumulative_output_tokens = cum_counters
        .get::<i64, _>("tokens")
        .max(cum_model.get::<i64, _>("out_toks"))
        .max(cum_sessions.get::<i64, _>("out_toks").saturating_add(cum_tasks.get::<i64, _>("out_toks")));
    let cumulative_total_tokens = cumulative_input_tokens.saturating_add(cumulative_output_tokens);

    // Per-operator aggregate online capacity to distinguish registered catalog models from
    // models that can actually be scheduled for inference on the currently connected fleet.
    let op_cap_q = format!(
        "SELECT CASE WHEN w.user_id <> '00000000-0000-0000-0000-000000000001'::uuid THEN w.user_id::text
                     ELSE COALESCE((SELECT c FROM jsonb_array_elements_text(w.capabilities) c WHERE c LIKE 'operator:_%' LIMIT 1), w.id)
                END AS op_key,
                LEAST(COALESCE(sum({mem} * w.session_slots), 0), 9e18)::bigint AS op_mem,
                LEAST(COALESCE(sum(GREATEST({disk}, {mem} * w.session_slots)), 0), 9e18)::bigint AS op_disk
         FROM workers w WHERE {CONNECTED}
         GROUP BY op_key"
    );
    let op_caps: Vec<(String, u64, u64)> = sqlx::query(&op_cap_q)
        .fetch_all(db)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|row| {
            (
                row.get::<String, _>("op_key"),
                row.get::<i64, _>("op_mem").max(0) as u64,
                row.get::<i64, _>("op_disk").max(0) as u64,
            )
        })
        .collect();
    let warm_rows = sqlx::query(&format!(
        "SELECT c.model, count(DISTINCT CASE WHEN w.user_id <> '00000000-0000-0000-0000-000000000001'::uuid THEN w.user_id::text
                                             ELSE COALESCE((SELECT cap FROM jsonb_array_elements_text(w.capabilities) cap WHERE cap LIKE 'operator:_%' LIMIT 1), w.id)
                                        END)::bigint AS warm_ops
         FROM (
             SELECT worker_id, model FROM worker_model_cache WHERE loaded_at > now() - interval '30 days'
             UNION
             SELECT worker_id, model FROM worker_prefetch WHERE at > now() - interval '6 hours'
         ) c
         JOIN workers w ON w.id = c.worker_id
         WHERE {CONNECTED}
         GROUP BY c.model"
    ))
    .fetch_all(db)
    .await
    .unwrap_or_default();
    let warm_ops_by_model: std::collections::HashMap<String, i64> = warm_rows
        .into_iter()
        .map(|row| (row.get::<String, _>("model"), row.get::<i64, _>("warm_ops")))
        .collect();

    let mut ready_models: Vec<String> = Vec::new();
    let mut warm_models: Vec<String> = Vec::new();
    let mut footprints: Vec<RegisteredModelFootprint> = Vec::with_capacity(models.len());
    for m in models {
        let layer_bytes = crate::scheduler::kernel_layer_bytes(m);
        let model_bytes: u64 = layer_bytes
            .as_ref()
            .map(|v| v.iter().copied().sum())
            .unwrap_or(0);
        // Each party needs enough aggregate disk/RAM across its workers to hold the model
        // (and at least 512 MiB of RAM to stream layers).
        let eligible_ops = op_caps
            .iter()
            .filter(|(_, mem_b, disk_b)| {
                let cap_b = (*disk_b).max(*mem_b);
                *mem_b >= (512 << 20) && (model_bytes == 0 || cap_b >= model_bytes)
            })
            .count();
        let is_ready = eligible_ops >= 2;
        if is_ready {
            ready_models.push(m.clone());
        }
        let is_warm = warm_ops_by_model.get(m).copied().unwrap_or(0) >= 2;
        if is_warm {
            warm_models.push(m.clone());
        }
        footprints.push(RegisteredModelFootprint {
            model: m.clone(),
            layer_bytes,
            ready: is_ready,
            warm: is_warm,
        });
    }

    let active_tasks: i64 = sqlx::query_scalar("SELECT count(*) FROM tasks WHERE status='processing'").fetch_one(db).await?;
    let connected: i64 = r.get("connected");
    let mem_adv: i64 = r.get("mem_adv");
    let auth_accounts: i64 = r.get("auth_accounts");
    let anon_workers: i64 = r.get("anon_workers");
    let domains: i64 = r.get("domains");
    let warm_goal = compute_warm_fleet_goal(
        &footprints,
        connected.max(0) as u64,
        mem_adv.max(0) as u64,
        auth_accounts.max(0) as u64,
    );
    let dynamic_node_goal = warm_goal["target_nodes"].as_u64().unwrap_or(WARM_GOAL_SHARES);
    let tokens_hour: i64 = window.get("tokens");
    let tasks_hour: i64 = window.get("ok");
    let k = min_count();
    // user-activity counts are suppressed below k (tokens too when the task count is small)
    let tokens_pub = if tasks_hour == 0 || tasks_hour >= k { json!(tokens_hour) } else { Value::Null };
    Ok(json!({
        "workers": {
            "connected": connected,
            "available": r.get::<i64, _>("available"),
            "busy": r.get::<i64, _>("busy"),
            "gpu_capable": r.get::<i64, _>("gpu"),
            "registered": registered,
            "community_goal": dynamic_node_goal,
        },
        "warm_goal": warm_goal,
        "capacity": {
            // advertised by workers (their permitted limits), not benchmark-verified
            "cpu_threads_advertised": r.get::<i64, _>("threads_adv"),
            "cpu_threads_available": r.get::<i64, _>("threads_avail"),
            "memory_bytes_advertised": mem_adv,
            "memory_bytes_available": r.get::<i64, _>("mem_avail"),
            "disk_bytes_advertised": r.get::<i64, _>("disk_adv"),
            "gpus_connected": r.get::<i64, _>("gpus_total"),
            "vram_bytes_advertised": r.get::<i64, _>("vram_adv"),
            "unified_gpus_connected": r.get::<i64, _>("unified_gpus"),
            "basis": "advertised",
        },
        "sessions_active": coarse(r.get::<i64, _>("sessions"), 3),
        "inference_tasks_active": coarse(active_tasks, 3),
        "models": {
            "registered": models.len(),
            "offered": models.len(),
            "ready": ready_models.len(),
            "warm": warm_models.len(),
        },
        "cumulative": {
            "completed_requests": cumulative_completed_requests,
            "input_tokens": cumulative_input_tokens,
            "output_tokens": cumulative_output_tokens,
            "tokens_generated": cumulative_output_tokens,
            "total_tokens": cumulative_total_tokens,
        },
        "lightweight_client": {
            "default_verification": "distributed-freivalds",
            "default_embeddings": "remote-dpf-pir",
            "default_lm_head": "remote",
            "authenticated_operator_accounts": auth_accounts,
            "anonymous_workers": anon_workers,
            "self_declared_domains": domains,
            "independent_operators": auth_accounts,
            "dist_fv_quorum_ready": auth_accounts >= 4,
            "operator_independence_verified": false,
            "independence_note": "Distinct authenticated operator accounts do not cryptographically prove independent real-world entities; multiple accounts controlled by one party are not independent trust domains.",
            "q4_capable_workers": r.get::<i64, _>("q4_workers"),
        },
        "last_hour": {
            "tasks_verified": coarse(tasks_hour, k),
            "tasks_failed": coarse(window.get::<i64, _>("failed"), k),
            "tokens_verified": tokens_pub,
            "verified_tokens_per_s": if tokens_pub.is_null() { Value::Null } else { json!(tokens_hour as f64 / 3600.0) },
        },
        "suppressed_below": k,
        "approximate": true,
    }))
}

/// Background sampler: refresh the cache, store one aggregate row per minute, prune by retention,
/// and keep the real-time anonymized worker activity + summary hub synchronized every 2 s (or
/// within ~150 ms whenever `notify_change()` fires on worker/session events).
pub async fn sampler(db: PgPool, models: Vec<String>) {
    let mut last_row = Instant::now() - Duration::from_secs(3600);
    let mut last_prune = Instant::now() - Duration::from_secs(86_400);
    let mut last_summary = Instant::now() - Duration::from_secs(3600);
    let mut force_refresh = true;
    let wake = wake_sampler();
    loop {
        if let Ok(reaped) = sqlx::query(
            "UPDATE workers SET state='offline' WHERE state IN ('online','available') AND (last_seen_at IS NULL OR last_seen_at < now() - interval '25 seconds')",
        )
        .execute(&db)
        .await
        {
            if reaped.rows_affected() > 0 {
                force_refresh = true;
            }
        }
        if let Err(e) = sync_workers_from_db(&db).await {
            eprintln!("worker activity sync failed: {e:#}");
        }
        if force_refresh || last_summary.elapsed() >= sample_every() {
            force_refresh = false;
            last_summary = Instant::now();
            if let Err(e) = sync_metrics_from_db(&db, &models).await {
                eprintln!("token metrics sync failed: {e:#}");
            }
            // availability is independent of the public summary (a failing summary query must not
            // freeze the reputation inputs)
            let minute = last_row.elapsed() >= Duration::from_secs(60);
            if minute {
                if let Err(e) = availability_tick(&db).await {
                    eprintln!("worker availability not updated: {e:#}");
                }
            }
            match compute(&db, &models).await {
                Ok(mut v) => {
                    v["updated_at"] = json!(chrono_now());
                    if minute {
                        last_row = Instant::now();
                        if let Err(e) = store(&db, &v).await {
                            eprintln!("network sample not stored: {e:#}");
                        }
                    }
                    let payload = v.to_string();
                    if let Ok(mut s) = SUMMARY.write() {
                        *s = Some((Instant::now(), v));
                    }
                    let _ = summary_tx().send(payload);
                }
                Err(e) => eprintln!("network sample failed: {e:#}"),
            }
            if last_prune.elapsed() >= Duration::from_secs(3600) {
                last_prune = Instant::now();
                let days = retention_days();
                let _ = sqlx::query("DELETE FROM network_samples WHERE at < now() - make_interval(days => $1::int)").bind(days as i32).execute(&db).await;
                let _ = sqlx::query("DELETE FROM network_counters WHERE at < now() - make_interval(days => $1::int)").bind(days as i32).execute(&db).await;
                let _ = sqlx::query("DELETE FROM network_model_counters WHERE at < now() - make_interval(days => $1::int)").bind(days as i32).execute(&db).await;
                let ev_days = std::env::var("LATENT0_PERF_EVENT_RETENTION_DAYS").ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(90);
                let _ = sqlx::query("DELETE FROM worker_perf_events WHERE at < now() - make_interval(days => $1::int)").bind(ev_days).execute(&db).await;
            }
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(2)) => {}
            _ = wake.notified() => {
                // Coalesce rapid bursts (e.g. 3 workers registering simultaneously)
                tokio::time::sleep(Duration::from_millis(150)).await;
                force_refresh = true;
            }
        }
    }
}

fn chrono_now() -> String {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    format!("{}", d.as_millis())
}

/// Availability for reputation: every registered worker accrues 60 observed seconds per minute
/// and connected ones 60 online seconds (API-observed heartbeats, not self-reported uptime).
async fn availability_tick(db: &PgPool) -> anyhow::Result<()> {
    sqlx::query("INSERT INTO worker_perf(worker_id) SELECT id FROM workers ON CONFLICT DO NOTHING").execute(db).await?;
    sqlx::query(&format!(
        "UPDATE worker_perf p SET profile = jsonb_set(jsonb_set(p.profile, '{{observed_s}}', to_jsonb(COALESCE((p.profile->>'observed_s')::bigint, 0) + 60)), '{{online_s}}', to_jsonb(COALESCE((p.profile->>'online_s')::bigint, 0) + CASE WHEN EXISTS(SELECT 1 FROM workers w WHERE w.id=p.worker_id AND {CONNECTED}) THEN 60 ELSE 0 END))"
    ))
    .execute(db)
    .await?;
    Ok(())
}

async fn store(db: &PgPool, v: &Value) -> anyhow::Result<()> {
    let n = |p: &str| v.pointer(p).and_then(Value::as_i64).unwrap_or(0);
    sqlx::query("INSERT INTO network_samples(at,workers_connected,workers_available,workers_busy,workers_gpu,cpu_threads_advertised,cpu_threads_available,mem_advertised_bytes,mem_available_bytes,sessions_active,tasks_completed,tasks_failed,tokens_verified,models_ready) VALUES(date_trunc('minute', now()),$1,$2,$3,$4,$5,$6,$7,$8,$9,0,0,0,$10) ON CONFLICT (at) DO NOTHING")
        .bind(n("/workers/connected") as i32)
        .bind(n("/workers/available") as i32)
        .bind(n("/workers/busy") as i32)
        .bind(n("/workers/gpu_capable") as i32)
        .bind(n("/capacity/cpu_threads_advertised"))
        .bind(n("/capacity/cpu_threads_available"))
        .bind(n("/capacity/memory_bytes_advertised"))
        .bind(n("/capacity/memory_bytes_available"))
        .bind(n("/sessions_active") as i32)
        .bind(n("/models/ready") as i32)
        .execute(db)
        .await?;
    Ok(())
}

/// Cached summary for public handlers; marks it stale when the sampler has not refreshed it.
pub fn cached() -> Value {
    let guard = SUMMARY.read().ok();
    match guard.as_ref().and_then(|g| g.as_ref()) {
        Some((at, v)) => {
            let mut v = v.clone();
            v["age_s"] = json!(at.elapsed().as_secs());
            v["stale"] = json!(at.elapsed() > sample_every() * 3);
            v
        }
        None => json!({"stale": true, "age_s": null}),
    }
}

/// `range` -> (interval, bucket, bucket_seconds) for history queries; anything else is refused.
pub fn range_spec(range: &str) -> Option<(&'static str, &'static str, f64)> {
    match range {
        "1h" => Some(("1 hour", "10 minutes", 600.0)),
        "24h" => Some(("24 hours", "30 minutes", 1800.0)),
        "7d" => Some(("7 days", "1 hour", 3600.0)),
        "30d" => Some(("30 days", "6 hours", 21600.0)),
        _ => None,
    }
}

static HISTORY: RwLock<Vec<(String, Instant, Value)>> = RwLock::new(Vec::new());

/// History for public visitors, served from a 30 s in-memory cache per (range, model) key.
pub async fn history_cached(db: &PgPool, range: &str, model: Option<&str>) -> anyhow::Result<Value> {
    let key = match model {
        Some(m) if !m.is_empty() && m != "all" => format!("{range}::{m}"),
        _ => range.to_string(),
    };
    if let Some(v) = HISTORY.read().ok().and_then(|h| h.iter().find(|(r, at, _)| r == &key && at.elapsed() < Duration::from_secs(30)).map(|e| e.2.clone())) {
        return Ok(v);
    }
    let v = history(db, range, model).await?;
    if let Ok(mut h) = HISTORY.write() {
        h.retain(|(r, _, _)| r != &key);
        if h.len() > 64 {
            h.remove(0);
        }
        h.push((key, Instant::now(), v.clone()));
    }
    Ok(v)
}

pub async fn history(db: &PgPool, range: &str, model: Option<&str>) -> anyhow::Result<Value> {
    let (span, bucket, bucket_s) = range_spec(range).ok_or_else(|| anyhow::anyhow!("range must be 1h, 24h, 7d or 30d"))?;
    let model_filter = model.filter(|m| !m.is_empty() && *m != "all");
    let q = format!(
        "SELECT (extract(epoch from date_bin(interval '{bucket}', at, timestamptz '2000-01-01')) * 1000)::bigint AS t,
                round(avg(workers_connected))::bigint AS workers, round(avg(workers_available))::bigint AS available,
                round(avg(workers_gpu))::bigint AS gpu, round(avg(cpu_threads_available))::bigint AS cpu_threads_available,
                round(avg(sessions_active))::bigint AS sessions
         FROM network_samples WHERE at > now() - interval '{span}' GROUP BY 1 ORDER BY 1"
    );
    let rows = sqlx::query(&q).fetch_all(db).await?;
    // completed work per bucket comes from the finish-time counters (task rows may be deleted)
    let done: std::collections::HashMap<i64, (i64, i64, i64, i64, i64, i64)> = if let Some(m) = model_filter {
        let cq = format!(
            "SELECT (extract(epoch from date_bin(interval '{bucket}', at, timestamptz '2000-01-01')) * 1000)::bigint AS t,
                    sum(tasks_verified)::bigint AS tasks_verified,
                    sum(tasks_failed)::bigint AS tasks_failed,
                    sum(output_tokens)::bigint AS tokens_verified,
                    sum(input_tokens)::bigint AS input_tokens,
                    sum(output_tokens)::bigint AS output_tokens,
                    sum(decode_wall_ms)::bigint AS decode_wall_ms
             FROM network_model_counters WHERE model = $1 AND at > now() - interval '{span}' GROUP BY 1"
        );
        sqlx::query(&cq)
            .bind(m)
            .fetch_all(db)
            .await?
            .iter()
            .map(|r| {
                (
                    r.get::<i64, _>("t"),
                    (
                        r.get::<Option<i64>, _>("tasks_verified").unwrap_or(0),
                        r.get::<Option<i64>, _>("tasks_failed").unwrap_or(0),
                        r.get::<Option<i64>, _>("tokens_verified").unwrap_or(0),
                        r.get::<Option<i64>, _>("input_tokens").unwrap_or(0),
                        r.get::<Option<i64>, _>("output_tokens").unwrap_or(0),
                        r.get::<Option<i64>, _>("decode_wall_ms").unwrap_or(0),
                    ),
                )
            })
            .collect()
    } else {
        let cq = format!(
            "SELECT (extract(epoch from date_bin(interval '{bucket}', at, timestamptz '2000-01-01')) * 1000)::bigint AS t,
                    sum(tasks_verified)::bigint AS tasks_verified,
                    sum(tasks_failed)::bigint AS tasks_failed,
                    sum(tokens_verified)::bigint AS tokens_verified,
                    sum(input_tokens)::bigint AS input_tokens,
                    sum(GREATEST(output_tokens, tokens_verified))::bigint AS output_tokens,
                    sum(decode_wall_ms)::bigint AS decode_wall_ms
             FROM network_counters WHERE at > now() - interval '{span}' GROUP BY 1"
        );
        sqlx::query(&cq)
            .fetch_all(db)
            .await?
            .iter()
            .map(|r| {
                (
                    r.get::<i64, _>("t"),
                    (
                        r.get::<Option<i64>, _>("tasks_verified").unwrap_or(0),
                        r.get::<Option<i64>, _>("tasks_failed").unwrap_or(0),
                        r.get::<Option<i64>, _>("tokens_verified").unwrap_or(0),
                        r.get::<Option<i64>, _>("input_tokens").unwrap_or(0),
                        r.get::<Option<i64>, _>("output_tokens").unwrap_or(0),
                        r.get::<Option<i64>, _>("decode_wall_ms").unwrap_or(0),
                    ),
                )
            })
            .collect()
    };

    let mut all_ts: std::collections::BTreeSet<i64> = rows.iter().map(|r| r.get::<i64, _>("t")).collect();
    for &t in done.keys() {
        all_ts.insert(t);
    }
    let sample_map: std::collections::HashMap<i64, &sqlx::postgres::PgRow> =
        rows.iter().map(|r| (r.get::<i64, _>("t"), r)).collect();

    let points: Vec<Value> = all_ts
        .into_iter()
        .map(|t| {
            let r = sample_map.get(&t);
            let d = done.get(&t).copied().unwrap_or((0, 0, 0, 0, 0, 0));
            let tps = if d.5 > 0 && d.4 > 0 {
                ((d.4 as f64 / (d.5 as f64 / 1000.0)) * 100.0).round() / 100.0
            } else if d.4 > 0 {
                ((d.4 as f64 / bucket_s) * 100.0).round() / 100.0
            } else {
                0.0
            };
            json!({
                "t": t,
                "workers": r.and_then(|row| row.get::<Option<i64>, _>("workers")),
                "available": r.and_then(|row| row.get::<Option<i64>, _>("available")),
                "gpu": r.and_then(|row| row.get::<Option<i64>, _>("gpu")),
                "cpu_threads_available": r.and_then(|row| row.get::<Option<i64>, _>("cpu_threads_available")),
                "tasks_verified": d.0,
                "tasks_failed": d.1,
                "tokens_verified": d.2,
                "input_tokens": d.3,
                "output_tokens": d.4,
                "tokens_per_s": tps,
                "sessions": r.and_then(|row| row.get::<Option<i64>, _>("sessions")),
            })
        })
        .collect();
    Ok(json!({"range": range, "bucket": bucket, "model": model_filter, "points": points}))
}

/// Count one finished task or settled session (global + per-model), so history survives task-row deletion.
pub async fn count_task(
    db: &PgPool,
    model: Option<&str>,
    verified: bool,
    input_tokens: i64,
    output_tokens: i64,
    decode_wall_ms: i64,
) -> anyhow::Result<()> {
    let inp = input_tokens.max(0);
    let out = output_tokens.max(0);
    let dms = decode_wall_ms.max(0);
    sqlx::query(
        "INSERT INTO network_counters(at,tasks_verified,tasks_failed,tokens_verified,input_tokens,output_tokens,decode_wall_ms)
         VALUES(date_trunc('minute', now()),$1,$2,$3,$4,$5,$6)
         ON CONFLICT (at) DO UPDATE SET
           tasks_verified=network_counters.tasks_verified+EXCLUDED.tasks_verified,
           tasks_failed=network_counters.tasks_failed+EXCLUDED.tasks_failed,
           tokens_verified=network_counters.tokens_verified+EXCLUDED.tokens_verified,
           input_tokens=network_counters.input_tokens+EXCLUDED.input_tokens,
           output_tokens=network_counters.output_tokens+EXCLUDED.output_tokens,
           decode_wall_ms=network_counters.decode_wall_ms+EXCLUDED.decode_wall_ms",
    )
    .bind(verified as i32)
    .bind((!verified) as i32)
    .bind(out)
    .bind(inp)
    .bind(out)
    .bind(dms)
    .execute(db)
    .await?;

    if let Some(m) = model.filter(|s| !s.is_empty()) {
        sqlx::query(
            "INSERT INTO network_model_counters(at,model,tasks_verified,tasks_failed,input_tokens,output_tokens,decode_wall_ms)
             VALUES(date_trunc('minute', now()),$1,$2,$3,$4,$5,$6)
             ON CONFLICT (at, model) DO UPDATE SET
               tasks_verified=network_model_counters.tasks_verified+EXCLUDED.tasks_verified,
               tasks_failed=network_model_counters.tasks_failed+EXCLUDED.tasks_failed,
               input_tokens=network_model_counters.input_tokens+EXCLUDED.input_tokens,
               output_tokens=network_model_counters.output_tokens+EXCLUDED.output_tokens,
               decode_wall_ms=network_model_counters.decode_wall_ms+EXCLUDED.decode_wall_ms",
        )
        .bind(m)
        .bind(verified as i32)
        .bind((!verified) as i32)
        .bind(inp)
        .bind(out)
        .bind(dms)
        .execute(db)
        .await?;
    }
    Ok(())
}

/// Fields the public summary may contain. Tests assert nothing else (no identifiers) leaks.
#[cfg_attr(not(test), allow(dead_code))]
pub const PUBLIC_KEYS: &[&str] = &["workers", "capacity", "sessions_active", "inference_tasks_active", "models", "last_hour", "approximate", "updated_at", "age_s", "stale", "suppressed_below"];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_user_activity_counts_are_suppressed() {
        assert_eq!(coarse(0, 5), json!(0));
        assert_eq!(coarse(1, 5), Value::Null);
        assert_eq!(coarse(4, 5), Value::Null);
        assert_eq!(coarse(5, 5), json!(5));
    }

    #[test]
    fn history_ranges_are_whitelisted() {
        assert!(range_spec("1h").is_some() && range_spec("30d").is_some());
        assert!(range_spec("1 hour'; DROP TABLE tasks; --").is_none());
        assert!(range_spec("365d").is_none());
    }

    #[test]
    fn capability_sql_only_accepts_bounded_integers() {
        let s = cap_sql("mem");
        assert!(s.contains("^mem:[0-9]{1,18}$"), "{s}");
    }

    #[test]
    fn cached_summary_reports_staleness_and_carries_no_identifiers() {
        assert_eq!(cached()["stale"], json!(true));
        let v = json!({"workers": {"connected": 3}, "approximate": true, "updated_at": "1"});
        *SUMMARY.write().unwrap() = Some((Instant::now(), v));
        let c = cached();
        assert_eq!(c["stale"], json!(false));
        for k in c.as_object().unwrap().keys() {
            assert!(PUBLIC_KEYS.contains(&k.as_str()), "unexpected public field {k}");
        }
        let text = c.to_string();
        for banned in ["worker-", "operator:", "endpoint", "ws://", "public_key", "user_id", "@"] {
            assert!(!text.contains(banned), "{banned} in public summary");
        }
    }

    #[test]
    fn worker_tiles_carry_no_identifiers_and_track_all_states() {
        let caps = json!(["accel:gpu", "threads:8", "mem:34359738368", "operator:alice@example.com"]);
        let raw_id = "secret-worker-alice-laptop-01";
        let bob_id = "bad-worker-bob";
        let off_id = "offline-worker-carol";
        record_worker_event(raw_id, "waiting", None, None, None, Some(&caps));
        record_worker_event(raw_id, "load", Some("Qwen/Qwen2.5-7B-Instruct"), Some("L0..15"), Some(453), None);
        record_worker_event(raw_id, "process", Some("Qwen/Qwen2.5-7B-Instruct"), Some("L0..15"), Some(453), None);
        record_worker_event(raw_id, "unload", Some("Qwen/Qwen2.5-7B-Instruct"), Some("L0..15"), Some(453), None);
        // Invalid and offline workers must disappear from the grid immediately
        record_worker_event(bob_id, "waiting", None, None, None, None);
        record_worker_event(bob_id, "invalid", None, None, None, None);
        record_worker_event(off_id, "waiting", None, None, None, None);
        record_worker_event(off_id, "offline", None, None, None, None);
        let snap = workers_snapshot();
        let text = snap.to_string();
        for banned in [
            "secret-worker", "alice@example.com", "operator:", "bad-worker-bob",
            "offline-worker-carol", "ws://", "public_key", "user_id",
            "slot_id", "Qwen", "L0..15", "gpu", "threads", "mem_gib", "transitions",
        ] {
            assert!(!text.contains(banned), "leaked {banned} in public worker block snapshot");
        }
        assert!(snap.get("workers").is_none());
        assert!(snap.get("recent").is_none());
        let blocks = snap["blocks"].as_array().unwrap();
        assert!(blocks.iter().any(|b| b["state"] == "busy"));
        assert!(snap["counts"].get("invalid").is_none() && snap["counts"].get("offline").is_none());
        assert!(snap["counts"].get("available").is_some());
        assert!(snap["counts"].get("busy").is_some());
        assert!(snap["counts"].get("other").is_some());
        record_worker_event(raw_id, "offline", None, None, None, None);
    }

    #[test]
    fn realtime_token_metrics_filter_by_model_and_leak_no_identifiers() {
        record_live_output_token("Qwen/Qwen2.5-7B-Instruct", 12);
        record_task_tokens("Qwen/Qwen2.5-7B-Instruct", 40, 20, Some(2.0), 12);
        record_task_tokens("HuggingFaceTB/SmolLM2-135M-Instruct", 15, 10, Some(1.0), 0);
        let m = metrics_snapshot();
        assert!(m["total"]["input_tokens_1m"].as_u64().unwrap() >= 55);
        assert!(m["total"]["output_tokens_1m"].as_u64().unwrap() >= 30);
        assert!(m["total"]["tokens_per_s"].as_f64().unwrap() > 0.0);
        assert_eq!(m["by_model"]["Qwen/Qwen2.5-7B-Instruct"]["input_tokens_1m"].as_u64().unwrap(), 40);
        assert_eq!(m["by_model"]["Qwen/Qwen2.5-7B-Instruct"]["output_tokens_1m"].as_u64().unwrap(), 20);
        assert_eq!(m["by_model"]["Qwen/Qwen2.5-7B-Instruct"]["decode_tok_per_s"].as_f64().unwrap(), 10.0);
        assert_eq!(m["by_model"]["HuggingFaceTB/SmolLM2-135M-Instruct"]["input_tokens_1m"].as_u64().unwrap(), 15);
        let text = m.to_string();
        for banned in ["user_id", "prompt", "operator:", "ws://", "public_key", "@"] {
            assert!(!text.contains(banned), "leaked {banned} in metrics snapshot");
        }
    }

    #[test]
    fn residency_metrics_aggregate_hits_evictions_reloads_and_leak_no_ids() {
        record_model_digest_alias("sha256:model7b_v1", "Qwen/Qwen2.5-7B-Instruct");
        record_worker_residency(
            "private-worker-alice-01",
            None,
            &json!({
                "ram_hits": 40,
                "disk_hits": 12,
                "loads": 10,
                "reloads": 2,
                "evictions": 3,
                "explicit_evictions": 1,
                "pressure_evictions": 1,
                "version_evictions": 1,
                "resident_bytes": 14_000_000_000u64,
                "budget_bytes": 24_000_000_000u64,
                "resident_models": [{"model_digest": "sha256:model7b_v1", "shards": 226, "bytes": 14_000_000_000u64}]
            }),
        );
        let m = metrics_snapshot();
        let res = &m["residency"];
        assert!(res["cache_hits"].as_u64().unwrap() >= 52);
        assert!(res["evictions"].as_u64().unwrap() >= 3);
        assert!(res["reloads"].as_u64().unwrap() >= 2);
        assert!(res["resident_workers"].as_u64().unwrap() >= 1);
        assert_eq!(res["by_model"]["Qwen/Qwen2.5-7B-Instruct"]["shards"].as_u64().unwrap(), 226);
        let text = m.to_string();
        assert!(!text.contains("private-worker-alice-01"), "raw worker id leaked into residency metrics");
    }

    #[test]
    fn warm_fleet_goal_scales_from_registered_models_and_advances_tiers_when_reached() {
        let gib = 1u64 << 30;
        let footprints = vec![
            RegisteredModelFootprint {
                model: "HuggingFaceTB/SmolLM2-135M-Instruct".into(),
                layer_bytes: Some(vec![15 << 20; 31]), // ~465 MiB -> 1 piece
                ready: true,
                warm: true,
            },
            RegisteredModelFootprint {
                model: "Qwen/Qwen2.5-7B-Instruct".into(),
                layer_bytes: Some(vec![500 << 20; 29]), // ~14.16 GiB -> 3 pieces @ 8 GiB
                ready: true,
                warm: false,
            },
            RegisteredModelFootprint {
                model: "Qwen/Qwen2.5-72B-Instruct".into(),
                layer_bytes: Some(vec![1750 << 20; 81]), // ~138.4 GiB -> ~21 pieces @ 8 GiB
                ready: false,
                warm: false,
            },
        ];

        // 1. Building phase: 0 nodes connected -> dynamically computes target nodes & warm RAM
        let g0 = compute_warm_fleet_goal(&footprints, 0, 0, 0);
        assert_eq!(g0["status"], "building");
        assert_eq!(g0["capacity_reached"], false);
        assert_eq!(g0["shares"], 4);
        assert_eq!(g0["registered_models"], 3);
        let target_nodes = g0["target_nodes"].as_u64().unwrap();
        let warm_ram = g0["total_warm_ram_bytes"].as_u64().unwrap();
        assert!(target_nodes >= 80 && target_nodes <= 120, "unexpected target_nodes={target_nodes}");
        assert_eq!(target_nodes % 4, 0, "target_nodes must be a multiple of shares=4");
        assert!(warm_ram > 600 * gib && warm_ram < 900 * gib, "unexpected warm_ram={warm_ram}");

        // 2. Capacity reached via big machines (e.g. 12x 64 GiB Mac Studios) before all models finish warming
        let g_warming = compute_warm_fleet_goal(&footprints, 12, warm_ram + 100 * gib, 6);
        assert_eq!(g_warming["status"], "warming");
        assert_eq!(g_warming["capacity_reached"], true);
        assert_eq!(g_warming["all_models_warm"], false);
        assert_eq!(g_warming["warm_replicas_possible"], 1);
        assert_eq!(g_warming["next_tier_replicas"], 2);
        assert_eq!(g_warming["next_tier_nodes"], target_nodes * 2);
        assert!(g_warming["spare_ram_bytes"].as_u64().unwrap() >= 100 * gib);

        // 3. All models warm + 2.5x RAM -> full_warm_unlocked and next tier automatically advances to 3x
        let all_warm: Vec<RegisteredModelFootprint> = footprints
            .into_iter()
            .map(|mut f| {
                f.ready = true;
                f.warm = true;
                f
            })
            .collect();
        let g_full = compute_warm_fleet_goal(&all_warm, target_nodes * 2, warm_ram * 2 + 400 * gib, 12);
        assert_eq!(g_full["status"], "full_warm_unlocked");
        assert_eq!(g_full["all_models_warm"], true);
        assert_eq!(g_full["warm_replicas_possible"], 2);
        assert_eq!(g_full["next_tier_replicas"], 3);
        assert!(g_full["frontier_headroom_label"].as_str().unwrap().contains("100B+"));
    }
}
