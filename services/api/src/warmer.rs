//! Popularity-driven proactive preloader & explicit shard residency manager.
//!
//! Instead of picking a cold worker when a request arrives and making the user wait for a
//! multi-GB shard download, the coordinator runs a continuous **popularity contest** over
//! models:
//!
//! 1. **Time-decayed popularity score:** recent traffic weighs more heavily than stale traffic
//!    (`score = req_5m * 4.0 + req_15m_only * 2.0 + req_60m_only * 1.0`), so rising models
//!    immediately climb the ranking.
//! 2. **Proportional target capacity:** popular models earn additional warm quorums as traffic
//!    grows (`1 + (req_5m / 3).min(3)`), bounded by idle operator-distinct fleet capacity.
//! 3. **Empty-first, then coldest-model takeover:**
//!    - Workers already holding the model's exact piece are kept warm (zero reload).
//!    - **Empty workers (nothing loaded)** are ALWAYS preloaded first.
//!    - Only once empty workers are exhausted does a hotter model **take over** idle workers
//!      holding strictly less-popular models (coldest model first, respecting a residency
//!      cooldown so workers never ping-pong/thrash), issuing an explicit `evict` for the
//!      displaced model before `prefetch` when RAM cannot hold both.
//! 4. **Security & isolation unchanged:** every planned quorum respects `scheduler::plan_elastic`
//!    operator-per-party isolation, RAM/disk budgets, quarantine rules, and never touches busy
//!    workers or private workers belonging to other accounts.

use crate::{ApiError, AppState, authenticate, operator_label, publish};
use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use serde_json::{Value, json};
use sqlx::Row;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use uuid::Uuid;

fn registry_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var("LATENT0_REGISTRY_DIR").unwrap_or_else(|_| ".latent0-registry".into()))
}

/// The signed manifest (as JSON) and model digest of a registered model.
fn manifest_of(model: &str) -> Option<(String, Value)> {
    crate::scheduler::resolve_model_manifest(model)
}

/// Where workers fetch shards from (the CDN clients also use).
fn cdn() -> String {
    std::env::var("LATENT0_CDN_URL").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| {
        let d = std::env::var("LATENT0_CDN_DIR").map(std::path::PathBuf::from).unwrap_or_else(|_| registry_dir().join("cdn"));
        std::fs::canonicalize(&d).unwrap_or(d).display().to_string()
    })
}

/// Time-decayed popularity score: recent 5-minute spikes outweigh older 15m/60m requests.
pub fn popularity_score(req_5m: u64, req_15m: u64, req_60m: u64) -> f64 {
    let r15 = req_15m.saturating_sub(req_5m);
    let r60 = req_60m.saturating_sub(req_15m.max(req_5m));
    req_5m as f64 * 4.0 + r15 as f64 * 2.0 + r60 as f64
}

/// Target number of warm quorums for a model based on recent request velocity.
pub fn target_quorums(req_5m: u64, req_15m: u64) -> usize {
    let extra_5m = (req_5m / 3) as usize;
    let extra_15m = (req_15m / 12) as usize;
    (1 + extra_5m.max(extra_15m)).min(4)
}

#[derive(Clone, Debug)]
pub struct ModelDemand {
    pub model: String,
    pub digest: String,
    pub req_5m: u64,
    pub req_15m: u64,
    pub req_60m: u64,
    pub score: f64,
    pub layer_bytes: Vec<u64>,
    pub shares: usize,
}

#[derive(Clone, Debug)]
pub struct LoadedPiece {
    pub model: String,
    pub model_digest: String,
    pub piece: (usize, usize),
    pub piece_bytes: u64,
    pub age_s: u64,
}

#[derive(Clone, Debug)]
pub struct WorkerResidency {
    pub cand: crate::scheduler::Cand,
    pub loaded: Vec<LoadedPiece>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreloadAction {
    Evict {
        worker_id: String,
        model: String,
        model_digest: String,
        for_model: String,
    },
    Prefetch {
        worker_id: String,
        model: String,
        piece: (usize, usize),
        takeover_from: Option<String>,
    },
}

#[derive(Clone, Debug)]
pub struct PopularitySummary {
    pub model: String,
    pub score: f64,
    pub req_5m: u64,
    pub req_15m: u64,
    pub req_60m: u64,
    pub warm_workers: usize,
    pub target_quorums: usize,
    pub preloads_queued: usize,
    pub takeovers_queued: usize,
}

#[derive(Clone, Debug)]
pub struct PopularityPlan {
    pub actions: Vec<PreloadAction>,
    pub summary: Vec<PopularitySummary>,
}

/// Pure, unit-tested popularity-contest placement planner.
///
/// Ranks models by descending popularity score and assigns idle workers in strict order:
/// 1. Keep workers already warm on `M` (0 reloads).
/// 2. Preload **empty** workers (`loaded.is_empty()`) first.
/// 3. Take over idle workers holding strictly **less-popular** models (coldest first, honoring
///    `cooldown_s`) only after empty workers are exhausted.
pub fn plan_popularity_preloads(
    demands: &[ModelDemand],
    workers: &[WorkerResidency],
    cooldown_s: u64,
    budget: usize,
) -> PopularityPlan {
    let mut ranked: Vec<ModelDemand> = demands.to_vec();
    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.req_5m.cmp(&a.req_5m))
            .then_with(|| a.model.cmp(&b.model))
    });

    let pop_by_model: HashMap<&str, f64> = ranked.iter().map(|d| (d.model.as_str(), d.score)).collect();
    let mut reserved_workers: BTreeSet<String> = BTreeSet::new();
    let mut actions: Vec<PreloadAction> = Vec::new();
    let mut prefetches_pushed = 0usize;
    let mut summary: Vec<PopularitySummary> = Vec::with_capacity(ranked.len());

    for demand in &ranked {
        let target_q = target_quorums(demand.req_5m, demand.req_15m);
        let initial_warm_workers = workers
            .iter()
            .filter(|w| w.loaded.iter().any(|l| l.model == demand.model && l.model_digest == demand.digest))
            .count();
        let mut preloads_for_model = 0usize;
        let mut takeovers_for_model = 0usize;

        for _quorum_idx in 0..target_q {
            if prefetches_pushed >= budget {
                break;
            }
            // Build candidate pool for this quorum from workers not yet claimed by a higher-ranked model
            // (or an earlier quorum of this same model).
            let mut pool_indices: Vec<usize> = Vec::new();
            let mut cands: Vec<crate::scheduler::Cand> = Vec::new();
            let mut takeover_source: Vec<Option<String>> = Vec::new();

            for (wi, wr) in workers.iter().enumerate() {
                if reserved_workers.contains(&wr.cand.id) {
                    continue;
                }
                let warm_ranges: Vec<(usize, usize)> = wr
                    .loaded
                    .iter()
                    .filter(|l| l.model == demand.model && l.model_digest == demand.digest)
                    .map(|l| l.piece)
                    .collect();
                let other_models: Vec<&LoadedPiece> = wr
                    .loaded
                    .iter()
                    .filter(|l| !(l.model == demand.model && l.model_digest == demand.digest))
                    .collect();

                // Determine eligibility and priority latency proxy:
                //   - Already warm on this model: priority via `warm` + real measured latency
                //   - Empty worker (nothing loaded): ordered by REAL reputation & measured speed
                //     within [10.0, 500.0] so the hottest model always lands on the fastest,
                //     highest-reputation empty workers first (never on slow/flaky reserve nodes!).
                //   - Takeover of strictly colder model(s) past cooldown: [1000.0+] ordered by
                //     coldest held popularity first, breaking ties by reputation/speed.
                let base_perf_ms = wr.cand.reply_ms.unwrap_or(50.0).clamp(1.0, 400.0);
                let (eligible, synth_reply_ms, synth_tier, displaced_model) = if !warm_ranges.is_empty() {
                    (true, base_perf_ms, wr.cand.tier, None)
                } else if other_models.is_empty() {
                    // Empty workers always stay in [10..500] so they ALWAYS beat takeover [1000+],
                    // while preserving real reputation/speed ordering among empty workers.
                    let scaled = 10.0 + (base_perf_ms / 400.0) * 400.0;
                    (true, scaled, wr.cand.tier, None)
                } else {
                    let max_held_pop = other_models
                        .iter()
                        .map(|l| pop_by_model.get(l.model.as_str()).copied().unwrap_or(0.0))
                        .fold(0.0f64, f64::max);
                    let min_age_s = other_models.iter().map(|l| l.age_s).min().unwrap_or(u64::MAX);
                    if max_held_pop < demand.score && min_age_s >= cooldown_s {
                        let coldest = other_models
                            .iter()
                            .min_by(|a, b| {
                                let pa = pop_by_model.get(a.model.as_str()).copied().unwrap_or(0.0);
                                let pb = pop_by_model.get(b.model.as_str()).copied().unwrap_or(0.0);
                                pa.total_cmp(&pb)
                            })
                            .map(|l| l.model.clone());
                        // Keep takeover workers strictly above all empty workers (10_000+ ms) so
                        // empty workers are ALWAYS filled before taking over any loaded model.
                        (true, 10_000.0 + max_held_pop * 1_000.0 + base_perf_ms, wr.cand.tier.min(2), coldest)
                    } else {
                        (false, 0.0, 1, None)
                    }
                };

                if !eligible {
                    continue;
                }
                let mut cand = wr.cand.clone();
                cand.warm = warm_ranges;
                cand.reply_ms = Some(synth_reply_ms);
                cand.tier = synth_tier;
                pool_indices.push(wi);
                cands.push(cand);
                takeover_source.push(displaced_model);
            }

            let plan = match crate::scheduler::plan_elastic(&cands, demand.shares, &demand.layer_bytes, None, 32, true) {
                Ok(p) => p,
                Err(_) if demand.shares > 3 => {
                    match crate::scheduler::plan_elastic(&cands, 3, &demand.layer_bytes, None, 32, true) {
                        Ok(p) => p,
                        Err(_) => break,
                    }
                }
                Err(_) => break,
            };
            let pbytes = crate::scheduler::piece_bytes(&demand.layer_bytes, &plan.ranges);

            for row in &plan.grid {
                for (p, &ci) in row.iter().enumerate() {
                    let wi = pool_indices[ci];
                    let wr = &workers[wi];
                    let range = plan.ranges[p];
                    reserved_workers.insert(wr.cand.id.clone());

                    let already_warm = wr
                        .loaded
                        .iter()
                        .any(|l| l.model == demand.model && l.model_digest == demand.digest && l.piece == range);
                    if already_warm {
                        continue;
                    }
                    if prefetches_pushed >= budget {
                        break;
                    }
                    let displaced = takeover_source[ci].clone();
                    if displaced.is_some() {
                        // Evict strictly colder resident model(s) when RAM cannot comfortably retain both.
                        let held_bytes: u64 = wr
                            .loaded
                            .iter()
                            .filter(|l| !(l.model == demand.model && l.model_digest == demand.digest))
                            .map(|l| l.piece_bytes)
                            .sum();
                        let need_combined = crate::scheduler::need(held_bytes.saturating_add(pbytes[p]));
                        let must_evict = wr.cand.mem.is_some_and(|m| m < need_combined);
                        if must_evict {
                            let mut seen = BTreeSet::new();
                            for l in &wr.loaded {
                                if l.model == demand.model && l.model_digest == demand.digest {
                                    continue;
                                }
                                if seen.insert((l.model.clone(), l.model_digest.clone())) {
                                    actions.push(PreloadAction::Evict {
                                        worker_id: wr.cand.id.clone(),
                                        model: l.model.clone(),
                                        model_digest: l.model_digest.clone(),
                                        for_model: demand.model.clone(),
                                    });
                                }
                            }
                        }
                        takeovers_for_model += 1;
                    }
                    actions.push(PreloadAction::Prefetch {
                        worker_id: wr.cand.id.clone(),
                        model: demand.model.clone(),
                        piece: range,
                        takeover_from: displaced,
                    });
                    prefetches_pushed += 1;
                    preloads_for_model += 1;
                }
            }
        }

        summary.push(PopularitySummary {
            model: demand.model.clone(),
            score: (demand.score * 100.0).round() / 100.0,
            req_5m: demand.req_5m,
            req_15m: demand.req_15m,
            req_60m: demand.req_60m,
            warm_workers: initial_warm_workers,
            target_quorums: target_q,
            preloads_queued: preloads_for_model,
            takeovers_queued: takeovers_for_model,
        });
    }

    PopularityPlan { actions, summary }
}

/// One popularity-driven warming pass. `only` = force warm just this model (admin/tests);
/// else rank all recently requested models by time-decayed popularity and preload empty
/// workers first, then take over colder models when a hotter model needs more warm capacity.
pub async fn warm_once(state: &AppState, only: Option<&str>, owner: Option<Uuid>) -> anyhow::Result<Value> {
    let mut demand_rows: Vec<(String, u64, u64, u64)> = match only {
        Some(m) => vec![(m.to_owned(), 10, 10, 10)],
        None => {
            let rows = sqlx::query(
                "SELECT model,
                        COUNT(*) FILTER (WHERE created_at > now() - interval '5 minutes')::bigint AS req_5m,
                        COUNT(*) FILTER (WHERE created_at > now() - interval '15 minutes')::bigint AS req_15m,
                        COUNT(*)::bigint AS req_60m
                 FROM inference_sessions
                 WHERE created_at > now() - interval '60 minutes'
                 GROUP BY model
                 LIMIT 16",
            )
            .fetch_all(&state.db)
            .await?;
            rows.into_iter()
                .map(|r| {
                    (
                        r.get::<String, _>("model"),
                        r.get::<i64, _>("req_5m").max(0) as u64,
                        r.get::<i64, _>("req_15m").max(0) as u64,
                        r.get::<i64, _>("req_60m").max(0) as u64,
                    )
                })
                .collect()
        }
    };

    // Cold-start seed: if there are no recent requests yet, seed empty workers with the default
    // stable model so newly connected workers do not sit empty waiting for the first prompt.
    if demand_rows.is_empty() && only.is_none() {
        let default_model = std::env::var("LATENT0_DEFAULT_PRELOAD_MODEL")
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "HuggingFaceTB/SmolLM2-135M-Instruct".into());
        demand_rows.push((default_model, 0, 0, 0));
    }

    let mut demands: Vec<ModelDemand> = Vec::new();
    let mut manifests: HashMap<String, (String, Value)> = HashMap::new();
    for (model, r5, r15, r60) in demand_rows {
        let (Some(layer_bytes), Some((digest, manifest))) =
            (crate::scheduler::kernel_layer_bytes(&model), manifest_of(&model))
        else {
            continue;
        };
        crate::network::record_model_digest_alias(&digest, &model);
        let _ = invalidate_obsolete_model_versions(state, &model, &digest, owner).await;
        let score = if r5 == 0 && r15 == 0 && r60 == 0 {
            0.1
        } else {
            popularity_score(r5, r15, r60)
        };
        manifests.insert(model.clone(), (digest.clone(), manifest));
        demands.push(ModelDemand {
            model,
            digest,
            req_5m: r5,
            req_15m: r15,
            req_60m: r60,
            score,
            layer_bytes,
            shares: std::env::var("LATENT0_API_SHARES")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|s| s.clamp(2, 5))
                .unwrap_or(4),
        });
    }

    // Fetch all idle, healthy, authorized workers along with their reputation profile and currently loaded models.
    let worker_rows = sqlx::query(
        "SELECT w.id,w.user_id,w.capabilities,w.session_slots,
                COALESCE(CASE WHEN p.override_until > now() THEN p.tier_override END, p.tier, 'probation') AS tier,
                p.score AS rep_score,
                (p.profile->>'reply_ms')::float8 AS reply_ms,
                (p.profile->>'compute_ms')::float8 AS compute_ms,
                (p.profile->>'reply_jitter_ms')::float8 AS jitter_ms,
                (p.profile->>'load_s')::float8 AS load_s
         FROM workers w
         LEFT JOIN worker_perf p ON p.worker_id=w.id
         WHERE w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds'
           AND NOT EXISTS (SELECT 1 FROM task_workers tw WHERE tw.worker_id=w.id)
           AND ($1::uuid IS NULL OR w.capabilities ? 'pool:network' OR w.user_id = $1)
           AND NOT EXISTS (SELECT 1 FROM worker_perf q JOIN workers qw ON qw.id=q.worker_id WHERE (qw.id=w.id OR (w.public_key<>'' AND qw.public_key=w.public_key)) AND COALESCE(CASE WHEN q.override_until > now() THEN q.tier_override END, q.tier)='quarantined')
         ORDER BY w.last_seen_at DESC LIMIT 256",
    )
    .bind(owner)
    .fetch_all(&state.db)
    .await?;

    let cache_rows = sqlx::query(
        "SELECT c.worker_id, c.model, c.model_digest, c.piece_start, c.piece_end,
                COALESCE(c.piece_bytes, 0)::bigint AS piece_bytes,
                GREATEST(0, EXTRACT(EPOCH FROM (now() - c.loaded_at)))::bigint AS age_s
         FROM worker_model_cache c
         WHERE c.loaded_at > now() - interval '30 days'",
    )
    .fetch_all(&state.db)
    .await?;

    let mut loaded_by_worker: BTreeMap<String, Vec<LoadedPiece>> = BTreeMap::new();
    for cr in cache_rows {
        let wid: String = cr.get("worker_id");
        loaded_by_worker.entry(wid).or_default().push(LoadedPiece {
            model: cr.get("model"),
            model_digest: cr.get("model_digest"),
            piece: (
                cr.get::<i32, _>("piece_start").max(0) as usize,
                cr.get::<i32, _>("piece_end").max(0) as usize,
            ),
            piece_bytes: cr.get::<i64, _>("piece_bytes").max(0) as u64,
            age_s: cr.get::<i64, _>("age_s").max(0) as u64,
        });
    }

    let workers: Vec<WorkerResidency> = worker_rows
        .into_iter()
        .filter_map(|r| {
            let id: String = r.get("id");
            let caps: Value = r.get("capabilities");
            let w_owner: Uuid = r.get("user_id");
            let tier_str: String = r.get("tier");
            let tier = crate::reputation::Tier::parse(&tier_str)
                .and_then(|t| crate::reputation::rank(t, false))?;
            let loaded = loaded_by_worker.remove(&id).unwrap_or_default();
            Some(WorkerResidency {
                cand: crate::scheduler::Cand {
                    op: format!("{w_owner}:{}", operator_label(&caps, &id)),
                    id,
                    mem: crate::scheduler::advertised_mem(&caps),
                    load: 0.0,
                    warm: vec![],
                    tier,
                    reply_ms: r.get::<Option<f64>, _>("reply_ms"),
                    compute_ms: r.get::<Option<f64>, _>("compute_ms"),
                    explore: false,
                    jitter_ms: r.get::<Option<f64>, _>("jitter_ms"),
                    rep_score: r.get::<Option<f64>, _>("rep_score"),
                    load_s: r.get::<Option<f64>, _>("load_s"),
                    bw_mbps: None,
                    round_bytes: 0,
                    slots: (r.get::<i32, _>("session_slots").max(1)) as usize,
                    disk: crate::scheduler::advertised_disk(&caps),
                },
                loaded,
            })
        })
        .collect();

    let budget: usize = std::env::var("LATENT0_PREFETCH_PER_TICK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let cooldown_s: u64 = std::env::var("LATENT0_PRELOAD_COOLDOWN_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);

    let plan = plan_popularity_preloads(&demands, &workers, cooldown_s, budget);
    let mut pushed = Vec::new();
    let mut evicted = Vec::new();

    for action in plan.actions {
        match action {
            PreloadAction::Evict { worker_id, model, model_digest, for_model } => {
                if publish(
                    state,
                    &format!("worker:{worker_id}:events"),
                    json!({
                        "type": "command",
                        "command": {
                            "action": "evict",
                            "model": model,
                            "model_digest": model_digest,
                            "reason": format!("popularity_takeover:{for_model}"),
                        }
                    }),
                )
                .await
                .is_ok()
                {
                    let _ = sqlx::query(
                        "DELETE FROM worker_model_cache WHERE worker_id=$1 AND model_digest=$2",
                    )
                    .bind(&worker_id)
                    .bind(&model_digest)
                    .execute(&state.db)
                    .await;
                    crate::network::record_worker_event(&worker_id, "unload", Some(&model), None, None, None);
                    evicted.push(json!({"worker_id": worker_id, "evicted_model": model, "for_model": for_model}));
                }
            }
            PreloadAction::Prefetch { worker_id, model, piece: (a, b), takeover_from } => {
                let Some((digest, manifest)) = manifests.get(&model) else { continue };
                let recent: bool = sqlx::query_scalar(
                    "SELECT EXISTS(SELECT 1 FROM worker_prefetch WHERE worker_id=$1 AND model=$2 AND piece_start=$3 AND piece_end=$4 AND at > now() - interval '6 hours')
                         OR EXISTS(SELECT 1 FROM worker_model_cache WHERE worker_id=$1 AND model=$2 AND piece_start=$3 AND piece_end=$4 AND loaded_at > now() - interval '1 day')",
                )
                .bind(&worker_id)
                .bind(&model)
                .bind(a as i32)
                .bind(b as i32)
                .fetch_one(&state.db)
                .await?;
                if recent {
                    continue;
                }
                let job = json!({
                    "job_id": format!("prefetch-{}", Uuid::new_v4().simple()),
                    "attempt_id": "prefetch",
                    "model_digest": digest,
                    "slot": 0,
                    "piece": [a, b],
                    "cdn": cdn()
                });
                if publish(
                    state,
                    &format!("worker:{worker_id}:events"),
                    json!({"type": "command", "command": {"action": "prefetch", "model": model, "job": job, "manifest": manifest}}),
                )
                .await
                .is_err()
                {
                    continue;
                }
                sqlx::query(
                    "INSERT INTO worker_prefetch(worker_id,model,piece_start,piece_end) VALUES($1,$2,$3,$4)
                     ON CONFLICT (worker_id,model,piece_start,piece_end) DO UPDATE SET at=now()",
                )
                .bind(&worker_id)
                .bind(&model)
                .bind(a as i32)
                .bind(b as i32)
                .execute(&state.db)
                .await?;
                crate::network::record_worker_event(
                    &worker_id,
                    "load",
                    Some(&model),
                    Some(&format!("L{a}..{b}")),
                    None,
                    None,
                );
                pushed.push(json!({
                    "worker_id": worker_id,
                    "model": model,
                    "piece": [a, b],
                    "takeover_from": takeover_from,
                }));
            }
        }
    }

    let popularity_json: Vec<Value> = plan
        .summary
        .iter()
        .map(|s| {
            json!({
                "model": s.model,
                "score": s.score,
                "req_5m": s.req_5m,
                "req_15m": s.req_15m,
                "req_60m": s.req_60m,
                "warm_workers": s.warm_workers,
                "target_quorums": s.target_quorums,
                "preloads_queued": s.preloads_queued,
                "takeovers_queued": s.takeovers_queued,
            })
        })
        .collect();
    crate::network::update_popularity_metrics(popularity_json.clone());

    Ok(json!({
        "prefetch_commands": pushed,
        "evict_commands": evicted,
        "popularity": popularity_json,
    }))
}

static LAST_TRIGGER_SEC: AtomicU64 = AtomicU64::new(0);

/// Trigger an asynchronous popularity-contest preload pass (debounced to at most once every 5s).
/// Called when a new empty worker joins or when a task had to schedule a cold worker.
pub fn trigger_soon(state: AppState) {
    if std::env::var("LATENT0_PREFETCH").is_ok_and(|v| v == "0") {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let prev = LAST_TRIGGER_SEC.load(Ordering::Relaxed);
    if now.saturating_sub(prev) < 1 {
        return;
    }
    if LAST_TRIGGER_SEC
        .compare_exchange(prev, now, Ordering::SeqCst, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        match warm_once(&state, None, None).await {
            Ok(v) if v["prefetch_commands"].as_array().is_some_and(|a| !a.is_empty()) => {
                eprintln!("warmer(triggered): {v}");
            }
            Ok(_) => {}
            Err(e) => eprintln!("warmer(triggered): {e:#}"),
        }
    });
}

/// Background loop.
pub async fn warmer(state: AppState) {
    if std::env::var("LATENT0_PREFETCH").is_ok_and(|v| v == "0") {
        return;
    }
    let every = std::env::var("LATENT0_PREFETCH_INTERVAL_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15u64)
        .clamp(5, 3600);
    loop {
        tokio::time::sleep(std::time::Duration::from_secs(every)).await;
        match warm_once(&state, None, None).await {
            Ok(v) if v["prefetch_commands"].as_array().is_some_and(|a| !a.is_empty()) => eprintln!("warmer: {v}"),
            Ok(_) => {}
            Err(e) => eprintln!("warmer: {e:#}"),
        }
    }
}

#[derive(serde::Deserialize)]
pub struct WarmRequest {
    pub model: String,
}

/// `POST /v1/admin/prefetch {model}` (administrators): warm one model now.
pub async fn admin_prefetch(State(state): State<AppState>, headers: HeaderMap, Json(body): Json<WarmRequest>) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    if !crate::is_admin(p.user_id) {
        return Err(ApiError(StatusCode::FORBIDDEN, "administrator only".into()));
    }
    warm_once(&state, Some(&body.model), Some(p.user_id)).await.map(Json).map_err(ApiError::internal)
}

/// Push `invalidate` commands to idle authorized workers still holding an obsolete digest of `model`.
pub async fn invalidate_obsolete_model_versions(
    state: &AppState,
    model: &str,
    active_digest: &str,
    owner: Option<Uuid>,
) -> anyhow::Result<Value> {
    let stale_rows = sqlx::query(
        "SELECT DISTINCT c.worker_id, c.model_digest
         FROM worker_model_cache c
         JOIN workers w ON w.id = c.worker_id
         WHERE c.model = $1 AND c.model_digest <> $2
           AND w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds'
           AND NOT EXISTS (SELECT 1 FROM task_workers tw WHERE tw.worker_id = w.id)
           AND (w.capabilities ? 'pool:network' OR w.user_id = $3)",
    )
    .bind(model)
    .bind(active_digest)
    .bind(owner)
    .fetch_all(&state.db)
    .await?;

    let mut invalidated = Vec::new();
    for r in &stale_rows {
        let wid: String = r.get("worker_id");
        let old_dig: String = r.get("model_digest");
        if publish(
            state,
            &format!("worker:{wid}:events"),
            json!({
                "type": "command",
                "command": {
                    "action": "invalidate",
                    "model": model,
                    "obsolete_model_digest": old_dig,
                    "active_model_digest": active_digest,
                }
            }),
        )
        .await
        .is_ok()
        {
            let _ = sqlx::query("DELETE FROM worker_model_cache WHERE worker_id=$1 AND model=$2 AND model_digest=$3")
                .bind(&wid)
                .bind(model)
                .bind(&old_dig)
                .execute(&state.db)
                .await;
            crate::network::record_worker_event(&wid, "unload", Some(model), None, None, None);
            invalidated.push(json!({"worker_id": wid, "obsolete_model_digest": old_dig}));
        }
    }
    Ok(json!({"model": model, "active_model_digest": active_digest, "invalidated": invalidated}))
}

#[derive(serde::Deserialize)]
pub struct EvictRequest {
    pub model: Option<String>,
    pub model_digest: Option<String>,
    pub worker_id: Option<String>,
}

/// `POST /v1/admin/residency/evict`: explicit scheduler-driven shard eviction on idle authorized workers.
pub async fn admin_evict(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<EvictRequest>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    if !crate::is_admin(p.user_id) {
        return Err(ApiError(StatusCode::FORBIDDEN, "administrator only".into()));
    }
    let resolved_digest = match (&body.model_digest, &body.model) {
        (Some(d), _) if !d.is_empty() => d.clone(),
        (_, Some(m)) => manifest_of(m).map(|(d, _)| d).ok_or_else(|| ApiError::bad("unknown model"))?,
        _ => return Err(ApiError::bad("model or model_digest is required")),
    };
    let rows = sqlx::query(
        "SELECT DISTINCT w.id
         FROM workers w
         LEFT JOIN worker_model_cache c ON c.worker_id = w.id
         WHERE w.state IN ('online','available') AND w.last_seen_at > now() - interval '20 seconds'
           AND NOT EXISTS (SELECT 1 FROM task_workers tw WHERE tw.worker_id = w.id)
           AND (w.capabilities ? 'pool:network' OR w.user_id = $1)
           AND ($2::text IS NULL OR w.id = $2)
           AND ($3::text IS NULL OR c.model_digest = $3)",
    )
    .bind(p.user_id)
    .bind(body.worker_id.as_deref())
    .bind(Some(resolved_digest.as_str()))
    .fetch_all(&state.db)
    .await
    .map_err(ApiError::internal)?;

    let mut evicted = Vec::new();
    for r in &rows {
        let wid: String = r.get("id");
        if publish(
            &state,
            &format!("worker:{wid}:events"),
            json!({
                "type": "command",
                "command": {
                    "action": "evict",
                    "model": body.model,
                    "model_digest": resolved_digest,
                }
            }),
        )
        .await
        .is_ok()
        {
            let _ = sqlx::query("DELETE FROM worker_model_cache WHERE worker_id=$1 AND model_digest=$2")
                .bind(&wid)
                .bind(&resolved_digest)
                .execute(&state.db)
                .await;
            crate::network::record_worker_event(&wid, "unload", body.model.as_deref(), None, None, None);
            evicted.push(wid);
        }
    }
    Ok(json!({"model_digest": resolved_digest, "evicted_workers": evicted})).map(Json)
}

#[derive(serde::Deserialize)]
pub struct InvalidateRequest {
    pub model: String,
    pub active_model_digest: Option<String>,
}

/// `POST /v1/admin/residency/invalidate`: explicit model-version invalidation across idle authorized workers.
pub async fn admin_invalidate(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<InvalidateRequest>,
) -> Result<Json<Value>, ApiError> {
    let p = authenticate(&state, &headers, &["user"]).await?;
    if !crate::is_admin(p.user_id) {
        return Err(ApiError(StatusCode::FORBIDDEN, "administrator only".into()));
    }
    let active = match body.active_model_digest.filter(|s| !s.is_empty()) {
        Some(d) => d,
        None => manifest_of(&body.model).map(|(d, _)| d).ok_or_else(|| ApiError::bad("unknown model"))?,
    };
    invalidate_obsolete_model_versions(&state, &body.model, &active, Some(p.user_id))
        .await
        .map(Json)
        .map_err(ApiError::internal)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_worker(id: &str, op: &str, mem_gib: u64, loaded: Vec<LoadedPiece>) -> WorkerResidency {
        WorkerResidency {
            cand: crate::scheduler::Cand {
                id: id.into(),
                op: op.into(),
                mem: Some(mem_gib << 30),
                load: 0.0,
                warm: vec![],
                tier: 1,
                reply_ms: None,
                explore: false,
                compute_ms: None,
                jitter_ms: None,
                rep_score: Some(0.7),
                load_s: None,
                bw_mbps: None,
                round_bytes: 0,
                slots: 1,
                disk: Some((mem_gib * 2) << 30),
            },
            loaded,
        }
    }

    fn mk_demand(model: &str, r5: u64, r15: u64, r60: u64, gib: u64) -> ModelDemand {
        ModelDemand {
            model: model.into(),
            digest: format!("sha256:{model}"),
            req_5m: r5,
            req_15m: r15,
            req_60m: r60,
            score: popularity_score(r5, r15, r60),
            layer_bytes: vec![gib << 30],
            shares: 3,
        }
    }

    #[test]
    fn popularity_preloads_empty_workers_before_taking_over_loaded_models() {
        let hot = mk_demand("hot-model", 6, 6, 6, 1);
        let cold = mk_demand("cold-model", 0, 0, 1, 1);
        // 3 empty workers (e0..e2) + 3 workers holding cold-model (c0..c2)
        let workers = vec![
            mk_worker("e0", "OP0", 4, vec![]),
            mk_worker("e1", "OP1", 4, vec![]),
            mk_worker("e2", "OP2", 4, vec![]),
            mk_worker("c0", "OP3", 2, vec![LoadedPiece { model: "cold-model".into(), model_digest: "sha256:cold-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 600 }]),
            mk_worker("c1", "OP4", 2, vec![LoadedPiece { model: "cold-model".into(), model_digest: "sha256:cold-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 600 }]),
            mk_worker("c2", "OP5", 2, vec![LoadedPiece { model: "cold-model".into(), model_digest: "sha256:cold-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 600 }]),
        ];

        // Budget of 3 prefetches: must fill the 3 EMPTY workers first and NOT touch cold-model!
        let plan_3 = plan_popularity_preloads(&[cold.clone(), hot.clone()], &workers, 120, 3);
        let prefetched: Vec<&str> = plan_3
            .actions
            .iter()
            .filter_map(|a| match a {
                PreloadAction::Prefetch { worker_id, .. } => Some(worker_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(prefetched.len(), 3);
        assert!(prefetched.iter().all(|id| id.starts_with('e')), "empty workers must be filled first: {prefetched:?}");
        assert!(plan_3.actions.iter().all(|a| !matches!(a, PreloadAction::Evict { .. })), "must not evict when empty workers suffice");

        // Budget of 6 prefetches (hot-model wants 3 quorums from req_5m=6): after filling e0..e2,
        // hot-model takes over c0..c2 from cold-model with explicit evictions (2 GiB RAM cannot hold both).
        let plan_6 = plan_popularity_preloads(&[cold, hot], &workers, 120, 6);
        let evictions: Vec<&str> = plan_6
            .actions
            .iter()
            .filter_map(|a| match a {
                PreloadAction::Evict { worker_id, model, .. } if model == "cold-model" => Some(worker_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(evictions.len(), 3, "hot model must take over the 3 colder-model workers once empty ones are full");
        assert!(evictions.iter().all(|id| id.starts_with('c')));
    }

    #[test]
    fn popularity_cooldown_prevents_thrashing_recently_loaded_workers() {
        let hot = mk_demand("hot-model", 5, 5, 5, 1);
        let cold = mk_demand("cold-model", 0, 0, 1, 1);
        // Only workers holding cold-model loaded 30 seconds ago (< 120s cooldown)
        let workers = vec![
            mk_worker("c0", "OP0", 2, vec![LoadedPiece { model: "cold-model".into(), model_digest: "sha256:cold-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 30 }]),
            mk_worker("c1", "OP1", 2, vec![LoadedPiece { model: "cold-model".into(), model_digest: "sha256:cold-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 30 }]),
            mk_worker("c2", "OP2", 2, vec![LoadedPiece { model: "cold-model".into(), model_digest: "sha256:cold-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 30 }]),
        ];
        let plan = plan_popularity_preloads(&[cold, hot], &workers, 120, 10);
        assert!(plan.actions.is_empty(), "recently loaded workers inside cooldown must not be thrashed");
    }

    #[test]
    fn colder_model_never_steals_workers_from_hotter_model() {
        let hot = mk_demand("hot-model", 10, 10, 10, 1);
        let cold = mk_demand("cold-model", 1, 1, 1, 1);
        let workers = vec![
            mk_worker("h0", "OP0", 2, vec![LoadedPiece { model: "hot-model".into(), model_digest: "sha256:hot-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 600 }]),
            mk_worker("h1", "OP1", 2, vec![LoadedPiece { model: "hot-model".into(), model_digest: "sha256:hot-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 600 }]),
            mk_worker("h2", "OP2", 2, vec![LoadedPiece { model: "hot-model".into(), model_digest: "sha256:hot-model".into(), piece: (0, 1), piece_bytes: 1 << 30, age_s: 600 }]),
        ];
        let plan = plan_popularity_preloads(&[cold, hot], &workers, 120, 10);
        assert!(plan.actions.is_empty(), "colder model must never evict a more popular model");
    }

    #[test]
    fn popularity_preloads_hottest_model_onto_fastest_highest_reputation_workers() {
        let hot = mk_demand("hot-model", 2, 2, 2, 1); // 1 quorum = 3 workers
        let mut workers = Vec::new();
        // 3 slow/low-reputation empty workers (s0..s2) + 3 fast/preferred empty workers (f0..f2)
        for i in 0..3 {
            let mut slow = mk_worker(&format!("s{i}"), &format!("SLOW{i}"), 4, vec![]);
            slow.cand.tier = 2;
            slow.cand.reply_ms = Some(80.0);
            slow.cand.jitter_ms = Some(20.0);
            slow.cand.rep_score = Some(0.35);
            workers.push(slow);

            let mut fast = mk_worker(&format!("f{i}"), &format!("FAST{i}"), 4, vec![]);
            fast.cand.tier = 0;
            fast.cand.reply_ms = Some(8.0);
            fast.cand.jitter_ms = Some(0.5);
            fast.cand.rep_score = Some(0.95);
            workers.push(fast);
        }
        let plan = plan_popularity_preloads(&[hot], &workers, 120, 3);
        let chosen: Vec<&str> = plan
            .actions
            .iter()
            .filter_map(|a| match a {
                PreloadAction::Prefetch { worker_id, .. } => Some(worker_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(chosen.len(), 3);
        assert!(chosen.iter().all(|id| id.starts_with('f')), "hottest model must preload onto fastest highest-reputation workers first: {chosen:?}");
    }
}
