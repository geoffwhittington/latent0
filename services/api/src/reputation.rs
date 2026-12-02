//! Worker performance profiles, scoring and scheduling tiers (pure, unit-tested).
//!
//! Inputs are measurements from real verified jobs, taken from the trusted client's report:
//! - reply latency, measured by the client from send to accepted reply;
//! - piece load time;
//! - outcomes (completed, exited, unresponsive, failed verification).
//!
//! A worker's self-reported hardware is never treated as performance evidence.
//!
//! **Not a security decision.** Tiers and scores only rank workers that already passed the
//! security filters: operator isolation, exposure ledger, pinned identity. No score can admit
//! a worker those rules refuse. Quarantine (after a confirmed verification failure) only
//! removes a worker from scheduling; detection itself is the client's Freivalds and receipt
//! checks.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Stored profile (one row of `worker_perf`). Missing fields default (rows start as `{}` and
/// the sampler adds availability counters before any job is recorded).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Profile {
    pub jobs_assigned: i64,
    pub jobs_succeeded: i64,
    pub failures_exited: i64,
    pub failures_unresponsive: i64,
    pub failures_verification: i64,
    /// decayed outcome counts (recent behaviour dominates; transient faults fade)
    pub recent_ok: f64,
    pub recent_bad: f64,
    pub replies: i64,
    /// smoothed client-observed per-reply latency for this worker (ms)
    pub reply_ms: Option<f64>,
    /// smoothed pure worker compute time per reply (ms, excludes network RTT)
    pub compute_ms: Option<f64>,
    /// smoothed latency jitter |sample_ms - reply_ms| (ms); low jitter prevents quorum tail stalls
    pub reply_jitter_ms: Option<f64>,
    /// cumulative straggler lease misses observed by clients across jobs
    pub lease_misses: i64,
    /// per-model EWMA of client-observed reply latency (ms) so 135M speed never distorts 32B ranking
    pub per_model_reply_ms: BTreeMap<String, f64>,
    /// per-model EWMA of pure worker compute time (ms)
    pub per_model_compute_ms: BTreeMap<String, f64>,
    /// per client-region EWMA of the network part of a reply (reply - compute, ms): the round
    /// trip from that region's API/relay to this worker. Model independent; the scheduler adds
    /// the model's compute time to it. This is what makes "nearest worker" region specific.
    pub per_region_net_ms: BTreeMap<String, f64>,
    /// per `region|model` EWMA of the whole client-measured reply (ms). Preferred over
    /// `net + compute` because `compute` is worker-reported; the split is only the fallback for
    /// models this worker has not served from that region yet.
    pub per_region_reply_ms: BTreeMap<String, f64>,
    pub load_s: Option<f64>,
    /// EWMA of client-observed sustained wire bandwidth for this worker (Mbps)
    pub bw_mbps: Option<f64>,
    /// jobs that produced latency measurements
    pub samples: i64,
    /// heartbeat-observed availability (seconds online / seconds observed)
    pub online_s: i64,
    pub observed_s: i64,
}

impl Profile {
    /// Best latency estimate for `model` including a tail-latency jitter penalty (`+ 0.5 * jitter`),
    /// preferring exact per-model measurements over the global average.
    #[allow(dead_code)]
    pub fn effective_reply_ms(&self, model: Option<&str>) -> Option<f64> {
        let base = model
            .and_then(|m| self.per_model_reply_ms.get(m).copied())
            .or(self.reply_ms)?;
        let jitter = self.reply_jitter_ms.unwrap_or(0.0).max(0.0);
        Some(base + 0.5 * jitter)
    }
}

/// A region label as used in `LATENT0_API_REGION` / `region:<r>` capabilities.
pub fn valid_region(r: &str) -> bool {
    !r.is_empty() && r.len() <= 64 && r.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// This API instance's region (`LATENT0_API_REGION`), if set and valid.
pub fn api_region() -> Option<String> {
    std::env::var("LATENT0_API_REGION").ok().map(|r| r.trim().to_owned()).filter(|r| valid_region(r))
}

/// What one finished job says about one worker.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// took part and the job verified
    Completed {
        replies: i64,
        reply_s: f64,
        compute_s: Option<f64>,
        load_s: Option<f64>,
        lease_misses: i64,
        model: Option<String>,
        /// region of the trusted client that measured this job (`LATENT0_API_REGION`)
        region: Option<String>,
    },
    /// its process/connection went away mid-job (could be an operator shutdown: not dishonesty)
    Exited,
    /// missed its lease deadline and was replaced
    Unresponsive,
    /// its output or receipt failed the client's checks: durable, quarantines
    FailedVerification,
}

/// Tunables (`LATENT0_REPUTATION` JSON overrides any field).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Weights {
    pub performance: f64,
    pub reliability: f64,
    pub availability: f64,
    /// EWMA weight of a new latency sample
    pub alpha: f64,
    /// per-job decay of the recent outcome counts
    pub decay: f64,
    /// jobs before a worker leaves probation
    pub probation_samples: i64,
    pub preferred_score: f64,
    pub reserve_score: f64,
    /// percent of claims that may rank probation workers like standard ones (exploration)
    pub explore_percent: u64,
}

impl Default for Weights {
    fn default() -> Self {
        Self { performance: 0.5, reliability: 0.35, availability: 0.15, alpha: 0.3, decay: 0.9, probation_samples: 3, preferred_score: 0.8, reserve_score: 0.5, explore_percent: 10 }
    }
}

impl Weights {
    pub fn from_env() -> Self {
        std::env::var("LATENT0_REPUTATION").ok().and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default()
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Preferred,
    Standard,
    Reserve,
    Probation,
    Quarantined,
}

impl Tier {
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Preferred => "preferred",
            Tier::Standard => "standard",
            Tier::Reserve => "reserve",
            Tier::Probation => "probation",
            Tier::Quarantined => "quarantined",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        serde_json::from_value(serde_json::Value::String(s.to_string())).ok()
    }
}

/// Apply one job outcome.
pub fn record(p: &mut Profile, o: &Outcome, w: &Weights) {
    p.jobs_assigned += 1;
    p.recent_ok *= w.decay;
    p.recent_bad *= w.decay;
    match o {
        Outcome::Completed { replies, reply_s, compute_s, load_s, lease_misses, model, region } => {
            p.jobs_succeeded += 1;
            p.recent_ok += 1.0;
            if *lease_misses > 0 {
                p.lease_misses = p.lease_misses.saturating_add(*lease_misses);
                // Frequent stragglers gently lose reliability without being treated as dishonest.
                p.recent_bad += 0.15 * (*lease_misses).min(5) as f64;
            }
            if *replies > 0 {
                let ms = reply_s * 1e3 / *replies as f64;
                if let Some(old) = p.reply_ms {
                    let diff = (ms - old).abs();
                    p.reply_jitter_ms = Some(p.reply_jitter_ms.map_or(diff, |j| j + w.alpha * (diff - j)));
                }
                p.reply_ms = Some(p.reply_ms.map_or(ms, |old| old + w.alpha * (ms - old)));
                if let Some(cs) = compute_s.filter(|v| v.is_finite() && *v >= 0.0) {
                    // worker-reported: never more than the client-measured reply time
                    let cms = (cs * 1e3 / *replies as f64).min(ms);
                    p.compute_ms = Some(p.compute_ms.map_or(cms, |old| old + w.alpha * (cms - old)));
                    if let Some(r) = region.as_deref().filter(|r| valid_region(r)) {
                        let net = (ms - cms).max(0.0);
                        let e = p.per_region_net_ms.entry(r.to_owned()).or_insert(net);
                        *e += w.alpha * (net - *e);
                        if let Some(m) = model.as_deref().filter(|m| !m.is_empty()) {
                            let e = p.per_region_reply_ms.entry(format!("{r}|{m}")).or_insert(ms);
                            *e += w.alpha * (ms - *e);
                        }
                    }
                    if let Some(m) = model.as_deref().filter(|m| !m.is_empty()) {
                        let e = p.per_model_compute_ms.entry(m.to_owned()).or_insert(cms);
                        *e += w.alpha * (cms - *e);
                    }
                }
                if let Some(m) = model.as_deref().filter(|m| !m.is_empty()) {
                    let e = p.per_model_reply_ms.entry(m.to_owned()).or_insert(ms);
                    *e += w.alpha * (ms - *e);
                }
                p.replies += replies;
                p.samples += 1;
            }
            if let Some(l) = load_s.filter(|v| v.is_finite() && *v >= 0.0) {
                p.load_s = Some(p.load_s.map_or(l, |old| old + w.alpha * (l - old)));
            }
        }
        Outcome::Exited => {
            p.failures_exited += 1;
            p.recent_bad += 1.0;
        }
        Outcome::Unresponsive => {
            p.failures_unresponsive += 1;
            p.recent_bad += 1.0;
        }
        Outcome::FailedVerification => {
            p.failures_verification += 1;
            p.recent_bad += 1.0;
        }
    }
}

/// Score components in [0, 1], shown to the operator.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Score {
    pub performance: f64,
    pub reliability: f64,
    pub availability: f64,
    /// how much the performance estimate is based on this worker's own samples (0..1)
    pub confidence: f64,
    pub total: f64,
    pub tier: Tier,
}

/// `fleet_reply_ms`: median smoothed latency of measured workers (the normalisation).
pub fn score(p: &Profile, fleet_reply_ms: Option<f64>, w: &Weights) -> Score {
    // reliability: Laplace-smoothed recent success (one bad job among many recovers; a new
    // worker starts at 0.5 + benefit of the doubt from the prior)
    let reliability = (p.recent_ok + 1.0) / (p.recent_ok + p.recent_bad + 2.0);
    // performance: fleet median / own latency, capped at 2x, shrunk toward the fleet average
    // until enough samples exist (one fast job must not dominate placement)
    let confidence = p.samples as f64 / (p.samples as f64 + w.probation_samples as f64);
    let raw = match (p.reply_ms, fleet_reply_ms) {
        (Some(me), Some(fleet)) if me > 0.0 && fleet > 0.0 => (fleet / me).min(2.0) / 2.0,
        _ => 0.5,
    };
    let performance = confidence * raw + (1.0 - confidence) * 0.5;
    let availability = if p.observed_s > 0 { p.online_s as f64 / p.observed_s as f64 } else { 0.5 };
    let total = (w.performance * performance + w.reliability * reliability + w.availability * availability) / (w.performance + w.reliability + w.availability);
    let tier = if p.failures_verification > 0 {
        Tier::Quarantined
    } else if p.samples < w.probation_samples {
        Tier::Probation
    } else if total >= w.preferred_score && reliability >= 0.9 {
        Tier::Preferred
    } else if total < w.reserve_score || reliability < 0.7 {
        Tier::Reserve
    } else {
        Tier::Standard
    };
    Score { performance, reliability, availability, confidence, total, tier }
}

/// Scheduling order of a tier for one claim. Exploration (a bounded share of claims, chosen
/// deterministically from the task id) ranks probation workers with standard ones so new
/// contributors build a record. Quarantined workers are never scheduled (`None`).
pub fn rank(tier: Tier, explore: bool) -> Option<u8> {
    match tier {
        Tier::Preferred => Some(0),
        Tier::Standard => Some(1),
        Tier::Probation if explore => Some(1),
        Tier::Reserve => Some(2),
        Tier::Probation => Some(3),
        Tier::Quarantined => None,
    }
}

/// Whether this claim explores. Keyed by a per-process server secret, not the task id alone:
/// clients choose their task ids, and with a plain `id % 100` an attacker could make every one
/// of its own requests an exploration claim and so reliably place its own new (sybil) workers.
pub fn explore_claim(task_id: &uuid::Uuid, w: &Weights) -> bool {
    use sha2::{Digest, Sha256};
    static SECRET: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    let secret = SECRET.get_or_init(rand::random::<[u8; 32]>);
    let h = Sha256::new().chain_update(secret).chain_update(task_id.as_bytes()).finalize();
    (u64::from_le_bytes(h[..8].try_into().unwrap()) % 100) < w.explore_percent
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done(ms: f64) -> Outcome {
        Outcome::Completed {
            replies: 100,
            reply_s: ms / 1e3 * 100.0,
            compute_s: Some(ms * 0.6 / 1e3 * 100.0),
            load_s: Some(2.0),
            lease_misses: 0,
            model: None,
            region: None,
        }
    }

    #[test]
    fn network_latency_is_kept_per_client_region() {
        let w = Weights::default();
        let mut p = Profile::default();
        let job = |reply_ms: f64, compute_ms: f64, region: &str| Outcome::Completed {
            replies: 10,
            reply_s: reply_ms * 10.0 / 1e3,
            compute_s: Some(compute_ms * 10.0 / 1e3),
            load_s: None,
            lease_misses: 0,
            model: None,
            region: Some(region.into()),
        };
        record(&mut p, &job(12.0, 2.0, "europe-west1"), &w);
        record(&mut p, &job(182.0, 2.0, "us-central1"), &w);
        record(&mut p, &job(12.0, 2.0, "bad region!"), &w);
        assert!((p.per_region_net_ms["europe-west1"] - 10.0).abs() < 1e-9);
        assert!((p.per_region_net_ms["us-central1"] - 180.0).abs() < 1e-9);
        assert_eq!(p.per_region_net_ms.len(), 2, "invalid region labels are ignored");
    }

    #[test]
    fn per_model_speed_separates_small_and_large_models() {
        let w = Weights::default();
        let mut p = Profile::default();
        record(
            &mut p,
            &Outcome::Completed {
                replies: 100,
                reply_s: 0.4, // 4 ms/reply on 135M
                compute_s: Some(0.2),
                load_s: Some(1.0),
                lease_misses: 0,
                model: Some("smollm2-135m".into()),
                region: None,
            },
            &w,
        );
        record(
            &mut p,
            &Outcome::Completed {
                replies: 100,
                reply_s: 2.0, // 20 ms/reply on 32B
                compute_s: Some(1.5),
                load_s: Some(8.0),
                lease_misses: 0,
                model: Some("qwen2.5-32b".into()),
                region: None,
            },
            &w,
        );
        let m135 = p.per_model_reply_ms.get("smollm2-135m").copied().unwrap();
        let m32b = p.per_model_reply_ms.get("qwen2.5-32b").copied().unwrap();
        assert!((m135 - 4.0).abs() < 1e-6);
        assert!((m32b - 20.0).abs() < 1e-6);
        assert!(p.effective_reply_ms(Some("smollm2-135m")).unwrap() < p.effective_reply_ms(Some("qwen2.5-32b")).unwrap());
    }

    #[test]
    fn jitter_and_stragglers_penalize_spiky_workers() {
        let w = Weights::default();
        let mut steady = Profile::default();
        let mut spiky = Profile::default();
        for i in 0..8 {
            record(&mut steady, &done(20.0), &w);
            let ms = if i % 2 == 0 { 10.0 } else { 30.0 };
            record(
                &mut spiky,
                &Outcome::Completed {
                    replies: 100,
                    reply_s: ms / 1e3 * 100.0,
                    compute_s: None,
                    load_s: None,
                    lease_misses: if i % 2 == 1 { 2 } else { 0 },
                    model: None,
                    region: None,
                },
                &w,
            );
        }
        assert!(steady.reply_jitter_ms.unwrap_or(0.0) < 0.01);
        assert!(spiky.reply_jitter_ms.unwrap_or(0.0) > 5.0);
        assert!(steady.effective_reply_ms(None).unwrap() < spiky.effective_reply_ms(None).unwrap());
        assert!(score(&steady, Some(20.0), &w).reliability > score(&spiky, Some(20.0), &w).reliability);
    }

    #[test]
    fn new_workers_start_on_probation_and_graduate_with_samples() {
        let w = Weights::default();
        let mut p = Profile::default();
        assert_eq!(score(&p, Some(50.0), &w).tier, Tier::Probation);
        for _ in 0..3 {
            record(&mut p, &done(50.0), &w);
        }
        p.online_s = 100;
        p.observed_s = 100;
        let s = score(&p, Some(50.0), &w);
        assert_ne!(s.tier, Tier::Probation);
        assert!((s.performance - (0.5 * 0.5 + 0.5 * 0.5)).abs() < 1e-9, "at fleet median: 0.5 whatever the confidence");
    }

    #[test]
    fn one_fast_sample_does_not_dominate() {
        let w = Weights::default();
        let mut lucky = Profile::default();
        record(&mut lucky, &done(5.0), &w); // 10x faster than the fleet, once
        let mut steady = Profile::default();
        for _ in 0..20 {
            record(&mut steady, &done(25.0), &w); // 2x faster, consistently
        }
        assert!(score(&steady, Some(50.0), &w).performance > score(&lucky, Some(50.0), &w).performance);
    }

    #[test]
    fn transient_faults_recover_but_verification_failures_are_durable() {
        let w = Weights::default();
        let mut p = Profile { online_s: 1, observed_s: 1, ..Default::default() };
        for _ in 0..5 {
            record(&mut p, &done(50.0), &w);
        }
        record(&mut p, &Outcome::Exited, &w);
        record(&mut p, &Outcome::Unresponsive, &w);
        let dip = score(&p, Some(50.0), &w).reliability;
        for _ in 0..30 {
            record(&mut p, &done(50.0), &w);
        }
        assert!(score(&p, Some(50.0), &w).reliability > dip + 0.1, "recovers after good jobs");
        record(&mut p, &Outcome::FailedVerification, &w);
        for _ in 0..100 {
            record(&mut p, &done(10.0), &w);
        }
        assert_eq!(score(&p, Some(50.0), &w).tier, Tier::Quarantined, "speed never clears a verification failure");
        assert_eq!(rank(Tier::Quarantined, true), None);
    }

    #[test]
    fn tier_order_and_bounded_exploration() {
        assert!(rank(Tier::Preferred, false) < rank(Tier::Standard, false));
        assert!(rank(Tier::Reserve, false) < rank(Tier::Probation, false));
        assert_eq!(rank(Tier::Probation, true), rank(Tier::Standard, false));
        let w = Weights::default();
        let explored = (0..10_000u128).filter(|i| explore_claim(&uuid::Uuid::from_u128(i * 7919), &w)).count();
        assert!((800..1200).contains(&explored), "about 10% of claims explore: {explored}");
    }

    #[test]
    fn partial_profiles_parse_with_defaults() {
        let p: Profile = serde_json::from_value(serde_json::json!({"online_s": 120, "observed_s": 180})).unwrap();
        assert_eq!((p.online_s, p.observed_s, p.jobs_assigned), (120, 180, 0));
        let w = Weights::default();
        assert!((score(&p, None, &w).availability - 120.0 / 180.0).abs() < 1e-9);
    }

    #[test]
    fn weights_are_configurable() {
        let w: Weights = serde_json::from_str(r#"{"performance":1.0,"reliability":0.0,"availability":0.0}"#).unwrap();
        let mut p = Profile::default();
        for _ in 0..50 {
            record(&mut p, &done(25.0), &w);
        }
        assert!((score(&p, Some(50.0), &w).total - score(&p, Some(50.0), &w).performance).abs() < 1e-9);
    }
}
