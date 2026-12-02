//! Regional API instances (pure decision + heartbeat).
//!
//! The trusted client of a hosted request is the API instance that claims its task, and every
//! round costs one round trip from that instance (through its relay) to the critical-path
//! worker. With instances in several regions sharing one database and Redis (results stream
//! back to whichever instance holds the user's HTTP connection), the task should be run by the
//! region that has the nearest eligible worker. Each instance knows, per worker, the network
//! latency measured from every region (`worker_perf.profile.per_region_net_ms`), so each one can
//! compute every live region's best anchor latency and briefly defer a task to a clearly better
//! region. After `LATENT0_API_REGION_DEFER_MS` (default 1500) any instance claims it, so a dead
//! or overloaded region never strands work (automatic recovery).
//!
//! Placement only: privacy and verification do not depend on which instance runs the task.

use std::collections::BTreeMap;

/// Best (lowest) anchor latency estimate for `region`: min over eligible workers of the
/// region's measured network time to the worker plus the worker's compute time for the model.
pub fn best_anchor_ms(workers: &[(BTreeMap<String, f64>, Option<f64>)], region: &str) -> Option<f64> {
    workers
        .iter()
        .filter_map(|(net, compute)| Some(net.get(region)? + compute.unwrap_or(0.0)))
        .fold(None, |a: Option<f64>, v| Some(a.map_or(v, |a| a.min(v))))
}

/// The region to leave the task to, if one is clearly better than ours (at least 30% and 2 ms
/// faster per round) and the task is still younger than `max_defer_ms`. An unmeasured own region
/// defers to a measured one, except for `keep_unmeasured` tasks (1 in 4, chosen by the caller):
/// those it runs itself, so a new region gets measured instead of staying cold forever.
pub fn defer_to(mine: Option<f64>, others: &[(String, f64)], age_ms: f64, max_defer_ms: f64, keep_unmeasured: bool) -> Option<String> {
    if age_ms >= max_defer_ms {
        return None;
    }
    let best = others.iter().filter(|(_, ms)| ms.is_finite()).min_by(|a, b| a.1.total_cmp(&b.1))?;
    match mine {
        Some(m) if best.1 < 0.7 * m - 2.0 => Some(best.0.clone()),
        None if keep_unmeasured => None,
        None => Some(best.0.clone()),
        _ => None,
    }
}

pub fn max_defer_ms() -> f64 {
    std::env::var("LATENT0_API_REGION_DEFER_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1500.0f64).clamp(0.0, 30_000.0)
}

/// Keep this instance's row in `api_instances` fresh (every 5 s) while it runs.
pub async fn heartbeat(db: sqlx::PgPool, region: String) {
    let id = format!("{}-{}", region, uuid::Uuid::new_v4());
    loop {
        if let Err(e) = sqlx::query("INSERT INTO api_instances(instance_id,region,last_seen) VALUES($1,$2,now()) ON CONFLICT (instance_id) DO UPDATE SET last_seen=now()")
            .bind(&id)
            .bind(&region)
            .execute(&db)
            .await
        {
            eprintln!("api region heartbeat failed: {e}");
        }
        let _ = sqlx::query("DELETE FROM api_instances WHERE last_seen < now() - interval '1 hour'").execute(&db).await;
        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
    }
}

/// Regions (other than `mine`) with an instance seen in the last 15 s.
pub async fn live_regions(db: &sqlx::PgPool, mine: &str) -> Vec<String> {
    sqlx::query_scalar("SELECT DISTINCT region FROM api_instances WHERE last_seen > now() - interval '15 seconds' AND region <> $1")
        .bind(mine)
        .fetch_all(db)
        .await
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(pairs: &[(&str, f64)], compute: f64) -> (BTreeMap<String, f64>, Option<f64>) {
        (pairs.iter().map(|(r, v)| (r.to_string(), *v)).collect(), Some(compute))
    }

    #[test]
    fn each_region_sees_its_own_nearest_worker() {
        let ws = vec![w(&[("eu", 8.0), ("us", 110.0)], 2.0), w(&[("eu", 95.0), ("us", 6.0)], 3.0), w(&[("eu", 160.0)], 1.0)];
        assert_eq!(best_anchor_ms(&ws, "eu"), Some(10.0));
        assert_eq!(best_anchor_ms(&ws, "us"), Some(9.0));
        assert_eq!(best_anchor_ms(&ws, "asia"), None);
    }

    #[test]
    fn defer_only_to_a_clearly_better_region_and_only_for_a_while() {
        let others = vec![("us".to_string(), 9.0)];
        assert_eq!(defer_to(Some(110.0), &others, 0.0, 1500.0, false).as_deref(), Some("us"));
        assert_eq!(defer_to(Some(11.0), &others, 0.0, 1500.0, false), None, "not worth moving for 2 ms");
        assert_eq!(defer_to(Some(110.0), &others, 1600.0, 1500.0, false), None, "too old: claim it anyway");
        assert_eq!(defer_to(None, &others, 0.0, 1500.0, false).as_deref(), Some("us"));
        assert_eq!(defer_to(None, &others, 0.0, 1500.0, true), None, "an unmeasured region keeps some tasks to get measured");
        assert_eq!(defer_to(Some(110.0), &[], 0.0, 1500.0, false), None);
    }
}

/// Copy the coordinator's measured relay round trips (`relay_rtt_ms`: coordinator <-> worker
/// over an idle relay, WebSocket ping/pong measured by our relay, never worker-reported) into
/// `worker_perf.profile.relay_rtt_ms` every 10 s. Every client's round goes client -> relay ->
/// worker, so for clients of a relay (private clients on users' devices included) the worker
/// with the lowest relay RTT is the nearest. `LATENT0_COORDINATOR_URL` / `_TOKEN`.
pub async fn poll_relay_rtt(db: sqlx::PgPool) {
    let Ok(base) = std::env::var("LATENT0_COORDINATOR_INTERNAL_URL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| std::env::var("LATENT0_COORDINATOR_URL").ok().filter(|v| !v.trim().is_empty()))
        .ok_or(())
    else {
        return;
    };
    let token = std::env::var("LATENT0_COORDINATOR_TOKEN").unwrap_or_default();
    let url = format!("{}/v1/workers", base.trim_end_matches('/'));
    let is_local = base.starts_with("http://127.0.0.1") || base.starts_with("http://localhost");
    let poll_every = std::time::Duration::from_secs(if is_local { 5 } else { 10 });
    let mut warned = false;
    loop {
        let (u, t) = (url.clone(), token.clone());
        let got = tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<(String, f64)>, Vec<String>)> {
            let mut req = ureq::get(&u).timeout(std::time::Duration::from_secs(5));
            if !t.is_empty() {
                req = req.set("Authorization", &format!("Bearer {t}"));
            }
            let v: serde_json::Value = req.call()?.into_json()?;
            Ok((parse_relay_rtts(&v), parse_disconnected_workers(&v)))
        })
        .await;
        match got {
            Ok(Ok((rtts, disconnected))) => {
                for (id, ms) in rtts {
                    let _ = sqlx::query(
                        "INSERT INTO worker_perf(worker_id, profile) SELECT id, jsonb_build_object('relay_rtt_ms', $2::float8) FROM workers WHERE id=$1
                         ON CONFLICT (worker_id) DO UPDATE SET profile = worker_perf.profile || jsonb_build_object('relay_rtt_ms', $2::float8)",
                    )
                    .bind(&id)
                    .bind(ms)
                    .execute(&db)
                    .await;
                }
                // Fast crash detection: if the coordinator reports a worker has no live relay socket,
                // no active session slots, and hasn't heartbeated in >10s, mark it offline early so
                // sessions are never scheduled onto dead/crashed workers.
                let mut reaped_any = false;
                for id in disconnected {
                    if let Ok(res) = sqlx::query(
                        "UPDATE workers SET state='offline'
                         WHERE id=$1 AND state IN ('online','available')
                           AND last_seen_at < now() - interval '10 seconds'
                           AND NOT EXISTS (SELECT 1 FROM task_workers tw WHERE tw.worker_id=workers.id)",
                    )
                    .bind(&id)
                    .execute(&db)
                    .await
                    {
                        if res.rows_affected() > 0 {
                            reaped_any = true;
                        }
                    }
                }
                if reaped_any {
                    crate::network::notify_change();
                }
            }
            Ok(Err(e)) => {
                // optional data (anchors fall back to other latency estimates): warn once, then
                // poll slowly
                if !warned {
                    eprintln!("note: relay RTT unavailable from the coordinator ({e:#}); retrying every 5 min");
                    warned = true;
                }
                tokio::time::sleep(std::time::Duration::from_secs(290)).await;
            }
            Err(_) => {}
        }
        tokio::time::sleep(poll_every).await;
    }
}

/// `(worker id, relay_rtt_ms)` from the coordinator's `/v1/workers` records.
pub fn parse_relay_rtts(v: &serde_json::Value) -> Vec<(String, f64)> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| Some((r["registration"]["worker_id"].as_str()?.to_owned(), r["relay_rtt_ms"].as_f64().filter(|x| x.is_finite() && *x >= 0.0)?)))
        .collect()
}

/// Worker IDs whose coordinator record explicitly shows `relay_connected == false`.
pub fn parse_disconnected_workers(v: &serde_json::Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter(|r| r["relay_connected"].as_bool() == Some(false))
        .filter_map(|r| r["registration"]["worker_id"].as_str().map(str::to_owned))
        .collect()
}

#[cfg(test)]
mod relay_tests {
    #[test]
    fn relay_rtts_parse_from_coordinator_records() {
        let v = serde_json::json!([
            {"registration": {"worker_id": "a"}, "relay_rtt_ms": 3.5},
            {"registration": {"worker_id": "b"}},
            {"registration": {"worker_id": "c"}, "relay_rtt_ms": null}
        ]);
        assert_eq!(super::parse_relay_rtts(&v), vec![("a".to_string(), 3.5)]);
    }
}
