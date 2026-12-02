//! Scheduler strategy comparison by SIMULATION (run: `cargo test --release sched_sim --
//! --ignored --nocapture`). It drives the real `scheduler::plan` over a synthetic heterogeneous
//! fleet with a simple latency model; the numbers are model outputs, not measurements of real
//! machines (see results/scheduler-performance-comparison.md for the model and its limits).

#![cfg(test)]

use crate::reputation::{self, Outcome, Profile, Tier, Weights};
use crate::scheduler::{self, Cand};

#[derive(Clone, Debug)]
struct Sim {
    id: String,
    op: String,
    mem: u64,
    /// true ms per protected reply for a 1/3-model piece (compute)
    speed_ms: f64,
    /// what the worker ADVERTISES (liars inflate)
    advertised_ms: f64,
    rtt_ms: f64,
    /// probability of dying during a job
    p_fail: f64,
    /// download bandwidth for cold pieces (MB/s)
    mbps: f64,
    #[allow(dead_code)]
    class: &'static str,
}

/// xorshift for reproducible runs
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn fleet(rng: &mut Rng) -> Vec<Sim> {
    // 10 operators x 3 workers; classes mixed so every operator has a different profile
    let classes: [(&str, f64, f64, f64, f64, u64); 7] = [
        // class, speed ms, rtt ms, p_fail, MB/s, mem GiB
        // memory per worker 6-10 GiB: a 7B job needs 2-3 pieces, so piece placement matters
        ("fast-gpu", 4.0, 10.0, 0.002, 200.0, 8),
        ("slow-gpu", 12.0, 15.0, 0.005, 100.0, 8),
        ("multicore-cpu", 20.0, 8.0, 0.003, 150.0, 10),
        ("low-power-cpu", 60.0, 12.0, 0.01, 40.0, 6),
        ("remote-high-latency", 15.0, 90.0, 0.01, 30.0, 10),
        ("unstable", 18.0, 20.0, 0.15, 60.0, 8),
        ("new-unmeasured", 25.0, 25.0, 0.02, 80.0, 8),
    ];
    let mut v = Vec::new();
    for op in 0..10 {
        for k in 0..3 {
            let c = classes[(op * 3 + k + (rng.next() % 3) as usize) % classes.len()];
            let liar = rng.f() < 0.15; // fake hardware advert: claims fast-gpu speed
            v.push(Sim {
                id: format!("w{op}-{k}"),
                op: format!("op{op}"),
                mem: c.5 << 30,
                speed_ms: c.1 * (0.8 + 0.4 * rng.f()),
                advertised_ms: if liar { 4.0 } else { c.1 },
                rtt_ms: c.2,
                p_fail: c.3,
                mbps: c.4,
                class: c.0,
            });
        }
    }
    v
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Strategy {
    Random,
    FastestAdvertised,
    Reputation,
    PieceNetworkAware,
    Full,
}

#[derive(Default, Debug)]
struct Stats {
    latency_s: Vec<f64>,
    tokens: f64,
    completed: u64,
    failed: u64,
    recoveries: u64,
    download_gb: f64,
    cell_hits: u64,
    cells: u64,
    plan_us: f64,
    work: std::collections::BTreeMap<String, u64>,
}

fn simulate(strategy: Strategy, seed: u64, requests: usize) -> Stats {
    let mut rng = Rng(seed);
    let workers = fleet(&mut rng);
    // Qwen2.5-7B-like: 28 layers of 0.45 GiB + 1.1 GiB head
    let mut layer_bytes = vec![450u64 << 20; 28];
    layer_bytes.push(1100 << 20);
    let rounds_per_layer = 4.0; // unfused protocol
    let tokens = 32.0;
    let w = Weights::default();
    let mut prof: Vec<Profile> = vec![Profile::default(); workers.len()];
    let mut warm: Vec<Vec<(usize, usize)>> = vec![Vec::new(); workers.len()];
    let mut st = Stats::default();
    for req in 0..requests {
        // what the strategy may see
        let measured: Vec<f64> = prof.iter().filter_map(|p| p.reply_ms).collect();
        let fleet_ms = if measured.is_empty() { None } else { Some(median(measured)) };
        let explore = reputation::explore_claim(&uuid::Uuid::from_u128(seed as u128 * 1_000_003 + req as u128), &w);
        let mut order: Vec<usize> = (0..workers.len()).collect();
        if strategy == Strategy::Random {
            for i in (1..order.len()).rev() {
                order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
            }
        }
        let mut cands: Vec<Cand> = order
            .iter()
            .map(|&i| {
                let s = &workers[i];
                let sc = reputation::score(&prof[i], fleet_ms, &w);
                let (tier, reply_ms, warm_c) = match strategy {
                    Strategy::Random => (1, None, vec![]),
                    Strategy::FastestAdvertised => (1, Some(s.advertised_ms), vec![]),
                    Strategy::Reputation => (reputation::rank(sc.tier, explore).unwrap_or(9), prof[i].reply_ms, vec![]),
                    Strategy::PieceNetworkAware => (1, Some(s.rtt_ms), warm[i].clone()),
                    Strategy::Full => (reputation::rank(sc.tier, explore).unwrap_or(9), prof[i].reply_ms, warm[i].clone()),
                };
                Cand {
                    id: s.id.clone(),
                    op: s.op.clone(),
                    mem: Some(s.mem),
                    load: 0.0,
                    warm: warm_c,
                    tier,
                    reply_ms,
                    compute_ms: prof[i].compute_ms,
                    explore: false,
                    jitter_ms: prof[i].reply_jitter_ms,
                    rep_score: Some(sc.total),
                    load_s: prof[i].load_s,
                    slots: 1,
                    disk: None,
                    bw_mbps: None,
                    round_bytes: 0,
                }
            })
            .filter(|c| c.tier < 9)
            .collect();
        if matches!(strategy, Strategy::Reputation | Strategy::Full) {
            scheduler::fill_unmeasured(&mut cands);
        }
        let t = std::time::Instant::now();
        let Some(plan) = scheduler::plan(&cands, 3, &layer_bytes, None, 8) else {
            st.failed += 1;
            continue;
        };
        st.plan_us += t.elapsed().as_secs_f64() * 1e6;
        let pb = scheduler::piece_bytes(&layer_bytes, &plan.ranges);
        let idx = |c: usize| order[c];
        // setup: cold cells download their piece (in parallel; the slowest gates the job)
        let mut setup = 0f64;
        for row in &plan.grid {
            for (p, &c) in row.iter().enumerate() {
                let i = idx(c);
                st.cells += 1;
                if warm[i].contains(&plan.ranges[p]) {
                    st.cell_hits += 1;
                } else {
                    setup = setup.max(pb[p] as f64 / 1e6 / workers[i].mbps);
                    st.download_gb += pb[p] as f64 / 1e9;
                    warm[i] = vec![plan.ranges[p]]; // one piece per worker cache in this model
                }
            }
        }
        // per round: the client needs 2 of 3 parties; each party's cell time scales with its
        // piece share of the model; the round waits for the 2nd fastest party (+ its RTT)
        let mut decode_s = 0f64;
        let mut failed_cells = Vec::new();
        for (p, &(a, b)) in plan.ranges.iter().enumerate() {
            let share = pb[p] as f64 / layer_bytes.iter().sum::<u64>() as f64;
            let mut party_ms: Vec<f64> = plan.grid.iter().map(|row| {
                let s = &workers[idx(row[p])];
                s.speed_ms * share * 3.0 / ((b - a) as f64).max(1.0) + s.rtt_ms
            }).collect();
            party_ms.sort_by(|x, y| x.partial_cmp(y).unwrap());
            decode_s += party_ms[1] / 1e3 * rounds_per_layer * (b - a) as f64 * tokens;
            for row in &plan.grid {
                if rng.f() < workers[idx(row[p])].p_fail {
                    failed_cells.push(idx(row[p]));
                }
            }
        }
        // a failed cell is replaced (recovery: a cold spare downloads the piece) or, with more
        // than one failure in a job, the job fails closed
        let mut ok = true;
        if failed_cells.len() > 1 {
            ok = false;
        } else if failed_cells.len() == 1 {
            st.recoveries += 1;
            decode_s += 0.5 + pb[0] as f64 / 1e6 / 100.0;
        }
        for row in &plan.grid {
            for &c in row {
                let i = idx(c);
                let o = if failed_cells.contains(&i) {
                    Outcome::Exited
                } else {
                    // observed per-reply latency: compute + RTT with noise
                    let ms = (workers[i].speed_ms + workers[i].rtt_ms) * (0.9 + 0.2 * rng.f());
                    Outcome::Completed {
                        replies: 100,
                        reply_s: ms / 10.0,
                        compute_s: None,
                        load_s: Some(setup),
                        lease_misses: 0,
                        model: None,
                        region: None,
                    }
                };
                reputation::record(&mut prof[i], &o, &w);
                prof[i].online_s += 1;
                prof[i].observed_s += 1;
                *st.work.entry(workers[i].id.clone()).or_default() += 1;
            }
        }
        if ok {
            st.completed += 1;
            st.tokens += tokens;
            st.latency_s.push(setup + decode_s);
        } else {
            st.failed += 1;
        }
    }
    let _ = Tier::Probation;
    st
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
#[ignore]
fn sched_sim_compare_strategies() {
    println!("| strategy | median latency s | p90 latency s | completed | failed | recoveries | download GB | cache hit | tokens/s (sequential) | workers used | top-5 share | plan µs |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for s in [Strategy::Random, Strategy::FastestAdvertised, Strategy::Reputation, Strategy::PieceNetworkAware, Strategy::Full] {
        // 5 fleets x 120 requests
        let mut lat = Vec::new();
        let (mut comp, mut fail, mut rec, mut dl, mut hits, mut cells, mut tok, mut us, mut n) = (0u64, 0u64, 0u64, 0f64, 0u64, 0u64, 0f64, 0f64, 0u64);
        let mut used = 0usize;
        let mut top5 = 0f64;
        for seed in 1..=5u64 {
            let st = simulate(s, seed * 7919, 120);
            lat.extend(st.latency_s.iter().copied());
            comp += st.completed;
            fail += st.failed;
            rec += st.recoveries;
            dl += st.download_gb;
            hits += st.cell_hits;
            cells += st.cells;
            tok += st.tokens;
            us += st.plan_us;
            n += 120;
            used += st.work.len();
            let mut w: Vec<u64> = st.work.values().copied().collect();
            w.sort_unstable_by(|a, b| b.cmp(a));
            top5 += w.iter().take(5).sum::<u64>() as f64 / w.iter().sum::<u64>().max(1) as f64;
        }
        let total_s: f64 = lat.iter().sum();
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p = |q: f64| lat[((lat.len() - 1) as f64 * q) as usize];
        println!(
            "| {s:?} | {:.0} | {:.0} | {comp} | {fail} | {rec} | {:.0} | {:.0}% | {:.3} | {:.1} | {:.0}% | {:.0} |",
            p(0.5),
            p(0.9),
            dl,
            100.0 * hits as f64 / cells.max(1) as f64,
            tok / total_s,
            used as f64 / 5.0,
            100.0 * top5 / 5.0,
            us / n as f64
        );
    }
}
