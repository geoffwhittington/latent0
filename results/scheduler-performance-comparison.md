# Scheduler strategy comparison

**This is a simulation, not a measurement of real machines.** `services/api/src/sched_sim.rs`
drives the real `scheduler::plan` code over synthetic fleets with a simple latency model. Run
it with `cargo test --release sched_sim -- --ignored --nocapture` from `services/api`. Every
strategy obeys the same security rules (one operator per party, eligibility); they differ only
in what each one may see when ranking.

## Model

- **Fleet:** 10 operators × 3 workers per fleet; 5 fleets (seeds) × 120 sequential requests per
  strategy.
- **Worker classes:**

  | class | ms/reply | RTT ms | P(fail per piece per job) | download MB/s | RAM GiB |
  |---|---:|---:|---:|---:|---:|
  | fast GPU | 4 | 10 | 0.002 | 200 | 8 |
  | slow GPU | 12 | 15 | 0.005 | 100 | 8 |
  | multicore CPU | 20 | 8 | 0.003 | 150 | 10 |
  | low-power CPU | 60 | 12 | 0.01 | 40 | 6 |
  | remote high-latency | 15 | 90 | 0.01 | 30 | 10 |
  | unstable | 18 | 20 | 0.15 | 60 | 8 |
  | new / unmeasured | 25 | 25 | 0.02 | 80 | 8 |

  Speeds have ±20% per-worker variation. 15% of workers **lie**: they advertise fast-GPU
  speed.
- **Workload:** Qwen2.5-7B-shaped (28 layers + head, unfused, 4 rounds per layer), 32 tokens
  per request, 3 parties. With 6–10 GiB per worker a job needs 2–3 pieces.
- **Round time:** each round goes to the piece holding its layer. The client needs 2 of 3
  parties, so a round waits for the second fastest of the three party cells (compute + RTT).
- **Cold cells** download their piece first; the slowest download gates the job. A worker
  caches one piece.
- **Failures:** one failed cell in a job is recovered (a cold spare downloads the piece); two
  or more fail the job closed.
- **Measurements fed to reputation** after each job: the observed reply time (compute + RTT,
  ±10% noise) and outcomes.

## Strategies

1. **Random:** random order among eligible workers.
2. **FastestAdvertised:** ranks by *advertised* speed. Liars exploit it.
3. **Reputation:** measured reply latency, tier and reliability; optimistic start for
   unmeasured workers; 10% exploration.
4. **PieceNetworkAware (oracle):** ranks by each worker's **true RTT** plus cached pieces.
   The real system measures reply time including the network, not RTT separately, so this
   row is an upper bound for "measure RTT separately", not an implemented strategy.
5. **Full:** reputation plus cached pieces, one cost per cell (latency × tier factor × 1.25 if
   the piece must be downloaded).

## Results (600 requests per strategy)

| strategy | median latency s | p90 latency s | completed | failed closed | recoveries | download GB | cell cache hit | tokens/s (sequential) | workers used | top-5 share of work |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 202 | 374 | 596 | 4 | 120 | 12771 | 51% | 0.138 | 8.2 | 67% |
| FastestAdvertised | 59 | 205 | 595 | 5 | 75 | 215 | 99% | 0.336 | 6.0 | 83% |
| Reputation | 50 | 121 | 597 | 3 | 27 | 1113 | 96% | 0.498 | 15.8 | 80% |
| PieceNetworkAware (oracle RTT) | 39 | 49 | 600 | 0 | 14 | 215 | 99% | 0.714 | 6.0 | 83% |
| **Full** (implemented) | 50 | 121 | 596 | 4 | 77 | 653 | 97% | 0.473 | 13.8 | 80% |

Planning overhead is 10–40 µs per claim for 30 candidates.

## What the numbers support

- **Measured beats advertised.** Full and Reputation, which use client-measured latency and
  reliability, beat FastestAdvertised:
  - median 50 s against 59 s, p90 121 s against 205 s;
  - 40–48% more sequential tokens/s;
  - fake adverts gain a worker nothing.
- **Exploration spreads the work.** 13.8–15.8 workers are used, against 6 for the
  greedy/static strategies. That costs extra downloads: 653–1113 GB against 215 GB.
- **Measuring RTT separately is the most valuable next step.** The oracle-RTT strategy is
  best (p90 49 s), because round time in this model is dominated by the second-fastest
  party's RTT, and reply time mixes RTT with compute noise.

## Findings that changed the code

Two defects in the reputation ranking were found by this simulation and fixed before the
numbers above:
1. **Unmeasured workers sorted as the slowest.** Exploration ranked probation workers like
   standard ones but they still lost on speed, so the first-measured workers locked in.
   Reputation was no better than random (median 81 s). Fix: unmeasured workers rank as the
   fleet median (`scheduler::fill_unmeasured`).
2. **Strict "warm piece first" ordering** kept early unstable or slow picks forever (Full was
   worse than Reputation: median 71 s, p90 206 s). Fix: one cost combining latency, tier and a
   cold-piece factor.

## Limits

- Sequential requests only (no contention model).
- Recovery is modelled crudely.
- One piece per worker cache.
- No GPU and CPU differences per operation size.
- Synthetic classes.

Real heterogeneous machines and genuine multi-host runs are needed to confirm any of this
(priority 7).
