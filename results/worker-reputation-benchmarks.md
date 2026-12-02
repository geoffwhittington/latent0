# Worker reputation: measurements from real runs

Everything here comes from the real stack on one laptop: PostgreSQL, the coordinator relay,
the API with its verified client, and CLI workers. Profiles are built from the trusted
client's per-worker measurements of verified jobs (`WorkerPerf`: replies, client-timed reply
latency, lease misses) plus outcomes from replacement records. See `docs/WORKER_REPUTATION.md`.

## Live telemetry run (`results/telemetry_runs/live1`)

- **Setup:** 6 workers, 3 operator labels, SmolLM2-135M, 6-request burst, LAN.
- **Result:** all 6 requests verified. The API recorded a profile for every participating
  worker:

  | worker | jobs | smoothed reply latency (client-timed) | tier after the run | score |
  |---|---:|---:|---|---:|
  | `worker-2087…` | 3 | 4.4 ms | standard | 0.604 |
  | `worker-62ed…` | 3 | 4.1 ms | standard | 0.610 |
  | `worker-6e81…` | 3 | 4.3 ms | standard | 0.603 |
  | `worker-bdfa…` | 3 | 4.1 ms | standard | 0.611 |
  | `worker-be5b…` | 3 | 4.1 ms | standard | 0.612 |
  | `worker-f913…` | 3 | 4.1 ms | standard | 0.612 |

- **Tiers:** every worker left probation after 3 measured jobs. None reached *preferred*:
  availability was still the 0.5 prior, because the heartbeat-based online/observed counters
  were not yet fed into the profile. They are now: the sampler adds them every minute.
- **Events:** 18 `completed` events were logged in `worker_perf_events`.

## Recovery and failure classification on the real stack

| run | event | classified as |
|---|---|---|
| `results/elastic_runs/s5h` | worker killed mid-request; slot replaced by a fresh spare in 0.55–0.76 s | the killed worker: `exited` (not dishonesty) |
| `results/piece_runs/recovery-135m-b` | worker holding party 2 / piece 0 killed mid-decode; that cell replaced in 1.61 s | `exited` |
| `ckks/tests/verified.rs` malicious modes | tampered outputs, wrong weights or scales, forged receipts | `failed_verification`; the worker is quarantined (unit-tested mapping) |

## Not yet measured

- Onboarding micro-benchmark.
- GPU and CPU throughput per operation class.
- Network RTT and bandwidth separately from compute (the simulation shows this is the most
  valuable next measurement).
- Heterogeneous real machines: all of these runs share one 4-core box.
