# Elastic worker scaling (S2, S5)

Real stack (`scripts/e2e-full-stack.sh`, driven by `scripts/quorum-sweep.sh`): PostgreSQL, Redis, the
coordinator relay, the account/task API with its verified client, and N CLI workers. Model
SmolLM2-135M, Shamir t=2 of 3 with Freivalds checks, signed receipts and both ledgers.
**Every response below was verified.**

**Caveats**
- These are logical workers, all on **one 4-core laptop**, so they are not independent machines.
- Each worker carries an operator label `op(i mod 3)`, and quorums never hold two workers with
  one label.
- WAN is the userspace delay proxy (RTT = 4 × one-way delay).
- Workload: a burst of 6 concurrent requests × 16 tokens. Raw data is in `results/elastic_runs/`.

## Aggregate throughput vs workers and sessions (50 ms RTT)

| workers | sessions per worker | quorums at once | burst wall | aggregate tokens/s | vs 3×1 |
|---:|---:|---:|---:|---:|---:|
| 3 | 1 | 1 | 374.2 s | 0.257 | 1.00× |
| 6 | 1 | 2 | 203.6 s | 0.472 | 1.84× |
| 9 | 1 | 3 | 165.3 s | 0.581 | 2.26× |
| 3 | 4 | 3 (+1 queued) | 150.5 s | 0.638 | 2.48× |

How to read this:
- **Individual request latency does not improve with more workers.** One request still runs
  62 sequential rounds on one quorum. The 3×1 per-request time (≈62 s each, served serially)
  is the floor at this RTT.
- **Aggregate throughput rises with independent quorums.** At 50 ms RTT a quorum is idle
  >90% of the time, waiting on the network. Six workers give 1.84×. Nine workers give 2.26×
  rather than 3×, because 6 requests fill three quorums only twice; that is a workload
  limit, not a scaling limit.
- **Concurrent sessions on the same workers** give the largest gain (2.48× on 3 workers).
  They use idle time without any new machines. Each session is a separate job: fresh shares,
  Freivalds vectors, receipts and an exposure-ledger entry. Each runs on its own isolated
  party host, which costs RAM per session until shared weight pages (S4, `W16::Shared`) land.
  That run used one thread per session host. The scheduler now requires
  `max-threads ≥ max-sessions`.

**0 ms RTT (compute-bound, 4 cores shared by all workers and the client)**, raw data in
`results/elastic_runs/lan/`:

| workers × sessions | wall | aggregate tokens/s | vs 3×1 |
|---|---:|---:|---:|
| 3 × 1 | 29.3 s | 3.28 | 1.00× |
| 3 × 4 | 25.2 s | 3.81 | 1.16× |
| 6 × 1 | 21.9 s | 4.38 | 1.33× |
| 9 × 1 | 18.3 s | 5.25 | 1.60× |

On one host the gain from more workers is bounded by its 4 cores. The WAN gain comes from
using idle network time and does not need more cores. All 24 responses in these runs had
the identical output hash (`a7e90043…`).

**Operator separation evidence:** the API now logs every quorum. In all reruns each
quorum held op0, op1 and op2 exactly once, for example `task 69ed… quorum: worker-f913…(operator:op0)
worker-2087…(operator:op2) worker-be5b…(operator:op1)`. See `results/elastic_runs/*/*.api.log`.

**Run-to-run variance:** a 50 ms rerun of 6 × 1 gave 0.352 tok/s against 0.472 in the first
run, and 3 × 4 gave 0.581 against 0.638. Treat single runs as ±25% on this shared host.

## Joins and departures (S5), real stack, 50 ms RTT

`scripts/e2e-full-stack.sh` with `L0E_LATE_WORKERS=3 L0E_KILL_WORKER=2`: three workers serve a
6-request burst, three more start 30 s in, and worker 2's service is killed 90 s in.

| run | joins | departure | result |
|---|---|---|---|
| `s5` (1 session, no spares, 3600 s setup wait) | late workers in a quorum **0.7 s** after start (warm caches) | the task on the killed worker failed: no replacement configured | 5/6 verified |
| `s5b` (+ spares) | as above | replacement was a busy spare (503); the client gave up | 5/6 verified |
| `s5c`, 2 sessions; client skips unreachable spares; setup-death detection | late workers used immediately | one affected task **recovered: slot replaced in 4.31 s**, verified, same output. The other was claimed before the new workers existed, so it had no spare and **failed closed** (no unverified output) | 5/6 verified |

Fixes that came out of these runs:
- Spare candidates per task: one per operator; the client's exposure ledger limits a spare to
  its own operator's slot.
- The client skips an unreachable or busy replacement instead of failing.
- A worker that dies during job setup is detected within about 1 s, not after 1 h. A real
  hang was found: the client swallowed other workers' READY frames while waiting for a
  replacement.

**Spares requested at failure time (2026-11-20).** The client now asks the API for a
replacement when its claim-time spares are used up, or when an assigned worker is already
unreachable at session start. The API reserves an online worker of the task owner whose
operator holds no share of the job, preferring workers warm for the model, and waits up to
30 s for one to free up. The client pins it and admits it through its exposure ledger. Same
scenario as above (3 workers × 2 sessions, 50 ms RTT, 6-request burst, worker 2 killed):

| run | setup | result |
|---|---|---|
| `s5d` | kill at 90 s; spare request only after connect | 4/6 verified. The 2 failures were tasks whose killed worker was unreachable while connecting; that case is now handled at session start. |
| `s5e` | kill at 90 s | 5/6 verified. The failure was a real capacity shortage: every worker was busy, and the one offered refused because its sessions were full. It failed closed. |
| `s5f` | kill at 90 s | **6/6 verified.** Tasks claimed after the late workers joined used claim-time spares, replaced in 0.45–0.50 s. |
| `s5g` | kill at 40 s; 3 late workers, all full | 4/6 verified. "No fresh spare available" after the 30 s wait, a real shortage. It failed closed. |
| `s5h` | kill at 40 s; 4 late workers (one with free slots) | **6/6 verified.** Both tasks claimed with no spare received a fresh spare at failure time (`worker-52a6…`) and replaced the slot in 0.76 s and 0.55 s. |

Tests: `remote_workers` covers a spare requested at failure time, including skipping an
unreachable first answer, and a worker unreachable at session start being substituted.

Time-to-useful for a cold new worker (empty cache) was not measured. It is bounded by the
shard download: 135M is 462 MB, and Qwen2.5-0.5B measured 76 s for 1.67 GB from a local CDN.

## Scheduler behaviour
- Workers advertise `sessions:N` and `operator:<label>`. The API keeps per-task assignments
  in `task_workers` and treats a worker as free while it has unused slots.
- Quorums are drawn least-loaded first, then by model-cache warmth, with pairwise-distinct
  operators. Task eligibility counts distinct operators, so a user whose workers share one
  label cannot block the queue.
- Adding workers is used automatically. Spare capacity first forms further quorums, then
  becomes replacement candidates (`worker_allocation`).
- Not yet in the scheduler: RTT-aware quorum placement, per-worker measured speed
  (heterogeneity), and moving a running session to a faster quorum.
