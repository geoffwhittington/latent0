# Latency-aware scheduling: one near worker sets the speed

Date: 2026-11-25. Status: implemented (scheduler, reputation, credits, regional claim); local e2e green; cloud
validation pending (see PLAN Log).

## Why

With precomputed seed-party replies (`docs/PROTOCOL_FLOW.md`, `results/precompute.md`), a Shamir t=2/n=3 round waits
for one worker only: the full-share ("anchor") party. The client sends the two seed parties their requests up to
64 rounds early, so their round trips overlap. Decode speed ≈ rounds × RTT(trusted client, anchor) as long as the
seed parties keep up on throughput (`scripts/estimate-speed.py`).

So the scheduler should not treat the three parties alike:

| Party | Role | What matters | Rank by |
|---|---|---|---|
| 0 | anchor (critical path) | round-trip latency from the trusted client | measured `reply_ms` (as before) |
| 1.. | seed | compute throughput at the anchor's pace | `max(compute_ms, reply_ms/64, pace)` |

`pace` = the anchor's per-round time. Every seed worker at or below the pace costs the same, so reputation and load
decide among them, and fast machines (GPUs) stay free for models that need them. A seed worker slower than the pace
loses whatever its reputation. A near worker with slow compute is not chosen as a seed: it would set the pace for
everyone.

## Mixed GPU / CPU fleets

- A job is as fast as its slowest party (all parties compute the same amount), so GPUs pay off when every party of a
  job has one. The seed rule groups machines by what the job needs: a small, latency-bound model gets "fast enough"
  workers; the GPUs remain for large models, where they keep the pace.
- Within a party, pieces run in sequence. Piece boundaries are common to all parties and balanced by bytes (memory).
  Speed-weighted boundaries are **not** done: there is no trusted per-byte throughput measurement yet (`compute_ms`
  is per reply for whatever piece a worker held), and self-reported hardware is not performance evidence. Revisit
  once workers report per-piece compute in their receipts.

## Per-region latency

`worker_perf.profile.per_region_net_ms[region]` keeps the network part of a reply (reply − compute) as measured by
API instances in that region (`LATENT0_API_REGION`). Scheduling uses `net[region] + compute(model)` when measured,
else the global per-model reply time. Private client sessions use the requester's `region` (already a session
field), else the API's region.

## Regional API instances

Hosted chat: the API instance that claims a task is its trusted client. Instances in several regions share one
Postgres and Redis (results stream back through Redis to whichever instance holds the user's HTTP connection). Each
instance heartbeats into `api_instances`. When claiming, it computes every live region's best anchor latency from
the per-region measurements and **defers** (skips) a task for up to `LATENT0_API_REGION_DEFER_MS` (1500 ms) if
another region is clearly better (≥30% and 2 ms faster). After that any instance claims it, so a dead or
overloaded region never strands work.

Deployment notes (not done here):
- each region needs its own coordinator relay next to the API (rounds go API → relay → worker); cluster ownership
  should prefer the relay in the worker's region;
- the global entry point (DNS / load balancer) can stay simple: any instance accepts any request.

## Recovery

- Spares are ordered nearest-first (within warm/tier), so replacing a failed anchor keeps regional latency. The
  client re-picks the nearest live party after every replacement (20% hysteresis, `ss.rs`).
- Regional deferral is time-bounded: a task never waits more than 1.5 s for a better region.

## Incentive: anchor bonus

Anchor-party workers earn `100 + LATENT0_ANCHOR_BONUS_PCT` (default 25) percent per paid reply, out of the same
worker pool. The user's charge is unchanged; seed parties (whose latency is hidden) earn slightly less. The role is
assigned by the server from client-measured latency, so it cannot be claimed by a worker. Marked in the session's
`workers` JSON (`"anchor": true`).

## Known limitations (independent review 2026-11-25)

- The anchor bonus goes to the scheduler's party 0. The client may move the critical path to another party when
  its measurements disagree (or after a replacement); the bonus then goes to the wrong party. It only
  redistributes the worker pool (nothing minted). Fix: pay by the client's per-party critical-round count.
- Worker-reported compute time is capped by the client-measured reply time, and region latency prefers the
  client-measured total per (region, model); but a worker can still under-report compute to look fast enough as a
  seed. Effect: speed (it slows rounds), never privacy or correctness.
- Exploration places at most one probation cell per job and never in the anchor party; multi-piece jobs may not
  explore at all (the planner prefers one operator per party).

## Security and privacy

Unchanged. The operator-per-party rule applies to every party alike; anchor/seed only orders workers the security
rules already allow. Verification (per-party Freivalds, receipts, exposure ledger) is untouched. Region labels and
latency are placement inputs only. Concentrating a quorum in one region is avoided structurally: only the anchor is
chosen for proximity; seeds are chosen for throughput and are typically elsewhere.
