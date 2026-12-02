# S8: elastic packing — many small pieces on many small nodes

**Goal (user directive 2026-11-21).** Run models of any size on whatever nodes are online. Cut the model into small
pieces. Give each node as many pieces as it can hold, with big nodes taking many and small nodes taking one. The
nodes together then run the model piece by piece, slowly if necessary. When there are not enough nodes, the
coordinator asks nodes to unload one section and load another rather than refusing. **The coordinator has to be
smart about this.**

Status (2026-11-21): **CP1–CP8 implemented and demonstrated live on one host**. Evidence: `results/lab/elastic-*`, `results/e2e_2026-11-21/prefetch.json`. Open items are listed at the end. Resume from the PLAN Log entry "S8".

## What already exists (do not rebuild)

| Piece | Where | Notes |
|---|---|---|
| Layer pieces, any contiguous ranges, common to all parties | `services/api/src/scheduler.rs` (`plan_pieces`, `plan_grid`), engine `piece_plan` | min–max balanced; each **worker fills exactly one cell** today |
| Row slices inside a layer | `docs/MB_SLICING.md`, `ss.rs` slices | `/v1/sessions {slices}` |
| LOAD: a running worker drops its piece and loads another | `ss.rs` `LOAD_CMD`, `Session::load_pieces`, `tests/sharding.rs::pieces_can_be_reassigned_mid_session` | bit-identical output after moving pieces |
| Worker RAM budget below the piece: LRU unload / reload of shards from the disk cache | `crates/latent0-worker/src/worker.rs`, `tests/verified.rs::memory_budget_lru_is_exact` | this *is* "unload a section, load the next" at shard granularity, done by the worker itself |
| Several relay slots per worker | `sessions:N` capability, `PartyPool` | each slot = one connection = one cell |
| Exposure rule: one operator → one share slot (party) per job, any number of pieces of it | `latent0-verify` ExposureLedger, scheduler | packing several pieces of ONE party on a node is allowed |
| Spares, fresh spares at failure time, piece-aware recovery | S5/S6 | |

## The model of capacity

Per candidate worker (from capabilities + measurements):
- `slots_free`: free session slots. Each slot can host one cell (one piece of one party).
- `mem` per slot: RAM per slot (`mem:`).
- `disk`: shard cache budget (`disk:`, new). With swapping allowed, a slot can hold a piece up to `disk` with
  `mem` resident; the remainder streams from disk on every token.
- `speed`: measured reply latency (`reply_ms`), plus disk read rate (later).
- `op`: trust domain. Every cell of one operator in a job belongs to the same party.

## Planner (CP2): search over plans, cost-ranked, security-first

Input: candidates, `shares`, per-layer bytes, policy (`allow_swap`, `max_pieces`).

1. **Units.** Candidate piece counts S = 1..max. Ranges are min–max balanced for each S (common to all parties).
2. **Packing per party.** An operator's workers fill open cells of ONE party. A worker may fill **several** cells
   (one per free slot) when each piece fits: `need(piece) ≤ mem` (RAM fit), or with swapping `piece ≤ disk`
   (swap fit, penalised).
3. **Feasibility tiers, in order:**
   - (a) RAM fit, distinct workers;
   - (b) RAM fit with multi-slot packing;
   - (c) swap fit allowed (opt-in per request or account policy; default **on** only when nothing else fits, and
     reported in the grant as `"mode": "swap"`).
4. **Cost.** Estimated seconds per token is about `rounds(S) × rtt + Σ_cells swap_bytes / disk_rate +
   compute(slowest cell)`, with rounds independent of S. Lowest cost wins; ties go to fewer machines.
5. **Diagnostics.** When nothing fits, the 503 says what is missing, e.g. "model needs 28 GB per party; online
   independent operators offer 3 × 9 GB RAM (no swap) — add 1 operator or allow swapping".

Security invariants (unchanged, tested): operator ⇒ one party; the client's exposure ledger re-checks; spares come
from unused operators.

## The client and workers (CP3, CP4, CP5)
- Workers advertise `disk:<cache bytes>` (contributor and `worker run`).
- The client opens one connection per cell, so the same worker can appear in several cells of one party (one
  relay slot each). CP4 verifies this end to end.
- Swap mode is the worker's existing LRU. The client needs no change: the slow shard reloads are inside the
  worker. CP5 measures it.

## The coordinator's smartness over time (CP6)
- **Session time:** cold workers receive LOAD (existing), so assignment changes are just new plans.
- **Ahead of time:** the API pushes `prefetch {model, ranges}` commands (`/v1/workers/{id}/commands`, existing
  channel) to idle workers. They fetch and verify shards into their disk cache for the pieces they are likely to
  be given, so cold starts become warm. Demand comes from recent sessions per model. When nodes are short, the
  coordinator tells idle workers holding cold models to drop them (`evict {model}`) and prefetch the demanded one.
- **During a session (later):** with fewer nodes than pieces, a worker could also be time-multiplexed: LOAD piece
  A, run its layers, LOAD piece B. The worker LRU (swap mode) already gives the same effect with no extra round
  trips, so this stays an optimisation, not a requirement.

## Checkpoints (each: code + tests + commit + PLAN Log line)
- **CP1** this design + PLAN entry.
- **CP2** planner: capacity model, multi-slot packing, swap tier, cost ranking, diagnostics; unit tests (security
  invariants hold for every plan).
- **CP3** `disk:` capability from contributors and `worker run`; the API reads it; grant reports
  `mode`/`pieces_per_worker`.
- **CP4** live: one worker serving several pieces of one party (real stack); output identical to plaintext.
- **CP5** live: swap mode (worker RAM < piece); identical output; seconds/token measured.
- **CP6** prefetch/evict commands from the API; demand tracking; e2e: a cold model becomes warm without a session.
- **CP7** proof: Qwen2.5-7B (then 14B) over 12–20 small, uneven local nodes; lab task `research/tasks/elastic-7b.json`;
  report.
- **CP8** independent review; docs; PLAN status.

## Results (live, one 8-thread laptop, real verified stack)

| run | fleet | model | placement | outcome |
|---|---|---|---|---|
| elastic-pack-135m | 3 nodes × 4 slots of 512 MiB | SmolLM2-135M | 2 pieces; every node holds both pieces of its party | 3/3 identical to plaintext |
| elastic-swap-05b | 3 nodes, 1 GiB RAM, 3 GiB disk | Qwen2.5-0.5B (1.67 GB) | swap: ~1.06 GB resident, the rest from disk every token | 2/2 identical |
| elastic-many-05b | 12 uneven nodes (768 MiB–2.3 GiB), 3 operators | Qwen2.5-0.5B | 4 pieces per party spread over 4 nodes each | 4/4 identical |
| elastic-swap-many-15b | 12 nodes × 1 GiB, 3 operators | Qwen2.5-1.5B (5.6 GB) | 4 pieces per party, each node swapping a 1.31 GB piece | 2/2 identical; 37–88 s per request |
| e2e-prefetch | 3 cold nodes | SmolLM2-360M | coordinator prefetch in ~3 s | the first session fetched nothing |

## Independent review (CP8) and what was fixed
- H1: the planner now limits the sum of a node's pieces to its disk cache (it used to overfill).
- H2: per-cell usage attestations (migration 0022), summed in settlement; a worker with k cells used to be paid for
  one. Also fixed: small pools are paid out in full (largest-remainder rounding).
- H3: the warmer only targets network-pool workers, plus the requesting administrator's own; quarantine is checked
  by key; paused workers skip prefetches; one prefetch at a time per node.
- Unknown-RAM nodes take one cell; swap plans get spares that fit by disk; fewer operators than shares exits
  early.

## Open (not done)
- The worker-side disk cache is shared by a node's slot hosts, and eviction protects only the calling host's
  shards. The planner fix keeps the total within the cache, but a cache-wide pin set would make this robust.
- Replacing a dead or cheating node that held k cells needs k spares. Replace all of its cells at once and scale
  spares with `max_pieces_per_worker`.
- A prefetch writes the worker's `last-job` file and signs a "loaded" receipt for an API-chosen job id: harmless,
  but it needs a receipt-free load path. Warmth is recorded at push time, not at completion: it needs a worker
  acknowledgement. The CDN in the command is the API's local path unless `LATENT0_CDN_URL` is set: remote
  workers need a URL allowlist.
- Swap is on by default (`allow_swap`), per the user's directive "works even if slow". The grant reports
  `placement.mode`, but the CLI does not show it yet.
- `latent0 contribute` (SDK) does not yet receive prefetch commands; `latent0 worker run` does.
- Bigger models (7B and up) and separate machines are untested. The disk on this host is the limit for 7B.
