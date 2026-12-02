# Worker measurement, reputation and piece-aware scheduling

Code: `services/api/src/scheduler.rs` (placement), `services/api/src/reputation.rs`
(profiles, scores, tiers), `ckks/src/ss.rs` (`WorkerPerf`, the client-side measurements).
Storage: `worker_perf` and `worker_perf_events` (migration 0011).

## Principles

1. **Security filters come first and are absolute.** A worker is only considered if it is the
   task owner's, online, has a free session slot, and is not quarantined. Within a job an
   operator (trust domain) is confined to **one party**: it may supply several pieces of that
   party, which all hold the same share, never two parties. The client's exposure ledger checks
   the same rule again, independently. No score, tier or override can admit a worker these
   rules refuse.
2. **Measured beats advertised.** Performance comes from the trusted client's observations of
   real verified jobs. Advertised hardware (`mem:`, `threads:`, `accel:gpu`) is used only to fit
   pieces and to report capacity, always labelled as advertised.
3. **Separate dimensions.** Performance, reliability, availability and verification history are
   stored separately and shown separately. Only the scheduling order combines them; the
   security decision never does.

## What is measured (per worker, per job)

| measurement | source | trust |
|---|---|---|
| reply latency per round (send to accepted reply, includes network) | client timer (`WorkerPerf.reply_s`) | observed by the trusted client |
| replies, lease misses | client | observed |
| compute time | the worker's own reply field | self-reported, informative only |
| piece load / readiness time | signed readiness record (`job_s`) | worker-reported, signed |
| outcome: completed / exited / unresponsive / failed verification | client report (`replacements`, `cheaters`) | observed; verification failures are cryptographic |
| availability (online seconds / observed seconds) | heartbeats, accrued per minute by the network sampler | observed by the API |
| cache readiness (model, piece) | `worker_model_cache` from signed readiness records | signed |

Failure classes are kept apart (`reputation::classify_replacement`):
- exits and disconnects can be operator shutdowns;
- lease misses can be overload or the network;
- verification failures are durable.

Exposure-policy refusals and coordinator failures are not attributed to workers. A task that
fails without a report penalises nobody.

## Scores (`reputation::score`, weights configurable via `LATENT0_REPUTATION`)

- **Reliability:** Laplace-smoothed *decayed* success, `(ok + 1) / (ok + bad + 2)`. Counts
  decay by 0.9 per job, so transient faults fade and recent behaviour dominates.
- **Performance:** `min(fleet_median / own_latency, 2) / 2`, shrunk toward 0.5 by the
  confidence `samples / (samples + 3)`. One unusually fast job cannot dominate; a test shows a
  consistently 2× worker outranks a once-10× worker.
- **Availability:** online / observed seconds (0.5 when unknown).
- **Total:** a weighted mean, by default 0.5 performance, 0.35 reliability, 0.15 availability.

## Tiers (scheduling classes, not identity or trust)

| tier | rule (defaults) | scheduling |
|---|---|---|
| quarantined | any confirmed verification failure (durable) | never scheduled; an admin override is logged with reason, actor and expiry |
| probation | fewer than 3 measured jobs | ranked last, except on exploration claims |
| preferred | total ≥ 0.8 and reliability ≥ 0.9 | first |
| reserve | total < 0.5 or reliability < 0.7 | after standard |
| standard | otherwise | normal |

**Exploration:** a deterministic 10% of claims (`explore_percent`, by task id) rank probation
workers like standard ones, so new contributors build a record. This is bounded, and it never
relaxes a security filter.

## Placement (`scheduler::plan`)

1. **Candidates:** every security-eligible worker (owner, online, free slot, not quarantined).
2. **Piece count:** the smallest `S` (1..`LATENT0_API_MAX_PIECES`) for which balanced
   contiguous pieces fit the workers' advertised memory. `LATENT0_API_PIECES` forces `S`.
   Pieces come from a min–max partition of per-layer kernel bytes, read from the registry
   manifest for planning only.
3. **Grid:** party by party, add the operator that fills the most open pieces with its best
   workers, until the party is complete; that operator is then unavailable to other parties.
   - Within a cell the ranking is: exact piece cached, then tier, then measured latency (10 ms
     buckets), then load.
   - An operator's contribution is judged by its **slowest** cell, because a party is as slow
     as its slowest piece (test: a balanced pair beats a fast+slow pair).
4. **Locking:** each chosen worker is locked and its capacity re-read; if any fails the task is
   retried on the next pass.
5. **Spares:** unreserved workers of operators outside the job, able to hold the largest piece,
   warm first. Spares requested at failure time are piece-aware: they must fit that piece's
   memory, and holders of exactly that piece are preferred.

## Anti-gaming

| attack | mitigation |
|---|---|
| fake hardware adverts | used only to fit pieces; scores come from client-observed jobs |
| benchmark inflation | there is no self-run benchmark in the score; latency is timed by the client |
| identity reset or repeated accounts | a new worker restarts in probation; reputation is **not** Sybil resistance — operator independence still needs account-level identity (open decision, see `results/security-invariants.md`) |
| deliberate failures against competitors | a worker can only affect jobs it is part of; the client attributes outcomes per worker |
| inflated uptime | availability is from API-observed heartbeats |
| manipulated latency (e.g. sandbagging, then speeding up) | EWMA plus confidence; a worker gains nothing from latency inside the security filters |
| colluding operators submitting false evidence | evidence comes only from the client's report, never from workers |

## Not yet done

- Lightweight onboarding benchmark (new workers currently rely on probation exploration).
- GPU/CPU-specific performance per operation type.
- RTT-aware placement for internet workers.
- Group completion-time prediction across pieces using per-piece latency.
- Operator UI for these profiles (the API endpoint exists).
