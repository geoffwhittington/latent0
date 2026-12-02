# Precomputed seed-party replies: one worker on the critical path

Date: 2026-11-25. Local only, no cloud.

**Idea.** With Shamir t=2/n=3, the hosted default, two parties receive only ChaCha seeds. Their replies `W·PRF(seed)`
therefore do not depend on the prompt.
- The client learns the fixed round sequence of a decode pass.
- It sends both seed workers their ordinary, fully receipted requests up to 4 rounds early.
- At round time only the full-share worker gets a request, so a round waits for one reply.

**What stays the same.**
- Each worker still holds one share slot, and any two of them learn nothing.
- Every reply still gets its own per-party Freivalds check and a signed receipt.
- The worker protocol is unchanged, so existing workers (your M1) work as they are.

**Behaviour.**
- On by default where it applies: t=2, n=3, unsliced dense rounds. `LATENT0_SS_PRECOMPUTE=0` turns it off and
  `LATENT0_SS_PRECOMPUTE_DEPTH` (default 4) sets how many rounds ahead.
- A mispredicted round drops the queue and runs normally.
- Any failure, replacement or retry turns it off for the session.

**Code.** `crates/latent0-engine/src/ss.rs`: `Prefetch`, `pre_take`, `pre_top_up`, `pre_send`, and the
`recv_round` stash.

**Test.** `tests/verified.rs::precomputed_seed_replies_are_exact_and_leave_one_worker_on_the_critical_path`, a
verified 2-of-3 session with the two seed workers at 300 ms reply lag:
- Logits are identical over prefill plus 4 decode passes.
- Decode takes 30.3 s instead of 75.8 s; 186 of 310 rounds were precomputed, with 0 mispredictions.
- A seed worker that starts cheating mid-session (`tamper-from-120`) is caught by its own Freivalds check and
  replaced, and the output is unchanged.

## End to end (hosted stack, real relay + 3 contribute workers)

Setup: SmolLM2-135M, 32 tokens. Two workers' replies are delayed by 150 ms at the client
(`LATENT0_SS_TEST_LAG_MS`, a test hook that models distant workers); the third worker is near. Raw reports are
in `results/precompute_runs/`.

| Precompute | Draft | Wall | Decode | Precomputed rounds |
|---|---|---|---|---|
| off | off | 310.5 s | 9.49 s/tok | 0 / 1952 |
| **on** | off | **83.1 s** | **2.15 s/tok** | 1829 / 1952 |
| off | auto | 99.7 s | 2.90 s/tok | 0 / 610 |
| **on** | auto | **31.7 s** | 0.71 s/tok | 243 / 366 |

- The off/off and on/off pair forced the same prefill protocol (`fx-*`, `LATENT0_PREFILL_PLAIN_MIN=0`), and its
  outputs are **byte-identical**. 0 receipts were rejected in any run.
- In the first pair (`pre-*`), the run without precompute measured a slower round and so chose plain prefill. Its
  answer then diverged from the fused-prefill answer ~28 tokens in, because plain prefill is less accurate. That
  inaccuracy was already present before this session: `tests/verified.rs::plain_prefill_in_fused_verified_session`
  fails at the commit before it with max |dlogit| 0.68.
- Fused rounds choose fixed-point scales per batch, so width-1 and wide speculative passes can round a near-tie
  differently. Greedy output is the target's up to that fixed-point rounding.

## v2 (2026-11-25, later): nearest worker, shared round map, adaptive depth

Changes:
- The full-share slot goes to the lowest-latency party.
- The round sequence is learned per model and shared across requests, so prefill and decode pass 1 are
  precomputed too.
- Prefetch depth adapts to the far/near latency ratio, up to 64 rounds and about 256 MB of pending replies.

Same setup as above, except the near worker is party 1 (parties 0 and 2 have 150 ms reply lag). Requests 1 and 2
are the same prompt in the same API process. Raw reports: `results/precompute_runs/v2-*`, `v4-*`.

| Precompute | Draft | Request | Wall | TTFT (prefill) | Decode |
|---|---|---|---|---|---|
| off | off | 1 | 310.0 s | 15.4 s | 9.49 s/tok |
| off | auto | 2 | 77.1 s | 9.5 s | 2.18 s/tok |
| **on** | off | 1 | **21.2 s** | 15.8 s | **0.16 s/tok (6.1 tok/s)** |
| **on** | off | 2 | **5.3 s** | 0.41 s | 0.15 s/tok (6.8 tok/s) |
| **on** | auto | 3 | **4.0 s** | 0.48 s | **0.10 s/tok (9.6 tok/s)**, 8.2 tok/s end to end |

All outputs are byte-identical to precompute off, and 0 receipts were rejected. Verified test, near worker =
party 1, seed workers at 300 ms: decode 75.8 s → **1.6 s**.

**What it means.** Per-round latency is now the nearest worker's. The distant workers only need enough
throughput to keep up, which is ordinary compute pipelined up to 64 rounds ahead. Privacy is unchanged: any two
workers learn nothing, so the near worker alone, or together with one distant worker, learns nothing about the
prompt.
