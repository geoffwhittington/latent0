# Distributed performance: WAN round trips (S1)

All numbers come from the real stack, `scripts/e2e-full-stack.sh`: PostgreSQL, Redis, the
coordinator relay, the account/task API with its long-lived verified client, and N CLI
workers. Every response below was **verified**: Shamir t=2 of 3, Freivalds on every
outsourced linear map, signed receipts and checkpoints, zero rejected receipts. Everything
ran on **one 4-core laptop** (i7-7820HQ, 30 GiB RAM, `powersave` governor) with workers
limited to one thread. WAN is **simulated** with `tools/netem-proxy`, a userspace delay
proxy (the box has no root, so no `tc netem`). The client↔worker RTT listed is 4 × the
proxy's one-way delay: both the client's and the worker's sockets cross the proxy. The
proxy has no loss model. Raw JSON: `results/wan_runs/`.

## 1. Baseline: what one token costs over WAN (SmolLM2-135M)

`scripts/wan-sweep.sh`, raw data in `results/wan_runs/baseline/`:

| client↔worker RTT | decode s/token (32 tok) | TTFT, 35-token prompt | 172-token prompt, plain prefill | 172-token prompt, fused prefill |
|---:|---:|---:|---:|---:|
| 0 ms (proxy hop) | 0.325 | 3.2 s | 10.7 s | 15.4 s |
| 5 ms | 0.635 | 3.9 s | 11.2 s | 16.2 s |
| 20 ms | 1.632 | 7.1 s | 14.0 s | 20.8 s |
| 50 ms | 3.906 | 13.0 s | 19.7 s | 20.7 s |
| 100 ms | 6.858 | 20.5 s | 28.1 s | **24.0 s** |

- **Decode is round-trip bound.** A 135M target pass is 2·layers+2 = 62 sequential rounds,
  confirmed from receipts: 6,129 receipts for 32 tokens = 2,043 rounds ÷ 3 workers. Fitted
  per-round cost is ≈ RTT + 5–13 ms. At 100 ms RTT this gives 6.9 s/token, 21× the LAN figure.
- **Anatomy of one round at 20 ms RTT** (proxy trace, `NETEM_TRACE=1`): 20 ms network,
  ≈4.5 ms from worker receive to reply, ≈5.9 ms of client work before the next send, and
  ≈1.5 ms spread across the 3 sequential sends. With 0 ms delay the same phases take ≈1 ms
  and ≈2 ms. *Hypothesis (unconfirmed):* the CPU enters power-saving states during each
  network wait, so compute phases run slower. The governor here is `powersave` with no root
  to change it. A busy-spinner control run was confounded by CPU contention.
- **Prefill protocol choice depends on RTT.** Plain-op prefill does ≈30% less worker
  arithmetic (measured 0.032 s per new prompt token here) but needs 60 extra rounds. It wins
  at ≤20 ms RTT, roughly ties at 50 ms, and loses at 100 ms (28.1 vs 24.0 s). The old
  fixed rule, "plain from 8 tokens", is wrong for WAN.
- **Prefill bandwidth is download-heavy.** For a 39-token plain prefill plus 3 decode
  passes, the client counters (now in the API log) show **31.8 MB up and 133 MB down**.
  - Up is one full 61-bit share to one party plus seeds for the other two, confirmed per
    socket with the proxy trace: 31.6 MB to one worker and 0.18 MB to each of the others.
  - Down is the compact replies of all t+1 = 3 parties at ≈52 bits per output element,
    ≈44 MB from each worker.
  - On a 100 Mbit/s downlink those replies alone take ≈11 s. Not yet optimised; see "Next".

## 2. Changes

### 2.1 Client-side speculative decoding (`ckks/src/spec.rs`, product path)
The trusted client runs a small plaintext draft model with the same tokenizer (KV-cached
FP32, `forward_cached`). It proposes k tokens, and the workers verify `[next, d1..dk]` in
**one fixed-width pass**, so each accepted token saves a full pass of 62 round trips. The
security argument is in `results/security-invariants.md`. The output is always the verified
target's greedy choice. Enable it with `LATENT0_DRAFT_MODEL=…` (`LATENT0_DRAFT_K`, default 3) on the API
(passed through to `serve-client`).

Method note (independent review): the s/token columns are `(elapsed − first_delta)/31`
from the SDK benchmark. That slightly favours speculation, because the first streamed text
arrives after pass 1, which already carries up to k+1 tokens. The client's own decode
timers (API log) are the stricter measure and are given where they differ. Every row is a
**single run** on a shared laptop. The non-monotonic speed-ups (20/50/100 ms) show that
run-to-run noise is larger than the margins, so repeated runs with medians are required
before a gate claim.

SmolLM2-360M target, SmolLM2-135M draft, k=4, 32-token decode, from
`scripts/spec-sweep.sh` (`results/wan_runs/spec360m/`):

| RTT | no draft, s/token | draft, s/token | speed-up | decode rounds (receipts ÷ 3) |
|---:|---:|---:|---:|---:|
| 0 ms | 0.536 | 0.486 | 1.10× | 2,046 → 660 (3.1× fewer; 129 plain-prefill rounds excluded; 66 rounds per pass for 32 layers) |
| 20 ms | 2.706 | 1.019 | **2.66×** | |
| 50 ms | 4.090 | 2.170 | **1.88×** | 2,046 → 660 |
| 100 ms | 7.976 | 3.247 | **2.46×** | 2,046 → 660 |

The draft accepted ≈2.2 of 4 proposals per pass, so a pass produced ≈3.2 tokens.

**k=3 (pass width 4) is faster.** The exact kernel processes rows in blocks of 4. Measured
with `kernel_bench` on 135M, one thread: a 1-row pass costs 97.9 ms, a 4-row pass 213.9 ms,
and a 5-row pass ≈ 4 + 1 rows ≈ 312 ms. Re-run at **50 ms RTT with k=3: 1.932 s/token,
2.12× over no draft** by the SDK formula. By the client's own decode timers it is
131.63 s → 66.39 s = **1.98×**, so the S1 gate (≥2× at 50 ms) is **not met** by this
evidence. Acceptance was 22/30 proposals (3.2 tokens per pass,
`results/wan_runs/spec360m-k3/`). k=3 is now the default.

**Repeated runs (gate evidence), 50 ms RTT, k=3, client decode timer (API log),
`results/wan_runs/spec360m-rep{1,2,3}/`:**

| repeat | no draft | draft k=3 | speed-up |
|---|---:|---:|---:|
| 1 | 153.61 s | 70.95 s | 2.17× |
| 2 | 155.27 s | 69.71 s | 2.23× |
| 3 | 155.17 s | 69.88 s | 2.22× |
| **median** | **155.17 s** | **69.88 s** | **2.22×** |

Each draft run had 10 passes with 22/30 proposals accepted and ≈1.3 s of client draft time.
The **full 32-token answer is identical in all six runs**: same `output_sha256`
(`dae995122f37d277…`), 182 characters, all verified. These runs used the post-review binaries
(stop-token fix, constant draft work). The earlier single run (1.98×) used the pre-review
binary, with no-draft decode at 131.6 s. The baseline itself varies by ≈15% between sessions
on this shared host, so compare within a repeat.

**Output identity:** the first 160 characters (`output_preview`) are identical across every
run listed. The benchmark now also records `output_sha256` and `output_chars` of the full
answer, for runs from here on. By design, a k+1-row batch, or the client-side LM head
(f32 vs the workers' 16-bit rows), can flip the argmax in near-ties. The output is always the
verified target's greedy choice *for that pass*, not bit-identical to 1-row decoding in
every case.

**Why the 50 ms speed-up stays below 3×:** a 5-row verification pass is not free for the
workers. At 0 ms RTT one pass costs 1.55 s against 0.54 s for a 1-row pass (2.9×). The exact
f64-limb kernel is compute-bound on one thread (2 FMAs per weight per row), so verification
rows cost almost linearly. Worker threads or GPU (S3) shrink this directly. The client-side
LM head was **not** active in any of these runs (66 rounds per pass everywhere: no round
cost had been measured yet when the head was chosen), so it has no real-stack evidence yet.
For the same reason the adaptive prefill rule was not exercised: each run's first measured
request used the default threshold.

At LAN latency the gain is small: a k+1-row pass costs more worker compute, and the draft
runs on the client's single thread. The gain grows with RTT, which is the regime it targets.

### 2.2 RTT-adaptive prefill (`serve-client`)
The client tracks the measured cost of one round per worker set (an EWMA over its own
sessions) and runs plain prefill only when
`new_tokens × 0.03 s > 2·layers × round_cost`. At 100 ms RTT a 172-token prompt
therefore runs fused prefill, saving the measured 4 s over plain. `LATENT0_PREFILL_PLAIN_MIN`
still forces the old fixed rule. Unit tests: `prefill_protocol_follows_the_measured_round_cost`.

### 2.3 Client-side LM head (`Session::local_lm_head`)
For tied-embedding models (SmolLM2; Qwen2.5 ≤3B) the client already holds the LM head, so
it can compute logits itself. This removes one of the 62 rounds per pass (−1.6% of rounds)
and the largest single worker op of small models. It is enabled automatically when the
measured round cost exceeds the client's measured matmul time for the pass width. Test:
identical output, exactly one round fewer per pass.

## 3. Where the remaining time goes, and what is structural

- Rounds per pass are structural for the client-aided protocol. Every attention softmax
  and every SiLU is a client step, so a layer cannot take fewer than 2 rounds without
  computing the non-linearities on the workers in MPC (R4). R4 trades client RTTs for
  worker↔worker RTTs. It only pays off when the workers of a quorum are close to each other
  but far from the client.
- The levers that remain inside the current protocol:
  - **Tokens per pass:** speculative decoding, measured above.
  - **RTT:** schedule quorums near the client. The API now ranks workers by load and
    warmth, not yet by RTT.
  - **Aggregate throughput:** run many independent sessions concurrently on the same
    workers (S2). Each session is latency-bound, so workers idle more than 90% of the time
    at 50 ms RTT.

## 4. Negative and pending results
- Prompt-lookup (model-free) speculation: 1.19 tokens per pass on chat. Not worth it
  (earlier session).
- Speculation at LAN latency: ≈1.1×. It only helps where RTT dominates.
- A busy-spin control to test the power-state hypothesis: inconclusive (confounded).

## 5. Next
- Make k+1-row passes cheap: worker threads, and a batched kernel path for n=2..8 (S3).
  Tune k per RTT, since a smaller k is better when passes are compute-bound.
- Reduce prefill **download**. Fused prefill returns fewer output rows than plain. Other
  options: lower compact reply bits for wide MLP outputs, and the smaller field (R3.1).
- Add RTT to quorum selection (`worker_model_cache` + measured round cost per worker).

## Qwen2.5-7B over simulated WAN (50 ms RTT), with and without a draft (2026-11-20)

Setup: real stack, unfused protocol (4·28+2 = 114 rounds per pass), 3 workers × 2 threads,
userspace delay proxy (12.5 ms one-way, so RTT = 50 ms), Shamir t=2 of 3 with Freivalds checks.
Raw data: `results/model_runs/qwen7b-wan50-{base,draft}.*`.

| run | 34-token prefill | 32-token decode | s/token | passes | receipts / rejected | output SHA-256 |
|---|---:|---:|---:|---:|---|---|
| LAN, no draft (`qwen7b-lan-v2`) | 66.6 s | 85.72 s | 2.68 | 31 | 10848 / 0 | `ab8f51…` |
| 50 ms, no draft | 76.9 s | 276.32 s | **8.63** | 31 | 10848 / 0 | `ab8f51…` |
| 50 ms, Qwen2.5-0.5B draft, k=3 | 72.4 s | 216.51 s | **6.77** | 13 | 4747 / 0 | `ab8f51…` (identical) |

- **The network adds about 6 s per token** at 50 ms (8.63 − 2.68): 114 rounds × (RTT + ~3 ms).
- **The draft cuts passes 2.4×** (31 → 13; 18 of 39 proposals accepted, 46%) **but decode only
  1.28×.** On this 4-core box the 7B target is compute-bound: a 4-wide verification pass costs
  several times a 1-wide pass, and the draft's own forward passes added 5.5 s. The decode-time
  gain grows with RTT and with worker compute headroom: at 100 ms, or on real machines with
  their own cores, the network share dominates. A smaller k (2) suits compute-bound targets.
- **Single runs.** This box varies ±25% between runs. These are not medians.
- **Freivalds setup regression, found and fixed.** In both runs the second session waited
  436–473 s for a Freivalds set: after warm-up only one spare set was ready, and one streamed
  set costs a full 14 GB re-stream on one thread.
  - Fix (`ss.rs` `freivalds_sets`): several sets are computed in one stream. Warm-up makes
    both spares in one pass, and a refill tops the pool up in one pass.
  - Test: `streamed_verifier_kernel_still_catches_cheaters` now runs the long-lived client
    path with a non-resident kernel. It asserts the streamed path ran and that tampered and
    wrong-weight outputs are still caught.

### Qwen2.5-1.5B at 50 ms RTT, with and without a draft

Same setup as above, but fused protocol (62 rounds per pass) and 3 workers × 1 thread.
Raw data: `results/model_runs/qwen15-wan50-{base,draft}.*`.

| run | 32-token decode | s/token | passes | proposals accepted | receipts / rejected | output SHA-256 |
|---|---:|---:|---:|---|---|---|
| LAN, no draft (`qwen15-lan`) | 42.68 s | 1.33 | 31 | – | 5733 / 0 | `f18e1bcc…` |
| 50 ms, no draft | 215.93 s | 6.75 | 31 | – | 5733 / 0 | `f18e1bcc…` |
| 50 ms, Qwen2.5-0.5B draft, k=3 | 93.74 s | **2.93** | 11 | 21 of 33 (64%) | 2253 / 0 | `f18e1bcc…` (identical) |

- **Decode is 2.30× faster** on the client timer, with identical output.
- At 1.5B the protocol is network-bound (6.75 against 1.33 s/token on LAN), so cutting passes
  2.8× translates almost directly into wall time. On 7B, compute dominated and the gain was
  1.28×.
- The second session's setup was 0.7 s. This confirms the multi-set Freivalds fix; before it,
  the 7B runs waited 436–473 s here.

