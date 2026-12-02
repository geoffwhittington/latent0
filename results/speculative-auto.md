# `--draft auto`: speculative decoding by default in `latent0 run` / `latent0 chat`

Commit `1d0627d`. Local real stack (`scripts/e2e-full-stack.sh`, `L0E_WORKER_DELAY_MS=50`,
3 contributors with 2 threads each, Shamir t=2/n=3, Freivalds on every outsourced map, signed
receipts). The private client runs `latent0 run --local --stats --report` through the netem proxy.
Measured ≈ 0.25 s per protocol round (the client's own prefill estimate), which is in the range of
the M1 Max relay profile (0.39 s/round). This is a simulated WAN on one host, not a cloud run.

Prompt: "List the days of the week, one per line, then list them again in the same order."
SmolLM2-135M-Instruct, 50 prompt tokens, 48 generated. Raw reports: `results/speculative_auto_runs/`.

| `--draft` | drafter chosen | k (width) | prefill s | decode s/tok | decode tok/s | wall s | rounds | passes | proposed | accepted | acceptance | tokens/pass | output = off | receipts rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off | none | – (1) | 30.19 | 12.69 | 0.08 | 630.5 | 2987 | 47 | 0 | 0 | – | 1.00 | — | 0 |
| auto | self-draft (cached target weights, INT8) | 10 (11) | 30.08 | 1.56 | 0.64 | 107.6 | 425 | 5 | 50 | 43 | 86% | 9.40 | yes, byte-identical | 0 |
| lookup | prompt lookup (zero weights) | 8 (9) | 29.14 | 11.61 | 0.09 | 577.5 | 2438 | 38 | 304 | 9 | 3% | 1.24 | yes, byte-identical | 0 |

Findings (honest):
* When rounds are RTT-bound, a pass of width 11 costs about the same as width 1
  (≈ 15 s vs 12.7 s per pass here). A neural draft that agrees with the target therefore gives
  an **8.1× decode speedup and 5.9× wall-time speedup** with identical output.
* Prompt lookup only helps when the answer copies its context. On this answer it accepted 3%
  (1.09×). It is a free fallback, not a substitute for a neural draft.
* Auto mode never downloads a neural draft. On a client without cached weights for the target
  or its paired draft, auto falls back to lookup. Running once with
  `--draft HuggingFaceTB/SmolLM2-135M-Instruct` (≈270 MB) caches the weights, and later
  `--draft auto` runs self-draft.
* k is chosen per session from the measured round cost. The first session uses its own prefill
  wall time per round, which depends only on prompt length and the network.

## v2: after the independent review and the WAN first-run fixes (commits `6428193`, `6152920`)

Same stack, delay and token budget. The client starts each fresh run with an empty client
network cache (`XDG_CACHE_HOME`). "warm" reuses the cache written by the previous run. Raw
reports: `results/speculative_auto_runs/v2-*.json`.

Prompt 1: the days of the week, 50 prompt tokens. Prompt 2: "Explain in three sentences why the
sky is blue.", 40 prompt tokens. Both generate 48 tokens.

| run | prefill | prefill s | k (width) | decode s/tok | wall s | rounds | passes | accepted / proposed | tokens/pass | output = off |
|---|---|---|---|---|---|---|---|---|---|---|
| p1 off (v1, before the fixes) | plain (115 rounds) | 30.19 | – | 12.69 | 630.5 | 2987 | 47 | – | 1.0 | — |
| p1 off (v2) | fused | 20.73 | – | 12.65 | 617.9 | 2928 | 47 | – | 1.0 | — |
| p1 auto, fresh | fused | 20.74 | 16 (17) | 1.37 | **87.6** | 305 | 4 | 44 / 53 (83%) | 9.6 | ✅ |
| p1 auto, warm | fused | 20.76 | 12 (13) | 1.31 | **84.9** | 305 | 4 | 43 / 48 (90%) | 9.6 | ✅ |
| p1 auto, warm 2 | fused | 21.08 | 12 (13) | 1.31 | 85.5 | 305 | 4 | 43 / 48 (90%) | 9.6 | ✅ |
| p2 off | fused | 19.67 | – | 12.68 | 618.2 | 2928 | 47 | – | 1.0 | — |
| p2 auto | fused | 19.35 | 12 (13) | 1.64 | **98.9** | 366 | 5 | 42 / 60 (70%) | 8.0 | ✅ |

Every run had 0 rejected receipts and Freivalds checks on every outsourced map.

**End to end, against the v1 baseline:**

| prompt | wall (off → auto) | speedup | decode (off → auto) | decode speedup |
|---|---|---|---|---|
| p1 | 630 s → 85 s | **7.4×** | 12.7 → 1.31 s/tok | **9.7×** |
| p2 | 618 s → 99 s | **6.3×** | 12.7 → 1.64 s/tok | **7.7×** |

**What changed from v1:**
* **Prefill.** The first run now picks fused prefill (62 rounds instead of 115), which saves about 10 s per request.
* **Width.** k comes from a cost model using the self-draft's acceptance prior, giving width 13–17.
* **Acceptance counting.** It no longer counts proposals cut off by `--max-tokens` as rejections. In v1 the warm run had learned α = 0.69 and dropped to k = 8 (110 s). It now stays at k = 12 (85 s).

**Cost that remains:** 4–5 passes × 15–16 s, plus 20 s of prefill, which is 62 RTT-bound rounds. The
next lever is fewer rounds per pass, which this change doesn't touch.

**On the M1:** SmolLM2-135M has no published thin client bundle, so `latent0 run` already
downloads its checkpoint into the HF cache to build the client. `--draft auto` then self-drafts
from that copy with no extra download.
