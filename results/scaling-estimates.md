# Speed and scaling estimates: SmolLM2-135M → GLM-5.3 (with a GPU column)

Date: 2026-11-25. These are **estimates**, produced by `scripts/estimate-speed.py`; rerun it with your own link and
hardware numbers. The anchors are measured:
- **CPU kernel:** 9.3 G weight·tokens/s on 2 laptop threads, flat over pass widths 1–16.
- **GPU kernel model:** "f32 FMA peak ÷ 16 × 25%". It reproduces the measured Intel HD 630 (3.4 vs 3.0–3.8 G/s).
- **Rounds per pass:** 2L+1 fused, 2L with attention on the API.
- **Calibration:** with three workers and the API sharing 4 laptop cores, the model gives about 9.9 tok/s for the
  measured e2e run. The measured value was 9.6 tok/s (`results/precompute.md` v2).

## How to read it

Rows are models; columns are network and hardware setups. The numbers are decode tok/s with speculative width 8
and 4 accepted tokens per pass (a good paired draft or MTP; a self-draft does better).

| Setup | Workers | Hardware | API |
|---|---|---|---|
| A (today) | All three far (200 ms RTT) | CPU | – |
| B | One party near the API (1 ms), the two seed parties far | CPU everywhere | Server CPU |
| C | As B | Near party on GPUs (RTX 4090 class, exact f32 kernel) | GPU |
| D | As B | Every party on GPUs | GPU |

`machines/party`: CPU = 48 GB usable RAM per machine, GPU = 24 GB per GPU. MoE models use q4 weights; dense
models use 16-bit weights.

| model | rounds/pass | weights/token/party | machines/party CPU / GPU | A: all far, CPU | B: 1 near CPU party + far CPU seeds | C: near GPU party, far CPU seeds | D: all parties GPU | GPU speed-up (D/B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | 61 | 0.23 B | 1 / 1 | 0.33 | 24.32 | 32.94 | 32.94 | 1.4x |
| Qwen2.5-0.5B | 49 | 0.83 B | 1 / 1 | 0.40 | 15.04 | 24.01 | 36.45 | 2.4x |
| Qwen2.5-1.5B | 57 | 2.62 B | 1 / 1 | 0.33 | 6.29 | 7.64 | 27.65 | 4.4x |
| Qwen2.5-7B | 56 | 5.70 B | 1 / 1 | 0.32 | 3.06 | 3.51 | 21.90 | 7.2x |
| Qwen2.5-32B | 128 | 27.18 B | 2 / 3 | 0.14 | 1.25 | 1.47 | 11.61 | 9.3x |
| Qwen2.5-72B | 160 | 58.13 B | 4 / 7 | 0.11 | 1.00 | 1.38 | 10.02 | 10.0x |
| GLM-4.5-Air (106B MoE) sparse (routing visible) | 92 | 7.14 B | 2 / 3 | 0.20 | 0.21 | 0.21 | 0.22 | 1.1x |
| GLM-4.5-Air (106B MoE) private experts | 92 | 100.57 B | 2 / 3 | 0.14 | 0.38 | 0.40 | 6.76 | 17.8x |
| GLM-5.3 (744B MoE) sparse (routing visible) | 156 | 26.16 B | 9 / 18 | 0.12 | 0.13 | 0.13 | 0.13 | 1.0x |
| GLM-5.3 (744B MoE) private experts | 156 | 728.29 B | 9 / 18 | 0.08 | 0.23 | 0.25 | 5.05 | 21.8x |

SmolLM2-135M at your measured link (390 ms far RTT), with the self-draft's measured 9.6 tokens per pass at width 13:

| SmolLM2-135M | 61 | 0.23 B | 1 / 1 | 0.40 | 46.11 | 69.45 | 69.45 | 1.5x |

## What the GPU buys, model by model (column "GPU speed-up D/B")

- **Small models (135M–0.5B): 1.4–2.4×.** Latency-bound: round trips and protocol overhead dominate, not
  arithmetic.
- **1.5B–7B: 4–7×. 32B–72B: 9–10×.** Compute grows with the model, the round count barely does.
- **GPUs must sit on every party (D), not just the near one (C).** The distant seed workers compute the same
  amount and must keep up: with CPU seeds, throughput caps at about the CPU rate (C ≈ B).
- **Larger gains need a new kernel.** Today's GPU kernel is f32-exact at about 25% of peak. An int8 tensor-core
  exact kernel (not built) would be about 20× faster per GPU again. That matters only once rounds are latency-cheap.

## GLM-5.3 (744B MoE, 78 layers, MLA, 256 experts top-8 + 1 shared)

**Memory.**
- q4 weights: ≈ 417 GB per party, ×3 parties.
- That is 9 machines per party with 48 GB usable (27 in total), or 18 GPUs of 24 GB per party (54 in total).
- API: about 50 GB for the attention projections and MLA expansions (36 GB f32 projections + 4 GB FP8 expansions),
  ideally on a GPU.

**Routing modes.**
- **Sparse routing** (workers see which experts each token uses; `LATENT0_SPARSE_MOE=1`): ≈ 26 B weights per token
  per party.
  - Its expert rounds cannot be precomputed, because the experts are only known after the router.
  - So every round still waits for the farthest worker: about 0.13 tok/s at 200 ms, whatever the hardware.
- **Private experts** (the default; every expert is computed, so routing never leaks): ≈ 728 B weights per token per
  party.
  - Precomputable.
  - 0.23 tok/s on CPU fleets (setup B); about **5 tok/s with GPUs on every party** (setup D, 54 × 24 GB GPUs).

**Not yet possible.**
- GLM-5.3 is not registered (a cloud registration run).
- `models.json` marks it unverified.
- The MLA local-attention path on the API is untested at this size.

**What would change these numbers most.**
1. A near worker, or near cells, for every party. Precompute already makes latency the nearest worker's.
2. The int8 tensor-core exact kernel.
3. A "sparse online, dense offline" MoE mode:
   - The near party computes only the routed experts (it sees the routing).
   - The seed parties precompute every expert for their seeds (they learn nothing).
   - Expert rounds then become latency-cheap without leaking routing to the distant workers.

## Runbook for tonight: scaling up with your workers

Prerequisite: the API on latent0-stable has to run this build for hosted requests to get tonight's changes (hosted
drafting, precompute, parallel connects, fused precision fix):
- Use a release tarball from `.github/workflows/release.yml` and `deploy/deploy-on-vm.sh`.
- Set `LATENT0_API_PREWARM=1` for hosted chat.
- Workers do not need updating for precompute. Update them anyway for the relay-backoff fix.

Models registered in production, smallest first. Sizes are per worker if one worker holds a whole party:

| Model | Kernel per party | Rounds/pass | What to look at |
|---|---|---|---|
| SmolLM2-135M (fused) | 0.46 GB | 61 | baseline; `precomputed N of M` in `--stats --report` |
| Qwen2.5-7B (unfused / q4) | 14.1 GB / ≈4 GB | 114 (56 with API attention) | first dense size where compute shows |
| Qwen3-30B-A3B (MoE, unfused / q4) | ≈60 / ≈17 GB | 4L+2 | MoE private experts (default) vs `LATENT0_SPARSE_MOE=1` |
| Qwen2.5-32B (unfused) | ≈64 GB | 258 | needs 2+ workers per party (pieces) |
| GLM-4.5-Air (q4 MoE) | ≈60 GB | 4L+2 | 2+ workers per party |
| Qwen2.5-72B (unfused) | ≈143 GB | 322 | 3–4 workers per party |

For each size:

```bash
latent0 run "Explain in three sentences why the sky is blue." --model <id> --max-tokens 48 --stats --report run-<model>.json
latent0 run "Explain in three sentences why the sky is blue." --model <id> --max-tokens 48 --stats --report run-<model>-2.json   # warm repeat
latent0 run "…" --model <id> --draft off --stats --report run-<model>-off.json
```

Send me the `.json` reports. The fields that matter:
- `session_setup_s`, `prefill_wall_s` and `per_generated_token_wall_s`;
- `secret_sharing.precomputed_rounds` / `rounds` and `precompute_mispredicts`;
- `receipts_rejected` (should be 0);
- `draft_*` and `acceptance_rate`.

**Expectations with all your workers far from the API (setup A):** roughly 0.1–0.4 tok/s, the same for every size
up to the point compute dominates. If one machine sits near the API, the rows of setup B apply.
