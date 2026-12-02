# Speed ceiling of the secret-sharing tier (hosted API as the trust boundary)

Date: 2026-11-25. Commit 9e58072 (hosted drafting). Local machine only, no cloud.
Raw reports: `results/speed_ceiling_runs/` (hosted, 3 real workers, Shamir t=2/n=3, Freivalds, receipts).

## Measured

| Run | Network | Model | Tokens | Wall | Decode | Passes | Rounds |
|---|---|---|---|---|---|---|---|
| hosted, `--draft auto` | netem ~0.25 s/round | SmolLM2-135M | 48 | 88.1 s | 1.37 s/tok | 4 | 305 |
| hosted, `--draft off` (local client, earlier run) | netem ~0.25 s/round | SmolLM2-135M | 48 | 630 s | 12.7 s/tok | 47 | 2,928+ |
| hosted, `--draft off` | localhost, no delay | SmolLM2-135M | 64 | 6.96 s | 9.4 tok/s | 63 | 3,904 |
| hosted, `--draft auto` (2nd request) | localhost, no delay | SmolLM2-135M | 64 | 5.78 s | 12.1 tok/s | 17 | 1,098 |

All outputs are byte-identical to `--draft off`, with 0 rejected receipts. The hosted client downloaded and
cached nothing.

On localhost the round floor is about **1.6 ms/round**, about 1 ms of it worker compute (3 workers and the API
share one 2-thread-per-worker box). Worker compute grows with pass width: width 4 costs about 3 ms/round. Over
a WAN the round trip dominates instead.

## Model

A pass costs `R × (rtt + c(width))`, where R is the number of rounds per pass:

- `2L+2` with fused weights;
- `4L+2` unfused, which today covers MoE and GLM models.

Speculative decoding gives T tokens per pass: about 8–10 with a good draft, 3–4 with a weak one. The floor of
2 interactive rounds per layer is structural. Attention (softmax) and the MLP gate (SiLU) are the only
non-linear points per layer, and the party that sees plaintext (now the API) must evaluate them between worker
rounds.

## GLM-5.3 (~80 layers, ~40B active, MoE): estimate, not measured

| API↔worker rtt | Rounds/pass | Pass time (latency only) | tok/s at T=8 |
|---|---|---|---|
| 200 ms (home worker, other continent) | 322 (unfused) | 64 s | 0.12 |
| 30 ms (same region) | 322 | 9.7 s | 0.8 |
| 30 ms | 162 (fused MoE, not built) | 4.9 s | 1.6 |
| 1 ms (same datacenter) | 162 | 0.16 s + compute | ≤ 50 before compute |

Compute adds to these figures. A pass streams ~40B active INT16 weights in limb arithmetic, split across many
slices, which costs far more than 0.1 s on CPU workers.

**30 tok/s needs a pass of ≤ 0.27 s at T=8: under 1 ms per round including compute, across ~160–320 rounds.**
That target is not reachable for GLM-5.3 with this protocol over WAN or home workers. Even on one machine, a 135M
model is at 1.6 ms per round. It is plausible for small models, roughly 7B and below, when the API, relay and
workers are in one region or datacenter.

GLM-5.3 also is not registered or verified yet (`models.json`: `verified: false`).

## What would move it, ranked

1. **Put the API and relay next to the workers** (done for the API part). Hosted mode removes the
   user→API leg. Rounds are now API↔relay↔worker, so the API and coordinator should be co-located, and workers
   should be picked by measured latency to that API (the scheduler already ranks by reply latency). Multi-region
   API/verifier instances, each with a nearby quorum, are the largest real-world lever.
2. **Fused MoE**: product matrices for MoE models would halve rounds per pass (4L+2 → 2L+2).
3. **More tokens per pass**: native GLM MTP drafts (`.l0mtp`; auto already prefers them) and tree drafting.
   Bounded at about 10–15 tokens per pass.
4. **Batched worker kernel**: today extra width costs about 65 ms per row per pass on the shared box (135M).
   Reading weights once per round for all rows would make wide speculative passes nearly free once rtt is
   small.
5. **Only path to about 30 tok/s on a 700B-class MoE with untrusted operators**: workers that never see
   plaintext and need no per-layer round trip. That means confidential-computing GPUs (H100/B200 CC with
   attestation) running whole layers. It is a different trust assumption (hardware rather than math), so it is
   a product decision.
   - MPC among workers (dealer-assisted FSS, with the API as dealer) removes the API from the loop. It adds
     worker↔worker rounds and is slower per token.
