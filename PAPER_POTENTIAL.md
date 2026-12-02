# PAPER_POTENTIAL.md

Ideas from the Latent0 work that may be publishable. Each is labelled:

- **Demonstrated** – measured in this repo; evidence linked.
- **Partly demonstrated** – some part measured, the claim as a whole not yet.
- **Hypothesis** – reasoned or estimated, not measured.

Related-work checks are informal: they come from memory, with no literature search done
tonight. Do one before writing anything up.

---

## 1. Earn-to-infer with verified compute as currency (Demonstrated on one host)

**Idea:** a private-inference network where the client runs on the user's own device. The user
pays for a prompt either with credits, or by contributing compute until verified work has earned
enough, all from one flag (`latent0 run --contribute`).

**What might be novel:** credits are minted from nothing for no one. A worker earns only a
share of a paying requester's charge, in proportion to replies that the requester's client
verified cryptographically (Freivalds checks plus signed receipts).

- A lying client can redistribute only its own reserved credits; it cannot inflate its balance.
- Idle or Sybil contributors earn nothing without verified useful work.

**Evidence:** `scripts/e2e-credits.sh`, `results/overnight_runs/credits-e2e.json`,
`docs/CREDITS_AND_SDK.md`.

**Open:** settlement still trusts client-reported reply counts. Signed final receipts would make
the payout auditable. A formal incentive analysis (collusion, Sybil, cartels) is missing.

## 2. Per-account trust domains against share collusion in an open pool (Hypothesis, partly implemented)

**Idea:** in an open contributor pool, the scheduler treats each account as one trust domain and
never gives one account two share slots of a job. Self-declared operator labels are ignored.

**Status:** the scheduler rule is implemented (`credits.rs`). The protection is honestly weak:
accounts are cheap, so Sybil attacks remain.

**Research question:** which combination of stake, reputation probation, network diversity
(ASN, geography) and verifiable identity keeps the probability that t+1 slots fall to one
adversary below ε at a given pool composition? This could be a short theory paper with a
simulator (`services/api/src/sched_sim.rs` is a start).

## 3. Confidence-gated "lossy speculative" (cascade) decoding — measured NEGATIVE on this pair

**Idea:** in secret-shared inference a target pass costs ≈ rounds × RTT almost regardless of how
many positions it carries. A local plaintext draft proposes k tokens; the target verifies them in
one fixed-width pass. Cascade mode also keeps draft tokens the target disagrees with when the
draft margin (p1 − p2) ≥ m. The fixed pass width means acceptance never shows in what workers see.

**Measured** (plaintext simulation of the exact acceptance rule; target SmolLM2-360M, draft 135M,
k = 3, 24 prompts × 48 tokens, code / reasoning / general; `results/cascade_runs/smollm2-360m-k3.json`):

| margin m | outputs identical to target | positional agreement | tokens per target pass |
|---|---|---|---|
| exact (no cascade) | 100% | 100% | 3.00 |
| 0.9 | 95.8% | 96.2% | 3.01 |
| 0.7 | 75.0% | 84.4% | 3.10 |
| 0.5 | 50.0% | 69.5% | 3.19 |
| 0.3 | 25.0% | 49.2% | 3.29 |

**Conclusion:** exact speculative decoding already reaches 3.0 of the maximum 4 tokens per pass
with a same-family draft. Cascading buys at most about 10% fewer passes, and in exchange most
outputs change. That is not worth it here. The user's premise that small-model confidence does
not reliably predict large-model agreement holds: even at m = 0.7, a quarter of outputs diverge.

**When it might still matter (hypothesis):** a much weaker draft relative to the target (1.5B
draft for a 70B target), where exact acceptance is low and the fixed width is wasted. Test that
with a 7B target and a 0.5B draft before claiming anything. The code stays opt-in
(`LATENT0_CASCADE_MARGIN`) for that experiment.

## 4. Zero-share padding for router-private MoE inference (Hypothesis)

From `docs/MOE_SHARDING.md`. Unselected experts' inputs are Shamir shares of zero, which look
like any other share. Every holder's expert outputs sum into one vector. Routing is then fully
hidden using only Freivalds-checkable linear maps.

**Estimated cost:** about 10× compute and 9.5× download for Qwen3-30B-A3B, compared with
selected-only routing. A tunable middle ground is fixed fan-out with dummy experts.

## 5. Re-permuted cross-user batching (Hypothesis)

From `docs/MOE_SHARDING.md`. A trusted batching gateway shuffles token rows across users in
every round. Routing or timing leakage then cannot be tied to one user or linked across layers.
It costs no extra compute. It applies only where a trusted gateway exists (the hosted tier or a
TEE).

## 6. Per-slice Freivalds for pinpointing cheaters in MB-scale sharded weights (Hypothesis)

From `docs/MB_SLICING.md`. A party's linear map is split by output rows across several workers.
Splitting the client's secret check vector by slice verifies the assembled output and identifies
the cheating slice, with no extra rounds and without breaking the one-share-slot rule.

## 7. Entropy bound for wire and storage compression of secret-shared inference (Demonstrated)

**Claim:** shares are uniform field elements, so they are incompressible. W16 weight shards sit
at their entropy bound: byte-split zstd reaches 1.10–1.36×, close to the measured order-0
entropy bound of 1.15–1.38×.

**Consequence:** large download savings need fewer bits per weight (W8/W4), not better
compression. Fixed-length encodings are needed so that sparsity does not leak.

**Evidence:** `results/mb_slicing_runs/`, `docs/MB_SLICING.md`.

## 8. Client-as-dealer FSS for whole-block worker MPC (Hypothesis)

The trusted client already fits the dealer role for function secret sharing, so client round
trips per pass could drop to about one. The likely 10–100× growth in key-material upload makes
this a bandwidth-versus-RTT trade-off worth characterising (R4).

## 9. One-binary private inference with an in-process contributor (Engineering, Demonstrated)

The private client and the contributor's party host share one executable, with no
process-isolation dependency. The security properties come from the protocol: shares, Noise,
Freivalds and receipts. This is not new research, but it is a useful systems note: process
isolation added no privacy for the contributor role.

**Evidence:** `crates/latent0-engine/src/node.rs`; `tests/remote_workers.rs` 4/4 in-process.
