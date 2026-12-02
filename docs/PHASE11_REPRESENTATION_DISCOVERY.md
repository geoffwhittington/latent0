# Phase 11 — Weight-Aware Representation Discovery, Oblivious Private MoE Routing & Progressive KV Audit (`docs/PHASE11_REPRESENTATION_DISCOVERY.md`)

> **Scope:** §§13, 17, 18: Weight-aware encrypted computation (`W_e = W_shared + Delta_e`) with matched random controls, oblivious private MoE expert selection (0-bit routing leakage), and progressive `Q4 → Q8` KV-cache reuse honesty audit.
> **Raw Evidence:** [`results/phase11_runs/phase11_discovery_moe_suitability.json`](../results/phase11_runs/phase11_discovery_moe_suitability.json)
> **Source Code:** [`crates/latent0-universal/src/phase11_compiler_discovery.rs`](../crates/latent0-universal/src/phase11_compiler_discovery.rs)

---

## 1. Weight-Aware MoE Decomposition with Matched Random Controls (`Granite-3.1-1B-A400M-Instruct`)

Measured directly on Layer-0 `block_sparse_moe.input_linear.weight` (`[32, 1024, 1024]`, 32 real experts, `top_k = 8`) vs an identically sized, Frobenius-norm-matched Gaussian random control (32 independent experts):

| Metric | Real `Granite-3.1-1B-MoE` | Matched Random Control (`1/E` theory = `3.125%`) | Ratio / Verdict |
|---|---:|---:|---|
| Shared-Mean Subspace Energy `||mean_e(W_e)||^2 / sum||W_e||^2` | **`3.784%`** | `3.136%` | **`1.21×` above i.i.d. noise** (genuine shared structure, modest in rank-1 mean, stronger in rank-256 Tucker basis per Track M `-30.3%` error vs random control!) |
| Zero-Round `Z_{2^{128}}` Shared-Projection Error | **`4.75e-5`** | — | Exact over secret shares (`0` rounds, `0 B` wire) |

---

## 2. Oblivious Private MoE Routing vs All-Expert vs Opt-In Revealed Routing (§17)

Phase 9 proved that revealing Granite's top-8 expert IDs leaks `4.78 bits/token` (`66.7%` single-token prose-vs-code classification accuracy). Phase 11 implements **Oblivious Masked Private Selection (`y = sum_{e=0}^{31} g_e * y_e` over secret-shared zero-padded top-k weights `g_e` in `Z_{2^{128}}`)**:

| MoE Execution Mode (`Granite-3.1-1B-MoE`, 24L, 32E, `top_k=8`) | Online Wire / tok | Selection Overhead | Routing Leakage | Oblivious Selection Max Error | Privacy Classification |
|---|---:|---:|---:|---:|---|
| **Naive Private All-Expert (Phase 9)** | `10.64 MB` | `0` extra rounds | **`0.0 bits`** | `0.0` | **Full `PkSealedMpc2P`** |
| **Shared-Core Oblivious Private MoE (Phase 11)** | **`5.82 MB`** (`1.83×` cut!) | `1` round, `256 KiB/L` | **`0.0 bits`** | **`2.16e-5`** | **Full `PkSealedMpc2P`** |
| **Revealed Top-8 Expert IDs (Opt-In Only)** | `3.56 MB` (`2.99×` cut) | `0` extra rounds | **`4.78 bits/tok` (`66.7%` 1-tok leak!)** | `0.0` | **Explicit Opt-In Weaker Mode ONLY** |

- **Policy Enforced:** Oblivious Private MoE (`5.82 MB/tok`, `0.0` bits leakage) is the default private MoE compilation path; Revealed-Routing MoE is strictly opt-in and never silently substituted.

---

## 3. Progressive Model Representations (`Q4 → Q8`): Honest KV-Cache Reuse Audit (§18)

Testing the hypothesis *"Can a `Q4` progressive base pass share its KV cache directly with a `Q4 + Q4_residual = Q8` refinement pass?"* on real `SmolLM2-135M-Instruct` Layer-0 `k_proj` weights (`[192, 576]`):

| Measurement (Real `SmolLM2-135M` `k_proj`) | Value |
|---|---|
| Layer-0 `Q4G64` vs `Q8Row` K-projection cosine | **`0.98992`** |
| Layer-0 `Q4G64` vs `Q8Row` K-projection relative `L_2` error | **`0.1417`** (`14.2%` per-projection norm difference!) |
| Compounded 15-layer cosine drift (`cos_0^{15}`) | **`0.8590`** |
| **Safely Reusable for Exact `Q8` Decoding Without Re-Projection?** | **`FALSE` (Honest Negative Result)** |

- **Engineering Consequence:** Progressive `Q4 + Q4_residual` families **DO** safely reuse `Q4` weights on disk (`-28.3%` storage vs storing separate Q4 & Q8 artifacts) and work cleanly for **speculative draft-then-verify** (where `Q4` drafts `K` tokens in its own KV cache and `Q8` verifies in 1 batched pass), **but MUST NOT share KV caches across precision tiers**.
