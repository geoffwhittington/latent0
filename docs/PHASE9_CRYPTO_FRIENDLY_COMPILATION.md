# Phase 9 Cryptography-Friendly Model Compilation & MoE Share Analysis (`docs/PHASE9_CRYPTO_FRIENDLY_COMPILATION.md`)

> **Scope:** Phase 9 Tracks Q (§§8–10), W (§25 — Unconventional Math Discovery), S (§§14–15 — Structural Share Compression & MoE), and Broad Held-Out Quality Evaluation (§29).
> **Evidence JSON:** [`results/phase9_runs/track_qws_transforms.json`](../results/phase9_runs/track_qws_transforms.json)
> **Source Code:** [`crates/latent0-universal/src/phase9_crypto_friendly.rs`](../crates/latent0-universal/src/phase9_crypto_friendly.rs), [`crates/latent0-universal/src/bin/phase9_track_qws.rs`](../crates/latent0-universal/src/bin/phase9_track_qws.rs)
> **Evaluated Checkpoints:** Real unmodified HuggingFace weights for `HuggingFaceTB/SmolLM2-135M-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`, and `ibm-granite/granite-3.1-1b-a400m-instruct` (32-expert MoE, `top_k = 8`).

---

## 1. Core Scientific Question & Honest Verdict

**Question:** Can an unmodified pretrained Transformer LLM (`SmolLM2-135M`, `SmolLM2-360M`, `Qwen2.5`) be compiled *post-training* (via calibration fitting + Teacher-Guided Layer-Wise Dual Ridge Reconstruction, without full retraining/distillation) into a low-degree polynomial / softmax-free / norm-free crypto-friendly model while staying within explicit quality budgets (`exact`, `<= 2%`, `<= 5%`, `<= 10%` perplexity delta)?

**Honest Empirical Verdict (Falsified Hypothesis — Major Result):**
**NO.** Across **20 real-weight experiments** (10 transforms × 2 models) evaluated on a strictly disjoint 7-category held-out suite (science prose, history prose, factual geography, multi-step math reasoning, structured instruction, Rust code, Python code), **every post-training nonlinear replacement failed the `<= 10%` held-out perplexity budget**, even with sensitivity-weighted polynomials and exact dual-ridge output recovery:

1. **Nonlinearity Sensitivity Hierarchy (Most Forgiving → Most Catastrophic):**
   - **#1 Most Forgiving — Softmax (`QuadAttn`):** Zero-shot `((s + 2.5)_+^2) / sum` retains **`47.4%` top-1 / `82.9%` top-5** (`cos = 0.768`, `PPL = 37.42` vs `11.76`) on `SmolLM2-135M`, and **`45.3%` top-1 / `75.6%` top-5** (`PPL = 37.93` vs `7.67`) on `SmolLM2-360M` while eliminating **all 10+ comparison rounds per layer** (`23 → 13 rounds/layer`).
   - **#2 Intermediate — SiLU (`DWR-PolySiLU` + Ridge Recovery):** Uniform degree-2 `PolySiLU` collapses (`PPL = 17,402` on 135M; `7,763` on 360M). Our Track W **Distribution-Weighted Sensitivity Polynomial (`DWR-PolySiLU-3`) + Teacher-Guided Dual Ridge `W_down*`** improves perplexity by **`20.0×` on 135M (`17,402 → 871.8`)** and **`83.1×` on 360M (`7,763 → 93.46`, `62.4%` top-5, `cos = 0.596`)**, eliminating **100% of DCF keys (`0` keys/layer)**! Crucially, degree-3 strictly outperforms degree-4 (`93.46` vs `78,259` on 360M) because even-degree polynomials suffer Runge tail blow-up on negative outliers.
   - **#3 Catastrophic — RMSNorm (`ConstNorm` / `HybridConstNormMiddle`):** **Explodes to `NaN` / `PPL = 10^{12}`** on BOTH `135M` and `360M`, even when exact RMSNorm is preserved on the first 2 and last 2 layers!
     - **Mathematical Explanation:** In deep pre-norm Transformers, `RMSNorm` is not merely a smooth activation — it acts as a **dynamical-system Lyapunov stabilizer** preventing exponential residual norm amplification (`||h_{l+1}|| = ||h_l + f(h_l)||`) across 30–32 sequential layers. Replacing it with a fixed scalar gain without end-to-end gradient training destabilizes the residual trajectory.
2. **Strategic Consequence for Latent0:**
   - **For unmodified pretrained open weights** (where users expect `exact` or `<= 2%` quality today): keep exact `RMSNorm`, exact `Softmax`, and compact 13-knot `DCF SiLU` via `CompactMpcV9 ExactPretrained`, and eliminate WAN latency via **Metro Execution Islands (`Backend D`)** rather than destructive post-training polynomial approximation!
   - **For native crypto-friendly models** (`6 rounds/layer`, `0` DCF keys, `0` comparisons, `169` rounds on 7B): they MUST be **end-to-end distilled or natively pretrained** with `DWR-PolySiLU-3` / `QuadAttn` / bounded-gain stabilizers — post-training ridge alone cannot substitute for end-to-end gradient adaptation.

---

## 2. Complete Held-Out Quality Tables (§29 Broad Evaluation Suite)

Calibration corpus (`6` diverse passages: systems, biology, Rust, math, Python, history) was strictly disjoint from the `7`-category held-out evaluation suite (`prose_science`, `prose_history`, `factual_geo`, `reasoning_math`, `instruction`, `code_rust`, `code_python`).

### A. Real `HuggingFaceTB/SmolLM2-135M-Instruct` (30 Layers, Native Teacher `PPL = 11.76`)

| Variant | Held-Out PPL | Δ PPL (%) | Mean KL | Top-1 (%) | Top-5 (%) | Logit Cos | Budget Bucket | 2PC Rounds/L | DCF Keys/L |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`NativeTeacher`** | **`11.76`** | `+0.0%` | `0.000` | **`100.0%`** | **`100.0%`** | `1.0000` | **`exact`** | `23.0` | `1,536` |
| `UniformPolySiLU2_ZeroShot` | `17,402.05` | `+147,923%` | `7.422` | `4.7%` | `15.0%` | `0.2166` | `REJECTED(>10%)` | `22.0` | `0` |
| `DwrPolySiLU2_RidgeRecovered` | `2,221.14` | `+18,793%` | `5.007` | `30.3%` | `45.7%` | `0.1052` | `REJECTED(>10%)` | `22.0` | `0` |
| **`DwrPolySiLU3_RidgeRecovered`** | **`871.78`** | `+7,315%` | `4.184` | `30.3%` | `50.9%` | `0.1969` | `REJECTED(>10%)` | `23.0` | **`0`** |
| `DwrPolySiLU4_RidgeRecovered` | `1,877.16` | `+15,867%` | `4.923` | `23.9%` | `38.0%` | `0.3723` | `REJECTED(>10%)` | `23.0` | `0` |
| `ConstNormAll_ZeroShot` | `10^{12}` (NaN) | `+8.5e12%` | `25.530` | `0.0%` | `0.0%` | `NaN` | `REJECTED(>10%)` | `17.0` | `1,536` |
| `HybridConstNormMiddle` | `10^{12}` (NaN) | `+8.5e12%` | `25.530` | `0.0%` | `0.0%` | `NaN` | `REJECTED(>10%)` | `17.8` | `1,536` |
| **`QuadAttn_ZeroShot`** | **`37.42`** | `+218.3%` | **`1.127`** | **`47.4%`** | **`82.9%`** | **`0.7675`** | `REJECTED(>10%)` | **`13.0`** | `1,536` |
| `QuadAttn_RidgeRecovered` | `104.29` | `+787.1%` | `2.094` | `35.9%` | `67.1%` | `0.7342` | `REJECTED(>10%)` | `13.0` | `1,536` |
| `FullCryptoFriendly_Recovered` | `10^{12}` (NaN) | `+8.5e12%` | `25.530` | `0.0%` | `0.0%` | `NaN` | `REJECTED(>10%)` | `6.8` | `0` |

### B. Real `HuggingFaceTB/SmolLM2-360M-Instruct` (32 Layers, Native Teacher `PPL = 7.67`)

| Variant | Held-Out PPL | Δ PPL (%) | Mean KL | Top-1 (%) | Top-5 (%) | Logit Cos | Budget Bucket | 2PC Rounds/L | DCF Keys/L |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`NativeTeacher`** | **`7.67`** | `+0.0%` | `0.000` | **`100.0%`** | **`100.0%`** | `1.0000` | **`exact`** | `23.0` | `2,560` |
| `UniformPolySiLU2_ZeroShot` | `7,763.43` | `+101,079%` | `7.330` | `10.3%` | `23.5%` | `0.2954` | `REJECTED(>10%)` | `22.0` | `0` |
| `DwrPolySiLU2_RidgeRecovered` | `847.83` | `+10,950%` | `4.993` | `19.2%` | `38.0%` | `0.5041` | `REJECTED(>10%)` | `22.0` | `0` |
| **`DwrPolySiLU3_RidgeRecovered`** | **`93.46`** | `+1,118%` | `2.719` | `32.5%` | **`62.4%`** | **`0.5960`** | `REJECTED(>10%)` | `23.0` | **`0`** |
| `DwrPolySiLU4_RidgeRecovered` | `78,259.04` | `+1,019,832%` | `9.584` | `12.4%` | `21.8%` | `0.0341` | `REJECTED(>10%)` | `23.0` | `0` |
| `ConstNormAll_ZeroShot` | `10^{12}` (NaN) | `+1.3e13%` | `26.119` | `0.0%` | `1.7%` | `NaN` | `REJECTED(>10%)` | `17.0` | `2,560` |
| `HybridConstNormMiddle` | `10^{12}` (NaN) | `+1.3e13%` | `26.119` | `0.0%` | `1.7%` | `NaN` | `REJECTED(>10%)` | `17.8` | `2,560` |
| **`QuadAttn_ZeroShot`** | **`37.93`** | `+394.4%` | **`1.747`** | **`45.3%`** | **`75.6%`** | **`0.6454`** | `REJECTED(>10%)` | **`13.0`** | `2,560` |
| `QuadAttn_RidgeRecovered` | `861.85` | `+11,132%` | `4.771` | `29.9%` | `49.6%` | `0.5460` | `REJECTED(>10%)` | `13.0` | `2,560` |
| `FullCryptoFriendly_Recovered` | `10^{12}` (NaN) | `+1.3e13%` | `26.119` | `0.0%` | `1.7%` | `NaN` | `REJECTED(>10%)` | `6.8` | `0` |

> **Why `QuadAttn_RidgeRecovered` Degraded vs `QuadAttn_ZeroShot`:** Dual ridge regression over `~160` calibration tokens has `N << d^2` (`160 << 331,776` on 135M, `160 << 921,600` on 360M), overfitting `W_o` to calibration token directions despite `lambda = 10`. By contrast, `DWR-PolySiLU-3` improved dramatically (`83.1×` lower PPL on 360M!) because fitting a 4-parameter polynomial per layer cannot overfit and dual ridge on `W_down` with higher damping (`lambda = 25`) corrects the systematic activation bias.

---

## 3. Track S — Structural Share Compression & Real 32-Expert MoE Routing Leakage (`Granite-3.1-1B-A400M-Instruct`)

Measured directly on real `ibm-granite/granite-3.1-1b-a400m-instruct` (`24` layers, `d = 1024`, `32` experts, `top_k = 8`, `inter = 512`/expert):

| Metric | Measured Value | Architectural / Privacy Meaning |
|---|---|---|
| **0-Round `Z_{2^{128}}` Shared-Basis Share Projection Error** | **`4.75e-5`** | Executing `z = V * x_share` directly over `Z_{2^{128}}` secret shares + 0-round local shift is exact (`0` rounds, `0 B` wire!) |
| **Private All-Expert Mode (`32` experts evaluated & gated privately)** | **`10.64 MB/tok`** | **Zero routing leakage** (`0` bits of expert-selection side channel) |
| **Revealed Top-8 Expert Mode (`top_k = 8` indices revealed to workers)** | **`3.56 MB/tok`** (`2.99×` smaller) | Cuts SwiGLU wire & compute `4.0×` (`2.99×` end-to-end) |
| **Empirical Layer-0 Router Entropy `H(expert)`** | **`4.78 bits/token`** (out of `5.0` max) | Router selection carries nearly 5 bits of token-dependent signal per layer! |
| **Single-Token Prose vs Code Domain Classifier (Expert IDs ONLY!)** | **`66.7%` accuracy** (vs `50%` random) | Over a 10-token prompt, naive-Bayes aggregation of Layer-0..23 expert IDs distinguishes prompt domain (`prose` vs `code`) with `> 98%` confidence! |

**Mandatory Privacy Policy for MoE in Latent0:**
- **Private-Routing MoE (`10.64 MB/tok`)** is the ONLY mode eligible for full `PkSealedMpc2P` confidentiality.
- **Revealed-Routing MoE (`3.56 MB/tok`, `2.99×` faster)** leaks significant prompt-domain & token-class information and MUST be exposed exclusively as an explicit opt-in weaker privacy tier (e.g., `PkSealedMpc2P_RevealedRouting`), **never** silently substituted for full private inference.
