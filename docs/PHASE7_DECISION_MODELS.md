# Phase 7 — Real Laya System One Decision Models & TypeSafe API Compatibility

## 1. Executive Summary

Phase 7 integrates the real open-weight **Laya System One** calibrated decision model (`convaiinnovations/laya`, Apache-2.0 — **NOT** an LLM-prompted substitute) into Latent0's unified compiled runtime (`crates/latent0-universal/src/laya.rs`), exposes exact **TypeSafe System One OpenAPI v0.2.0** endpoints (`POST /v1/systemone`, `GET /typesafe/v1/models`), and verifies both **Native compiled execution** and **Protected 2PC MPC decision-head execution** (`max |p_2pc - p_native| = 0.000449`) with `0 bytes` of coordinator data-plane traffic.

Raw measurements & signed artifact:
- [`results/phase7_runs/phase7_laya_decisions.json`](../results/phase7_runs/phase7_laya_decisions.json)
- [`results/phase7_runs/laya_systemone_v3.l0art`](../results/phase7_runs/laya_systemone_v3.l0art) (`1,057,095 B`, Ed25519-signed `L0ART003`)

---

## 2. Exact Model Architecture (`convaiinnovations/laya`)

Faithfully reproduced in pure Rust from `convaiinnovations/laya` (`rl_common.py`, Apache-2.0):

- **Backbone Encoder**: 28-layer `ModernBERT-large` (`hidden_size = 1024`, `16` attention heads, `intermediate_size = 2624`, alternating global RoPE `theta = 160,000` every 3rd layer and local sliding-window-128 RoPE `theta = 10,000`).
- **Question Type Conditioning**: `type_emb(3, 1024)` (`choice = 0`, `score = 1`, `noul = 2`).
- **Decision Head**: 2-layer pre-norm `TransformerEncoderLayer(1024, 16, 4096, ReLU)` over the sequence `[CLS] <type> question: <ins> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] state [SEP]`.
- **Marker Scorer**: Gather `[MASK]` marker hidden states `[K, 1024]` -> `LayerNorm(1024) -> Linear(1024, 1024) -> GELU -> Linear(1024, 1)`.
- **Post-Hoc Per-Bucket Temperature Calibration**: Exact `temperature_by_options` from `rl_agent_config.json` (`choice:2 = 1.9064`, `choice:3-5 = 1.7602`, `choice:6-10 = 1.0000`, `choice:11+ = 0.1006`, `score:3-5 = 1.2514`, `noul:2 = 1.9834`).
- **Calibrated Confidence & Escalation**: `confidence = 1 - H(p) / ln(k)` and `act_head` (`Linear(1028, 256) -> GELU -> Linear(256, 2)`) estimating escalation probability `p_escalate`.

---

## 3. TypeSafe System One API Compatibility (`v0.2.0`)

Validated directly against the official TypeSafe OpenAPI specification (`https://api.typesafe.ai/openapi.json`):

| Endpoint / Feature | Implementation | Status |
| :--- | :--- | :--- |
| `POST /v1/systemone` | Accepts `model`, `state` (string, JSON object, or JSON array), `questions` (`noul`, `choice`, `score`, `box`), optional `assets`, optional Latent0 `security_mode` | **Verified (HTTP E2E)** |
| `GET /typesafe/v1/models` | Returns exact `ModelMetadataList { models: [{ name, description, release_date }] }` (`laya-latest`, `convaiinnovations/laya`, `jev-compat-laya`) without breaking OpenAI `GET /v1/models` | **Verified (HTTP E2E)** |
| `noul` answer | `{ "type": "noul", "noul": p_true }` (0–1 calibrated probability) | **Verified** |
| `choice` answer | `{ "type": "choice", "choice": best, "confidence": 1 - H(p)/ln(k), "probabilities": { ... } }` | **Verified** |
| `score` answer | `{ "type": "score", "score": E[level], "confidence": ..., "legend": { "0": ... }, "probabilities": { "0": ... } }` | **Verified** |
| Mixed multi-question requests | Shared `state` tokenized once; all questions run in a single batched `[Q, L]` forward pass; answers keyed by caller's question names | **Verified** |
| `box` questions & `assets` | Explicitly returns `400 Bad Request` (`HTTPBadRequestError`) because `convaiinnovations/laya` is a text/structured decision checkpoint (zero fake bounding boxes!) | **Verified (HTTP E2E)** |
| `usage` object | `{ "input_tokens": ..., "output_tokens": ... }` | **Verified** |

---

## 4. Calibration, Throughput & Protected 2PC Benchmarks (Local 8-Core AVX2 CPU)

Evaluated on a 24-question multi-domain suite spanning `noul` (billing, spam, security incidents, coding intent — including structured JSON `state`), `choice` (3-way tone, 5-way support routing, 2-way fast-vs-reasoning routing), and `score` (0–2 ordinal urgency):

| Metric | Measured Result |
| :--- | :--- |
| **Checkpoint Load + `L0ART003` Compile** | `1,696 ms` (`1,057,095 B` signed Q8 scorer artifact) |
| **24-Case Suite Accuracy** | **`91.7%` (`22 / 24`)** |
| **Brier Score (Calibrated Probabilities)** | **`0.0496`** |
| **10-Bin ECE (Expected Calibration Error)** | **`0.1006`** |
| **Single-Question Latency (FP32 CPU)** | `P50 = 518.3 ms`, `P95 = 717.5 ms`, `P99 = 724.9 ms` (`1.83 decisions/s`) |
| **3-Question Shared-State Sequential** | `1,533.8 ms` (`1.96 decisions/s`) |
| **3-Question Shared-State Batched `[3, L]`** | **`1,155.1 ms` (`2.60 decisions/s`, `1.33×` batch speedup on CPU)** |
| **Protected 2PC Decision Head (`PkSealedMpc2P`)** | `1,374.3 ms` (`+219 ms` over native), `374` rounds, `1.07 MB` wire, **`0 B` coordinator data plane** |
| **Protected 2PC Calibration Fidelity (`max \|p_2pc - p_native\|`)** | **`0.000449`** (`100%` top-1 agreement across all questions!) |

Sample real response on `"I was charged twice for my subscription this month. Please refund the extra charge."`:
- `billing (noul)`: `0.9416`
- `tone (choice)`: `angry` (`0.7639`), `calm` (`0.1989`), `excited` (`0.0372`), `confidence = 0.4090`
- `urgency (score)`: `1.8162` (`P(0)=0.0217, P(1)=0.1404, P(2)=0.8379`, `confidence = 0.5385`)

---

## 5. Commercial Unit Economics & Competitive Analysis (§25)

Why dedicated compiled System One decision models (Laya, 421M encoder) matter commercially versus frontier LLMs with JSON/structured outputs:

1. **Cost per 1M Decisions**:
   - **Frontier LLM JSON prompting** (~250 input + 40 output tokens @ `$2–$15 / 1M` tokens): **`$1,000 – $5,000` per 1M decisions**, uncalibrated probabilities (verbalized confidence is notoriously overconfident unless logit-extracted across multiple calls), and `500–2,500 ms` latency.
   - **Compiled Laya on Latent0 (CPU host measured above)**: At `2.60 decisions/s` on an 8-core consumer/spot CPU (~`$0.08/hr` cloud equivalent, or zero marginal cost on contributor idle hardware), raw compute cost is **`~$8.50 / 1M decisions`** even on pure FP32 CPU — and with INT8/Q8 CPU GEMM or a single budget L4/T4 GPU (`~150–400 decisions/s` at `$0.35–$0.70/hr`), unit compute cost drops to **`$0.50 – $1.30 / 1M decisions`** (**`100×–1,000×` cheaper than frontier LLM structured outputs**).
2. **True Proper-Scoring Calibration**:
   - Laya is trained directly with strictly proper scoring rules (log score + spherical score + ranked probability score) plus per-cardinality post-hoc temperature calibration, enabling downstream risk-coverage thresholds (`p_escalate` and `confidence`) that LLM JSON outputs cannot natively guarantee.
3. **Privacy-Preserving Decisions**:
   - Unlike hosted SaaS decision APIs, Latent0 executes Laya completely offline via `L0ART003` artifacts OR runs the decision head in **Protected 2PC MPC** with `0.00045` probability fidelity and `0 B` coordinator data exposure.
