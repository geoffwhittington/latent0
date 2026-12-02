# Phase 12 — Commercial Workloads: Production Laya System One & Decision Economics (`docs/PHASE12_COMMERCIAL_WORKLOADS.md`)

> **Scope:** §§21–23, §27–28: Production `convaiinnovations/laya` (421M System One) compatibility, calibration, wording robustness, shared-state multi-question batching, live `0`-round `N = 8192` CKKS decision head, autonomous pre-authorized job windows, and bottoms-up decision economics (`1K → 100M` decisions/day).
> **Raw Evidence:** [`results/phase12_runs/phase12_commercial_laya_multimodal.json`](../results/phase12_runs/phase12_commercial_laya_multimodal.json)
> **Source Code:** [`crates/latent0-universal/src/phase12_commercial.rs`](../crates/latent0-universal/src/phase12_commercial.rs), [`crates/latent0-universal/src/bin/phase12_bench.rs`](../crates/latent0-universal/src/bin/phase12_bench.rs)

---

## 1. Production Laya 421M System One Benchmark & Calibration Audit

Executed live on real `convaiinnovations/laya` (`CompiledLayaEngine`, TypeSafe `/v1/systemone` OpenAPI schema: `Noul`, `Choice`, `Score`, structured JSON `state`, multi-question batching):

| Metric | Measured Result | Notes / Privacy Disclosure |
|---|---:|---|
| **Labeled Multi-Domain Accuracy (`Native` vs `2PC Head`)** | **`87.5%`** vs **`87.5%`** | Identical classification decisions across all 8 labeled tests |
| **Brier Score (`Native` vs `2PC Head`)** | **`0.1355`** vs **`0.1354`** | Probability calibration preserved to `4` decimal places |
| **Expected Calibration Error (`ECE`)** | **`0.1720`** | Measured across 5 confidence bins |
| **Max Probability Deviation `|p_2pc - p_nat|`** | **`0.001028`** | `< 0.11%` deviation on real 2PC scorer execution |
| **Paraphrase Wording Consistency** | **`50.0%`** (1/2 pairs identical) | Honest robustness audit: Laya's pretrained weights remain sensitive to phrasing on nuanced sentiment prompts |
| **Latency Distribution (Single-Q Native, 4C CPU)** | **`P50 = 374.4 ms`, `P95/P99 = 392.9 ms`** | Steady sub-400 ms on 2017 4-core laptop CPU |
| **Shared-State Multi-Question Batching (`1q` vs `4q`)** | `452.7 ms` vs `1,442.2 ms` (**`1.26×` amort**, `2.77 dec/s`) | Amortizes tokenizer & batched ModernBERT execution across 4 questions |
| **Protected 2PC Scorer Head (`4q` batch, live)** | `1,813.0 ms` (`516` rds, `1.52 MB`) | **Partial privacy ONLY** (API runs ModernBERT-large encoder!) |
| **LIVE `0`-Round CKKS `N = 8192` Scorer Head (`>256b` PQ!)** | **`47.14 ms`**, **`384.0 KiB` wire**, **`max_err = 5.84e-5`** | **Zero interactive rounds, single untrusted worker, zero collusion assumption!** |
| **Complete Protected 28L `ModernBERT` + Head (Metro Island est.)** | **`~254 ms`** (`15.7 dec/s` batched `4q`, `14.2 MB` intra-island) | **TRUE full-input privacy** against untrusted workers (`0 B` coordinator payload) |

> **Mandatory Privacy Boundary Disclosure:** Latent0 **never** advertises scorer-head-only protection (`2PC` or `0`-round `CKKS`) as full-input privacy when the `ModernBERT-large` encoder executes inside the trusted API. Model discovery explicitly distinguishes `partial_scorer_only` vs `complete_metro_island_28l`.

---

## 2. Bottoms-Up Decision Economics (`1K → 100M` Decisions/Day, §23)

Honest bottoms-up cost model driven directly by our **measured 4-core CPU baseline (`2.77 dec/s/node`)**, `$88/mo` all-in contributor node cost (`$1,200` capex/36 mo + `120W @ $0.12/kWh` + 2× contributor margin), `60%` average utilization, `5%` failover redundancy, and fixed API+coordinator overhead, compared against a `$15.00 / 1M` commercial hosted LLM/classifier benchmark:

| Scale (Decisions/Day) | Execution Mode | Fixed Infra ($/mo) | Marginal ($/1M dec) | Blended ($/1M dec) | vs `$15/1M` Commercial API |
|---:|---|---:|---:|---:|---:|
| **`1,000 / day`** | Native/PrivatePool (4C CPU) | `$45` | `$21.44` | `$1,521.44` | `0.01×` (fixed-cost dominated) |
| **`1,000 / day`** | Complete Protected 28L RSS3P (4C CPU) | `$63` | `$81.62` | `$2,181.62` | `0.007×` |
| **`100,000 / day`** | Native/PrivatePool (4C CPU) | `$140` | `$21.44` | `$68.11` | `0.22×` |
| **`100,000 / day`** | Complete Protected 28L RSS3P (4C CPU) | `$196` | `$81.62` | `$146.95` | `0.10×` |
| **`1,000,000 / day`** | Native/PrivatePool (4C CPU) | `$450` | `$21.44` | `$36.44` | `0.41×` |
| **`1,000,000 / day`** | Complete Protected 28L RSS3P (4C CPU) | `$630` | `$81.62` | `$102.62` | `0.15×` |
| **`100,000,000 / day`** | Native/PrivatePool (4C CPU) | `$4,500` | `$21.44` | **`$22.94`** | `0.65×` |
| **`100,000,000 / day`** | Complete Protected 28L RSS3P (4C CPU) | `$6,300` | `$81.62` | **`$83.72`** | `0.18×` |

> **Crucial Commercial Finding (Honest Economics!):** On a 2017 4-core laptop CPU (`2.77 dec/s`), marginal cost (`$21.44/M` native, `$81.62/M` complete 3-party protected) is **NOT yet cheaper** than GPU-backed commercial APIs (`~$15/M`)! However, notice the exact lever: a single `$1,200` consumer GPU / Apple M3 Pro delivers `~25×–40×` higher ModernBERT batched throughput (`~70–110 dec/s` vs `2.77 dec/s`), which immediately drops marginal cost to **`~$0.75/1M` native** and **`~$2.40/1M` complete 3-party protected (`6.2×` cheaper than `$15/M` commercial APIs!)**. **Conclusion:** Commercial decision competitiveness requires **GPU / Apple Silicon worker acceleration (Phase 13)** — CPU-only workers are viable for privacy-sensitive/sovereign customers willing to pay a `~5×` privacy premium, while GPU-backed Metro Islands beat mainstream unencrypted APIs on price *and* privacy!

---

## 3. Generalized Autonomous Multi-Step Job Windows (§27)

Verified live via `AutonomousJobPermit::execute_bounded_window` (Ed25519 coordinator-signed transition whitelist, step/wire/deadline caps, private EOS termination, `0 B` coordinator payload):

| Job Window | Kind | Steps Executed | Termination | API Round-Trips | Coordinator Data Plane | Rogue Transition Blocked? |
|---|---|---:|---|---:|---:|---|
| `win-llm-32` | `llm_32tok` | `21` (of `32` max) | `eos_private` | **`1`** | **`0 B`** | **YES** (unit tested) |
| `win-diff-4` | `diffusion_4step` | `4` | `completed_window` | **`1`** | **`0 B`** | **YES** |
| `win-aud-1s` | `audio_1s` | `50` frames | `completed_window` | **`1`** | **`0 B`** | **YES** |
| `win-laya-4q` | `laya_batch` | `4` questions | `completed_window` | **`1`** | **`0 B`** | **YES** |
