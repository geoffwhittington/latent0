# Phase 3, Track L, Track M & Track N/N10/N11 Research Progress Dashboard

**Status:** **COMPLETE** (All Phase 3 Competitive Tracks, Track L `.latent` v3 `1.5B/7B/72B` Streaming, Track M Global Structural Compilation, Track N/N10/N11 Crypto & Public-Key-Bound Sharded Compiler, **25/25 tests passing**, **7/7 SVG charts**, **5 archived suites on `runs.latent0.com`**)  
**Hardware:** Intel Core i7-7820HQ (4C/8T @ 2.90 GHz, AVX2+FMA+F16C, 30 GiB DDR4 @ `33.36 GB/s`, Samsung 990 EVO Plus NVMe @ `3.00–3.12 GB/s`) — **100% Local Execution ($0 cloud compute)**.

---

## Archived Research Runs on `runs.latent0.com`

| Suite | Archive URL | Report | Status |
|---|---|---|---|
| **Phase 3 Competitive (`135M–7B` vs `llama.cpp`)** | [runs.latent0.com/2026/11/27/mc-p3-competitive-135m-7b](https://runs.latent0.com/2026/11/27/mc-p3-competitive-135m-7b/) | [COMPETITIVE-BENCHMARKS.md](COMPETITIVE-BENCHMARKS.md) | **COMPLETE** |
| **Track L (`.latent` v3 `1.5B/7B/72B` Streaming)** | [runs.latent0.com/2026/11/27/mc-track-l-stream-v3-gt-ram](https://runs.latent0.com/2026/11/27/mc-track-l-stream-v3-gt-ram/) | [LARGE-MODEL-RESULTS.md](LARGE-MODEL-RESULTS.md) | **COMPLETE** |
| **Track M (Global Cross-Tensor Structural Compilation)** | [runs.latent0.com/2026/11/27/mc-track-m-structural](https://runs.latent0.com/2026/11/27/mc-track-m-structural/) | [REPRESENTATION-DISCOVERY.md](REPRESENTATION-DISCOVERY.md) | **COMPLETE** |
| **Track N & N10 (Crypto Compilation & Live TCP P2P)** | [runs.latent0.com/2026/11/27/mc-track-n-crypto-p2p](https://runs.latent0.com/2026/11/27/mc-track-n-crypto-p2p/) | [reports/TRACK_N_CRYPTO_COMPILATION.md](reports/TRACK_N_CRYPTO_COMPILATION.md) | **COMPLETE** |
| **Track N11 (Public-Key-Bound Shards `L0PKSH01`)** | [runs.latent0.com/2026/11/27/mc-track-n11-pk-shards](https://runs.latent0.com/2026/11/27/mc-track-n11-pk-shards/) | [reports/TRACK_N11_PK_SHARDED_COMPILER.md](reports/TRACK_N11_PK_SHARDED_COMPILER.md) | **COMPLETE** |

---

## Headline Verified Outcomes

1. **Competitive CPU Decode (`Qwen2.5-7B` vs `llama.cpp ed2153e -march=native`):**
   - Identical `Q4_0_MSE` weights (`4.09 GiB`): `q4_repack` hits `6.76 tok/s` 4T (`28.98 GB/s` = **`86.9%` DDR4 ceiling**, matching `llama.cpp 6.80`) and beats 1T (`2.97` vs `2.78`, **`+6.8%`**).
   - Calibrated `bp3_g64_gptq_qr` (`3,113.6 MiB`, `-23.8%`, `PPL 7.651`): **`8.10 tok/s` (`+19.1%`)**; `sub3_mixed_285bpw_qr` (`2,804.4 MiB`, `-31.4%`): **`8.80 tok/s` (`+29.4%`)**.
2. **Larger-Than-RAM Single Binary (`38.11 GiB` `Qwen2.5-72B` on `30 GiB` RAM):**
   - `PreadRing` (`--drop-cache`): **`3.02 GB/s` (`100%` NVMe ceiling)**, `253.5 ms` startup, `1.64 GiB` peak `VmHWM`, `0.0751 tok/s`.
   - `MmapEvict`: **`219.5 ms` startup**, **`739.5 MiB` peak `VmHWM`**, **`72.3 MiB` steady RSS (`540×` smaller than the `38.1 GiB` binary!)**.
   - `Hybrid (4096 MiB)`: **`0.0804 tok/s`** (`6/80` layers pinned).
3. **Global Cross-Tensor Structural Compilation (`51` Group Rows + `10` Dense E2E Rows):**
   - Proved genuine cross-tensor subspaces vs matched random controls (`-30%` to `-40%` error on Granite 32E and dense `Qwen2.5-1.5B` 16L `q_proj`).
   - `DeepSeek-V2-Lite` 64E `moe_svd_50_bp4_bp3` (`1.52 bpw`, `2.96×` < Q4): **`cos = 0.9287`, `top6 = 162.0 us`** — **faster than BOTH `Q4` (`1.41×`) and `BP3` (`1.11×`)**!
   - Proved training-free all-layer dense MLP sharing requires recovery tuning (direct factor exec beats Q4 speed `+14%` to `+39%`, but 32-layer error compounding collapses zero-shot dense PPL).
4. **Public-Key-Bound Compiled Shards (`Track N11`, `L0PKSH01`) & P2P Pipelines (`Track N10`):**
   - **Backend A (`PkSealedMpc2P` — Fast + Secure Pure Crypto):** RFC 7748 X25519 HPKE (`+64 B`, `158 us` on 7B vector) + `L0PKSH01` disk shards + `L0HOP001` worker binary handoff + `2× Freivalds` + `L0RESP01` recipient-only response runs 4 shards of `7B` in **`42.42 ms`** (`0` intermediate client RTTs, `0 B` coordinator payload relay, `exact = TRUE`).
   - **Backend B (`LeveledRnsBgv` — Zero-Collusion Pure PQ FHE):** Asymmetric `59+50 = 109`-bit RNS at `N=4096` (`>=128-bit` PQ) with **true public-key encryption** and **exact inter-shard modulus switching (`Q → q_0`, `0.6 ms`, `128 KiB → 64 KiB`)** achieves **`MAX_INT_ERR = 0`** across 2 consecutive FHE shards (`1,147.5 ms` `128×128`, `1,696.3 ms` `256×256`)!
5. **Deliverables:** [PHASE3-REPORT.md](PHASE3-REPORT.md), [POTENTIAL_PAPERS.md](POTENTIAL_PAPERS.md), `charts/p3_01..p3_07_*.svg`, `pareto-frontier.json`.
