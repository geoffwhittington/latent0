# Latent0 Live E2E Benchmarks & Optimization Report (`latent0-stable` + 135M to 106B)

**Date:** 2026-11-30  
**Final Commit Tested:** `7518a61` (engine optimizations in `77617f9`, `308b4f8`, `bcc3e77`, `4944a73`, `1ce301e`)  
**Live Control Plane:** `latent0-stable` (`https://api.latent0.com`, `wss://coord.latent0.com`, `europe-west1-b`, `e2-small`, ~104 ms transatlantic RTT from worker host)  
**Local Worker / Benchmark Host:** 8-core x86_64 CPU (AVX2/FMA), 30 GiB RAM, local NVMe (`1.8 TB` free). Zero extra cloud VMs provisioned. Heavy multi-worker runs (`7B`, `72B`, `106B`) wrapped in `scripts/capped.sh` (`<= 70%` CPU/RAM).  
**Raw Post-Optimization Reports:** [results/e2e_live_runs/](e2e_live_runs/)  
**Baseline Validation Report:** [results/lightweight_client_validation.md](lightweight_client_validation.md)

---

## 1. Live Production E2E Against `https://api.latent0.com`

All live runs below executed against the real production API (`https://api.latent0.com`), real blind WebSocket coordinator (`wss://coord.latent0.com`), real public CDN (`https://registry.latent0.com`), real Ed25519 receipts, real **3-party DPF-PIR remote embeddings**, **remote LM head**, and **distributed Freivalds verification (`t=2, n=4`)** with **`0` rejected receipts** and zero security relaxations.

> **Honest operator-independence note:** For live local-worker benchmarking, 4 distinct authenticated contributor accounts ran on this single workstation (`~/.cache/l0-live-bench/`). Distinct authenticated accounts do **not** cryptographically prove independent physical trust domains; the `/stats` API and UI now explicitly disclose `operator_independence_verified: false` alongside `authenticated_operator_accounts`.

### 1A. Hosted OpenAI-Compatible API (`POST https://api.latent0.com/v1/chat/completions`)

The hosted daemon runs on `latent0-stable` in `europe-west1-b` and talks to 4 workers on this machine across ~104 ms transatlantic RTT (`LATENT0_BG_DRAFT=1`, `LATENT0_CLIENT_MEM_MB=768`, `LATENT0_SS_COMPACT_PROFILE=wan`).

| Model | Stage / Config | Cold Wall | Warm Wall | Key Improvement |
|---|---|---:|---:|---|
| **SmolLM2-135M** | Baseline (before Round 1, `DIST_FV_BATCH=16`) | `102.52 s` | `17.45 s` (2 tok) | Foreground `dist_fv` built 16 sets (`242 MB`, `47.4 s`) |
| **SmolLM2-135M** | After Rounds 1–3 (`DIST_FV_BATCH=1`, lazy spare, bounded prefetch) | `91.33 s` | `46.07 s` (7 tok) | `dist_fv` setup `47.4 s -> 0.36 s` (**130× faster**); Q8 neural draft accepts `6/7` in 1 pass |
| **SmolLM2-135M** | **+ `LATENT0_SS_COMPACT_PROFILE=wan` (deployed)** | **`65.59 s`** | **`41.55 s`** (7 tok) | **-36% cold wall** vs baseline (`"The capital of Finland is Helsinki."`) |
| **SmolLM2-360M** | **After Rounds 1–4 + `wan` profile (deployed)** | **`108.59–111.11 s`** | **`67.32 s`** (7 tok) | Paired Q8 135M draft accepts `6/7` in 1 pass; `0` rejected receipts |

### 1B. Private Local Client (`latent0 run --local --stats` via Live `https://api.latent0.com/v1/sessions`)

Sessions allocated by live `https://api.latent0.com` (`1` local direct P2P anchor + `3` transatlantic `wss://coord.latent0.com` relay workers, `t=2, n=4`, `32` generated tokens on `"Write two short sentences about the ocean."`, `0` rejected receipts):

| Model | Stage | Static Client DL | Verifier Shards DL | `dist_fv` Prep (Up+Down) | DPF-PIR Latency | Prefill Wall | **Decode Throughput** | Wall (32 tok) | Speedup vs Initial |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M** | Initial live (3w centralized fallback) | `58.80 MB` | `462 MB` | — | local | — | `1.52 tok/s` (`658 ms/tok`) | `34.85 s` | 1.0× |
| **SmolLM2-135M** | After Rounds 1–3 (default `Lookup prior=0.35`) | `2.18 MB` | `0 B` | `15.16 MB` | `197 ms` | `2.43 s` | `2.60 tok/s` (`385 ms/tok`) | `14.29 s` | 1.7× |
| **SmolLM2-135M** | **After Round 4 (`Lookup prior=0.15`, `--threads 8`)** | **`2.18–2.24 MB`** | **`0 B`** | **`15.16 MB`** | **`192.0 ms`** | **`0.14 s`** | **`7.01 tok/s` (`143 ms/tok`)** | **`7.90 s`** | **4.6×** |
| **SmolLM2-360M** | Initial live (3w centralized fallback) | `96.60 MB` | `1.29 GB` | — | local | — | `0.75 tok/s` (`1,333 ms/tok`) | `62.04 s` | 1.0× |
| **SmolLM2-360M** | After Rounds 1–3 (`--threads 2`) | `2.24 MB` | `0 B` | `26.35 MB` | `294.7 ms` | `4.42 s` | `1.45 tok/s` (`692 ms/tok`) | `33.28 s` | 1.9× |
| **SmolLM2-360M** | **After Round 4 (`Lookup prior=0.15`, `--threads 4`)** | **`2.24 MB`** | **`0 B`** | **`26.35 MB`** | **`274.8 ms`** | **`0.30 s`** | **`4.07 tok/s` (`246 ms/tok`)** | **`13.56 s`** | **5.4×** |
| **Qwen2.5-1.5B** | **After Rounds 1–4 (4× 4 GiB workers, LRU-streaming 5.62 GB)** | **`7.34 MB`** | **`0 B`** | **`62.07 MB`** | **`327.9 ms` (warm)** | **`9.75 s`** | **`0.54 tok/s` (`1,868 ms/tok`)** | `39.48 s` (7 tok) | 0 B shards, 151k-vocab PIR |

### 1C. Live Worker Thread Sweep on 8-Core Host (`--threads 2 / 4 / 6 / 8`, 4 Workers via `api.latent0.com`)

Because lazy spare dispatch keeps `t+1 = 3` workers active simultaneously on one 8-core box, per-worker thread count directly trades off matmul parallelism vs L3 cache & core contention:

| `--threads` | 135M Prefill | 135M Decode | 135M Wall (32 tok) | 360M Prefill | 360M Decode | 360M Wall (32 tok) | Observation |
|---:|---:|---:|---:|---:|---:|---:|---|
| `2` | `2.43 s` | `3.87 tok/s` (`259 ms/tok`) | `14.29 s` | `4.42 s` | `1.45 tok/s` (`692 ms/tok`) | `33.28 s` | Round cost `>= 25 ms`, triggered `Lookup k=2` |
| **`4`** | `0.13 s` | `6.23 tok/s` (`160 ms/tok`) | `8.35 s` | **`0.30 s`** | **`4.07 tok/s` (`246 ms/tok`)** | **`13.56 s`** | **Sweet spot for 360M** (least L3 contention across 3 active workers) |
| `6` | `0.18 s` | `6.55 tok/s` (`153 ms/tok`) | `8.35 s` | `0.29 s` (`wan`) | `3.46 tok/s` (`289 ms/tok`) | `14.85 s` | `wan` profile cuts 135M to `6.62 tok/s` (`8.11 s`) |
| **`8`** | **`0.14 s`** | **`7.01 tok/s` (`143 ms/tok`)** | **`7.90 s`** | `0.32 s` | `3.65 tok/s` (`274 ms/tok`) | `14.41 s` | **Peak for 135M** (fits in L3 cache) |

---

## 2. Full 6-Scale Machine Ceiling E2E Benchmarks (135M to 106B)

Apples-to-apples local verified E2E runs (`--verified --freivalds`, `LATENT0_VERIFY_MODE=distributed`, `LATENT0_EMBED_MODE=remote-pir`, `0 B` client weight shards, remote LM head, shared mmap shard cache) comparing pre-optimization baseline (`0cf0f24`, [lightweight_client_validation.md](lightweight_client_validation.md)) against post-optimization (`1ce301e`, [e2e_live_runs/](e2e_live_runs/)):

| Model (Config) | Workers (`n × P`) | Baseline Decode | **Optimized Decode** | Speedup | Baseline `fv_setup` | **Opt `fv_setup`** | Opt Prefill | Opt Client `VmHWM` | Receipts (Ver / Rej) | Sample Output (`"The capital of Finland is"`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **SmolLM2-135M** (`i16`, `t=2/n=4`) | 4 × 1 = 4 | `6.73 tok/s` (`149 ms`) | **`9.75 tok/s` (`103 ms`)** | **+45%** | `2.95 s` | **`2.21 s`** | `0.31 s` | `81.9 MB` | `4,500 / 0` | `" Helsinki.\n\nThe capital of Sweden is Stockholm..."` |
| **SmolLM2-360M** (`i16`, `t=2/n=4`) | 4 × 1 = 4 | `3.70 tok/s` (`270 ms`) | **`4.62 tok/s` (`217 ms`)** | **+25%** | `6.90 s` | **`5.62 s`** | `0.67 s` | `115.4 MB` | `4,800 / 0` | `" Helsinki.\n\nFinland is a country in Northern Europe..."` |
| **Qwen2.5-1.5B** (`i16`, `t=2/n=4`) | 4 × 1 = 4 | `0.92 tok/s` (`1,089 ms`) | **`1.08 tok/s` (`929 ms`)** | **+17%** | `13.72 s` | `15.60 s` | `3.87 s` | `251.1 MB` | `2,820 / 0` | `" Helsinki. The capital of Finland is also the capital..."` |
| **Qwen2.5-1.5B Q4** (`q4_g32`, `t=2/n=4`) | 4 × 1 = 4 | `0.18 tok/s` (`5,515 ms`) | **`2.29 tok/s` (`437 ms`)** | **12.7×** | `4.10 s` | `12.38 s` | `5.36 s` | **`146.3 MB`** | `5,460 / 0` | `" Helsinki. The capital of Russia is Moscow. The capital of Sweden is Stockholm."` |
| **Qwen2.5-7B** (`i16`, `t=2/n=4`, 2p) | 4 × 2 = 8 | `0.27 tok/s` (`3,704 ms`) | **`0.36 tok/s` (`2,819 ms`)** | **+31%** | `42.28 s` | **`36.64 s`** | `11.76 s` | **`235.6 MB`** | `2,748 / 0` | `" Helsinki. It is located in the southern"` |
| **Qwen2.5-72B** (`i16`, `t=1/n=3`, 4p)* | 3 × 4 = 12 | `0.01 tok/s` | `0.01 tok/s` | — | `339.35 s` | — | `132.3 s` | `732.8 MiB` | `2,592 / 0` | `" Helsinki. It is"` (142.9 GB across 12 × 1.5 GiB workers) |
| **GLM-4.5-Air 106B** (`i16`, `t=1/n=3`, 4p)* | 3 × 4 = 12 | `0.007 tok/s` | `0.007 tok/s` | — | `610.55 s` | — | `188.7 s` | `1,606.4 MiB` | `1,504 / 0` | `" Helsinki. It is"` (216.7 GB across 12 × 1.5 GiB workers) |

\* `72B` and `106B` run under `t=1, n=3` (4 pieces × 3 parties = 12 workers capped at `1.5 GiB` RAM each via `scripts/capped.sh`) where `Prefetch` was already enabled in the baseline (`lightweight_client_validation.md`); our Round 1–4 `t=2, n=4` prefetch + lazy-spare + lookup optimizations specifically targeted the production `t=2, n=4` path (`135M`–`7B`). On `72B` / `106B`, throughput is strictly NVMe/LRU-streaming bound (`143–217 GB` total model on a single 30 GiB workstation).

---

## 3. Root-Caused Issues Found & Fixed During Live E2E Benchmarking

| # | Symptom Observed in Live E2E | Root Cause | Fix & Commit | Measured Impact |
|---|---|---|---|---|
| 1 | Hosted `135M` cold request took `102.52 s` | `LATENT0_DIST_FV_BATCH` defaulted to `16` sets on foreground session start (`242 MB` transfer) | Default foreground `dist_fv` batch to `1` (`77617f9`) | `dist_fv` setup `47.36 s -> 0.36 s` (**130× faster**) |
| 2 | `t=2, n=4` had `0` precomputed rounds | `Prefetch` pipeline was hardcoded to `t == 1` only | Generalized `Prefetch` to `t >= 1, n >= t + 1` (`77617f9`) | `135M` live decode `1.5 -> 7.01 tok/s` (10× faster than transatlantic RTT) |
| 3 | Lightweight clients range-fetched GBs of unfused attention weights | `prepare_local_attention` defaulted to enabled in `daemon.rs` | Made `prepare_local_attention` strictly opt-in (`LATENT0_LOCAL_ATTENTION=1\|auto`) (`77617f9`) | Guarantees `0 B` client shard downloads |
| 4 | Hosted `135M` warm timed out on `layer 30 op 0` (LM head) with `188 MB` download | `Prefetch` fired on vocab-sized LM head (`49,152` rows) & `width=13`, disabling `compact` replies | Restricted `Prefetch` to hidden layers (`layer < nl && n <= 8 && n * out_rows <= 65_536`) (`308b4f8`) | Zero LM-head timeouts; restored `compact` LM-head replies |
| 5 | All 4 workers computed every round even when only `t+1 = 3` are needed | `t=2, n=4` dispatched all 4 shares eagerly | Added **lazy spare dispatch** (`smart_seed_slots` from `active` `t+1`; spare only dispatched on escalation/timeout/cheater) (`308b4f8`) | **25% less worker CPU** & **2× less upload bandwidth**; lifted `1.5B Q4` 12.7× and `7B` +31% |
| 6 | Local fallback re-hashed `58–96 MB` bundle 6× per request (`1.6–2.6 s` wasted) | `full.rs` `Auto` fallback reloaded bundle per forward pass | Cached once per `(model_id, digest)` in `FALLBACK_PUB` (`bcc3e77`) | Eliminated redundant SHA-256 hashing |
| 7 | `360M-warm` timed out over WAN relay when paired with a local direct anchor | `pre_top_up` queued `15+ MB` in flight over WAN TCP/WS causing bufferbloat | Capped prefetch in-flight bytes to `2 MiB` (`LATENT0_PRE_MAX_INFLIGHT_BYTES`) + `pre_drop_queue()` on timeout rescue (`4944a73`) | Zero WAN prefetch timeouts on `360M` |
| 8 | Default live-API decode was `2.6 tok/s` (`135M`) and `1.55 tok/s` (`360M`) | `DraftKind::Lookup` had `prior_alpha = 0.35`, choosing `k=2` (`width=3`) on `<25 ms/round` links where lookup acceptance is ~0% | Lowered `Lookup` `prior_alpha` to `0.15` and set `k=0` when `prior_alpha <= 0.20` and `round_cost_s < 25 ms` (`1ce301e`) | Out-of-the-box live decode jumped **2.6×** (`135M`: `7.01 tok/s`, `360M`: `4.07 tok/s`) |
| 9 | Hosted WAN rounds paid full uncompressed wire cost across 104 ms RTT | `LATENT0_SS_COMPACT_PROFILE` was unset on `latent0-stable` | Enabled `LATENT0_SS_COMPACT_PROFILE=wan` + `LATENT0_BG_DRAFT=1` in `/etc/latent0/api.env` | Hosted `135M` cold `91.3 s -> 65.6 s`, warm `46.1 s -> 41.55 s` |

---

## 4. Machine Ceiling & What Is Physically Left

On this 8-core / 30 GiB x86_64 workstation:
- **RAM-resident models (`135M`, `360M`, `1.5B Q4`):** We are now close to the single-box AVX2 compute ceiling (`9.75 tok/s` on `135M`, `4.62 tok/s` on `360M`, `2.29 tok/s` on `1.5B Q4` across 3 active verified Shamir parties + Freivalds + DPF-PIR). Further speedups on this box would require GPU offload or fused Q4 kernels.
- **Multi-piece LRU-streaming models (`7B`, `72B`, `106B`):** Speed on a single 30 GiB host is limited by disk/LRU page churn (`14–217 GB` weights > `30 GiB` RAM). Running across genuinely separate physical contributor nodes (each holding its shard 100% resident in RAM, e.g., the 100-node warm-fleet goal) removes LRU reloads entirely.
- **Important operational finding:** Worker disk cache (`--cache-mib` / `LATENT0_CACHE_MAX_BYTES`) **must** exceed the assigned piece size; when a worker's disk cache was smaller than `1.5B`/`7B` pieces, LRU misses triggered disk-cache evictions and re-copies (`load_s` jumped `200×` from `0.25 ms` to `56 ms` per shard!). Keeping `--cache-mib` >= piece size (or shared mmap cache) keeps shard reloads under `0.5 ms`.
