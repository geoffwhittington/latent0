# Verifier Preprocessing Research: Persistent Encrypted Batching vs. Distributed Shamir `r^T W`

Date: 2026-11-22  
Commits: `0315c21`, `3373bde` + this report

## Motivation

In Latent0's decoupled hosted architecture, the API gateway (`latent0-api`) and end-user CLI hold **0 B** of model weights, while an independent verifier (`latent0 engine serve-client --listen`) prepares private single-use Freivalds pairs `(r, v = r^T W mod P)` for every outsourced linear map (`P = 2^61 - 1`).

On large models (e.g., `Qwen/Qwen3-30B-A3B`, `60.46 GB` quantized shards), uncached HTTP streaming required reading all `60.46 GB` (`464.7 s` on `e2-standard-4`, including `56.2 s` of redundant norm/scale computation) whenever the verifier pool ran out. This report evaluates two complementary solutions:

1. **Stage 1 (Production Default — Unconditional Soundness):** L1-blocked batched projection (`rt_q_batch`), skipping redundant norm/scale recomputation when signed `verifier-meta` is loaded, opt-in persistent SHA-256-verified verifier NVMe shard caching (`LATENT0_VERIFIER_CACHE_SHARDS=1`), **encrypted-at-rest** single-use pool (`L0FVSET2` Encrypt-then-MAC ChaCha20 + HMAC-SHA256), and multi-core background refill ahead of demand (`LATENT0_FV_POOL=16..32`).
2. **Stage 2 (Research Track — Opt-In Threshold Soundness):** Seed-compressed, batched Shamir-secret-shared distributed preprocessing (`dist_fv.rs` + `VWorker::preprocess_fv_tensor`) where the network workers that already hold `W` compute `v^(j) = (r^(j))^T W mod P` and the verifier cross-checks degree-`t` polynomial consistency without ever reading `W`.

---

## Stage 1 Results: Batched `rt_q_batch` + Persistent Encrypted Pool

### 1. Compute & Memory-Bandwidth Scaling (`18,944 × 3,584` `i16` = `135.8 MB`, real Qwen2.5-7B MLP shape)

Command: `cargo test --release -p latent0-engine --lib bench_rt_q_batch_scaling_1_to_32_sets -- --ignored --nocapture`

| Batch size `N` | Total wall (ms) | Time / set (ms/set) | Speedup vs sequential `rt_q` | Weight DRAM / CDN reads per set |
|---|---:|---:|---:|---:|
| Sequential (`8 × rt_q`) | 308.8 ms | 38.6 ms/set | 1.00× | 135.8 MB/set |
| `rt_q_batch(N=1)` | 36.1 ms | 36.1 ms/set | 1.07× | 135.8 MB/set |
| `rt_q_batch(N=2)` | 72.8 ms | 36.4 ms/set | 1.06× | 67.9 MB/set (2× less) |
| `rt_q_batch(N=8)` | 242.4 ms | 30.3 ms/set | 1.27× | 17.0 MB/set (8× less) |
| `rt_q_batch(N=16)` | 454.9 ms | **28.4 ms/set** | **1.36×** | **8.5 MB/set (16× less)** |
| `rt_q_batch(N=32)` | 969.6 ms | 30.3 ms/set | 1.28× | **4.2 MB/set (32× less)** |

Adaptive column blocking (`block = (2048 / N).clamp(32, 256)`) keeps the flat `i128` accumulator working set `<= 32 KiB` per core inside L1d across `N = 1..=32` with zero cache-thrashing regression.

### 2. Live Cloud Cold Verifier Prep (`Qwen/Qwen2.5-7B-Instruct`, `14.15 GB`, `e2-standard-4`)

- **Before (`6c5f7a2`):** `253.2 s` cold prep (with single-threaded rayon cap + redundant norms/scales + unblocked `rt_q`).
- **After (`0315c21`):** **`114.3 s`** cold prep — **`2.22×` faster** on identical hardware.

### 3. Persistent Encrypted Pool Storage & Amortized Economics (`Qwen/Qwen3-30B-A3B`, `60.46 GB`, `~72 MB/set`)

| Pool Batch Size (`LATENT0_FV_POOL`) | Full-model weight passes per batch | CDN bytes on refill (`LATENT0_VERIFIER_CACHE_SHARDS=1`) | Encrypted `L0FVSET2` pool disk | Challenge reuse |
|---|---:|---:|---:|---|
| 2 sets (old bench default) | 1 pass / 2 sessions | 0 B (local NVMe read) | ~144 MB | **Never** (consume-once + scrub) |
| 16 sets (**new default**) | 1 pass / 16 sessions (**8× fewer passes**) | 0 B (local NVMe read) | ~1.15 GB | **Never** (consume-once + scrub) |
| 32 sets (high-traffic verifier) | 1 pass / 32 sessions (**16× fewer passes**) | 0 B (local NVMe read) | ~2.31 GB | **Never** (consume-once + scrub) |

- **At-rest protection (`fvpool.rs`):** Every `.fv` set is sealed with `L0FVSET2` (ChaCha20 keystream + HMAC-SHA256 Encrypt-then-MAC, per-file 24-byte random nonce, `kernel_key` bound in AAD, 32-byte master key zeroized on drop). Claiming uses atomic rename + overwrite-with-zeros scrub + unlink so no crash or concurrency race can hand out a set twice.
- **Proactive refill:** `spawn_pool_refill` triggers when remaining sets drop to `<= LATENT0_FV_POOL_LOW` (default `target / 2`) using `LATENT0_FV_REFILL_THREADS` (`(cpus / 2).clamp(2, 8)` instead of the old hardcoded 1-thread bottleneck).

---

## Stage 2 Results: Distributed Shamir Preprocessing (`dist_fv.rs` + `VWorker`)

### 1. Real Full-Model Multi-Worker Test (`SmolLM2-135M-Instruct`, 180 tensors, `462.0 MB`, 4 real `VWorker`s, `t=1, n=4`)

Command: `cargo test --release -p latent0-engine --lib real_smollm2_135m_vworker_dist_fv_exact_and_catches_malicious -- --ignored --nocapture`

| Batch `N` | Parallel 1-worker compute | Verifier verify+reconstruct | Total wire bytes (4 workers, seed-compressed) | Weight bytes avoided on verifier | I/O Reduction |
|---:|---:|---:|---:|---:|---:|
| `N = 1` | 0.274 s (273.6 ms/set) | 0.004 s | 12.93 MB | 462.0 MB | **35.7× less** |
| `N = 8` | 1.602 s (200.3 ms/set) | 0.020 s | 103.43 MB | 462.0 MB | **4.5× less** |
| `N = 16` | 2.589 s (161.8 ms/set) | 0.036 s | 206.85 MB | 462.0 MB | **2.2× less** |

- **Exactness:** Bit-identical `v = r^T W mod P` across all **180 tensors** (all 30 transformer layers + `lm_head`).
- **Real malicious-worker attacks:** Replacing worker 2 with a real `VWorker` configured with `malicious = "weights"` or `malicious = "scales"` is **deterministically caught and uniquely pinpointed** (`Err(DistFvError::CheaterIdentified { cheaters: [2] })`).

### 2. Large-Matrix Scaling (`18,944 × 3,584` `i16` = `135.8 MB`, Qwen2.5-7B MLP, `t=1, n=4`, seed-compressed)

Command: `cargo test --release -p latent0-engine --lib bench_dist_fv_vs_centralized_7b_matrix -- --ignored --nocapture`

| Batch `N` | Verifier split | 1-worker pass (parallel across 4 VMs) | Verifier verify+reconstruct | Wire bytes (4 workers) | vs `135.8 MB` weight read |
|---:|---:|---:|---:|---:|---:|
| `N = 1` | 1.2 ms | 34.9 ms (34.9 ms/set) | 0.1 ms | **0.57 MB** | **238.5× less I/O** |
| `N = 8` | 5.9 ms | 245.7 ms (30.7 ms/set) | 0.3 ms | 4.56 MB | **29.8× less I/O** |
| `N = 16` | 10.0 ms | 462.8 ms (28.9 ms/set) | 1.0 ms | 9.11 MB | **14.9× less I/O** |
| `N = 32` | 18.9 ms | 931.6 ms (29.1 ms/set) | 6.1 ms | 18.22 MB | **7.5× less I/O** |

At 72B scale (`29,568 × 8,192` = `484.4 MB`), `N=1` uses `~1.03 MB` total wire (`~470×` less I/O), and the verifier never needs to read or store a single weight shard.

### 3. Security Comparison & Honest Collusion Boundary

| Property | Stage 1: Persistent Cached Verifier + `L0FVSET2` Pool | Stage 2: Distributed Shamir Preprocessing (`dist_fv`) |
|---|---|---|
| Verifier stores/reads model weights? | Reads local NVMe shard cache per batch (`0 B` CDN on refill) | **0 B** (never reads or stores weights) |
| Soundness against `<= t` colluding workers | **Unconditional** (`1/P ≈ 4.3e-19`) | **Exact** (tampering caught with prob 1; cheater pinpointed for `n >= t + 3`) |
| Soundness against `t + 1` colluding workers | **Unconditional** (`1/P ≈ 4.3e-19`) | **Broken** (proven in `colluding_t_plus_1_workers_break_soundness_documented_boundary`) |
| Status | **Recommended production default** | **Opt-in research track (`verification_mode = "distributed-shamir-preprocess"`)** |

## Recommendation

1. Keep **Stage 1** (persistent verifier NVMe shard cache + encrypted `L0FVSET2` 16–32 set pool + background refill) as the default production architecture: it completely removes model downloads from the request path while preserving **unconditional** Freivalds soundness even if all workers collude.
2. Keep **Stage 2** (`dist_fv`) clearly labeled and opt-in for ultra-large models (100B–600B+) or ultra-thin verifier deployments where the operator explicitly accepts threshold (`<= t`) soundness matching the existing `<= t` secret-sharing privacy assumption.
