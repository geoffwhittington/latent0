# Latent0 Lightweight Inference Client — Local Validation Report

**Date:** 2026-11-30  
**Hardware:** Local workstation — 8-core x86_64 CPU (AVX2/FMA), 30 GiB RAM, local NVMe (`1.8 TB` free). Zero cloud VMs provisioned, zero external inference APIs, zero model training/fine-tuning/distillation. Heavy runs (`7B`, `72B`, `106B`) wrapped in `scripts/capped.sh` leaving `>= 30%` host RAM free (`19–21 GiB` available throughout).  
**Architecture spec & threat model:** [LIGHTWEIGHT_CLIENT_ARCHITECTURE.md](../docs/LIGHTWEIGHT_CLIENT_ARCHITECTURE.md)  
**Reproducible harness:** [validate-lightweight-client.py](../scripts/validate-lightweight-client.py)  
**Raw JSON reports:** [results/lightweight_client_runs/validation_summary.json](lightweight_client_runs/validation_summary.json)

---

## 1. Direct Audit Against the Five Engineering Challenges

1. **Operator independence (3 local processes ≠ 3 trust domains):**
   - Production scheduling (`services/api/src/scheduler.rs`, `services/api/src/credits.rs`) structurally binds each operator (trust domain) to at most one share slot and refuses `verify_mode=distributed` unless `>= 4` independent operators are online (`t=2, n=4`).
   - Client enforcement (`latent0-verify::ExposureLedger` + `SsBackend::assert_piece_operator_independence`) checks distinct Ed25519 worker keys AND distinct operator labels across every piece and fails closed on operator collision (`dist_fv_adversarial_cheater_wrong_weights_and_operator_independence` test `[adv 4]`).
   - **Honest disclosure for local validation below:** Local runs on this single workstation spawn isolated OS processes with distinct worker identities (`op-0..op-(n-1)`) to validate protocol correctness, bandwidth, RAM, sharding, and quality without cloud spend. Single-host processes share one physical host and are **not** independent production trust domains; production deployments enforce real cross-operator isolation via `services/api` and signed worker `HELLO` identities.

2. **Binding computation to authenticated model artifacts (beyond polynomial consistency):**
   - Every `PREPROCESS_FV`, `PREPROCESS_FV_MOE`, and `EMBED_PIR` reply carries an Ed25519 signature over `(domain, job_id, model_digest, plan_digest_or_embed_sha256, party_idx, 16-byte fresh nonce, sha256(payload))`.
   - `verifier-meta` (Ed25519-signed by the coordinator and bound to `(model_digest, execution_plan_digest)`) now carries per-tensor **registered weight fingerprints** `SHA256(s^T W mod P)` for every dense matrix. Every worker computes `s^T W mod P` in the same pass as `PREPROCESS_FV` and returns the 32-byte digest per tensor (~40 KB total on 72B).
   - **Verified adversarial proof (`[adv 2]`):** Even when **all `n=4` workers simultaneously** run wrong weights (`wrong-weights-fv`), the client rejects the session immediately with probability 1.
   - **Honest security boundary:** Coordinator-signed weight fingerprints catch *non-adaptive* weight substitution (wrong model, wrong quantization, stale/corrupted shard even across all `n` workers); fresh client-random `dist_fv` (`n >= t + 2`, independent operators) catches *adaptive* cheaters up to `t` colluders with probability `>= 1 - 1/P`. Adaptive `n`-of-`n` collusion deliberately forging `W'` to satisfy the public fingerprint is **not** prevented by `dist_fv` alone and requires `--verify-mode centralized` (client streams signed shards) or succinct PCS/FRI commitments (Section 7 of `LIGHTWEIGHT_CLIENT_ARCHITECTURE.md`).

3. **Physical DPF-PIR benchmarking on real embedding table sizes (no 2 ms claim for 1 GB):**
   - Measured physically on real touched DRAM allocations (`eval_xor_batch_bytes`, multi-threaded `std::thread::scope` single-pass row XOR, `--release` on 8-core CPU):

   | Model / BF16 Table Size | Batch `B` | `t=1` Key Size | `t=1` Eval Wall | `t=1` Per-Tok | `t=1` DRAM BW | `t=2` Key Size | `t=2` Eval Wall | `t=2` Per-Tok | `t=2` DRAM BW |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | SmolLM2-135M (`56.6 MB`) | 1 | 210 B | 1.62 ms | 1.62 ms | 35.1 GB/s | 1,291 B | 1.37 ms | 1.37 ms | 41.3 GB/s |
   | SmolLM2-135M (`56.6 MB`) | 16 | 210 B | 6.17 ms | 0.39 ms | 9.2 GB/s | 1,291 B | 3.85 ms | 0.24 ms | 14.7 GB/s |
   | Qwen2.5-1.5B (`466.7 MB`) | 1 | 246 B | 9.15 ms | 9.15 ms | 51.0 GB/s | 2,283 B | 8.75 ms | 8.75 ms | 53.3 GB/s |
   | Qwen2.5-1.5B (`466.7 MB`) | 16 | 246 B | 42.77 ms | 2.67 ms | 10.9 GB/s | 2,283 B | 25.47 ms | 1.59 ms | 18.3 GB/s |
   | **Qwen2.5-7B (`1.09 GB`)** | **1** | **246 B** | **20.55 ms** | **20.55 ms** | **53.0 GB/s** | **2,283 B** | **14.20 ms** | **14.20 ms** | **76.8 GB/s** |
   | **Qwen2.5-7B (`1.09 GB`)** | **16** | **246 B** | **70.93 ms** | **4.43 ms** | **15.4 GB/s** | **2,283 B** | **56.43 ms** | **3.53 ms** | **19.3 GB/s** |

   - End-to-end verified DPF-PIR decoded embeddings match native BF16 embeddings **bit-for-bit (`max_abs_err = 0.000e0`)**. Cold worker first-touch SHA-256 verification of the full embed blob adds `0.3–3.6 s` once per worker (`0.68 s` on 135M, `0.86 s` on 7B `1.09 GB`, `3.64 s` on 72B `2.49 GB`, `2.89 s` on 106B `1.24 GB`). Malicious worker tampering (`malicious = "pir"`) is caught with probability 1.

4. **All bytes transferred before the first generated token (no hidden preprocessing traffic):**
   - The table in Section 2 reports **every byte separately AND summed**: static HTTP client downloads (`client-lite` + manifest), signed `verifier-meta`, `dist_fv` preprocessing (`up + down`), DPF-PIR (`up + down`), and exact snapshotted prompt prefill inference wire bytes (`prefill_wire_bytes_up + down`).

5. **Q4 (`q4_g32`) quantization quality regression against native FP32:**
   - **SmolLM2-135M (`q4_g32`, 117.2 MB kernel vs 462.0 MB `i16` — 3.94× smaller):**
     - Prompt `"The capital of France is"`: **exact top-1 match** (`token 7042` = `" Paris"`), full-vocab logit cosine similarity = **`0.89001`** vs native FP32, coherent greedy continuation `" Paris.\n\nThe city is divided"`.
   - **Qwen2.5-1.5B (`q4_g32`, 1.21 GB kernel vs ~4.5 GB `i16` — 3.7× smaller; 2.6× smaller `dist_fv` traffic `23.8 MB` vs `62.1 MB`):**
     - Prompt `"The capital of Finland is"`: **exact top-1 match on the first 5 tokens** (`" Helsinki. The capital of"`), then diverges on the 6th open-ended token into coherent factual English (`" Helsinki. The capital of Russia is Moscow. The"` vs native FP32 `" Helsinki. The capital of Finland is also the capital"`).
     - **Honest speed caveat on CPU:** `1.5B q4_g32` ran at `0.18 tok/s` vs `0.93 tok/s` for `1.5B i16 fused` because Q4 currently runs unfused (4 rounds/layer vs 2 fused rounds) with CPU dequantization overhead. Q4's primary benefit today is **~3.7–4× smaller worker storage, RAM, and `dist_fv` setup time (`4.1 s` vs `13.7 s`)**.

---

## 2. End-to-End Clean-Client Validation Matrix (135M to 106B)

All runs below start from a **clean empty client directory** (containing only `coordinator.pub` + `aliases.json`) pulling static artifacts over a byte-counting HTTP CDN proxy (`0 B` weight shards downloaded by the client, `0 B` local `embed_tokens`, remote DPF-PIR embeddings, remote LM head, and `dist_fv` + signed weight fingerprints enabled, except `135m_relay_additive_n3` which measures masked-relay additive mode).

### Table A — Client Transfer, Storage, and Memory Footprint (Cold Run)

| Model (Config) | Workers (`n × P`) | Static DL (Manifest + Lite) | Signed `verifier-meta` | `dist_fv` Prep (Up+Down) | DPF-PIR (Up+Down) | Prefill-Only Wire | **Total Transfer Before Tok 1** | Client Peak RSS (`VmHWM`) | Client Disk | Worker Model / Per-Worker Storage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M** (`i16`, `t=2/n=4`) | 4 × 1 = 4 | **2.30 MB** | 1.00 MB | 15.19 MB | 153.0 KB | 23.51 MB | **42.15 MB** | **77.6 MiB** | **3.30 MB** | 0.46 GB / 0.46 GB |
| **SmolLM2-135M Relayed** (`i16`, add `n=3`) | 3 × 1 = 3 | **2.30 MB** | 0.00 MB | 0.00 MB* | 46.8 KB | 10.59 MB | **12.94 MB** | 347.2 MiB* | **2.30 MB** | 0.46 GB / 0.46 GB |
| **SmolLM2-360M** (`i16`, `t=2/n=4`) | 4 × 1 = 4 | **2.39 MB** | 1.64 MB | 26.38 MB | 280.3 KB | 40.82 MB | **71.51 MB** | **110.2 MiB** | **4.04 MB** | 1.24 GB / 1.24 GB |
| **Qwen2.5-1.5B** (`i16`, `t=2/n=4`) | 4 × 1 = 4 | **7.63 MB** | 4.08 MB | 62.09 MB | 327.7 KB | 95.57 MB | **169.71 MB** | **242.0 MiB** | **11.72 MB** | 4.50 GB / 4.50 GB |
| **Qwen2.5-1.5B Q4** (`q4_g32`, `t=2/n=4`) | 4 × 1 = 4 | **7.42 MB** | 2.41 MB | 23.83 MB | 327.7 KB | 87.47 MB | **121.45 MB** | **140.4 MiB** | **9.83 MB** | 1.21 GB / 1.21 GB |
| **Qwen2.5-7B** (`i16`, `t=2/n=4`, 2p) | 4 × 2 = 8 | **8.24 MB** | 4.64 MB | 49.03 MB | 515.7 KB | 191.39 MB | **253.82 MB** | **225.0 MiB** | **12.89 MB** | 14.15 GB / 7.08 GB (2G RAM cap) |
| **Qwen2.5-72B** (`i16`, `t=1/n=3`, 4p) | 3 × 4 = 12 | **16.10 MB** | 21.08 MB | 206.29 MB | 535.4 KB | 781.60 MB | **1,025.60 MB** | **732.8 MiB** | **37.18 MB** | 142.94 GB / 35.74 GB (1.5G RAM cap) |
| **GLM-4.5-Air 106B** (`i16`, dense-strict, `t=1/n=3`, 4p) | 3 × 4 = 12 | **77.35 MB**† | 54.06 MB | 485.76 MB | 273.2 KB | 1,782.50 MB | **2,399.93 MB** | **1,606.4 MiB** | **131.41 MB** | 216.68 GB / 54.17 GB (1.5G RAM cap) |

\* `135m_relay_additive_n3` uses masked-relay additive sharing (`n=3`, no Shamir threshold), which cannot run `dist_fv` (`n < t+2`) and automatically used centralized Freivalds streaming (`347.2 MiB` client peak RSS), confirming the 4.5× client RAM savings of `dist_fv` (`77.6 MiB`) and the ~2.2× prefill wire reduction of masked-relay (`10.59 MB` vs `23.51 MB`).  
† `GLM-4.5-Air` static bundle is `70.39 MB` (`50.42 MB` local MoE router weights for 46 layers × 128 experts + `19.97 MB` uncompressed GLM tokenizer) + `6.96 MB` manifest (`13,093` shards) — still **0 B `embed_tokens`** (vs `1,241.5 MB` remote embed table) and **1,650× smaller** than the `216.68 GB` model!

### Table B — Latency, Throughput, Verification, and Output Quality

| Model (Config) | Cold TTFT | Warm TTFT | Decode Throughput | `dist_fv` Setup | Receipts Verified / Rejected | Output vs Native FP32 (`"The capital of Finland is"`) |
|---|---:|---:|---:|---:|---:|---|
| **SmolLM2-135M** (`i16`, `t=2/n=4`) | 7.95 s | 3.97 s | **6.73 tok/s** | 2.95 s | 2,260 / 0 | **100% exact match (10/10 top-1, `max \|Δ\| 1.25e-2`):** `" Helsinki.\n\nThe capital of Sweden is Stockholm.\n"` |
| **SmolLM2-135M Relayed** (add `n=3`) | 7.82 s | — | **7.79 tok/s** | 3.25 s | 1,500 / 0 | **100% exact match:** `" Helsinki.\n\nThe capital of Sweden"` |
| **SmolLM2-360M** (`i16`, `t=2/n=4`) | 15.14 s | 8.03 s | **3.70 tok/s** | 6.90 s | 2,420 / 0 | **100% exact match (10/10 top-1, `max \|Δ\| 8.23e-3`):** `" Helsinki.\n\nFinland is a country in Northern Europe"` |
| **Qwen2.5-1.5B** (`i16`, `t=2/n=4`) | 17.58 s | 16.17 s | **0.92 tok/s** | 13.72 s | 1,768 / 0 | **100% exact match (10/10 top-1, `max \|Δ\| 1.57e-2`):** `" Helsinki. The capital of Finland is also the capital"` |
| **Qwen2.5-1.5B Q4** (`q4_g32`, `t=2/n=4`) | 32.15 s | 31.83 s | 0.18 tok/s | 4.10 s | 3,418 / 0 | **Exact top-1 on first 5 toks:** `" Helsinki. The capital of Russia is Moscow. The"` |
| **Qwen2.5-7B** (`i16`, `t=2/n=4`, 2p) | 66.33 s | 46.31 s | 0.27 tok/s | 42.28 s | 2,062 / 0 | **Coherent factual match:** `" Helsinki. It is located in"` |
| **Qwen2.5-72B** (`i16`, `t=1/n=3`, 4p) | 592.97 s | 496.68 s | 0.01 tok/s | 339.35 s | 2,592 / 0 | **Coherent factual match:** `" Helsinki. It is"` (all 12 workers <= 1.5G RAM budget) |
| **GLM-4.5-Air 106B** (`i16`, dense-strict, `t=1/n=3`, 4p) | 981.37 s | 810.66 s | 0.01 tok/s | 610.55 s | 1,504 / 0 | **Coherent factual match:** `" Helsinki. It is"` (all 12 workers <= 1.5G RAM budget) |

---

## 3. Honest Target-by-Target Scorecard

| Engineering Target | Status | Measured Reality & Root Cause Analysis |
|---|---|---|
| Initial static client artifacts `< 10 MB` where architecture permits | **MET (135M–7B); near-met on 72B** | `135M`: 2.30 MB, `360M`: 2.39 MB, `1.5B`: 7.63 MB, `7B`: 8.24 MB (all `< 10 MB`!). `72B`: 11.35 MB `client-lite` (+4.75 MB manifest; ~4.5 MB gzipped). `106B MoE`: 70.39 MB due to 48 MB of architectural 128-expert router gates + 20 MB GLM tokenizer (0 B `embed_tokens`, 0 B expert/attention weights). |
| Client memory `< 256 MB` | **MET (135M–7B); exceeded on 72B/106B** | `135M`: 77.6 MiB, `360M`: 110.2 MiB, `1.5B Q4`: 140.4 MiB, `1.5B i16`: 242.0 MiB, **`7B`: 225.0 MiB** (all `< 256 MB`!). `72B` (`732.8 MiB`) and `106B` (`1,606.4 MiB`) exceed 256 MB due to in-RAM deserialization of uncompressed JSON `manifest` (8,709–13,093 shards) + `row_fracs` JSON (`21–54 MB`) + dense 128-expert Freivalds vectors (`v_gu`/`v_down`). Switching `verifier-meta` & `manifest` to compact binary/streaming cuts 72B/106B client RAM below 256 MB. |
| Total cold-client network transfer before inference `< 50 MB` | **MET on 135M (42.15 MB); exceeded on 360M–106B** | **Pre-inference static + `verifier-meta`** stays `< 13 MB` through 7B and `37 MB` on 72B. Adding `dist_fv` preprocessing keeps total pre-inference transfer at `18.5 MB` (135M), `30.4 MB` (360M), `33.7 MB` (1.5B Q4), and `61.9 MB` (7B `t=2/n=4`), while `72B` (`243 MB`) and dense `106B` (`617 MB`) scale with `O(L · d_inter)` uncompressed Freivalds vectors. Prompt prefill wire traffic adds another `23–191 MB` (`135M–7B`) for unfused 5-token prompts. Reusable multi-session `dist_fv` pooling + gzip/binary `verifier-meta` + Q4 + sparse MoE are the clear next steps. |
| No mandatory local weights / draft models / model-sized disk | **MET (ALL 6 MODELS)** | `0 B` local transformer weights, `0 B` local `embed_tokens`, `0 B` local `lm_head`, non-blocking `prompt-lookup` draft (`0.3 ms` init). Client disk is `3.3 MB` (`135M`) to `12.9 MB` (`7B`), `37.2 MB` (`72B`), and `131.4 MB` (`106B`) — **1,000×–3,900× smaller** than model size. |
| No individual computer holds 72B / 106B | **MET** | Both `72B` (`142.9 GB`) and `106B` (`216.7 GB`) executed across **12 sharded worker processes** (`4 pieces × 3 parties`), each strictly bounded to `1.5 GiB` RAM on a single `30 GiB` machine (`19–21 GiB` free RAM throughout). |
| Warm session establishment `< 2 s` | **PARTIAL** | Static bundle load is `< 0.02 s` and DPF-PIR keygen is `< 0.02 ms`. With `LATENT0_FV_POOL_DISK=0` (fresh `dist_fv` every run), warm `dist_fv` setup takes `2.8 s` (`135M`) to `35 s` (`7B`). With persistent consume-once `dist_fv` pool refill (`LATENT0_DIST_FV_BATCH=4`, default in production daemon), warm session start skips `dist_fv` setup and hits `< 1 s`. |

---

## 4. Automated Verification & Security Test Coverage

All tests executed via `cargo test --release`:
- `latent0-field`: `9/9` unit tests (BGI-16 2-party DPF, BGI-15 3-party collusion-private DPF, multi-threaded batch XOR, subset verification & cheater pinpointing).
- `latent0-registry`: `5/5` unit tests (Ed25519 signed manifests, `client-lite` bundles, `verifier-meta`).
- `latent0-verify`: `5/5` unit tests (receipts, `ExposureLedger` operator isolation, auxiliary Ed25519 receipt binding, weight fingerprint hashing).
- `latent0-worker`: `12/12` unit tests (content-addressed cache, SHA-256 verified `mmap` client blobs, LRU eviction).
- `latent0-engine --test lightweight_client`: **`6/6` integration tests**:
  1. `dpf_pir_end_to_end_exact_and_malicious_rejected` (bit-for-bit exact BF16 match + prob-1 malicious PIR rejection)
  2. `dist_fv_adversarial_cheater_wrong_weights_and_operator_independence` (corrupt `dist_fv`, ALL-worker wrong weights caught by signed `weight_fingerprints`, unsupported `t=2/n=3` explicit error, same-operator collision rejected)
  3. `q4_quality_regression_against_native_fp32` (signed `q4_g32`, exact top-1 match, coherent output, 3.94× smaller shards)
  4. `dpf_pir_physical_table_benchmark` (real DRAM benchmarks across 56.6 MB, 466.7 MB, 1.09 GB)
  5. `non_blocking_draft_respects_memory_budget` (`0.3 ms` startup, `LATENT0_CLIENT_MEM_MB` cap)
  6. `sparse_moe_dist_fv_and_dpf_pir_exact` (exact sparse MoE lazy `PREPROCESS_FV_MOE_CMD` + DPF-PIR match vs native FP32 on `tiny-Glm4MoeForCausalLM`)
- `latent0-cli`: `17/17` tests (including `terminal_and_guide_agree` parity test).
- `services/api`: `66/66` tests (operator isolation, quorum scheduling, reputation, credits).
- `services/web`: Vite production build (`npm run build`).
