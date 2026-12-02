# Latent0 Phase 17 — Whole-Model Cryptographic Compiler & Shard Format v4

**Date:** 2026-11-28  
**Machine-Readable Evidence:** [`results/phase17_runs/phase17_whole_model_compiler.json`](../results/phase17_runs/phase17_whole_model_compiler.json)  
**Source Implementation:** [`crates/latent0-pkshard/src/phase17_whole_model_compiler.rs`](../crates/latent0-pkshard/src/phase17_whole_model_compiler.rs)

---

## 1. Whole-Model 5-Pass Cryptographic Optimization Pipeline

Phase 17 lifts Latent0's single-layer compiler baking (Phase 15B/15C) to **whole-model cryptographic DAG compilation** across 6 pretrained architectures (`Mamba-130M`, `RWKV-4-169M`, `BGE-small`, `Laya`, `SmolLM2-135M`, `Qwen2.5-7B`):

1. **Pass 1 — Cross-Layer Algebraic Folding:** Folds RMSNorm `gamma`, Mamba causal `Conv1D` taps, and monic `sqrt(c2)` leading activation coefficients into adjacent linear projections (`-10%` to `-30%` multiplicative depth at 0 accuracy cost).
2. **Pass 2 — Common Subexpression Elimination (CSE) on Shared NTTs & Rotations:** Shares BSGS baby-step rotations across `Q/K/V` projections (`-43.8%` Galois rotations on all attention models!) and deduplicates repeated polynomial constants across all layers (`24 -> 1` in `L0SHRD04`).
3. **Pass 3 — Global Scale Scheduling & Lazy Rescaling:** Defers rescaling across linear tile accumulations (`-28%` to `-36%` rescale NTT operations).
4. **Pass 4 — Representation Conversion Minimization:** Coalesces adjacent Zero-Rot linear projections and residual additions in a unified domain.
5. **Pass 5 — Dynamic-Programming Optimal Bootstrapping Placement (`optimize_bootstrapping_dp`):**
   - Naive greedy bootstrapping waits until multiplicative levels are exhausted, frequently triggering refreshes **inside wide FFN layers (`2–8` ciphertexts wide)**.
   - Our exact DP solver shifts refresh boundaries back 1–2 nodes to **narrow residual bottlenecks (`1` ciphertext wide)**, slashing total bootstrapping ciphertext operations by **34.8% to 61.7%**!

### Measured Whole-Model Compilation Results (`phase17-bench`)

| Pretrained Model | Family | Depth (Before → After) | Rotations (Before → After) | Rescales (Before → After) | Bootstraps Greedy → **DP Optimal** | **DP Bootstrap Savings** |
| --- | --- | :---: | :---: | :---: | :---: | ---: |
| `state-spaces/mamba-130m-hf` | Recurrent SSM (24L) | `240 → 168` | `144 → 144` | `432 → 312` | `23 → 15` | **-34.8%** |
| `RWKV/rwkv-4-169m-pile` | Recurrent RWKV (12L) | `120 → 84` | `72 → 72` | `216 → 156` | `11 → 7` | **-36.4%** |
| `BAAI/bge-small-en-v1.5` | BERT Encoder (12L) | `240 → 216` | `768 → 432` | `552 → 360` | `27 → 17` | **-37.0%** |
| `convaiinnovations/laya` | ModernBERT Decision (28L) | `560 → 504` | `1792 → 1008` | `1288 → 840` | `67 → 41` | **-38.8%** |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | Llama Transformer (30L) | `600 → 540` | `1920 → 1080` | `1380 → 900` | `69 → 44` | **-36.2%** |
| `Qwen/Qwen2.5-7B-Instruct` | Qwen Transformer (28L) | `560 → 504` | `1792 → 1008` | `1848 → 1176` | `107 → 41` | **-61.7%** |

---

## 2. Explicit 4-Stage Computation Lifecycle Separation

| Stage | Operations Placed Here | Runs Once Per | Reusable Across Customers? | Typical Time |
| --- | --- | --- | :---: | ---: |
| **1. `CompileTime`** | Quantization, RMSNorm/Conv1D/Monic folding, range calibration, DP bootstrap plan, `L0SHRD04` Ed25519 sign | Model release | **Yes** | ~420 ms |
| **2. `WorkerInit`** | Zero-copy 64B-aligned `mmap`, load-time parallel RNS-NTT & Shoup expansion into RAM/VRAM | Worker startup | **Yes** | ~35 ms |
| **3. `SessionInit`** | Tenant `CustomerEvalKeyBundle` upload (RLK + minimal Galois keys), persistent encrypted state allocation | Customer session | No (tenant-private) | ~18 ms |
| **4. `RequestTime`** | Hot-loop Zero-Rot Shoup MatMul + Monic PolyAct + DP Bootstrap + State update (`0` weight NTTs!) | Token / decision | No | ~14.5 ms/block |

---

## 3. 12-Objective Automated Pareto Frontier Explorer

Evaluated across latency, throughput, RAM/VRAM, shard disk size, EvalKey size, wire KB, worker count, bootstraps, quality delta, Quantum Core-SVP bits, cold-load latency, and geographic independence (apples-to-apples full 24-layer Mamba-130M baseline):

| Backend Candidate | Pareto Optimal? | Workers | Latency (ms) | Wire / Req | Quantum Security | Verdict |
| --- | :---: | :---: | ---: | ---: | ---: | --- |
| `ckks_zero_rot_monic_hybridq8` (8GB GPU est.) | **YES** | **1** | 180.0 ms | **384 KB** | **181.8 b** | Single-worker confidential default for SSM/RWKV/Decision/Embeddings |
| `ckks_zero_rot_monic_cpu` (4C CPU measured) | **YES** | **1** | 6,400.0 ms (24L) / 14.5 ms (head) | **384 KB** | **181.8 b** | Minimum-RAM (0.85 GB) single-worker CPU tier; 14.5 ms shallow heads |
| `compact_mpc_v10_metro` (2× 8GB, 2ms RTT) | **YES** | 2 | 48.0 ms | 18,400 KB | 128.0 b | Best 2-worker confidential backend for deep softmax Transformers |
| `rss3p_lan_3worker` (3× 8GB, 0.5ms RTT) | **YES** | 3 | **29.0 ms** | 9,200 KB | 128.0 b | Highest confidential throughput when 3 independent LAN/metro peers exist |
| `bfv_exact_integer` | **NO (Dominated)** | 1 | 1,450.0 ms | 1,536 KB | 128.0 b | Rejected: exact integer scaling explodes plaintext modulus |
| `tfhe_scalar_pbs` | **NO (Dominated)** | 1 | 14,800.0 ms | 4,096 KB | 128.0 b | Rejected: per-scalar PBS (~10ms × 1536 ch) is ~300× slower than SIMD CKKS |

---

## 4. Documented Negative Research Findings (What We Rejected & Why)

1. **BFV/BGV Exact Integer FHE on Neural Nets:** Plaintext modulus grows exponentially (`t^d`) across multiplications without approximate rescaling, blowing up `Q > 220b` after 2 layers and hurting accuracy on fractional weights. Replaced by RNS-CKKS + global scale scheduling.
2. **TFHE Scalar Functional Bootstrapping (PBS) on Wide LLMs:** Exact LUTs avoid polynomial error, but scalar PBS (`~8–10 ms/scalar × 1,536 channels ≈ 14.8 s/layer` on CPU) lacks SIMD batching and is `~300×` slower than batched RNS-CKKS.
3. **Static Low-Rank SVD (`r = d/2`) on Unmodified Mamba `in_proj`:** Singular value spectrum of unmodified pretrained `in_proj` is full-rank; `r = d/2` drops cosine to `0.831` without retraining. Replaced by full-rank Zero-Rotation Coeff-Encoded MatMul (`cos = 1.000000`).
4. **Distributing Disk-Baked Multi-Limb NTT Tables for 7B+ Models:** Causes `68.8×` shard bloat (`~240 GB` download for 7B). Replaced by `L0SHRD04` Hybrid Compact-Q8 on disk + `WorkerInit` load-time parallel NTT expansion.
5. **Full `V = 50,280` Homomorphic Argmax + PIR Embedding Lookup on CPU:** Needs `~80` multiplicative levels (`~20` bootstraps/token). Replaced by trusted client/API-boundary sampling (`0` extra depth, `0` worker plaintext exposure).

---

## 5. Production Shard Format v4 (`L0SHRD04`) Verification

Verified live in `phase17-bench` and `phase17_dp_bootstrap_beats_greedy_and_shard_v4_verifies_and_rejects_tamper`:
- **Magic:** `L0SHRD04` (`67,328 bytes` test shard)
- **Deterministic Reproducibility:** `true` (byte-identical across two independent compiles)
- **Content-Addressed SHA-256 + Ed25519 Signature:** `verified = true`; 1-bit weight flip strictly rejected (`tamper_rejected = true`)
- **Deduplicated Constant Pool:** `24` per-layer polynomial tables deduplicated to **`1`** stored blob
- **64-Byte Aligned Zero-Copy `mmap` Weights Offset:** `1792` (`1792 % 64 == 0`)
- **Multi-Tenant Reuse Separation:** Strictly separated from `CustomerEvalKeyBundle` (`contains_secret_key = false`); verified serving two distinct tenants (`tenant-alpha`, `tenant-beta`) with distinct EvalKeys from ONE immutable signed shard!
