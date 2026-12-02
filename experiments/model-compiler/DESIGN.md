# Architecture & Design: Weight-Aware Model Compiler & `.latent` Executable Format

## 1. System Architecture

The experimental workspace is structured as three isolated Rust crates under `experiments/model-compiler/`:

1. **`model-compiler` (`compiler/`)**:
   - `weights.rs` — Zero-copy `memmap2` reader for HuggingFace `safetensors` (BF16/FP16/FP32), canonical symmetric per-32 `Q4_0` quantizer, matched-marginal i.i.d. synthetic random control generator, Latent0 `Q4Matrix` (`q4_g32`) adapter, and SHA-256 provenance hashing.
   - `analyzer.rs` — Information-theoretic, repetition, row/cross-layer/MoE cosine similarity, randomized SVD spectrum (Halko-Martinsson-Tropp + Jacobi), and lossless codec (`deflate`, `zstd`, bitplane-split, BF16 exponent-split) analyzer.
   - `exp_a_arith.rs` — Arithmetic DAG IR (`LoadInput`, `Add`, `Sub`, `Neg`, `ShiftLeft`, `MulConst`, `Lookup`, `Fma`, `StoreOutput`), Canonical Signed Digit (CSD) shift-add decomposition, greedy cross-row signed-pair Common Subexpression Elimination (CSE), exact integer basis-vector validator, and C/AVX2 code generator.
   - `exp_b_dict.rs` — Exact `d=2` and `d=4` dictionaries, Huffman coding audit, and approximate vector quantization (`1×8` Ditto/PQ style, `2×4` AVX2 `vpshufb`-native additive codebook, and `2×8` AQLM-style residual K-means).
   - `exp_c_bitplane.rs` — Two's-complement bitplane compiler (`q = u_0 + 2u_1 + 4u_2 - 8u_3`, zero bias correction) tiling 32 output rows × 8 four-column groups per 32-col block, for `b ∈ {2, 3, 4}` bits plus an exact finite-field (`F_P`, `P = 2^61 - 1`) Four-Russians representation for Latent0 `Q4Matrix`.
   - `exp_d_factor.rs` — Randomized SVD low-rank factorization with scale-balanced `Q4_0` quantized factors (`A × B`), Sparse CSR + Low-Rank residuals, and 32-expert MoE shared-base + delta decomposition.
   - `exp_e_superopt.rs` — Exact length-limited (≤ 8-bit) canonical Huffman Q4 encoder, row-chunked Zstd Q4 encoder, and empirical hardware-measured multi-objective superoptimizer (`ExactFast`, `FastLut`, `ExactCompact`, `BalancedHybrid`).
   - `format.rs` — Versioned `.latent` package writer/reader with SHA-256 integrity digests and self-contained native executable bundler (`L0BUNDLE`).

2. **`model-runtime` (`runtime/`)**:
   - `baselines.rs` — 6 reference kernels: Scalar FP32, AVX2+FMA FP32 (4-row unrolled), Scalar Q4_0, AVX2 `Q4_0 × F32`, faithful llama.cpp-style AVX2 `Q4_0 × Q8_0` (`_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`, including dynamic Q8_0 activation quantization on every call), and existing `latent0_kernel::Q4Matrix::apply`.
   - `exec_a.rs`..`exec_e.rs` — Dedicated executors for every experimental backend, including `dlopen` loading of `clang -O2 -march=native -shared -fPIC` compiled `.so` libraries and unified heterogeneous `CompiledMatrix` dispatch.
   - `llm.rs` — Complete SmolLM2-135M Llama transformer engine (RMSNorm, RoPE, GQA 9/3 heads, SwiGLU, KV-cache, tied embeddings decoded directly from whichever backend stores `lm_head`, real activation capture, held-out perplexity evaluator, and loopback-only `127.0.0.1` OpenAI-compatible HTTP server).

3. **`model-benchmarks` (`benchmarks/`)**:
   - `latent-bench` — Automated benchmark suite for §§3–13.
   - `latent-compile` — User-facing CLI (`inspect`, `compile`, `--bundle-exe`).
   - `latent-run` — Lightweight standalone runtime binary (`--prompt`, `serve`, `inspect`) that also serves as the host binary for self-contained bundled executables.

---

## 2. Key Mathematical & Microarchitectural Designs

### 2.1 Zero-Bias Two's-Complement Bitplane `vpshufb` Layout (Experiment C)
For any signed $b$-bit weight $q \in [-2^{b-1}, 2^{b-1}-1]$:
$$q = \sum_{p=0}^{b-2} 2^p u_p - 2^{b-1} u_{b-1}, \quad u_p \in \{0, 1\}.$$
Grouping 4 consecutive columns forms a 4-bit mask $m \in [0, 15]$. Packing two consecutive 4-column groups into the low and high nibbles of a byte across 32 consecutive output rows gives a 32-byte vector (`256` 1-bit weights per `vmovdqu` load).
- **Exact `i16` LUT (`bp4_avx2_i16_exact`)**: Splits each 16-entry `i16` subset-sum table (`|S| ≤ 4 × 127 = 508`) into `lut_lo[16]` and `lut_hi[16]`. Two `_mm256_shuffle_epi8` + `_mm256_unpacklo/hi_epi8` reconstruct exact 16-bit sums for 32 rows at once, accumulating across 8 groups in `i16` (`|sum| ≤ 4064`) before shifting bitplanes in `i32` — **100% bit-identical to `Q4_0 × Q8_0`**.
- **T-MAC Fast `i8` LUT (`bp4_tmac_i8_avx2`)**: Scales the 8×16 subset sums per 32-col block into `i8` (`[-127, 127]`). Across all 8 groups and all 4 bitplanes, max magnitude is $(1+2+4+8)\times 8 \times 127 = 15,240 < 32,767 = \texttt{i16::MAX}$, guaranteeing **zero `i16` overflow** while keeping the entire 32-col block inside 16-lane `i16` AVX2 registers!

### 2.2 Latent Executable Format (`.latent`, Version 1)
```text
+-------------------------------------------------------------------+
| Magic: "LATENT01" (8 B) | Version: u32 LE (4 B)                   |
+-------------------------------------------------------------------+
| ManifestLen: u32 LE (4 B) | Manifest JSON (UTF-8)                 |
|   - ModelArchMeta (model_id, source_sha256, dims, RoPE, eps)      |
|   - HardwareReqs (arch, required_features, compile_profile)       |
|   - MemoryPlan (weight_bytes, kv_per_tok, max_scratch, peak_rss)  |
|   - backend_counts & TensorEntry[] (name, kind, shape, off, sha)  |
+-------------------------------------------------------------------+
| TokenizerLen: u32 LE (4 B) | tokenizer.json bytes                 |
+-------------------------------------------------------------------+
| 64-byte Cache-Line Aligned Heterogeneous Tensor Sections          |
|   (Q4Interleaved | BitplaneExact | BitplaneTmac | LowRankQ4 | F32)|
+-------------------------------------------------------------------+
| Package Integrity Digest: SHA-256 over all preceding bytes (32 B) |
+-------------------------------------------------------------------+
```
For standalone single-file deployment (`./compiled-smollm2`), the bundler appends `[.latent payload][payload_len: u64 LE]["L0BUNDLE": 8 B]` to the `latent-run` binary. On startup, `latent-run` inspects its own trailing 16 bytes; if `L0BUNDLE` is present, it verifies the SHA-256 digest and runs directly without external model files.

---

## 3. Future Latent0 Network Integration (§16)

> **Scope note:** No production network or cloud integration was modified tonight. This section documents how the validated primitives should integrate into Latent0's existing registry, worker, and coordinator infrastructure.

### 3.1 Granular Distributable Packages
Rather than shipping only whole models, `.latent` manifests generalize naturally to Latent0's existing sharded execution model (`crates/latent0-registry`, `crates/latent0-worker`):
- **Whole-model packages** (`.latent` + optional standalone binary) for local edge execution (`latent0 run --local`).
- **Contiguous transformer-stage packages** (`layers [s..e)`), replacing homogeneous `q4_g32` shard blobs with per-tensor backend descriptors (`Q4_Packed4x32`, `Bitplane4_AVX2`, `Bitplane4_NEON`, `LowRank_Q4`).
- **Individual MoE expert packages**: each expert `e` in a layer is an independently addressable tensor bundle (`sha256(expert_payload)`), enabling demand-paged caching of hot experts across contributor workers.
- **Cold-transfer entropy wrapper**: Because lossless `Zstd` / canonical `Huffman` shrinks exact Q4 weights by **8–13%** (and BF16 by **29%**) with zero accuracy loss, artifacts should be **entropy-compressed on the CDN (`gs://registry.latent0.com`)** and decompressed once during shard download into the worker's content-addressed disk cache (`crates/latent0-worker/src/cache.rs`), rather than decompressed per token.

### 3.2 Hardware-Specific Variants & Worker Discovery
Our experiments prove that optimal kernel layout depends strictly on **CPU ISA + cache geometry + matrix aspect ratio $M/K$**:
- **Manifest variant matrix**: A signed model manifest (`crates/latent0-registry`) publishes content-addressed artifact entries keyed by `(stage_id, target_isa)` — e.g.:
  - `x86_64-avx2` (bitplane `vpshufb` for tall matrices $M \ge 1024$, `Q4_0 × Q8_0` for small-$M$ matrices),
  - `x86_64-avx512-vnni` (`vpdpbusd` / `vpdpwssd` packed panels where VNNI dominates `vpshufb`),
  - `aarch64-neon` (`tbl` 16-byte lookup instructions, where T-MAC bitplanes shine even more strongly),
  - `portable-f32` / `wasm-simd128` fallback.
- **Worker capability advertisement**: Extend the worker `HELLO` handshake (`crates/latent0-worker`) with `(arch, isa_flags, l1d_kib, l2_kib, ram_budget_bytes)`. The coordinator / scheduler selects the best verified variant the worker supports; workers cache by content SHA-256 and reuse existing LRU eviction.

### 3.3 Security & Sandboxing: Never Trust Signed Native Code
**Critical invariant:** *Signed native machine code is NOT inherently safe to execute.* A compromised signing key, compiler bug, or supply-chain defect in a downloadable `.so` / ELF kernel would yield arbitrary RCE on contributor machines.
1. **Prefer data-only compiled layouts over untrusted native code**: Our empirical results show that **compiled data layouts** (`BitplaneMatrix`, `Q4Interleaved`, `LowRankQ4`) executed by the **audited, statically linked Latent0 runtime binary** outperform generated straight-line `.so` machine code by `2×` anyway while having **zero arbitrary-code-execution surface**!
2. **If custom JIT / native kernels are ever distributed**:
   - Execute only inside a strict **WebAssembly (`wasmtime`/`v8`) SIMD128 sandbox** or an OS-enforced **seccomp-bpf + user-namespace + read-only mmap + no-network** worker subprocess with strict memory/CPU cgroups (`RLIMIT_AS`, `RLIMIT_CPU`).
   - Verify Ed25519 manifest signatures (`crates/latent0-registry`) AND per-section SHA-256 hashes before mapping, and treat signature verification as *provenance*, never as a replacement for OS/WASM isolation.

### 3.4 Pool, Credit, and Secret-Shared (`F_P`) Verification Integration
- **Exactness & Freivalds compatibility**:
  - In **public-weight local/plaintext tier**: `bp4_avx2_i16_exact` and `q4_0_q8_0_avx2` are exact to `Q4_0` and drop cleanly into local inference & speculative-drafting nodes.
  - In **Latent0's private secret-shared `F_P` tier (`P = 2^61 - 1`)**: We proved in Experiment C (`bp4_exact_fp`) that Four-Russians bitplane decomposition is **100% bit-identical mod `P`** to `latent0_kernel::Q4Matrix::apply`, preserving Shamir sharing, compact replies, and Freivalds receipts with zero protocol changes. However, because our scalar `i128` Four-Russians loop ran at `0.32×–0.85×` the speed of Latent0's existing 5-limb AVX2 `vpmaddwd` kernel (`q4.rs`), Latent0 should **keep `Q4Matrix` 5-limb AVX2/AVX-512 VNNI for the secret-shared `F_P` tier** unless a vectorized 5-limb `vpshufb` bitplane variant is proven faster on 1–2 bit weights.
- **Credit accounting**: Heterogeneous representations change FLOPs and bytes per layer (e.g., `LowRankQ4` or 3-bit MLPs do less work than full Q4). Contributor credits (`docs/CREDITS_AND_SDK.md`) must remain tied to **verified signed receipts** (`crates/latent0-verify`) weighted by the manifest's declared normalized compute units rather than raw parameter count.


---

# Phase 2 Compiler & Runtime Architecture (`.latent` v2)

## 1. End-to-End Phase 2 Compilation Pipeline

```text
HF Safetensors + 12-Domain Disjoint Calibration Corpus (1,126 tokens)
  │
  ▼  [Track B] Tied-Head QuaRot Basis Transform (compiler/src/basis.rs)
  │   - R_1 = (DCT_m ⊗ H_{p2}) * diag(s) folded offline into all 30 layers
  │   - R_4 = H_blk * diag(s_down) folded into down_proj (+ online FWHT < 1.5 us)
  │   - embed_tokens, lm_head, final_norm remain UNROTATED & 100% TIED!
  │   - Runtime applies FastResidualRotation R (<1us) after embed and R^T (<1us) before final_norm
  ▼  [Track A] Multi-Domain Hessian & Cholesky-GPTQ (compiler/src/gptq.rs, calib_runner.rs)
  │   - Collects exact H = (2/N) X X^T across 12 domains (damp = 0.05)
  │   - Quantizes into TwosComplement 4-bit or BalancedOdd 2/3-bit bitplanes + optional SpQR CSR
  │   - Activation-whitened SVD-LLM (compiler/src/svdllm.rs) for eligible early attention matrices
  ▼  [Track C] Per-Tensor Fisher-KL Sensitivity & Convex Staircase Allocator
  │   - Computes strictly positive Fisher-KL KL(p_b4 || p_cand) on calibration-validation slice
  │   - Allocates b4 ↔ b3 in [3.5, 4.5] layer bpw, then b3 ↔ b2 in [2.5, 3.5] (avoids 4->2 compounding)
  ▼  [Track H / §15] Content-Addressed Compile Cache & .latent v2 Serialization
      - Keys artifacts in artifacts/compile_cache.json by SHA256(model | hw_isa | calib | profile)
      - Emits aligned .latent v2 package (magic LATENT01, version 2, residual_rot_seed, CalibBitplane,
        Q8_0, down_hadamard_signs, trailing SHA-256) and optionally bundles L0BUNDLE standalone binary
```

## 2. Zero-Allocation Fused Runtime (`runtime/src/fast_kernels.rs`, `fast_llm.rs`)

- **`DecodeWorkspace` + `PreparedAct`:** Zero heap allocations inside `forward_token`. Each RMSNorm output is quantized once into `Q8_0`, and exact `i16` split lo/hi 16-byte `vpshufb` LUTs are built with pure integer additions (zero float division!) and reused across `Q/K/V` (3×) and `Gate/Up` (2×).
- **Fused Parallel Dispatch:** `exec_fused_qkv` runs Q, K, and V under a single Rayon parallel barrier; `exec_fused_gate_up_swiglu` computes `gate[r]`, `up[r]`, and `silu(gate[r]) * up[r]` tile-by-tile in L1 cache.
- **Loop-Interchanged Exact `i16` Bitplane Kernel (`exec_calib_bp_exact_tile`):** Iterates group-pair `gp in 0..4` *outside* bitplane `p in 0..bits`, reloading LUT registers 4× less often. Supports `BalancedOdd` (`{-7,-5,-3,-1,+1,+3,+5,+7}`) via `2 * sum_bp - (2^b - 1) * q8_blk_sums[blk]` with zero extra memory traffic.
- **Physical-Core Thread Policy:** Defaults `latent-run` to `logical_cpus / 2` (4 physical cores on 4C/8T Kaby Lake), avoiding the 11–18% hyperthreading L1/L2 thrashing penalty measured in Track E.
- **Loopback HTTP + Real SSE Streaming:** `serve_fast_local_http` enforces loopback-only binding (`127.0.0.1` / `localhost` / `::1`) and streams token-by-token OpenAI `chat.completion.chunk` SSE events when `stream: true`.
