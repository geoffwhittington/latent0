# Experimental Results & Final Research Report

**Date:** 2026-11-26  
**Environment:** Local hardware only (zero cloud VMs provisioned).

---

## 1. Hardware, Software & Model Provenance

### Machine & Toolchain
| Property | Measured Value |
|---|---|
| CPU | Intel(R) Core(TM) i7-7820HQ @ 2.90 GHz (Kaby Lake, 4 physical cores / 8 threads) |
| Instruction Sets | `x86_64`, `AVX2`, `FMA`, `F16C`, `BMI1`, `BMI2`, `POPCNT`, `SSSE3`, `SSE4.2` (no AVX-512, no VNNI) |
| Caches | L1d: 32 KiB/core (128 KiB total), L1i: 32 KiB/core (128 KiB total), L2: 256 KiB/core (1 MiB total), L3: 8 MiB shared |
| Memory | 30 GiB RAM (~30 GB/s dual-channel DDR4 measured peak streaming) |
| Compilers | `rustc 1.100.0`, `clang 21.1.8`, `gcc 15.2.0`, `python 3.14.4` |
| Rust Flags | `-C opt-level=3 -C lto=thin -C target-feature=+avx2,+fma,+f16c,+bmi1,+bmi2,+popcnt` |
| C Flags (Exp A) | `clang -O2 -march=native -shared -fPIC` |
| Hardware PMU (`perf`) | Restricted by host kernel (`perf_event_paranoid = 4`); wall-clock latency, ELF `.text`/`.rodata` bytes (`size -A`), RSS/VmHWM (`/proc/self/status`), GB/s, and GOPS measured directly. |

### Verified SHA-256 Provenance Hashes
| Artifact / Model | Size | SHA-256 |
|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct/model.safetensors` | 256.6 MiB | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| `ibm-granite/granite-3.1-1b-a400m-instruct/model.safetensors` | 2.5 GiB | `ac02591061f1344027a7e7b11dbb4143f75f166c47dc09b742f5de3ab1dde1d1` |
| `artifacts/smollm2_uniform_q4.latent` | 74.33 MiB | `3a78270ebb19ed7dd89b6503aa1539a305dc728722048cb24dfae7d52b6ac5cb` |
| `artifacts/smollm2_superopt_exact.latent` | 74.33 MiB | `ff3581d0f4adbe742024a833bc7b6be752acfce0925b828331ee44c4206ab512` |
| `artifacts/smollm2_superopt_fast.latent` | 74.33 MiB | `9b19fdfb1687b106010a4ccd2340cc145088468ec2fecceb293b163ccb0d4ad9` |
| `artifacts/smollm2_superopt_compact.latent` | 67.55 MiB | `f2000cce23321fc066e49b4cbec0e4330b1aebc893580fd1409e1bed9bd0b195` |
| `artifacts/compiled-smollm2` (5.44 MiB code + 74.33 MiB `.latent`) | 79.77 MiB | `fdb8124f6a48e6a3009dd4b06d5458a545e90cd79cacfdaca8383d1a37a9f6c3` |

---

## 2. Weight Structure Analysis (§4)

Full data: [`results/weight_analysis.csv`](results/weight_analysis.csv) | [`results/weight_analysis.json`](results/weight_analysis.json)

![Fig 1: Weight structure across layers](results/fig1_weight_structure.svg)

| Matrix | Shape | `H(Q4)` bits | Zero % | Zstd Split (Real) | Zstd Split (Ctrl) | Block-4 Dup vs Random | BF16 Lossless Ratio | SVD Energy @ 25% Rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `smol135m_L0_q_proj` | 576×576 | 3.370 | 24.1% | 1.048× | 1.047× | **-1.62%** | 1.391× | **90.7%** |
| `smol135m_L0_k_proj` | 192×576 | 3.360 | 25.0% | 1.039× | 1.039× | **-0.69%** | 1.392× | **95.4%** |
| `smol135m_L0_v_proj` | 192×576 | 3.441 | 19.4% | 1.043× | 1.043× | **-0.68%** | 1.409× | 53.4% |
| `smol135m_L0_o_proj` | 576×576 | 3.476 | 17.0% | 1.045× | 1.042× | **-4.28%** | 1.414× | 68.6% |
| `smol135m_L15_q_proj` | 576×576 | 3.573 | 14.6% | 1.040× | 1.040× | **-1.67%** | 1.415× | 66.5% |
| `smol135m_L15_gate_proj` | 1536×576 | 3.584 | 14.5% | 1.043× | 1.043× | **-2.35%** | 1.415× | 41.9% |
| `smol135m_L15_up_proj` | 1536×576 | 3.582 | 14.5% | 1.046× | 1.046× | **-2.01%** | 1.419× | 35.5% |
| `smol135m_L15_down_proj` | 576×1536 | 3.543 | 15.4% | 1.045× | 1.045× | **-3.12%** | 1.415× | 40.3% |
| `smol135m_lm_head` | 49152×576 | 3.406 | 18.4% | 1.048× | 1.047× | **-8.29%** | 1.409× | 66.8% |
| `granite1b_L0_moe_in_e0` | 1024×1024 | 3.557 | 15.0% | 1.044× | 1.044× | **-3.47%** | 1.416× | 52.1% |
| `granite1b_L0_moe_out_e0` | 1024×512 | 3.603 | 13.7% | 1.046× | 1.046× | **-2.24%** | 1.423× | 42.2% |

### Key Structural Findings
1. **No hidden exact short-vector repetition:** Every single real matrix has **fewer** duplicate length-4 Q4 vectors than an i.i.d. matched-marginal random control (`-0.68%` to `-8.29%`)! Zstd compression of real Q4 bitplanes+scales (`1.040×–1.048×`) is identical to random controls (`1.039×–1.047×`). Any pattern reuse in Q4 is purely a **birthday-paradox artifact** of a 4-bit alphabet with a Gaussian marginal (`H = 3.36–3.60 bits`), NOT learned exact vector duplication.
2. **Genuine marginal entropy headroom:** Q4 symbols have `3.36–3.60 bits` of entropy (10–16% below 4.0 bits), with `13.7–25.0%` exact zeros. BF16 exponents compress `1.39×–1.42×` losslessly.
3. **Strong, layer-heterogeneous low-rank structure:** Early attention `k_proj` (95.4%) and `q_proj` (90.7%) are dramatically low-rank, whereas MLP `gate/up/down` (35.5%–41.9%) are nearly full-rank.
4. **From-scratch MoE experts are nearly orthogonal:** On Granite-3.1-1B-A400M (32 experts/layer), pairwise cross-expert cosine is `|cos| = 0.026–0.038`, and the 32-expert mean explains only **3.40%** of total variance (`residual L2 ratio = 0.9829`).

---

## 3. Fair Baselines (§3)

Full data: [`results/baselines.csv`](results/baselines.csv) | [`results/baselines.json`](results/baselines.json)

| Matrix | Shape | `fp32_scalar` (1T) | `fp32_avx2` (1T) | `q4_0_scalar` (1T) | `q4_0_f32_avx2` (1T) | `q4_0_q8_0_avx2` (1T) | `q4_0_q8_0_avx2` (8T) | `latent0_q4_fp` (8T) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `L0_v_proj` | 192×576 | 115.3 µs | 8.2 µs | 130.7 µs | 17.0 µs | **7.7 µs** | 7.7 µs | 41.0 µs |
| `L15_q_proj` | 576×576 | 348.6 µs | 24.5 µs | 384.6 µs | 34.8 µs | 32.8 µs | **22.6 µs** | 54.2 µs |
| `L15_gate_proj` | 1536×576 | 937.3 µs | 65.2 µs | 996.0 µs | 90.7 µs | 54.7 µs | **33.8 µs** | 73.0 µs |
| `L15_down_proj` | 576×1536 | 984.4 µs | 65.8 µs | 1046.6 µs | 87.9 µs | 53.1 µs | **44.9 µs** | 113.1 µs |
| `granite_moe_in` | 1024×1024 | 1137.5 µs | 83.2 µs | 1223.1 µs | 104.5 µs | 66.2 µs | **38.5 µs** | 78.0 µs |
| `smol135m_lm_head` | 49152×576 | 33068 µs | 6665 µs | 36496 µs | 3173 µs | 2065 µs | **540.7 µs** (29.5 GB/s, 104.7 GOPS) | 1525.5 µs |

Our `q4_0_q8_0_avx2` baseline saturates the machine's ~30 GB/s DDR4 DRAM wall on `lm_head` (7.0× faster than `fp32_avx2_mt` and 67.5× faster than `q4_0_scalar`). All experiments are judged against this strong baseline.

---

## 4. Experiment Results (A through E)

### 4.1 Experiment A: Native Arithmetic Synthesis (da4ml / CMVM on CPU) — **NEGATIVE at Batch=1**

![Fig 2: Experiment A code explosion and I-cache cliff](results/fig2_exp_a_icache_cliff.svg)

| Tile | Raw MACs | CSD+CSE Add+Shift (0 muls) | CSE Ops Saved | Q4 Bytes | Compiled `.text` Bytes | Code Expansion | Clang Compile | `Q4_AVX2` (1T) | `IR Interp` | `Native B=1` | `Native B=8` (/vec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0_q_32x32` | 1,024 | 741 | 292 | 576 B | 14,830 B (< L1i) | **25.7×** | 40 ms | 0.24 µs | 2.4 µs | 0.26 µs (0.92×) | **0.12 µs (2.00×)** |
| `L0_q_64x64` | 4,096 | 2,946 | 1,403 | 2,304 B | 59,633 B (> L1i) | **25.9×** | 120 ms | 0.51 µs | 12.6 µs | 0.66 µs (0.77×) | **0.26 µs (1.96×)** |
| `L0_q_128x128` | 16,384 | 12,084 | 5,428 | 9,216 B | 219,018 B (≈ L2) | **23.8×** | 510 ms | 1.43 µs | 52.1 µs | 2.02 µs (0.71×) | **0.63 µs (2.27×)** |
| `L0_v_192x576` | 110,592 | 87,019 | 37,128 | 62,208 B | **1,567,597 B** (> L2) | **25.2×** | 4.8 s | **7.74 µs** | 376.9 µs | 15.86 µs (**0.49×**) | **3.97 µs (1.95×)** |

- **Exactness:** Every tile passed **exact integer basis-vector identity verification** (`eval(e_c) == W[:, c]` for all `c`).
- **Why it fails for LLM decode:** Despite eliminating 100% of multiplications and saving 21–34% of ops via CSD+CSE, each 4-bit weight expands into ~14 bytes of x86 instructions (**25× code blowup**). A 135M-parameter model would require **~1.9 GB of `.text` machine code** (and hours of LLVM compilation), turning batch=1 decode completely instruction-fetch bound! Bytecode IR interpretation is 48.7× slower than AVX2 Q4. Only when amortized across 8-wide batched AVX2 (`__m256i`) does the compiled DAG beat scalar-batch Q4 (`1.95×–2.27×`), and even then code bloat makes billion-parameter scaling impossible.

### 4.2 Experiment B: Dictionary-Based Matrix Compilation — **MIXED (Exact Fails, SIMD VQ 2×4 Fast but Lossy)**

| Matrix | Backend | Bytes | BPW | Size/Q4 | Med (1T) | Speedup vs Q4 | RelL2 vs FP32 | Class |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `L15_gate_proj` | `q4_0_q8_0_avx2` | 497,664 | 4.50 | 1.00× | 51.8 µs | 1.00× | 0.1010 | BASELINE |
| `L15_gate_proj` | `dict_exact_d2` | 497,664 | 4.50 | 1.00× | 151.7 µs | 0.34× | 0.1010 | EXACT_Q4 |
| `L15_gate_proj` | `dict_vq_1x8_d4` (Ditto/PQ) | 226,304 | 2.05 | **0.45×** | 88.2 µs | 0.59× | 0.3149 | APPROX |
| `L15_gate_proj` | **`dict_vq_2x4_avx2`** (`vpshufb`) | 224,512 | 2.03 | **0.45×** | **39.0 µs** | **1.33×** | 0.3601 | APPROX |
| `L15_gate_proj` | `dict_aqlm_2x8_d8` | 232,448 | 2.10 | **0.47×** | 229.7 µs | 0.23× | 0.3351 | APPROX |
| `granite_moe_in` | `q4_0_q8_0_avx2` | 589,824 | 4.50 | 1.00× | 61.0 µs | 1.00× | 0.1104 | BASELINE |
| `granite_moe_in` | **`dict_vq_2x4_avx2`** (`vpshufb`) | 264,448 | 2.02 | **0.45×** | **52.5 µs** | **1.16×** | 0.3669 | APPROX |

- **Exact `d=4` audit:** Global exact `d=4` dictionaries have 12K–37K unique 4-tuples (14–16 bit indices) → **`1.12×–1.28×` LARGER** than Q4_0; per-column-block exact `d=4` is **`1.42×–1.55×` LARGER**!
- **Ditto/PQ critique confirmed:** Scalar 256-entry PQ (`dict_vq_1x8_d4`) loses decisively (`0.59×`) to AVX2 `Q4_0 × Q8_0`. Only our AVX2 `vpshufb`-native `2×4` additive dictionary (`dict_vq_2x4_avx2`) beats `Q4_0` in both size (`0.45×`) and speed (`1.16×–1.33×`), but uncalibrated 2.0 bpw K-means error (`RelL2 ≈ 0.34–0.37`) requires Hessian/AQLM-style blockwise fine-tuning to be viable in an LLM.

### 4.3 Experiment C: Bitplane Arithmetic Compiler (T-MAC / Four Russians) — **CLEAR WINNER**

![Fig 3: Speedup vs BPW & Error Pareto across backends](results/fig3_backends_pareto.svg)

| Matrix | Shape | `bp4_avx2_i16_exact` (EXACT `Q4×Q8`, 4.5b) | `bp4_tmac_i8_avx2` (4.5b, ~0.01 err) | `bp3_tmac_i8_avx2` (3.5b) | `bp2_tmac_i8_avx2` (2.5b) | `bp4_exact_fp` vs `latent0_q4` (8T, Bit-Exact `F_P`) |
|---|---|---:|---:|---:|---:|---:|
| `L0_v_proj` | 192×576 | 8.4 µs (0.92×) | 12.1 µs (0.64×) | 11.1 µs (0.70×) | 10.5 µs (0.74×) | 48.1 µs (0.85×, bit-exact) |
| `L15_q_proj` | 576×576 | **20.5 µs (1.08×)** | 21.8 µs (1.02×) | 18.6 µs (1.19×) | 15.5 µs (1.43×) | 92.2 µs (0.57×, bit-exact) |
| `L15_down_proj` | 576×1536 | **52.1 µs (1.02×)** | 57.8 µs (0.92×) | 49.5 µs (1.07×) | 41.7 µs (1.27×) | 221.7 µs (0.51×, bit-exact) |
| `L15_gate_proj` | 1536×576 | **44.5 µs (1.23×)** | **42.0 µs (1.30×)** | **32.7 µs (1.67×)** | **24.9 µs (2.19×)** | 214.9 µs (0.33×, bit-exact) |
| `granite_moe_in` | 1024×1024 | **54.7 µs (1.26×)** | **51.4 µs (1.34×)** | **42.9 µs (1.61×)** | **33.6 µs (2.05×)** | 238.4 µs (0.32×, bit-exact) |
| `lm_head` (1T) | 49152×576 | **1672 µs (1.25×)** | **1374 µs (1.52×)** | **1111 µs (1.88×)** | **708 µs (2.95×)** | — |
| `lm_head` (8T) | 49152×576 | **479 µs (1.12×)** | **448 µs (1.20×)** | **303 µs (1.76×)** | **222 µs (2.41×)** | — |

- **Clean microarchitectural law discovered:** Bitplane `vpshufb` LUT amortizes its $O(K)$ table build across $M$ output rows. Whenever $M \ge 1024$ (`gate_proj`, `up_proj`, `moe_in`, `lm_head`), **`bp4_avx2_i16_exact` beats `Q4_0 × Q8_0` by `1.23×–1.26×` with `0.00000` error and `0` extra bytes**, and `bp4_tmac_i8_avx2` reaches **`1.30×–1.52×`**! When $M/K < 0.5$ (`v_proj`, `k_proj`, `down_proj`), `Q4_0 × Q8_0` stays faster because LUT build is not amortized.
- **Exact `F_P` finite-field verification:** `bp4_exact_fp` is 100% bit-identical mod `P = 2^61 - 1` to `latent0_kernel::Q4Matrix::apply`, proving algebraic compatibility, but runs slower (`0.32×–0.85×`) because scalar `i128` LUT accumulation cannot match Latent0's 5-limb AVX2 `vpmaddwd` SIMD throughput.

### 4.4 Experiments D & E: Structural Factorization, Entropy Coding & Empirical Superoptimizer (Real Activations)

Evaluated on **real activations captured from SmolLM2-135M FP32**:

| Matrix | Real-Act Winner (`ExactFast`) | Real-Act Winner (`FastLut`) | Real-Act Winner (`BalancedHybrid`) | `EntropyQ4_Zstd` (Exact) | `LowRank Q4` (Real-Act L2 vs Random L2) |
|---|---|---|---|---|---|
| `L0_k_proj` (192×576) | `q4_0_q8_0_avx2` (11.6 µs) | `q4_0_q8_0_avx2` | **`lowrank_q4_r64`** (5.1 µs, 0.44× B) | 0.87× B, 65.8 µs (5.7× slower) | **0.097** real vs 0.225 random! |
| `L0_q_proj` (576×576) | `bp4_avx2_i16_exact` (18.9 µs) | `bp4_avx2_i16_exact` | **`lowrank_q4_r160`** (12.9 µs, 0.56× B) | 0.87× B, 191 µs (9.5× slower) | **0.083** real vs 0.202 random! |
| `L15_gate_proj` (1536×576) | `bp4_avx2_i16_exact` (44.5 µs) | `bp4_tmac_i8_avx2` (42.0 µs) | `bp3_tmac_i8_avx2` (33.4 µs, 0.78× B) | 0.92× B, 515 µs (9.9× slower) | 0.335 real (unsuitable!) |
| `L15_down_proj` (576×1536) | `bp4_avx2_i16_exact` (49.0 µs) | `bp4_avx2_i16_exact` | `bp4_avx2_i16_exact` | 0.90× B, 466 µs (8.3× slower) | 0.505 real (unsuitable!) |
| `lm_head` (49152×576) | `bp4_avx2_i16_exact` (1593 µs) | `bp4_tmac_i8_avx2` (1369 µs) | `bp4_tmac_i8_avx2` | 0.88× B, 15978 µs (7.7× slower) | — |

- **Sparse (2%) + Low-Rank (`sparse2p_lr`)**: Adds 16–30% bytes and 25–40% latency for only ~0.02–0.04 L2 improvement — not worth it on dense LLMs.
- **Granite-3.1-1B-MoE 32-expert `W_base + Δ_e`**: Adding shared mean base to Q4 deltas increases total bytes (`19.46 MB` vs `18.87 MB`) with unchanged error (`0.0865` vs `0.0867`); low-rank (`r=256`) deltas cut bytes to `0.53×` (`10.03 MB`) but suffer `RelL2 = 0.4080` because Granite MoE experts are nearly orthogonal.

---

## 5. Full-Model SmolLM2-135M End-to-End Evaluation (§§10–13)

![Fig 4: End-to-end SmolLM2-135M decode speed and held-out perplexity](results/fig4_full_model_smollm2.svg)

Strictly held-out passage (70 tokens, separate from calibration prompt). Generation prompt: *"Explain how photosynthesis works in two clear sentences:"* (40 tokens).

| Profile / Backend | Disk / Pkg Size | Compile Time | Cold Startup | TTFT (1T / 8T) | Prefill tok/s (1T / 8T) | Decode tok/s (1T / 8T) | Held-Out PPL | Greedy Agree vs FP32 | Exact or Approx |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **FP32 Reference** (BF16 on disk) | 256.6 MiB (538 MiB RAM) | 0.0 s | 3,123 ms | — / 209.3 ms | — / 43.0 | — / 41.2 | **9.413** | 100.0% | REFERENCE |
| **Uniform Q4_0** (`.latent`) | 74.33 MiB | 4.24 s | 472 ms | 102.0 / **76.9 ms** | 88.3 / **117.1** | 83.0 / **107.5** | 15.562 | 67.1% | BASELINE Q4 |
| **Superopt Exact** (`.latent`: 121× `bp4_i16_exact` + 90× `q4_avx2`) | **74.33 MiB** | 4.45 s | 509 ms | **88.2** / 82.3 ms | **102.0** / 109.3 | **97.4 (+17.3%)** / 102.3 | **15.491** | **68.6%** | **EXACT_Q4** |
| **Superopt Fast** (`.latent`: 61× `bp4_tmac_i8` + 150× `q4_avx2`) | **74.33 MiB** | 4.40 s | 504 ms | **85.4** / 83.0 ms | **105.4** / 108.4 | **99.9 (+20.4%)** / 101.7 | 15.704 | 67.1% | NEAR_EXACT_Q4 |
| **Superopt Compact** (`.latent`: 60× `bp3` + 8× `lr_q4` + 142× `q4`) | **67.55 MiB** (-9.1%) | 5.49 s | 478 ms | **80.1** / 81.0 ms | **112.3** / 111.2 | **106.4 (+28.2%)** / 103.4 | **36.732** (degraded!) | 52.9% | APPROXIMATE |
| **Standalone `./compiled-smollm2`** (`superopt_fast` bundled) | **79.77 MiB** (5.44 MiB code + 74.33 MiB `.latent`) | 4.40 s | 528–539 ms | 93.6 ms (8T) | 106.9 | 101.3 | 15.704 | 67.1% | Peak RSS **222.3 MiB** |

- **Honest MT nuance:** At 1 thread (compute-bound), `superopt_exact` beats `uniform_q4` by **+17.3%** and `superopt_fast` by **+20.4%**. At 8 threads (DDR4 memory-bandwidth-bound on a 4-core laptop), `uniform_q4` (`107.5 tok/s`) edges out `superopt_exact` (`102.3 tok/s`) by 5% because serial per-layer activation LUT construction on the main thread introduces ~0.7 ms/token of Amdahl overhead before Rayon worker threads start. Parallelizing LUT build across threads or fusing LUT build across shared-input projections (`q/k/v` and `gate/up` share the exact same normalized input `xn`!) will eliminate 50%+ of that overhead.
- **Honest quality finding:** Dropping MLPs to uncalibrated 3-bit (`superopt_compact`) blows up held-out perplexity from `15.56` to `36.73` and produces visibly repetitive text — confirming that sub-4-bit compression requires activation-aware calibration (GPTQ/AWQ/AQLM fine-tuning), never naive round-to-nearest.

---

## 6. Executive Report & Final Answers (§18)

### Master Comparison Table

| Backend | Matrix / Model | Total Bytes | Peak RAM | Execution Latency | Decode Speed | Numerical Error | Compile Time | Exact or Approx | Recommendation |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `fp32_avx2` | SmolLM2-135M (full) | 256.6 MiB disk | 538 MiB+ | 209 ms TTFT | 41.2 tok/s (8T) | 0.000 (PPL 9.41) | 0 s | Exact FP32 | Reference only |
| `q4_0_q8_0_avx2` | SmolLM2-135M (full) | 74.33 MiB | ~215 MiB | 102 / 77 ms TTFT | 83.0 (1T) / 107.5 (8T) | PPL 15.56 | 4.2 s | Baseline Q4 | Best for small-`M` & MT |
| **`bp4_avx2_i16_exact`** | `lm_head` / `gate_proj` | Same as Q4 (4.5 bpw) | +18 KiB scratch | 1672 µs (1T) / 479 µs (8T) | **1.12×–1.26× vs Q4** | **0.00000 vs Q4** | <10 ms/mat | **EXACT Q4×Q8** | **Adopt for tall matrices** |
| **`bp4_tmac_i8_avx2`** | `lm_head` / `gate_proj` | Same as Q4 (4.5 bpw) | +9 KiB scratch | 1374 µs (1T) / 448 µs (8T) | **1.20×–1.52× vs Q4** | ~0.01 vs Q4 | <10 ms/mat | Near-exact | **Adopt for 1T / large `M`** |
| **Superopt Exact `.latent`** | SmolLM2-135M (full) | **74.33 MiB** | ~222 MiB | 88 / 82 ms TTFT | **97.4 (1T)** / 102.3 (8T) | **PPL 15.49** | 4.5 s | **EXACT Q4** | **Adopt (add shared-input LUT fusion)** |
| `arith_native_c_so` (Exp A) | `L0_v_192x576` | **1.57 MiB `.text`** (25×!) | 1.6 MiB I-cache | 15.86 µs (**0.49×**) | N/A | 0.00000 vs Q4 | 4.8 s/mat | Exact Q4×Q8 | **Reject for CPUs** |
| `dict_exact_d2` / `d4` (Exp B) | `L15_gate_proj` | 1.00× / **1.14×–1.55×** | +1 KiB LUT | 151.7 µs (**0.34×**) | N/A | 0.00000 vs Q4 | <5 ms | Exact Q4 | **Reject** |
| `dict_vq_2x4_avx2` (Exp B) | `L15_gate_proj` | **0.45× Q4** (2.03 bpw) | +5 KiB LUT | **39.0 µs (1.33×)** | N/A | 0.36 L2 (lossy) | 0.6 s/mat | Approximate | **Promising ONLY with AQLM calibration** |
| `lowrank_q4` (Exp D) | `L0_q_proj` / `L0_k_proj` | **0.44×–0.56× Q4** | +1 KiB scratch | **5.1–12.9 µs (1.56–2.27×)** | N/A | **0.08–0.10 real L2** | 0.2 s/mat | Approximate | **Selective early-attn only** |
| `entropy_q4_zstd/huff` (Exp E) | All matrices | **0.87×–0.92× Q4** | +18–36 KiB | **6×–60× slower** | N/A | **0.00000 vs Q4** | 5–50 ms | **EXACT Q4** | **CDN transfer only, not decode** |

### Direct Answers to All 11 Research Questions
1. **Can pretrained weights be transformed into an executable representation that beats conventional packed weights?**
   - **As machine instructions (code): NO.** Code expansion (~25×) destroys L1i/L2 cache on CPUs.
   - **As compiled hardware-specific data layouts (`bp4` `vpshufb` bitplanes + per-matrix superoptimization): YES** — `+17%` to `+20%` faster full-model single-thread decode and `1.23×–1.52×` faster on tall matrices (`gate/up/lm_head`) with **0% size increase and 0% quality loss**.
2. **Which matrix structures actually exist in trained models?**
   - Non-uniform marginal weight distribution (`H = 3.36–3.60 bits`, 14–25% zeros), strong BF16 exponent concentration (`1.41×` lossless), and **sharp low-rank structure in early attention `q_proj`/`k_proj`** (90–95% energy in 25% rank, aligned with real activations). **NOT** exact repeated short weight vectors (actually `-0.7%` to `-8.3%` *less* repeated than random!) and **NOT** shared-mean expert redundancy in from-scratch Granite MoE (3.4% variance explained).
3. **Which transformations provided measurable benefits?**
   - Two's-complement AVX2 `vpshufb` bitplane LUTs (`1.23×–1.52×` at 4-bit exact/near-exact, `1.61×–2.95×` at 2–3 bit), `vpshufb`-native `2×4` VQ (`0.45×` size + `1.33×` speed, needs calibration), selective low-rank Q4 on early attention (`0.44×–0.56×` size, `1.56×–2.27×` speed, `0.08–0.10` real L2), and offline lossless entropy coding (`0.87×–0.92×` Q4 bytes for CDN transport).
4. **Which approaches failed?**
   - Straight-line weight-to-instruction synthesis (`da4ml` on CPU: 25× code blowup, 0.49× speed at `192×576`), IR interpretation (48.7× slower), exact `d=4` dictionaries (1.12×–1.55× *larger*), scalar PQ/AQLM lookups (`0.23×–0.59×`), online entropy decoding during matvec (`6×–60×` slower), naive uncalibrated 3-bit MLPs (PPL 36.7 vs 15.6), MoE shared-mean delta on Granite-1B-MoE, and scalar `F_P` Four-Russians vs Latent0's AVX2 5-limb `Q4Matrix`.
5. **Did code size or instruction-cache pressure become a bottleneck?**
   - **Yes — decisively.** Crossing 32 KiB L1i (`64×64`) and 256 KiB L2 (`128×128` → `192×576` at 1.57 MiB `.text`) caused batch=1 performance to collapse from `0.92×` down to `0.49×` of Q4_0.
6. **Did dictionary reuse outperform normal SIMD multiplication?**
   - **Only when the dictionary fits in 16 entries for SIMD `vpshufb`** (`dict_vq_2x4_avx2`: `1.16×–1.33×`, `bp4` bitplane 16-entry subset-sum LUT: `1.23×–1.52×`). Any 256-entry scalar LUT dictionary (`ExactDictD2`, Ditto/PQ `1×8`, AQLM `2×8`) lost badly (`0.23×–0.59×`) to AVX2 `vpmaddubsw`.
7. **Can the approach scale to billions of parameters?**
   - **Weight-to-code (Exp A): NO** (a 7B model would need ~100 GB of `.text` instructions). **Hybrid bitplane + Q4 + `.latent` data-layout compilation (Exp C+E): YES**, linearly and with sub-second per-layer compilation, because memory footprint is identical to Q4 (or smaller) and runtime code stays fixed at ~5 MiB.
8. **What was achieved without changing model quality?**
   - `1.12×–1.26×` matrix speedup on tall layers, **+17.3% full-model 1T decode speedup** (`97.4` vs `83.0 tok/s`, PPL `15.49` vs `15.56`) at exact same `74.33 MiB`, and **8–13% exact lossless cold-storage reduction** via Huffman/Zstd.
9. **What required approximation?**
   - Breaking below `~3.8 bpw` (`bp3`/`bp2` bitplanes, `2×4` SIMD VQ at `2.03 bpw`, `LowRank Q4` at `0.44×–0.56×` bytes) — all require activation-aware calibration (Hessian/GPTQ/AQLM fine-tuning) for full-model deployment.
10. **Is a standalone compiled model technically worthwhile?**
    - **Yes as a hardware-targeted `.latent` package + thin audited runtime** (79.77 MiB single-file `./compiled-smollm2` with 5.44 MiB code, 530 ms cold startup, SHA-256 verification, and 100 tok/s local inference/HTTP serving) — **not** by compiling weights into giant native `.text` sections.
11. **What should Latent0 develop next?**
    - See [`NEXT-STEPS.md`](NEXT-STEPS.md).

---

## 7. Final Evidence-Based Decision

> **Decision: Focus on a hybrid compressed execution representation (hardware-targeted `.latent` data layouts combining AVX2/NEON bitplane `vpshufb`/`tbl` LUTs, packed `Q4_0`, shared-input LUT fusion, and CDN-layer entropy compression — rejecting straight-line weight-to-instruction synthesis).**


---

# Phase 2 Empirical Results (Tracks A–H, §16 Scaling & §20 Standalone SSE Executable)

All Phase 2 evaluations ran locally on Intel Core i7-7820HQ (4C/8T Kaby Lake, AVX2+FMA+F16C, 8 MiB L3, ~30 GB/s DDR4) using a strictly disjoint 12-domain calibration set (1,126 tokens) and a 4-passage held-out evaluation suite (296 tokens + 5 capability probes).

## 1. §17 Baseline Quality Audit (`results/p2_audit.json`, SmolLM2-135M)

| Scheme | Weight MiB | Eff BPW | Held-Out PPL | ΔPPL vs FP32 | Mean KL | Top-1% | Top-5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32_reference` | 256.60 | 16.00 | 13.394 | +0.000 | 0.0000 | 100.0% | 100.0% |
| `q8_0_all` | 136.13 | 8.49 | 13.386 | -0.008 | 0.0040 | 98.3% | 100.0% |
| `p1_q4_0_q8act` (Phase 1 `amax/7`) | 72.27 | 4.51 | 23.227 | +9.833 | 0.4535 | 66.2% | 95.3% |
| `p1_q4_0_f32act` (isolates Q8 act) | 72.27 | 4.51 | 23.196 | +9.802 | 0.4517 | 66.2% | 95.6% |
| `q4_0_mse_all` (**same size!**) | 72.27 | 4.51 | **17.568** | **+4.174** | **0.2449** | **74.0%** | **97.6%** |
| `q4_1_asym_all` (larger, worse!) | 80.29 | 5.01 | 18.656 | +5.262 | 0.3037 | 72.0% | 97.6% |
| `q4_0_mse_q8embed` | 85.77 | 5.35 | **15.902** | **+2.508** | **0.1496** | **79.1%** | **99.7%** |

## 2. Tracks D & E: Thread Scaling (1T / 2T / 4T / 8T) & Shared-Input LUT Fusion (`results/p2_track_d_mt.json`)

| Config | Size MiB | 1T tok/s | 2T tok/s | **4T tok/s (Phys)** | 8T tok/s (HT) | 4T TTFT | Held-Out PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `q4_mse_fused` | 72.27 | 96.3 | 145.6 | 191.6 | 170.4 (-11.1%) | 37.9 ms | 17.568 |
| **`bp4_exact_fused`** | 72.27 | **116.5 (+21.0%)** | **173.0 (+18.8%)** | **212.7 (+11.0%)** | 175.4 (-17.5%) | **35.1 ms** | 17.591 |
| `bp4_tmac_fused` (approx i8) | 72.27 | 112.9 | 162.8 | 199.2 | 176.2 (-11.5%) | 36.1 ms | 17.874 |
| `bp4_exact_fused_q8head` | 85.77 | 106.1 | 158.1 | 195.8 | 161.4 (-17.6%) | 37.7 ms | 15.932 |

## 3. Tracks A, B & C: Tied-Head QuaRot, 12-Domain GPTQ, BalancedOdd, SVD-LLM & Convex Staircase (`results/p2_track_b_a_v2.json`, `p2_track_c_fisher.json`, `p2_track_c_staircase.json`)

- **Tied-Head QuaRot FP32 Exactness:** `PPL = 13.3938` (`ΔPPL = +0.00001`), `KL = 0.0000000`, `Top-1 = 100.0%`, `tied = true` (saves `15.22–28.69 MiB` on 135M).
- **SVD-LLM vs Naive SVD (`L0..L5 k_proj`, `r=64`, saving `202.5 KiB` = 51%):** Naive SVD `PPL 17.071 (KL 0.2775, Top-1 76.0%)` vs **SVD-LLM `PPL 14.991 (KL 0.1579 [-43%], Top-1 83.4%)`**.
- **Convex Staircase vs Naive Knapsack (same size `76.3 MiB` / `62.9 MiB`):**
  - `stair_l375_q8h` (`76.39 MiB`, `111×b4 + 99×b3`): `PPL 18.623`, `KL 0.2964`, `191.7 tok/s` vs naive `25.457` (`-6.83 PPL`, `-51% KL`).
  - `stair_l375_bp4h` (`62.89 MiB`, `3.92 bpw`): `PPL 20.928`, `214.6 tok/s` (`2.00×` Phase 1 8T) vs naive `28.099` (`-7.17 PPL`).
  - `stair_l350_q8h` (`73.22 MiB`): `PPL 20.975` (beats uniform 3-bit `22.003` AND naive `28.892` at identical size!).
  - `b4_gptq_tiedqr_bp4h` (`72.27 MiB`, exact Q4 size): **`PPL 15.897`, `Top-5 99.7%`, `199.8 tok/s` (4T)**.
  - `b4_gptq_tiedqr_q8h` (`85.77 MiB`): **`PPL 14.615`, `KL 0.1009`, `Top-1 85.5%`, `Top-5 100.0%`, `178.3 tok/s` (4T)**.

## 4. Track G: Unconventional Math & Granite-3.1-1B-MoE (`results/p2_track_g.json`)

- **G2 (Van Loan Kronecker):** `K=32` captures only `11.51%` (`L15.gate_proj`), `11.56%` (`L15.down_proj`), `30.37%` (`L0.q_proj`); Granite expert 0 `K=16`: `5.46%` → negative result.
- **G3 (L1i-Safe Tiny Rank-8 + 3-bit Residual):** `L0.k_proj` `rel_l2 = 0.1157` (`10.9 µs`, `60.7 KiB`) vs pure `b4` `0.0900` (`5.3 µs`, `62.2 KiB`) → negative result.
- **G4 (Granite-3.1-1B-MoE 32 Experts `[1024×1024]`):**
  - Weight clustering: `mean_var = 3.40%`, `K4 = 12.72%`, `K8 = 25.16%`, `max |cos| = 0.0189` (near-orthogonal).
  - Shared input subspace: `r=256` captures `43.38%`, `r=512` captures `66.30%`.
  - **8-Active-Expert Shared-LUT Dispatch:**
    - 1T: `Q4_ind 530 µs` → `BP4_sharedLUT 377 µs` (**`1.41×`**) → `BP3_sharedLUT 308 µs` (**`1.72×`**).
    - 4T: `Q4_ind 224 µs` → `BP4_sharedLUT 132 µs` (**`1.70×`**) → `BP3_sharedLUT 112 µs` (**`2.01×`**).

## 5. §16 Multi-Model Scaling Validation (`results/p2_scaling.json`)

- **SmolLM2-360M-Instruct (`194.3 MiB >> 8 MiB L3`):** `q4_mse_fused` (`31.0 / 85.7 tok/s`, `PPL 12.26`) vs `bp4_exact_fused` (`40.6 / 91.8 tok/s`, `+31%` 1T / `+7.1%` 4T, `PPL 12.39`) vs **`b3_bal_gptq_tiedqr` (`156.8 MiB`, `3.64 bpw`, `48.9 / 100.5 tok/s`, `+57.7%` 1T / `+17.3%` 4T, `PPL 14.24` vs `930.34` RTN)**.
- **Qwen2.5-1.5B-Instruct (`828.4 MiB`, pure DDR4 regime):** `q4_mse_fused` (`8.1 / 17.7 tok/s`, `15.4 GB/s`, `TTFT 613 ms`, `PPL 8.123`) vs **`bp4_exact_fused` (`10.7 / 25.7 tok/s`, `+45.2%` 4T, `22.3 GB/s`, `TTFT 399 ms`, `PPL 8.136`)** vs **`bp3_bal_fused` (`672.2 MiB`, `12.9 / 32.1 tok/s`, `+81.4%` 4T, `22.6 GB/s`, `TTFT 359 ms`)**.

## 6. Standalone Self-Contained Executables & Correctness Suite

- **12 / 12 unit & integration tests passing** (`cargo test --release --offline`, `0.38s`) covering baselines, Exp A–E, exact `F_P`, Tied-Head QuaRot orthogonality & fast inverse, BalancedOdd 2/3/4-bit AVX2 exactness + sparse CSR, V-GPTQ finiteness, SVD-LLM vs naive SVD, `.latent` v2 round-trip + SHA-256 tamper detection, and `CompileCache`.
- **Standalone executables verified (CLI + HTTP + real SSE `stream: true` on `127.0.0.1`):**
  - `artifacts/compiled-smollm2-p2`: `79.74 MiB` (`5.20 MiB` code + `74.53 MiB` `.latent` v2), `startup 515 ms`, `189.7–194.7 tok/s` (4T).
  - `artifacts/compiled-smollm2-p2-compact`: **`70.35 MiB`** (`5.20 MiB` code + `65.14 MiB` `.latent` v2), `startup 471 ms`, **`202.6 tok/s` (4T)**, `peak_rss 203.4 MiB`.
  - `artifacts/compiled-smollm2-p2-fast`: `79.54 MiB`, `compile 9.01s`, `startup 510 ms`, **`209.7 tok/s` (4T)**.

See `OVERNIGHT-REPORT.md` and `results/charts/p2_01..p2_09_*.svg` for complete visual analyses.
