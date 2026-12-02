# Compiler Optimization & Compile-Time vs Quality Analysis (Phase 3)

**Core Question:** Can expensive, model-specific offline compilation (`QuaRot` + streaming activation-aware `Hadamard-Block-GPTQ` + per-tensor sensitivity allocation + structural shrinkage alignment) produce artifacts that strictly beat fast round-to-nearest (`RTN`) quantization and conventional GGUF formats—and how fast can we make the compiler scale to `7B–72B` models?

---

## 1. Algorithmic Compiler Breakthroughs Engineered in Phase 3

### 1.1 Streaming Layer-by-Layer Calibration + Hadamard-Block-GPTQ (`77×` Less RAM)
- **Failure Diagnosed:** Naive full-model calibration on `Qwen2.5-1.5B` allocated dense `8960×8960` `f64` Hessians (`642 MiB` each) across all 28 `down_proj` layers simultaneously, hitting **`42 GiB` peak RSS and Linux OOM-kill (exit 137)** on a 30 GiB machine.
- **Compiler Solution (`compiler/src/calibrate.rs`):**
  1. `stream_calibrate_model` propagates activations through one transformer layer at a time, quantizes all 7 linear projections of that layer immediately, and drops the layer's FP32 weights + Hessians before advancing.
  2. `BlockHessianAccum` exploits `QuaRot`'s block-256 Walsh-Hadamard structure to accumulate `256×256` diagonal blocks (`n_blocks × 256 × 256 × 8 B`) instead of `d×d` dense Hessians — cutting `down_proj` Hessian RAM by **`77×`** (`642 MiB → 8.3 MiB` on 1.5B; `2.8 GiB → 19.6 MiB` on 7B) and keeping peak compilation RAM under **`2 GiB` (1.5B)** and **`4 GiB` (7B)**.

### 1.2 `FastResidualRotation` (`224×` Faster QuaRot on `Qwen2.5-7B`)
- **Failure Diagnosed:** Dense `d×d` orthogonal matrix multiplication for `Qwen2.5-7B` (`d = 3584`, `m = 18944`) took `~3.5 minutes per layer` (`~98 minutes` just to rotate weights!).
- **Compiler Solution (`compiler/src/calibrate.rs`):** Replaced dense `O(d^2)` rotation with structured `FastResidualRotation`: a power-of-2 Walsh-Hadamard transform on the leading `2^k` coordinates (`2048` for 7B) composed with a compact orthogonal block on the residual tail (`1536` for 7B), cutting complexity from `O(d^2)` to `O(d log p2 + d·m_tail)` (**`224×` faster**).
- **Result:** Complete 28-layer `QuaRot` + streaming calibration + `Hadamard-Block-GPTQ` compilation of **`Qwen2.5-7B-Instruct` (7.6B params)** completed in **`796.0 s` (`13.3 min`, of which quantization was `318.5 s`)** on a 4-core laptop!

### 1.3 Unsigned-`maddubs` `Q4Repack4x32` Kernel & Zero-Jitter `SpinPool`
- Eliminated signed-weight sign-extension overhead in AVX2 inner loops by shifting signed 4-bit weights `w ∈ [-8, 7]` to unsigned `u = w + 8 ∈ [0, 15]` at compile time and subtracting `8 × sum(x_q)` once per 32-element block using `_mm256_maddubs_epi16(u_w, s_x)`.
- Combined with `SpinPool` (eliminating Rayon sleep/wake latency), `SmolLM2-135M` decode jumped `+26%` (`198 → 250 tok/s`) and `Qwen2.5-7B` hit **`86.9%` of raw DDR4 bandwidth (`28.98 GB/s`)**.

### 1.4 Ledoit-Wolf Shrinkage-Regularized Teacher Alignment (Track M)
- **Failure Diagnosed:** In Track M cross-tensor structural compilation (`W_i ≈ U_g C_i V_g`), projecting onto a quantized basis `V_hat` using empirical sample covariance `Z Z^T` when `n_calib = 64 < r_v = 448` produced a rank-deficient solve that catastrophically overfit (`rel_l2 = 1.43` on Granite-3.1-1B-MoE!).
- **Compiler Solution (`compiler/src/structural.rs`):** Replaced empirical `Z Z^T` with full-rank **Ledoit-Wolf diagonal-shrinkage damped covariance** `H_damped = (1 - λ) H + λ (tr(H)/d) I`, solving `(V_hat H_damped V_hat^T) C_i^T = V_hat H_damped W_i^T U_hat` via Cholesky/LU. This dropped Granite `moe_svd_50` error from **`1.43 → 0.4292` (`cos = 0.9016`)** and recovered **`68%`** of quantization-compounding error in Tucker BP4/BP3!

---

## 2. Compile-Time vs Quality & Speed Curves

Measured end-to-end across `SmolLM2-360M`, `Qwen2.5-1.5B`, and `Qwen2.5-7B` (`results/p3_sub3bit_*.json`):

### 2.1 `Qwen2.5-1.5B-Instruct` (11 Compiled Configurations)

| Config | Layer bpw | Total MiB | Quant Time | Total Compile | Heldout PPL | 4T Decode (`tok/s`) | Key Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| `bp4_g64_rtn_qr` | `4.25` | `789.3` | `27.2 s` | `244.0 s` | `8.609` | `27.22` | Fast RTN baseline (`+0.51` PPL vs Q4_0_MSE) |
| **`bp4_g64_gptq_qr`** | `4.25` | **`789.3`** | `112.3 s` | `979.8 s` | **`7.869`** | `27.19` | **Beats `Q4_0_MSE` (`8.101`, `828 MiB`) in BOTH PPL & size!** |
| `bp3_g64_rtn_qr` | `3.25` | `633.1` | `34.1 s` | `251.0 s` | `20.239` | `31.78` | Uncalibrated 3-bit degrades sharply |
| **`bp3_g64_gptq_qr`** | `3.25` | **`633.1`** | `118.3 s` | `985.8 s` | **`9.959`** | **`31.96`** | **Compile investment slashes PPL `20.24 → 9.96` (`-50.8%`)!** |
| `bp3_g64_interleaved_gptq_qr` | `3.25` | `633.1` | `117.2 s` | `984.7 s` | `9.959` | `30.83` | Interleaving hurts speed (`-3.5%` 4T, `-18.9%` 1T) |
| `bp3_g128_gptq_qr` | `3.13` | `613.6` | `120.0 s` | `987.5 s` | `10.319` | `31.95` | `-19.5 MiB` for `+0.36` PPL |
| `bp3_g64_gptq_sp05_qr` | `3.43` | `661.4` | `125.2 s` | `992.7 s` | **`9.540`** | `29.98` | `0.5%` sparse FP16 outliers recover `-0.42` PPL |
| **`sub3_mixed_285bpw_qr`** | **`2.86`** | **`571.8`** | `121.2 s` | `988.7 s` | `15.739` | **`34.32`** | **Sub-3-bit sweet spot (`+27.5%` faster than `Q4_K_M`)** |
| `sub3_mixed_265bpw_qr` | `2.62` | `534.1` | `123.5 s` | `991.0 s` | `25.313` | **`36.09`** | Aggressive sub-3-bit |
| `bp2_g64_gptq_sp1_qr` | `2.58` | `528.6` | `124.3 s` | `991.8 s` | `41.535` | `34.64` | 2-bit + 1% SpQR stays coherent (`41.5` PPL) |
| `vq2x4_i16_g64_qr` | `2.25` | `477.0` | `115.1 s` | `982.6 s` | `1570.93` | `24.62` | **Negative result:** k-means VQ without V-GPTQ fails |

### 2.2 `SmolLM2-360M-Instruct` (Compile-Time Payoff Is Even Larger on Small Models!)

| Config | Layer bpw | Total MiB | Total Compile | Heldout PPL | 4T Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `bp4_g64_rtn_qr` | `4.25` | `184.9` | `55.8 s` | `15.800` | `93.91` |
| **`bp4_g64_gptq_qr`** | `4.25` | `184.9` | `212.2 s` | **`11.387`** | `94.20` |
| `bp3_g64_rtn_qr` | `3.25` | `147.4` | `57.7 s` | `2150.181` (collapsed!) | `109.19` |
| **`bp3_g64_gptq_qr`** | `3.25` | `147.4` | `213.9 s` | **`15.219`** | **`108.92`** |
| **`bp3_g128_gptq_qr`** | `3.13` | `143.0` | `214.0 s` | **`14.140`** | `107.53` |
| **`bp3_g64_gptq_sp05_qr`** | `3.44` | `154.7` | `215.4 s` | **`13.184`** | `102.43` |
| `sub3_mixed_285bpw_qr` | `2.91` | `134.8` | `214.7 s` | `24.654` | `113.76` |
| `bp2_g64_gptq_sp1_qr` | `2.61` | `123.4` | `215.3 s` | `63.588` | `114.81` |
| `vq2x4_i16_g64_qr` | `2.25` | `110.0` | `265.4 s` | `73860.4` (collapsed!) | `62.36` |

### 2.3 `Qwen2.5-7B-Instruct` (Full 28-Layer Streaming Calibration!)

| Config | Layer bpw | Total MiB | Quant Time | Total Compile | Heldout PPL | 1T / 4T Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `q4_repack` (reference) | `4.50` | `4,085.9` | `~18 s` | `~18 s` | `7.139` | `2.97 / 6.76` |
| **`bp3_g64_gptq_qr`** | **`3.25`** | **`3,113.6`** | `318.5 s` | `796.0 s` | **`7.651`** | **`3.35 / 8.10`** |
| **`sub3_mixed_285bpw_qr`** | **`2.85`** | **`2,804.4`** | `334.5 s` | `812.0 s` | `10.981` | **`3.56 / 8.80`** |

**Verdict on Compile-Time Investment:** Spending `3.5–13 minutes` once at compile time turns 3-bit bitplane execution from unusable (`2150 PPL` on 360M, `20.2 PPL` on 1.5B) into **production-quality `7.65 PPL` on 7B** (`+0.51` over Q4_0_MSE) that runs **`+19.1%` faster and `-23.9%` smaller than native `llama.cpp` `Q4_0`**—amortized across every user and Latent0 worker that ever downloads the compiled binary!
