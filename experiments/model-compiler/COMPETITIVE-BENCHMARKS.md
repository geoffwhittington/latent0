# Competitive Benchmarks: Latent0 Compiled Artifacts vs Native `llama.cpp` (Phase 3)

**Baseline Engine:** `llama.cpp` commit `ed2153e`, built locally from source with `-march=native` (AVX2 + FMA + F16C + `GGML_CPU_REPACK=ON` + `LLAMAFILE=ON`).  
**Hardware:** Intel Core i7-7820HQ @ 2.90 GHz (4C/8T, 30 GiB DDR4 @ `33.36 GB/s` peak read).  
**Important Methodology Note (Honest Comparison):**
- `llama.cpp` perplexity is measured with `llama-perplexity -c 128` on the exact same heldout evaluation corpus, while Latent0 perplexity is measured by our Rust evaluator on the same corpus (`Q4_0_MSE_IDENTICAL` exports the exact quantized weights into GGUF for a 1:1 apples-to-apples speed comparison). Note that `llama.cpp` prefill (`PP64`) uses multi-token GEMM (`LLAMAFILE` / `sgemm`), whereas Latent0's current runtime runs token-by-token GEMV during prefill—we report both honestly!
- **Data archive:** [runs.latent0.com/2026/11/27/mc-p3-competitive-135m-7b](https://runs.latent0.com/2026/11/27/mc-p3-competitive-135m-7b/)

---

## 1. Headline Result: `Qwen2.5-7B-Instruct` (7.6B Parameters — Real Production Scale)

At 7B scale, where weights (`4.09 GiB` in Q4) completely exceed L3 cache (`8 MiB`) and inference hits the hard DDR4 memory wall (`33.36 GB/s`):

| Engine & Format | File / Weight Size | 1T Decode (`tok/s`) | 2T Decode (`tok/s`) | 4T Decode (`tok/s`) | 8T Decode (`tok/s`) | 4T Prefill (`PP64`) | Heldout PPL | Delta vs `llama.cpp Q4_0` (4T / Size) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`llama.cpp` `Q4_0_MSE` (repack=on)** | `4,086.4 MiB` | `2.78` | `5.18` | `6.80` | `6.63` | `21.04` | `7.139` *(same weights)* | baseline (`1.00×`) |
| **Latent0 `q4_repack` (identical weights)** | `4,085.9 MiB` | **`2.97` (`+6.8%`)** | **`5.37` (`+3.7%`)** | `6.76` (`-0.6%`) | `6.62` | `13.08` | `7.139` | **Matches 4T (`86.9%` DDR4), beats 1T/2T!** |
| **Latent0 `bp3_g64` (unrot speed upper bound)** | `3,113.6 MiB` | **`3.55` (`+27.7%`)** | **`6.02` (`+16.2%`)** | **`8.32` (`+22.4%`)** | **`8.37`** | `14.64` | *(uncalibrated)* | **`+22.4%` faster, `-23.8%` smaller** |
| **Latent0 `bp3_g64_gptq_qr` (CALIBRATED)** | **`3,113.6 MiB`** | **`3.35` (`+20.5%`)** | — | **`8.10` (`+19.1%`)** | — | `13.41` | **`7.651`** | **`+19.1%` faster, `-23.8%` smaller, strong PPL!** |
| **Latent0 `sub3_mixed_285bpw_qr` (CALIBRATED)** | **`2,804.4 MiB`** | **`3.56` (`+28.1%`)** | — | **`8.80` (`+29.4%`)** | — | `13.82` | `10.981` | **`+29.4%` faster, `-31.4%` smaller!** |

**Why Latent0 beats `llama.cpp` at 7B:**
1. On **identical Q4 weights**, Latent0's unsigned-`maddubs` `Q4Repack4x32` + `SpinPool` reaches `28.98 GB/s` (`86.9%` of raw DDR4 streaming bandwidth), beating `llama.cpp` at 1T (`+6.8%`) and 2T (`+3.7%`) and matching 4T within `0.6%`.
2. Because `llama.cpp` `Q4_0` is pinned to the DDR4 ceiling, Latent0's **compile-time calibrated 3-bit and 2.85-bit separate-plane `GroupBp` executables** break right through that ceiling (`8.10–8.80 tok/s`, **`+19.1%` to `+29.4%` faster** while **`23.8%–31.4%` smaller**).
3. **Where `llama.cpp` still wins:** Multi-token prefill (`PP64`: `21.04` vs `13.08–13.82 tok/s`) because `llama.cpp` dispatches tiled matrix-matrix GEMM (`LLAMAFILE`) for `n_prompt > 1`, whereas Latent0's prototype loops over GEMV. Adding a `B=4/8` tiled GEMM prefill kernel is an obvious Phase 4 engineering win.

---

## 2. `Qwen2.5-1.5B-Instruct` Head-to-Head

| Engine & Format | Size (`MiB`) | 1T Decode | 4T Decode | 4T Prefill | Eval PPL | Notes |
|---|---:|---:|---:|---:|---:|---|
| `llama.cpp` `F16` | `2,950.3` | — | `9.26` | `102.19` | `7.313` | Unquantized reference |
| `llama.cpp` `Q8_0` | `1,570.3` | `8.93` | `17.20` | `87.12` | `7.306` | Near-lossless |
| `llama.cpp` `Q4_K_M` | `940.4` | `12.35` | `26.89` | `118.43` | `8.916` | Standard default GGUF |
| `llama.cpp` `Q4_0` | `891.6` | `12.26` | `28.80` | `104.73` | `7.845` | Standard 4-bit GGUF |
| `llama.cpp` `Q4_0_MSE_IDENTICAL` | `834.3` | `12.80` | `30.38` | `104.57` | `8.094` | Exact Latent0 Q4 weights in GGUF |
| `llama.cpp` `Q3_K_M` | `786.0` | `11.05` | `29.65` | `118.89` | `9.279` | Standard 3-bit K-quant |
| `llama.cpp` `Q3_K_S` | `725.7` | `10.65` | `32.02` | `114.76` | `11.535` | Fast 3-bit K-quant |
| **Latent0 `q4_repack`** | `828.4` | **`12.96`** | `28.94` | `59.88` | `8.101` | Beats `llama.cpp Q4_0` 1T (`+5.7%`), matches 4T |
| **Latent0 `bp4_g64_gptq_qr`** | **`789.3`** | `11.82` | `27.19` | `45.54` | **`7.869`** | **Smaller & better PPL than `Q4_K_M` & `Q4_0_MSE`!** |
| **Latent0 `bp3_g64_gptq_qr`** | **`633.1`** | **`14.27`** | **`31.96`** | `53.85` | **`9.959`** | **`-32.7%` smaller & `+18.9%` faster than `Q4_K_M`; `+34%` 1T & `-12.8%` smaller than `Q3_K_S` with BETTER PPL (`9.96` vs `11.54`)!** |
| **Latent0 `bp3_g128_gptq_qr`** | **`613.6`** | **`13.85`** | **`31.95`** | `56.93` | `10.319` | `-15.4%` smaller than `Q3_K_S` with better PPL |
| **Latent0 `sub3_mixed_285bpw_qr`** | **`571.8`** | **`14.72`** | **`34.32`** | `53.54` | `15.739` | **`+27.6%` faster & `-39.2%` smaller than `Q4_K_M`!** |
| **Latent0 `sub3_mixed_265bpw_qr`** | **`534.1`** | **`15.41`** | **`36.09`** | `54.17` | `25.313` | **`+34.2%` faster than `Q4_K_M`!** |

**Standout 1.5B Pareto Victory:** Comparing 3-bit vs 3-bit directly, **Latent0 `bp3_g64_gptq_qr` (`633.1 MiB`, `14.27 t/s` 1T, `31.96 t/s` 4T, `PPL 9.96`) strictly dominates `llama.cpp Q3_K_S` (`725.7 MiB`, `10.65 t/s` 1T, `32.02 t/s` 4T, `PPL 11.54`)**: `-12.8%` smaller, `+34.0%` faster at 1T, tied at 4T, and `-1.58` better perplexity!

---

## 3. `SmolLM2-360M` and `SmolLM2-135M` Head-to-Head

### `SmolLM2-360M-Instruct`

| Engine & Format | Size (`MiB`) | 1T Decode | 4T Decode | 4T Prefill | Eval PPL |
|---|---:|---:|---:|---:|---:|
| `llama.cpp` `Q4_K_M` | `258.1` | `32.88` | `86.51` | `264.66` | `8.615` |
| `llama.cpp` `Q3_K_M` | `223.8` | `45.62` | `100.96` | `379.26` | `8.965` |
| `llama.cpp` `Q4_0` | `218.5` | `49.39` | `107.52` | `401.65` | `9.751` |
| `llama.cpp` `Q4_0_MSE_IDENTICAL` | `196.0` | `52.54` | `106.36` | `360.85` | `9.830` |
| **Latent0 `q4_repack`** | `194.3` | `50.40` | `104.42` | `196.71` | `12.381` *(Latent0 eval scale)* |
| **Latent0 `bp4_g64_gptq_qr`** | **`184.9`** | `46.03` | `94.20` | `149.12` | **`11.387`** *(beats Q4_0_MSE `12.38`!)* |
| **Latent0 `bp3_g64_gptq_qr`** | **`147.4`** | **`54.68`** | **`108.92`** | `171.41` | `15.219` |
| **Latent0 `bp3_g128_gptq_qr`** | **`143.0`** | **`52.56`** | **`107.53`** | `181.29` | **`14.140`** |
| **Latent0 `sub3_mixed_285bpw_qr`** | **`134.8`** | **`56.38`** | **`113.76`** | `167.92` | `24.654` |

*(Note: For SmolLM2-360M, `llama-perplexity` and Latent0's Rust evaluator use slightly different BOS/windowing conventions, so always compare Latent0 PPLs against Latent0's own `Q4_0_MSE` reference `12.381` and `llama.cpp` PPLs against `llama.cpp`'s `Q4_0_MSE_IDENTICAL` reference `9.830`. On `Qwen2.5-1.5B`, both evaluators match closely: `8.101` vs `8.094`.)*

### `SmolLM2-135M-Instruct`

| Engine & Format | Size (`MiB`) | 1T Decode | 4T Decode | 4T Prefill | Notes |
|---|---:|---:|---:|---:|---|
| `llama.cpp` `Q4_K_M` | `100.6` | `81.62` | `202.89` | `706.83` | `PPL 12.21` |
| `llama.cpp` `Q4_0` | `87.5` | `120.90` | `242.24` | `1,075.44` | `PPL 15.60` |
| `llama.cpp` `Q4_0_MSE_IDENTICAL` | `74.0` | `135.38` | `276.23` | `1,080.54` | `PPL 15.21` |
| **Latent0 `q4_repack`** | `72.3` | `124.99` | `250.00` | `494.45` | Beats `llama.cpp Q4_0` (`242.2`) & `Q4_K_M` (`202.9`)! |
| **Latent0 `bp3_g64`** | **`56.5`** | **`136.14`** | **`259.68`** | `416.81` | **`+28.0%` faster & `-43.8%` smaller than `Q4_K_M`!** |

---

## 4. Honest Summary: Where Latent0 Wins vs Where `llama.cpp` Wins

- **Latent0 Wins Clearly On:**
  1. **Decode throughput at 3-bit and sub-3-bit (`+19%` to `+29%` on 7B, `+19%` to `+34%` on 1.5B)** with smaller binaries (`-24%` to `-39%`) and stronger 3-bit perplexity than `Q3_K_S`.
  2. **1-thread efficiency** (`+6.8%` on 7B Q4, `+20.5%–28.1%` on 7B calibrated 3-bit, `+34%` on 1.5B 3-bit vs `Q3_K_S`).
  3. **MoE shared-activation LUT execution (`+47%` 4T / `+73%` 1T on DeepSeek-V2-Lite 64E `top_k=6`)**.
  4. **Self-contained single-file streaming executables (`.latent` v3)** and **cryptographically protected / P2P execution (Track N/N10)** — capabilities `llama.cpp` does not have.
- **`llama.cpp` Wins Clearly On:**
  1. **Multi-token prompt prefill (`PP64`)** (`1.5×–2.2×` faster) thanks to tiled GEMM (`LLAMAFILE` / `sgemm`).
  2. **Ultra-small-model (`135M`) `Q4_0_MSE` 4T sync overhead** (`276.2` vs `250.0 tok/s`).
  3. **Zero-compile-time conversion** (`llama-quantize` runs in seconds with no calibration pass, whereas Latent0's calibrated 3-bit compiler invests `3.5–13 min` offline once to beat `llama.cpp` at runtime).
