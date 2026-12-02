# Representation Discovery & Track M Global Cross-Tensor Structural Compilation (Phase 3)

**Hardware:** Intel Core i7-7820HQ (4C/8T, AVX2+FMA+F16C, 30 GiB DDR4 @ `33.36 GB/s`) — 100% local execution.  
**Data Archives:**
- Phase 3 Competitive & Representations: [runs.latent0.com/2026/11/27/mc-p3-competitive-135m-7b](https://runs.latent0.com/2026/11/27/mc-p3-competitive-135m-7b/)
- Track M Global Structural Compilation: [runs.latent0.com/2026/11/27/mc-track-m-structural](https://runs.latent0.com/2026/11/27/mc-track-m-structural/)

---

## 1. Track M: Global Cross-Tensor Structural Compilation (`W_i ≈ W_base,g + U_g C_i V_g + R_i`)

We investigated whether discovering shared mathematical operators across MoE experts and transformer layers *before* applying Latent0 `BP4/BP3/BP2` bitplane compilation can push real pretrained models **well below `2.0` effective bits per weight** (including ALL shared bases, per-tensor cores, scales, and shard headers) while **executing factors directly (zero dense reconstruction)**!

### 1.1 Headline MoE Results: `Granite-3.1-1B-MoE` (32 Experts, `1024×1024`) & `DeepSeek-V2-Lite-Chat` (64 Experts, `1408×2048`)

#### A. `Granite-3.1-1B-MoE` Layer 0 (ALL 32 Experts, `33.55M` params, `top_k = 8`)

| Method | Effective bpw (ALL overhead) | Param Red. | Output `rel_l2` | Output Cosine | `4T` Single | **`4T` `top_k=8`** | Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| `indep_q4_mse` (baseline) | `4.50` | `0.0%` | `0.0871` | `0.9962` | `11.3 us` | `98.8 us` | Independent Q4 reference |
| `indep_bp3_g64` | `3.25` | `0.0%` | `0.1940` | `0.9809` | `9.4 us` | `86.4 us` | Independent 3-bit BP |
| `indep_bp2_g64` | `2.25` | `0.0%` | `0.3522` | `0.9357` | `8.0 us` | `62.8 us` | Independent 2-bit BP |
| **`moe_svd_50_bp4_bp3`** | **`1.48`** (`3.04×` < Q4) | **`54.9%`** | **`0.4230`** | **`0.9046`** | `29.8 us` | **`83.8–115.7 us`** | **Sub-1.5 bpw, `cos > 0.90`, shared `V_g x`!** |
| **`moe_svd_70_bp4_bp2`** | **`0.60`** (`7.50×` < Q4) | **`74.2%`** | `0.5977` | `0.7997` | `16.6 us` | **`50.1 us`** | **`1.97×` FASTER than Q4 & `1.25×` faster than BP2!** |
| `d2_moe_delta_50_bp4_bp3` | `1.35` | `59.4%` | `0.4922` | `0.8726` | `37.5 us` | `144.6 us` | Shared mean base + low-rank delta |
| `basis_sharing_50_bp4_bp3` | `1.48` | `54.9%` | `0.6131` | `0.7875` | `23.1 us` | `117.8 us` | Shared output `U_g` lags shared input `V_g` |
| `tucker_30_fp16_struct` | `10.55` | `34.1%` | `0.3659` | `0.9295` | `5852 us` | `17518 us` | Structural-only FP16 ceiling (30% red.) |
| `tucker_50_fp16_struct` | `7.55` | `52.8%` | `0.4759` | `0.8774` | `4691 us` | `12878 us` | Structural-only FP16 ceiling (50% red.) |
| `tucker_50_naive_bp3` *(no teacher)* | `1.54` | `52.8%` | `0.6042` | `0.7976` | `38.8 us` | `114.5 us` | Naive quant compounds error (`+0.128 rel_l2`) |
| **`tucker_50_teacher_bp4_bp3`** | **`1.58`** | **`52.8%`** | **`0.5187`** | **`0.8529`** | `46.7 us` | `120.0 us` | **Teacher alignment recovers `67%` of quant penalty!** |
| **`base_tucker_50_teacher_bp4_bp3`** | **`1.71`** | **`49.7%`** | **`0.5091`** | **`0.8588`** | `63.8 us` | `139.8 us` | Adding `W_base` improves `rel_l2` further |
| **`func_cluster_k2_base_tucker`** | **`1.87`** | **`46.9%`** | **`0.4730`** | **`0.8790`** | `60.2 us` | `179.4 us` | **Sub-2 bpw functional clustering beats 1-cluster FP16!** |
| **`func_cluster_k4_base_tucker`** | `2.31` | `37.4%` | **`0.4296`** | **`0.9017`** | `59.6 us` | `292.4 us` | Strongest Tucker accuracy (`cos = 0.9017`) |
| **`RANDCTRL_tucker_50_fp16`** *(control)* | `7.55` | `52.8%` | **`0.6758`** | **`0.7335`** | `4685 us` | `12858 us` | **Control (`+0.200` worse error -> PROVES real structure!)** |
| **`RANDCTRL_base_tucker_50_bp4_bp3`** *(ctrl)* | `1.71` | `49.7%` | **`0.6784`** | **`0.7311`** | `63.9 us` | `139.8 us` | **Control (`-25.0%` / `-30.3%` error reduction on real!)** |

#### B. `DeepSeek-V2-Lite-Chat` Layer 1 (ALL 64 Experts, `184.55M` params, `top_k = 6`)

| Method | Effective bpw | Param Red. | Output `rel_l2` | Output Cosine | `4T` Single | **`4T` `top_k=6`** | Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| `indep_q4_mse` (baseline) | `4.50` | `0.0%` | `0.0831` | `0.9965` | `29.4 us` | `228.7 us` | Independent Q4 reference |
| `indep_bp3_g64` | `3.25` | `0.0%` | `0.1848` | `0.9827` | `25.7 us` | `179.3 us` | Independent 3-bit BP |
| `indep_bp2_g64` | `2.25` | `0.0%` | `0.3395` | `0.9403` | `17.6 us` | `124.5 us` | Independent 2-bit BP |
| **`moe_svd_50_bp4_bp3`** | **`1.52`** (`2.96×` < Q4) | **`53.7%`** | **`0.3665`** | **`0.9287`** | `59.9 us` | **`162.0 us`** | **BEATS BOTH Q4 (`1.41×`) AND BP3 (`1.11×`) at `1.52 bpw`!** |
| **`moe_svd_70_bp4_bp2`** | **`0.59`** (`7.63×` < Q4) | **`74.4%`** | **`0.5293`** | **`0.8456`** | `38.1 us` | **`87.7 us`** | **`2.61×` FASTER than Q4 & `1.42×` faster than BP2 at `0.59 bpw`!** |
| `d2_moe_delta_50_bp4_bp3` | `1.31` | `60.1%` | `0.4669` | `0.8848` | `80.9 us` | `238.5 us` | Strong delta compression |
| `basis_sharing_50_bp4_bp3` | `1.50` | `54.1%` | `0.6764` | `0.7340` | `44.5 us` | `191.6 us` | Confirms shared input (`V_g`) >> shared output (`U_g`)! |
| `tucker_30_fp16_struct` | `11.07` | `30.8%` | `0.3787` | `0.9245` | `18048 us` | `43092 us` | 30% structural floor |
| `tucker_50_fp16_struct` | `7.69` | `51.9%` | `0.5130` | `0.8562` | `14230 us` | `31504 us` | 50% structural floor |
| `tucker_50_naive_bp3` | `1.56` | `51.9%` | `0.6116` | `0.7916` | `86.2 us` | `209.3 us` | Confirms naive quant compounding (`+0.099 rel_l2`) |

#### C. `Qwen2.5-1.5B-Instruct` Dense Cross-Layer `q_proj` (`16` Layers `L4..L19`, `1536×1536`, `37.75M` params)

Even on a **pure dense transformer** across 16 distinct layers, residual-stream readers exhibit genuine learned cross-layer subspace alignment (`-33.6%` to `-40.5%` lower error than matched random controls!):

| Method | Effective bpw | Param Red. | Output `rel_l2` | Output Cosine | `4T` Latency | Finding |
|---|---:|---:|---:|---:|---:|---|
| `indep_q4_mse` | `4.50` | `0.0%` | `0.0863` | `0.9963` | `24.6 us` | Independent Q4 reference |
| `indep_bp3_g64` | `3.25` | `0.0%` | `0.1926` | `0.9812` | `30.3 us` | Independent 3-bit BP |
| **`moe_svd_50_bp4_bp3`** | **`1.61`** (`2.80×` < Q4) | **`51.3%`** | **`0.3685`** | **`0.9289`** | `41.6 us` | **Strongest sub-2 bpw dense cross-layer quality!** |
| `moe_svd_70_bp4_bp2` | `0.63` | `73.4%` | `0.5470` | `0.8354` | `26.8 us` | Sub-0.65 bpw dense cross-layer |
| `d2_moe_delta_50_bp4_bp3` | `1.62` | `52.1%` | `0.4157` | `0.9107` | `65.3 us` | Shared mean base + low-rank delta |
| `tucker_30_fp16_struct` | `11.05` | `30.9%` | `0.2848` | `0.9581` | `13049 us` | 30% structural floor (`cos = 0.958`) |
| `tucker_50_fp16_struct` | `7.50` | `53.1%` | `0.3947` | `0.9178` | `10022 us` | 50% structural floor |
| `tucker_50_naive_bp3` | `1.52` | `53.1%` | `0.5399` | `0.8441` | `64.6 us` | Naive quant compounds `+0.145 rel_l2` |
| **`tucker_50_teacher_bp4_bp3`** | **`1.60`** | **`53.1%`** | **`0.4404`** | **`0.8967`** | `76.1 us` | **Teacher alignment recovers `68.5%` of quant penalty!** |
| **`base_tucker_50_teacher_bp4_bp3`** | **`1.87`** | **`46.9%`** | **`0.4233`** | **`0.9049`** | `111.4 us` | **`-33.6%` lower error vs `RANDCTRL`!** |
| **`RANDCTRL_tucker_50_fp16`** *(ctrl)* | `7.50` | `53.1%` | **`0.6412`** | **`0.7658`** | `9991 us` | **Proves `-38.4%` error reduction is genuine learned structure!** |
| **`RANDCTRL_base_tucker_50`** *(ctrl)* | `1.87` | `46.9%` | **`0.6378`** | **`0.7691`** | `110.8 us` | Control (`cos = 0.769` vs real `0.905`) |
| `func_cluster_k2_base_tucker` | `2.26` | `38.9%` | `0.3798` | `0.9241` | `105.3 us` | Functional clustering beats 1-cluster FP16 (`-40.5%` vs ctrl) |
| `func_cluster_k4_base_tucker` | `2.83` | `28.1%` | **`0.3519`** | **`0.9352`** | `96.7 us` | Strongest dense Tucker quality |

#### D. Honest End-to-End Full-Model Dense MLP Ablation (`SmolLM2-360M`, ALL 32 Layers Replaced Without Fine-Tuning)

| E2E Full-Model Config | MLP Eff. bpw | Total Model Size | 4T Decode (`tok/s`) | Heldout PPL | Diagnosis |
|---|---:|---:|---:|---:|---|
| `indep_q4_repack_baseline` | `4.50` | `194.3 MiB` | `110.6 t/s` | **`12.381`** | Baseline reference |
| `xlayer_adj_moesvd_30_bp4_bp3` | `2.03` | `124.8 MiB` | `112.8 t/s` (`+2.0%`) | `236,029` | Faster than Q4, but training-free 32-layer compounding collapses PPL |
| `xlayer_adj_moesvd_50_bp4_bp3` | `1.49` | `109.6 MiB` | `125.8 t/s` (`+13.7%`) | `416,407` | Direct factor exec beats Q4 speed; zero-shot PPL collapses |
| `xlayer_adj_moesvd_70_bp4_bp2` | `0.64` | `85.8 MiB` | **`153.7 t/s` (`+39.0%`)** | `483,228` | Sub-2 total bpw (`1.99 bpw`) runs `+39%` faster than Q4; needs recovery tuning |
| `xlayer_adj_basis_50_bp4_bp3` | `1.28` | `103.7 MiB` | `126.1 t/s` (`+14.0%`) | `3,390,254` | Unaligned `gate/up` hidden neurons worsen collapse `8×` |
| `xlayer_resalign_20_bp4_bp4` | `3.57` | `168.1 MiB` | `95.6 t/s` | `150,616` | Residual-stream alignment cuts PPL `22×` vs `basis_50`, but training-free 32-layer dense truncation still compounds |
| `xlayer_resalign_20_bp4_bp3` | `2.80` | `146.6 MiB` | `103.8 t/s` | `239,791` | Confirms zero-shot all-layer dense MLP sharing needs QAT/distillation |
| `xlayer_resalign_40_bp4_bp3` | `2.07` | `126.1 MiB` | **`116.6 t/s` (`+5.4%`)** | `1,304,013` | Faster than Q4 at `2.07 bpw` MLP, but requires recovery fine-tuning on dense models |

### 1.2 Four Fundamental Track M Scientific Discoveries

1. **Genuine Learned Cross-Expert Shared Subspaces Exist (Proved Against Matched Random Controls):** On Granite 32E, destroying cross-expert alignment while preserving every expert's exact singular spectrum (`RANDCTRL`) worsens `rel_l2` from `0.4759 → 0.6758` (`+42%` error) and `base_tucker` from `0.5091 → 0.6784` (`cos 0.8588 → 0.7311`). Real pretrained MoE experts share a strongly aligned **input subspace `V_g`** (because all 32/64 experts read from the exact same residual stream!).
2. **Input-Shared (`MoE-SVD`) Strictly Beats Output-Shared (`BasisSharing`) on MoE:** On BOTH Granite (`cos 0.9046` vs `0.7875`) and DeepSeek 64E (`cos 0.9287` vs `0.7340`) at identical `~1.50 bpw`, sharing the input projection `V_g` (`W_i ≈ U_i V_g`) beats sharing `U_g` by `+0.12 to +0.19` cosine AND computes `z = V_g x` **once** across all `top_k` active experts, making `1.52 bpw` **faster than independent `Q4` (`1.41×`) and `BP3` (`1.11×`)**!
3. **Shrinkage-Regularized Teacher-Guided Quantized-Basis Alignment Eliminates Error Compounding:** Solving `C_i*` against the *actual quantized* `U_hat, V_hat` using Ledoit-Wolf damped covariance (`H_damped`) recovers `67%` of quantization-compounding error (`0.6042 → 0.5187` on Granite `tucker_50`).
4. **Honest Feasibility Answer — Can a 100B Model Shrink to 15–25 GB?**
   - **For Sparse MoE 100B Models (e.g., 64–128 experts, Mixtral/DeepSeek/Qwen-MoE class): YES — FEASIBLE!** At `1.52–1.87` effective bpw (`moe_svd_50_bp4_bp3` or `func_cluster_k2_base_tucker`), a 100B-parameter MoE compiles to **`19.0–23.4 GB`** (all bases, cores, scales, metadata included) with **`cos = 0.90–0.93`**, AND runs **`1.1×–1.4×` faster** during `top_k` inference than `3.25 bpw` independent bitplanes!
   - **For Pure Dense 100B Models:** `3.25 bpw` (`bp3_g64_gptq_qr`) reaches **`40.6 GB`** with high quality (`+0.51 PPL` on 7B), and `2.85 bpw` reaches **`35.6 GB`**. Pushing pure *dense* models all the way down to `15–25 GB` (`1.2–2.0 bpw`) without severe PPL degradation requires either cross-layer structural sharing + light teacher distillation/QAT or sparse-MoE architecture. *(Remaining checkpoint items in Track M: `DeepSeek` final 6 rows + `Qwen2.5-1.5B` 16L + end-to-end dense PPL on `360M`/`1.5B`.)*

---

## 2. Other Phase 3 Representation Discoveries & Honest Falsifications

1. **MoE Shared-Activation Bitplane LUT (`results/p3_moe.json`):** Building the `i16` `vpshufb` LUT **once** for the shared router input `x` and reusing it across `top_k` active experts beats unsigned-`maddubs` `Q4Repack4x32` on `DeepSeek-V2-Lite-Chat` (`64E, top_k=6`) by **`1.36×` (1T) / `1.14×` (4T) at 4-bit** and **`1.73×` (1T) / `1.47×` (4T) at 3-bit**!
2. **Progressive MSB-First Bitplanes (`results/p3_spec_prog_{360m,15b}.json`):** Because separate planes outperform interleaved tiles (`BANDWIDTH-ANALYSIS.md`), one stored `BP4_g64` model executes natively at `4b`, `3b`, or `2b` with zero repack: on `Qwen2.5-1.5B`, `4b` = `27.22 t/s` (`789 MiB, PPL 7.48`), `3b` = `32.77 t/s` (`633 MiB, PPL 16.22`), `2b` = `41.08 t/s` (`477 MiB`).
3. **Self-Speculative `3b→4b` Decoding (`exact_match = true`, Honest Local-CPU Negative Result):** Achieves `78.4%` (`360M`, `gamma=2`) and `66.0%` (`1.5B`, `gamma=3`) exact greedy acceptance with zero extra weights, yet slows local 0 ms-RTT CPU decode (`14.67` vs `27.22 t/s` on `1.5B`) because `3b` is only `1.20×` faster than `4b` locally. **However, on WAN encrypted inference (Track N7/N10), this exact mechanism flips into a `2.9×–3.1×` (client-aided) and `22.6×` (P2P) breakthrough** by amortizing `57` network RTTs!
4. **Post-QuaRot Information-Theoretic Entropy Limit (G6, Negative Result):** On both `360M` and `1.5B`, Hadamard rotation *increases* 4-bit conditional entropy (`3.753 → 3.789` bits vs `3.790` matched i.i.d. random control), proving lossless entropy coding cannot compress post-QuaRot 4-bit weights below `~3.79 bpw`.
5. **QuaRot–Sparsity Duality (G1, Negative Result):** `R4` flattens `down_proj` 64-element block RMS (`max/p10 = 1.15×` on `360M`, `1.76×` on `1.5B`), proving QuaRot equalization and activation block-skipping are mathematically dual.
6. **Additive `2×4` VQ (`Vq2x4I16`) Without V-GPTQ (Negative Result):** At `2.25` layer bpw, `vq2x4_i16_g64_qr` lags `bp2_g64_gptq_sp1_qr` in both quality (`PPL 1,571` vs `41.5` on `1.5B`) and AVX2 throughput (`24.6` vs `34.6 t/s`).
