# Failed Experiments & Negative Results Log

Scientific honesty requires recording every failed hypothesis, regression, bug, and dead end along with its exact root cause.

## 1. Phase 1 Carryover Negative Results (Confirmed)
- **Weight-to-instruction native code synthesis (Ditto/da4ml on CPU):** `~25×` code expansion, L1i thrashing (32 KiB L1i vs multi-MB `.text`), `1.7–4×` slower than packed SIMD data streams.
- **Exact small-dictionary (`D=2`) lookup compression:** Dictionary overhead + gather latency made it slower than direct Q4 SIMD.
- **Online Huffman/Zstd entropy decompression inside matvec:** Saves `8–13%` storage on disk, but online decode costs `3–10×` latency during token generation (useful only as cold-distribution compression, not hot execution).

## 2. Phase 2 Negative Results & Diagnosed Failures

### F1. Rank-Deficient GPTQ Overfitting (Iteration 3 — Diagnosed & Fixed in Iter 4)
- **Observation:** Running Cholesky-Hessian GPTQ with only `N = 384` tokens (`< K = 1536` for `down_proj`!) and `damp = 0.01` *degraded* held-out PPL vs RTN (`15.60 → 16.43` at 4-bit, `43.21 → 56.15` at 3-bit).
- **Root Cause:** With `N < K`, `H = (2/N) X X^T` has a massive zero-eigenvalue nullspace; small `damp = 0.01` over-amplified inverse directions and overfit calibration tokens.
- **Fix:** Expanded calibration corpus to 12 diverse domains (`1,126` tokens) and raised `damp = 0.05`. Result: 4-bit improved to `14.62` (`-1.81 PPL`), 3-bit to `21.92` (`-34.2 PPL`).

### F2. Post-GPTQ Sparse Residual Double-Counting (Iteration 3 — Diagnosed & Fixed in Iter 4)
- **Observation:** Extracting top-`1%`/`2%` residuals `w_compensated - w_hat` *after* GPTQ made 2-bit PPL explode (`668 → 6,155 → 21,572`).
- **Root Cause:** GPTQ had ALREADY propagated each column's quantization error into all subsequent columns; adding back the error afterward double-counted the correction!
- **Fix:** Switched to SpQR-style **pre-extraction** of salient outliers (`|w| * sqrt(H_jj)`) *before* GPTQ runs on the residual. Result: monotonic improvement (`3-bit: 21.92 → 19.56`; `2-bit: 134.0 → 98.7`).

### F3. AWQ Channel Rescaling (`alpha = 0.5`) Combined with GPTQ (Iteration 3 — Abandoned)
- **Observation:** Applying AWQ `diag(s)` channel scaling before GPTQ hurt both 4-bit (`16.76` vs `16.43`) and 3-bit (`79.17` vs `56.15`).
- **Root Cause:** Diagonal channel rescaling stretches specific weight columns to protect salient activations, increasing weight dynamic range per 32-element block; QuaRot orthogonal Hadamard rotation achieves strict outlier suppression in BOTH weights and activations without stretching scales.

### F4. `vq2x4_calib_quarot` Scale-Refinement Explosion (Iterations 4 & 5)
- **Observation:** Under QuaRot, `CalibVq2x4Block::compile` exploded to `PPL ~1,000,000`, whereas unrotated `vq2x4_calib_orig_q8h` achieved `PPL 126.8` and `vq2x4_vgptq_tiedqr_q8h` (using fixed `rms` block scales without least-squares `opt_s` sign-flipping) remained finite at `PPL 209.5`.
- **Root Cause:** Per-block least-squares re-scaling `opt_s = num / den` with negative/extreme scales interacts pathologically with the `i8` codebook LUT quantization (`max_abs` rescaling per block) when QuaRot makes blocks nearly isotropic with tiny signed correlations.
- **Lesson:** For `i8`-LUT VQ under orthogonal rotations, fixed positive RMS block scales (or exact `i16` LUTs) are required; even then, `i8` LUT quantization noise limits `2×4` VQ accuracy on small 135M models.

### F5. Naive Independent-Additive Knapsack Bit Allocation (Iteration 5a & 5b — Diagnosed & Fixed by Convex Staircase)
- **Observation:** Both raw `ΔKL` (`p2_track_c_mixed.json`) and strictly positive `Fisher-KL` (`p2_track_c_fisher.json`) greedy knapsack allocators produced *worse* PPL at `73.0 MiB` (`31.02` and `28.89`) than uniform 3-bit (`22.00` at `73.1 MiB`)!
- **Root Cause (Mathematical Discovery):** For a *single* tensor perturbed in isolation, `KL(p_base || p_b2) / KL(p_base || p_b3) ≈ 1.45–1.55×`, which is **less than the `2.0×` byte savings** of jumping `4→2` vs `4→3`! So independent-additive knapsack greedily slammed 44–66 tensors straight to 2-bit/VQ while leaving 135 tensors at 4-bit. Across 30 stacked layers, 2-bit noise (`rel_l2 ≈ 0.30`) compounds *non-linearly* (`(1 + σ^2)^L`), destroying perplexity far faster than single-tensor Fisher-KL predicts!
- **Fix:** **Convex Staircase Allocation** (`b4 ↔ b3` strictly in `[3.5, 4.5]` layer BPW, then `b3 ↔ b2` in `[2.5, 3.5]`) slashed PPL by **`-6.83` to `-9.12` PPL** across the entire curve and beat uniform 3-bit at identical size (`20.98` vs `22.00` at `73.2 MiB`).

### F6. Van Loan Nearest Kronecker Product Decomposition (Track G2 — Clean Negative)
- **Observation:** Even `K = 32` Kronecker product terms (`7.6%` of original parameters) capture only `11.51%–11.56%` of Frobenius energy on SmolLM2 MLPs (`res_rel_l2 = 0.940`) and `5.46%` on Granite MoE expert 0 (`K = 16`).
- **Conclusion:** Pretrained dense transformer and MoE weight matrices do not possess exploitable Kronecker product structure.

### F7. L1i-Safe Tiny Rank-8 Operator + 3-bit Residual (Track G3 — Clean Negative)
- **Observation:** On `L0.k_proj`, `tiny_r8 + b3` (`60.7 KiB`) had worse error (`0.1157` vs `0.0900`) and was **`2.06×` slower** (`10.9 µs` vs `5.3 µs`) than pure `b4` (`62.2 KiB`). On `L15.gate_proj`, it improved error by only `0.007` while adding `+56%` latency (`31.8 → 49.6 µs`).
- **Conclusion:** An extra low-rank residual pass adds memory reads and dispatch overhead strictly dominated by giving those same bytes to an extra bitplane.

### F8. Cross-Expert Mean / K-Means Weight Sharing on Granite-3.1-1B-MoE (Track G4a — Negative for Weight Clustering, Positive for Shared-LUT Dispatch)
- **Observation:** Across all 32 Granite-3.1-1B-MoE experts (`[1024, 1024]`), pairwise cosine similarity is near zero (`max |cos| = 0.0189`, `mean |cos| = 0.0034`). Global mean explains `3.40%` (`≈ 1/32`), `K=4` clusters `12.72%` (`≈ 4/32`), and `K=8` clusters `25.16%` (`≈ 8/32`) — essentially pure dimensionality counting with no weight-level clustering!
- **Pivoted Win:** While weight deltas don't compress across experts, the **8 active experts per token share ONE input vector**, so our shared-input `vpshufb` LUT dispatch delivered **`1.70×` (exact 4-bit)** and **`2.01×` (3-bit)** real speedup at 4T!

### F9. Sub-3.0 Total Effective BPW Quality Wall on Tiny 135M Dense Models (Honest Limit)
- **Observation:** On SmolLM2-135M, `28.3M` of its `134.5M` parameters (`21.0%` of the entire model!) sit in the tied `49152 × 576` vocabulary table. Dropping the entire 135M model below `3.0 total effective bpw` (`≤ 48.1 MiB`) requires pushing transformer layers to `2.5–2.6 bpw` (or the tied head to 3-bit), where post-training quantization without QAT degrades held-out PPL to `78–152` (vs `13.39` FP32).
- **Important Scaling Caveat:** Larger models have *much* lower vocabulary fraction (`~6%` on 1.5B) and far higher parameter redundancy — confirmed by our `SmolLM2-360M` 3-bit result (`PPL 14.24`, only `+1.98` over Q4_MSE vs `+7.13` on 135M!). Sub-3.0 bpw PTQ is far more viable at `≥ 1B–7B` scale than at `135M`.
