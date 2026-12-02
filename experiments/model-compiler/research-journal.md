# Phase 2 Autonomous Research Journal

Chronological engineering and scientific log of the Phase 2 overnight investigation inside `experiments/model-compiler/`.

---

### Iteration 1 — Baseline Quality Audit (§17) & Multi-Task Quality Suite (§19)
- Built a reproducible 4-passage held-out evaluation suite (`296` tokens across science, algorithms, probability, history) measuring exact PPL, Logit KL divergence vs FP32, Top-1/Top-5 token agreement, and 5 capability probes.
- Audited 10 quantization configurations on `SmolLM2-135M-Instruct` (`results/p2_audit.json`).
- **Key Discovery:** `q8_0_all` matched FP32 (`PPL 13.386` vs `13.394`, `KL 0.0040`, `Top-5 100.0%`), proving the runtime forward pass is bug-free. Q8_0 activation quantization contributed only `+0.03 PPL`. The *entire* Phase 1 Q4 quality loss (`23.227` vs `13.394`) came from naive `amax/7.0` block scales (`Q4_0_MSE` gave a **free `-5.66 PPL` drop to `17.568`** at 0 extra bytes, beating even 5.01-bpw asymmetric `Q4_1` `18.656`!) plus quantizing the tied `embed_tokens`/`lm_head` (`Q8_0` head dropped PPL further to `15.902`).

### Iteration 2 — Zero-Alloc Runtime, Shared-Input LUT Fusion & Physical-Core Thread Scaling (Tracks D & E)
- Designed `FastLlamaModel` + `DecodeWorkspace` + `PreparedAct` (`runtime/src/fast_kernels.rs`, `fast_llm.rs`), eliminating ~650 per-token heap allocations, precomputing RoPE tables, fusing Q/K/V (`exec_fused_qkv`, 3× LUT reuse, 1 Rayon barrier) and Gate+Up+SwiGLU (`exec_fused_gate_up_swiglu`, 2× LUT reuse, L1-resident activation), and interchanging the AVX2 bitplane inner loops (`gp` outside `p` → 4× fewer `vpshufb` LUT reloads).
- Ran a full 1T / 2T / 4T / 8T sweep (`results/p2_track_d_mt.json`).
- **Key Discovery:** On our 4C/8T Kaby Lake CPU, **4 physical cores beat 8 hyperthreads by 11–18% on EVERY kernel**! Furthermore, once loops were interchanged, **EXACT `i16` `bp4_exact_fused`** (`212.7 tok/s` 4T, `PPL 17.591`) beat approximate `i8` `bp4_tmac_fused` (`199.2 tok/s` 4T, `PPL 17.874`) because `ensure_i16_lut` uses pure integer additions with zero float division. `bp4_exact_fused` beat our upgraded `q4_mse_fused` at **1T (`+21.0%`), 2T (`+18.8%`), 4T (`+11.0%`), AND 8T (`+2.9%`)**, nearly doubling Phase 1's `107.5 tok/s`!

### Iterations 3 & 4 — QuaRot Hadamard Basis Transforms, 12-Domain Cholesky-Hessian GPTQ, Balanced-Odd Grids & SpQR Sparse (Tracks B & A)
- Implemented exact global orthogonal Hadamard rotation `R = (DCT_m ⊗ H_{2^k}) diag(s)` (`compiler/src/basis.rs`) + online block-FWHT `R_4` on `down_proj` (`< 1.5 µs/layer`). Verified FP32 exactness (`KL = 0.0000000`) and outlier crushing (`L15.down_proj` kurtosis `4.59 → 3.00`, `max/rms 16.58 → 4.91`).
- Diagnosed and fixed rank-deficient GPTQ overfitting (expanded calibration from 384 → **1,126 tokens across 12 disjoint domains** + `damp = 0.05`) and post-GPTQ sparse double-counting (switched to SpQR pre-extraction before GPTQ).
- Invented and benchmarked **Balanced-Odd Bitplane Grids** (`{-7,-5,-3,-1,+1,+3,+5,+7}` for 3-bit, `{-3,-1,+1,+3}` for 2-bit), evaluated in exact AVX2 `vpshufb` via `2 * sum_bp - (2^b - 1) * block_sum_x`. Beat Two's-Complement 3-bit by `-2.41 PPL` (`21.92` vs `24.33`) at 0 extra bytes and `200+ tok/s`!
- Achieved `b4_gptq_quarot_q8h` **PPL `14.64` (`Top-5 100.0%`)**, `b3_bal_qr_sp05p_q8h` **PPL `19.56`** (vs `398.8` RTN), and `b2_bal_qr_sp2p_q8h` **PPL `98.7`** (vs `13,719` RTN).

### Iteration 5 — Tied-Head QuaRot, Vector-GPTQ, SVD-LLM, 210-Tensor Fisher-KL Profiling & Convex Staircase Allocator (Tracks A, B, C)
- Invented **Tied-Head QuaRot** (`FastResidualRotation::apply_r` / `apply_rt` in `O(d(log p2 + m))`, `< 2 µs/token`), preserving 100% tied `embed_tokens`/`lm_head` (`KL = 0.0000000`, `ΔPPL = +0.00001`) while saving **15.2–28.7 MiB** on SmolLM2-135M! Enabled **`b4_gptq_tiedqr_bp4h` (`72.27 MiB`, exact Q4 size, `PPL 15.897`, `Top-5 99.7%`, `199.8 tok/s` 4T)**!
- Implemented and verified **SVD-LLM** (`compiler/src/svdllm.rs`): on `L0..L5 k_proj` (`r=64`, saving 51% bytes), slashed KL divergence by **43%** vs naive SVD (`0.2775 → 0.1579`, `PPL 17.07 → 14.99`, `Top-1 76.0% → 83.4%`).
- Profiled all **210 transformer tensors** individually (`results/p2_sensitivity_fisher.json`) and discovered why naive independent-additive knapsack fails (single-tensor Fisher-KL ratio `~1.5×` for 2b vs 3b underestimates multi-layer variance compounding, causing premature 4→2 jumps).
- Built the **Convex Staircase Mixed-Precision Allocator** (`b4↔b3` strictly in `[3.5, 4.5]` layer BPW + SVD-LLM on early `k_proj`, then `b3↔b2` in `[2.5, 3.5]`), slashing PPL by **`-6.8` to `-9.1` PPL** across the entire curve: **`stair_l375_bp4h` (`62.89 MiB`, `3.92 bpw`, `-13%` vs Q4) hit `PPL 20.928` at `214.6 tok/s` (4T)**, beating Phase 1 Q4 on size, quality, AND `2.00×` speed simultaneously!

### Iteration 6 — Track G Unconventional Math & Granite-3.1-1B-MoE Subspaces
- Tested Van Loan Nearest Kronecker Product (G2: clean negative — only 11.5% energy at `K=32` on MLPs), L1i-safe tiny rank-8 operator + 3-bit residual (G3: clean negative — slower and worse than pure 4-bit), and Granite-3.1-1B-MoE 32-expert structure (G4: weight clusters are near-orthogonal `max_cos = 0.0189`, shared input subspace captures `43.4%` at `r=256`).
- **Breakthrough in G4:** Benchmarked **8-active-expert shared-input `vpshufb` LUT dispatch** (`Granite top_k = 8`), achieving **`1.70×` speedup at exact 4-bit (`224 → 132 µs`)** and **`2.01×` at 3-bit (`112 µs`)** on 4T!

### Iteration 7 — §16 Larger-Model Scaling Validation (DRAM-Bandwidth Regime: 360M & 1.5B)
- Validated on **`SmolLM2-360M-Instruct` (`194.3 MiB >> 8 MiB L3`)**: `bp4_exact_fused` beat `q4_mse_fused` by **`+31.0%` at 1T (`40.6` vs `31.0 tok/s`)** and **`+7.1%` at 4T (`91.8` vs `85.7 tok/s`)**; our **Tied-Head QuaRot 3-bit BalancedOdd GPTQ (`156.8 MiB`, `3.64 bpw`, `-19.3%` smaller)** achieved **`100.5 tok/s` (`+17.3%` faster than Q4 4T, `+57.7%` at 1T)** and slashed uncalibrated 3-bit RTN PPL from **`930.34 → 14.24` (`65.3×` improvement!)**.
- Validated on **`Qwen2.5-1.5B-Instruct` (`828.4 MiB`, 100× larger than L3 — pure DDR4 regime!)**: **`bp4_exact_fused` delivered `+45.2%` faster 4T decode (`25.7` vs `17.7 tok/s`, saturating `22.3 GB/s` DDR4 bandwidth!)** and **`-34.9%` faster TTFT (`399` vs `613 ms`)** at identical size and identical quality (`PPL 8.136` vs `8.123`)! `bp3_bal_fused` reached **`32.1 tok/s` (`+81.4%`, `22.6 GB/s`)**!

### Iteration 8 — `.latent` v2 Packaging, Compile Cache, Standalone SSE Executable, 12/12 Tests & 9/9 Charts
- Upgraded `.latent` to v2 (`compiler/src/format.rs`) with `CalibBitplane`, `Q8_0`, Tied-Head QuaRot seed, and online FWHT signs; added content-addressed `CompileCache` (`compiler/src/cache.rs`); added real token-by-token **Server-Sent Events (`stream: true`)** to `serve_fast_local_http` (`127.0.0.1` loopback only); passed **12/12 correctness tests**; generated `pareto-frontier.json`, `experiment-log.jsonl`, `best-candidates/`, `results/p2_master_summary.csv`, and all **9 SVG charts**.
