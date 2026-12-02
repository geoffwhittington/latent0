# Potential Research Papers & Publishable Contributions (`experiments/model-compiler`)

> Living research manuscript tracker capturing publishable hypotheses, theorems, empirical findings, honest negative results, and target venues from Phases 1–3, Track L (Larger-Than-RAM In-Binary Chunk Streaming), Track M (Global Cross-Tensor Structural Compilation), and Track N/N10 (Cryptography-Aware Model Compilation & Peer-to-Peer Encrypted Execution Pipelines).
>
> *Status: Continuously updated as Phase 3 / Track M / Track N / Track L experiments complete. All reported numbers below are strictly measured on local hardware (Intel Core i7-7820HQ, 4C/8T, AVX2+FMA+F16C, 30 GiB DDR4, Samsung 990 EVO Plus NVMe).*

---

## Paper Candidate 1: **Bitplane-Compiled Native LLMs: Beating Hand-Tuned `llama.cpp` on Commodity CPUs via Tied-QuaRot, Group-Scaled Balanced-Odd Bitplanes, and Alignment-Preserving Progressive Layouts**

- **Target Venues:** MLSys / OSDI / SOSP / ASPLOS / NeurIPS Systems Track
- **Core Scientific Question:** Can offline, hardware-aware compilation of pretrained weights into SIMD-native bitplane programs beat heavily hand-tuned native `llama.cpp` (`-march=native`, AVX2+FMA+REPACK+LLAMAFILE) on identical CPU hardware across `135M -> 360M -> 1.5B -> 7B`?
- **Key Novel Contributions & Measured Evidence:**
  1. **Hardware Roofline Proof:** Measured physical DDR4 ceiling (`33.36 GB/s` 4T) shows `llama.cpp Q4_0` already achieves `79%–87.5%` of physical DRAM bandwidth on `1.5B–7B` (`26.4–29.2 GB/s`). Therefore, beating `llama.cpp` by `>= 20%` on DRAM-bound LLMs *cannot* come from microkernel tuning alone—it mathematically requires shrinking bytes/weight (`<= 3.25 bpw`) while saturating `>= 80%` DDR4 bandwidth AND preserving Q4-class perplexity.
  2. **Identical-Weight Parity + 1T Win:** Our unsigned-nibble `_mm256_maddubs_epi16` + 1-XMM-bias `Q4Repack4x32` with `<0.3 us` atomic `FastSpinPool` matches `llama.cpp` within `0.6%` at 4T on `Qwen2.5-7B` (`6.76` vs `6.80 tok/s`, `28.98 GB/s` = `86.9%` DDR4) and beats `llama.cpp` by `+6.8%` at 1T (`2.97` vs `2.78 tok/s`) on 100% bit-identical `Q4_0_MSE` weights.
  3. **Tied-Head QuaRot + Hadamard-Block-Aligned (`256×256`) Streaming GPTQ + `B=64/128` Balanced-Odd Bitplanes:**
     - Eliminates `42 GiB` dense `down_proj` Hessian OOM on `1.5B`/`7B` via layer-by-layer streaming calibration with 256-wide Hadamard-block Cholesky (`77×` less RAM, `5,400×` faster Cholesky on `7B`).
     - **Calibrated `Qwen2.5-7B` Beats Native `llama.cpp`:** `bp3_g64_gptq_qr` (`3,113.6 MiB`, `-23.8%` smaller than `Q4_0_MSE`, `PPL=7.651` vs `7.139`) achieves **`8.10 tok/s` 4T (`+19.1%` vs `llama.cpp 6.80`) / `3.35 tok/s` 1T (`+20.5%` vs `2.78`)** (`8.37 tok/s` unrotated); `sub3_mixed_285bpw_qr` (`2,804.4 MiB`, `-31.4%` smaller, `2.85` layer bpw, `PPL=10.981`) achieves **`8.80 tok/s` 4T (`+29.4%`) / `3.56 tok/s` 1T (`+28.1%`)**! Full 28-layer `FastResidualRotation` (`224×` faster than dense `O(d^2)`) + streaming calibration compiled in `796 s` (`13.3 min`) on 4 CPU cores.
     - Beats `llama.cpp Q4_K_M` on **`Qwen2.5-1.5B`**: `bp3_g64_gptq_qr` (`633 MiB`, `-32.7%` smaller, `PPL=9.96`) runs at **`32.0 tok/s` (`+19.0%`)**; `bp4_g64_gptq_qr` (`789 MiB`, `-16.0%` smaller) achieves **`PPL=7.869`**, beating `Q4_0_MSE` (`8.101`) while smaller; `sub3_mixed_285bpw_qr` (`572 MiB`, `2.86` layer bpw) hits **`34.3 tok/s` (`+27.5%`)**.
  4. **Counter-Intuitive Microarchitectural Discovery (Falsified Interleaving Hypothesis):** Separate MSB-first bitplane arrays (`planes[0..B]`) **outperformed** single-stream interleaved bitplanes (`+14%–21%` at 1T, `+4.7%` at 4T on `7B`) because `3×32B = 96B` causes every odd AVX2 load to split across 64-byte cache-line boundaries, while Kaby Lake's L2 hardware prefetcher effortlessly tracks 3 aligned streams. This yields **MSB-first progressive precision (`4b -> 3b -> 2b` from one stored model)** at *negative* steady-state overhead!
  5. **MoE Shared-LUT Amortization:** On `DeepSeek-V2-Lite-Chat` (64 experts, `top_k=6`), computing the `i16` activation `vpshufb` LUT ONCE across active experts beats unsigned-`maddubs` `Q4Repack4x32` by **`1.36×` (1T) / `1.14×` (4T) at 4-bit** and **`1.73×` (1T) / `1.47×` (4T) at 3-bit**.
- **Honest Negative Results Included (Strengthens Paper Rigor):**
  - *Post-QuaRot Information-Theoretic Limit:* Hadamard rotation *increases* 4-bit marginal entropy (`3.753 -> 3.789` bits vs `3.790` matched i.i.d. random control), proving lossless entropy coding / arithmetic CSE cannot compress post-QuaRot weights below `~3.79 bpw`.
  - *QuaRot–Sparsity Duality:* `R4` Hadamard equalization flattens SwiGLU `down_proj` 64-element block RMS (`max/p10 = 1.15×–1.76×`), proving QuaRot and naive activation block skipping are mathematically dual.
  - *Additive `2×4` VQ (`Vq2x4I16`) Without V-GPTQ:* Even with exact `i16` split LUTs, 2.25 bpw 2×4 VQ lags `BP2+SpQR` on both PPL (`1,571` vs `41.5` on `1.5B`) and AVX2 throughput (`24.6` vs `34.6 tok/s`).
  - *Local CPU Self-Speculative Decoding:* MSB-first `3b->4b` achieves `66%–78%` exact greedy acceptance with zero extra draft weights (`exact_match=true`), yet slows local CPU decode (`14.7` vs `27.2 t/s` on `1.5B`) because `3b` drafting is only `1.2×` faster than `4b` and `M=4` LUT verification is compute-bound—motivating **Network-RTT-Amortized Speculative Verification (Paper Candidate 4 / Track N7)**!

---

## Paper Candidate 2: **Self-Contained Larger-Than-Memory Model Executables (`.latent` v3): Page-Aligned In-Binary Chunk Streaming & Double-Buffered Ring Execution**

- **Target Venues:** USENIX ATC / EuroSys / FAST / MLSys Short Paper
- **Core Idea:** Compiling a `7B–72B` LLM into a **single native executable binary** (`L0BUNDL3`, 4 KiB page-aligned layer chunks, single-row `pread` embedding lookup, zero-copy borrowed execution over `&[u8]` slices) that runs strictly larger-than-RAM models directly out of itself under rigid `VmHWM` budgets (`512 MiB`–`2 GiB`), comparing `Resident`, `MmapEvict` (`MADV_WILLNEED` + `MADV_DONTNEED`), double-buffered `PreadRing` (`+ POSIX_FADV_DONTNEED`), `ZstdRing` (SSD I/O vs CPU decompression trade-off), and `Hybrid(ram_budget_mib)`.
- **Key Verified Empirical Results (`runs.latent0.com/2026/11/27/mc-track-l-stream-v3-gt-ram/`):**
  1. **Real `38.11 GiB` (`39,022 MiB`, 80-layer) `Qwen2.5-72B-Instruct` single binary running on a `30 GiB` physical RAM laptop:**
     - `PreadRing` (`--drop-cache` cold NVMe): **`3.02 GB/s` sustained cold NVMe streaming (`100%` of measured Samsung 990 EVO+ roofline!)**, `253.5 ms` startup, `VmHWM = 1,684.1 MiB` (`23.2×` smaller than binary), `0.0751 tok/s`.
     - `MmapEvict`: **`219.5 ms` startup**, **`VmHWM = 739.5 MiB` (`52.8×` smaller than binary)**, **`curRSS = 72.3 MiB` (`540×` smaller than binary!)**, `0.0566 tok/s` (`2.27 GB/s`) — proving double-buffered `PreadRing` beats `MmapEvict` by **`+33%`** in the true larger-than-RAM regime!
     - `Hybrid (4096 MiB)`: pins `6/80` layers, hits **`0.0804 tok/s`** (`+7.0%` over cold `PreadRing`).
  2. **`Qwen2.5-7B-Instruct` (`3,126.1 MiB` single binary):** `MmapEvict` achieves **`8.01 tok/s` (`92.0%` of `8.71 tok/s` resident)** at **`221.4 ms` startup (`9.3×` faster)** and **`73.0 MiB` steady RSS (`39.7×` smaller!)**; `Hybrid (2048M, cold)` hits `1.59 tok/s` (`+85%` vs cold `PreadRing 0.86 tok/s`).
  3. **Honest Negative Result (`ZstdRing` on `1.5B`):** `zstd=3` saves only `-2.1%` (`765.4 -> 748.9 MiB`) on post-quantized 3-bit bitplanes while slowing cold NVMe streaming **`-37%`** (`3.16 -> 2.00 tok/s`).

---

## Paper Candidate 3: **Global Cross-Tensor Structural Compilation (`Latent0-TuckerBit`): Sub-2-Bit Models via Shared Mathematical Operators and Teacher-Guided Quantized-Basis Core Alignment**

- **Target Venues:** ICML / ICLR / NeurIPS
- **Core Idea:** Unifying and extending Basis Sharing (ICLR'25), MoE-SVD (ICML'25), D²-MoE (ICML'25), Sub-MoE, and GS-MoE into a compiler-driven global operator factorization:
  $$W_i \approx W_{\text{base}, g} + \hat U_g^{\text{BP4}} \cdot \hat C_i^{\text{BP3/2}} \cdot \hat V_g^{\text{BP4}} + R_i$$
  with three distinct advances:
  1. **Ledoit-Wolf Shrinkage-Regularized Teacher-Guided Quantized-Basis Core Alignment:** Solving $C_i^* = (\hat U_g^T \hat U_g + \lambda I)^{-1} (\hat U_g^T D_i H_{\text{damped}} \hat V_g^T) (\hat V_g H_{\text{damped}} \hat V_g^T + \lambda I)^{-1}$ *after* quantizing shared bases $(\hat U_g, \hat V_g)$ recovers **`67%`** of quantization-compounding error (`0.6042 -> 0.5187` on Granite 32E `tucker_50`) and prevents low-sample overfitting (`1.43 -> 0.4230`).
  2. **Shared-Input (`MoE-SVD`) Sub-1.5-bpw & Sub-0.6-bpw Speed Breakthrough:** Executing $z = V_g x$ ONCE across `top_k` active experts with zero dense reconstruction on **`DeepSeek-V2-Lite-Chat` (64 experts, `184.55M` params, `top_k=6`)**:
     - `moe_svd_50_bp4_bp3` (**`1.52` eff. bpw**, `2.96×` smaller than Q4): **`rel_l2 = 0.3665`, `cos = 0.9287`, `top6 = 162.0 us`** — **faster than BOTH independent `Q4_0_MSE` (`228.7 us`, `1.41×`) AND independent `BP3_g64` (`179.3 us`, `1.11×`)**!
     - `moe_svd_70_bp4_bp2` (**`0.59` eff. bpw**, `7.63×` smaller than Q4): **`rel_l2 = 0.5293`, `cos = 0.8456`, `top6 = 87.7 us`** (**`2.61×` faster than Q4, `1.42×` faster than BP2**)!
  3. **Matched Spectrum-Preserving Random Controls:** Proved genuine learned cross-expert subspace alignment on `Granite-3.1-1B-MoE` 32E: real `tucker_50_fp16` (`0.4759, cos=0.8774`) vs `RANDCTRL_tucker_50_fp16` (`0.6758, cos=0.7335`); real `func_cluster_k2_base_tucker_bp4_bp3` (`1.87 bpw`, `0.4730, cos=0.8790`) vs `RANDCTRL` (`0.6784, cos=0.7311`, `-30.3%` error reduction). Confirms `100B -> 19–23 GB` is feasible for sparse MoE at `1.5–1.9 bpw`!

---

## Paper Candidate 4: **Cryptography-Aware Model Compilation & Peer-to-Peer Encrypted Execution Pipelines (`Track N` + `N10`)**

- **Target Venues:** IEEE S&P / USENIX Security / ACM CCS / PETS / MLSys
- **Core Idea:** Moving cryptographic complexity from interactive runtime into **offline model compilation**, combining:
  1. **Formal Security Rejection of Standalone Basis Transforms (`N1`):** All 5 transform families (`RandomOrthogonal`, `SignedPermutation`, `HadamardSigned`, `BlockDiagonal4x4`, `AffineDiagShift`) broken to `1.6e-15..2.4e-14` by known-plaintext solve AND `cos = 1.0000` by zero-plaintext public-weight Gram matching — formally rejected as standalone privacy and confined to `QuaRot` preprocessing.
  2. **Exact Zero-Overflow `Z_{2^32}` Modular Ring (`N2` + `N5` + `N8` + `N9`):** Cuts online wire payloads **`2.82×–2.87×`** and worker compute **`2.5×–2.9×`** vs Shamir `F_{2^61-1}` across `135M–7B`, with crash-safe strict one-time `OneTimeMaskStore` and `2× Freivalds` (`57 us–2.93 ms`, catching 1-bit tamper across all 4 models).
  3. **Track M × Cryptography Co-Design (`N3` + `N4`):** Real `>=128-bit` post-quantum packed-SIMD BGV (`N=4096, 59-bit q, t=65537`, compile-time NTT diagonals + BSGS) achieves `max_abs_integer_error = 0` on `576×576` (`1,012.5 ms`, `64 KiB` ct) and shrinks via Track M cores to **`439.0 ms` (`2.31×`, `256×256`)** and **`292.1 ms` (`3.47×`, `128×128`)**; on Granite 32E, client holds only `0.46 MiB` (`2.58%` of Q4) while cutting protected dim `2.29×`.
  4. **Network-RTT-Amortized Progressive Speculative Verification (`N7`) + Live TCP P2P Encrypted Shard Pipelines (`N10`) + Public-Key-Bound Compiled Shards (`N11`):**
     - At `30 ms` WAN RTT, `PrivateHybridStructuralSpec` lifts `Qwen2.5-1.5B` `0.42 -> 1.22 tok/s` (`2.90×`) and `Qwen2.5-7B` `0.31 -> 0.95 tok/s` (`3.06×`).
     - Live 4-shard TCP P2P pipeline (`N10`) achieves `12.30 ms` (`M=1`, `exact=true, transcript_ok=true`), `17.61 ms` (`M=4`, `4.40 ms/tok`), **strictly `0 B` Coordinator payload relay** (`5,120 B` control-plane), **`9.53 ms` live crash auto-failover** (`exact=true`), and P2P Beaver MPC (`21.1 us`, `9.2 KiB` P2P) yielding **`22.6×` (`30 ms` WAN) to `43.6×` (`100 ms` WAN)** speedup over coordinator-Shamir!
     - **Public-Key-Bound Compiled Disk Shards (`N11`, `L0PKSH01`):** Real RFC 7748 X25519 HPKE (`+64 B`, `158 us` on 7B vector, verified against Section 6.1 test vectors): **Backend A (`PkSealedMpc2P`)** runs 4 disk shards with `L0HOP001` worker binary handoff + `2× Freivalds` + `L0RESP01` recipient-only response in **`3.51 ms` (`135M`), `8.24 ms` (`1.5B`), `42.42 ms` (`7B`)** with `0` intermediate client RTTs (`exact = TRUE`). **Backend B (`LeveledRnsBgv`, asymmetric `59+50 = 109`-bit RNS at `N=4096`, `>=128-bit` PQ)** with **true public-key encryption** and **exact inter-shard modulus switching (`Q -> q_0`, `0.6 ms`, `128 KiB -> 64 KiB`)** eliminates N10's depth-2 wraparound and achieves **`MAX_INT_ERR = 0`** across 2 consecutive FHE shards (`1,147.5 ms` `128×128`, `1,696.3 ms` `256×256`) with zero collusion assumption!

---

## Cross-Cutting Themes Worth Highlighting Across All Papers

1. **Co-Designing Representation, Hardware Layout, and Cryptography:** The same `B=64` 3-bit/4-bit quantized arithmetic + Track M shared subspaces that beat `llama.cpp` on local CPU *simultaneously* unlock exact `Z_{2^32}` encrypted payloads, smaller 128-bit BFV BSGS cores, and faster NVMe chunk streaming!
2. **Scientific Honesty & Falsified Hypotheses as First-Class Results:** Every negative result (interleaved bitplane cache-line splits, post-QuaRot entropy increase, QuaRot–sparsity duality, standalone N1 transform cryptanalysis, local-CPU self-speculative compute bottleneck, uncompensated 2×4 VQ collapse) directly informed a stronger architecture!

---

## Paper Candidate 5: **Outlier-Safe Low-Round Cryptographic Compilation for Real-Weight LLMs (Phase 5)**

- **Target Venues:** IEEE S&P / USENIX Security / ACM CCS / MLSys
- **Core Scientific Discovery:** Applying modular bounded FSS splines (`[-32, 32)`) to real pretrained LLMs fails catastrophically (`cos = -0.16` on `SmolLM2-135M` layer 11 due to a real `|h| = 24,120.1` massive activation spike, `S = 5.88 × 10^8`).
- **Key Contributions & Measured Evidence (`docs/PHASE5_CRYPTO_COMPILATION.md`, `results/phase5_runs/`):**
  1. **Unbounded Dual/Triple-Payload 32-bit/64-bit DCF Splines (`DcfSplineKey32Trunc`, `DcfSplineKey64Trunc16`)** with 4-way pipelined AES-NI Fixed-Key MMO PRG, quantized-slope intercept consistency (`slope_eff`), and `2^{44}` `down_proj` scaling (`±262,144` dynamic range).
  2. **Whole-Graph 2PC Compiler (Matrix-Beaver GQA Attention + Batched Prefill + Fused Gate/Up-SiLU-ABY2.0):** Cuts rounds **`5.8×`** (`4,044 -> 694` on 135M; `3,776 -> 648` on Qwen2.5-7B), cuts online wire traffic **`7.2×–10.8×`** (`447.7 -> 41.75 MB/tok` on 7B), speeds `15 ms` WAN prefill TTFT **`14.9×`** (`289.3 s -> 19.4 s`), and preserves **`100%` top-1 agreement (`cos = 0.981–0.9999`)** across `135M -> 360M -> 1.5B -> 7B`.
  3. **Honest Trade-Off Documentation:** Quantifies offline key volume (`~1.3 GB/tok` on 7B, bounded to `< 2 GB` RAM via rolling 1-token refill) and local 0 ms CPU compute trade-off (`0.95` vs `2.11 tok/s` on 135M) vs `4.3×–14.9×` WAN speedup.

---

## Paper Candidate 6: **One Compiled Artifact Format (`L0ART003`) for Multimodal & Calibrated System One Decision Execution (Phases 6–8)**

- **Target Venues:** MLSys / OSDI / USENIX ATC
- **Core Idea:** Unifying autoregressive LLMs, BERT embeddings (`2PC cos = 0.9949`), VLMs (`SmolVLM-256M` 2PC visual-patch decoding `cos = 0.9988, top1_match=true`), multi-stage persistent-latent diffusion (`SD-Turbo`), audio (`MMS-TTS VITS -> Whisper ASR`, `MusicGen EnCodec`), and calibrated **Laya System One** decision models (`convaiinnovations/laya`, `91.7%` acc, `Brier = 0.0496`, **Protected 2PC decision head `max |p_2pc - p_nat| = 0.000449`**) under one `ExecutionGraph` IR, one signed `L0ART003` format, strict non-downgrade security validation, `0 B` coordinator data plane, progressive `Q4 + Q4_residual` families (`14.3×` lower error, `-28.3%` storage), and an offline C ABI (`liblatent0_ffi`).

---

## Paper Candidate 7: **Closing the 288× Interactive Communication Gap in Private Distributed LLMs: Zero-Wrap `Z_{2^{128}} → Z_{2^{64}}` Local Truncation, Persistent ABY2.0 Masked KV Caches, and Metro Execution Islands (Phase 9)**

- **Target Venues:** IEEE S&P / USENIX Security / ACM CCS / OSDI / MLSys
- **Core Scientific Contributions & Measured Evidence (`docs/PHASE9_*.md`, `results/phase9_runs/`):**
  1. **Zero-Wrap `Z_{2^{128}} → Z_{2^{64}}` Local Shift Theorem:** Proves that lifting linear matvecs to `Z_{2^{128}}` makes local right-shift `((x_0 >> s) as u64) + ((x_1 >> s) as u64)` wrap-free with probability `1.0` for all `1 <= s <= 64` (since `2^{128-s} ≡ 0 mod 2^{64}`), eliminating **100% of linear-layer truncation rounds & wire (`141` rounds and `13.4 MB/tok` on `Qwen2.5-7B` → `0` rounds, `0 B`)**.
  2. **Persistent ABY2.0 Masked KV Cache (`O(seq) → O(1)` KV Wire):** Opens `Delta_K, Delta_V` once on append, slashing `seq = 512` wire **`9.8×`** on `SmolLM2-135M` (`61.7 → 6.27 MB`) and `~80×` on `Qwen2.5-7B` `Q·K + P·V` (`~350 MB → ~4.3 MB`).
  3. **Unified 5-Backend Evaluation + Live 0-Round FHE CLI (`N = 4096`, `>= 128-bit` PQ):** Standalone 0-round FHE worker executes SIMD `PolySiLU-2` (`128→64 KiB`, `22.7 ms`, `cos = 1.000000`, `0` secret keys) while quantifying the 140-level bootstrapping wall on 28L 7B; Zero-Dealer `RSS3P` cuts offline state `1.59 GB → 96 B` (`140` rds, `9.49 MB/link`); **`HybridExecutionIsland`** achieves **`1.66 tok/s` (`Qwen2.5-7B`, `168 KiB` WAN wire, `3` WAN hops)** and **`9.24 tok/s` (`SmolLM2-135M`, `9.2 KiB` WAN wire, `1` WAN hop)** at `30 ms` WAN!
  4. **Honest Falsification of Post-Training Crypto-Friendly Compilation (`Track Q/W`) & MoE Routing Leakage (`Track S`):** Across 20 real-weight experiments on `SmolLM2-135M/360M`, `RMSNorm` is proven to act as a Lyapunov residual stabilizer (`ConstNorm` explodes to `NaN`), `DWR-PolySiLU-3 + Dual Ridge` beats uniform `PolySiLU-2` by `83.1×` PPL on `360M` (`7,763 → 93.46`) and beats degree-4 (`78,259`), and `QuadAttn` retains `75.6%–82.9%` top-5 zero-shot—yet ALL post-training replacements fail `<= 10%` PPL without end-to-end distillation. On real 32-expert `Granite-3.1-1B-MoE`, revealing top-8 expert IDs cuts wire `2.99×` (`10.64 → 3.56 MB`) but leaks `4.78 bits/tok` (`66.7%` single-token prose-vs-code accuracy, `>98%` over 10 tokens).

---

## Paper Candidate 8: **Formalizing Zero-Wrap Local Ring Truncation, Metropolitan Execution Islands, and Pretrained Model Suitability for Zero-Retraining Private AI (Phases 10–13)**

- **Target Venues:** USENIX Security / IEEE S&P / OSDI / MLSys
- **Core Verified Contributions (`docs/PHASE10_*.md`..`PHASE13_*.md`, `docs/SECURITY_CAPABILITY_MATRIX.md`, `results/phase{10,11,12,13}_runs/`):**
  1. **Formal Proof & Exhaustive Audit of `Z_{2^{128}} → Z_{2^{64}}` Local Shift:** Algebraically proven and verified across `108,544` exhaustive `Z_{256} → Z_{16}` pairs (`0` wrap failures, `<= 1` LSB) and `100,720` adversarial `Z_{2^{128}} → Z_{2^{64}}` 2PC+RSS3P trials (`0` failures), paired with outlier-safe `u64` `OutlierSafeRmsPrepV10` (`cos > 0.9999` on real `-24,120` Layer-11 spikes, lifting 32-layer `SmolLM2-360M` to `cos = 0.9933`), Ed25519-authenticated HPKE hops, cross-island share refresh, and active-malicious SPDZ-MAC nonlinear checks.
  2. **Honest Lattice Estimator Correction & `N = 8192` `>256b` PQ Non-Interactive CKKS:** Exposes that ternary-secret `N = 4096, log2(Q) = 100` reaches only `101.2b` conservative quantum Core-SVP (`127.9b` BDGL16), upgrading shallow decision heads (`convaiinnovations/laya`) to **`N = 8192, Q = 2^{100}` (`beta = 975`, `258.4b` quantum Core-SVP, `47.1 ms`, `384 KiB`, `max_err = 5.84e-5`, `0` interactive rounds)**.
  3. **Oblivious Private MoE Routing & Pretrained Suitability Discovery:** Shared-core masked oblivious selection on real `Granite-3.1-1B-MoE` cuts private MoE wire **`1.83×` (`10.64 → 5.82 MB/tok`)** with **`0.0` bits routing leakage** (`max_err = 2.16e-5`); progressive `Q4 → Q8` KV-cache audit proves `14.2%` Layer-0 `L_2` drift prohibits naive cross-precision KV reuse; suitability database across 15 models identifies `Laya` (decision), `RWKV-6`/`Mamba` (`4.7×` fewer exact rounds, `0 B` context growth), and dense GQA (`Qwen2.5-7B`) as the top zero-retraining private architectures.
  4. **Metropolitan Execution Island Economics:** Data-driven network simulation (`10 → 100,000` heterogeneous contributors) shows metro-clustered zero-dealer `RSS3P` islands make complete protected `Laya` decision inference commercially competitive (`$2.07–$2.59 / 1M` decisions at `1K–100K` nodes) ahead of general protected 7B LLMs (`$18.21–$23.01 / 1M` tokens).

---

## Paper Candidate 9: **Single-Worker Post-Quantum Confidential Inference Without Retraining: Zero-Intercept Polynomial SSMs, Monic `sqrt(c2)` Depth Folding, Compiler-Baked `L0SHRD04` Shards, and DP Optimal Bootstrapping (Phases 14–21)**

- **Target Venues:** USENIX Security / IEEE S&P / ACM CCS / OSDI / MLSys
- **Core Scientific Breakthroughs & Measured Evidence (`docs/PHASE15_*.md`..`PHASE21_*.md`, `results/phase{15..21}_runs/`):**
  1. **Zero-Intercept Polynomial SSM Compilation (Zero Retraining):** On unmodified 24-layer `state-spaces/mamba-130m-hf`, a naive degree-6 Chebyshev `PolySiLU` (`f(0) = +0.0528`) explodes 64-token perplexity to `866,608` (`10.9%` Top-1) via compounding DC drift across `24 × 1,536` channels. Enforcing exact **Zero-Intercept Degree-8 `PolySiLU(0) = 0`** (depth 3) + 3-step tight-window Newton `PolyRMSNorm` + repeated-squaring `PolyExp` reduces 24-layer perplexity to **`156.213` vs Native `161.285` (`-3.14%` delta, `79.7%` Top-1, `100.0%` Top-5, 64-token recurrent stability verified)** with **zero fine-tuning**!
  2. **Monic `sqrt(c2)` Algebraic Depth Folding + Full Compiler Baking (`272×` E2E Speedup):** Absorbing `sqrt(c2)` + `Conv1D` + `RMSNorm` gains into pre-baked Harvey Lazy Shoup RNS-NTT tiles (`L0SHRD04`, 64B-aligned zero-copy `mmap`, Hybrid Compact-Q8 `68.8×` smaller WAN distribution) plus `O(N log N)` pre-baked canonical CKKS FFT (`1,353×`) and signed balanced 4-digit parallel Shoup key-switching (`17.1×` faster, `30.8×` lower noise) accelerates real Mamba-130M single-worker FHE blocks from **`3,947.57 ms → 14.49–17.86 ms` (`221×–272×`)** while *simultaneously* shrinking `N = 8192` from 4 limbs (`125.1b` Q-SVP) to **3 limbs (`181.8b` Quantum Core-SVP)**!
  3. **Dynamic-Programming Optimal Bootstrapping Placement:** Shifting refresh boundaries from wide FFN interiors (`2–8` ciphertexts) to narrow residual bottlenecks (`1` ciphertext) cuts bootstrapping ciphertext operations by **`34.8%` (`Mamba-130M`) to `61.7%` (`Qwen2.5-7B`)** across 6 pretrained architectures.
  4. **Network Crossover & Multi-Worker Encrypted Pipelines:** Eliminates both non-colluding operator pairs and metro proximity constraints, beating interactive 2PC MPC by **`6.0×` at `25 ms` EU WAN** and **`16.4×` at `90 ms` Intl WAN** (crossover `RTT ≈ 3.3 ms`), with live 3-worker sequential encrypted TCP pipelines (`11.72 ms`, `0 B` coordinator, `err = 1.77e-9`), live encrypted state migration (`3.28 MiB` in `12.12 ms`), GPU-resident zero-copy recurrent VRAM state (`B = 16`, `65,536` bit-exact residues), and dual-slot randomized canary integrity checks.
  5. **Honest Negative Results Documented:** BFV/BGV plaintext modulus blowup on continuous weights; TFHE scalar PBS (`~14.8 s/layer`, `~300×` slower than SIMD CKKS); static low-rank SVD quality drop (`cos = 0.831`) on unmodified dense `in_proj`; `68.8×` disk bloat of expanded 7B NTT shards; and `~80`-depth intractability of full `V = 50,280` homomorphic argmax on CPU.
