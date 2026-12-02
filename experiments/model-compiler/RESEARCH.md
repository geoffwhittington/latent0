# Literature Review: Weight-Aware Model Compilation & Executable Neural Representations

**Date:** 2026-11-26  
**Scope:** Evaluating whether pretrained neural network weight matrices contain exploitable numerical/structural redundancy that can be compiled into smaller, faster executable programs on general-purpose CPUs (specifically x86_64 with AVX2/FMA).

---

## 1. Survey of Core References

### 1.1 Ditto — *Compiling Code LLMs into Lightweight Executables*
- **Reference:** Jieke Shi, Junda He, Zhou Yang, Chengran Yang, Mykhailo Klymenko, Thong Hoang, Sherry Xu, Zhenchang Xing, David Lo. **arXiv:2603.29813** (March 2026). <https://arxiv.org/abs/2603.29813>
- **Mechanism:**
  1. **Product-Quantization-Inspired Weight Clustering:** Groups model parameters into per-block codebooks via $K$-means clustering, storing weights as bit-packed low-bitwidth indices pointing to centroids (plus optional mixed-precision FP32 retention for sensitive tensors).
  2. **LLVM Compilation Pass:** Detects GEMV loops in an inference program and rewrites/lowers them into calls to hardware-tuned BLAS routines, producing a self-contained standalone binary.
- **Reported Claims:** Up to 10.5× faster and 6.4× less memory vs. unoptimized FP inference; up to 2.2× faster and 1.6× less memory vs. an `int8` baseline on Apple M4 CPU, with ~0.27% average `pass@1` drop.
- **Critical Assessment & Limitations:**
  - **Baseline bias:** Ditto compares against unoptimized inference pipelines and `int8` quantization — **not** against modern sub-byte quantized CPU engines (`llama.cpp` Q4_0/Q4_K with AVX2/NEON dot-product kernels, or T-MAC).
  - **Not true weight-to-instruction synthesis:** Its LLVM pass lowers generic GEMV loops to BLAS library calls after clustering/dequantization; it does **not** compile individual constant weight values into specialized shift-add or CSE arithmetic circuits.
  - **Decompression/codebook lookup overhead:** On modern CPUs with wide SIMD FMA units, scalar/gather codebook lookups can easily lose to linear cache-streaming `Q4_0` nibble unpack + `vpmaddubsw`/`vfmadd231ps` unless codebook lookup is vectorized via in-register shuffles (`vpshufb`).

### 1.2 da4ml / Alkaid — *Distributed Arithmetic for Real-time Neural Networks*
- **Reference:** Chang Sun et al., *da4ml: Distributed Arithmetic for Real-time Neural Networks on FPGAs*, **arXiv:2507.04535** (July 2025). <https://arxiv.org/abs/2507.04535> | Documentation: <https://fastmachinelearning.org/hls4ml/advanced/da.html>
- **Mechanism:**
  - Targets **Constant Matrix-Vector Multiplication (CMVM)** for ultra-low-latency ($II = 1$ clock cycle) unrolled FPGA circuits (e.g., CERN LHC triggers).
  - Replaces hardware multipliers with **Distributed Arithmetic (DA)** shift-and-add adder graphs.
  - Applies **Common Subexpression Elimination (CSE)** across bit-level constant patterns (sharing shifted/signed partial sums of inputs across output rows).
- **Critical Assessment for General-Purpose CPUs:**
  - On FPGAs, every wire, adder, and shift is spatial and parallel (shifts are free wire routing; LUT area is the bottleneck; there is no instruction fetch!).
  - On a general-purpose x86_64 CPU (e.g., Intel Kaby Lake with **32 KiB L1i cache**):
    - Unrolling even a single `[576, 576]` matrix (331,776 weights) into straight-line machine code produces **megabytes of instructions**, blowing past L1i (32 KiB) and L2 (256 KiB) and turning execution completely **instruction-fetch bound**.
    - Furthermore, x86_64 AVX2 performs 16× `i16` MACs (`vpmaddwd`) or 8× `f32` FMAs (`vfmadd231ps`) **per cycle** in hardware — so replacing 1 SIMD multiply-accumulate with 2–4 scalar/vector shift-and-add instructions *increases* total instruction count unless CSE reduces the number of operations by $>4\times$ **and** keeps the program inside L1i/L2!
  - **Hypothesis to test in Experiment A:** Quantify exact operation reduction via CSE/shift-add vs. instruction-cache explosion and actual CPU latency on real transformer tiles and matrices.

### 1.3 T-MAC — *CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge*
- **Reference:** Jianyu Wei, Shijie Cao, Ting Cao, Lingxiao Ma, Lei Wang, Yanyong Zhang, Mao Yang (Microsoft Research), **arXiv:2407.00088** (July 2024; EuroSys 2025). <https://arxiv.org/abs/2407.00088> | Code: <https://github.com/microsoft/T-MAC>
- **Mechanism:**
  - Reformulates mixed-precision GEMV ($W_{\text{low-bit}} \times x_{\text{high-bit}}$) into **bit-serial bitplane lookups** (1-bit weights grouped in 4s $\Rightarrow 2^4 = 16$ subset sums of 4 activations).
  - For each group of 4 activations $(x_0, x_1, x_2, x_3)$, precomputes a 16-entry LUT of all signed/unsigned linear combinations, quantized to `int8`/`int16` so the entire 16-byte table fits inside a **single 128-bit XMM lane** (duplicated in a 256-bit YMM register).
  - Evaluates 32 parallel table lookups in **one instruction** using x86 AVX2 **`vpshufb` (`_mm256_shuffle_epi8`)** (or ARM NEON `tbl`), accumulating bitplanes with bit-shifts (`<< b`).
  - Eliminates per-weight dequantization and multiplication; cost scales linearly with weight bitwidth ($b \in \{1, 2, 3, 4\}$).
- **Critical Assessment:**
  - **Strongest existing CPU contender** for 1–4 bit weights, especially at 1–2 bits where standard dequantization wastes SIMD lanes.
  - **At 4-bit (Q4) on AVX2**, it is a close race against `llama.cpp`'s `Q4_0 × Q8_0` (`vpmaddubsw` + `vpmaddwd`): 4 bitplanes require 4× `vpshufb` + shift-add accumulation + LUT construction cost per 4-column block, whereas `Q4_0 × Q8_0` processes 32 weights per block with 1× unpack + `vpmaddubsw` + `vpmaddwd`!
  - **Key nuance:** T-MAC's LUT construction cost is amortized across output rows $M$ (so larger $M$ helps), and `int8` LUTs introduce quantization noise vs exact `int16`/`f32` LUTs. We will benchmark **both exact (int16/f32) and fast (int8/int16 AVX2 `vpshufb`)** bitplane LUT compilers in Experiment C against `Q4_0`!

### 1.4 AQLM — *Extreme Compression of Large Language Models via Additive Quantization*
- **Reference:** Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh (ISTA-DASLab), **arXiv:2401.06118** (Jan 2024; ICML 2024). <https://arxiv.org/abs/2401.06118> | Code: <https://github.com/Vahe1994/AQLM>
- **Mechanism:**
  - Vector quantization (Multi-Codebook / Additive Quantization): partitions rows into weight vectors of length $d$ (e.g., $d=8$) and approximates each vector as a sum of $K$ centroids from learned codebooks $C_1, \dots, C_K$ (e.g., `2x8` = two 256-entry codebooks $\Rightarrow 16\text{ bits}/8\text{ weights} = 2\text{ bpw}$).
  - At inference time, input block $x_j$ can be dotted against all codebook entries once (`LUT[k][idx] = dot(C_k[idx], x_j)`), and every output row just gathers and sums `LUT[k][code[r, j, k]]`!
  - Trained jointly with activation-aware calibration loss (Hessian / blockwise fine-tuning).
- **Critical Assessment:**
  - Achieves Pareto-optimal accuracy at ~2 bits/weight, **with approximation** (requires non-trivial calibration/fine-tuning).
  - For CPU inference, `1x16` (65,536-entry codebook) has huge LUT construction cost at batch=1 (65K dot products per column group!), whereas `2x8` or `1x8` (256 entries) or `1x4` (16 entries, fits in `vpshufb`!) have much lower LUT build cost.

### 1.5 Sparse CMVM via Common Subexpression Elimination
- **Reference:** Emre Bilgili, Arda Yurdakul, *Common Subexpression-based Compression and Multiplication of Sparse Constant Matrices*, **arXiv:2303.16106** (March 2023). <https://arxiv.org/abs/2303.16106>
- **Mechanism:** Identifies repeated row/sub-row patterns in sparse constant matrices via CSE to compress both storage and arithmetic operations in SpMV.
- **Limitation for dense LLMs:** Pretrained dense LLM weights (even Q4 quantized) are only modestly sparse (~6–18% exact zeros depending on quantization rounding), unlike heavily pruned CNNs (70–95% sparse).

### 1.6 D²-MoE — *Delta Decompression for MoE-based LLMs Compression*
- **Reference:** Hao Gu et al., *Delta Decompression for MoE-based LLMs Compression*, **ICML 2025**, PMLR v267 (`proceedings.mlr.press/v267/gu25c.html`, July 2025).
- **Mechanism:** Exploits cross-expert redundancy in Mixture-of-Experts layers by decomposing experts into a shared base weight plus low-rank / delta components ($W_e \approx W_{\text{base}} + \Delta_e$), factoring $\Delta_e$ with SVD/quantization.
- **Relevance:** We have `ibm-granite/granite-3.1-1b-a400m-instruct` (32 experts per layer) locally on disk! We can directly measure real cross-expert cosine similarity, shared-base residual energy, and expert-shared dictionary reuse on Granite MoE in Section 4 and Experiment D.

### 1.7 Theoretical & Algorithmic Foundations (Independent Literature Search)
1. **Method of Four Russians (M4RM)** — Arlazarov, Dinic, Kronrod, Faradzev (1970): $O(mn / \log n)$ Boolean matrix multiplication by precomputing all $2^k$ subset sums of $k$ rows. T-MAC is effectively a SIMD-vectorized Four-Russians algorithm over bitplanes.
2. **Mailman Algorithm** — Edo Liberty & Steven W. Zucker, *The Mailman Algorithm: A Note on Matrix-Vector Multiplication*, **Information Processing Letters** 109(3):179–182 (2009): Factors an $m \times n$ matrix over a finite alphabet $\Sigma$ into $A = U P$ (universal column-pattern dictionary $U$ + sparse routing $P$), achieving $O(mn / \log_{|\Sigma|} n)$ arithmetic ops for exact finite-alphabet matvec. Crucial caveat: for $|\Sigma| = 16$ (4-bit), $\log_{16}(n)$ is tiny ($\approx 2.3$ for $n=576$), so column-block width must be tiny ($k=2$: $16^2 = 256$ patterns; $k=3$: $4096$ patterns; $k=4$: $65536$ patterns — already exceeding $m=576$!).
3. **Classic Constant Matrix-Vector Multiplication (CMVM / MCM)** — Aksoy, Costa, Flores, Monteiro (*Exact and Approximate Algorithms for the Optimization of Area and Delay in Multiple Constant Multiplications*, IEEE TCAD 2008; *Hcub* by Voronenko & Püschel 2007): Optimal shift-add DAGs for constant multiplication in DSP/FPGA hardware.
4. **Entropy-Coded Weight Compression** — Han et al., *Deep Compression* (ICLR 2016, Huffman coding on pruned+clustered weights); Hao et al., *NeuZip* (NeurIPS 2024, arXiv:2410.20650, ANS entropy coding of BF16/FP16 exponents); *Huff-LLM* (2025, Huffman-coded weights); *ZipLM* / *DFloat11* (2025, lossless BF16 exponent Huffman coding achieving ~30% lossless size reduction because BF16 exponents have ~2.6 bits of entropy instead of 8!).
5. **Compiler & Packaging Systems:**
   - **IREE** (<https://iree.dev/>) & **Apache TVM** (<https://github.com/apache/tvm>) & **MLC-LLM** (<https://github.com/mlc-ai/mlc-llm>): Tensor graph compilers (MLIR/TIR) that generate hardware-specific tiled/vectorized kernels (operator fusion, memory planning, layout transforms), treating weights as opaque runtime buffers rather than compiling numerical weight values into code.
   - **llamafile** (<https://github.com/mozilla-ai/llamafile>): Cosmopolitan Libc APE polyglot executable that concatenates a `llama.cpp` runtime binary with a ZIP-appended GGUF weight file — packaging convenience, not weight-aware compilation.
   - **llama.cpp / GGML** (`ggml_vec_dot_q4_0_q8_0`, `Q4_K`): Hand-tuned AVX2/AVX-512/NEON SIMD microkernels achieving near-DRAM-bandwidth utilization on batch=1 decode.

---

## 2. Synthesis: What Exists vs. What Is Genuinely Worth Testing

| Idea | Status in Literature | Genuine Open Question on Commodity AVX2 CPU |
|---|---|---|
| Lowering GEMV to BLAS + PQ clustering (Ditto) | Exists (2026), weak baseline | Does PQ/VQ dictionary reuse beat **tuned AVX2 Q4_0**, not just `int8`/naive? |
| Shift-add / CSE constant matrix synthesis (`da4ml`, Hcub) | Exists for FPGAs/ASICs | Does it *ever* win on an x86 CPU with 32 KiB L1i and single-cycle SIMD FMA, or is it fundamentally defeated by I-cache & SIMD density? |
| Bitplane subset-sum LUTs (`T-MAC`, M4RM) | Exists (2024–2025) | On AVX2 (without AVX-512), how do **exact** int16/f32 bitplane LUTs and fast int8 `vpshufb` LUTs compare against `Q4_0 × Q8_0` (`vpmaddubsw`) at 4-bit, 3-bit, and 2-bit, *including* LUT build cost? |
| Exact Mailman / finite-alphabet dictionary reuse | Exists theoretically (2009) | Do **real** Q4 LLM matrices have *more* recurring short vectors than i.i.d. random matrices with identical symbol marginals, or is repetition purely a birthday-paradox artifact of a 4-bit alphabet? |
| Lossless entropy coding of Q4/BF16 weights (`DFloat11`, `NeuZip`) | Exists for BF16/FP16 | How much Shannon entropy redundancy exists inside **Q4 nibbles + Q4 group scales** of real LLMs, and can fast block-wise rANS / Huffman / nibble-packing beat raw Q4 size *without* hurting decode speed? |
| Cross-expert shared base + delta (`D²-MoE`) | Exists (ICML 2025) | On real local Granite-3.1-1B-MoE (32 experts), does `W_base + delta` actually reduce Q4 bytes and latency? |
| **Per-matrix / per-tile cost-model superoptimizer** | Rarely studied across heterogeneous exact + approx + entropy + LUT + low-rank backends | Can an empirical hardware-measured superoptimizer beat a uniform Q4 representation across diverse layers (`q/k/v/o`, `gate/up/down`, `lm_head`, MoE experts) on real matrices? |

**Non-claims:** We do not claim novelty for bitplane LUTs (T-MAC/M4RM), shift-add CSE (da4ml/Hcub), additive vector quantization (AQLM/Ditto), or MoE delta decomposition (D²-MoE). Our contribution is an **honest, apples-to-apples empirical investigation** of all of these mechanisms — plus lossless entropy/dictionary hybrids and a measured-cost superoptimizer — against strong AVX2 Q4 baselines on real pretrained weights and matched-marginal random controls.


---

# Phase 2 Literature Extensions & Novelty Boundaries

In Phase 2, we extended our literature study and experimental validation to five additional algorithmic families and tested where each succeeds or breaks on real commodity AVX2 CPUs:

1. **QuaRot / SpinQuant (Ashkboos et al., 2024; Liu et al., 2024):**
   - *Prior work:* Orthogonal Hadamard rotations absorbed into residual stream (`R_1`) and online FWHT (`R_4`) on `down_proj` to suppress activation/weight outliers before 4-bit quantization.
   - *Our Phase 2 extension (**Tied-Head QuaRot**):* Standard QuaRot folds `final_norm` into `lm_head`, breaking weight tying between `embed_tokens` and `lm_head` (costing `+15.2` to `+28.7 MiB` on SmolLM2-135M). Our `FastResidualRotation` applies `R = (DCT_m ⊗ H_{p2}) diag(s)` in `< 1 µs` after embedding lookup and `R^T` in `< 1 µs` before `final_norm`, keeping `embed_tokens` and `lm_head` **100% tied** with exact FP32 equivalence (`KL = 0.0000000`).
2. **GPTQ & SpQR (Frantar et al., 2023; Dettmers et al., 2023):**
   - *Prior work:* Second-order Cholesky `H^{-1}` column-wise error compensation and sparse FP16 outlier extraction.
   - *Empirical finding:* Confirmed that `N < K` calibration tokens + low damping (`0.01`) overfits the Hessian nullspace, and that sparse outliers MUST be extracted *before* GPTQ (post-GPTQ extraction double-counts compensated error).
3. **Balanced-Odd Bitplanes + Exact `i16` Loop-Interchanged T-MAC:**
   - *Prior work:* T-MAC (Wei et al., 2024) uses approximate `i8` LUTs to fit 16-entry tables into `vpshufb`.
   - *Our Phase 2 discovery:* On AVX2 CPUs without VNNI, **exact `i16` split lo/hi LUTs** with loop-interchanged group-pairs (`gp` outside `p`) are BOTH **faster** (`212.7` vs `199.2 tok/s` on 135M; **`+45.2%` vs fused Q4_0_MSE on Qwen2.5-1.5B**) AND **exact** (`PPL 17.59` vs `17.87`) because LUT construction uses pure integer additions instead of float division/rounding. Combining this with **Balanced-Odd grids** (`2 * sum_bp - (2^b - 1) * sum_x`) yields a free `-2.41 PPL` gain at 3-bit with zero extra bytes.
4. **SVD-LLM (Wang et al., ICLR 2025):**
   - *Prior work:* Cholesky activation whitening `W L ≈ A_w B_w`, `B = B_w L^{-1}` minimizes output-space Frobenius error instead of weight-space error.
   - *Empirical verification:* Confirmed `-43%` KL reduction vs naive SVD on `SmolLM2-135M` early `k_proj` (`r=64`, saving 51% bytes).
5. **Mixed-Precision Allocation & Non-Linear Compounding (SqueezeLLM / FlexRound / llama.cpp IQ3):**
   - *Empirical discovery:* Demonstrated quantitatively why independent-additive per-tensor knapsack fails when spanning 4-bit, 3-bit, and 2-bit simultaneously (single-tensor Fisher-KL ratio `~1.5×` < `2×` byte savings causes premature `4→2` jumps that compound non-linearly across 30 layers), and verified that **Convex Staircase Allocation** (`b4↔b3` then `b3↔b2`) resolves it cleanly (`-6.8` to `-9.1 PPL`).
6. **MoE Shared-LUT Execution (Granite-3.1-1B-A400M):**
   - Confirmed that 32 trained MoE experts are near-orthogonal in weight space (`max |cos| = 0.0189`), ruling out naive weight-delta clustering, while proving that **shared-input `vpshufb` LUT reuse across the 8 active experts** yields `1.70×–2.01×` real CPU speedup.
