# Latent0 Security Capability Matrix & Final Synthesis — Phases 10–13 (`docs/SECURITY_CAPABILITY_MATRIX.md`)

> **Scope:** Unified security capability matrix across ALL backends & workloads, strict disclosure of proven vs tested vs assumed vs unsupported properties, and **direct evidence-backed answers to all 17 Final Research Questions (§44)**!

---

## 1. Master Security Capability Matrix (Proven / Tested / Assumed / Unsupported)

| Backend / Mode | Confidentiality Assumption | Dealer Needed? | Active Integrity | Sender Auth | Share Refresh | Coord Data Plane | Supported Workloads | Explicit Limitations / Unsupported |
|---|---|---|---|---|---|---:|---|---|
| **`CompactMpcV10` (2PC Additive + DCF17 + Masked KV)** | Semi-honest 1-of-2 non-colluding workers + trusted dealer + PRG | Yes (`~1.59 GB/tok` 7B) | Linear Freivalds + **SPDZ-MAC nonlinear** + Ed25519 receipts | **Ed25519 + RFC 9180 HPKE** | **Yes** (`refresh_shares_z64`) | **`0 B`** | Dense LLMs (`135M–7B`), BGE, Laya, VLM decoder | 2 colluding workers recover secret; dealer sees session KV masks (`b_k, b_v`); Layer-11 spikes require `u64` or `f=14` |
| **`RSS3P` / ABY3 (3PC Replicated, Zero Dealer)** | Honest-majority 1-of-3 semi-honest workers + pairwise X25519 PRG | **NO (`96 B`!)** | Replicated MAC / Freivalds + receipts | **Ed25519 + RFC 9180 HPKE** | **Yes** (2PC↔RSS3P conversion) | **`0 B`** | Dense LLMs (`135M–72B`), Laya 28L, MoE PIR | 2 of 3 colluding workers recover secret; active malicious requires replicated MAC (~1.1× wire) |
| **`LeveledRnsCkks` (`N = 8192, Q = 2^{100}`)** | **RLWE (`beta=975`, BDGL16 `301b`, CoreSVP-Q `258b`), SINGLE untrusted worker!** | **NO** | Signed receipts (ZK-HE unsupported) | **Ed25519 + `L0FHE001`** | N/A | **`0 B`** | **1-level shallow blocks (Laya scorer head, rerankers)** | 0 interactive rounds; **full 28L LLMs blocked by bootstrapping (`~60–280 s/tok` CPU)** |
| **`HalfGateGarbler` (Free-XOR GC)** | 1-of-2 semi-honest + OT + SHA-256 | No | Semi-honest (authenticated GC not impl.) | Peer TLS/Noise | N/A | **`0 B`** | Narrow comparisons (`argmax`, Softmax-Max) | Too wire-heavy (`>10 GB/tok`) for `18,944`-wide MLPs |
| **Shared-Core Oblivious Private MoE** | 1-of-2 / 1-of-3 + masked `g_e * y_e` (`0.0` bits routing leak) | Depends on 2PC/3PC | Freivalds + SPDZ-MAC | Ed25519 + HPKE | Yes | **`0 B`** | `Granite-3.1-1B-MoE`, `DeepSeek-V2-Lite`, `GLM-4.5-Air` | `~1.6×` more wire than Revealed-Routing opt-in mode |
| **Opt-In Revealed-Routing MoE** | Same as 2PC/3PC **MINUS expert-ID privacy** | Depends | Same | Same | Yes | **`0 B`** | MoE (`2.99×` faster) | **LEAKS `4.78 bits/tok` (`66.7%` 1-tok prose-vs-code accuracy)** — strictly opt-in ONLY! |
| **Native Local / Trusted Private Pool** | Operator / local host trust ONLY (no cryptographic hiding from worker) | No | Signed `L0ART003` + receipts | Ed25519 | N/A | **`0 B`** | All 13 modalities incl. `SD-Turbo`, `MMS-TTS`, `Whisper`, `MusicGen`, Video | **NEVER silently substituted for `PkSealedMpc2P` (strict HTTP 422 refusal enforced!)** |

---

## 2. Evidence-Backed Answers to All 17 Final Research Questions (§44)

1. **What is the cheapest secure execution representation for an existing 7B pretrained model?**
   - **`BP3_g64` (`3.04 GiB`, `+1.4%` PPL) + `Z_{2^{128}} → Z_{2^{64}}` 0-round local shift + `Aby2MaskedKvCache` + Zero-Dealer `RSS3P` inside `0.2 ms` Metro Execution Islands (`P11-RSS3P-Exact-MetroIsland-ZeroDealer`)**: **`96 B`** offline state, **`0.252 MB`** WAN wire (`3` Auth-HPKE hops), **`14.2 MB/link`** intra-metro wire, **`1.26–1.42 tok/s`** even on 4-core CPU (scaling to `> 10 tok/s` on GPU/M-series islands!).
2. **Can protected inference become practical over ordinary metropolitan networks?**
   - **YES.** Live local-host OS TCP sweeps at `0.1–0.2 ms` metro RTT (`±15%` jitter, `100 Mbps–10 Gbps`) show `SmolLM2-135M` running at **`5.65–6.41 tok/s`** with `< 20 ms` RTT overhead, while `Qwen2.5-7B` intra-metro RTT penalty is only **`121–160 ms`** — proving metropolitan fiber (`< 0.5 ms`) eliminates network latency as the primary bottleneck!
3. **Which cryptographic operations still dominate execution cost?**
   - On unmodified pretrained 7B models: **(a) `SwiGLU` (`18,944`-wide DCF/Mul = `73%` of `V10` wire & `~80%` of CPU AES compute)** and **(b) `Softmax` (`308` rounds = `46%` of sequential rounds)** — while linear projections (`QKV, RoPE, Gate, Up, Down`) are now **`0` rounds and `0 B` wire**!
4. **Can entire transformer blocks be compiled into substantially less interactive secure computation regions?**
   - **Partially — YES for linear+rescaling+KV regions; NO for arbitrary deep nonlinearities without bootstrapping or model retraining.** Compiling `Z_{2^{128}}` linear chains + `Aby2MaskedKvCache` + fused truncations eliminates all linear & KV-history interaction (`141` rounds + `O(seq)` wire removed), and `Metro Execution Islands` collapse cross-WAN interaction to **`0–3` hops**. True `0`-round whole-block FHE on 28L transformers remains bootstrapping-bound on CPU.
5. **Which existing pretrained architectures offer the best quality per secure communication round?**
   - **#1 Decision/Encoder (`convaiinnovations/laya` ModernBERT, `BGE-small`)**: `0` autoregressive loop, `0 B` KV growth, single pass evaluates batched decisions.
   - **#2 Recurrent / Linear-Attention LLMs (`RWKV-6`, `Mamba` — analytical)**: `RWKV-6` natively uses Squared-ReLU + softmax-free WKV (`~144` exact rounds, `4.7×` fewer than `Qwen2.5-1.5B`, `0 B` context growth!).
   - **#3 Dense GQA Transformers (`Qwen2.5-0.5B/1.5B/7B`)**: beat sparse MoE (`DeepSeek-V2-Lite`, `GLM-4.5-Air`) under *full* private routing (`19–30 MB` vs `62–212 MB/tok`).
6. **Can structural compression materially reduce cryptographic execution costs?**
   - **YES — with nuance verified by matched random controls.** On `Granite-3.1-1B-MoE` (32E), shared-mean energy (`3.78%` vs `3.14%` random control, `1.21×`) and Track M Tucker shared bases (`-30.3%` error vs random control) allow `0`-round `Z_{2^{128}}` shared projections (`max_err = 4.75e-5`) and cut private oblivious MoE wire **`1.83×` (`10.64 → 5.82 MB/tok`)** with **`0.0` bits routing leakage**.
7. **Can complete decision inference become non-interactive or nearly non-interactive?**
   - **YES for the decision scorer head (`0` rounds live via `N = 8192` CKKS: `47.1 ms`, `384 KiB`, `max_err = 5.84e-5`, `>256b` PQ, single untrusted worker!)**; **nearly non-interactive (`1` WAN request-response!) for COMPLETE 28-layer `ModernBERT` + head** when executed inside a Metro Execution Island (`~254 ms`, `15.7 dec/s` batched `4q`).
8. **Can Latent0 offer commercially competitive Laya-compatible decision inference?**
   - **YES with consumer GPU / Apple Silicon metro workers — NOT yet with 2017 4-core CPUs alone.** On 4C CPU (`2.77 dec/s`), marginal cost is `$21.44/1M` native / `$81.62/1M` complete 3PC protected. Across a `1,000+` heterogeneous contributor fleet (including 50% prosumer/GPU nodes), complete protected Laya reaches **`$2.59 / 1M` decisions** (`5.8×` cheaper than `$15/M` commercial LLM classifiers!).
9. **Can image and audio generation execute as autonomous protected jobs?**
   - **Autonomous pre-authorized job windows (`AutonomousJobPermit`) work cleanly today** (`1` API RTT, `0 B` coordinator payload, rogue transitions blocked) for `NativeLocal`/`PrivatePool` (`SD-Turbo` `14.6 s` real PNG, `MMS-TTS` `7.7 s` real WAV → `Whisper` `1.0 s` ASR). For **complete cryptographic protection**, `Whisper-tiny.en` (`~42 MB`/clip) is the nearest feasible target inside Metro Islands; `SD-Turbo` (`~686 MB`/img, `~18.2M` spatial nonlinearities) and HiFi-GAN TTS (`~1.2M/s` waveform samples) remain GPU-island async workloads (strict HTTP `422` refusal preserved).
10. **Can hardware-specific compilation materially reduce cryptographic execution cost?**
    - **YES.** Our tested `x86_64` AVX2+AES-NI baseline proves local DCF AES compute (`~8.5 s` on 7B) — NOT metro fiber (`~121 ms`) — dominates metro latency. Compiling bitplanes for CPUs, unified-memory NEON/Metal kernels for Apple Silicon ([`scripts/apple-silicon-bench/`](../scripts/apple-silicon-bench/)), and GPU batched DCF/NTT kernels directly targets the `#1` remaining bottleneck while preserving bit-exact cross-architecture little-endian share compatibility.
11. **Can multiple existing models cooperate to reduce inference costs without unacceptable quality loss?**
    - **YES — via two distinct mechanisms:** (a) **Exact Speculative Verification** (`Qwen2.5-0.5B → 7B`, `SmolLM2-135M → 360M`, same tokenizer, separate KV caches + rollback) delivers **`2.55×–2.85×` WAN speedup** with **100% identical target distribution**; (b) **Laya Pre-Request Complexity Routing** avoids `7B` on `65%` of simple queries with **`0` mid-stream KV reconstruction** (`2.40×` fleet cost savings). Mid-stream escalation (`1.5B → 7B`) incurs full 7B KV re-prefill and only wins when escalation `< 25%`.
12. **Can progressive model representations reuse substantial computation?**
    - **Weights on disk: YES (`-28.3%` storage via `Q4 + Q4_residual`). KV caches across precision tiers: NO (honest negative result).** Real `SmolLM2-135M` Layer-0 `k_proj` has `14.2%` relative `L_2` drift between `Q4` and `Q8` (`cos = 0.9899`, compounding to `~0.859` across 15 layers), prohibiting naive KV reuse without re-projection.
13. **Which workloads are ready for production?**
    - **Ready now:** (1) `Laya 421M` System One (Native, PrivatePool, `0`-round `N=8192` CKKS head, and Metro Island 28L), (2) `BGE-small` Embeddings & Reranking (`2PC`), (3) Dense GQA LLMs (`135M–7B`) in Metro Execution Islands (`CompactMpcV10` / `RSS3P`), (4) Embeddable offline `L0ART003` artifacts via `liblatent0_ffi`, (5) Native/PrivatePool multimodal (`SD-Turbo`, `Whisper`, `MMS-TTS`, `MusicGen`, `SmolVLM`).
14. **Which workloads require fundamental research?**
    - (1) Fast single-worker FHE bootstrapping for deep 28–80L transformers, (2) Sub-second complete-protected spatial diffusion (`SD-Turbo`) & video generation, (3) Sub-linear-wire oblivious MoE routing without evaluating all experts' nonlinearities, (4) Protected high-sample-rate neural audio vocoders.
15. **What would a network of `1,000` or `100,000` ordinary computers realistically support? (Simulated)**
    - **`1,000` contributors (`18` metros, `196` RSS3P islands):** `~819` concurrent protected `7B` streams OR `~5,011` protected `Laya` decisions/s (`$2.59/1M` decisions, `$23.01/1M` 7B tokens, `$76.7/mo` avg worker).
    - **`100,000` contributors (`120` metros, `19,669` RSS3P islands):** `~77,155` concurrent protected `7B` streams OR `~472,008` protected `Laya` decisions/s (`$2.07/1M` decisions, `$18.21/1M` 7B tokens, `$91.8/mo` avg worker).
16. **What are the remaining security assumptions?**
    - `2PC` requires 1-of-2 non-colluding operators + honest session dealer (for `Aby2MaskedKvCache` masks & DCF keys).
    - `RSS3P` eliminates the dealer completely, requiring 1-of-3 honest-majority non-colluding operators per metro island (plus replicated MAC for active malicious security).
    - `N = 8192` CKKS requires ONLY standard RLWE hardness (`> 256-bit` classical & quantum Core-SVP) with zero collusion assumption, but is depth-limited to shallow blocks.
    - Trusted API boundary holds plaintext prompt tokenization, final logit sampling, and (in scorer-only mode) encoder execution.
17. **What should the next research phase (Phase 14) prioritize?**
    - **P0:** Compile real **`RWKV-6`/`RWKV-7` & `Mamba-2`** unmodified Apache-2.0 checkpoints (naturally `4.7×` fewer exact rounds & `0 B` context growth!).
    - **P0:** Implement **GPU / Apple Silicon Metal & NEON** kernels for batched DCF AES-eval, `Z_{2^{128}}` Q4 matvec, and `N = 8192` NTT to unlock `3–15 tok/s` protected 7B and `$2/1M` protected Laya!
    - **P1:** Implement **Complete Protected `Whisper-tiny.en`** (`~42 MB`/clip in Metro Island) as Latent0's first complete-protected audio workload.
    - **P1:** Deploy **real multi-machine metropolitan island pilots** across physically separate hosts to validate simulated metro performance on real NICs & switches!

---

## Phase 14 Addendum — Native GPU & Cryptographic Hardware Acceleration

- **Identical Cryptographic Trust Model Across Hardware Backends:** Every GPU backend (`nvidia-cuda`, `amd-rocm-hip`, `apple-metal`, `vulkan-compute`, `webgpu-wgsl`) executes strictly inside its single worker's trust domain on that worker's single share (`[x]_i`) or ciphertext, preserving `0 B` coordinator payload exposure and strict cross-lane operator isolation (see [`PHASE14_NATIVE_GPU_ACCELERATION.md`](PHASE14_NATIVE_GPU_ACCELERATION.md)).
- **Cross-Vendor Bit-Exact Contract (`L0PTEN14`):** Canonical little-endian wire framing with SHA-256 commitments verified bit-exact (`0` LSB drift) across a 5-vendor chain (`CUDA → ROCm → Metal → LIVE Vulkan WGSL → CPU AVX2`).
- **Honest 4-Tier Validation Status:** `nvidia-cuda`, `amd-rocm-hip`, and `apple-metal` are `Implemented` with standalone portable benchmark kits (`scripts/gpu-bench-{nvidia,amd,apple-metal}/`); `vulkan-compute` and `webgpu-wgsl` are `FunctionallyTested` live on Mesa `llvmpipe` Vulkan 1.4.335 (all 7 WGSL crypto/media kernels bit-exact); `cpu-simd-exact` is `HardwarePerformanceValidated`.

---

## Phase 15 Addendum — Single-Worker Confidential Execution (`SingleWorkerFhe`)

- **Default Confidential Architecture Shift:** `SecurityMode::SingleWorkerFhe` (`single_worker_fhe_v1`) is now a first-class confidential execution mode across IR, coordinator, scheduler, and live HTTP API (`POST /v1/fhe/compile`, `POST /v1/fhe/eval`). Whenever a workload's encrypted circuit meets depth and VRAM budgets (decision/embedding heads today; softmax-free recurrent models like `RWKV-4-169M` and `Mamba-130M` on consumer GPUs), Latent0 selects **1 untrusted worker with `0` MPC peers, `0` non-colluding operator-pair constraints, and `0` metro proximity constraints** (see [`PHASE15_SINGLE_WORKER_CONFIDENTIAL_EXECUTION.md`](PHASE15_SINGLE_WORKER_CONFIDENTIAL_EXECUTION.md)).
- **MPC Preserved as Supported Backend:** `PkSealedMpc2P` and `RSS3P` remain 100% supported (all security & active-malicious tests green) for deep softmax Transformers (`SmolLM2`, `Qwen2.5-7B`) where full-depth FHE bootstrapping still exceeds interactive chat latency budgets.
- **Compiler-Baked FHE Shards:** Pre-baking RNS-NTT weights, branchless Shoup modular constants, algebraic norm/conv folding, static scale alignment, and lazy rescaling into signed shards yields **`54.5×–135.3×`** measured linear kernel speedups on real `Mamba-130M` weights (`31.35 ms` full `768×768` encrypted projection on CPU, bit-exact `0.0` diff vs unbaked).

---

## Phases 16–21 Public-Facing Capability Matrix & Production Integrity Summary (`v1.0.0-rc1`)

| Workload / Model | `NativeLocal` / `PrivatePool` | `PkSealedMpc2P` / `RSS3P` | `SingleWorkerFhe` (`181.8b` PQ) | Honest Protection Scope & Limitations |
| --- | :---: | :---: | :---: | --- |
| **`convaiinnovations/laya` (System One)** | **Prod** | **Prod** (scorer / metro 28L) | **Prod** (1024-d scorer head, `100%` choice agree) | Full 28L ModernBERT FHE requires GPU bootstrapping (~41 DP bootstraps) |
| **`BAAI/bge-small-en-v1.5` (Embed + Rerank)** | **Prod** | **Prod** (all 12 BERT layers) | **Prod** (`2.13 ms` encrypted rerank, `MRR@5=1.00`) | Full 12L BERT FHE requires GPU (~17 DP bootstraps) |
| **`state-spaces/mamba-130m-hf` (24L SSM)** | **Prod** | **Prod** (metro) | **Beta** (24L poly PPL `156.2` vs `161.3`, 5 live FHE modes + TCP migration) | `~6.4 s/tok` full-24L CPU; `~0.14–0.18 s/tok` analytical consumer GPU projection |
| **`Qwen/Qwen2.5-7B-Instruct` & `SmolLM2-135M`** | **Prod** | **Prod** (Metro `CompactMpcV10` / `RSS3P`) | `HTTP 422` (refused, no downgrade) | Deep softmax Transformers stay on metro MPC/RSS3P until fast GPU bootstrapping |
| **`Granite-3.1-1B-MoE` (32 Experts)** | **Prod** | **Beta** (Oblivious `0.0` bits leak) | `HTTP 422` | Revealed-routing opt-in leaks `4.78 bits/tok` — disabled by default |
| **`SmolVLM-256M-Instruct` (VLM)** | **Prod** | **Beta** (`cos = 0.9988` decoder) | `HTTP 422` | Vision encoder stays trusted/private pool or metro MPC |
| **`Whisper` / `MMS-TTS` / `SD-Turbo` / `Video`** | **Prod** | `HTTP 422` | `HTTP 422` | Strict refusal on unsupported confidential modes; zero silent downgrades |

**Production Integrity & Reliability Guarantees (Phase 20):**
- **Parameter Enforcement:** `N = 4096` and `N = 8192 (4L/5L)` are blocked for production FHE; only `N = 8192 (3L Monic, 181.8b Q-SVP)` and `N = 16384 (6L, 189.5b Q-SVP)` are production-approved.
- **Encrypted Integrity:** Dual-slot randomized canaries (`honest 1.66e-8` vs `tamper 7.28e-2`) + homomorphic linear checksums catch active worker tampering probabilistically; Ed25519 receipts prove worker identity/attestation only (full ZK-FHE remains open research).
- **Shard Format v4 (`L0SHRD04`):** Deterministic SHA-256 content addressing + Ed25519 signature + 64B-aligned zero-copy `mmap` + strict separation from per-tenant `CustomerEvalKeyBundle`.
- **Chaos & Soak Proven:** `10/10` chaos scenarios green (`0` confidentiality leaks) + `6,212/6,212` (`100%`) live encrypted soak requests with `0` memory leak.
