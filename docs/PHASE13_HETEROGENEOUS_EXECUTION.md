# Phase 13 — Heterogeneous Hardware Execution & Embeddable Artifacts (`docs/PHASE13_HETEROGENEOUS_EXECUTION.md`)

> **Scope:** §§29–30, §34, §36: Hardware-specific compilation, tested Intel i7-7820HQ secure arithmetic baseline, cross-architecture wire-contract compatibility, portable Apple Silicon (`M1/M2/M3/M4`) benchmark kit, large-model scaling (`7B → 106B`), and embeddable native C ABI (`liblatent0_ffi`).
> **Raw Evidence:** [`results/phase13_runs/phase13_hw_adaptive_netsim.json`](../results/phase13_runs/phase13_hw_adaptive_netsim.json)
> **Portable Kit:** [`scripts/apple-silicon-bench/`](../scripts/apple-silicon-bench/README.md)

---

## 1. Tested Host Secure Kernel Measurements (Strict Hardware Honesty)

> **Untested Device Disclosure (§29):** All measurements below were executed directly on the local **Intel Core i7-7820HQ (4C/8T @ 2.90 GHz, `x86_64` AVX2+FMA+AES-NI+F16C, 30 GiB DDR4, no discrete GPU)**. No Apple Silicon, NVIDIA CUDA, or AMD ROCm timings were fabricated. A standalone, self-contained Rust benchmark package for Apple Silicon (`M1/M2/M3/M4`, ARM64 NEON + Unified Memory) is provided at [`scripts/apple-silicon-bench/`](../scripts/apple-silicon-bench/src/main.rs).

| Measured Secure Kernel (Intel i7-7820HQ `x86_64` AVX2) | Measured Latency | Throughput / Verification |
|---|---:|---|
| **`Z_{2^{128}}` Public-Weight Ring Matvec (`576×576`) + 0-Rd Local Shift** | **`0.41 ms`** | **`1.61 GOPS`** (1T scalar `u128`; scales `~4×` multi-core) |
| **Zero-Dealer `RSS3P` Ring Multiplication (`18,944` `Qwen2.5-7B` SwiGLU width)** | **`1.426 ms`** | **`13.28M` secure muls/sec** across all 3 parties |
| **`N = 8192` Leveled RNS-CKKS NTT Linear Layer (`>256b` PQ)** | **`2.52 ms`** | `0` interactive rounds |
| **`N = 8192` Leveled RNS-CKKS `PolySiLU-2` (`relin + rescale`)** | **`47.51 ms`** | `max_err = 2.33e-4`, `cos = 1.000000` |
| **Cross-Architecture Canonical Little-Endian Share Contract** | **VERIFIED** | Bit-exact `u64`/`u128` little-endian golden vector (`x86_64` ↔ `aarch64`) |

---

## 2. Hardware-Aware Compilation Targets (§30)

From one pretrained checkpoint, Latent0 compiles hardware-specialized `L0ART003` artifacts that share an identical **canonical little-endian protected wire contract (`L0HOP002`/`L0HOP003`, `Z_{2^{64}}`/`Z_{2^{128}}`)** so heterogeneous workers interoperate seamlessly across islands:

| Target Hardware Class | Selected Weight Layout | Selected Secure Kernel | Primary Bottleneck Addressed |
|---|---|---|---|
| **Memory-Bound x86_64 CPU (Tested)** | `BP3_g64` / `Q4G64` separate MSB-first bitplanes | AVX2 `_mm256_maddubs_epi16` + AES-NI 4-way MMO DCF | DDR4 bandwidth (`29–33 GB/s`) & DCF AES eval |
| **Apple Silicon (`M1–M4` Unified Mem, Portable Kit)** | Unified-memory zero-copy `Q4G64` + Metal ring buffers | ARM64 NEON `udot/sdot` + Accelerate + Metal `u32`/`u64` shaders | Eliminates PCIe host-to-device copy overhead for MPC/NTT! |
| **Consumer Discrete GPU (CUDA / Vulkan / ROCm)** | Tensor-core friendly `Q4G64` / `INT8` | Batched AES-CTR/ChaCha DCF + GPU NTT + batched GEMM | Cuts 7B DCF eval from `~8.5 s` (4C CPU) to `< 100 ms` |
| **Memory-Constrained Worker (`< 4 GiB` RAM)** | `L0BUNDL3` page-aligned `PreadRing` / `MmapEvict` | Streaming chunked layer execution (`VmHWM < 1.7 GiB` on 72B!) | Larger-than-RAM execution on commodity consumer PCs |

---

## 3. Large-Model Scaling Audit (`7B → 14B → 32B → 72B → 106B MoE`, §34)

Strict separation between **measured local checkpoints** and **analytical distributed projections**:

| Model (All Verified Cached Locally!) | Params (Tot / Act) | `Q4` Size | `BP3`/Tucker Size | Min `16 GiB` Islands | Measured Native Local | Projected Metro `RSS3P` (CPU) | Evidence Classification |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Qwen2.5-7B-Instruct`** | `7.6B / 7.6B` | `4.18 GiB` | `3.04 GiB` | `1` | **`8.10 tok/s`** | `1.42 tok/s` | **Measured native + measured `V10` protected** |
| **`Qwen2.5-14B-Instruct`** | `14.8B / 14.8B` | `8.15 GiB` | `5.95 GiB` | `1` | — | `0.72 tok/s` | Cached checkpoint + analytical projection |
| **`Qwen2.5-32B-Instruct`** | `32.8B / 32.8B` | `18.00 GiB` | `13.10 GiB` | `2` | — | `0.34 tok/s` | Cached checkpoint + analytical projection |
| **`Qwen2.5-72B-Instruct`** | `72.7B / 72.7B` | `38.11 GiB` | `29.10 GiB` | `4` | **`0.0804 tok/s`** (`>RAM` NVMe!) | `0.16 tok/s` | **Measured `>RAM` native + analytical distributed** |
| **`GLM-4.5-Air` (128E MoE)** | `106B / 12B` | `58.00 GiB` | `22.50 GiB` (Tucker) | `3` | — | `0.25 tok/s` | Cached checkpoint + analytical MoE projection |

---

## 4. Embeddable Standalone Artifacts & Native C ABI (`crates/latent0-ffi`, §36)

`crates/latent0-ffi` compiles to both **`liblatent0_ffi.so`** and **`liblatent0_ffi.a`** with a stable versioned C ABI (`latent0_version`, `latent0_verify_artifact_json`, `latent0_embed_text`, `latent0_laya_systemone_json`, `latent0_string_free`, `latent0_last_error`), verified offline with C and Python `ctypes` clients using the exact same signed `L0ART003` artifacts executed by the distributed network — zero hosted infrastructure required.
