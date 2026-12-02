# Hardware Roofline & Memory-Bandwidth Analysis (Phase 3)

**Machine:** Intel Core i7-7820HQ @ 2.90 GHz (Kaby Lake, 4 physical cores / 8 logical threads, AVX2 + FMA + F16C, 32 KiB L1d/core, 256 KiB L2/core, 8 MiB shared L3, 30 GiB DDR4, Samsung 990 EVO Plus NVMe).  
**Source Data:** `results/p3_roofline.json`, `results/p3_spin_*.json`, `results/p3_sub3bit_*.json`, `results/p3_llamacpp_bench.json`, `results/p3_llamacpp_qwen7b.json`.

---

## 1. Measured Memory Hierarchy Roofline

All bandwidths were measured with native AVX2 streaming microbenchmarks (`phase3 track-roofline`) on uncontended local hardware:

| Memory Level | Buffer Size | Threads | Operation | Measured Bandwidth |
|---|---:|---:|---|---:|
| **L1d Cache** | `24 KiB` | 1 | Sequential Read | **`109.31 GB/s`** |
| **L2 Cache** | `192 KiB` | 1 | Sequential Read | **`88.02 GB/s`** |
| **L3 Cache (1T)** | `6 MiB` | 1 | Sequential Read | **`53.02 GB/s`** |
| **L3 Cache (4T)** | `6 MiB` | 4 | Sequential Read | **`148.14 GB/s`** |
| **DDR4 DRAM (1T)** | `256 MiB` | 1 | Sequential Read | **`20.87 GB/s`** |
| **DDR4 DRAM (2T)** | `256 MiB` | 2 | Sequential Read | **`29.28 GB/s`** |
| **DDR4 DRAM (4T)** | `256 MiB` | 4 | Sequential Read | **`33.19 GB/s`** |
| **DDR4 DRAM (4T + SW Prefetch)** | `256 MiB` | 4 | Sequential Read + Prefetch | **`33.36 GB/s`** |
| **DDR4 DRAM (8T HT)** | `256 MiB` | 8 | Sequential Read | **`32.04 GB/s`** |
| **DDR4 STREAM Copy (4T)** | `128 MiB` | 4 | Read + Write | **`28.51 GB/s`** |
| **DDR4 STREAM Triad (4T)** | `128 MiB` | 4 | `a[i] = b[i] + s * c[i]` | **`22.67 GB/s`** |
| **NVMe Cold Seq Read** | `512 MiB` | 1 | Cold `pread` (`POSIX_FADV_DONTNEED`) | **`3.00–3.12 GB/s`** |

**Three immediate hardware laws govern CPU LLM inference on this platform:**
1. **Hyperthreading (8T) hurts DRAM-bound decode** (`32.04 GB/s` vs `33.36 GB/s` at 4T) due to L1d/L2 thrashing and memory-controller contention. Optimal decode thread count is `4` (= physical cores).
2. **Every 1.0 bpw saved raises the theoretical decode ceiling by `+33%` at 4→3 bpw:** At `33.36 GB/s` peak DRAM read, a `4.09 GiB` 7B `Q4_0` model is physically capped at **`7.79 tok/s`**, whereas a `3.11 GiB` `BP3_g64` model lifts the hard physical ceiling to **`10.22 tok/s`**, and a `2.80 GiB` `2.85 bpw` model lifts it to **`11.35 tok/s`**.
3. **NVMe streaming (`3.00–3.12 GB/s`) is `~11×` slower than DDR4 (`33.36 GB/s`)**, which sets the exact physical floor for larger-than-RAM `.latent` v3 streaming (`~0.08 tok/s` for a `38 GiB` 72B binary — see `LARGE-MODEL-RESULTS.md`).

---

## 2. Roofline Utilization: Phase 2 → Phase 3 Kernel Progression

By eliminating Rayon wake-up jitter (`SpinPool`), switching `Q4Repack4x32` to the unsigned-`maddubs` (`_mm256_maddubs_epi16(u_w, s_x)`) kernel with per-tile activation quantization, and optimizing `GroupBp` 4×256-bitplaned LUT accumulation, DRAM utilization scaled monotonically with model size:

| Model | Format | Weight Bytes | 4T Decode (`tok/s`) | Effective BW (`GB/s`) | % of `33.36 GB/s` DDR4 Ceiling | Regime |
|---|---|---:|---:|---:|---:|---|
| **SmolLM2-135M** | `Q4Repack4x32` (`4.50 bpw`) | `72.3 MiB` | `250.00` | `18.95 GB/s` | `56.8%` | Sync + L3/DRAM mixed |
| **SmolLM2-135M** | `BP3_g64` (`3.25 bpw`) | `56.5 MiB` | `259.68` | `15.37 GB/s` | `46.1%` | Compute / LUT-build + sync |
| **SmolLM2-360M** | `Q4Repack4x32` (`4.50 bpw`) | `194.3 MiB` | `104.42` | `21.27 GB/s` | `63.8%` | DRAM-dominant |
| **SmolLM2-360M** | `BP3_g64` (`3.25 bpw`) | `147.4 MiB` | `116.58` | `18.02 GB/s` | `54.0%` | Mixed DRAM + LUT |
| **Qwen2.5-1.5B** | `Q4Repack4x32` (`4.50 bpw`) | `828.4 MiB` | `28.94` | `25.14 GB/s` | `75.4%` | Strongly DRAM-bound |
| **Qwen2.5-1.5B** | `BP3_g64` (`3.25 bpw`) | `633.1 MiB` | `32.34` | `21.47 GB/s` | `64.4%` | DRAM-bound |
| **Qwen2.5-1.5B** | `sub3_mixed_285` (`2.86 bpw`) | `571.8 MiB` | `34.32` | `20.58 GB/s` | `61.7%` | DRAM-bound |
| **Qwen2.5-7B** | **`Q4Repack4x32` (`4.50 bpw`)** | `4,085.9 MiB` | **`6.76`** | **`28.98 GB/s`** | **`86.9%`** | **Hard DRAM Roofline** |
| **Qwen2.5-7B** | **`BP3_g64` (`3.25 bpw`, unrot)** | `3,113.6 MiB` | **`8.32` (8T `8.37`)** | **`27.17 GB/s`** | **`81.4%`** | **Hard DRAM Roofline** |
| **Qwen2.5-7B** | **`BP3_g64_gptq_qr` (calibrated)** | `3,113.6 MiB` | **`8.10`** | **`26.45 GB/s`** | **`79.3%`** | **Hard DRAM Roofline** |
| **Qwen2.5-7B** | **`sub3_mixed_285_qr` (calibrated)** | `2,804.4 MiB` | **`8.80`** | **`25.89 GB/s`** | **`77.6%`** | **Hard DRAM Roofline** |

**Key Takeaway:** At `7B` scale, Latent0's `Q4Repack4x32` achieves **`86.9%` of the raw DDR4 streaming hardware ceiling (`28.98 / 33.36 GB/s`)**—matching `llama.cpp` (`6.80 tok/s`, `87.3%`) within `0.6%` at 4T while **beating `llama.cpp` by `+6.8%` at 1T (`2.97` vs `2.78 tok/s`)**! Once a kernel reaches `85–87%` of raw DDR4 bandwidth, **no further micro-kernel tuning can break the `7.79 tok/s` Q4 wall**; only **fewer bytes per weight (`BP3_g64`, `2.85 bpw` mixed, or Track M structural factorization)** can push decode to **`8.10–8.80 tok/s` (+19% to +29%)**!

---

## 3. Falsified Cache-Hierarchy Hypothesis: Single-Stream Interleaved 3-Bit Planes

**Hypothesis:** Interleaving `[plane0_32B, plane1_32B, plane2_32B]` consecutively per 64-weight group into a single stream (eliminating 3 separate pointer streams) would reduce TLB/hardware-prefetcher stream pressure and speed up `BP3_g64` decode.

**Measured Result (Falsified on Every Model!):**

| Model | Separate MSB-First Planes (1T / 4T) | Interleaved Single-Stream (1T / 4T) | Delta (1T / 4T) |
|---|---:|---:|---:|
| **SmolLM2-360M (`bp3_g64_gptq_qr`)** | `54.68 / 108.92 tok/s` | `45.94 / 104.73 tok/s` | **`-16.0%` / `-3.8%`** |
| **Qwen2.5-1.5B (`bp3_g64_gptq_qr`)** | `14.27 / 31.96 tok/s` | `11.57 / 30.83 tok/s` | **`-18.9%` / `-3.5%`** |
| **Qwen2.5-7B (`bp3_g64`)** | **`3.55 / 8.32 tok/s`** | `2.80 / 7.93 tok/s` | **`-21.1%` / `-4.7%`** |

**Microarchitectural Root Cause:**
A 3-bit interleaved tile is `3 × 32 B = 96 bytes`, which is **not a power of two** and misaligned with 64-byte x86 cache lines. Every odd tile's `vmovdqu` load straddles two 64B cache lines (causing split-load stalls in Kaby Lake's L1d load unit), and the stride prevents clean 256-bit aligned prefetching. By contrast, **separate contiguous MSB-first planes** keep every single 32B load 32-byte aligned inside a single 64B cache line, only consume 3 of Kaby Lake's 32 L1d hardware prefetch streams, are **4%–21% faster**, AND unlock **zero-copy progressive precision truncation (`4b → 3b → 2b`)** for free!
