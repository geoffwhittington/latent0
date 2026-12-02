# Large-Model & Larger-Than-Memory Single-Binary Streaming Results (Track L + Phase 3)

**Hardware:** Intel Core i7-7820HQ (4C/8T @ 2.90 GHz, AVX2+FMA+F16C, **30 GiB physical DDR4** @ `33.36 GB/s` peak read, Samsung 990 EVO Plus NVMe @ `3.00–3.12 GB/s` cold sequential read).  
**Isolated Methodology:** Every streaming strategy (`Resident`, `MmapEvict`, `PreadRing`, `ZstdRing`, `Hybrid`) was executed in a **fresh isolated standalone subprocess** directly from the self-contained `.latent` v3 executable (`L0BUNDL3`) with zero external model files, measuring Linux `/proc/self/status` `VmHWM` (peak RSS) and `VmRSS` (steady RSS), plus `POSIX_FADV_DONTNEED` (`--drop-cache`) to force real cold NVMe reads.  
**Data Archive:** [runs.latent0.com/2026/11/27/mc-track-l-stream-v3-gt-ram](https://runs.latent0.com/2026/11/27/mc-track-l-stream-v3-gt-ram/)  
**Raw Data:** `results/p3_stream_v3_1.5b.json`, `results/p3_stream_v3_7b.json`, `results/p3_stream_v3_72b.json`.

---

## 1. Landmark Result: `38.11 GiB` `Qwen2.5-72B-Instruct` Single-Binary Executable Running on 30 GiB RAM

We compiled the entire **72-billion-parameter, 80-layer `Qwen2.5-72B-Instruct`** model into a **single self-contained native executable binary** (`compiled-qwen25-72b-stream`: `5.27 MiB` runtime code + `39,016.72 MiB` page-aligned `.latent` v3 payload = **`39,022.00 MiB` / `38.11 GiB`**, `max_layer = 470.91 MiB`) and executed it directly on a **30 GiB physical RAM laptop** with zero swap thrashing and zero external files:

| Streaming Mode | Binary Size | Pinned Layers | Startup | TTFT | Decode (`tok/s`) | **Peak RAM (`VmHWM`)** | **Steady RSS (`curRSS`)** | Sustained NVMe Stream | Output Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`PreadRing` (`--drop-cache`)** | `39,022 MiB` | `0 / 80` | **`253.5 ms`** | `139.6 s` | `0.0751 t/s` | **`1,684.1 MiB`** (`23.2×` < file) | `1,016.3 MiB` | **`3.02 GB/s`** (**100% NVMe ceil!**) | Exact (`' one for the light'`) |
| **`MmapEvict` (`MADV_DONTNEED`)** | `39,022 MiB` | `0 / 80` | **`219.5 ms`** | `191.1 s` | `0.0566 t/s` | **`739.5 MiB`** (**`52.8×` < file!**) | **`72.3 MiB`** (**`540×` < file!**) | `2.27 GB/s` | Exact (`' one for the light'`) |
| **`Hybrid (4096 MiB, drop)`** | `39,022 MiB` | `6 / 80` | `2,948.5 ms` | **`130.4 s`** | **`0.0804 t/s`** | `4,509.7 MiB` | `3,842.0 MiB` | **`2.99 GB/s`** | Exact (`' one for the light'`) |

### Key Scientific Takeaways from `72B > 30 GiB RAM`
1. **True Zero-OOM Larger-Than-RAM Self-Contained Execution:** A `38.11 GiB` executable starts in **`219.5 ms`** and streams a 72B LLM out of itself at **`739.5 MiB` peak `VmHWM` and `72.3 MiB` steady RSS** (`540×` smaller than the binary!).
2. **Double-Buffered `PreadRing` Beats `MmapEvict` by `+33%` When Exceeding Physical RAM:** In the true larger-than-RAM cold-NVMe regime, `PreadRing` overlaps Layer `L+1`'s `471 MiB` NVMe read in a dedicated background reader thread with Layer `L`'s 4-thread AVX2 compute, saturating **`3.02 GB/s` (`100%` of the measured Samsung 990 EVO+ NVMe ceiling)** vs `2.27 GB/s` for synchronous `MmapEvict` page faults.
3. **Hybrid Pinning Scales Linearly With Available RAM:** Pinning just `6 / 80` layers (`7.5%` of layers) inside a `4 GiB` RAM budget lifts 72B decode directly by `+7.0%` (`0.0751 → 0.0804 tok/s`, reducing streamed bytes per token from `38.34 GiB → 35.52 GiB`).

---

## 2. `Qwen2.5-7B-Instruct` (`3,126.1 MiB` Single Executable, `bp3_g64`, 28 Layers)

Compiled into standalone `compiled-qwen25-7b-stream` (`5.27 MiB` code + `3,120.87 MiB` weights, `max_layer = 90.33 MiB`, bit-identical output `'  During the process of photosynthesis, chloroph'` across all 6 modes):

| Streaming Mode | Pinned Layers | Startup | TTFT | Decode (`tok/s`) | **Peak RAM (`VmHWM`)** | **Steady RSS (`curRSS`)** | Stream BW | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Resident`** | `28 / 28` | `2,059.6 ms` | `1,149.1 ms` | **`8.71 t/s`** | `2,894.8 MiB` | `2,894.8 MiB` | — | Full RAM baseline |
| **`MmapEvict`** *(warm OS cache)* | `0 / 28` | **`221.4 ms`** (`9.3×` faster) | `1,284.7 ms` | **`8.01 t/s` (`92.0%`)** | **`365.7 MiB` (`7.9×` <)** | **`73.0 MiB` (`39.7×` <)** | `23.69 GB/s` | **Best when OS page cache fits model!** |
| **`PreadRing` (warm)** | `0 / 28` | `218.1 ms` | `4,399.1 ms` | `1.69 t/s` | `545.8 MiB` | `253.7 MiB` | `5.00 GB/s` | Double-buffered copy path |
| **`PreadRing` (`--drop-cache` cold)** | `0 / 28` | `223.8 ms` | `9,748.1 ms` | `0.86 t/s` | **`545.9 MiB`** | `253.7 MiB` | **`2.53 GB/s`** | Forced cold NVMe (`84%` ceiling) |
| **`Hybrid (1024 MiB, cold)`** | `8 / 28` | `905.2 ms` | `7,539.1 ms` | `1.06 t/s` | `1,268.5 MiB` | `976.5 MiB` | `2.34 GB/s` | `+23%` over pure cold stream |
| **`Hybrid (2048 MiB, cold)`** | `19 / 28` | `1,572.4 ms` | `4,243.8 ms` | **`1.59 t/s`** | `2,262.3 MiB` | `1,970.2 MiB` | `1.84 GB/s` | **`+85%` over pure cold stream** |

---

## 3. `Qwen2.5-1.5B-Instruct` (`770.6 MiB` Raw vs `754.2 MiB` Zstd-3 Single Executable, 28 Layers)

| Variant & Mode | File Size | Pinned | Startup | Decode (`tok/s`) | **Peak RAM (`VmHWM`)** | **Steady RSS (`curRSS`)** | Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| Raw `Resident` | `770.6 MiB` | `28 / 28` | `669.4 ms` | **`34.73 t/s`** | `706.2 MiB` | `706.2 MiB` | Full RAM baseline |
| Raw **`MmapEvict`** | `770.6 MiB` | `0 / 28` | **`215.5 ms`** | **`31.95 t/s` (`92.0%`)** | **`200.7 MiB`** | **`72.8 MiB`** | `9.7×` lower steady RSS at `92%` speed |
| Raw `PreadRing` (warm / cold) | `770.6 MiB` | `0 / 28` | `215.0 ms` | `5.80 / 3.16 t/s` | `234.0 MiB` | `109.1 MiB` | `2.10 GB/s` cold NVMe |
| Raw `Hybrid (256M / 512M, cold)` | `770.6 MiB` | `8 / 22` | `348 / 544 ms` | `3.61 / 5.13 t/s` | `379 / 634 MiB` | `255 / 509 MiB` | Smooth RAM-vs-speed trade-off |
| **Zstd-3 `ZstdRing` (warm / cold)** | `754.2 MiB` | `0 / 28` | `214.9 ms` | `2.76 / 2.00 t/s` | `370.7 MiB` | `245.8 MiB` | **Honest Negative Result:** only `-2.1%` smaller, **`-37%` slower!** |
| Zstd-3 `Hybrid (512M, cold)` | `754.2 MiB` | `22 / 28` | `650.1 ms` | `3.26 t/s` | `770.0 MiB` | `645.1 MiB` | Raw page-aligned beats zstd on NVMe |

### Design Law for `.latent` v3 Deployment
- **Never zstd-compress quantized 3-bit/4-bit bitplane chunks on NVMe:** Post-quantized bitplanes are near maximum Shannon entropy (`-2.1%` size gain vs `-37%` throughput loss from decompression + extra ring buffers).
- **Use `MmapEvict`** when the host has generous OS page cache but tight per-process cgroup/RSS limits (`92%` of resident speed at `73 MiB` RSS!).
- **Use `Hybrid(ram_budget)` / `PreadRing`** when the model strictly exceeds physical RAM (like `38.1 GiB` 72B on `30 GiB` RAM): saturates `100%` of cold NVMe bandwidth (`3.02 GB/s`) with zero page-fault stalls!
