# Latent0 Phase 18 — Physical Hardware Acceleration & Adaptive VRAM Compiler

**Date:** 2026-11-28  
**Local Host Hardware Probe:** `x86_64` Linux, 8 logical CPUs (Intel Core i7-7820HQ AVX2+FMA), 30.6 GiB RAM, Mesa Vulkan `llvmpipe` (**software emulator — strictly flagged `is_physical_gpu = false`, `is_software_emulator = true`**)  
**Machine-Readable Evidence:** [`results/phase18_runs/phase18_physical_hw_accel.json`](../results/phase18_runs/phase18_physical_hw_accel.json)  
**Source Implementation:** [`crates/latent0-gpu/src/phase18_hw_adaptive.rs`](../crates/latent0-gpu/src/phase18_hw_adaptive.rs), [`scripts/physical-deploy/`](../scripts/physical-deploy/)

---

## 1. Strict Honesty on Local Hardware vs Physical GPUs

Per Latent0's non-negotiable local-hardware-only constraint, Phase 18 executes **zero rented cloud GPUs** and probes the live `wgpu` OS adapter directly (`DeviceType::Cpu` / `llvmpipe` strictly detected and flagged).
- **What is measured live on this host:** Bit-exact WGSL compute execution, GPU-resident persistent encrypted recurrent state (`0` intermediate host-GPU transfers across `T = 8` tokens), and batched multi-request dispatch (`B = 16` independent encrypted requests in ONE compute submission = `65,536` bit-exact RNS residues verified!).
- **What is an analytical projection (NOT physical GPU measurement):** The 6-tier consumer VRAM throughput estimates (`1.8` to `18.0 tok/s`) in §3. Turnkey one-command kits for physical Apple Silicon, NVIDIA CUDA, and AMD ROCm machines are ready under [`scripts/physical-deploy/`](../scripts/physical-deploy/) and documented in [`docs/PHYSICAL_TESTING_GUIDE.md`](PHYSICAL_TESTING_GUIDE.md).

---

## 2. Live GPU-Resident Persistent Encrypted Recurrent State & `B = 16` Batching

Kernel: `wgsl_gpu_resident_recurrent_step()` (`crates/latent0-gpu/src/phase18_hw_adaptive.rs`) updates `E(h_t) = (A_bar · E(h_{t-1}) + B_bar · E(x_t)) mod q_l` in-place across 4 verified 30-bit RNS primes (`120-bit` dynamic range in native WGSL `u32`).

| Metric | Measured Result (`phase18-bench`) |
| --- | --- |
| Sequential tokens executed in VRAM | **8 tokens** (1 command encoder) |
| Concurrent independent encrypted requests batched | **16 requests** (`gid.z = batch_idx`) |
| Intermediate host↔GPU state transfers | **0 copies** (`h_0` uploaded once, `h_8` read once) |
| Total RNS residues verified vs CPU reference | **65,536 / 65,536 (100% bit-exact)** |
| CPU reference vs `wgpu` (`llvmpipe` SW Vulkan) | `8.19 ms` CPU vs `6.26 ms` `wgpu` (correctness proof only — NOT physical GPU timing) |

---

## 3. 6-Tier Consumer VRAM Hardware-Adaptive Compiler Selector

The adaptive compiler automatically tailors shard encoding (`L0SHRD04` streamed Q8 vs resident baked NTT), concurrent encrypted batch size, and backend selection across consumer VRAM tiers:

| Consumer VRAM Tier | Representative GPUs | Shard Storage / Load Strategy | Max Enc Batch | Resident VRAM | Analytical Est. (`mamba-130m` FHE)* |
| ---: | --- | --- | ---: | ---: | ---: |
| **4 GB** | GTX 1650 / RTX 3050 Mobile | `compact_q8_layer_stream_ntt` | 4 | 2.1 GB | ~1.8 tok/s *(analytical)* |
| **6 GB** | RTX 3060 Laptop / RTX 2060 | `compact_q8_load_ntt` | 8 | 3.4 GB | ~3.2 tok/s *(analytical)* |
| **8 GB** | RTX 4060 / RX 7600 | `baked_ntt_resident_vram` | 16 | 4.8 GB | ~5.5 tok/s *(analytical)* |
| **12 GB** | RTX 4070 / RX 6700 XT | `baked_ntt_resident_vram` | 32 | 7.2 GB | ~8.5 tok/s *(analytical)* |
| **16 GB** | Apple M2/M3 Pro 16GB / RTX 4080 | `zero_copy_unified_mmap_ntt` | 32 | 9.8 GB | ~11.2 tok/s *(analytical)* |
| **24 GB+** | RTX 4090 / RX 7900 XTX / M3 Max | `full_baked_ntt_shoup_vram` | 64 | 16.5 GB | ~18.0 tok/s *(analytical)* |

*\*Explicitly classified as `analytical_projection_not_measured_on_physical_gpu` until executed via the physical test kits below.*

---

## 4. Turnkey Physical Hardware Deployment Kits

- **Apple Silicon Metal:** [`scripts/physical-deploy/install-and-bench-mac.sh`](../scripts/physical-deploy/install-and-bench-mac.sh)
- **NVIDIA CUDA:** [`scripts/physical-deploy/install-and-bench-nvidia.sh`](../scripts/physical-deploy/install-and-bench-nvidia.sh)
- **AMD ROCm/HIP:** [`scripts/physical-deploy/install-and-bench-amd.sh`](../scripts/physical-deploy/install-and-bench-amd.sh)
- **Contributor Worker Auto-Join:** [`scripts/physical-deploy/connect-worker.sh`](../scripts/physical-deploy/connect-worker.sh)
