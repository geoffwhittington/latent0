# Latent0 Physical Hardware Testing Guide

This guide enables any developer or contributor with a physical **Apple Silicon Mac**, **NVIDIA CUDA GPU**, or **AMD ROCm GPU** to run Latent0's real native cryptographic shaders, full single-worker FHE & MPC benchmarks, and connect as a live confidential worker in one command.

---

## 1. Prerequisites

- Rust toolchain (`rustup`, stable Rust 1.85+)
- Git checkout of `latent0ai/latent0`
- Platform SDK:
  - **macOS (Apple Silicon M1/M2/M3/M4):** Xcode Command Line Tools (`xcode-select --install`)
  - **NVIDIA Linux/WSL2:** CUDA Toolkit 12+ (`nvcc`, `nvidia-smi`)
  - **AMD Linux:** ROCm 6+ (`hipcc`, `rocm-smi`)

---

## 2. One-Command Physical Benchmarks

### Apple Silicon (Metal + Unified Memory)
```bash
bash scripts/physical-deploy/install-and-bench-mac.sh
```
Executes native Metal compute shaders (`scripts/gpu-bench-apple-metal/latent0_metal_kernels.metal`) + `phase18-bench` on the physical Metal adapter, saving telemetry and JSON results to `results/physical_mac_<timestamp>/`.

### NVIDIA GPU (CUDA)
```bash
bash scripts/physical-deploy/install-and-bench-nvidia.sh
```
Compiles and executes native CUDA kernels (`scripts/gpu-bench-nvidia/latent0_cuda_bench.cu`: RNS NTT, Share-MatMul, Beaver, Key-Switch) + `phase18-bench` on the physical GPU, capturing `nvidia-smi` telemetry and JSON results to `results/physical_nvidia_<timestamp>/`.

### AMD GPU (ROCm / HIP)
```bash
bash scripts/physical-deploy/install-and-bench-amd.sh
```
Compiles and executes native HIP kernels (`scripts/gpu-bench-amd/latent0_rocm_bench.hip`) + `phase18-bench`, capturing `rocm-smi` telemetry to `results/physical_amd_<timestamp>/`.

---

## 3. Verification Checklist After Running on Physical Hardware

Inspect `phase18_physical_hw_accel.json` in your output directory and confirm:
1. `"is_physical_gpu": true` and `"is_software_emulator": false`.
2. `"bit_exact_vs_cpu": true` across all `65,536` GPU-resident recurrent state residues.
3. `"intermediate_host_copies": 0` (proves zero-copy VRAM residency across tokens).
4. Record the measured physical `wgpu_dispatch_ms` and native CUDA/HIP/Metal kernel latencies and upload to `gs://runs.latent0.com` via `scripts/upload-run.py`.

---

## 4. Connecting Your Machine as a Live Contributor Worker

```bash
bash scripts/physical-deploy/connect-worker.sh https://coord.latent0.com public 6144
```
For an enterprise private pool, replace `public` with your org pool ID (e.g., `acme-eu-private`).
