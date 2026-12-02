# Latent0 Phase 14 — Standalone Apple Silicon Metal Cryptographic & AI Benchmark Kit

Self-contained **Apple Metal 3.1** benchmark suite for validating **hardware performance** and **cross-vendor bit-exact parity** (`ProtectedTensorContractV14`) on any Apple Silicon Mac (**M1 / M2 / M3 / M4**, including 8 GB / 16 GB unified memory consumer Macs!).

## Why Apple Silicon Metal Is Special for Latent0
- **Zero-Copy Unified Memory (`MTLResourceStorageModeShared`)**: CPU TCP/HPKE networking and Metal GPU kernels share the exact same physical DRAM pages with **0 PCIe copy overhead**.
- **Native 64-bit Integer Arithmetic (`ulong` / `mulhi`)**: Exact `Z_{2^64}` and `Z_{2^128}` secret-share arithmetic runs natively in MSL without 32-bit limb emulation.
- **Zero External Dependencies**: Uses macOS built-in `swift` + `Metal.framework` (no Xcode project needed; also compatible with `cargo run --release` via `latent0-gpu` `wgpu` Metal backend!).

## Kernels Benchmarked (`latent0_metal_kernels.metal`)
1. **Q8 × `Z_{2^64}` Secret-Share Linear MatMul** (`3584 × 3584`)
2. **Exact `Z_{2^128}` Secret-Share Multiply (`mulhi`)**
3. **2PC Beaver Triple Multiplication in `Z_{2^64}`**
4. **GPU-Parallel Batched FSS / BGI19 DCF Evaluation**
5. **GPU-Parallel Cryptographic Preprocessing PRG (Beaver triples)**
6. **Negacyclic CKKS/BFV/BGV Forward NTT (`N = 8192`, `q = 1073707009`)**
7. **GPU-Resident 8-Layer Protected Pipeline** (0 intermediate host copies; persistent KV in unified memory)

## Usage on macOS (Apple Silicon)
```bash
bash run.sh
```
Produces `apple_metal_bench_result.json` with identical schema and golden-vector verification to the NVIDIA CUDA and AMD ROCm/HIP kits.
