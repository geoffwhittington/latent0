# Latent0 Phase 14 — Standalone NVIDIA CUDA Cryptographic & AI Benchmark Kit

Self-contained CUDA benchmark suite for validating **hardware performance** and **cross-vendor bit-exact parity** (`ProtectedTensorContractV14`) on any NVIDIA GPU (from **4 GB consumer RTX/GTX/Quadro** through **A100/H100**).

## Kernels Benchmarked
1. **Q8 × `Z_{2^64}` Secret-Share Linear MatMul** (native `uint64_t`, coalesced row-major & tiled shared memory)
2. **Exact `Z_{2^128}` Secret-Share Multiply (`__umul64hi`)**
3. **2PC Beaver Triple Multiplication in `Z_{2^64}`**
4. **GPU-Parallel Batched FSS / BGI19 DCF Evaluation (8-level binary tree compare)**
5. **GPU-Parallel Cryptographic Preprocessing PRG (Beaver triple generation)**
6. **Negacyclic CKKS/BFV/BGV Forward NTT & Inverse NTT (`N = 4096` and `N = 8192`, `q = 1073707009`)**
7. **GPU-Resident Multi-Layer Protected Pipeline** (0 intermediate CPU↔GPU copies; KV + activations stay in VRAM)
8. **Image/Video Conv2D 3×3 Residual Denoising Step & Audio FIR-16 Tanh Block**
9. **Asynchronous Dual-Stream Compute + Pinned Host/Network Transfer Overlap (`cudaStream_t`)**

## Prerequisites
- NVIDIA CUDA Toolkit (`nvcc` 11.8+ or 12.x)
- Any NVIDIA GPU with `sm_75`+ (RTX 20/30/40/50, T4, L4, A10, A100, H100) or `ARCH=sm_52` for Maxwell/Pascal

## Usage
```bash
bash run.sh
# Or specify architecture explicitly:
ARCH=sm_86 bash run.sh
```

Produces `nvidia_bench_result.json` with device VRAM, clock/SM count, per-kernel latencies (ms), throughput (GOPS), GPU-resident speedup, async stream overlap ratio, and `golden_vector_match: true`.
