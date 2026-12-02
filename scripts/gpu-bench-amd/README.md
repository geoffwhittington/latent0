# Latent0 Phase 14 — Standalone AMD ROCm/HIP Cryptographic & AI Benchmark Kit

Self-contained AMD ROCm/HIP benchmark suite for validating **hardware performance** and **cross-vendor bit-exact parity** (`ProtectedTensorContractV14`) on any AMD RDNA2/RDNA3 consumer GPU (4–24 GB VRAM: RX 6600/7600/7900) or CDNA2/CDNA3 accelerator (MI210/MI250/MI300).

## Kernels Benchmarked
1. **Q8 × `Z_{2^64}` Secret-Share Linear MatMul** (`wave32`/`wave64` coalesced)
2. **Exact `Z_{2^128}` Multiply (`__umul64hi`)**
3. **2PC Beaver Triple Multiplication in `Z_{2^64}`**
4. **GPU-Parallel Batched FSS / BGI19 DCF Evaluation**
5. **GPU-Parallel Cryptographic Preprocessing PRG (Beaver triples)**
6. **Negacyclic CKKS/BFV/BGV Forward NTT (`N = 8192`, `q = 1073707009`)**
7. **GPU-Resident 8-Layer Protected Pipeline (0 intermediate host transfers)**
8. **Async Dual-Stream (`hipStream_t`) Compute + Pinned Host Transfer Overlap**

## Prerequisites
- AMD ROCm 6.x (`hipcc`)
- Supported AMD GPU (`gfx1030`, `gfx1100`, `gfx90a`, `gfx942`, etc.)

## Usage
```bash
bash run.sh
# Or override offload arch:
OFFLOAD_ARCH=gfx1100 bash run.sh
```

Produces `amd_rocm_bench_result.json` with identical schema and golden-vector check to the NVIDIA and Apple Silicon kits.
