#!/usr/bin/env bash
# Latent0 Phase 18 Turnkey Physical Kit — NVIDIA CUDA (RTX 3060 / 4060 / 4070 / 4090 / A100 / H100)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${1:-$ROOT/results/physical_nvidia_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

echo "=== Latent0 Physical Hardware Kit: NVIDIA CUDA ==="
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv | tee "$OUT_DIR/nvidia_smi.csv"
nvcc --version | tee "$OUT_DIR/nvcc_version.txt"

echo "[1/3] Compiling & running native CUDA cryptographic shaders (RNS NTT / Share-MatMul / Key-Switch)..."
(cd "$ROOT/scripts/gpu-bench-nvidia" && bash run.sh) | tee "$OUT_DIR/cuda_kernels.log"

echo "[2/3] Building & running Latent0 Phase 18 + Phase 16 benchmarks on physical GPU..."
(cd "$ROOT" && cargo build --release -p latent0-universal --bin phase18-bench --bin phase16-bench)
(cd "$ROOT" && ./target/release/phase18-bench) | tee "$OUT_DIR/phase18_bench.log"
cp -f "$ROOT/results/phase18_runs/phase18_physical_hw_accel.json" "$OUT_DIR/" 2>/dev/null || true

echo "[3/3] Done! Results saved to: $OUT_DIR"
