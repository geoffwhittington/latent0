#!/usr/bin/env bash
# Latent0 Phase 18 Turnkey Physical Kit — AMD ROCm/HIP (RX 7600 / 7900 XTX / MI250 / MI300)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${1:-$ROOT/results/physical_amd_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

echo "=== Latent0 Physical Hardware Kit: AMD ROCm/HIP ==="
rocm-smi --showproductname --showmeminfo vram 2>/dev/null | tee "$OUT_DIR/rocm_smi.txt" || true
hipcc --version | tee "$OUT_DIR/hipcc_version.txt"

echo "[1/3] Compiling & running native HIP cryptographic shaders..."
(cd "$ROOT/scripts/gpu-bench-amd" && bash run.sh) | tee "$OUT_DIR/hip_kernels.log"

echo "[2/3] Building & running Latent0 Phase 18 benchmarks on physical AMD GPU..."
(cd "$ROOT" && cargo build --release -p latent0-universal --bin phase18-bench)
(cd "$ROOT" && ./target/release/phase18-bench) | tee "$OUT_DIR/phase18_bench.log"
cp -f "$ROOT/results/phase18_runs/phase18_physical_hw_accel.json" "$OUT_DIR/" 2>/dev/null || true

echo "[3/3] Done! Results saved to: $OUT_DIR"
