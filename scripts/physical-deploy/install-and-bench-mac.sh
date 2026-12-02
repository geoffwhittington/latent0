#!/usr/bin/env bash
# Latent0 Phase 18 Turnkey Physical Kit — Apple Silicon (M1/M2/M3/M4 Metal)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${1:-$ROOT/results/physical_mac_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

echo "=== Latent0 Physical Hardware Kit: Apple Silicon Metal ==="
uname -a | tee "$OUT_DIR/host_info.txt"
sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null | tee -a "$OUT_DIR/host_info.txt" || true
system_profiler SPDisplaysDataType 2>/dev/null | grep -E "Chipset|Total Number of Cores|Metal" | tee -a "$OUT_DIR/host_info.txt" || true

echo "[1/3] Running native Metal cryptographic shaders (NTT / Share-MatMul / Beaver / FSS)..."
(cd "$ROOT/scripts/gpu-bench-apple-metal" && bash run.sh) | tee "$OUT_DIR/metal_kernels.log"

echo "[2/3] Building & running Latent0 Phase 18 + Phase 16 benchmarks on Metal/NEON..."
(cd "$ROOT" && cargo build --release -p latent0-universal --bin phase18-bench --bin phase16-bench)
(cd "$ROOT" && ./target/release/phase18-bench) | tee "$OUT_DIR/phase18_bench.log"
cp -f "$ROOT/results/phase18_runs/phase18_physical_hw_accel.json" "$OUT_DIR/" 2>/dev/null || true

echo "[3/3] Done! Results saved to: $OUT_DIR"
