#!/usr/bin/env bash
# Latent0 Reproducible Public Benchmark Suite (Phase 27)
#
# Runs deterministic cryptographic verification, real-weight 10-20x activation compression
# evaluation, and (when Intel RAPL is available) hardware-metered power & economics benchmarks.
#
# Usage:
#   bash scripts/repro-benchmarks.sh [output_dir]
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
OUT_DIR="${1:-results/repro_$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUT_DIR"

echo "==> [1/4] Building release latent0 binary"
cargo build --release -p latent0-cli

echo "==> [2/4] Running protocol, NAT/STUN, compact-wire, coordinator, and scheduler tests"
cargo test --release -p latent0-proto -p latent0-client -p latent0-sdk --lib | tee "$OUT_DIR/test_proto_sdk.log"
cargo test --release -p latent0-engine --lib compact_wire | tee "$OUT_DIR/test_compact_wire.log"
(cd services/coordinator && cargo test --release) | tee "$OUT_DIR/test_coordinator.log"
(cd services/api && cargo test --release scheduler) | tee "$OUT_DIR/test_scheduler.log"

echo "==> [3/4] Running real-weight Phase 15-17 compact wire & activation compression benchmark"
./target/release/latent0 engine compact-bench \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --out "$OUT_DIR/activation_compression.md"

echo "==> [4/4] Running hardware-metered power & empirical economics benchmark"
python3 -u scripts/bench-economics.py \
  --binary ./target/release/latent0 \
  --out-json "$OUT_DIR/economics_measured.json" \
  --out-md "$OUT_DIR/economics_report.md"

echo ""
echo "=========================================================="
echo "Reproducible benchmark suite complete: $OUT_DIR"
ls -lh "$OUT_DIR"
echo "=========================================================="
