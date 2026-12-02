#!/usr/bin/env bash
# Latent0 Phase 18 Zero-Config Contributor Worker Join Script
# Usage: bash scripts/physical-deploy/connect-worker.sh <coordinator-url> [pool-id] [memory-mib]
set -euo pipefail
COORD_URL="${1:-https://coord.latent0.com}"
POOL_ID="${2:-public}"
MEM_MIB="${3:-6144}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

echo "=== Latent0 Contributor Worker Bootstrap ==="
echo "Coordinator: $COORD_URL | Pool: $POOL_ID | RAM Budget: ${MEM_MIB} MiB"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Detected GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
elif command -v rocm-smi >/dev/null 2>&1; then
  echo "Detected AMD ROCm GPU"
elif [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  echo "Detected Apple Silicon Metal GPU ($(sysctl -n machdep.cpu.brand_string))"
else
  echo "Detected CPU-only host ($(nproc 2>/dev/null || echo 4) threads)"
fi

if [[ ! -x "$ROOT/target/release/latent0" ]]; then
  echo "Building release binary latent0..."
  (cd "$ROOT" && cargo build --release -p latent0-cli)
fi

exec "$ROOT/target/release/latent0" contribute \
  --coordinator "$COORD_URL" \
  --pool "$POOL_ID" \
  --memory-mib "$MEM_MIB"
