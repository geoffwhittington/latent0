#!/usr/bin/env bash
# S2: aggregate verified throughput vs workers / sessions / operators on the real stack.
# Each config: "workers:sessions:operators". Q_DELAYS one-way proxy delays (RTT = 4x).
#   Q_CONFIGS="3:1:3 6:1:3 3:4:3 9:1:3" Q_DELAYS="0 12.5" scripts/quorum-sweep.sh
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
out="${Q_OUT:-$repo/results/elastic_runs}"
mkdir -p "$out"
for d in ${Q_DELAYS:-0 12.5}; do
  for cfg in ${Q_CONFIGS:-3:1:3 6:1:3 3:4:3 9:1:3}; do
    IFS=: read -r w s o <<< "$cfg"
    tag="w${w}-s${s}-o${o}-oneway${d}ms"
    L0E_WORKERS="$w" L0E_SESSIONS="$s" L0E_THREADS="$s" L0E_OPERATORS="$o" L0E_MEM_MIB=$((2048 * s)) L0E_WORKER_DELAY_MS="$d" \
      L0E_SAMPLES="${Q_SAMPLES:-$repo/tests/sdk-contract/burst-samples.json}" \
      L0E_OUTPUT="$out/$tag.json" scripts/e2e-full-stack.sh >"$out/$tag.log" 2>&1 || echo "run $tag failed"
    cp "$repo/.latent0-workers/e2e-stack/logs/api.log" "$out/$tag.api.log" 2>/dev/null || true
  done
done
