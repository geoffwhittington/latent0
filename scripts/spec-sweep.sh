#!/usr/bin/env bash
# Real-stack speculative-decoding sweep: SmolLM2-360M target, with and without a local
# SmolLM2-135M draft (k = S_K, default 4), at each one-way proxy delay (RTT = 4 x delay).
#   S_DELAYS="0 5 12.5 25" scripts/spec-sweep.sh
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
out="${S_OUT:-$repo/results/wan_runs/spec360m}"
mkdir -p "$out"
export LATENT0_API_MODELS="${S_MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
for d in ${S_DELAYS:-0 5 12.5 25}; do
  for mode in ${S_MODES:-nodraft draft}; do
    if [[ "$mode" == draft ]]; then export LATENT0_DRAFT_MODEL="${S_DRAFT:-HuggingFaceTB/SmolLM2-135M-Instruct}" LATENT0_DRAFT_K="${S_K:-4}"; else export LATENT0_DRAFT_MODEL=off; unset LATENT0_DRAFT_K; fi
    L0E_WORKER_DELAY_MS="$d" L0E_SAMPLES="${S_SAMPLES:-$repo/tests/sdk-contract/wan-samples-360m.json}" \
      L0E_OUTPUT="$out/oneway${d}ms-$mode.json" scripts/e2e-full-stack.sh >"$out/oneway${d}ms-$mode.log" 2>&1 || echo "run $d $mode failed"
    cp "$repo/.latent0-workers/e2e-stack/logs/api.log" "$out/oneway${d}ms-$mode.api.log" 2>/dev/null || true
  done
done
