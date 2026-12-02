#!/usr/bin/env bash
# Real-stack WAN sweep: for each one-way worker delay, bring up the full stack
# (scripts/e2e-full-stack.sh) behind latent0-netem-proxy and run the WAN sample set.
# Also runs the long-prefill case with fused prefill (LATENT0_PREFILL_PLAIN_MIN=0) to
# choose the plain-prefill threshold per RTT.
#   W_DELAYS="0 2.5 10 25 50" W_OUT=results/wan_runs scripts/wan-sweep.sh
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
out="${W_OUT:-$repo/results/wan_runs}"
mkdir -p "$out"
for d in ${W_DELAYS:-0 2.5 10 25 50}; do
  tag="oneway${d}ms"
  L0E_WORKER_DELAY_MS="$d" L0E_SAMPLES="$repo/tests/sdk-contract/wan-samples.json" \
    L0E_OUTPUT="$out/$tag-plain.json" scripts/e2e-full-stack.sh >"$out/$tag-plain.log" 2>&1 || echo "run $tag-plain failed"
  if [[ "${W_FUSED:-1}" == 1 ]]; then
    LATENT0_PREFILL_PLAIN_MIN=0 L0E_WORKER_DELAY_MS="$d" L0E_SAMPLES="$repo/tests/sdk-contract/long-prefill-samples.json" \
      L0E_OUTPUT="$out/$tag-fusedprefill.json" scripts/e2e-full-stack.sh >"$out/$tag-fusedprefill.log" 2>&1 || echo "run $tag-fused failed"
  fi
done
