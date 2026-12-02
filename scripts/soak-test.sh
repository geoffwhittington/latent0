#!/usr/bin/env bash
# Latent0 Phase 20 Sustained Soak Test Runner
# Usage: bash scripts/soak-test.sh [60s|1h|8h|24h|48h|<seconds>]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DUR_ARG="${1:-60s}"

case "$DUR_ARG" in
  *s) SECS="${DUR_ARG%s}" ;;
  *m) SECS=$(( ${DUR_ARG%m} * 60 )) ;;
  *h) SECS=$(( ${DUR_ARG%h} * 3600 )) ;;
  *)  SECS="$DUR_ARG" ;;
esac

echo "=== Latent0 Sustained Confidential Soak Test (${SECS}s) ==="
if [[ ! -x "$ROOT/target/release/phase20-bench" ]]; then
  (cd "$ROOT" && cargo build --release -p latent0-universal --bin phase20-bench)
fi

(cd "$ROOT" && ./target/release/phase20-bench "$SECS")
echo "Soak report written to: $ROOT/results/phase20_runs/phase20_security_reliability.json"
