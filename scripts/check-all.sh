#!/usr/bin/env bash
# Everything, locally, in one command: builds, unit tests, the engine's real-weight integration
# suites, and every end-to-end script on the local stack, then the smoke and vision lab tasks.
#
#   scripts/check-all.sh            # full (about 45-60 min on an 8-thread laptop)
#   CHECK_QUICK=1 scripts/check-all.sh   # skip the long engine suites
#
# Writes results/regression/<UTC time>.md (one line per step, pass/fail, duration, log path).
set -uo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export PATH="$HOME/.cargo/bin:$PATH"
export DATABASE_URL="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
dir="$repo/results/regression/$stamp"; mkdir -p "$dir"
md="$repo/results/regression/$stamp.md"
echo "# Regression $stamp ($(git rev-parse --short HEAD))" >"$md"
echo >>"$md"; echo "| step | result | seconds | log |" >>"$md"; echo "|---|---|---|---|" >>"$md"
fails=0
step() { # name, command...
  local name="$1"; shift
  local log="$dir/$name.log" t0=$(date +%s)
  echo "== $name" >&2
  if "$@" >"$log" 2>&1; then r=pass; else r=FAIL; fails=$((fails + 1)); fi
  echo "| $name | $r | $(( $(date +%s) - t0 )) | regression/$stamp/$name.log |" >>"$md"
  echo "   $r ($(( $(date +%s) - t0 ))s)" >&2
}
docker compose up -d postgres redis >/dev/null 2>&1
step build bash -c 'cargo build --release --workspace --all-targets && (cd services/api && cargo build --release) && (cd services/coordinator && cargo build --release) && install -m 755 target/release/latent0 ./latent0 && install -m 755 target/release/latent0-ckks ./latent0-ckks && install -m 755 services/api/target/release/latent0-api ./latent0-api && install -m 755 services/coordinator/target/release/latent0-coordinator ./latent0-coordinator'
step unit-workspace cargo test --release --workspace --lib
step unit-cli cargo test --release -p latent0-cli
step unit-sdk cargo test --release -p latent0-sdk
step unit-api bash -c 'cd services/api && cargo test --release'
step unit-coordinator bash -c 'cd services/coordinator && cargo test --release'
step catalog bash -c 'python3 -c "import jsonschema" 2>/dev/null && python3 scripts/validate-catalog.py || echo "jsonschema not installed: skipped"'
if [[ "${CHECK_QUICK:-0}" != 1 ]]; then
  step research cargo test --release -p latent0
  for t in bandwidth secret_sharing sharding framed_sessions sliced moe vlm speculative remote_workers verified; do
    step "engine-$t" cargo test --release -p latent0-engine --test "$t"
  done
fi
step e2e-full-stack env L0E_OUTPUT="$dir/full-stack.json" scripts/e2e-full-stack.sh
step e2e-credits bash -c 'scripts/e2e-credits.sh && git checkout -q results/overnight_runs/credits-e2e.json'
step e2e-device-login env L0D_OUT="$dir/device-login.json" scripts/e2e-device-login.sh
step e2e-token-scopes env L0T_OUT="$dir/token-scopes.json" scripts/e2e-token-scopes.sh
step e2e-worker-versions env L0V_OUT="$dir/worker-versions.json" scripts/e2e-worker-versions.sh
step e2e-session-lease env L0S_OUT="$dir/session-lease.json" scripts/e2e-session-lease.sh
step lab-smoke env LAB_OUT="$dir/lab-smoke" scripts/lab.sh research/tasks/smoke.json
step lab-vision env LAB_OUT="$dir/lab-vision" scripts/lab.sh research/tasks/vision-smoke.json
echo >>"$md"; echo "**$fails failed step(s).**" >>"$md"
cat "$md"
exit $(( fails > 0 ))
