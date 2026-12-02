#!/usr/bin/env bash
# Measure real Apple Silicon power (Watts via macOS `powermetrics`) + throughput during
# verified 3-party Shamir + Freivalds cryptographic inference.
#
# Run on macOS (Apple Silicon M1/M2/M3/M4):
#   sudo bash scripts/bench-power-mac.sh
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script runs on macOS (Apple Silicon) using powermetrics." >&2
  exit 1
fi
if [[ "${EUID}" -ne 0 ]]; then
  echo "Run with sudo so powermetrics can read Apple SMC CPU/GPU/ANE power counters:" >&2
  echo "  sudo bash scripts/bench-power-mac.sh" >&2
  exit 1
fi

OUT_DIR="results/physical_mac_power_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT_DIR"

BIN="./target/release/latent0"
if [[ ! -x "$BIN" ]]; then
  echo "Build release binary first (as your normal user): cargo build --release -p latent0-cli" >&2
  exit 1
fi

echo "==> Capturing 5s idle baseline on Apple Silicon..."
powermetrics --samplers cpu_power,gpu_power -i 1000 -n 5 > "$OUT_DIR/idle_powermetrics.txt"
grep -E "CPU Power|GPU Power|ANE Power|Combined Power" "$OUT_DIR/idle_powermetrics.txt" | tail -n 12

run_model() {
  local LABEL="$1"
  local MODEL="$2"
  local MAXTOK="$3"
  echo "==> Metering $LABEL ($MODEL, $MAXTOK new tokens)..."
  powermetrics --samplers cpu_power,gpu_power -i 1000 > "$OUT_DIR/${LABEL}_powermetrics.txt" 2>&1 &
  local PMPID=$!
  LATENT0_MODEL="$MODEL" LATENT0_SS_COMPACT_PROFILE=wan LATENT0_REPORT_PATH="$OUT_DIR/${LABEL}_report.json" \
    "$BIN" engine generate --shares 3 --threshold 2 --freivalds --max-new-tokens "$MAXTOK" \
    "Explain in two clear sentences how secret sharing protects private prompts during distributed language model inference." \
    > "$OUT_DIR/${LABEL}_stdout.txt" 2>&1
  kill -INT "$PMPID" 2>/dev/null || true
  wait "$PMPID" 2>/dev/null || true
  echo "--- $LABEL power summary ---"
  grep -E "Combined Power|CPU Power|GPU Power" "$OUT_DIR/${LABEL}_powermetrics.txt" | head -n 10 || true
}

run_model "135m_wan" "HuggingFaceTB/SmolLM2-135M-Instruct" 24
run_model "360m_wan" "HuggingFaceTB/SmolLM2-360M-Instruct" 16
run_model "1.5b_wan" "Qwen/Qwen2.5-1.5B-Instruct" 12

echo "Saved Apple Silicon power + throughput reports to $OUT_DIR"
