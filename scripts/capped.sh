#!/usr/bin/env bash
# Run a heavy command with at most ~70% of this machine (user directive 2026-11-21): CPU quota
# 70% of the cores, memory soft limit 70% of RAM (hard limit 80%), low CPU and I/O priority, so
# the desktop and terminal stay responsive. Everything the command starts (stack, workers,
# clients) inherits the limits. Override with CAP_PERCENT.
#   scripts/capped.sh scripts/lab.sh research/tasks/elastic-7b.json
set -euo pipefail
pct="${CAP_PERCENT:-70}"
cores="$(nproc)"
mem_kb="$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
exec systemd-run --user --scope --quiet --collect \
  -p CPUQuota="$((cores * pct))%" \
  -p MemoryHigh="$((mem_kb * pct / 100))K" -p MemoryMax="$((mem_kb * (pct + 10) / 100))K" \
  nice -n 10 ionice -c 3 "$@"
