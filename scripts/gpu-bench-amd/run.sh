#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make OFFLOAD_ARCH="${OFFLOAD_ARCH:-}" run
cat amd_rocm_bench_result.json
