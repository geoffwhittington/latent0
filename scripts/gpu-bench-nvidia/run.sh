#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make ARCH="${ARCH:-sm_75}" run
cat nvidia_bench_result.json
