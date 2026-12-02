#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Apple Metal benchmark kit requires macOS (Apple Silicon)." >&2
  exit 1
fi
xcrun swift run_metal_bench.swift
