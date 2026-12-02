#!/usr/bin/env bash
# One-command tour of the Latent0 results (run ./setup.sh first). ~3-5 minutes on a laptop.
set -euo pipefail
cd "$(dirname "$0")"
P="The capital of Finland is"
hr() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }

hr "1. Keyed latent transform: computes correctly ... and is broken"
./encrypt.sh "$P" --output /tmp/l0demo-in.latent0 >/dev/null
./latent0 process /tmp/l0demo-in.latent0 /tmp/l0demo-out.latent0 | grep -E "Processing time"
LATENT0_KEY=.latent0/private.key ./latent0 decrypt /tmp/l0demo-out.latent0 | sed -n '3,4p'
./latent0 attack /tmp/l0demo-in.latent0 2>/dev/null | grep -E "VERDICT|Attack E reconstructed"

hr "2. CKKS (zero trust): one real projection on 3 isolated workers, independently encrypted partitions"
./encrypt.sh --backend ckks --workers 3 "$P" --output /tmp/l0demo-c.latent0 | grep -E "partition|Payload"
./latent0 process /tmp/l0demo-c.latent0 /tmp/l0demo-cout.latent0 | grep -E "worker-|total"
./latent0 decrypt /tmp/l0demo-cout.latent0 --reference "$P" | grep Max

hr "3. Secret sharing (fast tier): full model, Shamir t=2 of n=4, Freivalds verification"
./latent0-ckks generate "$P" --shares 4 --threshold 2 --freivalds --max-new-tokens 8 2>&1 | tr '\r' '\n' | grep -E "position|continuation|Prefill|Secret sharing"

hr "4. ... a worker that tampers with its share is caught and identified"
./latent0-ckks generate "$P" --shares 3 --threshold 1 --freivalds --malicious 2:tamper --max-new-tokens 2 2>&1 | tr '\r' '\n' | grep -E "position|Error|Secret sharing" || true

rm -f /tmp/l0demo-*.latent0
hr "Done — see docs/PRODUCT_ARCHITECTURE.md"
