#!/usr/bin/env bash
# Reproducible local demonstration of Latent0 Phase 4:
# Compiles SmolLM2-135M into reusable signed L0PKSH02 shards, verifies signatures,
# and generates a live protected streaming LLM response across 4 persistent TCP workers
# (2 independent MPC lanes x 2 shards, 0 B coordinator inference payload).
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"

SHARD_DIR=".latent0-shards/smollm2-135m-2s"
cargo build --release --offline -p latent0-pkshard --bin latent0-shard

if [ ! -f "$SHARD_DIR/manifest.json" ]; then
  ./target/release/latent0-shard compile \
    --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --shards 2 \
    --quant q8 \
    --out-dir "$SHARD_DIR"
fi

echo "=== Verifying L0PKSH02 Shard 0 Signature & Payload SHA-256 ==="
./target/release/latent0-shard inspect \
  "$SHARD_DIR/HuggingFaceTB__SmolLM2-135M-Instruct.shard0of2.l0pksh02" \
  --verify-payload | head -n 30

echo "=== Live 4-Worker Direct P2P 2PC Generation (Worker-Side BGI16 DPF + RFC 9180 HPKE) ==="
./target/release/latent0-shard generate \
  --manifest "$SHARD_DIR/manifest.json" \
  --prompt "${1:-What is the capital of France? Answer in one short sentence.}" \
  --max-tokens "${2:-24}"
