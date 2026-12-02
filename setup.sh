#!/usr/bin/env bash
# Build Latent0, place the executables at ./latent0 (and ./latent0-ckks) and download the public model.
set -euo pipefail
cd "$(dirname "$0")"
command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"
# One executable: CLI, private client, in-process contributor, research and engine commands.
cargo build --release --package latent0-cli --bin latent0
cp target/release/latent0 ./latent0
chmod 755 ./latent0
./latent0 fetch
# Engine experiment binary (secret-sharing tier; stable Rust). The CKKS experiments (2, 4) need
# nightly Rust (poulpy uses f128) and the `ckks` feature.
cargo build --release -p latent0-engine --bin latent0-ckks
if command -v rustup >/dev/null 2>&1 && { rustup toolchain list 2>/dev/null | grep -q nightly || rustup toolchain install nightly --profile minimal; }; then
  cargo +nightly build --release -p latent0-engine --features ckks --bin latent0-ckks --target-dir target/nightly \
    && cp target/nightly/release/latent0-ckks ./latent0-ckks \
    || { echo "warning: nightly CKKS build failed; using the stable secret-sharing-only binary" >&2; cp target/release/latent0-ckks ./latent0-ckks; }
else
  echo "warning: nightly Rust unavailable; CKKS experiments not built" >&2
  cp target/release/latent0-ckks ./latent0-ckks
fi
chmod 755 ./latent0-ckks
# Rust coordinator API for the CLI worker registry.
(cd services/coordinator && cargo build --release)
cp services/coordinator/target/release/latent0-coordinator ./latent0-coordinator
chmod 755 ./latent0-coordinator
# Separate account/task API service (PostgreSQL + Redis are started via docker compose).
(cd services/api && cargo build --release)
cp services/api/target/release/latent0-api ./latent0-api
chmod 755 ./latent0-api
echo "Setup complete. Try: ./encrypt.sh \"The capital of Finland is\"  or  ./encrypt.sh --backend ckks \"...\""
