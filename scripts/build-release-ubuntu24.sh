#!/usr/bin/env bash
# Build an Ubuntu 24.04 (GLIBC 2.39) Latent0 release tarball locally via Docker ($0 cloud cost)
# so GCE VMs (Ubuntu 24.04 LTS) can run fresh `main` commits even when the host runs newer GLIBC.
#
# Output: /tmp/l0-release/latent0-<short-sha>.tar.gz
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-/tmp/l0-release}"
mkdir -p "$OUT_DIR"

SHA="$(git -C "$REPO_ROOT" rev-parse --short=12 HEAD)"
DIST_NAME="latent0-${SHA}"
TAR_PATH="${OUT_DIR}/${DIST_NAME}.tar.gz"

echo "==> Building Ubuntu 24.04 release tarball ${TAR_PATH} (HEAD=${SHA})"
docker run --rm \
  -v "${REPO_ROOT}:/src:ro" \
  -v "${OUT_DIR}:/out" \
  -v "latent0-u24-cargo:/cargo" \
  -v "latent0-u24-rustup:/rustup" \
  -v "latent0-u24-target:/target" \
  -e CARGO_HOME=/cargo \
  -e RUSTUP_HOME=/rustup \
  -e CARGO_TARGET_DIR=/target/root \
  -e DIST_NAME="${DIST_NAME}" \
  ubuntu:24.04 bash -euo pipefail -c '
    export DEBIAN_FRONTEND=noninteractive
    export PATH="/cargo/bin:$PATH"
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends build-essential pkg-config libssl-dev curl ca-certificates git
    if ! command -v rustc >/dev/null 2>&1; then
      curl -fsS https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
    else
      rustup update stable --no-self-update
    fi
    rustc --version
    # Copy repo sources cleanly to writable workdir (excludes host target/ & gitignored files)
    mkdir -p /work
    tar -C /src \
      --exclude="./target" \
      --exclude="apps/*/target" \
      --exclude="services/*/target" \
      --exclude=".git" \
      --exclude="node_modules" \
      -cf - Cargo.toml Cargo.lock .cargo USERGUIDE.md apps crates services tools deploy schemas models.json tests.json bench-catalog.json docker-compose.yml \
      | tar -C /work -xf -
    cd /work
    echo "==> Building latent0 CLI (release, with embedded web UI)"
    cargo build --release --package latent0-cli
    echo "==> Building latent0-coordinator (release)"
    CARGO_TARGET_DIR=/target/coord cargo build --release --manifest-path services/coordinator/Cargo.toml
    echo "==> Building latent0-api (release)"
    CARGO_TARGET_DIR=/target/api cargo build --release --manifest-path services/api/Cargo.toml

    STAGE="/tmp/${DIST_NAME}"
    rm -rf "${STAGE}"
    mkdir -p "${STAGE}/bin" "${STAGE}/web"
    cp /target/root/release/latent0 "${STAGE}/bin/latent0"
    cp /target/coord/release/latent0-coordinator "${STAGE}/bin/latent0-coordinator"
    cp /target/api/release/latent0-api "${STAGE}/bin/latent0-api"
    chmod +x "${STAGE}/bin/"*
    if [[ -d services/web/build ]]; then
      cp -r services/web/build services/web/index.js services/web/package.json services/web/package-lock.json "${STAGE}/web/"
    fi
    cp -r services/api/migrations "${STAGE}/"
    cp models.json tests.json bench-catalog.json docker-compose.yml "${STAGE}/"
    cp -r deploy schemas "${STAGE}/"

    echo "==> Verifying GLIBC linkage on Ubuntu 24.04"
    ldd "${STAGE}/bin/latent0" "${STAGE}/bin/latent0-coordinator" "${STAGE}/bin/latent0-api"
    tar -C /tmp -czf "/out/${DIST_NAME}.tar.gz" "${DIST_NAME}"
    ls -lh "/out/${DIST_NAME}.tar.gz"
  '

echo "Built: ${TAR_PATH}"
