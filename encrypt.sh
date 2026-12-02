#!/usr/bin/env bash
# Trusted requester: text -> input.latent0 (default).
#   ./encrypt.sh "text"                  keyed latent transform (experiment 1)
#   ./encrypt.sh --backend ckks "text"   CKKS homomorphic encryption (experiment 2)
set -euo pipefail
DIR="$(dirname "$0")"
if [[ "${1:-}" == "--backend" ]]; then
  BACKEND="${2:?missing backend}"; shift 2
else
  BACKEND="${LATENT0_BACKEND:-latent}"
fi
case "$BACKEND" in
  latent) exec "$DIR/latent0" encrypt "$@" ;;
  ckks)   exec "$DIR/latent0-ckks" encrypt "$@" ;;
  *) echo "unknown backend: $BACKEND (latent|ckks)" >&2; exit 2 ;;
esac
