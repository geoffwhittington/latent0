#!/usr/bin/env bash
# Trusted requester: output.latent0 -> recovered next-token prediction.
set -euo pipefail
exec "$(dirname "$0")/latent0" decrypt "$@"
