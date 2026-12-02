#!/usr/bin/env bash
# Runs on the ephemeral registrar VM to quantize, verify, and upload a Hugging Face
# model's shards & signed manifest to the GCS registry bucket.
#
# Usage:
#   printf '%s\n%s\n' "$COORDINATOR_SIGNING_KEY_HEX" "$HF_TOKEN" | \
#     bash /tmp/register-on-vm.sh <hf_model> <kernel_mode> <max_shard_bytes> <bucket_uri> <cdn_url>
set -euo pipefail
export PATH="/snap/bin:/usr/local/bin:$PATH"

HF_MODEL="${1:?hf_model required}"
KERNEL_MODE="${2:?kernel_mode required}"
MAX_SHARD_BYTES="${3:?max_shard_bytes required}"
BUCKET_URI="${4:?bucket_uri required}"
CDN_URL="${5:?cdn_url required}"

IFS= read -r KEY_HEX
IFS= read -r HF_TOK || true

WORK="/tmp/l0-reg"
REG="${WORK}/registry"
KEY_FILE="${WORK}/coordinator-ed25519.key"
mkdir -p "${REG}/manifests" "${REG}/cdn/shards"
chmod 700 "${WORK}"

cleanup() {
  shred -u "${KEY_FILE}" 2>/dev/null || rm -f "${KEY_FILE}"
}
trap cleanup EXIT

python3 -c 'import sys; open(sys.argv[1], "wb").write(bytes.fromhex(sys.argv[2]))' "${KEY_FILE}" "${KEY_HEX}"
chmod 600 "${KEY_FILE}"
unset KEY_HEX

chmod +x /tmp/latent0

# Pull existing registry metadata so aliases.json merges rather than overwriting existing models
echo "==> Pulling existing registry metadata from ${BUCKET_URI}"
gcloud storage cp "${BUCKET_URI}/aliases.json" "${REG}/aliases.json" 2>/dev/null || true
gcloud storage cp "${BUCKET_URI}/coordinator.pub" "${REG}/coordinator.pub.remote" 2>/dev/null || true

# Run registration
echo "==> Registering ${HF_MODEL} (mode=${KERNEL_MODE}, max_shard_bytes=${MAX_SHARD_BYTES})"
REG_ARGS=(engine registry register --model "${HF_MODEL}" --max-shard-bytes "${MAX_SHARD_BYTES}")
VER_ARGS=(engine registry verify --model "${HF_MODEL}")
if [[ "${KERNEL_MODE}" == "unfused" ]]; then
  REG_ARGS+=(--unfused)
  VER_ARGS+=(--unfused)
elif [[ "${KERNEL_MODE}" == "unfused-q4" ]]; then
  REG_ARGS+=(--unfused --q4)
  VER_ARGS+=(--unfused --q4)
  export LATENT0_SS_UNFUSED=1
  export LATENT0_SS_Q4=1
fi

export LATENT0_REGISTRY_DIR="${REG}"
export LATENT0_COORDINATOR_KEY="${KEY_FILE}"
export LATENT0_CDN_URL="${CDN_URL}"
if [[ -n "${HF_TOK:-}" ]]; then
  export HF_TOKEN="${HF_TOK}"
fi

/tmp/latent0 "${REG_ARGS[@]}" | tee "${WORK}/register.log"

# Guard against accidental signing key mismatch vs bucket's existing coordinator.pub
if [[ -f "${REG}/coordinator.pub.remote" ]]; then
  if ! cmp -s "${REG}/coordinator.pub" "${REG}/coordinator.pub.remote"; then
    echo "ERROR: COORDINATOR_SIGNING_KEY_HEX public key does NOT match existing ${BUCKET_URI}/coordinator.pub!" >&2
    echo "Refusing to overwrite registry with a different signing key." >&2
    exit 1
  fi
fi

# Verify signature, plan, and every shard hash locally before uploading
echo "==> Verifying registered shards & manifest"
/tmp/latent0 "${VER_ARGS[@]}"

# Extract report JSON (last line of register.log) and signed manifest
REPORT_JSON="$(tail -n 1 "${WORK}/register.log")"
printf '%s\n' "${REPORT_JSON}" > "${WORK}/report.json"
DIGEST="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_digest"])' "${WORK}/report.json")"
DIGEST_HEX="${DIGEST#sha256:}"
cp "${REG}/manifests/${DIGEST_HEX}.json" "${WORK}/manifest.json"

# Upload shards FIRST (overwriting existing objects on re-registration), then manifest, then pubkey, then aliases.json LAST
echo "==> Uploading shards to ${BUCKET_URI}/shards/ (overwriting existing shards if present)"
find "${REG}/cdn/shards" -maxdepth 1 -type f | \
  gcloud storage cp -I \
    --cache-control="public, max-age=31536000, immutable" \
    "${BUCKET_URI}/shards/"

echo "==> Uploading signed manifest ${DIGEST_HEX}.json"
gcloud storage cp \
  --cache-control="public, max-age=31536000, immutable" \
  "${REG}/manifests/${DIGEST_HEX}.json" "${BUCKET_URI}/manifests/${DIGEST_HEX}.json"

if [[ -f "${REG}/clients/${DIGEST_HEX}.json" ]]; then
  echo "==> Uploading signed thin-client bundle blobs and metadata for ${DIGEST_HEX}"
  find "${REG}/cdn/clients" -maxdepth 1 -type f | \
    gcloud storage cp -I \
      --cache-control="public, max-age=31536000, immutable" \
      "${BUCKET_URI}/clients/"
  gcloud storage cp \
    --cache-control="public, max-age=31536000, immutable" \
    "${REG}/clients/${DIGEST_HEX}.json" "${BUCKET_URI}/clients/${DIGEST_HEX}.json"
fi

if [[ -f "${REG}/verifier-meta/${DIGEST_HEX}.json" ]]; then
  echo "==> Uploading signed public verifier-meta artifact for ${DIGEST_HEX}"
  find "${REG}/cdn/verifier-meta" -maxdepth 1 -type f | \
    gcloud storage cp -I \
      --cache-control="public, max-age=31536000, immutable" \
      "${BUCKET_URI}/verifier-meta/"
  gcloud storage cp \
    --cache-control="public, max-age=31536000, immutable" \
    "${REG}/verifier-meta/${DIGEST_HEX}.json" "${BUCKET_URI}/verifier-meta/${DIGEST_HEX}.json"
fi

echo "==> Uploading coordinator.pub and aliases.json"
gcloud storage cp \
  --cache-control="public, max-age=300" \
  "${REG}/coordinator.pub" "${BUCKET_URI}/coordinator.pub"
gcloud storage cp \
  --cache-control="public, max-age=60" \
  "${REG}/aliases.json" "${BUCKET_URI}/aliases.json"

echo "Registration and GCS sync complete: ${DIGEST}"
