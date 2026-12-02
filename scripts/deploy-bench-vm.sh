#!/usr/bin/env bash
# Package local release binaries + web bundle and deploy to an ephemeral or existing GCP Bench VM.
# Usage: scripts/deploy-bench-vm.sh [vm-name] [--zone us-central1-a] [--ephemeral] [--max-runtime-min 60] [--reset-db]
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

project="${GCP_PROJECT_ID:-latent0}"
vm="${1:-l0b-$(date +%m%d%H%M)}"
[[ "${1:-}" != "" && "${1:-}" != --* ]] && shift || true
zone="${GCP_ZONE:-europe-west1-b}"
reset_db=0
ephemeral=0
max_runtime_min=60
while [[ $# -gt 0 ]]; do
  case "$1" in
    --zone) zone="$2"; shift 2 ;;
    --reset-db) reset_db=1; shift ;;
    --ephemeral) ephemeral=1; shift ;;
    --max-runtime-min) max_runtime_min="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ "$ephemeral" == "1" ]]; then
  "$repo/scripts/fleet.sh" bench-up "$vm" --zone "$zone" --max-runtime-min "$max_runtime_min"
fi

./setup.sh
(cd services/web && npm ci && npm run build)

sha="$(git rev-parse --short=12 HEAD)"
dist="latent0-bench-${sha}"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT

mkdir -p "$stage/$dist/bin" "$stage/$dist/web"
cp target/release/latent0 target/release/latent0-ckks services/coordinator/target/release/latent0-coordinator \
   services/api/target/release/latent0-api "$stage/$dist/bin/"
cp -r services/web/build services/web/index.js services/web/package.json "$stage/$dist/web/"
cp -r services/api/migrations "$stage/$dist/"
cp models.json tests.json bench-catalog.json docker-compose.yml "$stage/$dist/"
cp -r schemas "$stage/$dist/"
tar -C "$stage" -czf "$stage/${dist}.tar.gz" "$dist"

gcloud compute scp --tunnel-through-iap "$stage/${dist}.tar.gz" "${vm}:/tmp/" --project="$project" --zone="$zone"
gcloud compute ssh "$vm" --tunnel-through-iap --project="$project" --zone="$zone" --command="bash -s" <<EOF
set -euo pipefail
sudo mkdir -p /opt/latent0/releases
sudo tar -xzf /tmp/${dist}.tar.gz -C /opt/latent0/releases/
sudo ln -sfn /opt/latent0/releases/${dist} /opt/latent0/current
rm -f /tmp/${dist}.tar.gz
# Keep only the current release directory on disk
sudo find /opt/latent0/releases -mindepth 1 -maxdepth 1 ! -name "${dist}" -exec rm -rf {} +
if [[ "$reset_db" == "1" ]]; then
  (cd /opt/latent0/current && docker compose down -v && docker compose up -d postgres redis)
else
  (cd /opt/latent0/current && docker compose up -d postgres redis)
fi
sudo systemctl restart latent0-coordinator latent0-api latent0-web
for _ in \$(seq 30); do
  curl -fsS http://127.0.0.1:8787/health >/dev/null && curl -fsS http://127.0.0.1:8788/health >/dev/null && break
  sleep 1
done
echo "Bench VM $vm deployed at ${dist}."
EOF
