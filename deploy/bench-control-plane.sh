#!/usr/bin/env bash
# Bootstrap the ephemeral benchmark control-plane VM (l0b-<run_id>):
#   1. Installs docker.io, docker-compose-v2, jq, openssl, python3
#   2. Unpacks release tarball to /opt/latent0/current
#   3. Configures restricted `bench` SSH tunnel user (permitopen 127.0.0.1:8787 & 8788 only)
#   4. Syncs registry metadata (aliases.json, coordinator.pub, manifests/) from GCS bucket
#   5. Starts Postgres + Redis, latent0-coordinator (127.0.0.1:8787), latent0-api (127.0.0.1:8788)
#   6. Signs up the benchmark requester account
#
# Expected env:
#   TARBALL_PATH             /tmp/latent0-<sha>.tar.gz
#   DIST_NAME                latent0-<sha>
#   TUNNEL_PUBKEY_PATH       /tmp/bench_tunnel_key.pub
#   LATENT0_REGISTRY_BUCKET  gs://registry.latent0.com
#   LATENT0_CDN_URL          https://registry.latent0.com
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
export PATH="/snap/bin:/usr/local/bin:$PATH"

: "${TARBALL_PATH:?TARBALL_PATH required}"
: "${DIST_NAME:?DIST_NAME required}"
: "${TUNNEL_PUBKEY_PATH:?TUNNEL_PUBKEY_PATH required}"
REGISTRY_BUCKET="${LATENT0_REGISTRY_BUCKET:-gs://registry.latent0.com}"
CDN_URL="${LATENT0_CDN_URL:-https://registry.latent0.com}"

echo "==> [bench-ctrl] Installing Docker and tools"
need=()
for pkg in curl ca-certificates jq openssl docker.io docker-compose-v2 python3; do
  dpkg -s "$pkg" >/dev/null 2>&1 || need+=("$pkg")
done
if (( ${#need[@]} > 0 )); then
  apt-get -o DPkg::Lock::Timeout=120 update -qq
  apt-get -o DPkg::Lock::Timeout=120 install -y -qq "${need[@]}"
fi
systemctl enable --now docker

echo "==> [bench-ctrl] Extracting release ${DIST_NAME}"
mkdir -p /opt/latent0/releases /opt/latent0/run-artifacts /opt/latent0/logs /opt/latent0/bench-client /var/lib/latent0/registry/cdn/shards
rm -rf "/opt/latent0/releases/${DIST_NAME}"
tar -xzf "$TARBALL_PATH" -C /opt/latent0/releases/
rm -f "$TARBALL_PATH"
ln -sfn "/opt/latent0/releases/${DIST_NAME}" /opt/latent0/current
for f in models.json tests.json; do
  if [[ -f "/tmp/${f}" ]]; then
    cp "/tmp/${f}" "/opt/latent0/current/${f}"
  fi
done
chmod 700 /opt/latent0/bench-client

echo "==> [bench-ctrl] Configuring restricted SSH tunnel user 'bench'"
if ! id -u bench >/dev/null 2>&1; then
  useradd -m -s /bin/bash bench
fi
install -d -m 0700 -o bench -g bench /home/bench/.ssh
PUBKEY="$(cat "$TUNNEL_PUBKEY_PATH")"
printf 'no-pty,no-agent-forwarding,no-X11-forwarding,permitopen="127.0.0.1:8787",permitopen="127.0.0.1:8788" %s\n' "$PUBKEY" \
  > /home/bench/.ssh/authorized_keys
chown bench:bench /home/bench/.ssh/authorized_keys
chmod 0600 /home/bench/.ssh/authorized_keys
rm -f "$TUNNEL_PUBKEY_PATH"

echo "==> [bench-ctrl] Syncing registry metadata from ${REGISTRY_BUCKET}"
LATENT0_REGISTRY_BUCKET="$REGISTRY_BUCKET" \
LATENT0_REGISTRY_DIR=/var/lib/latent0/registry \
python3 /opt/latent0/current/deploy/sync-registry-metadata.py

if [[ ! -f /var/lib/latent0/registry/coordinator.pub ]]; then
  echo "ERROR: coordinator.pub missing after registry sync from ${REGISTRY_BUCKET}" >&2
  exit 1
fi

echo "==> [bench-ctrl] Starting Postgres & Redis"
cp /opt/latent0/current/docker-compose.yml /opt/latent0/docker-compose.yml
docker compose -p latent0 -f /opt/latent0/docker-compose.yml up -d postgres redis
for _ in $(seq 60); do
  if docker compose -p latent0 -f /opt/latent0/docker-compose.yml exec -T postgres pg_isready -U latent0 -d latent0 >/dev/null 2>&1 \
     && docker compose -p latent0 -f /opt/latent0/docker-compose.yml exec -T redis redis-cli ping >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "==> [bench-ctrl] Starting coordinator (127.0.0.1:8787) and API (127.0.0.1:8788)"
MASTER_TOKEN="$(openssl rand -hex 32)"
TICKET_KEY="$(openssl rand -hex 32)"
printf '%s' "$MASTER_TOKEN" > /opt/latent0/coordinator-master.token
printf '%s' "$TICKET_KEY" > /opt/latent0/relay-ticket.key
chmod 600 /opt/latent0/coordinator-master.token /opt/latent0/relay-ticket.key

# Stop any previous benchmark services if re-run
pkill -f '/opt/latent0/current/bin/latent0-coordinator' 2>/dev/null || true
pkill -f '/opt/latent0/current/bin/latent0-api' 2>/dev/null || true
pkill -f '/opt/latent0/current/bin/latent0 engine serve-client' 2>/dev/null || true
sleep 1

nohup env \
  LATENT0_COORDINATOR_TOKEN="$MASTER_TOKEN" \
  LATENT0_RELAY_TICKET_KEY="$TICKET_KEY" \
  /opt/latent0/current/bin/latent0-coordinator \
    --bind 127.0.0.1:8787 \
    --state-file /opt/latent0/coordinator-workers.json \
  </dev/null >/opt/latent0/logs/coordinator.log 2>&1 &

VERIFIER_ADDR=""
VERIFIER_TOKEN=""
if [[ "${DECOUPLED_VERIFIER:-0}" == "1" ]]; then
  VERIFIER_TOKEN="$(openssl rand -hex 32)"
  printf '%s' "$VERIFIER_TOKEN" > /opt/latent0/verifier.token
  chmod 600 /opt/latent0/verifier.token
  echo "==> [bench-ctrl] Starting decoupled standalone verifier (127.0.0.1:9090, LRU max=${LATENT0_VERIFIER_MAX_MODELS:-2}, token auth, draft=${LATENT0_DRAFT_MODEL:-none})"
  nohup env \
    LATENT0_COORDINATOR_URL="http://127.0.0.1:8787" \
    LATENT0_COORDINATOR_TOKEN="$MASTER_TOKEN" \
    LATENT0_REGISTRY_DIR="/var/lib/latent0/registry" \
    LATENT0_CDN_URL="$CDN_URL" \
    LATENT0_FV_POOL="${LATENT0_FV_POOL:-4}" \
    LATENT0_VERIFIER_MAX_MODELS="${LATENT0_VERIFIER_MAX_MODELS:-2}" \
    LATENT0_VERIFIER_TOKEN="$VERIFIER_TOKEN" \
    ${LATENT0_DRAFT_MODEL:+LATENT0_DRAFT_MODEL="$LATENT0_DRAFT_MODEL"} \
    ${LATENT0_DRAFT_K:+LATENT0_DRAFT_K="$LATENT0_DRAFT_K"} \
    ${LATENT0_DIST_FV:+LATENT0_DIST_FV="$LATENT0_DIST_FV"} \
    ${LATENT0_DIST_FV_BATCH:+LATENT0_DIST_FV_BATCH="$LATENT0_DIST_FV_BATCH"} \
    ${LATENT0_SS_UNFUSED:+LATENT0_SS_UNFUSED="$LATENT0_SS_UNFUSED"} \
    ${LATENT0_SS_Q4:+LATENT0_SS_Q4="$LATENT0_SS_Q4"} \
    ${LATENT0_SPARSE_MOE:+LATENT0_SPARSE_MOE="$LATENT0_SPARSE_MOE"} \
    ${LATENT0_SPARSE_MOE_DENSE_PREFIX:+LATENT0_SPARSE_MOE_DENSE_PREFIX="$LATENT0_SPARSE_MOE_DENSE_PREFIX"} \
    /opt/latent0/current/bin/latent0 engine serve-client --listen 127.0.0.1:9090 \
    </dev/null >/opt/latent0/logs/verifier.log 2>&1 &
  for _ in $(seq 30); do
    if grep -q '^READY$' /opt/latent0/logs/verifier.log 2>/dev/null; then
      break
    fi
    sleep 1
  done
  grep -q '^READY$' /opt/latent0/logs/verifier.log
  VERIFIER_ADDR="127.0.0.1:9090"
fi

(
  cd /opt/latent0/current
  nohup env \
    DATABASE_URL="postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0" \
    REDIS_URL="redis://127.0.0.1:6379/" \
    LATENT0_COORDINATOR_URL="http://127.0.0.1:8787" \
    LATENT0_COORDINATOR_TOKEN="$MASTER_TOKEN" \
    LATENT0_RELAY_TICKET_KEY="$TICKET_KEY" \
    LATENT0_REGISTRY_DIR="/var/lib/latent0/registry" \
    LATENT0_CDN_URL="$CDN_URL" \
    LATENT0_ALLOWED_STATUSES="stable,beta,alpha" \
    LATENT0_API_PREWARM="0" \
    LATENT0_SIGNUP_GRANT_CREDITS="1000000" \
    ${VERIFIER_ADDR:+LATENT0_VERIFIER_ADDR="$VERIFIER_ADDR"} \
    ${VERIFIER_TOKEN:+LATENT0_VERIFIER_TOKEN="$VERIFIER_TOKEN"} \
    ${LATENT0_DRAFT_MODEL:+LATENT0_DRAFT_MODEL="$LATENT0_DRAFT_MODEL"} \
    ${LATENT0_DRAFT_K:+LATENT0_DRAFT_K="$LATENT0_DRAFT_K"} \
    ${LATENT0_DIST_FV:+LATENT0_DIST_FV="$LATENT0_DIST_FV"} \
    ${LATENT0_DIST_FV_BATCH:+LATENT0_DIST_FV_BATCH="$LATENT0_DIST_FV_BATCH"} \
    ${LATENT0_SS_UNFUSED:+LATENT0_SS_UNFUSED="$LATENT0_SS_UNFUSED"} \
    ${LATENT0_SS_Q4:+LATENT0_SS_Q4="$LATENT0_SS_Q4"} \
    ${LATENT0_SPARSE_MOE:+LATENT0_SPARSE_MOE="$LATENT0_SPARSE_MOE"} \
    ${LATENT0_SPARSE_MOE_DENSE_PREFIX:+LATENT0_SPARSE_MOE_DENSE_PREFIX="$LATENT0_SPARSE_MOE_DENSE_PREFIX"} \
    ${LATENT0_FV_POOL:+LATENT0_FV_POOL="$LATENT0_FV_POOL"} \
    ${LATENT0_FV_POOL_LOW:+LATENT0_FV_POOL_LOW="$LATENT0_FV_POOL_LOW"} \
    /opt/latent0/current/bin/latent0-api --bind 127.0.0.1:8788 \
    </dev/null >/opt/latent0/logs/api.log 2>&1 &
)

for _ in $(seq 60); do
  if curl -fsS http://127.0.0.1:8787/health >/dev/null 2>&1 \
     && curl -fsS http://127.0.0.1:8788/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

curl -fsS http://127.0.0.1:8787/health >/dev/null
curl -fsS http://127.0.0.1:8788/health >/dev/null

if [[ -f /tmp/bench_tls.crt && -f /tmp/bench_tls.key && -f /tmp/bench-tls-tunnel.py ]]; then
  echo "==> [bench-ctrl] Starting mTLS TCP_NODELAY tunnel server (18787->8787, 18788->8788)"
  install -m 0644 /tmp/bench_tls.crt /opt/latent0/bench_tls.crt
  install -m 0600 /tmp/bench_tls.key /opt/latent0/bench_tls.key
  install -m 0755 /tmp/bench-tls-tunnel.py /opt/latent0/bench-tls-tunnel.py
  rm -f /tmp/bench_tls.crt /tmp/bench_tls.key
  pkill -f '/opt/latent0/bench-tls-tunnel.py' 2>/dev/null || true
  nohup python3 /opt/latent0/bench-tls-tunnel.py server \
    --bind 0.0.0.0 \
    --cert /opt/latent0/bench_tls.crt \
    --key /opt/latent0/bench_tls.key \
    --map 18787:127.0.0.1:8787 \
    --map 18788:127.0.0.1:8788 \
    </dev/null >/opt/latent0/logs/tls-tunnel.log 2>&1 &
fi

echo "==> [bench-ctrl] Creating benchmark requester account"
XDG_CONFIG_HOME=/opt/latent0/bench-client \
  /opt/latent0/current/bin/latent0 signup --api-url http://127.0.0.1:8788 >/opt/latent0/logs/signup.log

echo "BENCH_CTRL_READY"
echo "COORD_PUB=$(tr -d '\n' < /var/lib/latent0/registry/coordinator.pub)"
