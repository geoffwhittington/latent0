#!/usr/bin/env bash
# Idempotent bootstrap + atomic release deploy for the Latent0 stable VM (Ubuntu 24.04).
# Safe to run on a brand-new VM (installs deps, creates user/dirs/secrets, starts DB/Redis,
# sets up systemd + Caddy) AND on subsequent updates (preserves secrets & DB, dumps DB
# before migrations, swaps /opt/latent0/current atomically, restarts services, checks health).
#
# Expected environment variables:
#   TARBALL_PATH   path to uploaded latent0-<sha>.tar.gz (e.g. /tmp/latent0-abcdef123456.tar.gz)
#   DIST_NAME      top-level directory name inside the tarball (e.g. latent0-abcdef123456)
# Optional environment variables (secrets are never overwritten; host/bucket URLs stay in sync):
#   LATENT0_WEB_HOST              (default: latent0.com)
#   LATENT0_API_HOST              (default: api.latent0.com)
#   LATENT0_COORD_HOST            (default: coord.latent0.com)
#   LATENT0_CDN_HOST              (default: registry.latent0.com)
#   LATENT0_REGISTRY_BUCKET       (default: gs://latent0-registry)
#   LATENT0_API_PREWARM           (default: 0 on small VMs; set 1 for hosted /v1/chat/completions)
#   LATENT0_SIGNUP_GRANT_CREDITS  (default: 10000)
#   LATENT0_ADMIN_USER_IDS        (default: empty)
#   LATENT0_TURNSTILE_SITE_KEY    (optional; when non-empty, synced into /etc/latent0/api.env)
#   LATENT0_TURNSTILE_SECRET_KEY  (optional; or passed via mode-0600 TURNSTILE_ENV_FILE)
#   LATENT0_TURNSTILE_ALLOWED_HOSTNAMES (optional; defaults to "${WEB_HOST},www.${WEB_HOST}" when keys set)
#   TURNSTILE_ENV_FILE            (optional path to mode-0600 env file with LATENT0_TURNSTILE_* keys)
set -euo pipefail

: "${TARBALL_PATH:?TARBALL_PATH is required}"
: "${DIST_NAME:?DIST_NAME is required}"

if [[ -n "${TURNSTILE_ENV_FILE:-}" && -f "${TURNSTILE_ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${TURNSTILE_ENV_FILE}"
  set +a
fi

WEB_HOST="${LATENT0_WEB_HOST:-latent0.com}"
API_HOST="${LATENT0_API_HOST:-api.latent0.com}"
COORD_HOST="${LATENT0_COORD_HOST:-coord.latent0.com}"
CDN_HOST="${LATENT0_CDN_HOST:-registry.latent0.com}"
REGISTRY_BUCKET="${LATENT0_REGISTRY_BUCKET:-gs://latent0-registry}"
REGISTRY_BUCKET_NAME="${REGISTRY_BUCKET#gs://}"
REGISTRY_BUCKET_NAME="${REGISTRY_BUCKET_NAME%/}"
API_PREWARM="${LATENT0_API_PREWARM:-0}"
SIGNUP_GRANT="${LATENT0_SIGNUP_GRANT_CREDITS:-10000}"
ADMIN_USER_IDS="${LATENT0_ADMIN_USER_IDS:-}"
TURNSTILE_SITE_KEY="${LATENT0_TURNSTILE_SITE_KEY:-}"
TURNSTILE_SECRET_KEY="${LATENT0_TURNSTILE_SECRET_KEY:-}"
TURNSTILE_ALLOWED_HOSTNAMES="${LATENT0_TURNSTILE_ALLOWED_HOSTNAMES:-}"

export DEBIAN_FRONTEND=noninteractive

upsert_env_var() {
  local file="$1" key="$2" value="$3"
  local tmp
  tmp="$(mktemp "${file}.XXXXXX")"
  chmod --reference="$file" "$tmp" 2>/dev/null || chmod 0640 "$tmp"
  chown --reference="$file" "$tmp" 2>/dev/null || true
  if [[ -f "$file" ]]; then
    grep -v "^${key}=" "$file" > "$tmp" || true
  fi
  printf '%s=%s\n' "$key" "$value" >> "$tmp"
  mv "$tmp" "$file"
}

echo "==> [1/8] Ensuring base packages, Docker, Node.js 22, and Caddy are installed"
apt_updated=0
apt_update_once() {
  if [[ "$apt_updated" == "0" ]]; then
    apt-get -o DPkg::Lock::Timeout=120 update -qq
    apt_updated=1
  fi
}

need_base=()
for pkg in curl ca-certificates gnupg jq openssl docker.io docker-compose-v2 python3; do
  dpkg -s "$pkg" >/dev/null 2>&1 || need_base+=("$pkg")
done
if (( ${#need_base[@]} > 0 )); then
  apt_update_once
  apt-get -o DPkg::Lock::Timeout=120 install -y -qq "${need_base[@]}"
fi
systemctl enable --now docker

if ! command -v node >/dev/null 2>&1 || [[ "$(node -v | sed 's/^v\([0-9]*\).*/\1/')" -lt 22 ]]; then
  echo "Installing Node.js 22..."
  install -d -m 0755 /etc/apt/keyrings
  curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
    | gpg --dearmor --yes -o /etc/apt/keyrings/nodesource.gpg
  echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" \
    > /etc/apt/sources.list.d/nodesource.list
  apt-get -o DPkg::Lock::Timeout=120 update -qq
  apt-get -o DPkg::Lock::Timeout=120 install -y -qq nodejs
fi

if ! command -v caddy >/dev/null 2>&1; then
  echo "Installing Caddy..."
  install -d -m 0755 /etc/apt/keyrings
  curl -fsSL https://dl.cloudsmith.io/public/caddy/stable/gpg.key \
    | gpg --dearmor --yes -o /etc/apt/keyrings/caddy-stable-archive-keyring.gpg
  curl -fsSL https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt \
    | sed 's#signed-by=[^]]*#signed-by=/etc/apt/keyrings/caddy-stable-archive-keyring.gpg#' \
    > /etc/apt/sources.list.d/caddy-stable.list
  apt-get -o DPkg::Lock::Timeout=120 update -qq
  apt-get -o DPkg::Lock::Timeout=120 install -y -qq caddy
fi

echo "==> [2/8] Ensuring latent0 user and persistent directories"
if ! id -u latent0 >/dev/null 2>&1; then
  useradd --system --home /opt/latent0 --shell /usr/sbin/nologin latent0
fi

install -d -m 0755 -o latent0 -g latent0 /opt/latent0 /opt/latent0/releases /opt/latent0/backups
install -d -m 0750 -o root -g latent0 /etc/latent0
install -d -m 0755 -o latent0 -g latent0 /var/lib/latent0 /var/lib/latent0/registry /var/lib/latent0/registry/cdn
install -d -m 0750 -o latent0 -g latent0 /var/lib/latent0/coordinator

echo "==> [3/8] Ensuring secrets and /etc/latent0/*.env (preserving existing secrets)"
if [[ ! -f /etc/latent0/postgres.env ]]; then
  (
    umask 077
    printf 'POSTGRES_PASSWORD=%s\n' "$(openssl rand -hex 24)" > /etc/latent0/postgres.env
  )
  chown root:root /etc/latent0/postgres.env
  chmod 0600 /etc/latent0/postgres.env
fi

if [[ ! -f /etc/latent0/coordinator.env ]]; then
  (
    umask 077
    {
      printf 'LATENT0_COORDINATOR_TOKEN=%s\n' "$(openssl rand -hex 32)"
      printf 'LATENT0_RELAY_TICKET_KEY=%s\n' "$(openssl rand -hex 32)"
    } > /etc/latent0/coordinator.env
  )
  chown root:latent0 /etc/latent0/coordinator.env
  chmod 0640 /etc/latent0/coordinator.env
fi

if [[ ! -f /etc/latent0/api.env ]]; then
  (
    set -a
    # shellcheck disable=SC1091
    source /etc/latent0/postgres.env
    # shellcheck disable=SC1091
    source /etc/latent0/coordinator.env
    set +a
    umask 077
    cat > /etc/latent0/api.env <<ENVEOF
DATABASE_URL=postgres://latent0:${POSTGRES_PASSWORD}@127.0.0.1:5432/latent0
REDIS_URL=redis://127.0.0.1:6379/
LATENT0_COORDINATOR_URL=https://${COORD_HOST}
LATENT0_COORDINATOR_TOKEN=${LATENT0_COORDINATOR_TOKEN}
LATENT0_RELAY_TICKET_KEY=${LATENT0_RELAY_TICKET_KEY}
LATENT0_WEB_URL=https://${WEB_HOST}
LATENT0_REGISTRY_DIR=/var/lib/latent0/registry
LATENT0_REGISTRY_BUCKET=gs://${REGISTRY_BUCKET_NAME}
LATENT0_CDN_URL=https://${CDN_HOST}
LATENT0_API_PREWARM=${API_PREWARM}
LATENT0_SIGNUP_GRANT_CREDITS=${SIGNUP_GRANT}
LATENT0_ADMIN_USER_IDS=${ADMIN_USER_IDS}
ENVEOF
  )
  chown root:latent0 /etc/latent0/api.env
  chmod 0640 /etc/latent0/api.env
else
  # Keep non-secret public URLs & bucket pointer in sync without rotating secrets
  upsert_env_var /etc/latent0/api.env LATENT0_COORDINATOR_URL "https://${COORD_HOST}"
  upsert_env_var /etc/latent0/api.env LATENT0_WEB_URL "https://${WEB_HOST}"
  upsert_env_var /etc/latent0/api.env LATENT0_CDN_URL "https://${CDN_HOST}"
  upsert_env_var /etc/latent0/api.env LATENT0_REGISTRY_BUCKET "gs://${REGISTRY_BUCKET_NAME}"
fi
# Sync Cloudflare Turnstile keys when supplied (never wipe existing VM keys when blank)
if [[ -n "$TURNSTILE_SITE_KEY" ]]; then
  upsert_env_var /etc/latent0/api.env LATENT0_TURNSTILE_SITE_KEY "$TURNSTILE_SITE_KEY"
fi
if [[ -n "$TURNSTILE_SECRET_KEY" ]]; then
  upsert_env_var /etc/latent0/api.env LATENT0_TURNSTILE_SECRET_KEY "$TURNSTILE_SECRET_KEY"
fi
if [[ -n "$TURNSTILE_ALLOWED_HOSTNAMES" ]]; then
  upsert_env_var /etc/latent0/api.env LATENT0_TURNSTILE_ALLOWED_HOSTNAMES "$TURNSTILE_ALLOWED_HOSTNAMES"
elif [[ -n "$TURNSTILE_SITE_KEY" && -n "$TURNSTILE_SECRET_KEY" ]] && ! grep -q '^LATENT0_TURNSTILE_ALLOWED_HOSTNAMES=' /etc/latent0/api.env 2>/dev/null; then
  upsert_env_var /etc/latent0/api.env LATENT0_TURNSTILE_ALLOWED_HOSTNAMES "${WEB_HOST},www.${WEB_HOST}"
fi

# Preserve CDN token if already generated; always keep hostnames & bucket name in sync
existing_cdn_token=""
if [[ -f /etc/latent0/caddy.env ]]; then
  existing_cdn_token="$(sed -n 's/^LATENT0_CDN_TOKEN=//p' /etc/latent0/caddy.env | head -n1 || true)"
fi
if [[ -z "$existing_cdn_token" ]]; then
  existing_cdn_token="$(openssl rand -hex 32)"
fi
(
  umask 077
  cat > /etc/latent0/caddy.env <<CADDYENV
LATENT0_WEB_HOST=${WEB_HOST}
LATENT0_API_HOST=${API_HOST}
LATENT0_COORD_HOST=${COORD_HOST}
LATENT0_CDN_HOST=${CDN_HOST}
LATENT0_REGISTRY_BUCKET_NAME=${REGISTRY_BUCKET_NAME}
LATENT0_CDN_TOKEN=${existing_cdn_token}
CADDYENV
)
if getent group caddy >/dev/null 2>&1; then
  chown root:caddy /etc/latent0/caddy.env
  chmod 0640 /etc/latent0/caddy.env
else
  chown root:root /etc/latent0/caddy.env
  chmod 0600 /etc/latent0/caddy.env
fi

echo "==> [4/8] Extracting release ${DIST_NAME}"
RELEASE_DIR="/opt/latent0/releases/${DIST_NAME}"
rm -rf "$RELEASE_DIR"
tar -xzf "$TARBALL_PATH" -C /opt/latent0/releases/
rm -f "$TARBALL_PATH"

if [[ -f "$RELEASE_DIR/web/package-lock.json" ]]; then
  (cd "$RELEASE_DIR/web" && npm ci --omit=dev --no-audit --no-fund)
else
  (cd "$RELEASE_DIR/web" && npm install --omit=dev --no-audit --no-fund)
fi
chown -R latent0:latent0 "$RELEASE_DIR"

echo "==> [5/8] Ensuring PostgreSQL & Redis containers are running"
cp "$RELEASE_DIR/docker-compose.yml" /opt/latent0/docker-compose.yml
docker compose -p latent0 --env-file /etc/latent0/postgres.env -f /opt/latent0/docker-compose.yml up -d postgres redis

for _ in $(seq 60); do
  if docker compose -p latent0 --env-file /etc/latent0/postgres.env -f /opt/latent0/docker-compose.yml \
       exec -T postgres pg_isready -U latent0 -d latent0 >/dev/null 2>&1 \
     && docker compose -p latent0 --env-file /etc/latent0/postgres.env -f /opt/latent0/docker-compose.yml \
       exec -T redis redis-cli ping >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "==> [6/8] Pre-migration database backup (if schema already exists)"
has_migrations="$(docker compose -p latent0 --env-file /etc/latent0/postgres.env -f /opt/latent0/docker-compose.yml \
  exec -T postgres psql -U latent0 -d latent0 -Atc "SELECT to_regclass('public._sqlx_migrations') IS NOT NULL" 2>/dev/null || echo f)"
if [[ "$has_migrations" == "t" ]]; then
  backup="/opt/latent0/backups/pre-${DIST_NAME}-$(date +%s).sql"
  (
    umask 077
    docker compose -p latent0 --env-file /etc/latent0/postgres.env -f /opt/latent0/docker-compose.yml \
      exec -T postgres pg_dump -U latent0 -d latent0 > "$backup"
  )
  echo "Wrote backup: $backup"
  ls -1t /opt/latent0/backups/pre-*.sql 2>/dev/null | tail -n +11 | xargs -r rm -f
else
  echo "Fresh database (no migrations applied yet); skipping pre-migration dump."
fi

echo "==> [7/8] Activating release, registry metadata sync, systemd units, and Caddy"
ln -sfn "$RELEASE_DIR" /opt/latent0/current

# Keep latest 3 releases on disk (never fail when <3 releases exist)
mapfile -t old_releases < <(ls -1dt /opt/latent0/releases/latent0-* 2>/dev/null | grep -vxF "$RELEASE_DIR" | tail -n +3 || true)
if (( ${#old_releases[@]} > 0 )); then
  rm -rf "${old_releases[@]}"
fi

cp "$RELEASE_DIR/deploy/systemd/latent0-coordinator.service" /etc/systemd/system/
cp "$RELEASE_DIR/deploy/systemd/latent0-api.service" /etc/systemd/system/
cp "$RELEASE_DIR/deploy/systemd/latent0-web.service" /etc/systemd/system/
cp "$RELEASE_DIR/deploy/systemd/latent0-registry-sync.service" /etc/systemd/system/
cp "$RELEASE_DIR/deploy/systemd/latent0-registry-sync.timer" /etc/systemd/system/
cp "$RELEASE_DIR/deploy/Caddyfile" /etc/caddy/Caddyfile

install -d -m 0755 /etc/systemd/system/caddy.service.d
cat > /etc/systemd/system/caddy.service.d/env.conf <<'DROPIN'
[Service]
EnvironmentFile=/etc/latent0/caddy.env
DROPIN

systemctl daemon-reload
systemctl enable latent0-coordinator latent0-api latent0-web caddy
systemctl enable --now latent0-registry-sync.timer
# Pull latest registry metadata (aliases.json, manifests/*.json, coordinator.pub) before restarting API
systemctl start latent0-registry-sync.service || true
systemctl restart latent0-coordinator latent0-api latent0-web
systemctl reload-or-restart caddy

echo "==> [8/8] Verifying service health"
ok=0
for _ in $(seq 45); do
  if curl -fsS http://127.0.0.1:8787/health >/dev/null \
     && curl -fsS http://127.0.0.1:8788/health >/dev/null \
     && curl -fsS http://127.0.0.1:8080/ >/dev/null; then
    ok=1
    break
  fi
  sleep 1
done

if [[ "$ok" != "1" ]]; then
  echo "Health check failed! Recent journal logs:" >&2
  journalctl -u latent0-coordinator -u latent0-api -u latent0-web -n 40 --no-pager >&2 || true
  exit 1
fi

curl -fsS http://127.0.0.1:8788/v1/network/summary >/dev/null
curl -fsS http://127.0.0.1:8080/api/health >/dev/null
echo "Deploy verified: ${DIST_NAME} active (Caddy serving ${WEB_HOST}, ${API_HOST}, ${COORD_HOST}, ${CDN_HOST} -> gs://${REGISTRY_BUCKET_NAME})."
