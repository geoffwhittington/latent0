#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
api_url="${LATENT0_API_URL:-http://127.0.0.1:8788}"
profile_root="${XDG_CONFIG_HOME:-$HOME/.config}"
profile="$profile_root/latent0/account.json"
database_url="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
redis_url="${REDIS_URL:-redis://127.0.0.1:6379/}"
command -v jq >/dev/null || { echo 'jq is required' >&2; exit 2; }
if ! command -v psql >/dev/null || ! command -v redis-cli >/dev/null; then
  command -v docker >/dev/null || { echo 'psql and redis-cli, or Docker, are required' >&2; exit 2; }
  pg_query() { docker exec latent0-postgres-1 psql -U latent0 -d latent0 -v ON_ERROR_STOP=1 -Atc "$1"; }
  redis_query() { docker exec latent0-redis-1 redis-cli --raw XREVRANGE events:tasks:available + - COUNT 1000; }
else
  pg_query() { psql "$database_url" -v ON_ERROR_STOP=1 -Atc "$1"; }
  redis_query() { redis-cli -u "$redis_url" --raw XREVRANGE events:tasks:available + - COUNT 1000; }
fi
[[ -r "$profile" ]] || { echo "missing CLI account profile: $profile" >&2; exit 2; }
[[ -n "${LATENT0_COORDINATOR_TOKEN:-}" ]] || { echo 'LATENT0_COORDINATOR_TOKEN is required' >&2; exit 2; }

api_token="$(jq -er '.api_tokens[0]' "$profile")"
sentinel="latent0-private-e2e-$(od -An -N12 -tx1 /dev/urandom | tr -d ' \n')"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

printf '%s' "$sentinel" | XDG_CONFIG_HOME="$profile_root" "$repo_root/latent0" api submit --max-tokens 1 > "$work_dir/cli-result.json"
task_id="$(jq -er '.task_id' "$work_dir/cli-result.json")"
jq -e '.status == "completed" and .verified == true and (.generated | length > 0)' "$work_dir/cli-result.json" >/dev/null

curl --silent --show-error --fail \
  --header "Authorization: Bearer $api_token" \
  "$api_url/v1/tasks/$task_id" > "$work_dir/task.json"
jq -e '.status == "completed" and .payload.algorithm == "ChaCha20Poly1305" and .result.algorithm == "ChaCha20Poly1305"' \
  "$work_dir/task.json" >/dev/null

pg_query "SELECT payload::text || coalesce(result::text,'') FROM tasks WHERE id='$task_id'" > "$work_dir/database-row.txt"
redis_query > "$work_dir/redis-events.txt"
if grep -Fq "$sentinel" "$work_dir/task.json" "$work_dir/database-row.txt" "$work_dir/redis-events.txt"; then
  echo 'private prompt appeared in API-visible task, database, or Redis data' >&2
  exit 1
fi

jq '{task_id,status,generated,verified,usage,timings_ms,inference_metrics}' "$work_dir/cli-result.json"
echo 'Verified: plaintext sentinel absent from API task response, Postgres task data, and Redis task events.'
