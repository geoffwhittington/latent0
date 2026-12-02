#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
api_url="${LATENT0_API_URL:-http://127.0.0.1:8788}"
profile_root="${XDG_CONFIG_HOME:-$HOME/.config}"
profile="$profile_root/latent0/account.json"
samples="${LATENT0_BENCHMARK_SAMPLES:-$repo_root/tests/sdk-contract/benchmark-samples.json}"
output="${LATENT0_BENCHMARK_OUTPUT:-$repo_root/results/api-scheduler-benchmark-latest.json}"
task_ids_file="$(mktemp "${TMPDIR:-/tmp}/latent0-benchmark-task-ids.XXXXXX")"
started_at="$(date -u +'%Y-%m-%dT%H:%M:%S.%NZ')"
user_id=""
api_token=""

cleanup() {
  local status=$?
  trap - EXIT
  local db_ids file_ids workers worker_id key_count
  local -a ids=() keys=(events:tasks:available)
  if [[ "$user_id" =~ ^[0-9a-fA-F-]{36}$ ]]; then
    db_ids="$(docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "SELECT id::text FROM tasks WHERE user_id='$user_id' AND kind='chat.completion' AND created_at >= '$started_at'::timestamptz" 2>/dev/null || true)"
    workers="$(docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "SELECT id FROM workers WHERE user_id='$user_id' ORDER BY id" 2>/dev/null || true)"
    while IFS= read -r worker_id; do
      [[ -n "$worker_id" ]] && keys+=("events:worker:$worker_id:events")
    done <<< "$workers"
  else
    db_ids=""
  fi
  file_ids="$(cat "$task_ids_file" 2>/dev/null || true)"
  mapfile -t ids < <(printf '%s\n%s\n' "$db_ids" "$file_ids" | sed '/^$/d' | sort -u)
  for id in "${ids[@]}"; do
    [[ "$id" =~ ^[0-9a-fA-F-]{36}$ ]] || continue
    docker compose exec -T postgres psql -U latent0 -d latent0 -v ON_ERROR_STOP=1 -c "BEGIN; UPDATE worker_model_cache SET last_task_id=NULL WHERE last_task_id='$id'; DELETE FROM outbox_events WHERE event->>'task_id'='$id'; DELETE FROM tasks WHERE id='$id'; COMMIT;" >/dev/null 2>&1 || true
  done
  key_count="${#keys[@]}"
  if (( ${#ids[@]} > 0 )); then
    local lua="local wanted={}; for i=#KEYS+1,#ARGV do wanted[string.lower(string.gsub(ARGV[i],'-',''))]=true end; local n=0; for _,k in ipairs(KEYS) do local xs=redis.call('XRANGE',k,'-','+'); for _,x in ipairs(xs) do local f=x[2]; for i=1,#f,2 do if f[i]=='event' or f[i]=='data' then local ok,v=pcall(cjson.decode,f[i+1]); if ok and wanted[string.lower(string.gsub(v.task_id or '','-',''))] then n=n+redis.call('XDEL',k,x[1]); break end end end end end; return n"
    docker compose exec -T redis redis-cli EVAL "$lua" "$key_count" "${keys[@]}" "${ids[@]}" >/dev/null 2>&1 || true
  fi
  rm -f "$task_ids_file"
  echo "Benchmark cleanup removed ${#ids[@]} task records and matching Redis events."
  return "$status"
}
trap cleanup EXIT

command -v docker >/dev/null || { echo 'docker is required for task cleanup' >&2; exit 2; }
command -v jq >/dev/null || { echo 'jq is required' >&2; exit 2; }
[[ -r "$profile" ]] || { echo "missing account profile: $profile" >&2; exit 2; }
api_token="$(jq -er '.api_tokens[0]' "$profile")"
user_id="$(jq -er '.user_id' "$profile")"
[[ "$user_id" =~ ^[0-9a-fA-F-]{36}$ ]] || { echo 'invalid profile user id' >&2; exit 2; }

workers="$(docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "SELECT count(*) FROM workers WHERE user_id='$user_id' AND state IN ('online','available') AND last_seen_at > now() - interval '20 seconds' AND active_task_id IS NULL")"
if (( workers < 2 )); then
  echo "need at least two available linked workers; found $workers" >&2
  exit 2
fi

LATENT0_API_URL="$api_url" \
LATENT0_API_KEY="$api_token" \
LATENT0_BENCHMARK_WORKERS="$workers" \
LATENT0_BENCHMARK_SAMPLES="$samples" \
LATENT0_BENCHMARK_OUTPUT="$output" \
LATENT0_BENCHMARK_TASK_IDS_FILE="$task_ids_file" \
npm run benchmark --prefix "$repo_root/tests/sdk-contract"
