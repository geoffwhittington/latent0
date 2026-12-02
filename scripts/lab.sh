#!/usr/bin/env bash
# Run a research task file end to end on this host (local only):
#
#   scripts/lab.sh research/tasks/<name>.json          # results/lab/<name>/<UTC time>/report.{json,md}
#   LAB_KEEP=1 scripts/lab.sh ...                       # leave the stack up afterwards (Ctrl-C to stop)
#
# 1. registers any model of the task that is not registered yet (signed local registry),
# 2. brings up the stack with the task's "stack" settings (scripts/e2e-full-stack.sh: PostgreSQL,
#    Redis, coordinator, account API, N verified workers; optional simulated WAN via rtt_ms),
# 3. grants the lab account credits and starts one `latent0 serve` per model,
# 4. runs tests/lab/run.mjs: every case through the private client, every answer compared with
#    the plaintext reference (`latent0 reference`), expectations checked,
# 5. stops everything (also on failure or Ctrl-C).
# The task format is described in research/README.md.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
# keep ~30% of the machine free for the user (CPU quota, memory limit, low priority); see capped.sh
if [[ -z "${LAB_CAPPED:-}" && "${LAB_NO_CAP:-0}" != 1 ]] && command -v systemd-run >/dev/null; then
  export LAB_CAPPED=1
  exec scripts/capped.sh "$0" "$@"
fi
task="$(realpath "${1:?usage: scripts/lab.sh <task.json>}")"
name="$(jq -er .name "$task")"
[[ "$name" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "task name must be [A-Za-z0-9._-]+" >&2; exit 2; }
out="${LAB_OUT:-$repo/results/lab/$name/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$out"
cp "$task" "$out/task.json"
root="$repo/.latent0-workers/lab"
# task-specific environment (e.g. LATENT0_SS_UNFUSED=1 for an unfused kernel): names must be LATENT0_*
while IFS=$'\t' read -r k v; do
  [[ "$k" =~ ^LATENT0_[A-Z0-9_]+$ ]] || { echo "task env name $k refused (LATENT0_* only)" >&2; exit 2; }
  export "$k=$v"
done < <(jq -r '.env // {} | to_entries[] | [.key, (.value|tostring)] | @tsv' "$task")
mapfile -t models < <(jq -r '.models[]' "$task")
(( ${#models[@]} > 0 )) || { echo "the task lists no models" >&2; exit 2; }
stack() { jq -r ".stack.$1 // empty" "$task"; }
workers="$(stack workers)"; workers="${workers:-3}"
rtt="$(stack rtt_ms)"
logs="$out/logs"; mkdir -p "$logs"
echo "lab $name -> $out" >&2

# 1. models
kind=fused; reg_flags=()
[[ -n "${LATENT0_SS_UNFUSED:-}" ]] && { kind=unfused; reg_flags=(--unfused); }
for m in "${models[@]}"; do
  if ! jq -e --arg a "$m#$kind" '.[$a]' .latent0-registry/aliases.json >/dev/null 2>&1; then
    echo "registering $m ($kind; first use; this takes a few minutes)" >&2
    ./latent0 models register "${reg_flags[@]}" "$m" >"$logs/register-$(echo "$m" | tr '/' '_').log" 2>&1
  fi
done

hold=""; serves=()
cleanup() {
  local s=$?
  trap - EXIT INT TERM
  for p in "${serves[@]}"; do kill "$p" 2>/dev/null || true; done
  if [[ -n "$hold" ]]; then
    kill -TERM "$hold" 2>/dev/null || true
    for _ in $(seq 60); do kill -0 "$hold" 2>/dev/null || break; sleep 1; done
  fi
  echo "lab stack stopped; report: $out/report.md" >&2
  return "$s"
}
trap cleanup EXIT INT TERM

# 2. stack
env_args=(L0E_HOLD=1 L0E_NO_API_CLIENT=1 L0E_ROOT="$root" L0E_WORKERS="$workers" L0E_MEM_MIB="$(stack mem_mib || true)" L0E_THREADS="$(stack threads || true)" L0E_SESSIONS="$(stack sessions || true)" L0E_CACHE_MIB="$(stack cache_mib || true)" L0E_SHARED_CACHE="$(jq -e '.stack.shared_cache == true' "$task" >/dev/null && echo "$root/shared-cache" || true)" L0E_OPERATORS="$(stack operators || true)" L0E_MEM_MIB_LIST="$(jq -r '.stack.mem_mib_list // [] | map(tostring) | join(",")' "$task")" L0E_SESSIONS_LIST="$(jq -r '.stack.sessions_list // [] | map(tostring) | join(",")' "$task")" L0E_THREADS_LIST="$(jq -r '.stack.threads_list // [] | map(tostring) | join(",")' "$task")" L0E_API_READY_S=600)
[[ -n "$rtt" && "$rtt" != 0 ]] && env_args+=(L0E_WORKER_DELAY_MS="$(awk -v r="$rtt" 'BEGIN{printf "%g", r/4}')")
# unset (empty) values fall back to the stack script's defaults
clean=(); for kv in "${env_args[@]}"; do [[ "${kv#*=}" != "" ]] && clean+=("$kv"); done
env "${clean[@]}" scripts/e2e-full-stack.sh >"$logs/stack.log" 2>&1 &
hold=$!
for _ in $(seq 900); do grep -q "stack up\|stack stopped" "$logs/stack.log" && break; kill -0 "$hold" 2>/dev/null || break; sleep 1; done
grep -q "stack up" "$logs/stack.log" || { echo "stack did not come up:" >&2; tail -n 20 "$logs/stack.log" >&2; exit 1; }

# 3. credits + one private endpoint per model
uid="$(jq -er .user_id "$root/xdg/latent0/account.json")"
docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES('$uid','grant',1000000,'lab $name')" >/dev/null
key="l0_lab_$(openssl rand -hex 16)"
coord="http://127.0.0.1:18788"
[[ -n "$rtt" && "$rtt" != 0 ]] && coord="http://127.0.0.1:19788"
endpoints="{}"
port=18800
for m in "${models[@]}"; do
  LATENT0_REGISTRY_DIR="$repo/.latent0-registry" LATENT0_COORDINATOR_TOKEN="$(cat "$root/coordinator.token")" XDG_CONFIG_HOME="$root/xdg" \
    LATENT0_COORDINATOR_URL="$coord" LATENT0_API_URL=http://127.0.0.1:18789 LATENT0_LOCAL_API_KEY="$key" \
    target/release/latent0 serve --bind "127.0.0.1:$port" --model "$m" >"$logs/serve-$port.log" 2>&1 &
  serves+=($!)
  endpoints="$(jq -c --arg m "$m" --arg u "http://127.0.0.1:$port/v1" '. + {($m): $u}' <<<"$endpoints")"
  port=$((port + 1))
done
# big models: preparing the private client (verifying a 100+ GB signed kernel, Freivalds sets)
# can take a long time; wait up to stack.serve_ready_s (default 3600 s), stop early if serve dies
ready_s="$(stack serve_ready_s)"; ready_s="${ready_s:-3600}"
i=0
for u in $(jq -r '.[]' <<<"$endpoints"); do
  ok=0
  for _ in $(seq "$ready_s"); do
    curl -sf -o /dev/null -H "Authorization: Bearer $key" "$u/models" && { ok=1; break; }
    kill -0 "${serves[$i]}" 2>/dev/null || break
    sleep 1
  done
  (( ok )) || { echo "endpoint $u not ready (serve log: $logs/serve-$((18800 + i)).log):" >&2; tail -n 5 "$logs/serve-$((18800 + i)).log" >&2; exit 1; }
  i=$((i + 1))
done

# 4. run
set +e
cli_env="$(jq -nc --arg x "$root/xdg" --arg c "$coord" --arg t "$(cat "$root/coordinator.token")" --arg r "$repo/.latent0-registry" \
  '{XDG_CONFIG_HOME:$x, LATENT0_API_URL:"http://127.0.0.1:18789", LATENT0_COORDINATOR_URL:$c, LATENT0_COORDINATOR_TOKEN:$t, LATENT0_REGISTRY_DIR:$r}')"
LAB_CLI_ENV="$cli_env" LAB_ENDPOINTS="$endpoints" LAB_KEY="$key" LAB_LATENT0="$repo/target/release/latent0" LAB_REGISTRY_DIR="$repo/.latent0-registry" \
  node tests/lab/run.mjs "$task" "$out"
status=$?
set -e
cp "$root"/logs/*.log "$logs/" 2>/dev/null || true
if [[ "${LAB_KEEP:-0}" == 1 ]]; then
  echo "stack kept up (endpoints $endpoints, key $key); Ctrl-C to stop" >&2
  wait "$hold"
fi
exit "$status"
