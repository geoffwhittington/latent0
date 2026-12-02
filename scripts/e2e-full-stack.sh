#!/usr/bin/env bash
# Bring up the complete cloud path on this host and run the standard SDK benchmark:
# PostgreSQL + Redis (docker compose), coordinator relay, account/task API (with its
# long-lived verified client), N linked CLI workers (`latent0 worker run`), then
# scripts/e2e-cloud-benchmark.sh through the OpenAI-compatible endpoint.
#
#   scripts/e2e-full-stack.sh            # run the benchmark, then stop everything
#   L0E_HOLD=1 scripts/e2e-full-stack.sh # keep the stack up until Ctrl-C (manual tests)
#
# Profiles, worker identities and caches persist in $L0E_ROOT between runs (warm caches);
# delete that directory for a cold start. Env: L0E_WORKERS (3), L0E_SMART (false),
# L0E_MAX_LOAD (35), L0E_COORD_PORT (18788), L0E_API_PORT (18789), L0E_OUTPUT (benchmark JSON),
# L0E_THREADS (1, worker threads), L0E_SAMPLES (benchmark sample file), L0E_SESSIONS (1, concurrent
# sessions per worker), L0E_OPERATORS (unset: every worker is its own operator; N: worker i gets
# operator label op$((i % N)), and quorums never hold two workers of one label), L0E_MEM_MIB (2048),
# L0E_CACHE_MIB (2048), L0E_GPU (adapter substring or auto), L0E_SHARED_CACHE (shared shard store),
# L0E_API_READY_S (180; the API's verified client checks the signed kernel at startup),
# L0E_HOLD_AFTER_S (keep the stack up N seconds after the benchmark; writes logs/benchmark.done),
# L0E_LATE_OWN_OPERATOR=1 (late workers get their own operator label late<i>, usable as spares).
# WAN simulation (no root needed): L0E_WORKER_DELAY_MS="5" puts one latent0-netem-proxy with that
# ONE-WAY delay in front of the coordinator, and the proxy becomes the coordinator origin for the API
# and every worker (the client checks that worker relay endpoints share the coordinator origin).
# The worker's relay socket AND the client's session socket both cross the proxy, so one protocol
# round (client -> coordinator -> worker -> back) pays 4x the one-way delay: use delay = RTT/4 for
# a client<->worker round-trip time RTT.
# Elasticity (S5): L0E_LATE_WORKERS=N starts N more workers L0E_LATE_AFTER_S (30) seconds after the
# benchmark starts; L0E_KILL_WORKER=i kills worker i's service abruptly L0E_KILL_AFTER_S (60) seconds
# after the benchmark starts (a departure mid-inference). L0E_WORKER_JITTER_MS / L0E_WORKER_MBPS add jitter and a bandwidth cap.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
workers="${L0E_WORKERS:-3}"
root="${L0E_ROOT:-$repo/.latent0-workers/e2e-stack}"
coord_port="${L0E_COORD_PORT:-18788}"
api_port="${L0E_API_PORT:-18789}"
coord_url="http://127.0.0.1:$coord_port"
api_url="http://127.0.0.1:$api_port"
export DATABASE_URL="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/}"
mkdir -p "$root/logs"
rm -f "$root/worker.pids" "$root/logs/elastic.log"
chmod 700 "$root"
[[ -f "$root/coordinator.token" ]] || (umask 077; openssl rand -hex 32 > "$root/coordinator.token")
export LATENT0_COORDINATOR_TOKEN="$(cat "$root/coordinator.token")"
export LATENT0_COORDINATOR_URL="$coord_url"
pids=()
worker_pids=()
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  # SIGINT lets `worker run` send its paused/offline heartbeats before it exits
  mapfile -t filed < <(cat "$root/worker.pids" 2>/dev/null || true)
  for pid in "${worker_pids[@]}" "${filed[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
  for pid in "${worker_pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  for pid in "${filed[@]}"; do for _ in $(seq 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done; done
  rm -f "$root/worker.pids"
  # the API's verified client (serve-client) is its child and would outlive a killed API
  for pid in "${pids[@]}"; do pkill -TERM -P "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  echo "stack stopped (logs in $root/logs)"
  return "$status"
}
trap cleanup EXIT INT TERM

docker compose up -d postgres redis >/dev/null
for _ in $(seq 60); do docker compose exec -T postgres pg_isready -U latent0 >/dev/null 2>&1 && break; sleep 1; done

if [[ -n "${L0E_WORKER_DELAY_MS:-}" ]]; then
  pport=$((coord_port + 1000))
  extra=()
  [[ -n "${L0E_WORKER_JITTER_MS:-}" ]] && extra+=(--jitter-ms "$L0E_WORKER_JITTER_MS")
  [[ -n "${L0E_WORKER_MBPS:-}" ]] && extra+=(--mbps "$L0E_WORKER_MBPS")
  target/release/latent0-netem-proxy --listen "127.0.0.1:$pport" --upstream "127.0.0.1:$coord_port" \
    --delay-ms "$L0E_WORKER_DELAY_MS" "${extra[@]}" >"$root/logs/netem.log" 2>&1 &
  pids+=($!)
  coord_url="http://127.0.0.1:$pport"
  export LATENT0_COORDINATOR_URL="$coord_url"
fi
./latent0-coordinator --bind "127.0.0.1:$coord_port" --state-file "$root/coordinator.json" >"$root/logs/coordinator.log" 2>&1 &
pids+=($!)
# L0E_WORKER_LAG_MS_LIST="0,150": per-worker reply lag at the API's client (worker i gets entry i,
# the last repeats; a test hook modelling near vs distant machines, keyed by worker id so it follows
# the worker into whichever party slot the scheduler picks)
lag_file="$root/worker-lag.txt"; : >"$lag_file"
LATENT0_SS_TEST_LAG_FILE="$([[ -n "${L0E_WORKER_LAG_MS_LIST:-}" ]] && echo "$lag_file")" \
LATENT0_API_PREWARM="$([[ "${L0E_NO_API_CLIENT:-0}" == 1 ]] && echo 0 || echo 1)" ./latent0-api --bind "127.0.0.1:$api_port" >"$root/logs/api.log" 2>&1 &
pids+=($!)
for _ in $(seq 100); do curl -fs "$coord_url/health" >/dev/null && curl -fs "$api_url/health" >/dev/null && break; sleep 0.2; done

if [[ ! -f "$root/xdg/latent0/account.json" ]]; then
  XDG_CONFIG_HOME="$root/xdg" ./latent0 auth signup --api-url "$api_url" >"$root/logs/signup.log"
fi
# S8 uneven fleets: L0E_MEM_MIB_LIST / L0E_SESSIONS_LIST / L0E_THREADS_LIST = comma lists, one value
# per worker (worker i takes entry i, the last entry repeats); unset = the scalar setting.
pick() { # list index default
  [[ -z "$1" ]] && { echo "$3"; return; }
  local IFS=,; local a=($1); local n=${#a[@]}; local k=$(( $2 <= n ? $2 : n ))
  echo "${a[$((k - 1))]}"
}
start_worker() {
  local i="$1" x="$root/w$1" wid
  if [[ ! -f "$x/latent0/worker.toml" ]]; then
    mkdir -p "$x/latent0"
    chmod 700 "$x" "$x/latent0"
    cp "$root/xdg/latent0/account.json" "$x/latent0/account.json"
    chmod 600 "$x/latent0/account.json"
    XDG_CONFIG_HOME="$x" ./latent0 worker init >/dev/null
  fi
  wid="$(sed -n 's/^worker_id *= *"\(.*\)"$/\1/p' "$x/latent0/worker.toml")"
  [[ -n "$wid" ]] || { echo "no worker_id in $x/latent0/worker.toml" >&2; exit 1; }
  XDG_CONFIG_HOME="$x" ./latent0 worker config --coordinator-url "$coord_url" \
    --endpoint-url "${coord_url/http/ws}/v1/workers/$wid/session" \
    --coordinator-public-key "$(cat .latent0-registry/coordinator.pub)" \
    --smart-mode "${L0E_SMART:-false}" --max-load-percent "${L0E_MAX_LOAD:-35}" \
    --max-threads "$(pick "${L0E_THREADS_LIST:-}" "$i" "${L0E_THREADS:-1}")" --max-sessions "$(pick "${L0E_SESSIONS_LIST:-}" "$i" "${L0E_SESSIONS:-1}")" \
    --operator "$(if (( i > workers )) && [[ -n "${L0E_LATE_OWN_OPERATOR:-}" ]]; then echo "late$i"; elif [[ -n "${L0E_OPERATORS:-}" ]]; then echo "op$((i % L0E_OPERATORS))"; fi)" \
    --memory-mib "$(pick "${L0E_MEM_MIB_LIST:-}" "$i" "${L0E_MEM_MIB:-2048}")" --cache-mib "${L0E_CACHE_MIB:-2048}" \
    --gpu "${L0E_GPU:-}" --shared-cache-dir "${L0E_SHARED_CACHE:-}" --paused false >/dev/null
  if [[ -n "${L0E_WORKER_LAG_MS_LIST:-}" ]]; then echo "$wid $(pick "$L0E_WORKER_LAG_MS_LIST" "$i" 0)" >>"$lag_file"; fi
  XDG_CONFIG_HOME="$x" ./latent0 worker run >"$root/logs/worker$i.log" 2>&1 &
  worker_pids+=($!)
  echo "$!" >>"$root/worker.pids" # late workers start in a subshell: cleanup reads this file
}
for i in $(seq 1 "$workers"); do start_worker "$i"; done

user_id="$(jq -er '.user_id' "$root/xdg/latent0/account.json")"
for _ in $(seq 120); do
  ready="$(docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "SELECT count(*) FROM workers WHERE user_id='$user_id' AND state IN ('online','available') AND last_seen_at > now() - interval '20 seconds' AND active_task_id IS NULL")"
  (( ready >= workers )) && break
  sleep 1
done
echo "workers available: $ready / $workers"
(( ready >= 2 )) || { tail -5 "$root"/logs/*.log; exit 1; }

# the API verifies the signed kernel once at startup (its long-lived verified client)
# L0E_NO_API_CLIENT=1: the hosted-chat client is not started (labs use the private client only)
if [[ "${L0E_NO_API_CLIENT:-0}" != 1 ]]; then
  for _ in $(seq "${L0E_API_READY_S:-180}"); do grep -q "verified client ready" "$root/logs/api.log" && break; sleep 1; done
  grep -q "verified client ready" "$root/logs/api.log" || { echo "API verified client did not start" >&2; tail -5 "$root/logs/api.log"; exit 1; }
fi

if [[ "${L0E_HOLD:-0}" == 1 ]]; then
  echo "stack up: API $api_url (XDG_CONFIG_HOME=$root/xdg); Ctrl-C to stop"
  wait "${pids[0]}"
else
  if [[ -n "${L0E_LATE_WORKERS:-}" ]]; then
    (sleep "${L0E_LATE_AFTER_S:-30}"
     for j in $(seq $((workers + 1)) $((workers + L0E_LATE_WORKERS))); do
       echo "late worker $j starting at $(date +%s%3N) ms" >>"$root/logs/elastic.log"; start_worker "$j"
     done
     wait) &
  fi
  if [[ -n "${L0E_KILL_WORKER:-}" ]]; then
    (sleep "${L0E_KILL_AFTER_S:-60}"
     # the party host runs inside `latent0 worker run` (no separate service process)
     victim="$(sed -n "${L0E_KILL_WORKER}p" "$root/worker.pids" 2>/dev/null || true)"
     echo "killing worker ${L0E_KILL_WORKER} pid ${victim:-none} at $(date +%s%3N) ms" >>"$root/logs/elastic.log"
     [[ -n "$victim" ]] && kill -9 "$victim") &
  fi
  bench_out="$(realpath -m "${L0E_OUTPUT:-$repo/results/api-benchmark-latest.json}")"
  mkdir -p "$(dirname "$bench_out")"
  XDG_CONFIG_HOME="$root/xdg" LATENT0_API_URL="$api_url" \
    LATENT0_BENCHMARK_SAMPLES="$(realpath -m "${L0E_SAMPLES:-$repo/tests/sdk-contract/benchmark-samples.json}")" \
    LATENT0_BENCHMARK_OUTPUT="$bench_out" \
    scripts/e2e-cloud-benchmark.sh
  # keep the stack up for inspection (e.g. telemetry endpoints) after the benchmark
  if [[ -n "${L0E_HOLD_AFTER_S:-}" ]]; then
    echo "benchmark done at $(date +%s%3N) ms" >"$root/logs/benchmark.done"
    sleep "$L0E_HOLD_AFTER_S"
  fi
fi
