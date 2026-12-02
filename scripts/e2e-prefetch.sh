#!/usr/bin/env bash
# S8 CP6: the coordinator loads a model onto idle workers ahead of demand.
# 1. a fresh stack (3 workers, caches empty for the model);
# 2. a second API instance (same Postgres/Redis, administrator = the stack's account) is asked
#    to warm the model (POST /v1/admin/prefetch): it plans the model over the idle workers and
#    pushes signed prefetch commands; each worker verifies, downloads and preloads its piece;
# 3. the first real request for the model then downloads nothing at session start.
# Writes results/e2e_prefetch.json (L0F_OUT). Env: L0F_MODEL (SmolLM2-360M).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
model="${L0F_MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
out="${L0F_OUT:-$repo/results/e2e_prefetch.json}"
root="$repo/.latent0-workers/e2e-prefetch"
rm -rf "$root"; mkdir -p "$root" "$(dirname "$out")"
export LATENT0_REGISTRY_DIR="$repo/.latent0-registry" LATENT0_PREFETCH=0
export DATABASE_URL="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/}"
log="$root/stack.log"
L0E_HOLD=1 L0E_ROOT="$root" L0E_MEM_MIB=2048 L0E_CACHE_MIB=4096 scripts/e2e-full-stack.sh >"$log" 2>&1 &
hold=$!; api2=""
cleanup() { local s=$?; [[ -n "$api2" ]] && { kill "$api2" 2>/dev/null || true; wait "$api2" 2>/dev/null || true; }; kill -TERM "$hold" 2>/dev/null || true; for _ in $(seq 60); do kill -0 "$hold" 2>/dev/null || break; sleep 1; done; return "$s"; }
trap cleanup EXIT INT TERM
fail() { echo "FAIL: $*" >&2; exit 1; }
for _ in $(seq 600); do grep -q "stack up\|stack stopped" "$log" && break; sleep 1; done
grep -q "stack up" "$log" || { tail -n 20 "$log"; fail "stack"; }
uid="$(jq -er .user_id "$root/xdg/latent0/account.json")"
tok="$(jq -er .user_token "$root/xdg/latent0/account.json")"
LATENT0_ADMIN_USER_IDS="$uid" LATENT0_COORDINATOR_URL=http://127.0.0.1:18788 ./latent0-api --bind 127.0.0.1:18799 >"$root/api2.log" 2>&1 & api2=$!
for _ in $(seq 100); do curl -fs http://127.0.0.1:18799/health >/dev/null && break; sleep 0.2; done
curl -fs http://127.0.0.1:18799/health >/dev/null || { tail -n 5 "$root/api2.log"; fail "second API instance"; }
misses_before="$(grep -h "job Some" "$root"/logs/worker*.log 2>/dev/null | grep -c "" || true)"
t0=$(date +%s)
resp="$(curl -s -X POST http://127.0.0.1:18799/v1/admin/prefetch -H "Authorization: Bearer $tok" -H 'Content-Type: application/json' -d "{\"model\":\"$model\"}")"
n="$(jq '.prefetch_commands | length' <<<"$resp")"
(( n >= 3 )) || fail "expected >= 3 prefetch commands: $resp"
for _ in $(seq 600); do (( $(grep -h "prefetched piece" "$root"/logs/worker*.log 2>/dev/null | wc -l) >= n )) && break; sleep 1; done
done_n="$(grep -h "prefetched piece" "$root"/logs/worker*.log | wc -l)"
(( done_n >= n )) || { grep -h "prefetch" "$root"/logs/worker*.log | tail -n 5; fail "only $done_n/$n workers prefetched"; }
prefetch_s=$(( $(date +%s) - t0 ))
# a second call is a no-op (cooldown)
again="$(curl -s -X POST http://127.0.0.1:18799/v1/admin/prefetch -H "Authorization: Bearer $tok" -H 'Content-Type: application/json' -d "{\"model\":\"$model\"}" | jq '.prefetch_commands | length')"
[[ "$again" == 0 ]] || fail "prefetch repeated within the cooldown ($again)"
# the first real request: no downloads at session start
docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES('$uid','grant',100000,'prefetch e2e')" >/dev/null
t1=$(date +%s)
LATENT0_COORDINATOR_TOKEN="$(cat "$root/coordinator.token")" XDG_CONFIG_HOME="$root/xdg" LATENT0_COORDINATOR_URL=http://127.0.0.1:18788 LATENT0_API_URL=http://127.0.0.1:18789 \
  target/release/latent0 run "Say hi." --model "$model" --max-tokens 6 >"$root/run.out" 2>&1 || { tail -n 5 "$root/run.out"; fail "first request"; }
first_s=$(( $(date +%s) - t1 ))
# per worker: the session's job line reports the host's cumulative fetch counters; with the
# prefetched host reused they must not have grown past what the prefetch downloaded
jobs=""
for f in "$root"/logs/worker*.log; do
  pre="$(sed -n 's/.*prefetched piece.* \([0-9]*\) downloaded).*/\1/p' "$f" | tail -n 1)"
  line="$(grep "job Some" "$f" | tail -n 1)"
  miss="$(sed -n 's/.*misses \([0-9]*\),.*/\1/p' <<<"$line")"
  jobs+="$line"$'\n'
  [[ -n "$pre" && -n "$miss" && "$miss" -le "$pre" ]] || { echo "$line"; fail "$(basename "$f"): the session fetched shards after the prefetch ($miss > $pre)"; }
done
grep -h "prefetched piece" "$root"/logs/worker*.log >"$root/prefetched.txt"
jq -n --arg m "$model" --argjson n "$n" --argjson p "$prefetch_s" --argjson f "$first_s" --rawfile pf "$root/prefetched.txt" --arg jobs "$jobs" \
  '{ok:true, model:$m, prefetch_commands:$n, prefetch_wall_s:$p, repeat_within_cooldown:0, first_request_wall_s:$f, worker_prefetch_logs:($pf|split("\n")|map(select(length>0))), session_jobs:($jobs|split("\n"))}' >"$out"
echo "prefetch e2e: OK ($out)"
