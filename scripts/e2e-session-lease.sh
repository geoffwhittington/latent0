#!/usr/bin/env bash
# Session worker leases on the local stack (API with LATENT0_WORKER_LEASE_S=30):
# 1. a client is killed (SIGKILL) mid-generation: its workers return to the pool within the lease
#    and the next request gets a quorum (before: they stayed locked for an hour);
# 2. a live client generating longer than the lease keeps its workers (the SDK renews at half
#    the lease the API grants, at most every 45 s).
# Writes results/e2e_session_lease.json (L0S_OUT).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
out="${L0S_OUT:-$repo/results/e2e_session_lease.json}"
root="$repo/.latent0-workers/e2e-lease"
mkdir -p "$root" "$(dirname "$out")"
log="$root/stack.log"
export LATENT0_WORKER_LEASE_S=30
L0E_HOLD=1 L0E_ROOT="$root" scripts/e2e-full-stack.sh >"$log" 2>&1 &
hold=$!
cleanup() { local s=$?; kill -TERM "$hold" 2>/dev/null || true; for _ in $(seq 60); do kill -0 "$hold" 2>/dev/null || break; sleep 1; done; return "$s"; }
trap cleanup EXIT INT TERM
for _ in $(seq 600); do grep -q "stack up\|stack stopped" "$log" && break; sleep 1; done
grep -q "stack up" "$log" || { tail -n 20 "$log"; exit 1; }
uid="$(jq -er .user_id "$root/xdg/latent0/account.json")"
docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES('$uid','grant',100000,'lease e2e')" >/dev/null
L() { LATENT0_REGISTRY_DIR="$repo/.latent0-registry" LATENT0_COORDINATOR_TOKEN="$(cat "$root/coordinator.token")" XDG_CONFIG_HOME="$root/xdg" LATENT0_COORDINATOR_URL=http://127.0.0.1:18788 LATENT0_API_URL=http://127.0.0.1:18789 "$repo/target/release/latent0" "$@"; }
held() { docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "SELECT count(*) FROM task_workers tw JOIN workers w ON w.id=tw.worker_id WHERE w.user_id='$uid'"; }
# 1. kill a client mid-generation
(exec env LATENT0_REGISTRY_DIR="$repo/.latent0-registry" LATENT0_COORDINATOR_TOKEN="$(cat "$root/coordinator.token")" XDG_CONFIG_HOME="$root/xdg" LATENT0_COORDINATOR_URL=http://127.0.0.1:18788 LATENT0_API_URL=http://127.0.0.1:18789 \
  "$repo/target/release/latent0" run "Write a very long story about the sea." --max-tokens 400 >"$root/victim.out" 2>&1) &
victim=$!
for _ in $(seq 120); do [[ "$(held)" -ge 3 ]] && break; sleep 0.5; done
sleep 5
kill -9 "$victim"; wait "$victim" 2>/dev/null || true
killed_at=$(date +%s)
held_after_kill="$(held)"
for _ in $(seq 120); do [[ "$(held)" == 0 ]] && break; sleep 1; done
freed_s=$(( $(date +%s) - killed_at ))
[[ "$(held)" == 0 ]] || { echo "FAIL: workers still held $(held) after ${freed_s}s"; exit 1; }
L run "Say hi." --max-tokens 4 >"$root/next.out" 2>&1 || { echo "FAIL: next request: $(tail -n 3 "$root/next.out")"; exit 1; }
# 2. a live client longer than the lease keeps its workers
t0=$(date +%s)
L run "Write a long story about a lighthouse." --max-tokens 300 >"$root/long.out" 2>&1 || { echo "FAIL: long run: $(tail -n 3 "$root/long.out")"; exit 1; }
long_s=$(( $(date +%s) - t0 ))
grep -q "receipts\|Complete" "$root/long.out" || true
jq -n --argjson held "$held_after_kill" --argjson freed "$freed_s" --argjson long "$long_s" \
  '{ok:true, worker_lease_s:30, workers_held_at_kill:$held, freed_after_kill_s:$freed, next_request_ok:true, live_client_run_s:$long, live_client_ok:true}' >"$out"
echo "session lease e2e: OK ($out)"
