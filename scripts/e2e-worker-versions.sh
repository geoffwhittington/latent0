#!/usr/bin/env bash
# Worker version policy on the local stack (coordinator with relay tickets + account API).
# 1. API policy min 0.2.0, latest 0.2.5: a current `latent0 contribute` registers, is available,
#    and prints an "upgrade available" notice; a 0.1.0 or foreign-protocol worker gets 426.
# 2. API restarted with min 0.3.0: the running contributor is marked outdated at startup, its
#    heartbeats get 426 and it is never scheduled (session request -> 503).
# 3. API back to min 0.2.0: the contributor becomes available again on its next heartbeat.
# Writes results/e2e_worker_versions.json (L0V_OUT).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
root="${L0V_ROOT:-$repo/.latent0-workers/e2e-versions}"
cport=18891; aport=18892
api="http://127.0.0.1:$aport"; coord="http://127.0.0.1:$cport"
out="${L0V_OUT:-$repo/results/e2e_worker_versions.json}"
export DATABASE_URL="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/}"
rm -rf "$root"; mkdir -p "$root/logs" "$root/a" "$(dirname "$out")"; chmod 700 "$root" "$root/a"
openssl rand -hex 32 >"$root/token"; openssl rand -hex 32 >"$root/ticket"
export LATENT0_RELAY_TICKET_KEY="$(cat "$root/ticket")"
cpid=""; apid=""; wpid=""
cleanup() { local s=$?; for p in $wpid $apid $cpid; do kill -INT "$p" 2>/dev/null || true; done; sleep 1; for p in $wpid $apid $cpid; do kill "$p" 2>/dev/null || true; wait "$p" 2>/dev/null || true; done; return "$s"; }
trap cleanup EXIT INT TERM
fail() { echo "FAIL: $*" >&2; tail -n 5 "$root"/logs/*.log >&2; exit 1; }
docker compose up -d postgres redis >/dev/null
./latent0-coordinator --bind "127.0.0.1:$cport" --token "$(cat "$root/token")" --state-file "$root/coord.json" >"$root/logs/coord.log" 2>&1 & cpid=$!
start_api() { # min latest
  LATENT0_COORDINATOR_TOKEN="$(cat "$root/token")" LATENT0_COORDINATOR_URL="$coord" LATENT0_MIN_WORKER_VERSION="$1" LATENT0_LATEST_WORKER_VERSION="$2" \
    ./latent0-api --bind "127.0.0.1:$aport" >>"$root/logs/api.log" 2>&1 & apid=$!
  for _ in $(seq 100); do curl -fs "$api/health" >/dev/null && break; sleep 0.2; done
}
stop_api() { kill "$apid"; wait "$apid" 2>/dev/null || true; apid=""; }
state() { docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "SELECT state||' '||version||' '||protocol FROM workers WHERE user_id='$uid'"; }
start_api 0.2.0 0.2.5
for _ in $(seq 50); do curl -fs "$coord/health" >/dev/null && break; sleep 0.2; done
L() { XDG_CONFIG_HOME="$root/a" LATENT0_API_URL="$api" LATENT0_COORDINATOR_URL="$coord" LATENT0_COORDINATOR_PUBKEY="$(cat .latent0-registry/coordinator.pub)" ./latent0 "$@"; }
L signup >"$root/logs/signup.log"
uid="$(jq -er .user_id "$root/a/latent0/account.json")"
ctok="$(jq -er '.contributor_tokens[0]' "$root/a/latent0/account.json")"
(exec env XDG_CONFIG_HOME="$root/a" LATENT0_API_URL="$api" LATENT0_COORDINATOR_URL="$coord" LATENT0_COORDINATOR_PUBKEY="$(cat .latent0-registry/coordinator.pub)" \
  ./latent0 contribute --name versions --memory-mib 512 >"$root/logs/contribute.log" 2>&1) & wpid=$!
for _ in $(seq 60); do [[ "$(state)" == available* ]] && break; sleep 1; done
s1="$(state)"; [[ "$s1" == "available $(./latent0 --version | awk '{print $2}') latent0-ss/3" ]] || fail "registered state: $s1"
for _ in $(seq 20); do grep -q "0.2.5 is available" "$root/logs/contribute.log" && break; sleep 1; done
grep -q "0.2.5 is available" "$root/logs/contribute.log" || fail "no upgrade notice"
reg() { curl -s -o "$root/body" -w '%{http_code}' -X POST "$api/v1/workers/register" -H "Authorization: Bearer $ctok" -H 'Content-Type: application/json' \
  -d "{\"worker_id\":\"w-old\",\"public_key\":\"$(printf 'a%.0s' $(seq 64))\",\"endpoint_url\":\"ws://127.0.0.1:$cport/v1/workers/w-old/session\",\"capabilities\":$1}"; }
[[ "$(reg '["version:0.1.0","protocol:latent0-ss/3"]')" == 426 ]] || fail "old worker accepted: $(cat "$root/body")"
[[ "$(reg '["version:0.2.0","protocol:latent0-ss/2"]')" == 426 ]] || fail "foreign protocol accepted"
[[ "$(reg '["secret-sharing"]')" == 426 ]] || fail "legacy build accepted under a minimum"
# 2: raise the minimum
stop_api; start_api 0.3.0 0.3.0
s2="$(state)"; [[ "$s2" == outdated* ]] || fail "not outdated after the minimum was raised: $s2"
grep -qE "[1-9][0-9]* known workers marked outdated" "$root/logs/api.log" || fail "startup did not report the outdated worker"
sleep 7; s2b="$(state)"; [[ "$s2b" == outdated* ]] || fail "heartbeat revived an outdated worker: $s2b"
docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES('$uid','grant',1000,'versions e2e')" >/dev/null
q="$(curl -s -o "$root/body" -w '%{http_code}' -X POST "$api/v1/sessions" -H "Authorization: Bearer $(jq -er '.api_tokens[0]' "$root/a/latent0/account.json")" -H 'Content-Type: application/json' -d '{"prompt_tokens":4,"max_tokens":4}')"
[[ "$q" == 503 ]] || fail "session status $q: $(cat "$root/body")"
# 3: lower it again
stop_api; start_api 0.2.0 0.2.0
for _ in $(seq 20); do [[ "$(state)" == available* ]] && break; sleep 1; done
s3="$(state)"; [[ "$s3" == available* ]] || fail "not available again: $s3"
jq -n --arg s1 "$s1" --arg s2 "$s2b" --arg s3 "$s3" --arg q "$q" '{ok:true, registered:$s1, upgrade_notice:true, refused:{old_version:426,foreign_protocol:426,legacy_build:426},
  after_min_raised:$s2, session_request_status:($q|tonumber), after_min_lowered:$s3}' >"$out"
echo "worker versions e2e: OK ($out)"
