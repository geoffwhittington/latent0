#!/usr/bin/env bash
# Token permissions on the local stack: every combination of account / inference / contribute
# is created with `latent0 token create --scope ...` and checked against one route per
# permission (account: GET /v1/tokens, inference: POST /v1/credits/quote, contribute:
# POST /v1/workers/<unknown>/heartbeat -> 404 when permitted, 401 when not). Login tokens and
# legacy signup tokens keep working. Writes results/e2e_token_scopes.json (L0T_OUT).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
root="${L0T_ROOT:-$repo/.latent0-workers/e2e-tokens}"
port="${L0T_API_PORT:-18890}"
api="http://127.0.0.1:$port"
out="${L0T_OUT:-$repo/results/e2e_token_scopes.json}"
export DATABASE_URL="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/}"
rm -rf "$root"; mkdir -p "$root/logs" "$root/a" "$(dirname "$out")"; chmod 700 "$root" "$root/a"
pid=""
cleanup() { local s=$?; [[ -n "$pid" ]] && { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }; return "$s"; }
trap cleanup EXIT INT TERM
fail() { echo "FAIL: $*" >&2; exit 1; }
docker compose up -d postgres redis >/dev/null
for _ in $(seq 60); do docker compose exec -T postgres pg_isready -U latent0 >/dev/null 2>&1 && break; sleep 1; done
./latent0-api --bind "127.0.0.1:$port" >"$root/logs/api.log" 2>&1 & pid=$!
for _ in $(seq 100); do curl -fs "$api/health" >/dev/null && break; sleep 0.2; done
L() { XDG_CONFIG_HOME="$root/a" LATENT0_API_URL="$api" ./latent0 "$@"; }
L signup >"$root/logs/signup.log"
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
probe() { # token -> "account inference contribute" as 1/0
  local t="$1" a i c
  a="$(code "$api/v1/tokens" -H "Authorization: Bearer $t")"
  i="$(code -X POST "$api/v1/credits/quote" -H "Authorization: Bearer $t" -H 'Content-Type: application/json' -d '{"prompt_tokens":5,"max_tokens":5}')"
  c="$(code -X POST "$api/v1/workers/w-none/heartbeat" -H "Authorization: Bearer $t" -H 'Content-Type: application/json' -d '{"state":"available"}')"
  echo "$([[ $a == 200 ]] && echo 1 || echo 0) $([[ $i == 200 ]] && echo 1 || echo 0) $([[ $c != 401 ]] && echo 1 || echo 0)"
}
rows=()
for spec in account inference contribute account,inference account,contribute inference,contribute account,inference,contribute both all; do
  tok="$(L token create --label "t-$spec" --scope "$spec" 2>/dev/null)"
  got="$(probe "$tok")"
  want="$([[ $spec =~ account|all ]] && echo 1 || echo 0) $([[ $spec =~ inference|both|all ]] && echo 1 || echo 0) $([[ $spec =~ contribute|both|all ]] && echo 1 || echo 0)"
  [[ "$got" == "$want" ]] || fail "scope $spec: got [$got] want [$want]"
  rows+=("{\"scope\":\"$spec\",\"account_inference_contribute\":\"$got\"}")
  # an account token can mint, an inference-only token cannot
  if [[ $spec == account ]]; then acct="$tok"; fi
  if [[ $spec == inference ]]; then inf="$tok"; fi
done
[[ "$(probe "$(jq -er .user_token "$root/a/latent0/account.json")")" == "1 1 1" ]] || fail "login token lost permissions"
[[ "$(probe "$(jq -er '.api_tokens[0]' "$root/a/latent0/account.json")")" == "0 1 0" ]] || fail "legacy api token"
[[ "$(probe "$(jq -er '.contributor_tokens[0]' "$root/a/latent0/account.json")")" == "0 0 1" ]] || fail "legacy contributor token"
LATENT0_API_TOKEN="" XDG_CONFIG_HOME="$root/none" LATENT0_API_URL="$api" ./latent0 --token "$acct" token create --label minted --scope contribute >/dev/null 2>&1 || fail "account token cannot mint"
if XDG_CONFIG_HOME="$root/none" LATENT0_API_URL="$api" ./latent0 --token "$inf" token create --label nope --scope account >/dev/null 2>&1; then fail "inference token minted a token"; fi
n="$(L token list | grep -c 't-\|minted')"
(( n == 10 )) || fail "token list shows $n tokens"
id="$(L token list | awk '/t-inference /{print $1}')"
L token revoke "$id" >/dev/null
[[ "$(code -X POST "$api/v1/credits/quote" -H "Authorization: Bearer $inf" -H 'Content-Type: application/json' -d '{"prompt_tokens":5,"max_tokens":5}')" == 401 ]] || fail "revoked token still works"
printf '{"ok":true,"matrix":[%s],"login_token":"1 1 1","legacy_api":"0 1 0","legacy_contributor":"0 0 1","account_token_mints":true,"inference_token_cannot_mint":true,"revoke_by_id":true}\n' "$(IFS=,; echo "${rows[*]}")" | jq . >"$out"
echo "token scopes e2e: OK ($out)"
