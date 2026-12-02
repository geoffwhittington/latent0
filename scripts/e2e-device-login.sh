#!/usr/bin/env bash
# End-to-end test of device-code login on the local stack (PostgreSQL + Redis + account API).
#
#   scripts/e2e-device-login.sh
#
# 1. Account A signs up. Machine B runs `latent0 login` (device flow) and shows a code.
# 2. A approves the code with `latent0 login --approve CODE`; B is signed in as A, with scoped
#    inference and contribute tokens, and `latent0 whoami` / `balance` work on B.
# 3. Protocol checks with curl: authorization_pending, slow_down, deny -> access_denied, a used
#    device code is refused (single use), lookup shows the requester before approval, wrong codes
#    are rate limited per approving user and IP (429) also under 50 parallel attempts, and
#    starting logins is rate limited per IP. A non-interactive --approve without --yes refuses.
# 4. `latent0 logout` on B revokes B's tokens on the server (A's login stays valid); another
#    account's login token cannot revoke A's tokens.
# Writes results/e2e_device_login.json (override with L0D_OUT).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
root="${L0D_ROOT:-$repo/.latent0-workers/e2e-device}"
api_port="${L0D_API_PORT:-18889}"
api="http://127.0.0.1:$api_port"
out="${L0D_OUT:-$repo/results/e2e_device_login.json}"
export DATABASE_URL="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/}"
rm -rf "$root"; mkdir -p "$root/logs" "$root/a" "$root/b" "$root/c" "$(dirname "$out")"; chmod 700 "$root" "$root/a" "$root/b" "$root/c"
pids=()
cleanup() { local s=$?; for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; wait "$p" 2>/dev/null || true; done; return "$s"; }
trap cleanup EXIT INT TERM
fail() { echo "FAIL: $*" >&2; exit 1; }

docker compose up -d postgres redis >/dev/null
for _ in $(seq 60); do docker compose exec -T postgres pg_isready -U latent0 >/dev/null 2>&1 && break; sleep 1; done
./latent0-api --bind "127.0.0.1:$api_port" >"$root/logs/api.log" 2>&1 &
pids+=($!)
for _ in $(seq 100); do curl -fs "$api/health" >/dev/null && break; sleep 0.2; done
rkeys() { docker compose exec -T redis redis-cli --scan --pattern 'latent0:rate:device-*' | xargs -r docker compose exec -T redis redis-cli del >/dev/null; }
rkeys # this test's own counters from earlier runs (all clients here are 127.0.0.1)
L() { local who="$1"; shift; XDG_CONFIG_HOME="$root/$who" LATENT0_API_URL="$api" ./latent0 "$@"; }
post() { curl -s -o "$root/body" -w '%{http_code}' -X POST "$api$1" -H 'Content-Type: application/json' "${@:3}" -d "$2"; }

# --- 1+2: the CLI flow
L a signup >"$root/logs/signup.log"
a_uid="$(jq -er .user_id "$root/a/latent0/account.json")"
L b login >"$root/logs/b-login.log" 2>&1 &
bpid=$!; pids+=($bpid)
for _ in $(seq 50); do grep -q "login --approve" "$root/logs/b-login.log" && break; sleep 0.2; done
code="$(sed -n 's/.*latent0 login --approve \([A-Z-]*\).*/\1/p' "$root/logs/b-login.log" | head -1)"
[[ "$code" =~ ^[A-Z]{4}-[A-Z]{4}$ ]] || fail "no user code in B's output: $(cat "$root/logs/b-login.log")"
# a typo-tolerant approval: lower case, no dash
L a login --approve "$(echo "${code/-/}" | tr 'A-Z' 'a-z')" --yes >"$root/logs/approve.log"
wait "$bpid" || fail "B's login failed: $(cat "$root/logs/b-login.log")"
b_uid="$(L b whoami 2>&1 | grep -o '[0-9a-f]\{8\}-[0-9a-f-]\{27\}' | head -1)"
[[ "$b_uid" == "$a_uid" ]] || fail "B is $b_uid, expected $a_uid"
api_tokens="$(jq '.api_tokens | length' "$root/b/latent0/account.json")"
contrib_tokens="$(jq '.contributor_tokens | length' "$root/b/latent0/account.json")"
(( api_tokens >= 1 && contrib_tokens >= 1 )) || fail "B has no scoped tokens"
[[ "$(stat -c %a "$root/b/latent0/account.json")" == 600 ]] || fail "B's profile is not 0600"
L b balance >"$root/logs/b-balance.log" 2>&1 || fail "balance on B: $(cat "$root/logs/b-balance.log")"
# the scoped inference token works and cannot mint tokens (least privilege)
inf="$(jq -er '.api_tokens[0]' "$root/b/latent0/account.json")"
[[ "$(curl -s -o /dev/null -w '%{http_code}' "$api/v1/credits" -H "Authorization: Bearer $inf")" == 200 ]] || fail "scoped inference token refused"
[[ "$(post /v1/tokens '{"label":"x","scopes":["inference"]}' -H "Authorization: Bearer $inf")" == 401 ]] || fail "scoped token could mint tokens"
a_tok="$(jq -er .user_token "$root/a/latent0/account.json")"

# --- 3: protocol checks
[[ "$(post /v1/auth/device '{"client_name":"curl"}')" == 200 ]] || fail "start"
dc="$(jq -er .device_code "$root/body")"; uc="$(jq -er .user_code "$root/body")"
[[ "$(post /v1/auth/device/token "{\"device_code\":\"$dc\"}")" == 400 && "$(jq -r .error "$root/body")" == authorization_pending ]] || fail "pending: $(cat "$root/body")"
post /v1/auth/device/token "{\"device_code\":\"$dc\"}" >/dev/null
[[ "$(jq -r .error "$root/body")" == slow_down ]] || fail "slow_down: $(cat "$root/body")"
slowed="$(jq -r .interval "$root/body")"
[[ "$(post /v1/auth/device/approve "{\"user_code\":\"$uc\"}" -H "Authorization: Bearer $inf")" == 401 ]] || fail "a scoped token approved a device"
[[ "$(post /v1/auth/device/approve "{\"user_code\":\"$uc\",\"deny\":true}" -H "Authorization: Bearer $a_tok")" == 200 ]] || fail "deny"
sleep "$slowed"
post /v1/auth/device/token "{\"device_code\":\"$dc\"}" >/dev/null
[[ "$(jq -r .error "$root/body")" == access_denied ]] || fail "denied: $(cat "$root/body")"
post /v1/auth/device/token "{\"device_code\":\"$dc\"}" >/dev/null
[[ "$(jq -r .error "$root/body")" == invalid_grant ]] || fail "denied code reusable: $(cat "$root/body")"
# lookup shows the requester (cleaned name, address) before approval; no terminal -> refuse
post /v1/auth/device '{"client_name":"evil\u202ebox\u200b"}' >/dev/null; uc="$(jq -er .user_code "$root/body")"
[[ "$(post /v1/auth/device/lookup "{\"user_code\":\"$uc\"}" -H "Authorization: Bearer $a_tok")" == 200 ]] || fail "lookup"
[[ "$(jq -r .client_name "$root/body")" == evilbox && "$(jq -r .requester_ip "$root/body")" == 127.0.0.1 ]] || fail "lookup content: $(cat "$root/body")"
if L a login --approve "$uc" </dev/null >"$root/logs/approve-notty.log" 2>&1; then fail "approved without a terminal or --yes"; fi
grep -q -- "--yes" "$root/logs/approve-notty.log" || fail "no --yes hint: $(cat "$root/logs/approve-notty.log")"
# approve, then the device code is single use
post /v1/auth/device '{}' >/dev/null; dc="$(jq -er .device_code "$root/body")"; uc="$(jq -er .user_code "$root/body")"
post /v1/auth/device/approve "{\"user_code\":\"$uc\"}" -H "Authorization: Bearer $a_tok" >/dev/null
[[ "$(post /v1/auth/device/token "{\"device_code\":\"$dc\"}")" == 200 ]] || fail "approved poll: $(cat "$root/body")"
[[ "$(jq -r .user_id "$root/body")" == "$a_uid" ]] || fail "token for the wrong user"
post /v1/auth/device/token "{\"device_code\":\"$dc\"}" >/dev/null
[[ "$(jq -r .error "$root/body")" == invalid_grant ]] || fail "device code reusable: $(cat "$root/body")"
# approving an already approved code fails (and counts as a failure)
[[ "$(post /v1/auth/device/approve "{\"user_code\":\"$uc\"}" -H "Authorization: Bearer $a_tok")" == 404 ]] || fail "re-approve"
# wrong codes: 404 until the per-user limit, then 429
statuses=()
for i in $(seq 1 11); do statuses+=("$(post /v1/auth/device/approve '{"user_code":"BBBB-BBBB"}' -H "Authorization: Bearer $a_tok")"); done
[[ "${statuses[-1]}" == 429 ]] || fail "no rate limit after wrong codes: ${statuses[*]}"
[[ "$(post /v1/auth/device/token '{"device_code":"l0_device_nope"}')" == 400 && "$(jq -r .error "$root/body")" == invalid_grant ]] || fail "unknown device code"
# concurrent wrong approvals from a fresh account cannot exceed the limit (counted before the check)
rkeys
L c signup >"$root/logs/signup-c.log"
c_tok="$(jq -er .user_token "$root/c/latent0/account.json")"
race=()
for i in $(seq 50); do (curl -s -o /dev/null -w '%{http_code}\n' -X POST "$api/v1/auth/device/approve" -H 'Content-Type: application/json' -H "Authorization: Bearer $c_tok" -d '{"user_code":"CCCC-CCCC"}' >>"$root/race") & race+=($!); done
wait "${race[@]}" # not a bare `wait`: the API runs in the background too
race_404="$(grep -c 404 "$root/race" || true)"; race_429="$(grep -c 429 "$root/race" || true)"
(( race_404 <= 10 && race_404 + race_429 == 50 )) || fail "parallel wrong approvals: $race_404 x 404, $race_429 x 429"
# starting logins is limited per address
rkeys
starts=(); for i in $(seq 12); do starts+=("$(post /v1/auth/device '{}')"); done
[[ "${starts[9]}" == 200 && "${starts[10]}" == 429 ]] || fail "start rate limit: ${starts[*]}"

# logout revokes this machine's tokens on the server; a foreign login token revokes nothing
b_inf="$(jq -er '.api_tokens[0]' "$root/b/latent0/account.json")"
[[ "$(post /v1/tokens/revoke "{\"tokens\":[\"$a_tok\"]}" -H "Authorization: Bearer $c_tok")" == 200 && "$(jq -r .revoked "$root/body")" == 0 ]] || fail "foreign revoke: $(cat "$root/body")"
[[ "$(curl -s -o /dev/null -w '%{http_code}' "$api/v1/me" -H "Authorization: Bearer $a_tok")" == 200 ]] || fail "A's token was revoked by another account"
L b logout >"$root/logs/b-logout.log" 2>&1 || fail "logout: $(cat "$root/logs/b-logout.log")"
grep -q "Revoked 3 token" "$root/logs/b-logout.log" || fail "logout revoked: $(cat "$root/logs/b-logout.log")"
[[ "$(curl -s -o /dev/null -w '%{http_code}' "$api/v1/credits" -H "Authorization: Bearer $b_inf")" == 401 ]] || fail "B's inference token still valid after logout"
[[ "$(curl -s -o /dev/null -w '%{http_code}' "$api/v1/me" -H "Authorization: Bearer $a_tok")" == 200 ]] || fail "logout on B revoked A's own login"
[[ ! -f "$root/b/latent0/account.json" ]] || fail "profile left after logout"
jq -n --arg code "$code" --arg uid "$a_uid" --argjson slowed "$slowed" --arg st "${statuses[*]}" \
  --argjson r404 "$race_404" --argjson r429 "$race_429" --arg starts "${starts[*]}" \
  '{ok: true, cli_flow: {user_code: $code, signed_in_as: $uid, scoped_tokens: true, profile_mode: "600"},
    protocol: {authorization_pending: true, slow_down_interval: $slowed, deny_then_access_denied: true,
               single_use: true, scoped_token_cannot_approve: true, lookup_shows_clean_name_and_ip: true,
               non_tty_approve_needs_yes: true, wrong_code_statuses: ($st | split(" ")),
               parallel_wrong_approvals: {count: 50, not_found: $r404, rate_limited: $r429},
               start_statuses: ($starts | split(" ")), logout_revokes_tokens: true, foreign_revoke_ignored: true}}' >"$out"
echo "device login e2e: OK ($out)"
