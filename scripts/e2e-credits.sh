#!/usr/bin/env bash
# End-to-end test of the credits economy on the local stack, with the single `latent0` binary.
#
#   PostgreSQL + Redis (docker compose), coordinator + account API with relay tickets,
#   three contributor accounts (`latent0 contribute`), one paying account that generates demand
#   (`latent0 run`), and a requester with 0 credits running
#       latent0 run "Explain quantum computing" --contribute --max-wait 10m
#   which contributes until verified work has earned enough credits, then runs its prompt.
#
# CLI processes never see the coordinator master token: contributors and clients authenticate
# relays with API-minted tickets. Every session is verified (Freivalds + signed receipts).
#
# Env: L0C_ROOT (.latent0-workers/e2e-credits), L0C_COORD_PORT (18888), L0C_API_PORT (18889),
# L0C_MAX_TOKENS (32), L0C_GRANT (400 credits for the payer), L0C_THREADS (1),
# L0C_OUT (results/overnight_runs/credits-e2e.json).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
# the client commands read the signed registry from here (never from the working directory by default)
export LATENT0_REGISTRY_DIR="${LATENT0_REGISTRY_DIR:-$repo/.latent0-registry}"
root="${L0C_ROOT:-$repo/.latent0-workers/e2e-credits}"
coord_port="${L0C_COORD_PORT:-18888}"
api_port="${L0C_API_PORT:-18889}"
max_tokens="${L0C_MAX_TOKENS:-32}"
out="${L0C_OUT:-$repo/results/overnight_runs/credits-e2e.json}"
export DATABASE_URL="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/}"
mkdir -p "$root/logs"
chmod 700 "$root"
[[ -f "$root/coordinator.token" ]] || (umask 077; openssl rand -hex 32 > "$root/coordinator.token")
[[ -f "$root/ticket.key" ]] || (umask 077; openssl rand -hex 32 > "$root/ticket.key")
master="$(cat "$root/coordinator.token")"
ticket_key="$(cat "$root/ticket.key")"
pids=()
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
  sleep 1
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done
  echo "credits stack stopped (logs in $root/logs)"
  return "$status"
}
trap cleanup EXIT INT TERM
ms() { date +%s%3N; }
psql_q() { docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "$1"; }

docker compose up -d postgres redis >/dev/null
for _ in $(seq 60); do docker compose exec -T postgres pg_isready -U latent0 >/dev/null 2>&1 && break; sleep 1; done

LATENT0_RELAY_TICKET_KEY="$ticket_key" ./latent0-coordinator --bind "127.0.0.1:$coord_port" --token "$master" \
  --state-file "$root/coordinator.json" >"$root/logs/coordinator.log" 2>&1 &
pids+=($!)
# exploration share raised so the 0-credit requester's worker gets work within the run
reputation="${L0C_REPUTATION:-}"; [[ -n "$reputation" ]] || reputation='{"explore_percent":50}'
LATENT0_RELAY_TICKET_KEY="$ticket_key" LATENT0_COORDINATOR_TOKEN="$master" LATENT0_SIGNUP_GRANT_CREDITS=0 \
  LATENT0_REPUTATION="$reputation" LATENT0_SETTLE_GRACE_S="${L0C_SETTLE_GRACE_S:-10}" \
  LATENT0_COORDINATOR_URL="http://127.0.0.1:$coord_port" \
  ./latent0-api --bind "127.0.0.1:$api_port" >"$root/logs/api.log" 2>&1 &
pids+=($!)
for _ in $(seq 100); do curl -fs "http://127.0.0.1:$coord_port/health" >/dev/null && curl -fs "http://127.0.0.1:$api_port/health" >/dev/null && break; sleep 0.2; done

export LATENT0_API_URL="http://127.0.0.1:$api_port"
export LATENT0_COORDINATOR_URL="http://127.0.0.1:$coord_port"
unset LATENT0_COORDINATOR_TOKEN
actor() { echo "$root/$1"; }
for a in contrib1 contrib2 contrib3 payer requester; do
  mkdir -p "$(actor $a)"; chmod 700 "$(actor $a)"
  [[ -f "$(actor $a)/latent0/account.json" ]] || XDG_CONFIG_HOME="$(actor $a)" ./latent0 auth signup --api-url "$LATENT0_API_URL" >"$root/logs/signup-$a.log" 2>&1
done
uid() { jq -er '.user_id' "$(actor "$1")/latent0/account.json"; }
tok() { jq -er '.api_tokens[0]' "$(actor "$1")/latent0/account.json"; }
ckey() { jq -er '.contributor_tokens[0]' "$(actor "$1")/latent0/account.json"; }
users="'$(uid contrib1)','$(uid contrib2)','$(uid contrib3)','$(uid payer)','$(uid requester)'"
# the payer buys credits (an operator grant stands in for a purchase); everyone else starts at 0
psql_q "DELETE FROM credit_ledger WHERE user_id IN ($users)" >/dev/null
psql_q "DELETE FROM inference_sessions WHERE user_id IN ($users)" >/dev/null
psql_q "INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES('$(uid payer)','grant',${L0C_GRANT:-400},'e2e purchase stand-in')" >/dev/null

for a in contrib1 contrib2 contrib3; do
  XDG_CONFIG_HOME="$(actor $a)" LATENT0_CONTRIBUTE_KEY="$(ckey $a)" ./latent0 contribute --name "$a" --threads "${L0C_THREADS:-1}" --memory-mib 1024 --cache-mib 1024 \
    >"$root/logs/$a.log" 2>&1 &
  pids+=($!)
done
for _ in $(seq 60); do
  n="$(psql_q "SELECT count(*) FROM workers WHERE capabilities ? 'pool:network' AND last_seen_at > now() - interval '20 seconds' AND user_id IN ('$(uid contrib1)','$(uid contrib2)','$(uid contrib3)')")"
  (( n >= 3 )) && break; sleep 1
done
echo "network contributors online: $n"

t_start="$(ms)"
echo "requester starts at $t_start" >"$root/logs/timeline.log"
XDG_CONFIG_HOME="$(actor requester)" LATENT0_CONTRIBUTE_KEY="$(ckey requester)" LATENT0_API_TOKEN="$(tok requester)" ./latent0 run "Explain quantum computing in one sentence." --contribute \
  --contribute-name "requester-laptop" --max-tokens "$max_tokens" --max-wait 10m --stats \
  >"$root/logs/requester.out" 2>"$root/logs/requester.log" &
req_pid=$!
pids+=($req_pid)

# demand: the payer runs prompts while the requester is still earning (its contributor is in the pool)
payer_runs=0
prompts=("Name three primary colors." "What is the capital of France?" "Count from one to five." "Say hello in Spanish." "What is two plus two?")
while kill -0 "$req_pid" 2>/dev/null && ! grep -q "Running privately" "$root/logs/requester.log"; do
  p="${prompts[$((payer_runs % ${#prompts[@]}))]}"
  if XDG_CONFIG_HOME="$(actor payer)" ./latent0 run --token "$(tok payer)" "$p" --max-tokens "$max_tokens" >>"$root/logs/payer.out" 2>>"$root/logs/payer.log"; then
    payer_runs=$((payer_runs + 1))
    echo "payer run $payer_runs done at $(ms)" >>"$root/logs/timeline.log"
  else
    sleep 2
  fi
  (( payer_runs < 40 )) || break
done
wait "$req_pid" || true
t_end="$(ms)"
echo "requester finished at $t_end" >>"$root/logs/timeline.log"
# settlements become final after the attestation grace period
for _ in $(seq 60); do
  pending="$(psql_q "SELECT count(*) FROM inference_sessions WHERE state='settling'")"
  (( pending == 0 )) && break; sleep 1
done

bal() { XDG_CONFIG_HOME="$(actor "$1")" ./latent0 balance --token "$(tok "$1")" 2>/dev/null | sed -n 's/^Available: \([-0-9]*\).*/\1/p'; }
ledger="$(psql_q "SELECT json_agg(json_build_object('user',CASE user_id WHEN '$(uid contrib1)' THEN 'contrib1' WHEN '$(uid contrib2)' THEN 'contrib2' WHEN '$(uid contrib3)' THEN 'contrib3' WHEN '$(uid payer)' THEN 'payer' WHEN '$(uid requester)' THEN 'requester' END,'kind',kind,'amount',amount,'note',note,'at',created_at) ORDER BY id) FROM credit_ledger WHERE user_id IN ($users)")"
sessions="$(psql_q "SELECT json_agg(json_build_object('user',CASE user_id WHEN '$(uid payer)' THEN 'payer' WHEN '$(uid requester)' THEN 'requester' ELSE 'other' END,'state',state,'reserved',reserved,'charged',charged,'prompt_tokens',prompt_tokens,'completion_tokens',completion_tokens,'outcome',outcome,'attested',(SELECT json_agg(json_build_object('worker',r.worker_id,'replies',r.replies)) FROM worker_job_reports r WHERE r.job_id=s.job_id)) ORDER BY created_at) FROM inference_sessions s WHERE user_id IN ('$(uid payer)','$(uid requester)')")"
jq -n --arg answer "$(cat "$root/logs/requester.out")" --rawfile log "$root/logs/requester.log" \
  --argjson ledger "${ledger:-null}" --argjson sessions "${sessions:-null}" \
  --argjson t0 "$t_start" --argjson t1 "$t_end" --argjson payer_runs "$payer_runs" \
  --arg b_req "$(bal requester)" --arg b_c1 "$(bal contrib1)" --arg b_c2 "$(bal contrib2)" --arg b_c3 "$(bal contrib3)" --arg b_payer "$(bal payer)" \
  '{requester_wall_s: (($t1 - $t0) / 1000), payer_runs: $payer_runs, requester_answer: $answer, requester_log: $log,
    balances: {requester: $b_req, contrib1: $b_c1, contrib2: $b_c2, contrib3: $b_c3, payer: $b_payer}, ledger: $ledger, sessions: $sessions}' >"$out"
echo "wrote $out"
grep -q "✓ Complete" "$root/logs/requester.log" || { echo "requester did not complete" >&2; tail -20 "$root/logs/requester.log" >&2; exit 1; }
echo "requester completed: $(tr '\n' ' ' <"$root/logs/requester.out")"
# anchor bonus: in aggregate, anchor-party workers earn more per verified reply than seed-party
# workers (LATENT0_ANCHOR_BONUS_PCT, default 25), out of the same pool (per settlement, rounding of
# tiny pools can hand a seed worker the last credit, so the check is on the totals)
bonus="$(psql_q "SELECT json_build_object('settlements', count(DISTINCT COALESCE(task_id, session_id)),
  'anchor_rate', sum(amount) FILTER (WHERE note LIKE '%, anchor%')::float8 / NULLIF(sum(substring(note from '^([0-9]+) verified')::float8) FILTER (WHERE note LIKE '%, anchor%'),0),
  'seed_rate', sum(amount) FILTER (WHERE note NOT LIKE '%, anchor%')::float8 / NULLIF(sum(substring(note from '^([0-9]+) verified')::float8) FILTER (WHERE note NOT LIKE '%, anchor%'),0))
  FROM credit_ledger WHERE kind='earn' AND user_id IN ($users) AND note ~ '^[0-9]+ verified'")"
echo "anchor bonus: $bonus"
echo "$bonus" | jq -e '.anchor_rate != null and .seed_rate != null and .anchor_rate > .seed_rate' >/dev/null || { echo "anchor workers did not earn more per reply" >&2; exit 1; }
