#!/usr/bin/env bash
# Product-path decoding benchmark on the local stack with the single `latent0` binary.
#
# Topology (one host): PostgreSQL + Redis, coordinator (+ optional netem proxy in front of it),
# account API, L0P_CONTRIBUTORS network-pool contributors (`latent0 contribute`, one account
# each), and a paying client (`latent0 run`, credits granted). Every session is the real
# verified protocol: Shamir t=2/n=3, Freivalds on every outsourced map, signed receipts.
#
# For every config × prompt it runs `latent0 run --report` and records the client's report.
# Configs (env per run): base (no draft), spec (exact speculative, local draft), cascade:<m>
# (EXPERIMENTAL lossy). Exact configs must reproduce the base output token for token.
#
# Env: L0P_ROOT, L0P_MODEL (SmolLM2-360M), L0P_DRAFT (SmolLM2-135M), L0P_K (3), L0P_TOKENS (64),
# L0P_DELAY_MS (one-way proxy delay per hop; one protocol round pays 4×: 12.5 => 50 ms RTT;
# unset = loopback), L0P_CONFIGS ("base spec cascade:0.5"), L0P_REPEATS (2),
# L0P_OUT (results/product_bench/<tag>.json), L0P_THREADS (1 per contributor).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
# the client commands read the signed registry from here (never from the working directory by default)
export LATENT0_REGISTRY_DIR="${LATENT0_REGISTRY_DIR:-$repo/.latent0-registry}"
root="${L0P_ROOT:-$repo/.latent0-workers/bench-product}"
coord_port="${L0P_COORD_PORT:-18988}"
api_port="${L0P_API_PORT:-18989}"
model="${L0P_MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
draft="${L0P_DRAFT:-HuggingFaceTB/SmolLM2-135M-Instruct}"
k="${L0P_K:-3}"
tokens="${L0P_TOKENS:-64}"
ncontrib="${L0P_CONTRIBUTORS:-3}"
repeats="${L0P_REPEATS:-2}"
configs=(${L0P_CONFIGS:-base spec cascade:0.5})
tag="${L0P_TAG:-$(basename "$model")-rtt${L0P_DELAY_MS:-0}}"
out="${L0P_OUT:-$repo/results/product_bench/$tag.json}"
export DATABASE_URL="${DATABASE_URL:-postgres://latent0:latent0-local-dev@127.0.0.1:5432/latent0}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/}"
mkdir -p "$root/logs" "$root/runs" "$(dirname "$out")"
chmod 700 "$root"
rm -rf "$root"/runs/*
[[ -f "$root/coordinator.token" ]] || (umask 077; openssl rand -hex 32 > "$root/coordinator.token")
[[ -f "$root/ticket.key" ]] || (umask 077; openssl rand -hex 32 > "$root/ticket.key")
master="$(cat "$root/coordinator.token")"; ticket_key="$(cat "$root/ticket.key")"
pids=()
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
  sleep 1
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done
  return "$status"
}
trap cleanup EXIT INT TERM
psql_q() { docker compose exec -T postgres psql -U latent0 -d latent0 -Atc "$1"; }
avail_mib() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }

docker compose up -d postgres redis >/dev/null
for _ in $(seq 60); do docker compose exec -T postgres pg_isready -U latent0 >/dev/null 2>&1 && break; sleep 1; done
LATENT0_RELAY_TICKET_KEY="$ticket_key" ./latent0-coordinator --bind "127.0.0.1:$coord_port" --token "$master" \
  --state-file "$root/coordinator.json" >"$root/logs/coordinator.log" 2>&1 &
pids+=($!)
coord_url="http://127.0.0.1:$coord_port"
if [[ -n "${L0P_DELAY_MS:-}" ]]; then
  pport=$((coord_port + 1000))
  target/release/latent0-netem-proxy --listen "127.0.0.1:$pport" --upstream "127.0.0.1:$coord_port" --delay-ms "$L0P_DELAY_MS" \
    >"$root/logs/netem.log" 2>&1 &
  pids+=($!)
  coord_url="http://127.0.0.1:$pport"
fi
LATENT0_RELAY_TICKET_KEY="$ticket_key" LATENT0_COORDINATOR_TOKEN="$master" LATENT0_COORDINATOR_URL="$coord_url" \
  LATENT0_API_MODELS="$model" ./latent0-api --bind "127.0.0.1:$api_port" >"$root/logs/api.log" 2>&1 &
pids+=($!)
for _ in $(seq 100); do curl -fs "http://127.0.0.1:$coord_port/health" >/dev/null && curl -fs "http://127.0.0.1:$api_port/health" >/dev/null && break; sleep 0.2; done
export LATENT0_API_URL="http://127.0.0.1:$api_port" LATENT0_COORDINATOR_URL="$coord_url"
unset LATENT0_COORDINATOR_TOKEN
actor() { echo "$root/$1"; }
for a in client $(seq -f "c%g" 1 "$ncontrib"); do
  mkdir -p "$(actor "$a")"; chmod 700 "$(actor "$a")"
  [[ -f "$(actor "$a")/latent0/account.json" ]] || XDG_CONFIG_HOME="$(actor "$a")" ./latent0 signup >"$root/logs/signup-$a.log" 2>&1
done
client_uid="$(jq -er .user_id "$(actor client)/latent0/account.json")"
psql_q "INSERT INTO credit_ledger(user_id,kind,amount,note) VALUES('$client_uid','grant',100000,'benchmark')" >/dev/null
contrib_uids=()
# region experiment: the last L0P_FAR contributors are "far" (their relay crosses a proxy with
# L0P_FAR_DELAY_MS one-way delay per hop, both directions), the others "near"
far="${L0P_FAR:-0}"
if (( far > 0 )); then
  fport=$((coord_port + 2000))
  target/release/latent0-netem-proxy --listen "127.0.0.1:$fport" --upstream "127.0.0.1:$coord_port" --delay-ms "${L0P_FAR_DELAY_MS:-12.5}" \
    >"$root/logs/netem-far.log" 2>&1 &
  pids+=($!)
fi
for i in $(seq 1 "$ncontrib"); do
  contrib_uids+=("'$(jq -er .user_id "$(actor "c$i")/latent0/account.json")'")
  cenv=()
  if (( far > 0 )); then
    if (( i > ncontrib - far )); then cenv=(LATENT0_REGION=far LATENT0_TEST_RELAY_VIA="http://127.0.0.1:$fport"); else cenv=(LATENT0_REGION=near); fi
  fi
  env "${cenv[@]}" XDG_CONFIG_HOME="$(actor "c$i")" ./latent0 contribute --name "bench-c$i" --threads "${L0P_THREADS:-1}" \
    --memory-mib "${L0P_MEM_MIB:-2048}" --cache-mib "${L0P_CACHE_MIB:-4096}" >"$root/logs/c$i.log" 2>&1 &
  pids+=($!)
done
uids="$(IFS=,; echo "${contrib_uids[*]}")"
for _ in $(seq 90); do
  n="$(psql_q "SELECT count(*) FROM workers WHERE capabilities ? 'pool:network' AND last_seen_at > now() - interval '20 seconds' AND user_id IN ($uids)")"
  (( n >= ncontrib )) && break; sleep 1
done
echo "contributors online: $n/$ncontrib (RAM available $(avail_mib) MiB)"

if [[ -n "${L0P_PROMPTS:-}" ]]; then IFS='|' read -r -a prompts <<<"$L0P_PROMPTS"; else
prompts=("Write a Python function that returns the factorial of n." "If a train travels 60 km in 45 minutes, what is its speed in km/h? Think step by step." "Explain photosynthesis in two sentences.")
fi
# determinism across configs: always fused prefill, LM head on the client (tied embeddings)
export LATENT0_PREFILL_PLAIN_MIN=0 LATENT0_CLIENT_LM_HEAD=1
# warm-up (workers fetch and verify their shards once; not measured)
XDG_CONFIG_HOME="$(actor client)" ./latent0 run "Hello" --model "$model" --max-tokens 4 >/dev/null 2>"$root/logs/warmup.log" || { echo "warm-up failed:" >&2; tail -5 "$root/logs/warmup.log" >&2; exit 1; }
for rep in $(seq 1 "$repeats"); do
  for cfg in "${configs[@]}"; do
    for pi in "${!prompts[@]}"; do
      (( $(avail_mib) > 1500 )) || { echo "memory guard: only $(avail_mib) MiB available, stopping" >&2; exit 1; }
      envs=()
      case "$cfg" in
        base) envs=(LATENT0_DRAFT_MODEL=off) ;;  # `latent0 run` defaults to --draft auto
        spec) envs=(LATENT0_DRAFT_MODEL="$draft" LATENT0_DRAFT_K="$k") ;;
        cascade:*) envs=(LATENT0_DRAFT_MODEL="$draft" LATENT0_DRAFT_K="$k" LATENT0_CASCADE_MARGIN="${cfg#cascade:}") ;;
        slices:*) envs=(LATENT0_SLICES="${cfg#slices:}") ;;
        k:*) envs=(LATENT0_DRAFT_MODEL="$draft" LATENT0_DRAFT_K="${cfg#k:}") ;;
        adaptive) envs=(LATENT0_DRAFT_MODEL="$draft") ;;
        region:*) envs=(LATENT0_REGION="${cfg#region:}") ;;
        chat|chat-nocache)
          d="$root/runs/${cfg}-p$pi-r$rep"; rm -rf "$d"
          ce=(); [[ $cfg == chat-nocache ]] && ce=(LATENT0_PREFIX_CACHE_MB=0)
          printf '%s\n' "Hi, who are you?" "Tell me one fact about the sea." "And one about mountains." | \
            env "${ce[@]}" XDG_CONFIG_HOME="$(actor client)" ./latent0 chat --model "$model" --max-tokens "$tokens" --report-dir "$d" \
            >/dev/null 2>>"$root/logs/client-$cfg.log" || echo "chat failed: $cfg" >&2
          for t in "$d"/turn*.json; do echo "$cfg $(basename "$t"): prefill $(jq -r '.report.stats.prefill_wall_s' "$t") s, reused $(jq -r '.report.prefix_tokens_reused' "$t") of $(jq -r '.prompt_tokens' "$t") tokens"; done
          continue ;;
      esac
      f="$root/runs/${cfg//:/_}-p$pi-r$rep.json"
      img=()
      [[ -n "${L0P_IMAGE:-}" ]] && img=(--image "$L0P_IMAGE")
      env "${envs[@]}" XDG_CONFIG_HOME="$(actor client)" ./latent0 run "${prompts[$pi]}" --model "$model" "${img[@]}" \
        --max-tokens "$tokens" --report "$f" >/dev/null 2>>"$root/logs/client-$cfg.log" || echo "run failed: $cfg p$pi r$rep" >&2
      echo "$cfg p$pi r$rep: $(jq -r '"\(.completion_tokens) tokens, decode \(.report.stats.per_generated_token_wall_s | add // 0 | . * 1000 | round / 1000) s, passes \(.report.decode.passes)"' "$f" 2>/dev/null)"
    done
  done
done
python3 - "$root/runs" "$out" "$model" "$draft" "$k" "${L0P_DELAY_MS:-0}" "$tokens" <<'PY'
import json, os, sys, statistics as st
runs, out, model, draft, k, delay, tokens = sys.argv[1:8]
rows = []
for f in sorted(os.listdir(runs)):
    if not f.endswith(".json"):
        continue
    d = json.load(open(os.path.join(runs, f)))
    cfg, p, r = f[:-5].rsplit("-", 2)
    s = d["report"]["stats"]; v = s.get("secret_sharing", {}).get("verified", {}) or {}
    dec = sum(s.get("per_generated_token_wall_s") or [0])
    rows.append({"config": cfg, "prompt": int(p[1:]), "repeat": int(r[1:]), "completion_tokens": d["completion_tokens"],
                 "prefill_s": s.get("prefill_wall_s"), "decode_s": dec, "s_per_token": dec / max(1, d["completion_tokens"]),
                 "session_wall_s": d["wall_s"], "rounds": s.get("round_trips"), "passes": d["report"]["decode"]["passes"],
                 "accepted": d["report"]["decode"]["accepted"], "cascade_overrides": d["report"]["decode"].get("cascade_overrides", 0),
                 "receipts_verified": v.get("receipts_verified"), "receipts_rejected": v.get("receipts_rejected"),
                 "text": d["text"], "bytes_up": s.get("bytes_up"), "bytes_down": s.get("bytes_down")})
base = {(x["prompt"], x["repeat"]): x["text"] for x in rows if x["config"] in ("base", "region_near") }
summary = {}
for cfg in sorted({x["config"] for x in rows}):
    xs = [x for x in rows if x["config"] == cfg]
    same = [x["text"] == base.get((x["prompt"], x["repeat"])) for x in xs if (x["prompt"], x["repeat"]) in base]
    summary[cfg] = {"runs": len(xs), "median_s_per_token": st.median(x["s_per_token"] for x in xs),
                    "mean_s_per_token": st.mean(x["s_per_token"] for x in xs),
                    "median_prefill_s": st.median(x["prefill_s"] for x in xs),
                    "identical_to_base": f"{sum(same)}/{len(same)}", "receipts_rejected": sum(x["receipts_rejected"] or 0 for x in xs),
                    "passes": sum(x["passes"] for x in xs), "tokens": sum(x["completion_tokens"] for x in xs)}
b = (summary.get("base") or summary.get("region_near") or {}).get("median_s_per_token")
for c in summary.values():
    c["speedup_vs_base"] = (b / c["median_s_per_token"]) if b else None
json.dump({"model": model, "draft": draft, "k": int(k), "one_way_delay_ms_per_hop": float(delay), "round_rtt_ms": 4 * float(delay),
           "max_tokens": int(tokens), "topology": "1 host: 3 pool contributors (1 thread each), client, coordinator, API; Shamir t=2/n=3, Freivalds, receipts",
           "summary": summary, "runs": rows}, open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
PY
echo "wrote $out"
