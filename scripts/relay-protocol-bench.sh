#!/usr/bin/env bash
# Measure verified secret-sharing generation through the real coordinator relay.
#
# Starts a private coordinator, N relay workers (`latent0-worker serve --relay`, one
# isolated ss-party child per session) and runs `latent0-ckks generate --verified
# --freivalds` against them. No account API, Postgres or Redis is involved, so this
# isolates protocol + relay cost from the cloud task path.
#
#   scripts/relay-protocol-bench.sh [prompt]
#
# Env: L0B_WORKERS (3), L0B_THRESHOLD (2), L0B_TOKENS (8), L0B_PORT (18800),
#      L0B_ROOT (.latent0-workers/relay-bench), L0B_REPORT (report JSON path),
#      L0B_RUNS (1: generations against the same running workers).
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
prompt="${1:-The capital of Finland is}"
workers="${L0B_WORKERS:-3}"
threshold="${L0B_THRESHOLD:-2}"
tokens="${L0B_TOKENS:-8}"
port="${L0B_PORT:-18800}"
runs="${L0B_RUNS:-1}"
root="${L0B_ROOT:-$repo/.latent0-workers/relay-bench}"
ckks="${L0B_CKKS:-$repo/target/release/latent0-ckks}"
worker_bin="${L0B_WORKER_BIN:-$repo/services/worker/target/release/latent0-worker}"
coord_bin="${L0B_COORD_BIN:-$repo/services/coordinator/target/release/latent0-coordinator}"
mkdir -p "$root"
token="$(openssl rand -hex 32)"
export LATENT0_COORDINATOR_TOKEN="$token"
api="http://127.0.0.1:$port"
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

"$coord_bin" --bind "127.0.0.1:$port" --state-file "$root/coordinator.json" >"$root/coordinator.log" 2>&1 &
pids+=($!)
for _ in $(seq 100); do curl -fs "$api/health" >/dev/null && break; sleep 0.1; done

endpoints=()
for i in $(seq 0 $((workers - 1))); do
  dir="$root/w$i"
  mkdir -p "$dir"
  [[ -f "$dir/identity" ]] || "$worker_bin" keygen "$dir/identity" >"$dir/identity.pub"
  key="$(cat "$dir/identity.pub")"
  id="bench-$i"
  url="ws://127.0.0.1:$port/v1/workers/$id/session"
  curl -fs -X POST "$api/v1/workers/register" -H "Authorization: Bearer $token" -H 'Content-Type: application/json' \
    -d "{\"worker_id\":\"$id\",\"public_key\":\"$key\",\"platform\":\"linux-x86_64\",\"capabilities\":[\"secret-sharing\",\"verified-shards\"],\"max_threads\":1,\"max_memory_bytes\":2147483648,\"max_cache_bytes\":2147483648,\"schedule\":[],\"smart_mode\":false,\"endpoint_url\":\"$url\"}" >/dev/null
  "$worker_bin" serve --relay --endpoint-url "$url" --identity "$dir/identity" --worker-executable "$ckks" \
    --party-id "$i" --worker-threads 1 --verified-worker-dir "$dir/verified" \
    --coordinator-public-key "$(cat .latent0-registry/coordinator.pub)" --operator "bench-op-$i" \
    --memory-limit-bytes 2147483648 --cache-limit-bytes 2147483648 >"$root/worker$i.log" 2>&1 &
  pids+=($!)
  endpoints+=(--worker-endpoint "$url=$key")
done
sleep 1
if [[ "${L0B_DAEMON:-0}" == 1 ]]; then
  # long-lived verified client (as the API runs it): one kernel verification, many sessions
  sock_dir="$(mktemp -d)"; chmod 700 "$sock_dir"; sock="$sock_dir/client.sock"
  coproc DAEMON { LATENT0_COORDINATOR_URL="$api" RAYON_NUM_THREADS=1 "$ckks" serve-client --socket "$sock" 2>"$root/daemon.log"; }
  pids+=($DAEMON_PID)
  daemon_start=$(date +%s.%N)
  read -r ready <&"${DAEMON[0]}"
  [[ "$ready" == READY ]] || { cat "$root/daemon.log"; exit 1; }
  echo "{\"daemon_ready_s\": $(python3 -c "print(round($(date +%s.%N)-$daemon_start,2))")}"
  for run in $(seq 1 "$runs"); do
    python3 - "$sock" "$prompt" "$tokens" "$workers" "$threshold" "${endpoints[@]}" <<'EOF2'
import json, socket, sys, time
sock, prompt, tokens, shares, threshold = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
eps = [sys.argv[i + 1] for i in range(6, len(sys.argv), 2)]
t0 = time.time()
s = socket.socket(socket.AF_UNIX); s.connect(sock)
s.sendall((json.dumps({"prompt": prompt, "max_new_tokens": tokens, "shares": shares, "threshold": threshold,
                       "worker_endpoints": eps, "stop_at_eos": False}) + "\n").encode())
first = None; text = ""; report = None
for line in s.makefile():
    ev = json.loads(line)
    if ev["type"] == "token":
        first = first or time.time() - t0; text += ev["text"]
    elif ev["type"] == "result": report = ev["report"]
    else: print(json.dumps(ev)); sys.exit(1)
d = report["stats"]; ss = d["secret_sharing"]
print(json.dumps({"request_s": round(time.time() - t0, 2), "first_text_s": round(first or 0, 2),
  "session_setup_s": round(report["session_setup_s"], 2), "freivalds_setup_s": round(ss["freivalds_setup_s"], 3),
  "load_wall_s": round(ss["load_wall_s"], 2), "prefill_wall_s": round(d["prefill_wall_s"], 2),
  "per_token_s": [round(x, 3) for x in d["per_generated_token_wall_s"]], "generated": report["generated"],
  "verified_receipts": ss["verified"]["receipts_verified"], "rejected": ss["verified"]["receipts_rejected"]}))
EOF2
  done
  exit 0
fi
sleep 1
for run in $(seq 1 "$runs"); do
  report="${L0B_REPORT:-$root/report}-$run.json"
  start=$(date +%s.%N)
  LATENT0_REPORT_PATH="$report" RAYON_NUM_THREADS=1 "$ckks" generate "$prompt" --max-new-tokens "$tokens" \
    --shares "$workers" --threshold "$threshold" --freivalds --verified --threads-per-worker 1 \
    --coordinator-url "$api" --report "${endpoints[@]}" >"$root/client-$run.log" 2>&1 || { tail -20 "$root/client-$run.log"; exit 1; }
  end=$(date +%s.%N)
  python3 - "$report" "$start" "$end" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))['stats']; s = d['secret_sharing']
per = d.get('per_generated_token_wall_s', [])
print(json.dumps({
  'process_wall_s': round(float(sys.argv[3]) - float(sys.argv[2]), 2),
  'wall_s': round(d['wall_s'], 2), 'freivalds_setup_s': round(s['freivalds_setup_s'], 2),
  'load_wall_s': round(s['load_wall_s'], 2), 'prefill_wall_s': round(d['prefill_wall_s'], 2),
  'per_token_s': [round(x, 3) for x in per], 'rounds': s['rounds'],
  'party_compute_max_s': round(s['party_compute_max_s'], 2),
  'generated': json.load(open(sys.argv[1])).get('generated')}))
EOF
done
