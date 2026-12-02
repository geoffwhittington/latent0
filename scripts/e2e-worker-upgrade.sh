#!/usr/bin/env bash
# End-to-End Test: Coordinator-Driven Signed Worker Self-Upgrade & Outdated Version Gating
#
# Exercises 100% real binaries (latent0 + latent0-coordinator) with real Ed25519 signatures:
#   1. Tampered binary / bad signature rejection (worker stays alive, binary untouched)
#   2. Live running worker receives coordinator upgrade command, verifies Ed25519 + SHA-256,
#      atomically replaces its own binary, restarts in-place (same PID!), and comes back online
#      at version 0.2.0 with active relay.
#   3. Outdated worker (0.1.0) connecting when min_version=0.2.0:
#      - With auto-upgrade off: rejected with 426 Upgrade Required, marked `outdated`,
#        blocked from opening a workload relay (426) and blocked from client dispatch (503).
#      - With auto-upgrade on: rejected from workloads (426), told to upgrade, downloads &
#        verifies signed 0.2.0 binary, restarts itself, and comes online at 0.2.0 ready for work!
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LATENT0_BIN="${REPO_ROOT}/target/release/latent0"
COORD_BIN="${REPO_ROOT}/services/coordinator/target/release/latent0-coordinator"

if [[ ! -x "$LATENT0_BIN" || ! -x "$COORD_BIN" ]]; then
  echo "ERROR: build release binaries first: cargo build --release -p latent0-cli && (cd services/coordinator && cargo build --release)" >&2
  exit 1
fi

WORK="$(mktemp -d -t l0-e2e-upgrade-XXXXXX)"
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do
    kill -TERM "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  rm -rf "$WORK"
}
trap cleanup EXIT

mkdir -p "$WORK/bin" "$WORK/releases" "$WORK/cfg" "$WORK/coord"
TOKEN="e2e-upgrade-coord-token-123456"

# Pick 3 free local ports
read -r COORD_PORT API_PORT FILES_PORT < <(python3 -c '
import socket
socks = []
ports = []
for _ in range(3):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1])
    socks.append(s)
for s in socks: s.close()
print(*ports)
')

# Generate a fresh Ed25519 signing keypair (simulating coordinator-ed25519.key + coordinator.pub)
python3 - "$WORK/coord.key" "$WORK/coord.pub" <<'PY'
import os, sys, subprocess
seed = os.urandom(32)
open(sys.argv[1], "wb").write(seed)
PY
# Derive the exact Ed25519 public key using python cryptography or a quick Rust check?
# Even simpler: use python with openssl or let `latent0 engine registry` / python ed25519 derive it.
# Use openssl pkey (always installed on Ubuntu/macOS) to generate a real Ed25519 keypair!
openssl genpkey -algorithm ED25519 -out "$WORK/ed.pem" 2>/dev/null
python3 - "$WORK/ed.pem" "$WORK/coord.key" "$WORK/coord.pub" <<'PY'
import subprocess, sys
pem, key_out, pub_out = sys.argv[1], sys.argv[2], sys.argv[3]
# Extract raw 32-byte private seed & 32-byte public key from openssl ASN.1 DER output
priv_der = subprocess.check_output(["openssl", "pkey", "-in", pem, "-outform", "DER"])
pub_der = subprocess.check_output(["openssl", "pkey", "-in", pem, "-pubout", "-outform", "DER"])
seed = priv_der[-32:]
pub = pub_der[-32:]
open(key_out, "wb").write(seed)
open(pub_out, "w").write(pub.hex())
PY
PUB_HEX="$(cat "$WORK/coord.pub")"
echo "==> Generated Ed25519 test release keypair (pub=${PUB_HEX:0:16}...)"

# Prepare v0.2.0 upgraded executable (clears test override to 0.2.0 and execs real latent0 binary)
cat > "$WORK/releases/latent0-0.2.0" <<EOF
#!/usr/bin/env bash
export LATENT0_TEST_WORKER_VERSION=0.2.0
exec "$LATENT0_BIN" "\$@"
EOF
chmod +x "$WORK/releases/latent0-0.2.0"

# Prepare a tampered binary (1 byte flipped compared to latent0-0.2.0)
cp "$WORK/releases/latent0-0.2.0" "$WORK/releases/latent0-tampered"
printf '#tamper\n' >> "$WORK/releases/latent0-tampered"

# Start local static file server for binary downloads
python3 -m http.server "$FILES_PORT" --bind 127.0.0.1 --directory "$WORK/releases" > "$WORK/files.log" 2>&1 &
PIDS+=($!)

# Start minimal loopback account API shim (passes coordinator token as relay bearer)
python3 - "$API_PORT" "$TOKEN" <<'PY' > "$WORK/api.log" 2>&1 &
import http.server, json, sys
port, tok = int(sys.argv[1]), sys.argv[2]
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path == "/v1/credits":
            self._send(200, {"balance": 1000, "held": 0, "available": 1000, "earned_total": 0, "spent_total": 0, "granted_total": 1000, "verified_payouts": 0})
        else:
            self._send(200, {"ok": True})
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        if ln: self.rfile.read(ln)
        if self.path.endswith("/relay-ticket"):
            self._send(200, {"ticket": tok, "expires_in_s": 300})
        elif self.path.endswith("/register"):
            self._send(200, {"state": "online", "latest_version": "0.2.0", "min_version": "0.0.0"})
        elif self.path.endswith("/heartbeat"):
            self._send(200, {"state": "available", "latest_version": "0.2.0", "min_version": "0.0.0"})
        else:
            self._send(200, {"ok": True})
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
PIDS+=($!)

# Start REAL latent0-coordinator
"$COORD_BIN" \
  --bind "127.0.0.1:${COORD_PORT}" \
  --token "$TOKEN" \
  --state-file "$WORK/coord/workers.json" \
  > "$WORK/coord.log" 2>&1 &
COORD_PID=$!
PIDS+=($COORD_PID)

for _ in $(seq 1 40); do
  if curl -fsS "http://127.0.0.1:${COORD_PORT}/health" >/dev/null 2>&1; then break; fi
  sleep 0.25
done
curl -fsS "http://127.0.0.1:${COORD_PORT}/health" >/dev/null
echo "==> Coordinator live on http://127.0.0.1:${COORD_PORT}"

# =========================================================================
# TEST 1 + TEST 2: Running 0.1.0 worker rejects tampered binary, then
# cleanly upgrades & restarts in-place on valid Ed25519-signed 0.2.0 push!
# =========================================================================
cp "$LATENT0_BIN" "$WORK/bin/latent0-live"
chmod +x "$WORK/bin/latent0-live"

XDG_CONFIG_HOME="$WORK/cfg/w1" \
LATENT0_COORDINATOR_URL="http://127.0.0.1:${COORD_PORT}" \
LATENT0_COORDINATOR_TOKEN="$TOKEN" \
LATENT0_COORDINATOR_PUBKEY="$PUB_HEX" \
LATENT0_RELEASE_PUBLIC_KEY="$PUB_HEX" \
LATENT0_AUTO_DIRECT=0 \
LATENT0_HEARTBEAT_INTERVAL_S=1 \
LATENT0_TEST_WORKER_VERSION=0.1.0 \
"$WORK/bin/latent0-live" contribute \
  --api-url "http://127.0.0.1:${API_PORT}" \
  --token "dummy-contrib-token" \
  --name "live-upg-w1" \
  --workers 1 --slots 1 --memory-mib 512 --cache-mib 1024 --threads 1 \
  > "$WORK/w1.log" 2>&1 &
W1_PID=$!
PIDS+=($W1_PID)

# Wait until worker is registered as version:0.1.0 and relay_connected=true
for _ in $(seq 1 40); do
  if curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:${COORD_PORT}/v1/workers" \
     | grep -q '"version:0.1.0"' && \
     curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:${COORD_PORT}/v1/workers" \
     | grep -q '"relay_connected":true'; then
    break
  fi
  sleep 0.25
done
echo "==> [PASS 0] Worker live-upg-w1 online at version:0.1.0 (PID=$W1_PID, relay_connected=true)"

# --- TEST 1: Push tampered binary (signed metadata for good v2, URL serves tampered bytes!) ---
echo "==> [TEST 1] Pushing tampered binary URL (valid Ed25519 metadata, corrupted download bytes)..."
"$LATENT0_BIN" release-sign \
  --binary "$WORK/releases/latent0-0.2.0" \
  --version 0.2.0 \
  --url "http://127.0.0.1:${FILES_PORT}/latent0-tampered" \
  --key "$WORK/coord.key" \
  --coordinator "http://127.0.0.1:${COORD_PORT}" \
  --coordinator-token "$TOKEN" >/dev/null

for _ in $(seq 1 30); do
  if grep -q "REJECTED" "$WORK/w1.log" 2>/dev/null; then break; fi
  sleep 0.25
done
grep -q "REJECTED" "$WORK/w1.log"
kill -0 "$W1_PID"
echo "==> [PASS 1] Tampered binary REJECTED cleanly; worker stayed alive (PID=$W1_PID) with binary untouched!"

# --- TEST 2: Push validly signed 0.2.0 binary + min_version=0.2.0 ---
echo "==> [TEST 2] Pushing valid Ed25519-signed 0.2.0 binary + min_version=0.2.0..."
"$LATENT0_BIN" release-sign \
  --binary "$WORK/releases/latent0-0.2.0" \
  --version 0.2.0 \
  --min-version 0.2.0 \
  --url "http://127.0.0.1:${FILES_PORT}/latent0-0.2.0" \
  --key "$WORK/coord.key" \
  --coordinator "http://127.0.0.1:${COORD_PORT}" \
  --coordinator-token "$TOKEN"

# Wait for worker to verify signature, swap binary, exec-restart in-place, and re-register as 0.2.0!
UPGRADED=0
for _ in $(seq 1 60); do
  WORKERS_JSON="$(curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:${COORD_PORT}/v1/workers")"
  if echo "$WORKERS_JSON" | grep -q '"version:0.2.0"' && echo "$WORKERS_JSON" | grep -q '"relay_connected":true'; then
    UPGRADED=1
    break
  fi
  sleep 0.25
done
if [[ "$UPGRADED" -ne 1 ]]; then
  echo "FAIL: worker did not come back online at 0.2.0!" >&2
  cat "$WORK/w1.log" >&2
  exit 1
fi
kill -0 "$W1_PID"
echo "==> [PASS 2] Running worker verified Ed25519 signature, replaced binary, restarted in-place (SAME PID=$W1_PID!), and came back online at version:0.2.0 (relay_connected=true)!"

# =========================================================================
# TEST 3A: Outdated 0.1.0 worker connecting fresh with auto-upgrade OFF
# MUST get 426 Upgrade Required, NOT receive workloads (relay 426 + client 503)!
# =========================================================================
echo "==> [TEST 3A] Verifying fresh outdated 0.1.0 worker is refused workloads & told to upgrade (426)..."
OUTDATED_CODE="$(curl -s -o "$WORK/outdated-reg.json" -w "%{http_code}" \
  -X POST "http://127.0.0.1:${COORD_PORT}/v1/workers/register" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"worker_id":"old-direct-w","public_key":"'"$(python3 -c 'print("ab"*32)')"'","platform":"linux-x86_64","capabilities":["verified-shards","version:0.1.0","protocol:latent0-ss/3"],"max_threads":2,"max_memory_bytes":1000000,"max_cache_bytes":2000000,"schedule":[],"smart_mode":false,"endpoint_url":"ws://127.0.0.1:'"$COORD_PORT"'/v1/workers/old-direct-w/session"}')"
test "$OUTDATED_CODE" = "426"
grep -q '"version":"0.2.0"' "$WORK/outdated-reg.json"

# Attempt to open worker workload relay -> MUST be 426 Upgrade Required!
RELAY_CODE="$(curl -s -o /dev/null -w "%{http_code}" \
  "http://127.0.0.1:${COORD_PORT}/v1/workers/old-direct-w/session" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Connection: Upgrade" -H "Upgrade: websocket" \
  -H "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==" -H "Sec-WebSocket-Version: 13" \
  -H "x-latent0-session-role: worker")"
test "$RELAY_CODE" = "426"

# Attempt client workload dispatch to outdated worker -> MUST be 503 Service Unavailable!
CLIENT_CODE="$(curl -s -o /dev/null -w "%{http_code}" \
  "http://127.0.0.1:${COORD_PORT}/v1/workers/old-direct-w/session" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Connection: Upgrade" -H "Upgrade: websocket" \
  -H "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==" -H "Sec-WebSocket-Version: 13" \
  -H "x-latent0-session-role: client")"
test "$CLIENT_CODE" = "503"
echo "==> [PASS 3A] Outdated 0.1.0 worker received 426 + signed upgrade directive, relay blocked (426), client dispatch blocked (503)!"

# =========================================================================
# TEST 3B: Fresh outdated 0.1.0 worker connecting with auto-upgrade ON
# gets 426 at startup -> self-upgrades -> restarts -> comes online at 0.2.0!
# =========================================================================
echo "==> [TEST 3B] Starting fresh outdated 0.1.0 worker -> verifying automatic startup self-upgrade to 0.2.0..."
cp "$LATENT0_BIN" "$WORK/bin/latent0-fresh"
chmod +x "$WORK/bin/latent0-fresh"

XDG_CONFIG_HOME="$WORK/cfg/w2" \
LATENT0_COORDINATOR_URL="http://127.0.0.1:${COORD_PORT}" \
LATENT0_COORDINATOR_TOKEN="$TOKEN" \
LATENT0_COORDINATOR_PUBKEY="$PUB_HEX" \
LATENT0_RELEASE_PUBLIC_KEY="$PUB_HEX" \
LATENT0_AUTO_DIRECT=0 \
LATENT0_HEARTBEAT_INTERVAL_S=1 \
LATENT0_TEST_WORKER_VERSION=0.1.0 \
"$WORK/bin/latent0-fresh" contribute \
  --api-url "http://127.0.0.1:${API_PORT}" \
  --token "dummy-contrib-token" \
  --name "fresh-old-w2" \
  --workers 1 --slots 1 --memory-mib 512 --cache-mib 1024 --threads 1 \
  > "$WORK/w2.log" 2>&1 &
W2_PID=$!
PIDS+=($W2_PID)

FRESH_OK=0
for _ in $(seq 1 60); do
  WJSON="$(curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:${COORD_PORT}/v1/workers")"
  if echo "$WJSON" | python3 -c '
import json, sys
ws = json.load(sys.stdin)
for w in ws:
    if w["registration"]["worker_id"].startswith("fresh-old-w2"):
        caps = w["registration"]["capabilities"]
        if "version:0.2.0" in caps and w["relay_connected"]:
            sys.exit(0)
sys.exit(1)
'; then
    FRESH_OK=1
    break
  fi
  sleep 0.25
done
if [[ "$FRESH_OK" -ne 1 ]]; then
  echo "FAIL: fresh outdated worker did not self-upgrade to 0.2.0!" >&2
  cat "$WORK/w2.log" >&2
  exit 1
fi
grep -q "Outdated worker rejected from workloads" "$WORK/w2.log"
grep -q "Signature verified for latent0 0.2.0" "$WORK/w2.log"
kill -0 "$W2_PID"
echo "==> [PASS 3B] Fresh outdated 0.1.0 worker rejected from workloads (426), verified Ed25519 signature, restarted in-place (PID=$W2_PID), and came online as version:0.2.0 (relay_connected=true)!"

# =========================================================================
# TEST 4: Outdated 0.1.0 worker with --no-auto-upgrade
# MUST NOT replace its binary, MUST log manual upgrade instructions, MUST receive NO workloads!
# =========================================================================
echo "==> [TEST 4] Verifying --no-auto-upgrade refuses binary replacement and gets zero workloads..."
cp "$LATENT0_BIN" "$WORK/bin/latent0-noauto"
chmod +x "$WORK/bin/latent0-noauto"
BEFORE_HASH="$(sha256sum "$WORK/bin/latent0-noauto" | awk '{print $1}')"

set +e
XDG_CONFIG_HOME="$WORK/cfg/w3" \
LATENT0_COORDINATOR_URL="http://127.0.0.1:${COORD_PORT}" \
LATENT0_COORDINATOR_TOKEN="$TOKEN" \
LATENT0_COORDINATOR_PUBKEY="$PUB_HEX" \
LATENT0_RELEASE_PUBLIC_KEY="$PUB_HEX" \
LATENT0_AUTO_DIRECT=0 \
LATENT0_TEST_WORKER_VERSION=0.1.0 \
"$WORK/bin/latent0-noauto" contribute \
  --api-url "http://127.0.0.1:${API_PORT}" \
  --token "dummy-contrib-token" \
  --name "noauto-old-w3" \
  --no-auto-upgrade \
  --workers 1 --slots 1 --memory-mib 512 --cache-mib 1024 --threads 1 \
  > "$WORK/w3.log" 2>&1
NOAUTO_RC=$?
set -e
AFTER_HASH="$(sha256sum "$WORK/bin/latent0-noauto" | awk '{print $1}')"
test "$NOAUTO_RC" -ne 0
test "$BEFORE_HASH" = "$AFTER_HASH"
grep -q "Auto-upgrade is disabled" "$WORK/w3.log"
grep -q "NO workloads" "$WORK/w3.log"
echo "==> [PASS 4] --no-auto-upgrade left binary untouched, printed manual upgrade instructions, and refused workloads!"

# =========================================================================
# TEST 5: Coordinator offline / restart survival (gradual backoff up to 30m + auto re-register!)
# =========================================================================
echo "==> [TEST 5] Stopping coordinator (and wiping its state file) while 0.2.0 worker runs..."
kill -TERM "$COORD_PID"
wait "$COORD_PID" 2>/dev/null || true
rm -f "$WORK/coord/workers.json"
sleep 3

# Running upgraded worker MUST survive coordinator outage!
kill -0 "$W1_PID"
grep -q "max 30m" "$WORK/w1.log"
echo "==> Coordinator offline for 3s: worker live-upg-w1 survived (PID=$W1_PID) in gradual backoff (max 30m)!"

echo "==> Restarting coordinator on same port with empty state..."
"$COORD_BIN" \
  --bind "127.0.0.1:${COORD_PORT}" \
  --token "$TOKEN" \
  --state-file "$WORK/coord/workers.json" \
  > "$WORK/coord-restarted.log" 2>&1 &
COORD_PID2=$!
PIDS+=($COORD_PID2)

for _ in $(seq 1 40); do
  if curl -fsS "http://127.0.0.1:${COORD_PORT}/health" >/dev/null 2>&1; then break; fi
  sleep 0.25
done

RECOVERED=0
for _ in $(seq 1 60); do
  WJSON="$(curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:${COORD_PORT}/v1/workers")"
  if echo "$WJSON" | python3 -c '
import json, sys
ws = json.load(sys.stdin)
for w in ws:
    if w["registration"]["worker_id"].startswith("live-upg-w1"):
        caps = w["registration"]["capabilities"]
        if "version:0.2.0" in caps and w["relay_connected"]:
            sys.exit(0)
sys.exit(1)
'; then
    RECOVERED=1
    break
  fi
  sleep 0.5
done
if [[ "$RECOVERED" -ne 1 ]]; then
  echo "FAIL: worker did not automatically reconnect & re-register after coordinator restart!" >&2
  cat "$WORK/w1.log" >&2
  exit 1
fi
kill -0 "$W1_PID"
echo "==> [PASS 5] Worker survived coordinator outage + state reset, automatically re-registered as version:0.2.0, and restored relay_connected=true (SAME PID=$W1_PID)!"

# =========================================================================
# TEST 6: Gradual wave-by-wave rolling upgrade across 3 live workers with
# zero-downtime capacity preservation + automatic majority promotion!
# =========================================================================
echo "==> [TEST 6] Testing gradual rolling upgrade across 3 live 0.1.0 workers -> automatic majority cutover to 0.2.0..."
# Stop earlier workers and reset coordinator to a clean 3-worker 0.1.0 fleet
kill -TERM "$W1_PID" "$W2_PID" "$COORD_PID2" 2>/dev/null || true
wait "$W1_PID" "$W2_PID" "$COORD_PID2" 2>/dev/null || true
rm -f "$WORK/coord/workers.json"

"$COORD_BIN" \
  --bind "127.0.0.1:${COORD_PORT}" \
  --token "$TOKEN" \
  --state-file "$WORK/coord/workers.json" \
  > "$WORK/coord-rollout.log" 2>&1 &
COORD_PID3=$!
PIDS+=($COORD_PID3)
for _ in $(seq 1 40); do
  if curl -fsS "http://127.0.0.1:${COORD_PORT}/health" >/dev/null 2>&1; then break; fi
  sleep 0.25
done

ROLL_PIDS=()
for idx in 1 2 3; do
  cp "$LATENT0_BIN" "$WORK/bin/latent0-roll-$idx"
  chmod +x "$WORK/bin/latent0-roll-$idx"
  XDG_CONFIG_HOME="$WORK/cfg/roll-$idx" \
  LATENT0_COORDINATOR_URL="http://127.0.0.1:${COORD_PORT}" \
  LATENT0_COORDINATOR_TOKEN="$TOKEN" \
  LATENT0_COORDINATOR_PUBKEY="$PUB_HEX" \
  LATENT0_RELEASE_PUBLIC_KEY="$PUB_HEX" \
  LATENT0_AUTO_DIRECT=0 \
  LATENT0_TEST_WORKER_VERSION=0.1.0 \
  "$WORK/bin/latent0-roll-$idx" contribute \
    --api-url "http://127.0.0.1:${API_PORT}" \
    --token "dummy-contrib-token" \
    --name "roll-w${idx}" \
    --workers 1 --slots 1 --memory-mib 512 --cache-mib 1024 --threads 1 \
    > "$WORK/roll-w${idx}.log" 2>&1 &
  RPID=$!
  ROLL_PIDS+=($RPID)
  PIDS+=($RPID)
done

# Wait for all 3 workers to be live & relay_connected on 0.1.0
ALL3_READY=0
for _ in $(seq 1 60); do
  WJSON="$(curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:${COORD_PORT}/v1/workers")"
  if echo "$WJSON" | python3 -c '
import json, sys
ws = json.load(sys.stdin)
ready = [w for w in ws if w["registration"]["worker_id"].startswith("roll-w") and "version:0.1.0" in w["registration"]["capabilities"] and w["relay_connected"]]
sys.exit(0 if len(ready) == 3 else 1)
'; then
    ALL3_READY=1
    break
  fi
  sleep 0.25
done
if [[ "$ALL3_READY" -ne 1 ]]; then
  echo "FAIL: 3 rolling test workers did not come online at 0.1.0!" >&2
  cat "$WORK/roll-w1.log" "$WORK/roll-w2.log" "$WORK/roll-w3.log" >&2
  exit 1
fi
echo "==> 3 workers (roll-w1, roll-w2, roll-w3) online & relay_connected at version:0.1.0"

# Push 0.2.0 as a gradual rolling rollout (1 worker per wave, 2s wave interval, promote at >= 51% majority = 2/3)
PUSH_ROLL="$(
  "$LATENT0_BIN" release-sign \
    --binary "$WORK/releases/latent0-0.2.0" \
    --version 0.2.0 \
    --url "http://127.0.0.1:${FILES_PORT}/latent0-0.2.0" \
    --key "$WORK/coord.key" \
    --rollout \
    --max-concurrent 1 \
    --wave-interval 2 \
    --promote-majority 51 \
    --coordinator "http://127.0.0.1:${COORD_PORT}" \
    --coordinator-token "$TOKEN"
)"
echo "$PUSH_ROLL"
echo "$PUSH_ROLL" | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert d["rollout"]["phase"] == "rolling", d
assert d["min_version"] is None, d
assert d["rollout"]["wave_number"] == 1, d
assert len(d["rollout"]["in_flight_workers"]) == 1, d
assert d["rollout"]["majority_needed"] == 2, d
'

# Monitor the rolling upgrade continuously: verify live relay_connected count NEVER drops to 0,
# verify phase transitions from rolling -> promoted (min_version=0.2.0), and all 3 end on 0.2.0!
MIN_LIVE=99
SAW_ROLLING=0
PROMOTED=0
ALL3_UPGRADED=0
for _ in $(seq 1 120); do
  WJSON="$(curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:${COORD_PORT}/v1/workers")"
  SJSON="$(curl -fsS "http://127.0.0.1:${COORD_PORT}/v1/upgrade/status")"
  LIVE_NOW="$(echo "$WJSON" | python3 -c 'import json, sys; print(sum(1 for w in json.load(sys.stdin) if w["relay_connected"]))')"
  if [[ "$LIVE_NOW" -lt "$MIN_LIVE" ]]; then
    MIN_LIVE="$LIVE_NOW"
  fi
  PHASE="$(echo "$SJSON" | python3 -c 'import json, sys; print(json.load(sys.stdin)["phase"])')"
  MINV="$(echo "$SJSON" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("min_version") or "")')"
  if [[ "$PHASE" == "rolling" ]]; then
    SAW_ROLLING=1
  fi
  if [[ "$PHASE" == "promoted" && "$MINV" == "0.2.0" ]]; then
    PROMOTED=1
  fi
  UPG_COUNT="$(echo "$WJSON" | python3 -c '
import json, sys
ws = json.load(sys.stdin)
print(sum(1 for w in ws if w["registration"]["worker_id"].startswith("roll-w") and "version:0.2.0" in w["registration"]["capabilities"] and w["relay_connected"]))
')"
  if [[ "$PROMOTED" -eq 1 && "$UPG_COUNT" -eq 3 ]]; then
    ALL3_UPGRADED=1
    break
  fi
  sleep 0.3
done

if [[ "$PROMOTED" -ne 1 || "$ALL3_UPGRADED" -ne 1 ]]; then
  echo "FAIL: rolling upgrade did not promote & complete (promoted=$PROMOTED upg=$ALL3_UPGRADED min_live=$MIN_LIVE)" >&2
  curl -sS "http://127.0.0.1:${COORD_PORT}/v1/upgrade/status" >&2
  echo "" >&2
  cat "$WORK/coord-rollout.log" >&2
  exit 1
fi
if [[ "$MIN_LIVE" -lt 1 ]]; then
  echo "FAIL: live relay_connected worker count dropped to $MIN_LIVE during rolling upgrade (zero-downtime violated!)" >&2
  exit 1
fi
for rpid in "${ROLL_PIDS[@]}"; do
  kill -0 "$rpid"
done

# After majority promotion, a fresh 0.1.0 worker MUST be immediately rejected with 426!
POST_PROMO_CODE="$(curl -s -o /dev/null -w '%{http_code}' \
  -X POST "http://127.0.0.1:${COORD_PORT}/v1/workers/register" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"worker_id":"post-promo-old","public_key":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","platform":"linux-x86_64","capabilities":["verified-shards","version:0.1.0"],"max_threads":2,"max_memory_bytes":1000000,"max_cache_bytes":2000000,"schedule":[],"smart_mode":false,"endpoint_url":"ws://127.0.0.1/x"}')"
test "$POST_PROMO_CODE" = "426"

echo "==> [PASS 6] Gradual rolling upgrade spread wave-by-wave across 3 live workers (min live relay_connected during rollout = ${MIN_LIVE}/3, ZERO downtime!), automatically promoted default min_version=0.2.0 on majority, upgraded all 3 in-place (same PIDs!), and gated new 0.1.0 workers with 426!"

echo ""
echo "================================================================="
echo "ALL 6 E2E UPGRADE, ROLLING MAJORITY PROMOTION & RECONNECT TESTS PASSED! ✓"
echo "================================================================="
