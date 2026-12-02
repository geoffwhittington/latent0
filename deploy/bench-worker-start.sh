#!/usr/bin/env bash
# Start an isolated Latent0 contributor on an ephemeral benchmark worker VM.
# Opens an encrypted SSH port-forward to the benchmark control plane (so API/coordinator
# traffic stays strictly loopback-authenticated & encrypted across VMs), signs up a unique
# contributor account (distinct trust domain), and launches `latent0 contribute`.
#
# Expected env:
#   BENCH_INTERNAL_IP  VPC internal IP of the bench control-plane VM
#   COORD_PUB          64-char hex Ed25519 coordinator public key
#   WORKER_THREADS     CPU threads (default 1)
#   WORKER_MEM_MIB     RAM budget MiB (default 2048)
#   WORKER_CACHE_MIB   Disk cache MiB (default 4096)
#   WORKER_SESSIONS    Concurrent session slots (default 1)
#   WORKER_GPU         GPU adapter or empty (default empty)
set -euo pipefail

: "${BENCH_INTERNAL_IP:?BENCH_INTERNAL_IP required}"
: "${COORD_PUB:?COORD_PUB required}"

THREADS="${WORKER_THREADS:-1}"
MEM_MIB="${WORKER_MEM_MIB:-2048}"
CACHE_MIB="${WORKER_CACHE_MIB:-4096}"
SLOTS="${WORKER_SESSIONS:-1}"
GPU="${WORKER_GPU:-}"
WAN_RTT_MS="${WAN_RTT_MS:-0}"

chmod +x /tmp/latent0
chmod 0600 /tmp/bench_tunnel_key

# Optional real WAN RTT shaping (Priority 4): apply tc netem delay STRICTLY to traffic bound for
# ${BENCH_INTERNAL_IP} (worker <-> client/coordinator link), leaving GCS CDN downloads and IAP SSH
# completely unaffected. Because netem applies to egress on the worker NIC, `delay ${WAN_RTT_MS}ms`
# adds exact ${WAN_RTT_MS}ms to each round-trip time (verified by ping below).
if [[ "${WAN_RTT_MS}" =~ ^[0-9]+$ ]] && (( WAN_RTT_MS > 0 )); then
  PRIMARY_NIC="$(ip route get "${BENCH_INTERNAL_IP}" | awk '/dev/ {for (i=1;i<=NF;i++) if ($i=="dev") {print $(i+1); exit}}')"
  echo "==> [worker $(hostname)] Configuring real WAN RTT=${WAN_RTT_MS}ms on ${PRIMARY_NIC} -> ${BENCH_INTERNAL_IP}"
  sudo tc qdisc del dev "${PRIMARY_NIC}" root 2>/dev/null || true
  sudo tc qdisc add dev "${PRIMARY_NIC}" root handle 1: prio bands 3 priomap 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  sudo tc qdisc add dev "${PRIMARY_NIC}" parent 1:3 handle 30: netem delay "${WAN_RTT_MS}ms"
  sudo tc filter add dev "${PRIMARY_NIC}" protocol ip parent 1:0 prio 1 u32 match ip dst "${BENCH_INTERNAL_IP}/32" flowid 1:3
  ping -c 4 -W 2 "${BENCH_INTERNAL_IP}" | tail -n 2 || true
fi

# Stop any previous tunnel/worker if re-run
pkill -f 'ssh .*127.0.0.1:8787' 2>/dev/null || true
pkill -f '/tmp/bench-tls-tunnel.py' 2>/dev/null || true
pkill -f '/tmp/latent0 contribute' 2>/dev/null || true
sleep 1

if [[ -f /tmp/bench_tls.crt && -f /tmp/bench_tls.key && -f /tmp/bench-tls-tunnel.py ]]; then
  chmod 0600 /tmp/bench_tls.key
  echo "==> [worker $(hostname)] Opening mTLS TCP_NODELAY tunnel to ${BENCH_INTERNAL_IP} (8787->18787, 8788->18788)"
  setsid python3 /tmp/bench-tls-tunnel.py client \
    --remote "${BENCH_INTERNAL_IP}" \
    --cert /tmp/bench_tls.crt \
    --key /tmp/bench_tls.key \
    --map 8787:18787 \
    --map 8788:18788 \
    </dev/null >/tmp/tls-tunnel.log 2>&1 &
  sleep 1
  if ! pgrep -f '/tmp/bench-tls-tunnel.py client' >/dev/null 2>&1; then
    echo "ERROR: bench-tls-tunnel.py failed to start on $(hostname):" >&2
    cat /tmp/tls-tunnel.log >&2 || true
    exit 1
  fi
elif [[ "${REQUIRE_MTLS_TUNNEL:-0}" == "1" ]]; then
  echo "ERROR: REQUIRE_MTLS_TUNNEL=1 but mTLS files missing on $(hostname) (crt/key/script)" >&2
  ls -la /tmp/bench_tls.* /tmp/bench-tls-tunnel.py >&2 || true
  exit 1
else
  echo "==> [worker $(hostname)] Opening encrypted SSH tunnel to bench@${BENCH_INTERNAL_IP}"
  ssh -N -f \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -o BatchMode=yes \
    -o ServerAliveInterval=15 \
    -o ServerAliveCountMax=4 \
    -o ExitOnForwardFailure=yes \
    -i /tmp/bench_tunnel_key \
    -L 127.0.0.1:8787:127.0.0.1:8787 \
    -L 127.0.0.1:8788:127.0.0.1:8788 \
    "bench@${BENCH_INTERNAL_IP}"
fi

for _ in $(seq 30); do
  if curl -fsS http://127.0.0.1:8787/health >/dev/null 2>&1 \
     && curl -fsS http://127.0.0.1:8788/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

curl -fsS http://127.0.0.1:8788/health >/dev/null

WORK_XDG="/tmp/l0-worker-xdg"
mkdir -p "$WORK_XDG"
chmod 700 "$WORK_XDG"

if [[ -n "${WORKER_PROFILE_B64:-}" ]]; then
  echo "==> [worker $(hostname)] Installing operator profile (shared regional operator)"
  mkdir -p "$WORK_XDG/latent0"
  chmod 700 "$WORK_XDG/latent0"
  printf '%s' "$WORKER_PROFILE_B64" | base64 -d > "$WORK_XDG/latent0/account.json"
  chmod 600 "$WORK_XDG/latent0/account.json"
  echo "installed shared operator profile" > /tmp/worker-signup.log
elif [[ ! -s /tmp/worker-signup.log ]]; then
  echo "==> [worker $(hostname)] Signing up distinct contributor account"
  XDG_CONFIG_HOME="$WORK_XDG" /tmp/latent0 signup --api-url http://127.0.0.1:8788 >/tmp/worker-signup.log
else
  echo "==> [worker $(hostname)] Reusing existing contributor account and warm disk shard cache"
fi

EXTRA_ARGS=()
if [[ -n "$GPU" ]]; then
  echo "==> [worker $(hostname)] Checking GPU & Vulkan ICD readiness"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
    echo "ERROR: nvidia-smi failed on GPU worker $(hostname)" >&2
    exit 1
  }
  if ! ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1' \
     || [[ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json && ! -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
    echo "==> [worker $(hostname)] Installing Vulkan loader + matching NVIDIA Vulkan ICD"
    DRV_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1)"
    GL_PKG="libnvidia-gl-${DRV_MAJOR}"
    if dpkg -l 2>/dev/null | grep -qE "^ii[[:space:]]+(libnvidia-compute|nvidia-compute-utils)-${DRV_MAJOR}-server"; then
      GL_PKG="libnvidia-gl-${DRV_MAJOR}-server"
    fi
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y -qq --no-install-recommends \
      libvulkan1 "${GL_PKG}" >/dev/null
  fi
  EXTRA_ARGS+=(--gpu "$GPU")
fi

if [[ -n "${LATENT0_OPERATOR:-}" ]]; then
  EXTRA_ARGS+=(--operator "$LATENT0_OPERATOR")
fi
echo "==> [worker $(hostname)] Starting latent0 contribute (threads=${THREADS}, mem=${MEM_MIB}MiB, cache=${CACHE_MIB}MiB, slots=${SLOTS}${GPU:+, gpu=${GPU}}${WORKER_MALICIOUS_MODE:+, malicious=${WORKER_MALICIOUS_MODE}})"
setsid env \
  XDG_CONFIG_HOME="$WORK_XDG" \
  LATENT0_API_URL="http://127.0.0.1:8788" \
  LATENT0_COORDINATOR_URL="http://127.0.0.1:8787" \
  LATENT0_COORDINATOR_PUBKEY="$COORD_PUB" \
  ${WORKER_MALICIOUS_MODE:+LATENT0_TEST_MALICIOUS_MODE="$WORKER_MALICIOUS_MODE"} \
  ${LATENT0_EVICT_POLICY:+LATENT0_EVICT_POLICY="$LATENT0_EVICT_POLICY"} \
  ${LATENT0_CDN_CONCURRENCY:+LATENT0_CDN_CONCURRENCY="$LATENT0_CDN_CONCURRENCY"} \
  ${LATENT0_PACKED_CACHE:+LATENT0_PACKED_CACHE="$LATENT0_PACKED_CACHE"} \
  ${LATENT0_LOAD_CONCURRENCY:+LATENT0_LOAD_CONCURRENCY="$LATENT0_LOAD_CONCURRENCY"} \
  ${LATENT0_PREFETCH_EXPERTS:+LATENT0_PREFETCH_EXPERTS="$LATENT0_PREFETCH_EXPERTS"} \
  ${LATENT0_OPERATOR:+LATENT0_OPERATOR="$LATENT0_OPERATOR"} \
  /tmp/latent0 contribute \
    --name "$(hostname)" \
    --threads "$THREADS" \
    --memory-mib "$MEM_MIB" \
    --cache-mib "$CACHE_MIB" \
    --slots "$SLOTS" \
    --registry-key "$COORD_PUB" \
    "${EXTRA_ARGS[@]}" \
  </dev/null >/tmp/worker.log 2>&1 &

READY_OK=0
for _ in $(seq 300); do
  if ! pgrep -f '/tmp/latent0 contribute' >/dev/null; then
    echo "ERROR: contributor exited immediately on $(hostname):" >&2
    cat /tmp/worker.log >&2 || true
    exit 1
  fi
  if grep -q 'Contribution active' /tmp/worker.log 2>/dev/null; then
    READY_OK=1
    break
  fi
  sleep 1
done
if (( READY_OK == 0 )); then
  echo "ERROR: contributor on $(hostname) did not reach 'Contribution active' within 300s:" >&2
  tail -n 30 /tmp/worker.log >&2 || true
  exit 1
fi
if [[ -n "$GPU" ]]; then
  if grep -q 'GPU unavailable' /tmp/worker.log 2>/dev/null \
     || grep -qiE 'llvmpipe|\(Vulkan, Cpu\)' /tmp/worker.log 2>/dev/null \
     || ! grep -q 'share kernel on GPU:' /tmp/worker.log 2>/dev/null; then
    echo "ERROR: GPU worker $(hostname) did not bind a real hardware GPU (aborting to avoid wasting GPU VM cost):" >&2
    cat /tmp/worker.log >&2 || true
    exit 1
  fi
  grep 'share kernel on GPU:' /tmp/worker.log
fi
echo "WORKER_READY $(hostname)"
