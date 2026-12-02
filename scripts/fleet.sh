#!/usr/bin/env bash
# Manage GCE worker VMs in GCP project `latent0` with budget & TTL caps.
#
# Usage:
#   scripts/fleet.sh up <profile> <count> [--budget-usd 5] [--max-runtime-min 45] [--zone us-central1-a]
#   scripts/fleet.sh bench-up [vm-name] [--machine-type c3-standard-8] [--max-runtime-min 60] [--zone us-central1-a]
#   scripts/fleet.sh upload-run <vm-name> <run-prefix> [--runs-bucket gs://runs.latent0.com] [--zone us-central1-a]
#   scripts/fleet.sh bench-down [--all | <vm-name...>] [--zone us-central1-a]
#   scripts/fleet.sh apply <vm-name> <profile.env> [--zone us-central1-a]
#   scripts/fleet.sh restart <api-url> <user-token> <worker-id...>   # send API `restart` command (e.g. key rotation)
#   scripts/fleet.sh kill <vm-name> [--zone us-central1-a]          # hard-stop for S5 recovery tests
#   scripts/fleet.sh down [--all | <vm-name...>] [--zone us-central1-a]
#   scripts/fleet.sh gc                                             # delete expired TTL worker & bench VMs
#   scripts/fleet.sh status
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
project="${GCP_PROJECT_ID:-latent0}"
default_zone="${GCP_ZONE:-europe-west1-b}"

cmd="${1:-}"
shift || true

case "$cmd" in
  up)
    profile="${1:?usage: fleet.sh up <profile> <count>}"
    count="${2:?usage: fleet.sh up <profile> <count>}"
    shift 2
    budget_usd="5.0"
    max_runtime_min="45"
    zone="$default_zone"
    bench_run_id=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --budget-usd) budget_usd="$2"; shift 2 ;;
        --max-runtime-min) max_runtime_min="$2"; shift 2 ;;
        --zone) zone="$2"; shift 2 ;;
        --run-id) bench_run_id="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
      esac
    done
    profile_file="$repo/worker-profiles/${profile}.env"
    [[ -f "$profile_file" ]] || { echo "missing profile: $profile_file" >&2; exit 1; }
    # shellcheck disable=SC1090
    source "$profile_file"

    # Build per-worker profile list (supports homogeneous profiles and heterogeneous MIXED_PROFILES)
    worker_profiles=()
    if [[ -n "${MIXED_PROFILES:-}" ]]; then
      # Expand weighted spec (e.g. cpu-4t-8g:3,low-mem-piece:3,low-mem-2g:6) into interleaved cycle
      IFS=',' read -r -a mix_specs <<< "$MIXED_PROFILES"
      mix_names=()
      mix_rem=()
      for spec in "${mix_specs[@]}"; do
        p_name="${spec%%:*}"
        p_cnt="${spec##*:}"
        [[ "$p_name" == "$p_cnt" ]] && p_cnt=1
        [[ -f "$repo/worker-profiles/${p_name}.env" ]] || { echo "missing sub-profile: $p_name" >&2; exit 1; }
        mix_names+=("$p_name")
        mix_rem+=("$p_cnt")
      done
      cycle=()
      while true; do
        added=0
        for idx in "${!mix_names[@]}"; do
          if (( mix_rem[idx] > 0 )); then
            cycle+=("${mix_names[idx]}")
            mix_rem[idx]=$(( mix_rem[idx] - 1 ))
            added=1
          fi
        done
        (( added == 0 )) && break
      done
      for i in $(seq 1 "$count"); do
        worker_profiles+=("${cycle[$(( (i - 1) % ${#cycle[@]} ))]}")
      done
    else
      for i in $(seq 1 "$count"); do
        worker_profiles+=("$profile")
      done
    fi

    # Compute exact aggregate hourly rate across all (possibly heterogeneous) workers
    est_hr="0"
    for wp in "${worker_profiles[@]}"; do
      wp_rate="$(awk -F= '/^ESTIMATED_USD_PER_HR=/{print $2}' "$repo/worker-profiles/${wp}.env" | tail -n 1)"
      est_hr="$(awk -v a="$est_hr" -v b="${wp_rate:-0.20}" 'BEGIN{printf "%.4f", a+b}')"
    done
    est_run="$(awk -v h="$est_hr" -v m="$max_runtime_min" 'BEGIN{printf "%.2f", h*(m/60.0)}')"
    awk -v e="$est_run" -v b="$budget_usd" 'BEGIN{if (e > b) {printf "ERROR: estimated max run cost $%.2f exceeds budget $%.2f\n", e, b > "/dev/stderr"; exit 1}}'

    ttl_epoch=$(( $(date +%s) + max_runtime_min * 60 ))
    run_label="${bench_run_id:-manual}"
    rand_suffix="$(printf '%04x' "$RANDOM")"
    run_id="l0w-${bench_run_id:-$(date +%m%d%H%M)}-${rand_suffix}"
    zones_csv="${GCE_ZONES:-$zone}"
    IFS=',' read -r -a zones <<< "$zones_csv"

    echo "Provisioning $count worker VM(s) in project=$project (profile=$profile, max_runtime=${max_runtime_min}m, est_max_cost=\$${est_run}, budget=\$${budget_usd})"
    names=()
    pids=()
    for i in $(seq 1 "$count"); do
      wp="${worker_profiles[$(( i - 1 ))]}"
      # Reset and source this worker's exact profile
      GCE_ACCELERATOR=""
      GCE_MACHINE_TYPE=""
      GCE_SPOT=""
      WORKER_CACHE_MIB="24576"
      # shellcheck disable=SC1090
      source "$repo/worker-profiles/${wp}.env"
      z="${zones[$(( (i - 1) % ${#zones[@]} ))]}"
      name="${run_id}-${i}"
      names+=("${name}:${z}:${wp}")
      accel_flags=()
      image_flags=(--image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud)
      if [[ -n "${GCE_ACCELERATOR:-}" ]]; then
        # g2-* machine types embed NVIDIA L4 natively; passing a separate --accelerator fails on GCE.
        if [[ "${GCE_MACHINE_TYPE}" == g2-* ]]; then
          accel_flags+=(--maintenance-policy=TERMINATE)
        else
          accel_flags+=(--accelerator="type=${GCE_ACCELERATOR},count=1" --maintenance-policy=TERMINATE)
        fi
        # Prebuilt Ubuntu 24.04 (GLIBC 2.39) image with NVIDIA 580 driver pre-installed (no Pro fee).
        image_flags=(--image-family=ubuntu-accelerator-2404-amd64-with-nvidia-580 --image-project=ubuntu-os-accelerator-images)
      fi
      if [[ "${GCE_SPOT:-}" == "true" ]]; then
        accel_flags+=(--provisioning-model=SPOT --instance-termination-action=DELETE)
      fi
      boot_disk_type="pd-ssd"
      if [[ "${GCE_MACHINE_TYPE}" == c3* || "${GCE_MACHINE_TYPE}" == c4* || "${GCE_MACHINE_TYPE}" == g2* ]]; then
        boot_disk_type="pd-balanced"
      fi
      worker_cache_gb=$(( (${WORKER_CACHE_MIB:-24576} + 1023) / 1024 ))
      worker_disk_gb=$(( worker_cache_gb + 25 ))
      (( worker_disk_gb < 60 )) && worker_disk_gb=60
      gcloud compute instances create "$name" \
        --project="$project" \
        --zone="$z" \
        --machine-type="${GCE_MACHINE_TYPE}" \
        "${accel_flags[@]}" \
        --boot-disk-size="${worker_disk_gb}GB" \
        --boot-disk-type="${boot_disk_type}" \
        "${image_flags[@]}" \
        --tags="latent0-stable,latent0-bench-worker" \
        --labels="latent0-role=worker,latent0-profile=${wp},latent0-ttl=${ttl_epoch},latent0-run=${run_label}" \
        --metadata="startup-script=#!/usr/bin/env bash
systemd-run --on-active=${max_runtime_min}m /sbin/poweroff
" \
        --quiet &
      pids+=($!)
    done
    failed=0
    for pid in "${pids[@]}"; do
      if ! wait "$pid"; then
        failed=$((failed + 1))
      fi
    done
    if (( failed > 0 )); then
      echo "ERROR: ${failed}/${count} worker VM creation(s) failed (e.g. zone stockout); cleaning up any partial VMs for run=${run_label}..." >&2
      for entry in "${names[@]}"; do
        IFS=':' read -r nm zn _wp <<< "$entry"
        gcloud compute instances delete "$nm" --project="$project" --zone="$zn" --quiet >/dev/null 2>&1 || true
      done
      exit 1
    fi
    echo "Provisioned: ${names[*]}"
    echo "Estimated hourly rate: \$${est_hr}/hr | Auto-poweroff in ${max_runtime_min}m (TTL=${ttl_epoch})"
    ;;

  apply)
    vm="${1:?usage: fleet.sh apply <vm-name> <profile.env>}"
    profile_file="${2:?usage: fleet.sh apply <vm-name> <profile.env>}"
    shift 2
    zone="$default_zone"
    [[ "${1:-}" == "--zone" ]] && { zone="$2"; shift 2; }
    [[ -f "$profile_file" ]] || profile_file="$repo/worker-profiles/${profile_file}.env"
    gcloud compute scp --tunnel-through-iap "$profile_file" "${vm}:/tmp/worker.env" --project="$project" --zone="$zone"
    gcloud compute ssh "$vm" --tunnel-through-iap --project="$project" --zone="$zone" --command="sudo mv /tmp/worker.env /etc/latent0/worker.env && sudo systemctl restart latent0-worker"
    ;;

  restart)
    api_url="${1:?usage: fleet.sh restart <api-url> <user-token> <worker-id...>}"
    token="${2:?usage: fleet.sh restart <api-url> <user-token> <worker-id...>}"
    shift 2
    for wid in "$@"; do
      curl -fsS -X POST "${api_url%/}/v1/workers/${wid}/commands" \
        -H "Authorization: Bearer ${token}" \
        -H "Content-Type: application/json" \
        -d '{"action":"restart"}'
      echo "Sent restart command to worker $wid"
    done
    ;;

  kill)
    vm="${1:?usage: fleet.sh kill <vm-name>}"
    shift
    zone="$default_zone"
    [[ "${1:-}" == "--zone" ]] && { zone="$2"; shift 2; }
    gcloud compute instances stop "$vm" --project="$project" --zone="$zone" --discard-local-ssd=true --quiet
    echo "Stopped $vm (S5 failure injection)"
    ;;

  down)
    zone="$default_zone"
    targets=()
    all=0
    filter_run=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --all) all=1; shift ;;
        --run-id) filter_run="$2"; shift 2 ;;
        --zone) zone="$2"; shift 2 ;;
        *) targets+=("$1"); shift ;;
      esac
    done
    if [[ -n "$filter_run" ]]; then
      mapfile -t rows < <(gcloud compute instances list --project="$project" --filter="labels.latent0-role=worker AND labels.latent0-run=${filter_run}" --format="value(name,zone.basename())")
      for row in "${rows[@]}"; do
        name="${row%%$'\t'*}"
        z="${row##*$'\t'}"
        gcloud compute instances delete "$name" --project="$project" --zone="$z" --quiet &
      done
      wait
    elif [[ "$all" == 1 ]]; then
      mapfile -t rows < <(gcloud compute instances list --project="$project" --filter="labels.latent0-role=worker" --format="value(name,zone.basename())")
      for row in "${rows[@]}"; do
        name="${row%%$'\t'*}"
        z="${row##*$'\t'}"
        gcloud compute instances delete "$name" --project="$project" --zone="$z" --quiet &
      done
      wait
    else
      for vm in "${targets[@]}"; do
        gcloud compute instances delete "$vm" --project="$project" --zone="$zone" --quiet
      done
    fi
    ;;

  bench-up)
    vm="${1:-l0b-$(date +%m%d%H%M)}"
    [[ "${1:-}" != "" && "${1:-}" != --* ]] && shift || true
    machine_type="c3-standard-8"
    boot_disk_gb="100"
    max_runtime_min="60"
    zone="$default_zone"
    registry_bucket="${LATENT0_REGISTRY_BUCKET:-gs://registry.latent0.com}"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --machine-type) machine_type="$2"; shift 2 ;;
        --boot-disk-size) boot_disk_gb="$2"; shift 2 ;;
        --max-runtime-min) max_runtime_min="$2"; shift 2 ;;
        --zone) zone="$2"; shift 2 ;;
        --registry-bucket) registry_bucket="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
      esac
    done
    ttl_epoch=$(( $(date +%s) + max_runtime_min * 60 ))
    sa_flags=()
    if [[ -n "${GCP_BENCH_VM_SA:-}" ]]; then
      sa_flags+=(--service-account="${GCP_BENCH_VM_SA}")
    fi
    boot_disk_type="pd-ssd"
    if [[ "$machine_type" == c3* || "$machine_type" == c4* ]]; then
      boot_disk_type="pd-balanced"
    fi
    echo "Provisioning ephemeral Bench VM $vm in project=$project (type=$machine_type, disk=${boot_disk_gb}GB $boot_disk_type, ttl=${max_runtime_min}m, registry=$registry_bucket)"
    gcloud compute instances create "$vm" \
      --project="$project" \
      --zone="$zone" \
      --machine-type="$machine_type" \
      --boot-disk-size="${boot_disk_gb}GB" \
      --boot-disk-type="$boot_disk_type" \
      --image-family=ubuntu-2404-lts-amd64 \
      --image-project=ubuntu-os-cloud \
      "${sa_flags[@]}" \
      --scopes=storage-rw \
      --tags="latent0-stable,latent0-bench-ctrl" \
      --labels="latent0-role=bench,latent0-ttl=${ttl_epoch}" \
      --metadata="startup-script=#!/usr/bin/env bash
systemd-run --on-active=${max_runtime_min}m /sbin/poweroff
mkdir -p /var/lib/latent0/registry
" \
      --quiet
    echo "Bench VM $vm ready (TTL=${ttl_epoch})"
    ;;

  upload-run)
    vm="${1:?usage: fleet.sh upload-run <vm-name> <run-prefix>}"
    run_prefix="${2:?usage: fleet.sh upload-run <vm-name> <run-prefix>}"
    shift 2
    zone="$default_zone"
    runs_bucket="${LATENT0_RUNS_BUCKET:-gs://runs.latent0.com}"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --zone) zone="$2"; shift 2 ;;
        --runs-bucket) runs_bucket="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
      esac
    done
    # Push logs, JSON metrics, and summaries only (never model weights, shards, or caches)
    gcloud compute ssh "$vm" --tunnel-through-iap --project="$project" --zone="$zone" --command="bash -s" <<EOF
set -euo pipefail
if [[ -d /opt/latent0/run-artifacts ]]; then
  gcloud storage rsync -r \
    --exclude='.*(\.safetensors|\.bin|\.pt|\.gguf)$|(^|/)shards/|(^|/)cache/' \
    /opt/latent0/run-artifacts "${runs_bucket%/}/${run_prefix}/"
fi
EOF
    echo "Uploaded run artifacts to ${runs_bucket%/}/${run_prefix}/"
    ;;

  bench-down)
    zone="$default_zone"
    targets=()
    all=0
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --all) all=1; shift ;;
        --zone) zone="$2"; shift 2 ;;
        *) targets+=("$1"); shift ;;
      esac
    done
    if [[ "$all" == 1 ]]; then
      mapfile -t rows < <(gcloud compute instances list --project="$project" --filter="labels.latent0-role=bench" --format="value(name,zone)")
      for row in "${rows[@]}"; do
        name="${row%%$'\t'*}"
        z="${row##*$'\t'}"
        gcloud compute instances delete "$name" --project="$project" --zone="$z" --quiet
      done
    else
      for vm in "${targets[@]}"; do
        gcloud compute instances delete "$vm" --project="$project" --zone="$zone" --quiet
      done
    fi
    ;;

  gc)
    now="$(date +%s)"
    mapfile -t rows < <(gcloud compute instances list --project="$project" --filter="labels.latent0-role=(worker,bench)" --format="value(name,zone,labels.latent0-ttl)")
    for row in "${rows[@]}"; do
      IFS=$'\t' read -r name z ttl <<< "$row"
      if [[ -n "${ttl:-}" ]] && (( now >= ttl )); then
        echo "Deleting expired VM $name ($z, ttl=$ttl)"
        gcloud compute instances delete "$name" --project="$project" --zone="$z" --quiet
      fi
    done
    ;;

  status)
    gcloud compute instances list --project="$project" --filter="labels.latent0-role=(worker,bench)" \
      --format="table(name,labels.latent0-role,zone.basename(),machineType.basename(),status,labels.latent0-profile,labels.latent0-ttl,networkInterfaces[0].accessConfigs[0].natIP)"
    ;;

  *)
    echo "Usage: $0 {up|bench-up|bench-down|apply|restart|kill|down|gc|status} ..." >&2
    exit 1
    ;;
esac
