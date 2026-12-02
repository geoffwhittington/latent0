#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
api_url="${LATENT0_API_URL:-http://127.0.0.1:8788}"
profile_root="${XDG_CONFIG_HOME:-$HOME/.config}"
profile="$profile_root/latent0/account.json"
runs="${LATENT0_E2E_RUNS:-3}"

command -v curl >/dev/null || { echo 'curl is required' >&2; exit 2; }
command -v jq >/dev/null || { echo 'jq is required' >&2; exit 2; }
[[ -r "$profile" ]] || { echo "missing CLI account profile: $profile" >&2; exit 2; }
[[ "$runs" =~ ^[2-9][0-9]*$ ]] || { echo 'LATENT0_E2E_RUNS must be between 2 and 99' >&2; exit 2; }
api_token="$(jq -er '.api_tokens[0]' "$profile")"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

expected_workers=''
for ((run = 1; run <= runs; run++)); do
  XDG_CONFIG_HOME="$profile_root" LATENT0_API_URL="$api_url" \
    LATENT0_E2E_PROMPT='The capital of Finland is' \
    "$repo_root/scripts/e2e-cloud-api.sh" > "$work_dir/completion-$run.json"
  task_id="$(jq -er '.task_id' "$work_dir/completion-$run.json")"
  curl --silent --show-error --fail \
    --header "Authorization: Bearer $api_token" \
    "$api_url/v1/workers" > "$work_dir/workers-$run.json"
  jq --arg task_id "$task_id" \
    '[.data[] as $worker | $worker.warm_models[]? | select(.last_task_id == $task_id) | {
      worker_id: $worker.worker_id,
      model,
      model_digest,
      piece_start,
      piece_end,
      piece_bytes,
      ready_s,
      disk_bytes_downloaded: .fetch_stats.bytes_downloaded,
      verified_disk_cache_hits: .fetch_stats.hits,
      verified_disk_cache_misses: .fetch_stats.misses,
      shard_count: (.shard_digests | length)
    }] | sort_by(.worker_id)' "$work_dir/workers-$run.json" > "$work_dir/warmth-$run.json"
  worker_count="$(jq 'length' "$work_dir/warmth-$run.json")"
  [[ "$worker_count" -ge 2 ]] || {
    echo "task $task_id did not publish verified worker cache telemetry" >&2
    exit 1
  }
  current_workers="$(jq -c '[.[].worker_id] | sort' "$work_dir/warmth-$run.json")"
  if [[ "$run" -eq 1 ]]; then
    expected_workers="$current_workers"
  elif [[ "$current_workers" != "$expected_workers" ]]; then
    echo "warm worker assignment changed on run $run: expected $expected_workers, got $current_workers" >&2
    exit 1
  fi
  jq -n \
    --argjson run "$run" \
    --slurpfile completion "$work_dir/completion-$run.json" \
    --slurpfile workers "$work_dir/warmth-$run.json" \
    '{run:$run,task_id:$completion[0].task_id,request_seconds:$completion[0].request_seconds,
      verified:$completion[0].verified,generated:$completion[0].generated,
      selected_worker_ids:[$workers[0][].worker_id],
      worker_cache:$workers[0],
      total_disk_bytes_downloaded:([$workers[0][].disk_bytes_downloaded] | add)}'
done
