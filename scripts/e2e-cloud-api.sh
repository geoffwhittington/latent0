#!/usr/bin/env bash
set -euo pipefail

api_url="${LATENT0_API_URL:-http://127.0.0.1:8788}"
profile_root="${XDG_CONFIG_HOME:-$HOME/.config}"
profile="$profile_root/latent0/account.json"
prompt="${LATENT0_E2E_PROMPT:-The capital of Finland is}"

command -v curl >/dev/null || { echo 'curl is required' >&2; exit 2; }
command -v jq >/dev/null || { echo 'jq is required' >&2; exit 2; }
[[ -r "$profile" ]] || { echo "missing CLI account profile: $profile" >&2; exit 2; }
api_token="$(jq -er '.api_tokens[0]' "$profile")"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

curl --silent --show-error --fail \
  --header "Authorization: Bearer $api_token" \
  "$api_url/v1/models" > "$work_dir/models.json"
jq -e '.data[] | select(.id == "HuggingFaceTB/SmolLM2-135M-Instruct")' \
  "$work_dir/models.json" >/dev/null

jq -n --arg prompt "$prompt" '{model:"HuggingFaceTB/SmolLM2-135M-Instruct",messages:[{role:"user",content:$prompt}],max_tokens:1}' > "$work_dir/request.json"

request_meta="$(curl --silent --show-error --max-time 3600 --output "$work_dir/response.json" --write-out '%{http_code} %{time_total}' \
  --header "Authorization: Bearer $api_token" \
  --header 'Content-Type: application/json' \
  --data-binary "@$work_dir/request.json" \
  "$api_url/v1/chat/completions")"
status="${request_meta%% *}"
request_seconds="${request_meta#* }"
if [[ "$status" != 200 ]]; then
  echo "cloud chat request returned HTTP $status" >&2
  cat "$work_dir/response.json" >&2
  exit 1
fi

task_id="$(jq -er '.latent0.task_id' "$work_dir/response.json")"
[[ "$(jq -r '.object' "$work_dir/response.json")" == 'chat.completion' ]]
[[ "$(jq -r '.latent0.verified' "$work_dir/response.json")" == 'true' ]]
[[ -n "$(jq -r '.choices[0].message.content' "$work_dir/response.json")" ]]
[[ "$(jq -r '.usage.completion_tokens' "$work_dir/response.json")" -ge 1 ]]

curl --silent --show-error --fail \
  --header "Authorization: Bearer $api_token" \
  "$api_url/v1/tasks/$task_id" > "$work_dir/task.json"
jq -e '.status == "completed" and .result.object == "chat.completion" and .result.latent0.verified == true' \
  "$work_dir/task.json" >/dev/null

jq --argjson request_seconds "$request_seconds" \
  '{id,object,model,generated:.choices[0].message.content,usage,verified:.latent0.verified,task_id:.latent0.task_id,request_seconds:$request_seconds}' \
  "$work_dir/response.json"
