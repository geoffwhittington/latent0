# Cloud API end-to-end evidence

Implementation commit: [`8c96b3f`](https://github.com/lukuid/latent0/commit/8c96b3f).

Ran `scripts/e2e-cloud-api.sh` against the separately running Rust API service, PostgreSQL 17, Redis 7, the WebSocket
coordinator, and four real CLI-managed workers. The script authenticated with the API token in the CLI profile,
checked `/v1/models`, posted a non-streaming chat completion, and fetched the task record after receiving the result.

The API returned HTTP 200 with a normal `chat.completion` in 24.19 seconds. The generated completion was `A`, usage
reported 8 prompt tokens and 1 completion token, and the response carried `latent0.verified: true`. The stored task
was `completed` after one attempt; PostgreSQL measured 23.94 seconds from task creation to settlement. The API
reserved all four linked workers during execution and released all four afterward. The client was invoked in Shamir
4-party / threshold-2 mode with Freivalds and verified shards enabled. The latest Redis task event had only the
`event_id`, `kind`, `task_id`, `type`, and `user_id` fields.

This is same-host real-component evidence. It does not establish cross-host performance or malicious-worker rejection
for this API request. See [the raw run record](api_cloud_e2e_runs/2026-11-19.json) and the reusable
[`scripts/e2e-cloud-api.sh`](../scripts/e2e-cloud-api.sh).

## Follow-up rerun after encrypted CLI path

On 2026-11-19, reran the same script against the single account API process on `127.0.0.1:18789`, with fresh account
worker heartbeats, PostgreSQL 17, Redis 7, the coordinator and the four CLI workers. It returned HTTP 200 in 37.28 s,
with generated completion `A`, usage 8 prompt / 1 completion token and `verified: true`. Task
`ec902663-e2eb-4cd6-8fc4-1ebad447d099` completed after one attempt. The reusable script remains the exact command;
the raw result summary is in [`api-cloud-e2e-rerun.json`](api-cloud-e2e-rerun.json).

During diagnosis, two API dispatchers sharing one database competed for the same queue: the private E2E API had no
CKKS binary and claimed a plaintext task before failing it. After that test service stopped, the remaining worker
records aged out because their CLI profiles heartbeat the account API at `127.0.0.1:18789`; starting one API there
restored heartbeats and the plaintext run passed. Avoid running multiple task dispatchers against one database.

## Multi-instance rerun with dispatcher election

After adding PostgreSQL advisory-lock election, started two API processes against the same database. The second
logged `another API instance owns the task dispatcher lock; serving API without a second dispatcher`. While both
were running, the primary returned HTTP 200 in 24.45 s with generated `A`, 8 prompt / 1 completion token and
`verified: true`. Task `a1bb2fd0-afa1-4c59-83ab-98dbe0c91ee9` completed after one attempt. The private CLI E2E also
passed during the same two-process run. Raw cloud response summary: [`api-cloud-e2e-multi-instance.json`](api-cloud-e2e-multi-instance.json).
