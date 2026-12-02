# Private CLI API submission E2E

Date: 2026-11-19. This verifies the opt-in CLI encrypted submission path. The ordinary cloud
`/v1/chat/completions` route remains plaintext and is separate.

## Setup and command

- PostgreSQL 17 and Redis 7 in the existing local Docker Compose services.
- Coordinator at `127.0.0.1:18788` and four real CLI-managed workers.
- Account API at `127.0.0.1:18789` in a Debian container as UID/GID 65534. Only the API executable
  was mounted; the account profile and client key were not accessible in the container.
- Ran `scripts/e2e-private-api.sh` with `LATENT0_API_URL`, `LATENT0_COORDINATOR_URL`,
  `LATENT0_COORDINATOR_TOKEN` and `XDG_CONFIG_HOME` set for the local E2E services.
- The script generated a random prompt sentinel, submitted it through `latent0 api submit`, checked
  that the task completed and verified, then searched the task API response, Postgres row and Redis
  task events for the sentinel.

## Result

- Task `94a5d80e-07f9-4000-a89a-67ee2d1d3216` completed; `verified: true`; one token returned (a newline).
- Prompt sentinel absent from the task response, Postgres task data and Redis task events.
- CLI timings: create 18 ms, claim 9 ms, inference 25.522 s, result upload 17 ms, total 25.570 s.
- Inference report: 62 round trips, 8.093 s prefill wall time, 102,719,460 bytes down and
  51,227,652 bytes up. This one-token run did not report per-generated-token timing.
- These are same-host measurements. The serialized model/round traffic dominates this request; measured
  request/claim/result API overhead is negligible by comparison. Lower RTT between client and workers,
  persistent warm sessions, fewer bytes per round, and speculative decoding are likely improvement areas;
  the latter two require separate measurements before claiming gains.

## Limits and follow-up

- This demonstrates that the API process, running without the local profile mounted and under another
  UID, could complete an encrypted task without seeing the prompt. It does not protect against a compromised
  CLI host, OS administrator, or malicious workers, and it is not cryptographic encryption of inference.
- During diagnosis, two API dispatchers shared one database. The private-only API dispatcher claimed the plaintext
  request despite lacking the CKKS binary, so that task failed with generic metadata. After stopping it, stale
  worker heartbeats caused a request to remain queued until the account API restarted at the URL in worker profiles.
  With a single dispatcher and fresh heartbeats, the plaintext E2E passed again; see [`api-cloud-e2e.md`](api-cloud-e2e.md).
- Raw private run output is recorded in [`api-private-e2e.json`](api-private-e2e.json). It contains no prompt,
  key, or token.

## Same-database multi-instance rerun

After adding advisory-lock election for the cloud dispatcher, the private submission was rerun through the primary
API while a second API instance was serving the same database. Task `5b16179b-e6cf-4973-99ee-a65891356da5`
completed with `verified: true`; sentinel checks again passed. It took 26.074 s total (26.031 s inference), used
62 round trips, 8.590 s prefill wall, 93,757,404 bytes down and 46,747,812 bytes up. API create/claim/result took
17/8/15 ms. This demonstrates both private and plaintext paths while a second service process is present; the
advisory lock leaves only one cloud task dispatcher active.
Raw output summary: [`api-private-e2e-multi-instance.json`](api-private-e2e-multi-instance.json).
