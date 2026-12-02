# CLI and coordinator API: first vertical slice

The first product target is a native CLI contributor and the Rust coordinator API it talks to. Web and hosted
inference API work is deferred. This coordinator is separate from `services/api`, which will later host inference
requests.

## First API contract

- `GET /health`: process liveness; no credentials.
- `POST /v1/workers/register`: authenticated worker identity, direct endpoint, capabilities, configured limits, schedule and platform.
- `POST /v1/workers/{id}/heartbeat`: authenticated live state and resource usage.
- `GET /v1/workers`: authenticated operator inventory, ordered by worker id.
- `DELETE /v1/workers/{id}`: authenticated worker deregistration.
- `GET /v1/workers/{id}/session`: authenticated WebSocket pairing endpoint. The registered worker connects
  outbound with `x-latent0-session-role: worker`; a client connects with `...: client`. The coordinator pairs one
  client with the waiting worker and forwards frames unchanged. The response includes `relay_connected` in worker
  inventory/status records.

The coordinator persists its registry snapshot to `.latent0-coordinator/workers.json` (override with
`LATENT0_COORDINATOR_STATE`) and binds to `127.0.0.1`; external binding requires an explicit operator choice and TLS
termination. A coordinator bearer token is required for every worker and inventory endpoint. The separate
`services/api` owns account tokens, user-linked worker inventory and durable tasks; see
[`API_TASKS_DESIGN.md`](API_TASKS_DESIGN.md). No prompts, token IDs, shares or inference payloads belong in the
coordinator registry or heartbeat schema.

## Relay and privacy boundary

Both sides authenticate with the configured bearer token. The client pins the worker Noise identity from the
registration record, completes Noise_NK through the relay, and carries typed controls and encrypted worker bytes.
The relay does not terminate Noise or inspect inference payloads. The current API uses one operator bearer token for
all workers and clients and keeps registrations in memory; it is an MVP control plane, not a public multi-tenant
service. Put TLS/WSS in front of non-loopback deployments.

## CLI progression

1. Worker config and policy: schedules, CPU/thread cap, RAM and disk-cache budgets, plus pause/status.
2. Register and heartbeat through this API; `worker run` opens an outbound relay session by default and applies its
   schedule and resource caps. `--relay-mode false` selects a direct WebSocket listener for diagnostics.
3. `latent0 auth signup/login` stores account credentials; worker registration mirrors worker identity and relay URL
   to the account API. `latent0 api serve` exposes loopback OpenAI chat/models routes and uses the user's registered
   workers for verified local inference. Cloud task dispatch is recorded and pushed through Redis, but automatic
   claiming/result settlement is still open.

The worker host remains an adapter around the research `ss-party` process. The coordinator relay is transport
infrastructure; task lifecycle and execution move through the account API and Redis. Transport messages use
`latent0-proto`.
