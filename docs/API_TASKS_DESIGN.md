# Account API and task routing

## Services

- `services/coordinator` remains the WebSocket relay/control-plane for worker sessions and the pinned Noise channel.
- `services/api` is a separate tenant-facing service. PostgreSQL is authoritative for users, scoped tokens, worker
  ownership and task state. Redis Streams retain published events; Redis Pub/Sub wakes currently connected worker
  WebSockets. TLS termination is required outside loopback.
- The CLI stores user, contributor and API credentials in an owner-only profile. It registers each worker to the
  coordinator and account API. The account API event socket carries commands and task offers; the CLI applies
  pause/resume/shutdown commands under its local schedule/resource policy.

## Request paths

1. `latent0 auth signup` creates a user, a login token, one contributor token and one API token. Further contributor
   and API tokens can be issued independently and revoked in PostgreSQL by future account-management routes.
2. A worker registers with a contributor token. The API persists ownership, identity key, relay URL and capabilities.
3. `POST /v1/chat/completions` validates an API token and writes a durable task row. The outbox appends a `task.created`
   event to the global Redis stream and pushes a task ID to eligible worker WebSockets. Neither event contains the
   prompt. The API executor leases up to four active parties plus up to four standby replacements in PostgreSQL and
   runs the trusted verified client against their pinned relay endpoints. It commits the ordinary OpenAI completion into the task record and returns
   that completion to the caller. Worker slots release after success or failure; expired leases are recovered after
  an API restart. A PostgreSQL advisory lock elects one chat-task dispatcher per database; additional API instances
  continue serving HTTP and private-task routes without competing for the same plaintext queue. Generic
  `POST /v1/tasks` records and publishes work for other consumers, and its receipt remains asynchronous.
4. The local CLI OpenAI endpoint uses the logged-in user to enumerate that user's online workers, then runs the
   same verified client locally with those relay endpoints. The coordinator only forwards Noise-encrypted worker
   frames.

## Current boundary

The ordinary cloud `/v1/chat/completions` endpoint accepts plaintext intentionally and returns a normal non-streaming
`chat.completion`. The API is a trusted client for this path and can see the prompt. It requires at least two online
workers linked to the API token's account, the coordinator operator credential and a colocated `latent0-ckks` binary.
Task status/results are available through `GET /v1/tasks/{id}`. If a request exceeds the HTTP wait limit, the task
continues and can be polled. The CLI's loopback OpenAI endpoint also returns a normal `chat.completion`.

The opt-in private path is `latent0 api submit PROMPT` (or stdin). The CLI encrypts the full request with
ChaCha20-Poly1305 under a random client key stored only in its 0600 account profile, submits an opaque task envelope,
claims worker slots, runs the verified client locally through those workers, then submits an encrypted result. AEAD
associated data binds each envelope to the account, task ID and request/result direction. The API cannot decrypt or
silently swap payloads between tasks. Its database contains encrypted request/result envelopes; Redis events carry
task IDs and metadata. The API sees the account, task kind, worker IDs and status/timing metadata. The CLI decrypts and
returns the completion. `POST /v1/tasks/{id}/claim`, `/result` and `/release` implement this lifecycle.

Streaming, tools, structured output and native AI SDK data-stream protocol are not implemented; OpenAI-compatible AI
SDK providers can use the supported non-streaming chat contract. Anonymous device claiming and token revocation are
also open. The loopback CLI endpoint keeps prompts local and pipes them to its client over stdin.
