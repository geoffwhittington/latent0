# Credits, scoped tokens, the single binary and the SDK

Status: implemented 2026-11-20 (overnight). Evidence: `results/overnight-2026-11-20.md`.
Not yet independently reviewed; see "Open issues".

## One executable

`latent0` (built from `apps/cli`, `cargo build --release -p latent0-cli`) is the whole product
on a user's machine:

| What | Where it runs |
|---|---|
| private client (tokenize, embed, share, client-side nonlinear ops, Freivalds, receipts) | in the `latent0` process (`latent0_engine::daemon::run`) |
| contributor party host (verified shards, signed receipts, share arithmetic) | in the `latent0` process (`latent0_engine::node`), one thread per relay slot |
| research experiment 1 commands (`encrypt`, `process`, `attack`, ...) | in-process (`latent0::cli`) |
| engine experiments (`generate`, `speculative`, `registry`, `models register`, ...) | in-process (`latent0 engine ...`, `latent0_engine::cli`) |

Gone: the `latent0-worker` service binary and its `ss-party` child per contributor, and the
`latent0-ckks generate` child per local request. Two child-process uses remain and are
deliberate:

* Experiment 1's processor child (`worker-payload`, `attack-worker`): it is the experiment's
  key-isolation boundary (the processor must never load the private key). It re-executes the same
  `latent0` binary, so it isn't a separate executable.
* Local multi-party simulations (`generate --shares N` without remote endpoints) start N party
  processes of the same binary to stand in for N machines. Product paths never do this.

The CKKS tier (experiments 2 and 4) needs nightly Rust and is behind the `ckks` cargo feature
of `latent0-engine`. The product binary builds on stable without it.

Why the contributor's process boundary could go: the boundary separated the party computation
from the program that received network bytes. Both are the contributor's own code, and both
hold only shares of other users' data and no key. The privacy and verification properties come
from the protocol: Shamir shares with one slot per operator, Noise links, Freivalds checks and
signed receipts. Process isolation never provided them. Resource limits are enforced in-process:
memory-budget LRU, thread pool and disk-cache limit.

## SDK (`crates/latent0-sdk`)

The CLI is a thin layer over this crate; the desktop app and third-party Rust apps use it
directly.

```rust
let creds = latent0_sdk::Credentials::resolve(None, None)?;          // profile / env / --token
let api = creds.inference_api()?;
let client = latent0_sdk::PrivateClient::prepare("HuggingFaceTB/SmolLM2-135M-Instruct")?;
let prompt = latent0_sdk::chat_prompt(client.model_id(), &[ChatMessage { role: "user".into(), content: "Hi".into() }]);
let outcome = latent0_sdk::run_prompt(&api, &creds.coordinator()?, &client, &prompt,
    RunOptions { model: None, max_tokens: 64, start_contributing: None, max_wait: None, poll: Duration::from_secs(2) },
    &mut |event| println!("{event:?}"), &mut |delta| { print!("{delta}"); Ok(()) })?;

let contributor = latent0_sdk::Contributor::start(ContributorConfig { /* name, limits, token */ }, Some(events_tx))?;
```

Other languages implement the same thing over HTTP and the WebSocket protocols below. The
private client itself, which does the secret sharing and verification, is Rust. A WASM build is
the route to JS (P5).

## Tokens and scopes

| token | made by | may |
|---|---|---|
| login (`kind=user`) | `signup`, magic link | everything, including creating tokens |
| `inference` scope | `latent0 token create --scope inference` | quote, sessions, settle, balance, usage, models |
| `contribute` scope | `--scope contribute` | register workers, heartbeats, relay tickets, balance |
| both | `--scope both` | both of the above |

Legacy `api` and `contributor` tokens keep working: an api token counts as inference, a
contributor token as contribute. Per-run overrides are `--token`, `LATENT0_API_TOKEN` (inference)
and `LATENT0_CONTRIBUTE_TOKEN` (contribution); they never change the saved profile.

## Credits

Credits are integers in an append-only ledger (`credit_ledger`); a balance is its sum.

* **Price** is set in milli-credits per prompt token and per completion token by model size, for
  example SmolLM2-135M at 0.05 / 0.2 and Qwen2.5-7B at 1 / 4. `LATENT0_PRICE_MILLI=p,c`
  overrides it.
* **Reserve before running.** `POST /v1/sessions` reserves the worst case (all `max_tokens`
  generated) atomically, holding the user row lock. A request with too few credits gets
  `402 {"code":"insufficient_credits","available","required"}`.
* **Settle after.** `POST /v1/sessions/{id}/settle` charges the actual cost, never more than the
  reservation, and releases the rest. A session that fails before a verified result is charged
  nothing. Unsettled sessions expire after their lease (1 h). The reservation is released, and
  more than 5 expiries in 24 h blocks new sessions.
* **Earn only from verified work, paid by a requester.** 80% of a charge
  (`LATENT0_WORKER_SHARE_PERCENT`) goes to the owners of the session's assigned workers (or the
  spares it offered), in proportion to the replies the client verified. A reply counts after its
  signed receipt is checked; workers that failed a Freivalds check (`cheater_endpoint_keys`) get
  nothing. The remaining 20% is the network fee. Nothing is minted for being online, so idle
  contributors earn nothing.
* **Grants and purchases**: `LATENT0_SIGNUP_GRANT_CREDITS` (default 0) and an admin endpoint
  `POST /v1/admin/credits/grant`. Real payments are out of scope until a payments, KYC and tax
  decision.

### `latent0 run --contribute`

1. Quote. If enough credits are available, reserve, run and settle.
2. Otherwise, with `--contribute`: start an in-process contributor in the network pool and
   report earnings as they arrive (`✓ Compute task completed: +N credits`). When enough is
   available, reserve and run. The contributor keeps serving until the command exits.
3. `--max-wait 30m` bounds the wait. On timeout the command reports insufficient credits, exits
   with code 3, and charges nothing.
4. Without `--contribute` it fails immediately with the same message and a hint.

A contributor is never guaranteed work. It earns only when someone else's (or its own
account's) verified session uses it.

`latent0 do` (agentic tasks) is not implemented. It needs a tool sandbox and a budgeted,
replenishable reservation across many sessions. The intended design: reserve a session budget,
top it up through contribution when it runs low, and settle per step.

## Network pool scheduling and Sybil limits

`POST /v1/sessions` schedules from the requester's own workers plus every worker that advertises
`pool:network` (`latent0 contribute` does unless `--private`). The trust domain (operator) of
another account's worker is the account itself (`user:<id>`), and self-declared operator labels
are ignored for other accounts. One account therefore never holds two share slots of a job.

**Honest limit:** accounts are cheap. An attacker with many accounts could, in principle, place
t+1 workers into one quorum and reconstruct a prompt. Mitigations not built yet: probation tiers
that keep new or unproven accounts out of the same quorum, stake or verified identity for pool
workers, and placement that spreads quorums across networks and ASNs. **Until then the open
network pool should be treated as a demo-grade trust model.** Self-hosted operator networks
(operator labels plus `--private`) keep the previous guarantees.

## Wire protocol for implementers

All JSON over HTTPS, `Authorization: Bearer <token>`.

| call | body | answer |
|---|---|---|
| `POST /v1/users` (no auth) | `{"email"?}` | `{user_id,user_token,contributor_token,api_token}` |
| `POST /v1/tokens` (account) | `{label,scopes:["account"\|"inference"\|"contribute", ...]}` | `{token_id,token,scopes}` |
| `GET /v1/tokens` (account) | | `{data:[{token_id,label,scopes,created_at,current}]}` |
| `DELETE /v1/tokens/{id}` (account) | | 204 |
| `GET /v1/credits` | | `{balance,held,available,earned_total,spent_total,recent:[...]}` |
| `POST /v1/credits/quote` | `{model,prompt_tokens,max_tokens}` | `{model,reserve,available,sufficient}` |
| `POST /v1/sessions` | `{model,prompt_tokens,max_tokens,shares?}` | `{session_id,reserved,shares,threshold,pieces,piece_plan,workers:[{id,endpoint_url,public_key}],spares,relay_tickets:{worker_id:ticket}}`, 402 or 503 |
| `POST /v1/sessions/{id}/settle` | `{prompt_tokens,completion_tokens,workers:[{worker_id,verified_replies}],outcome}` | `{charged,released,paid:[...],fee}` |
| `POST /v1/workers/register` | `{worker_id,public_key,endpoint_url,capabilities}` | `{worker_id,state}` |
| `POST /v1/workers/{id}/heartbeat` | `{state:"available"\|"paused"\|"offline"}` | 204 |
| `POST /v1/workers/{id}/relay-ticket` | | `{ticket,expires_in_s}` |
| `GET /v1/usage` | | `{sessions:[...],daily:[...]}` |
| `POST /v1/tokens/revoke` | `{tokens:[raw tokens]}` | `{revoked}`: a login token revokes any of its account's tokens, any other token only itself (`latent0 logout`) |
| `POST /v1/auth/device` (no auth, 10 per IP per minute) | `{client_name?}` | `{device_code,user_code,verification_uri,verification_uri_complete,expires_in,interval}` |
| `POST /v1/auth/device/lookup` (login token) | `{user_code}` | `{client_name,requester_ip,requested_at,age_s}` (shown before approving) |
| `POST /v1/auth/device/approve` (login token) | `{user_code,deny?}` | `{state,client_name,requester_ip,requested_at}`; 404 for a wrong, used or expired code. Attempts count before they run (per user and per IP, 10 per 10 min), then 429 |
| `POST /v1/auth/device/token` (no auth) | `{device_code}` | `{user_id,user_token}` once; otherwise 400 `{error: authorization_pending\|slow_down\|access_denied\|expired_token\|invalid_grant}` (RFC 8628 §3.5) |

Coordinator: register and heartbeat at `POST /v1/workers/register` and
`/v1/workers/{id}/heartbeat`. Relay sockets are at `GET /v1/workers/{id}/session` (WebSocket,
`x-latent0-session-role: worker|client`, bearer = relay ticket). Inside the relay, the session
is the Noise NK link plus the party protocol (`docs/WORKER_LINK_DESIGN.md`,
`docs/TRANSPORT_DESIGN.md`).

Relay tickets (`latent0_proto::ticket`): `l0t1.<b64url(claims)>.<b64url(HMAC-SHA256)>`. The
claims are `{w,r,exp,sid?}` with a TTL of at most 15 min. The API mints them; coordinators check
them. CLI processes never hold the coordinator master token.

## Open issues

* Settlement trusts the client's reported verified reply counts. A client can only redistribute
  its own reserved credits, and cannot inflate its balance or pay workers outside its session.
  It can underpay or omit workers. Next step: settlement carries the workers' signed final
  receipts, which the API checks with the workers' keys.
* A session that fails after text was delivered (e.g. the caller disconnects mid-stream) settles
  as `aborted`. It is charged for the prompt plus the delivered tokens (counted by the client),
  and workers are paid from their attestations under the job id the failure carries
  (`daemon::FailedJob`). `latent0 worker run` now attests usage like `latent0 contribute`.
* **Device login is phishable by design** (as every device-code flow): approving a code someone
  else started gives them a full login to the account (credits, tokens, payout account).
  Mitigations: the approver sees the requester's name (restricted characters), address and age
  first, and the CLI asks for confirmation. Not built yet: e-mail on approval, re-authentication
  for payout changes, device tokens with a narrower scope, and the website's `/link` page.
  Accounts are cheap, so the per-user approval limit alone does not stop distributed guessing.
  The per-IP limit helps; with L live codes each guess hits with probability L/2.56e10.
* Expired sessions pay workers nothing. Charging part of the reservation for expired sessions
  would protect workers better.
* The client needs the signed registry locally (`LATENT0_REGISTRY_DIR`). Public clients need it
  served over HTTPS from the CDN, with the registry key pinned in the binary or profile.
* `serve` streams (OpenAI SSE chunks; `tests/sdk-contract/serve-stream.cjs`). Device-code login
  works (`scripts/e2e-device-login.sh`). The website still needs its `/link` approval page; until
  then, approve with `latent0 login --approve CODE`.
* Contributor `stop()` stops accepting new sessions. Idle relays close only at process exit.

## Placement and collusion (review 2026-11-21)

- **Region tags are self-declared.** A region is used only when it offers 3 × `shares`
  independent operators, and the global pool is the fallback when the regional plan does not
  fit. Region therefore cannot shrink the pool to a few attacker accounts. It is still a hint,
  not a guarantee: verifying it needs measured RTT or IP geolocation.
- **MB slicing** multiplies the number of accounts holding a given party's share by R (see
  `docs/MB_SLICING.md`). Treat it as part of the open-pool Sybil risk.
