# SDK contract E2E evidence

Ran `npm test --prefix tests/sdk-contract` against the real API at `127.0.0.1:18789`, PostgreSQL, Redis, coordinator,
and four linked CLI workers after a clean `npm ci`. `/v1/models` returned the advertised model. The official OpenAI
SDK 7.60.0 call completed in 24.22 s with a `chat.completion`, usage and `latent0.verified: true`. AI SDK 7.0.177
with `@ai-sdk/openai` 4.0.121 completed in 24.77 s through `generateText`, with `finishReason: length` and one
output token. Both requests were completed and verified in the database.

The AI SDK provider defaults to the OpenAI Responses API; the first run returned 404 at `/v1/responses`, which this
service does not implement. Selecting `provider.chat(model)` correctly targets `/v1/chat/completions`. The contract
test deliberately uses that provider method and only claims non-streaming chat compatibility. The reusable script,
dependency versions and raw task summaries are in this directory and `results/api-sdk-contract-e2e.json`.

## Streaming E2E (2026-11-19)

Ran `npm test --prefix tests/sdk-contract` against the API, PostgreSQL, Redis, coordinator and two real linked CLI
workers with warm verified-shard caches. OpenAI SDK and AI SDK calls both passed in non-streaming and streaming
modes. Both stream consumers received `A`; the OpenAI stream included `latent0.verified: true`, and the AI SDK
reported `finishReason: length`. The two workers were configured for one thread, 35% load, a 2 GiB resident-shard
budget and a 2 GiB disk cache. The API allowed one active cloud generation. During inference, the CKKS client used
about 0.6 GiB RSS; machine memory availability stayed above 20 GiB. All E2E task rows, outbox events, Redis stream
events, temporary logs and test processes were removed after the run.

Build and checks: `CARGO_BUILD_JOBS=2 $HOME/.cargo/bin/cargo build --release`;
`CARGO_BUILD_JOBS=2 $HOME/.cargo/bin/cargo +nightly build --release --bin latent0-ckks` from `ckks/`;
`$HOME/.cargo/bin/cargo test --manifest-path services/api/Cargo.toml` (7 passed);
`CARGO_BUILD_JOBS=2 $HOME/.cargo/bin/cargo build --release --manifest-path services/api/Cargo.toml`;
`node --check tests/sdk-contract/contract.mjs`; and `npm test --prefix tests/sdk-contract` (all four SDK calls
passed). The workspace `target/release/latent0-ckks` worker executable was refreshed from the CKKS build because
the old ignored binary predated the `resident_reuses` readiness field.

This demonstrates the SSE path on real components, but P7 is not marked verified: rate limits and quotas, tool
calls, structured output and independent review remain open.

## Cloud scheduler benchmark (2026-11-19)

The fixed request set in `benchmark-samples.json` covers one-token short and long prompts, a four-token decode, and
a four-request burst. The 2-worker baseline and updated 4-worker E2E runs completed and are recorded in
`../../results/api-scheduler-benchmark-2workers.json` and
`../../results/api-scheduler-benchmark-4workers-current.json`. Both used verified inference, warm caches, one thread
per worker, a 35% smart-load threshold, and 2 GiB worker RAM/cache budgets.

| Workers | Short prompt, 1 token | Long prompt, 1 token | Short prompt, 4 tokens | Four-request burst |
|---:|---:|---:|---:|---:|
| 2 | 25.71 s | 37.43 s | 45.65 s | 102.17 s |
| 4 | 25.98 s | 38.93 s | 47.70 s | 105.10 s |

All responses were verified. Two and four workers had effectively the same latency because each request still ran as
one generation; the four-request burst completed serially at about one request per 25–27 seconds. The long prompt
added about 13–14 seconds over the short prompt, so prefill is a separate latency cost. The four-worker run used the
current minimum three-share t=2 quorum with one spare worker. A previous four-share baseline is preserved in
`../../results/api-scheduler-benchmark-4workers.json`.

The six-worker burst successfully launched two generation processes at once, but the run did not complete. The
logs for temporary workers 5 and 6 show their services pausing under the configured smart-load policy during the
concurrent load, then reconnecting. The two requests remained in `processing` for more than three minutes without
completing.
That run is excluded from speed results. During cleanup I found that the original schema's non-null task reference
made the wrapper's cache-history detach fail for workers that had cached the model. Migration `0006` makes that
reference nullable with `ON DELETE SET NULL`; I then removed the six remaining synthetic tasks, checked that no
matching task rows or Redis events remained, stopped all spawned services, and marked the four test workers offline.
This identifies a worker preemption/recovery issue when multiple worker identities share one constrained host; it
does not establish a six-worker throughput result.

The local test host had 4 CPUs and 30 GiB RAM. Two concurrent client processes each peaked near 0.63 GiB RSS; after
the pause the host showed about 22 GiB available memory. Worker model layers remain sequential within a generation,
so a single worker cannot safely replace a Shamir quorum or speed that generation by parallelizing layer shards.
One worker alone would hold the whole input share and cannot reconstruct a private Shamir result; at least two
workers are needed for t=1 and three for t=2. Per-request timing and token details are in the JSON files linked above.
