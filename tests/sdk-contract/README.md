# Latent0 API SDK contract check

This live contract check exercises the supported non-streaming API using the OpenAI Node SDK and AI SDK with the
OpenAI-compatible provider. It checks `/v1/models`, the standard chat completion response, usage and Latent0's
verified task metadata. Each SDK request runs a real verified inference, so the check takes roughly two inference
durations.

```sh
npm ci --prefix tests/sdk-contract
LATENT0_API_URL=http://127.0.0.1:8788 \
LATENT0_API_KEY="$(jq -r '.api_tokens[0]' "$XDG_CONFIG_HOME/latent0/account.json")" \
npm test --prefix tests/sdk-contract
```

Requires a running account API, PostgreSQL, Redis, coordinator, and at least two fresh linked workers. This does not
test streaming, tool calls or structured outputs; those are not implemented by the API yet.

See [RESULTS.md](RESULTS.md) for the latest real-service run.

## Repeatable cloud API benchmark

`benchmark-samples.json` defines fixed short, long-prefill, decode and four-request burst cases. The runner records
per-request end-to-end latency, first text delta, prompt/completion token counts, verified status and aggregate batch
throughput. Its task rows and Redis events are cleaned automatically after the run.

Run it against the local stack and linked workers using a dedicated synthetic account profile:

```sh
XDG_CONFIG_HOME=/tmp/l0full/xdg \
LATENT0_API_URL=http://127.0.0.1:18789 \
scripts/e2e-cloud-benchmark.sh
```

The default output is `results/api-scheduler-benchmark-latest.json`; set `LATENT0_BENCHMARK_OUTPUT` to preserve a
separate run. Repeat with 2, 4 and 6 available workers to measure worker-group scheduling and burst queueing. The
four requests are submitted at once; execution concurrency follows the available three-worker t=2 quorums. A local
machine may pause co-located workers under smart-load limits, so a multi-group run can expose host-level scheduling
limits as well as API behavior. The wrapper deletes chat tasks created by the selected profile during the run, so
use a synthetic test account.
