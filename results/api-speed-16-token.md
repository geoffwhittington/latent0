# Cloud API speed sample: 16 output tokens

Date: 2026-11-19. One real, same-host streaming request through the cloud OpenAI-compatible API, backed by
PostgreSQL, Redis, the coordinator and two linked CLI workers with warm verified-shard caches.

## Configuration

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Prompt: “In exactly four concise sentences, explain how rain forms from ocean water to falling drops.”
- `max_tokens=16`, `stream=true`
- Two workers, each limited to one thread, 35% load, 2 GiB resident-shard budget and 2 GiB disk cache
- One cloud generation at a time

## Result

| Measure | Result |
|---|---:|
| Completion tokens (API usage) | 16 |
| End-to-end request time | 124.67 s |
| Time to first streamed text delta | 25.09 s |
| Completion tokens / end-to-end time | 0.128 tokens/s |
| Verified | yes |
| CKKS client peak RSS (sampled) | about 0.63 GiB |
| Available system memory during run | about 20 GiB |

The throughput divides all 16 completion tokens by total request time, including setup and time to first delta. This
is a single sample, not a steady-state benchmark. The response hit the 16-token cap and included visible model
control-token strings, so this measures the current pipeline rather than answer quality.

## Cleanup

Removed the test task and its outbox/Redis events, temporary logs/configuration, API/coordinator processes, worker
hosts and CKKS client. No test process or temporary test directory remained after the run. Existing worker profiles,
identities and warm caches were kept.
