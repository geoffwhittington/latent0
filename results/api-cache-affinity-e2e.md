# API worker cache affinity E2E

Date: 2026-11-19

## Change under test

The verified worker keeps RAM-resident shards when it receives the same signed model piece and execution plan
again in one worker process. READY records report the signed model digest, piece, shard inventory and cache counters;
the client checks the inventory before accepting the signed load receipt. The account API records successful READY
inventory and prefers recently warm workers for later plaintext requests to the same model. `/v1/workers` exposes the
recorded inventory. Private submissions do not disclose their model to the API and do not use this affinity hint.

## E2E setup and command

Separate API process, PostgreSQL 17 database `latent0_cache_e2e`, Redis 7, coordinator at `127.0.0.1:18788`, and
six real CLI-linked workers. The API used the real `latent0-ckks` verified inference client and the local CDN/cache.
The batch used three sequential requests, each generating one token from the same prompt.

```sh
XDG_CONFIG_HOME=/tmp/l0cache/xdg \
LATENT0_API_URL=http://127.0.0.1:18790 \
LATENT0_E2E_RUNS=3 scripts/e2e-cache-affinity.sh
```

Raw responses: [`api-cache-affinity-e2e.json`](api-cache-affinity-e2e.json).

## Results

| Run | Request seconds | Selected workers | Verified cache hits | Misses | Downloaded bytes | Mean READY seconds/worker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.966 | same four | 136 | 0 | 0 | 4.793 |
| 2 | 25.724 | same four | 136 | 0 | 0 | 4.825 |
| 3 | 25.350 | same four | 136 | 0 | 0 | 4.918 |

Each worker has 34 model shards, so 136 hits per run means all four selected workers reused all 34 verified disk
cache entries. The scheduler consistently selected the same four of six linked workers. Average API request time was
25.347 seconds.

This is warm-cache stability evidence, not a cold-versus-warm latency comparison. Earlier diagnostic requests
populated the six workers' disk caches before this batch. The data show that the coordinator avoids repeat shard
downloads; they do not show a lower end-to-end time than the previous scheduler. READY still takes about 4.8–4.9
seconds per worker. The current worker service launches an isolated `ss-party` process per WebSocket session, so RAM
resident `QMatrix` objects do not persist across separate API tasks. The separate worker-level test
`repeated_same_piece_job_reuses_verified_resident_shards` exercises RAM reuse when the same long-lived worker process
receives the same signed piece twice.

## Further speed opportunities

- Keep a verified worker process/session alive across API requests so the already loaded `QMatrix` objects survive;
  the current per-connection process boundary prevents this and needs an explicit session lifecycle design.
- Measure cold and warm runs from a clean, controlled cache and compare download bytes, READY time and request time.
- Reduce secret-sharing protocol round trips and reply bytes. Prior API evidence has 62 round trips and roughly
  103 MB downloaded per generated token; this is likely a larger latency/bandwidth target than local disk hits.
- Add placement signals for queue depth, RTT, recent verified completion and available RAM, then benchmark them
  against cache affinity so warm placement does not overload one worker set.
- Consider proactive preloading only after the coordinator has a safe, bounded LOAD command and an eviction policy;
  this implementation remains demand-loaded by the signed JOB.

## Checks

- API unit tests: 5/5 passed.
- API release build passed.
- Real three-request cloud API batch: 3/3 HTTP 200, verified completions.
- The isolated worker RAM-reuse regression test passed twice during implementation:
  `cargo +nightly test --test verified repeated_same_piece_job_reuses_verified_resident_shards -- --nocapture`
  from `ckks/` (each run takes about 3 minutes due to real registry/shard setup).

This is implementation and E2E evidence for the optimization slice. It does not verify the broader product plan or
demonstrate a cold-to-warm latency reduction.
