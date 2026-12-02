# Public network telemetry

Code: `services/api/src/network.rs`. Storage: `network_samples` (per-minute aggregates) and
`network_counters` (per-minute counters of finished tasks), migrations 0011 and 0012.

## Endpoints (no authentication, read-only, cached)

| endpoint | content | caching |
|---|---|---|
| `GET /v1/network/summary` | current aggregate summary | served from the sampler's in-memory cache; `Cache-Control: max-age=5` |
| `GET /v1/network/history?range=1h\|24h\|7d\|30d` | time series in 1 min / 15 min / 1 h / 6 h buckets | `max-age=30`; ranges are whitelisted |
| `GET /v1/network/stream` | SSE, one `summary` event per sampler period | from the same cache |

Visitors never trigger coordinator or per-worker queries. One background sampler per API
instance refreshes the cache every `LATENT0_NETWORK_SAMPLE_S` seconds (default 10). The
summary carries `age_s` and `stale`: stale when not refreshed for 3 periods.

## Definitions (reproducible)

| field | definition |
|---|---|
| `workers.connected` | workers whose heartbeat is under 20 s old (registered-only workers are not counted) |
| `workers.available` | connected with at least one free session slot |
| `workers.busy` | connected with at least one active task assignment |
| `workers.gpu_capable` | connected workers advertising `accel:gpu` (advertised, not benchmarked) |
| `capacity.cpu_threads_advertised` | sum of advertised permitted threads (`threads:N`) of connected workers |
| `capacity.cpu_threads_available` | the same, scaled by each worker's free slot fraction |
| `capacity.memory_bytes_*` | advertised per-session memory × slots (or × free slots) |
| `sessions_active` | active task assignments (parties × pieces) |
| `models.ready` | offered models while at least 2 independent trust domains are connected; **approximate**, because a quorum also needs enough memory |
| `last_hour.*` | tasks verified or failed and tokens verified in the last hour, from finish-time counters (survive task-row deletion) |

`capacity.basis` is `"advertised"`: these are permitted limits the workers report, **not**
measured throughput. Measured throughput is `last_hour.verified_tokens_per_s`. The whole
summary is labelled `approximate: true`.

## Privacy

- Published: aggregate counts and sums only. Never worker ids, endpoints, IPs, hostnames,
  operator labels or counts per operator, per-worker resources, models or pieces per worker,
  earnings, prompts or schedules. A test asserts that the summary contains only whitelisted
  fields and no identifier patterns.
- No geography.
- Repeated observation: the published values are network-wide sums at 10 s or coarser,
  rounded averages in history buckets. With very few workers a sum can still reveal one
  worker's state; small-network suppression is a possible later addition.
- Retention: `network_samples` and `network_counters` for `LATENT0_NETWORK_RETENTION_DAYS`
  (30); per-worker events for `LATENT0_PERF_EVENT_RETENTION_DAYS` (90). Pruned hourly by the
  sampler.
- Operator data: `GET /v1/workers/{id}/performance` is for the owner (or an administrator)
  only.
