# Cloud API speed work (2026-11-19)

Goal: make verified cloud chat usable without weakening privacy (Shamir t=2 of 3 shares,
Noise NK end-to-end links through the coordinator relay) or integrity (Freivalds on every
outsourced linear map, signed load/round receipts, exposure ledger, checkpoint ledger).

All numbers come from one 2017 4-core laptop (i7-7820HQ, 30 GiB RAM): API, PostgreSQL, Redis, the
coordinator, the CKKS client and three CLI workers, each worker limited to one thread and
2 GiB RAM/cache. They are same-host measurements, not WAN or multi-host results. Model:
SmolLM2-135M-Instruct. Every response in every run below was verified, with zero rejected receipts.

## Where the time went (before)

The 2-worker baseline (`api-scheduler-benchmark-2workers.json`) measured 25.7 s for a one-token
answer and about 6.6 s per extra token. Profiling the same verified protocol showed:

| cost | before | cause |
|---|---:|---|
| per relay round | ≈100 ms | Nagle + delayed ACK on every WebSocket hop (client, coordinator, worker) |
| client setup per request | 11–12 s | a new client process re-read, re-hashed (3×) and re-assembled 462 MB of signed shards |
| worker setup per request | 4.7 s | a new `ss-party` process per session re-read and re-hashed its shards |
| prefill | ≈0.12 s/token | one-thread worker arithmetic (plus the 25-token default system turn on every request) |
| decode compute | 160 ms/token/worker | exact share kernel spilled accumulators to memory |

## Changes

| commit | change | effect |
|---|---|---|
| `c4c3814` | `TCP_NODELAY` on every relay/WebSocket socket; row-major Freivalds `rᵀW` | relay decode 7.0 → 0.35 s/token; 5-token prefill 9.2 → 1.0 s |
| `a63429c` | persistent isolated party host per worker; sessions framed over its pipes | worker load 4.7 → 0.03 s on a warm host |
| `b491a14` | long-lived verified client (`latent0-ckks serve-client`) owned by the API; ChatML template; stop at end of turn; relay reconnect without the 409/2 s gap | client setup 11 s → 0.001 s; no failed burst requests |
| `e36943a` | client-side prefix KV cache (per account, plus the public default system turn); workers preload their last signed piece at startup | short chat prefill 4.6 → 1.7 s; repeated prompt 0.8 s; warm first request after a worker restart |
| `27cadf3` | exact single-token kernel: register accumulators, vector exact reduction, Mersenne combine | kernel 160 → 95–100 ms/token; relay decode 0.335 → 0.25 s/token |
| `c0b2b38` | event-driven task dispatch; workers freed before bookkeeping | burst request spacing ≈1.4 → ≈1.0 s |
| `89e78c5` | fixes from the independent review (empty-session hang, prefix-cache scoping/TTL/provenance, relay pairing races) | correctness and safety, no speed change |
| `92b6e41` | BLAKE3 for per-round receipt digests and checkpoint binding; plain-op prefill under a newly signed plan | 171-token prefill 14.4 → 10.5 s (relay); local decode ≈0.21 s/token |

What stays the same in every session: fresh Noise handshake, fresh job id and exposure-ledger
admission, signed load receipt per worker, signed receipt and checkpoint for every round, and fresh
secret Freivalds vectors (precomputed, never reused). The verified kernel used for Freivalds still comes
from the coordinator's signed registry with every shard re-hashed. The client only keeps it in memory
between sessions. Workers enforce the signed plan; for example, they refuse non-plan operations.
Prefix reuse is scoped per account, so timing cannot reveal another account's prompts.

## End-to-end benchmark (OpenAI SDK, streaming)

Run with `scripts/e2e-full-stack.sh` and 3 workers. Raw output is in [`api-benchmark-3workers-fast.json`](api-benchmark-3workers-fast.json)
(the latest run, after `92b6e41`). The "before" columns are the previous runs with the old code.

| case | before, 2 workers | before, 4 workers | now, 3 workers |
|---|---:|---:|---:|
| short prompt, 1 token | 25.71 s | 25.98 s | 8.43 s on the first request after re-registration (one-time worker reload); warm 0.4–2.1 s |
| long prompt (172 tokens), 1 token | 37.43 s | 38.93 s | **10.51 s** |
| short prompt, 4 tokens | 45.65 s | 47.70 s | **2.55 s** |
| four-request burst | 102.17 s | 105.10 s | **5.54 s** (2.14 / 3.23 / 3.93 / 5.54 s) |
| short prompt, 32 tokens (new case) | – | – | **9.36 s** (first text 1.91 s, 0.236 s/token) |

Per-task phases from the API log of the same run:
- New short chat: 37 tokens, 24 of them reused from the cached public system turn; prefill 0.98 s; client wall 1.33 s.
- Repeated prompt: 36 tokens cached; client wall 0.43–0.83 s.
- Long prompt: 172 tokens, plain prefill, 9.40 s.
- 32-token decode: 7.55 s.

Every response was verified, with zero rejected receipts. The full `verified` suite (10/10) and the
`bandwidth` suite (5/5) pass with the BLAKE3 digests. Neither suite is mocked: they cover malicious
workers, tampering, replacement and both ledgers.

Accuracy note: plain-op prefill and fused prefill quantise the intermediate sums differently, so their
logits differ slightly. On the test prompt the maximum difference was 6.6e-3, with top-1 unchanged;
both paths are fully verified. The earlier "max |logit error| ≈ 1e-4" figure does not describe
plain-prefill output; against plaintext, both paths stay within the existing ~1e-2 bound.

Run-to-run variance on this shared host is noticeable: the 32-token case took 9.36 s in one run and
12.27 s (decode 9.98 s) in the next, with the same code.

Negative result, recorded so it is not retried blindly: model-free prompt-lookup speculative decoding
gives only 1.19 tokens per pass on six chat prompts (`ckks/examples/lookup_accept.rs`). A fixed-width
verification pass costs about 1.5× a single-token pass here, so it would lower throughput; a variable
width would leak per-step metadata to workers.

## Limits and next steps

- Prefill is still compute-bound on one worker thread (≈0.055 s/token with plain ops here). Workers with
  more threads are the next lever. At high RTT, raise `LATENT0_PREFILL_PLAIN_MIN`: plain prefill adds
  60 rounds.
- Bursts still run serially: three workers make one t=2 quorum.
- On this single host, three workers share one memory bus and four cores. Separate hosts would remove
  that contention, but add WAN round-trip time (62 rounds/token fused).
