# Experiment 6: verified model shards and untrusted worker execution (measurements)

**How these were measured**
- **Hardware:** one 2017 laptop (i7-7820HQ, 4 cores / 8 threads, 30 GB RAM, no GPU). The client and **all** workers run on it at the same time.
- **Network:** "Latency" is **simulated** one-way latency per message (the client sleeps 2×latency per round). This is local IPC plus sleeps, not a real WAN. Nothing here is a GPU or real-WAN measurement.
- **CDN:** a local directory (`file://`). CDN "transfer" therefore measures disk-to-disk copying with hashing, not a network.
- **Workload:** prompt "The capital of Finland is", prefill plus 4 generated tokens (1.7B: 3), Freivalds on every round.
- **Accuracy:** **every run's next-token predictions matched the plaintext baseline (top-1).**
- **Raw data:** one JSON per run in `results/exp6_runs/` (`summary.json` collects them). Scripts: `bench_verified.sh` and `bench17.sh`, reproduced in §6.

## 1. Registration (coordinator, once per model)

| model | protocol | shard target | tensors | shards (size min / mean / max) | kernel bytes | prepare time | of which hashing the source files |
|---|---|---|---|---|---|---|---|
| SmolLM2-135M | fused (2 rounds/layer) | 16 MiB | 180 | 34 (6.5 / 13.6 / 16.8 MB) | 462 MB | 10.3 s | 1.2 s |
| SmolLM2-135M (test registry) | fused | 8 MiB | 180 | 67 | 462 MB | ≈10 s | — |
| SmolLM2-1.7B | unfused (4 rounds/layer) | 64 MiB | 97 | 76 (0.2 / 45.1 / 67.1 MB) | 3,425 MB | 84.5 s (4.4 GB peak RSS) | 15.3 s |

- **Manifest size:** 107 KB for 135M. Verifying its signature and recomputing every shard digest takes 3–20 ms on a worker.
- **`registry verify`:** re-checking signature, plan and all 34 shards of 135M (462 MB) takes 2.05 s.

## 2. SmolLM2-135M: verified vs classic, cold vs warm caches

**Per-token time.** Median wall time per generated token (s). Workers = Shamir parties: n=2 (t=1), n=3 (t=1), n=5 (t=2).

| one-way latency | n=2 classic | n=2 verified (warm) | n=3 classic | n=3 verified (warm) | n=5 classic | n=5 verified (warm) |
|---|---|---|---|---|---|---|
| 0 ms (local IPC) | 0.14 | 0.19 (cold run) / 0.35* | 0.18 | 0.23 | 0.28 | 0.34 |
| 5 ms | — | 1.36 | — | 1.56 | — | 1.90 |
| 10 ms | — | 2.02 | — | 2.22 | — | 2.62 |
| 25 ms | 3.71 | 3.88 | 3.90 | 4.11 | 4.28 | 4.53 |
| 50 ms | — | 6.84 | — | 7.05 | — | 7.65 |

\*The n=2 warm run at 0 ms was noisy (0.35 s); the n=2 cold run of the same configuration took 0.19 s. At 0 ms everything shares 4 cores, so ±0.1 s is noise.

**What the per-token numbers show**
- **Verified mode costs about 5% per token at 25 ms**: receipts, per-round nonces and checkpoint records.
- **Latency-bound:** 62 rounds × 2 × latency dominates. At 50 ms one way, that is 6.2 s of pure waiting per token.

**Job setup.** Per worker, max over workers; the cold and warm columns are separate runs.

| n | cold: shards downloaded (total) | cold: misses | cold: job setup (download + verify + preload) | warm: downloaded | warm: hits | warm: job setup | disk cache per worker |
|---|---|---|---|---|---|---|---|
| 2 | 924 MB | 68 | 9.8 s | **0 MB** | 68 | 4.6 s | 462 MB |
| 3 | 1,386 MB | 102 | 15.5 s | **0 MB** | 102 | 4.7 s | 462 MB |
| 5 | 2,310 MB | 170 | 19.3 s | **0 MB** | 170 | 6.9 s | 462 MB |

- Warm setup is dominated by **re-hashing the cached shards**. Every cached file is verified before use, as the spec requires.
- Hashing runs at about 110 MB/s per worker with software SHA-256 while several workers compete for 4 cores. This CPU has no SHA extensions.
- The digests are checked again when shards are loaded into RAM, and for cold runs once more when downloaded.

**Overheads (n=3, t=1, whole run: 248 rounds, 496 receipts)**

| item | cost |
|---|---|
| receipt signing (workers, Ed25519) | 0.03 s total at 0 ms (≈65 µs/receipt); 0.12–0.13 s at 5–50 ms (≈250 µs/receipt) |
| receipt verification (client) | 0.034 s total (≈70 µs/receipt) at 0 ms |
| receipts on the wire | +0.5 MB download, +0.2 MB upload (≈+3% / +2%) |
| Freivalds setup, client: rᵀW for all 121 maps | classic 3.5 s from HF; **verified 10.7 s**, because every reference shard is re-hashed against the manifest and every tensor digest recomputed |
| Freivalds checks, client, all rounds | 5 ms (0 ms latency) to 18 ms |
| checkpoint ledger | 194.5 KB for 248 rounds (≈785 B/round), JSONL, HMAC-chained |
| worker memory (RSS) | 0.49 GB (verified, shards resident) vs 0.56 GB (classic) |
| client upload / download | n=3: 12.35 / 18.78 MB verified vs 12.01 / 18.28 MB classic |

**Failover (n=3, slot 1 runs modified weights, valid receipts)**
- The worker was caught by the per-party Freivalds check in the first round in which it was active.
- It was blocked and replaced by a fresh worker with a cold cache: 462 MB downloaded, verified and preloaded in **6.3 s**.
- The round was answered from verified shares, with no restart.
- That run's prefill took 6.8 s, which includes the replacement. Per-token time afterwards was unchanged (0.23 s).

## 3. RAM-budget scaling (LRU of resident shards), 135M, n=3

| worker RAM budget | worker RSS | resident loads / evictions per worker | s/token | output |
|---|---|---|---|---|
| unlimited (≈70% of free RAM) | 0.49 GB | 34 / 0 | 0.2 | — |
| 100 MB | 0.12 GB | 136 / 129 | 2.8 | identical tokens |
| 60 MB (test) | < ½ of unlimited | > 50 / > 0 | — | bit-identical logits |

- **Sequential access is the worst case for LRU.** A forward pass touches every shard in order, so when the piece is larger than the budget, every shard is reloaded from disk once per token.
- **What the LRU is for:** absorbing pieces that are somewhat too big, and switching between models. The scaling tool for a model much larger than a worker is sharding into pieces, so that each worker's piece fits its budget (`docs/SHARDING.md`).

## 4. SmolLM2-1.7B

Unfused protocol (4 rounds/layer; the fused product matrices would roughly double each worker's footprint). Prefill plus 3 tokens.

| configuration | s/token | worker RSS | job setup per worker | downloaded | client Freivalds setup |
|---|---|---|---|---|---|
| n=2 classic, 0 ms | 0.59 | 3.47 GB | — (reads HF itself) | — | 24 s |
| n=2 verified **warm**, 0 ms | 0.74 | 3.45 GB | 45.7 s | **0 MB** (152 hits) | 74 s |
| n=2 verified warm, 25 ms | 7.88 | 3.45 GB | 45.4 s | 0 MB | 73 s |
| n=2 verified cold, 0 ms | see note | 3.45 GB | 105 s | 10.3 GB* | 94 s |
| n=3 classic, 0 ms | 0.85 | 3.47 GB | — | — | 24 s |
| n=3 verified **cold**, 0 ms | 1.00 | 3.45 GB | 146 s | 10.3 GB (3 × 3.4 GB) | 75 s |
| n=3 verified **warm**, 0 ms | 1.07 | 3.45 GB | 99 s | **0 MB** (228 hits) | 81 s |
| n=3 verified warm, 25 ms | 8.75 | 3.45 GB | 95 s | 0 MB | 82 s |

**Per-token cost and output**
- Verified mode costs **+12–25% per token locally** (classic at 25 ms was not run for 1.7B, so there is no measured comparison there).
- All tokens matched plaintext.
- Upload and download match classic within 1–2%: 37.2 / 61.2 MB vs 36.9 / 60.6 MB for n=3.

**Setup is the expensive part at this size.**
- Before use, every byte is hashed: by the client (its reference weights), on download, and again from the cache.
- Software SHA-256 on this CPU (no SHA extensions), shared by 3–4 processes, reaches only about 100 MB/s per process. That puts 3.4 GB at 30–35 s per pass.
- Options, none implemented:
  - hash with SHA-NI/AVX2 assembly (`sha2` `asm` feature), or BLAKE3 (several GB/s);
  - verify on download only, and treat later cache re-checks as an optional integrity scrub. Wrong weights are caught by Freivalds anyway; the cache re-hash only protects against *accidental* corruption on an untrusted machine;
  - have the client compute rᵀW once per *model* rather than per session, and keep it secret.

**\*The n=2 cold run hit a bug, since fixed.**
- One worker missed the soft straggler deadline in a busy round and was treated as having missed its lease. It was replaced by a cold worker: 3.4 GB more downloaded, and a 76 s pause in the first generated token.
- A follow-up 5-worker run (RAM capped at 1.5 GB per worker, below the 3.4 GB piece) turned this into a **replacement loop** that saturated the machine, and was stopped by hand.
- **The fix:**
  - Missing the hedge deadline now only escalates the round to the spares and demotes the worker.
  - Replacement happens only when a reply is later than the **lease** (`LATENT0_LEASE_MS`, default 30 s) or the process exits.
  - At most `LATENT0_MAX_REPLACEMENTS` (default 8) replacements are allowed per session; after that the session stops with an error instead of churning.
- The lease test passes with the new rule.

**5 workers × 1.7B do not fit this 30 GB box.** 5 × 3.4 GB of workers plus a 10 GB client is too much, and that configuration was not measured. Capping RAM below the piece size forces LRU reloads of the whole piece every token, so the right tool there is sharding into pieces (`--shards`) on separate machines.

## 5. Adversarial results (`ckks/tests/verified.rs`, all passing)

| attack | outcome |
|---|---|
| modified model weights (receipts valid, digests claimed correctly) | rejected by Freivalds, worker blocked and replaced, logits identical to the honest run |
| wrong quantisation scales | rejected (Freivalds); a manifest with a changed `frac` fails the signature check |
| modified execution plan (worker runs another layer's matrices) | rejected (Freivalds); a manifest with a changed plan fails the signature check |
| modified output share | rejected (Freivalds) |
| modified output **and** forged metadata (receipt claims the honest output) | receipt rejected ("output digest mismatch") and Freivalds would catch it |
| replay of the previous round's receipt | rejected ("attempt id mismatch") |
| job id altered in a signed receipt | rejected ("signature invalid") |
| validly signed receipt for another job | rejected ("job id mismatch") |
| receipt naming another model revision | rejected ("model digest mismatch"); a job naming a different model digest than its manifest is refused by the worker |
| manifest signed by another key | refused by workers |
| corrupted download (in transit) | digest mismatch, retried, accepted on the clean retry |
| CDN serves a corrupted shard every time | the worker never executes it; the job fails ("does not match the signed digest") |
| missing shard on the CDN | the job cannot execute ("not available on the CDN") |
| corrupted / truncated file in a worker's cache | detected on use, deleted, re-downloaded (only those 2 shards) |
| interrupted download | resumed from the `.part` file |
| worker disappears mid-session | replaced (reason "worker process exited"), session continues, logits identical |
| worker answers after its lease | replaced; its late replies rejected as stale; one accepted checkpoint per round |
| two workers return conflicting results (n=4, t=2, two bad) | both identified per party, round answered from verified shares |
| additive n-of-n with a bad worker | round fails, worker replaced, round retried **with the same shares**, identical logits |
| worker identity holding slot 0 offered as replacement for slot 1 | refused by the exposure ledger, another eligible worker used; the blocked cheater is refused in the next session too |

**False acceptance of the verifier** (real 576×576 registry tensor, 2,000 randomized wrong outputs):

| challenge | accepted |
|---|---|
| full-field r (production) | **0 / 2000** (theory ≤ 1/p ≈ 4e-19 per trial) |
| r ∈ {0,1} (weak positive control) | 985 / 2000 (theory ½) |
| r known to the adversary (positive control) | a null-space forgery is accepted, which is why r never leaves the client |

**CKKS key-holder check (`ckks/tests/ckks_verify.rs`, phase 10 PoC)**

| case | residual (τ = 1e-3) | result |
|---|---|---|
| honest server | 2.5e-7 | accepted |
| one weight +50× mean \|w\| | 7.0e-3 | rejected |
| one row scaled 1.5× | 7.7e-3 | rejected |
| 1% of weights sign-flipped | 0.18 | rejected |
| one weight +1e-6 (below the noise floor) | 2.3e-7 | accepted (limitation) |

- The server matvec takes 0.2 s. The client check takes 5.3 µs after a one-off rᵀW.

**These tests are evidence, not a security proof.** Assumptions and open attack paths are in `docs/EXPERIMENT6.md` §5–§7.

## 6. Reproduce

```bash
./latent0-ckks registry register --model HuggingFaceTB/SmolLM2-135M-Instruct --max-shard-bytes 16777216
./latent0-ckks registry register --model HuggingFaceTB/SmolLM2-1.7B-Instruct --unfused --max-shard-bytes 67108864
LATENT0_WORKERS_ROOT=$PWD/.latent0-workers/b LATENT0_REPORT_PATH=r.json \
  ./latent0-ckks generate "The capital of Finland is" --max-new-tokens 4 --shares 3 --threshold 1 --verified --latency-ms 25 --report
cd ckks && cargo test --release --test verified -- --test-threads 1 && cargo test --release --test ckks_verify
```
