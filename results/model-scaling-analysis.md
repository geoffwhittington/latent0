# Model scaling (S4)

## Resource plan per model (estimates from `config.json`, `latent0-ckks models plan`)

The estimator reproduces the registered SmolLM2-135M kernel exactly: 230,326,272 weights,
460.65 MB. It covers the worker kernel (16-bit weights with per-row scales), the trusted
client (embedding table, norms and biases only, with a client-only load), the client KV cache,
registration peak RAM and disk. "Fits" refers to this box: about 14–20 GiB of RAM free for
Latent0 after a 4 GiB reserve, with 3 party processes on the same host.

| model | params | protocol | kernel per party | party RAM | client RAM | client KV / 1k tokens | fits 3 parties here? |
|---|---:|---|---:|---:|---:|---:|---|
| SmolLM2-135M | 0.13 B | fused | 0.43 GiB | 0.53 GiB | 0.26 GiB | 92 MB | yes |
| SmolLM2-360M | 0.36 B | fused | 1.21 GiB (registered: 1294.2 MB) | ≈1.4 GiB | – | – | yes (measured) |
| Qwen2.5-0.5B | 0.49 B | fused | 1.55 GiB | 1.77 GiB | 0.73 GiB | 49 MB | yes |
| Qwen2.5-1.5B | 1.54 B | unfused | 2.88 GiB | 3.23 GiB | 1.18 GiB | 115 MB | yes (unfused; fused needs 5.8 GiB per party) |
| Qwen2.5-3B | 3.09 B | unfused | 5.9 GiB | 6.38 GiB | 1.07 GiB | 147 MB | no as 3 copies (20.6 GiB); yes with shared pages |
| Qwen2.5-7B | 7.62 B | unfused | 13.5 GiB | 14.55 GiB | 1.97 GiB | 229 MB | no as 3 copies (46 GiB); ≈16.5 GiB with shared pages |

**Shared weight pages.** The parties of one host hold *identical public* weights.
- Verified shards are now memory-mapped read-only (`W16::Shared`, digest-checked over the
  mapped bytes). With `LATENT0_SHARED_CACHE_DIR`, co-located workers map the same files, so the
  kernel is in RAM once rather than once per party.
- This is a single-host benchmarking aid. In the intended deployment each party is a
  different machine, and the security model requires that.
- When a model does not fit, the planner states the hardware needed instead. For 7B fused:
  3 hosts with ≥27.2 GiB free each, plus 2.7 GiB for the client. For 7B unfused: ≥14.6 GiB each.

## Architecture support
- **Llama family (SmolLM2):** verified end to end, 135M / 360M / 1.7B (earlier sessions).
- **Qwen2 / Qwen2.5:**
  - q/k/v biases are public and added by the client after reconstruction, so the outsourced
    maps stay the same signed linear maps.
  - Other additions: multi-file safetensors, an untied LM head (7B), and a client-only model load.
  - Plaintext check on Qwen2.5-0.5B-Instruct: the answer to "What is the capital of France?"
    is `Paris<|im_end|>`, at 0.108 s/token (2 threads, KV-cached FP32, `local_baseline` example).
  - **Verified Qwen2.5-0.5B on the real stack** (`results/model_runs/qwen05-lan.*`):
    - Setup: 3 CLI workers, Shamir t=2 of 3 with Freivalds, receipts and ledgers, LAN.
    - Decode: 32 tokens at 0.52 s/token, 51 rounds per pass (2·24+2+1), 0 rejected receipts.
    - Output: "The sky is blue because it is a reflection of the sunlight that falls on Earth.
      The Earth's atmosphere scatters and disperses the sunlight, causing it to…"
    - The first request included a 76 s cold worker load (1.67 GB of shards from the CDN to each
      worker).
    - Registration through `models register`: kernel 1666.9 MB (estimate 1664.1 MB), 71 s,
      2.39 GB peak RSS. The registration-peak formula was corrected to match.

## Qwen2.5-1.5B, 3B, 7B (2026-11-19 night)

Registration through `latent0-ckks models register`. Peak RSS was measured with `/usr/bin/time -v`;
logs are in `results/model_runs/register-*.log`.

| model | protocol | kernel (measured / estimate) | registration peak (measured / old estimate) | wall |
|---|---|---|---|---:|
| Qwen2.5-1.5B | fused | 5624.9 / 5619.4 MB | 4.22 / 4.20 GiB | 17 min |
| Qwen2.5-3B | unfused | 6176.1 / 6171.4 MB | 6.93 / 5.02 GiB | 17 min |
| Qwen2.5-7B | unfused | 14146.7 / 14140.6 MB | 11.31 / 9.72 GiB | 31 min |

- Kernel sizes match the estimator to within 0.1%.
- Unfused registration peaks ran 1.6–1.9 GiB above the old formula. The estimator now adds
  2 GiB for unfused registrations.
- Wall times are inflated: the test suite and other registrations ran at the same time.

**Qwen2.5-1.5B verified on the real stack** (`results/model_runs/qwen15-lan.*`):
- **Setup:** fused protocol, 3 CLI workers × 1 thread, Shamir t=2 of 3 with Freivalds checks,
  receipts and both ledgers, LAN, shared weight pages (`--shared-cache-dir`).
- **Decode:** 32 tokens in 42.68 s on the client timer, **1.33 s/token**. Prefill was 40 tokens,
  24 of them reused from the cached system turn, in 8.34 s on the plain protocol.
- **Verification:** 5733 receipts, **0 rejected**, 1911 rounds.
- **Output:** "The sky appears blue because the Earth's atmosphere scatters sunlight in all
  directions, with shorter blue wavelengths being scattered more than longer red wave…"
- **Cold worker load:** 929 s. All three workers copied, hashed and fsynced the same 5.6 GB
  into the shared store at once. Fixed in `5d2d7dd`: a per-shard `flock`, so one process
  fetches and the others wait.
- **API client warm-up:** 197.5 s (signed kernel verification).

**Qwen2.5-3B and Qwen2.5-7B verified on the real stack.** Setup: unfused protocol, 3 CLI
workers × 2 threads, shared weight pages, LAN. Raw data: `results/model_runs/qwen{3b,7b}-lan*`.

| model | run | 32-token decode | s/token | prefill (34 tok, cold) | receipts / rejected | worker load |
|---|---|---:|---:|---:|---|---:|
| Qwen2.5-3B | 1 | 39.74 s | **1.24** | 27.5 s | 13920 / 0 | 270 s (cold) |
| Qwen2.5-7B | 1: client kernel resident | 930.36 s | 29.1 | 163.1 s | 10848 / 0 | 938 s (cold) |
| Qwen2.5-7B | 2: client kernel streamed | 85.72 s | **2.68** | 66.6 s | 10848 / 0 | 147 s (warm store) |

- **Outputs.** 7B: "The sky appears blue because the Earth's atmosphere scatters sunlight in
  all directions, and blue light is scattered more than other colors because it travels a…"
  The SHA-256 is byte-identical in runs 1 and 2. 3B: "…a phenomenon called Rayleigh
  scattering, where shorter blue wavelengths of light are more effectively scattered…"
- **Why run 1 was 10× slow.** The trusted client kept the 14 GB verifier kernel resident
  (15.2 GB RSS) next to the workers' 13.2 GB of shared pages on a 31 GB box whose swap was
  full. The workers' weight pages kept being evicted and re-read from disk.
  - 3B, at 44% of 7B's weights, ran at 1.24 s/token. That predicts about 2.9 s/token for 7B.
  - Fix (`a9b014c`): kernels above 4 GiB are not kept resident in the client. Each Freivalds
    set re-streams the client's own registry copy layer by layer, and every shard is
    digest-checked again.
  - Result: 2.68 s/token, matching the prediction.
  - Cost: client warm-up rose from 498 s to 1562 s (three streams of 14 GB with hashing),
    and a background refill re-reads the model once per session.
- **Worker load fix:** job start no longer hashes cached shards; the digest is checked once,
  when each shard is loaded (`a9b014c`). With the per-shard fetch lock (`5d2d7dd`), co-located
  workers copy each shard once.
- **Plaintext reference** (not measured here): the 7B FP32 forward pass does not fit this
  box's free RAM alongside anything else. The verified private run is the only 7B
  measurement.

## Lifecycle and cleanup (Milestone A)
- `latent0-ckks models fetch` downloads `config.json` first. It refuses a download larger than
  `--max-download-gib` or the disk budget, and records in `.latent0-models/manifest.json`
  whether the snapshot existed before.
- `models register` checks registration-peak RAM and kernel disk against the budgets, then
  records the manifest digest.
- `models cleanup` (with `--dry-run`) removes only:
  - the HF snapshot, if Latent0 downloaded it (pre-existing user copies are never deleted);
  - the recorded registry manifests and aliases;
  - CDN shards that no remaining manifest references.
  It keeps results and metadata.
- Budgets come from `latent0-sysinfo`, capped by `LATENT0_RAM_BUDGET_MB` /
  `LATENT0_DISK_BUDGET_MB`, with `LATENT0_RAM_RESERVE_MB` (default 4 GiB) held back.

## Plaintext reference throughput (this laptop, no privacy, no verification)

| model | threads | decode s/token |
|---|---:|---:|
| Qwen2.5-0.5B-Instruct (FP32, KV cache) | 2 | 0.108 |

Verified Qwen2.5-0.5B on this box: 0.52 s/token, about 4.8× the plaintext reference, with
privacy and verification. Three single-thread workers plus the client share 4 cores here.

Verified decode for comparison (real stack, 3 workers × 1 thread, LAN): SmolLM2-135M 0.33 s/token;
SmolLM2-360M 0.54 s/token.
