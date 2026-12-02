# Model sharding and encrypted links — measurements

- **Hardware:** one 2017 laptop (i7-7820HQ, 4 cores / 8 threads, 30 GB RAM, no GPU). The client and **every** worker process run on it at once, so per-token times include all workers competing for 4 cores.
- **Prompt:** "The capital of Finland is". Greedy decoding with Freivalds verification on every round.
- **Accuracy:** every generated token in every run matched plaintext top-1 (0 mismatches over all runs).
- **Worker memory** is each worker process's resident set after loading its piece.

## Secret-sharing tier: model split into S pieces per party (SmolLM2-360M, Shamir t=2 of n=4)

| pieces per party (S) | worker processes | memory per worker | s/token (local) | round trips (prefill + 7 tokens) | client upload / download |
|---|---|---|---|---|---|
| 1 | 4 | 1.44 GB | 0.5 | 528 | 67 / 89 MB |
| 2 | 8 | 0.70–0.87 GB | 0.5 | 528 | 67 / 89 MB |
| 4 | 16 | 0.34–0.53 GB | 0.5 | 528 | 67 / 89 MB |
| 8 | 32 | 0.11–0.32 GB | 0.5 | 528 | 67 / 89 MB |

- **Memory per worker falls roughly as 1/S.** Round trips, bandwidth, speed and outputs stay the same.
- **Sharding does not add latency.** The client already talks to the workers every round. It sends each round to whichever worker holds that layer.

## Larger model: SmolLM2-1.7B (Shamir t=1 of n=3)

| S | worker processes | memory per worker | s/token (steady state) |
|---|---|---|---|
| 1 | 3 | 7.4 GB | 1.6 |
| 2 | 6 | 3.5–4.0 GB | 1.6 |
| 4 | 12 | 1.4–2.2 GB | 1.7–4.3 (noisy: 12 workers + a 12 GB client on 4 cores, swapping) |

- **S=4 on one 30 GB box:** the first attempt was OOM-killed. 12 workers loading at once, plus a client that also holds the f32 model for the plaintext comparison, exceed 30 GB. On separate machines each worker loads independently, so this does not arise.
- **Fix:** `LATENT0_LOAD_PARALLEL=k` loads at most k workers at a time. With k=3 the S=4 run completed: all tokens
  matched plaintext, and memory per worker fell to 1.4–2.2 GB.
- **1.6 s/token vs 0.4–0.6 s/token earlier:** the earlier runs used 2 parties. This configuration runs 3 full parties plus the client on 4 cores and 30 GB, near the memory limit.

## Link encryption overhead (Noise NK, ChaCha20-Poly1305)

| SmolLM2-360M, n=4 t=2, S=1 | s/token | upload / download |
|---|---|---|
| encrypted links (default) | 0.5 | 67 / 89 MB |
| plaintext links (`LATENT0_SS_PLAIN_LINKS=1`) | 0.5 | 67 / 89 MB |

- **No measurable cost.** Each frame adds 20 bytes (≤ 64 KB frames), and ChaCha20 is far faster than the matrix products.

## Re-assigning pieces at run time

- **Setup:** SmolLM2-360M, S=2. Started as `[0..17), [17..33)`. After the prefill, `--reassign 0:6,6:33` told all 8 running workers to load new pieces.
- **Timing:** the reload took 27.5 s, with all 8 workers loading at once on 4 cores, mostly building the fused product matrices.
- **No restart:** workers kept running, the encrypted links stayed open, and no keys were re-sent.
- **Correctness:** generation continued with identical outputs.
- **Memory after the move:** 0.37 GB for the small piece and 1.21 GB for the large one.

## CKKS tier (end-to-end encrypted) split over S servers (SmolLM2-135M)

| S | pieces (layers; 30 = LM head) | memory per server | s/token | client upload (incl. 65 MB keys per server) |
|---|---|---|---|---|
| 1 | 0..31 | 10.7 GB | 51.3 | 302 MB |
| 2 | 0..19, 19..31 | 5.4 / 5.8 GB | 52.2 | 367 MB |
| 3 | 0..13, 13..26, 26..31 | 4.0 / 4.0 / 4.1 GB | 51.1 | 432 MB |

- **Memory:** the encoded public matrices are split, so per-server memory falls. Fitting `RSS = K + M/S` to the three runs gives M ≈ 10.0 GB of encoded matrices (split across servers) and a fixed K ≈ 0.65 GB per server. K is mostly the prepared public rotation keys: 65 MB as uploaded, expanded into the NTT domain for computation. Every server needs the whole key set, because every layer uses the same rotations. Earlier text said "2–3 GB"; that was an overstatement.
- **Upload:** grows by one copy of the public keys (65 MB) per server, once per session.
- **Speed:** unchanged at about 51 s/token. The encrypted pipeline is visited in order for one stream. With many users, the pieces work on different users' tokens at the same time, giving pipeline throughput.

## Tests (`ckks/tests/sharding.rs`, `ckks/src/channel.rs`)

- **Exactness:** sharded logits are bit-identical to unsharded.
- **Isolation:** each worker's decrypted transcript contains only its own LOAD and requests for layers in its piece. The LM head goes to the last piece. A 1/3 piece needs well under the whole model's memory.
- **Mid-session re-assignment:** the output is bit-identical, and the small piece uses less memory.
- **Eavesdropper:**
  - 64 × 32-byte windows of what each party decrypted are searched for in the raw link bytes. With encryption, 0/64 are found.
  - Positive control with plaintext links: 64/64 are found.
  - Wire overhead is < 0.1%.
- **Link attacks:** a bit flip, reordered frames, a replayed frame, a dropped frame, a reflected frame and a wrongly pinned worker key are all rejected.
- **CKKS split over 2 servers:** top-1 matches plaintext and logit error is < 1e-2.
