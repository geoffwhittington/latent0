# Latent0 — what we learned, and how to build the product

This document is the "morning summary". It describes the system that works, why it works, what it costs, what it does
**not** protect against, and how to turn it into a product. Every number here comes from code in this repository.
The raw data is in `results/`, and the experiment report is `results/REPORT.md`.

Hardware for all measurements: a 2017 laptop, Intel i7-7820HQ (4 cores / 8 threads, AVX2, no usable GPU), 30 GB RAM.
Model: SmolLM2-135M-Instruct (Llama architecture, 30 layers).

---

## 1. The answer in one table

| Mechanism | Works? | What a worker learns | Trust assumption | Measured speed (generation) |
|---|---|---|---|---|
| Keyed orthogonal transform of activations (exp. 1) | computes correctly | **everything**: the prompt is recovered with no key and no weights in 0.03 s, and the key from public weights in 1.6 s | — | ≈ plaintext |
| CKKS homomorphic encryption, client-aided (exp. 2–4) | **yes**: all 30 layers + LM head, 10/10 tokens identical to plaintext, logit err ≤ 9e-5 | nothing (RLWE / IND-CPA) | **none**: secure even if every worker and the coordinator collude | **52 s/token** (single server), ≈ 400× plaintext |
| Additive secret sharing, client-aided (exp. 5) | **yes**: all 30 layers + LM head, 100% top-1 agreement, logit err ≤ 2.7e-3 | nothing from its own share (information-theoretic) | **non-collusion**: privacy breaks only if *all* n workers of a request collude | **0.14 s/token** (2 parties + MAC, local), ≈ 1.15× plaintext compute |

**Recommendation:** build the product on **client-aided additive secret sharing** (section 3). Keep CKKS as a
zero-trust tier for small or high-value workloads. Do not use any "keyed transform" or obfuscation scheme: experiment 1
shows that any transform which preserves an exact public-weight model leaks the input.

---

## 2. Why the obvious approaches fail or are too slow

### 2.1 Obfuscating activations with a secret transform is broken in principle

- **RMSNorm forces the transform to be orthogonal**, and orthogonal maps preserve norms and inner products. The public
  embedding table (49k rows) is a fingerprint: the payload's norms plus its Gram matrix identify every token (attack B1,
  100%, no key, no weights).
- **A worker can recover the key itself.** It holds a working copy of a public model, so gauge-invariant products of
  the weights (QK, OV and MLP "circuits") recover the secret basis from the public weights (attack D2, key error 1e-5).
- Adding internal gauge symmetries changed nothing.

Conclusion: anything that lets a worker run an exact, public-weight model on your data in a fixed hidden basis leaks
the data.

### 2.2 CKKS works but costs about 400× plaintext

- Each linear layer is an encrypted vector × public matrix product: diagonal method, BSGS, about 30–62 rotations. This
  costs 0.2–0.7 s per 576×576 product per token on this CPU, against 0.4 ms in plaintext.
- **Non-linear layers** (softmax, SiLU, RMSNorm) need either polynomial approximations plus **bootstrapping** (measured:
  4.8 s per bootstrap at N=2¹⁵, about 150–300 per token → 12–25 min per token), or a client round trip.
- **The client-aided variant** (the client decrypts, applies the non-linear part, re-encrypts fresh) avoids bootstrapping.
  It is what runs end to end: 200 s prefill (5 tokens), 52 s per generated token, 65 MB of one-time rotation keys, and
  about 8 MB of ciphertext traffic per token per layer group.
- **Distributing CKKS over workers** (exp. 4: column partitions, homomorphic reduce) is correct and gives a 2.6–3.3×
  speedup with 3–5 workers. Beyond about 5 workers on one box, communication becomes the bottleneck (IPC grows linearly:
  1 GB for a 125-token q_proj on 10 workers).
- **Scaled to a 7B model** this is tens of minutes per token. A GPU backend might give 10–100×. That is still far from
  interactive.

### 2.3 Secret sharing works at plaintext speed

- **Weights are public, so linear layers need no interaction.** Each worker multiplies its share by W locally, and the
  shares add up to `W·x`.
- **The client does the cheap non-linear parts** between linear layers, exactly as in client-aided CKKS, and re-shares
  the next input with fresh randomness.
- **Two parties, MAC and fused rounds** give 0.138 s per token, against Candle plaintext at 0.12 s per token on the same
  laptop.
- **Network latency is now the cost:** per-token latency ≈ rounds × RTT + compute.

---

## 3. Recommended architecture: client-aided additive secret sharing

```text
 user device / user-run gateway ("client", trusted, thin)          untrusted workers (consumer CPUs/GPUs)
 ┌──────────────────────────────────────────────┐   share s_1      ┌──────────────┐
 │ tokenizer, embedding table, norm gains       │ ───────────────▶ │ worker A     │ public weights
 │ KV cache (plaintext, local)                  │ ◀─────────────── │ y_1 = W s_1  │
 │ per round: x -> s_1 + s_2 (+ s_3) mod p      │   share s_2      ├──────────────┤
 │            check MAC, reconstruct W x        │ ───────────────▶ │ worker B     │ public weights
 │            RMSNorm scalar, RoPE, softmax,    │ ◀─────────────── │ y_2 = W s_2  │
 │            SiLU, residual                    │                  └──────────────┘
 └──────────────────────────────────────────────┘
   scheduler/marketplace: assigns workers, NEVER relays shares (end-to-end encrypted, client <-> each worker)
```

### 3.1 Protocol (as implemented in `ckks/src/ss.rs` and `ckks/src/full.rs::forward_fused`)

- **Field:** F_p with p = 2⁶¹ − 1.
- **Fixed point:**
  - Weights are quantised once per matrix, |W_q| < 2²⁰. This is public metadata.
  - The client picks the activation scale per round from the actual magnitudes, so the result fits below 2⁵⁹.
  - The client knows the plaintext, so it never needs a truncation protocol.
- **Shares:** `x = s_1 + … + s_n (mod p)`. The first n−1 come from a CSPRNG (ChaCha20 seeded from the OS), and the last
  is `x − Σ` of the others. The shares are fresh every round.
- **Worker kernel:**
  1. Split the share into 3 × 21-bit limbs.
  2. Run f64 FMAs over i32 weights. Every partial sum is an integer below 2⁵², so the result is **exact** in any
     summation order.
  3. Recombine mod p.
  - AVX2 + rayon: 5–11 GMAC/s × 3 limbs on the laptop.
  - Each weight is read once per round for all tokens and for the MAC copy.
- **Integrity (linear MAC):**
  - Per round the client also shares `α·x` for a secret random α ∈ F_p, and checks `Σ y'_i = α·Σ y_i`.
  - A worker that changes its output passes with probability 1/p ≈ 2⁻⁶¹, because it would have to scale its error by
    the unknown α.
  - Tested: tamper, consistent tamper of both shares, and stale-replay are all caught. Without the MAC, tampering goes
    undetected.
- **Integrity, cheaper option (Freivalds check, `--freivalds`):**
  - Per session the client draws a secret random r for every public map M and precomputes `v = rᵀM` mod p once. That
    is one pass of field arithmetic over the weights (done by the client, or by any party that is not a worker of
    this request).
  - Every round it checks `rᵀ·y = v·x` per token in O(rows + cols).
  - A tampered share passes only if `rᵀe = 0`, which has probability 1/p.
  - Workers do **1× compute instead of 2×**. Tested: tamper and replay are caught at the exact round.
  - **It is also strictly stronger.** Attack test `consistent_wrong_weights_pass_alpha_mac_but_not_freivalds`:
    - The α-MAC catches any deviation by one party, even a consistent wrong linear map.
    - The α-MAC misses an identical wrong linear map applied by **all** parties, for example collusion or every worker
      running a wrong model version: `W'(αx) = αW'(x)`.
    - Freivalds, anchored to `rᵀW` from the correct weights, catches both.
  - **Product default: Freivalds.**
  - Worker throughput, full SmolLM2-135M decode step, one 4-core laptop:

    | sessions batched per pass | α-MAC | Freivalds |
    |---|---|---|
    | 1 | 14.9 tok/s | 16.5 tok/s |
    | 2 | 19.3 | 29.7 |
    | 4 | 21.1 | 38.0 |
    | 16 | 21.6 | **43.7** |

    Batching sessions is privacy-neutral, because every share is independently uniform. A single session is
    memory-bandwidth bound: 1 GB of i32 weights per step, 60 ms.
- **Straggler/dropout tolerance (Shamir t-of-n, `--threshold t`):**
  - Shares are points on a random degree-t polynomial, so any t workers learn nothing.
  - The protocol is linear, so workers run the same kernel. The client reconstructs from the **first t+1** answers by
    Lagrange interpolation, so n−t−1 workers may be slow or dead in any round without stalling the request.
  - Measured with one worker slowed by 200 ms per round: additive 3-of-3 gives 12.9 s/token, Shamir t=1, n=3 gives
    0.1 s/token (unaffected).
  - Privacy versus robustness is a dial:

    | configuration | privacy against | stragglers tolerated |
    |---|---|---|
    | additive n=2 | 1 colluder | 0 |
    | Shamir t=1, n=3 | 1 colluder | 1 |
    | Shamir t=2, n=4 | 2 colluders | 1 |
    | Shamir t=2, n=5 | 2 colluders | 2 |

  - **Recommended default for consumer workers: Shamir t=2, n=4 with Freivalds.**
  - **Cheater identification (implemented):**
    1. When the Freivalds check fails, the client collects the remaining answers.
    2. It searches for a (t+1)-subset that passes the check, uses that result (no re-run), and names every party whose
       inclusion breaks the check.
    3. Those parties are banned for the rest of the session.
    - Tested with Shamir t=1/n=3 and t=2/n=4 and one tampering party: the output is correct and the right party is
      identified. This gives the marketplace a cryptographic basis for slashing and reputation.
- **Seed-compressed shares (default for additive sharing):**
  - Parties 1…n−1 receive only a 32-byte ChaCha20 seed per vector and expand it themselves. Only the last party
    receives a full correction share.
  - Client **upload drops by ~n×**. Measured with 2 parties: 12.6 MB → 6.3 MB for 5 tokens. Long prompts need about
    1.6 MB/token of upload instead of 3.1 MB. Download (the output shares) is unchanged.
  - Security becomes **computational** (ChaCha20 PRG) instead of information-theoretic, with the same collusion
    threshold. Set `LATENT0_SS_FULL_SHARES=1` for full-vector shares.
- **Fused rounds:** RMSNorm is a per-vector scalar 1/r applied *after* a linear map, so

  ```text
  round A: [a | h]  -> [W_o a | W_gu' h + (W_gu' W_o) a]       GU  = (·)/rms(h + W_o a)
  round B: [m | h'] -> [W_d m | W_qkv'' h' + (W_qkv'' W_d) m]  QKV = (·)/rms(h' + W_d m)
  ```

  This gives **2 rounds per layer** (62 per token instead of 121). Two is the minimum for any client-aided design,
  because softmax and SiLU each need one barrier. Each input block gets its own fixed-point scale, so both cross
  products land on the same scale and no precision is lost.

### 3.2 Security properties (and what is NOT protected)

**Protected**
- **Prompt, activations and outputs**, against any coalition of at most n−1 workers. This is information-theoretic,
  so it holds against unbounded attackers. Tested: inversion on one share, and on 2-of-3 shares, recovers 0 tokens.
- **Output integrity**, with the MAC (abort on cheating).

**Not protected**
- **Collusion of all n workers of a request.** Tested: 3-of-3 recovers 100%.
- **Metadata:**
  - the sequence length;
  - the number of generated tokens, which includes when generation stops (EOS);
  - which model is used;
  - timing.
- **The model weights**, which are public by design. This only works for open-weight models.
- **Availability:** a worker can refuse or stall. Recovery is the client's job: time out and reassign.

**Collusion math for a marketplace**
- If a fraction f of the worker pool is controlled by one adversary and n workers are drawn at random, a request is
  exposed with probability fⁿ. For f = 10%: n=2 → 1%, n=3 → 0.1%, n=5 → 10⁻⁵.
- This is the central product risk. Mitigations, which can be combined:
  - n = 3 parties. The measured cost is +45% compute on one box, and no extra latency if the parties are separate
    machines.
  - Draw the parties from **disjoint operator classes**: one "anchor" party from a vetted or staked or
    hardware-attested pool, the others from the open marketplace.
  - Make Sybil identities expensive: staking, KYC for anchors, rate limits.
  - Keep the same parties for a whole request. Re-drawing per round multiplies exposure, because *every* round's
    activations reveal the prompt.
  - For users who cannot accept any trust assumption: the CKKS tier.

**Exposure per request vs adversary pool share f** (parties drawn at random; exposure means at least t+1 of the n
are adversarial; additive n-of-n means t = n−1):

| scheme (privacy vs t colluders) | stragglers tolerated | f = 1% | f = 5% | f = 10% | f = 20% | f = 33% |
|---|---|---|---|---|---|---|
| additive n=2 | 0 | 1.0e-04 | 2.5e-03 | 1.0e-02 | 4.0e-02 | 1.1e-01 |
| additive n=3 | 0 | 1.0e-06 | 1.3e-04 | 1.0e-03 | 8.0e-03 | 3.6e-02 |
| Shamir t=1, n=3 | 1 | 3.0e-04 | 7.3e-03 | 2.8e-02 | 1.0e-01 | 2.5e-01 |
| Shamir t=2, n=4 | 1 | 4.0e-06 | 4.8e-04 | 3.7e-03 | 2.7e-02 | 1.1e-01 |
| Shamir t=2, n=5 | 2 | 9.9e-06 | 1.2e-03 | 8.6e-03 | 5.8e-02 | 2.0e-01 |
| Shamir t=3, n=5 | 1 | 5.0e-08 | 3.0e-05 | 4.6e-04 | 6.7e-03 | 4.4e-02 |
| Shamir t=4, n=7 | 2 | 2.1e-09 | 6.0e-06 | 1.8e-04 | 4.7e-03 | 4.3e-02 |

- **Additive n-of-n** gives the lowest exposure for a given n, but cannot tolerate even one slow worker.
- **Shamir** buys availability at some exposure cost. Raise t, which costs more workers, to regain it.
- **Random sampling alone is not enough at f ≥ 10%.** Combine it with operator-disjoint selection and anchor parties.
  If ≥ 1 party per request comes from an anchor pool the adversary cannot enter, exposure is 0 for adversaries outside
  that pool.

**Engineering requirements for security**
- The scheduler must **never relay shares**. A relay that sees every share is the same as all parties colluding. Use
  direct, end-to-end authenticated and encrypted channels from client to each worker.
- Fresh CSPRNG shares and a fresh α every round. Never reuse randomness across rounds or requests.
- Bind the MAC check to every round, and abort on failure. Do not "retry the same shares": retry with fresh shares on
  a different worker.

### 3.3 Performance model

**Per generated token:**

```text
T_token ≈ R × (RTT_client↔worker + max_i T_compute,i) + T_client
R = 2·L + 2         (fused; L = layers; one round for the first QKV, one for the LM head)
```

| | SmolLM2-135M, measured | 7B Llama-class, estimated |
|---|---|---|
| rounds per token R | 62 | 66 |
| worker compute per token | ≈ 0.07 s per party (CPU) | ≈ 0.05–0.15 s per party on a consumer GPU (int8 limb GEMMs, bandwidth-bound) |
| RTT 2 ms (same metro / LAN) | 0.14–0.2 s/token (measured locally: 0.14) | ≈ 0.3 s/token |
| RTT 10 ms (same region) | 1.2 s/token (measured: 5 ms one-way) | ≈ 0.8–1 s/token |
| RTT 50 ms (cross-region) | 3.7 s/token (25 ms one-way) | ≈ 3.5–4 s/token |
| RTT 100 ms | 6.7 s/token (50 ms one-way) | ≈ 7 s/token |

The 7B estimates are not measured. They assume weights stored as int8 or int16, shares split into 8-bit limbs, int8
tensor-core GEMMs with int32 accumulation (exact), and the MAC copy batched with the value shares.

- **Prefill** is compute-bound: about 3 limbs × 2 (MAC) × ~1.85 (fused) ≈ 11× plaintext FLOPs per party, but in big
  efficient GEMMs. Measured: 125-token prompt in 18.8 s with both parties sharing one 4-core laptop.
- **Generation** is latency-bound. So the product must place workers **close to the client**, or put a user-controlled
  client near the workers (the user's own gateway in the same region). The scheduler should optimise RTT, not FLOPs.
- **Throughput:** a worker serves many requests concurrently. Rounds of different requests interleave, so worker
  utilisation is not limited by any single request's latency.

### 3.3b Measured: the recommended configuration (`results/final.md`)

Shamir t=2/n=4, Freivalds, fused rounds. All 4 parties **and** the client run on one 4-core laptop, so compute is 4×
oversubscribed relative to real separate workers. Every run's output is identical to plaintext greedy decoding.

| model | one-way latency | greedy s/token | speculative (local 135M draft, k=4, 55% accepted) s/token |
|---|---|---|---|
| SmolLM2-135M | 0 / 5 / 25 / 50 ms | 0.20 / 1.34 / 3.76 / 6.66 | – |
| SmolLM2-360M | 0 / 5 / 25 / 50 ms | 0.45 / 1.92 / 4.94 / 8.06 | 0.53 / 1.04 / **2.62** / **3.84** |

These are the current defaults (16-bit per-row weights, fused). With the earlier i32 weights 360M was 0.88 s/token
locally and 2.93 s/token speculative at 25 ms.

- **Speculative decoding costs compute but saves rounds.** It is slower locally and about 2× faster from 25 ms one-way
  latency upward.
- **Use it adaptively:** turn it on when RTT × rounds dominates.
- **SmolLM2-1.7B target** (unfused, 4 rounds/layer, 2 parties + Freivalds) at 25 ms one-way latency:

  | draft | per token | rounds per token |
  |---|---|---|
  | none (plain greedy) | 6.7 s | 91 |
  | local 360M | 3.7 s | 30 |
  | **local 135M** | **3.5 s** | 30 |

  - Acceptance is 55% for both drafts, so the cheaper draft wins. Outputs are identical to greedy.
  - **The fused protocol now also uses 16-bit per-row weights.** The cross-term rows are tied to their partner rows
    with one offset δ, and the client encodes the two input blocks δ apart. That halves worker memory, to about
    6.3 GB per party for 1.7B. 1.7B fused at 25 ms one-way:

    | decoding | per token | rounds per token |
    |---|---|---|
    | greedy | 6.3 s | 47 |
    | **+ speculative** | **2.8 s** | **15.6** |

    - Outputs are identical to greedy. At 0 ms: 1.05 s/token.
    - Precision is lower than with i32 (logit err ~1e-2 vs 2.7e-3 on 135M; top-1/top-10 still 100%).
      `LATENT0_SS_I32=1` restores i32.
    - Fused per-round cost on this laptop was higher than the 0-latency compute suggests (133 ms vs ~72 ms per round).
      Likely causes are memory pressure (client 12 GB including its plaintext reference model, plus 2 × 6.3 GB parties
      on a 30 GB machine) and CPU frequency drops during the idle latency waits. The round count (47 vs 91) is the
      structural fact.

### 3.3b' Model scaling (2 parties + Freivalds, all on one laptop, local, greedy)

| model | params | protocol | per generated token | top-1 agreement | max logit err | notes |
|---|---|---|---|---|---|---|
| SmolLM2-135M | 0.135 B | fused | 0.10 s | 100% | 2.7e-3 | |
| SmolLM2-360M | 0.36 B | fused | 0.30 s | 100% | 2.4e-3 | |
| SmolLM2-1.7B | 1.71 B | unfused, i32 weights (19-bit, global scale) | 0.60 s | 6/6 | 1.8e-2 | weights streamed from mmapped bf16 (no full f32 copy); client RSS 11.5 GB including its plaintext reference model |
| **SmolLM2-1.7B** | **1.71 B** | **unfused, i16 weights with per-row scales** | **0.40 s** | **6/6** | **1.1e-2** | half the memory traffic per token, and *better* precision than the global 19-bit scale |

Cost per token grows sub-linearly at this size (12.6× the parameters for 6× the time), because of fixed per-round
overheads. Large models are memory-bandwidth bound on each worker.

**Worker kernel notes.** All kernels are tested bit-exact against an i128 reference (`limb_kernels_are_exact`).
- **i16 weights with per-row scales:** shares split into 2 × 31-bit limbs. f64 accumulation is exact per 64-column
  chunk, then flushed to i64.
- **Batching:** 4 tokens per weight load. Token pairs are looped *outside* the rows of a block, which keeps the limb
  data cache-resident.
- **Result:** on 1.7B, prefill of 75 tokens went from 35 s to 20.9 s, with batched throughput of 15–17 GMAC/s per
  limb pair.
- **Single-token decode is memory-bound:** about 14 GB/s of weights, i.e. the laptop's DRAM bandwidth. On a GPU
  worker, the same structure maps to int8/int16 tensor-core GEMMs over limbs.

### 3.3c Long context (528-token prompt, 2 parties, Freivalds, one laptop)

- **Prefill:** 70.6 s. Party compute was 62 s with two parties sharing 4 cores; client attention and other ops 5.7 s;
  sharing and reconstruction 1.6 s.
- **Generation afterwards:** still 0.1 s/token, with 100% top-1 agreement.
- **Traffic:** about 2 MB of download per prompt token per party, so long prompts are bandwidth-heavy. The output
  shares are dense 61-bit field elements. A smaller field or ring (e.g. 2⁴⁸) would cut that by 25%.

### 3.3d Client bandwidth: the second hard constraint (after RTT)

Per generated token, with additive sharing and seed-compressed shares:

```text
upload_client   ≈ 8 B × Σ_rounds (input width)          one fresh correction share per round, incompressible
download_client ≈ 8 B × Σ_rounds (output width) × n     every party returns a full output share
```

| model | upload/token | download/token (n=2) | measured |
|---|---|---|---|
| SmolLM2-135M (fused) | ≈ 1.2 MB | ≈ 2.4 MB | 6.3 / 23 MB for 5 prompt + 4 generated tokens |
| SmolLM2-1.7B (unfused) | ≈ 2.75 MB | ≈ 10 MB | 27.6 / 107 MB for 5 + 5 tokens |
| Llama-7B class (estimate) | ≈ 6 MB | ≈ 22 MB | – |

**Consequences:**
- A home connection with 20 Mbit/s upload is limited to ≈ 0.4 tokens/s on a 7B model by upload alone. So **the
  client should run on well-connected hardware the user controls**: a home server or office machine, not a phone on
  LTE.
- **Masked-relay aggregation** (implemented, `LATENT0_SS_RELAY=1`, test `masked_relay_correct_and_verified`) cuts
  download from n output shares to 1. Measured: n=2 goes from 23.1 to 11.5 MB, n=3 from 34.6 to 11.5 MB, with
  identical output. Together with seed-compressed upload, **the client's bandwidth is independent of the number of
  parties**, so more parties (better collusion resistance) cost the client nothing. The protocol:
  1. Party 1 sends `y₁ + r` to party 2. The mask r is expanded from a per-round seed that only the client and party 1
     know.
  2. Party 2 sends `y₁ + y₂ + r` to the client, which subtracts r.
  3. Party 2 sees only uniformly masked data, so the collusion threshold is unchanged. Freivalds still verifies the
     final sum.
  4. The cost is one worker-to-worker hop per round, which is cheap if the parties have good links to each other.
- **Upload cannot drop below the information content of the fresh activations.** A smaller field would cut it, at the
  cost of fixed-point headroom. With p ≈ 2⁴⁵: −25% bytes, about 4 fewer bits of activation precision.

**Update: the bandwidth cuts are now implemented (`results/bandwidth.md`).**
- Total client traffic is down about 43–44% with Shamir sharing. Tokens and accuracy are unchanged, and nothing about security or integrity is weakened.
- 360M, n=4, t=2, prefill plus 7 tokens: 185 MB → 105 MB.
- The mechanisms:
  - seed-compressed Shamir shares: t of the n parties get a 32-byte seed;
  - 61-bit packing;
  - only a rotating set of t+1 parties replies, each sending the low k and high c bits of λᵢ·yᵢ. k comes from a rigorous Cauchy–Schwarz bound on |Wx|; the others are hot spares;
  - a 28-bit activation precision cap, with accuracy unchanged.
- Exact Freivalds verification runs on the *reconstructed* result. Any failure or straggler triggers a FETCH of full replies, costing one extra round trip.

### 3.4a Integrity trade-off for thin clients

| | α-MAC | Freivalds |
|---|---|---|
| worker compute | 2× (value + MAC shares) | 1× |
| client needs the weights? | **no** | yes, **once per (model, r)**: stream all weights to compute `v = rᵀW`; 14 GB for 7B at 16 bits |
| catches a single deviating party | yes | yes |
| catches all parties deviating identically (collusion, or a wrong model version everywhere) | **no** | yes |
| cheater identification with Shamir | – | yes (implemented) |

Options for a thin client:
- Use the α-MAC, and rely on per-worker model attestation or hashes for version mismatch.
- Or compute the Freivalds vectors once on a machine the user trusts and ship only `(r, v)` to the client. That is
  about 2 × Σ(rows + cols) field elements: ≈ 6 MB for 7B.
- Never let a worker of the same request compute `v`. Knowing r lets it forge.

### 3.4 What the client needs

- Tokenizer, the embedding table (or an outsourced one-hot × E product, which is linear and so shareable), the norm
  gains, RoPE, the softmax/SiLU code, and the KV cache.
- No large weight matrices. For SmolLM2 that is about 60 MB. For a 7B model it is the embedding table (about 260 MB
  int8) plus the KV cache.
- CPU cost: attention over the KV cache, O(seq × d) per token, plus sharing and reconstruction. In our measurements this
  is under 1% of the time.

---

### 3.5 Splitting the model over workers, run-time assignment, encrypted links

Implemented and tested. Details are in `docs/SHARDING.md`, numbers in `results/sharding.md`.

- **Pieces.** A model is split into S layer ranges (pieces). Each secret-sharing party becomes S workers, one per piece.
  - In the CKKS tier, S servers each hold one piece and receive the same public keys.
  - The client sends round `l` to the worker holding layer `l`, so there are **no extra round trips**. Outputs are
    bit-identical.
  - Memory per worker falls roughly as 1/S. For 360M: 1.44 GB at S=1, 0.53 GB at S=4, 0.32 GB at S=8. For 1.7B:
    7.4 GB at S=1, 4.0 GB at S=2, 2.2 GB at S=4.
  - Speed is unchanged: 360M runs at 0.5 s/token for every S, all on one laptop.
- **Run-time assignment.** Workers start empty. A LOAD message (model id + layer range) tells a worker what to hold,
  and a later LOAD moves the piece without restarting the worker or breaking its link. This is the primitive a
  scheduler needs for failover, rebalancing and switching between models. A mid-session move is tested to leave the
  output bit-identical.
- **Encrypted links.** Every client ↔ secret-sharing worker link is now Noise NK (X25519, ChaCha20-Poly1305) with a
  pinned worker key.
  - This closes the "eavesdropper on all links adds up the shares" gap.
  - Tested: 0/64 share windows are visible on the wire, against 64/64 with plaintext links.
  - Tampered, replayed, reordered and dropped frames are rejected.
  - No measurable speed cost.
- **What you can claim.**
  - CKKS tier: *end-to-end encrypted*, with the model split over servers. No worker can decrypt anything.
  - Secret-sharing tier: *encrypted in transit, and split across independent workers while processed*. This is not
    "end-to-end encrypted", because it relies on non-collusion.
- **New security rule from sharding.** Every layer's input reveals the prompt. Collusion therefore has to be counted
  per layer group: the t+1 workers holding the same layer for different parties.
  - Assign each party wholly to one operator.
  - Then splitting the model does not multiply exposure.

### 3.6 Verified model shards and untrusted execution (Experiment 6, `docs/EXPERIMENT6.md`)

**Distribution**
- The coordinator owns the model registry. `registry register` quantises the model exactly as the worker kernel does. It cuts the result into **size-targeted shards** (a maximum shard size per deployment; shards come out close to it) and writes them content-addressed to a **CDN** (a directory for now).
- It signs a manifest (Ed25519, canonical JSON) covering: the revision, the kernel bytes, the execution plan, and every tensor and shard digest.
- **Workers ship with no model.**
  - They prove a persistent identity and advertise their CPU, RAM and cache.
  - They receive a signed JOB, fetch only their piece's shards from the CDN, verify every byte against the manifest, and cache by digest. A warm cache downloads nothing.
  - They keep **as many shards in RAM as their budget allows, unloading the least-recently-used first**.

**Correctness**
- Correctness comes from the client's own Freivalds check against the registry's weights. Signatures and receipts only give attribution.
- A worker running modified weights with perfectly valid receipts is caught, blocked and replaced (6.3 s with a cold cache on 135M). The round completes from verified shares.

**Bookkeeping**
- A persistent share-exposure ledger stops any identity or operator from ever holding two share slots of one job, including through retries and replacements. Sybils remain an assumption (§5).
- Every verified round is an HMAC-chained checkpoint. Late results from abandoned workers are rejected as stale.

**Cost**
- About 5% per token at 25 ms one-way latency.
- About 3% more download (receipts).
- Cold job setup ≈ 10–20 s per 462 MB piece on this laptop, warm ≈ 5 s. Warm setup is dominated by re-hashing the cache, which the spec requires.

## 4. Product roadmap

1. **Protocol hardening**
   - ~~Authenticated, encrypted transport from client to each worker~~ (done: Noise NK, section 3.5). Still needed:
     worker keys from a signed registry instead of the spawn pipe, and real network sockets. (Done in experiment 6:
     signed model registry, CDN shards, worker Ed25519 identities and receipts. The *link* key still comes over the
     spawn pipe, and the Ed25519 HELLO is not yet bound to the Noise handshake hash.)
   - Request and round IDs inside the MAC'd transcript.
   - Session keys, and timeouts with re-sharing.
2. **Worker runtime**
   - GPU kernel: int8 limb GEMM (CUDA or wgpu) and an exactness test suite.
   - Weight loading for any Llama/Mistral/Qwen-style open model. The code is architecture-specific today.
   - Batching across concurrent requests.
3. **Client SDK** (Rust, then WASM/mobile), with the KV cache, tokenizer and non-linear ops. Expose an
   OpenAI-compatible API **locally** on the user's machine (localhost gateway). The trusted part must not be a hosted
   gateway.
4. **Scheduler/marketplace**
   - Latency-aware worker matching (RTT ≤ 10–20 ms).
   - Operator-disjoint party selection with anchor pools.
   - Staking or reputation, and redundancy-based audits.
   - The MAC already gives cryptographic integrity per round, so payment can be tied to MAC-verified rounds.
5. **Zero-trust tier:** CKKS client-aided with GPU backends, for small models or embeddings and classifiers, where
   400× is affordable.
6. **Research (cutting rounds):**
   - Worker-side MPC for SiLU, between co-located workers with low-latency links, using client-dealt Beaver triples.
     This could reach 1 client round per layer.
   - Speculative decoding to amortise rounds across several tokens.

## 5. Open questions / honest limits

- **The trust model is non-collusion.** It is not cryptographic hardness. Whether a marketplace can make "all n parties
  of a request are one adversary" sufficiently unlikely is a product and economics question, not a crypto question.
- **Metadata leakage** (lengths, timing, model) is unavoidable in all tested designs without padding and dummy
  rounds, which cost extra.
- **Our CKKS parameter claim** (N=8192, log QP ≈ 169, ~128-bit) follows the HomomorphicEncryption.org table. We did not
  run the lattice estimator.
- **The 7B numbers are extrapolations.** The next experiment should run a 1–8B model on a real GPU worker over a real
  network.

## 6. Library notes (CKKS tier)

Background knowledge, not re-verified in this session. Check versions before relying on it.

- **poulpy** (Rust, used here). Has CKKS with bootstrapping (presets N=2¹⁵/2¹⁶), BLAS-style encrypted
  matrix ops, AVX2/AVX-512 and GPU backends, and a bivariate torus representation with bit-level budget accounting.
  It needs nightly Rust (`f128`). Its API changes quickly (0.x).
- **OpenFHE** (C++). The most complete CKKS: bootstrapping, scheme switching, threshold FHE. Using it from Rust needs
  FFI.
- **Lattigo** (Go). Mature CKKS with bootstrapping and multiparty/threshold CKKS.
- **Microsoft SEAL** (C++). CKKS without bootstrapping.
- **TFHE-rs** (Rust). Boolean and integer FHE with programmable bootstrapping. Good for exact small non-linearities
  (e.g. lookup tables), poor for large linear algebra.

For the CKKS tier, poulpy with a GPU backend is the natural next step from this code base.

## 7. Security argument for the secret-sharing tier (sketch, for review)

**Setting.**
- One honest client.
- n workers, of which a set C (|C| ≤ t) is corrupted by an adversary who may deviate arbitrarily. For additive
  n-of-n sharing, t = n−1.
- Public information: the model weights W, the architecture, and the protocol schedule (which op runs in which
  round, the number of tokens per round, and when the session ends).

**Privacy (passive or active corruption of C).**
- In every round the client draws a *fresh* sharing of the encoded vector x:
  - **additive:** n−1 uniform shares plus a correction;
  - **Shamir:** a uniform degree-t polynomial with constant term x.
- For |C| ≤ t, the shares C receives are **uniformly distributed and independent of x** (perfect hiding). The
  sharings of different rounds use independent randomness, so the joint view across all rounds is also independent
  of all x's.
- Everything else C sees is public (W, the schedule), its own computations (functions of its own view), or nothing
  at all: workers never see reconstructed values, the client never sends them anything derived from reconstructed
  values except fresh sharings, and the abort decision is independent of the data (below).
- So C's view is **perfectly simulatable** from public information.
- With **seed-compressed shares** the shares of parties 1…n−1 are PRG outputs, so the argument becomes
  computational: ChaCha20 is assumed to be a secure PRG.

**Integrity (Freivalds).**
- For each public map M the client holds a secret uniform r and v = rᵀM, where M is the exact integer matrix the
  workers use, and v is computed from the correct weights.
- If the reconstructed y = Mx + e with e ≠ 0, the check `rᵀy = v·x` fails unless `rᵀe = 0`. For a fixed nonzero e and
  r uniform and unknown to C, that has probability 1/p.
- The adversary learns nothing about r: it never sees r, and the only feedback is abort, which happens on the first
  failed check. Over R rounds the union bound gives a forgery probability ≤ R/p. For R = 10⁶ that is about 4·10⁻¹³.
- The check passes for any e only if all workers deviate in a way whose effect lies in r's null space. They cannot
  aim for that without knowing r.

**Abort and selective failure.**
- Whether the check fails depends on the error e that C injected and on r. It does not depend on x, because the
  error added to a share passes through the linear map independently of the shared value. Aborts therefore leak
  nothing about the data.

**What is assumed, not proven.**
- Non-collusion: |C| ≤ t.
- Authenticated, confidential client↔worker channels. Without them a network attacker sees every share, which is
  equivalent to full collusion.
- The client's CSPRNG is secure.
- The client implementation itself is trusted and side-channel-free.
- Metadata (lengths, timing) is public by assumption.
