# Client bandwidth of the secret-sharing tier: before and after

- **Setup:** prompt "The capital of Finland is", prefill + 7 generated tokens, Freivalds verification on every round. Everything runs on one laptop with local links (Noise-encrypted).
- **Download is the honest wire count:** every byte that reached the client, including replies the client did not need. The old `download` statistic counted only the t+1 replies it used. The legacy path (`LATENT0_SS_LEGACY_WIRE=1 LATENT0_SS_ACT_BITS=0`) still sends all n replies.
- **Same output:** every run produced the same tokens, all matching plaintext top-1. Max |Δlogit| vs plaintext is unchanged (for example 360M: 7.78e-3 before, 7.83e-3 after).

| model | parties | upload before → after | download before → after | total | bits per reply element |
|---|---|---|---|---|---|
| SmolLM2-135M | Shamir t=1 of n=3 | 28.3 → 18.0 MB | 53.9 → 28.8 MB | 82.2 → 46.8 MB (**−43%**) | 64 → 51.0 |
| SmolLM2-135M | Shamir t=2 of n=4 | 37.8 → 18.1 MB | 72.0 → 44.0 MB | 109.8 → 62.1 MB (**−43%**) | 64 → 52.0 |
| SmolLM2-360M | Shamir t=1 of n=3 | 50.4 → 32.0 MB | 88.7 → 47.3 MB | 139.1 → 79.3 MB (**−43%**) | 64 → 51.2 |
| SmolLM2-360M | Shamir t=2 of n=4 | 67.1 → 32.1 MB | 118.4 → 72.4 MB | 185.5 → 104.5 MB (**−44%**) | 64 → 52.2 |

- **Unchanged:** time per token (0.2 s for 135M, 0.4–0.5 s for 360M), round trips, and outputs.
- **Escalations:** none of the runs above needed one.

## What changed, and why security and integrity are unaffected

1. **Seed-compressed Shamir shares (upload).**
   - A uniformly random degree-t polynomial with f(0) = x corresponds one-to-one with its values at t non-zero points, and those values are uniform and independent.
   - So parties 1..t get only a 32-byte ChaCha20 seed, and their share is the seed's expansion. Parties t+1..n get f(xᵢ) in full.
   - The joint distribution of the shares is **identical** to before, so privacy against any t parties is unchanged. A seed reveals exactly the share it encodes.
   - Effect: n full vectors per round become n−t. Additive sharing already did this.
2. **61-bit packing.** Field elements mod 2⁶¹−1 are sent in 61 bits instead of 64. This is lossless.
3. **Only t+1 parties reply, with compact replies (download).**
   - Each round has an *active set* S of t+1 parties. They receive the Lagrange weight λᵢ and send `λᵢ·yᵢ mod p` truncated to its low k bits plus its top c = ⌈log₂|S|⌉+2 bits.
   - **Reconstruction is exact:**
     - The integer identity Σ uᵢ = Y + M·p holds with M ∈ [0, |S|].
     - The high bits give M exactly.
     - Because p ≡ −1 (mod 2^k), the low bits give Y mod 2^k.
     - |Y| < 2^(k−1) then gives Y.
   - **k comes from a rigorous bound** the client computes itself: |W_q x_q| ≤ max_r ‖W_q[r]‖₂ · ‖x_q‖₂ (Cauchy–Schwarz), using public row norms. For fused rounds it is the sum over both blocks.
   - **Spares:** the other n−t−1 parties are hot spares. They receive their share (a seed when possible), compute, and keep the result. The spare role rotates every round, so every party is regularly checked.
   - **Escalation:** if a reply is missing after a hedge deadline (4× the first reply's time, at least 250 ms), or the check fails, the client sends `FETCH` to every live party. That costs one extra round trip. The client then runs the old full-reply path: reconstruct from any t+1 replies, and search subsets to identify the cheater.
   - **Integrity:** the exact Freivalds check runs on the **reconstructed** y. Any wrong reply, whether tampered, inconsistent or out of range, produces a wrong y and is rejected with probability 1 − 1/p. Truncation is not trusted for anything.
   - **Privacy:** each party sends a function of its own share, which is less than before. Spares see the same shares as before.
4. **Activation precision cap (`LATENT0_SS_ACT_BITS`, default 28).**
   - The client used to encode activations with about 33 bits relative to the largest |x|. The 16-bit weights limit accuracy far earlier.
   - At 28 bits the max logit error is unchanged (7.83e-3 vs 7.78e-3), and outputs are about 5 bits smaller.
   - Measured on 360M: 24 bits raised the error to 1.1e-2, and 20 bits to 0.12, so 28 is the default.

## Not done (options)

- **A smaller prime field:**
  - Shares are uniform field elements, so upload is 61 bits per value however small x is.
  - A ~2⁵⁰ field would cut both directions by about 20% more.
  - It needs new exact-kernel bounds; the limb split is built for 2⁶¹−1.
- **Masked-relay aggregation for Shamir:**
  - Parties forward masked partial sums, so the client downloads one k-bit vector instead of t+1.
  - It adds t hops per round, which hurts a latency-bound protocol. It exists today for additive sharing (`LATENT0_SS_RELAY`).
- **CKKS tier, about 35–40 MB per token each way:**
  - Seed-compressed fresh ciphertexts: the `a` half of a secret-key encryption is a PRG output, which halves upload.
  - Modulus-switch the outputs down before returning them, which shrinks download.
  - Neither is implemented.

## Knobs

- `LATENT0_SS_COMPACT=0`: full 61-bit replies from every party (no active set).
- `LATENT0_SS_LEGACY_WIRE=1`: the old wire (64-bit, full Shamir shares, all parties reply).
- `LATENT0_SS_ACT_BITS=0`: no activation cap.
- `LATENT0_SS_HEDGE_MS`: floor of the straggler deadline (default 250).
- Tests: `ckks/tests/bandwidth.rs` checks the codecs, exact reconstruction at the bound edges, and seeded-Shamir reconstruction and uniformity. The full secret-sharing and sharding suites run on the new wire.
