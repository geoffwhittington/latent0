# Experiment 4 — Distributed confidential inference: inventory and security model

Written before modifying code (Phase 1). Results are added to `results/REPORT.md` as they are measured.

## 1. Inventory of the existing implementation (2026-11-17)

| Component | Where | State |
|---|---|---|
| Plain SmolLM2-135M forward pass (FP32, Candle, own Llama code) | `crates/latent0-research/src/model.rs` | works; reference baseline |
| Keyed orthogonal transform (exp. 1) | `crates/latent0-research/src/transform.rs`, `inference.rs`, `attacks.rs` | works functionally, **insecure** (attack B1 = no key, no weights, 100% recovery; D2 = key recovery from public weights). Kept only as a baseline, never used for confidentiality |
| Single-layer CKKS (exp. 2) | `ckks/src/main.rs` (`encrypt`/`process`/`decrypt`/`benchmark`) | encrypted 576-vector × real layer-0 `q_proj`, err ≈1e-6 |
| CKKS engine | `ckks/src/engine.rs` | poulpy 0.10 (nightly), AVX2+rayon backend, N=8192, log Q=104, scale 2^40, replicated layout (period 1024), `Client` (secret key) / `Server` (public rotation keys only) |
| Full-model client-aided CKKS (exp. 3) | `ckks/src/full.rs`, `latent0-ckks generate` | all 30 layers + LM head; each weight product runs encrypted in an isolated server process. The client decrypts between products and runs the non-linear parts (RMSNorm scaling, RoPE, QKᵀ/softmax/PV, SiLU⊙, residual adds) **in plaintext on the client**. " Helsinki" + 3 more generated tokens all match plaintext, max logit err ≤ 9e-5 |

The full-model result is **not** fully homomorphic. The server never sees plaintext. The client does the non-weight
operations itself and does one encrypted round trip per weight product (121 per forward pass). This distinction
carries through the whole of Experiment 4.

## 2. Four ways to "distribute" an input — and what each one protects

1. **Plaintext tensor partitioning.** Worker *i* receives plaintext slice `x[P_i]`.
   - This gives **no confidentiality** for that slice.
   - Hiding the other slices only limits how much leaks, and colluding workers rebuild `x`.
   - Embedding slices are also highly identifying: 64 of 576 coordinates are enough to nearest-neighbour a token, as attack B1 suggests.
   - **Not used.**
2. **Splitting one complete CKKS ciphertext (or its serialized bytes) across workers.**
   - A ciphertext fragment (e.g. some RNS limbs or polynomial coefficients) is not a ciphertext. No worker can compute on it, and its security is undefined.
   - "Withholding part of a file" is not a cryptographic property.
   - **Not used.**
3. **Independent CKKS ciphertexts holding disjoint logical partitions (used here).**
   - The client splits `x` into column blocks `x_1..x_P` and encrypts each block on its own with fresh randomness.
   - Worker *i* gets only `Enc(x_i)` plus public evaluation keys.
   - Confidentiality comes **only from CKKS (RLWE) IND-CPA security**, not from the partitioning. It holds even if every worker and the coordinator collude: together they hold `Enc(x_1)…Enc(x_P)`, which is no more than the single-worker setting.
   - Partitioning adds no cryptographic strength. It is a **load-distribution and blast-radius measure**: each worker can compute only on what it was given, and each worker's IPC transcript provably lacks the other partitions.
4. **Additive secret sharing + MPC (Phase 8 comparison).**
   - `x = s_1 + … + s_n mod p`. Each share alone is uniformly random, which is information-theoretic privacy.
   - Privacy holds only if **fewer than n parties collude**. With n-out-of-n additive sharing, all n parties together recover `x`.
   - Linear layers with public weights need no communication. Each multiplication needs a Beaver triple from a dealer, who must be trusted not to collude, and one round of opening.

## 3. Threat model for Experiment 4

- **Workers are malicious.** They can read their own memory, files, inputs and outputs, deviate from the protocol, return wrong results, drop jobs, replay old results, or stall.
- **Workers never have the CKKS secret key.** They start with a cleared environment, and the key file path is not passed. Local isolation is by process. Workers run as the same OS user, so the key file is protected by policy, not by OS permissions. The report says so explicitly; a real deployment puts workers on other machines.
- **The coordinator is untrusted for confidentiality.** It has no key. It routes ciphertexts and schedules jobs, and it sees every ciphertext. That is equivalent to "all workers collude", which CKKS covers.
- **CKKS security assumption:** RLWE with N=8192, log QP ≈ 169 bits, uniform ternary secret. This falls inside the HomomorphicEncryption.org standard table for 128-bit security (bound 218 for N=8192). I did not run the lattice estimator.
- **The client decrypts results and does not leak them back to workers.** This avoids the IND-CPA^D key-recovery attack on CKKS (Li–Micciancio 2021). In the client-aided full-model protocol the client sends only *fresh encryptions* of new values, never decrypted noisy values, so no decryption result returns to the server.
- **Integrity is not provided by CKKS.** A malicious worker can return a wrong ciphertext. Detection relies on redundancy, since evaluation is deterministic for identical inputs (see the Phase 6 tests).
- **MPC (Phase 8):** semi-honest parties with non-collusion of all n parties (n = 2 or 3). The client acts as the trusted dealer for Beaver triples.

## 4. Why column partitioning (and not row partitioning)

For `y = W x` with `W ∈ R^{m×d}`:

- **Row blocks:** `y[R_i] = W[R_i,:] x` needs the **whole** `x` at every worker, which violates the assignment rule.
- **Column blocks:** `y = Σ_i W[:,C_i] x[C_i]`. Worker *i* needs only `Enc(x[C_i])`. It returns `Enc(W[:,C_i] x[C_i])`, a full-length encrypted partial sum. The partials are added homomorphically (`ckks_add`, no key, no decryption) by a reducer job. The client decrypts only the final sum.
- **2-D blocks** `W[R_j, C_i]` work the same way and also spread the output. Column blocks are enough to meet the input-isolation rule.

**Cross-partition dependencies in a transformer** (Phase 5):

- **RMSNorm** needs `Σ_k x_k²` over all partitions.
- **Attention** needs `q·k` over the whole head dimension and across positions.
- **SiLU⊙** is element-wise, so it creates no cross-partition dependency.
- **Residual adds** are element-wise.

In the client-aided protocol all of these happen on the client after decryption, so workers only ever do column-partitioned linear products. A fully homomorphic version would need encrypted partial reductions: each worker computes `Enc(Σ_{k∈C_i} x_k²)`, these are added, and then come an encrypted inverse square root, ciphertext×ciphertext products for `QKᵀ`, an encrypted softmax, and bootstrapping. That is quantified as a blocker in the report.

## 5. CKKS engineering details (as implemented)

**Parameters.**
- poulpy 0.10 (bivariate torus representation), N = 8192, 4096 complex slots.
- base2k = 52. A fresh ciphertext has log Q = 104 (2 limbs). Keys add 52 + 13 auxiliary bits, so log QP ≈ 169.
- Uniform ternary secret.
- Backend: `NTT4x30AvxRayon` (AVX2 + FMA, rayon), with the portable backend on other targets.

**Packing.**
- A vector of `len` entries is split into ciphertexts of `chunk = ceil(len / ceil(len/1024))` entries.
- Each ciphertext is replicated with period `P = next_pow2(chunk) ≤ 1024`: `log_sparsity = log2(4096 / P)`. The
  number of plaintext diagonals of a product is bounded by P, so a column partition of width 192 (P=256) costs about
  ¼ of a full 576-wide input (P=1024).
- Different tokens cannot share the replicas: poulpy's periodic maps sum over them (tested; wrong results). Each token
  therefore gets its own ciphertext(s).
- A dense block-diagonal layout of 4 tokens is correct but stores all 4096 diagonals, which makes encoding ~15×
  slower.

**Products and rotations.**
- `poulpy_blas::blas_matvec_pt` uses the diagonal method with the cost-optimal BSGS giant step.
- Rotation (Galois) keys needed per worker: 62 for the full 576×576, 44 for a 288-wide partition, 30 for 192, 21 for
  115, 14 for 57.
- Plaintext×ciphertext products per partial product equal the number of non-zero diagonals, counted exactly by
  `dist::diagonal_count` and reported by the benchmark.

**Reduction.** `ckks_add_assign` followed by `glwe_normalize_assign`. It needs no key and consumes no modulus.

**Serialization.**
- `GLWE::write_to` / `read_from` for ciphertexts and raw (unprepared) automorphism keys. Workers prepare the keys
  themselves.
- CKKS metadata (k, log_delta, log_sparsity, slot kind) travels in the job and file headers.
- Outputs must be **normalized** before serialization, because poulpy refuses non-canonical GLWEs.

**Level management.**
- A product by a public matrix encoded at 2³⁰ consumes 30 bits: a fresh k=104 input yields k=74 with log_delta=40.
- Additions consume nothing.
- In the client-aided protocol every round starts from a **fresh** encryption, so depth never accumulates and no
  bootstrapping is needed.
- The fully homomorphic MLP experiment (`bin/fhe_mlp.rs`) shows that one gate/up → SiLU (deg-31) → ⊙ → down block
  uses the *entire* log Q = 364 budget at N=2¹⁴.
