# Latent0 — Research Report: Keyed Latent-Space Inference

**Date:** 2026-11-17 · **Model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (Llama architecture, d=576, 30 layers,
9 query heads / 3 KV heads, SiLU MLP 1536, tied embeddings), FP32, CPU only.
**Raw data:** [`benchmark.md`](benchmark.md) and [`benchmark.json`](benchmark.json) (`./latent0 benchmark`).

## Verdict

**Outcome B — Functional but insecure.**

The transformed model computes the same next-token predictions as the original (100% top-1 and top-10
agreement, max |logit error| ≈ 1e-4). But a processor-side attacker recovered **every prompt completely, under
every key and every transformation variant we tested**. Two independent attacks did it:

1. **B1 (geometry):** no key and no weights needed. It took 0.03 s per prompt and recovered 100% of tokens in 20/20 runs.
2. **D2 (public-weight key recovery):** it recovered the whole secret 576×576 matrix `Q` from the transformed weights plus
   the public HF weights. Relative error was 1.2–1.7e-5 and token recovery was 100% in 20/20 runs.

**Yes, the processor could recover the input.** Changing the key does not help, and neither do internal gauge
transforms. The weakness is structural, not a tuning problem (see "Why it fails").

## What was built

| Step | Who | Sees key? | What happens |
|---|---|---|---|
| `./encrypt.sh "…"` | trusted requester | yes | tokenize → embed → `x' = Q x` → `input.latent0` |
| `./latent0 process in out` | **trusted preparer** (parent) | yes | loads public model read-only, builds transformed decoder **in memory**, spawns the processor |
| ↳ `latent0 worker` (child) | **untrusted processor** | **no** | env cleared; gets transformed decoder weights over an **anonymous pipe** (stdin); runs a real 30-layer forward pass on `input.latent0`; writes transformed final residual stream to `output.latent0` |
| `./decrypt.sh out` | trusted requester | yes | `h = Qᵀ h'` → final RMSNorm → tied LM head → next-token prediction |

**Limitation (as PROMPT.md §5 asks us to state):** `latent0 process` is not purely untrusted. It is the smallest
arrangement that keeps the key out of the processor. A trusted parent holds the key and prepares weights, and an
isolated child does the processing. In a real deployment the preparer would run on the requester's side and
ship transformed weights to the worker. Shipping those weights is exactly what attack D exploits.

Only one forward pass (the next-token prediction) is implemented. Multi-token generation with KV cache is not
implemented.

### Mathematical transformation (what SmolLM2 supports)

- **Residual stream:** orthogonal `Q` (Haar-random), or a signed permutation. RMSNorm is orthogonally
  equivariant only without its gain (`rms(Qx)=rms(x)`). So each gain `g` is folded into the readers
  (`W' = W diag(g) Qᵀ` for q/k/v/gate/up) and the transformed gains are set to 1. Writers become
  `W' = Q W` (o_proj, down_proj). Residual adds are linear. The test
  `rmsnorm_is_orthogonally_equivariant_without_gain` checks both that the identity holds and that the
  unfolded gain breaks it.
- **Inner gauges (optional, on by default):**
  - MLP neuron permutation plus per-neuron scaling of `up` compensated in `down`. SiLU is elementwise, and `gate` is only permuted.
  - Per-KV-head invertible `A_j` on V, with `A_j⁻¹` on the matching o_proj columns of all 3 query heads in the GQA group.
  - Per-RoPE-frequency-pair 2-D rotation plus a reciprocal scale on Q/K. These commute with RoPE's in-plane rotations and cancel in `q·k`.
- **Not supported (not function-preserving):**
  - Non-orthogonal residual maps (they break RMSNorm).
  - Rotations that mix RoPE frequency pairs.
  - Anything that would need to commute with SiLU.
  - Hiding the vocabulary/LM head from the requester side.
- Embedding, final norm and LM head stay on the trusted side. The processor receives only the 30 decoder layers
  (106.2 M params).

## Answers with measured evidence

1. **Same result as ordinary inference? Yes.** 5 keys × 4 prompts (5, 7, 14 and 125 tokens):
   - top-1 agreement over **all positions** was 100%, top-10 agreement 100%, and the next token matched in 20/20 runs.
   - Max |logit error| was 6.2e-5 – 1.4e-4 and mean |logit error| 1e-5 – 3e-5.
   - Max |final-hidden error| was ≤ 4e-2. The residual stream has large-magnitude outlier dimensions, so this is FP32 rounding.
   - Example: baseline and recovered both give `" Helsinki"` (20.08%) for "The capital of Finland is".
   - Per-block checks (attention and MLP, layers 0/7/29, all 3 variants) agree to <1e-5 relative error.
2. **Original model files unchanged? Yes.** The SHA-256 of `model.safetensors` was identical before and after the
   benchmark (`5af571cb…`), and the mtime was unchanged. The weights are only mmapped read-only.
3. **Transformed weights kept entirely in memory? Yes.** They are built in RAM and streamed through an anonymous pipe.
   The benchmark scans the project dir and the temp dir for files >100 MB created during the run and found none.
4. **Did the processor receive the private key? No.** The worker runs with a cleared environment, and its stats
   report `key_env_present=false` in all 20 runs. The pipe carries only the model config and the transformed decoder
   tensors. The worker code never touches the key module, and `privacy.rs` tests this.
5. **Did the processor receive original token ids? No.** The payload contains only the header and the transformed
   f32 tensor. Tests check that the payload contains no token-id bytes, no prompt bytes, no key seed and no
   plaintext embeddings.
6. **Could the processor reconstruct the plaintext? Yes, completely.**

   | Attack | Attacker needs | Token recovery (all 20 runs) |
   |---|---|---|
   | A — nearest public embedding, ignoring the transform | payload | 0% (as expected) |
   | **B1 — norm + Gram-matrix matching vs. vocabulary** | **payload + public vocab only** | **100%** |
   | B2 — sorted \|coordinate\| signature | payload + public vocab | 100% for signed permutation, ~0–14% for rotations |
   | C — known/chosen-plaintext Procrustes | m (token, transformed) pairs | m=16: ~0%; m=64: 0–40%; m=256: 86–100%; m≥576: 100% (key error ~1e-6) |
   | D1 — naive `Qᵀ = (W G)⁻¹ W'` | transformed + public weights | 100% without inner gauge; 0% with it |
   | **D2 — gauge-invariant circuit eigen-alignment** | **transformed + public weights** | **100%, key error 1.2–1.7e-5** |
   | E — full prompt reconstruction (attacker picks D1/D2 by its own residual, no ground truth) | same as D | **100%** |

   Attack E reconstructed `"A customer has a balance of 85000 euros."` exactly, including the sensitive number,
   and recovered the whole 125-token synthetic personal-data paragraph (name, date of birth, address, account
   number, salary).

   Geometry leakage: the orthogonal transform changes vector norms by at most 5e-8 relative. The signed
   permutation preserves them exactly. Pairwise cosines are preserved to about 3e-8.
7. **Could the processor recover the transformation from public weights? Yes.**
   - The MLP circuit `C = W_down W_up diag(g)` is invariant under the inner gauges, so `C' = Q C Qᵀ`.
   - Eigendecomposition of `Σ C Cᵀ` and of its transformed counterpart gives `Q` up to the sign of each eigenvector.
   - A second invariant (`Σ C`) fixes those signs.
   - The one remaining global ±1 cannot be decided from weights, because `−I` is itself a valid RoPE gauge. The
     vocabulary decides it.
   - The spectra match to about 5e-8, which also tells the attacker that the transform is orthogonal.
   - The attack takes about 1.6 s on a CPU.
8. **How much slower was transformed inference?**
   - Forward pass: no measurable overhead. Baseline vs. transformed was 106 vs 99–107 ms (5 tokens) and 277 vs
     284–315 ms (125 tokens). The architecture and FLOPs are identical. The folded norm gains are just ones.
   - One-time cost per key: transformed-model preparation takes 1.0–1.5 s, and streaming 425 MB of weights to the
     processor takes about 0.43 s.
   - Processor peak RAM is about 1.4 GB, and preparer peak RAM about 1.4 GB.
   - The model download is 271 MB (bf16) and loads in 0.55 s.
9. **How large were the input and output files?**
   - Each row is `576 × 4` bytes, about 2.3 KB per token, plus a header of about 280 B.
   - 5 tokens → 11.8 KB, 7 → 16.4 KB, 14 → 32.5 KB, 125 → 288 KB. The output is the same size, because it holds
     the transformed final hidden states for all positions.
10. **Could this eventually support untrusted distributed workers? Not with this mechanism.**
    - Functionally, yes: the worker computes correctly without the key, and the overhead is negligible.
    - For privacy, no. A worker with the public model can invert any input in milliseconds (B1) and recover the
      per-user key in seconds (D2).
    - Once a worker holds the key, it can read every past and future request made under that key. Requests are
      also linkable through the transform itself (and through the non-secret `key_id`).

Different keys produce different payloads. Across 40 same-prompt key pairs, `‖X'_A − X'_B‖/‖X'_A‖ ≥ 1.40`
(about √2, as expected for independent rotations), and every pair recovered the same next token. That diversity
gives no protection, because B1 and D2 are key-independent.

## Why it fails (the structural reason)

- **Isometry leaks the input.** RMSNorm forces the residual transform to be orthogonal, and orthogonal maps
  preserve norms and inner products exactly. The public embedding table has 49,152 rows. Their norms are almost
  unique fingerprints: about 4.6 candidates per token at a 2e-5 tolerance. Pairwise inner products then remove
  the remaining ambiguity. **No key-dependent transform that keeps RMSNorm exact can hide this.**
- **Gauge freedom is too small to hide `Q`.** The secret is one element of O(576) × small inner gauges. The
  weights contain ~10⁸ public numbers that pin it down through gauge-invariant products (QK, OV and MLP circuits).
  This is the same symmetry SliceGPT/QuaRot-style methods use for compression. In those papers the transform is
  meant to be public, and that is exactly the problem here.
- **The processor holds a working, functionally identical copy of a public model.** Whatever the model can
  compute about the input, the processor can compute too, and it can align its copy to the public original.

## Related work (from background knowledge — not re-verified in this session; no web search was performed)

- **Orthogonal invariance and folding RMSNorm into adjacent linears:** SliceGPT (Ashkboos et al., 2024),
  QuaRot and SpinQuant. These use exactly this computational invariance, as public, function-preserving rotations.
- **Transformer gauge symmetries, neuron-permutation symmetry and weight-space alignment:** the "Git Re-Basin"
  line of work (Ainsworth et al.). Its results imply that permutations and rotations of public weights can be
  recovered by alignment.
- **Embedding inversion:** Vec2Text (Morris et al., 2023) recovers text even from black-box sentence embeddings.
  Here the vectors are an isometric copy of a public table, so inversion is trivial.
- **Split inference / model-inversion attacks on intermediate activations** (e.g., He et al., 2019): intermediate
  representations in split learning are generally invertible.
- **Known-plaintext alignment** is the orthogonal Procrustes problem (Schönemann, 1966). It has a closed-form
  solution via SVD. Attack C confirms that ~d known tokens give the exact key.
- **"ConjFormer":** I could not identify this from memory and did not verify it. It is not used in any claim here.

None of this suggests the approach is novel. The tested failures match what that literature predicts.

## Smallest next experiments

1. **Noise–utility frontier (cheapest, most informative):**
   - Add isotropic Gaussian noise to the transformed input embeddings (and optionally a random non-isometric
     scaling before the first norm).
   - Sweep σ and measure B1/D2+NN token recovery against top-1 agreement.
   - If no σ exists where recovery is low while agreement stays high, the keyed-latent direction is closed for
     public-weight models.
2. **Private-weights threat model:**
   - Repeat the attacks against a privately fine-tuned model, so the attacker lacks the exact public weights.
   - D2 needs the public weights. B1 needs the public embedding table, and the table could also be kept private
     and trained.
   - This tests whether secrecy of the weights, not of `Q`, is what any privacy would rest on.
3. For real confidentiality, compare against **TEEs** or **cryptographic private inference** (HE/MPC, Mode C/D in
   IDEA.md). Do not build further networking on Mode B.

---

# Experiment 2 — CKKS homomorphic encryption for one projection layer

**Raw data:** [`ckks.md`](ckks.md) and [`ckks.json`](ckks.json), produced by `./latent0-ckks benchmark`. The code is in `ckks/` and
needs nightly Rust (poulpy uses `f128`).

The three commands are the same, and `process`/`decrypt` pick the backend from the file's magic bytes:

```bash
./encrypt.sh --backend ckks "The capital of Finland is"
./latent0 process input.latent0 output.latent0
./decrypt.sh output.latent0
```

**What is computed.**
- The client RMS-normalises the last token's embedding without the gain, giving `x` (576 values), and CKKS-encrypts it.
- The server homomorphically computes `y = W x` with the real layer-0 `q_proj` of SmolLM2. `W` is 576×576, with the
  input RMSNorm gain folded in.
- The client decrypts `y`. This is one linear layer, not a next-token prediction.

**Library and parameters.**
- Library: [poulpy](https://github.com/poulpy-fhe/poulpy) 0.10 (`poulpy-ckks` + `poulpy-blas`, Apache-2.0).
- The product is `blas_matvec_pt`, a diagonal/BSGS linear transform with a cost-optimal giant step of 32. It needs 62 rotations.
- Ring N=8192 (4096 slots). The vector is replicated every 1024 slots, which reduces the number of diagonals.
- Ciphertext modulus about 2^104, plus 65 auxiliary bits in the keys, so log QP ≈ 169.
- Scale 2^40; the matrix is encoded at 2^30.
- Uniform ternary secret.
- Measured on the portable backend, single-threaded, no AVX.

| Metric | Keyed latent transform (exp. 1) | **CKKS (exp. 2)** |
|---|---|---|
| Computation | full 30-layer forward pass | **one** 576×576 projection |
| Max abs numerical error | ~1e-4 on logits (FP32 rounding) | **≈1.0e-6** (max rel 1.4e-7) vs f64 — more accurate than the FP32 plaintext path (4.4e-6) |
| Per-request upload | 2.3 KB / token | **262 KB** per 576-vector ciphertext |
| One-time public evaluation keys | none | **62 rotation keys = 65 MB** (uploaded once per client key; reusable) |
| Output | 2.3 KB / token | 263 KB |
| Server compute for this layer | ≈0.4 ms (plaintext) | **0.70–0.74 s** (≈1,700× slower), +0.5 s key preparation, +0.17 s matrix encoding (both cacheable) |
| Client cost | negligible | keygen 0.85 s (once), encrypt 3 ms, decrypt 2 ms |
| Does the worker need a private key? | no, but a trusted preparer needs the key to build the weights | **no** — the worker only gets the ciphertext + public rotation keys. Processing was verified to run with every key file removed from the machine |
| Input privacy against the worker | **broken** (attacks B1, D2: 100% recovery) | **IND-CPA under RLWE** (standard CKKS guarantee), provided the decrypted results are never shown to the server |

**Security caveats.**
- The parameter choice (N=8192, log QP ≈ 169 ≤ 218, uniform ternary secret) is within the HomomorphicEncryption.org
  128-bit table for N=8192. This is my reading of that table. I did not run the lattice estimator.
- The tests here are correctness and performance tests, not a cryptographic audit.
- The CKKS IND-CPA^D weakness (Li–Micciancio) matters only if decrypted outputs leak back to the server. In this
  workflow they do not.
- The model weights are public, so they are not protected and do not need to be.

**Is cryptographically protected computation remotely practical for Latent0?**
- **For one linear layer, yes.** It is exact enough (error ≈1e-6), the worker holds no secret, and it costs
  ≈0.7 s/layer/vector on one CPU core.
- **For a full transformer, not yet on CPU.** This is a rough extrapolation, not a measurement.
- SmolLM2-135M has ≈106 M multiply-accumulates per token in its linear layers, about 320× this layer. That is
  ≈4 min/token single-threaded for the linear algebra alone.
- That figure ignores what dominates encrypted transformers:
  - ciphertext×ciphertext attention products (`QKᵀ`, `PV`);
  - polynomial approximations of softmax, SiLU and RMSNorm's inverse square root;
  - **bootstrapping**, because 30 layers far exceed the ~2-level budget used here.
- Batching tokens into the 4096 slots, multithreading, AVX/GPU backends and larger N would recover some of this. A
  realistic target is still minutes per token, not milliseconds.
- In return, the privacy is real and does not depend on hiding the model, which experiment 1 could not deliver.

**Smallest next CKKS experiments.**
1. Encrypt all positions of a prompt in one ciphertext (5–125 tokens × 576 fit in a few ciphertexts) and apply q/k/v
   together. This measures how well throughput amortizes.
2. Add the first nonlinearity: a polynomial SiLU on an encrypted MLP (`gate`/`up` → SiLU → `down`). Measure depth,
   error and whether bootstrapping becomes necessary.
3. Switch to the AVX/multi-threaded poulpy backend and N=16384 for a security margin, and measure again.

---

# Experiment 3 — Full-model client-aided CKKS (all 30 layers + LM head)

Command: `./latent0-ckks generate "<prompt>" --max-new-tokens N --report`. Data: `results/ckks_full_*.json`.

**Who does what.**
- An isolated server process holds the public model and 62 public rotation keys, and **no secret key**. It evaluates
  **every weight product** homomorphically: QKV, O, gate/up and down for every layer (120 products), plus the LM head.
- The client holds the CKKS secret key. Between products it decrypts and runs the non-weight operations in plaintext:
  RMSNorm scaling, RoPE, QKᵀ/softmax/PV, SiLU⊙ and residual adds. It then re-encrypts fresh, so no bootstrapping is
  needed.

| prompt | positions compared | top-1 agreement | max abs logit err | prefill | per generated token | traffic |
|---|---|---|---|---|---|---|
| "The capital of Finland is" (+6 generated) | 6 | 6/6 | 8.6e-5 | 202 s | 51–52 s | 460 MB up / 547 MB down |
| "A customer has a balance of 85000 euros." | 1 | 1/1 | 9.0e-5 | 401 s | – | 616 / 673 MB |
| "Explain why the sky appears blue." (+3) | 3 | 3/3 | 5.4e-5 | 213 s | 52 s | 420 / 463 MB |

Encrypted generation produced `" Helsinki.\n\nThe capital"`, identical to plaintext greedy decoding.

**Limitation.** This is not fully homomorphic: the non-linear operations run on the client. A fully homomorphic
version needs bootstrapping. Measured with poulpy's production preset (N=2¹⁵, AVX2): 4.7–5.2 s per bootstrap, 51 s
setup, 10.8 GB RAM, ≈18.7 bits of precision. At an estimated 150–300 bootstraps per token, that is 12–25 min per token
before counting the polynomial approximations of softmax, SiLU and the inverse square root. I did not implement it.

**A fully homomorphic MLP block was measured** (`ckks/src/bin/fhe_mlp.rs`, run with `cargo run --release --bin fhe_mlp`).
It evaluates layer-0 `down(SiLU(gate·n) ⊙ up·n)` entirely on the server under encryption, with no client round.
- **Parameters:** N=16384, log Q=364 (plus 66 key bits = 430 ≤ 438, the 128-bit bound). SiLU is a degree-31
  Chebyshev polynomial on [−8, 8], since the measured gate range is ±7.
- **Result:** max |y − plaintext| = 1.5e-4 (relative 8e-6) in **4.56 s per token** on the server: gate/up 3.56 s,
  SiLU+⊙ 0.36 s, down 0.64 s. Keygen took 10 s.
- **The block uses the entire modulus budget** (final k = 43 bits for a 40-bit scale). A degree-63 SiLU did not fit at
  all. So a fully homomorphic transformer needs ≥ 1 bootstrap per block (≈5 s each, measured), plus an encrypted
  RMSNorm (inverse square root) and an encrypted softmax. That is ≈ 25–35 s per layer, or ≈ 12–18 min per token for
  30 layers, on this CPU.

# Experiment 4 — Distributed confidential inference

Design and security model: `docs/EXPERIMENT4.md`. Code: `ckks/src/dist.rs`, `ckks/src/dist_cli.rs`. Tests:
`ckks/tests/distributed.rs`.

**Architecture.**
- **Partitioning:** the client splits each input vector into column partitions and encrypts each one
  **independently**, with fresh randomness.
- **Coordination:** a coordinator with no keys runs a **pull-based** job queue on a Unix socket. Isolated worker
  processes, each with a cleared environment, PULL jobs.
- **Computation:** worker *i* receives only `Enc(x[C_i])` plus the public rotation keys its layout needs, and computes
  `Enc(W[:,C_i] x[C_i])`.
- **Reduce:** a reduce job adds the encrypted partials. This is homomorphic addition: no key, no decryption.
- **Isolation rule:** the coordinator enforces that no worker is ever sent all partitions of a vector.
- **Why it scales:** each partition is replicated with period `next_pow2(width)`, so a narrow partition has
  proportionally fewer plaintext diagonals, rotations and rotation keys. With 3 partitions each worker needs 30
  rotation keys instead of 62.

**Minimum success: met.**
- Workflow: `./encrypt.sh --backend ckks --workers 3 "The capital of Finland is"`, then `./latent0 process`, then
  `./decrypt.sh`.
- Three worker processes each received exactly 1 of 3 partitions.
- Max |y − plaintext| = 1.03e-6, the same as the single-worker CKKS result (1.0e-6).

**Extended success, client-aided: met.** All 30 layers plus the LM head ran with every weight product column-partitioned
across **3 isolated CKKS workers** and reduced homomorphically. Output: `" Helsinki."`, max logit error 4.7e-5.
- Prefill 226 s, 70 s per generated token, 2.9 GB of IPC.
- As in experiment 3, the non-linear operations ran on the client in plaintext. **Fully homomorphic distributed
  inference was not achieved**: that blocker is bootstrapping plus encrypted non-linear functions, quantified above.

**Benchmark** (`results/distributed.md`): `q_proj`, 1 rayon thread per worker, 8 hardware threads, warm caches.

| workers | 125-token prompt wall | speedup | Σ worker compute | IPC | rotation keys per worker | max err |
|---|---|---|---|---|---|---|
| 1 | 65.9 s | 1.00× | 65 s | 66 MB | 62 | 1.3e-6 |
| 2 | 40.7 s | 1.62× | 79 s | 230 MB | 44 | 1.3e-6 |
| 3 | 24.8 s | 2.65× | 69 s | 328 MB | 30 | 1.3e-6 |
| 5 | 20.2 s | 3.26× | 83 s | 525 MB | 21 | 1.2e-6 |
| 10 | 24.0 s | 2.75× | 181 s | 1.0 GB | 14 | 1.2e-6 |

- **Latency:** simulated latency of 0/10/50/100 ms adds about 2 × latency per job. On the short prompt with 3 workers:
  1.18 → 1.69 s.
- **Distribution genuinely parallelizes** the encrypted compute up to about 5 workers. Beyond that, on one machine,
  oversubscription and the linearly growing ciphertext traffic dominate. On real hardware, the network becomes the
  bottleneck.

**Security tests** (`ckks/tests/distributed.rs`, all passing).

Transcripts: every byte each worker received was recorded and checked.
- No prompt string, no "85000", no token-id byte sequence, no secret seed, no f64 or f32 plaintext activations.
- Each worker's transcript contains its own partition's ciphertext and **not** the others'.
- Workers' `/proc/<pid>/environ` contains no key path.

All workers colluding: their combined transcripts hold every partition's ciphertext and the public keys, but no
secret-key material. Confidentiality then rests on CKKS (RLWE), which is unaffected by collusion. Byte searches cannot
prove confidentiality; they only rule out specific plaintext leaks.

Freshness: the same input encrypted twice gives different ciphertexts, and request IDs differ.

Malicious workers:

| behaviour | detected? | mechanism |
|---|---|---|
| drop (never answers) | yes | timeout → job reassigned to another worker, correct result |
| naive replay of an old result | yes | result bound to job id + SHA-256 of the job body |
| wrong result (valid ciphertext of 2× the value) | **no** without redundancy (err > 1e-2) | — |
| wrong result | yes with `--redundant` | the same job runs on 2 workers; evaluation is deterministic, so results must be byte-identical |
| replay relabelled with the current job id | **no** without redundancy | — |
| replay relabelled with the current job id | yes with redundancy | redundancy |
| missing partition | yes | the manifest check rejects the payload |

**Phase 8 — MPC comparison** (`latent0-ckks mpc`, `results/mpc_*.json`): additive sharing over F_p, p = 2⁶¹−1, with
fixed point at 2¹⁶, on the same real 576×576 `q_proj`, with 2 or 3 party processes.
- **Linear layer:** max error 3.6e-4, which is the fixed-point rounding. It took about 0.8 ms per party and **needs no
  communication between parties**.
- **One Beaver-triple multiplication** `(Wx) ⊙ x`: max error 6.2e-4. It needs one opening round.
- **Overflow:** checked against the bounds 2³⁶ for the linear layer and 2⁵¹·⁴ for the product (both below 2⁶⁰).
- **Communication:** 68 KB in and 45 KB out per party. For comparison, CKKS needs a 262 KB ciphertext plus 65 MB of
  keys.
- **Shares:** correlation between a share and the input is about 0.

# Experiment 5 — The fast tier: client-aided additive secret sharing for the FULL model

This came out of the MPC comparison, and it is the most important result. With public weights, every linear layer is
local to each party, so the whole client-aided protocol runs on secret shares instead of CKKS ciphertexts. Code:
`ckks/src/ss.rs`, `full.rs::forward_fused`. Data: `results/ss.md`.

**Mechanics.**
- n isolated party processes.
- Exact fixed point in F_p, done as 3 × 21-bit limbs in f64. All partial sums are integers below 2⁵³, so the arithmetic
  is exact.
- A linear MAC for integrity.
- Fused rounds: 2 per layer.
- An AVX2 + rayon kernel.

| configuration | prefill (5 tok) | per generated token | rounds/token | top-1 | max logit err |
|---|---|---|---|---|---|
| plaintext Candle (no KV cache), same laptop | – | 0.12 s | – | – | – |
| 2 parties, MAC, fused, 0 ms | 0.51 s | **0.138 s** | 62 | 100% | 2.7e-3 |
| 3 parties, MAC | 0.76 s | 0.20 s | 62 | 100% | 2.7e-3 |
| 5 parties, MAC | 1.25 s | 0.32 s | 62 | 100% | 2.7e-3 |
| 2 parties, fused, one-way latency 5 / 10 / 25 / 50 ms | – | 1.17 / 1.83 / 3.69 / 6.74 s | 62 | 100% | 2.7e-3 |
| same, unfused | – | 1.64 / 2.86 / 6.47 / 12.5 s | 121 | 100% | 2.7e-3 |
| SmolLM2-**360M**, 2 parties, MAC | 1.3 s | 0.30 s | 66 | 8/8 | 2.4e-3 |
| 360M, 25 ms one-way, plain | – | 4.6 s | 66 | – | – |
| 360M, 25 ms, **speculative decoding** (local 135M draft, k=4, 71% accepted) | – | **2.35 s** | 16.5 | identical to greedy | – |

The parties ran on one 4-core laptop. On separate machines, adding parties would add no compute time.

**Attacks** (`ckks/tests/secret_sharing.rs`, passing):
- **One share:** embedding inversion on one party's share, even when it guesses the correct fixed-point scale, recovers
  0 tokens.
- **2 of 3 colluding:** recovers 0 tokens.
- **All 3 colluding:** recovers 100%. This is the trust boundary.
- **Integrity:** tamper, consistent tamper of both the value and MAC shares, and stale-share replay are all caught by
  the MAC. Without the MAC, tampering goes undetected.

**Freivalds verification:** a secret random projection `rᵀM`, precomputed once per session, verifies every round with
1× worker compute instead of the α-MAC's 2×.
- Full model: 0.11 s per token, identical output.
- Tamper and replay are detected (`freivalds_check_catches_tampering_with_1x_worker_cost`).
- One laptop worker serves 43.7 tokens/s at 16 batched sessions, against 21.6 with the α-MAC.

**Scaling to 1.7B:** SmolLM2-1.7B-Instruct (24 layers, MLP width 8192) runs privately with 2 parties and Freivalds
verification at **0.6 s per generated token** on the same laptop. 6/6 positions match plaintext top-1, with logit
error ≤ 1.8e-2. Weights are streamed from the mmapped safetensors and quantized to 19 bits, which keeps the limb
arithmetic exact.

**Shamir t-of-n:** reconstruct from the first t+1 answers, so stragglers and dropouts are tolerated. With one worker
slowed by 200 ms per round: additive 3-of-3 gives 12.9 s/token, Shamir t=1, n=3 gives 0.1 s/token, with identical
output (test `shamir_tolerates_a_straggler`).

**Later improvements** (details in `docs/PRODUCT_ARCHITECTURE.md`):
- **Seed-compressed shares:** upload / n.
- **Masked relay:** client download / n, so client bandwidth is independent of n.
- **16-bit weights with per-row scales,** for both the unfused and the fused protocol (cross-term rows tied to their
  partner rows by one offset δ).
- **Kernels:** 2 × 31-bit limbs with chunked exact accumulation, 4-token register blocking, cache-friendly loop order.
  All kernels are tested bit-exact against an i128 reference.
- **1.7B results:**
  - 0.4 s/token locally (unfused).
  - At 25 ms one-way latency: 6.7 s/token (unfused), 3.5 s/token (unfused + speculative), **2.8 s/token (fused +
    speculative, 15.6 rounds/token)**.
  - Every output is identical to plaintext greedy decoding.

**Trade-off against CKKS:**
- About 400× faster.
- Communication per token is about 1 MB rather than about 1 GB.
- No keys.
- But privacy relies on **non-collusion of all n parties** instead of on computational hardness.

# Experiment 6 — Verified model shards and untrusted worker execution

*Design: `docs/EXPERIMENT6.md`. Measurements: `results/experiment6.md`. Tests: `ckks/tests/verified.rs`, `ckks/tests/ckks_verify.rs`. Bandwidth work done alongside: `results/bandwidth.md`.*

**What was built**
- A coordinator model registry: canonical JSON manifests, SHA-256 over the exact kernel bytes (quantised weights + scales + fused products), the execution plan by digest, and Ed25519 signatures.
- Size-targeted shards on a content-addressed file CDN.
- Workers that start without model files, fetch and verify only their shards, cache them by digest (resumable, atomic, LRU on disk), and keep as many shards in RAM as their budget allows (LRU unload / reload, computed on shard regions, bit-exact).
- Persistent worker identities with signed per-round receipts.
- The client verifies every round against the **registry's** weights, both on the reconstruction and per party.
- A persistent share-exposure ledger, HMAC-chained verified checkpoints, and replacement + retry with identical shares.

**Definition of done: met for SmolLM2-135M** (`definition_of_done_cold_warm_and_malicious_weights`)
- The coordinator registers the model and signs the manifest.
- Three workers start without model files; each downloads 462 MB of shards, verifies and caches them.
- They run the secret-sharing computation and return signed receipts (496 verified, 0 rejected); 248 rounds are verified and checkpointed.
- The next token matches plaintext.
- **A worker that modifies a weight while its receipts claim the approved digests is caught by the independent check** (its receipts were valid), blocked and replaced. The result is checkpointed, and the logits are bit-identical to the honest run.
- **Warm caches: 0 bytes downloaded.**
- 1.7B: also met with 2 and 3 workers (unfused protocol; 3.4 GB of shards per worker; 0 MB downloaded on a warm cache; +12–25% per token). Verified setup is slow here: 75–150 s, dominated by software SHA-256 over 3.4 GB per party on this CPU.

**All attacks in the spec's table are rejected**
- Weights, scales, plan, output, forged metadata, replays, old receipts, wrong revision, corrupted / missing / truncated / interrupted shards, death, late results after the lease, conflicting workers, share-exposure attempts.
- Plus manifest tampering and foreign signing keys.
- False acceptance: 0/2000 with full-field challenges, against 985/2000 for a deliberately weak {0,1} positive control.

**Costs (135M, n=3)**
- Per token: +5% at 25 ms simulated one-way latency (4.11 vs 3.90 s).
- Receipts: ≈70 µs to verify and 65–250 µs to sign, each.
- Download: +3% (receipts).
- Checkpoints: 785 B per round.
- Cold setup: 10–19 s. Warm: 4.6–7 s, dominated by re-hashing the cache.

**Security claim, precisely**
- For every worker-side linear map, the client checks rᵀy = (rᵀW)x over F_p with a secret uniform r. Here W is derived from shards whose hashes match the coordinator-signed manifest, and x is the client's own input.
- A result computed with any other weights, scales, plan or arithmetic is accepted with probability ≤ 1/p per check, as long as r stays secret.
- Hashes, signatures and receipts establish *what was distributed and who claimed what*. They are not evidence of correct execution.
- **Not verified:**
  - the client's own nonlinear steps (not outsourced);
  - the faithfulness of the registry's conversion from HF weights (reproducible, deterministic);
  - the CKKS distributed tier's homomorphic reductions.
- **Not prevented:** Sybil identities run by one adversary. The exposure ledger enforces one slot per identity and per operator, but cannot tell that two identities are one person.

**CKKS (phase 10)**
- A key-holder Freivalds check on a decrypted CKKS `q_proj` rejects modified weights at 5 µs per check. Changes below the noise floor pass.
- Publicly verifiable proofs of CKKS evaluation (SNARKs or IOPs over ring arithmetic) were only surveyed from background knowledge. With rescaling and key switching they are expected to be far too slow for this path today.

# Overall conclusions and remaining blockers

1. **Confidential distributed inference on untrusted hardware works today with secret sharing**, at near-plaintext
   compute. Per-token latency ≈ (2·layers + 2) × RTT. Speculative decoding divides the rounds by the draft acceptance
   factor. Product design: `docs/PRODUCT_ARCHITECTURE.md`.
2. **CKKS gives collusion-proof confidentiality.** It runs end to end (single server and 3 partitioned workers) at about
   400× plaintext cost when client-aided.
3. **Blockers:**
   - **Fully homomorphic inference** (no client in the loop) needs bootstrapping (5 s each, measured) plus encrypted
     softmax/SiLU/RMSNorm approximations. Not implemented; estimated 12–25 min per token here.
   - **Secret sharing needs a non-collusion guarantee:** the marketplace must make it unlikely that all n parties of a
     request belong to one adversary. Exposure is fⁿ for adversarial pool fraction f, and shares must never be relayed
     through a single party.
   - **Metadata** (sequence length, number of generated tokens, timing) leaks in every design.
   - **Integrity** under CKKS needs redundancy (2× compute). Under secret sharing the MAC costs about 1.15× here.
   - **Unmeasured:** GPU workers and real WAN conditions. The 7B projections in the product document are estimates.
