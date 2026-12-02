# Experiment 6: verified model shards and untrusted worker execution

**Bottom line**
- Workers no longer choose or download models themselves. The coordinator registers a model and cuts it into size-targeted, content-addressed shards. It signs a manifest of the exact bytes the kernel executes and publishes the shards to a CDN (here a `file://` directory).
- Workers start with **no model files**. They fetch only the shards of their piece, verify each against the signed manifest, cache them by digest, and keep as many shards in RAM as their budget allows (LRU).
- Every reply carries a signed receipt.
- **What establishes correctness is the client's independent Freivalds check against the coordinator's own copy of the weights. Hashes, signatures and receipts do not.**
  - A worker that executes modified weights while signing a perfectly valid receipt is caught.
  - The work is reassigned and the session continues.

Measurements: `results/experiment6.md`. Tests: `ckks/tests/verified.rs`, `ckks/tests/ckks_verify.rs`.

## 1. Roles and keys

| who | holds | never holds |
|---|---|---|
| coordinator (registry) | Ed25519 signing key `.latent0/coordinator-ed25519.key` (0600, used only by `registry register`); authoritative shard copy `<registry>/cdn` | user data |
| client = verifier (user's device) | prompt, all shares, secret Freivalds vectors r, the coordinator **public** key, the registry's reference weights | the signing key |
| worker (untrusted, consumer hardware) | its own Ed25519 identity, a shard cache, the pinned coordinator public key, one share slot | model files from anywhere else, the signing key, r, other slots' shares |
| CDN | shard bytes by digest | trust: nothing it serves is believed without a digest match |

In this prototype the coordinator and the client run in one process. They share only the coordinator's **public** key and registry directory, and the signing key is only loaded by the `register` command. In a product the coordinator is a separate service.

## 2. Registry and manifests (`ckks/src/registry.rs`)

**What gets hashed**
- `latent0-ckks registry register --model M [--max-shard-bytes B]` quantises exactly as the party kernel does: 16-bit weights with per-row power-of-two scales, RMSNorm gains folded in, and the fused product matrices `gu·o` and `qkv'·down`.
- What is hashed is **the bytes the kernel consumes**: little-endian `i16` weights plus `i32` row scales. The safetensors file hashes are recorded too, but nothing relies on them.

**Contents of the manifest body**
- Model id and exact HF revision (snapshot commit).
- Source file hashes.
- Architecture.
- Kernel/protocol versions: `latent0-ss/2`, `latent0-limb-f64-exact/1`, field 2⁶¹−1, weight format, fused flag.
- The **execution plan** (every round: which tensors, which inputs) and its digest.
- Every tensor: name, shape, dtype, byte order, scale kind, frac, align δ, tensor digest, quantisation digest.
- Every shard: regions, payload digest, quantisation digest, and `shard_digest`, the SHA-256 of the shard's canonical metadata.
- The signing key id.

**Digest and signature**
- `model_digest` = SHA-256 of the canonical body.
- Signature = Ed25519 over `"latent0/manifest-signature/v1\0" ‖ canonical(body)`.

**Canonical JSON**
- Object keys sorted, no whitespace, UTF-8, integers only. Floats such as `rope_theta` are carried as strings, and a float anywhere is an error.
- Re-serialising a pretty-printed copy gives identical bytes (tested).

**Sharding scales with the model**
- The default is `max:BYTES` (16 MiB on the CLI). Row blocks of the kernel tensors are packed into a shard until the next block would exceed the target.
- Tensors larger than the target are cut into row blocks. Shards come out close to the target: SmolLM2-135M at 16 MiB gives 34 shards of 6.5–16.8 MB.
- Alternatives exist (`op` = per projection q/k/v/o/gate/up/down plus the fused products, `layer`, `rows:K`, `cols:K`), and the worker kernel executes all of them. Column blocks are summed, row blocks placed.

**Versions coexist**
- Aliases `model#fused` → digest are a coordinator-side convenience. Workers only ever see digests.
- A new revision gets a new digest and new shard digests. Nothing is replaced in place.

## 3. Distribution, cache and memory (`cache.rs`, `worker.rs`)

**Job setup**
1. The worker starts with `HF_HOME` pointing at an empty directory and `HF_HUB_OFFLINE=1`, so it cannot fetch model files itself.
2. **HELLO** (over the Noise-encrypted link): the worker signs a coordinator challenge with its persistent Ed25519 identity. It advertises CPUs, RAM, available RAM, GPU (`none` here), its memory budget and its cached shards.
3. **JOB**: the coordinator sends `{job id, attempt, model digest, slot, piece, CDN URL}` plus the signed manifest.
4. The worker verifies the signature against its **pinned** coordinator key, the model digest named by the job, and every shard digest. Any mismatch means the job is refused.
5. **Disk cache**, keyed by shard digest:
   - Every cached file is re-hashed when used.
   - A corrupt or truncated file is deleted and re-downloaded.
   - Missing shards stream from the CDN in 1 MiB chunks into `tmp/<digest>.part`, which bounds memory.
   - Interrupted downloads resume, with the prefix re-hashed.
   - The whole file is checked, fsync'd and atomically renamed.
   - Three attempts, then the job fails.
   - LRU eviction keeps the cache under `LATENT0_CACHE_MAX_BYTES` and never evicts shards of the current job.
6. **RAM**: the worker preloads as many of its piece's shards as fit in `LATENT0_WORKER_MEM_BYTES` (CLI default 2 GiB; standalone worker default is at most 25% of available RAM and capped at 2 GiB). This budget covers resident shards; transient working memory may exceed it for a single shard operation.
7. **READY**: a signed load receipt naming exactly the approved shards. The coordinator checks it.

**At compute time**
- The shards a round needs are made resident on demand. When the budget is full, the least-recently-used shard is unloaded first. The current round's shards are pinned.
- Products are computed directly on shard regions, so no tensor is ever materialised whole. The result is bit-identical (tested).

## 4. Receipts (`verify.rs`)

**What a receipt contains**

Every compute reply carries a signed receipt with these fields:
- `job_id`, `attempt_id` (fresh per round and party), `worker_id`;
- `model_digest`, `execution_plan_digest`, `weight_shard_digests` (the shards that round's tensors live in);
- `input_checkpoint_digest`: SHA-256 of the request bytes the party received (header and its share or seed);
- `output_checkpoint_digest`: SHA-256 of the output bytes it sent;
- `operation` (plan name, e.g. `layer.12.round_a`), `partition` (`slot i piece a..b`);
- `request_index`, `nonce` (16 random bytes per round and party), `status`.

**What the coordinator checks**
- The signature, made with the key from this worker's HELLO.
- Every field against what it sent and received.
- Stale, replayed, foreign-job, wrong-model and wrong-plan receipts are rejected. So are tampered outputs whose receipt claims the honest digest. A rejected receipt discards the reply and marks the worker faulty.

**What a receipt is NOT**
- It is attribution and auditability: it pins *who claimed what*.
- It is not evidence that the arithmetic used the approved weights. The `weights` attack signs valid receipts.

## 5. Independent verification (the part that matters)

**The check**
- For each public linear map M of a round, the **client** holds a secret random r ∈ F_p^rows. It precomputes v = rᵀM from the **registry's** shards (re-hashed against the signed manifest), never from anything a worker sends.
- It then checks rᵀy = v·x in F_p, where x is its own fixed-point encoding.
- For fused rounds M is the block map `[A x₁ | B x₁ + C x₂]`.

**Where it is applied**
- **On the reconstruction**: catches any wrong result, whether from weights, scales, plan, a tampered output or truncation.
- **Per party** (verified mode, after an escalation): rᵀyᵢ = v·sᵢ for each party's share sᵢ, which the client knows. A wrong reply is pinned to its sender for additive and Shamir sharing alike, and never enters the reconstruction.

**Soundness**
- For a fixed wrong y′ ≠ y and uniformly random r, Pr[accept] ≤ 1/p ≈ 2⁻⁶¹.
- Measured: 0 of 2,000 randomized wrong outputs were accepted with full-field r.
- Positive control: with r ∈ {0,1}, 985/2000 ≈ ½ were accepted, which is what theory predicts.
- Arithmetic is exact modular integer arithmetic. There is no fixed-point slack for an attacker: the check is over the integers the kernel computes, with scales applied only by the client.

**Review of the existing implementation (what could break it)**
- *Can a worker learn r?*
  - r is generated on the client, never sent, never logged, and reused across the rounds of one session for the same (layer, op). Precomputing rᵀW is a pass over the model, so it is done once per session.
  - The only feedback a worker gets is whether it was caught. Each probe with error e reveals whether rᵀe = 0, which happens with probability 1/p. So the accept/reject oracle leaks negligible information.
  - Positive control: an adversary who **knows** r forges an accepted wrong output immediately. That is why r must stay secret, and why it is never derived from anything a worker sees.
- *Can a worker choose its challenge, or modify output and metadata together?* No. r is client-side, and the receipt is not used by the check at all.
- *Fixed-point tricks?*
  - The check is over F_p on the exact integers. An overflow or a wrong scale changes y and is caught.
  - Compact replies (low and high bits) are verified **after** reconstruction, so a truncation trick only produces a wrong y.
- *Confidentiality:* the check needs nothing beyond what the client already has. No share or prompt goes to the coordinator, whose ledgers only contain digests and HMACs under a per-session client key.

**What is verified, what is trusted**

| verified (Freivalds over F_p against registry weights) | trusted or unverified |
|---|---|
| every worker-side linear map: q/k/v, o, gate/up, down, fused `gu·o` and `qkv'·down`, LM head | client-side nonlinear steps (RMSNorm, RoPE, attention softmax, SiLU, residuals, sampling) run on the user's own device, not verified (not outsourced) |
| reconstruction of the shares (check on the reconstructed y) | the registry's quantisation itself, i.e. that the coordinator converted the HF weights faithfully (anyone can re-run `register` and compare digests; it is deterministic) |
| each party's reply individually (per-party check) in verified mode | the client binary and its RNG |
| shard bytes vs the signed manifest (hashes; this is integrity of *distribution*, not of execution) | timing and metadata the workers see |

Homomorphic reductions: this tier has none, because the client reconstructs. The CKKS distributed tier's homomorphic reductions (experiment 4) are **not** covered by this work. The phase 10 key-holder check below would apply to their decrypted output.

## 6. Checkpoints, retries, exposure

**Checkpoints**
- Only a round that passed verification becomes a checkpoint.
- Record fields: model digest, plan digest, shard digests, the workers and attempt ids that contributed, the verification type, and input/output checkpoint ids.
- The ids form an HMAC-SHA256 chain under a per-session client key, so a coordinator can store them without learning anything about activations.
- Failed attempts and rejected receipts are logged with their evidence (worker, reason, attempt).
- The client's state after the last verified round *is* the restart point. A failed round is re-issued; earlier rounds are never re-run.

**Retries and failover (verified mode)**
1. A worker identified as faulty is **blocked** in the persistent ledger and **replaced**. Causes: a per-party Freivalds failure, a rejected receipt, a process that exited, or a reply later than its **lease** (`LATENT0_LEASE_MS`, default 30 s; `LATENT0_LEASE_STRIKES`).
   - Missing the soft hedge deadline only escalates that round to the spares and demotes the worker.
   - `LATENT0_MAX_REPLACEMENTS` (default 8) caps replacements per session.
   - An earlier version replaced workers on a single missed hedge deadline. On an overloaded host this caused a replacement loop (`results/experiment6.md` §4).
2. **Choosing the replacement:** the coordinator spawns an eligible worker. If the exposure ledger refuses a candidate, it tries the next one. The new worker gets a JOB (warm or cold cache) and its READY is verified.
3. **Rounds that can't complete:** with Shamir and enough verified answers, the round completes anyway. Otherwise (additive n-of-n), the round is retried once with **exactly the same shares** on the replacement. The replacement inherits the slot's share index; nobody receives a new share of the same secret.
4. **The old worker is abandoned, not killed.** You cannot kill a remote machine. Its late replies arrive under its old process id and are rejected as stale, so they cannot overwrite an accepted checkpoint (tested).

**Share-exposure ledger (`exposure.jsonl`, persistent)**
- Within one job, an identity *or operator* may hold only one share slot. Blocked identities are refused in later sessions too.
- A Sybil (one person, many identities and operators) is **not** detectable this way. Registration costs, stake, attestation of distinct hardware and placement across independent operators reduce the risk but do not remove it. The privacy claim remains "no t+1 colluding share-holders", and in an open marketplace that is an assumption, not a guarantee.

## 7. Stronger proofs for the CKKS tier (phase 10)

**Proof of concept (`tests/ckks_verify.rs`)**
- The data owner decrypts a CKKS `q_proj` output and checks it against the committed weights with a secret Gaussian Freivalds test, |rᵀy − (rᵀW)x| ≤ τ.
- It rejects a single modified weight, a mis-scaled row and sign flips, at microseconds of client cost.
- It cannot see changes below the CKKS noise floor (a 1e-6 weight change passes, by design).
- This is "verifiable by the key holder", not a publicly verifiable proof.

**Publicly verifiable or zero-knowledge proofs of the encrypted computation**
- These would prove `ct_out = Eval(W_committed, ct_in, plan)` to a third party.
- The literature (from background knowledge, not re-surveyed in this session) has three main lines:
  - SNARKs over the ciphertext ring: Rinocchio by Ganesh, Nitulescu and Soria-Vazquez, and the earlier work of Fiore, Gennaro, Pastro and of Fiore, Nitulescu, Pointcheval.
  - IOP-based provers for BGV/BFV-style computation, such as HELIOPOLIS.
  - zkVM proofs of TFHE bootstrapping (Thibault and Walter).
- Why these don't fit our case today:
  - **CKKS rescaling** is approximate rounding, so the relation to prove is "within error", which arithmetic circuits handle poorly.
  - **Key switching and rotations** multiply prover cost by the gadget decomposition.
  - Proof generation for a single 576×576 product is expected to be orders of magnitude slower than the 0.7 s homomorphic product itself.
  - This tier needs no bootstrapping (fresh encryptions every round), which removes the hardest part. That leaves rescale plus about 60 rotations per product.
- **Recommendation:** keep the Freivalds-style key-holder check on the production path for both tiers. Treat public verifiability as research. It only matters if a third party, rather than the data owner, must be convinced.

## 8. Commands

```bash
./latent0-ckks registry register --model HuggingFaceTB/SmolLM2-135M-Instruct --max-shard-bytes 16777216
./latent0-ckks registry verify
./latent0-ckks generate "The capital of Finland is" --shares 3 --threshold 1 --verified           # cold, then warm
LATENT0_WORKER_MEM_BYTES=100000000 ./latent0-ckks generate "..." --shares 3 --threshold 1 --verified   # LRU
./latent0-ckks generate "..." --shares 3 --threshold 1 --verified --malicious 1:weights          # caught, reassigned
cd ckks && cargo test --release --test verified -- --test-threads 1                               # adversarial suite
cd ckks && cargo test --release --test ckks_verify -- --nocapture                                 # phase 10 PoC
```

Malicious modes:
- `weights`, `scales`, `plan`: wrong execution with valid receipts.
- `tamper`: wrong output share.
- `forge-meta`, `stale-receipt`, `receipt-jobid`, `old-job`, `wrong-model`: receipt attacks.
- `die-after-N`, `slow`: failure and lateness.

Test hooks: `LATENT0_TEST_CORRUPT_FETCH`, `LATENT0_TEST_INTERRUPT_FETCH`, `LATENT0_TEST_REPLACEMENT_DIRS`, `LATENT0_CDN_DIR` (a mirror).
